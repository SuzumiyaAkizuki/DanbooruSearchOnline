"""
core/engine.py
──────────────
DanbooruTagger 核心引擎

缓存格式（存于 cache_dir/ 目录）：
  embeddings.safetensors   — 四路向量矩阵（FP16），行顺序与 metadata.parquet 完全对齐
  metadata.parquet         — DataFrame（name/cn_name/cn_core/wiki/nsfw/category/post_count）
  meta.json                — 标量元数据（max_log_count、schema_version）
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import re
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import cached_property
from pathlib import Path
from datetime import datetime
from threading import Lock
from typing import Any, Optional

import jieba
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file as st_save
from safetensors import safe_open
from sentence_transformers import SentenceTransformer

from .models import SearchRequest, SearchResponse, TagResult
from .tag_names import (
    NameIndex,
    TagBatchResolution,
    compact_name,
    normalize_danbooru_name,
    resolve_tag_names,
    singular_forms,
)
from .work_queue import PrioritySemaphore
from .ui_performance import measure, record as record_ui_timing
from .tag_aliases import (
    TagAliasRecord,
    TagAliasSnapshotError,
    load_tag_alias_snapshot,
)
from platform_utils import (
    PLATFORM,
    is_cloud,
    download_file,
    resolve_model_path,
)


_worker_tasks: set[asyncio.Task] = set()


async def run_in_slot(slot, work, *, timeout: float | None = None):
    """排队可取消；取得槽位后，由独立任务持有它直到实际计算结束。"""
    await slot.__aenter__()

    async def run():
        try:
            return await work()
        finally:
            await slot.__aexit__(None, None, None)

    task = asyncio.create_task(run())
    _worker_tasks.add(task)

    def done(future):
        _worker_tasks.discard(future)
        if not future.cancelled():
            future.exception()  # 请求已离开时也回收后台异常。

    task.add_done_callback(done)
    # 只取消等待者，不能取消正在持有槽位的计算任务。
    return await asyncio.wait_for(asyncio.shield(task), timeout)


async def resolve_tags_batch_async(tagger: DanbooruTagger, tags: list[str]) -> TagBatchResolution:
    return await run_in_slot(
        DanbooruTagger._get_recommendation_sem(),
        lambda: asyncio.to_thread(resolve_tag_names, tags, tagger.resolve_tag_name),
    )


def _positive_int_env(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


def _resolve_torch_threads() -> int:
    """Resolve PyTorch intra-op threads for CPU-only Space deployments."""
    override = _positive_int_env('DANBOORU_TORCH_THREADS')
    if override is not None:
        return override
    return 3


def _resolve_cpu_sem_limit() -> int:
    """Resolve process-wide CPU task concurrency."""
    override = _positive_int_env('DANBOORU_CPU_CONCURRENCY')
    if override is not None:
        return override
    # 默认允许两路搜索，配合 3 个 intra-op 线程降低计算竞争。
    return 2


def _resolve_recommendation_sem_limit() -> int:
    """Resolve the lightweight recommendation lane concurrency."""
    override = _positive_int_env('DANBOORU_RECOMMENDATION_CONCURRENCY')
    if override is not None:
        return override
    # Recommendation lookups are much lighter than semantic search, but keeping
    # one dedicated lane avoids stealing several cores from PyTorch at once.
    return 1


# 限制 PyTorch CPU 线程数，给 asyncio 事件循环和 UI 留出核心。
torch.set_num_threads(_resolve_torch_threads())


# LRU 缓存
class LRUCache:
    def __init__(self, maxsize: int):
        self._cache: OrderedDict[Any, Any] = OrderedDict()
        self._maxsize = maxsize
        self._lock = Lock()

    def get(self, key: Any) -> Any:
        with self._lock:
            if key not in self._cache:
                return None
            self._cache.move_to_end(key)
            return self._cache[key]

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
            elif len(self._cache) >= self._maxsize:
                self._cache.popitem(last=False)
            self._cache[key] = value

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


# ──────────────────────────────────────────────
# 常量
# ──────────────────────────────────────────────

STOP_WORDS: frozenset[str] = frozenset({
    ',', '.', ':', ';', '?', '!', '"', "'", '`',
    '(', ')', '[', ']', '{', '}', '<', '>',
    '-', '_', '=', '+', '/', '\\', '|', '@', '#', '$', '%', '^', '&', '*', '~',
    '，', '。', '：', '；', '？', '！', '\u201c', '\u201d', '\u2018', '\u2019',
    '（', '）', '【', '】', '《', '》', '、', '…', '—', '·',
    ' ', '\t', '\n', '\r',
    '的', '地', '得', '了', '着', '过',
    '是', '为', '被', '给', '把', '让', '由',
    '在', '从', '自', '向', '往', '对', '于',
    '和', '与', '及', '或', '且', '而', '但', '并', '即', '又', '也',
    '啊', '吗', '吧', '呢', '噢', '哦', '哈', '呀', '哇',
    '我', '你', '他', '她', '它', '我们', '你们', '他们',
    '这', '那', '此', '其', '谁', '啥', '某', '每',
    '这个', '那个', '这些', '那些', '这里', '那里',
    '个', '位', '只', '条', '张', '幅', '件', '套', '双', '对', '副',
    '种', '类', '群', '些', '点', '份', '部', '名',
    '很', '太', '更', '最', '挺', '特', '好', '真',
    '一', '一个', '一种', '一下', '一点', '一些',
    '有', '无', '非', '没', '不',
    '正在', '已经', '正', '刚', '开始', '继续', '一直', '不断',
    '穿着', '戴着', '穿', '戴',
    '带有', '具有', '拥有',
    '看起来', '看上去', '显得', '仿佛', '似乎',
    '十分', '非常', '特别', '比较',
    '图片', '画面', '图像',
    '位于', '处于',
    '许多', '大量', '各种', '所有', '其他', '其它',
    # ── 英文停用词 ──
    'a', 'an', 'the',
    'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from', 'as', 'into',
    'about', 'between', 'through', 'after', 'before', 'above', 'below',
    'and', 'or', 'but', 'nor', 'so', 'yet',
    'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'do', 'does', 'did', 'done',
    'have', 'has', 'had', 'having',
    'will', 'would', 'shall', 'should', 'can', 'could', 'may', 'might', 'must',
    'not', 'no', 'very', 'too', 'also', 'just', 'only', 'even', 'still',
    'i', 'me', 'my', 'we', 'our', 'you', 'your', 'he', 'him', 'his',
    'she', 'her', 'it', 'its', 'they', 'them', 'their',
    'this', 'that', 'these', 'those', 'which', 'who', 'whom', 'what',
    'there', 'here', 'where', 'when', 'how', 'all', 'each', 'every',
    'some', 'any', 'few', 'more', 'most', 'other', 'such',
    'than', 'up', 'out', 'if', 'then', 'else', 'while', 'during',
    'both', 'same', 'own', 'now',
})

CAT_MAP: dict[str, str] = {
    '0': 'General', '1': 'Artist', '3': 'Copyright', '4': 'Character', '5': 'Meta',
}

SCHEMA_VERSION = 4   # 升级此值将自动触发全量重建，用于破坏性格式变更

# 用户显式分隔后，纯 CJK 片段超过此长度仍用 jieba 切分（避免长句被当作原子概念）
_ATOMIC_CJK_MAX_LEN = 7
_ARTIST_FUZZY_CUTOFF = 0.78
_ARTIST_SEARCH_MAX_RESULTS = 3

# 四路 embedding 层配置: (层名, tensor 属性名, DataFrame 列名)
_LAYER_SPEC: list[tuple[str, str, str]] = [
    ('英文',   'emb_en',      'name'),
    ('中文扩展词', 'emb_cn',      'cn_name'),
    ('释义',   'emb_wiki',    'wiki'),
    ('中文核心词', 'emb_cn_core', 'cn_core'),
]
_ALL_LAYER_NAMES = [ln for ln, _, _ in _LAYER_SPEC]


# ──────────────────────────────────────────────
# 缓存路径助手
# ──────────────────────────────────────────────

class _CachePaths:
    def __init__(self, cache_dir: str | Path):
        self.dir        = Path(cache_dir)
        self.embeddings = self.dir / 'danbooru_multiview_embeddings.safetensors'
        self.metadata   = self.dir / 'tags_metadata.parquet'
        self.meta_json  = self.dir / 'version_data.json'

    def exists(self) -> bool:
        return (
            self.embeddings.is_file()
            and self.metadata.is_file()
            and self.meta_json.is_file()
        )

    def ensure_dir(self):
        self.dir.mkdir(parents=True, exist_ok=True)


class _CoocCSR:
    """标签共现 CSR 紧凑索引（行号对应 _name_to_idx）。"""
    __slots__ = ('indptr', 'dst_idx', 'counts')

    def __init__(self, indptr: np.ndarray, dst_idx: np.ndarray, counts: np.ndarray):
        self.indptr = indptr
        self.dst_idx = dst_idx
        self.counts = counts


class _TagArtistCSR:
    """标签 -> 画师正向 CSR 紧凑索引（行号对应 _name_to_idx）。"""
    __slots__ = ('indptr', 'artist_idx', 'npmi', 'cooc')

    def __init__(
        self,
        indptr: np.ndarray,
        artist_idx: np.ndarray,
        npmi: np.ndarray,
        cooc: np.ndarray,
    ):
        self.indptr = indptr
        self.artist_idx = artist_idx
        self.npmi = npmi
        self.cooc = cooc


class _ArtistTagCSR:
    """画师 -> 标签反向 CSR 紧凑索引（每个画师内按 NPMI 降序）。"""
    __slots__ = ('indptr', 'tag_idx')

    def __init__(self, indptr: np.ndarray, tag_idx: np.ndarray):
        self.indptr = indptr
        self.tag_idx = tag_idx


class DanbooruTagger:
    """核心搜索引擎（单例）"""

    _instance: Optional['DanbooruTagger'] = None
    _lock: Optional[asyncio.Lock] = None
    # 单例在加载完成后才发布，启动阶段需单独保存供页面读取。
    _startup_status: str = '等待引擎初始化…'

    @classmethod
    def get_startup_status(cls) -> str:
        return cls._startup_status

    @classmethod
    def _set_startup_status(cls, message: str) -> None:
        cls._startup_status = message

    # 进程级搜索闸门：限制 PyTorch 密集型任务，避免并发抢占 CPU。
    _cpu_sem: Optional[asyncio.Semaphore] = None
    _cpu_sem_limit: Optional[int] = None
    _cpu_active_tasks: int = 0
    _cpu_waiting_tasks: int = 0
    # UI 推荐使用独立的轻量通道，避免被长耗时语义搜索阻塞。
    _recommendation_sem: Optional[asyncio.Semaphore] = None

    @classmethod
    def is_ready(cls) -> bool:
        return cls._instance is not None and cls._instance.is_loaded

    @classmethod
    async def get_instance(cls, **kwargs) -> 'DanbooruTagger':
        if cls._lock is None:
            cls._lock = asyncio.Lock()
        async with cls._lock:
            if cls._instance is None:
                cls._set_startup_status('解析模型路径…')
                try:
                    inst = cls(**kwargs)
                    await asyncio.to_thread(inst.load)
                    # 单例静态资源加载完毕后移入永久代，避免百万级常驻对象反复被 Gen2 GC 扫描。
                    await asyncio.to_thread(cls._freeze_static_gc)
                except Exception:
                    cls._set_startup_status('引擎初始化失败，请稍后重试')
                    raise
                cls._instance = inst
            return cls._instance

    @staticmethod
    def _freeze_static_gc() -> None:
        t0 = time.perf_counter()
        gc.collect()
        gc.freeze()
        print(
            f'[Engine] 已冻结常驻静态对象 (GC frozen={gc.get_freeze_count():,}, '
            f'耗时 {(time.perf_counter() - t0) * 1000:.1f}ms)'
        )

    def __init__(
        self,
        model_path: Optional[str] = None,
        csv_file:   str = 'origin_database/tags_enhanced.csv',
        cache_dir:  str = 'tags_embedding',
        cooc_file:          str = 'origin_database/cooccurrence_clean.csv',
        group_file:         str = 'origin_database/tag_groups.json',
        tag_artist_file:    str = 'origin_database/tag_artist_cooc.parquet',
        tag_alias_file:     str = 'origin_database/tag_aliases.parquet',
        tag_alias_meta_file: str = 'origin_database/tag_aliases_metadata.json',
    ):
        # 模型路径：优先使用显式传入，否则交由 platform_utils 解析
        self.model_path = model_path or resolve_model_path()

        self.csv_path  = csv_file
        self.device    = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.paths     = _CachePaths(cache_dir)
        self.cooc_file = cooc_file
        self.group_file = group_file
        self.tag_artist_file = tag_artist_file
        self.tag_alias_file = tag_alias_file
        self.tag_alias_meta_file = tag_alias_meta_file

        self.model:         Optional[SentenceTransformer]         = None
        self.df:            Optional[pd.DataFrame]                = None
        self.emb_en:        Optional[torch.Tensor]                = None
        self.emb_cn:        Optional[torch.Tensor]                = None
        self.emb_wiki:      Optional[torch.Tensor]                = None
        self.emb_cn_core:   Optional[torch.Tensor]                = None
        self.max_log_count: float                                 = 15.0
        self.cooc: dict[str, list[tuple[str, int]]]               = {}
        self._cooc_csr: Optional[_CoocCSR]                        = None
        self._name_to_idx: dict[str, int]                         = {}
        self._tag_to_groups: dict[str, set[str]]                  = {}
        self._group_to_tags_idx: dict[str, np.ndarray]            = {}
        self._group_cn_names: dict[str, str]                      = {}
        self._tag_artist_index: dict[str, list[tuple]]           = {}
        self._tag_artist_csr: Optional[_TagArtistCSR]            = None
        self._artist_tag_csr: Optional[_ArtistTagCSR]            = None
        self._artist_names: Optional[np.ndarray]                 = None
        self._artist_to_idx: dict[str, int]                      = {}
        self._artist_post_counts: Optional[np.ndarray]           = None
        self._artist_top_tags: dict[str, list[tuple]]            = {}  # artist → [(tag, npmi, cn_short), ...]
        self._artist_post_count: dict[str, int]                  = {}
        self._tag_aliases: dict[str, TagAliasRecord]             = {}
        self._tag_alias_metadata: dict[str, Any]                 = {}
        self.is_loaded:     bool                                  = False

        # 预提取的列数组，避免热点路径上反复执行 df.iloc[idx]
        self._arr_name:       Optional[np.ndarray] = None
        self._arr_cn_name:    Optional[np.ndarray] = None
        self._arr_category:   Optional[np.ndarray] = None
        self._arr_nsfw:       Optional[np.ndarray] = None
        self._arr_wiki:       Optional[np.ndarray] = None
        self._arr_post_count: Optional[np.ndarray] = None
        self._arr_pop_score:  Optional[np.ndarray] = None

        # 三层 LRU 缓存（纯内存，重启后自动重热）
        # embedding 缓存：key=文本, value=归一化后的 1-D Tensor (D,)，约 40 MB
        self._emb_cache:     LRUCache = LRUCache(maxsize=10_000)
        # 搜索结果缓存：key=请求参数 tuple, value=SearchResponse，约 100 MB
        self._search_cache:  LRUCache = LRUCache(maxsize=5_000)
        # 关联推荐缓存：key=(seed_tuple, limit, show_nsfw), value=list[RelatedTag]，约 20 MB
        self._related_cache: LRUCache = LRUCache(maxsize=2_000)

    # ── 初始化 ────────────────────────────────────────────────────────────

    def load(self) -> None:
        """同步加载，在线程池中调用。"""
        if self.is_loaded:
            return
        t0 = time.time()

        # ── 云端环境：从对应平台 Hub 拉取数据文件 ──────────────────────────
        if is_cloud():
            self._pull_cloud_files()

        # ── 缓存校验与构建 ─────────────────────────────────────────────────
        if not self.paths.exists():
            print('\n' + '=' * 50)
            print('[Engine] 未找到缓存，开始首次构建（约 1~3 分钟）...')
            print('=' * 50 + '\n')
            self._load_model()
            self._build_full()
        else:
            self._set_startup_status(f'加载缓存 ({self.paths.dir.name}) …')
            print(f'[Engine] 加载缓存 ({self.paths.dir}) ...')
            self._load_from_cache()
            if self._cached_schema_version() != SCHEMA_VERSION:
                print('[Engine] 缓存格式版本不符，触发全量重建...')
                self._load_model()
                self._build_full()
            elif os.path.exists(self.csv_path):
                self._load_model()
                self._smart_update()

        if self.model is None:
            self._load_model()

        self._set_startup_status('初始化分词词典…')
        self._setup_jieba_from_memory()
        self._set_startup_status('构建标签索引…')
        self._name_to_idx = {n: i for i, n in enumerate(self.df['name'])}
        self._set_startup_status('预处理检索数据…')
        self._rebuild_arrays_from_df()
        self._set_startup_status('加载标签共现数据…')
        self._load_cooc()
        self._set_startup_status('加载画师共现数据…')
        self._load_tag_artist_cooc()
        self._set_startup_status('加载标签别名…')
        self._load_tag_aliases()
        self._set_startup_status('归一化向量…')
        self._normalize_embeddings()
        self._set_startup_status('加载标签分组…')
        self._load_groups()
        # 预先物化只读缓存属性，确保后续 gc.freeze() 能一并覆盖。
        _ = self._tag_name_index
        _ = self._artist_name_index
        _ = self._search_nsfw_mask
        gc.collect()
        self.is_loaded = True
        self._set_startup_status('初始化完成')
        print(f'[Engine] 初始化完成，耗时 {time.time() - t0:.2f}s')

    def _normalize_embeddings(self) -> None:
        """
        对四路 embedding 矩阵做 L2 归一化（in-place 替换 self.emb_*）。
        归一化后 search 阶段可直接用矩阵乘法得到 cosine similarity，
        无需每次调用 util.semantic_search 内部再做一次归一化。
        """
        for _, attr, _ in _LAYER_SPEC:
            t = getattr(self, attr)
            if t is None:
                continue
            setattr(self, attr, torch.nn.functional.normalize(t, p=2, dim=1))

    def _rebuild_arrays_from_df(self) -> None:
        """
        将 DataFrame 中搜索热点路径需要的列预提取为 numpy 数组。
        任何修改 self.df 行内容或行数的操作之后都必须调用此方法刷新。
        """
        if self.df is None:
            return
        self._arr_name       = self.df['name'].to_numpy()
        self._arr_cn_name    = self.df['cn_name'].to_numpy()
        self._arr_category   = self.df['category'].astype(str).to_numpy()
        self._arr_nsfw       = self.df['nsfw'].astype(str).to_numpy()
        self.__dict__.pop('_search_nsfw_mask', None)
        self._tag_name_index = NameIndex(self._name_to_idx)
        self._arr_wiki       = self.df['wiki'].astype(str).to_numpy()
        self._arr_post_count = self.df['post_count'].to_numpy()
        # 预算热度归一化分，避免 search 中每次 np.log1p
        max_log = self.max_log_count if self.max_log_count > 0 else 1.0
        self._arr_pop_score  = np.log1p(self._arr_post_count) / max_log

    @cached_property
    def _search_nsfw_mask(self) -> np.ndarray:
        mask = self._arr_nsfw == '1'
        # Alias 在结果中显示为规范标签，召回时采用规范标签的 NSFW 标记。
        for alias_name, alias in self._tag_aliases.items():
            alias_idx = self._name_to_idx.get(alias_name)
            target_idx = self._name_to_idx.get(alias.consequent_name)
            if alias_idx is not None and target_idx is not None:
                mask[alias_idx] = self._arr_nsfw[target_idx] == '1'
        return mask

    def _pull_cloud_files(self) -> None:
        """
        从当前云平台拉取所有数据文件，并将路径写回实例属性。
        HF / MS 的差异完全由 platform_utils.download_file() 屏蔽。
        """
        print(f'[Engine] 云端环境 ({PLATFORM})，开始拉取数据文件...')

        # ── HF 平台需要额外指定 repo_id（SPACE_ID）和 repo_type ──────────
        extra_hf_kwargs = {}
        if PLATFORM == 'hf':
            extra_hf_kwargs = {
                'hf_repo_id':   os.environ.get('SPACE_ID'),
                'hf_repo_type': 'space',
            }

        def pull(filename: str) -> str:
            self._set_startup_status(f'拉取数据文件 ({Path(filename).name}) …')
            try:
                return download_file(filename, **extra_hf_kwargs)
            except Exception as e:
                print(f'[Engine] 拉取 {filename} 失败（非致命）: {e}')
                return filename   # 回退到原始路径，让后续逻辑决定是否重建

        self.csv_path         = pull('origin_database/tags_enhanced.csv')
        self.cooc_file        = pull('origin_database/cooccurrence_clean.parquet')
        self.group_file       = pull('origin_database/tag_groups.json')
        self.tag_artist_file  = pull('origin_database/tag_artist_cooc.parquet')

        alias_path = pull('origin_database/tag_aliases.parquet')
        alias_meta_path = pull('origin_database/tag_aliases_metadata.json')
        if Path(alias_path).is_file() and Path(alias_meta_path).is_file():
            self.tag_alias_file = alias_path
            self.tag_alias_meta_file = alias_meta_path
        else:
            print('[Engine] Tag Alias 快照不完整，本次启动不启用 Alias。')

        meta_path = pull('tags_embedding/tags_metadata.parquet')
        emb_path  = pull('tags_embedding/danbooru_multiview_embeddings.safetensors')
        json_path = pull('tags_embedding/version_data.json')

        # 只有三个缓存文件都成功拉取才覆盖路径，防止部分失败导致 exists() 误判
        if all(
            Path(p).is_file()
            for p in (meta_path, emb_path, json_path)
        ):
            self.paths.metadata   = Path(meta_path)
            self.paths.embeddings = Path(emb_path)
            self.paths.meta_json  = Path(json_path)
            print('[Engine] 云端数据文件拉取完毕。')
        else:
            print('[Engine] 部分缓存文件拉取失败，将触发本地重建。')

    # ── 搜索 ──────────────────────────────────────────────────────────────

    def _encode_queries(self, queries: list[str]) -> tuple[torch.Tensor, list[bool]]:
        """批量编码查询词，命中 embedding 缓存的跳过 model.encode。

        Returns:
            (q_emb, hit_mask): 编码后的张量 (Q, D) 以及每个 query 是否命中缓存。
        """
        cached_vecs: list[Optional[torch.Tensor]] = [self._emb_cache.get(q) for q in queries]
        uncached_idx = [i for i, v in enumerate(cached_vecs) if v is None]
        hit_mask = [v is not None for v in cached_vecs]

        if uncached_idx:
            uncached_texts = [queries[i] for i in uncached_idx]
            new_embs = self.model.encode(
                uncached_texts, convert_to_tensor=True, show_progress_bar=False,
            ).float()
            new_embs = torch.nn.functional.normalize(new_embs, p=2, dim=1)
            for j, i in enumerate(uncached_idx):
                emb = new_embs[j]
                self._emb_cache.put(queries[i], emb)
                cached_vecs[i] = emb

        return torch.stack(cached_vecs), hit_mask  # type: ignore[arg-type]

    def search(self, request: SearchRequest) -> SearchResponse:
        if not self.is_loaded:
            self.load()

        cache_key = (
            request.query,
            request.top_k,
            request.limit,
            request.popularity_weight,
            request.show_nsfw or request.retain_nsfw_results,
            request.show_nsfw if 'artist' in request.target_layers else None,
            request.use_segmentation,
            tuple(sorted(request.target_layers)),
            tuple(sorted(request.target_categories)),
            request.group_mode,
            request.max_per_group,
        )
        cached = self._search_cache.get(cache_key)
        if cached is not None:
            return cached

        tag_results, keywords, extra_segments, cached_queries = self._search_tag_results(request)
        artist_results = (
            self.search_artist_rows(request.query, request.limit, show_nsfw=request.show_nsfw)
            if "artist" in request.target_layers else []
        )
        if artist_results:
            artist_tags = {r.tag for r in artist_results}
            tag_results = [r for r in tag_results if r.tag not in artist_tags]
        valid = artist_results + tag_results

        tags_all = ', '.join(r.tag for r in valid)
        tags_sfw = ', '.join(r.tag for r in valid if r.nsfw != '1')
        response = SearchResponse(
            tags_all=tags_all, tags_sfw=tags_sfw,
            results=valid, keywords=keywords, segments=extra_segments,
            cached_queries=cached_queries,
        )
        self._search_cache.put(cache_key, response)
        return response

    def _search_tag_results(
        self, request: SearchRequest,
    ) -> tuple[list[TagResult], list[str], list[str], list[str]]:
        if request.use_segmentation:
            raw_kw, raw_segments = self._smart_split(request.query)
            keywords = [w.strip() for w in raw_kw if w.strip() and w.strip() not in STOP_WORDS]
            # raw_segments: 分隔符切分后的原始片段（未经 jieba），作为从句级查询插入。
            # 排除与完整 query 相同、以及已出现在 keywords 中的片段，避免重复编码和权重膨胀。
            keywords_set = set(keywords)
            extra_segments = [s for s in raw_segments if s != request.query and s not in keywords_set]
            queries = [request.query] + extra_segments + keywords
        else:
            keywords = []
            extra_segments = []
            queries  = [request.query]

        q_emb, hit_mask = self._encode_queries(queries)

        tl    = request.target_layers
        k     = request.top_k

        # 每个查询词单独做意图识别，避免长句意图污染短分词
        query_weights = [self._detect_intent(q) for q in queries]
        active_layers = [ln for ln in _ALL_LAYER_NAMES if ln in tl]

        # 预算每个 query × 每个 layer 的 top_k 配额
        # cur_pvk_per_q[i][ln] = 第 i 个 query 在 layer ln 的配额
        cur_pvk_per_q: list[dict[str, int]] = []
        for cur_weights in query_weights:
            if active_layers:
                aw       = {l: cur_weights.get(l, 1.0) for l in active_layers}
                total_aw = sum(aw.values())
                cur_pvk  = {l: max(1, round(k * aw[l] / total_aw)) for l in active_layers}
            else:
                cur_pvk = {}
            cur_pvk_per_q.append(cur_pvk)

        target_cats = request.target_categories
        w_pop       = request.popularity_weight

        final: dict[str, TagResult] = {}
        nsfw_mask = None
        if active_layers and not request.show_nsfw and not request.retain_nsfw_results:
            nsfw_mask = torch.as_tensor(self._search_nsfw_mask, device=q_emb.device)

        # 按 layer 批量做矩阵乘 + topk，合并 Q×L=20 次小调用为 L=4 次大调用
        for ln, attr, _ in _LAYER_SPEC:
            if ln not in tl:
                continue
            emb_matrix = getattr(self, attr)   # (N, D)，已归一化
            if emb_matrix is None:
                continue

            # 该 layer 在所有 query 中的最大配额（少数 query 会算到多余的 hit，最后按各自配额截断）
            k_max = max((cur_pvk_per_q[i].get(ln, 1) for i in range(len(queries))), default=1)
            k_max = min(k_max, emb_matrix.shape[0])

            scores = q_emb @ emb_matrix.T                       # (Q, N)
            if nsfw_mask is not None:
                scores.masked_fill_(nsfw_mask, float('-inf'))
            top_v, top_i = scores.topk(k_max, dim=1)            # (Q, k_max)
            top_v_list = top_v.tolist()
            top_i_list = top_i.tolist()

            for i, source_word in enumerate(queries):
                kq = cur_pvk_per_q[i].get(ln, 1)
                row_v = top_v_list[i]
                row_i = top_i_list[i]
                # 仅取该 query 自己的配额条数
                for j in range(min(kq, len(row_v))):
                    score = row_v[j]
                    if score < 0.35:
                        # topk 已按分数降序，后续都低于阈值，可提前结束
                        break
                    idx = row_i[j]
                    cat_text = CAT_MAP.get(self._arr_category[idx], 'Other')
                    if cat_text not in target_cats:
                        continue
                    tag_name    = self._arr_name[idx]
                    count       = self._arr_post_count[idx]
                    pop_score   = self._arr_pop_score[idx]
                    # 意图层权重仅用于上方的分层召回配额；最终排序统一比较原始语义分，
                    # 避免核心词/扩展词的视图权重覆盖正确的跨层语义顺序。
                    final_score = score * (1 - w_pop) + pop_score * w_pop
                    if tag_name not in final or final_score > final[tag_name].final_score:
                        final[tag_name] = TagResult(
                            tag=tag_name, cn_name=self._arr_cn_name[idx], category=cat_text,
                            nsfw=self._arr_nsfw[idx],
                            final_score=round(float(final_score), 4),
                            semantic_score=round(float(score), 4),
                            count=int(count), source=source_word, layer=ln,
                            wiki=self._arr_wiki[idx],
                        )

        # ── 全句语义一致性软重排 ──────────────────────────────────────────
        # 对每个候选标签，计算其与完整原始查询（而非分词片段）的语义相似度，
        # 将相似度作为软因子乘入 final_score，使仅由分词碎片匹配到的噪声
        # 标签自然下沉，同时不硬过滤任何结果。
        # 批量矩阵乘法替代逐条 torch.dot，O(R*L) 降为 O(L) + O(R)。
        full_q = q_emb[0]          # queries[0] 始终为完整原始查询
        alpha  = 0.3 if request.use_segmentation else 0   # 一致性调节强度（0=不调节, 1=完全按一致性重排），仅在启用分词时有意义
        if alpha > 0 and final:
            tag_list = list(final.keys())
            tag_indices = [self._name_to_idx[t] for t in tag_list]
            idx_tensor = torch.tensor(tag_indices, dtype=torch.long, device=full_q.device)
            max_co = torch.zeros(len(tag_indices), device=full_q.device)
            for ln, attr, _ in _LAYER_SPEC:
                if ln not in tl:
                    continue
                emb_selected = getattr(self, attr)[idx_tensor]       # (R, D)
                co = (full_q.unsqueeze(0) @ emb_selected.T).squeeze(0)  # (R,)
                max_co = torch.maximum(max_co, co)
            for i, tag in enumerate(tag_list):
                r = final[tag]
                r.final_score = round(r.final_score * (1.0 - alpha + alpha * float(max_co[i])), 4)

        # 官方 Tag Alias 只负责规范化语义召回结果，不改变查询文本或召回方式。
        # 必须在最终截断前合并，避免废弃标签和规范标签重复占用结果名额。
        final = self._canonicalize_search_aliases(final)

        # Group expand 处理（在 guaranteed_tags 之前，因为会改分数）
        if request.group_mode == "expand" and self._tag_to_groups:
            self._apply_group_expand(final)

        # 收集每个查询源的 top-1 结果（高于阈值）
        guaranteed_tags: set[str] = set()
        for source_word in queries:
            best: TagResult | None = None
            for r in final.values():
                if r.source == source_word and r.final_score > 0.45:
                    if best is None or r.final_score > best.final_score:
                        best = r
            if best is not None:
                guaranteed_tags.add(best.tag)

        # 对所有候选进行排序，然后在保留保证结果的同时截断至限制数量
        sorted_results = sorted(final.values(), key=lambda r: r.final_score, reverse=True)
        valid: list[TagResult] = []

        if request.group_mode == "diverse" and self._tag_to_groups:
            # diverse 模式：每个 group 最多保留 max_per_group 个标签
            group_counter: dict[str, int] = {}
            max_per = request.max_per_group
            for r in sorted_results:
                if r.final_score <= 0.45:
                    continue
                if r.tag in guaranteed_tags:
                    # guaranteed_tags 豁免 group 上限
                    valid.append(r)
                    continue
                groups = self._tag_to_groups.get(r.tag)
                if not groups:
                    # 无 group 信息，不受限制
                    if len(valid) < request.limit:
                        valid.append(r)
                    continue
                # 检查是否有任一 group 达上限
                if any(group_counter.get(g, 0) >= max_per for g in groups):
                    continue
                if len(valid) < request.limit:
                    valid.append(r)
                    for g in groups:
                        group_counter[g] = group_counter.get(g, 0) + 1
        else:
            for r in sorted_results:
                if r.final_score <= 0.45:
                    continue
                if len(valid) < request.limit or r.tag in guaranteed_tags:
                    valid.append(r)

        cached_queries = [q for q, hit in zip(queries, hit_mask) if hit]
        return valid, keywords, extra_segments, cached_queries

    def _canonicalize_search_aliases(
        self,
        results: dict[str, TagResult],
    ) -> dict[str, TagResult]:
        """用官方 Alias 规范化语义搜索候选，并按规范标签去重。"""
        if not results or not self._tag_aliases:
            return results

        canonical: dict[str, TagResult] = {}
        for result in results.values():
            alias = self._tag_aliases.get(result.tag)
            if alias is None:
                normalized = result
            else:
                original_tag = result.tag
                target_tag = alias.consequent_name
                target_idx = self._name_to_idx.get(target_tag)

                if target_idx is None:
                    # Alias 目标尚未进入本地标签库时，仍输出官方规范名；分数和
                    # 安全/分类信息沿用已被模型实际召回的原标签，其余元数据
                    # 使用明确的降级值，避免把废弃标签资料冒充为规范标签资料。
                    normalized = TagResult(
                        tag=target_tag,
                        cn_name="",
                        category=result.category,
                        nsfw=result.nsfw,
                        final_score=result.final_score,
                        semantic_score=result.semantic_score,
                        count=0,
                        source=result.source,
                        layer=result.layer,
                        wiki="",
                        alias_from=original_tag,
                    )
                else:
                    normalized = TagResult(
                        tag=target_tag,
                        cn_name=str(self._arr_cn_name[target_idx]),
                        category=CAT_MAP.get(self._arr_category[target_idx], 'Other'),
                        nsfw=str(self._arr_nsfw[target_idx]),
                        final_score=result.final_score,
                        semantic_score=result.semantic_score,
                        count=int(self._arr_post_count[target_idx]),
                        source=result.source,
                        layer=result.layer,
                        wiki=str(self._arr_wiki[target_idx]),
                        artist_top_tags=list(result.artist_top_tags),
                        alias_from=original_tag,
                    )

            existing = canonical.get(normalized.tag)
            if existing is None or (
                normalized.final_score,
                normalized.semantic_score,
            ) > (
                existing.final_score,
                existing.semantic_score,
            ):
                canonical[normalized.tag] = normalized

        return canonical

    # ── 并发闸门（语义搜索与轻量推荐分通道）─────────────────────────────

    @classmethod
    def _get_cpu_sem(cls) -> asyncio.Semaphore:
        if cls._cpu_sem is None:
            cls._cpu_sem_limit = _resolve_cpu_sem_limit()
            cls._cpu_sem = PrioritySemaphore(cls._cpu_sem_limit)
        return cls._cpu_sem

    @classmethod
    @asynccontextmanager
    async def _cpu_slot(cls):
        """申请共享 CPU 计算槽，并维护可公开展示的进程内负载计数。"""
        sem = cls._get_cpu_sem()
        acquired = False
        cls._cpu_waiting_tasks += 1
        try:
            await sem.acquire()
            acquired = True
            cls._cpu_waiting_tasks = max(0, cls._cpu_waiting_tasks - 1)
            cls._cpu_active_tasks += 1
            yield
        finally:
            if acquired:
                cls._cpu_active_tasks = max(0, cls._cpu_active_tasks - 1)
                sem.release()
            else:
                cls._cpu_waiting_tasks = max(0, cls._cpu_waiting_tasks - 1)

    @classmethod
    def _get_recommendation_sem(cls) -> asyncio.Semaphore:
        if cls._recommendation_sem is None:
            cls._recommendation_sem = PrioritySemaphore(
                _resolve_recommendation_sem_limit()
            )
        return cls._recommendation_sem

    def _selection_recommendations(
        self,
        selected_tags: list[str],
        show_nsfw: bool,
        scopes: frozenset[str],
        related_limit: int,
        artist_limit: int,
        artist_min_cooc: int,
    ) -> dict[str, Any]:
        """Compute one consistent recommendation snapshot in a single worker."""
        related = (
            self.get_related(
                selected_tags,
                set(selected_tags),
                related_limit,
                show_nsfw,
            )
            if 'related' in scopes
            else []
        )
        groups = (
            self.get_group_candidates(selected_tags, show_nsfw)
            if 'group' in scopes
            else []
        )
        artists = (
            self.search_artists_by_tags(
                selected_tags,
                limit=artist_limit,
                min_cooc=artist_min_cooc,
            )
            if 'artist' in scopes
            else []
        )
        artist_top_tags = (
            self.get_artist_top_tags(
                [result.artist for result in artists],
                show_nsfw=show_nsfw,
            )
            if artists
            else {}
        )
        return {
            'related': related,
            'groups': groups,
            'artists': artists,
            'artist_top_tags': artist_top_tags,
        }

    async def get_selection_recommendations_async(
        self,
        selected_tags: list[str],
        show_nsfw: bool,
        scopes: frozenset[str],
        related_limit: int = 50,
        artist_limit: int = 64,
        artist_min_cooc: int = 3,
    ) -> dict[str, Any]:
        """Run a UI recommendation snapshot outside the semantic-search queue."""
        queued_at = time.perf_counter()

        async def compute():
            record_ui_timing('recommendation_wait', (time.perf_counter() - queued_at) * 1000)
            with measure('recommendation_compute'):
                return await asyncio.to_thread(
                    self._selection_recommendations,
                    selected_tags,
                    show_nsfw,
                    scopes,
                    related_limit,
                    artist_limit,
                    artist_min_cooc,
                )

        return await run_in_slot(self._get_recommendation_sem(), compute, timeout=30.0)

    @classmethod
    def get_load_snapshot(cls) -> dict[str, int]:
        """返回当前进程的 CPU 计算任务负载快照。"""
        capacity = cls._cpu_sem_limit or _resolve_cpu_sem_limit()
        return {
            'active': cls._cpu_active_tasks,
            'waiting': cls._cpu_waiting_tasks,
            'capacity': capacity,
        }

    async def search_async(self, request: SearchRequest) -> SearchResponse:
        """search() 的并发安全异步封装：共享闸门串行化 + 线程池执行。

        所有异步入口（MCP / API / UI）都应改用本方法，而非各自
        asyncio.to_thread(self.search)，以共享同一个 CPU 并发闸门。
        计算等待上限为 120 秒；超时后线程仍持有槽位，直到计算结束。
        """
        return await run_in_slot(
            self._cpu_slot(), lambda: asyncio.to_thread(self.search, request), timeout=120.0,
        )

    async def get_related_async(
        self,
        seed_tags: list[str],
        exclude: set[str] | None = None,
        limit: int = 20,
        show_nsfw: bool = True,
        target_categories: set[str] | None = None,
    ) -> list:
        """get_related() 的异步封装，使用轻量推荐通道。"""
        return await run_in_slot(
            self._get_recommendation_sem(), lambda: asyncio.to_thread(
                self.get_related, seed_tags, exclude, limit, show_nsfw, target_categories,
            ),
        )

    async def search_artists_by_tags_async(
        self,
        tags: list[str],
        limit: int = 30,
        min_cooc: int = 5,
    ) -> list:
        """search_artists_by_tags() 的异步封装，使用轻量推荐通道。"""
        return await run_in_slot(
            self._get_recommendation_sem(), lambda: asyncio.to_thread(
                self.search_artists_by_tags, tags, limit, min_cooc,
            ),
        )

    def _apply_group_expand(self, final: dict[str, TagResult]) -> None:
        """expand 模式：提升同 group 标签的分数。"""
        BETA = 0.2
        TOP_N = 20

        sorted_items = sorted(final.values(), key=lambda r: r.final_score, reverse=True)
        top_n = min(TOP_N, len(sorted_items))
        anchor_results = sorted_items[:top_n]

        # 收集锚点结果所属的所有 group
        active_groups: set[str] = set()
        for r in anchor_results:
            groups = self._tag_to_groups.get(r.tag)
            if groups:
                active_groups.update(groups)

        if not active_groups:
            return

        # 预计算每个 group 的锚点最大分
        group_max_score: dict[str, float] = {}
        for g in active_groups:
            group_max_score[g] = max(
                (r.final_score for r in anchor_results
                 if g in self._tag_to_groups.get(r.tag, set())),
                default=0.0,
            )

        # 对所有候选应用 boost
        for r in final.values():
            groups = self._tag_to_groups.get(r.tag)
            if not groups:
                continue
            overlap = groups & active_groups
            if not overlap:
                continue
            best_group_score = max(group_max_score[g] for g in overlap)
            boost = 1.0 + BETA * best_group_score
            r.final_score = round(r.final_score * boost, 4)

    # ── 全量构建 ──────────────────────────────────────────────────────────

    def _build_full(self) -> None:
        self._set_startup_status('读取标签数据，准备全量构建…')
        print(f'[Engine] 全量读取 {self.csv_path} ...')
        raw_df         = self._read_csv_robust(self.csv_path)
        self.df        = self._preprocess_raw_df(raw_df)
        self.max_log_count = float(np.log1p(self.df['post_count'].max()))
        self._encode_all_and_save()

    def _encode_all_and_save(self) -> None:
        print('[Engine] 全量编码...')
        for name, attr, col in _LAYER_SPEC:
            self._set_startup_status(f'全量编码：{name} ({len(self.df):,} 条) …')
            texts = self.df[col].tolist()
            if col == 'name':  # 英文层：编码时将下划线替换为空格
                texts = [t.replace('_', ' ') for t in texts]
            setattr(self, attr, self._encode_texts(texts))
        self._save_cache()

    # ── 增量更新 ──────────────────────────────────────────────────────────

    def _smart_update(self) -> None:
        self._set_startup_status('检查增量变更…')
        print('[Engine] 检查增量变更...')
        t0 = time.time()

        raw_df = self._read_csv_robust(self.csv_path)
        new_df = self._preprocess_raw_df(raw_df)

        text_columns = ['cn_name', 'wiki', 'cn_core']
        metadata_columns = ['nsfw', 'category', 'post_count']

        def _sig(df: pd.DataFrame, iloc_idx: int, columns: list[str]) -> tuple:
            row = df.iloc[iloc_idx]
            return tuple(str(row.get(c, '')) for c in columns)

        cached_idx: dict[str, int] = {n: i for i, n in enumerate(self.df['name'])}
        new_idx:    dict[str, int] = {n: i for i, n in enumerate(new_df['name'])}

        added_names   = [n for n in new_idx if n not in cached_idx]
        deleted_names = [n for n in cached_idx if n not in new_idx]
        changed_names = [
            n for n in new_idx
            if n in cached_idx
            and _sig(new_df, new_idx[n], text_columns) != _sig(self.df, cached_idx[n], text_columns)
        ]
        metadata_changed_names = [
            n for n in new_idx
            if n in cached_idx
            and _sig(new_df, new_idx[n], metadata_columns) != _sig(self.df, cached_idx[n], metadata_columns)
        ]

        if not added_names and not deleted_names and not changed_names and not metadata_changed_names:
            print('[Engine] 数据已是最新，无需更新。')
            return

        print(f'[Engine] 变更 → 新增: {len(added_names)}  文本修改: {len(changed_names)}  元数据修改: {len(metadata_changed_names)}  删除: {len(deleted_names)}')
        self._set_startup_status('更新增量数据与向量…')

        if deleted_names:
            keep_mask = ~self.df['name'].isin(set(deleted_names))
            keep_pos  = [i for i, v in enumerate(keep_mask) if v]
            self.df = self.df[keep_mask].reset_index(drop=True)
            for _, attr, _ in _LAYER_SPEC:
                setattr(self, attr, getattr(self, attr)[keep_pos])
            cached_idx = {n: i for i, n in enumerate(self.df['name'])}

        if changed_names:
            changed_rows = new_df[new_df['name'].isin(set(changed_names))].reset_index(drop=True)
            _vecs = {}
            for _, attr, col in _LAYER_SPEC:
                texts = changed_rows[col].tolist()
                if col == 'name':  # 英文层：编码时将下划线替换为空格
                    texts = [t.replace('_', ' ') for t in texts]
                _vecs[attr] = self._encode_texts(texts)
            for j, name in enumerate(changed_rows['name']):
                ci = cached_idx[name]
                for _, attr, _ in _LAYER_SPEC:
                    getattr(self, attr)[ci] = _vecs[attr][j]
                for col in changed_rows.columns:
                    self.df.at[ci, col] = changed_rows.at[j, col]

        # 元数据变化不需要重新编码；删除行后使用重建过的索引。
        for name in metadata_changed_names:
            for col in metadata_columns:
                self.df.at[cached_idx[name], col] = new_df.iloc[new_idx[name]][col]

        if added_names:
            added_rows = new_df[new_df['name'].isin(set(added_names))].reset_index(drop=True)
            for _, attr, col in _LAYER_SPEC:
                texts = added_rows[col].tolist()
                if col == 'name':  # 英文层：编码时将下划线替换为空格
                    texts = [t.replace('_', ' ') for t in texts]
                vecs = self._encode_texts(texts)
                setattr(self, attr, torch.cat([getattr(self, attr), vecs], dim=0))
            self.df = pd.concat([self.df, added_rows], ignore_index=True)

        self.max_log_count = float(np.log1p(self.df['post_count'].max()))
        self._name_to_idx = {n: i for i, n in enumerate(self.df['name'])}
        self._rebuild_arrays_from_df()
        self._load_groups()
        self._normalize_embeddings()
        self._save_cache()
        print(f'[Engine] 增量更新完成，耗时 {time.time() - t0:.2f}s（共 {len(self.df)} 条）')

    # ── 缓存 I/O ──────────────────────────────────────────────────────────

    def _save_cache(self) -> None:
        self._set_startup_status('保存向量与元数据缓存…')
        self.paths.ensure_dir()
        st_save(
            {attr: getattr(self, attr).half() for _, attr, _ in _LAYER_SPEC},
            str(self.paths.embeddings),
        )
        save_cols = ['name', 'cn_name', 'cn_core', 'wiki', 'nsfw', 'category', 'post_count']
        self.df[save_cols].to_parquet(str(self.paths.metadata), index=False)

        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        with open(self.paths.meta_json, 'w', encoding='utf-8') as f:
            json.dump({
                'schema_version': SCHEMA_VERSION,
                'updated_at': current_time,
            }, f, ensure_ascii=False, indent=4)

        print(f'[Engine] 缓存保存完成（{len(self.df)} 条记录），生成时间: {current_time}')

    def _load_from_cache(self) -> None:
        t0 = time.time()
        emb_path = str(self.paths.embeddings)
        meta_path = str(self.paths.metadata)
        emb_size_mb = self.paths.embeddings.stat().st_size / 1024 / 1024
        meta_size_mb = self.paths.metadata.stat().st_size / 1024 / 1024

        # ── 步骤 1/3: embedding 文件（逐层加载以显示进度）─────────────────
        n_layers = len(_LAYER_SPEC)
        self._set_startup_status(f'加载向量 ({emb_size_mb:.0f} MB, {n_layers} 层) …')
        print(f'  [1/3] 加载 embedding ({emb_size_mb:.0f} MB, {n_layers} 层) ...')
        with safe_open(emb_path, framework="pt", device=self.device) as f:
            for i, (name, attr, _) in enumerate(_LAYER_SPEC, 1):
                self._set_startup_status(f'加载向量 ({emb_size_mb:.0f} MB)：{name} [{i}/{n_layers}] …')
                print(f'    [{i}/{n_layers}] {attr:12s} ...', end=' ', flush=True)
                _t = time.time()
                tensor = f.get_tensor(attr)
                setattr(self, attr, tensor.float())
                print(f'✓ {time.time() - _t:.1f}s')
        print(f'  [1/3] ✓ {time.time() - t0:.1f}s')

        # ── 步骤 2/3: 元数据 ──────────────────────────────────────────────
        self._set_startup_status(f'加载元数据 ({meta_size_mb:.0f} MB) …')
        print(f'  [2/3] 加载元数据 ({meta_size_mb:.0f} MB) ...', end=' ', flush=True)
        _t = time.time()
        self.df = pd.read_parquet(meta_path)
        print(f'✓ {time.time() - _t:.1f}s  ({len(self.df):,} 条)')

        # ── 步骤 3/3: 统计信息 ────────────────────────────────────────────
        self._set_startup_status('计算统计信息…')
        print(f'  [3/3] 计算统计信息 ...', end=' ', flush=True)
        _t = time.time()
        self.max_log_count = float(np.log1p(self.df['post_count'].max()))
        print(f'✓ {time.time() - _t:.1f}s')

        print(f'[Engine] 缓存加载完成 (总耗时 {time.time() - t0:.1f}s)')

    def _cached_schema_version(self) -> int:
        try:
            with open(self.paths.meta_json, 'r', encoding='utf-8') as f:
                return int(json.load(f).get('schema_version', 1))
        except Exception:
            return 0

    # ── 编码 & 预处理 ──────────────────────────────────────────────────────

    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        return self.model.encode(
            texts, batch_size=64, show_progress_bar=False, convert_to_tensor=True,
        ).float()

    def _load_model(self) -> None:
        if self.model is not None:
            return
        self._set_startup_status('加载语义模型…')
        print(f'[Engine] 加载模型 (path={self.model_path}, device={self.device})...')
        try:
            self.model = SentenceTransformer(self.model_path, device=self.device)
        except Exception as e:
            fallback = resolve_model_path()
            if fallback == self.model_path:
                raise
            print(f'[Engine] 模型加载失败，改用备用路径: {e}')
            self._set_startup_status('从备用路径加载语义模型…')
            self.model = SentenceTransformer(fallback, device=self.device)

    def _read_csv_robust(self, path: str) -> pd.DataFrame:
        for enc in ['utf-8', 'gbk', 'gb18030']:
            try:
                return pd.read_csv(path, dtype=str, encoding=enc).fillna('')
            except UnicodeDecodeError:
                continue
        raise ValueError('CSV 读取失败，请检查编码')

    def _preprocess_raw_df(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.dropna(subset=['name'], inplace=True)
        df = df[df['name'].str.strip() != '']
        for col in ['cn_name', 'category', 'wiki', 'nsfw']:
            if col not in df.columns:
                df[col] = ''
        df['category']   = df['category'].fillna('0')
        df['nsfw']       = df['nsfw'].fillna('0')
        for char in ['，', '|', '、']:
            df['cn_name'] = df['cn_name'].str.replace(char, ',', regex=False)
        if 'post_count' not in df.columns:
            df['post_count'] = 0
        df['post_count'] = pd.to_numeric(df['post_count'], errors='coerce').fillna(0)
        df['cn_name']    = df['cn_name'].fillna('')
        df['wiki']       = df['wiki'].fillna('')
        df['cn_core']    = df['cn_name'].str.split(',', n=1).str[0].str.strip().fillna('')
        df.drop_duplicates(subset=['name'], inplace=True)
        df.reset_index(drop=True, inplace=True)
        return df

    def _setup_jieba_from_memory(self) -> None:
        if self.df is None:
            return
        unique_words: set[str] = set()
        for text in self.df['cn_name'].dropna().astype(str):
            for part in text.replace(',', ' ').split():
                part = part.strip()
                if len(part) > 1:
                    unique_words.add(part)
        for word in unique_words:
            jieba.add_word(word, 2000)

    def _detect_intent(self, query: str) -> dict[str, float]:
        """
        根据查询词特征返回各视图的语义分系数。
        系数 > 1 表示加权，< 1 表示降权。
        """
        stripped = query.replace(' ', '')
        cn_chars = sum(1 for c in stripped if '\u4e00' <= c <= '\u9fff')
        en_chars = sum(1 for c in stripped if c.isascii() and c.isalpha())
        total    = max(len(stripped), 1)
        is_long  = len(query) > 8
        is_cn    = cn_chars / total > 0.5
        is_en    = en_chars / total > 0.5

        if is_long and is_cn:
            return {'英文': 0.8, '中文核心词': 0.9, '中文扩展词': 1.1, '释义': 1.4}
        if is_long and is_en:
            return {'英文': 1.0, '中文核心词': 0.8, '中文扩展词': 0.9, '释义': 1.3}
        if is_cn:
            return {'英文': 0.8, '中文核心词': 1.3, '中文扩展词': 1.1, '释义': 0.6}
        if is_en:
            return {'英文': 1.3, '中文核心词': 1.0, '中文扩展词': 0.8, '释义': 0.6}
        return {'英文': 1.0, '中文核心词': 1.0, '中文扩展词': 1.0, '释义': 1.0}

    # ── 英文分词辅助 ──────────────────────────────────────────────────────

    _EN_MAX_COMPOUND = 4  # 复合标签最大单词数

    def _tokenize_en_chunk(self, chunk: str) -> list[str]:
        """对一段英文文本做分词：清洗 → 按空格切分 → 过滤停用词/纯数 → 变体规范化 → 合并已知复合标签。

        变体规范化指：未直接命中 tag_set 的 token 尝试 `连字符→下划线` /
        复数还原（s/es/ies→y），仅在变体落在 tag_set 才采用。
        """
        cleaned = re.sub(r'[,()\[\]{}:]', ' ', chunk)
        raw = [p for p in cleaned.split() if p]
        tag_set = self._name_to_idx
        tokens: list[str] = []
        for part in raw:
            low = part.lower()
            # 已知标签直接保留（如用户输入了带下划线的 tag 名）
            if low in tag_set:
                tokens.append(low)
                continue
            if low in STOP_WORDS:
                continue
            # 连字符/复数变体探测（仅当变体落在 tag_set 才采用）
            variant = self._resolve_tag_variant(low)
            if variant:
                tokens.append(variant)
                continue
            if part.isdigit():      # 仅过滤纯数字，保留 3d/2b 等含数字的词
                continue
            tokens.append(low)
        if not tokens:
            return []
        return self._merge_compound_english(tokens)

    def _resolve_tag_variant(self, low: str) -> str | None:
        """对未直接命中 tag_set 的英文 token 探测常见变体。

        覆盖：连字符→下划线（cat-ears → cat_ears）、复数→单数
        （cats → cat / dresses → dress / bunnies → bunny）。
        仅在变体落在 _name_to_idx 中才返回，避免 'glass'→'glas' 之类误伤。

        Returns:
            命中的 tag 名；都不命中返回 None。
        """
        tag_set = self._name_to_idx
        if not tag_set:
            return None

        # 连字符直接换成下划线若直接命中 tag 则优先返回
        bases = [low]
        if '-' in low:
            hyphen_normalized = low.replace('-', '_')
            if hyphen_normalized in tag_set:
                return hyphen_normalized
            bases.append(hyphen_normalized)

        for base in bases:
            for v in singular_forms(base):
                if v in tag_set:
                    return v
        return None

    def _merge_compound_english(self, tokens: list[str]) -> list[str]:
        """将相邻英文单词合并为已知的 Danbooru 下划线复合标签。

        贪心最长匹配：优先 4-gram，依次递减到 bigram，匹配到即消耗。
        例: ['beam', 'rifle', 'scope'] → 如果 'beam_rifle' 是标签则合并，
             否则保留原样。
        """
        tag_set = self._name_to_idx
        if not tag_set or len(tokens) < 2:
            return tokens

        result: list[str] = []
        i = 0
        max_w = min(self._EN_MAX_COMPOUND, len(tokens))
        while i < len(tokens):
            merged = False
            for w in range(max_w, 1, -1):          # 4, 3, 2
                if i + w > len(tokens):
                    continue
                candidate = '_'.join(tokens[i:i + w])
                if candidate in tag_set:
                    result.append(candidate)
                    i += w
                    merged = True
                    break
            if not merged:
                result.append(tokens[i])
                i += 1
        return result

    # ── 查询切分 ──────────────────────────────────────────────────────────

    def _smart_split(self, text: str) -> tuple[list[str], list[str]]:
        """将查询文本拆分为关键词列表，同时返回从句级片段。

        先把文本切成交替的 CN-region（含 CJK 字符）与 EN-region（无 CJK）；
        中英文用各自的规则处理：

        1. CN-region 按空格/CJK 标点切出"子句"（segments），中文自然语句里
           这些符号是显式概念边界。子句的 token 切分策略由"整句是否含任何
           分隔符"决定：
           - 整句无任何分隔符 → 视作自然句，jieba 切分；
           - 整句有分隔符 → 用户已标边界，每个短纯 CJK 子句原子保留，
             超过 _ATOMIC_CJK_MAX_LEN 才走 jieba。
        2. EN-region 仅走 _tokenize_en_chunk（停用词过滤 + 复合词合并），
           不产出 segments——英文里空格是词内分隔而非概念边界。

        Returns:
            (tokens, segments):
            - tokens: 处理后的关键词列表
            - segments: CN-region 切出的子句片段；纯英文查询为空列表
        """
        user_pieces = [s.strip() for s in re.split(r'[\s\n\r，、；。]+', text) if s.strip()]
        if not user_pieces:
            return [], []
        has_boundary = len(user_pieces) > 1   # 整句是否含任何用户标注的概念边界

        tokens: list[str] = []
        segments: list[str] = []

        # 把文本切成交替的 CN-region 与 EN-region。
        # CN-region 允许内部以空格/CJK 标点连接相邻 CJK 块。
        cjk_region = r'[一-龥]+(?:[\s\n\r，、；。]+[一-龥]+)*'
        parts = re.split(f'({cjk_region})', text)

        for part in parts:
            if not part.strip():
                continue

            if re.search(r'[一-龥]', part):
                # CN region：产出子句 + tokens
                cn_segs = [s.strip() for s in re.split(r'[\s\n\r，、；。]+', part) if s.strip()]
                for seg in cn_segs:
                    segments.append(seg)
                    if has_boundary and re.match(r'^[一-龥]+$', seg) and len(seg) <= _ATOMIC_CJK_MAX_LEN:
                        tokens.append(seg)              # 短 → 原子概念
                    else:
                        for chunk in re.split(r'([一-龥]+)', seg):
                            if not chunk.strip():
                                continue
                            if re.match(r'[一-龥]+', chunk):
                                tokens.extend(jieba.cut(chunk))
                            else:
                                tokens.extend(self._tokenize_en_chunk(chunk))
            else:
                # EN region：仅 tokenize，不产出子句
                tokens.extend(self._tokenize_en_chunk(part))

        return tokens, segments

    # ── 关联推荐 ──────────────────────────────────────────────────────────

    def get_related(
            self,
            seed_tags: list[str],
            exclude: set[str] | None = None,
            limit: int = 20,
            show_nsfw: bool = True,
            target_categories: set[str] | None = None,
    ) -> list:
        from .models import RelatedTag
        import math

        cooc_csr = getattr(self, '_cooc_csr', None)
        legacy_cooc = getattr(self, 'cooc', None)
        if (cooc_csr is None and not legacy_cooc) or not seed_tags:
            return []
        exclude = exclude or set()

        related_key = (
            tuple(sorted(seed_tags)), tuple(sorted(exclude)), limit, show_nsfw,
            tuple(sorted(target_categories)) if target_categories is not None else None,
        )
        cached = self._related_cache.get(related_key)
        if cached is not None:
            return cached

        # 估算语料库总大小 N，取数据集中发帖量的最大值，并设置合理下限
        max_post = (
            int(self._arr_post_count.max())
            if self._arr_post_count is not None and len(self._arr_post_count) > 0
            else int(self.df['post_count'].max())
        )
        total_posts = float(max(max_post, 7000000.0))

        name_to_idx = self._name_to_idx
        arr_post_count = self._arr_post_count
        results: list = []

        if cooc_csr is not None:
            exclude_idxs = {name_to_idx[t] for t in exclude if t in name_to_idx}
            npmi_scores_idx: dict[int, float] = {}
            total_cooc_idx: dict[int, int] = {}
            tag_sources_idx: dict[int, list[str]] = {}

            indptr = cooc_csr.indptr
            dst_idx = cooc_csr.dst_idx
            counts_arr = cooc_csr.counts

            for seed in seed_tags:
                seed_idx = name_to_idx.get(seed)
                if seed_idx is None:
                    continue
                start = int(indptr[seed_idx])
                end = int(indptr[seed_idx + 1])
                if start == end:
                    continue

                seed_count = float(arr_post_count[seed_idx] or 1)
                nbrs = dst_idx[start:end]
                cnts = counts_arr[start:end]

                nbr_post = arr_post_count[nbrs].astype(np.float64)
                nbr_post[nbr_post == 0] = 1.0
                cooc_vals = np.minimum(np.minimum(cnts.astype(np.float64), seed_count), nbr_post)
                numerator = (cooc_vals * total_posts) / (seed_count * nbr_post)
                valid_mask = (nbrs != seed_idx) & (cooc_vals > 0.0) & (numerator > 1.0)
                if not np.any(valid_mask):
                    continue

                v_nbrs = nbrs[valid_mask]
                v_cnts = cnts[valid_mask]
                v_cooc = cooc_vals[valid_mask]
                v_num = numerator[valid_mask]
                p_a_b = v_cooc / total_posts
                v_npmi = np.ones(len(v_nbrs), dtype=np.float64)
                lt_one = p_a_b < 1.0
                if np.any(lt_one):
                    v_npmi[lt_one] = np.log(v_num[lt_one]) / -np.log(p_a_b[lt_one])

                for n_idx, n_cnt, n_score in zip(v_nbrs.tolist(), v_cnts.tolist(), v_npmi.tolist()):
                    if n_idx in exclude_idxs:
                        continue
                    npmi_scores_idx[n_idx] = npmi_scores_idx.get(n_idx, 0.0) + n_score
                    total_cooc_idx[n_idx] = total_cooc_idx.get(n_idx, 0) + n_cnt
                    tag_sources_idx.setdefault(n_idx, []).append(seed)

            if not npmi_scores_idx:
                return []

            max_score = max(npmi_scores_idx.values())
            sorted_idx_candidates = sorted(
                npmi_scores_idx.items(), key=lambda x: x[1], reverse=True,
            )

            for idx, raw_score in sorted_idx_candidates:
                if len(results) >= limit:
                    break
                nsfw = self._arr_nsfw[idx]
                if nsfw == '1' and not show_nsfw:
                    continue
                cat = CAT_MAP.get(self._arr_category[idx], 'Other')
                if target_categories is not None and cat not in target_categories:
                    continue
                results.append(RelatedTag(
                    tag=str(self._arr_name[idx]),
                    cn_name=str(self._arr_cn_name[idx]),
                    category=cat,
                    nsfw=nsfw,
                    cooc_count=total_cooc_idx.get(idx, 0),
                    cooc_score=round(raw_score / max_score, 4),
                    sources=tag_sources_idx.get(idx, []),
                    post_count=int(self._arr_post_count[idx]),
                    wiki=str(self._arr_wiki[idx]) if self._arr_wiki is not None else '',
                ))
        else:
            npmi_scores: dict[str, float] = {}
            total_cooc: dict[str, int] = {}
            tag_sources: dict[str, list[str]] = {}

            for seed in seed_tags:
                if seed not in name_to_idx:
                    continue

                seed_count = float(arr_post_count[name_to_idx[seed]] or 1)

                for neighbor, cnt in legacy_cooc.get(seed, []):
                    if neighbor in exclude or neighbor == seed:
                        continue
                    if neighbor not in name_to_idx:
                        continue

                    neighbor_count = float(arr_post_count[name_to_idx[neighbor]] or 1)

                    cooc = min(float(cnt), seed_count, neighbor_count)
                    if cooc <= 0:
                        continue

                    numerator = (cooc * total_posts) / (seed_count * neighbor_count)
                    if numerator <= 1.0:
                        continue

                    pmi = math.log(numerator)
                    p_a_b = cooc / total_posts
                    if p_a_b >= 1.0:
                        npmi = 1.0
                    else:
                        npmi = pmi / -math.log(p_a_b)

                    npmi_scores[neighbor] = npmi_scores.get(neighbor, 0.0) + npmi
                    total_cooc[neighbor] = total_cooc.get(neighbor, 0) + cnt
                    tag_sources.setdefault(neighbor, []).append(seed)

            if not npmi_scores:
                return []

            max_score = max(npmi_scores.values())
            sorted_candidates = sorted(npmi_scores.items(), key=lambda x: x[1], reverse=True)

            for tag_name, raw_score in sorted_candidates:
                if len(results) >= limit:
                    break
                idx = name_to_idx[tag_name]
                nsfw = self._arr_nsfw[idx]
                if nsfw == '1' and not show_nsfw:
                    continue
                cat = CAT_MAP.get(self._arr_category[idx], 'Other')
                if target_categories is not None and cat not in target_categories:
                    continue
                results.append(RelatedTag(
                    tag=tag_name,
                    cn_name=str(self._arr_cn_name[idx]),
                    category=cat,
                    nsfw=nsfw,
                    cooc_count=total_cooc.get(tag_name, 0),
                    cooc_score=round(raw_score / max_score, 4),
                    sources=tag_sources.get(tag_name, []),
                    post_count=int(self._arr_post_count[idx]),
                    wiki=str(self._arr_wiki[idx]) if self._arr_wiki is not None else '',
                ))

        self._related_cache.put(related_key, results)
        return results

    def get_group_candidates(
            self,
            selected_tags: list[str],
            show_nsfw: bool = True,
    ) -> list[dict]:
        """根据已选标签，返回候选 Group 及其成员标签。"""
        if not self._tag_to_groups or not selected_tags:
            return []

        group_sources: dict[str, list[str]] = {}
        for tag_name in selected_tags:
            groups = self._tag_to_groups.get(tag_name)
            if groups:
                for g in groups:
                    group_sources.setdefault(g, []).append(tag_name)

        if not group_sources:
            return []

        selected_set = set(selected_tags)
        sorted_groups = sorted(group_sources.items(), key=lambda x: -len(x[1]))

        results = []
        for group_name, sources in sorted_groups:
            member_idxs = self._group_to_tags_idx.get(group_name)
            if member_idxs is None:
                continue

            tags = []
            for idx in member_idxs:
                tag_name = str(self._arr_name[idx])
                if tag_name in selected_set:
                    continue
                nsfw = self._arr_nsfw[idx]
                if nsfw == '1' and not show_nsfw:
                    continue
                cat = CAT_MAP.get(self._arr_category[idx], 'Other')
                tags.append({
                    'tag': tag_name,
                    'cn_name': str(self._arr_cn_name[idx]),
                    'category': cat,
                    'nsfw': nsfw,
                    'post_count': int(self._arr_post_count[idx]),
                    'wiki': str(self._arr_wiki[idx]) if self._arr_wiki is not None else '',
                })

            tags.sort(key=lambda x: -x['post_count'])
            cn_name = self._group_cn_names.get(group_name, group_name)
            results.append({
                'group': group_name,
                'group_cn_name': cn_name,
                'hit_count': len(sources),
                'sources': sources,
                'tags': tags,
            })

        return results

    # ── 画师查找 ──────────────────────────────────────────────────────────

    def _artist_vocab(self) -> dict[str, Any]:
        artist_to_idx = getattr(self, '_artist_to_idx', None)
        if artist_to_idx:
            return artist_to_idx
        return getattr(self, '_artist_top_tags', {})

    def _get_artist_post_count(self, artist: str) -> int:
        artist_to_idx = getattr(self, '_artist_to_idx', None)
        post_counts = getattr(self, '_artist_post_counts', None)
        if artist_to_idx and post_counts is not None:
            a_idx = artist_to_idx.get(artist)
            if a_idx is not None:
                return int(post_counts[a_idx])
        return int(getattr(self, '_artist_post_count', {}).get(artist, 0))

    def search_artists_by_tags(
        self,
        tags: list[str],
        limit: int = 30,
        min_cooc: int = 5,
    ) -> list:
        """按标签查找画师：聚合多个标签的 NPMI 得分，返回排名靠前的画师。"""
        from .models import ArtistResult

        ta_csr = getattr(self, '_tag_artist_csr', None)
        legacy_index = getattr(self, '_tag_artist_index', None)
        if (ta_csr is None and not legacy_index) or not tags:
            return []

        if ta_csr is not None:
            artist_scores_idx: dict[int, float] = {}
            artist_cooc_idx: dict[int, int] = {}
            artist_sources_idx: dict[int, list[str]] = {}
            artist_hits_idx: dict[int, int] = {}

            indptr = ta_csr.indptr
            a_idx_arr = ta_csr.artist_idx
            npmi_arr = ta_csr.npmi
            cooc_arr = ta_csr.cooc
            name_to_idx = self._name_to_idx

            for tag in tags:
                tag = tag.strip().lower()
                if not tag:
                    continue
                t_idx = name_to_idx.get(tag)
                if t_idx is None:
                    continue
                start = int(indptr[t_idx])
                end = int(indptr[t_idx + 1])
                if start == end:
                    continue

                seg_cooc = cooc_arr[start:end]
                mask = seg_cooc >= min_cooc
                if not np.any(mask):
                    continue
                seg_a = a_idx_arr[start:end][mask]
                seg_npmi = npmi_arr[start:end][mask]
                seg_c = seg_cooc[mask]
                for a_idx, npmi_val, c_val in zip(seg_a.tolist(), seg_npmi.tolist(), seg_c.tolist()):
                    artist_scores_idx[a_idx] = artist_scores_idx.get(a_idx, 0.0) + npmi_val
                    artist_cooc_idx[a_idx] = artist_cooc_idx.get(a_idx, 0) + c_val
                    artist_sources_idx.setdefault(a_idx, []).append(tag)
                    artist_hits_idx[a_idx] = artist_hits_idx.get(a_idx, 0) + 1

            if not artist_scores_idx:
                return []

            artist_names = self._artist_names
            post_counts = self._artist_post_counts
            scored = []
            for a_idx, raw_score in artist_scores_idx.items():
                hits = artist_hits_idx[a_idx]
                hit_bonus = 1.0 + 0.3 * (hits - 1)
                scored.append((
                    str(artist_names[a_idx]),
                    raw_score * hit_bonus,
                    artist_cooc_idx[a_idx],
                    int(post_counts[a_idx]),
                    artist_sources_idx[a_idx],
                    hits,
                ))
        else:
            artist_scores: dict[str, float] = {}
            artist_cooc: dict[str, int] = {}
            artist_post_count: dict[str, int] = {}
            artist_sources: dict[str, list[str]] = {}
            artist_hits: dict[str, int] = {}

            for tag in tags:
                tag = tag.strip().lower()
                if not tag or tag not in legacy_index:
                    continue
                for artist, npmi, cooc, post_count in legacy_index[tag]:
                    if cooc < min_cooc:
                        continue
                    artist_scores[artist] = artist_scores.get(artist, 0.0) + npmi
                    artist_cooc[artist] = artist_cooc.get(artist, 0) + cooc
                    artist_post_count[artist] = max(artist_post_count.get(artist, 0), post_count)
                    artist_sources.setdefault(artist, []).append(tag)
                    artist_hits[artist] = artist_hits.get(artist, 0) + 1

            if not artist_scores:
                return []

            scored = []
            for artist, raw_score in artist_scores.items():
                hit_bonus = 1.0 + 0.3 * (artist_hits[artist] - 1)
                final_score = raw_score * hit_bonus
                scored.append((
                    artist, final_score, artist_cooc[artist],
                    artist_post_count[artist], artist_sources[artist],
                    artist_hits[artist],
                ))

        scored.sort(key=lambda x: -x[1])
        results = []
        for artist, score, cooc, post_count, sources, hits in scored[:limit]:
            results.append(ArtistResult(
                artist=artist,
                score=round(score, 4),
                cooc_count=cooc,
                post_count=post_count,
                sources=sources,
                hit_count=hits,
            ))
        return results

    def _artist_top_tag_rows(self, artist: str, top_n: int, show_nsfw: bool) -> list[dict[str, str]]:
        rows = []
        at_csr = getattr(self, '_artist_tag_csr', None)
        artist_to_idx = getattr(self, '_artist_to_idx', None)
        if at_csr is not None and artist_to_idx:
            a_idx = artist_to_idx.get(artist)
            if a_idx is None:
                return rows
            start = int(at_csr.indptr[a_idx])
            end = int(at_csr.indptr[a_idx + 1])
            for idx in at_csr.tag_idx[start:end].tolist():
                if len(rows) >= top_n:
                    break
                if not show_nsfw and self._arr_nsfw is not None and self._arr_nsfw[idx] == '1':
                    continue
                cn_name = ""
                if self._arr_cn_name is not None:
                    cn_name = str(self._arr_cn_name[idx]).split(',', 1)[0].strip()
                rows.append({"tag": str(self._arr_name[idx]), "cn_name": cn_name})
            return rows

        for tag, _, _ in getattr(self, '_artist_top_tags', {}).get(artist, []):
            if len(rows) >= top_n:
                break
            idx = self._name_to_idx.get(tag)
            cn_name = ""
            if idx is not None:
                if not show_nsfw and self._arr_nsfw is not None and self._arr_nsfw[idx] == '1':
                    continue
                if self._arr_cn_name is not None:
                    cn_name = str(self._arr_cn_name[idx]).split(',', 1)[0].strip()
            rows.append({"tag": tag, "cn_name": cn_name})
        return rows

    def get_artist_top_tags(self, artist_names: list[str], top_n: int = 10,
                            show_nsfw: bool = True) -> dict[str, list[str]]:
        result = {}
        for artist in artist_names:
            rows = self._artist_top_tag_rows(artist, top_n, show_nsfw)
            result[artist] = [
                f"{row['tag']} ({row['cn_name']})" if row['cn_name'] else row['tag']
                for row in rows
            ]
        return result

    @cached_property
    def _tag_name_index(self) -> NameIndex:
        return NameIndex(self._name_to_idx)

    @cached_property
    def _artist_name_index(self) -> NameIndex:
        return NameIndex(self._artist_vocab())

    def search_artist_rows(
        self, query: str, limit: int = 20, show_nsfw: bool = True,
    ) -> list[TagResult]:
        """Return up to three artist rows ranked by compact-name similarity."""
        compact_query = compact_name(normalize_danbooru_name(query))
        if not compact_query:
            return []

        ranked_matches = [
            (similarity, self._get_artist_post_count(artist), artist)
            for artist, similarity in self._artist_name_index.compact_similarities(
                compact_query, _ARTIST_FUZZY_CUTOFF,
            )
        ]

        ranked_matches.sort(key=lambda item: (-item[0], -item[1], item[2]))
        max_results = max(0, min(int(limit), _ARTIST_SEARCH_MAX_RESULTS))

        matches: list[TagResult] = []
        for similarity, post_count, artist in ranked_matches[:max_results]:
            top_tags = self.get_artist_top_tags(
                [artist], top_n=10, show_nsfw=show_nsfw,
            ).get(artist, [])
            score = round(similarity, 4)
            matches.append(TagResult(
                tag=artist,
                cn_name="画师标签",
                category="Artist",
                nsfw="0",
                final_score=score,
                semantic_score=score,
                count=post_count,
                source=query,
                layer="artist",
                wiki="",
                artist_top_tags=top_tags,
            ))

        return matches

    def resolve_artist_name(self, artist_name: str) -> dict[str, Any]:
        """Resolve a user-entered artist name to the artist co-occurrence index."""
        artists = self._artist_vocab()
        normalized = normalize_danbooru_name(artist_name)

        if artist_name in artists:
            return {
                "artist": artist_name,
                "matched_by": "exact",
                "candidates": [],
            }

        if normalized in artists:
            return {
                "artist": normalized,
                "matched_by": "normalized_exact",
                "candidates": [],
            }

        compact_matches = self._artist_name_index.compact_names.get(compact_name(artist_name), [])
        if len(compact_matches) == 1:
            return {
                "artist": compact_matches[0],
                "matched_by": "compact_exact",
                "candidates": [],
            }
        if len(compact_matches) > 1:
            return {
                "artist": None,
                "matched_by": "ambiguous_compact",
                "candidates": sorted(compact_matches)[:10],
            }

        close = self._artist_name_index.close_matches(normalized, _ARTIST_FUZZY_CUTOFF)
        if len(close) == 1:
            return {
                "artist": close[0],
                "matched_by": "fuzzy",
                "candidates": close,
            }
        return {
            "artist": None,
            "matched_by": "not_found",
            "candidates": close,
        }

    def resolve_tag_name(self, tag_name: str) -> dict[str, Any]:
        """Resolve a user-entered tag name to the canonical tag index without semantic search."""
        tags = self._name_to_idx
        normalized = normalize_danbooru_name(tag_name)

        if tag_name in tags:
            return {
                "tag": tag_name,
                "matched_by": "exact",
                "candidates": [],
            }

        if normalized in tags:
            return {
                "tag": normalized,
                "matched_by": "normalized_exact",
                "candidates": [],
            }

        # 官方 Alias 是确定性名称替换，优先于复数、紧凑拼写与模糊纠错。
        alias = self._tag_aliases.get(normalized)
        if alias is not None:
            target = alias.consequent_name
            if alias.target_in_tag_db and target in tags:
                return {
                    "tag": target,
                    "matched_by": "alias",
                    "candidates": [],
                    "alias_from": normalized,
                    "alias_target": target,
                }
            return {
                "tag": None,
                "matched_by": "alias_target_missing",
                "candidates": [target],
                "alias_from": normalized,
                "alias_target": target,
            }

        plural = f"{normalized}s"
        if plural in tags:
            return {
                "tag": plural,
                "matched_by": "plural_exact",
                "candidates": [],
            }
        for singular in singular_forms(normalized):
            if singular in tags:
                return {
                    "tag": singular,
                    "matched_by": "singular_exact",
                    "candidates": [],
                }

        compact_matches = self._tag_name_index.compact_names.get(compact_name(tag_name), [])
        if len(compact_matches) == 1:
            return {
                "tag": compact_matches[0],
                "matched_by": "compact_exact",
                "candidates": [],
            }
        if len(compact_matches) > 1:
            return {
                "tag": None,
                "matched_by": "ambiguous_compact",
                "candidates": sorted(compact_matches)[:10],
            }

        close = self._tag_name_index.close_matches(normalized, 0.78)
        if len(close) == 1:
            return {
                "tag": close[0],
                "matched_by": "fuzzy",
                "candidates": close,
            }
        return {
            "tag": None,
            "matched_by": "not_found",
            "candidates": close,
        }

    def get_tag_workspace_metadata(self, tag_name: str) -> dict[str, Any] | None:
        """Return stable local metadata used by Prompt import and workspace grouping."""
        if tag_name not in self._name_to_idx:
            return None
        idx = self._name_to_idx[tag_name]
        return {
            "tag": tag_name,
            "cn_name": str(self._arr_cn_name[idx]) if self._arr_cn_name is not None else "",
            "category": CAT_MAP.get(
                str(self._arr_category[idx]) if self._arr_category is not None else "",
                "Other",
            ),
            "nsfw": str(self._arr_nsfw[idx]) if self._arr_nsfw is not None else "0",
            "groups": sorted(self._tag_to_groups.get(tag_name, set())),
        }

    def get_tag_text(self, tag: str) -> tuple[str, str]:
        idx = self._name_to_idx.get(tag)
        if idx is None:
            return '', ''
        cn = str(self._arr_cn_name[idx] or '') if self._arr_cn_name is not None else ''
        wiki = str(self._arr_wiki[idx] or '') if self._arr_wiki is not None else ''
        return cn, wiki

    def get_artist_profile(self, artist_name: str, top_n: int = 20,
                           show_nsfw: bool = True) -> dict[str, Any]:
        """Return a resolved artist and their common co-occurring tags."""
        resolved = self.resolve_artist_name(artist_name)
        artist = resolved["artist"]
        if not artist:
            return {
                "error": "artist_not_found",
                "input": artist_name,
                "matched_by": resolved["matched_by"],
                "candidates": resolved["candidates"],
                "message": (
                    "未在画师共现库中找到唯一画师；这不代表 Danbooru 标签不存在，"
                    "也不应使用 search_tags 验证画师名。"
                ),
            }

        top_tags = self._artist_top_tag_rows(artist, top_n, show_nsfw)
        return {
            "artist": artist,
            "input": artist_name,
            "matched_by": resolved["matched_by"],
            "post_count": self._get_artist_post_count(artist),
            "top_tags": top_tags,
            "note": (
                "这些是该画师作品中常共现的标签，可作为风格参考；"
                "不是对画风的完整语义描述。"
            ),
        }

    # ── 共现数据加载 ──────────────────────────────────────────────────────

    def _load_cooc(self) -> None:
        csv_path     = Path(self.cooc_file)
        parquet_path = csv_path.with_suffix('.parquet')

        if parquet_path.is_file() and (
            not csv_path.is_file()
            or parquet_path.stat().st_mtime >= csv_path.stat().st_mtime
        ):
            read_path  = parquet_path
            is_parquet = True
        elif csv_path.is_file():
            read_path  = csv_path
            is_parquet = False
        else:
            print(f'[Engine] 未找到共现表 ({self.cooc_file})，关联推荐功能不可用。')
            return

        print(f'[Engine] 加载共现表 ({read_path.name})...')
        t0 = time.time()
        try:
            if is_parquet:
                df = pd.read_parquet(str(read_path))
            else:
                df = self._read_csv_robust(str(read_path))
                df['count'] = pd.to_numeric(df['count'], errors='coerce').fillna(0).astype(int)
                df.to_parquet(str(parquet_path), index=False)
                print(f'[Engine] 已将共现表缓存为 {parquet_path.name}，下次启动将直接加载。')

            name_to_idx = self._name_to_idx
            if not name_to_idx and self.df is not None:
                name_to_idx = {n: i for i, n in enumerate(self.df['name'])}
                self._name_to_idx = name_to_idx

            a_mapped = df['tag_a'].astype(str).map(name_to_idx)
            b_mapped = df['tag_b'].astype(str).map(name_to_idx)
            valid = a_mapped.notna() & b_mapped.notna()

            tag_a_idx = a_mapped[valid].to_numpy(dtype=np.int32)
            tag_b_idx = b_mapped[valid].to_numpy(dtype=np.int32)
            counts = df.loc[valid, 'count'].to_numpy(dtype=np.int32)
            del df, a_mapped, b_mapped, valid

            src = np.concatenate([tag_a_idx, tag_b_idx])
            dst = np.concatenate([tag_b_idx, tag_a_idx])
            cnt = np.concatenate([counts, counts])
            del tag_a_idx, tag_b_idx, counts

            sort_idx = np.lexsort((-cnt, src))
            src = src[sort_idx]
            dst = dst[sort_idx]
            cnt = cnt[sort_idx]
            del sort_idx

            num_tags = len(name_to_idx)
            row_counts = np.bincount(src, minlength=num_tags)
            indptr = np.empty(num_tags + 1, dtype=np.int32)
            indptr[0] = 0
            np.cumsum(row_counts, out=indptr[1:])
            active_tags = int(np.count_nonzero(row_counts))
            del src, row_counts

            self._cooc_csr = _CoocCSR(indptr=indptr, dst_idx=dst, counts=cnt)
            self.cooc = {}
            print(
                f'[Engine] 共现表加载完成 (CSR)，{active_tags:,} 个 tag，'
                f'{len(dst):,} 条有向边，耗时 {time.time() - t0:.2f}s'
            )
        except Exception as e:
            print(f'[Engine] 共现表加载失败: {e}')

    def _load_tag_artist_cooc(self) -> None:
        """加载标签-画师共现数据（tag_artist_cooc.parquet），以双 CSR 紧凑存储。"""
        path = Path(self.tag_artist_file)
        if not path.is_file():
            print(f'[Engine] 未找到标签-画师共现表 ({self.tag_artist_file})，画师查找功能不可用。')
            return

        print(f'[Engine] 加载标签-画师共现表 ({path.name})...')
        t0 = time.time()
        try:
            df = pd.read_parquet(str(path))
            name_to_idx = self._name_to_idx
            if not name_to_idx and self.df is not None:
                name_to_idx = {n: i for i, n in enumerate(self.df['name'])}
                self._name_to_idx = name_to_idx

            total_posts = float(max(self.df['post_count'].max(), 7_000_000))
            tag_post_count = dict(zip(self.df['name'], self.df['post_count']))
            tags = df['tag'].astype(str)
            artists = df['artist'].astype(str)
            tag_idx_mapped = tags.map(name_to_idx)
            tag_counts = tags.map(tag_post_count).to_numpy(dtype=np.float64)
            artist_counts = df['artist_post_count'].to_numpy(dtype=np.int64)
            counts = df['cooc_count'].to_numpy(dtype=np.int64)
            capped = np.minimum(np.minimum(tag_counts, artist_counts), counts)
            rows = np.flatnonzero((capped > 0) & tag_idx_mapped.notna().to_numpy())
            numerator = capped[rows] * total_posts / (tag_counts[rows] * artist_counts[rows])
            positive = numerator > 1
            rows = rows[positive]
            probability = capped[rows] / total_posts
            scores = np.ones(len(rows), dtype=np.float64)
            below_one = probability < 1
            scores[below_one] = np.log(numerator[positive][below_one]) / -np.log(probability[below_one])

            valid_tag_idxs = tag_idx_mapped.to_numpy()[rows].astype(np.int32)
            valid_artists = artists.to_numpy()[rows]
            cooc_arr = counts[rows].astype(np.int32)
            artist_pc_arr = artist_counts[rows].astype(np.int32)
            skipped = len(df) - len(rows)
            del df, tags, artists, tag_idx_mapped, tag_counts, artist_counts, counts, capped, numerator, positive, probability, below_one, rows

            artist_codes, unique_artists = pd.factorize(valid_artists, sort=False)
            artist_codes = artist_codes.astype(np.int32)
            num_artists = len(unique_artists)
            artist_names_arr = np.asarray(unique_artists, dtype=object)
            artist_to_idx = {name: i for i, name in enumerate(unique_artists)}
            del valid_artists, unique_artists

            artist_post_counts = np.zeros(num_artists, dtype=np.int32)
            np.maximum.at(artist_post_counts, artist_codes, artist_pc_arr)
            del artist_pc_arr

            num_tags = len(name_to_idx)
            fwd_order = np.argsort(valid_tag_idxs, kind='mergesort')
            fwd_tags = valid_tag_idxs[fwd_order]
            fwd_counts = np.bincount(fwd_tags, minlength=num_tags)
            fwd_indptr = np.empty(num_tags + 1, dtype=np.int32)
            fwd_indptr[0] = 0
            np.cumsum(fwd_counts, out=fwd_indptr[1:])
            active_tags = int(np.count_nonzero(fwd_counts))
            self._tag_artist_csr = _TagArtistCSR(
                indptr=fwd_indptr,
                artist_idx=artist_codes[fwd_order],
                npmi=scores[fwd_order],
                cooc=cooc_arr[fwd_order],
            )
            del fwd_order, fwd_tags, fwd_counts, cooc_arr

            rev_order = np.lexsort((-scores, artist_codes))
            rev_artists = artist_codes[rev_order]
            rev_counts = np.bincount(rev_artists, minlength=num_artists)
            rev_indptr = np.empty(num_artists + 1, dtype=np.int32)
            rev_indptr[0] = 0
            np.cumsum(rev_counts, out=rev_indptr[1:])
            self._artist_tag_csr = _ArtistTagCSR(
                indptr=rev_indptr,
                tag_idx=valid_tag_idxs[rev_order],
            )
            del rev_order, rev_artists, rev_counts, valid_tag_idxs, artist_codes, scores

            self._artist_names = artist_names_arr
            self._artist_to_idx = artist_to_idx
            self._artist_post_counts = artist_post_counts
            self._tag_artist_index = {}
            self._artist_top_tags = {}
            self._artist_post_count = {}
            self.__dict__.pop('_artist_name_index', None)
            self._artist_name_index = NameIndex(artist_to_idx)

            print(
                f'[Engine] 标签-画师共现表加载完成 (CSR)，{active_tags:,} 个标签，'
                f'{num_artists:,} 名画师，跳过 {skipped:,} 行，耗时 {time.time() - t0:.2f}s'
            )
        except Exception as e:
            print(f'[Engine] 标签-画师共现表加载失败: {e}')

    def _load_tag_aliases(self) -> None:
        """加载并校验本地 Alias 快照；失败时保留已有的有效快照。"""
        try:
            snapshot = load_tag_alias_snapshot(
                self.tag_alias_file,
                self.tag_alias_meta_file,
            )
        except TagAliasSnapshotError as exc:
            print(f'[Engine] Tag Alias 快照不可用，继续使用 canonical 解析: {exc}')
            return

        self._tag_aliases = snapshot.alias_by_name
        self.__dict__.pop('_search_nsfw_mask', None)
        self._tag_alias_metadata = snapshot.metadata
        fetched_at = snapshot.metadata.get('fetched_at', 'unknown')
        print(
            f'[Engine] Tag Alias loaded, {snapshot.count:,} aliases, '
            f'fetched_at={fetched_at}'
        )

    def _load_groups(self) -> None:
        """加载 Tag Group 数据，构建 tag→group 和 group→idx 索引。"""
        if not Path(self.group_file).is_file():
            print('[Engine] 未找到 Tag Group 数据，group 功能不可用。')
            return

        with open(self.group_file, 'r', encoding='utf-8') as f:
            data = json.load(f)

        raw_t2g = data.get('tag_to_groups', {})
        name_to_idx = self._name_to_idx

        self._tag_to_groups = {}
        group_members: dict[str, list[int]] = {}

        for tag_name, groups in raw_t2g.items():
            if tag_name not in name_to_idx:
                continue
            group_set = set(groups)
            self._tag_to_groups[tag_name] = group_set
            idx = name_to_idx[tag_name]
            for g in group_set:
                group_members.setdefault(g, []).append(idx)

        self._group_to_tags_idx = {
            g: np.array(idxs, dtype=np.int64) for g, idxs in group_members.items()
        }

        self._group_cn_names = data.get("group_cn_names", {})

        print(f'[Engine] Tag Group loaded, {len(self._tag_to_groups)} tags, '
              f'{len(self._group_to_tags_idx)} groups, '
              f'{len(self._group_cn_names)} cn_names')
