"""标签名规范化、模糊匹配和批量纠错。"""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from difflib import SequenceMatcher, get_close_matches
import re
from typing import Any


def normalize_danbooru_name(name: str, *, strip_artist_prefix: bool = True) -> str:
    text = str(name or '').strip().lower()
    if strip_artist_prefix and text.startswith('@'):
        text = text[1:].strip()
    text = re.sub(r'[\s\-]+', '_', text)
    return re.sub(r'_+', '_', text).strip('_')


def singular_forms(name: str) -> Iterable[str]:
    if name.endswith('s') and len(name) > 1:
        yield name[:-1]
    if name.endswith('es') and len(name) > 2:
        yield name[:-2]
    if name.endswith('ies') and len(name) > 3:
        yield name[:-3] + 'y'


def compact_name(name: str) -> str:
    return re.sub(r'[\W_]+', '', str(name or '').lower())


class NameIndex:
    def __init__(self, names: Iterable[str]):
        self._names_by_length: dict[int, list[str]] = defaultdict(list)
        self.compact_names: dict[str, list[str]] = defaultdict(list)
        self._compact_by_length: dict[int, list[str]] = defaultdict(list)
        for name in names:
            self._names_by_length[len(name)].append(name)
            compact = compact_name(name)
            if compact not in self.compact_names:
                self._compact_by_length[len(compact)].append(compact)
            self.compact_names[compact].append(name)

    @staticmethod
    def _candidates(query: str, by_length: dict[int, list[str]], cutoff: float) -> Iterable[str]:
        query_length = len(query)
        for length, names in by_length.items():
            total_length = query_length + length
            # 与 SequenceMatcher.real_quick_ratio 使用同一长度上界。
            if not total_length or 2.0 * min(query_length, length) / total_length >= cutoff:
                yield from names

    def close_matches(self, query: str, cutoff: float) -> list[str]:
        candidates = self._candidates(query, self._names_by_length, cutoff)
        return get_close_matches(query, candidates, n=5, cutoff=cutoff)

    def compact_similarities(self, query: str, cutoff: float) -> Iterable[tuple[str, float]]:
        matcher = SequenceMatcher(None, query)
        for compact in self._candidates(query, self._compact_by_length, cutoff):
            matcher.set_seq2(compact)
            if matcher.quick_ratio() < cutoff:
                continue
            score = matcher.ratio()
            if score >= cutoff:
                for name in self.compact_names[compact]:
                    yield name, score


@dataclass
class TagBatchResolution:
    tags: list[str] = field(default_factory=list)
    invalid_tags: list[str] = field(default_factory=list)
    corrections: dict[str, str] = field(default_factory=dict)
    candidates: dict[str, list[str]] = field(default_factory=dict)

    def error_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            'error': '所有传入的标签均不存在于标签表中',
            'invalid_tags': self.invalid_tags,
        }
        if self.candidates:
            payload['candidates'] = self.candidates
        return payload

    def correction_fields(self) -> dict[str, Any]:
        if not self.corrections:
            return {}
        notes = ', '.join(f'{raw} → {tag}' for raw, tag in self.corrections.items())
        return {'correction_note': f'标签拼写错误，已经纠错: {notes}', 'corrections': self.corrections}


def resolve_tag_names(tags: Iterable[str], resolve: Callable[[str], dict[str, Any]]) -> TagBatchResolution:
    batch = TagBatchResolution()
    resolved_by_input: dict[str, dict[str, Any]] = {}
    for raw in tags:
        if raw not in resolved_by_input:
            resolved_by_input[raw] = resolve(raw)
        resolved = resolved_by_input[raw]
        tag = resolved.get('tag')
        if tag:
            batch.tags.append(tag)
            if tag != raw:
                batch.corrections[raw] = tag
        else:
            batch.invalid_tags.append(raw)
            if resolved.get('candidates'):
                batch.candidates[raw] = resolved['candidates']
    return batch
