"""独立于 NiceGUI 客户端的纯静态前端托管与 /web-api 同源接口。"""

from __future__ import annotations

import asyncio
import mimetypes
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

from core import counter, telemetry
from core.engine import DanbooruTagger
from core.models import SearchRequest
from core.prompt_import import pending_to_workspace_entry, resolve_prompt_text
from core.ui_text import announcement_version, load_ui_text
from core.workspace_insights import artist_candidate_reason, related_candidate_reason
from platform_utils import PLATFORM, nsfw_allowed
from webui.constants import (
    ARTIST_REC_LIMIT,
    ARTIST_REC_PAGE_SIZE,
    GROUP_RENDER_TAG_LIMIT,
    RELATED_REC_PAGE_SIZE,
    SEARCH_MODE_PRESETS,
    SPONSOR_IMAGE_URL,
    SPONSOR_NOTICE_TEXT,
    SPONSOR_TITLE,
    SPONSOR_TOOLCHAIN_URL,
)
from webui.helpers import get_git_commit, result_to_row
from webui.theme import load_theme


APP_DIST_DIR = Path(__file__).parent / "static" / "app"
APP_ASSETS_DIR = APP_DIST_DIR / "assets"

_VALID_LAYERS = ("英文", "中文扩展词", "释义", "中文核心词", "artist")
_VALID_CATEGORIES = ("General", "Character", "Copyright")
_VALID_GROUP_MODES = ("off", "expand", "diverse")
_VALID_REC_SCOPES = ("related", "group", "artist")

_TELEMETRY_COUNTER_EVENTS = frozenset({
    "ui_visit",
    "ui_copy_selected",
    "ui_copy_all",
    "ui_search_with_selection_session",
    "ui_repeat_search_60s",
})
_TELEMETRY_TIMING_EVENTS = frozenset({
    "search_to_first_selection",
    "search_to_first_copy",
})

_HTML_HEADERS = {
    "Cache-Control": "no-cache",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "X-Content-Type-Options": "nosniff",
}
_ASSET_HEADERS = {
    "Cache-Control": "public, max-age=31536000, immutable",
    "X-Content-Type-Options": "nosniff",
}
_API_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
}


class WebSearchIn(BaseModel):
    query: str = Field(..., min_length=1, max_length=4_000)
    top_k: int = Field(default=5, ge=1, le=200)
    limit: int = Field(default=80, ge=10, le=500)
    popularity_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    show_nsfw: bool = Field(default=False)
    use_segmentation: bool = Field(default=True)
    target_layers: list[str] = Field(default_factory=lambda: list(_VALID_LAYERS))
    target_categories: list[str] = Field(default_factory=lambda: list(_VALID_CATEGORIES))
    group_mode: str = Field(default="off")
    max_per_group: int = Field(default=2, ge=1, le=10)


class WebRecommendationsIn(BaseModel):
    tags: list[str] = Field(default_factory=list, max_length=500)
    artist_tags: list[str] = Field(default_factory=list, max_length=500)
    show_nsfw: bool = Field(default=False)
    scopes: list[str] = Field(default_factory=lambda: list(_VALID_REC_SCOPES))
    related_limit: int = Field(default=50, ge=1, le=200)
    artist_limit: int = Field(default=ARTIST_REC_LIMIT, ge=1, le=128)


class WebPromptImportIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=200_000)
    show_nsfw: bool = Field(default=False)


class WebMetadataIn(BaseModel):
    tags: list[str] = Field(default_factory=list, max_length=500)


class WebTelemetryIn(BaseModel):
    event: str = Field(..., min_length=1, max_length=80)
    duration_ms: float | None = Field(default=None, ge=0.0, le=3_600_000.0)


class WebFeedbackIn(BaseModel):
    feedback_type: str = Field(..., pattern="^(search_bad_case|translation_error)$")
    query: str = Field(default="", max_length=4_000)
    details: str = Field(default="", max_length=2_000)
    search_settings: dict[str, Any] = Field(default_factory=dict)
    tag: str = Field(default="", max_length=300)
    current_cn_name: str = Field(default="", max_length=1_000)
    suggested_cn_name: str = Field(default="", max_length=500)
    category: str = Field(default="", max_length=100)


def _alternate_url() -> str:
    if PLATFORM == "hf":
        return "https://sakizuki-danboorusearchonline.ms.show"
    return "https://huggingface.co/spaces/SAkizuki/DanbooruSearch"


def _resolve_ui_text_payload() -> dict[str, Any]:
    raw = load_ui_text()
    alt = _alternate_url()
    payload = {k: v for k, v in raw.items()}
    doc = payload.get("documentation")
    if isinstance(doc, dict) and isinstance(doc.get("links"), list):
        links = []
        for item in doc["links"]:
            if isinstance(item, dict):
                copied = dict(item)
                if isinstance(copied.get("url"), str):
                    copied["url"] = copied["url"].replace("{alternate_url}", alt)
                links.append(copied)
        payload["documentation"] = {**doc, "links": links}
    return payload


def _is_same_origin(request: Request) -> bool:
    if request.headers.get("sec-fetch-site") == "cross-site":
        return False
    origin = request.headers.get("origin")
    if not origin:
        return True
    parsed = urlparse(origin)
    req_host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc).split(",")[0].strip().lower()
    origin_host = parsed.netloc.lower()
    if not origin_host or not req_host:
        return False
    return origin_host == req_host


_NEXT_CLIENT_TTL_SECONDS = 45.0
_NEXT_CLIENT_MAX_ENTRIES = 20_000
_ACTIVE_NEXT_CLIENTS: dict[str, float] = {}


def _prune_next_clients(now: float) -> None:
    cutoff = now - _NEXT_CLIENT_TTL_SECONDS
    expired = [cid for cid, ts in _ACTIVE_NEXT_CLIENTS.items() if ts < cutoff]
    for cid in expired:
        _ACTIVE_NEXT_CLIENTS.pop(cid, None)


def _touch_next_client(client_id: str | None) -> None:
    if not client_id:
        return
    cid = client_id.strip()
    if not cid or len(cid) > 64:
        return
    now = time.monotonic()
    _prune_next_clients(now)
    if cid not in _ACTIVE_NEXT_CLIENTS and len(_ACTIVE_NEXT_CLIENTS) >= _NEXT_CLIENT_MAX_ENTRIES:
        oldest = min(_ACTIVE_NEXT_CLIENTS, key=_ACTIVE_NEXT_CLIENTS.get)
        _ACTIVE_NEXT_CLIENTS.pop(oldest, None)
    _ACTIVE_NEXT_CLIENTS[cid] = now


def _leave_next_client(client_id: str | None) -> None:
    if not client_id:
        return
    _ACTIVE_NEXT_CLIENTS.pop(client_id.strip(), None)


def _get_online_session_count() -> int:
    _prune_next_clients(time.monotonic())
    nicegui_count = 0
    try:
        from webui.controller import _get_active_ui_session_count
        nicegui_count = int(_get_active_ui_session_count())
    except Exception:
        nicegui_count = 0
    return len(_ACTIVE_NEXT_CLIENTS) + nicegui_count


def _status_payload(client_id: str | None = None) -> dict[str, Any]:
    _touch_next_client(client_id)
    ready = bool(DanbooruTagger.is_ready())
    load = DanbooruTagger.get_load_snapshot()
    active = int(load.get("active", 0))
    waiting = int(load.get("waiting", 0))
    capacity = int(load.get("capacity", 1) or 1)
    busy = bool(ready and (waiting > 0 or active >= capacity))
    return {
        "ready": ready,
        "busy": busy,
        "startup_status": "" if ready else DanbooruTagger.get_startup_status(),
        "online_sessions": _get_online_session_count(),
        "total_searches": int(counter.get()),
        "total_visits": int(counter.get_visits()),
        "load": load,
    }


def create_next_app_router(
    *,
    tagger_getter: Callable[[], Any] | None = None,
    dist_dir: Path | None = None,
) -> APIRouter:
    """创建 /next 静态页与 /web-api 同源业务接口路由。"""
    router = APIRouter(include_in_schema=False)
    static_root = dist_dir or APP_DIST_DIR
    assets_root = (static_root / "assets").resolve()
    get_tagger = tagger_getter or DanbooruTagger.get_instance
    app_version = get_git_commit()

    def api_json(data: dict[str, Any], status: int = 200) -> JSONResponse:
        return JSONResponse(data, status_code=status, headers=_API_HEADERS)

    @router.get("/next")
    @router.get("/next/")
    async def next_index():
        index_path = static_root / "index.html"
        if not index_path.is_file():
            return HTMLResponse(
                "<!doctype html><meta charset='utf-8'><title>DanbooruSearch Next</title>"
                "<body style='font-family:sans-serif;padding:40px'><h2>前端静态产物尚未构建</h2>"
                "<p>请在 <code>frontend/</code> 目录执行 <code>npm run build</code> 生成 <code>webui/static/app/</code>。</p></body>",
                status_code=503,
                headers=_HTML_HEADERS,
            )
        return HTMLResponse(index_path.read_text(encoding="utf-8"), headers=_HTML_HEADERS)

    @router.get("/next/assets/{asset_path:path}")
    async def next_asset(asset_path: str):
        candidate = (assets_root / asset_path).resolve()
        if not candidate.is_relative_to(assets_root) or not candidate.is_file():
            return api_json({"error": "not_found"}, status=404)
        media_type, _ = mimetypes.guess_type(str(candidate))
        return FileResponse(candidate, media_type=media_type, headers=_ASSET_HEADERS)

    @router.get("/web-api/bootstrap")
    async def web_bootstrap(client_id: str | None = Query(default=None, max_length=64)):
        ui_text = _resolve_ui_text_payload()
        theme = load_theme()
        return api_json({
            "platform": PLATFORM,
            "nsfw_allowed": bool(nsfw_allowed()),
            "alternate_url": _alternate_url(),
            "app_version": app_version,
            "announcement_version": announcement_version(ui_text),
            "ui_text": ui_text,
            "theme": theme,
            "presets": SEARCH_MODE_PRESETS,
            "constants": {
                "sponsor_image_url": SPONSOR_IMAGE_URL,
                "sponsor_toolchain_url": SPONSOR_TOOLCHAIN_URL,
                "sponsor_notice_text": SPONSOR_NOTICE_TEXT,
                "sponsor_title": SPONSOR_TITLE,
                "artist_rec_limit": ARTIST_REC_LIMIT,
                "artist_rec_page_size": ARTIST_REC_PAGE_SIZE,
                "related_rec_page_size": RELATED_REC_PAGE_SIZE,
                "group_render_tag_limit": GROUP_RENDER_TAG_LIMIT,
            },
            "status": _status_payload(client_id),
        })

    @router.get("/web-api/status")
    async def web_status(client_id: str | None = Query(default=None, max_length=64)):
        return api_json(_status_payload(client_id))

    @router.post("/web-api/presence/leave")
    async def web_presence_leave(
        request: Request,
        client_id: str | None = Query(default=None, max_length=64),
    ):
        if not _is_same_origin(request):
            return api_json({"error": "forbidden"}, status=403)
        _leave_next_client(client_id)
        return api_json({"ok": True})

    @router.post("/web-api/search")
    async def web_search(body: WebSearchIn, request: Request):
        if not _is_same_origin(request):
            return api_json({"error": "forbidden"}, status=403)
        if not DanbooruTagger.is_ready() and tagger_getter is None:
            return api_json(
                {"error": "engine_not_ready", "startup_status": DanbooruTagger.get_startup_status()},
                status=503,
            )

        query = body.query.strip()
        if not query:
            return api_json({"error": "query_empty"}, status=422)

        layers = [layer for layer in body.target_layers if layer in _VALID_LAYERS] or list(_VALID_LAYERS)
        categories = [cat for cat in body.target_categories if cat in _VALID_CATEGORIES] or list(_VALID_CATEGORIES)
        group_mode = body.group_mode if body.group_mode in _VALID_GROUP_MODES else "off"
        platform_allows_nsfw = bool(nsfw_allowed())
        effective_nsfw = bool(platform_allows_nsfw and body.show_nsfw)

        t0 = time.perf_counter()
        tagger = await get_tagger()
        req = SearchRequest(
            query=query,
            top_k=body.top_k,
            limit=body.limit,
            popularity_weight=body.popularity_weight,
            show_nsfw=effective_nsfw,
            use_segmentation=body.use_segmentation,
            target_layers=layers,
            target_categories=categories,
            group_mode=group_mode,
            max_per_group=body.max_per_group,
            retain_nsfw_results=platform_allows_nsfw,
        )
        resp = await tagger.search_async(req)
        took_ms = (time.perf_counter() - t0) * 1000.0

        await counter.increment()
        if resp.keywords:
            await counter.add_keywords(resp.keywords)
        await telemetry.increment("ui_search")
        await telemetry.record_timing("ui_search_latency", took_ms)
        if not resp.results:
            await telemetry.increment("ui_zero_result")

        rows = [result_to_row(item, effective_nsfw) for item in resp.results]
        return api_json({
            "results": rows,
            "keywords": list(resp.keywords or []),
            "segments": list(resp.segments or []),
            "took_ms": round(took_ms, 1),
            "total_searches": int(counter.get()),
            "total_visits": int(counter.get_visits()),
        })

    @router.post("/web-api/recommendations")
    async def web_recommendations(body: WebRecommendationsIn, request: Request):
        if not _is_same_origin(request):
            return api_json({"error": "forbidden"}, status=403)
        if not DanbooruTagger.is_ready() and tagger_getter is None:
            return api_json({"error": "engine_not_ready"}, status=503)

        artist_set = {str(t).strip() for t in body.artist_tags if str(t).strip()}
        seen: set[str] = set()
        seed_tags: list[str] = []
        for raw in body.tags:
            tag = str(raw or "").strip()
            if not tag or tag in seen or tag in artist_set:
                continue
            seen.add(tag)
            seed_tags.append(tag)

        requested_scopes = frozenset(s for s in body.scopes if s in _VALID_REC_SCOPES) or frozenset(_VALID_REC_SCOPES)
        if not seed_tags:
            return api_json({
                "seed_tags": [],
                "scopes": sorted(requested_scopes),
                "related": [],
                "groups": [],
                "artists": [],
            })

        effective_nsfw = bool(nsfw_allowed() and body.show_nsfw)
        tagger = await get_tagger()
        bundle = await tagger.get_selection_recommendations_async(
            seed_tags,
            show_nsfw=effective_nsfw,
            scopes=requested_scopes,
            related_limit=body.related_limit,
            artist_limit=body.artist_limit,
            artist_min_cooc=3,
        )

        related_rows = []
        if "related" in requested_scopes:
            for item in bundle.get("related", []):
                row = asdict(item)
                row["reason"] = related_candidate_reason(item.sources)
                related_rows.append(row)

        top_tags_map = bundle.get("artist_top_tags", {})
        artist_rows = []
        if "artist" in requested_scopes:
            for item in bundle.get("artists", []):
                row = asdict(item)
                row["top_tags"] = top_tags_map.get(item.artist, [])
                row["reason"] = artist_candidate_reason(item.sources)
                artist_rows.append(row)

        return api_json({
            "seed_tags": seed_tags,
            "scopes": sorted(requested_scopes),
            "related": related_rows,
            "groups": bundle.get("groups", []) if "group" in requested_scopes else [],
            "artists": artist_rows,
        })

    @router.post("/web-api/import-prompt")
    async def web_import_prompt(body: WebPromptImportIn, request: Request):
        if not _is_same_origin(request):
            return api_json({"error": "forbidden"}, status=403)
        if not DanbooruTagger.is_ready() and tagger_getter is None:
            return api_json({"error": "engine_not_ready"}, status=503)

        effective_nsfw = bool(nsfw_allowed() and body.show_nsfw)
        tagger = await get_tagger()
        result = await asyncio.to_thread(
            resolve_prompt_text,
            body.text,
            resolve_tag=tagger.resolve_tag_name,
            resolve_artist=tagger.resolve_artist_name,
            lookup_tag=tagger.get_tag_workspace_metadata,
            allow_nsfw=effective_nsfw,
        )

        items = []
        for item in result.items:
            row = asdict(item)
            if not item.is_artist:
                _cn, wiki = tagger.get_tag_text(item.tag)
                row["wiki"] = wiki
            else:
                row["wiki"] = ""
            items.append(row)

        return api_json({
            "parsed_count": result.parsed_count,
            "items": items,
            "corrections": [asdict(c) for c in result.corrections],
            "pending": [pending_to_workspace_entry(p) for p in result.pending],
            "duplicate_count": result.duplicate_count,
        })

    @router.post("/web-api/workspace-metadata")
    async def web_workspace_metadata(body: WebMetadataIn, request: Request):
        if not _is_same_origin(request):
            return api_json({"error": "forbidden"}, status=403)
        if not DanbooruTagger.is_ready() and tagger_getter is None:
            return api_json({"metadata": {}})

        tagger = await get_tagger()
        meta: dict[str, dict[str, Any]] = {}
        for raw in body.tags[:500]:
            tag = str(raw or "").strip()
            if not tag or tag in meta:
                continue
            cn, wiki = tagger.get_tag_text(tag)
            if cn or wiki:
                meta[tag] = {"cn_name": cn, "wiki": wiki}
        return api_json({"metadata": meta})

    @router.post("/web-api/telemetry")
    async def web_telemetry(body: WebTelemetryIn, request: Request):
        if not _is_same_origin(request):
            return api_json({"error": "forbidden"}, status=403)

        event = body.event
        if event in _TELEMETRY_COUNTER_EVENTS:
            if event == "ui_visit":
                await counter.increment_visit()
            elif event in ("ui_copy_selected", "ui_copy_all"):
                await counter.increment_copy()
                await counter.increment_success()
            await telemetry.increment(event)
            return api_json({
                "ok": True,
                "total_searches": int(counter.get()),
                "total_visits": int(counter.get_visits()),
            })
        if event in _TELEMETRY_TIMING_EVENTS and body.duration_ms is not None:
            await telemetry.record_timing(event, float(body.duration_ms))
            return api_json({"ok": True})
        return api_json({"error": "unknown_event"}, status=400)

    @router.post("/web-api/feedback")
    async def web_feedback(body: WebFeedbackIn, request: Request):
        if not _is_same_origin(request):
            return api_json({"error": "forbidden"}, status=403)

        if body.feedback_type == "search_bad_case":
            if len(body.query.strip()) <= 1:
                return api_json({"error": "query_too_short"}, status=422)
            await telemetry.add_feedback(
                feedback_type="search_bad_case",
                query=body.query.strip(),
                search_settings=body.search_settings,
                app_version=app_version,
                platform=PLATFORM,
                details=body.details.strip(),
            )
        else:
            if not body.tag.strip():
                return api_json({"error": "tag_required"}, status=422)
            await telemetry.add_feedback(
                feedback_type="translation_error",
                query=body.query.strip(),
                search_settings=body.search_settings,
                app_version=app_version,
                platform=PLATFORM,
                details=body.details.strip(),
                tag=body.tag.strip(),
                current_cn_name=body.current_cn_name.strip(),
                suggested_cn_name=body.suggested_cn_name.strip(),
                category=body.category.strip(),
            )
        return api_json({"ok": True})

    return router
