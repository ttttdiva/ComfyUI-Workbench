"""86の選択済み作品を既存Storyboardへ渡す任意の読取アダプター。"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence
from urllib.parse import quote, urlsplit

import httpx
from generation_studio.manuscript_source import build_manuscript_source


class NovelGraphError(ValueError):
    """接続先や本文を含めず呼び出し元に返すエラー。"""


class NovelGraphUnavailable(NovelGraphError):
    pass


class NovelGraphStale(NovelGraphError):
    pass


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _fields(row: Mapping[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    return {key: row[key] for key in names if key in row}


def _planner_material(work: Mapping[str, Any], episodes: Sequence[Mapping[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
    """章ごとに文字数を配分し、未要約の抜粋と省略量を明示する。"""
    header = "選択した作品資料の抜粋から画像用のシーンを構成する。\n"
    synopsis = str(work.get("synopsis") or "")
    intro = synopsis[:300]
    direction = header + ("作品: " + intro + "\n" if intro else "")
    details = []
    for index, ep in enumerate(episodes):
        source = next((key for key in ("summary", "plot", "body") if isinstance(ep.get(key), str) and ep[key].strip()), None)
        content = ep[source].strip() if source else ""
        label = f"{index + 1}: "
        remaining = len(episodes) - index
        # 残り全章のラベルと改行を先に確保する。
        future_overhead = sum(len(f"{n + 1}: ") + 1 for n in range(index + 1, len(episodes)))
        available = max(0, (2000 - len(direction) - future_overhead - len(label) - 1) // remaining)
        excerpt = content[:available]
        direction += label + excerpt + "\n"
        details.append({"episode_id": ep.get("id"), "source_field": source, "source_chars": len(content), "included_chars": len(excerpt), "omitted_chars": len(content) - len(excerpt), "is_excerpt": True})
    return {"intent": direction.rstrip()}, {"kind": "uncompressed_excerpt", "episodes": details, "synopsis_omitted_chars": len(synopsis) - len(intro)}


class NovelGraphStoryboardClient:
    """transportを注入できる。生成操作時には生成側から呼び出さない。"""

    def __init__(self, base_url: str, *, transport: httpx.AsyncBaseTransport | None = None, timeout: float = 10.0):
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
            raise NovelGraphError("86の接続先URLが不正です")
        self.base_url = base_url.rstrip("/")
        self.transport = transport
        self.timeout = timeout

    async def preview(self, work_id: str, episode_ids: Sequence[str], *, expected_sha256: str | None = None) -> dict[str, Any]:
        valid_id = lambda value: isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,200}", value) is not None
        if not valid_id(work_id) or isinstance(episode_ids, (str, bytes)) or not 1 <= len(episode_ids) <= 128 or any(not valid_id(x) for x in episode_ids) or len(set(episode_ids)) != len(episode_ids):
            raise NovelGraphError("作品または選択章が不正です")
        work_path = quote(work_id, safe="")
        try:
            async with httpx.AsyncClient(base_url=self.base_url, transport=self.transport, timeout=self.timeout, follow_redirects=False) as client:
                async def get(path: str) -> Any:
                    response = await client.get(path)
                    response.raise_for_status()
                    return response.json()

                work = await get(f"/api/works/{work_path}")
                graph = await get(f"/api/works/{work_path}/graph")
                characters = await get(f"/api/works/{work_path}/characters")
                episodes = [await get(f"/api/episodes/{quote(eid, safe='')}") for eid in episode_ids]
        except (httpx.HTTPError, ValueError) as exc:
            raise NovelGraphUnavailable("86の作品を取得できません") from exc

        if not isinstance(work, dict) or work.get("id") != work_id or not isinstance(graph, dict) or not isinstance(graph.get("episodes"), list) or not isinstance(graph.get("links"), list) or not isinstance(characters, list) or any(not isinstance(c, dict) for c in characters):
            raise NovelGraphError("86の応答形式が不正です")
        graph_ids = {e.get("id") for e in graph["episodes"] if isinstance(e, dict)}
        links = {(link.get("from_episode_id"), link.get("to_episode_id")) for link in graph["links"] if isinstance(link, dict)}
        if any(not isinstance(ep, dict) or ep.get("id") != eid or ep.get("work_id") != work_id or eid not in graph_ids for eid, ep in zip(episode_ids, episodes)) or any(pair not in links for pair in zip(episode_ids, episode_ids[1:])):
            raise NovelGraphError("選択章が作品内の連続した分岐ではありません")

        # 固定対象を限定し、本文は画像promptではなく選択済み資料として保持する。
        snapshot = {
            "work": _fields(work, ("id", "title", "synopsis", "plot", "style_guide", "updated_at")),
            "episodes": [_fields(ep, ("id", "work_id", "title", "plot", "summary", "premise_note", "body", "body_etag", "context_etag", "current_rev_no", "cast_ids", "scene_controls")) for ep in episodes],
            "links": [_fields(link, ("id", "from_episode_id", "to_episode_id", "choice_label", "position", "is_primary")) for pair in zip(episode_ids, episode_ids[1:]) for link in graph["links"] if isinstance(link, dict) and (link.get("from_episode_id"), link.get("to_episode_id")) == pair],
            "characters": [_fields(c, ("id", "work_id", "etag", "name", "aliases", "summary", "description", "role_note")) for c in characters],
        }
        checksum = _hash(snapshot)
        if expected_sha256 is not None and expected_sha256 != checksum:
            raise NovelGraphStale("86の選択内容が更新されました。再取得してください")
        candidates = [{"source_character_id": c.get("id"), "name": c.get("name", ""), "aliases": c.get("aliases") or [], "description": c.get("description") or "", "summary": c.get("summary") or ""} for c in snapshot["characters"]]
        planner_input, material_metadata = _planner_material(work, episodes)
        manuscript_source = build_manuscript_source(snapshot, work_id, checksum)
        return {
            "provenance": {"novel_graph": {"schema": "novel-graph-storyboard/v1", "work_id": work_id, "episode_ids": list(episode_ids), "fetched_at": datetime.now(timezone.utc).isoformat(), "sha256": checksum, "snapshot": snapshot}},
            "manuscript_source": manuscript_source,
            "planner_input": planner_input,
            "planner_material_metadata": material_metadata,
            "sequence_items": [{"title": str(ep.get("title") or "")[:120], "description": str(ep.get("summary") or ep.get("plot") or "")[:1200]} for ep in episodes],
            "character_candidates": candidates,
        }


def catalog_preview_input(work_name: str, candidates: Sequence[Mapping[str, Any]], resolved_tags: Mapping[str, str]) -> dict[str, str]:
    """既存照合・plannerで決定済みのタグだけをCatalog形式へ変換する。"""
    characters = []
    for candidate in candidates:
        source_id = candidate.get("source_character_id")
        tag = resolved_tags.get(source_id) if isinstance(source_id, str) else None
        if tag:
            characters.append({"id": source_id, "workId": "novel_graph_work", "tag": tag, "name": candidate.get("name", ""), "ja_aliases": candidate.get("aliases") or []})
    if not characters:
        raise NovelGraphError("カタログに渡す確定済み人物タグがありません")
    content = {"works": [{"id": "novel_graph_work", "name": work_name, "tag": ""}], "characters": characters}
    return {"format": "legacy_export", "content": json.dumps(content, ensure_ascii=False)}
