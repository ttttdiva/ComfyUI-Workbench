"""利用者が既に取り込んだworkspace辞書から作家候補を再利用する。"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from .style_tuning import MAX_CANDIDATES, ArtistCandidate, ArtistCatalog, identity


async def workspace_artist_catalog(store: Any, scope: Any) -> dict[str, Any]:
    rows = []
    total = 0
    if store is not None:
        for offset in range(0, MAX_CANDIDATES, 500):
            page, total = await store.list_entries(
                scope, query="", category="artist", limit=500, offset=offset
            )
            rows.extend(page)
            if not page or offset + len(page) >= total:
                break
    candidates = []
    seen = set()
    excluded = 0
    for row in rows:
        name = row.get("name") if isinstance(row, dict) else row.name
        try:
            candidate = ArtistCandidate(artist_id=identity("a", name), tag=name, region="未分類")
            normalized = " ".join(candidate.tag.casefold().replace("_", " ").split())
            if normalized in seen:
                excluded += 1
                continue
            seen.add(normalized)
            candidates.append(candidate)
        except (ValueError, TypeError, ValidationError):
            excluded += 1
    catalog = ArtistCatalog(candidates=tuple(candidates)) if len(candidates) >= 2 else None
    return {
        "catalog": catalog.model_dump(mode="json", by_alias=True) if catalog else None,
        "source": "workspace-tag-dictionary",
        "total": total,
        "excluded_count": excluded,
        "limitations": [
            "既存workspaceのartistタグです。Atlasの領域・近傍情報はありません。",
            "未分類の候補から開始し、個人評価・混合へ進めます。",
        ],
    }
