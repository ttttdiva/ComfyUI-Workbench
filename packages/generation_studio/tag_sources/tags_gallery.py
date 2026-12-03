"""tags.gallery の取得結果を Tag Dictionary の入力に変換する。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any
from urllib.parse import quote

from ..tag_dictionary import normalize_tag_name

_CATEGORIES = {"artist", "character", "copyright", "fashion_style", "face", "face_parts", "hair", "accessories", "composition"}
_MODEL_KEYS = {"v5": "v5", "v4-5": "v4_5"}


def convert_tags_gallery(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """取得済み JSON から API の JSON import 行を作る。"""
    tags = payload.get("tags")
    if not isinstance(tags, list):
        raise ValueError("tags は配列で指定してください")
    retrieved_at = payload.get("retrieved_at", "")
    if not isinstance(retrieved_at, str):
        raise ValueError("retrieved_at は文字列で指定してください")
    entries = []
    for row in tags:
        if not isinstance(row, Mapping):
            raise ValueError("タグはオブジェクトで指定してください")
        name = normalize_tag_name(row.get("tag"))
        category = row.get("category")
        slug = row.get("slug")
        if category not in _CATEGORIES or not isinstance(slug, str) or not slug:
            raise ValueError("category または slug が不正です")
        raw_models = row.get("models", {})
        if not isinstance(raw_models, Mapping):
            raise ValueError("models はオブジェクトで指定してください")
        models = {}
        for original, target in _MODEL_KEYS.items():
            model = raw_models.get(original)
            if model is None:
                continue
            if not isinstance(model, Mapping):
                raise ValueError("model はオブジェクトで指定してください")
            values = {}
            for key in ("post_count", "top_score", "up", "down"):
                value = model.get(key, 0)
                # top_score は低評価が上回ると負になるため、件数系だけ 0 以上を要求する。
                if not isinstance(value, int) or isinstance(value, bool) or (value < 0 and key != "top_score"):
                    raise ValueError(f"{key} は 0 以上の整数で指定してください")
                values[key] = value
            values["has_sample"] = bool(model.get("images"))
            models[target] = values
        aliases = row.get("aliases", [])
        if not isinstance(aliases, list) or not all(isinstance(alias, str) for alias in aliases):
            raise ValueError("aliases は文字列の配列で指定してください")
        entries.append({
            "name": name,
            "category": category if category in {"artist", "character", "copyright"} else "general",
            "aliases": aliases,
            "post_count": max((model["post_count"] for model in models.values()), default=0),
            "sources": {"tags_gallery": {
                "slug": slug,
                "category": category,
                "url": f"https://tags.gallery/{category}/{quote(slug, safe='()_~-')}",
                "models": models,
                "retrieved_at": retrieved_at,
            }},
        })
    return entries
