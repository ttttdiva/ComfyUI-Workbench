"""構造化された素材メンションを生成用テキストへ展開する。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import re
from typing import Any
import unicodedata


@dataclass(frozen=True)
class ExpansionResult:
    prompt: str
    negative: str
    receipts: tuple[dict[str, str], ...]


def _value(item: Any, key: str, default: Any = None) -> Any:
    return item.get(key, default) if isinstance(item, Mapping) else getattr(item, key, default)


def _key(handle: str) -> str:
    return unicodedata.normalize("NFKC", handle).casefold()


def expand_material_mentions(text: str, bindings: Sequence[Any], resolved: Sequence[Any]) -> ExpansionResult:
    """一致する binding のみ展開し、実際に使った素材の記録を返す。"""
    if len(bindings) != len(resolved):
        raise ValueError("素材 binding と revision の件数が一致しません")
    materials = {_key(str(_value(binding, "handle"))): (binding, revision) for binding, revision in zip(bindings, resolved)}
    used: set[str] = set()
    negatives: list[str] = []
    negative_keys: set[str] = set()
    receipts: list[dict[str, str]] = []

    def replace(match: re.Match[str]) -> str:
        key = _key(match.group(1))
        if key not in materials:
            return match.group(0)
        if key in used:
            return ""
        used.add(key)
        binding, revision = materials[key]
        segments = _value(revision, "positive_segments", ()) or ()
        tags = ", ".join(str(_value(segment, "template_source", "")).strip() for segment in segments if str(_value(segment, "template_source", "")).strip())
        field = "positive_segments" if tags else "template_source"
        tags = tags or str(_value(revision, "template_source", "") or "").strip()
        if not tags:
            field = "natural_text"
            tags = str(_value(revision, "natural_text", "") or "").strip()
        for part in str(_value(revision, "negative_template_source", "") or "").split(","):
            part = part.strip()
            if part and part.casefold() not in negative_keys:
                negatives.append(part)
                negative_keys.add(part.casefold())
        receipts.append({
            "handle": str(_value(binding, "handle")),
            "component_id": str(_value(binding, "component_id")),
            "revision_id": str(_value(binding, "component_revision_id")),
            "checksum": str(_value(binding, "checksum")),
            "field": field,
        })
        if field == "natural_text" or not tags:
            return tags
        return f"{_TAG_START}{tags}{_TAG_END}"

    # Python の Unicode \w は文字・数字・アンダースコアに一致する。
    prompt = _separate_tag_expansions(re.sub(r"@([\w-]+)", replace, text))
    return ExpansionResult(prompt=prompt, negative=", ".join(negatives), receipts=tuple(receipts))


_TAG_START = ""
_TAG_END = ""


def _separate_tag_expansions(prompt: str) -> str:
    """tag 列の展開と前後の本文を「, 」で区切る（"looking at viewer walks" の連結を防ぐ）。"""

    prompt = re.sub(r"\s*", ", ", prompt)
    # 英語の tag/文に隣接するときだけ区切る。日本語の助詞（「と」など）には付けない。
    prompt = re.sub(r"(?<=[A-Za-z0-9])\s*", ", ", prompt)
    prompt = re.sub(r"\s*(?=[A-Za-z0-9])", ", ", prompt)
    return prompt.replace(_TAG_START, "").replace(_TAG_END, "")

