"""tag-search結果(JSONL)からのシーン抽出とOC外見上書きのpreview(データのみ)。

入力は本モジュールが定義する ``tag-scene-jsonl`` version 1。外部ツール
(nai-prompt.sh等)やその出力形式との互換は宣言しない。DB・network・provider
呼出は行わず、入力は読み取るだけで書き換えない。

契約:
- exclude_tags は候補行ごと不採用、drop_tags は採用行からタグだけを除去する。
- OC上書きは profile で明示したgroup(髪/目等)だけ。generalタグの全削除や推測はしない。
- cosplay は source の identity group を外し、OC外見を優先し、source衣装(outfit group)
  を保持する。OCの既定衣装は混ぜない(profile に受け口自体がない)。
- profile の group に属さないタグは残し、warning にする(補完しない)。
- rating は検索条件の値であり、画像内容を保証しない。
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterable, Mapping
from typing import Any, BinaryIO, Literal

from .character_catalog_import import validate_catalog_tag
from .variation_program import RenderedPromptAtom, render_typed_prompt_atom

INPUT_SCHEMA = "tag-scene-jsonl"
PROFILE_SCHEMA = "tag-scene-profile"
SCHEMA_VERSION = 1
OUTPUT_SCHEMA = "tag-scene-preview"

MAX_INPUT_BYTES = 8 * 1024 * 1024
MAX_INPUT_LINES = 20000
MAX_LINE_BYTES = 64 * 1024
MAX_TAGS_PER_ROW = 512
MAX_PROFILE_BYTES = 256 * 1024
MAX_COUNT = 1000
MAX_OC_TAGS_PER_GROUP = 64
MAX_OC_TAGS_TOTAL = 128
MAX_OC_GROUPS = 16
MAX_FINAL_TAGS = MAX_TAGS_PER_ROW
RATINGS = ("g", "s", "q", "e")
# 外見上書きの対象にできないgroup(姿勢・背景・衣装・identityは触らない)。
PROTECTED_GROUPS = frozenset({"outfit", "identity", "pose", "background"})
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}")
_GROUP = re.compile(r"[a-z][a-z0-9_]{0,31}")


class TagSceneError(ValueError):
    """入力・profile・条件の不正。"""


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise TagSceneError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _loads(raw: bytes, label: str) -> dict[str, Any]:
    if b"\x00" in raw:
        raise TagSceneError(f"{label}: NUL is not allowed")
    try:
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=_pairs)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise TagSceneError(f"{label}: invalid JSON") from exc
    if not isinstance(value, dict):
        raise TagSceneError(f"{label}: JSON object required")
    return value


def _tag(value: Any, label: str) -> str:
    try:
        return validate_catalog_tag(value)
    except Exception as exc:  # 検証側の例外型に依存しない
        raise TagSceneError(f"{label}: invalid tag") from exc


def _tags(values: Any, label: str, *, limit: int = MAX_TAGS_PER_ROW) -> tuple[str, ...]:
    if not isinstance(values, list) or len(values) > limit:
        raise TagSceneError(f"{label}: tag list required (max {limit})")
    return tuple(dict.fromkeys(_tag(item, label) for item in values))


def _only_keys(data: Mapping[str, Any], allowed: Iterable[str], label: str) -> None:
    extra = sorted(set(data) - set(allowed))
    if extra:
        raise TagSceneError(f"{label}: unknown field {extra[0]}")


def _header(data: Mapping[str, Any], schema: str, label: str) -> None:
    version = data.get("version")
    if data.get("schema") != schema or type(version) is not int or version != SCHEMA_VERSION:
        raise TagSceneError(f"{label}: schema {schema} version {SCHEMA_VERSION} required")


def read_limited(stream: BinaryIO, limit: int, label: str) -> bytes:
    raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise TagSceneError(f"{label}: exceeds {limit} bytes")
    return raw


def parse_profile(raw: bytes) -> dict[str, Any]:
    """profile: group語彙・drop_tags・OC外見(明示group)。"""
    if len(raw) > MAX_PROFILE_BYTES:
        raise TagSceneError("profile: too large")
    data = _loads(raw, "profile")
    _header(data, PROFILE_SCHEMA, "profile")
    _only_keys(data, ("schema", "version", "groups", "drop_tags", "oc_appearance"), "profile")
    groups_raw = data.get("groups")
    if not isinstance(groups_raw, dict) or not groups_raw:
        raise TagSceneError("profile: groups required")
    tag_group: dict[str, str] = {}
    for name, tags in groups_raw.items():
        if not _GROUP.fullmatch(name):
            raise TagSceneError("profile: invalid group name")
        for tag in _tags(tags, f"profile.groups.{name}", limit=20000):
            if tag_group.setdefault(tag, name) != name:
                raise TagSceneError(f"profile: tag in multiple groups: {tag}")
    appearance_raw = data.get("oc_appearance", {})
    if not isinstance(appearance_raw, dict):
        raise TagSceneError("profile: oc_appearance must be object")
    appearance: dict[str, tuple[str, ...]] = {}
    for name, tags in appearance_raw.items():
        if name not in groups_raw or name in PROTECTED_GROUPS:
            raise TagSceneError(f"profile: oc_appearance group not allowed: {name}")
        appearance[name] = _tags(tags, f"profile.oc_appearance.{name}", limit=MAX_OC_TAGS_PER_GROUP)
        for tag in appearance[name]:
            # OCタグは同じgroupにだけ所属できる。他groupや保護groupのタグは流用させない。
            if tag_group.setdefault(tag, name) != name:
                raise TagSceneError(f"profile: oc_appearance tag belongs to another group: {tag}")
    if len(appearance) > MAX_OC_GROUPS or sum(len(tags) for tags in appearance.values()) > MAX_OC_TAGS_TOTAL:
        raise TagSceneError("profile: oc_appearance too large")
    return {
        "tag_group": tag_group,
        "drop_tags": frozenset(_tags(data.get("drop_tags", []), "profile.drop_tags", limit=5000)),
        "oc_appearance": appearance,
    }


def parse_rows(raw: bytes) -> list[dict[str, Any]]:
    """1行目がheader、以降が行。keyの重複は拒否する。"""
    if len(raw) > MAX_INPUT_BYTES:
        raise TagSceneError("input: too large")
    if b"\x00" in raw:
        raise TagSceneError("input: NUL is not allowed")
    lines = [line for line in raw.split(b"\n") if line.strip()]
    if not lines:
        raise TagSceneError("input: header line required")
    if len(lines) > MAX_INPUT_LINES + 1:
        raise TagSceneError("input: too many lines")
    if any(len(line) > MAX_LINE_BYTES for line in lines):
        raise TagSceneError("input: line too large")
    header = _loads(lines[0], "input header")
    _header(header, INPUT_SCHEMA, "input header")
    _only_keys(header, ("schema", "version"), "input header")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for number, line in enumerate(lines[1:], start=2):
        label = f"input line {number}"
        data = _loads(line, label)
        _only_keys(data, ("key", "rating", "tags"), label)
        key = data.get("key")
        if not isinstance(key, str) or not _KEY.fullmatch(key):
            raise TagSceneError(f"{label}: invalid key")
        if key in seen:
            raise TagSceneError(f"{label}: duplicate key")
        seen.add(key)
        rating = data.get("rating")
        if rating not in RATINGS:
            raise TagSceneError(f"{label}: invalid rating")
        rows.append({"key": key, "rating": rating, "tags": _tags(data.get("tags"), label)})
    return rows


def build_preview(
    rows: list[dict[str, Any]],
    profile: Mapping[str, Any],
    *,
    required_tags: Iterable[str] = (),
    exclude_tags: Iterable[str] = (),
    ratings: Iterable[str] = (),
    seed: int,
    count: int,
    mode: Literal["oc_override", "cosplay"] = "oc_override",
) -> dict[str, Any]:
    """抽出→drop→(cosplay)identity除去→OC外見上書き。データのみを返す。"""
    if mode not in ("oc_override", "cosplay"):
        raise TagSceneError("mode must be oc_override or cosplay")
    if type(seed) is not int or type(count) is not int or not 1 <= count <= MAX_COUNT:
        raise TagSceneError(f"seed must be int and count 1..{MAX_COUNT}")
    required = frozenset(_tags(list(required_tags), "required_tags", limit=64))
    excluded = frozenset(_tags(list(exclude_tags), "exclude_tags", limit=5000))
    if required & excluded:
        raise TagSceneError("required_tags and exclude_tags overlap")
    rating_filter = tuple(ratings)
    if any(item not in RATINGS for item in rating_filter):
        raise TagSceneError("invalid rating filter")
    tag_group: Mapping[str, str] = profile["tag_group"]
    drop: frozenset[str] = profile["drop_tags"]
    appearance: Mapping[str, tuple[str, ...]] = profile["oc_appearance"]

    eligible = sorted(
        (
            row
            for row in rows
            if (not rating_filter or row["rating"] in rating_filter)
            and required <= set(row["tags"])
            and not excluded & set(row["tags"])
        ),
        key=lambda row: row["key"],
    )
    warnings: list[dict[str, Any]] = []
    if len(eligible) < count:
        warnings.append({"code": "insufficient_candidates", "eligible": len(eligible), "requested": count})
    chosen = random.Random(seed).sample(eligible, min(count, len(eligible)))

    items: list[dict[str, Any]] = []
    for row in chosen:
        final: list[str] = []
        trace: dict[str, list[str]] = {
            "dropped": [], "identity_removed": [], "overridden": [], "oc_added": [], "outfit_kept": [], "unclassified": [],
        }
        for tag in row["tags"]:
            group = tag_group.get(tag)
            if group == "outfit" and mode == "cosplay":
                trace["outfit_kept"].append(tag)
                if tag in drop:
                    warnings.append({"code": "drop_tag_protected_outfit", "key": row["key"], "tag": tag})
            elif tag in drop:
                trace["dropped"].append(tag)
                continue
            elif mode == "cosplay" and group == "identity":
                trace["identity_removed"].append(tag)
                continue
            elif group in appearance:
                trace["overridden"].append(tag)
                continue
            elif group is None:
                trace["unclassified"].append(tag)
            final.append(tag)
        for tags in appearance.values():
            for tag in tags:
                if tag not in final:
                    final.append(tag)
                    trace["oc_added"].append(tag)
        if len(final) > MAX_FINAL_TAGS:
            raise TagSceneError(f"{row['key']}: final tags exceed {MAX_FINAL_TAGS}")
        if trace["unclassified"]:
            warnings.append({"code": "unclassified_tags_kept", "key": row["key"], "tags": list(trace["unclassified"])})
        atoms = [
            RenderedPromptAtom(
                atom_key=f"tag:{tag}", text=tag, category=tag_group.get(tag) or "unclassified", literal_tag=True
            )
            for tag in final
        ]
        items.append(
            {
                "key": row["key"],
                "rating": row["rating"],
                "tags": final,
                "atoms": [atom.model_dump(mode="json") for atom in atoms],
                "prompt": ", ".join(render_typed_prompt_atom(atom, target="novelai") for atom in atoms),
                "trace": trace,
            }
        )
    return {
        "schema": OUTPUT_SCHEMA,
        "version": SCHEMA_VERSION,
        "dry_run": True,
        "mode": mode,
        "seed": seed,
        "requested": count,
        "eligible": len(eligible),
        "rating_note": "rating is a search filter value, not a guarantee of image content",
        "items": items,
        "warnings": warnings,
    }


def preview_jsonl(result: Mapping[str, Any]) -> str:
    """summary行 + item行のJSONL。"""
    summary = {key: value for key, value in result.items() if key != "items"}
    lines = [{"type": "summary", **summary}] + [{"type": "item", **item} for item in result["items"]]
    return "".join(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n" for line in lines)
