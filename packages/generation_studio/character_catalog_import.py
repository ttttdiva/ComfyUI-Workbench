"""73 キャラクター候補 JSON の副作用を持たない検証・正規化。

通信、コード実行、DB 更新は行わない。エラーが一つでもあれば作品・候補を
空にして返す。呼出側は errors が空のプレビューだけを確定できる。
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from datetime import datetime
from typing import Any, NoReturn

from .tag_dictionary import (
    MAX_TAG_NAME_LENGTH,
    TagDictionaryValidationError,
    display_tag_name,
    normalize_tag_name,
)

MAX_IMPORT_BYTES = 2 * 1024 * 1024
MAX_IMPORT_CANDIDATES = 5_000
MAX_IMPORT_WORKS = 5_000
MAX_ALIASES = 32
MAX_TEXT_LENGTH = 256
MAX_POST_COUNT = 1_000_000_000
SUPPORTED_IMPORT_FORMATS = ("candidate_json", "legacy_export")
_CATEGORIES = {"game", "manga", "anime", "other"}
_JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
_SECRET = re.compile(
    r"(?:\b(?:sk|rk)[-_](?:live[-_]|test[-_]|proj[-_])?[a-z0-9_-]{8,}"
    r"|\b(?:gh[pousr]_|github_pat_|xox[baprs]-)[a-z0-9_-]{8,}"
    r"|\b(?:hf_|sta_|str_)[a-z0-9_-]{20,}"
    r"|\beyJ[a-z0-9_-]{10,}\.[a-z0-9_-]+\.[a-z0-9_-]+"
    r"|\bAKIA[A-Z0-9]{16}\b|\bAIza[a-z0-9_-]{20,}|\bbearer\s+\S+"
    r"|\b(?:api[_ -]?key|access[_ -]?token|password|private[_ -]?key)\s*[:=])",
    re.IGNORECASE,
)
_EMOTICON = re.compile(
    r"(?::[)(3dDpPoOqQtTvV/|<>]|;[)(dDpP]|"
    r"[xXoO0TtQqUu^+=@>.]_[xXoO0TtQqUu^+=@<.]|<3|>_<)"
)
_URL_OR_PATH = re.compile(
    r"(?:^[a-z][a-z0-9+.-]*://|^(?:https?|ftp|file|data|javascript|mailto):"
    r"|^[/\\]|^[a-z]:|(?:^|/)\.{1,2}(?:/|$)|//|/$)",
    re.IGNORECASE,
)
_OMITTED_FIELDS = ("fav", "age", "favorite5", "age5", "favorite", "memo", "createdAt")


class _InvalidImport(ValueError):
    """利用者の入力に対する、値そのものを含まない検証エラー。"""


def _fail(path: str, reason: str) -> NoReturn:
    raise _InvalidImport(f"{path}: {reason}")


def _text(value: Any, path: str, *, blank: bool = False, limit: int = MAX_TEXT_LENGTH) -> str:
    if not isinstance(value, str):
        _fail(path, "文字列が必要です。")
    if any(unicodedata.category(char).startswith("C") for char in value):
        _fail(path, "制御文字・不可視文字は使用できません。")
    value = value.strip()
    if len(value) > limit or (not blank and not value):
        _fail(path, f"1〜{limit}文字の文字列が必要です。" if not blank else "文字列が長すぎます。")
    if _SECRET.search(value):
        _fail(path, "認証情報に似た値は取り込めません。")
    return value


def _source_id(value: Any, path: str) -> str:
    # 旧保存先のIDは不透明なキー。表示名と違いstripで同一化しない。
    _text(value, path)
    if len(value) > MAX_TEXT_LENGTH:
        _fail(path, "識別子が長すぎます。")
    return value


def validate_catalog_tag(value: Any, *, allow_blank: bool = False) -> str:
    """通常のタグ正規化に加え、単一タグとして安全な文字だけを許可する。"""
    raw = _text(value, "tag", blank=allow_blank, limit=MAX_TAG_NAME_LENGTH)
    if not raw and allow_blank:
        return ""
    # 全角の区切り等による検証のすり抜けを防ぐ。保存時の表記は NFKC 変換しない。
    checked = unicodedata.normalize("NFKC", raw)
    allowed_punctuation = " _-'!.+?()/:^"
    emoticon = _EMOTICON.fullmatch(checked) is not None
    if (
        (
            not emoticon
            and any(
                not (unicodedata.category(char)[0] in "LMN" or char in allowed_punctuation)
                for char in checked
            )
        )
        or re.search(r"__.*?__", checked)
        or "::" in checked
        or (not emoticon and _URL_OR_PATH.search(checked))
        or _SECRET.search(checked)
    ):
        _fail("tag", "単一のタグが必要です。パス・URL・区切り・テンプレートは使用できません。")
    if not emoticon and not any(unicodedata.category(char)[0] in "LN" for char in checked):
        _fail("tag", "文字または数字を含むタグが必要です。")
    try:
        return normalize_tag_name(raw)
    except TagDictionaryValidationError:
        _fail("tag", "有効なタグ名が必要です。")


def _tag(value: Any, path: str, *, blank: bool = False) -> str:
    try:
        return validate_catalog_tag(value, allow_blank=blank)
    except _InvalidImport as exc:
        _fail(path, str(exc).partition(": ")[2])


def _integer(value: Any, path: str, *, minimum: int = 0, nullable: bool = False) -> int | None:
    if nullable and value is None:
        return None
    if type(value) is not int or not minimum <= value <= MAX_POST_COUNT:
        _fail(path, f"{minimum}〜{MAX_POST_COUNT}の整数が必要です。")
    return value


def _overlap(value: Any, path: str) -> int | float:
    if type(value) not in (int, float) or not 0 <= value <= 1 or not math.isfinite(value):
        _fail(path, "0〜1の有限数が必要です。")
    return value


def _object(value: Any, path: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(path, "オブジェクトが必要です。")
    return value


def _array(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        _fail(path, "配列が必要です。")
    return value


def _identity(prefix: str, *keys: str) -> str:
    # スラグ化しないため a-b と a_b、括弧、Unicode の異なる正規キーを区別できる。
    encoded = json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return prefix + hashlib.sha256(encoded).hexdigest()


def _work_key(tag: str, source_id: str = "") -> str:
    return (
        _identity("work_", "canonical_tag", tag)
        if tag
        else _identity("work_", "legacy_export", source_id)
    )


def _category(row: dict[str, Any], path: str, warnings: list[str]) -> str:
    value = _text(row.get("category", "other"), f"{path}.category", limit=64)
    if value not in _CATEGORIES:
        warnings.append(f"{path}.category: 未知の分類を other として取り込みます。")
        return "other"
    return value


def _names(
    row: dict[str, Any], tag: str, path: str, *, required: bool = False
) -> tuple[str, list[str]]:
    supplied: dict[str, str] = {}
    for field in ("name", "ja_name", "name_ja"):
        if field in row:
            supplied[field] = _text(row[field], f"{path}.{field}")
    if required and "name" not in supplied:
        _fail(f"{path}.name", "名前が必要です。")
    name = next(iter(supplied.values()), display_tag_name(tag))
    aliases = _array(row.get("ja_aliases", []), f"{path}.ja_aliases")
    if len(aliases) > MAX_ALIASES:
        _fail(f"{path}.ja_aliases", f"別名は{MAX_ALIASES}件までです。")
    result = []
    for index, alias in enumerate(aliases):
        value = _text(alias, f"{path}.ja_aliases[{index}]")
        if value not in result:
            result.append(value)
    for field, value in supplied.items():
        if (field != "name" or _JAPANESE.search(value)) and value not in result:
            result.append(value)
    if len(result) > MAX_ALIASES:
        _fail(f"{path}.ja_aliases", f"名前を含む別名は{MAX_ALIASES}件までです。")
    return name, result


def _omitted(row: dict[str, Any], path: str, warnings: list[str]) -> None:
    omitted = [field for field in _OMITTED_FIELDS if field in row]
    if omitted:
        warnings.append(
            f"{path}: {', '.join(omitted)} は取り込みません。お気に入りは別途設定します。"
        )


def _unsupported(row: dict[str, Any], allowed: set[str], path: str, warnings: list[str]) -> None:
    count = len(row.keys() - allowed - set(_OMITTED_FIELDS))
    if count:
        # 未知のキーに認証情報が含まれても、応答・ログへ値やキー名を複製しない。
        warnings.append(f"{path}: 未対応の{count}項目を省略しました。")


def _source_row(row: dict[str, Any], path: str, *, legacy: bool = False) -> dict[str, Any]:
    result = {"row": path}
    fields = ("id", "tag") if legacy else ("danbooru_tag", "nai_tag", "doc_id")
    for field in fields:
        if field not in row:
            continue
        raw = (
            _source_id(row[field], f"{path}.{field}")
            if field == "id"
            else _text(row[field], f"{path}.{field}", blank=legacy and field == "tag")
        )
        if field == "nai_tag":
            _tag(raw, f"{path}.{field}")
        result[field] = raw
    return result


def _add_candidate(
    candidate: dict[str, Any],
    evidence: dict[str, Any],
    rows: dict[str, dict[str, Any]],
    sources: dict[str, list[dict[str, Any]]],
    warnings: list[str],
    path: str,
) -> None:
    key = candidate["candidate_id"]
    previous = rows.get(key)
    if previous is not None:
        compared = ("work_key", "name", "canonical_tag", "post_count", "overlap")
        if any(previous[field] != candidate[field] for field in compared):
            _fail(path, "同じ作品・タグに内容の異なる候補が重複しています。")
        aliases = list(dict.fromkeys(previous["ja_aliases"] + candidate["ja_aliases"]))
        if len(aliases) > MAX_ALIASES:
            _fail(path, f"重複候補を統合した別名は{MAX_ALIASES}件までです。")
        previous["ja_aliases"] = aliases
        previous["selected_by_default"] &= candidate["selected_by_default"]
        warnings.append(f"{path}: 同じ作品・タグの候補を統合しました。")
    else:
        rows[key] = candidate
    sources.setdefault(key, []).append(evidence)


def _parse_candidate_json(data: dict[str, Any], result: dict[str, Any]) -> None:
    if "works" in data or "work" not in data or "characters" not in data:
        _fail("candidate_json", "work と characters を持つ候補JSONが必要です。")
    warnings = result["warnings"]
    evidence = result["source_evidence"]
    _omitted(data, "root", warnings)
    _unsupported(
        data,
        {"source", "fetched_at", "work", "params", "characters", "excluded_low_overlap"},
        "root",
        warnings,
    )
    if "source" in data:
        evidence["source"] = _text(data["source"], "source", limit=128)
    if "fetched_at" in data:
        fetched_at = _text(data["fetched_at"], "fetched_at", limit=64)
        try:
            timestamp = datetime.fromisoformat(fetched_at)
            if timestamp.tzinfo is None:
                raise ValueError
        except ValueError:
            _fail("fetched_at", "タイムゾーンを含むISO 8601日時が必要です。")
        evidence["fetched_at"] = fetched_at
    if "params" in data:
        params = _object(data["params"], "params")
        validated = {}
        for field in ("min_count", "limit", "min_overlap"):
            if field in params:
                validated[field] = (
                    _overlap(params[field], f"params.{field}")
                    if field == "min_overlap"
                    else _integer(params[field], f"params.{field}", minimum=int(field == "limit"))
                )
        evidence["params"] = validated
        _unsupported(params, {"min_count", "limit", "min_overlap"}, "params", warnings)
    work = _object(data["work"], "work")
    canonical_work = _tag(work.get("danbooru_tag"), "work.danbooru_tag")
    work_key = _work_key(canonical_work)
    name, _ = _names(work, canonical_work, "work")
    result["works"].append(
        {
            "work_key": work_key,
            "name": name,
            "canonical_tag": canonical_work,
            "category": _category(work, "work", warnings),
        }
    )
    work_source = _source_row(work, "work")
    if "post_count" in work:
        work_source["post_count"] = _integer(work["post_count"], "work.post_count")
    evidence["works"] = {work_key: [work_source]}
    _omitted(work, "work", warnings)
    _unsupported(
        work,
        {
            "danbooru_tag",
            "nai_tag",
            "post_count",
            "doc_id",
            "category",
            "name",
            "ja_name",
            "name_ja",
            "ja_aliases",
        },
        "work",
        warnings,
    )
    selected = _array(data["characters"], "characters")
    excluded = _array(data.get("excluded_low_overlap", []), "excluded_low_overlap")
    if len(selected) + len(excluded) > MAX_IMPORT_CANDIDATES:
        _fail("characters", f"除外候補を含め{MAX_IMPORT_CANDIDATES}件までです。")
    rows: dict[str, dict[str, Any]] = {}
    sources: dict[str, list[dict[str, Any]]] = {}
    for group, entries, selected_by_default in (
        ("characters", selected, True),
        ("excluded_low_overlap", excluded, False),
    ):
        for index, item in enumerate(entries):
            path = f"{group}[{index}]"
            row = _object(item, path)
            tag = _tag(row.get("danbooru_tag"), f"{path}.danbooru_tag")
            name, aliases = _names(row, tag, path)
            candidate = {
                "candidate_id": _identity("candidate_", work_key, tag),
                "work_key": work_key,
                "name": name,
                "canonical_tag": tag,
                "ja_aliases": aliases,
                "post_count": _integer(row.get("post_count"), f"{path}.post_count"),
                "overlap": _overlap(row.get("overlap"), f"{path}.overlap"),
                "selected_by_default": selected_by_default,
            }
            source = _source_row(row, path)
            source["excluded_low_overlap"] = not selected_by_default
            source["post_count"] = candidate["post_count"]
            source["overlap"] = candidate["overlap"]
            _omitted(row, path, warnings)
            _unsupported(
                row,
                {
                    "danbooru_tag",
                    "nai_tag",
                    "post_count",
                    "overlap",
                    "doc_id",
                    "name",
                    "ja_name",
                    "name_ja",
                    "ja_aliases",
                },
                path,
                warnings,
            )
            _add_candidate(candidate, source, rows, sources, warnings, path)
    result["candidates"] = list(rows.values())
    evidence["candidates"] = sources
    if excluded:
        warnings.append("excluded_low_overlap の候補は初期選択しません。所属を確認してください。")


def _parse_legacy_export(data: dict[str, Any], result: dict[str, Any]) -> None:
    if "work" in data or "works" not in data or "characters" not in data:
        _fail("legacy_export", "works と characters を持つ書き出しJSONが必要です。")
    works = _array(data["works"], "works")
    characters = _array(data["characters"], "characters")
    if len(works) > MAX_IMPORT_WORKS or len(characters) > MAX_IMPORT_CANDIDATES:
        _fail("legacy_export", f"作品・候補はそれぞれ{MAX_IMPORT_CANDIDATES}件までです。")
    warnings = result["warnings"]
    evidence = result["source_evidence"]
    evidence["source"] = "legacy_export"
    _omitted(data, "root", warnings)
    _unsupported(data, {"works", "characters"}, "root", warnings)
    work_by_source: dict[str, str] = {}
    work_rows: dict[str, dict[str, Any]] = {}
    work_sources: dict[str, list[dict[str, Any]]] = {}
    for index, item in enumerate(works):
        path = f"works[{index}]"
        row = _object(item, path)
        source_id = _source_id(row.get("id"), f"{path}.id")
        tag = _tag(row.get("tag", ""), f"{path}.tag", blank=True)
        key = _work_key(tag, source_id)
        name, _ = _names(row, tag, path, required=True)
        work = {
            "work_key": key,
            "name": name,
            "canonical_tag": tag,
            "category": _category(row, path, warnings),
        }
        if source_id in work_by_source and work_by_source[source_id] != key:
            _fail(path, "同じ作品IDが異なるタグに割り当てられています。")
        if key in work_rows:
            if work_rows[key] != work:
                _fail(path, "同じ作品キーに内容の異なる作品が重複しています。")
            warnings.append(f"{path}: 同じ作品を統合しました。")
        else:
            work_rows[key] = work
        work_by_source[source_id] = key
        work_sources.setdefault(key, []).append(_source_row(row, path, legacy=True))
        _omitted(row, path, warnings)
        _unsupported(
            row,
            {"id", "tag", "category", "name", "ja_name", "name_ja", "ja_aliases"},
            path,
            warnings,
        )
    result["works"] = list(work_rows.values())
    rows: dict[str, dict[str, Any]] = {}
    sources: dict[str, list[dict[str, Any]]] = {}
    candidate_by_source: dict[str, str] = {}
    for index, item in enumerate(characters):
        path = f"characters[{index}]"
        row = _object(item, path)
        source_id = _source_id(row.get("id"), f"{path}.id")
        source_work = _source_id(row.get("workId"), f"{path}.workId")
        if source_work not in work_by_source:
            _fail(f"{path}.workId", "参照先の作品がありません。")
        work_key = work_by_source[source_work]
        tag = _tag(row.get("tag"), f"{path}.tag")
        name, aliases = _names(row, tag, path, required=True)
        key = _identity("candidate_", work_key, tag)
        if source_id in candidate_by_source and candidate_by_source[source_id] != key:
            _fail(path, "同じキャラクターIDが異なる作品・タグに割り当てられています。")
        candidate_by_source[source_id] = key
        candidate = {
            "candidate_id": key,
            "work_key": work_key,
            "name": name,
            "canonical_tag": tag,
            "ja_aliases": aliases,
            "post_count": _integer(
                row.get("danbooruCount"), f"{path}.danbooruCount", nullable=True
            ),
            "overlap": None,
            "selected_by_default": True,
        }
        source = _source_row(row, path, legacy=True)
        source["workId"] = source_work
        source["danbooruCount"] = candidate["post_count"]
        _omitted(row, path, warnings)
        _unsupported(
            row,
            {"id", "workId", "tag", "name", "ja_name", "name_ja", "ja_aliases", "danbooruCount"},
            path,
            warnings,
        )
        _add_candidate(candidate, source, rows, sources, warnings, path)
    result["candidates"] = list(rows.values())
    evidence["works"] = work_sources
    evidence["candidates"] = sources


def _json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            _fail("JSON", "同じキーを持つオブジェクトは取り込めません。")
        result[key] = value
    return result


def _constant(_: str) -> NoReturn:
    _fail("JSON", "NaN・Infinity は使用できません。")


def _validate_json_values(data: Any) -> None:
    pending = [(data, 0)]
    while pending:
        value, depth = pending.pop()
        if depth > 64:
            _fail("JSON", "入れ子が深すぎます。")
        if isinstance(value, str):
            try:
                value.encode("utf-8", errors="strict")
            except UnicodeEncodeError:
                _fail("JSON", "UTF-8で表現できない文字が含まれています。")
        elif type(value) is float and not math.isfinite(value):
            _fail("JSON", "有限数だけを使用してください。")
        elif isinstance(value, dict):
            pending.extend((item, depth + 1) for pair in value.items() for item in pair)
        elif isinstance(value, list):
            pending.extend((item, depth + 1) for item in value)


def parse_catalog_import(content: str, format: str) -> dict[str, Any]:
    """候補・旧書き出しJSONを検証し、DBに依存しないプレビューを返す。

    favorite/年齢/メモは移行しない。source_evidence は元タグと行の出典であり、
    doc_id や旧 id をそのまま内部ID・パス・プロンプトとして使用しない。
    """
    result: dict[str, Any] = {
        "format": format
        if isinstance(format, str) and format in SUPPORTED_IMPORT_FORMATS
        else None,
        "works": [],
        "candidates": [],
        "errors": [],
        "warnings": [],
        "source_evidence": {},
    }
    try:
        if format not in SUPPORTED_IMPORT_FORMATS:
            _fail("format", "candidate_json または legacy_export を指定してください。")
        if not isinstance(content, str):
            _fail("content", "UTF-8 JSONの文字列が必要です。")
        # encode 前にも上限を置き、不必要に巨大な一時バッファを作らない。
        if len(content) > MAX_IMPORT_BYTES:
            _fail("content", "JSONは2 MiBまでです。")
        try:
            raw = content.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            _fail("content", "有効なUTF-8の文字列が必要です。")
        if len(raw) > MAX_IMPORT_BYTES:
            _fail("content", "JSONは2 MiBまでです。")
        result["source_evidence"] = {
            "format": format,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "byte_length": len(raw),
        }
        if content.startswith("\ufeff"):
            content = content[1:]
            result["warnings"].append("UTF-8 BOMを除去して解析しました。")
        data = json.loads(content, object_pairs_hook=_json_object, parse_constant=_constant)
        _validate_json_values(data)
        data = _object(data, "root")
        if format == "candidate_json":
            _parse_candidate_json(data, result)
        else:
            _parse_legacy_export(data, result)
        if not result["candidates"]:
            result["warnings"].append("取り込み対象の候補がありません。")
    except _InvalidImport as exc:
        result["errors"].append(str(exc))
    except (json.JSONDecodeError, RecursionError, ValueError):
        result["errors"].append("JSON: 形式が不正、数値が大きすぎる、または入れ子が深すぎます。")
    if result["errors"]:
        result["works"] = []
        result["candidates"] = []
        # 不正な行や部分的なプレビューを保存・確定できる形では返さない。
        result["source_evidence"] = {
            key: value
            for key, value in result["source_evidence"].items()
            if key in ("format", "sha256", "byte_length")
        }
    return result
