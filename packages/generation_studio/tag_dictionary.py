"""Workspace Tag Dictionary for prompt autocomplete and related-tag hints.

The Tag Dictionary is deliberately separate from the Prompt Library:

* Prompt Library (Variation components) stores user-authored prompt parts
  with immutable revisions.
* Tag Dictionary stores vocabulary: canonical tag names, aliases (including
  Japanese aliases), category, description, favorite state and curated related
  tags.

A small hand-authored starter set ships with the package.  Large external tag
corpora are imported by the operator into PostgreSQL through the import API and
are never committed to the repository.  Nothing in this module reads a
filesystem path supplied by a client or performs network access.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from importlib import resources
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .domain import DomainError, MembershipRole, ScopeContext, utc_now
from .security import reject_prompt_source, reject_secret_or_path

TAG_CATEGORIES = (
    "general",
    "character",
    "copyright",
    "artist",
    "meta",
    "style",
    "quality",
    "rating",
    "custom",
)
TagCategory = Literal[
    "general", "character", "copyright", "artist", "meta", "style", "quality", "rating", "custom"
]
TagSource = Literal["builtin", "custom", "imported"]

MAX_TAG_NAME_LENGTH = 160
MAX_ALIASES = 32
MAX_RELATED = 64
MAX_DESCRIPTION_LENGTH = 2_000
MAX_IMPORT_BYTES = 8 * 1024 * 1024
MAX_IMPORT_ROWS = 50_000
MAX_SUGGESTIONS = 50

# a1111-sd-webui-tagcomplete / Danbooru numeric categories.
_CSV_CATEGORY = {
    "0": "general",
    "1": "artist",
    "3": "copyright",
    "4": "character",
    "5": "meta",
}
_NAME_FORBIDDEN = re.compile(r"[,\n\r\t\x00]")
_WRITE_ROLES = {MembershipRole.OWNER.value, MembershipRole.ADMIN.value, MembershipRole.EDITOR.value}


class TagDictionaryError(DomainError):
    """Base class for expected Tag Dictionary failures."""


class TagDictionaryValidationError(TagDictionaryError, ValueError):
    pass


class TagDictionaryNotFound(TagDictionaryError):
    pass


class TagDictionaryAccessDenied(TagDictionaryError):
    pass


def normalize_tag_name(value: str) -> str:
    """Canonical Danbooru-style key: case-folded, spaces as underscores."""

    if not isinstance(value, str):
        raise TagDictionaryValidationError("tag name must be text")
    text = value.strip()
    # Prompt escapes such as ``\(cosplay\)`` describe the same tag.
    text = re.sub(r"\\([()\[\]{}])", r"\1", text)
    text = re.sub(r"\s+", "_", text).casefold()
    if not text or len(text) > MAX_TAG_NAME_LENGTH or _NAME_FORBIDDEN.search(text):
        raise TagDictionaryValidationError("invalid tag name")
    return text


def normalize_query(value: str) -> str:
    return re.sub(r"\s+", "_", value.strip()).casefold()[:MAX_TAG_NAME_LENGTH]


def display_tag_name(name: str) -> str:
    """Prompt spelling: underscores become spaces except in emoticon tags."""

    if re.search(r"[A-Za-z0-9]", name) and not re.fullmatch(r"[\W_]+", name):
        return name.replace("_", " ")
    return name


def _clean_list(values: Iterable[Any], *, limit: int, normalize: bool) -> tuple[str, ...]:
    result: list[str] = []
    for item in values or ():
        if not isinstance(item, str) or not item.strip():
            continue
        value = normalize_tag_name(item) if normalize else item.strip()[:MAX_TAG_NAME_LENGTH]
        if _NAME_FORBIDDEN.search(value):
            continue
        if value not in result:
            result.append(value)
        if len(result) >= limit:
            break
    return tuple(result)


class TagEntryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    category: TagCategory = "custom"
    aliases: tuple[str, ...] = Field(default=(), max_length=MAX_ALIASES)
    ja_aliases: tuple[str, ...] = Field(default=(), max_length=MAX_ALIASES)
    description: str = Field(default="", max_length=MAX_DESCRIPTION_LENGTH)
    related: tuple[str, ...] = Field(default=(), max_length=MAX_RELATED)
    post_count: int = Field(default=0, ge=0, le=1_000_000_000)
    favorite: bool = False
    sources: dict[str, dict[str, Any]] = Field(default_factory=dict)

    @field_validator("sources")
    @classmethod
    def validate_sources(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")) > 16384:
            raise ValueError("sources is too large")
        reject_secret_or_path(value, "tag_dictionary.sources")
        def scan(node: Any, source: str, key: str = "") -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    reject_prompt_source(k, "tag_dictionary.sources key")
                    scan(v, source, k)
            elif isinstance(node, list):
                for v in node:
                    scan(v, source, key)
            elif isinstance(node, str):
                if source == "tags_gallery" and key == "url" and re.fullmatch(r"https://tags\.gallery/[a-z_]+/[A-Za-z0-9_().%~-]+", node):
                    reject_prompt_source(node.removeprefix("https://tags.gallery/"), "tag_dictionary.sources")
                else:
                    reject_prompt_source(node, "tag_dictionary.sources")
        for key, metadata in value.items():
            if not re.fullmatch(r"[a-z][a-z0-9_]{1,31}", key):
                raise ValueError("invalid source key")
            scan(metadata, key)
        return value

    @field_validator("aliases", "related")
    @classmethod
    def normalize_names(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_list(value, limit=MAX_RELATED, normalize=True)

    @field_validator("ja_aliases")
    @classmethod
    def clean_ja(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _clean_list(value, limit=MAX_ALIASES, normalize=False)

    @field_validator("description")
    @classmethod
    def safe_description(cls, value: str) -> str:
        value = value.strip()
        reject_prompt_source(value, "tag_dictionary.description")
        return value


class TagEntry(BaseModel):
    """Public projection of one dictionary entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    display: str
    category: TagCategory
    aliases: tuple[str, ...] = ()
    ja_aliases: tuple[str, ...] = ()
    description: str = ""
    related: tuple[str, ...] = ()
    post_count: int = 0
    favorite: bool = False
    source: TagSource = "custom"
    sources: dict[str, dict[str, Any]] = Field(default_factory=dict)
    matched: str | None = None

    def with_match(self, matched: str | None) -> TagEntry:
        return self.model_copy(update={"matched": matched})


@dataclass
class TagRecordState:
    """Mutable persisted state shared by the in-memory and PostgreSQL stores."""

    name: str
    category: str
    aliases: tuple[str, ...] = ()
    ja_aliases: tuple[str, ...] = ()
    description: str = ""
    related: tuple[str, ...] = ()
    post_count: int = 0
    favorite: bool = False
    source: str = "custom"
    status: str = "active"
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    updated_at: datetime = field(default_factory=utc_now)

    def entry(self) -> TagEntry:
        return TagEntry(
            name=self.name,
            display=display_tag_name(self.name),
            category=self.category if self.category in TAG_CATEGORIES else "custom",  # type: ignore[arg-type]
            aliases=self.aliases,
            ja_aliases=self.ja_aliases,
            description=self.description,
            related=self.related,
            sources=self.sources,
            post_count=self.post_count,
            favorite=self.favorite,
            source=self.source if self.source in {"builtin", "custom", "imported"} else "custom",  # type: ignore[arg-type]
        )


def search_text_for(name: str, aliases: Sequence[str], ja_aliases: Sequence[str]) -> str:
    return "\n".join([name, *aliases, *(item.casefold() for item in ja_aliases)])


@lru_cache(maxsize=1)
def builtin_entries() -> tuple[TagRecordState, ...]:
    rows: list[TagRecordState] = []
    seen: set[str] = set()
    for filename in ("data/tag_dictionary/starter.json", "data/tag_dictionary/explicit.json"):
        raw = resources.files("generation_studio").joinpath(filename).read_text(encoding="utf-8")
        payload = json.loads(raw)
        for item in payload.get("entries", ()):
            name = normalize_tag_name(item["name"])
            if name in seen:
                continue
            seen.add(name)
            category = item.get("category", "general")
            rows.append(
                TagRecordState(
                    name=name,
                    category=category if category in TAG_CATEGORIES else "general",
                    aliases=_clean_list(item.get("aliases", ()), limit=MAX_ALIASES, normalize=True),
                    ja_aliases=_clean_list(item.get("ja_aliases", ()), limit=MAX_ALIASES, normalize=False),
                    description=item.get("description", ""),
                    related=_clean_list(item.get("related", ()), limit=MAX_RELATED, normalize=True),
                    post_count=int(item.get("post_count", 0)),
                    source="builtin",
                )
            )
    return tuple(rows)


def _match_score(state: TagRecordState, query: str, raw_query: str) -> tuple[float, str | None] | None:
    """Rank one entry for a query; ``None`` means no match."""

    if not query:
        return None
    score: float | None = None
    matched: str | None = None
    name = state.name
    if name == query:
        score = 100
    elif name.startswith(query):
        score = 80
    elif any(part.startswith(query) for part in name.split("_")[1:]):
        score = 60
    elif query in name:
        score = 30
    for alias in state.aliases:
        if alias == query or alias.startswith(query):
            candidate = 55 if alias == query else 50
            if score is None or candidate > score:
                score, matched = candidate, alias
    folded = raw_query.strip().casefold()
    for alias in state.ja_aliases:
        value = alias.casefold()
        if folded and (value.startswith(folded) or folded in value):
            candidate = 58 if value.startswith(folded) else 35
            if score is None or candidate > score:
                score, matched = candidate, alias
    if score is None:
        return None
    score += 40 if state.favorite else 0
    score += 5 if state.source == "custom" else 0
    score += min(20.0, math.log10(state.post_count + 1) * 3)
    return score, matched


def rank_suggestions(states: Iterable[TagRecordState], raw_query: str, limit: int) -> list[TagEntry]:
    query = normalize_query(raw_query)
    ranked: list[tuple[float, str, TagEntry]] = []
    for state in states:
        if state.status != "active":
            continue
        result = _match_score(state, query, raw_query)
        if result is None:
            continue
        score, matched = result
        ranked.append((-score, state.name, state.entry().with_match(matched)))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in ranked[: max(1, min(limit, MAX_SUGGESTIONS))]]


def rank_related(states: Mapping[str, TagRecordState], context: Sequence[str], limit: int) -> list[TagEntry]:
    """Curated related tags of the context tags, plus reverse links.

    The newest context tag (last in the list) is weighted highest.  Tags that
    are already in the context are excluded so the result only proposes
    additions.
    """

    present = set(context)
    scores: dict[str, float] = {}
    for position, name in enumerate(context):
        weight = 1.0 + position / max(1, len(context))
        state = states.get(name)
        if state and state.status == "active":
            for rank, related in enumerate(state.related):
                if related not in present:
                    scores[related] = scores.get(related, 0.0) + weight * (2.0 - rank / max(1, len(state.related)))
    for state in states.values():
        if state.status != "active" or state.name in present:
            continue
        overlap = sum(1 for name in state.related if name in present)
        if overlap:
            scores[state.name] = scores.get(state.name, 0.0) + overlap * 0.75
    ranked: list[tuple[float, str, TagEntry]] = []
    for name, score in scores.items():
        state = states.get(name)
        if state is None:
            entry = TagEntry(name=name, display=display_tag_name(name), category="general", source="builtin")
        elif state.status != "active":
            continue
        else:
            entry = state.entry()
            score += 1.0 if state.favorite else 0.0
        ranked.append((-score, name, entry))
    ranked.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in ranked[: max(1, min(limit, MAX_SUGGESTIONS))]]


@dataclass(frozen=True)
class TagImportResult:
    imported: int
    merged: int
    alias_merged: int
    skipped: int
    errors: tuple[str, ...]

    def as_payload(self) -> dict[str, Any]:
        return {"imported": self.imported, "merged": self.merged, "alias_merged": self.alias_merged, "updated": self.merged, "skipped": self.skipped, "errors": list(self.errors)}

    @property
    def updated(self) -> int:
        return self.merged


def parse_tag_import(content: str, fmt: Literal["csv", "json"]) -> tuple[list[tuple[str, TagEntryInput]], list[str], int]:
    """Parse a tag import without touching storage.

    CSV follows the widely used ``name,category,post_count,"alias1,alias2"``
    tag-autocomplete layout; JSON accepts ``[{"name": ..., ...}]`` or
    ``{"entries": [...]}``.  Returns (rows, errors, skipped).
    """

    if len(content.encode("utf-8")) > MAX_IMPORT_BYTES:
        raise TagDictionaryValidationError("import payload is too large")
    rows: list[tuple[str, TagEntryInput]] = []
    errors: list[str] = []
    skipped = 0

    def add(index: int, name: Any, data: Mapping[str, Any]) -> None:
        nonlocal skipped
        if len(rows) >= MAX_IMPORT_ROWS:
            skipped += 1
            return
        try:
            key = normalize_tag_name(str(name or ""))
            rows.append((key, TagEntryInput.model_validate(data)))
        except Exception as exc:  # noqa: BLE001 - reported per row
            skipped += 1
            if len(errors) < 20:
                errors.append(f"row {index}: {str(exc).splitlines()[0][:160]}")

    if fmt == "csv":
        reader = csv.reader(io.StringIO(content))
        for index, record in enumerate(reader, start=1):
            if not record or not record[0].strip() or record[0].startswith("#"):
                continue
            if index == 1 and record[0].strip().casefold() in {"name", "tag"}:
                continue
            category_raw = record[1].strip() if len(record) > 1 else ""
            category = _CSV_CATEGORY.get(category_raw, category_raw.casefold() if category_raw.casefold() in TAG_CATEGORIES else "general")
            count_raw = record[2].strip() if len(record) > 2 else ""
            aliases = [item for item in (record[3].split(",") if len(record) > 3 else []) if item.strip()]
            ascii_aliases = [item for item in aliases if item.isascii()]
            ja_aliases = [item for item in aliases if not item.isascii()]
            add(
                index,
                record[0],
                {
                    "category": category,
                    "post_count": int(count_raw) if count_raw.isdigit() else 0,
                    "aliases": ascii_aliases,
                    "ja_aliases": ja_aliases,
                },
            )
    else:
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise TagDictionaryValidationError("import JSON is invalid") from exc
        items = payload.get("entries") if isinstance(payload, Mapping) else payload
        if not isinstance(items, list):
            raise TagDictionaryValidationError("import JSON must be a list of entries")
        for index, item in enumerate(items, start=1):
            if not isinstance(item, Mapping):
                skipped += 1
                continue
            data = {key: item[key] for key in ("category", "aliases", "ja_aliases", "description", "related", "post_count", "favorite", "sources") if key in item}
            add(index, item.get("name"), data)
    return rows, errors, skipped


def merge_import_rows(existing: Mapping[str, TagRecordState], rows: Sequence[tuple[str, TagEntryInput]]) -> tuple[dict[str, TagRecordState], tuple[int, int, int], list[str]]:
    """既存の順序と所有権を保持して取込行を畳み込む。"""
    states = dict(existing)
    changes: dict[str, TagRecordState] = {}
    alias_index: dict[str, str] = {}
    for state in states.values():
        if state.status == "active":
            for alias in state.aliases:
                alias_index.setdefault(alias, state.name)
    imported = merged = alias_merged = 0
    failures: list[str] = []
    for index, (name, data) in enumerate(rows, start=1):
        target = name if name in states else alias_index.get(name, name)
        current = states.get(target)
        aliases = tuple(a for a in data.aliases if a != target and (a not in states or a == target))
        if current is not None and current.source != "custom":
            for field_name, old, new, limit in (
                ("aliases", current.aliases, aliases, MAX_ALIASES),
                ("ja_aliases", current.ja_aliases, data.ja_aliases, MAX_ALIASES),
                ("related", current.related, data.related, MAX_RELATED),
            ):
                if len(set(x for x in (*old, *new) if x != target)) > limit:
                    failures.append(f"row {index}: merged {field_name} exceeds limit {limit}")
                    break
            else:
                field_name = ""
            if field_name:
                continue
        if current is None:
            state = TagRecordState(name=target, category=data.category, aliases=aliases, ja_aliases=data.ja_aliases,
                                   description=data.description, related=tuple(x for x in data.related if x != target),
                                   post_count=data.post_count, favorite=data.favorite, sources=dict(data.sources), source="imported")
            imported += 1
        else:
            merged += 1
            if target != name:
                alias_merged += 1
            # 別名経由の行は、本名で記録済みの同じ取込元を上書きしない。
            sources = {**current.sources, **data.sources} if target == name else {**data.sources, **current.sources}
            if current.source == "custom":
                from dataclasses import replace
                state = replace(current, sources=sources, updated_at=utc_now())
            else:
                def union(old: tuple[str, ...], new: tuple[str, ...], limit: int) -> tuple[str, ...]:
                    return tuple(dict.fromkeys(x for x in (*old, *new) if x != target))[:limit]
                state = TagRecordState(name=target,
                    category=data.category if current.category in {"general", "custom"} and data.category not in {"general", "custom"} else current.category,
                    aliases=union(current.aliases, aliases, MAX_ALIASES), ja_aliases=union(current.ja_aliases, data.ja_aliases, MAX_ALIASES),
                    related=union(current.related, data.related, MAX_RELATED), description=current.description or data.description,
                    post_count=max(current.post_count, data.post_count), favorite=current.favorite, source=current.source,
                    status=current.status, sources=sources)
        states[target] = changes[target] = state
        if state.status == "active":
            for alias in state.aliases:
                alias_index.setdefault(alias, target)
    return changes, (imported, merged, alias_merged), failures


def _write_check(scope: ScopeContext) -> None:
    role = scope.role.value if hasattr(scope.role, "value") else str(scope.role)
    if role not in _WRITE_ROLES:
        raise TagDictionaryAccessDenied("tag dictionary changes require owner/admin/editor access")


class InMemoryTagDictionaryStore:
    """Deterministic fake store with the same semantics as the PostgreSQL adapter."""

    is_fake = True

    def __init__(self) -> None:
        self._rows: dict[str, dict[str, TagRecordState]] = {}
        self._lock = asyncio.Lock()

    def _merged(self, scope: ScopeContext) -> dict[str, TagRecordState]:
        merged = {state.name: state for state in builtin_entries()}
        merged.update(self._rows.get(scope.workspace_id, {}))
        return merged

    async def suggest(self, scope: ScopeContext, query: str, *, limit: int = 12, category: str | None = None) -> list[TagEntry]:
        states = self._merged(scope).values()
        if category:
            states = [state for state in states if state.category == category]
        return rank_suggestions(states, query, limit)

    async def related(self, scope: ScopeContext, tags: Sequence[str], *, limit: int = 12) -> list[TagEntry]:
        context = [normalize_tag_name(tag) for tag in tags if isinstance(tag, str) and tag.strip()][:64]
        return rank_related(self._merged(scope), context, limit)

    async def list_entries(
        self,
        scope: ScopeContext,
        *,
        query: str = "",
        category: str | None = None,
        favorite: bool | None = None,
        source: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> tuple[list[TagEntry], int]:
        states = [state for state in self._merged(scope).values() if state.status == "active"]
        return _filter_page(states, query=query, category=category, favorite=favorite, source=source, limit=limit, offset=offset)

    async def upsert(self, scope: ScopeContext, name: str, payload: TagEntryInput | Mapping[str, Any]) -> TagEntry:
        _write_check(scope)
        data = payload if isinstance(payload, TagEntryInput) else TagEntryInput.model_validate(payload)
        key = normalize_tag_name(name)
        async with self._lock:
            rows = self._rows.setdefault(scope.workspace_id, {})
            existing = rows.get(key)
            builtin = next((item for item in builtin_entries() if item.name == key), None)
            source = existing.source if existing and existing.source != "builtin" else ("builtin" if builtin else "custom")
            rows[key] = TagRecordState(
                name=key,
                category=data.category,
                aliases=data.aliases,
                ja_aliases=data.ja_aliases,
                description=data.description,
                related=data.related,
                post_count=data.post_count,
                favorite=data.favorite,
                sources=data.sources if data.sources else (existing.sources if existing else {}),
                source=source,
            )
            return rows[key].entry()

    async def set_favorite(self, scope: ScopeContext, name: str, favorite: bool) -> TagEntry:
        _write_check(scope)
        key = normalize_tag_name(name)
        async with self._lock:
            rows = self._rows.setdefault(scope.workspace_id, {})
            state = rows.get(key)
            if state is None:
                builtin = next((item for item in builtin_entries() if item.name == key), None)
                if builtin is None:
                    raise TagDictionaryNotFound("tag not found")
                state = TagRecordState(**builtin.__dict__)
                rows[key] = state
            if state.status != "active":
                raise TagDictionaryNotFound("tag not found")
            state.favorite = favorite
            state.updated_at = utc_now()
            return state.entry()

    async def delete(self, scope: ScopeContext, name: str) -> None:
        _write_check(scope)
        key = normalize_tag_name(name)
        async with self._lock:
            rows = self._rows.setdefault(scope.workspace_id, {})
            state = rows.get(key)
            builtin = next((item for item in builtin_entries() if item.name == key), None)
            if state is None and builtin is None:
                raise TagDictionaryNotFound("tag not found")
            if builtin is not None:
                # Builtin vocabulary cannot be deleted; hide it in this workspace.
                base = state or TagRecordState(**builtin.__dict__)
                base.status = "deleted"
                base.source = "builtin"
                rows[key] = base
            else:
                rows.pop(key, None)

    async def import_entries(self, scope: ScopeContext, content: str, fmt: Literal["csv", "json"]) -> TagImportResult:
        _write_check(scope)
        parsed, errors, skipped = parse_tag_import(content, fmt)
        async with self._lock:
            rows = self._rows.setdefault(scope.workspace_id, {})
            changes, counts, failures = merge_import_rows(self._merged(scope), parsed)
            rows.update(changes)
        return TagImportResult(*counts, skipped=skipped + len(failures), errors=tuple((errors + failures)[:20]))



def _filter_page(
    states: Sequence[TagRecordState],
    *,
    query: str,
    category: str | None,
    favorite: bool | None,
    source: str | None,
    limit: int,
    offset: int,
) -> tuple[list[TagEntry], int]:
    items = list(states)
    if category:
        items = [state for state in items if state.category == category]
    if favorite is not None:
        items = [state for state in items if state.favorite is favorite]
    if source:
        items = [state for state in items if state.source == source]
    if query.strip():
        ranked = rank_suggestions(items, query, MAX_SUGGESTIONS * 20)
        total = len(ranked)
        return ranked[offset : offset + limit], total
    items.sort(key=lambda state: (not state.favorite, -state.post_count, state.name))
    total = len(items)
    return [state.entry() for state in items[offset : offset + limit]], total


__all__ = [
    "MAX_IMPORT_BYTES",
    "MAX_IMPORT_ROWS",
    "TAG_CATEGORIES",
    "InMemoryTagDictionaryStore",
    "TagDictionaryAccessDenied",
    "TagDictionaryError",
    "TagDictionaryNotFound",
    "TagDictionaryValidationError",
    "TagEntry",
    "TagEntryInput",
    "TagImportResult",
    "TagRecordState",
    "builtin_entries",
    "display_tag_name",
    "normalize_tag_name",
    "parse_tag_import",
    "rank_related",
    "rank_suggestions",
    "search_text_for",
]
