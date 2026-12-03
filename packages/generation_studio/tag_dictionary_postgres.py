"""Durable PostgreSQL adapter for the workspace Tag Dictionary (migration 0053).

Ranking, validation and import parsing are shared with
:class:`~generation_studio.tag_dictionary.InMemoryTagDictionaryStore`; this
adapter only selects candidates and persists rows.  It has no in-memory
fallback: a missing schema fails closed as unavailable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any, Literal

from sqlalchemy import func, or_, select, text
from sqlalchemy.dialects.postgresql import insert

from .domain import ScopeContext, utc_now
from .tag_dictionary import (
    MAX_SUGGESTIONS,
    TagDictionaryError,
    TagDictionaryNotFound,
    TagEntry,
    TagEntryInput,
    TagImportResult,
    TagRecordState,
    _filter_page,
    _write_check,
    builtin_entries,
    merge_import_rows,
    normalize_query,
    normalize_tag_name,
    parse_tag_import,
    rank_related,
    rank_suggestions,
    search_text_for,
)

_CANDIDATE_LIMIT = 400
_IMPORT_CHUNK = 1_000


class TagDictionaryStoreUnavailable(TagDictionaryError):
    """The PostgreSQL Tag Dictionary schema or session is unavailable."""


def _record() -> Any:
    try:
        from .models import TagDictionaryEntryRecord
    except (ImportError, AttributeError) as exc:  # pragma: no cover - packaging failure
        raise TagDictionaryStoreUnavailable("0053 Tag Dictionary schema is not available") from exc
    return TagDictionaryEntryRecord


def _state(row: Any) -> TagRecordState:
    return TagRecordState(
        name=row.name,
        category=row.category,
        aliases=tuple(row.aliases or ()),
        ja_aliases=tuple(row.ja_aliases or ()),
        description=row.description or "",
        related=tuple(row.related or ()),
        post_count=int(row.post_count or 0),
        favorite=bool(row.favorite),
        source=row.source,
        status=row.status,
        sources=row.sources or {},
        updated_at=row.updated_at or utc_now(),
    )


def _values(workspace_id: str, state: TagRecordState) -> dict[str, Any]:
    return {
        "workspace_id": workspace_id,
        "name": state.name,
        "category": state.category,
        "aliases": list(state.aliases),
        "ja_aliases": list(state.ja_aliases),
        "description": state.description,
        "related": list(state.related),
        "post_count": state.post_count,
        "favorite": state.favorite,
        "source": state.source,
        "status": state.status,
        "sources": state.sources,
        "search_text": search_text_for(state.name, state.aliases, state.ja_aliases),
        "updated_at": utc_now(),
    }


class PostgresTagDictionaryStore:
    is_fake = False

    def __init__(self, session_factory: Any) -> None:
        if session_factory is None:
            raise TagDictionaryStoreUnavailable("PostgreSQL Tag Dictionary store is not configured")
        self.session_factory = session_factory

    @asynccontextmanager
    async def _session(self) -> Any:
        candidate = self.session_factory()
        async with candidate as session:
            yield session

    async def _rows(self, session: Any, workspace_id: str, *, names: Sequence[str] | None = None, query: str | None = None, include_deleted: bool = True) -> list[TagRecordState]:
        record = _record()
        stmt = select(record).where(record.workspace_id == workspace_id)
        if not include_deleted:
            stmt = stmt.where(record.status == "active")
        if names is not None:
            if not names:
                return []
            stmt = stmt.where(record.name.in_(list(names)))
        if query is not None:
            folded = query.casefold()
            stmt = stmt.where(or_(func.strpos(record.search_text, normalize_query(query)) > 0, func.strpos(record.search_text, folded) > 0))
            stmt = stmt.order_by(record.favorite.desc(), record.post_count.desc(), record.name).limit(_CANDIDATE_LIMIT)
        return [_state(row) for row in (await session.scalars(stmt))]

    @staticmethod
    def _merge(rows: Sequence[TagRecordState], *, builtin: Sequence[TagRecordState] | None = None) -> dict[str, TagRecordState]:
        merged = {state.name: state for state in (builtin if builtin is not None else builtin_entries())}
        merged.update({state.name: state for state in rows})
        return merged

    async def suggest(self, scope: ScopeContext, query: str, *, limit: int = 12, category: str | None = None) -> list[TagEntry]:
        if not normalize_query(query):
            return []
        async with self._session() as session:
            rows = await self._rows(session, scope.workspace_id, query=query)
            # Overrides of builtin entries must be known even when they do not
            # match the query (e.g. a hidden builtin tag).
            overrides = await self._rows(session, scope.workspace_id, names=[state.name for state in builtin_entries()])
        merged = self._merge([*overrides, *rows])
        states = list(merged.values())
        if category:
            states = [state for state in states if state.category == category]
        return rank_suggestions(states, query, limit)

    async def related(self, scope: ScopeContext, tags: Sequence[str], *, limit: int = 12) -> list[TagEntry]:
        context = [normalize_tag_name(tag) for tag in tags if isinstance(tag, str) and tag.strip()][:64]
        if not context:
            return []
        async with self._session() as session:
            record = _record()
            direct = await self._rows(session, scope.workspace_id, names=context)
            related_names = {name for state in direct for name in state.related}
            related_names.update(name for state in builtin_entries() if state.name in context for name in state.related)
            # Reverse links: rows whose curated related list mentions a context tag.
            reverse_stmt = (
                select(record)
                .where(record.workspace_id == scope.workspace_id, record.status == "active")
                .where(or_(*[record.related.contains([name]) for name in context]))
                .limit(_CANDIDATE_LIMIT)
            )
            reverse = [_state(row) for row in (await session.scalars(reverse_stmt))]
            targets = await self._rows(session, scope.workspace_id, names=sorted(related_names))
        merged = self._merge([*direct, *reverse, *targets])
        return rank_related(merged, context, limit)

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
        record = _record()
        async with self._session() as session:
            if query.strip():
                rows = await self._rows(session, scope.workspace_id, query=query)
                overrides = await self._rows(session, scope.workspace_id, names=[state.name for state in builtin_entries()])
                merged = self._merge([*overrides, *rows])
                states = [state for state in merged.values() if state.status == "active"]
                return _filter_page(states, query=query, category=category, favorite=favorite, source=source, limit=limit, offset=offset)
            stmt = select(record).where(record.workspace_id == scope.workspace_id)
            count_stmt = select(func.count()).select_from(record).where(record.workspace_id == scope.workspace_id, record.status == "active")
            if category:
                stmt = stmt.where(record.category == category)
                count_stmt = count_stmt.where(record.category == category)
            if favorite is not None:
                stmt = stmt.where(record.favorite.is_(favorite))
                count_stmt = count_stmt.where(record.favorite.is_(favorite))
            if source:
                stmt = stmt.where(record.source == source)
                count_stmt = count_stmt.where(record.source == source)
            rows = [_state(row) for row in await session.scalars(stmt.order_by(record.favorite.desc(), record.post_count.desc(), record.name).limit(offset + limit + len(builtin_entries())))]
            db_total = int(await session.scalar(count_stmt) or 0)
        persisted = {state.name for state in rows}
        builtin = [state for state in builtin_entries() if state.name not in persisted]
        visible_builtin = [
            state for state in builtin
            if (not category or state.category == category)
            and (favorite is None or state.favorite is favorite)
            and (not source or state.source == source)
        ]
        states = [state for state in [*rows, *visible_builtin] if state.status == "active"]
        entries, _ = _filter_page(states, query="", category=None, favorite=None, source=None, limit=limit, offset=offset)
        return entries, db_total + len(visible_builtin)

    async def _get(self, session: Any, workspace_id: str, name: str, *, lock: bool = False) -> Any:
        record = _record()
        stmt = select(record).where(record.workspace_id == workspace_id, record.name == name)
        if lock:
            stmt = stmt.with_for_update()
        return await session.scalar(stmt)

    @staticmethod
    async def _lock_workspace(session: Any, workspace_id: str) -> None:
        await session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:workspace, 0))"), {"workspace": workspace_id})

    async def _upsert_state(self, session: Any, workspace_id: str, state: TagRecordState) -> None:
        record = _record()
        values = _values(workspace_id, state)
        stmt = insert(record.__table__).values(**values)
        update = {key: stmt.excluded[key] for key in values if key not in {"workspace_id", "name"}}
        await session.execute(stmt.on_conflict_do_update(index_elements=["workspace_id", "name"], set_=update))

    async def upsert(self, scope: ScopeContext, name: str, payload: TagEntryInput | Mapping[str, Any]) -> TagEntry:
        _write_check(scope)
        data = payload if isinstance(payload, TagEntryInput) else TagEntryInput.model_validate(payload)
        key = normalize_tag_name(name)
        builtin = any(state.name == key for state in builtin_entries())
        async with self._session() as session:
            async with session.begin():
                await self._lock_workspace(session, scope.workspace_id)
                existing = await self._get(session, scope.workspace_id, key, lock=True)
                source = existing.source if existing is not None and existing.source != "builtin" else ("builtin" if builtin else "custom")
                state = TagRecordState(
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
                await self._upsert_state(session, scope.workspace_id, state)
        return state.entry()

    async def set_favorite(self, scope: ScopeContext, name: str, favorite: bool) -> TagEntry:
        _write_check(scope)
        key = normalize_tag_name(name)
        async with self._session() as session, session.begin():
            await self._lock_workspace(session, scope.workspace_id)
            row = await self._get(session, scope.workspace_id, key, lock=True)
            if row is None:
                builtin = next((state for state in builtin_entries() if state.name == key), None)
                if builtin is None:
                    raise TagDictionaryNotFound("tag not found")
                state = TagRecordState(**builtin.__dict__)
            else:
                state = _state(row)
            if state.status != "active":
                raise TagDictionaryNotFound("tag not found")
            state.favorite = favorite
            await self._upsert_state(session, scope.workspace_id, state)
        return state.entry()

    async def delete(self, scope: ScopeContext, name: str) -> None:
        _write_check(scope)
        key = normalize_tag_name(name)
        builtin = next((state for state in builtin_entries() if state.name == key), None)
        record = _record()
        async with self._session() as session:
            async with session.begin():
                await self._lock_workspace(session, scope.workspace_id)
                row = await self._get(session, scope.workspace_id, key, lock=True)
                if row is None and builtin is None:
                    raise TagDictionaryNotFound("tag not found")
                if builtin is not None:
                    state = _state(row) if row is not None else TagRecordState(**builtin.__dict__)
                    state.status = "deleted"
                    state.source = "builtin"
                    await self._upsert_state(session, scope.workspace_id, state)
                else:
                    await session.execute(record.__table__.delete().where(record.workspace_id == scope.workspace_id, record.name == key))

    async def import_entries(self, scope: ScopeContext, content: str, fmt: Literal["csv", "json"]) -> TagImportResult:
        _write_check(scope)
        parsed, errors, skipped = parse_tag_import(content, fmt)
        record = _record()
        async with self._session() as session, session.begin():
            # 同一 workspace の並列 import を直列化し、別名の競合を防ぐ。
            await self._lock_workspace(session, scope.workspace_id)
            db_rows = await session.scalars(select(record).where(record.workspace_id == scope.workspace_id).with_for_update())
            existing = self._merge([_state(row) for row in db_rows])
            changes, counts, failures = merge_import_rows(existing, parsed)
            batch = [_values(scope.workspace_id, state) for state in changes.values()]
            for start in range(0, len(batch), _IMPORT_CHUNK):
                stmt = insert(record.__table__).values(batch[start : start + _IMPORT_CHUNK])
                update = {key: stmt.excluded[key] for key in batch[0] if key not in {"workspace_id", "name"}}
                await session.execute(stmt.on_conflict_do_update(index_elements=["workspace_id", "name"], set_=update))
        return TagImportResult(*counts, skipped=skipped + len(failures), errors=tuple((errors + failures)[:20]))



__all__ = ["MAX_SUGGESTIONS", "PostgresTagDictionaryStore", "TagDictionaryStoreUnavailable"]
