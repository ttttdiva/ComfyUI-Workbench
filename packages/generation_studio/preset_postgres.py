"""Durable PostgreSQL adapter for the Generation Studio Preset domain.

The domain contract and its validation/merge rules live in :mod:`preset`.
This module only supplies the async PostgreSQL identity/revision boundary used
by production.  Stable ``presets`` rows are locked for compare-and-swap
updates; every successful patch appends a new immutable ``preset_revisions``
row.  The adapter deliberately has no in-memory fallback.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Any, Callable

from sqlalchemy import select

from .domain import MembershipRole, ScopeContext, ScopeViolation, utc_now
from .preset import (
    InMemoryPresetStore,
    PRESET_ID_RE,
    PresetAccessDenied,
    PresetCreate,
    PresetError,
    PresetLayerRevision,
    PresetList,
    PresetNotFound,
    PresetPatch,
    PresetRevision,
    PresetRevisionConflict,
    PresetServiceProtocol,
    PresetStack,
    PresetValidationError,
    ResolvedPreset,
    _apply_attachment_ops,
    _canonical_checksum,
    _dedupe_attachments,
    _is_admin,
    _merge_models,
    _model_refs,
    _require_project,
    _scope,
    _sparse_merge,
    _validate_safe_payload,
)


class PresetStoreError(PresetError):
    """Base error for durable Preset storage failures."""


class PresetStoreUnavailable(PresetStoreError):
    """The PostgreSQL Preset schema or session boundary is unavailable."""


def _parts(scope: ScopeContext | Mapping[str, Any]) -> tuple[str, str, str, str]:
    value = _scope(scope)
    _require_project(value)
    role = value.role.value if hasattr(value.role, "value") else str(value.role)
    return value.workspace_id, str(value.project_id), value.principal_id, role


def _write_scope(scope: ScopeContext | Mapping[str, Any]) -> tuple[str, str, str, str]:
    parts = _parts(scope)
    if parts[3] not in {MembershipRole.OWNER.value, MembershipRole.ADMIN.value, MembershipRole.EDITOR.value}:
        raise PresetAccessDenied("preset mutation requires owner/editor access")
    return parts


def _revision_payload(data: Mapping[str, Any]) -> dict[str, Any]:
    """Build the canonical data used by both checksum and API projection."""

    attachments = data.get("attachments") or ()
    normalized = tuple(_dedupe_attachments(attachments))
    payload = {
        "preset_id": data.get("preset_id"),
        "revision": data.get("revision"),
        "workspace_id": data.get("workspace_id"),
        "project_id": data.get("project_id"),
        "owner_principal_id": data.get("owner_principal_id"),
        "name": data.get("name"),
        "description": data.get("description", ""),
        "prompt": data.get("prompt", ""),
        "image_settings": data.get("image_settings") or {},
        "generation_settings": data.get("generation_settings") or {},
        "attachments": [
            item.model_dump(mode="json") if hasattr(item, "model_dump") else item
            for item in normalized
        ],
        "model_id": data.get("model_id"),
        "model_family": data.get("model_family"),
        "metadata": data.get("metadata") or {},
    }
    return payload


def _checksum(data: Mapping[str, Any]) -> str:
    # ``preset._canonical_checksum`` is intentionally shared with the fake
    # implementation, making checksums stable across runtime profiles.
    return _canonical_checksum(_revision_payload(data))


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return utc_now()


class PostgresPresetStore(PresetServiceProtocol):
    """Async SQLAlchemy implementation of :class:`PresetServiceProtocol`."""

    is_fake = False

    def __init__(
        self,
        session_factory: Any,
        *,
        model_compatibility: Callable[[str, str], bool] | None = None,
        session: Any | None = None,
    ) -> None:
        if session_factory is None and session is None:
            raise PresetStoreUnavailable("PostgreSQL Preset store is not configured")
        self.session_factory = session_factory
        self._session = session
        self.model_compatibility = model_compatibility

    @asynccontextmanager
    async def _sessions(self) -> Any:
        """Yield a session without closing an injected test/session owner.

        Production callers provide an ``async_sessionmaker`` (whose result is
        an async context manager).  Contract tests and embedding applications
        may instead inject an already-open ``AsyncSession``; the old adapter
        attempted to use that object as a factory and made the optional
        ``session=`` constructor path depend on SQLAlchemy internals.  This
        wrapper supports both forms and only owns sessions it created.
        """

        if self._session is not None:
            yield self._session
            return
        if self.session_factory is None:
            raise PresetStoreUnavailable("PostgreSQL Preset store is not configured")
        candidate = self.session_factory() if callable(self.session_factory) else self.session_factory
        if hasattr(candidate, "__aenter__") and hasattr(candidate, "__aexit__"):
            async with candidate as session:
                yield session
        else:
            # A lightweight async test double may be directly awaitable or
            # already implement the session methods; do not invent a close
            # lifecycle for it.
            yield candidate

    @staticmethod
    def _models() -> tuple[Any, Any]:
        try:
            from .models import PresetRecord, PresetRevisionRecord
        except (ImportError, AttributeError) as exc:  # pragma: no cover - packaging failure
            raise PresetStoreUnavailable("0024 Preset schema models are not available") from exc
        return PresetRecord, PresetRevisionRecord

    @staticmethod
    def _validate_id(preset_id: str) -> str:
        if not isinstance(preset_id, str) or not PRESET_ID_RE.fullmatch(preset_id):
            raise PresetValidationError("preset_id is invalid")
        return preset_id

    @staticmethod
    def _row_map(row: Any) -> dict[str, Any]:
        if isinstance(row, Mapping):
            return copy.deepcopy(dict(row))
        try:
            return {column.name: getattr(row, column.name) for column in row.__table__.columns}
        except Exception:
            return dict(getattr(row, "__dict__", {}))

    @staticmethod
    def _row(record: Any, values: Mapping[str, Any]) -> Any:
        try:
            columns = {column.name for column in record.__table__.columns}
        except Exception:
            columns = {column.name for column in record.columns}
        filtered: dict[str, Any] = {}
        for key, value in values.items():
            if key not in columns:
                continue
            if isinstance(value, tuple):
                value = list(value)
            elif hasattr(value, "model_dump"):
                value = value.model_dump(mode="json")
            filtered[key] = value
        return record(**filtered) if hasattr(record, "__table__") else filtered

    async def _scalar(self, session: Any, query: Any) -> Any:
        try:
            return await session.scalar(query)
        except AttributeError as exc:  # pragma: no cover - malformed dependency
            raise PresetStoreUnavailable("Preset session does not support scalar queries") from exc

    async def _scalars(self, session: Any, query: Any) -> list[Any]:
        result = await session.scalars(query)
        return list(result)

    @staticmethod
    def _visible(row: Any, parts: tuple[str, str, str, str]) -> bool:
        owner = getattr(row, "owner_principal_id", None)
        return owner == parts[2] or parts[3] in {"owner", "admin", "worker"}

    @staticmethod
    def _mutable(row: Any, parts: tuple[str, str, str, str]) -> bool:
        owner = getattr(row, "owner_principal_id", None)
        return (
            parts[3] in {"owner", "admin", "editor"}
            and (owner == parts[2] or parts[3] in {"owner", "admin"})
        )

    async def _stable(
        self,
        session: Any,
        parts: tuple[str, str, str, str],
        preset_id: str,
        *,
        lock: bool = False,
        include_deleted: bool = False,
    ) -> Any:
        stable, _ = self._models()
        self._validate_id(preset_id)
        query = select(stable).where(
            stable.id == preset_id,
            stable.workspace_id == parts[0],
            stable.project_id == parts[1],
        )
        if not include_deleted:
            query = query.where(stable.status == "active")
        if lock:
            query = query.with_for_update()
        row = await self._scalar(session, query)
        if row is None or not self._visible(row, parts):
            raise PresetNotFound("preset not found")
        return row

    async def _revisions(
        self,
        session: Any,
        stable_row: Any,
        *,
        revision: int | None = None,
    ) -> Any:
        _, revision_record = self._models()
        predicates = [
            revision_record.preset_id == stable_row.id,
            revision_record.workspace_id == stable_row.workspace_id,
            revision_record.project_id == stable_row.project_id,
        ]
        if revision is not None:
            predicates.append(revision_record.revision == revision)
        query = select(revision_record).where(*predicates).order_by(revision_record.revision)
        if revision is not None:
            return await self._scalar(session, query)
        return await self._scalars(session, query)

    @staticmethod
    def _data_from_rows(stable_row: Any, revision_row: Any) -> dict[str, Any]:
        return {
            "revision_id": str(revision_row.id),
            "preset_id": str(stable_row.id),
            "revision": int(revision_row.revision),
            "workspace_id": str(stable_row.workspace_id),
            "project_id": str(stable_row.project_id),
            "owner_principal_id": str(stable_row.owner_principal_id),
            "name": revision_row.name,
            "description": revision_row.description or "",
            "prompt": copy.deepcopy(revision_row.prompt_json),
            "image_settings": copy.deepcopy(revision_row.image_settings_json or {}),
            "generation_settings": copy.deepcopy(revision_row.generation_settings_json or {}),
            "attachments": tuple(_dedupe_attachments(revision_row.attachments_json or ())),
            "model_id": revision_row.model_id,
            "model_family": revision_row.model_family,
            "metadata": copy.deepcopy(revision_row.metadata_json or {}),
            "checksum": str(revision_row.checksum),
            "created_at": _as_datetime(revision_row.created_at),
        }

    @classmethod
    def _revision_model(cls, stable_row: Any, revision_row: Any) -> PresetRevision:
        data = cls._data_from_rows(stable_row, revision_row)
        expected = _checksum(data)
        if expected != data["checksum"]:
            # A manually altered JSONB row must never be accepted as a valid
            # semantic preset; callers receive a fail-closed storage error.
            raise PresetStoreUnavailable("preset revision checksum mismatch")
        try:
            return PresetRevision.model_validate(data)
        except Exception as exc:
            raise PresetStoreUnavailable("persisted preset revision is invalid") from exc

    async def _latest_model(self, session: Any, stable_row: Any) -> PresetRevision:
        revision_row = await self._revisions(session, stable_row, revision=None)
        if not revision_row:
            raise PresetStoreUnavailable("preset has no immutable revision")
        latest_id = str(stable_row.latest_revision_id)
        latest = next((item for item in revision_row if str(item.id) == latest_id), None)
        if latest is None:
            raise PresetStoreUnavailable("preset latest revision pointer is invalid")
        model = self._revision_model(stable_row, latest)
        # Legacy rows may predate the scoped attachment write check.  Recheck
        # them on every read so an old guessed/cross-project reference cannot
        # escape through GET/list or be used by a compatibility caller.
        await self._validate_attachment_scope(
            session,
            (str(stable_row.workspace_id), str(stable_row.project_id), "", ""),
            model.attachments,
        )
        return model

    async def _validate_attachment_scope(
        self,
        session: Any,
        parts: tuple[str, str, str, str],
        attachments: Sequence[Any],
    ) -> None:
        """Re-check Asset/OutputVersion references in the caller's scope.

        Preset JSON stores opaque references rather than foreign-key columns,
        so syntactic ``ast_``/``outv_`` validation alone would allow a guessed
        id from another project to be persisted.  Resolve every scoped ref at
        the write boundary and pin its checksum when one is supplied.  A
        missing table/DB is an unavailable durable store, never a reason to
        accept an unverified attachment.
        """

        if not attachments:
            return
        try:
            from .models import Asset, OutputVersion
        except (ImportError, AttributeError) as exc:  # pragma: no cover - packaging failure
            raise PresetStoreUnavailable("Asset reference models are unavailable") from exc
        for attachment in attachments:
            asset_id = getattr(attachment, "asset_id", None)
            output_version_id = getattr(attachment, "output_version_id", None)
            checksum = getattr(attachment, "checksum", None)
            if asset_id:
                asset = await self._scalar(
                    session,
                    select(Asset).where(
                        Asset.id == asset_id,
                        Asset.workspace_id == parts[0],
                        Asset.project_id == parts[1],
                    ),
                )
                if asset is None or getattr(asset, "state", None) != "ready" or getattr(asset, "trashed_at", None) is not None:
                    raise PresetValidationError("attachment asset is missing or not ready in this project")
                if checksum and checksum != getattr(asset, "checksum", None):
                    raise PresetValidationError("attachment checksum does not match the scoped asset")
            if output_version_id:
                output = await self._scalar(
                    session,
                    select(OutputVersion).where(
                        OutputVersion.id == output_version_id,
                        OutputVersion.workspace_id == parts[0],
                        OutputVersion.project_id == parts[1],
                    ),
                )
                if output is None or getattr(output, "immutable", True) is not True:
                    raise PresetValidationError("attachment output version is missing in this project")
                if checksum and checksum != getattr(output, "checksum", None):
                    raise PresetValidationError("attachment checksum does not match the scoped output")

    async def create(
        self,
        scope: ScopeContext | Mapping[str, Any],
        payload: PresetCreate | Mapping[str, Any],
    ) -> PresetRevision:
        parts = _write_scope(scope)
        typed = payload if isinstance(payload, PresetCreate) else PresetCreate.model_validate(payload)
        stable, revision_record = self._models()
        preset_id = self._new_id("pst")
        revision_id = self._new_id("psr")
        now = utc_now()
        values = typed.model_dump(mode="python")
        values.update(
            {
                "preset_id": preset_id,
                "revision": 1,
                "workspace_id": parts[0],
                "project_id": parts[1],
                "owner_principal_id": parts[2],
                "revision_id": revision_id,
                "created_at": now,
            }
        )
        if values.get("prompt") is None:
            values["prompt"] = ""
        values["attachments"] = tuple(_dedupe_attachments(values.get("attachments") or ()))
        values["checksum"] = _checksum(values)
        async with self._sessions() as session:
            async with session.begin():
                await self._validate_attachment_scope(session, parts, values["attachments"])
                session.add(
                    self._row(
                        stable,
                        {
                            "id": preset_id,
                            "workspace_id": parts[0],
                            "project_id": parts[1],
                            "owner_principal_id": parts[2],
                            "latest_revision_id": revision_id,
                            "status": "active",
                            "deleted_at": None,
                            "created_at": now,
                            "updated_at": now,
                        },
                    )
                )
                session.add(
                    self._row(
                        revision_record,
                        {
                            "id": revision_id,
                            "preset_id": preset_id,
                            "workspace_id": parts[0],
                            "project_id": parts[1],
                            "owner_principal_id": parts[2],
                            "revision": 1,
                            "name": values["name"],
                            "description": values.get("description", ""),
                            "prompt_json": values.get("prompt", ""),
                            "image_settings_json": values.get("image_settings", {}),
                            "generation_settings_json": values.get("generation_settings", {}),
                            "attachments_json": [item.model_dump(mode="json") for item in values["attachments"]],
                            "model_id": values.get("model_id"),
                            "model_family": values.get("model_family"),
                            "metadata_json": values.get("metadata", {}),
                            "checksum": values["checksum"],
                            "immutable": True,
                            "created_by_principal_id": parts[2],
                            "created_at": now,
                        },
                    )
                )
                await session.flush()
                # Building directly from the values avoids an extra roundtrip
                # while still returning the exact frozen domain projection.
                stable_obj = await self._stable(session, parts, preset_id)
                rev_obj = await self._revisions(session, stable_obj, revision=1)
                return self._revision_model(stable_obj, rev_obj)

    @staticmethod
    def _new_id(prefix: str) -> str:
        # Import lazily to retain the domain's opaque ID alphabet and length.
        from .domain import opaque_id

        return opaque_id(prefix)

    async def get(self, scope: ScopeContext | Mapping[str, Any], preset_id: str) -> PresetRevision:
        parts = _parts(scope)
        async with self._sessions() as session:
            stable = await self._stable(session, parts, preset_id)
            return await self._latest_model(session, stable)

    async def get_revision(
        self,
        scope: ScopeContext | Mapping[str, Any],
        preset_id: str,
        revision: int,
    ) -> PresetRevision:
        parts = _parts(scope)
        if not isinstance(revision, int) or revision < 1:
            raise PresetNotFound("preset revision not found")
        async with self._sessions() as session:
            stable = await self._stable(session, parts, preset_id)
            row = await self._revisions(session, stable, revision=revision)
            if row is None:
                raise PresetNotFound("preset revision not found")
            return self._revision_model(stable, row)

    async def get_revision_by_id(
        self,
        scope: ScopeContext | Mapping[str, Any],
        preset_id: str,
        revision_id: str,
    ) -> PresetRevision:
        parts = _parts(scope)
        if not isinstance(revision_id, str) or not revision_id.startswith("psr_"):
            raise PresetNotFound("preset revision not found")
        stable_model, revision_record = self._models()
        async with self._sessions() as session:
            stable = await self._stable(session, parts, preset_id)
            row = await self._scalar(
                session,
                select(revision_record).where(
                    revision_record.preset_id == stable.id,
                    revision_record.id == revision_id,
                    revision_record.workspace_id == parts[0],
                    revision_record.project_id == parts[1],
                ).limit(1),
            )
            if row is None:
                raise PresetNotFound("preset revision not found")
            return self._revision_model(stable, row)

    async def list(
        self,
        scope: ScopeContext | Mapping[str, Any],
        *,
        include_deleted: bool = False,
    ) -> PresetList:
        del include_deleted  # InMemory semantics intentionally hide tombstones.
        parts = _parts(scope)
        stable, _ = self._models()
        async with self._sessions() as session:
            predicates = [
                stable.workspace_id == parts[0],
                stable.project_id == parts[1],
                stable.status == "active",
            ]
            if parts[3] not in {"owner", "admin", "worker"}:
                predicates.append(stable.owner_principal_id == parts[2])
            rows = await self._scalars(session, select(stable).where(*predicates).order_by(stable.id))
            values: list[PresetRevision] = []
            for row in rows:
                values.append(await self._latest_model(session, row))
            values.sort(key=lambda item: (item.name.casefold(), item.preset_id))
            return PresetList(items=tuple(values), total=len(values))

    async def patch(
        self,
        scope: ScopeContext | Mapping[str, Any],
        preset_id: str,
        patch: PresetPatch | Mapping[str, Any],
        *,
        expected_revision: int | None = None,
    ) -> PresetRevision:
        parts = _write_scope(scope)
        typed = patch if isinstance(patch, PresetPatch) else PresetPatch.model_validate(patch)
        stable, revision_record = self._models()
        async with self._sessions() as session:
            async with session.begin():
                row = await self._stable(session, parts, preset_id, lock=True)
                if not self._mutable(row, parts):
                    raise PresetAccessDenied("preset mutation requires owner/editor access")
                current = await self._latest_model(session, row)
                if expected_revision is not None and expected_revision != current.revision:
                    raise PresetRevisionConflict("preset revision is stale")
                data = current.model_dump(mode="python")
                for field in ("name", "description", "prompt", "model_id", "model_family", "metadata"):
                    if typed.supplied(field):
                        data[field] = copy.deepcopy(getattr(typed, field))
                for field in ("image_settings", "generation_settings"):
                    if typed.supplied(field):
                        value = getattr(typed, field)
                        data[field] = {} if value is None else _sparse_merge(data[field], value)
                if typed.supplied("attachments"):
                    value = typed.attachments
                    if value is None:
                        data["attachments"] = ()
                    elif isinstance(value, Mapping):
                        data["attachments"] = tuple(_apply_attachment_ops(data.get("attachments", ()), value))
                    else:
                        data["attachments"] = tuple(_dedupe_attachments(value))
                _validate_safe_payload(data, "preset")
                if data.get("prompt") is None:
                    data["prompt"] = ""
                data["revision"] = current.revision + 1
                data["revision_id"] = self._new_id("psr")
                data["created_at"] = utc_now()
                data["attachments"] = tuple(_dedupe_attachments(data.get("attachments", ())))
                data["checksum"] = _checksum(data)
                await self._validate_attachment_scope(session, parts, data["attachments"])
                session.add(
                    self._row(
                        revision_record,
                        {
                            "id": data["revision_id"],
                            "preset_id": current.preset_id,
                            "workspace_id": current.workspace_id,
                            "project_id": current.project_id,
                            "owner_principal_id": current.owner_principal_id,
                            "revision": data["revision"],
                            "name": data["name"],
                            "description": data.get("description", ""),
                            "prompt_json": data.get("prompt", ""),
                            "image_settings_json": data.get("image_settings", {}),
                            "generation_settings_json": data.get("generation_settings", {}),
                            "attachments_json": [item.model_dump(mode="json") for item in data["attachments"]],
                            "model_id": data.get("model_id"),
                            "model_family": data.get("model_family"),
                            "metadata_json": data.get("metadata", {}),
                            "checksum": data["checksum"],
                            "immutable": True,
                            "created_by_principal_id": parts[2],
                            "created_at": data["created_at"],
                        },
                    )
                )
                row.latest_revision_id = data["revision_id"]
                row.updated_at = utc_now()
                await session.flush()
                return PresetRevision.model_validate(data)

    async def _load_stack_layers(
        self,
        parts: tuple[str, str, str, str],
        preset_ids: Sequence[str],
    ) -> list[PresetRevision]:
        """Read and lock the complete stack in one transaction.

        Resolving each layer through ``get`` would open a separate session,
        allowing a concurrent patch to produce a checksum describing a mixed
        set of revisions.  Stable rows are locked in caller order and their
        immutable latest revisions are read from one transaction instead.
        """

        async with self._sessions() as session:
            async with session.begin():
                by_id: dict[str, PresetRevision] = {}
                # Lock in deterministic order to avoid deadlocks when two
                # callers resolve the same stack with opposite layer order.
                for preset_id in sorted(set(preset_ids)):
                    stable = await self._stable(session, parts, preset_id, lock=True)
                    by_id[preset_id] = await self._latest_model(session, stable)
                layers = [by_id[preset_id] for preset_id in preset_ids]
                attachments = [attachment for layer in layers for attachment in layer.attachments]
                await self._validate_attachment_scope(session, parts, attachments)
                return layers

    async def delete(self, scope: ScopeContext | Mapping[str, Any], preset_id: str) -> dict[str, Any]:
        parts = _write_scope(scope)
        async with self._sessions() as session:
            async with session.begin():
                row = await self._stable(session, parts, preset_id, lock=True)
                if not self._mutable(row, parts):
                    raise PresetAccessDenied("preset mutation requires owner/editor access")
                current = await self._latest_model(session, row)
                row.status = "deleted"
                row.deleted_at = utc_now()
                row.updated_at = utc_now()
                await session.flush()
                return {"preset_id": current.preset_id, "deleted": True, "revision": current.revision}

    async def resolve_stack(
        self,
        scope: ScopeContext | Mapping[str, Any],
        preset_ids: Sequence[str] | PresetStack,
        *,
        local_override: Mapping[str, Any] | None = None,
        model_compatibility: Callable[[str, str], bool] | None = None,
    ) -> ResolvedPreset:
        value = _scope(scope)
        _require_project(value)
        stack = (
            preset_ids
            if isinstance(preset_ids, PresetStack)
            else PresetStack(preset_ids=tuple(preset_ids), local_override=dict(local_override or {}))
        )
        override = _sparse_merge(stack.local_override, local_override or {})
        _validate_safe_payload(override, "preset.stack.local_override")
        parts = _parts(value)
        layers = await self._load_stack_layers(parts, stack.preset_ids)
        prompt: Any = ""
        image: dict[str, Any] = {}
        generation: dict[str, Any] = {}
        metadata: dict[str, Any] = {}
        attachments: list[Any] = []
        model_id: str | None = None
        model_family: str | None = None
        compatibility = self.model_compatibility or model_compatibility
        for layer in layers:
            candidate_id, candidate_family = _model_refs(layer)
            model_id, model_family = _merge_models(model_id, model_family, candidate_id, candidate_family, compatibility)
            if layer.prompt not in (None, "", {}):
                prompt = _sparse_merge(prompt, layer.prompt) if isinstance(prompt, Mapping) and isinstance(layer.prompt, Mapping) else copy.deepcopy(layer.prompt)
            image = _sparse_merge(image, layer.image_settings)
            generation = _sparse_merge(generation, layer.generation_settings)
            metadata = _sparse_merge(metadata, layer.metadata)
            attachments = _dedupe_attachments([*attachments, *layer.attachments])
        if override:
            candidate_id, candidate_family = _model_refs(override)
            model_id, model_family = _merge_models(model_id, model_family, candidate_id, candidate_family, compatibility)
            if "prompt" in override:
                prompt = _sparse_merge(prompt, override["prompt"]) if isinstance(prompt, Mapping) and isinstance(override["prompt"], Mapping) else copy.deepcopy(override["prompt"])
            if isinstance(override.get("image_settings"), Mapping):
                image = _sparse_merge(image, override["image_settings"])
            if isinstance(override.get("generation_settings"), Mapping):
                generation = _sparse_merge(generation, override["generation_settings"])
            if isinstance(override.get("metadata"), Mapping):
                metadata = _sparse_merge(metadata, override["metadata"])
            if "attachments" in override:
                value = override["attachments"]
                attachments = [] if value is None else _apply_attachment_ops(attachments, value) if isinstance(value, Mapping) else _dedupe_attachments(value)
        if attachments:
            # Layer reads are atomic above; validate any local override refs at
            # the final merge boundary as well so an unverified attachment can
            # never be smuggled in through a caller-owned stack override.
            async with self._sessions() as session:
                async with session.begin():
                    await self._validate_attachment_scope(session, parts, attachments)
        layer_revisions = tuple(
            PresetLayerRevision(
                preset_id=layer.preset_id,
                revision_id=layer.revision_id,
                revision=layer.revision,
                checksum=layer.checksum,
                stack_order=index,
            )
            for index, layer in enumerate(layers)
        )
        payload = {
            "prompt": prompt,
            "image_settings": image,
            "generation_settings": generation,
            "attachments": tuple(attachments),
            "model_id": model_id,
            "model_family": model_family,
            "metadata": metadata,
            "layers": tuple(stack.preset_ids),
            "layer_revisions": tuple(item.model_dump(mode="json") for item in layer_revisions),
        }
        payload["checksum"] = _canonical_checksum(payload)
        return ResolvedPreset.model_validate(payload)

def production_preset_store(
    session_factory: Any = None,
    *,
    fake_runtime: bool = False,
) -> InMemoryPresetStore | PostgresPresetStore:
    """Select an explicit fake store or fail-closed durable production store."""

    if fake_runtime:
        return InMemoryPresetStore()
    if session_factory is None:
        raise PresetStoreUnavailable("PostgreSQL Preset store is not configured")
    return PostgresPresetStore(session_factory)


__all__ = [
    "PostgresPresetStore",
    "PresetStoreError",
    "PresetStoreUnavailable",
    "production_preset_store",
]
