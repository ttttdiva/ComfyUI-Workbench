"""Durable repository seams for Handoff and Case Bundle records.

The domain services in :mod:`handoff` and :mod:`case_bundle` intentionally use
an in-memory reference store.  This module supplies the next boundary without
coupling those services to concrete SQLAlchemy ORM rows or migrations:

* typed async repository protocols and immutable row projections;
* an in-memory durable snapshot adapter with atomic copy-on-write transactions;
* scope-safe idempotency, optimistic versions, event/outbox hooks and keyset
  receipt listing;
* an injected SQLAlchemy session/row-loader/factory adapter for later wiring.

No SQLite fallback, raw filesystem path, secret, provider URL or ComfyUI graph
is accepted.  Cross-scope reads intentionally return the same not-found error
as missing records so existence cannot be inferred by a caller.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import inspect
import json
import re
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain import (
    IdempotencyConflict,
    ScopeContext,
    ScopeViolation,
    body_digest,
    opaque_id,
)
from .security import reject_secret_or_path

T = TypeVar("T")


class RepositoryError(Exception):
    """Base repository boundary failure."""


class RepositoryNotFound(RepositoryError, LookupError):
    """Missing or cross-scope resource (same public semantics for both)."""


class RepositoryConflict(RepositoryError):
    """Optimistic version or duplicate resource conflict."""


class RepositoryTransactionError(RepositoryError):
    """Atomic transaction callback failed and was rolled back."""


class RepositoryValidationError(RepositoryError):
    """Unsafe or malformed persistence projection."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise RepositoryValidationError("timestamp must include timezone")
    return value.astimezone(timezone.utc)


_SAFE_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

# Repository rows are shared by Handoff, Case Bundle and Run adapters, so the
# state machine accepts their canonical lifecycle labels while rejecting
# arbitrary client-provided transitions.  Terminal states may be replayed as
# idempotent no-op transitions but cannot move to a different state.
_RECEIPT_TRANSITIONS: dict[str, frozenset[str]] = {
    "draft": frozenset({"draft", "accepted", "confirmed", "rejected", "failed"}),
    "accepted": frozenset({"accepted", "confirmed", "rejected", "failed"}),
    "confirmed": frozenset({"confirmed", "completed", "rejected", "failed", "rolled_back"}),
    "executing": frozenset({"executing", "completed", "failed", "cancelled"}),
    "completed": frozenset({"completed"}),
    "rejected": frozenset({"rejected"}),
    "failed": frozenset({"failed"}),
    "cancelled": frozenset({"cancelled"}),
    "rolled_back": frozenset({"rolled_back"}),
}
_IMPORT_TRANSITIONS: dict[str, frozenset[str]] = {
    "imported": frozenset({"imported", "rolled_back"}),
    "rolled_back": frozenset({"rolled_back"}),
}


def _validate_transition(kind: str, current: str, target: str) -> None:
    transitions = _RECEIPT_TRANSITIONS if kind == "receipt" else _IMPORT_TRANSITIONS
    if target not in transitions.get(current, frozenset()):
        raise RepositoryConflict(f"invalid {kind} state transition: {current} -> {target}")


def _safe_payload(value: Any, field: str = "payload") -> dict[str, Any]:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    if not isinstance(value, Mapping):
        raise RepositoryValidationError(f"{field} must be an object")
    try:
        reject_secret_or_path(value, field)
        payload = json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))
    except (TypeError, ValueError) as exc:
        raise RepositoryValidationError(f"{field} is not a safe JSON object") from exc
    if not isinstance(payload, dict):
        raise RepositoryValidationError(f"{field} must be an object")
    return payload


class ReceiptRow(BaseModel):
    """Persistence-neutral immutable receipt projection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    receipt_id: str
    kind: str = Field(min_length=1, max_length=64)
    workspace_id: str
    project_id: str
    principal_id: str
    idempotency_key: str = Field(min_length=8, max_length=256)
    digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: str = Field(min_length=1, max_length=64)
    version: int = Field(default=1, ge=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @field_validator("idempotency_key")
    @classmethod
    def safe_key(cls, value: str) -> str:
        if not _SAFE_KEY.fullmatch(value):
            raise ValueError("invalid repository idempotency key")
        return value

    @model_validator(mode="after")
    def safe_projection(self) -> "ReceiptRow":
        if _utc(self.created_at) > _utc(self.updated_at):
            raise ValueError("receipt updated_at precedes created_at")
        _safe_payload(self.payload, "receipt.payload")
        return self


class ImportRow(BaseModel):
    """Persistence-neutral imported record; only these rows are rollbackable."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    import_id: str
    receipt_id: str
    kind: str = Field(min_length=1, max_length=64)
    bundle_id: str | None = None
    workspace_id: str
    project_id: str
    principal_id: str
    source_entry_id: str | None = None
    asset_id: str | None = None
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    status: str = Field(default="imported", pattern=r"^(imported|rolled_back)$")
    version: int = Field(default=1, ge=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)
    rolled_back_at: datetime | None = None

    @model_validator(mode="after")
    def safe_projection(self) -> "ImportRow":
        _safe_payload(self.payload, "import.payload")
        if self.rolled_back_at is not None and self.status != "rolled_back":
            raise ValueError("rolled_back_at requires rolled_back status")
        return self


class EventRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    event_id: str
    sequence: int = Field(ge=1)
    aggregate_type: str = Field(min_length=1, max_length=64)
    aggregate_id: str
    event_type: str = Field(min_length=1, max_length=128)
    workspace_id: str
    project_id: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def safe_event(self) -> "EventRow":
        _safe_payload(self.payload, "event.payload")
        return self


class OutboxRow(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    outbox_id: str
    event_id: str
    aggregate_type: str
    aggregate_id: str
    workspace_id: str
    project_id: str
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    attempts: int = Field(default=0, ge=0)
    published_at: datetime | None = None
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def safe_outbox(self) -> "OutboxRow":
        _safe_payload(self.payload, "outbox.payload")
        return self


class RepositorySnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    receipts: tuple[ReceiptRow, ...] = ()
    imports: tuple[ImportRow, ...] = ()
    events: tuple[EventRow, ...] = ()
    outbox: tuple[OutboxRow, ...] = ()
    idempotency: tuple[tuple[str, str, str], ...] = ()
    event_sequence: int = Field(default=0, ge=0)


@dataclass
class _State:
    receipts: dict[str, ReceiptRow] = field(default_factory=dict)
    imports: dict[str, ImportRow] = field(default_factory=dict)
    events: list[EventRow] = field(default_factory=list)
    outbox: list[OutboxRow] = field(default_factory=list)
    idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = field(default_factory=dict)
    event_sequence: int = 0

    def clone(self) -> "_State":
        return copy.deepcopy(self)


def _scope_key(scope: ScopeContext) -> tuple[str, str, str]:
    if scope.project_id is None:
        raise RepositoryNotFound("resource not found")
    return (scope.principal_id, scope.workspace_id, scope.project_id)


def _keyset_cursor(created_at: datetime, record_id: str) -> str:
    payload = json.dumps({"created_at": _utc(created_at).isoformat(), "id": record_id}, separators=(",", ":"), sort_keys=True).encode()
    return "cur_" + base64.urlsafe_b64encode(payload).decode().rstrip("=")


def _parse_cursor(value: str | None) -> tuple[datetime, str] | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.startswith("cur_"):
        raise RepositoryValidationError("invalid receipt keyset cursor")
    raw = value[4:]
    try:
        decoded = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
        data = json.loads(decoded)
        if not isinstance(data, Mapping) or not isinstance(data.get("id"), str):
            raise ValueError
        return _utc(datetime.fromisoformat(str(data["created_at"]))), data["id"]
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise RepositoryValidationError("invalid receipt keyset cursor") from exc


async def _maybe_await(value: T | Awaitable[T]) -> T:
    return await value if inspect.isawaitable(value) else value


@runtime_checkable
class RepositoryHook(Protocol):
    def __call__(self, row: Any) -> Any: ...


class RepositoryTransaction:
    """Copy-on-write transaction used by :class:`InMemoryDurableRepository`."""

    def __init__(self, state: _State, *, hooks: Sequence[RepositoryHook] = ()):
        self.state = state
        self.hooks = tuple(hooks)
        self._pending_hooks: list[Any] = []

    def _ensure_receipt(self, scope: ScopeContext, receipt_id: str) -> ReceiptRow:
        row = self.state.receipts.get(receipt_id)
        if row is None or (row.workspace_id, row.project_id) != (scope.workspace_id, scope.project_id):
            raise RepositoryNotFound("receipt not found")
        if row.principal_id != scope.principal_id and not scope.can_admin():
            raise RepositoryNotFound("receipt not found")
        return row

    def _ensure_import(self, scope: ScopeContext, import_id: str) -> ImportRow:
        row = self.state.imports.get(import_id)
        if row is None or (row.workspace_id, row.project_id) != (scope.workspace_id, scope.project_id):
            raise RepositoryNotFound("import not found")
        if row.principal_id != scope.principal_id and not scope.can_admin():
            raise RepositoryNotFound("import not found")
        return row

    def get_receipt(self, scope: ScopeContext, receipt_id: str) -> ReceiptRow:
        return self._ensure_receipt(scope, receipt_id).model_copy(deep=True)

    def get_import(self, scope: ScopeContext, import_id: str) -> ImportRow:
        return self._ensure_import(scope, import_id).model_copy(deep=True)

    def put_receipt(self, scope: ScopeContext, row: ReceiptRow, *, emit_event: bool = True) -> ReceiptRow:
        if not scope.can_write():
            raise ScopeViolation("write permission is required")
        if scope.workspace_id != row.workspace_id or scope.project_id != row.project_id or scope.principal_id != row.principal_id:
            raise RepositoryNotFound("receipt not found")
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", row.idempotency_key)
        existing_key = self.state.idempotency.get(key)
        if existing_key is not None:
            old_digest, existing_id = existing_key
            if old_digest != row.digest:
                raise IdempotencyConflict("receipt idempotency key was reused with a different digest")
            existing = self.state.receipts.get(existing_id)
            if existing is None:
                raise RepositoryConflict("idempotency index points to a missing receipt")
            return existing.model_copy(deep=True)
        if row.receipt_id in self.state.receipts:
            raise RepositoryConflict("receipt id already exists")
        self.state.receipts[row.receipt_id] = row.model_copy(deep=True)
        self.state.idempotency[key] = (row.digest, row.receipt_id)
        if emit_event:
            self.emit_event(scope, "receipt", row.receipt_id, "receipt.created", {"kind": row.kind, "status": row.status})
        return row.model_copy(deep=True)

    def transition_receipt(self, scope: ScopeContext, receipt_id: str, status: str, *, expected_version: int | None = None, payload: Mapping[str, Any] | None = None) -> ReceiptRow:
        current = self._ensure_receipt(scope, receipt_id)
        if expected_version is not None and current.version != expected_version:
            raise RepositoryConflict("receipt optimistic version is stale")
        _validate_transition("receipt", current.status, status)
        updated = current.model_copy(
            update={
                "status": status,
                "version": current.version + 1,
                "payload": _safe_payload(payload if payload is not None else current.payload, "receipt.payload"),
                "updated_at": _now(),
            }
        )
        self.state.receipts[receipt_id] = updated
        self.emit_event(scope, "receipt", receipt_id, "receipt.transitioned", {"status": status, "version": updated.version})
        return updated.model_copy(deep=True)

    def put_import(self, scope: ScopeContext, row: ImportRow, *, emit_event: bool = True) -> ImportRow:
        if not scope.can_write():
            raise ScopeViolation("write permission is required")
        if scope.workspace_id != row.workspace_id or scope.project_id != row.project_id or scope.principal_id != row.principal_id:
            raise RepositoryNotFound("import not found")
        receipt = self._ensure_receipt(scope, row.receipt_id)
        if receipt.status != "confirmed":
            raise RepositoryConflict("imports require a confirmed receipt")
        existing = self.state.imports.get(row.import_id)
        if existing is not None:
            if existing.checksum != row.checksum or existing.receipt_id != row.receipt_id:
                raise RepositoryConflict("import ID is already bound to another record")
            return existing.model_copy(deep=True)
        if any(item.receipt_id == row.receipt_id and item.checksum == row.checksum for item in self.state.imports.values()):
            raise RepositoryConflict("duplicate imported checksum for receipt")
        self.state.imports[row.import_id] = row.model_copy(deep=True)
        if emit_event:
            self.emit_event(scope, "import", row.import_id, "import.created", {"receipt_id": row.receipt_id, "checksum": row.checksum})
        return row.model_copy(deep=True)

    def transition_import(self, scope: ScopeContext, import_id: str, status: str, *, expected_version: int | None = None) -> ImportRow:
        current = self._ensure_import(scope, import_id)
        if expected_version is not None and current.version != expected_version:
            raise RepositoryConflict("import optimistic version is stale")
        _validate_transition("import", current.status, status)
        updated = current.model_copy(update={"status": status, "version": current.version + 1, "updated_at": _now(), "rolled_back_at": _now() if status == "rolled_back" else None})
        self.state.imports[import_id] = updated
        self.emit_event(scope, "import", import_id, "import.transitioned", {"status": status, "version": updated.version})
        return updated.model_copy(deep=True)

    def emit_event(self, scope: ScopeContext, aggregate_type: str, aggregate_id: str, event_type: str, payload: Mapping[str, Any] | None = None) -> EventRow:
        if not scope.can_write():
            raise ScopeViolation("write permission is required")
        self.state.event_sequence += 1
        row = EventRow(event_id=opaque_id("evt"), sequence=self.state.event_sequence, aggregate_type=aggregate_type, aggregate_id=aggregate_id, event_type=event_type, workspace_id=scope.workspace_id, project_id=scope.project_id or "", payload=_safe_payload(payload or {}, "event.payload"))
        self.state.events.append(row)
        outbox = OutboxRow(outbox_id=opaque_id("obx"), event_id=row.event_id, aggregate_type=aggregate_type, aggregate_id=aggregate_id, workspace_id=row.workspace_id, project_id=row.project_id, event_type=event_type, payload=row.payload)
        self.state.outbox.append(outbox)
        self._pending_hooks.extend((row, outbox))
        return row.model_copy(deep=True)

    def pending_hooks(self) -> tuple[Any, ...]:
        return tuple(item.model_copy(deep=True) if isinstance(item, BaseModel) else copy.deepcopy(item) for item in self._pending_hooks)


class InMemoryDurableRepository:
    """Durable fake using copy-on-write snapshots and async-safe locking."""

    def __init__(self, *, hooks: Sequence[RepositoryHook] = ()) -> None:
        self._state = _State()
        self._lock = asyncio.Lock()
        self.hooks = tuple(hooks)

    @property
    def receipts(self) -> tuple[ReceiptRow, ...]:
        return tuple(row.model_copy(deep=True) for row in self._state.receipts.values())

    @property
    def imports(self) -> tuple[ImportRow, ...]:
        return tuple(row.model_copy(deep=True) for row in self._state.imports.values())

    async def atomic(self, operation: Callable[[RepositoryTransaction], T | Awaitable[T]]) -> T:
        async with self._lock:
            working = self._state.clone()
            transaction = RepositoryTransaction(working, hooks=self.hooks)
            try:
                result = await _maybe_await(operation(transaction))
                for hook_row in transaction.pending_hooks():
                    for hook in self.hooks:
                        await _maybe_await(hook(hook_row))
            except Exception as exc:
                if isinstance(exc, (RepositoryError, IdempotencyConflict, ScopeViolation)):
                    raise
                raise RepositoryTransactionError("repository transaction rolled back") from exc
            self._state = working
            return result

    async def get_receipt(self, scope: ScopeContext, receipt_id: str) -> ReceiptRow:
        async with self._lock:
            return RepositoryTransaction(self._state).get_receipt(scope, receipt_id)

    async def get_import(self, scope: ScopeContext, import_id: str) -> ImportRow:
        async with self._lock:
            return RepositoryTransaction(self._state).get_import(scope, import_id)

    async def put_receipt(self, scope: ScopeContext, row: ReceiptRow) -> ReceiptRow:
        return await self.atomic(lambda tx: tx.put_receipt(scope, row))

    async def transition_receipt(self, scope: ScopeContext, receipt_id: str, status: str, *, expected_version: int | None = None, payload: Mapping[str, Any] | None = None) -> ReceiptRow:
        return await self.atomic(lambda tx: tx.transition_receipt(scope, receipt_id, status, expected_version=expected_version, payload=payload))

    async def put_import(self, scope: ScopeContext, row: ImportRow) -> ImportRow:
        return await self.atomic(lambda tx: tx.put_import(scope, row))

    async def transition_import(self, scope: ScopeContext, import_id: str, status: str, *, expected_version: int | None = None) -> ImportRow:
        return await self.atomic(lambda tx: tx.transition_import(scope, import_id, status, expected_version=expected_version))

    async def list_receipts(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[ReceiptRow], str | None]:
        if limit < 1 or limit > 500:
            raise RepositoryValidationError("receipt page limit must be between 1 and 500")
        marker = _parse_cursor(cursor)
        async with self._lock:
            rows = [row for row in self._state.receipts.values() if row.workspace_id == scope.workspace_id and row.project_id == scope.project_id and (row.principal_id == scope.principal_id or scope.can_admin())]
            rows.sort(key=lambda row: (_utc(row.created_at), row.receipt_id))
            if marker is not None:
                rows = [row for row in rows if (_utc(row.created_at), row.receipt_id) > marker]
            page = rows[:limit]
            next_cursor = _keyset_cursor(page[-1].created_at, page[-1].receipt_id) if len(rows) > limit and page else None
            return [row.model_copy(deep=True) for row in page], next_cursor

    async def emit_event(self, scope: ScopeContext, aggregate_type: str, aggregate_id: str, event_type: str, payload: Mapping[str, Any] | None = None) -> EventRow:
        async def operation(tx: RepositoryTransaction) -> EventRow:
            return tx.emit_event(scope, aggregate_type, aggregate_id, event_type, payload)

        return await self.atomic(operation)

    async def pending_outbox(self, scope: ScopeContext, *, limit: int = 100) -> list[OutboxRow]:
        async with self._lock:
            rows = [row for row in self._state.outbox if row.workspace_id == scope.workspace_id and row.project_id == scope.project_id]
            return [row.model_copy(deep=True) for row in rows[:limit]]

    async def mark_outbox_published(self, scope: ScopeContext, outbox_id: str) -> OutboxRow:
        async def operation(tx: RepositoryTransaction) -> OutboxRow:
            if not scope.can_write():
                raise ScopeViolation("write permission is required")
            for index, row in enumerate(tx.state.outbox):
                if row.outbox_id != outbox_id or row.workspace_id != scope.workspace_id or row.project_id != scope.project_id:
                    continue
                updated = row.model_copy(update={"published_at": _now(), "attempts": row.attempts + 1})
                tx.state.outbox[index] = updated
                return updated.model_copy(deep=True)
            raise RepositoryNotFound("outbox event not found")

        return await self.atomic(operation)

    async def atomic_return_import(self, scope: ScopeContext, receipt: ReceiptRow, imported: ImportRow, *, callback: Callable[[RepositoryTransaction], Any] | None = None) -> ImportRow:
        async def operation(tx: RepositoryTransaction) -> ImportRow:
            existing_receipt = tx.get_receipt(scope, receipt.receipt_id)
            if existing_receipt.digest != receipt.digest:
                raise IdempotencyConflict("receipt digest changed")
            if callback is not None:
                await _maybe_await(callback(tx))
            return tx.put_import(scope, imported)

        return await self.atomic(operation)

    atomic_case_import = atomic_return_import

    async def atomic_rollback(self, scope: ScopeContext, receipt_id: str, *, callback: Callable[[RepositoryTransaction, ImportRow], Any] | None = None) -> list[ImportRow]:
        async def operation(tx: RepositoryTransaction) -> list[ImportRow]:
            receipt = tx.get_receipt(scope, receipt_id)
            imports = [row for row in tx.state.imports.values() if row.receipt_id == receipt.receipt_id and row.workspace_id == scope.workspace_id and row.project_id == scope.project_id]
            if not imports:
                raise RepositoryNotFound("imported records not found")
            result: list[ImportRow] = []
            for row in imports:
                if row.status != "imported":
                    raise RepositoryConflict("imported record is already rolled back")
                if callback is not None:
                    await _maybe_await(callback(tx, row.model_copy(deep=True)))
                result.append(tx.transition_import(scope, row.import_id, "rolled_back", expected_version=row.version))
            return result

        return await self.atomic(operation)

    def snapshot(self) -> dict[str, Any]:
        state = RepositorySnapshot(
            receipts=tuple(self._state.receipts.values()),
            imports=tuple(self._state.imports.values()),
            events=tuple(self._state.events),
            outbox=tuple(self._state.outbox),
            idempotency=tuple(("|".join(key), digest, row_id) for key, (digest, row_id) in self._state.idempotency.items()),
            event_sequence=self._state.event_sequence,
        )
        return copy.deepcopy(state.model_dump(mode="json"))

    export_state = snapshot

    def serialize(self) -> str:
        return json.dumps(self.snapshot(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    serialize_state = serialize

    def restore(self, value: Mapping[str, Any] | str) -> None:
        payload = json.loads(value) if isinstance(value, str) else copy.deepcopy(dict(value))
        parsed = RepositorySnapshot.model_validate(payload)
        receipts = {row.receipt_id: row for row in parsed.receipts}
        imports = {row.import_id: row for row in parsed.imports}
        if len(receipts) != len(parsed.receipts) or len(imports) != len(parsed.imports):
            raise RepositoryValidationError("duplicate repository rows in snapshot")
        event_ids = {row.event_id for row in parsed.events}
        outbox_ids = {row.outbox_id for row in parsed.outbox}
        event_sequences = [row.sequence for row in parsed.events]
        outbox_event_ids = [row.event_id for row in parsed.outbox]
        if (
            len(event_ids) != len(parsed.events)
            or len(outbox_ids) != len(parsed.outbox)
            or len(set(event_sequences)) != len(event_sequences)
            or len(set(outbox_event_ids)) != len(outbox_event_ids)
        ):
            raise RepositoryValidationError("duplicate repository event/outbox rows in snapshot")
        if parsed.events and parsed.event_sequence < max(row.sequence for row in parsed.events):
            raise RepositoryValidationError("repository event sequence regressed in snapshot")
        events_by_id = {row.event_id: row for row in parsed.events}
        for outbox in parsed.outbox:
            event = events_by_id.get(outbox.event_id)
            if event is None or (
                event.aggregate_type != outbox.aggregate_type
                or event.aggregate_id != outbox.aggregate_id
                or event.workspace_id != outbox.workspace_id
                or event.project_id != outbox.project_id
                or event.event_type != outbox.event_type
            ):
                raise RepositoryValidationError("outbox row references a different event")
        # Imports are immutable lineage rows.  Requiring exact receipt scope
        # and rejecting duplicate checksums prevents a crafted restart payload
        # from attaching a rollback-capable row to another principal.
        checksums_by_receipt: dict[str, set[str]] = {}
        for imported in imports.values():
            receipt = receipts.get(imported.receipt_id)
            if receipt is None or (
                imported.workspace_id != receipt.workspace_id
                or imported.project_id != receipt.project_id
                or imported.principal_id != receipt.principal_id
            ):
                raise RepositoryValidationError("import row references an invalid receipt scope")
            seen = checksums_by_receipt.setdefault(imported.receipt_id, set())
            if imported.checksum in seen:
                raise RepositoryValidationError("duplicate imported checksum for receipt")
            seen.add(imported.checksum)
        idem: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        for encoded, digest, row_id in parsed.idempotency:
            parts = encoded.split("|", 3)
            if len(parts) != 4 or row_id not in receipts or not _HEX64.fullmatch(digest):
                raise RepositoryValidationError("invalid repository idempotency index")
            receipt = receipts[row_id]
            key = (parts[0], parts[1], parts[2], parts[3])
            if key in idem or (
                parts[0] != receipt.principal_id
                or parts[1] != receipt.workspace_id
                or parts[2] != receipt.project_id
                or parts[3] != receipt.idempotency_key
                or digest != receipt.digest
            ):
                raise RepositoryValidationError("repository idempotency index does not match receipt")
            idem[key] = (digest, row_id)
        if len(idem) != len(receipts):
            raise RepositoryValidationError("repository snapshot is missing a receipt idempotency index")
        self._state = _State(receipts=receipts, imports=imports, events=list(parsed.events), outbox=list(parsed.outbox), idempotency=idem, event_sequence=parsed.event_sequence)

    hydrate = restore

    @classmethod
    def from_snapshot(cls, value: Mapping[str, Any] | str, *, hooks: Sequence[RepositoryHook] = ()) -> "InMemoryDurableRepository":
        repository = cls(hooks=hooks)
        repository.restore(value)
        return repository

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[RepositoryTransaction]:
        """Expose the same atomic boundary for adapter integration tests."""

        async with self._lock:
            working = self._state.clone()
            tx = RepositoryTransaction(working, hooks=self.hooks)
            try:
                yield tx
                for hook_row in tx.pending_hooks():
                    for hook in self.hooks:
                        await _maybe_await(hook(hook_row))
            except Exception as exc:
                if isinstance(exc, (RepositoryError, IdempotencyConflict, ScopeViolation)):
                    raise
                raise RepositoryTransactionError("repository transaction rolled back") from exc
            self._state = working


@runtime_checkable
class AsyncReceiptRepository(Protocol):
    """Common async surface shared by fake and SQLAlchemy adapters."""

    async def get_receipt(self, scope: ScopeContext, receipt_id: str) -> ReceiptRow: ...

    async def list_receipts(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[ReceiptRow], str | None]: ...

    async def put_receipt(self, scope: ScopeContext, row: ReceiptRow) -> ReceiptRow: ...

    async def transition_receipt(self, scope: ScopeContext, receipt_id: str, status: str, *, expected_version: int | None = None, payload: Mapping[str, Any] | None = None) -> ReceiptRow: ...


@runtime_checkable
class SqlAlchemySessionFactory(Protocol):
    def __call__(self) -> Any: ...


@runtime_checkable
class SqlAlchemyRowLoader(Protocol):
    """Loader methods return persistence-neutral projections, not ORM rows."""

    async def load_receipt(self, session: Any, scope: ScopeContext, receipt_id: str, *, for_update: bool = False) -> ReceiptRow | None: ...

    async def load_receipt_by_idempotency(self, session: Any, scope: ScopeContext, idempotency_key: str, *, for_update: bool = False) -> ReceiptRow | None: ...

    async def load_import(self, session: Any, scope: ScopeContext, import_id: str, *, for_update: bool = False) -> ImportRow | None: ...

    async def list_receipts(self, session: Any, scope: ScopeContext, *, after: tuple[datetime, str] | None, limit: int) -> Sequence[ReceiptRow]: ...


@runtime_checkable
class SqlAlchemyRowFactory(Protocol):
    """Convert neutral projections into concrete ORM rows at integration time."""

    def receipt_row(self, row: ReceiptRow) -> Any: ...

    def import_row(self, row: ImportRow) -> Any: ...

    def event_row(self, row: EventRow) -> Any: ...

    def outbox_row(self, row: OutboxRow) -> Any: ...


@runtime_checkable
class SqlAlchemyRowWriter(Protocol):
    """Write/flush hooks kept abstract until concrete migrations are wired."""

    async def insert_receipt(self, session: Any, row: Any) -> None: ...

    async def update_receipt(self, session: Any, row: Any, *, expected_version: int | None) -> None: ...

    async def insert_import(self, session: Any, row: Any) -> None: ...

    async def update_import(self, session: Any, row: Any, *, expected_version: int | None) -> None: ...

    async def insert_event(self, session: Any, row: Any) -> None: ...

    async def insert_outbox(self, session: Any, row: Any) -> None: ...


class IdentitySqlAlchemyRowFactory:
    """Useful fake/default factory for adapters whose ports accept projections."""

    def receipt_row(self, row: ReceiptRow) -> ReceiptRow:
        return row

    def import_row(self, row: ImportRow) -> ImportRow:
        return row

    def event_row(self, row: EventRow) -> EventRow:
        return row

    def outbox_row(self, row: OutboxRow) -> OutboxRow:
        return row


class SqlAlchemyRepositoryAdapter:
    """Async SQLAlchemy session seam with injected row ports.

    The adapter intentionally does not import ``models.py``.  A concrete
    integration supplies a session factory, scoped loaders, ORM row factories
    and writers.  Every public write runs in one session transaction and rolls
    back on any callback/flush failure.  Loader implementations must include
    workspace/project filters; this adapter maps ``None`` to the same
    ``RepositoryNotFound`` used for missing rows.
    """

    def __init__(
        self,
        session_factory: SqlAlchemySessionFactory,
        loader: SqlAlchemyRowLoader,
        writer: SqlAlchemyRowWriter,
        *,
        factory: SqlAlchemyRowFactory | None = None,
        hooks: Sequence[RepositoryHook] = (),
    ) -> None:
        self.session_factory = session_factory
        self.loader = loader
        self.writer = writer
        self.factory = factory or IdentitySqlAlchemyRowFactory()
        self.hooks = tuple(hooks)

    async def _session_call(self, operation: Callable[[Any], T | Awaitable[T]]) -> T:
        async with self.session_factory() as session:
            try:
                result = await _maybe_await(operation(session))
                commit = getattr(session, "commit", None)
                if callable(commit):
                    await _maybe_await(commit())
                return result
            except Exception:
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await _maybe_await(rollback())
                raise

    async def get_receipt(self, scope: ScopeContext, receipt_id: str) -> ReceiptRow:
        async def operation(session: Any) -> ReceiptRow:
            row = await self.loader.load_receipt(session, scope, receipt_id, for_update=False)
            if row is None:
                raise RepositoryNotFound("receipt not found")
            if row.workspace_id != scope.workspace_id or row.project_id != scope.project_id or (row.principal_id != scope.principal_id and not scope.can_admin()):
                raise RepositoryNotFound("receipt not found")
            return row.model_copy(deep=True)

        return await self._session_call(operation)

    async def list_receipts(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[ReceiptRow], str | None]:
        if limit < 1 or limit > 500:
            raise RepositoryValidationError("receipt page limit must be between 1 and 500")
        marker = _parse_cursor(cursor)

        async def operation(session: Any) -> tuple[list[ReceiptRow], str | None]:
            rows = list(await self.loader.list_receipts(session, scope, after=marker, limit=limit + 1))
            if any(row.workspace_id != scope.workspace_id or row.project_id != scope.project_id for row in rows):
                raise RepositoryNotFound("receipt not found")
            # Loaders should apply the principal predicate in SQL, but keep a
            # defensive filter here so an under-scoped adapter cannot leak
            # another principal's receipt list.  Admins retain workspace-wide
            # visibility by policy.
            if not scope.can_admin():
                rows = [row for row in rows if row.principal_id == scope.principal_id]
            page = rows[:limit]
            next_cursor = _keyset_cursor(page[-1].created_at, page[-1].receipt_id) if len(rows) > limit and page else None
            return [row.model_copy(deep=True) for row in page], next_cursor

        return await self._session_call(operation)

    async def put_receipt(self, scope: ScopeContext, row: ReceiptRow) -> ReceiptRow:
        async def operation(session: Any) -> ReceiptRow:
            if not scope.can_write():
                raise ScopeViolation("write permission is required")
            if row.workspace_id != scope.workspace_id or row.project_id != scope.project_id or row.principal_id != scope.principal_id:
                raise RepositoryNotFound("receipt not found")
            existing = await self.loader.load_receipt_by_idempotency(session, scope, row.idempotency_key, for_update=True)
            if existing is not None:
                if existing.digest != row.digest:
                    raise IdempotencyConflict("receipt idempotency key was reused with a different digest")
                return existing.model_copy(deep=True)
            await self.writer.insert_receipt(session, self.factory.receipt_row(row))
            await self._write_event_rows(session, scope, row.receipt_id, "receipt.created", {"kind": row.kind, "status": row.status})
            return row.model_copy(deep=True)

        return await self._session_call(operation)

    async def transition_receipt(self, scope: ScopeContext, receipt_id: str, status: str, *, expected_version: int | None = None, payload: Mapping[str, Any] | None = None) -> ReceiptRow:
        async def operation(session: Any) -> ReceiptRow:
            if not scope.can_write():
                raise ScopeViolation("write permission is required")
            current = await self.loader.load_receipt(session, scope, receipt_id, for_update=True)
            if current is None or current.workspace_id != scope.workspace_id or current.project_id != scope.project_id:
                raise RepositoryNotFound("receipt not found")
            if current.principal_id != scope.principal_id and not scope.can_admin():
                raise RepositoryNotFound("receipt not found")
            if expected_version is not None and current.version != expected_version:
                raise RepositoryConflict("receipt optimistic version is stale")
            _validate_transition("receipt", current.status, status)
            updated = current.model_copy(update={"status": status, "version": current.version + 1, "payload": _safe_payload(payload if payload is not None else current.payload, "receipt.payload"), "updated_at": _now()})
            await self.writer.update_receipt(session, self.factory.receipt_row(updated), expected_version=expected_version)
            await self._write_event_rows(session, scope, receipt_id, "receipt.transitioned", {"status": status, "version": updated.version})
            return updated

        return await self._session_call(operation)

    async def transition_import(self, scope: ScopeContext, import_id: str, status: str, *, expected_version: int | None = None) -> ImportRow:
        """Optimistically transition an imported row in one SQL session."""

        async def operation(session: Any) -> ImportRow:
            if not scope.can_write():
                raise ScopeViolation("write permission is required")
            current = await self.loader.load_import(session, scope, import_id, for_update=True)
            if current is None or current.workspace_id != scope.workspace_id or current.project_id != scope.project_id or (current.principal_id != scope.principal_id and not scope.can_admin()):
                raise RepositoryNotFound("import not found")
            if expected_version is not None and current.version != expected_version:
                raise RepositoryConflict("import optimistic version is stale")
            _validate_transition("import", current.status, status)
            timestamp = _now()
            updated = current.model_copy(
                update={
                    "status": status,
                    "version": current.version + 1,
                    "updated_at": timestamp,
                    "rolled_back_at": timestamp if status == "rolled_back" else None,
                }
            )
            await self.writer.update_import(session, self.factory.import_row(updated), expected_version=expected_version)
            await self._write_event_rows(session, scope, import_id, "import.transitioned", {"status": status, "version": updated.version})
            return updated

        return await self._session_call(operation)

    async def put_import(self, scope: ScopeContext, row: ImportRow) -> ImportRow:
        async def operation(session: Any) -> ImportRow:
            return await self._put_import_session(session, scope, row)

        return await self._session_call(operation)

    async def _put_import_session(self, session: Any, scope: ScopeContext, row: ImportRow) -> ImportRow:
        if not scope.can_write():
            raise ScopeViolation("write permission is required")
        if row.workspace_id != scope.workspace_id or row.project_id != scope.project_id or row.principal_id != scope.principal_id:
            raise RepositoryNotFound("import not found")
        receipt = await self.loader.load_receipt(session, scope, row.receipt_id, for_update=True)
        if receipt is None or receipt.status != "confirmed" or (receipt.principal_id != scope.principal_id and not scope.can_admin()):
            raise RepositoryNotFound("receipt not found")
        existing = await self.loader.load_import(session, scope, row.import_id, for_update=True)
        if existing is not None:
            if existing.checksum != row.checksum or existing.receipt_id != row.receipt_id:
                raise RepositoryConflict("import ID is already bound to another record")
            return existing.model_copy(deep=True)
        await self.writer.insert_import(session, self.factory.import_row(row))
        await self._write_event_rows(session, scope, row.import_id, "import.created", {"receipt_id": row.receipt_id, "checksum": row.checksum})
        return row.model_copy(deep=True)

    async def _write_event_rows(self, session: Any, scope: ScopeContext, aggregate_id: str, event_type: str, payload: Mapping[str, Any]) -> None:
        event = EventRow(event_id=opaque_id("evt"), sequence=1, aggregate_type="repository", aggregate_id=aggregate_id, event_type=event_type, workspace_id=scope.workspace_id, project_id=scope.project_id or "", payload=_safe_payload(payload, "event.payload"))
        # SQL sequence assignment is owned by the concrete row factory/DB.
        outbox = OutboxRow(outbox_id=opaque_id("obx"), event_id=event.event_id, aggregate_type=event.aggregate_type, aggregate_id=aggregate_id, workspace_id=event.workspace_id, project_id=event.project_id, event_type=event_type, payload=event.payload)
        await self.writer.insert_event(session, self.factory.event_row(event))
        await self.writer.insert_outbox(session, self.factory.outbox_row(outbox))
        for hook in self.hooks:
            await _maybe_await(hook(event))
            await _maybe_await(hook(outbox))

    async def atomic_return_import(self, scope: ScopeContext, receipt: ReceiptRow, imported: ImportRow, *, callback: Callable[[Any], Any] | None = None) -> ImportRow:
        async def operation(session: Any) -> ImportRow:
            current = await self.loader.load_receipt(session, scope, receipt.receipt_id, for_update=True)
            if current is None or current.digest != receipt.digest or (current.principal_id != scope.principal_id and not scope.can_admin()):
                raise RepositoryNotFound("receipt not found")
            if callback is not None:
                await _maybe_await(callback(session))
            return await self._put_import_session(session, scope, imported)

        return await self._session_call(operation)

    atomic_case_import = atomic_return_import

    async def atomic_rollback(self, scope: ScopeContext, receipt_id: str, *, import_ids: Sequence[str], callback: Callable[[Any, ImportRow], Any] | None = None) -> list[ImportRow]:
        async def operation(session: Any) -> list[ImportRow]:
            receipt = await self.loader.load_receipt(session, scope, receipt_id, for_update=True)
            if receipt is None or receipt.status != "confirmed" or (receipt.principal_id != scope.principal_id and not scope.can_admin()):
                raise RepositoryNotFound("receipt not found")
            rows: list[ImportRow] = []
            for import_id in import_ids:
                row = await self.loader.load_import(session, scope, import_id, for_update=True)
                if row is None or row.receipt_id != receipt_id or row.workspace_id != scope.workspace_id or row.project_id != scope.project_id or (row.principal_id != scope.principal_id and not scope.can_admin()):
                    raise RepositoryNotFound("import not found")
                if row.status != "imported":
                    raise RepositoryConflict("imported record is already rolled back")
                if callback is not None:
                    await _maybe_await(callback(session, row.model_copy(deep=True)))
                updated = row.model_copy(update={"status": "rolled_back", "version": row.version + 1, "rolled_back_at": _now(), "updated_at": _now()})
                await self.writer.update_import(session, self.factory.import_row(updated), expected_version=row.version)
                rows.append(updated)
            return rows

        return await self._session_call(operation)


__all__ = [
    "AsyncReceiptRepository",
    "EventRow",
    "IdentitySqlAlchemyRowFactory",
    "ImportRow",
    "InMemoryDurableRepository",
    "OutboxRow",
    "ReceiptRow",
    "RepositoryConflict",
    "RepositoryError",
    "RepositoryHook",
    "RepositoryNotFound",
    "RepositorySnapshot",
    "RepositoryTransaction",
    "RepositoryTransactionError",
    "RepositoryValidationError",
    "SqlAlchemyRepositoryAdapter",
    "SqlAlchemyRowFactory",
    "SqlAlchemyRowLoader",
    "SqlAlchemyRowWriter",
    "SqlAlchemySessionFactory",
]
