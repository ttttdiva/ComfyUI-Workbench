"""Small SQLAlchemy adapter for durable transfer/retrieval projections.

The domain services remain framework independent; this adapter is the
production persistence seam used by API/worker composition.  It deliberately
accepts ORM rows (rather than HTTP DTOs), verifies scope and idempotency
digests before every write, and never serializes a credential, URL, path or
raw graph into JSONB.  Callers can use an existing ``AsyncSession`` to compose
the operation with Asset/CAS transactions, or pass an ``async_sessionmaker``
for a self-contained transaction.
"""

from __future__ import annotations

import base64
import asyncio
import contextvars
import hashlib
import inspect
import json
import re
import threading
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field as dataclass_field
from datetime import datetime, timezone
from typing import Any, TypeVar

from sqlalchemy import and_, delete, func, or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .domain import (
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    SourceRef,
    SourceRefType,
    StructuredCommand,
    body_digest,
    opaque_id,
    pattern_version_reference_checksum,
)
from .case_bundle import (
    CaseBundle as DomainCaseBundle,
    CaseBundleImportError,
    CaseImportEntry as DomainCaseImportEntry,
    CaseImportPreview as DomainCaseImportPreview,
    CaseReceipt as DomainCaseReceipt,
    ImportedCaseRecord as DomainCaseImportRecord,
)
from .handoff import (
    HandoffImportRecord as DomainHandoffImportRecord,
    HandoffPreview as DomainHandoffPreview,
    HandoffReceipt as DomainHandoffReceipt,
)
from .retrieval import (
    RebuildReceipt as DomainRebuildReceipt,
    RetrievalProjection,
    RetrievalQuery,
    RetrievalScope,
    _safe_text as _retrieval_safe_text,
    _digest as _retrieval_digest,
)
from .models import (
    AnalyticsRollup,
    CaseBundle,
    CaseImportPreview,
    CaseImportRecord,
    CaseReceipt,
    Asset,
    ExternalHandoff,
    ExternalHandoffImportRecord,
    ExternalHandoffReceipt,
    CharacterIdentityVersionRecord,
    EvaluationRecord,
    ExecutionManifest as ExecutionManifestRecord,
    GalleryItemRecord,
    Output as OutputRecord,
    OutputVersion as OutputVersionRecord,
    PatternVersionRecord,
    Project,
    RetrievalCase,
    RetrievalProjectionHead,
    RetrievalRebuildReceipt,
    Run,
    StructuredCommandRecord,
    StructuredCommandRef,
    WorkflowDefinition,
    WorkflowVersion,
)
from .security import reject_secret_or_path


class TransferPostgresError(RuntimeError):
    """Base adapter failure."""


class TransferNotFound(TransferPostgresError, LookupError):
    """Missing or cross-scope row (same public semantics for both)."""


class TransferIdempotencyConflict(TransferPostgresError):
    """An idempotency key was reused with a different canonical digest."""


class TransferStateConflict(TransferPostgresError):
    """A durable lifecycle transition is not allowed from current status."""


class TransferSourceError(TransferPostgresError):
    """A Core/Run source could not be resolved to its immutable CAS pin."""


@dataclass(frozen=True)
class DurableSourceSnapshot:
    """Small, secret-free source projection shared by Handoff and Case.

    The projection deliberately contains only opaque IDs, scope, checksum and
    media metadata.  It never carries a storage path, URL, credential or raw
    graph.  ``asset_id`` is populated for both direct Asset and OutputVersion
    references so :class:`CaseBundleService` can bind a metadata-only import to
    the existing CAS Asset instead of manufacturing a foreign ``ast_*`` ID.
    """

    source_type: SourceRefType
    source_ref_version_id: str
    workspace_id: str
    project_id: str
    checksum: str
    asset_id: str
    output_version_id: str | None = None
    run_id: str | None = None
    mime_type: str | None = None
    source_label: str | None = None
    byte_size: int | None = None
    metadata: Mapping[str, Any] = dataclass_field(default_factory=dict)

    def as_mapping(self) -> dict[str, Any]:
        """Return a mapping accepted by both domain resolver adapters."""

        return {
            "source_type": self.source_type.value,
            "source_ref_version_id": self.source_ref_version_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "checksum": self.checksum,
            "asset_id": self.asset_id,
            "output_version_id": self.output_version_id,
            "run_id": self.run_id,
            "mime_type": self.mime_type,
            "source_label": self.source_label,
            "byte_size": self.byte_size,
            "metadata": dict(self.metadata),
        }


def _source_key(scope: ScopeContext | Mapping[str, Any] | Any, ref: SourceRef) -> tuple[str, str, str, str]:
    """Construct a task-local cache key without including a caller checksum."""

    workspace = getattr(scope, "workspace_id", None) if not isinstance(scope, Mapping) else scope.get("workspace_id")
    project = getattr(scope, "project_id", None) if not isinstance(scope, Mapping) else scope.get("project_id")
    principal = getattr(scope, "principal_id", None) if not isinstance(scope, Mapping) else scope.get("principal_id")
    source_type = getattr(ref.source_type, "value", ref.source_type)
    return str(workspace or ""), str(project or ""), str(principal or ""), f"{source_type}:{ref.source_ref_version_id}"


def _source_value(value: Any) -> Mapping[str, Any]:
    """Project an async Core/Run resolver result without leaking internals."""

    if isinstance(value, Mapping):
        return value
    if hasattr(value, "model_dump"):
        try:
            data = value.model_dump(mode="python")
        except TypeError:
            data = value.model_dump()
        if isinstance(data, Mapping):
            return data
    data = {
        name: getattr(value, name)
        for name in (
            "asset_id",
            "output_version_id",
            "output_id",
            "run_id",
            "source_type",
            "source_ref_version_id",
            "workspace_id",
            "project_id",
            "checksum",
            "mime_type",
            "source_label",
            "byte_size",
            "width",
            "height",
            "state",
            "metadata",
        )
        if hasattr(value, name)
    }
    return data


def _source_snapshot(scope: ScopeContext, ref: SourceRef, value: Any) -> DurableSourceSnapshot:
    """Validate a server-owned source response against the requested pin."""

    data = _source_value(value)
    source_type = getattr(ref.source_type, "value", ref.source_type)
    # Identity/Pattern version models may expose a nested *source* type
    # (e.g. a PatternVersion sourced from an Asset).  That field is not the
    # top-level SourceRef type being resolved; use the requested type for
    # those immutable semantic records and only trust ``source_type`` for
    # media rows.
    returned_type = source_type if source_type in {
        SourceRefType.IDENTITY_VERSION.value,
        SourceRefType.PATTERN_VERSION.value,
    } else data.get("source_type", source_type)
    returned_type = getattr(returned_type, "value", returned_type)
    if returned_type != source_type:
        raise TransferSourceError("source resolver returned a different source type")
    expected_id = ref.source_ref_version_id
    returned_id = data.get("source_ref_version_id") or data.get("output_version_id") or data.get("version_id")
    if source_type == SourceRefType.ASSET.value:
        returned_id = data.get("asset_id") or returned_id
    if returned_id != expected_id:
        raise TransferSourceError("source resolver returned a different immutable ID")
    workspace_id = data.get("workspace_id") or scope.workspace_id
    project_id = data.get("project_id") or scope.project_id
    if workspace_id != scope.workspace_id or project_id != scope.project_id:
        raise ScopeViolation("selected source is outside current scope")
    checksum = data.get("checksum")
    if checksum is None and source_type == SourceRefType.PATTERN_VERSION.value:
        # PatternVersion keeps its immutable semantic checksum as a derived
        # projection rather than a model field.  Core returns the typed
        # version, so derive the exact public reference checksum here.
        try:
            from .domain import PatternVersion

            typed_pattern = value if isinstance(value, PatternVersion) else PatternVersion.model_validate(data)
            checksum = pattern_version_reference_checksum(typed_pattern)
        except (AttributeError, KeyError, TypeError, ValueError):
            checksum = None
    if not isinstance(checksum, str) or _HEX64.fullmatch(checksum) is None:
        raise TransferSourceError("source resolver returned an invalid checksum")
    if checksum != ref.checksum:
        raise TransferSourceError("source checksum pin is stale")
    state = str(data.get("state") or "ready").lower()
    if source_type in {SourceRefType.ASSET.value, SourceRefType.OUTPUT_VERSION.value} and state not in {"ready", "succeeded"}:
        raise TransferSourceError("source asset is not ready")
    asset_id = data.get("asset_id")
    if source_type in {SourceRefType.ASSET.value, SourceRefType.OUTPUT_VERSION.value}:
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            raise TransferSourceError("source resolver did not return an Asset binding")
    else:
        # Metadata-only identity/pattern references are not CAS objects.  Keep
        # their typed ID as an internal projection; Case import rejects these
        # unless the callback can explicitly materialize an Asset.
        asset_id = str(asset_id or expected_id)
    metadata = data.get("metadata")
    if not isinstance(metadata, Mapping):
        metadata = {}
    # Preserve safe media metadata returned by the durable Asset resolver even
    # when the resolver keeps it in typed top-level fields.  Case Bundle
    # exports/imports must not silently downgrade a PNG/JPEG to the generic
    # octet-stream MIME fallback.
    metadata = dict(metadata)
    if data.get("mime_type") is not None:
        metadata.setdefault("mime_type", data.get("mime_type"))
    if data.get("byte_size") is not None:
        metadata.setdefault("byte_size", data.get("byte_size"))
    _safe_json(dict(metadata), "source.metadata")
    byte_size = data.get("byte_size")
    if byte_size is not None and (isinstance(byte_size, bool) or not isinstance(byte_size, int) or byte_size < 0):
        raise TransferSourceError("source resolver returned an invalid byte size")
    return DurableSourceSnapshot(
        source_type=ref.source_type,
        source_ref_version_id=expected_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        checksum=checksum,
        asset_id=asset_id,
        output_version_id=(str(data["output_version_id"]) if data.get("output_version_id") is not None else None),
        run_id=(str(data["run_id"]) if data.get("run_id") is not None else None),
        mime_type=(str(data["mime_type"]) if data.get("mime_type") is not None else None),
        source_label=(str(data["source_label"]) if data.get("source_label") is not None else None),
        byte_size=byte_size,
        metadata=metadata,
    )


class DurableSourceResolver:
    """Async Core/Run resolver with task-local sync projection binding.

    ``HandoffService`` and ``CaseBundleService`` intentionally remain
    synchronous domain references.  This adapter resolves their source pins
    through async PostgreSQL/Core methods before each facade operation, then
    exposes those immutable snapshots through a ``ContextVar`` while the
    synchronous domain method executes.  Context-local binding avoids mutating
    a shared service object and therefore remains safe across concurrent API
    requests and process restarts.
    """

    def __init__(
        self,
        resolver: Any | None = None,
        *,
        asset_resolver: Any | None = None,
        output_version_resolver: Any | None = None,
        identity_version_resolver: Any | None = None,
        pattern_version_resolver: Any | None = None,
    ) -> None:
        self.resolver = resolver
        self.asset_resolver = asset_resolver
        self.output_version_resolver = output_version_resolver
        self.identity_version_resolver = identity_version_resolver
        self.pattern_version_resolver = pattern_version_resolver
        self._bound: contextvars.ContextVar[dict[tuple[str, str, str, str], DurableSourceSnapshot] | None] = contextvars.ContextVar(
            "generation_studio_transfer_sources", default=None
        )

    async def resolve(self, scope: ScopeContext, ref: SourceRef) -> DurableSourceSnapshot:
        """Resolve and validate one immutable source through the durable seam."""

        source_type = getattr(ref.source_type, "value", ref.source_type)
        resolver = self.resolver
        dispatch_by_id = False
        if resolver is None:
            resolver = {
                SourceRefType.ASSET.value: self.asset_resolver,
                SourceRefType.OUTPUT_VERSION.value: self.output_version_resolver,
                SourceRefType.IDENTITY_VERSION.value: self.identity_version_resolver,
                SourceRefType.PATTERN_VERSION.value: self.pattern_version_resolver,
            }.get(source_type)
            dispatch_by_id = True
        if resolver is None:
            raise TransferNotFound("source is not available")
        try:
            # Durable adapters commonly expose ``(scope, id)`` while Core
            # methods use a typed ``SourceRef`` for the latter two kinds.
            if dispatch_by_id:
                value = resolver(scope, ref.source_ref_version_id)
            else:
                try:
                    value = resolver(scope, ref)
                except TypeError:
                    value = resolver(scope, ref.source_ref_version_id)
            value = await _maybe_await(value)
        except (ScopeViolation, TransferPostgresError):
            raise
        except (LookupError, KeyError):
            raise TransferNotFound("source is not available") from None
        except Exception as exc:
            raise TransferSourceError("source resolver failed") from exc
        if value is None:
            raise TransferNotFound("source is not available")
        return _source_snapshot(scope, ref, value)

    async def resolve_many(self, scope: ScopeContext, refs: Sequence[SourceRef]) -> tuple[DurableSourceSnapshot, ...]:
        snapshots: list[DurableSourceSnapshot] = []
        seen: set[tuple[str, str]] = set()
        for ref in refs:
            key = (getattr(ref.source_type, "value", ref.source_type), ref.source_ref_version_id)
            if key in seen:
                raise TransferSourceError("duplicate source reference")
            seen.add(key)
            snapshots.append(await self.resolve(scope, ref))
        return tuple(snapshots)

    @asynccontextmanager
    async def bind(self, scope: ScopeContext, refs: Sequence[SourceRef]) -> AsyncIterator[tuple[DurableSourceSnapshot, ...]]:
        snapshots = await self.resolve_many(scope, refs)
        bound = dict(self._bound.get() or {})
        for ref, snapshot in zip(refs, snapshots):
            bound[_source_key(scope, ref)] = snapshot
        token = self._bound.set(bound)
        try:
            yield snapshots
        finally:
            self._bound.reset(token)

    def __call__(self, scope: ScopeContext, ref: SourceRef) -> DurableSourceSnapshot | None:
        return (self._bound.get() or {}).get(_source_key(scope, ref))


@dataclass
class _CaseAssetImportTransaction:
    session: AsyncSession
    scope: ScopeContext
    bundle_id: str
    operation_digest: str
    operation_lock: asyncio.Lock | None = None
    published: list[Any] = dataclass_field(default_factory=list)
    prepared: bool = False
    closed: bool = False


class DurableCaseImportCallbacks:
    """Async Case import callback that stages CAS bytes and Asset rows.

    The callback owns one ``AsyncSession`` transaction per confirmation.  CAS
    publication happens into content-addressed storage first; DB rows are
    flushed and committed only after every entry has validated.  If the
    transaction aborts, newly published objects are recorded in the CAS
    orphan journal rather than deleted blindly (another process may have
    deduplicated the same checksum in the crash window).
    """

    def __init__(
        self,
        session_factory: Any,
        cas_storage: Any,
        *,
        source_resolver: DurableSourceResolver | None = None,
        defer_commit: bool = False,
    ) -> None:
        self.session_factory = session_factory
        self.cas_storage = cas_storage
        self.source_resolver = source_resolver
        # Direct callback callers retain the historical behavior (``commit``
        # commits and closes its session).  A production TransferPostgresFacade
        # attaches its repository and enables deferred commit so the Asset
        # rows, Case receipt and import lineage share one SQL transaction.
        self.defer_commit = bool(defer_commit)
        self._repository: Any | None = None
        self._prepared: dict[str, _CaseAssetImportTransaction] = {}
        self._operation_locks: dict[str, asyncio.Lock] = {}
        self._operation_locks_guard = threading.Lock()

    def attach_repository(self, repository: Any) -> None:
        """Attach a durable repository to enable one-session Case finalization.

        Fake repositories do not expose the session-level persistence seam and
        therefore keep the ordinary callback commit behavior.  This method is
        intentionally duck-typed to avoid import-time class-order coupling.
        """

        if callable(getattr(repository, "atomic_case_import", None)) and callable(getattr(repository, "_save_in_session", None)):
            self._repository = repository
            self.defer_commit = True

    async def begin(self, scope: ScopeContext, preview: DomainCaseImportPreview) -> _CaseAssetImportTransaction:
        if scope.project_id is None:
            raise ScopeViolation("Case import requires project scope")
        with self._operation_locks_guard:
            operation_lock = self._operation_locks.get(preview.operation_digest)
            if operation_lock is None:
                operation_lock = asyncio.Lock()
                self._operation_locks[preview.operation_digest] = operation_lock
        await operation_lock.acquire()
        session: Any | None = None
        try:
            session = self.session_factory()
            await session.begin()
            if self.defer_commit:
                # The persisted preview is the cross-process mutex for a
                # production confirm operation.  An asyncio lock alone only
                # covers one API process; row-locking the immutable preview
                # keeps a second worker from publishing/preparing the same CAS
                # entries until the winner has committed its receipt/imports.
                preview_row = await session.scalar(
                    select(CaseImportPreview)
                    .where(
                        CaseImportPreview.preview_id == preview.preview_id,
                        CaseImportPreview.workspace_id == scope.workspace_id,
                        CaseImportPreview.project_id == scope.project_id,
                        CaseImportPreview.target_principal_id == scope.principal_id,
                    )
                    .with_for_update()
                )
                if preview_row is None:
                    # A durable confirm must never proceed from a caller
                    # supplied preview alone.  Without the persisted row a
                    # second API/worker process cannot share the operation
                    # lock or prove that the immutable bundle was exported
                    # under this scope.
                    raise CaseBundleImportError("persisted Case preview is unavailable")
                if preview_row.operation_digest != preview.operation_digest:
                    raise CaseBundleImportError("persisted Case preview operation digest changed")
            return _CaseAssetImportTransaction(
                session=session,
                scope=scope,
                bundle_id=preview.bundle_id,
                operation_digest=preview.operation_digest,
                operation_lock=operation_lock,
            )
        except Exception:
            if session is not None:
                try:
                    await session.rollback()
                finally:
                    close = getattr(session, "close", None)
                    if callable(close):
                        await _maybe_await(close())
            operation_lock.release()
            raise

    @staticmethod
    def _mime_type(entry: DomainCaseImportEntry) -> str:
        metadata = dict(entry.metadata)
        value = metadata.get("mime_type") or metadata.get("mime") or "application/octet-stream"
        if not isinstance(value, str) or not value.strip() or ";" in value:
            raise CaseBundleImportError("Case import MIME type is invalid")
        return value.strip().lower()

    @staticmethod
    def _asset_payload(obj: Any, *, scope: ScopeContext, metadata: Mapping[str, Any], source: str = "case_import") -> dict[str, Any]:
        payload = {
            "asset_id": getattr(obj, "asset_id", None),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": getattr(obj, "checksum", None),
            "mime_type": getattr(obj, "mime_type", None),
            "byte_size": getattr(obj, "byte_size", None),
            "storage_key": getattr(obj, "storage_key", None),
            "state": getattr(getattr(obj, "state", None), "value", getattr(obj, "state", "ready")),
            "source": source,
            "metadata": dict(metadata),
            "provenance": {"source": source, "bundle": "case"},
        }
        return payload

    async def import_entry(self, transaction: _CaseAssetImportTransaction, entry: DomainCaseImportEntry) -> Mapping[str, Any]:
        if not isinstance(transaction, _CaseAssetImportTransaction) or transaction.closed:
            raise CaseBundleImportError("Case import transaction is not active")
        scope = transaction.scope
        metadata = dict(entry.metadata)
        _safe_json(metadata, "case_import.metadata")
        expected_checksum = entry.source_ref.checksum
        if entry.content is None:
            if self.source_resolver is None:
                raise CaseBundleImportError("metadata-only Case import requires a durable source resolver")
            source = await self.source_resolver.resolve(scope, entry.source_ref)
            if not source.asset_id.startswith("ast_"):
                raise CaseBundleImportError("metadata-only Case import source is not an Asset")
            return {
                "asset_id": source.asset_id,
                "checksum": source.checksum,
                "byte_size": source.byte_size,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            }

        raw = bytes(entry.content)
        if hashlib.sha256(raw).hexdigest() != expected_checksum:
            raise CaseBundleImportError("Case import bytes do not match source checksum")
        try:
            obj = await _maybe_await(self.cas_storage.ingest(
                raw,
                mime_type=self._mime_type(entry),
                metadata=metadata,
                provenance={"source": "case_import", "bundle_id": transaction.bundle_id},
            ))
        except Exception as exc:
            raise CaseBundleImportError("Case import CAS publication failed") from exc
        if getattr(obj, "checksum", None) != expected_checksum:
            raise CaseBundleImportError("Case import CAS checksum mismatch")
        existing = await transaction.session.scalar(
            select(Asset)
            .where(
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
                Asset.checksum == expected_checksum,
            )
            .with_for_update()
        )
        if existing is not None:
            if existing.state != "ready":
                raise CaseBundleImportError("existing Case import Asset is not ready")
            return {
                "asset_id": existing.id,
                "checksum": existing.checksum,
                "byte_size": existing.byte_size,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            }
        # Track the CAS publication before the DB flush.  If the insert
        # fails, ``abort`` must journal this object for the orphan reconciler;
        # recording it only after flush would leak an unreferenced object.
        transaction.published.append(obj)
        payload = self._asset_payload(obj, scope=scope, metadata=metadata)
        if not isinstance(payload.get("asset_id"), str) or not payload["asset_id"].startswith("ast_"):
            raise CaseBundleImportError("Case import CAS object has no Asset ID")
        asset = Asset(
            id=payload["asset_id"],
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            checksum=payload["checksum"],
            mime_type=payload["mime_type"],
            byte_size=payload["byte_size"],
            storage_key=payload["storage_key"],
            state=payload["state"],
            source=payload["source"],
            metadata_json=payload["metadata"],
            provenance_json=payload["provenance"],
        )
        transaction.session.add(asset)
        try:
            await transaction.session.flush()
        except IntegrityError as exc:
            raise CaseBundleImportError("Case import Asset persistence conflicted") from exc
        return {
            "asset_id": asset.id,
            "checksum": asset.checksum,
            "byte_size": asset.byte_size,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }

    async def commit(self, transaction: _CaseAssetImportTransaction) -> None:
        if not isinstance(transaction, _CaseAssetImportTransaction) or transaction.closed:
            raise CaseBundleImportError("Case import transaction is not active")
        try:
            await transaction.session.flush()
            if self.defer_commit:
                # The facade will append CaseReceipt/CaseImportRecord rows to
                # this still-open transaction before committing it.  Keeping
                # the session open is the only way to make Asset FK creation
                # and receipt lineage atomic across the service boundary.
                transaction.prepared = True
                self._prepared[transaction.operation_digest] = transaction
                return
            await transaction.session.commit()
        except Exception:
            await self.abort(transaction)
            raise
        transaction.closed = True
        close = getattr(transaction.session, "close", None)
        if callable(close):
            await _maybe_await(close())
        if transaction.operation_lock is not None and transaction.operation_lock.locked():
            transaction.operation_lock.release()

    async def finalize_import(
        self,
        receipt: CaseReceipt,
        imports: Sequence[CaseImportRecord],
        scope: ScopeContext | Mapping[str, Any] | Any,
    ) -> CaseReceipt:
        """Persist Case receipt/import rows in the prepared Asset session.

        ``CaseBundleService.confirm_import_async`` invokes callback ``commit``
        before the receipt projection is built.  In deferred mode that commit
        is only a flush; this method is called by :class:`TransferPostgresFacade`
        with the final immutable rows and performs the repository's atomic
        receipt/import write on the same session before committing.
        """

        operation_digest = getattr(receipt, "operation_digest", None)
        transaction = self._prepared.pop(str(operation_digest), None)
        if transaction is None or transaction.closed or not transaction.prepared:
            raise CaseBundleImportError("prepared Case import transaction is unavailable")
        if self._repository is None:
            await self.abort(transaction)
            raise CaseBundleImportError("Case import repository is not attached")
        try:
            # ``self._repository`` was attached with its session factory.  Do
            # not call that factory here: the callback's prepared Asset
            # transaction is still open and a second connection would block
            # (or, worse, commit receipt rows independently).  Bind the
            # canonical repository adapter to the exact prepared session so
            # Asset + CaseReceipt + CaseImportRecord flush and commit as one
            # transaction.
            bound_repository = TransferPostgresRepository(session=transaction.session)
            persisted = await bound_repository.atomic_case_import(receipt, tuple(imports), scope)
            await transaction.session.commit()
            transaction.closed = True
            close = getattr(transaction.session, "close", None)
            if callable(close):
                await _maybe_await(close())
            if transaction.operation_lock is not None and transaction.operation_lock.locked():
                transaction.operation_lock.release()
            return persisted
        except Exception:
            await self.abort(transaction)
            raise

    def has_prepared(self, receipt_or_digest: CaseReceipt | str) -> bool:
        """Return whether this callback owns an open transaction to finalize."""

        digest = (
            getattr(receipt_or_digest, "operation_digest", None)
            if not isinstance(receipt_or_digest, str)
            else receipt_or_digest
        )
        return isinstance(digest, str) and digest in self._prepared

    async def abort(self, transaction: _CaseAssetImportTransaction | None) -> None:
        if not isinstance(transaction, _CaseAssetImportTransaction) or transaction.closed:
            return
        try:
            await transaction.session.rollback()
        finally:
            transaction.closed = True
            close = getattr(transaction.session, "close", None)
            if callable(close):
                await _maybe_await(close())
            if transaction.operation_lock is not None and transaction.operation_lock.locked():
                transaction.operation_lock.release()
            for obj in transaction.published:
                try:
                    self.cas_storage.record_orphan(obj.storage_key, obj.checksum, reason="case_import_aborted")
                except Exception:
                    pass

    async def rollback_record(self, scope: ScopeContext, record: DomainCaseImportRecord) -> None:
        # Imported rows are the durable tombstone.  The Asset may be shared by
        # another source/import through checksum deduplication, so never delete
        # or trash it implicitly during Case rollback.
        del scope, record


_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SENSITIVE = re.compile(r"token|secret|password|authorization|credential|cookie|api[_-]?key", re.I)
_UNSAFE = object()


def _retrieval_safe_scalar(value: Any) -> Any:
    """Return a scalar safe for retrieval provenance, or an unsafe marker."""

    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        # ``_retrieval_safe_text`` is intentionally not used for numeric
        # values; NaN/Infinity would otherwise make an unstable query digest.
        from math import isfinite

        return value if isfinite(value) else _UNSAFE
    if isinstance(value, str):
        safe = _retrieval_safe_text(value, max_length=200)
        return _UNSAFE if safe == "[redacted]" else safe
    return _UNSAFE


def _as_datetime(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise TransferPostgresError("timestamp projection is malformed") from exc
    raise TransferPostgresError("timestamp projection is malformed")


def _digest_projection(data: Mapping[str, Any], *fields: str) -> str:
    """Digest the complete idempotent request projection."""

    return body_digest({field: data.get(field) for field in fields})


def _case_bundle_request_digest(data: Mapping[str, Any]) -> str:
    """Digest the caller request, excluding server-generated envelope fields."""

    entries = data.get("entries")
    if isinstance(entries, (list, tuple)):
        # Each CaseBundleEntry gets a fresh opaque entry_id on every export;
        # it is lineage metadata, not caller intent.  Exclude it so retries
        # with the same source refs/content converge to one durable bundle.
        normalized_entries = [
            {str(key): value for key, value in entry.items() if str(key) != "entry_id"}
            if isinstance(entry, Mapping)
            else entry
            for entry in entries
        ]
    else:
        normalized_entries = entries
    projection = dict(data)
    projection["entries"] = normalized_entries
    return _digest_projection(
        projection,
        "schema_version",
        "compatibility",
        "workspace_id",
        "project_id",
        "principal_id",
        "policy",
        "idempotency_key",
        "entries",
        "expires_at",
    )


def _handoff_receipt_request_digest(data: Mapping[str, Any]) -> str:
    """Digest a Handoff decision without its server-generated receipt ID."""

    projection = dict(data)
    projection.setdefault("handoff_id", projection.get("command_id"))
    return _digest_projection(
        projection,
        "handoff_id",
        "command_id",
        "action",
        "status",
        "command_digest",
        "idempotency_key",
        "source_checksums",
        "reason",
        "imported_asset_id",
        "parent_receipt_id",
    )


def _without_content_base64(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _without_content_base64(child)
            for key, child in value.items()
            if str(key) != "content_base64"
        }
    if isinstance(value, (list, tuple, set)):
        return [_without_content_base64(item) for item in value]
    return value


def _persist_case_entries(value: Any, *, _entry_level: bool = False) -> Any:
    """Canonicalize Case Import Preview bytes for JSONB persistence.

    ``CaseImportEntry.content`` is a byte field in the domain model.  Pydantic
    renders UTF-8 bytes as a string in ``mode='json'`` (and raises for arbitrary
    binary), which would either lose the original bytes or make a restart
    preview impossible to hydrate.  Persist the transport-safe base64 leaf
    instead; ``_case_preview_from_row`` decodes it back to bytes before domain
    validation.  Other values are copied recursively without changing their
    canonical shape.
    """

    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, child in value.items():
            text = str(key)
            if _entry_level and text == "content":
                if child is None:
                    result["content_base64"] = None
                elif isinstance(child, (bytes, bytearray, memoryview)):
                    result["content_base64"] = base64.b64encode(bytes(child)).decode("ascii")
                elif isinstance(child, str):
                    # ``model_dump(mode='json')`` represents UTF-8 bytes as
                    # text; encode that text rather than treating it as
                    # already-base64 (which would corrupt values such as
                    # ``b'returned'``).
                    result["content_base64"] = base64.b64encode(child.encode("utf-8")).decode("ascii")
                else:
                    raise TransferPostgresError("Case Import Preview content must be bytes")
                continue
            result[text] = _persist_case_entries(child)
        return result
    if isinstance(value, (list, tuple, set)):
        return [_persist_case_entries(item, _entry_level=True) for item in value]
    return value


def _safe_json(value: Any, field: str) -> Any:
    """Validate JSON projections without copying secrets into persistence."""

    candidate = _without_content_base64(value)
    try:
        reject_secret_or_path(candidate, field)
    except (TypeError, ValueError) as exc:
        raise TransferPostgresError(f"unsafe {field}") from exc
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key) == "content_base64":
                continue
            if _SENSITIVE.search(str(key)):
                raise TransferPostgresError(f"unsafe {field}.{key}")
            _safe_json(child, f"{field}.{key}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _safe_json(child, f"{field}[{index}]")
    return value


def _digest_for(row: Any) -> str | None:
    for field in ("materialization_digest", "request_digest", "canonical_digest", "operation_digest", "command_digest", "projection_hash", "query_digest"):
        value = getattr(row, field, None)
        if value is not None:
            if not isinstance(value, str) or _HEX64.fullmatch(value) is None:
                raise TransferPostgresError(f"{field} must be a lowercase SHA-256 digest")
            return value
    return None


_RETRIEVAL_CASE_DIGEST_FIELDS = (
    "case_id",
    "evaluation_id",
    "output_version_id",
    "output_id",
    "asset_id",
    "run_id",
    "manifest_id",
    "decision",
    "score",
    "reason",
    "dimensions_json",
    "tags_json",
    "workflow_key",
    "workflow_version",
    "model_checksums_json",
    "seed",
    "stage",
    "pattern_id",
    "identity_id",
    "parameters_json",
    "status",
    "stale",
    "deleted",
    "projection_version",
    "projection_hash",
    "created_at",
)
_RETRIEVAL_ROLLUP_DIGEST_FIELDS = (
    "definition_version",
    "accepted_denominator_definition",
    "query_digest",
    "group_by",
    "key",
    "case_count",
    "success_count",
    "failure_count",
    "cancelled_count",
    "quarantined_count",
    "accepted_count",
    "accepted_denominator",
    "acceptance_rate",
    "average_score",
    "decision_counts_json",
)
_RETRIEVAL_ROLLUP_ZERO_DEFAULT_FIELDS = frozenset(
    {
        "case_count",
        "success_count",
        "failure_count",
        "cancelled_count",
        "quarantined_count",
        "accepted_count",
        "accepted_denominator",
    }
)


def _digest_value(value: Any) -> Any:
    """Normalise ORM/domain values for a deterministic materialization hash."""

    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "model_dump"):
        try:
            return _digest_value(value.model_dump(mode="json"))
        except (TypeError, ValueError):
            return _digest_value(value.model_dump())
    if isinstance(value, Mapping):
        return {str(key): _digest_value(child) for key, child in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple, set)):
        return [_digest_value(child) for child in value]
    return value


def _digest_rows(rows: Sequence[Any], fields: Sequence[str]) -> list[dict[str, Any]]:
    values = []
    for row in rows:
        item: dict[str, Any] = {}
        for field in fields:
            value = getattr(row, field, None)
            if field in _RETRIEVAL_ROLLUP_ZERO_DEFAULT_FIELDS and value is None:
                value = 0
            item[field] = _digest_value(value)
        values.append(item)
    values.sort(key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str))
    return values


def _retrieval_materialization_digest(
    cases: Sequence[Any],
    rollups: Sequence[Any],
) -> str:
    """Bind both retrieval rows and analytics rollups to one receipt."""

    payload = {
        "cases": _digest_rows(cases, _RETRIEVAL_CASE_DIGEST_FIELDS),
        "rollups": _digest_rows(rollups, _RETRIEVAL_ROLLUP_DIGEST_FIELDS),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _scope_values(scope: ScopeContext | Mapping[str, Any] | Any) -> tuple[str, str, str]:
    workspace_id = getattr(scope, "workspace_id", None) if not isinstance(scope, Mapping) else scope.get("workspace_id")
    project_id = getattr(scope, "project_id", None) if not isinstance(scope, Mapping) else scope.get("project_id")
    principal_id = getattr(scope, "principal_id", None) if not isinstance(scope, Mapping) else scope.get("principal_id")
    if not all(isinstance(value, str) and value for value in (workspace_id, project_id, principal_id)):
        raise TransferPostgresError("workspace, project and principal scope are required")
    return principal_id, workspace_id, project_id


def _retrieval_scope_values(
    scope: RetrievalScope | ScopeContext | Mapping[str, Any] | Any,
) -> tuple[str | None, str, str]:
    """Return the tenant scope used by read-only retrieval projections.

    Retrieval is intentionally tenant-scoped rather than principal-scoped:
    ``RetrievalScope`` only carries ``workspace_id`` and ``project_id``.
    Durable handoff/case writes still use :func:`_scope_values` and therefore
    require an authenticated principal.  Keeping this distinction in one
    helper prevents direct repository callers from having to invent a
    synthetic principal merely to page a projection.
    """

    if isinstance(scope, Mapping):
        workspace_id = scope.get("workspace_id", scope.get("workspace"))
        project_id = scope.get("project_id", scope.get("project"))
        principal_id = scope.get("principal_id")
    else:
        workspace_id = getattr(scope, "workspace_id", None)
        project_id = getattr(scope, "project_id", None)
        principal_id = getattr(scope, "principal_id", None)
    if not all(isinstance(value, str) and value for value in (workspace_id, project_id)):
        raise TransferPostgresError("workspace and project scope are required")
    if principal_id is not None and (not isinstance(principal_id, str) or not principal_id):
        raise TransferPostgresError("principal scope must be a non-empty string")
    return principal_id, workspace_id, project_id


def _scope_can_admin(scope: ScopeContext | Mapping[str, Any] | Any) -> bool:
    checker = getattr(scope, "can_admin", None)
    if callable(checker):
        try:
            return bool(checker())
        except TypeError:
            pass
    role = getattr(scope, "role", None) if not isinstance(scope, Mapping) else scope.get("role")
    value = getattr(role, "value", role)
    return str(value).lower() in {"owner", "admin"}


def _scope_can_write(scope: ScopeContext | Mapping[str, Any] | Any) -> bool:
    checker = getattr(scope, "can_write", None)
    if callable(checker):
        try:
            return bool(checker())
        except TypeError:
            pass
    role = getattr(scope, "role", None) if not isinstance(scope, Mapping) else scope.get("role")
    value = getattr(role, "value", role)
    return str(value).lower() in {"owner", "admin", "editor"}


def _require_write(scope: ScopeContext | Mapping[str, Any] | Any) -> None:
    """Reject mutation attempts before idempotency lookups or service calls."""

    if not _scope_can_write(scope):
        raise ScopeViolation("transfer mutation requires write permission")


def _scalar_one_or_none(result: Any) -> Any:
    method = getattr(result, "scalar_one_or_none", None)
    if callable(method):
        return method()
    scalars = getattr(result, "scalars", None)
    if callable(scalars):
        values = scalars()
        first = getattr(values, "first", None)
        if callable(first):
            return first()
    first = getattr(result, "first", None)
    if callable(first):
        value = first()
        if isinstance(value, tuple) and len(value) == 1:
            return value[0]
        return value
    return None


T = TypeVar("T")


async def _maybe_await(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class TransferPostgresRepository:
    """Persistence adapter for handoff/case/retrieval/analytics rows.

    ``session`` can be an existing ``AsyncSession``.  When ``session_factory``
    is supplied, methods run in their own transaction and commit only after
    the row has been flushed.  The lock-first idempotency lookup is safe for
    concurrent workers; the database unique constraints remain the final
    authority for races.
    """

    def __init__(
        self,
        session: AsyncSession | None = None,
        *,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        if session is None and session_factory is None:
            raise ValueError("session or session_factory is required")
        if session is not None and session_factory is not None:
            raise ValueError("pass session or session_factory, not both")
        self.session = session
        self.session_factory = session_factory

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[AsyncSession]:
        if self.session is not None:
            yield self.session
            return
        assert self.session_factory is not None
        async with self.session_factory() as session:
            async with session.begin():
                yield session

    @staticmethod
    def _scope_filter(model: type[Any], scope: ScopeContext | Mapping[str, Any] | Any) -> tuple[str, str, str]:
        return _scope_values(scope)

    async def _save(
        self,
        row: T,
        model: type[Any],
        scope: ScopeContext | Mapping[str, Any] | Any,
        *,
        idempotency_key: str | None = None,
    ) -> T:
        """Persist one immutable projection in a transaction.

        The actual row-lock/idempotency work lives in ``_save_in_session`` so
        compensating lifecycle operations (for example rollback receipts plus
        their imported-row tombstones) can compose several writes in one
        caller-owned transaction.  Keeping the validation in one helper is
        important: rollback must use exactly the same scope and digest guards
        as the ordinary receipt writer.
        """
        principal_id, workspace_id, project_id = self._scope_filter(model, scope)
        if getattr(row, "workspace_id", None) != workspace_id or getattr(row, "project_id", None) != project_id:
            raise TransferPostgresError("row scope does not match caller scope")
        row_principal = getattr(row, "principal_id", None) or getattr(row, "target_principal_id", None)
        if row_principal is not None and row_principal != principal_id:
            raise TransferPostgresError("row principal does not match caller scope")
        digest = _digest_for(row)
        if digest is None:
            raise TransferPostgresError("durable transfer rows require a digest")
        for name, value in vars(row).items():
            if name.endswith("_json") or name in {"bundle_json", "entries_json", "remap_json", "source_checksums_json", "decision_counts_json"}:
                _safe_json(value, name)
        async with self._transaction() as session:
            return await self._save_in_session(
                session,
                row,
                model,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                digest=digest,
                idempotency_key=idempotency_key,
            )

    async def _save_in_session(
        self,
        session: AsyncSession,
        row: T,
        model: type[Any],
        *,
        principal_id: str,
        workspace_id: str,
        project_id: str,
        digest: str,
        idempotency_key: str | None = None,
    ) -> T:
        """Save a row while an outer transaction is already open.

        This private seam deliberately accepts prevalidated scope/digest
        values.  It is only used by this adapter, never exposed to route code,
        and therefore cannot bypass the public ``_save`` checks.
        """
        key = idempotency_key or getattr(row, "idempotency_key", None)
        if key:
            conditions = [
                getattr(model, "workspace_id") == workspace_id,
                getattr(model, "project_id") == project_id,
                getattr(model, "idempotency_key") == key,
            ]
            # Scope idempotency is principal- and operation-bound.  A
            # viewer in another principal must never observe an
            # idempotent hit, and a confirm/reject pair sharing a client
            # key must not silently return the receipt for the other
            # action.  The database unique constraints mirror these
            # dimensions for each durable table.
            principal_column = getattr(model, "principal_id", None)
            if principal_column is None:
                principal_column = getattr(model, "target_principal_id", None)
            if principal_column is not None:
                conditions.append(principal_column == principal_id)
            action_column = getattr(model, "action", None)
            row_action = getattr(row, "action", None)
            if action_column is not None and row_action is not None:
                conditions.append(action_column == row_action)
            existing = _scalar_one_or_none(await session.execute(select(model).where(*conditions).with_for_update()))
            if existing is not None:
                # Case receipt IDs are generated response identifiers.  The
                # operation digest, not that ID (nor a legacy request_digest
                # that included it), is the immutable same-key authority.
                if model is CaseReceipt:
                    existing_digest = getattr(existing, "operation_digest", None)
                elif model is RetrievalRebuildReceipt:
                    # Receipts created before migration 0043 have no complete
                    # materialization digest.  Preserve their historical
                    # idempotency by falling back to the immutable projection
                    # hash; all new rows are fully bound below.
                    existing_digest = getattr(existing, "materialization_digest", None)
                    if existing_digest is None:
                        existing_digest = getattr(existing, "projection_hash", None)
                elif model is CaseBundle:
                    existing_digest = getattr(existing, "request_digest", None)
                    if existing_digest is None:
                        expires_at = _as_datetime(getattr(existing, "expires_at", None))
                        existing_digest = _case_bundle_request_digest(
                            {
                                "schema_version": getattr(existing, "schema_version", "1.0"),
                                "compatibility": getattr(existing, "compatibility", "generation-studio/case-bundle/1"),
                                "workspace_id": getattr(existing, "workspace_id", workspace_id),
                                "project_id": getattr(existing, "project_id", project_id),
                                "principal_id": getattr(existing, "principal_id", principal_id),
                                "policy": getattr(existing, "policy", None),
                                "idempotency_key": getattr(existing, "idempotency_key", key),
                                "entries": getattr(existing, "entries_json", []),
                                "expires_at": expires_at.isoformat() if expires_at is not None else None,
                            }
                        )
                elif model is ExternalHandoffReceipt:
                    existing_digest = _handoff_receipt_request_digest(
                        {
                            "handoff_id": getattr(existing, "handoff_id", None),
                            "command_id": getattr(existing, "command_id", None),
                            "action": getattr(existing, "action", None),
                            "status": getattr(existing, "status", None),
                            "command_digest": getattr(existing, "command_digest", None),
                            "idempotency_key": getattr(existing, "idempotency_key", None),
                            "source_checksums": getattr(existing, "source_checksums_json", ()),
                            "reason": getattr(existing, "reason", None),
                            "imported_asset_id": getattr(existing, "imported_asset_id", None),
                            "parent_receipt_id": getattr(existing, "parent_receipt_id", None),
                        }
                    )
                else:
                    existing_digest = _digest_for(existing)
                if model is CaseReceipt:
                    digest = getattr(row, "operation_digest", digest)
                if model is RetrievalRebuildReceipt and getattr(existing, "materialization_digest", None) is None:
                    if getattr(existing, "projection_hash", None) != getattr(row, "projection_hash", None):
                        raise TransferIdempotencyConflict("retrieval rebuild projection digest changed")
                    if getattr(row, "materialization_digest", None) is None:
                        raise TransferIdempotencyConflict(
                            "legacy retrieval receipt lacks materialization proof"
                        )
                    # A pre-0043 receipt can be sealed on its first replay
                    # only after the caller has supplied the complete
                    # case/rollup materialization digest.  This fills the
                    # migration's nullable proof column under the same row
                    # lock.  Atomic rebuild performs the active-head/current
                    # rows check before reaching this compatibility branch.
                    existing.materialization_digest = digest
                    existing_digest = digest
                if existing_digest != digest:
                    raise TransferIdempotencyConflict("idempotency key was reused with a different digest")
                if model is CaseBundle and getattr(existing, "request_digest", None) is None:
                    # Seal a legacy row after proving the replay payload is
                    # identical.  The assignment is protected by the row
                    # lock above and commits with the surrounding transaction.
                    existing.request_digest = digest
                if model is ExternalHandoffReceipt and getattr(existing, "request_digest", None) != digest:
                    # Older receipt rows used a response-ID-inclusive or
                    # command-only digest.  The immutable row fields above
                    # have already matched the stable replay projection.
                    existing.request_digest = digest
                return existing
        try:
            async with session.begin_nested():
                session.add(row)
                await session.flush()
        except IntegrityError as exc:
            if model in {CaseReceipt, ExternalHandoffReceipt, CaseBundle} and key:
                # A finalize-window loser may have missed the winner before
                # its commit.  Use a savepoint so the unique violation does
                # not poison the caller's transaction, then reread the
                # canonical receipt and let atomic_case_import converge.
                winner = _scalar_one_or_none(
                    await session.execute(
                        select(model).where(*conditions).with_for_update()
                    )
                )
                if winner is not None:
                    if model is CaseReceipt:
                        winner_digest = getattr(winner, "operation_digest", None)
                    elif model is ExternalHandoffReceipt:
                        winner_digest = _handoff_receipt_request_digest(
                            {
                                "handoff_id": getattr(winner, "handoff_id", None),
                                "command_id": getattr(winner, "command_id", None),
                                "action": getattr(winner, "action", None),
                                "status": getattr(winner, "status", None),
                                "command_digest": getattr(winner, "command_digest", None),
                                "idempotency_key": getattr(winner, "idempotency_key", None),
                                "source_checksums": getattr(winner, "source_checksums_json", ()),
                                "reason": getattr(winner, "reason", None),
                                "imported_asset_id": getattr(winner, "imported_asset_id", None),
                                "parent_receipt_id": getattr(winner, "parent_receipt_id", None),
                            }
                        )
                    elif model is CaseBundle:
                        expires_at = _as_datetime(getattr(winner, "expires_at", None))
                        winner_digest = _case_bundle_request_digest(
                            {
                                "schema_version": getattr(winner, "schema_version", "1.0"),
                                "compatibility": getattr(winner, "compatibility", "generation-studio/case-bundle/1"),
                                "workspace_id": getattr(winner, "workspace_id", workspace_id),
                                "project_id": getattr(winner, "project_id", project_id),
                                "principal_id": getattr(winner, "principal_id", principal_id),
                                "policy": getattr(winner, "policy", None),
                                "idempotency_key": getattr(winner, "idempotency_key", key),
                                "entries": getattr(winner, "entries_json", []),
                                "expires_at": expires_at.isoformat() if expires_at is not None else None,
                            }
                        )
                    else:
                        winner_digest = _digest_for(winner)
                    row_digest = getattr(row, "operation_digest", digest) if model is CaseReceipt else digest
                    if winner_digest == row_digest:
                        return winner
            raise TransferIdempotencyConflict("durable transfer idempotency conflict") from exc
        return row

    async def save_handoff(self, row: ExternalHandoff, scope: ScopeContext | Mapping[str, Any] | Any) -> ExternalHandoff:
        """Persist the immutable Structured Command and its source refs first.

        ``external_handoffs.command_id`` is a composite foreign key to the
        command ledger.  Older code only saved the handoff projection, which
        made the first production preview fail at the FK even though the
        in-memory domain preview had validated its refs.  Build both rows in
        one transaction and revalidate the canonical command snapshot before
        inserting the handoff projection.
        """

        principal_id, workspace_id, project_id = self._scope_filter(ExternalHandoff, scope)
        if row.workspace_id != workspace_id or row.project_id != project_id:
            raise TransferPostgresError("row scope does not match caller scope")
        if row.principal_id != principal_id:
            raise TransferPostgresError("row principal does not match caller scope")
        digest = _digest_for(row)
        if digest is None:
            raise TransferPostgresError("durable handoff rows require a digest")
        bundle = getattr(row, "bundle_json", None)
        command_payload = bundle.get("command") if isinstance(bundle, Mapping) else None
        if not isinstance(command_payload, Mapping):
            raise TransferPostgresError("handoff row has no canonical command snapshot")
        command_id = str(command_payload.get("command_id") or "")
        if command_id != row.command_id:
            raise TransferPostgresError("handoff command ID does not match its snapshot")
        command_principal = str(command_payload.get("principal_id") or "")
        if command_principal != principal_id:
            raise TransferPostgresError("handoff command principal does not match caller scope")
        refs = command_payload.get("source_refs")
        if not isinstance(refs, (list, tuple)) or not refs:
            raise TransferPostgresError("handoff command source refs are missing")
        constraints = command_payload.get("constraints")
        if not isinstance(constraints, Mapping):
            raise TransferPostgresError("handoff command constraints are malformed")
        command_row = StructuredCommandRecord(
            id=command_id,
            principal_id=principal_id,
            workspace_id=workspace_id,
            project_id=project_id,
            command_type=str(command_payload.get("command_type") or "handoff"),
            constraints_json=dict(constraints),
            idempotency_key=str(command_payload.get("idempotency_key") or row.idempotency_key),
            return_mode=str(command_payload.get("return_mode") or "json"),
            schema_version=str(command_payload.get("schema_version") or "1.0"),
            input_checksum=str(command_payload.get("input_checksum") or ""),
            status=str(command_payload.get("status") or "draft"),
            expires_at=_as_datetime(command_payload.get("expires_at")),
            receipt_id=getattr(row, "receipt_id", None),
        )
        command_refs: list[StructuredCommandRef] = []
        for raw_ref in refs:
            if not isinstance(raw_ref, Mapping):
                raise TransferPostgresError("handoff command source ref is malformed")
            source_type = str(raw_ref.get("source_type") or raw_ref.get("ref_type") or "")
            source_id = str(raw_ref.get("source_ref_version_id") or "")
            checksum = str(raw_ref.get("checksum") or "")
            if source_type not in {item.value for item in SourceRefType} or not source_id or _HEX64.fullmatch(checksum) is None:
                raise TransferPostgresError("handoff command source ref is invalid")
            command_refs.append(
                StructuredCommandRef(
                    id=opaque_id("scr"),
                    command_id=command_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    source_type=source_type,
                    source_ref_version_id=source_id,
                    checksum=checksum,
                )
            )
        for name, value in vars(row).items():
            if name.endswith("_json") or name in {"bundle_json", "source_checksums_json"}:
                _safe_json(value, name)
        async with self._transaction() as session:
            existing_command = _scalar_one_or_none(
                await session.execute(
                    select(StructuredCommandRecord)
                    .where(
                        StructuredCommandRecord.id == command_id,
                        StructuredCommandRecord.workspace_id == workspace_id,
                        StructuredCommandRecord.project_id == project_id,
                    )
                    .with_for_update()
                )
            )
            if existing_command is None:
                session.add(command_row)
                await session.flush()
            else:
                for field in (
                    "principal_id",
                    "command_type",
                    "idempotency_key",
                    "return_mode",
                    "schema_version",
                    "input_checksum",
                    "constraints_json",
                ):
                    if getattr(existing_command, field, None) != getattr(command_row, field, None):
                        raise TransferIdempotencyConflict("structured command snapshot changed")
            for command_ref in command_refs:
                existing_ref = _scalar_one_or_none(
                    await session.execute(
                        select(StructuredCommandRef)
                        .where(
                            StructuredCommandRef.command_id == command_id,
                            StructuredCommandRef.source_type == command_ref.source_type,
                            StructuredCommandRef.source_ref_version_id == command_ref.source_ref_version_id,
                        )
                        .with_for_update()
                    )
                )
                if existing_ref is not None:
                    if existing_ref.checksum != command_ref.checksum:
                        raise TransferIdempotencyConflict("structured command source checksum changed")
                    continue
                session.add(command_ref)
            await session.flush()
            return await self._save_in_session(
                session,
                row,
                ExternalHandoff,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                digest=digest,
            )

    async def save_handoff_receipt(self, row: ExternalHandoffReceipt, scope: ScopeContext | Mapping[str, Any] | Any) -> ExternalHandoffReceipt:
        _require_write(scope)
        principal_id, workspace_id, project_id = self._scope_filter(ExternalHandoffReceipt, scope)
        if (
            row.workspace_id != workspace_id
            or row.project_id != project_id
            or row.principal_id != principal_id
        ):
            raise TransferPostgresError("row scope does not match caller scope")
        digest = _digest_for(row)
        if digest is None:
            raise TransferPostgresError("durable handoff receipts require a digest")
        for name, value in vars(row).items():
            if name.endswith("_json") or name in {"source_checksums_json"}:
                _safe_json(value, name)
        async with self._transaction() as session:
            persisted = await self._save_in_session(
                session,
                row,
                ExternalHandoffReceipt,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                digest=digest,
            )
            handoff = _scalar_one_or_none(
                await session.execute(
                    select(ExternalHandoff)
                    .where(
                        ExternalHandoff.id == persisted.handoff_id,
                        ExternalHandoff.workspace_id == workspace_id,
                        ExternalHandoff.project_id == project_id,
                    )
                    .with_for_update()
                )
            )
            command = _scalar_one_or_none(
                await session.execute(
                    select(StructuredCommandRecord)
                    .where(
                        StructuredCommandRecord.id == persisted.command_id,
                        StructuredCommandRecord.workspace_id == workspace_id,
                        StructuredCommandRecord.project_id == project_id,
                    )
                    .with_for_update()
                )
            )
            if handoff is None or command is None:
                raise TransferStateConflict("handoff receipt parent lineage is unavailable")
            if handoff.command_id != persisted.command_id or command.principal_id != persisted.principal_id:
                raise TransferStateConflict("handoff receipt parent lineage changed")
            action = str(persisted.action)
            lifecycle = {
                "confirm": ("confirmed", "accepted"),
                "reject": ("rejected", "rejected"),
                "rollback": ("rolled_back", "completed"),
            }
            target_handoff_status, target_command_status = lifecycle.get(action, (None, None))
            if target_handoff_status is None:
                raise TransferStateConflict("handoff receipt action is invalid")
            current_handoff = str(handoff.status)
            current_command = str(command.status)
            allowed_handoff = {
                "confirm": {"previewed", "confirmed"},
                "reject": {"previewed", "rejected"},
                "rollback": {"confirmed", "returned", "rolled_back"},
            }[action]
            if current_handoff not in allowed_handoff:
                raise TransferStateConflict(f"invalid handoff lifecycle: {current_handoff} -> {target_handoff_status}")
            allowed_receipt_links = {None, persisted.receipt_id}
            if action == "rollback":
                allowed_receipt_links.add(getattr(persisted, "parent_receipt_id", None))
            if handoff.receipt_id not in allowed_receipt_links:
                raise TransferStateConflict("handoff lifecycle receipt linkage changed")
            if action == "confirm" and current_command not in {"draft", "accepted"}:
                raise TransferStateConflict(f"invalid command lifecycle: {current_command} -> accepted")
            if action == "reject" and current_command not in {"draft", "rejected"}:
                raise TransferStateConflict(f"invalid command lifecycle: {current_command} -> rejected")
            if action == "rollback" and current_command not in {"accepted", "completed"}:
                raise TransferStateConflict(f"invalid command lifecycle: {current_command} -> completed")
            handoff.status = target_handoff_status
            handoff.receipt_id = persisted.receipt_id
            command.status = target_command_status
            command.receipt_id = persisted.receipt_id
            await session.flush()
            return persisted

    async def save_handoff_import(self, row: ExternalHandoffImportRecord, scope: ScopeContext | Mapping[str, Any] | Any) -> ExternalHandoffImportRecord:
        _require_write(scope)
        return await self._save(row, ExternalHandoffImportRecord, scope)

    async def atomic_handoff_import(
        self,
        row: ExternalHandoffImportRecord,
        scope: ScopeContext | Mapping[str, Any] | Any,
    ) -> ExternalHandoffImportRecord:
        """Persist a returned CAS Asset and Handoff import in one transaction.

        The domain sink publishes bytes before returning its typed import
        record.  This adapter closes the durable boundary: the content-
        addressed Asset row, parent receipt linkage, handoff lifecycle, and
        import row become visible together, so a response-loss/restart cannot
        expose an imported row whose Asset foreign key was never committed.
        """

        _require_write(scope)
        principal_id, workspace_id, project_id = self._scope_filter(ExternalHandoffImportRecord, scope)
        if (
            row.workspace_id != workspace_id
            or row.project_id != project_id
            or row.principal_id != principal_id
            or row.status != "imported"
            or row.byte_size <= 0
        ):
            raise TransferPostgresError("handoff import row scope/state is invalid")
        digest = _digest_for(row)
        if digest is None:
            raise TransferPostgresError("durable handoff import requires a digest")
        checksum = str(row.checksum or "")
        if _HEX64.fullmatch(checksum) is None:
            raise TransferPostgresError("handoff import checksum is invalid")
        storage_key = f"objects/sha256/{checksum[:2]}/{checksum[2:4]}/{checksum}"
        async with self._transaction() as session:
            parent = _scalar_one_or_none(
                await session.execute(
                    select(ExternalHandoffReceipt)
                    .where(
                        ExternalHandoffReceipt.receipt_id == row.receipt_id,
                        ExternalHandoffReceipt.workspace_id == workspace_id,
                        ExternalHandoffReceipt.project_id == project_id,
                    )
                    .with_for_update()
                )
            )
            if parent is None or parent.action != "confirm" or parent.status != "confirmed":
                raise TransferStateConflict("handoff import requires a confirmed parent receipt")
            if parent.command_id != row.command_id or parent.principal_id != principal_id:
                raise TransferStateConflict("handoff import command lineage does not match its parent")

            async def mark_returned(asset_id: str) -> None:
                parent.imported_asset_id = asset_id
                handoff = _scalar_one_or_none(
                    await session.execute(
                        select(ExternalHandoff)
                        .where(
                            ExternalHandoff.id == parent.handoff_id,
                            ExternalHandoff.workspace_id == workspace_id,
                            ExternalHandoff.project_id == project_id,
                        )
                        .with_for_update()
                    )
                )
                if handoff is not None:
                    handoff.imported_asset_id = asset_id
                    handoff.status = "returned"
                command = _scalar_one_or_none(
                    await session.execute(
                        select(StructuredCommandRecord)
                        .where(
                            StructuredCommandRecord.id == parent.command_id,
                            StructuredCommandRecord.workspace_id == workspace_id,
                            StructuredCommandRecord.project_id == project_id,
                        )
                        .with_for_update()
                    )
                )
                if command is None or command.principal_id != principal_id:
                    raise TransferStateConflict("handoff command lineage is unavailable")
                if str(command.status) not in {"draft", "accepted", "completed"}:
                    raise TransferStateConflict(f"invalid command lifecycle: {command.status} -> completed")
                command.status = "completed"
                command.receipt_id = parent.receipt_id

            def validate_asset(asset_row: Any) -> Any:
                if asset_row is None:
                    raise TransferStateConflict("handoff import Asset is unavailable")
                if (
                    asset_row.state != "ready"
                    or str(asset_row.mime_type).lower() != str(row.mime_type).lower()
                    or int(asset_row.byte_size) != int(row.byte_size)
                    or asset_row.storage_key != storage_key
                    or asset_row.checksum != checksum
                ):
                    raise TransferIdempotencyConflict("handoff Asset checksum metadata changed")
                return asset_row

            # The import row's generated ``import_id`` and CAS sink's
            # generated ``asset_id`` are transient across processes.  The
            # durable idempotency boundary is the confirmed receipt plus its
            # return key; converge to the existing row before attempting any
            # new Asset/Import insert.  Validate every immutable field so a
            # changed MIME/size/command cannot piggyback on the same key.
            existing_import = _scalar_one_or_none(
                await session.execute(
                    select(ExternalHandoffImportRecord)
                    .where(
                        ExternalHandoffImportRecord.workspace_id == workspace_id,
                        ExternalHandoffImportRecord.project_id == project_id,
                        ExternalHandoffImportRecord.receipt_id == row.receipt_id,
                        ExternalHandoffImportRecord.idempotency_key == row.idempotency_key,
                    )
                    .with_for_update()
                )
            )
            if existing_import is not None:
                if (
                    existing_import.command_id != row.command_id
                    or existing_import.checksum != checksum
                    or str(existing_import.mime_type).lower() != str(row.mime_type).lower()
                    or int(existing_import.byte_size) != int(row.byte_size)
                    or existing_import.status != "imported"
                ):
                    raise TransferIdempotencyConflict("handoff import idempotency payload changed")
                asset = validate_asset(
                    _scalar_one_or_none(
                        await session.execute(
                            select(Asset)
                            .where(
                                Asset.workspace_id == workspace_id,
                                Asset.project_id == project_id,
                                Asset.id == existing_import.asset_id,
                            )
                            .with_for_update()
                        )
                    )
                )
                if parent.imported_asset_id not in (None, asset.id):
                    raise TransferStateConflict("handoff parent Asset lineage changed")
                await mark_returned(asset.id)
                return existing_import

            # HandoffService deliberately permits only one returned Asset per
            # confirmed receipt.  A fresh API process could otherwise use a
            # different return idempotency key and create a second import row
            # because the database uniqueness scope includes that key.  The
            # confirmed parent row is already locked above, so this receipt-
            # wide check closes the cross-process race and keeps rollback
            # lineage unambiguous.
            receipt_imports = list(
                (
                    await session.execute(
                        select(ExternalHandoffImportRecord)
                        .where(
                            ExternalHandoffImportRecord.workspace_id == workspace_id,
                            ExternalHandoffImportRecord.project_id == project_id,
                            ExternalHandoffImportRecord.receipt_id == row.receipt_id,
                        )
                        .with_for_update()
                    )
                )
                .scalars()
                .all()
            )
            if receipt_imports:
                canonical_import = receipt_imports[0]
                if (
                    canonical_import.command_id != row.command_id
                    or canonical_import.checksum != checksum
                    or str(canonical_import.mime_type).lower() != str(row.mime_type).lower()
                    or int(canonical_import.byte_size) != int(row.byte_size)
                    or canonical_import.status != "imported"
                ):
                    raise TransferIdempotencyConflict("handoff receipt return payload changed")
                raise TransferIdempotencyConflict("handoff receipt already has a return upload")

            asset = _scalar_one_or_none(
                await session.execute(
                    select(Asset)
                    .where(
                        Asset.workspace_id == workspace_id,
                        Asset.project_id == project_id,
                        Asset.checksum == checksum,
                    )
                    .with_for_update()
                )
            )
            if asset is None:
                if not row.asset_id.startswith("ast_"):
                    raise TransferPostgresError("handoff import Asset ID is invalid")
                asset = Asset(
                    id=row.asset_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    checksum=checksum,
                    mime_type=row.mime_type,
                    byte_size=row.byte_size,
                    storage_key=storage_key,
                    state="ready",
                    source="external_handoff",
                    metadata_json={"source": "external_handoff"},
                    provenance_json={
                        "source": "external_handoff",
                        "handoff_receipt_id": row.receipt_id,
                        "handoff_command_id": row.command_id,
                    },
                )
                try:
                    # Isolate a checksum/ID race in a savepoint so the outer
                    # receipt/import transaction remains queryable when a
                    # concurrent publisher wins the unique constraint.
                    async with session.begin_nested():
                        session.add(asset)
                        await session.flush()
                except IntegrityError as exc:
                    asset = _scalar_one_or_none(
                        await session.execute(
                            select(Asset)
                            .where(
                                Asset.workspace_id == workspace_id,
                                Asset.project_id == project_id,
                                Asset.checksum == checksum,
                            )
                            .with_for_update()
                        )
                    )
                    if asset is None:
                        raise TransferIdempotencyConflict("handoff Asset persistence conflicted") from exc
            asset = validate_asset(asset)
            # A same-checksum CAS publication may be deduplicated by another
            # process with a different generated Asset ID.  The canonical DB
            # row is authoritative; never reject the replay because the sink
            # returned a transient ID.
            row.asset_id = asset.id
            if parent.imported_asset_id not in (None, asset.id):
                raise TransferStateConflict("handoff parent Asset lineage changed")
            await mark_returned(asset.id)
            # Use a savepoint around the import insert.  If another process
            # wins the receipt/key unique constraint, query that canonical row
            # and return it rather than surfacing a transient import/Asset ID
            # conflict.  Existing ``import_id`` replays still compare the full
            # immutable lineage in ``_save_import_in_session``.
            try:
                async with session.begin_nested():
                    session.add(row)
                    await session.flush()
            except IntegrityError as exc:
                winner = _scalar_one_or_none(
                    await session.execute(
                        select(ExternalHandoffImportRecord)
                        .where(
                            ExternalHandoffImportRecord.workspace_id == workspace_id,
                            ExternalHandoffImportRecord.project_id == project_id,
                            ExternalHandoffImportRecord.receipt_id == row.receipt_id,
                            ExternalHandoffImportRecord.idempotency_key == row.idempotency_key,
                        )
                        .with_for_update()
                    )
                )
                if winner is None:
                    raise TransferIdempotencyConflict("durable handoff import conflict") from exc
                if (
                    winner.command_id != row.command_id
                    or winner.checksum != checksum
                    or str(winner.mime_type).lower() != str(row.mime_type).lower()
                    or int(winner.byte_size) != int(row.byte_size)
                    or winner.status != "imported"
                ):
                    raise TransferIdempotencyConflict("handoff import idempotency payload changed") from exc
                winner_asset = validate_asset(
                    _scalar_one_or_none(
                        await session.execute(
                            select(Asset)
                            .where(
                                Asset.workspace_id == workspace_id,
                                Asset.project_id == project_id,
                                Asset.id == winner.asset_id,
                            )
                            .with_for_update()
                        )
                    )
                )
                if parent.imported_asset_id not in (None, winner_asset.id):
                    raise TransferStateConflict("handoff parent Asset lineage changed")
                await mark_returned(winner_asset.id)
                return winner
            return row

    async def save_case_bundle(self, row: CaseBundle, scope: ScopeContext | Mapping[str, Any] | Any) -> CaseBundle:
        _require_write(scope)
        return await self._save(row, CaseBundle, scope)

    async def save_case_preview(self, row: CaseImportPreview, scope: ScopeContext | Mapping[str, Any] | Any) -> CaseImportPreview:
        return await self._save(row, CaseImportPreview, scope)

    async def save_case_receipt(self, row: CaseReceipt, scope: ScopeContext | Mapping[str, Any] | Any) -> CaseReceipt:
        _require_write(scope)
        return await self._save(row, CaseReceipt, scope)

    async def save_case_import(self, row: CaseImportRecord, scope: ScopeContext | Mapping[str, Any] | Any) -> CaseImportRecord:
        _require_write(scope)
        return await self._save(row, CaseImportRecord, scope)

    async def _save_import_in_session(
        self,
        session: AsyncSession,
        row: T,
        model: type[Any],
        *,
        principal_id: str,
        workspace_id: str,
        project_id: str,
        digest: str,
    ) -> T:
        """Persist one imported-lineage row in an existing transaction.

        Import rows intentionally have no client idempotency key of their own:
        their immutable receipt/source lineage is the idempotency boundary.
        A replay therefore locks by ``import_id`` and compares the full
        request digest before returning the durable winner.
        """

        if (
            getattr(row, "workspace_id", None) != workspace_id
            or getattr(row, "project_id", None) != project_id
            or getattr(row, "principal_id", None) != principal_id
        ):
            raise TransferPostgresError("import row scope does not match caller scope")
        existing = _scalar_one_or_none(
            await session.execute(
                select(model)
                .where(
                    model.workspace_id == workspace_id,
                    model.project_id == project_id,
                    model.import_id == getattr(row, "import_id"),
                )
                .with_for_update()
            )
        )
        if existing is not None:
            if _digest_for(existing) != digest:
                raise TransferIdempotencyConflict("import row id was reused with a different digest")
            # The import ID is immutable lineage.  A matching digest should
            # already imply these values, but keep the explicit checks to
            # reject a malformed legacy row rather than exposing it on replay.
            for field in ("receipt_id", "command_id", "bundle_id", "source_entry_id", "asset_id", "checksum"):
                left = getattr(existing, field, None)
                right = getattr(row, field, None)
                if left is not None and right is not None and left != right:
                    raise TransferIdempotencyConflict("import row lineage changed")
            return existing
        try:
            async with session.begin_nested():
                session.add(row)
                await session.flush()
        except IntegrityError as exc:
            # A concurrent finalize may have inserted the same immutable
            # import row after our preflight.  Re-read the winner after the
            # savepoint instead of converting a harmless replay into a 409.
            winner = _scalar_one_or_none(
                await session.execute(
                    select(model)
                    .where(
                        model.workspace_id == workspace_id,
                        model.project_id == project_id,
                        model.import_id == getattr(row, "import_id"),
                    )
                    .with_for_update()
                )
            )
            if winner is not None and _digest_for(winner) == digest:
                for field in ("receipt_id", "command_id", "bundle_id", "source_entry_id", "asset_id", "checksum"):
                    left = getattr(winner, field, None)
                    right = getattr(row, field, None)
                    if left is not None and right is not None and left != right:
                        break
                else:
                    return winner
            raise TransferIdempotencyConflict("durable import lineage conflict") from exc
        return row

    async def atomic_case_import(
        self,
        receipt: CaseReceipt,
        imports: Sequence[CaseImportRecord],
        scope: ScopeContext | Mapping[str, Any] | Any,
        *,
        session: AsyncSession | None = None,
    ) -> CaseReceipt:
        """Persist a Case confirmation and all imported rows atomically.

        The domain callback boundary may create CAS/Asset rows before the
        service returns.  Keeping the receipt and every immutable import
        projection in this one SQL transaction prevents a response-loss or
        constraint failure from leaving a confirmed receipt with only a
        partial set of imported lineage rows.
        """

        _require_write(scope)
        principal_id, workspace_id, project_id = self._scope_filter(CaseReceipt, scope)
        if receipt.action != "confirm" or receipt.status != "confirmed":
            raise TransferStateConflict("case atomic import requires a confirmed receipt")
        if receipt.workspace_id != workspace_id or receipt.project_id != project_id or receipt.principal_id != principal_id:
            raise TransferPostgresError("row scope does not match caller scope")
        digest = _digest_for(receipt)
        if digest is None:
            raise TransferPostgresError("durable case receipt requires a digest")
        imported_rows = tuple(imports)
        expected_ids = tuple(getattr(receipt, "imported_record_ids_json", ()) or ())
        imported_ids = tuple(getattr(item, "import_id", None) for item in imported_rows)
        if (
            not expected_ids
            or len(expected_ids) != len(set(expected_ids))
            or len(imported_ids) != len(set(imported_ids))
            or set(expected_ids) != set(imported_ids)
        ):
            raise TransferPostgresError("case receipt imported IDs do not match imported rows")
        for name, value in vars(receipt).items():
            if name.endswith("_json") or name in {"bundle_json", "entries_json", "remap_json", "source_checksums_json", "decision_counts_json"}:
                _safe_json(value, name)

        async def persist_in_session(active_session: AsyncSession) -> CaseReceipt:
            persisted = await self._save_in_session(
                active_session,
                receipt,
                CaseReceipt,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                digest=digest,
            )
            if persisted.receipt_id != receipt.receipt_id:
                # Another API process won the same scoped confirm key while
                # this request was waiting on the preview row lock.  Its
                # immutable receipt/import IDs are canonical; callback
                # idempotency ensures this transaction has no new Asset rows
                # to publish for the same checksums, so converge immediately
                # instead of comparing transient import IDs.
                return persisted
            persisted_ids = tuple(getattr(persisted, "imported_record_ids_json", ()) or ())
            if set(persisted_ids) != set(expected_ids):
                raise TransferIdempotencyConflict("case receipt imported IDs changed")
            for imported in imported_rows:
                imported_digest = _digest_for(imported)
                if imported_digest is None:
                    raise TransferPostgresError("durable case import requires a digest")
                if (
                    getattr(imported, "receipt_id", None) != persisted.receipt_id
                    or getattr(imported, "bundle_id", None) != persisted.bundle_id
                ):
                    raise TransferStateConflict("case import does not belong to confirmed receipt")
                await self._save_import_in_session(
                    active_session,
                    imported,
                    CaseImportRecord,
                    principal_id=principal_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    digest=imported_digest,
                )
            flush = getattr(active_session, "flush", None)
            if callable(flush):
                await _maybe_await(flush())
            return persisted

        if session is not None:
            # The Case callback owns the open Asset transaction.  Joining that
            # exact session is what makes Asset + receipt + import rows commit
            # (or roll back) as one unit; opening a second transaction here
            # would reintroduce the crash window this method closes.
            return await persist_in_session(session)
        async with self._transaction() as active_session:
            return await persist_in_session(active_session)

    async def atomic_rebuild_retrieval(
        self,
        cases: Sequence[RetrievalCase],
        rollups: Sequence[AnalyticsRollup],
        receipt: RetrievalRebuildReceipt,
        scope: ScopeContext | Mapping[str, Any] | Any,
    ) -> RetrievalRebuildReceipt:
        """Replace one tenant's retrieval projection in one SQL transaction.

        A rebuild is a materialized-view replacement, not a stream of
        independent idempotent inserts.  Deleting and inserting the scoped
        rows under one transaction gives readers either the old complete
        generation or the new complete generation; a crash cannot leave a
        partially materialized projection that a fresh process mistakes for
        the source of truth.
        """

        _require_write(scope)
        principal_id, workspace_id, project_id = self._scope_filter(RetrievalRebuildReceipt, scope)
        if (
            receipt.workspace_id != workspace_id
            or receipt.project_id != project_id
            or receipt.principal_id != principal_id
        ):
            raise TransferPostgresError("retrieval rebuild receipt scope does not match caller scope")
        for case in cases:
            if case.workspace_id != workspace_id or case.project_id != project_id:
                raise TransferPostgresError("retrieval case scope does not match caller scope")
            _digest_for(case)
            _safe_json(case.dimensions_json, "dimensions_json")
            _safe_json(case.tags_json, "tags_json")
            _safe_json(case.parameters_json, "parameters_json")
        for rollup in rollups:
            if rollup.workspace_id != workspace_id or rollup.project_id != project_id:
                raise TransferPostgresError("analytics rollup scope does not match caller scope")
            _digest_for(rollup)
            _safe_json(rollup.decision_counts_json, "decision_counts_json")
        for name, value in vars(receipt).items():
            if name.endswith("_json"):
                _safe_json(value, name)

        # A retrieval receipt is only idempotent when it binds the complete
        # case and analytics materialization.  Compute this before entering
        # the transaction so same-key replays with a different rollup set are
        # rejected even when the case projection hash is unchanged.
        materialization_digest = _retrieval_materialization_digest(cases, rollups)
        supplied_materialization_digest = getattr(receipt, "materialization_digest", None)
        if supplied_materialization_digest is not None and supplied_materialization_digest != materialization_digest:
            raise TransferIdempotencyConflict("retrieval materialization digest does not match rows")
        if hasattr(receipt, "materialization_digest"):
            receipt.materialization_digest = materialization_digest
        digest = materialization_digest

        async with self._transaction() as session:
            # Lock the tenant row to serialize concurrent rebuilds.  The
            # projection tables can be empty, so locking an existing case is
            # insufficient to prevent two empty/new generations racing.
            project_row = _scalar_one_or_none(
                await session.execute(
                    select(Project)
                    .where(
                        Project.workspace_id == workspace_id,
                        Project.id == project_id,
                    )
                    .with_for_update()
                )
            )
            if project_row is None:
                raise TransferNotFound("retrieval rebuild project is not available in caller scope")

            head = _scalar_one_or_none(
                await session.execute(
                    select(RetrievalProjectionHead)
                    .where(
                        RetrievalProjectionHead.workspace_id == workspace_id,
                        RetrievalProjectionHead.project_id == project_id,
                    )
                    .with_for_update()
                )
            )
            if head is None:
                # The Project row lock serializes first-head creation across
                # API/worker processes, including the empty-projection case.
                head = RetrievalProjectionHead(
                    workspace_id=workspace_id,
                    project_id=project_id,
                    active_receipt_id=None,
                    projection_hash=None,
                    generation=0,
                )
                session.add(head)
                await session.flush()

            existing_receipt = _scalar_one_or_none(
                await session.execute(
                    select(RetrievalRebuildReceipt)
                    .where(
                        RetrievalRebuildReceipt.workspace_id == workspace_id,
                        RetrievalRebuildReceipt.project_id == project_id,
                        RetrievalRebuildReceipt.principal_id == principal_id,
                        RetrievalRebuildReceipt.idempotency_key == receipt.idempotency_key,
                    )
                    .with_for_update()
                )
            )
            if existing_receipt is not None:
                existing_materialization_digest = getattr(existing_receipt, "materialization_digest", None)
                if existing_materialization_digest is None:
                    # Receipts written before migration 0043 are keyed only by
                    # projection_hash.  If this is the currently active
                    # generation, compare the complete persisted case/rollup
                    # set before sealing the nullable proof column.  If it is
                    # historical, the replacement below supplies the exact
                    # candidate generation and seals the row atomically.
                    if getattr(existing_receipt, "projection_hash", None) != getattr(receipt, "projection_hash", None):
                        raise TransferIdempotencyConflict("retrieval rebuild projection digest changed")
                    if head.active_receipt_id == existing_receipt.receipt_id:
                        current_cases = list(
                            (
                                await session.execute(
                                    select(RetrievalCase).where(
                                        RetrievalCase.workspace_id == workspace_id,
                                        RetrievalCase.project_id == project_id,
                                    )
                                )
                            ).scalars()
                        )
                        current_rollups = list(
                            (
                                await session.execute(
                                    select(AnalyticsRollup).where(
                                        AnalyticsRollup.workspace_id == workspace_id,
                                        AnalyticsRollup.project_id == project_id,
                                    )
                                )
                            ).scalars()
                        )
                        if _retrieval_materialization_digest(current_cases, current_rollups) != digest:
                            raise TransferIdempotencyConflict("retrieval rebuild materialization digest changed")
                    else:
                        # An inactive pre-0043 receipt has no historical
                        # case/rollup digest to prove what it represented.
                        # Reusing its idempotency key would let arbitrary
                        # candidate rollups be attached to that old receipt;
                        # require an operator-led rebuild/new key instead.
                        raise TransferIdempotencyConflict(
                            "inactive legacy retrieval receipt lacks materialization proof"
                        )
                    existing_receipt.materialization_digest = digest
                elif existing_materialization_digest != digest:
                    raise TransferIdempotencyConflict("retrieval rebuild idempotency digest changed")
                # A projection hash is also the natural idempotency key, but
                # an older generation with the same hash may no longer be the
                # active materialized view (A→B→A).  Only replay the historical
                # receipt when the currently visible rows are exactly that
                # generation.  Otherwise continue through replacement below;
                # ``_save_in_session`` will return the existing receipt after
                # the active rows have been restored.
                active_hash_counts = list(
                    (
                        await session.execute(
                            select(
                                RetrievalCase.projection_hash,
                                func.count(RetrievalCase.case_id),
                            )
                            .where(
                                RetrievalCase.workspace_id == workspace_id,
                                RetrievalCase.project_id == project_id,
                            )
                            .group_by(RetrievalCase.projection_hash)
                        )
                    ).all()
                )
                active_total = sum(int(count or 0) for _, count in active_hash_counts)
                active_matching = sum(
                    int(count or 0)
                    for projection_hash, count in active_hash_counts
                    if projection_hash == existing_receipt.projection_hash
                )
                expected_count = int(existing_receipt.record_count or 0)
                if (
                    head.active_receipt_id == existing_receipt.receipt_id
                    and active_total == expected_count
                    and active_matching == expected_count
                ):
                    return existing_receipt

            await session.execute(
                delete(RetrievalCase).where(
                    RetrievalCase.workspace_id == workspace_id,
                    RetrievalCase.project_id == project_id,
                )
            )
            await session.execute(
                delete(AnalyticsRollup).where(
                    AnalyticsRollup.workspace_id == workspace_id,
                    AnalyticsRollup.project_id == project_id,
                )
            )
            session.add_all(tuple(cases))
            session.add_all(tuple(rollups))
            await session.flush()
            persisted = await self._save_in_session(
                session,
                receipt,
                RetrievalRebuildReceipt,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                digest=digest,
            )
            head.active_receipt_id = persisted.receipt_id
            head.projection_hash = persisted.projection_hash
            head.generation = int(head.generation or 0) + 1
            head.updated_at = datetime.now(timezone.utc)
            await session.flush()
            return persisted

    async def save_rebuild_receipt(self, row: RetrievalRebuildReceipt, scope: ScopeContext | Mapping[str, Any] | Any) -> RetrievalRebuildReceipt:
        _require_write(scope)
        return await self._save(row, RetrievalRebuildReceipt, scope)

    @staticmethod
    async def _invalidate_retrieval_head(
        session: AsyncSession,
        workspace_id: str,
        project_id: str,
    ) -> None:
        """Invalidate the active generation after a standalone row mutation."""

        head = _scalar_one_or_none(
            await session.execute(
                select(RetrievalProjectionHead)
                .where(
                    RetrievalProjectionHead.workspace_id == workspace_id,
                    RetrievalProjectionHead.project_id == project_id,
                )
                .with_for_update()
            )
        )
        if head is None:
            return
        head.active_receipt_id = None
        head.projection_hash = None
        head.generation = int(head.generation or 0) + 1
        head.updated_at = datetime.now(timezone.utc)

    async def save_analytics_rollup(self, row: AnalyticsRollup, scope: ScopeContext | Mapping[str, Any] | Any) -> AnalyticsRollup:
        _require_write(scope)
        principal_id, workspace_id, project_id = self._scope_filter(AnalyticsRollup, scope)
        if row.workspace_id != workspace_id or row.project_id != project_id:
            raise TransferPostgresError("row scope does not match caller scope")
        if row.principal_id is not None and row.principal_id != principal_id:
            raise TransferPostgresError("row principal does not match caller scope")
        _digest_for(row)
        _safe_json(row.decision_counts_json, "decision_counts_json")
        async with self._transaction() as session:
            existing = _scalar_one_or_none(await session.execute(
                select(AnalyticsRollup).where(
                    AnalyticsRollup.workspace_id == workspace_id,
                    AnalyticsRollup.project_id == project_id,
                    AnalyticsRollup.query_digest == row.query_digest,
                    AnalyticsRollup.as_of == row.as_of,
                    AnalyticsRollup.group_by == row.group_by,
                    AnalyticsRollup.key == row.key,
                ).with_for_update()
            ))
            if existing is not None:
                if _digest_rows((existing,), _RETRIEVAL_ROLLUP_DIGEST_FIELDS) != _digest_rows((row,), _RETRIEVAL_ROLLUP_DIGEST_FIELDS):
                    raise TransferIdempotencyConflict("durable analytics rollup content conflict")
                return existing
            session.add(row)
            try:
                await session.flush()
            except IntegrityError as exc:
                raise TransferIdempotencyConflict("durable analytics rollup conflict") from exc
            await self._invalidate_retrieval_head(session, workspace_id, project_id)
            return row

    async def upsert_retrieval_case(self, row: RetrievalCase, scope: ScopeContext | Mapping[str, Any] | Any) -> RetrievalCase:
        _require_write(scope)
        _, workspace_id, project_id = _retrieval_scope_values(scope)
        if row.workspace_id != workspace_id or row.project_id != project_id:
            raise TransferPostgresError("row scope does not match caller scope")
        _digest_for(row)
        _safe_json(row.parameters_json, "parameters_json")
        async with self._transaction() as session:
            existing = _scalar_one_or_none(
                await session.execute(
                    select(RetrievalCase)
                    .where(
                        RetrievalCase.workspace_id == workspace_id,
                        RetrievalCase.project_id == project_id,
                        RetrievalCase.case_id == row.case_id,
                    )
                    .with_for_update()
                )
            )
            if existing is None:
                session.add(row)
                await session.flush()
                await self._invalidate_retrieval_head(session, workspace_id, project_id)
                return row
            if existing.projection_hash != row.projection_hash:
                # RetrievalCase is a materialized read model, not an
                # immutable source record.  A rebuild after a deploy may
                # legitimately change its projection hash (for example when
                # a new server-owned lineage field is normalized).  Update
                # the scoped row in place under the lock so rebuilds are
                # restart-safe instead of surfacing a false idempotency
                # conflict.
                for field in (
                    "evaluation_id",
                    "output_version_id",
                    "output_id",
                    "asset_id",
                    "run_id",
                    "manifest_id",
                    "decision",
                    "score",
                    "reason",
                    "dimensions_json",
                    "tags_json",
                    "workflow_key",
                    "workflow_version",
                    "model_checksums_json",
                    "seed",
                    "stage",
                    "pattern_id",
                    "identity_id",
                    "parameters_json",
                    "status",
                    "stale",
                    "deleted",
                    "projection_version",
                    "projection_hash",
                    "created_at",
                ):
                    setattr(existing, field, getattr(row, field))
                await session.flush()
                await self._invalidate_retrieval_head(session, workspace_id, project_id)
            return existing

    async def get(self, model: type[T], record_id: str, scope: ScopeContext | Mapping[str, Any] | Any, *, id_field: str | None = None) -> T:
        retrieval_model = model in {RetrievalCase, AnalyticsRollup}
        if retrieval_model:
            principal_id, workspace_id, project_id = _retrieval_scope_values(scope)
        else:
            principal_id, workspace_id, project_id = self._scope_filter(model, scope)
        field = getattr(model, id_field or "id", None)
        if field is None:
            field = getattr(model, id_field or "receipt_id", None) or getattr(model, id_field or "case_id", None) or getattr(model, id_field or "bundle_id", None)
        if field is None:
            raise TransferPostgresError("model has no supported identity field")
        async with self._transaction() as session:
            conditions = [model.workspace_id == workspace_id, model.project_id == project_id, field == record_id]
            principal_field = getattr(model, "principal_id", None)
            if principal_field is None:
                principal_field = getattr(model, "target_principal_id", None)
            if principal_field is not None and principal_id is not None and not _scope_can_admin(scope):
                conditions.append(principal_field == principal_id)
            row = _scalar_one_or_none(
                await session.execute(
                    select(model).where(*conditions)
                )
            )
            if row is None:
                raise TransferNotFound("resource not found")
            row_principal = getattr(row, "principal_id", None)
            if row_principal is None:
                row_principal = getattr(row, "target_principal_id", None)
            if row_principal is not None and principal_id is not None and row_principal != principal_id and not _scope_can_admin(scope):
                raise TransferNotFound("resource not found")
            return row

    async def _transition(
        self,
        model: type[T],
        record_id: str,
        scope: ScopeContext | Mapping[str, Any] | Any,
        status: str,
        *,
        id_field: str,
        expected_status: str | None = None,
    ) -> T:
        """Lock one scoped row, validate its lifecycle, and update status."""

        _require_write(scope)
        principal_id, workspace_id, project_id = self._scope_filter(model, scope)
        allowed: dict[str, set[str]] = {
            "confirmed": {"confirmed", "completed", "rolled_back", "failed"},
            "rejected": {"rejected"},
            "rolled_back": {"rolled_back"},
            "imported": {"imported", "rolled_back"},
        }
        async with self._transaction() as session:
            conditions = [
                getattr(model, "workspace_id") == workspace_id,
                getattr(model, "project_id") == project_id,
                getattr(model, id_field) == record_id,
            ]
            principal_column = getattr(model, "principal_id", None)
            if principal_column is not None and not _scope_can_admin(scope):
                conditions.append(principal_column == principal_id)
            row = _scalar_one_or_none(await session.execute(select(model).where(*conditions).with_for_update()))
            if row is None:
                raise TransferNotFound("resource not found")
            current = str(getattr(row, "status", ""))
            if expected_status is not None and current != expected_status:
                raise TransferStateConflict("resource state is stale")
            if status not in allowed.get(current, set()):
                raise TransferStateConflict(f"invalid transfer transition: {current} -> {status}")
            setattr(row, "status", status)
            if status == "rolled_back" and hasattr(row, "rolled_back_at"):
                setattr(row, "rolled_back_at", datetime.now(timezone.utc))
            flush = getattr(session, "flush", None)
            if callable(flush):
                await _maybe_await(flush())
            return row

    async def transition_handoff_import(self, import_id: str, scope: ScopeContext | Mapping[str, Any] | Any, *, status: str = "rolled_back", expected_status: str | None = "imported") -> ExternalHandoffImportRecord:
        return await self._transition(ExternalHandoffImportRecord, import_id, scope, status, id_field="import_id", expected_status=expected_status)

    async def transition_case_import(self, import_id: str, scope: ScopeContext | Mapping[str, Any] | Any, *, status: str = "rolled_back", expected_status: str | None = "imported") -> CaseImportRecord:
        return await self._transition(CaseImportRecord, import_id, scope, status, id_field="import_id", expected_status=expected_status)

    async def transition_handoff_receipt(self, receipt_id: str, scope: ScopeContext | Mapping[str, Any] | Any, *, status: str, expected_status: str | None = None) -> ExternalHandoffReceipt:
        return await self._transition(ExternalHandoffReceipt, receipt_id, scope, status, id_field="receipt_id", expected_status=expected_status)

    async def transition_case_receipt(self, receipt_id: str, scope: ScopeContext | Mapping[str, Any] | Any, *, status: str, expected_status: str | None = None) -> CaseReceipt:
        return await self._transition(CaseReceipt, receipt_id, scope, status, id_field="receipt_id", expected_status=expected_status)

    async def _atomic_rollback_receipt(
        self,
        row: T,
        receipt_model: type[Any],
        import_model: type[Any],
        scope: ScopeContext | Mapping[str, Any] | Any,
        *,
        import_ids: Sequence[str] | None = None,
        imported_asset_id: str | None = None,
    ) -> T:
        """Persist a rollback receipt and imported-row tombstones together.

        The domain services deliberately own CAS/source callbacks and return
        an immutable compensating receipt.  This adapter owns the durable
        boundary: the parent confirmation and every imported lineage row are
        row-locked, the rollback receipt is idempotently inserted, and all
        imported rows are transitioned before the transaction commits.  A
        process crash therefore cannot leave a committed rollback receipt with
        ``status='imported'`` rows (or vice versa).

        ``imported_asset_id`` is used by Handoff, whose public receipt carries
        the returned asset rather than the private import ID.  Case receipts
        pass their explicit ``import_ids`` list instead.
        """

        _require_write(scope)
        principal_id, workspace_id, project_id = self._scope_filter(receipt_model, scope)
        if getattr(row, "workspace_id", None) != workspace_id or getattr(row, "project_id", None) != project_id:
            raise TransferPostgresError("row scope does not match caller scope")
        row_principal = getattr(row, "principal_id", None)
        if row_principal is not None and row_principal != principal_id:
            raise TransferPostgresError("row principal does not match caller scope")
        digest = _digest_for(row)
        if digest is None:
            raise TransferPostgresError("durable rollback rows require a digest")
        parent_receipt_id = getattr(row, "parent_receipt_id", None)
        if not isinstance(parent_receipt_id, str) or not parent_receipt_id:
            raise TransferPostgresError("rollback receipt must identify its parent confirmation")

        # Validate JSON projections before opening a transaction.  This keeps
        # malformed callback data from poisoning an otherwise valid rollback.
        for name, value in vars(row).items():
            if name.endswith("_json") or name in {"bundle_json", "entries_json", "remap_json", "source_checksums_json", "decision_counts_json"}:
                _safe_json(value, name)

        async with self._transaction() as session:
            parent = _scalar_one_or_none(
                await session.execute(
                    select(receipt_model)
                    .where(
                        receipt_model.workspace_id == workspace_id,
                        receipt_model.project_id == project_id,
                        receipt_model.receipt_id == parent_receipt_id,
                    )
                    .with_for_update()
                )
            )
            if parent is None:
                raise TransferNotFound("parent confirmation receipt not found")
            if getattr(parent, "action", None) != "confirm" or getattr(parent, "status", None) != "confirmed":
                raise TransferStateConflict("only a confirmed receipt can be rolled back")
            parent_principal = getattr(parent, "principal_id", None)
            if parent_principal is not None and parent_principal != principal_id and not _scope_can_admin(scope):
                raise TransferNotFound("parent confirmation receipt not found")
            # A rollback row is a compensating action for exactly one immutable
            # confirmation.  Do not let a forged row reuse a valid parent ID
            # while pointing at another command/bundle or digest.
            for field in ("command_id", "handoff_id", "bundle_id", "command_digest", "operation_digest"):
                child_value = getattr(row, field, None)
                parent_value = getattr(parent, field, None)
                if child_value is not None and parent_value is not None and child_value != parent_value:
                    raise TransferStateConflict("rollback receipt lineage does not match its parent")

            import_conditions = [
                import_model.workspace_id == workspace_id,
                import_model.project_id == project_id,
                import_model.receipt_id == parent_receipt_id,
            ]
            if import_ids:
                # SQLAlchemy's ``in_`` is available on the mapped identity
                # column.  Keep the values opaque and bounded by the domain
                # receipt; the exact-count check below rejects forged IDs.
                import_conditions.append(import_model.import_id.in_(tuple(import_ids)))
            if imported_asset_id is not None:
                import_conditions.append(import_model.asset_id == imported_asset_id)
            rows = list(
                (
                    await session.execute(
                        select(import_model).where(*import_conditions).with_for_update()
                    )
                )
                .scalars()
                .all()
            )
            if not rows:
                raise TransferStateConflict("confirmed transfer has no imported records")
            if import_ids and {getattr(item, "import_id", None) for item in rows} != set(import_ids):
                raise TransferNotFound("rollback imported records are outside the parent receipt")
            if imported_asset_id is not None and len(rows) != 1:
                raise TransferStateConflict("rollback asset lineage is ambiguous")
            for imported in rows:
                imported_principal = getattr(imported, "principal_id", None)
                if imported_principal is not None and imported_principal != principal_id and not _scope_can_admin(scope):
                    raise TransferNotFound("rollback imported record not found")
                for field in ("command_id", "bundle_id"):
                    imported_value = getattr(imported, field, None)
                    parent_value = getattr(parent, field, None)
                    if imported_value is not None and parent_value is not None and imported_value != parent_value:
                        raise TransferStateConflict("rollback imported lineage does not match its parent")

            existing_rollback = False
            rollback_key = getattr(row, "idempotency_key", None)
            if rollback_key:
                existing_row = _scalar_one_or_none(
                    await session.execute(
                        select(receipt_model)
                        .where(
                            receipt_model.workspace_id == workspace_id,
                            receipt_model.project_id == project_id,
                            receipt_model.principal_id == principal_id,
                            receipt_model.action == getattr(row, "action", "rollback"),
                            receipt_model.idempotency_key == rollback_key,
                        )
                        .with_for_update()
                    )
                )
                if existing_row is not None:
                    if _digest_for(existing_row) != digest:
                        raise TransferIdempotencyConflict("rollback idempotency digest changed")
                    existing_rollback = True
            if any(str(getattr(imported, "status", "")) == "rolled_back" for imported in rows) and not existing_rollback:
                # Do not insert a fresh compensating receipt over an already
                # tombstoned import set.  This preflight also prevents a
                # savepoint insert from surviving a later state exception on
                # adapters whose outer transaction is caller-owned.
                raise TransferStateConflict("imported record is already rolled back")

            # The receipt write is part of this same transaction.  If a
            # concurrent request already won the key, ``_save_in_session``
            # returns that immutable row and we simply make sure any rows left
            # imported by an older partial deployment are repaired atomically.
            persisted = await self._save_in_session(
                session,
                row,
                receipt_model,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                digest=digest,
            )
            existing_rollback = existing_rollback or persisted is not row
            for imported in rows:
                current = str(getattr(imported, "status", ""))
                if current == "imported":
                    setattr(imported, "status", "rolled_back")
                    if hasattr(imported, "rolled_back_at"):
                        setattr(imported, "rolled_back_at", datetime.now(timezone.utc))
                elif current == "rolled_back":
                    if not existing_rollback:
                        # A tombstone without its compensating receipt means
                        # the durable state is inconsistent.  Do not silently
                        # manufacture a second receipt over it.
                        raise TransferStateConflict("imported record is already rolled back")
                else:
                    raise TransferStateConflict(f"invalid imported record state: {current}")
            if receipt_model is ExternalHandoffReceipt:
                handoff = _scalar_one_or_none(
                    await session.execute(
                        select(ExternalHandoff)
                        .where(
                            ExternalHandoff.id == persisted.handoff_id,
                            ExternalHandoff.workspace_id == workspace_id,
                            ExternalHandoff.project_id == project_id,
                        )
                        .with_for_update()
                    )
                )
                command = _scalar_one_or_none(
                    await session.execute(
                        select(StructuredCommandRecord)
                        .where(
                            StructuredCommandRecord.id == persisted.command_id,
                            StructuredCommandRecord.workspace_id == workspace_id,
                            StructuredCommandRecord.project_id == project_id,
                        )
                        .with_for_update()
                    )
                )
                if handoff is None or command is None:
                    raise TransferStateConflict("handoff rollback parent lineage is unavailable")
                if handoff.command_id != persisted.command_id or command.principal_id != principal_id:
                    raise TransferStateConflict("handoff rollback parent lineage changed")
                if handoff.receipt_id not in {None, persisted.receipt_id, persisted.parent_receipt_id}:
                    raise TransferStateConflict("handoff rollback receipt linkage changed")
                if str(handoff.status) not in {"confirmed", "returned", "rolled_back"}:
                    raise TransferStateConflict(f"invalid handoff lifecycle: {handoff.status} -> rolled_back")
                if str(command.status) not in {"draft", "accepted", "completed"}:
                    raise TransferStateConflict(f"invalid command lifecycle: {command.status} -> completed")
                handoff.status = "rolled_back"
                handoff.receipt_id = persisted.receipt_id
                command.status = "completed"
                command.receipt_id = persisted.receipt_id
            flush = getattr(session, "flush", None)
            if callable(flush):
                await _maybe_await(flush())
            return persisted

    async def atomic_handoff_rollback(
        self,
        row: ExternalHandoffReceipt,
        scope: ScopeContext | Mapping[str, Any] | Any,
    ) -> ExternalHandoffReceipt:
        """Atomically persist a Handoff rollback receipt and Asset tombstone."""

        return await self._atomic_rollback_receipt(
            row,
            ExternalHandoffReceipt,
            ExternalHandoffImportRecord,
            scope,
            imported_asset_id=getattr(row, "imported_asset_id", None),
        )

    async def atomic_case_rollback(
        self,
        row: CaseReceipt,
        scope: ScopeContext | Mapping[str, Any] | Any,
    ) -> CaseReceipt:
        """Atomically persist a Case rollback receipt and import tombstones."""

        ids = tuple(getattr(row, "imported_record_ids_json", ()) or ())
        return await self._atomic_rollback_receipt(
            row,
            CaseReceipt,
            CaseImportRecord,
            scope,
            import_ids=ids,
        )

    async def list_retrieval_cases(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 50, after: tuple[datetime, str] | None = None) -> list[RetrievalCase]:
        _, workspace_id, project_id = _retrieval_scope_values(scope)
        if limit < 1 or limit > 200:
            raise TransferPostgresError("retrieval page limit must be between 1 and 200")
        async with self._transaction() as session:
            conditions = [RetrievalCase.workspace_id == workspace_id, RetrievalCase.project_id == project_id]
            if after is not None:
                created_at, case_id = after
                # Keep the boundary in SQL.  The previous implementation
                # loaded the complete tenant projection and filtered it in
                # Python, which made a large project an accidental OFFSET
                # scan and allowed a stale worker to observe rows outside the
                # requested page.  The OR form is equivalent to the
                # lexicographic tuple comparison and works on every supported
                # SQLAlchemy/PostgreSQL version without relying on dialect
                # tuple rendering.
                conditions.append(
                    or_(
                        RetrievalCase.created_at < created_at,
                        and_(RetrievalCase.created_at == created_at, RetrievalCase.case_id < case_id),
                    )
                )
            statement = (
                select(RetrievalCase)
                .where(*conditions)
                .order_by(RetrievalCase.created_at.desc(), RetrievalCase.case_id.desc())
                .limit(limit)
            )
            return list((await session.execute(statement)).scalars().all())

    @staticmethod
    def _keyset_clause(
        model: type[Any],
        marker: tuple[datetime, str] | None,
        *,
        descending: bool = False,
        id_field: str = "id",
    ) -> Any | None:
        """Build a scope-independent SQL keyset predicate.

        ``created_at`` is the primary stable ordering and the opaque row id is
        the tie breaker.  Both columns are immutable for Core source rows, so
        a restart can resume a page without an offset or duplicate/skip
        behaviour.  The caller supplies tenant predicates separately.
        """

        if marker is None:
            return None
        created_at, record_id = marker
        created_column = getattr(model, "created_at", None)
        id_column = getattr(model, id_field, None)
        if created_column is None or id_column is None:
            raise TransferPostgresError(f"{model.__name__} cannot be keyset paged")
        if descending:
            return or_(
                created_column < created_at,
                and_(created_column == created_at, id_column < record_id),
            )
        return or_(
            created_column > created_at,
            and_(created_column == created_at, id_column > record_id),
        )

    async def _list_keyset_rows(
        self,
        session: AsyncSession,
        model: type[T],
        conditions: Sequence[Any],
        *,
        limit: int,
        id_field: str = "id",
        descending: bool = False,
    ) -> list[T]:
        """Read a model through SQL keyset pages, never an OFFSET scan."""

        if limit < 1 or limit > 100_000:
            raise TransferPostgresError("retrieval source limit is outside the allowed range")
        page_size = min(200, limit)
        rows: list[T] = []
        marker: tuple[datetime, str] | None = None
        exhausted = False
        created_column = getattr(model, "created_at", None)
        id_column = getattr(model, id_field, None)
        if created_column is None or id_column is None:
            raise TransferPostgresError(f"{model.__name__} cannot be keyset paged")
        while len(rows) < limit:
            page_limit = min(page_size, limit - len(rows))
            page_conditions = list(conditions)
            boundary = self._keyset_clause(model, marker, descending=descending, id_field=id_field)
            if boundary is not None:
                page_conditions.append(boundary)
            order = (
                (created_column.desc(), id_column.desc())
                if descending
                else (created_column.asc(), id_column.asc())
            )
            statement = select(model).where(*page_conditions).order_by(*order).limit(page_limit)
            page = list((await session.execute(statement)).scalars().all())
            if len(page) > page_limit:
                raise TransferPostgresError(f"{model.__name__} returned more rows than its keyset page limit")
            rows.extend(page)
            if len(page) < page_limit:
                exhausted = True
                break
            tail = page[-1]
            tail_created_at = _as_datetime(getattr(tail, "created_at", None))
            tail_id = getattr(tail, id_field, None)
            if tail_created_at is None or not isinstance(tail_id, str) or not tail_id:
                raise TransferPostgresError(f"{model.__name__} returned an invalid keyset row")
            marker = (tail_created_at, tail_id)
        if len(rows) >= limit and not exhausted and marker is not None:
            # A bounded source snapshot must never silently truncate.  Probe
            # one row beyond the requested cap; callers can then fail closed
            # instead of sealing a partial retrieval generation as complete.
            boundary = self._keyset_clause(model, marker, descending=descending, id_field=id_field)
            if boundary is not None:
                order = (
                    (created_column.desc(), id_column.desc())
                    if descending
                    else (created_column.asc(), id_column.asc())
                )
                probe = list(
                    (await session.execute(select(model).where(*conditions, boundary).order_by(*order).limit(1)))
                    .scalars()
                    .all()
                )
                if probe:
                    raise TransferPostgresError(
                        f"{model.__name__} exceeds the bounded retrieval source limit"
                    )
        return rows

    @staticmethod
    def _safe_source_map(value: Any, *, allowed: set[str]) -> dict[str, Any]:
        """Copy only scalar/typed provenance fields used by retrieval.

        Core request/manifest JSON is intentionally broader than the public
        retrieval card.  Restricting this boundary to known semantic keys
        prevents prompts, storage paths, provider receipts, or raw graph
        fragments from crossing into the projection even when an older worker
        persisted them in ``request_json``/``provenance_json``.
        """

        if not isinstance(value, Mapping):
            return {}
        result: dict[str, Any] = {}
        for key, child in value.items():
            name = str(key)
            if name not in allowed:
                continue
            if name == "model_checksum":
                # Core Run/Manifest receipts persist the attested model as a
                # singular field, while RetrievalCase exposes the stable
                # plural filter.  Normalize only a real SHA-256 value and do
                # not copy the singular provider/model label through.
                safe_value = _retrieval_safe_scalar(child)
                if isinstance(safe_value, str) and _HEX64.fullmatch(safe_value):
                    result.setdefault("model_checksums", []).append(safe_value)
                continue
            if name in {"parameters", "params"}:
                if not isinstance(child, Mapping):
                    continue
                nested: dict[str, Any] = {}
                for nested_key, nested_value in child.items():
                    safe_key = str(nested_key)
                    if _SENSITIVE.search(safe_key) or any(marker in safe_key.casefold() for marker in ("path", "filepath", "filename")):
                        continue
                    safe_value = _retrieval_safe_scalar(nested_value)
                    if safe_value is not _UNSAFE and safe_key:
                        nested[safe_key] = safe_value
                result[name] = nested
                continue
            if name in {"model_checksums", "models", "tags"}:
                if isinstance(child, (str, bytes)) or not isinstance(child, Sequence):
                    continue
                values = []
                for item in child:
                    safe_value = _retrieval_safe_scalar(item)
                    if safe_value is not _UNSAFE:
                        values.append(safe_value)
                result[name] = values
                continue
            safe_value = _retrieval_safe_scalar(child)
            if safe_value is not _UNSAFE:
                result[name] = safe_value
        if isinstance(result.get("model_checksums"), list):
            result["model_checksums"] = list(dict.fromkeys(result["model_checksums"]))
        return result

    @staticmethod
    def _flatten_lineage_provenance(value: Any) -> dict[str, Any]:
        """Flatten server-owned lineage namespaces for retrieval only.

        Pipeline manifests keep the image binding under
        ``provenance.image_execution_binding`` while Core manifests may use
        ``provenance.core_image``.  Retrieval exposes only the allow-listed
        semantic fields, so flattening these two namespaces lets the existing
        ``model_checksum`` normalizer retain the server-attested digest without
        copying provider credentials, paths, or raw graphs.
        """

        if not isinstance(value, Mapping):
            return {}
        result = dict(value)
        for namespace in ("core_image", "image_execution_binding"):
            child = result.get(namespace)
            if not isinstance(child, Mapping):
                continue
            for key, nested_value in child.items():
                result.setdefault(str(key), nested_value)
            # Be defensive about a Core wrapper that itself nests the binding.
            binding = child.get("image_execution_binding")
            if isinstance(binding, Mapping):
                for key, nested_value in binding.items():
                    result.setdefault(str(key), nested_value)
        return result

    @staticmethod
    def _source_evaluation(row: Any) -> dict[str, Any]:
        source_type = getattr(row, "source_type", None)
        source_type = getattr(source_type, "value", source_type)
        source_id = getattr(row, "source_id", None)
        result: dict[str, Any] = {
            "evaluation_id": row.id,
            "id": row.id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "source_type": source_type,
            "source_id": source_id,
            "decision": row.decision,
            "score": row.score,
            "reason": row.reason,
            "dimensions": dict(getattr(row, "dimensions_json", {}) or {}),
            "tags": list(getattr(row, "tags_json", ()) or ()),
            "created_at": row.created_at,
        }
        # Compare/Evaluation snapshots are immutable source pins.  Only the
        # identifiers are copied; the full source snapshot may contain prompt
        # text or provider metadata and must not enter retrieval provenance.
        snapshot = getattr(row, "source_snapshot_json", None)
        if isinstance(snapshot, Mapping):
            for key in (
                "output_version_id",
                "asset_id",
                "stage_id",
                "pattern_version_id",
                "identity_version_id",
                "run_id",
                "manifest_id",
            ):
                if key in snapshot:
                    result[key] = snapshot[key]
        if source_type == "output_version":
            result.setdefault("output_version_id", source_id)
        elif source_type == "asset":
            result.setdefault("asset_id", source_id)
        elif source_type == "stage":
            result.setdefault("stage_id", source_id)
        elif source_type == "pattern_version":
            result.setdefault("pattern_version_id", source_id)
        return result

    @staticmethod
    def _source_manifest(row: Any) -> dict[str, Any]:
        payload = dict(getattr(row, "manifest_json", {}) or {})
        result: dict[str, Any] = {
            "manifest_id": row.id,
            "id": row.id,
            "run_id": row.run_id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "workflow_definition_id": getattr(row, "workflow_definition_id", None),
            "workflow_version_id": getattr(row, "workflow_version_id", None),
            "workflow_hash": getattr(row, "workflow_hash", None),
            "compiled_graph_hash": getattr(row, "compiled_graph_hash", None),
            "compiler_version": getattr(row, "compiler_version", None),
            "created_at": row.created_at,
        }
        allowed = {
            "workflow_key",
            "workflow_version",
            "workflow_version_id",
            "workflow_definition_id",
            "model_checksums",
            "model_checksum",
            "models",
            "seed",
            "stage",
            "stage_id",
            "pattern_id",
            "pattern_version_id",
            "identity_id",
            "identity_version_id",
            "parameters",
            "params",
            "tags",
            "status",
            "state",
            "run_status",
        }
        provenance = TransferPostgresRepository._flatten_lineage_provenance(payload.get("provenance"))
        result["provenance_json"] = TransferPostgresRepository._safe_source_map(provenance, allowed=allowed)
        for key in allowed:
            if key in payload and key not in result:
                result[key] = TransferPostgresRepository._safe_source_map({key: payload[key]}, allowed=allowed).get(key)
        return result

    @staticmethod
    def _source_output(
        version: Any,
        output: Any | None,
        run: Any | None,
        manifest: Any | None,
    ) -> dict[str, Any]:
        request = dict(getattr(run, "request_json", {}) or {}) if run is not None else {}
        provenance = TransferPostgresRepository._flatten_lineage_provenance(
            getattr(version, "provenance_json", {}) or {}
        )
        allowed = {
            "workflow_key",
            "workflow_version",
            "workflow_version_id",
            "workflow_definition_id",
            "model_checksums",
            "model_checksum",
            "models",
            "seed",
            "stage",
            "stage_id",
            "pattern_id",
            "pattern_version_id",
            "identity_id",
            "identity_version_id",
            "parameters",
            "params",
            "tags",
            "status",
            "state",
            "run_status",
        }
        semantic: dict[str, Any] = {}
        semantic.update(TransferPostgresRepository._safe_source_map(provenance, allowed=allowed))
        semantic.update(TransferPostgresRepository._safe_source_map(request, allowed=allowed))
        if manifest is not None:
            manifest_payload = TransferPostgresRepository._source_manifest(manifest)
            semantic.update(TransferPostgresRepository._safe_source_map(manifest_payload, allowed=allowed))
            semantic.update(
                TransferPostgresRepository._safe_source_map(
                    manifest_payload.get("provenance_json"),
                    allowed=allowed,
                )
            )
        decision = getattr(version, "decision", None)
        if decision is None and output is not None:
            decision = getattr(output, "decision", None)
        status = getattr(run, "status", None) or semantic.get("status") or "succeeded"
        status = str(getattr(status, "value", status)).casefold()
        if run is None or manifest is None or output is None:
            # Foreign keys make these joins mandatory in PostgreSQL.  Keep a
            # defensive quarantine for historical/double rows so a partial
            # source snapshot can never be promoted as a successful case.
            status = "quarantined"
        if status in {"completed", "success", "output_pending"}:
            status = "succeeded"
        elif status not in {"succeeded", "failed", "cancelled", "quarantined"}:
            # A durable OutputVersion should only be visible after the Run
            # completion transaction.  Unknown lifecycle values are retained
            # as a hidden quarantine rather than being coerced into a success
            # row that would violate the RetrievalCase SQL constraint.
            status = "quarantined"
        result: dict[str, Any] = {
            "output_version_id": version.id,
            "output_id": version.output_id,
            "asset_id": version.asset_id,
            "run_id": version.run_id,
            "manifest_id": version.manifest_id,
            "workspace_id": version.workspace_id,
            "project_id": version.project_id,
            "checksum": version.checksum,
            "decision": decision,
            "winner": bool(getattr(output, "winner", False)) if output is not None else False,
            "status": status,
            "created_at": version.created_at,
            "provenance_json": semantic,
        }
        expires_at = _as_datetime(getattr(version, "expires_at", None))
        deleted_at = _as_datetime(getattr(output, "deleted_at", None)) if output is not None else None
        if (expires_at is not None and expires_at <= datetime.now(timezone.utc)) or deleted_at is not None:
            result["deleted"] = True
        for key in allowed:
            if key in semantic:
                result[key] = semantic[key]
        return result

    async def load_retrieval_sources(
        self,
        scope: ScopeContext | Mapping[str, Any] | Any,
        *,
        limit: int = 100_000,
    ) -> dict[str, tuple[dict[str, Any], ...]]:
        """Load Core Evaluation/Output/Manifest rows for a scoped rebuild.

        The source snapshot is read from one SQL transaction and each table is
        paged by ``(created_at, id)`` keyset.  No process-local Core cache or
        project-wide query is consulted, so a fresh API worker can rebuild a
        projection after restart without manufacturing a synthetic case.
        """

        _, workspace_id, project_id = _retrieval_scope_values(scope)
        if limit < 1 or limit > 100_000:
            raise TransferPostgresError("retrieval source limit is outside the allowed range")
        conditions = {
            "workspace_id": lambda model: [model.workspace_id == workspace_id, model.project_id == project_id],
        }
        async with self._transaction() as session:
            evaluation_rows = await self._list_keyset_rows(
                session,
                EvaluationRecord,
                conditions["workspace_id"](EvaluationRecord),
                limit=limit,
            )
            version_rows = await self._list_keyset_rows(
                session,
                OutputVersionRecord,
                conditions["workspace_id"](OutputVersionRecord),
                limit=limit,
            )
            output_rows = await self._list_keyset_rows(
                session,
                OutputRecord,
                conditions["workspace_id"](OutputRecord),
                limit=limit,
            )
            run_rows = await self._list_keyset_rows(
                session,
                Run,
                conditions["workspace_id"](Run),
                limit=limit,
            )
            manifest_rows = await self._list_keyset_rows(
                session,
                ExecutionManifestRecord,
                conditions["workspace_id"](ExecutionManifestRecord),
                limit=limit,
            )
            workflow_rows = await self._list_keyset_rows(
                session,
                WorkflowVersion,
                conditions["workspace_id"](WorkflowVersion),
                limit=limit,
            )
            definition_rows = await self._list_keyset_rows(
                session,
                WorkflowDefinition,
                conditions["workspace_id"](WorkflowDefinition),
                limit=limit,
            )
            pattern_rows = await self._list_keyset_rows(
                session,
                PatternVersionRecord,
                conditions["workspace_id"](PatternVersionRecord),
                limit=limit,
            )
            identity_rows = await self._list_keyset_rows(
                session,
                CharacterIdentityVersionRecord,
                conditions["workspace_id"](CharacterIdentityVersionRecord),
                limit=limit,
            )
            gallery_rows = await self._list_keyset_rows(
                session,
                GalleryItemRecord,
                conditions["workspace_id"](GalleryItemRecord),
                limit=limit,
            )

        output_by_id = {row.id: row for row in output_rows}
        run_by_id = {row.id: row for row in run_rows}
        manifest_by_id = {row.id: row for row in manifest_rows}
        outputs: list[dict[str, Any]] = []
        seen_output_ids: set[str] = set()
        for version in version_rows:
            output = output_by_id.get(version.output_id)
            run = run_by_id.get(version.run_id)
            manifest = manifest_by_id.get(version.manifest_id)
            outputs.append(self._source_output(version, output, run, manifest))
            seen_output_ids.add(str(version.output_id))
        # Preserve discoverability for a legacy output row that predates its
        # immutable OutputVersion; it is still scoped and its status is read
        # from the durable Run, never guessed from process-local state.
        for output in output_rows:
            if str(output.id) in seen_output_ids:
                continue
            run = run_by_id.get(output.run_id)
            manifest = manifest_by_id.get(output.manifest_id)
            raw_status = getattr(run, "status", None) or "succeeded"
            status = str(getattr(raw_status, "value", raw_status)).casefold()
            if run is None or manifest is None:
                status = "quarantined"
            if status in {"completed", "success", "output_pending"}:
                status = "succeeded"
            elif status not in {"succeeded", "failed", "cancelled", "quarantined"}:
                status = "quarantined"
            outputs.append(
                {
                    "output_id": output.id,
                    "asset_id": output.asset_id,
                    "run_id": output.run_id,
                    "manifest_id": output.manifest_id,
                    "workspace_id": output.workspace_id,
                    "project_id": output.project_id,
                    "decision": getattr(output, "decision", None),
                    "winner": bool(getattr(output, "winner", False)),
                    "status": status,
                    "created_at": output.created_at,
                    "provenance_json": {},
                }
            )
        workflows_by_definition = {row.id: row for row in definition_rows}
        workflows: list[dict[str, Any]] = []
        for version in workflow_rows:
            definition = workflows_by_definition.get(version.definition_id)
            workflows.append(
                {
                    "workflow_version_id": version.id,
                    "workflow_definition_id": version.definition_id,
                    "workflow_version": str(version.version),
                    "workflow_key": getattr(definition, "name", None) or version.definition_id,
                    "workspace_id": version.workspace_id,
                    "project_id": version.project_id,
                    "status": "active" if getattr(definition, "active_version_id", None) == version.id else "verified",
                    "created_at": version.created_at,
                }
            )
        patterns = [
            {
                "pattern_version_id": row.id,
                "version_id": row.id,
                "pattern_id": row.pattern_id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "status": row.status,
                "created_at": row.created_at,
            }
            for row in pattern_rows
        ]
        identities = [
            {
                "identity_version_id": row.id,
                "version_id": row.id,
                # Retrieval's public identity filter is the parent Identity
                # Pack ID (idp_), while the immutable version ID remains a
                # separate join key.
                "identity_id": row.pack_id,
                "pack_id": row.pack_id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "status": row.status,
                "created_at": row.created_at,
            }
            for row in identity_rows
        ]
        # Gallery rows carry the canonical pattern/identity links when a
        # worker predates request/manifest provenance.  Merge those IDs into
        # the corresponding output mapping without exposing gallery payload.
        gallery_by_output = {
            row.output_version_id: row
            for row in gallery_rows
            if getattr(row, "output_version_id", None)
        }
        for output in outputs:
            gallery = gallery_by_output.get(output.get("output_version_id"))
            if gallery is not None:
                if getattr(gallery, "pattern_version_id", None):
                    output.setdefault("pattern_version_id", gallery.pattern_version_id)
                if getattr(gallery, "identity_version_id", None):
                    output.setdefault("identity_version_id", gallery.identity_version_id)
        return {
            "evaluations": tuple(self._source_evaluation(row) for row in evaluation_rows),
            "outputs": tuple(outputs),
            "manifests": tuple(self._source_manifest(row) for row in manifest_rows),
            "workflows": tuple(workflows),
            "patterns": tuple(patterns),
            "identities": tuple(identities),
        }

    async def list_analytics_rollups(self, scope: ScopeContext | Mapping[str, Any] | Any, *, query_digest: str | None = None) -> list[AnalyticsRollup]:
        return await self._list_analytics_rollups(scope, query_digest=query_digest)

    async def _list_analytics_rollups(
        self,
        scope: ScopeContext | Mapping[str, Any] | Any,
        *,
        query_digest: str | None = None,
        limit: int = 100_000,
    ) -> list[AnalyticsRollup]:
        _, workspace_id, project_id = _retrieval_scope_values(scope)
        if limit < 1 or limit > 100_000:
            raise TransferPostgresError("analytics rollup limit is outside the allowed range")
        async with self._transaction() as session:
            conditions = [AnalyticsRollup.workspace_id == workspace_id, AnalyticsRollup.project_id == project_id]
            if query_digest is not None:
                conditions.append(AnalyticsRollup.query_digest == query_digest)
            rows = list(
                (
                    await session.execute(
                        select(AnalyticsRollup)
                        .where(*conditions)
                        .order_by(AnalyticsRollup.group_by, AnalyticsRollup.key, AnalyticsRollup.id)
                        .limit(limit + 1)
                    )
                )
                .scalars()
                .all()
            )
            if len(rows) > limit:
                raise TransferPostgresError("analytics rollups exceed the bounded retrieval limit")
            return rows

    async def _list_scoped(
        self,
        model: type[T],
        scope: ScopeContext | Mapping[str, Any] | Any,
        *,
        limit: int = 10_000,
    ) -> list[T]:
        """Read all restart-relevant rows in one tenant/principal scope.

        These list methods intentionally keep the public repository seam
        explicit instead of exposing an unconstrained ``select`` callback.
        Fresh API workers use them to hydrate the framework-free domain
        service before a retry; every predicate is still tenant-bound and,
        where present, principal-bound.
        """

        if limit < 1 or limit > 100_000:
            raise TransferPostgresError("transfer list limit is outside the allowed range")
        principal_id, workspace_id, project_id = _scope_values(scope)
        id_column = next(
            (
                getattr(model, name, None)
                for name in ("id", "receipt_id", "import_id", "preview_id", "bundle_id", "case_id")
                if getattr(model, name, None) is not None
            ),
            None,
        )
        if id_column is None:
            raise TransferPostgresError(f"{model.__name__} cannot be deterministically listed")
        async with self._transaction() as session:
            conditions = [model.workspace_id == workspace_id, model.project_id == project_id]
            principal_column = getattr(model, "principal_id", None)
            if principal_column is None:
                principal_column = getattr(model, "target_principal_id", None)
            if principal_column is not None and not _scope_can_admin(scope):
                conditions.append(principal_column == principal_id)
            statement = select(model).where(*conditions).order_by(model.created_at.asc(), id_column.asc()).limit(limit + 1)
            result = await session.execute(statement)
            scalars = result.scalars()
            rows = list(scalars.all())
            if len(rows) > limit:
                raise TransferPostgresError(f"{model.__name__} exceeds the bounded transfer list limit")
            return rows

    async def list_handoffs(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[ExternalHandoff]:
        return await self._list_scoped(ExternalHandoff, scope, limit=limit)

    async def list_handoff_receipts(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[ExternalHandoffReceipt]:
        return await self._list_scoped(ExternalHandoffReceipt, scope, limit=limit)

    async def list_handoff_imports(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[ExternalHandoffImportRecord]:
        return await self._list_scoped(ExternalHandoffImportRecord, scope, limit=limit)

    async def list_case_bundles(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[CaseBundle]:
        return await self._list_scoped(CaseBundle, scope, limit=limit)

    async def list_case_previews(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[CaseImportPreview]:
        return await self._list_scoped(CaseImportPreview, scope, limit=limit)

    async def list_case_receipts(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[CaseReceipt]:
        return await self._list_scoped(CaseReceipt, scope, limit=limit)

    async def list_case_imports(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[CaseImportRecord]:
        return await self._list_scoped(CaseImportRecord, scope, limit=limit)

    async def list_rebuild_receipts(self, scope: ScopeContext | Mapping[str, Any] | Any, *, limit: int = 10_000) -> list[RetrievalRebuildReceipt]:
        return await self._list_scoped(RetrievalRebuildReceipt, scope, limit=limit)

    async def get_retrieval_projection_head(
        self,
        scope: RetrievalScope | ScopeContext | Mapping[str, Any] | Any,
    ) -> RetrievalProjectionHead | None:
        """Read the project-scoped active retrieval generation head."""

        _, workspace_id, project_id = _retrieval_scope_values(scope)
        async with self._transaction() as session:
            return _scalar_one_or_none(
                await session.execute(
                    select(RetrievalProjectionHead).where(
                        RetrievalProjectionHead.workspace_id == workspace_id,
                        RetrievalProjectionHead.project_id == project_id,
                    )
                )
            )

    async def get_retrieval_rebuild_receipt(
        self,
        scope: RetrievalScope | ScopeContext | Mapping[str, Any] | Any,
        receipt_id: str,
    ) -> RetrievalRebuildReceipt | None:
        """Read an exact project-scoped rebuild receipt for head hydration."""

        _, workspace_id, project_id = _retrieval_scope_values(scope)
        async with self._transaction() as session:
            return _scalar_one_or_none(
                await session.execute(
                    select(RetrievalRebuildReceipt).where(
                        RetrievalRebuildReceipt.workspace_id == workspace_id,
                        RetrievalRebuildReceipt.project_id == project_id,
                        RetrievalRebuildReceipt.receipt_id == receipt_id,
                    )
                )
            )


class TransferPostgresFacade:
    """Route/worker-facing composition over domain services and repository.

    The facade keeps HTTP and SQL concerns out of the domain implementations.
    Each operation first executes the typed service lifecycle, then persists
    the immutable projection through :class:`TransferPostgresRepository` in
    the same caller-owned transaction boundary.  ``row_factories`` are the
    integration seam for migrations whose JSON column names differ; defaults
    target the canonical ORM classes shipped by ``models.py``.
    """

    def __init__(
        self,
        repository: TransferPostgresRepository,
        *,
        handoff_service: Any | None = None,
        case_service: Any | None = None,
        source_resolver: DurableSourceResolver | None = None,
        cas_storage: Any | None = None,
        retrieval_projection: RetrievalProjection | None = None,
        row_factories: Mapping[str, Any] | None = None,
    ) -> None:
        self.repository = repository
        self.handoff_service = handoff_service
        self.case_service = case_service
        # One resolver is shared by the Handoff and Case facades in production
        # but each service owns its own domain projection.  ``bind`` stores
        # immutable snapshots in a ContextVar, so concurrent requests never
        # mutate a process-global service callback.
        self.source_resolver = source_resolver
        self.cas_storage = cas_storage
        self.retrieval_projection = retrieval_projection
        self.row_factories = dict(row_factories or {})
        self._persisted_rollups: tuple[Any, ...] = ()
        callbacks = getattr(case_service, "callbacks", None)
        attach_repository = getattr(callbacks, "attach_repository", None)
        if callable(attach_repository):
            # Only the real TransferPostgresRepository exposes
            # ``_save_in_session``; fake repositories remain on the ordinary
            # callback commit path for compatibility.
            attach_repository(repository)

    @staticmethod
    def _scope_parts(scope: ScopeContext | Mapping[str, Any] | Any) -> tuple[str, str, str]:
        """Read principal/workspace/project from a context or mapping."""

        if isinstance(scope, Mapping):
            principal = scope.get("principal_id")
            workspace = scope.get("workspace_id")
            project = scope.get("project_id")
        else:
            principal = getattr(scope, "principal_id", None)
            workspace = getattr(scope, "workspace_id", None)
            project = getattr(scope, "project_id", None)
        if not all(isinstance(value, str) and value for value in (principal, workspace, project)):
            raise TransferPostgresError("complete principal/workspace/project scope is required")
        return principal, workspace, project

    def _factory(self, name: str, domain: Any, scope: Any) -> Any:
        callback = self.row_factories.get(name)
        if callable(callback):
            return callback(domain, scope)
        internal_idempotency_key = getattr(domain, "idempotency_key", None)
        if hasattr(domain, "model_dump"):
            try:
                data = domain.model_dump(mode="json")
            except (TypeError, UnicodeDecodeError, ValueError):
                # Arbitrary CAS bytes cannot always be decoded by Pydantic's
                # JSON serializer.  Keep the Python projection and normalize
                # binary leaves explicitly below.
                data = domain.model_dump()
        else:
            data = dict(domain)
        principal_id, workspace_id, project_id = self._scope_parts(scope)
        if name == "handoff_preview":
            command = data["command"]
            # Keep the immutable command projection beside the redacted
            # preview bundle.  HandoffService needs the exact source refs and
            # constraints after a worker restart; storing only ``bundle``
            # would make a persisted preview impossible to confirm safely.
            durable_bundle = {
                "bundle": data["bundle"],
                "command": command,
            }
            return ExternalHandoff(
                # The durable row is keyed by the structured command because
                # the migration's composite FK anchors receipts/imports to
                # that immutable command row.  ``external_session_id`` keeps
                # the public preview ID without widening the DB identity.
                id=command["command_id"], preview_id=data["preview_id"], command_id=command["command_id"], workspace_id=workspace_id,
                project_id=project_id, principal_id=command["principal_id"], provider_kind="external",
                external_session_id=data["preview_id"], action="preview", status="previewed",
                command_digest=data["command_digest"], request_digest=data["command_digest"],
                idempotency_key=command["idempotency_key"], source_checksums_json=data["source_checksums"],
                bundle_json=durable_bundle, expires_at=_as_datetime(data.get("expires_at")),
            )
        if name == "handoff_receipt":
            return ExternalHandoffReceipt(
                receipt_id=data["receipt_id"], handoff_id=data["command_id"], command_id=data["command_id"],
                workspace_id=data["workspace_id"], project_id=data["project_id"], principal_id=data["principal_id"],
                action=data["action"], status=data["status"], command_digest=data["command_digest"],
                # ``receipt_id`` is server-generated; excluding it keeps
                # response-loss retries and concurrent same-key confirms on
                # one immutable request digest.
                request_digest=_handoff_receipt_request_digest(data), idempotency_key=data["idempotency_key"],
                source_checksums_json=data.get("source_checksums", []), reason=data.get("reason"),
                imported_asset_id=data.get("imported_asset_id"), parent_receipt_id=data.get("parent_receipt_id"),
            )
        if name == "handoff_import":
            return ExternalHandoffImportRecord(
                import_id=data["import_id"], receipt_id=data["receipt_id"], command_id=data["command_id"],
                workspace_id=data["workspace_id"], project_id=data["project_id"], principal_id=principal_id,
                asset_id=data["asset_id"], checksum=data["checksum"], mime_type=data["mime_type"],
                byte_size=data["byte_size"], status=data.get("status", "imported"),
                idempotency_key=internal_idempotency_key or data.get("idempotency_key") or data["receipt_id"],
                # ``import_id`` is generated by the CAS/service process and
                # must not make a response-loss retry conflict.  The durable
                # return key + receipt/asset lineage are the request identity.
                request_digest=_digest_projection({**data, "idempotency_key": internal_idempotency_key or data.get("idempotency_key") or data["receipt_id"]}, "receipt_id", "command_id", "asset_id", "checksum", "mime_type", "byte_size", "status", "idempotency_key", "rolled_back_at"), rolled_back_at=_as_datetime(data.get("rolled_back_at")),
            )
        if name == "case_bundle":
            return CaseBundle(
                bundle_id=data["bundle_id"], workspace_id=data["workspace_id"], project_id=data["project_id"],
                principal_id=data["principal_id"], schema_version=data["schema_version"], compatibility=data["compatibility"],
                policy=data["policy"], idempotency_key=data["idempotency_key"], canonical_digest=data["canonical_digest"],
                request_digest=_case_bundle_request_digest(data),
                entries_json=list(data["entries"]),
                created_at=_as_datetime(data.get("created_at")),
                expires_at=_as_datetime(data.get("expires_at")),
            )
        if name == "case_preview":
            # Keep embedded CAS bytes restart-safe and secret/path scanners
            # deterministic by persisting only canonical base64 leaves.
            data["entries"] = _persist_case_entries(data["entries"])
            return CaseImportPreview(
                preview_id=data["preview_id"], workspace_id=workspace_id, project_id=project_id,
                target_principal_id=data["target_principal_id"], bundle_id=data["bundle_id"],
                source_workspace_id=data["remap"]["source_workspace_id"], source_project_id=data["remap"]["source_project_id"],
                bundle_digest=data["bundle_digest"], operation_digest=data["operation_digest"], remap_json=data["remap"],
                entries_json=list(data["entries"]), idempotency_key=f"{data['bundle_id']}:{data['operation_digest'][:16]}",
                # ``preview_id`` is a response identifier and is intentionally
                # excluded from the idempotency digest.  The durable key is
                # bundle + operation; retries after response loss must replay
                # the same immutable preview rather than conflict on a newly
                # generated preview ID.
                request_digest=_digest_projection(data, "bundle_id", "bundle_digest", "operation_digest", "target_principal_id", "remap", "entries"), expires_at=_as_datetime(data.get("expires_at")),
            )
        if name == "case_receipt":
            return CaseReceipt(
                receipt_id=data["receipt_id"], workspace_id=data["workspace_id"], project_id=data["project_id"],
                principal_id=data["principal_id"], action=data["action"], status=data["status"], bundle_id=data["bundle_id"],
                bundle_digest=data["bundle_digest"], operation_digest=data["operation_digest"], idempotency_key=data["idempotency_key"],
                imported_record_ids_json=list(data.get("imported_record_ids", [])), parent_receipt_id=data.get("parent_receipt_id"),
                # ``receipt_id`` is a server-generated response identifier;
                # it must not make two same-key confirmations look like
                # different durable requests across API processes.
                request_digest=_digest_projection(data, "action", "status", "bundle_id", "bundle_digest", "operation_digest", "idempotency_key", "imported_record_ids", "parent_receipt_id"),
            )
        if name == "case_import":
            return CaseImportRecord(
                import_id=data["import_id"], receipt_id=data["receipt_id"], bundle_id=data["bundle_id"],
                source_entry_id=data["source_entry_id"], asset_id=data["asset_id"], checksum=data["checksum"],
                workspace_id=data["workspace_id"], project_id=data["project_id"], principal_id=data["principal_id"],
                byte_size=data.get("byte_size"), status=data.get("status", "imported"), rolled_back_at=_as_datetime(data.get("rolled_back_at")),
                request_digest=_digest_projection(data, "import_id", "receipt_id", "bundle_id", "source_entry_id", "asset_id", "checksum", "byte_size", "status", "rolled_back_at"),
            )
        if name == "retrieval_case":
            return RetrievalCase(
                case_id=data["case_id"], workspace_id=data["workspace_id"], project_id=data["project_id"],
                evaluation_id=data.get("evaluation_id"), output_version_id=data.get("output_version_id"), output_id=data.get("output_id"),
                asset_id=data.get("asset_id"), run_id=data.get("run_id"), manifest_id=data.get("manifest_id"),
                decision=data.get("decision"), score=data.get("score"), reason=data.get("reason"),
                dimensions_json=data.get("dimensions", {}), tags_json=data.get("tags", []),
                workflow_key=data.get("workflow_key"), workflow_version=data.get("workflow_version"),
                model_checksums_json=data.get("model_checksums", []), seed=data.get("seed"), stage=data.get("stage"),
                pattern_id=data.get("pattern_id"), identity_id=data.get("identity_id"), parameters_json=data.get("parameters", {}),
                status=("succeeded" if data.get("status") in {"completed", "success", "output_pending"} else data.get("status", "succeeded")),
                stale=bool(data.get("stale", False)),
                deleted=bool(data.get("deleted", False)),
                projection_version="retrieval-projection.v1", projection_hash=getattr(self.retrieval_projection, "projection_hash", data.get("projection_hash")),
                created_at=_as_datetime(data.get("created_at")),
            )
        if name == "rebuild_receipt":
            return RetrievalRebuildReceipt(
                receipt_id=data.get("receipt_id") or opaque_id("rbr"), workspace_id=workspace_id, project_id=project_id,
                principal_id=principal_id, projection_version=data["projection_version"], projection_hash=data["projection_hash"],
                materialization_digest=data.get("materialization_digest"),
                record_count=data["record_count"], ignored_stale_or_deleted=data.get("ignored_stale_or_deleted", 0),
                as_of=data.get("as_of") or datetime.now(timezone.utc),
                idempotency_key=data.get("idempotency_key") or f"retrieval-rebuild-{data['projection_hash'][:16]}",
                request_digest=data["projection_hash"],
            )
        if name == "analytics_rollup":
            return AnalyticsRollup(
                id=data.get("id") or opaque_id("arl"), workspace_id=workspace_id, project_id=project_id, principal_id=principal_id,
                definition_version=data["definition_version"], accepted_denominator_definition=data["accepted_denominator_definition"],
                query_digest=data["query_digest"], as_of=data["as_of"], group_by=data["group_by"], key=data["key"],
                case_count=data["case_count"], success_count=data["success_count"], failure_count=data["failure_count"],
                cancelled_count=data["cancelled_count"], quarantined_count=data["quarantined_count"], accepted_count=data["accepted_count"],
                accepted_denominator=data["accepted_denominator"], acceptance_rate=data.get("acceptance_rate"), average_score=data.get("average_score"),
                decision_counts_json=data.get("decision_counts", {}),
            )
        raise TransferPostgresError(f"no default row factory for {name}")

    @staticmethod
    def _drop_none(value: Mapping[str, Any]) -> dict[str, Any]:
        return {key: item for key, item in value.items() if item is not None}

    @staticmethod
    def _handoff_preview_from_row(row: Any) -> DomainHandoffPreview:
        if isinstance(row, DomainHandoffPreview):
            return row.model_copy(deep=True)
        raw_bundle = getattr(row, "bundle_json", None)
        if not isinstance(raw_bundle, Mapping):
            raise TransferPostgresError("persisted handoff preview bundle is malformed")
        command_data = raw_bundle.get("command")
        if not isinstance(command_data, Mapping):
            raise TransferPostgresError("persisted handoff preview has no command projection")
        command = StructuredCommand.model_validate(command_data)
        bundle = raw_bundle.get("bundle", raw_bundle)
        if not isinstance(bundle, Mapping):
            raise TransferPostgresError("persisted handoff preview bundle is malformed")
        preview_id = getattr(row, "preview_id", None) or getattr(row, "external_session_id", None) or getattr(row, "id", None)
        return DomainHandoffPreview(
            preview_id=preview_id,
            command=command,
            command_digest=row.command_digest,
            source_checksums=tuple(getattr(row, "source_checksums_json", ()) or ()),
            bundle=dict(bundle),
            expires_at=_as_datetime(getattr(row, "expires_at", None)),
        )

    @staticmethod
    def _handoff_receipt_from_row(row: Any) -> DomainHandoffReceipt:
        if isinstance(row, DomainHandoffReceipt):
            return row.model_copy(deep=True)
        return DomainHandoffReceipt(
            receipt_id=row.receipt_id,
            command_id=row.command_id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            principal_id=row.principal_id,
            action=row.action,
            status=row.status,
            command_digest=row.command_digest,
            idempotency_key=row.idempotency_key,
            source_checksums=tuple(getattr(row, "source_checksums_json", ()) or ()),
            reason=getattr(row, "reason", None),
            imported_asset_id=getattr(row, "imported_asset_id", None),
            parent_receipt_id=getattr(row, "parent_receipt_id", None),
            created_at=_as_datetime(getattr(row, "created_at", None)) or datetime.now(timezone.utc),
        )

    @staticmethod
    def _handoff_import_from_row(row: Any) -> DomainHandoffImportRecord:
        if isinstance(row, DomainHandoffImportRecord):
            return row.model_copy(deep=True)
        return DomainHandoffImportRecord(
            import_id=row.import_id,
            receipt_id=row.receipt_id,
            command_id=row.command_id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            asset_id=row.asset_id,
            checksum=row.checksum,
            mime_type=row.mime_type,
            byte_size=row.byte_size,
            idempotency_key=getattr(row, "idempotency_key", "") or "",
            status=row.status,
            created_at=_as_datetime(getattr(row, "created_at", None)) or datetime.now(timezone.utc),
            rolled_back_at=_as_datetime(getattr(row, "rolled_back_at", None)),
        )

    @staticmethod
    def _case_bundle_from_row(row: Any) -> DomainCaseBundle:
        if isinstance(row, DomainCaseBundle):
            return row.model_copy(deep=True)
        payload = {
            "schema_version": row.schema_version,
            "compatibility": row.compatibility,
            "bundle_id": row.bundle_id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "principal_id": row.principal_id,
            "policy": row.policy,
            "idempotency_key": row.idempotency_key,
            "entries": list(row.entries_json or ()),
            "created_at": _as_datetime(getattr(row, "created_at", None)) or datetime.now(timezone.utc),
            "expires_at": _as_datetime(getattr(row, "expires_at", None)),
            "canonical_digest": row.canonical_digest,
        }
        return DomainCaseBundle.model_validate(payload)

    @staticmethod
    def _case_preview_from_row(row: Any) -> DomainCaseImportPreview:
        if isinstance(row, DomainCaseImportPreview):
            return row.model_copy(deep=True)
        entries: list[dict[str, Any]] = []
        for raw in list(getattr(row, "entries_json", ()) or ()):
            if not isinstance(raw, Mapping):
                raise TransferPostgresError("persisted Case Bundle preview entry is malformed")
            item = dict(raw)
            encoded = item.pop("content_base64", None)
            content = item.get("content")
            if isinstance(content, str):
                encoded = content
                content = None
            if encoded is not None:
                if not isinstance(encoded, str):
                    raise TransferPostgresError("persisted Case Bundle preview bytes are malformed")
                try:
                    content = base64.b64decode(encoded.encode("ascii"), validate=True)
                except (ValueError, UnicodeError) as exc:
                    raise TransferPostgresError("persisted Case Bundle preview bytes are malformed") from exc
            item["content"] = content
            entries.append(item)
        payload = {
            "preview_id": row.preview_id,
            "bundle_id": row.bundle_id,
            "bundle_digest": row.bundle_digest,
            "operation_digest": row.operation_digest,
            "target_workspace_id": row.workspace_id,
            "target_project_id": row.project_id,
            "target_principal_id": row.target_principal_id,
            "remap": row.remap_json,
            "entries": entries,
            "created_at": _as_datetime(getattr(row, "created_at", None)) or datetime.now(timezone.utc),
            "expires_at": _as_datetime(getattr(row, "expires_at", None)),
        }
        return DomainCaseImportPreview.model_validate(payload)

    @staticmethod
    def _case_receipt_from_row(row: Any) -> DomainCaseReceipt:
        if isinstance(row, DomainCaseReceipt):
            return row.model_copy(deep=True)
        return DomainCaseReceipt(
            receipt_id=row.receipt_id,
            action=row.action,
            status=row.status,
            bundle_id=row.bundle_id,
            bundle_digest=row.bundle_digest,
            operation_digest=row.operation_digest,
            idempotency_key=row.idempotency_key,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            principal_id=row.principal_id,
            imported_record_ids=tuple(getattr(row, "imported_record_ids_json", ()) or ()),
            parent_receipt_id=getattr(row, "parent_receipt_id", None),
            created_at=_as_datetime(getattr(row, "created_at", None)) or datetime.now(timezone.utc),
        )

    @staticmethod
    def _case_import_from_row(row: Any) -> DomainCaseImportRecord:
        if isinstance(row, DomainCaseImportRecord):
            return row.model_copy(deep=True)
        return DomainCaseImportRecord(
            import_id=row.import_id,
            receipt_id=row.receipt_id,
            bundle_id=row.bundle_id,
            source_entry_id=row.source_entry_id,
            asset_id=row.asset_id,
            checksum=row.checksum,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            principal_id=row.principal_id,
            byte_size=getattr(row, "byte_size", None),
            status=row.status,
            created_at=_as_datetime(getattr(row, "created_at", None)) or datetime.now(timezone.utc),
            rolled_back_at=_as_datetime(getattr(row, "rolled_back_at", None)),
        )

    async def _repo_rows(self, method_name: str, scope: ScopeContext, *args: Any, **kwargs: Any) -> tuple[bool, list[Any]]:
        method = getattr(self.repository, method_name, None)
        if not callable(method):
            return False, []
        result = await _maybe_await(method(scope, *args, **kwargs))
        return True, list(result or ())

    @asynccontextmanager
    async def _bind_sources(self, scope: ScopeContext, refs: Sequence[SourceRef], service: Any) -> AsyncIterator[None]:
        """Resolve source refs through durable Core/Run rows before a sync service call."""

        resolver = self.source_resolver
        if resolver is None:
            resolver = getattr(service, "source_resolver", None)
        bind = getattr(resolver, "bind", None)
        if callable(bind):
            async with bind(scope, tuple(refs)):
                yield
            return
        yield

    async def _hydrate_handoff(self, scope: ScopeContext) -> bool:
        restore = getattr(self.handoff_service, "restore_state", None)
        if not callable(restore):
            return False
        receipts_available, receipt_rows = await self._repo_rows("list_handoff_receipts", scope)
        imports_available, import_rows = await self._repo_rows("list_handoff_imports", scope)
        if not receipts_available and not imports_available:
            return False
        receipts = [self._handoff_receipt_from_row(row).model_dump(mode="json") for row in receipt_rows]
        imports = []
        for row in import_rows:
            imported = self._handoff_import_from_row(row)
            item = imported.model_dump(mode="json")
            internal_key = getattr(imported, "idempotency_key", "")
            if internal_key:
                # Keep the return key in the private domain restart snapshot;
                # HandoffImportWire still excludes this internal guard.
                item["idempotency_key"] = internal_key
            imports.append(item)
        idempotency = [
            [
                "|".join((item["principal_id"], item["workspace_id"], item["project_id"], item["idempotency_key"])),
                item["command_digest"],
                item["receipt_id"],
            ]
            for item in receipts
        ]
        restore({"schema_version": "1.0", "receipts": receipts, "imports": imports, "idempotency": idempotency})
        return True

    async def _hydrate_case(self, scope: ScopeContext) -> bool:
        restore = getattr(self.case_service, "restore_state", None)
        if not callable(restore):
            return False
        previews_available, preview_rows = await self._repo_rows("list_case_previews", scope)
        receipts_available, receipt_rows = await self._repo_rows("list_case_receipts", scope)
        imports_available, import_rows = await self._repo_rows("list_case_imports", scope)
        if not previews_available and not receipts_available and not imports_available:
            return False
        receipts = [self._case_receipt_from_row(row).model_dump(mode="json") for row in receipt_rows]
        imports = [self._case_import_from_row(row).model_dump(mode="json") for row in import_rows]
        idempotency = [
            [
                "|".join((item["principal_id"], item["workspace_id"], item["project_id"], item["idempotency_key"])),
                item["operation_digest"],
                item["receipt_id"],
            ]
            for item in receipts
            if item["action"] == "confirm"
        ]
        restore({"schema_version": "1.0", "receipts": receipts, "imports": imports, "idempotency": idempotency})
        previews = {item.preview_id: item for item in (self._case_preview_from_row(row) for row in preview_rows)}
        # CaseBundleService intentionally excludes read-only previews from its
        # restart snapshot; they are persisted separately by the adapter and
        # reattached before a confirm request reaches the domain validator.
        private_previews = getattr(self.case_service, "_previews", None)
        if isinstance(private_previews, dict):
            private_previews.update(previews)
        return True

    async def _find_handoff_preview(self, scope: ScopeContext, preview: Any) -> Any:
        available, rows = await self._repo_rows("list_handoffs", scope)
        if not available:
            return preview
        preview_id = getattr(preview, "preview_id", preview if isinstance(preview, str) else None)
        command_id = getattr(getattr(preview, "command", None), "command_id", None)
        for row in rows:
            row_preview_id = getattr(row, "preview_id", None) or getattr(row, "external_session_id", None) or getattr(row, "id", None)
            if row_preview_id == preview_id or getattr(row, "command_id", None) == command_id:
                return self._handoff_preview_from_row(row)
        # Once the production adapter exposes the durable handoff table, a
        # caller-supplied preview is not an authority.  Compatibility doubles
        # may still expose list methods without durable preview persistence.
        if callable(getattr(self.repository, "_save_in_session", None)):
            raise TransferNotFound("handoff preview is not available in the current scope")
        return preview

    async def _find_case_preview(self, scope: ScopeContext, preview: Any) -> Any:
        available, rows = await self._repo_rows("list_case_previews", scope)
        if not available:
            return preview
        preview_id = getattr(preview, "preview_id", preview if isinstance(preview, str) else None)
        for row in rows:
            if getattr(row, "preview_id", None) == preview_id:
                return self._case_preview_from_row(row)
        # Persisted Case previews are the durable import authority in the
        # production adapter.  Older compatibility doubles may expose list
        # methods without storing previews and retain their historical path.
        if callable(getattr(self.repository, "_save_in_session", None)):
            raise TransferNotFound("Case import preview is not available in the current scope")
        return preview

    async def _persist_handoff_rollback(self, scope: ScopeContext, rollback: Any) -> Any:
        """Persist a Handoff rollback and its imported Asset tombstone.

        ``TransferPostgresRepository`` exposes the atomic path.  The fallback
        keeps older/fake repository doubles compatible while still using their
        scoped transition hook when available.
        """

        row = self._factory("handoff_receipt", rollback, scope)
        atomic = getattr(self.repository, "atomic_handoff_rollback", None)
        if callable(atomic):
            return await _maybe_await(atomic(row, scope))
        persisted = await self.repository.save_handoff_receipt(row, scope)
        transition = getattr(self.repository, "transition_handoff_import", None)
        list_imports = getattr(self.repository, "list_handoff_imports", None)
        if callable(transition) and callable(list_imports):
            rows = list(await _maybe_await(list_imports(scope)) or ())
            parent_id = getattr(rollback, "parent_receipt_id", None)
            asset_id = getattr(rollback, "imported_asset_id", None)
            for imported in rows:
                if (
                    getattr(imported, "receipt_id", None) != parent_id
                    or (asset_id is not None and getattr(imported, "asset_id", None) != asset_id)
                ):
                    continue
                await _maybe_await(
                    transition(
                        getattr(imported, "import_id"),
                        scope,
                        status="rolled_back",
                        expected_status="imported",
                    )
                )
        return persisted

    async def _persist_case_rollback(self, scope: ScopeContext, rollback: Any) -> Any:
        """Persist a Case rollback and all imported-record tombstones."""

        row = self._factory("case_receipt", rollback, scope)
        atomic = getattr(self.repository, "atomic_case_rollback", None)
        if callable(atomic):
            return await _maybe_await(atomic(row, scope))
        persisted = await self.repository.save_case_receipt(row, scope)
        transition = getattr(self.repository, "transition_case_import", None)
        if callable(transition):
            for import_id in tuple(getattr(rollback, "imported_record_ids", ()) or ()):
                await _maybe_await(
                    transition(
                        import_id,
                        scope,
                        status="rolled_back",
                        expected_status="imported",
                    )
                )
        return persisted

    @staticmethod
    def _retrieval_case_row(row: Any) -> dict[str, Any]:
        """Map one ORM projection row to RetrievalProjection's canonical row."""

        created_at = _as_datetime(getattr(row, "created_at", None)) or datetime.now(timezone.utc)
        return {
            "case_id": row.case_id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "evaluation_id": getattr(row, "evaluation_id", None),
            "output_version_id": getattr(row, "output_version_id", None),
            "output_id": getattr(row, "output_id", None),
            "asset_id": getattr(row, "asset_id", None),
            "run_id": getattr(row, "run_id", None),
            "manifest_id": getattr(row, "manifest_id", None),
            "decision": getattr(row, "decision", None),
            "score": getattr(row, "score", None),
            "reason": getattr(row, "reason", None),
            "dimensions": dict(getattr(row, "dimensions_json", {}) or {}),
            "tags": list(getattr(row, "tags_json", ()) or ()),
            "workflow_key": getattr(row, "workflow_key", None),
            "workflow_version": getattr(row, "workflow_version", None),
            "model_checksums": list(getattr(row, "model_checksums_json", ()) or ()),
            "seed": getattr(row, "seed", None),
            "stage": getattr(row, "stage", None),
            "pattern_id": getattr(row, "pattern_id", None),
            "identity_id": getattr(row, "identity_id", None),
            "parameters": dict(getattr(row, "parameters_json", {}) or {}),
            "status": getattr(row, "status", "succeeded"),
            "created_at": created_at.isoformat(),
        }

    @staticmethod
    def _rebuild_receipt_from_row(row: Any, fallback: DomainRebuildReceipt) -> DomainRebuildReceipt:
        if isinstance(row, DomainRebuildReceipt):
            return row
        return DomainRebuildReceipt(
            schema_version="1.0",
            projection_version=row.projection_version,
            projection_hash=row.projection_hash,
            record_count=row.record_count,
            ignored_stale_or_deleted=row.ignored_stale_or_deleted,
            rebuilt=fallback.rebuilt,
        )

    async def _load_retrieval_cases(self, scope: RetrievalScope) -> tuple[bool, list[Any]]:
        method = getattr(self.repository, "list_retrieval_cases", None)
        if not callable(method):
            return False, []
        max_rows = 100_000
        rows: list[Any] = []
        after: tuple[datetime, str] | None = None
        seen_markers: set[tuple[datetime, str]] = set()
        seen_case_ids: set[str] = set()
        while True:
            if len(rows) > max_rows:
                raise TransferPostgresError("retrieval cases exceed the bounded hydration limit")
            page = await _maybe_await(method(scope, limit=200, after=after))
            batch = list(page or ())
            if len(batch) > 200:
                raise TransferPostgresError("retrieval case page exceeds its bounded limit")
            for item in batch:
                case_id = getattr(item, "case_id", None)
                if isinstance(case_id, str):
                    if case_id in seen_case_ids:
                        raise TransferPostgresError("retrieval case pagination repeated a row")
                    seen_case_ids.add(case_id)
            rows.extend(batch)
            if len(rows) > max_rows:
                raise TransferPostgresError("retrieval cases exceed the bounded hydration limit")
            if len(batch) < 200:
                break
            tail = batch[-1]
            created_at = _as_datetime(getattr(tail, "created_at", None))
            case_id = getattr(tail, "case_id", None)
            if created_at is None or not isinstance(case_id, str) or not case_id:
                raise TransferPostgresError("retrieval case page cursor is malformed")
            marker = (created_at, case_id)
            if marker in seen_markers:
                raise TransferPostgresError("retrieval case pagination cursor repeated")
            seen_markers.add(marker)
            after = marker
        return True, rows

    async def _hydrate_retrieval(self, scope: RetrievalScope | Mapping[str, Any]) -> bool:
        resolved = RetrievalScope.from_value(scope)
        available, rows = await self._load_retrieval_cases(resolved)
        head_loader = getattr(self.repository, "get_retrieval_projection_head", None)
        # A restarted production worker may have durable Core outputs before
        # the retrieval projection was explicitly rebuilt (for example after
        # a deployment interrupted between the two commits).  Read the Core
        # source tables directly in that case so search/analytics do not
        # silently report a process-local empty projection.  The source loader
        # is optional on test doubles; absence keeps their historical fake
        # behaviour unchanged.
        # The source fallback is compatibility-only.  Production repositories
        # expose a project-scoped head, and an empty Case table is a valid
        # materialized generation (with rollups) whose head/digest must be
        # verified below.  Falling back to Core source rows before that check
        # would let a fresh facade bypass an invalidated or missing head.
        if available and not rows and not callable(head_loader):
            loader = getattr(self.repository, "load_retrieval_sources", None)
            if callable(loader):
                loaded = await _maybe_await(loader(resolved))
                if not isinstance(loaded, Mapping):
                    raise TransferPostgresError("retrieval source loader returned an invalid projection")
                if any(value is not None and not isinstance(value, (list, tuple)) for value in loaded.values()):
                    raise TransferPostgresError("retrieval source loader returned invalid source rows")
                if any(bool(value) for value in loaded.values()):
                    self.retrieval_projection.rebuild(scope=resolved, **{str(key): value for key, value in loaded.items()})
                    self._persisted_rollups = ()
                    return True
        rollup_available, rollup_rows = await self._repo_rows("list_analytics_rollups", resolved)
        if not available and not rollup_available:
            return False
        # Keep rollups on the facade as a read-through cache.  The projection
        # still computes filters from canonical case rows, while persisted
        # rollups remain available to a fresh facade for pinned reports.
        self._persisted_rollups = tuple(rollup_rows)
        if not available:
            return bool(rollup_available)
        canonical_rows = sorted((self._retrieval_case_row(row) for row in rows), key=lambda value: value["case_id"])
        projection_hash = _retrieval_digest(canonical_rows)
        as_of = max(
            (_as_datetime(getattr(row, "created_at", None)) for row in rows if getattr(row, "created_at", None) is not None),
            default=datetime.now(timezone.utc),
        )
        ignored = 0
        if callable(head_loader):
            # Production repositories expose a project-scoped active head.
            # Never substitute receipt ordering or a principal-local latest
            # row when the head is missing/invalidated; a rebuild is required
            # to establish a complete generation again.
            head = await _maybe_await(head_loader(resolved))
            if head is None or not getattr(head, "active_receipt_id", None):
                raise TransferPostgresError("retrieval projection head is unavailable; rebuild is required")
            receipt_loader = getattr(self.repository, "get_retrieval_rebuild_receipt", None)
            if not callable(receipt_loader):
                raise TransferPostgresError("retrieval projection receipt loader is unavailable")
            active_receipt = await _maybe_await(
                receipt_loader(resolved, str(head.active_receipt_id))
            )
            if active_receipt is None:
                raise TransferPostgresError("retrieval projection head receipt is unavailable")
            persisted_hash = getattr(active_receipt, "projection_hash", None)
            persisted_materialization = getattr(active_receipt, "materialization_digest", None)
            current_materialization = _retrieval_materialization_digest(rows, rollup_rows)
            if (
                persisted_hash != projection_hash
                or getattr(head, "projection_hash", None) != projection_hash
                or not isinstance(persisted_materialization, str)
                or persisted_materialization != current_materialization
            ):
                raise TransferPostgresError("retrieval projection head failed materialization integrity")
            ignored = int(getattr(active_receipt, "ignored_stale_or_deleted", 0) or 0)
            as_of = max(as_of, _as_datetime(getattr(active_receipt, "as_of", None)) or as_of)
        else:
            # Compatibility doubles from before the durable head migration
            # retain their historical receipt fallback; production adapters
            # always take the strict project-head branch above.
            rebuild_available, rebuild_rows = await self._repo_rows("list_rebuild_receipts", ScopeContext(
                principal_id=opaque_id("prn"),
                session_id=opaque_id("ses"),
                workspace_id=resolved.workspace_id,
                project_id=resolved.project_id,
                role=MembershipRole.OWNER,
            ))
            if rebuild_available and rebuild_rows:
                latest = max(rebuild_rows, key=lambda row: _as_datetime(getattr(row, "as_of", None)) or datetime.min.replace(tzinfo=timezone.utc))
                persisted_hash = getattr(latest, "projection_hash", None)
                # Trust the canonical row digest over a stale/malformed receipt;
                # restore_state performs its own exact checksum validation.
                if persisted_hash == projection_hash:
                    ignored = int(getattr(latest, "ignored_stale_or_deleted", 0) or 0)
                as_of = max(as_of, _as_datetime(getattr(latest, "as_of", None)) or as_of)
        try:
            self.retrieval_projection.restore_state({
                "schema_version": "1.0",
                "projection_version": "retrieval-projection.v1",
                "projection_hash": projection_hash,
                "ignored_stale_or_deleted": ignored,
                "as_of": as_of.isoformat(),
                "cases": canonical_rows,
            })
        except Exception as exc:
            raise TransferPostgresError("persisted retrieval projection failed integrity validation") from exc
        return True

    async def handoff_preview(self, scope: ScopeContext, command: Any) -> Any:
        if self.handoff_service is None:
            raise TransferPostgresError("handoff service is not configured")
        refs = tuple(getattr(command, "source_refs", ()) or ())
        async with self._bind_sources(scope, refs, self.handoff_service):
            preview = await _maybe_await(self.handoff_service.preview(scope, command))
        persisted = await self.repository.save_handoff(self._factory("handoff_preview", preview, scope), scope)
        # A retry after restart may resolve to an existing immutable row with
        # a different generated preview ID.  Return that persisted winner,
        # never the transient service projection.
        return self._handoff_preview_from_row(persisted)

    preview_handoff = handoff_preview

    async def handoff_confirm(self, scope: ScopeContext, preview: Any, *, confirmed: bool = True) -> Any:
        _require_write(scope)
        await self._hydrate_handoff(scope)
        preview = await self._find_handoff_preview(scope, preview)
        refs = tuple(getattr(getattr(preview, "command", None), "source_refs", ()) or ())
        async with self._bind_sources(scope, refs, self.handoff_service):
            receipt = await _maybe_await(self.handoff_service.confirm(scope, preview, confirmed=confirmed))
        persisted = await self.repository.save_handoff_receipt(self._factory("handoff_receipt", receipt, scope), scope)
        hydrated = await self._hydrate_handoff(scope)
        if hydrated and callable(getattr(self.handoff_service, "get_receipt", None)):
            return self.handoff_service.get_receipt(scope, getattr(persisted, "receipt_id", receipt.receipt_id))
        return self._handoff_receipt_from_row(persisted)

    confirm_handoff = handoff_confirm

    async def handoff_reject(self, scope: ScopeContext, preview: Any, *, reason: str = "rejected") -> Any:
        _require_write(scope)
        await self._hydrate_handoff(scope)
        preview = await self._find_handoff_preview(scope, preview)
        receipt = await _maybe_await(self.handoff_service.reject(scope, preview, reason=reason))
        persisted = await self.repository.save_handoff_receipt(self._factory("handoff_receipt", receipt, scope), scope)
        hydrated = await self._hydrate_handoff(scope)
        if hydrated and callable(getattr(self.handoff_service, "get_receipt", None)):
            return self.handoff_service.get_receipt(scope, getattr(persisted, "receipt_id", receipt.receipt_id))
        return self._handoff_receipt_from_row(persisted)

    reject_handoff = handoff_reject

    async def handoff_import_return(self, scope: ScopeContext, receipt: Any, content: bytes, *, mime_type: str, metadata: Mapping[str, Any] | None = None, idempotency_key: str | None = None) -> Any:
        _require_write(scope)
        await self._hydrate_handoff(scope)
        imported = await _maybe_await(self.handoff_service.import_return(scope, receipt, content, mime_type=mime_type, metadata=metadata, idempotency_key=idempotency_key))
        import_row = self._factory("handoff_import", imported, scope)
        atomic_import = getattr(self.repository, "atomic_handoff_import", None)
        if callable(atomic_import):
            try:
                persisted = await _maybe_await(atomic_import(import_row, scope))
            except Exception:
                # The domain sink may already have published the bytes.  Keep
                # the failure visible while recording a safe orphan hint for
                # the worker reconciler; an existing referenced Asset remains
                # protected by the checksum set during reconciliation.
                recorder = getattr(self.cas_storage, "record_orphan", None)
                if callable(recorder):
                    try:
                        checksum = str(getattr(imported, "checksum", ""))
                        if _HEX64.fullmatch(checksum):
                            recorder(
                                f"objects/sha256/{checksum[:2]}/{checksum[2:4]}/{checksum}",
                                checksum,
                                reason="handoff_import_persistence_failed",
                            )
                    except Exception:
                        pass
                raise
        else:
            persisted = await self.repository.save_handoff_import(import_row, scope)
        hydrated = await self._hydrate_handoff(scope)
        if hydrated and callable(getattr(self.handoff_service, "get_import", None)):
            return self.handoff_service.get_import(scope, getattr(persisted, "import_id", imported.import_id))
        return self._handoff_import_from_row(persisted)

    import_handoff_return = handoff_import_return

    async def handoff_rollback(self, scope: ScopeContext, receipt: Any, *, idempotency_key: str | None = None) -> Any:
        _require_write(scope)
        await self._hydrate_handoff(scope)
        rollback = await _maybe_await(self.handoff_service.rollback(scope, receipt, idempotency_key=idempotency_key))
        persisted = await self._persist_handoff_rollback(scope, rollback)
        hydrated = await self._hydrate_handoff(scope)
        if hydrated and callable(getattr(self.handoff_service, "get_receipt", None)):
            return self.handoff_service.get_receipt(scope, getattr(persisted, "receipt_id", rollback.receipt_id))
        return self._handoff_receipt_from_row(persisted)

    rollback_handoff = handoff_rollback

    async def case_export(self, scope: ScopeContext, source_refs: Sequence[Any], **kwargs: Any) -> Any:
        _require_write(scope)
        async with self._bind_sources(scope, tuple(source_refs), self.case_service):
            bundle = await _maybe_await(self.case_service.export(scope, source_refs, **kwargs))
        persisted = await self.repository.save_case_bundle(self._factory("case_bundle", bundle, scope), scope)
        return self._case_bundle_from_row(persisted)

    export_case = case_export

    async def case_preview_import(self, scope: ScopeContext, bundle: Any, **kwargs: Any) -> Any:
        preview = await _maybe_await(self.case_service.preview_import(scope, bundle, **kwargs))
        persisted = await self.repository.save_case_preview(self._factory("case_preview", preview, scope), scope)
        winner = self._case_preview_from_row(persisted)
        private_previews = getattr(self.case_service, "_previews", None)
        if isinstance(private_previews, dict):
            private_previews[winner.preview_id] = winner
        return winner

    preview_case_import = case_preview_import

    async def case_confirm_import(self, scope: ScopeContext, preview: Any, **kwargs: Any) -> Any:
        _require_write(scope)
        await self._hydrate_case(scope)
        preview = await self._find_case_preview(scope, preview)
        async_confirm = getattr(self.case_service, "confirm_import_async", None)
        if callable(async_confirm):
            receipt = await _maybe_await(async_confirm(scope, preview, **kwargs))
        else:
            receipt = await _maybe_await(self.case_service.confirm_import(scope, preview, **kwargs))
        receipt_row = self._factory("case_receipt", receipt, scope)
        import_rows: list[Any] = []
        for imported_id in receipt.imported_record_ids:
            getter = getattr(self.case_service, "get_import", None)
            if callable(getter):
                record = await _maybe_await(getter(scope, imported_id))
            else:
                records = getattr(self.case_service, "imports", ())
                record = next(item for item in records if item.import_id == imported_id)
            import_rows.append(self._factory("case_import", record, scope))
        atomic = getattr(self.repository, "atomic_case_import", None)
        callbacks = getattr(self.case_service, "callbacks", None)
        finalize = getattr(callbacks, "finalize_import", None)
        prepared = getattr(callbacks, "has_prepared", None)
        if callable(finalize) and (not callable(prepared) or prepared(receipt_row)):
            # DurableCaseImportCallbacks keeps the Asset transaction open
            # after its ``commit`` callback (which is a prepare/flush in
            # production).  Finalize the Case receipt and all import rows in
            # that exact session so their Asset FK cannot commit ahead of the
            # immutable lineage.  Fake callbacks continue through the normal
            # repository atomic/fallback paths below.
            persisted_receipt = await _maybe_await(finalize(receipt_row, tuple(import_rows), scope))
        elif callable(atomic):
            persisted_receipt = await _maybe_await(atomic(receipt_row, tuple(import_rows), scope))
        else:
            # Compatibility path for the historical fake repositories.  The
            # production adapter above keeps receipt + imports in one SQL
            # transaction; doubles may expose only the individual writers.
            persisted_receipt = await self.repository.save_case_receipt(receipt_row, scope)
            for import_row in import_rows:
                await self.repository.save_case_import(import_row, scope)
        hydrated = await self._hydrate_case(scope)
        if hydrated and callable(getattr(self.case_service, "get_receipt", None)):
            return self.case_service.get_receipt(scope, getattr(persisted_receipt, "receipt_id", receipt.receipt_id))
        return self._case_receipt_from_row(persisted_receipt)

    confirm_case_import = case_confirm_import

    async def case_rollback(self, scope: ScopeContext, receipt: Any, *, idempotency_key: str | None = None) -> Any:
        _require_write(scope)
        await self._hydrate_case(scope)
        rollback = await _maybe_await(self.case_service.rollback(scope, receipt, idempotency_key=idempotency_key))
        persisted = await self._persist_case_rollback(scope, rollback)
        hydrated = await self._hydrate_case(scope)
        if hydrated and callable(getattr(self.case_service, "get_receipt", None)):
            return self.case_service.get_receipt(scope, getattr(persisted, "receipt_id", rollback.receipt_id))
        return self._case_receipt_from_row(persisted)

    rollback_case = case_rollback

    async def retrieval_rebuild(self, scope: RetrievalScope | Mapping[str, Any], **sources: Any) -> Any:
        # A bare RetrievalScope is the worker-internal projection boundary and
        # intentionally has no principal/role.  HTTP/API callers pass a
        # ScopeContext (or a mapping with ``role``), which must be authorized
        # before the rebuild mutates projection state.
        if not isinstance(scope, RetrievalScope):
            _require_write(scope)
        if self.retrieval_projection is None:
            raise TransferPostgresError("retrieval projection is not configured")
        # Production PostgreSQL owns the Core Evaluation/Output/Manifest
        # source of truth.  A fresh API process must therefore resolve those
        # rows before rebuilding instead of relying on the disposable Core
        # cache or the previously materialized retrieval projection.  Explicit
        # source arguments remain available for deterministic fake fixtures.
        if not sources:
            loader = getattr(self.repository, "load_retrieval_sources", None)
            if callable(loader):
                loaded = await _maybe_await(loader(RetrievalScope.from_value(scope)))
                if not isinstance(loaded, Mapping):
                    raise TransferPostgresError("retrieval source loader returned an invalid projection")
                sources = {str(key): value for key, value in loaded.items()}
        previous_state = None
        exporter = getattr(self.retrieval_projection, "export_state", None)
        if callable(exporter):
            previous_state = exporter()
        receipt = self.retrieval_projection.rebuild(scope=scope, **sources)
        resolved = RetrievalScope.from_value(scope)
        # Materialize the projection and analytics rollups in the same caller
        # transaction boundary.  Custom factories can add tenant-specific
        # columns; defaults target the canonical ORM models.
        studio_scope = scope if isinstance(scope, ScopeContext) else ScopeContext(
            principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
            workspace_id=resolved.workspace_id, project_id=resolved.project_id, role=MembershipRole.OWNER,
        )
        case_rows = []
        for case in self.retrieval_projection.cases:
            if case.workspace_id != resolved.workspace_id or case.project_id != resolved.project_id:
                continue
            case_rows.append(self._factory("retrieval_case", case, studio_scope))
        report = self.retrieval_projection.analytics(resolved)
        rollup_rows = []
        for rollup in report.rollups:
            payload = rollup.to_public_dict()
            payload.update({
                "id": opaque_id("anr"), "definition_version": report.definition_version,
                "accepted_denominator_definition": report.accepted_denominator_definition,
                "query_digest": report.query_digest, "as_of": report.as_of,
            })
            rollup_rows.append(self._factory("analytics_rollup", payload, studio_scope))
        receipt_data = receipt.to_public_dict() if hasattr(receipt, "to_public_dict") else receipt.model_dump(mode="json")
        receipt_data["receipt_id"] = opaque_id("rrc")
        receipt_data["idempotency_key"] = f"retrieval-rebuild:{receipt.projection_hash}"
        receipt_data["as_of"] = getattr(self.retrieval_projection, "_as_of", datetime.now(timezone.utc))
        receipt_data["materialization_digest"] = _retrieval_materialization_digest(case_rows, rollup_rows)
        receipt_row = self._factory("rebuild_receipt", receipt_data, studio_scope)
        atomic = getattr(self.repository, "atomic_rebuild_retrieval", None)
        try:
            if callable(atomic):
                # PostgreSQL materializes cases, rollups, and the read-point
                # receipt as one generation.  Readers therefore observe either
                # the previous complete projection or this complete one, never
                # a prefix left by a mid-rebuild crash.
                persisted_receipt = await _maybe_await(
                    atomic(tuple(case_rows), tuple(rollup_rows), receipt_row, studio_scope)
                )
                self._persisted_rollups = tuple(rollup_rows)
            else:
                # Historical fakes expose only per-row writers; retain that
                # compatibility path outside the production repository.
                for row in case_rows:
                    await self.repository.upsert_retrieval_case(row, studio_scope)
                for row in rollup_rows:
                    await self.repository.save_analytics_rollup(row, studio_scope)
                persisted_receipt = await self.repository.save_rebuild_receipt(receipt_row, studio_scope)
        except Exception:
            if previous_state is not None:
                restore = getattr(self.retrieval_projection, "restore_state", None)
                if callable(restore):
                    try:
                        restore(previous_state)
                    except Exception:
                        pass
            raise
        return self._rebuild_receipt_from_row(persisted_receipt, receipt)

    rebuild_retrieval = retrieval_rebuild

    def retrieval_search(self, scope: RetrievalScope | Mapping[str, Any], query: RetrievalQuery | Mapping[str, Any] | None = None, **filters: Any) -> Any:
        if self.retrieval_projection is None:
            raise TransferPostgresError("retrieval projection is not configured")
        return self.retrieval_projection.search(scope, query, **filters)

    search_retrieval = retrieval_search

    async def async_retrieval_search(self, scope: RetrievalScope | Mapping[str, Any], query: RetrievalQuery | Mapping[str, Any] | None = None, **filters: Any) -> Any:
        if self.retrieval_projection is None:
            raise TransferPostgresError("retrieval projection is not configured")
        await self._hydrate_retrieval(RetrievalScope.from_value(scope))
        return self.retrieval_projection.search(scope, query, **filters)

    def retrieval_analytics(self, scope: RetrievalScope | Mapping[str, Any], query: RetrievalQuery | Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        if self.retrieval_projection is None:
            raise TransferPostgresError("retrieval projection is not configured")
        return self.retrieval_projection.analytics(scope, query, **kwargs)

    analytics_retrieval = retrieval_analytics

    async def async_retrieval_analytics(self, scope: RetrievalScope | Mapping[str, Any], query: RetrievalQuery | Mapping[str, Any] | None = None, **kwargs: Any) -> Any:
        if self.retrieval_projection is None:
            raise TransferPostgresError("retrieval projection is not configured")
        await self._hydrate_retrieval(RetrievalScope.from_value(scope))
        return self.retrieval_projection.analytics(scope, query, **kwargs)

    # Route-facing aliases.  The API accepts synchronous fake services and
    # this facade's async methods through its small _transfer_call adapter;
    # keeping the canonical names here avoids a second production service
    # implementation.
    preview = handoff_preview
    confirm = handoff_confirm
    reject = handoff_reject
    import_return = handoff_import_return
    async def rollback(self, scope: ScopeContext, resource: Any, **kwargs: Any) -> Any:
        if self.case_service is not None and self.handoff_service is None:
            return await self.case_rollback(scope, resource, **kwargs)
        return await self.handoff_rollback(scope, resource, idempotency_key=kwargs.get("idempotency_key"))
    export = case_export
    preview_import = case_preview_import
    confirm_import = case_confirm_import
    # API route-facing names are async so they can hydrate a fresh facade
    # from the durable projection before evaluating a query.  The explicit
    # ``retrieval_search``/``retrieval_analytics`` methods above remain
    # synchronous for deterministic worker/fake callers.
    search = async_retrieval_search
    analytics = async_retrieval_analytics
    rebuild = retrieval_rebuild

    async def get_receipt(self, scope: ScopeContext, receipt_id: str) -> Any:
        if self.case_service is not None and self.handoff_service is None:
            return await self.get_case_receipt(scope, receipt_id)
        row = await self.repository.get(ExternalHandoffReceipt, receipt_id, scope, id_field="receipt_id")
        return DomainHandoffReceipt(
            receipt_id=row.receipt_id, command_id=row.command_id, workspace_id=row.workspace_id,
            project_id=row.project_id, principal_id=row.principal_id, action=row.action,
            status=row.status, command_digest=row.command_digest, idempotency_key=row.idempotency_key,
            source_checksums=tuple(row.source_checksums_json or ()), reason=row.reason,
            imported_asset_id=row.imported_asset_id, parent_receipt_id=row.parent_receipt_id,
            created_at=row.created_at,
        )

    async def get_import(self, scope: ScopeContext, import_id: str) -> Any:
        if self.case_service is not None and self.handoff_service is None:
            return await self.get_case_import(scope, import_id)
        row = await self.repository.get(ExternalHandoffImportRecord, import_id, scope, id_field="import_id")
        return DomainHandoffImportRecord(
            import_id=row.import_id, receipt_id=row.receipt_id, command_id=row.command_id,
            workspace_id=row.workspace_id, project_id=row.project_id, asset_id=row.asset_id,
            checksum=row.checksum, mime_type=row.mime_type, byte_size=row.byte_size,
            idempotency_key=getattr(row, "idempotency_key", "") or "",
            status=row.status, created_at=row.created_at, rolled_back_at=row.rolled_back_at,
        )

    async def get_case_receipt(self, scope: ScopeContext, receipt_id: str) -> Any:
        row = await self.repository.get(CaseReceipt, receipt_id, scope, id_field="receipt_id")
        return DomainCaseReceipt(
            receipt_id=row.receipt_id, action=row.action, status=row.status, bundle_id=row.bundle_id,
            bundle_digest=row.bundle_digest, operation_digest=row.operation_digest,
            idempotency_key=row.idempotency_key, workspace_id=row.workspace_id,
            project_id=row.project_id, principal_id=row.principal_id,
            imported_record_ids=tuple(row.imported_record_ids_json or ()),
            parent_receipt_id=row.parent_receipt_id, created_at=row.created_at,
        )

    async def get_case_import(self, scope: ScopeContext, import_id: str) -> Any:
        row = await self.repository.get(CaseImportRecord, import_id, scope, id_field="import_id")
        return DomainCaseImportRecord(
            import_id=row.import_id, receipt_id=row.receipt_id, bundle_id=row.bundle_id,
            source_entry_id=row.source_entry_id, asset_id=row.asset_id, checksum=row.checksum,
            workspace_id=row.workspace_id, project_id=row.project_id, principal_id=row.principal_id,
            byte_size=row.byte_size, status=row.status, rolled_back_at=row.rolled_back_at,
            created_at=row.created_at,
        )

    # The generic route names are shared by Handoff and Case services; the
    # app stores separate facade instances in normal production deployments,
    # while these aliases make direct adapter composition unambiguous.
    get_case_receipt_route = get_case_receipt
    get_case_import_route = get_case_import


# Names used by integration code and deployment checks.
PostgresTransferRepository = TransferPostgresRepository
DurableTransferRepository = TransferPostgresRepository
PostgresTransferFacade = TransferPostgresFacade
DurableTransferFacade = TransferPostgresFacade


__all__ = [
    "DurableTransferRepository",
    "PostgresTransferRepository",
    "PostgresTransferFacade",
    "DurableTransferFacade",
    "DurableSourceSnapshot",
    "DurableSourceResolver",
    "DurableCaseImportCallbacks",
    "TransferIdempotencyConflict",
    "TransferSourceError",
    "TransferStateConflict",
    "TransferNotFound",
    "TransferPostgresError",
    "TransferPostgresFacade",
    "TransferPostgresRepository",
]
