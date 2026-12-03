"""Safe, typed external handoff service for the standalone Studio.

This module deliberately contains only the *domain* slice of external
handoff.  HTTP, PostgreSQL and provider/browser adapters can use the service
without giving an external caller access to a ComfyUI graph or to a local
filesystem path.  The implementation is an in-memory reference used by fake
and contract tests; production persistence is expected to implement the same
serialization boundary.

The lifecycle is intentionally explicit::

    StructuredCommand -> preview (read-only)
                        -> confirm/reject receipt
                        -> optional manual return upload -> imported Asset

``preview`` never stores a command or receipt.  ``confirm`` re-resolves every
source and pins its checksum again, so a stale preview cannot be used to
execute a changed source.  Return uploads are accepted only after a confirmed
receipt and are sent to an injected CAS/asset sink.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from .domain import (
    AssetMetadata,
    AssetState,
    IdempotencyConflict,
    ScopeContext,
    ScopeViolation,
    SourceRef,
    SourceRefType,
    StructuredCommand,
    body_digest,
    opaque_id,
)
from .security import reject_secret_or_path


class HandoffError(ValueError):
    """Base class for expected, user-visible handoff validation failures."""


class HandoffNotFound(HandoffError):
    """A preview, receipt or import record is not owned by the caller."""


class HandoffExpired(HandoffError):
    """The command's explicit expiry has elapsed."""


class HandoffStateError(HandoffError):
    """The requested operation is not valid for the current lifecycle state."""


class HandoffChecksumMismatch(HandoffError):
    """A resolved immutable source no longer matches its checksum pin."""


class HandoffRawGraphRejected(HandoffError):
    """An untrusted bundle tried to smuggle a raw ComfyUI graph."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise HandoffError("timestamp must include timezone")
    return value.astimezone(timezone.utc)


def _digest_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


_MEDIA_MIME = re.compile(r"^(image|video)/[A-Za-z0-9][A-Za-z0-9.+_-]*$")


def _normalise_media_mime(value: str) -> str:
    """Return a canonical image/video MIME type for return uploads.

    Handoff deliberately accepts only media that the Studio can represent as
    an Asset.  Transport parameters are not part of the immutable projection,
    so they are stripped before idempotency and sink calls.
    """

    if not isinstance(value, str) or not value.strip():
        raise HandoffError("return upload MIME type is required")
    base = value.split(";", 1)[0].strip().lower()
    if not _MEDIA_MIME.fullmatch(base):
        raise HandoffError("return upload MIME type must be image/* or video/*")
    return base


def _normalise_json(value: Any) -> Any:
    """Return a JSON-safe copy, rejecting mutable/provider-specific objects."""

    if isinstance(value, BaseModel):
        return _normalise_json(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _normalise_json(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalise_json(child) for child in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise HandoffError("handoff bundle contains a non-serializable value")


_RAW_GRAPH_KEYS = {
    "graph",
    "raw_graph",
    "comfy_graph",
    "workflow_graph",
    "nodes",
    "links",
    "node_graph",
}
_EXTERNAL_URL = re.compile(r"^https?://", re.IGNORECASE)


def _reject_untrusted_bundle(value: Any, path: str = "bundle") -> None:
    """Reject secrets, paths and arbitrary graph payloads recursively."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            text = str(key)
            if text.lower() in _RAW_GRAPH_KEYS:
                raise HandoffRawGraphRejected(f"raw graph field is not accepted: {path}.{text}")
        # The existing guard rejects secret-like keys, absolute paths,
        # traversal and NULs.  Calling it in addition to the graph check keeps
        # the handoff boundary consistent with Asset/CAS ingest.
        reject_secret_or_path(value, path)
        for key, child in value.items():
            _reject_untrusted_bundle(child, f"{path}.{key}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _reject_untrusted_bundle(child, f"{path}[{index}]")
    elif isinstance(value, str) and _EXTERNAL_URL.match(value.strip()):
        raise HandoffError(f"arbitrary external URL is not accepted: {path}")


class ResolvedSource(BaseModel):
    """Minimal source projection returned by the scoped source resolver.

    A resolver may return this model, an existing ``AssetMetadata`` or
    ``OutputVersion``, or a mapping with these fields.  No provider response,
    filesystem path or source bytes are persisted in the handoff bundle.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: SourceRefType
    source_ref_version_id: str
    workspace_id: str
    project_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: str | None = None
    source_label: str | None = None

    @model_validator(mode="after")
    def validate_ids(self) -> "ResolvedSource":
        if not self.source_ref_version_id or not self.workspace_id or not self.project_id:
            raise HandoffError("resolved source is missing an opaque identifier")
        _reject_untrusted_bundle(self.model_dump(mode="json"), "resolved_source")
        return self


def _resolved_source_from(value: Any, ref: SourceRef) -> ResolvedSource:
    if isinstance(value, ResolvedSource):
        return value
    if isinstance(value, AssetMetadata):
        return ResolvedSource(
            source_type=SourceRefType.ASSET,
            source_ref_version_id=value.asset_id,
            workspace_id=value.workspace_id,
            project_id=value.project_id,
            checksum=value.checksum,
            mime_type=value.mime_type,
        )
    # OutputVersion is imported lazily to avoid making this module's public
    # import depend on every domain model in older fake environments.
    # A durable source snapshot may expose an optional ``output_version_id``
    # field for every source kind.  Classify it as an OutputVersion only when
    # that identifier is actually populated; otherwise preserve the explicit
    # SourceRef type (for example a direct Asset snapshot).
    if (
        getattr(value, "output_version_id", None) is not None
        and hasattr(value, "workspace_id")
        and hasattr(value, "project_id")
    ):
        return ResolvedSource(
            source_type=SourceRefType.OUTPUT_VERSION,
            source_ref_version_id=str(value.output_version_id),
            workspace_id=str(value.workspace_id),
            project_id=str(value.project_id),
            checksum=str(value.checksum),
            mime_type=None,
        )
    try:
        data = dict(value) if isinstance(value, Mapping) else {
            "source_type": getattr(value, "source_type", ref.source_type),
            "source_ref_version_id": getattr(value, "source_ref_version_id", ref.source_ref_version_id),
            "workspace_id": getattr(value, "workspace_id"),
            "project_id": getattr(value, "project_id"),
            "checksum": getattr(value, "checksum"),
            "mime_type": getattr(value, "mime_type", None),
            "source_label": getattr(value, "source_label", None),
        }
        # A mapping may use the compatibility ref_type name.
        data.setdefault("source_type", ref.source_type)
        data.setdefault("source_ref_version_id", ref.source_ref_version_id)
        return ResolvedSource.model_validate(data)
    except (AttributeError, TypeError, KeyError, ValueError) as exc:
        raise HandoffNotFound("source resolver returned no valid immutable source") from exc


@runtime_checkable
class SourceResolver(Protocol):
    """Resolve a pinned source inside the caller's scope.

    Implementations should return ``None`` for an unknown source.  Both
    ``resolve(scope, source_ref)`` and a one-argument callable accepting just
    ``source_ref`` are supported for small fake adapters.
    """

    def __call__(self, scope: ScopeContext, source_ref: SourceRef) -> Any: ...


@runtime_checkable
class ReturnAssetSink(Protocol):
    """Minimal CAS/Asset sink used by manual return upload."""

    def ingest(self, source: bytes, *, mime_type: str, metadata: Mapping[str, Any] | None = None, provenance: Mapping[str, Any] | None = None, **kwargs: Any) -> Any: ...


class HandoffPreview(BaseModel):
    """Read-only preview; not persisted until explicit confirm/reject."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preview_id: str = Field(default_factory=lambda: opaque_id("hpr"))
    command: StructuredCommand
    command_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    source_checksums: tuple[str, ...] = Field(min_length=1, max_length=64)
    bundle: dict[str, Any]
    expires_at: datetime | None = None
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def frozen_bundle(self) -> "HandoffPreview":
        _reject_untrusted_bundle(self.bundle)
        return self


class HandoffReceipt(BaseModel):
    """Immutable command decision receipt safe to return to a browser."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    receipt_id: str = Field(default_factory=lambda: opaque_id("hrec"))
    command_id: str
    workspace_id: str
    project_id: str
    principal_id: str
    action: str = Field(pattern=r"^(confirm|reject|rollback)$")
    status: str = Field(pattern=r"^(confirmed|rejected|rolled_back)$")
    command_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    idempotency_key: str
    source_checksums: tuple[str, ...] = ()
    reason: str | None = None
    imported_asset_id: str | None = None
    parent_receipt_id: str | None = None
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def safe_reason(self) -> "HandoffReceipt":
        if self.reason is not None:
            _reject_untrusted_bundle({"reason": self.reason}, "receipt")
        return self


class HandoffImportRecord(BaseModel):
    """Immutable lineage record for one manually returned Asset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    import_id: str = Field(default_factory=lambda: opaque_id("imp"))
    receipt_id: str
    command_id: str
    workspace_id: str
    project_id: str
    asset_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: str
    byte_size: int = Field(ge=0)
    # Client-provided return idempotency is an internal persistence guard, not
    # part of the public import schema.  Keep it as a private attribute so the
    # canonical DTO/schema cannot widen while restart snapshots and the ORM
    # adapter can still carry the key end-to-end.
    _return_idempotency_key: str = PrivateAttr(default="")
    status: str = Field(default="imported", pattern=r"^(imported|rolled_back)$")
    created_at: datetime = Field(default_factory=_now)
    rolled_back_at: datetime | None = None

    def __init__(self, **data: Any) -> None:
        internal_key = data.pop("idempotency_key", "")
        super().__init__(**data)
        if internal_key is not None and not isinstance(internal_key, str):
            raise ValueError("return upload idempotency key must be a string")
        object.__setattr__(self, "_return_idempotency_key", internal_key or "")

    @property
    def idempotency_key(self) -> str:
        return self._return_idempotency_key


class HandoffState(BaseModel):
    """JSON-serializable restart snapshot for the in-memory implementation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    receipts: tuple[HandoffReceipt, ...] = ()
    imports: tuple[HandoffImportRecord, ...] = ()
    idempotency: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class _StoredReceipt:
    receipt: HandoffReceipt
    command_digest: str


def _canonical_command(command: StructuredCommand) -> dict[str, Any]:
    """Canonical immutable input used for idempotency and preview digest."""

    # ``status`` and ``schema_version`` are part of the executable command
    # contract.  Excluding status would let a previously previewed draft be
    # replayed after it had transitioned to an executing/completed state.  The
    # server-assigned receipt is the only mutable field intentionally omitted.
    value = command.model_dump(mode="json", exclude={"receipt_id"}, exclude_none=True)
    _reject_untrusted_bundle(value, "command")
    return value


def _command_digest(command: StructuredCommand) -> str:
    return body_digest(_canonical_command(command))


def _receipt_key(scope: ScopeContext, command: StructuredCommand) -> tuple[str, str, str, str]:
    return (scope.principal_id, scope.workspace_id, scope.project_id or "", command.idempotency_key)


class HandoffService:
    """Typed, in-memory external handoff service.

    This class is intentionally synchronous: it is a deterministic fake
    backend/reference contract.  An async API adapter may call it in a worker
    or wrap the same lifecycle around a database transaction.
    """

    def __init__(
        self,
        source_resolver: SourceResolver,
        asset_sink: ReturnAssetSink | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        max_return_bytes: int = 2 * 1024 * 1024 * 1024,
        predecode: Callable[..., Any] | None = None,
    ) -> None:
        if not isinstance(max_return_bytes, int) or max_return_bytes < 1:
            raise ValueError("max_return_bytes must be a positive integer")
        self.source_resolver = source_resolver
        self.asset_sink = asset_sink
        self.clock = clock or _now
        self.max_return_bytes = max_return_bytes
        # Optional media preflight hook.  Production adapters can plug in a
        # bounded decoder/container inspector without coupling this domain
        # module to Pillow/ffprobe.  The hook is called before the CAS sink.
        self.predecode = predecode
        self._receipts: dict[str, HandoffReceipt] = {}
        self._receipt_by_idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        self._imports: dict[str, HandoffImportRecord] = {}
        self._import_by_receipt: dict[str, tuple[str, str]] = {}
        # The fake service is synchronous but may still be exercised by
        # concurrent API adapter threads.  Keep idempotency check + store
        # atomic; production PostgreSQL uses the corresponding unique key.
        self._lock = threading.RLock()

    @property
    def receipts(self) -> tuple[HandoffReceipt, ...]:
        """Return immutable defensive copies for evidence/UI hydration."""

        return tuple(value.model_copy(deep=True) for value in self._receipts.values())

    @property
    def imports(self) -> tuple[HandoffImportRecord, ...]:
        return tuple(value.model_copy(deep=True) for value in self._imports.values())

    def _check_scope(self, scope: ScopeContext, command: StructuredCommand, *, write: bool = False) -> None:
        if scope.workspace_id != command.workspace_id or scope.project_id != command.project_id:
            raise ScopeViolation("handoff command is outside principal workspace/project scope")
        if scope.principal_id != command.principal_id and not scope.can_admin():
            raise ScopeViolation("handoff command is outside principal scope")
        if write and not scope.can_write():
            raise ScopeViolation("handoff write permission is required")

    def _check_not_expired(self, command: StructuredCommand, now: datetime | None = None) -> None:
        current = _utc(now or self.clock())
        if command.expires_at is not None and _utc(command.expires_at) <= current:
            raise HandoffExpired("structured command has expired")

    def _call_resolver(self, scope: ScopeContext, ref: SourceRef) -> Any:
        resolver = self.source_resolver
        if resolver is None:
            raise HandoffNotFound("source resolver is not configured")
        # Prefer the scope-aware contract.  Small fake tests often provide a
        # one-argument function, so adapt only when the callable's signature
        # proves that it cannot accept two positional arguments.
        try:
            signature = inspect.signature(resolver)
            positional = [
                parameter
                for parameter in signature.parameters.values()
                if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
            ]
            accepts_varargs = any(parameter.kind == parameter.VAR_POSITIONAL for parameter in signature.parameters.values())
            if len(positional) < 2 and not accepts_varargs:
                return resolver(ref)  # type: ignore[misc]
        except (TypeError, ValueError):
            pass
        return resolver(scope, ref)

    def _resolve_sources(self, scope: ScopeContext, command: StructuredCommand) -> tuple[ResolvedSource, ...]:
        refs = tuple(command.source_refs)
        keys = [(ref.source_type, ref.source_ref_version_id) for ref in refs]
        if len(keys) != len(set(keys)):
            raise HandoffError("duplicate source reference")
        resolved: list[ResolvedSource] = []
        for ref in refs:
            result = self._call_resolver(scope, ref)
            if result is None:
                raise HandoffNotFound(f"source reference is not available: {ref.source_ref_version_id}")
            source = _resolved_source_from(result, ref)
            if source.workspace_id != scope.workspace_id or source.project_id != scope.project_id:
                raise ScopeViolation("source reference is outside principal scope")
            if source.source_type != ref.source_type or source.source_ref_version_id != ref.source_ref_version_id:
                raise HandoffChecksumMismatch("source resolver returned a different immutable reference")
            if source.checksum != ref.checksum:
                raise HandoffChecksumMismatch("source checksum does not match the pinned checksum")
            resolved.append(source)
        return tuple(resolved)

    @staticmethod
    def _bundle(command: StructuredCommand, resolved: Sequence[ResolvedSource], digest: str) -> dict[str, Any]:
        # No source bytes, external URL, path, raw graph or provider payload is
        # included.  This is the canonical copy/paste fallback bundle.
        bundle = {
            "schema_version": command.schema_version,
            "command_id": command.command_id,
            "command_type": command.command_type,
            "workspace_id": command.workspace_id,
            "project_id": command.project_id,
            "principal_id": command.principal_id,
            "source_refs": [ref.model_dump(mode="json", exclude_none=True) for ref in command.source_refs],
            "constraints": command.constraints.model_dump(mode="json"),
            "idempotency_key": command.idempotency_key,
            "return_mode": command.return_mode.value,
            "input_checksum": command.input_checksum,
            "command_digest": digest,
            "source_checksums": [source.checksum for source in resolved],
            "expires_at": command.expires_at.isoformat() if command.expires_at else None,
        }
        _reject_untrusted_bundle(bundle)
        return bundle

    def preview(self, scope: ScopeContext, command: StructuredCommand, *, now: datetime | None = None) -> HandoffPreview:
        """Resolve and validate a command without mutating service state."""

        self._check_scope(scope, command)
        self._check_not_expired(command, now)
        if command.command_type != "handoff":
            raise HandoffError("external handoff requires command_type=handoff")
        if command.status not in {"draft", "accepted"}:
            raise HandoffStateError(f"cannot preview command in {command.status} state")
        digest = _command_digest(command)
        resolved = self._resolve_sources(scope, command)
        return HandoffPreview(
            command=command.model_copy(deep=True),
            command_digest=digest,
            source_checksums=tuple(source.checksum for source in resolved),
            bundle=self._bundle(command, resolved, digest),
            expires_at=command.expires_at,
            created_at=_utc(now or self.clock()),
        )

    preview_command = preview

    def _validate_preview(self, scope: ScopeContext, preview: HandoffPreview, *, now: datetime | None = None) -> tuple[StructuredCommand, tuple[ResolvedSource, ...], str]:
        command = preview.command
        self._check_scope(scope, command, write=True)
        self._check_not_expired(command, now)
        # A preview is executable only while its command remains in the
        # accepted/draft lifecycle.  This check is intentionally repeated at
        # confirm/reject time, rather than trusting the status captured by the
        # UI, so a stale preview cannot execute a completed/rejected command.
        if command.status not in {"draft", "accepted"}:
            raise HandoffStateError(f"cannot execute command in {command.status} state")
        digest = _command_digest(command)
        if digest != preview.command_digest:
            raise HandoffError("preview command digest is stale")
        resolved = self._resolve_sources(scope, command)
        if tuple(source.checksum for source in resolved) != tuple(preview.source_checksums):
            raise HandoffChecksumMismatch("preview source checksums are stale")
        return command, resolved, digest

    def _existing_idempotency(self, scope: ScopeContext, command: StructuredCommand, digest: str) -> HandoffReceipt | None:
        key = _receipt_key(scope, command)
        existing = self._receipt_by_idempotency.get(key)
        if existing is None:
            return None
        old_digest, receipt_id = existing
        if old_digest != digest:
            raise IdempotencyConflict("handoff idempotency key was reused with a different command")
        receipt = self._receipts.get(receipt_id)
        if receipt is None:  # Defensive against a corrupt restart snapshot.
            raise HandoffStateError("handoff idempotency index points to a missing receipt")
        return receipt.model_copy(deep=True)

    def _store_receipt(self, scope: ScopeContext, command: StructuredCommand, digest: str, receipt: HandoffReceipt) -> HandoffReceipt:
        key = _receipt_key(scope, command)
        self._receipt_by_idempotency[key] = (digest, receipt.receipt_id)
        self._receipts[receipt.receipt_id] = receipt
        return receipt.model_copy(deep=True)

    def confirm(self, scope: ScopeContext, preview: HandoffPreview, *, confirmed: bool = True, now: datetime | None = None) -> HandoffReceipt:
        """Accept a preview only after an explicit confirmation flag."""

        if not confirmed:
            raise HandoffStateError("explicit confirmation is required")
        command, resolved, digest = self._validate_preview(scope, preview, now=now)
        with self._lock:
            existing = self._existing_idempotency(scope, command, digest)
            if existing is not None:
                if existing.action != "confirm":
                    raise IdempotencyConflict("handoff command was already rejected")
                return existing
            receipt = HandoffReceipt(
                command_id=command.command_id,
                workspace_id=command.workspace_id,
                project_id=command.project_id,
                principal_id=command.principal_id,
                action="confirm",
                status="confirmed",
                command_digest=digest,
                idempotency_key=command.idempotency_key,
                source_checksums=tuple(source.checksum for source in resolved),
                created_at=_utc(now or self.clock()),
            )
            return self._store_receipt(scope, command, digest, receipt)

    # Explicitly named aliases make API adapters/readers unambiguous.
    confirm_preview = confirm
    confirm_handoff = confirm

    def reject(self, scope: ScopeContext, preview: HandoffPreview, *, reason: str = "rejected", now: datetime | None = None) -> HandoffReceipt:
        command, resolved, digest = self._validate_preview(scope, preview, now=now)
        _reject_untrusted_bundle({"reason": reason}, "reason")
        with self._lock:
            existing = self._existing_idempotency(scope, command, digest)
            if existing is not None:
                if existing.action != "reject":
                    raise IdempotencyConflict("handoff command was already confirmed")
                return existing
            receipt = HandoffReceipt(
                command_id=command.command_id,
                workspace_id=command.workspace_id,
                project_id=command.project_id,
                principal_id=command.principal_id,
                action="reject",
                status="rejected",
                command_digest=digest,
                idempotency_key=command.idempotency_key,
                source_checksums=tuple(source.checksum for source in resolved),
                reason=reason,
                created_at=_utc(now or self.clock()),
            )
            return self._store_receipt(scope, command, digest, receipt)

    reject_preview = reject
    reject_handoff = reject

    def _get_receipt(self, scope: ScopeContext, receipt_or_id: HandoffReceipt | str) -> HandoffReceipt:
        receipt_id = receipt_or_id.receipt_id if isinstance(receipt_or_id, HandoffReceipt) else receipt_or_id
        receipt = self._receipts.get(receipt_id)
        if receipt is None or receipt.workspace_id != scope.workspace_id or receipt.project_id != scope.project_id:
            raise HandoffNotFound("handoff receipt is not available in the current scope")
        if receipt.principal_id != scope.principal_id and not scope.can_admin():
            raise ScopeViolation("handoff receipt is outside principal scope")
        return receipt.model_copy(deep=True)

    @staticmethod
    def _asset_projection(
        asset: Any,
        scope: ScopeContext,
        *,
        expected_checksum: str,
        expected_size: int,
        mime_type: str,
    ) -> tuple[str, str, int, str]:
        """Extract only public CAS metadata from a sink result."""

        if isinstance(asset, AssetMetadata):
            if asset.workspace_id != scope.workspace_id or asset.project_id != scope.project_id:
                raise ScopeViolation("asset sink returned an asset outside current scope")
            if asset.checksum != expected_checksum:
                raise HandoffChecksumMismatch("asset sink returned an unexpected checksum")
            if asset.byte_size != expected_size:
                raise HandoffError("asset sink returned an unexpected byte size")
            returned_mime = _normalise_media_mime(asset.mime_type)
            if returned_mime != mime_type:
                raise HandoffError("asset sink returned an unexpected MIME type")
            return asset.asset_id, asset.checksum, asset.byte_size, returned_mime
        data = asset if isinstance(asset, Mapping) else {
            "asset_id": getattr(asset, "asset_id", None),
            "checksum": getattr(asset, "checksum", None),
            "byte_size": getattr(asset, "byte_size", None),
            "mime_type": getattr(asset, "mime_type", mime_type),
            "workspace_id": getattr(asset, "workspace_id", scope.workspace_id),
            "project_id": getattr(asset, "project_id", scope.project_id),
        }
        if data.get("workspace_id") != scope.workspace_id or data.get("project_id") != scope.project_id:
            raise ScopeViolation("asset sink returned an asset outside current scope")
        if data.get("checksum") != expected_checksum:
            raise HandoffChecksumMismatch("asset sink returned an unexpected checksum")
        asset_id = data.get("asset_id")
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            raise HandoffError("asset sink did not return an opaque asset id")
        size = data.get("byte_size")
        if not isinstance(size, int) or size < 0 or size != expected_size:
            raise HandoffError("asset sink did not return a valid byte size")
        returned_mime = _normalise_media_mime(str(data.get("mime_type") or mime_type))
        if returned_mime != mime_type:
            raise HandoffError("asset sink returned an unexpected MIME type")
        return asset_id, str(data["checksum"]), size, returned_mime

    def import_return(
        self,
        scope: ScopeContext,
        receipt_or_id: HandoffReceipt | str,
        content: bytes | bytearray | memoryview,
        *,
        mime_type: str,
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> HandoffImportRecord:
        """Ingest manually returned bytes through the injected CAS/Asset sink."""

        if not scope.can_write():
            raise ScopeViolation("return upload requires write permission")
        receipt = self._get_receipt(scope, receipt_or_id)
        if receipt.action != "confirm" or receipt.status != "confirmed":
            raise HandoffStateError("return upload requires a confirmed handoff receipt")
        if self.asset_sink is None:
            raise HandoffStateError("return upload asset sink is not configured")
        effective_idempotency_key = idempotency_key or receipt.idempotency_key
        if (
            not isinstance(effective_idempotency_key, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}", effective_idempotency_key)
        ):
            raise HandoffError("return upload idempotency key is invalid")
        canonical_mime = _normalise_media_mime(mime_type)
        # Check an advertised length before copying a potentially huge
        # memoryview into a new bytes object.  The post-copy check remains
        # necessary for custom byte-like objects whose length is inaccurate.
        try:
            advertised_size = len(content)
        except (TypeError, ValueError):
            advertised_size = None
        if advertised_size == 0:
            raise HandoffError("return upload must not be empty")
        if advertised_size is not None and advertised_size > self.max_return_bytes:
            raise HandoffError("return upload exceeds the configured byte limit")
        try:
            payload = bytes(content)
        except (TypeError, ValueError) as exc:
            raise HandoffError("return upload content must be bytes-like") from exc
        if not payload:
            raise HandoffError("return upload must not be empty")
        if len(payload) > self.max_return_bytes:
            raise HandoffError("return upload exceeds the configured byte limit")
        _reject_untrusted_bundle({"mime_type": canonical_mime}, "return")
        safe_metadata = dict(metadata or {})
        _reject_untrusted_bundle(safe_metadata, "metadata")
        # A decoder/container inspector is intentionally an injected seam:
        # this domain layer does not decode untrusted image/video bytes.  A
        # one-argument callback receives bytes; a two-argument callback also
        # receives the canonical MIME.  ``False`` explicitly rejects media,
        # while ``None`` is a successful inspection with no projection.
        if self.predecode is not None:
            try:
                signature = inspect.signature(self.predecode)
                positional = [
                    parameter
                    for parameter in signature.parameters.values()
                    if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
                ]
                accepts_varargs = any(parameter.kind == parameter.VAR_POSITIONAL for parameter in signature.parameters.values())
                inspected = self.predecode(payload, canonical_mime) if accepts_varargs or len(positional) >= 2 else self.predecode(payload)
                if inspect.isawaitable(inspected):
                    raise HandoffError("return predecode hook must be synchronous")
                if inspected is False:
                    raise HandoffError("return upload failed media predecode")
            except HandoffError:
                raise
            except Exception as exc:
                raise HandoffError("return upload failed media predecode") from exc
        return_digest = _digest_bytes(payload)
        with self._lock:
            existing = self._import_by_receipt.get(receipt.receipt_id)
            if existing is not None:
                old_digest, import_id = existing
                if old_digest != return_digest:
                    raise IdempotencyConflict("return upload was reused with different bytes")
                record = self._imports.get(import_id)
                if record is None:
                    raise HandoffStateError("return upload index points to a missing record")
                if record.status == "rolled_back":
                    raise HandoffStateError("return upload was already rolled back")
                if record.mime_type != canonical_mime:
                    raise IdempotencyConflict("return upload was reused with a different MIME type")
                if record.idempotency_key not in {"", effective_idempotency_key}:
                    raise IdempotencyConflict("return upload was reused with a different idempotency key")
                return record.model_copy(deep=True)
            provenance = {
                "source": "external_handoff",
                "handoff_receipt_id": receipt.receipt_id,
                "handoff_command_id": receipt.command_id,
                # AssetMetadata provenance is intentionally scalar.  Preserve all
                # source pins in a canonical comma-delimited value rather than
                # smuggling a provider-specific list into the DB-safe model.
                "source_checksums": ",".join(receipt.source_checksums),
            }
            _reject_untrusted_bundle(provenance, "provenance")
            try:
                asset = self.asset_sink.ingest(
                    payload,
                    mime_type=canonical_mime,
                    metadata=safe_metadata,
                    provenance=provenance,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                )
            except TypeError as exc:
                # CasStorage's low-level API intentionally knows nothing about
                # tenant scope.  Keep compatibility with a simple injected sink
                # while retaining scope checks on its returned Asset projection.
                if "unexpected keyword" not in str(exc) and "got an unexpected keyword" not in str(exc):
                    raise
                asset = self.asset_sink.ingest(payload, mime_type=canonical_mime, metadata=safe_metadata, provenance=provenance)
            asset_id, checksum, byte_size, returned_mime = self._asset_projection(
                asset,
                scope,
                expected_checksum=return_digest,
                expected_size=len(payload),
                mime_type=canonical_mime,
            )
            record = HandoffImportRecord(
                receipt_id=receipt.receipt_id,
                command_id=receipt.command_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or "",
                asset_id=asset_id,
                checksum=checksum,
                mime_type=returned_mime,
                byte_size=byte_size,
                idempotency_key=effective_idempotency_key,
                created_at=self.clock(),
            )
            # Store only after the sink accepted and returned a validated asset.
            self._imports[record.import_id] = record
            self._import_by_receipt[receipt.receipt_id] = (return_digest, record.import_id)
            return record.model_copy(deep=True)

    upload_return = import_return
    import_return_asset = import_return
    upload_return_asset = import_return

    def rollback(self, scope: ScopeContext, receipt_or_id: HandoffReceipt | str, *, now: datetime | None = None, idempotency_key: str | None = None) -> HandoffReceipt:
        """Rollback only the Asset imported by this handoff receipt.

        Source references, the command and the original immutable confirmation
        receipt are never deleted or rewritten.  A new immutable rollback
        receipt records the compensating action.
        """

        if not scope.can_write():
            raise ScopeViolation("rollback requires write permission")
        original = self._get_receipt(scope, receipt_or_id)
        if original.action != "confirm" or original.status != "confirmed":
            raise HandoffStateError("only a confirmed handoff can be rolled back")
        with self._lock:
            existing = self._import_by_receipt.get(original.receipt_id)
            if existing is None:
                raise HandoffStateError("handoff has no imported Asset to roll back")
            _, import_id = existing
            imported = self._imports.get(import_id)
            if imported is None:
                raise HandoffStateError("imported Asset record is missing")
            if imported.status == "rolled_back":
                for receipt in self._receipts.values():
                    if receipt.parent_receipt_id == original.receipt_id and receipt.action == "rollback":
                        if idempotency_key is not None and receipt.idempotency_key != idempotency_key:
                            raise IdempotencyConflict("handoff rollback idempotency key conflict")
                        return receipt.model_copy(deep=True)
            # Optional sink deletion is deliberately scoped to the exact Asset
            # created by this service.  A sink without delete still gets a durable
            # tombstone so restart/retrieval can hide the imported record.
            delete = getattr(self.asset_sink, "delete", None)
            if callable(delete):
                try:
                    delete(imported.asset_id, workspace_id=scope.workspace_id, project_id=scope.project_id)
                except TypeError:
                    delete(imported.asset_id)
            updated = imported.model_copy(update={"status": "rolled_back", "rolled_back_at": _utc(now or self.clock())})
            self._imports[imported.import_id] = updated
            rollback_receipt = HandoffReceipt(
                command_id=original.command_id,
                workspace_id=original.workspace_id,
                project_id=original.project_id,
                principal_id=original.principal_id,
                action="rollback",
                status="rolled_back",
                command_digest=original.command_digest,
                idempotency_key=idempotency_key or f"{original.idempotency_key}:rollback",
                source_checksums=original.source_checksums,
                imported_asset_id=imported.asset_id,
                parent_receipt_id=original.receipt_id,
                created_at=_utc(now or self.clock()),
            )
            self._receipts[rollback_receipt.receipt_id] = rollback_receipt
            return rollback_receipt.model_copy(deep=True)

    rollback_import = rollback

    def get_receipt(self, scope: ScopeContext, receipt_id: str) -> HandoffReceipt:
        return self._get_receipt(scope, receipt_id)

    def get_import(self, scope: ScopeContext, import_id: str) -> HandoffImportRecord:
        record = self._imports.get(import_id)
        if record is None or record.workspace_id != scope.workspace_id or record.project_id != scope.project_id:
            raise HandoffNotFound("imported Asset is not available in the current scope")
        receipt = self._receipts.get(record.receipt_id)
        if receipt is None:
            raise HandoffNotFound("imported Asset is not available in the current scope")
        # Reload the immutable receipt lineage on every retrieval.  This is
        # the read-after-import path used by API adapters after a transaction
        # commit; it also prevents a forged/imported row from being exposed
        # when its command, scope or receipt linkage has drifted.
        if (
            receipt.action != "confirm"
            or receipt.status != "confirmed"
            or record.command_id != receipt.command_id
            or record.workspace_id != receipt.workspace_id
            or record.project_id != receipt.project_id
        ):
            raise HandoffNotFound("imported Asset lineage is invalid")
        # Reuse receipt's principal check so a same-workspace/project viewer
        # cannot enumerate another principal's returned Asset lineage.
        self._get_receipt(scope, receipt.receipt_id)
        return record.model_copy(deep=True)

    def export_state(self) -> dict[str, Any]:
        """Return a JSON-safe restart snapshot; no source bytes are included."""

        state = HandoffState(
            receipts=tuple(self._receipts.values()),
            imports=tuple(self._imports.values()),
            idempotency=tuple(
                ("|".join(key), digest, receipt_id)
                for key, (digest, receipt_id) in self._receipt_by_idempotency.items()
            ),
        )
        payload = state.model_dump(mode="json")
        # ``idempotency_key`` is an internal return-upload guard and is
        # excluded from the public import DTO.  Keep it in the private restart
        # snapshot so a fresh process still rejects a different key for the
        # same confirmed receipt.
        for item, record in zip(payload.get("imports", ()), self._imports.values()):
            if isinstance(item, dict) and record.idempotency_key:
                item["idempotency_key"] = record.idempotency_key
        return copy.deepcopy(payload)

    snapshot = export_state

    def serialize_state(self) -> str:
        return json.dumps(self.export_state(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def restore_state(self, state: Mapping[str, Any] | str) -> None:
        """Replace fake state after restart while retaining resolver/sink."""

        payload = json.loads(state) if isinstance(state, str) else copy.deepcopy(dict(state))
        parsed = HandoffState.model_validate(payload)
        if parsed.schema_version != "1.0":
            raise HandoffError("unsupported handoff restart snapshot version")
        receipts = {receipt.receipt_id: receipt for receipt in parsed.receipts}
        imports = {record.import_id: record for record in parsed.imports}
        if len(receipts) != len(parsed.receipts) or len(imports) != len(parsed.imports):
            raise HandoffError("duplicate handoff rows in restart snapshot")
        for record in imports.values():
            receipt = receipts.get(record.receipt_id)
            if (
                receipt is None
                or receipt.action != "confirm"
                or receipt.status != "confirmed"
                or record.command_id != receipt.command_id
                or record.workspace_id != receipt.workspace_id
                or record.project_id != receipt.project_id
            ):
                raise HandoffError("invalid handoff import receipt linkage")
        receipt_index: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        for encoded_key, digest, receipt_id in parsed.idempotency:
            parts = encoded_key.split("|", 3)
            if len(parts) != 4 or receipt_id not in receipts or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise HandoffError("invalid handoff restart idempotency index")
            receipt = receipts[receipt_id]
            if (
                parts[0] != receipt.principal_id
                or parts[1] != receipt.workspace_id
                or parts[2] != receipt.project_id
                or parts[3] != receipt.idempotency_key
                or digest != receipt.command_digest
            ):
                raise HandoffError("handoff idempotency index does not match receipt")
            if (parts[0], parts[1], parts[2], parts[3]) in receipt_index:
                raise HandoffError("duplicate handoff idempotency index")
            receipt_index[(parts[0], parts[1], parts[2], parts[3])] = (digest, receipt_id)
        self._receipts = receipts
        self._imports = imports
        self._receipt_by_idempotency = receipt_index
        # The returned bytes are never persisted, but the CAS checksum is the
        # idempotency digest for a return upload.  Reconstructing this index
        # lets a retry after process restart return the existing immutable
        # record rather than ingesting a duplicate Asset.
        self._import_by_receipt = {
            record.receipt_id: (record.checksum, record.import_id)
            for record in imports.values()
        }

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any] | str,
        source_resolver: SourceResolver,
        asset_sink: ReturnAssetSink | None = None,
        *,
        clock: Callable[[], datetime] | None = None,
        max_return_bytes: int = 2 * 1024 * 1024 * 1024,
        predecode: Callable[..., Any] | None = None,
    ) -> "HandoffService":
        service = cls(source_resolver, asset_sink, clock=clock, max_return_bytes=max_return_bytes, predecode=predecode)
        service.restore_state(state)
        return service


__all__ = [
    "HandoffChecksumMismatch",
    "HandoffError",
    "HandoffExpired",
    "HandoffImportRecord",
    "HandoffNotFound",
    "HandoffPreview",
    "HandoffRawGraphRejected",
    "HandoffReceipt",
    "HandoffService",
    "HandoffState",
    "HandoffStateError",
    "ResolvedSource",
    "ReturnAssetSink",
    "SourceResolver",
]
