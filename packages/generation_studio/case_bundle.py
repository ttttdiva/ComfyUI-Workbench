"""Canonical Case Bundle export/import domain slice.

Case Bundles are the portable, metadata-first unit used by retrieval and
learning workflows.  This module intentionally does not know about HTTP,
PostgreSQL, ComfyUI graphs, or external URLs.  It provides a deterministic
fake/reference implementation with explicit limits and callback boundaries:

``export`` -> canonical JSON/digest -> ``preview_import`` -> explicit
``confirm_import`` -> immutable receipt and imported-record lineage.

The service owns only records created by a confirmed import.  Rollback never
deletes or mutates the selected source references in an exported bundle.
Production adapters should persist the same frozen models and use a database
transaction behind :class:`CaseImportCallbacks`.
"""

from __future__ import annotations

import base64
import asyncio
import copy
import hashlib
import inspect
import json
import re
import threading
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain import (
    IdempotencyConflict,
    ScopeContext,
    ScopeViolation,
    SourceRef,
    SourceRefType,
    body_digest,
    opaque_id,
)
from .security import reject_secret_or_path


class CaseBundleError(ValueError):
    """Base class for expected Case Bundle failures."""


class CaseBundleNotFound(CaseBundleError):
    """A bundle/receipt/import record is not available in current scope."""


class CaseBundleExpired(CaseBundleError):
    """An import preview or bundle expiry has elapsed."""


class CaseBundleChecksumMismatch(CaseBundleError):
    """A source or embedded CAS byte checksum does not match its pin."""


class CaseBundleUnsafeInput(CaseBundleError):
    """Secret, path, raw graph, URL, or otherwise unsafe data was supplied."""


class CaseBundleLimitExceeded(CaseBundleError):
    """Entry/byte/depth limits prevent resource exhaustion."""


class CaseBundleStateError(CaseBundleError):
    """The requested operation is invalid for the current lifecycle state."""


class CaseBundleImportError(CaseBundleError):
    """An injected import callback failed atomically."""


class BundlePolicy(StrEnum):
    METADATA_ONLY = "metadata_only"
    CAS_BYTES = "cas_bytes"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise CaseBundleError("timestamp must include timezone")
    return value.astimezone(timezone.utc)


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


_RAW_GRAPH_KEYS = {
    "graph",
    "raw_graph",
    "comfy_graph",
    "workflow_graph",
    "node_graph",
    "nodes",
    "links",
}
_URL = re.compile(r"^https?://", re.I)


def _without_content_base64(value: Any) -> Any:
    """Copy a value while omitting binary transport leaves for path scans."""

    if isinstance(value, Mapping):
        return {
            key: _without_content_base64(child)
            for key, child in value.items()
            if str(key) != "content_base64"
        }
    if isinstance(value, (list, tuple, set)):
        return [_without_content_base64(child) for child in value]
    return value


def _reject_bundle_value(value: Any, path: str = "bundle", *, depth: int = 0, max_depth: int = 8) -> None:
    """Reject untrusted persisted values before canonicalization.

    ``reject_secret_or_path`` is the shared guard for credential-like keys,
    absolute/traversal paths and NULs.  Case Bundle additionally refuses raw
    Comfy graph fields and arbitrary HTTP URLs; providers must be represented
    by typed IDs/capabilities instead of replayable external locations.
    """

    if depth > max_depth:
        raise CaseBundleLimitExceeded(f"bundle nesting exceeds {max_depth} levels")
    if isinstance(value, Mapping):
        for key in value:
            text = str(key)
            if text.lower() in _RAW_GRAPH_KEYS:
                raise CaseBundleUnsafeInput(f"raw graph field is not allowed: {path}.{text}")
        # ``content_base64`` is an intentionally binary-safe transport field.
        # Its alphabet may begin with ``/`` (for example ``/wA=``), which the
        # generic path guard quite correctly rejects everywhere else.  Validate
        # canonical base64 and byte-size in CaseBundleEntry instead, then keep
        # this field out of the recursive secret/path heuristic.
        safe_mapping = _without_content_base64(value)
        try:
            reject_secret_or_path(safe_mapping, path)
        except ValueError as exc:
            raise CaseBundleUnsafeInput(str(exc)) from exc
        for key, child in value.items():
            if str(key) == "content_base64":
                continue
            _reject_bundle_value(child, f"{path}.{key}", depth=depth + 1, max_depth=max_depth)
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _reject_bundle_value(child, f"{path}[{index}]", depth=depth + 1, max_depth=max_depth)
    elif isinstance(value, str) and _URL.match(value.strip()):
        raise CaseBundleUnsafeInput(f"arbitrary external URL is not allowed: {path}")


def _json_copy(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _json_copy(value.model_dump(mode="json"))
    if isinstance(value, Mapping):
        return {str(key): _json_copy(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_copy(child) for child in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise CaseBundleError("value is not JSON serializable")


def _canonical_digest(value: Mapping[str, Any]) -> str:
    _reject_bundle_value(value)
    return body_digest(_json_copy(value))


def _call_compatible(callback: Callable[..., Any], *args: Any) -> Any:
    """Call a small fake callback using its declared positional arity."""

    try:
        signature = inspect.signature(callback)
        params = list(signature.parameters.values())
        positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        varargs = any(p.kind == p.VAR_POSITIONAL for p in params)
        if not varargs and len(positional) < len(args):
            return callback(*args[-len(positional) :] if positional else ())
    except (TypeError, ValueError):
        pass
    return callback(*args)


async def _maybe_await(value: Any) -> Any:
    """Await an optional asynchronous callback without changing fake APIs.

    Case Bundle is also used by synchronous fake/test callers.  Production
    CAS/Asset adapters, however, normally expose ``async`` transaction
    methods.  Keeping this tiny adapter here lets the async lifecycle reuse
    the exact same validation and idempotency rules as :meth:`confirm_import`
    while retaining the original synchronous surface for deterministic
    fixtures.
    """

    return await value if inspect.isawaitable(value) else value


class CaseBundleLimits(BaseModel):
    """Resource limits applied to both export and import paths."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_entries: int = Field(default=64, ge=1, le=10_000)
    max_total_bytes: int = Field(default=64 * 1024 * 1024, ge=1, le=2 * 1024 * 1024 * 1024)
    max_metadata_bytes: int = Field(default=4 * 1024 * 1024, ge=1)
    max_depth: int = Field(default=8, ge=1, le=64)


class CaseSource(BaseModel):
    """Resolver projection used to construct a portable bundle entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_ref: SourceRef
    workspace_id: str
    project_id: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    byte_size: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def safe_projection(self) -> "CaseSource":
        try:
            _reject_bundle_value(self.model_dump(mode="json"), "source")
        except CaseBundleError:
            raise
        return self


@runtime_checkable
class CaseSourceResolver(Protocol):
    """Resolve a typed immutable source inside a caller scope."""

    def __call__(self, scope: ScopeContext, source_ref: SourceRef) -> Any: ...


@runtime_checkable
class CasByteReader(Protocol):
    """Read source bytes only when the explicit ``cas_bytes`` policy allows."""

    def __call__(self, scope: ScopeContext, source_ref: SourceRef) -> bytes: ...


class CaseBundleEntry(BaseModel):
    """One typed source entry; optional content is canonical base64."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry_id: str = Field(default_factory=lambda: opaque_id("cbe"))
    source_ref: SourceRef
    metadata: dict[str, Any] = Field(default_factory=dict)
    byte_size: int | None = Field(default=None, ge=0)
    content_base64: str | None = None

    @field_validator("content_base64")
    @classmethod
    def valid_base64(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            base64.b64decode(value.encode("ascii"), validate=True)
        except (ValueError, UnicodeError) as exc:
            raise ValueError("content_base64 must be canonical base64") from exc
        return value

    @model_validator(mode="after")
    def safe_entry(self) -> "CaseBundleEntry":
        _reject_bundle_value(self.model_dump(mode="json"), "entry")
        if self.content_base64 is not None:
            decoded = base64.b64decode(self.content_base64.encode("ascii"), validate=True)
            if self.byte_size != len(decoded):
                raise CaseBundleError("entry byte_size does not match embedded bytes")
        return self


class CaseBundle(BaseModel):
    """Canonical export payload; bytes are never implicit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = Field(default="1.0", pattern=r"^1\.0$")
    compatibility: str = Field(default="generation-studio/case-bundle/1", min_length=1, max_length=128)
    bundle_id: str = Field(default_factory=lambda: opaque_id("bun"))
    workspace_id: str
    project_id: str
    principal_id: str
    policy: BundlePolicy
    idempotency_key: str = Field(min_length=8, max_length=256, pattern=r"^[A-Za-z0-9._:-]+$")
    entries: tuple[CaseBundleEntry, ...] = Field(min_length=1, max_length=10_000)
    created_at: datetime = Field(default_factory=_now)
    expires_at: datetime | None = None
    canonical_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def safe_bundle(self) -> "CaseBundle":
        _reject_bundle_value(self.model_dump(mode="json"), "bundle")
        if self.expires_at is not None and self.expires_at.tzinfo is None:
            raise CaseBundleError("expires_at must include timezone")
        keys = [(entry.source_ref.source_type, entry.source_ref.source_ref_version_id) for entry in self.entries]
        if len(keys) != len(set(keys)):
            raise CaseBundleError("duplicate source reference in Case Bundle")
        checksums = [entry.source_ref.checksum for entry in self.entries]
        if len(checksums) != len(set(checksums)):
            raise CaseBundleError("duplicate source checksum in Case Bundle")
        return self


class ScopeRemap(BaseModel):
    """Explicit source-to-target scope and local ID remap proposal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_workspace_id: str
    source_project_id: str
    source_principal_id: str
    target_workspace_id: str
    target_project_id: str
    target_principal_id: str
    id_map: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def safe_remap(self) -> "ScopeRemap":
        _reject_bundle_value(self.model_dump(mode="json"), "scope_remap")
        if len(self.id_map) != len(set(self.id_map)):
            raise CaseBundleError("duplicate source ID in scope remap")
        if len(set(self.id_map.values())) != len(self.id_map):
            raise CaseBundleError("scope remap targets must be unique")
        return self


class CaseImportEntry(BaseModel):
    """Entry delivered to import callbacks after the proposed remap."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_entry_id: str
    source_ref: SourceRef
    metadata: dict[str, Any] = Field(default_factory=dict)
    byte_size: int | None = Field(default=None, ge=0)
    content: bytes | None = None
    target_workspace_id: str
    target_project_id: str

    @model_validator(mode="after")
    def safe_import_entry(self) -> "CaseImportEntry":
        _reject_bundle_value(self.model_dump(exclude={"content"}, mode="json"), "import_entry")
        if self.content is not None:
            if self.byte_size != len(self.content):
                raise CaseBundleChecksumMismatch("import entry byte_size does not match embedded bytes")
            if _sha256(self.content) != self.source_ref.checksum:
                raise CaseBundleChecksumMismatch("embedded Case Bundle bytes do not match source checksum")
        return self


class CaseImportPreview(BaseModel):
    """Read-only import plan; no callback or service state is mutated."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preview_id: str = Field(default_factory=lambda: opaque_id("cip"))
    bundle_id: str
    bundle_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    target_workspace_id: str
    target_project_id: str
    target_principal_id: str
    remap: ScopeRemap
    entries: tuple[CaseImportEntry, ...] = Field(min_length=1, max_length=10_000)
    created_at: datetime = Field(default_factory=_now)
    expires_at: datetime | None = None


class CaseReceipt(BaseModel):
    """Immutable import/rollback receipt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    receipt_id: str = Field(default_factory=lambda: opaque_id("crec"))
    action: str = Field(pattern=r"^(confirm|rollback)$")
    status: str = Field(pattern=r"^(confirmed|rolled_back)$")
    bundle_id: str
    bundle_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    operation_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    idempotency_key: str
    workspace_id: str
    project_id: str
    principal_id: str
    imported_record_ids: tuple[str, ...] = ()
    parent_receipt_id: str | None = None
    created_at: datetime = Field(default_factory=_now)

    @field_validator("idempotency_key")
    @classmethod
    def safe_idempotency_key(cls, value: str) -> str:
        if "|" in value or "\x00" in value:
            raise ValueError("idempotency key contains an unsupported delimiter")
        return value


class ImportedCaseRecord(BaseModel):
    """Only records created by a confirmed import are rollback eligible."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    import_id: str = Field(default_factory=lambda: opaque_id("cimp"))
    receipt_id: str
    bundle_id: str
    source_entry_id: str
    asset_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    workspace_id: str
    project_id: str
    principal_id: str
    byte_size: int | None = Field(default=None, ge=0)
    status: str = Field(default="imported", pattern=r"^(imported|rolled_back)$")
    created_at: datetime = Field(default_factory=_now)
    rolled_back_at: datetime | None = None

    @field_validator("asset_id")
    @classmethod
    def asset_id_is_typed(cls, value: str) -> str:
        if not value.startswith("ast_"):
            raise ValueError("imported Case Bundle records must point to an Asset")
        return value


class CaseBundleState(BaseModel):
    """JSON-safe restart snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: str = "1.0"
    receipts: tuple[CaseReceipt, ...] = ()
    imports: tuple[ImportedCaseRecord, ...] = ()
    idempotency: tuple[tuple[str, str, str], ...] = ()


@runtime_checkable
class CaseImportCallbacks(Protocol):
    """Atomic persistence boundary for production adapters/fakes.

    ``begin`` returns a transaction token.  ``import_entry`` is called for
    every entry, ``commit`` makes all rows visible, and ``abort`` must undo any
    provisional rows.  ``rollback_record`` is invoked only for records that
    this service previously accepted from this callback set.
    """

    def begin(self, scope: ScopeContext, preview: CaseImportPreview) -> Any: ...

    def import_entry(self, transaction: Any, entry: CaseImportEntry) -> Any: ...

    def commit(self, transaction: Any) -> None: ...

    def abort(self, transaction: Any) -> None: ...

    def rollback_record(self, scope: ScopeContext, record: ImportedCaseRecord) -> None: ...


def _normalise_source(value: Any, ref: SourceRef) -> CaseSource:
    if isinstance(value, CaseSource):
        return value
    if isinstance(value, Mapping):
        data = dict(value)
        data.setdefault("source_ref", ref)
        return CaseSource.model_validate(data)
    if hasattr(value, "asset_id") and hasattr(value, "workspace_id"):
        return CaseSource(
            source_ref=ref,
            workspace_id=str(value.workspace_id),
            project_id=str(value.project_id),
            metadata=dict(getattr(value, "metadata", {}) or {}),
            byte_size=getattr(value, "byte_size", None),
        )
    raise CaseBundleNotFound("source resolver returned no typed source projection")


def _remap_ref(ref: SourceRef, id_map: Mapping[str, str]) -> SourceRef:
    replacement = id_map.get(ref.source_ref_version_id)
    if replacement is None:
        return ref
    expected_prefix = {
        SourceRefType.ASSET: "ast_",
        SourceRefType.OUTPUT_VERSION: "outv_",
        SourceRefType.IDENTITY_VERSION: "idv_",
        SourceRefType.PATTERN_VERSION: "ptv_",
    }.get(ref.source_type)
    if not isinstance(replacement, str) or expected_prefix is None or not replacement.startswith(expected_prefix):
        raise CaseBundleUnsafeInput("scope remap target must be an opaque typed ID")
    return ref.model_copy(update={"source_ref_version_id": replacement})


def _operation_entries_payload(
    entries: Sequence[Any],
    id_map: Mapping[str, str] | None = None,
    *,
    target: ScopeContext | None = None,
) -> list[dict[str, Any]]:
    """Canonical mutable-preview projection included in the operation digest."""

    result: list[dict[str, Any]] = []
    for entry in entries:
        source_ref = entry.source_ref
        if id_map:
            source_ref = _remap_ref(source_ref, id_map)
        if isinstance(entry, CaseBundleEntry):
            content_base64 = entry.content_base64
            byte_size = entry.byte_size
            entry_id = entry.entry_id
        else:
            content_base64 = base64.b64encode(entry.content).decode("ascii") if entry.content is not None else None
            byte_size = entry.byte_size
            entry_id = entry.source_entry_id
        target_workspace_id = getattr(entry, "target_workspace_id", None) or (target.workspace_id if target is not None else None)
        target_project_id = getattr(entry, "target_project_id", None) or (target.project_id if target is not None else None)
        result.append(
            {
                "source_entry_id": entry_id,
                "source_ref": source_ref.model_dump(mode="json", exclude_none=True),
                "metadata": entry.metadata,
                "byte_size": byte_size,
                "content_base64": content_base64,
                # Bind each proposed entry to the exact target scope.  The
                # operation-level target fields below remain for principal
                # binding; these per-entry values prevent a callback adapter
                # from silently retargeting one row.
                "target_workspace_id": target_workspace_id,
                "target_project_id": target_project_id,
            }
        )
    return result


def _operation_digest(bundle: CaseBundle, remap: ScopeRemap, target: ScopeContext) -> str:
    value = {
        "bundle_digest": bundle.canonical_digest,
        "target_workspace_id": target.workspace_id,
        "target_project_id": target.project_id,
        "target_principal_id": target.principal_id,
        "policy": bundle.policy.value,
        "id_map": dict(sorted(remap.id_map.items())),
        "entries": _operation_entries_payload(bundle.entries, remap.id_map, target=target),
    }
    return _canonical_digest(value)


def _preview_policy(preview: CaseImportPreview) -> str:
    """Infer the validated bundle policy from the preview's typed entries.

    ``CaseImportPreview`` intentionally remains a compact wire DTO and does
    not duplicate the source bundle's policy field.  A CAS-bytes preview has
    bytes for every entry; a metadata-only preview has none.  The invariant is
    checked before this helper is used for a digest, so this inference is
    deterministic across API serialization and process restart.
    """

    has_content = [entry.content is not None for entry in preview.entries]
    if any(has_content) and not all(has_content):
        raise CaseBundleUnsafeInput("import preview mixes metadata-only and CAS-byte entries")
    return BundlePolicy.CAS_BYTES.value if all(has_content) else BundlePolicy.METADATA_ONLY.value


class CaseBundleService:
    """In-memory Case Bundle export/import reference implementation."""

    def __init__(
        self,
        source_resolver: CaseSourceResolver,
        *,
        cas_reader: CasByteReader | None = None,
        callbacks: CaseImportCallbacks | None = None,
        limits: CaseBundleLimits | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.source_resolver = source_resolver
        self.cas_reader = cas_reader
        self.callbacks = callbacks
        self.limits = limits or CaseBundleLimits()
        self.clock = clock or _now
        self._receipts: dict[str, CaseReceipt] = {}
        self._imports: dict[str, ImportedCaseRecord] = {}
        # Import previews are immutable server snapshots.  Confirm never
        # trusts a browser-reconstructed preview, even when an attacker
        # recomputes the public operation digest over forged bytes.
        self._previews: dict[str, CaseImportPreview] = {}
        self._idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        self._rollback_by_receipt: dict[str, str] = {}
        # Async confirmations may run concurrently in one API process.  Keep
        # one lock per scoped operation key so a loser observes the durable
        # winner before it opens a CAS/Asset transaction of its own.
        self._async_confirm_locks: dict[tuple[str, str, str, str], asyncio.Lock] = {}
        self._async_confirm_locks_guard = threading.Lock()
        self._lock = threading.RLock()

    @property
    def receipts(self) -> tuple[CaseReceipt, ...]:
        return tuple(item.model_copy(deep=True) for item in self._receipts.values())

    @property
    def imports(self) -> tuple[ImportedCaseRecord, ...]:
        return tuple(item.model_copy(deep=True) for item in self._imports.values())

    def _check_scope(self, scope: ScopeContext, workspace_id: str, project_id: str, principal_id: str | None = None, *, write: bool = False) -> None:
        if scope.workspace_id != workspace_id or scope.project_id != project_id:
            raise ScopeViolation("Case Bundle is outside current workspace/project scope")
        if principal_id is not None and scope.principal_id != principal_id and not scope.can_admin():
            raise ScopeViolation("Case Bundle is outside current principal scope")
        if write and not scope.can_write():
            raise ScopeViolation("Case Bundle write permission is required")

    def _check_expiry(self, expires_at: datetime | None, now: datetime | None = None) -> None:
        if expires_at is not None and _utc(expires_at) <= _utc(now or self.clock()):
            raise CaseBundleExpired("Case Bundle or preview has expired")

    def _check_limits(self, value: Any, *, entries: int | None = None, total_bytes: int = 0) -> None:
        if entries is not None and entries > self.limits.max_entries:
            raise CaseBundleLimitExceeded("Case Bundle entry count exceeds limit")
        def metadata_only(child: Any) -> Any:
            if isinstance(child, Mapping):
                return {str(key): metadata_only(value) for key, value in child.items() if str(key) not in {"content_base64", "content"}}
            if isinstance(child, (tuple, list)):
                return [metadata_only(item) for item in child]
            return child

        try:
            encoded = json.dumps(_json_copy(metadata_only(value)), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise CaseBundleError("Case Bundle is not canonical JSON") from exc
        if len(encoded) > self.limits.max_metadata_bytes:
            raise CaseBundleLimitExceeded("Case Bundle metadata exceeds limit")
        if total_bytes > self.limits.max_total_bytes:
            raise CaseBundleLimitExceeded("Case Bundle bytes exceed limit")
        _reject_bundle_value(value, max_depth=self.limits.max_depth)

    def _resolve(self, scope: ScopeContext, ref: SourceRef) -> CaseSource:
        resolver = self.source_resolver
        if resolver is None:
            raise CaseBundleNotFound("Case Bundle source resolver is not configured")
        try:
            result = _call_compatible(resolver, scope, ref)
        except CaseBundleError:
            raise
        except (TypeError, ValueError) as exc:
            raise CaseBundleUnsafeInput("source resolver returned unsafe metadata") from exc
        if result is None:
            raise CaseBundleNotFound(f"source is not available: {ref.source_ref_version_id}")
        try:
            source = _normalise_source(result, ref)
        except CaseBundleError:
            raise
        except (TypeError, ValueError) as exc:
            # Resolver/provider projections are untrusted at this boundary;
            # surface malformed secret/path/graph metadata as a typed bundle
            # rejection rather than leaking a provider ValidationError.
            raise CaseBundleUnsafeInput("source resolver returned unsafe metadata") from exc
        if source.workspace_id != scope.workspace_id or source.project_id != scope.project_id:
            raise ScopeViolation("selected source is outside current scope")
        if source.source_ref.source_type != ref.source_type or source.source_ref.source_ref_version_id != ref.source_ref_version_id:
            raise CaseBundleChecksumMismatch("source resolver returned a different typed reference")
        if source.source_ref.checksum != ref.checksum:
            raise CaseBundleChecksumMismatch("source checksum pin is stale")
        return source

    def export(
        self,
        scope: ScopeContext,
        source_refs: Sequence[SourceRef],
        *,
        policy: BundlePolicy | str = BundlePolicy.METADATA_ONLY,
        idempotency_key: str = "case-export-001",
        compatibility: str = "generation-studio/case-bundle/1",
        expires_at: datetime | None = None,
        now: datetime | None = None,
    ) -> CaseBundle:
        """Export selected typed references without mutating service state."""

        if not scope.can_write():
            raise ScopeViolation("Case Bundle export requires write permission")
        try:
            selected_policy = BundlePolicy(policy)
        except ValueError as exc:
            raise CaseBundleError("unsupported Case Bundle policy") from exc
        self._check_expiry(expires_at, now)
        refs = tuple(source_refs)
        if not refs:
            raise CaseBundleError("at least one typed source reference is required")
        if len(refs) > self.limits.max_entries:
            raise CaseBundleLimitExceeded("Case Bundle entry count exceeds limit")
        keys = [(ref.source_type, ref.source_ref_version_id) for ref in refs]
        if len(keys) != len(set(keys)):
            raise CaseBundleError("duplicate source reference")
        checksums = [ref.checksum for ref in refs]
        if len(checksums) != len(set(checksums)):
            raise CaseBundleError("duplicate source checksum")
        entries: list[CaseBundleEntry] = []
        total_bytes = 0
        for ref in refs:
            source = self._resolve(scope, ref)
            content_base64: str | None = None
            byte_size = source.byte_size
            if selected_policy is BundlePolicy.CAS_BYTES:
                if self.cas_reader is None:
                    raise CaseBundleStateError("cas_bytes policy requires an injected CAS reader")
                try:
                    raw = bytes(_call_compatible(self.cas_reader, scope, ref))
                except (TypeError, ValueError) as exc:
                    raise CaseBundleError("CAS reader must return bytes") from exc
                if _sha256(raw) != ref.checksum:
                    raise CaseBundleChecksumMismatch("CAS bytes do not match source checksum")
                byte_size = len(raw)
                total_bytes += len(raw)
                content_base64 = base64.b64encode(raw).decode("ascii")
            elif byte_size is not None:
                total_bytes += byte_size
            entries.append(CaseBundleEntry(source_ref=ref, metadata=copy.deepcopy(source.metadata), byte_size=byte_size, content_base64=content_base64))
        draft = {
            "schema_version": "1.0",
            "compatibility": compatibility,
            "bundle_id": opaque_id("bun"),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id or "",
            "principal_id": scope.principal_id,
            "policy": selected_policy.value,
            "idempotency_key": idempotency_key,
            "entries": [entry.model_dump(mode="json", exclude_none=True) for entry in entries],
            "created_at": _utc(now or self.clock()).isoformat(),
            "expires_at": _utc(expires_at).isoformat() if expires_at else None,
        }
        self._check_limits(draft, entries=len(entries), total_bytes=total_bytes)
        # Let Pydantic produce the same JSON datetime/enum representation
        # used by import validation before hashing.  Hashing the pre-model
        # Python dict directly would encode ``+00:00`` while Pydantic emits
        # ``Z`` in JSON mode, causing a false stale-digest rejection.
        draft_model = CaseBundle(**draft, canonical_digest="0" * 64)
        digest = _canonical_digest(draft_model.model_dump(mode="json", exclude={"canonical_digest"}, exclude_none=True))
        return draft_model.model_copy(update={"canonical_digest": digest})

    export_bundle = export

    def _validate_bundle(self, bundle: CaseBundle, *, now: datetime | None = None) -> None:
        self._check_expiry(bundle.expires_at, now)
        payload = bundle.model_dump(mode="json", exclude={"canonical_digest"}, exclude_none=True)
        expected = _canonical_digest(payload)
        if expected != bundle.canonical_digest:
            raise CaseBundleChecksumMismatch("Case Bundle canonical digest is invalid")
        total = 0
        for entry in bundle.entries:
            if entry.content_base64 is not None:
                total += len(base64.b64decode(entry.content_base64.encode("ascii"), validate=True))
            elif entry.byte_size:
                total += entry.byte_size
        self._check_limits(payload, entries=len(bundle.entries), total_bytes=total)
        if bundle.policy is BundlePolicy.METADATA_ONLY and any(entry.content_base64 is not None for entry in bundle.entries):
            raise CaseBundleUnsafeInput("metadata_only bundle cannot contain CAS bytes")
        if bundle.policy is BundlePolicy.CAS_BYTES and any(entry.content_base64 is None for entry in bundle.entries):
            raise CaseBundleError("cas_bytes bundle must contain bytes for every entry")

    def preview_import(
        self,
        scope: ScopeContext,
        bundle: CaseBundle,
        *,
        remap: ScopeRemap | Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> CaseImportPreview:
        """Validate a bundle and return a scope-remapped, read-only import plan."""

        # Preview is read-only and may be shown to a viewer.  Confirm/rollback
        # below enforce ``scope.can_write()`` before any state mutation.
        self._validate_bundle(bundle, now=now)
        if remap is None:
            if bundle.workspace_id != scope.workspace_id or bundle.project_id != scope.project_id or bundle.principal_id != scope.principal_id:
                raise ScopeViolation("cross-scope import requires an explicit ScopeRemap preview")
            remap_model = ScopeRemap(
                source_workspace_id=bundle.workspace_id,
                source_project_id=bundle.project_id,
                source_principal_id=bundle.principal_id,
                target_workspace_id=scope.workspace_id,
                target_project_id=scope.project_id or "",
                target_principal_id=scope.principal_id,
            )
        else:
            remap_model = remap if isinstance(remap, ScopeRemap) else ScopeRemap.model_validate(remap)
        if remap_model.source_workspace_id != bundle.workspace_id or remap_model.source_project_id != bundle.project_id or remap_model.source_principal_id != bundle.principal_id:
            raise ScopeViolation("scope remap source does not match exported Case Bundle")
        if remap_model.target_workspace_id != scope.workspace_id or remap_model.target_project_id != scope.project_id or remap_model.target_principal_id != scope.principal_id:
            raise ScopeViolation("scope remap target does not match current scope")
        # A remap may only address references that are actually present in the
        # immutable bundle.  This prevents an attacker from smuggling an
        # unrelated foreign ID through a seemingly valid import operation.
        source_types = {
            entry.source_ref.source_ref_version_id: entry.source_ref.source_type
            for entry in bundle.entries
        }
        unknown_map_keys = set(remap_model.id_map) - set(source_types)
        if unknown_map_keys:
            raise CaseBundleUnsafeInput("scope remap contains an ID not present in the bundle")
        for source_id, target_id in remap_model.id_map.items():
            source_type = source_types[source_id]
            expected_prefix = {
                SourceRefType.ASSET: "ast_",
                SourceRefType.OUTPUT_VERSION: "outv_",
                SourceRefType.IDENTITY_VERSION: "idv_",
                SourceRefType.PATTERN_VERSION: "ptv_",
            }[source_type]
            if not isinstance(target_id, str) or not target_id.startswith(expected_prefix):
                raise CaseBundleUnsafeInput("scope remap target must preserve source reference type")
        entries: list[CaseImportEntry] = []
        for entry in bundle.entries:
            content = base64.b64decode(entry.content_base64.encode("ascii"), validate=True) if entry.content_base64 is not None else None
            entries.append(
                CaseImportEntry(
                    source_entry_id=entry.entry_id,
                    source_ref=_remap_ref(entry.source_ref, remap_model.id_map),
                    metadata=copy.deepcopy(entry.metadata),
                    byte_size=entry.byte_size,
                    content=content,
                    target_workspace_id=scope.workspace_id,
                    target_project_id=scope.project_id or "",
                )
            )
        operation_digest = _operation_digest(bundle, remap_model, scope)
        preview = CaseImportPreview(
            bundle_id=bundle.bundle_id,
            bundle_digest=bundle.canonical_digest,
            operation_digest=operation_digest,
            target_workspace_id=scope.workspace_id,
            target_project_id=scope.project_id or "",
            target_principal_id=scope.principal_id,
            remap=remap_model,
            entries=tuple(entries),
            created_at=_utc(now or self.clock()),
            expires_at=bundle.expires_at,
        )
        with self._lock:
            self._previews[preview.preview_id] = preview
        return preview

    import_preview = preview_import

    def _validate_import_preview(self, scope: ScopeContext, preview: CaseImportPreview) -> None:
        """Revalidate all mutable preview fields before callback invocation.

        The preview is a browser-visible DTO and may have been serialized,
        edited, or replayed after a process restart.  Every entry target,
        embedded byte/checksum/size and resource limit is checked immediately
        before ``begin``/``import_entry`` so no untrusted callback sees an
        invalid row.
        """

        if preview.target_workspace_id != scope.workspace_id or preview.target_project_id != scope.project_id:
            raise ScopeViolation("import preview target scope is stale")
        if preview.target_principal_id != scope.principal_id:
            raise ScopeViolation("import preview target principal is stale")
        if len(preview.entries) > self.limits.max_entries:
            raise CaseBundleLimitExceeded("Case Bundle entry count exceeds limit")
        total_bytes = 0
        for entry in preview.entries:
            if entry.target_workspace_id != scope.workspace_id or entry.target_project_id != scope.project_id:
                raise ScopeViolation("import entry target scope is outside current scope")
            if entry.content is not None:
                if entry.byte_size != len(entry.content):
                    raise CaseBundleChecksumMismatch("import entry byte_size does not match embedded bytes")
                if _sha256(entry.content) != entry.source_ref.checksum:
                    raise CaseBundleChecksumMismatch("embedded Case Bundle bytes do not match source checksum")
                total_bytes += len(entry.content)
            elif entry.byte_size is not None:
                total_bytes += entry.byte_size
        payload = {"entries": _operation_entries_payload(preview.entries, None, target=scope)}
        self._check_limits(payload, entries=len(preview.entries), total_bytes=total_bytes)
        policy = _preview_policy(preview)
        if policy == BundlePolicy.CAS_BYTES.value and any(entry.content is None for entry in preview.entries):
            raise CaseBundleError("cas_bytes import preview must contain bytes for every entry")
        if policy == BundlePolicy.METADATA_ONLY.value and any(entry.content is not None for entry in preview.entries):
            raise CaseBundleUnsafeInput("metadata_only import preview cannot contain CAS bytes")

    def _existing_idempotency(self, scope: ScopeContext, preview: CaseImportPreview, *, idempotency_key: str) -> CaseReceipt | None:
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        existing = self._idempotency.get(key)
        if existing is None:
            return None
        old_digest, receipt_id = existing
        if old_digest != preview.operation_digest:
            raise IdempotencyConflict("Case Bundle idempotency key was reused with a different operation")
        receipt = self._receipts.get(receipt_id)
        if receipt is None:
            raise CaseBundleStateError("Case Bundle idempotency index points to missing receipt")
        return receipt.model_copy(deep=True)

    def _async_confirm_lock(self, scope: ScopeContext, idempotency_key: str) -> asyncio.Lock:
        key = (scope.principal_id, scope.workspace_id, scope.project_id or "", idempotency_key)
        with self._async_confirm_locks_guard:
            lock = self._async_confirm_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._async_confirm_locks[key] = lock
            return lock

    def _normalise_imported(self, value: Any, preview: CaseImportPreview, entry: CaseImportEntry, receipt_id: str) -> ImportedCaseRecord:
        expected_size = len(entry.content) if entry.content is not None else None

        def validate(record: ImportedCaseRecord) -> ImportedCaseRecord:
            # Callback output is untrusted even though it is typed: a stale
            # transaction must not attach an Asset to another bundle/receipt or
            # principal.  Keep the imported lineage exactly equal to this
            # confirmed operation.
            if (
                record.receipt_id != receipt_id
                or record.bundle_id != preview.bundle_id
                or record.source_entry_id != entry.source_entry_id
                or record.checksum != entry.source_ref.checksum
                or record.workspace_id != preview.target_workspace_id
                or record.project_id != preview.target_project_id
                or record.principal_id != preview.target_principal_id
            ):
                raise CaseBundleChecksumMismatch("import callback returned a different immutable lineage")
            if record.status != "imported" or record.rolled_back_at is not None:
                raise CaseBundleStateError("import callback returned a non-imported record")
            if expected_size is not None and record.byte_size != expected_size:
                raise CaseBundleChecksumMismatch("import callback returned a different byte size")
            return record

        if isinstance(value, ImportedCaseRecord):
            return validate(value)
        if isinstance(value, Mapping):
            data = dict(value)
            data.setdefault("receipt_id", receipt_id)
            data.setdefault("bundle_id", preview.bundle_id)
            data.setdefault("source_entry_id", entry.source_entry_id)
            data.setdefault("asset_id", opaque_id("ast"))
            data.setdefault("checksum", entry.source_ref.checksum)
            data.setdefault("workspace_id", preview.target_workspace_id)
            data.setdefault("project_id", preview.target_project_id)
            data.setdefault("principal_id", preview.target_principal_id)
            data.setdefault("byte_size", len(entry.content) if entry.content is not None else None)
            record = ImportedCaseRecord.model_validate(data)
            return validate(record)
        if isinstance(value, str):
            return validate(ImportedCaseRecord(
                receipt_id=receipt_id,
                bundle_id=preview.bundle_id,
                source_entry_id=entry.source_entry_id,
                asset_id=value,
                checksum=entry.source_ref.checksum,
                workspace_id=preview.target_workspace_id,
                project_id=preview.target_project_id,
                principal_id=preview.target_principal_id,
                byte_size=expected_size,
            ))
        return validate(ImportedCaseRecord(
            receipt_id=receipt_id,
            bundle_id=preview.bundle_id,
            source_entry_id=entry.source_entry_id,
            asset_id=opaque_id("ast"),
            checksum=entry.source_ref.checksum,
            workspace_id=preview.target_workspace_id,
            project_id=preview.target_project_id,
            principal_id=preview.target_principal_id,
            byte_size=expected_size,
        ))

    def confirm_import(
        self,
        scope: ScopeContext,
        preview: CaseImportPreview,
        *,
        confirmed: bool = True,
        idempotency_key: str | None = None,
        now: datetime | None = None,
    ) -> CaseReceipt:
        """Atomically import all preview entries through injected callbacks."""

        if not confirmed:
            raise CaseBundleStateError("explicit confirmation is required")
        # Preserve the security taxonomy for a forged foreign target: scope
        # and entry ownership are checked before comparing the immutable
        # server snapshot, so callers never learn whether another tenant's
        # preview exists.
        self._check_scope(scope, preview.target_workspace_id, preview.target_project_id, preview.target_principal_id, write=True)
        self._check_expiry(preview.expires_at, now)
        self._validate_import_preview(scope, preview)
        with self._lock:
            persisted_preview = self._previews.get(preview.preview_id)
        if persisted_preview is None:
            raise CaseBundleStateError("import preview is not available for confirmation")
        if persisted_preview.model_dump(mode="python") != preview.model_dump(mode="python"):
            raise CaseBundleChecksumMismatch("import preview snapshot does not match the server preview")
        preview = persisted_preview
        self._check_scope(scope, preview.target_workspace_id, preview.target_project_id, preview.target_principal_id, write=True)
        self._check_expiry(preview.expires_at, now)
        # Validate the complete DTO before touching idempotency or invoking an
        # injected persistence callback.  This keeps malformed bytes/targets
        # from producing provisional rows.
        self._validate_import_preview(scope, preview)
        if _operation_digest_from_preview(preview, scope) != preview.operation_digest:
            raise CaseBundleChecksumMismatch("import preview operation digest is stale")
        key_text = idempotency_key or f"{preview.bundle_id}:{preview.operation_digest[:16]}"
        with self._lock:
            existing = self._existing_idempotency(scope, preview, idempotency_key=key_text)
            if existing is not None:
                return existing
            receipt = CaseReceipt(
                action="confirm",
                status="confirmed",
                bundle_id=preview.bundle_id,
                bundle_digest=preview.bundle_digest,
                operation_digest=preview.operation_digest,
                idempotency_key=key_text,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or "",
                principal_id=scope.principal_id,
                imported_record_ids=(),
                created_at=_utc(now or self.clock()),
            )
            transaction: Any = None
            provisional: list[ImportedCaseRecord] = []
            try:
                if self.callbacks is not None:
                    begin = getattr(self.callbacks, "begin", None)
                    transaction = _call_compatible(begin, scope, preview) if callable(begin) else None
                    import_entry = getattr(self.callbacks, "import_entry", None)
                    if not callable(import_entry):
                        raise CaseBundleImportError("Case import callbacks must implement import_entry")
                    for entry in preview.entries:
                        result = _call_compatible(import_entry, transaction, entry)
                        provisional.append(self._normalise_imported(result, preview, entry, receipt.receipt_id))
                    if len({record.import_id for record in provisional}) != len(provisional):
                        raise CaseBundleImportError("import callback returned duplicate import IDs")
                    commit = getattr(self.callbacks, "commit", None)
                    if not callable(commit):
                        raise CaseBundleImportError("Case import callbacks must implement commit")
                    _call_compatible(commit, transaction)
                else:
                    provisional = [self._normalise_imported(None, preview, entry, receipt.receipt_id) for entry in preview.entries]
                if len({record.import_id for record in provisional}) != len(provisional):
                    raise CaseBundleImportError("import generated duplicate import IDs")
            except Exception as exc:
                abort = getattr(self.callbacks, "abort", None) if self.callbacks is not None else None
                if callable(abort):
                    try:
                        _call_compatible(abort, transaction)
                    except Exception:
                        pass
                raise CaseBundleImportError("Case Bundle import was aborted atomically") from exc
            final_receipt = receipt.model_copy(update={"imported_record_ids": tuple(record.import_id for record in provisional)})
            for record in provisional:
                self._imports[record.import_id] = record
            self._receipts[final_receipt.receipt_id] = final_receipt
            self._idempotency[(scope.principal_id, scope.workspace_id, scope.project_id or "", key_text)] = (preview.operation_digest, final_receipt.receipt_id)
            return final_receipt.model_copy(deep=True)

    confirm = confirm_import
    confirm_preview = confirm_import

    async def confirm_import_async(
        self,
        scope: ScopeContext,
        preview: CaseImportPreview,
        *,
        confirmed: bool = True,
        idempotency_key: str | None = None,
        now: datetime | None = None,
    ) -> CaseReceipt:
        """Async counterpart of :meth:`confirm_import` for durable adapters.

        Production CAS/Asset callbacks are commonly asynchronous because they
        use an ``AsyncSession``.  The synchronous fake lifecycle above remains
        the reference contract; this method intentionally mirrors its
        validation, server-snapshot and idempotency checks byte-for-byte while
        awaiting callback methods at the transaction boundary.  No callback is
        invoked until the immutable preview has been revalidated.
        """

        if not confirmed:
            raise CaseBundleStateError("explicit confirmation is required")
        self._check_scope(scope, preview.target_workspace_id, preview.target_project_id, preview.target_principal_id, write=True)
        self._check_expiry(preview.expires_at, now)
        self._validate_import_preview(scope, preview)
        with self._lock:
            persisted_preview = self._previews.get(preview.preview_id)
        if persisted_preview is None:
            raise CaseBundleStateError("import preview is not available for confirmation")
        if persisted_preview.model_dump(mode="python") != preview.model_dump(mode="python"):
            raise CaseBundleChecksumMismatch("import preview snapshot does not match the server preview")
        preview = persisted_preview
        self._check_scope(scope, preview.target_workspace_id, preview.target_project_id, preview.target_principal_id, write=True)
        self._check_expiry(preview.expires_at, now)
        self._validate_import_preview(scope, preview)
        if _operation_digest_from_preview(preview, scope) != preview.operation_digest:
            raise CaseBundleChecksumMismatch("import preview operation digest is stale")
        key_text = idempotency_key or f"{preview.bundle_id}:{preview.operation_digest[:16]}"
        confirm_lock = self._async_confirm_lock(scope, key_text)
        await confirm_lock.acquire()
        try:
            with self._lock:
                existing = self._existing_idempotency(scope, preview, idempotency_key=key_text)
                if existing is not None:
                    return existing
                receipt = CaseReceipt(
                    action="confirm",
                    status="confirmed",
                    bundle_id=preview.bundle_id,
                    bundle_digest=preview.bundle_digest,
                    operation_digest=preview.operation_digest,
                    idempotency_key=key_text,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id or "",
                    principal_id=scope.principal_id,
                    imported_record_ids=(),
                    created_at=_utc(now or self.clock()),
                )
            transaction: Any = None
            provisional: list[ImportedCaseRecord] = []
            try:
                if self.callbacks is not None:
                    begin = getattr(self.callbacks, "begin", None)
                    transaction = await _maybe_await(_call_compatible(begin, scope, preview)) if callable(begin) else None
                    import_entry = getattr(self.callbacks, "import_entry", None)
                    if not callable(import_entry):
                        raise CaseBundleImportError("Case import callbacks must implement import_entry")
                    for entry in preview.entries:
                        result = await _maybe_await(_call_compatible(import_entry, transaction, entry))
                        provisional.append(self._normalise_imported(result, preview, entry, receipt.receipt_id))
                    if len({record.import_id for record in provisional}) != len(provisional):
                        raise CaseBundleImportError("import callback returned duplicate import IDs")
                    commit = getattr(self.callbacks, "commit", None)
                    if not callable(commit):
                        raise CaseBundleImportError("Case import callbacks must implement commit")
                    await _maybe_await(_call_compatible(commit, transaction))
                else:
                    provisional = [self._normalise_imported(None, preview, entry, receipt.receipt_id) for entry in preview.entries]
                if len({record.import_id for record in provisional}) != len(provisional):
                    raise CaseBundleImportError("import generated duplicate IDs")
            except Exception as exc:
                abort = getattr(self.callbacks, "abort", None) if self.callbacks is not None else None
                if callable(abort):
                    try:
                        await _maybe_await(_call_compatible(abort, transaction))
                    except Exception:
                        pass
                if isinstance(exc, CaseBundleImportError):
                    raise
                raise CaseBundleImportError("Case Bundle import was aborted atomically") from exc

            final_receipt = receipt.model_copy(update={"imported_record_ids": tuple(record.import_id for record in provisional)})
            with self._lock:
                # A concurrent confirmation may have committed while the durable
                # callback transaction was running.  The existing immutable
                # receipt wins; callers must never observe two receipts for one
                # operation key.
                existing = self._existing_idempotency(scope, preview, idempotency_key=key_text)
                if existing is not None:
                    return existing
                for record in provisional:
                    self._imports[record.import_id] = record
                self._receipts[final_receipt.receipt_id] = final_receipt
                self._idempotency[(scope.principal_id, scope.workspace_id, scope.project_id or "", key_text)] = (
                    preview.operation_digest,
                    final_receipt.receipt_id,
                )
                return final_receipt.model_copy(deep=True)
        finally:
            confirm_lock.release()

    confirm_async = confirm_import_async
    confirm_preview_async = confirm_import_async

    def rollback(self, scope: ScopeContext, receipt_or_id: CaseReceipt | str, *, now: datetime | None = None, idempotency_key: str | None = None) -> CaseReceipt:
        """Rollback only imported rows owned by a confirmed receipt."""

        receipt_id = receipt_or_id.receipt_id if isinstance(receipt_or_id, CaseReceipt) else receipt_or_id
        receipt = self._receipts.get(receipt_id)
        if receipt is None:
            raise CaseBundleNotFound("Case Bundle receipt not found")
        self._check_scope(scope, receipt.workspace_id, receipt.project_id, receipt.principal_id, write=True)
        if receipt.action != "confirm" or receipt.status != "confirmed":
            raise CaseBundleStateError("only a confirmed import can be rolled back")
        with self._lock:
            existing_rollback = self._rollback_by_receipt.get(receipt.receipt_id)
            if existing_rollback is not None:
                existing_receipt = self._receipts[existing_rollback]
                if idempotency_key is not None and existing_receipt.idempotency_key != idempotency_key:
                    raise IdempotencyConflict("Case Bundle rollback idempotency key conflict")
                return existing_receipt.model_copy(deep=True)
            imported = [self._imports.get(import_id) for import_id in receipt.imported_record_ids]
            if not imported or any(record is None for record in imported):
                raise CaseBundleStateError("confirmed Case Bundle has no imported records")
            records = [record for record in imported if record is not None]
            if any(record.status == "rolled_back" for record in records):
                raise CaseBundleStateError("imported record is already rolled back")
            rollback_callback = getattr(self.callbacks, "rollback_record", None) if self.callbacks is not None else None
            try:
                if callable(rollback_callback):
                    for record in records:
                        _call_compatible(rollback_callback, scope, record)
            except Exception as exc:
                raise CaseBundleImportError("Case Bundle rollback failed; imported records remain unchanged") from exc
            for record in records:
                self._imports[record.import_id] = record.model_copy(update={"status": "rolled_back", "rolled_back_at": _utc(now or self.clock())})
            rollback_receipt = CaseReceipt(
                action="rollback",
                status="rolled_back",
                bundle_id=receipt.bundle_id,
                bundle_digest=receipt.bundle_digest,
                operation_digest=receipt.operation_digest,
                idempotency_key=idempotency_key or f"{receipt.idempotency_key}:rollback",
                workspace_id=receipt.workspace_id,
                project_id=receipt.project_id,
                principal_id=receipt.principal_id,
                imported_record_ids=receipt.imported_record_ids,
                parent_receipt_id=receipt.receipt_id,
                created_at=_utc(now or self.clock()),
            )
            self._receipts[rollback_receipt.receipt_id] = rollback_receipt
            self._rollback_by_receipt[receipt.receipt_id] = rollback_receipt.receipt_id
            return rollback_receipt.model_copy(deep=True)

    rollback_import = rollback

    def get_receipt(self, scope: ScopeContext, receipt_id: str) -> CaseReceipt:
        receipt = self._receipts.get(receipt_id)
        if receipt is None:
            raise CaseBundleNotFound("Case Bundle receipt not found")
        self._check_scope(scope, receipt.workspace_id, receipt.project_id, receipt.principal_id)
        return receipt.model_copy(deep=True)

    def get_import(self, scope: ScopeContext, import_id: str) -> ImportedCaseRecord:
        record = self._imports.get(import_id)
        if record is None:
            raise CaseBundleNotFound("imported Case Bundle record not found")
        receipt = self._receipts.get(record.receipt_id)
        if receipt is None:
            raise CaseBundleNotFound("imported Case Bundle record not found")
        if (
            receipt.action != "confirm"
            or record.bundle_id != receipt.bundle_id
            or record.workspace_id != receipt.workspace_id
            or record.project_id != receipt.project_id
            or record.principal_id != receipt.principal_id
            or record.import_id not in receipt.imported_record_ids
        ):
            raise CaseBundleNotFound("imported Case Bundle lineage is invalid")
        self._check_scope(scope, receipt.workspace_id, receipt.project_id, receipt.principal_id)
        return record.model_copy(deep=True)

    def export_state(self) -> dict[str, Any]:
        state = CaseBundleState(
            receipts=tuple(self._receipts.values()),
            imports=tuple(self._imports.values()),
            idempotency=tuple(("|".join(key), digest, receipt_id) for key, (digest, receipt_id) in self._idempotency.items()),
        )
        return copy.deepcopy(state.model_dump(mode="json"))

    snapshot = export_state

    def serialize_state(self) -> str:
        return json.dumps(self.export_state(), ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    def restore_state(self, state: Mapping[str, Any] | str) -> None:
        payload = json.loads(state) if isinstance(state, str) else copy.deepcopy(dict(state))
        parsed = CaseBundleState.model_validate(payload)
        receipts = {item.receipt_id: item for item in parsed.receipts}
        imports = {item.import_id: item for item in parsed.imports}
        if len(receipts) != len(parsed.receipts) or len(imports) != len(parsed.imports):
            raise CaseBundleError("duplicate Case Bundle rows in restart snapshot")
        confirm_receipts = {receipt.receipt_id for receipt in receipts.values() if receipt.action == "confirm"}
        rollback_import_ids_by_parent: dict[str, set[str]] = {}
        imported_ids_by_receipt: dict[str, set[str]] = {}
        for record in imports.values():
            receipt = receipts.get(record.receipt_id)
            if receipt is None or (
                receipt.action != "confirm"
                or record.bundle_id != receipt.bundle_id
                or record.workspace_id != receipt.workspace_id
                or record.project_id != receipt.project_id
                or record.principal_id != receipt.principal_id
                or record.import_id not in receipt.imported_record_ids
            ):
                raise CaseBundleError("invalid Case Bundle import receipt linkage")
            imported_ids_by_receipt.setdefault(record.receipt_id, set()).add(record.import_id)
        for receipt in receipts.values():
            if receipt.action == "confirm":
                expected_ids = tuple(receipt.imported_record_ids)
                if len(set(expected_ids)) != len(expected_ids) or set(expected_ids) != imported_ids_by_receipt.get(receipt.receipt_id, set()):
                    raise CaseBundleError("Case Bundle receipt imported IDs are inconsistent")
            elif receipt.action == "rollback":
                parent = receipts.get(receipt.parent_receipt_id or "")
                if parent is None or parent.action != "confirm" or receipt.imported_record_ids != parent.imported_record_ids:
                    raise CaseBundleError("Case Bundle rollback receipt lineage is invalid")
                if parent.receipt_id in rollback_import_ids_by_parent:
                    raise CaseBundleError("duplicate Case Bundle rollback receipt")
                rollback_import_ids_by_parent[parent.receipt_id] = set(receipt.imported_record_ids)
        # A rolled-back import is a durable tombstone, not a best-effort
        # in-memory hint.  Require the compensating receipt and every sibling
        # import to be present in the same restart snapshot; otherwise a
        # process restart could expose a partially rolled-back Case Bundle as
        # an idempotent success.
        for record in imports.values():
            rollback_ids = rollback_import_ids_by_parent.get(record.receipt_id)
            if record.status == "rolled_back":
                if rollback_ids is None or record.import_id not in rollback_ids:
                    raise CaseBundleError("rolled-back Case Bundle import is missing its rollback receipt")
        for parent_receipt_id, rollback_ids in rollback_import_ids_by_parent.items():
            imported_ids = imported_ids_by_receipt.get(parent_receipt_id, set())
            if imported_ids != rollback_ids or any(
                imports[import_id].status != "rolled_back" for import_id in rollback_ids if import_id in imports
            ):
                raise CaseBundleError("Case Bundle rollback tombstones are incomplete")
        indexes: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        for encoded, digest, receipt_id in parsed.idempotency:
            parts = encoded.split("|", 3)
            if len(parts) != 4 or receipt_id not in receipts or receipt_id not in confirm_receipts:
                raise CaseBundleError("invalid Case Bundle restart idempotency index")
            receipt = receipts[receipt_id]
            key = (parts[0], parts[1], parts[2], parts[3])
            if key in indexes or (
                parts[0] != receipt.principal_id
                or parts[1] != receipt.workspace_id
                or parts[2] != receipt.project_id
                or parts[3] != receipt.idempotency_key
                or digest != receipt.operation_digest
            ):
                raise CaseBundleError("Case Bundle idempotency index does not match receipt")
            indexes[key] = (digest, receipt_id)
        if len(indexes) != len(confirm_receipts):
            raise CaseBundleError("Case Bundle restart snapshot is missing a receipt idempotency index")
        self._receipts = receipts
        self._imports = imports
        self._idempotency = indexes
        self._rollback_by_receipt = {
            receipt.parent_receipt_id: receipt.receipt_id
            for receipt in receipts.values()
            if receipt.action == "rollback" and receipt.parent_receipt_id is not None
        }

    @classmethod
    def from_state(
        cls,
        state: Mapping[str, Any] | str,
        source_resolver: CaseSourceResolver,
        *,
        cas_reader: CasByteReader | None = None,
        callbacks: CaseImportCallbacks | None = None,
        limits: CaseBundleLimits | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> "CaseBundleService":
        service = cls(source_resolver, cas_reader=cas_reader, callbacks=callbacks, limits=limits, clock=clock)
        service.restore_state(state)
        return service


def _operation_digest_from_preview(preview: CaseImportPreview, scope: ScopeContext) -> str:
    return _canonical_digest(
        {
            "bundle_digest": preview.bundle_digest,
            "target_workspace_id": scope.workspace_id,
            "target_project_id": scope.project_id,
            "target_principal_id": scope.principal_id,
            "policy": _preview_policy(preview),
            "id_map": dict(sorted(preview.remap.id_map.items())),
            # ``preview.entries`` already contain the remapped refs; applying
            # the source->target map a second time would make chained IDs
            # drift when one target happens to be another source key.
            "entries": _operation_entries_payload(preview.entries, None, target=scope),
        }
    )


__all__ = [
    "BundlePolicy",
    "CasByteReader",
    "CaseBundle",
    "CaseBundleChecksumMismatch",
    "CaseBundleEntry",
    "CaseBundleError",
    "CaseBundleExpired",
    "CaseBundleImportError",
    "CaseBundleLimitExceeded",
    "CaseBundleNotFound",
    "CaseBundleService",
    "CaseBundleState",
    "CaseBundleStateError",
    "CaseBundleUnsafeInput",
    "CaseImportCallbacks",
    "CaseImportEntry",
    "CaseImportPreview",
    "CaseSource",
    "CaseSourceResolver",
    "CaseReceipt",
    "ImportedCaseRecord",
    "ScopeRemap",
]
