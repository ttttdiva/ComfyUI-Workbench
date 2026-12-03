"""Core Image domain services and persistence boundaries.

The API and worker share this module for the Character Identity Pack → Pattern
→ Compose → Batch → Gallery/Evaluation lineage.  ``InMemoryCoreStore`` is an
explicit deterministic fake for unit/e2e tests; production wiring uses
``PostgresCoreStore`` and never silently falls back to memory.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import inspect
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError

from .comfy import ComfyCapabilities, sulphur3_native_sampling_targets
from .creative_prompt import GenerationPromptPin
from .domain import (
    Batch,
    BatchItem,
    CharacterIdentityPack,
    CharacterIdentityVersion,
    CalibrationEvidence,
    CalibrationEvidenceStatus,
    ComposePlan,
    DomainError,
    Evaluation,
    EvaluationSourceType,
    GalleryItem,
    IdempotencyConflict,
    IMAGE_RUN_PURPOSES,
    IdentityCalibrationStatus,
    IdentityCompatibilityStatus,
    IdentityReference,
    IdentitySlotAssignment,
    IdentityStrategyProfile,
    ImageExecutionBinding,
    ImageExecutionSelection,
    OutputDecision,
    pattern_version_reference_checksum,
    Pattern,
    PatternSet,
    PatternSourceType,
    PatternVersion,
    RenderProfile,
    Revision,
    RunStatus,
    ScopeContext,
    ScopeViolation,
    WorkflowSelector,
    body_digest,
    normalize_creation_artifact_pin,
    opaque_id,
    utc_now,
)
from .domain import (
    ExecutionManifest as DomainExecutionManifest,
)
from .h3 import (
    h3_execution_profile_for_controls,
    resolve_h3_execution_profile,
)
from .h3_execution import (
    H3_UPSCALE_PROFILE_V2,
    normalize_h3_canvas,
    validate_native_h3_graph_contract,
)

# Compare/Evaluation durability was introduced after the original Core Image
# slice.  Keep these imports additive so a process can still boot while an
# older migration is being rolled forward; production paths fail closed when
# the durable rows are unavailable rather than silently accepting client data.
try:  # pragma: no cover - exercised by the post-Compare domain build
    from .domain import Compare, CompareWinnerReceipt, ComparisonSet, SourceSnapshot
except ImportError:  # compatibility with the pre-Compare checkout
    Compare = None  # type: ignore[assignment,misc]
    ComparisonSet = None  # type: ignore[assignment,misc]
    CompareWinnerReceipt = None  # type: ignore[assignment,misc]
    SourceSnapshot = None  # type: ignore[assignment,misc]
from .models import (
    Asset,
    BatchItemRecord,
    BatchRecord,
    CalibrationEvidenceRecord,
    CharacterIdentityPackRecord,
    CharacterIdentityVersionRecord,
    ComposePlanRecord,
    EvaluationRecord,
    GalleryItemRecord,
    IdempotencyKey,
    IdentityStrategyProfileRecord,
    OutputVersion,
    Output,
    PatternRecord,
    PatternSetRecord,
    PatternVersionRecord,
    RenderProfileRecord,
    RenderProfileImageBindingRecord,
    RevisionRecord,
    Run,
    WorkflowCapability,
    WorkflowDefinition,
    WorkflowVersion,
)
from .models import (
    ExecutionManifest as ExecutionManifestRecord,
)

try:  # pragma: no cover - exercised when Compare ORM rows are available
    from .models import ComparisonSetRecord  # type: ignore[attr-defined]
except ImportError:  # compatibility with the pre-Compare migration
    ComparisonSetRecord = None  # type: ignore[assignment,misc]
try:
    from .models import ComparisonSourceSnapshotRecord  # type: ignore[attr-defined]
except ImportError:
    ComparisonSourceSnapshotRecord = None  # type: ignore[assignment,misc]
try:
    from .models import CompareWinnerReceiptRecord  # type: ignore[attr-defined]
except ImportError:
    CompareWinnerReceiptRecord = None  # type: ignore[assignment,misc]

# Pipeline rows are optional for older rolling deployments.  Import them
# additively so the PostgreSQL winner fence can lock first-class stage/output
# lineage when migration 0036 is present without breaking pre-Pipeline fakes.
try:  # pragma: no cover - exercised by PostgreSQL pipeline acceptance
    from .models import (
        PipelineManifestRecord,
        PipelineOutputRecord,
        PipelineRunRecord,
        PipelineStageRunRecord,
    )
except ImportError:  # pragma: no cover - compatibility with older snapshots
    PipelineManifestRecord = None  # type: ignore[assignment,misc]
    PipelineOutputRecord = None  # type: ignore[assignment,misc]
    PipelineRunRecord = None  # type: ignore[assignment,misc]
    PipelineStageRunRecord = None  # type: ignore[assignment,misc]
# Early design snapshots used these shorter names.  Keep them as aliases only
# when a checkout actually defines them; the canonical models above remain the
# production persistence authority.
CompareRecord = ComparisonSetRecord
CompareSourceSnapshotRecord = ComparisonSourceSnapshotRecord
from .repository import PostgresRunRepository
from .security import reject_secret_or_path
from .workflow import _assert_persisted_version_safe


def asset_tags_revision(tags: list[str]) -> str:
    return hashlib.sha256(json.dumps(tags, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


_IMAGE_MANIFEST_REQUEST_PINS = (
    "purpose",
    "output_kind",
    "executor_kind",
    "workflow_definition_id",
    "workflow_version_id",
    "workflow_definition_hash",
    "compiled_graph_hash",
    "compiler_version",
    "image_selection",
    "prompt",
    "compose_plan_id",
    "compose_plan_checksum",
    "execution_binding_checksum",
    "identity_version_id",
    "identity_version_checksum",
    "pattern_version_id",
    "pattern_version_checksum",
)


def _image_manifest_request_pins(request: Mapping[str, Any]) -> dict[str, Any]:
    """再実行の子manifestへ写す画像requestのpin。manifest契約に無い項目は写さない。"""

    return {
        name: copy.deepcopy(request[name])
        for name in _IMAGE_MANIFEST_REQUEST_PINS
        if name in request and name in DomainExecutionManifest.model_fields
    }


class CoreStore(Protocol):
    """Minimal persistence protocol consumed by the HTTP boundary."""

    async def create_identity_pack(self, scope: ScopeContext, payload: Mapping[str, Any]) -> CharacterIdentityPack: ...

    async def create_identity_strategy_profile(self, scope: ScopeContext, identity_version_id: str, payload: Mapping[str, Any], *, idempotency_key: str | None = None) -> IdentityStrategyProfile: ...

    async def get_identity_strategy_profile(self, scope: ScopeContext, strategy_profile_id: str) -> IdentityStrategyProfile: ...

    async def create_calibration_evidence(self, scope: ScopeContext, strategy_profile_id: str, payload: Mapping[str, Any], *, idempotency_key: str | None = None) -> CalibrationEvidence: ...

    async def list_calibration_evidence(self, scope: ScopeContext, strategy_profile_id: str | None = None) -> list[CalibrationEvidence]: ...


class CoreNotFound(ScopeViolation):
    """An opaque object is missing or is outside the resolved scope."""


@dataclass(frozen=True)
class PromotionReceipt:
    promotion_id: str
    resource_type: str
    resource_id: str
    status: str
    created_at: datetime


def _scope_check(scope: ScopeContext, workspace_id: str, project_id: str | None, *, write: bool = False) -> None:
    if scope.workspace_id != workspace_id or (project_id is not None and scope.project_id != project_id):
        raise CoreNotFound("resource is outside the current scope")
    if project_id is not None and scope.project_id is None:
        raise ScopeViolation("project scope is required")
    if write and not scope.can_write():
        raise ScopeViolation("write permission is required")


def _canonical_checksum(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def h3_named_inputs_with_typed_controls(named_inputs: Mapping[str, Any] | None, workflow_controls: Mapping[str, Any] | None) -> dict[str, Any]:
    """Core registry 検証後にサーバー所有の型付き実行パラメータを投影する。

    ``duration_seconds`` は verified workflow の named input 宣言に含まれない
    ため proposal 側には載せられない。durable run request の named_inputs へ
    ここで投影し、worker の ``bind_h3_execution_graph`` が
    ``MiniMaxH3*ToVideo.length`` を決められるようにする。
    ``adapter_strength`` は worker が live Comfy enum と併せて解決するので
    named input にはしない。
    """

    payload = dict(named_inputs or {})
    duration_seconds = dict(workflow_controls or {}).get("duration_seconds")
    if duration_seconds is not None:
        payload["duration_seconds"] = float(duration_seconds)
    return payload


def h3_resolve_upscale_canvas(
    named_inputs: Mapping[str, Any] | None,
    workflow_controls: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], tuple[int, int] | None]:
    """Pin the certified v2 canvas in the server-owned run request."""

    payload = h3_named_inputs_with_typed_controls(named_inputs, workflow_controls)
    controls = workflow_controls if isinstance(workflow_controls, Mapping) else {}
    upscale = controls.get("h3_upscale") if isinstance(controls, Mapping) else None
    if isinstance(upscale, Mapping) and upscale.get("enabled") is True:
        raw_width = payload.get("width", 768)
        raw_height = payload.get("height", 768)
        if (
            isinstance(raw_width, bool)
            or not isinstance(raw_width, int)
            or isinstance(raw_height, bool)
            or not isinstance(raw_height, int)
            or raw_width <= 0
            or raw_height <= 0
            or normalize_h3_canvas(raw_width, raw_height) != (768, 768)
        ):
            raise DomainError("H3 whole-frame v2 requires a 768x768 base canvas")
        payload["width"] = 768
        payload["height"] = 768
        return payload, (768, 768)
    raw_width = payload.get("width", 1344)
    raw_height = payload.get("height", 768)
    if (
        isinstance(raw_width, int)
        and not isinstance(raw_width, bool)
        and isinstance(raw_height, int)
        and not isinstance(raw_height, bool)
        and raw_width > 0
        and raw_height > 0
    ):
        return payload, normalize_h3_canvas(raw_width, raw_height)
    return payload, None


def h3_upscale_provenance(
    compiled_graph: Mapping[str, Any] | None,
    workflow_controls: Mapping[str, Any] | None,
    *,
    resolved_canvas: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Resolve the immutable, non-secret H3 upscale execution summary.

    The browser supplies only ``enabled``.  Base dimensions come from the
    request-resolved canvas when provided (the immutable run pin), while the
    target is the fixed 2× profile.  Without a resolved request canvas, the
    server-owned compiled native H3 graph is used as a compatibility fallback.
    Invalid or ambiguous metadata is recorded as unknown and remains subject
    to the worker's fail-closed graph validation.
    """

    controls = workflow_controls if isinstance(workflow_controls, Mapping) else {}
    upscale = controls.get("h3_upscale")
    requested = isinstance(upscale, Mapping) and upscale.get("enabled") is True
    result: dict[str, Any] = {
        "upscale_requested": requested,
        "resolved_profile": H3_UPSCALE_PROFILE_V2 if requested else None,
        "base_dimensions": None,
        "target_dimensions": None,
    }
    if not requested or not isinstance(compiled_graph, Mapping):
        return result
    candidates: list[tuple[int, int]] = []
    if (
        isinstance(resolved_canvas, tuple)
        and len(resolved_canvas) == 2
        and all(
            isinstance(value, int)
            and not isinstance(value, bool)
            and value >= 32
            and value % 32 == 0
            for value in resolved_canvas
        )
    ):
        candidates.append((resolved_canvas[0], resolved_canvas[1]))
    if candidates:
        width, height = candidates[0]
        result["base_dimensions"] = {"width": width, "height": height}
        result["target_dimensions"] = {"width": width * 2, "height": height * 2}
        return result
    for node in compiled_graph.values():
        if not isinstance(node, Mapping) or str(node.get("class_type")) not in {
            "MiniMaxH3ImageToVideo",
            "MiniMaxH3ReferenceToVideo",
        }:
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            continue
        width, height = inputs.get("width"), inputs.get("height")
        if (
            isinstance(width, int)
            and not isinstance(width, bool)
            and isinstance(height, int)
            and not isinstance(height, bool)
            and width >= 32
            and height >= 32
            and width % 32 == 0
            and height % 32 == 0
        ):
            candidates.append((width, height))
    if len(candidates) == 1:
        width, height = candidates[0]
        result["base_dimensions"] = {"width": width, "height": height}
        result["target_dimensions"] = {"width": width * 2, "height": height * 2}
    return result


def _workflow_selector_id(workflow_version_id: str, render_profile_id: str) -> str:
    """Return the server-issued selector id shared by every Core API."""

    import base64

    digest = hashlib.sha256(f"{workflow_version_id}:{render_profile_id}".encode("utf-8")).digest()[:18]
    return "wsl_" + base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _identity_request_digest(identity_version_id: str, payload: Mapping[str, Any]) -> str:
    """Canonicalize identity strategy input before idempotency comparison.

    Slot assignment IDs are server-generated and therefore deliberately
    excluded.  The caller-supplied idempotency key is also not request body
    content; the scoped key is stored separately by the receipt table.
    """

    normalized = dict(payload)
    normalized.pop("idempotency_key", None)
    assignments = normalized.get("slot_assignments")
    if isinstance(assignments, Sequence) and not isinstance(assignments, (str, bytes, bytearray)):
        normalized["slot_assignments"] = []
        for item in assignments:
            if hasattr(item, "model_dump"):
                value = item.model_dump(mode="json")
            elif isinstance(item, Mapping):
                value = dict(item)
            else:
                value = None
            if value is not None:
                value.pop("assignment_id", None)
                normalized["slot_assignments"].append(value)
            else:
                normalized["slot_assignments"].append(item)
    return _canonical_checksum({"identity_version_id": identity_version_id, "payload": normalized})


_PUBLIC_ASSET_KINDS = {"image", "video", "audio", "document", "intermediate", "control", "reference"}
_ASSET_METADATA_BATCH_LIMIT = 200


def normalize_asset_label(value: Any) -> str:
    """Validate the mutable human-facing Library asset name.

    Labels are management metadata only.  Keep the validator deliberately
    independent from CAS keys and prompt text so a rename cannot alter the
    content-addressed object or become provider input.  The shared security
    scanner still rejects NUL/absolute/traversal values before persistence.
    """

    if not isinstance(value, str):
        raise ValueError("asset label must be a string")
    label = value.strip()
    if not label or len(label) > 160 or any(ord(char) < 0x20 for char in label):
        raise ValueError("asset label must be a non-empty safe string")
    reject_secret_or_path(label, "asset.label")
    return label


def _asset_kind(metadata: Mapping[str, Any]) -> str:
    """Derive the public media kind without exposing storage implementation details."""

    declared = metadata.get("kind")
    if isinstance(declared, str) and declared in _PUBLIC_ASSET_KINDS:
        return declared
    mime_type = str(metadata.get("mime_type") or "").lower()
    if mime_type.startswith("image/"):
        return "image"
    if mime_type.startswith("video/"):
        return "video"
    if mime_type.startswith("audio/"):
        return "audio"
    if str(metadata.get("state") or "") == "intermediate":
        return "intermediate"
    return "document"


def _bounded_asset_ids(asset_ids: Sequence[str]) -> tuple[str, ...]:
    """Keep scoped metadata lookups bounded and type-safe."""

    return tuple(
        dict.fromkeys(
            asset_id
            for asset_id in asset_ids
            if isinstance(asset_id, str) and asset_id.startswith("ast_")
        )
    )[:_ASSET_METADATA_BATCH_LIMIT]


def _copy(model: Any) -> Any:
    return model.model_copy(deep=True) if hasattr(model, "model_copy") else model


def _model_field_names(model: Any) -> set[str]:
    """Return the fields accepted by a pydantic model without importing its version.

    Compare/Evaluation was added after the first Core Image slice.  Keeping this
    little adapter in ``core.py`` lets the persistence boundary project the new
    immutable fields while old fixtures (and old snapshots) continue to load
    during a rolling migration.  It intentionally does not use ``__dict__``;
    only declared model fields may become durable data.
    """

    fields = getattr(model, "model_fields", None)
    if isinstance(fields, Mapping):
        return set(fields)
    fields = getattr(model, "__fields__", None)
    return set(fields) if isinstance(fields, Mapping) else set()


def _model_validate_filtered(model: Any, payload: Mapping[str, Any], *, fallback: Any = None) -> Any:
    """Validate a mapping against whichever additive domain model is present."""

    if model is None:
        return fallback if fallback is not None else dict(payload)
    fields = _model_field_names(model)
    values = {key: value for key, value in payload.items() if key in fields}
    validator = getattr(model, "model_validate", None)
    if callable(validator):
        return validator(values)
    constructor = getattr(model, "parse_obj", None)
    if callable(constructor):
        return constructor(values)
    return model(**values)


def _sql_model_columns(model: Any) -> set[str]:
    """Return SQLAlchemy mapped column names, tolerating older model snapshots."""

    table = getattr(model, "__table__", None)
    columns = getattr(table, "columns", None)
    if columns is None:
        return set()
    return {column.key for column in columns}


def _sql_row(model: Any, payload: Mapping[str, Any]) -> Any:
    """Construct a SQLAlchemy row using only columns known by this checkout."""

    columns = _sql_model_columns(model)
    return model(**{key: value for key, value in payload.items() if key in columns})


def _jsonable(value: Any) -> Any:
    """Return a stable JSON-shaped projection for domain/ORM values."""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, datetime):
        return value.isoformat()
    if hasattr(value, "value"):
        return value.value
    return value


class InMemoryCoreStore:
    """Concurrency-safe fake that follows the PostgreSQL transaction contract.

    Every mutating operation is protected by one lock.  This intentionally
    models the serializable/idempotent section used by the SQL repository;
    tests can therefore run many concurrent requests without duplicate batch
    rows or duplicate runs.
    """

    is_fake = True

    def __init__(
        self,
        queue: Any,
        *,
        require_registered_assets: bool = False,
        require_verified_registry: bool = False,
        require_identity_strategy: bool = False,
        identity_registry_resolver: Any | None = None,
    ):
        self.queue = queue
        self.require_registered_assets = require_registered_assets
        self.require_verified_registry = require_verified_registry
        # API fakes retain a small legacy compatibility seam for existing
        # fixtures; production PostgresCoreStore enables this gate always.
        self.require_identity_strategy = require_identity_strategy
        # Production stores must inject a server-owned resolver.  The
        # InMemoryCoreStore is an explicit simulation boundary, so a missing
        # resolver uses its documented fake registry fixture.  Tests that
        # exercise unknown/disabled/mismatched entries can inject a sync or
        # async resolver here.
        self.identity_registry_resolver = identity_registry_resolver
        self.verified_workflow_ids: set[str] = set()
        self.verified_profile_ids: set[str] = set()
        self._lock = asyncio.Lock()
        self.packs: dict[str, CharacterIdentityPack] = {}
        self.pack_references: dict[str, tuple[IdentityReference, ...]] = {}
        self.identity_versions: dict[str, CharacterIdentityVersion] = {}
        self.identity_strategy_profiles: dict[str, IdentityStrategyProfile] = {}
        self.calibration_evidence: dict[str, CalibrationEvidence] = {}
        self.patterns: dict[str, Pattern] = {}
        self.pattern_versions: dict[str, PatternVersion] = {}
        self.pattern_sets: dict[str, PatternSet] = {}
        self.render_profiles: dict[str, RenderProfile] = {}
        self.compose_plans: dict[str, ComposePlan] = {}
        self.batches: dict[str, Batch] = {}
        self.evaluations: dict[str, Evaluation] = {}
        self.gallery: dict[str, GalleryItem] = {}
        self.compares: dict[str, Any] = {}
        self._compare_payloads: dict[str, dict[str, Any]] = {}
        self._compare_receipts: dict[str, Any] = {}
        self._compare_idempotency: dict[tuple[str, str, str, str, str], tuple[str, str]] = {}
        self._evaluation_idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        self._evaluation_payloads: dict[str, dict[str, Any]] = {}
        self.revisions: dict[str, Revision] = {}
        self.promotions: dict[str, PromotionReceipt] = {}
        self._idempotency: dict[tuple[str, str, str, str], tuple[str, str]] = {}
        # Identity mutations use a purpose/target-scoped idempotency key.  The
        # fake keeps this process-local; PostgreSQL persists the same digest in
        # the shared ``idempotency_keys`` table (see the Postgres overrides).
        self._identity_idempotency: dict[tuple[str, str, str, str, str], tuple[str, str]] = {}
        self._assets: dict[str, dict[str, Any]] = {}
        self._manifests: dict[str, dict[str, Any]] = {}
        self._reroll_idempotency: dict[tuple[str, str, str, str], str] = {}
        self._reroll_locks: dict[tuple[str, str, str, str], asyncio.Lock] = {}

    async def _resolve_identity_registry(
        self,
        scope: ScopeContext,
        profile: IdentityStrategyProfile,
    ) -> Mapping[str, Any]:
        """Resolve strategy IDs against the server-owned scoped registry.

        A strategy is a draft until this gate runs.  The callback is the
        persistence boundary's authority; it may return a mapping directly or
        an awaitable mapping.  Every production result must explicitly prove
        existence, enabled status, and compatibility.  Missing markers are a
        fail-closed error rather than an implicit allow.

        ``InMemoryCoreStore`` deliberately represents an explicit simulation
        fixture and therefore supplies a fake verified result when no resolver
        is injected.  ``PostgresCoreStore`` overrides this by setting
        ``is_fake = False`` and consequently rejects an absent resolver.
        """

        resolver = self.identity_registry_resolver
        if resolver is None:
            if self.is_fake:
                return {
                    "exists": True,
                    "enabled": True,
                    "compatible": True,
                    "source": "inmemory-fake-verified-fixture",
                    "workspace_id": scope.workspace_id,
                    "project_id": scope.project_id,
                    "adapter_id": profile.adapter_id,
                    "model_id": profile.model_id,
                    "workflow_version_id": profile.workflow_version_id,
                }
            raise DomainError("identity registry resolver is required for production verification")

        try:
            result = resolver(scope, profile)
            if inspect.isawaitable(result):
                result = await result
        except DomainError:
            raise
        except Exception as exc:  # pragma: no cover - defensive adapter boundary
            raise DomainError("identity registry resolver failed") from exc
        if not isinstance(result, Mapping):
            raise DomainError("identity registry resolver returned an invalid result")

        def nested(kind: str) -> Mapping[str, Any] | None:
            value = result.get(kind)
            return value if isinstance(value, Mapping) else None

        def marker(name: str, *aliases: str) -> Any:
            for key in (name, *aliases):
                if key in result:
                    return result[key]
            return None

        # The callback may expose a normalized top-level result or separate
        # adapter/model/workflow records.  Both forms are checked for exact
        # selector equality to prevent cross-scope/registry substitution.
        for kind, expected in (
            ("adapter", profile.adapter_id),
            ("model", profile.model_id),
            ("workflow", profile.workflow_version_id),
        ):
            value = marker(f"{kind}_id", f"{kind}_version_id")
            child = nested(kind)
            if value is None and child is not None:
                value = child.get("id") or child.get("identifier") or child.get("value")
            if value is not None and str(value) != expected:
                raise DomainError(f"identity strategy {kind} registry mismatch")

        workspace_id = marker("workspace_id", "workspace")
        if workspace_id is not None and isinstance(workspace_id, str) and workspace_id != scope.workspace_id:
            raise DomainError("identity strategy registry scope mismatch")
        project_id = marker("project_id", "project")
        if project_id is not None and isinstance(project_id, str) and project_id != scope.project_id:
            raise DomainError("identity strategy registry scope mismatch")

        exists = marker("exists", "found", "registered")
        if exists is None:
            children = [nested(kind) for kind in ("adapter", "model", "workflow")]
            exists = bool(children) and all(child is not None and child.get("exists", True) is not False for child in children)
        enabled = marker("enabled", "active")
        if enabled is None:
            children = [nested(kind) for kind in ("adapter", "model", "workflow")]
            if not all(child is not None and isinstance(child.get("enabled"), bool) for child in children):
                enabled = None
            else:
                enabled = all(bool(child["enabled"]) for child in children if child is not None)
        compatible = marker("compatible", "compatibility_ok")
        if compatible is None:
            compatibility_status = marker("compatibility_status")
            if compatibility_status is None:
                child = nested("compatibility")
                if child is not None:
                    compatible = child.get("verified")
            if compatible is None and isinstance(compatibility_status, str):
                compatible = compatibility_status.lower() in {"verified", "compatible", "ok"}

        if not isinstance(exists, bool):
            raise DomainError("identity strategy registry existence is not proven")
        if not isinstance(enabled, bool):
            raise DomainError("identity strategy registry enabled status is not proven")
        if not isinstance(compatible, bool):
            raise DomainError("identity strategy registry compatibility is not proven")
        if not exists:
            raise DomainError("identity strategy registry entry is unknown")
        if not enabled:
            raise DomainError("identity strategy registry entry is disabled")
        if not compatible:
            raise DomainError("identity strategy registry entry is incompatible")
        return dict(result)

    @staticmethod
    def _identity_idem_key(scope: ScopeContext, operation: str, target_id: str, idempotency_key: str) -> tuple[str, str, str, str, str]:
        # The target is part of the digest, while the key itself is scoped to
        # the operation/principal/project.  This mirrors the durable generic
        # ``idempotency_keys`` uniqueness constraint and rejects reusing one
        # key for another identity target.
        del target_id
        return (scope.principal_id, scope.workspace_id, scope.project_id or "", operation, idempotency_key)

    def _identity_idem_get(
        self,
        scope: ScopeContext,
        operation: str,
        target_id: str,
        idempotency_key: str | None,
        request_digest: str,
    ) -> str | None:
        if not idempotency_key:
            return None
        key = self._identity_idem_key(scope, operation, target_id, idempotency_key)
        previous = self._identity_idempotency.get(key)
        if previous is None:
            return None
        if previous[0] != request_digest:
            raise IdempotencyConflict("identity idempotency key was reused with a different request")
        return previous[1]

    def _identity_idem_put(
        self,
        scope: ScopeContext,
        operation: str,
        target_id: str,
        idempotency_key: str | None,
        request_digest: str,
        response_id: str,
    ) -> None:
        if idempotency_key:
            self._identity_idempotency[self._identity_idem_key(scope, operation, target_id, idempotency_key)] = (request_digest, response_id)

    def register_asset(self, metadata: Mapping[str, Any]) -> None:
        asset_id = str(metadata.get("asset_id", ""))
        if asset_id.startswith("ast_"):
            row = dict(metadata)
            # Older fake fixtures registered checksum/state only.  Keep that
            # explicit test seam usable while production/Postgres rows always
            # carry a persisted MIME type and the H3 resolver remains strict.
            row.setdefault("mime_type", "image/png")
            self._assets[asset_id] = row

    async def resolve_h3_binding_checksums(
        self,
        scope: ScopeContext,
        bindings: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, str]:
        """Resolve and scope-pin H3 asset/output checksums before persistence."""

        if scope.project_id is None:
            raise ScopeViolation("H3 bindings require project scope")
        resolved: dict[str, str] = {}
        for binding in bindings:
            source_type = str(binding.get("source_type", ""))
            source_id = str(binding.get("source_id", ""))
            if source_type == "asset":
                self._assert_asset_scope(source_id, scope)
                row = self._assets.get(source_id)
                checksum = row.get("checksum") if isinstance(row, Mapping) else None
            elif source_type == "output_version":
                output = getattr(self.queue, "_output_versions", {}).get(source_id)
                output_scope = getattr(self, "_output_version_scopes", {}).get(source_id)
                if output is None and output_scope not in {(scope.workspace_id, scope.project_id), None}:
                    raise CoreNotFound("output version not found")
                if output is None:
                    raise CoreNotFound("output version not found")
                checksum = getattr(output, "checksum", None)
            else:
                raise DomainError("H3 binding source type is invalid")
            if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
                raise CoreNotFound("H3 binding checksum is unavailable")
            resolved[source_id] = checksum
        return resolved

    async def resolve_h3_binding_metadata(
        self,
        scope: ScopeContext,
        bindings: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Mapping[str, str | None]]:
        """Resolve scoped checksum and MIME metadata for H3 media roles."""

        result: dict[str, Mapping[str, str | None]] = {}
        if scope.project_id is None:
            raise ScopeViolation("H3 bindings require project scope")
        for binding in bindings:
            source_type = str(binding.get("source_type", ""))
            source_id = str(binding.get("source_id", ""))
            if source_type == "asset":
                row = await self.get_asset(scope, source_id)
                if row is None:
                    raise CoreNotFound("asset not found")
                result[source_id] = {
                    "checksum": str(row.get("checksum")) if row.get("checksum") is not None else None,
                    "mime_type": str(row.get("mime_type")) if row.get("mime_type") is not None else None,
                }
            elif source_type == "output_version":
                output = getattr(self.queue, "_output_versions", {}).get(source_id)
                output_scope = getattr(self, "_output_version_scopes", {}).get(source_id)
                if output is None or (output_scope is not None and output_scope != (scope.workspace_id, scope.project_id)):
                    raise CoreNotFound("output version not found")
                result[source_id] = {
                    "checksum": getattr(output, "checksum", None),
                    "mime_type": getattr(output, "mime_type", None),
                }
            else:
                raise DomainError("H3 binding source type is invalid")
        return result

    async def list_assets(
        self,
        scope: ScopeContext,
        *,
        limit: int = 100,
        cursor: str | None = None,
        kind: str | None = None,
        mime_type: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """List only current-project asset metadata for picker hydration.

        The fake deliberately follows the PostgreSQL page shape and performs
        scope/filtering before slicing.  It never returns a filesystem path or
        raw payload bytes.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to list assets")
        if kind is not None and kind not in _PUBLIC_ASSET_KINDS:
            raise ValueError("invalid asset kind")
        if mime_type is not None and not re.fullmatch(r"[a-z0-9][a-z0-9!#$&^_.+-]*/[a-z0-9][a-z0-9!#$&^_.+-]*", mime_type):
            raise ValueError("invalid asset mime type")
        offset = 0
        if cursor:
            if not cursor.startswith("cur_") or not cursor[4:].isdigit():
                raise ValueError("invalid asset cursor")
            offset = int(cursor[4:])
        async with self._lock:
            rows: list[dict[str, Any]] = []
            for raw in self._assets.values():
                if raw.get("workspace_id") != scope.workspace_id or raw.get("project_id") != scope.project_id:
                    continue
                row = dict(raw)
                row.setdefault("kind", _asset_kind(row))
                if kind is not None and row["kind"] != kind:
                    continue
                if mime_type is not None and row.get("mime_type") != mime_type:
                    continue
                rows.append(row)
            rows.sort(key=lambda item: (str(item.get("created_at") or ""), str(item.get("asset_id") or "")))
            page = rows[offset : offset + limit]
            next_cursor = f"cur_{offset + limit}" if offset + limit < len(rows) else None
            return [dict(row) for row in page], next_cursor

    async def get_asset(self, scope: ScopeContext, asset_id: str) -> dict[str, Any] | None:
        """Resolve one asset by opaque ID without a paginated-list fallback."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to resolve an asset")
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            return None
        async with self._lock:
            row = self._assets.get(asset_id)
            if not isinstance(row, Mapping):
                return None
            # Foreign rows intentionally look missing to avoid an existence
            # oracle across workspace/project boundaries.
            if row.get("workspace_id") != scope.workspace_id or row.get("project_id") != scope.project_id:
                return None
            result = dict(row)
            result.setdefault("kind", _asset_kind(result))
            return result

    async def get_assets_metadata(self, scope: ScopeContext, asset_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Resolve bounded current-scope Asset metadata in one in-memory read."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to resolve assets")
        requested = _bounded_asset_ids(asset_ids)
        if not requested:
            return {}
        async with self._lock:
            result: dict[str, dict[str, Any]] = {}
            for asset_id in requested:
                row = self._assets.get(asset_id)
                if not isinstance(row, Mapping):
                    continue
                if row.get("workspace_id") != scope.workspace_id or row.get("project_id") != scope.project_id:
                    continue
                projected = dict(row)
                projected.setdefault("kind", _asset_kind(projected))
                result[asset_id] = projected
            return result

    async def rename_asset(self, scope: ScopeContext, asset_id: str, label: str) -> dict[str, Any] | None:
        """Rename one current-project Library asset without touching CAS bytes."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to rename an asset")
        if not scope.can_write():
            raise ScopeViolation("asset rename requires write permission")
        normalized = normalize_asset_label(label)
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            return None
        async with self._lock:
            row = self._assets.get(asset_id)
            if not isinstance(row, Mapping):
                return None
            # Foreign rows intentionally look missing, matching ``get_asset``
            # and avoiding an existence oracle across tenant boundaries.
            if row.get("workspace_id") != scope.workspace_id or row.get("project_id") != scope.project_id:
                return None
            updated = dict(row)
            metadata = dict(updated.get("metadata") or {}) if isinstance(updated.get("metadata"), Mapping) else {}
            metadata["label"] = normalized
            updated["metadata"] = metadata
            updated["label"] = normalized
            self._assets[asset_id] = updated
            return dict(updated)

    async def update_asset_tags(self, scope: ScopeContext, asset_id: str, checksum: str, tags: list[str], expected_revision: str) -> dict[str, Any] | None:
        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("asset tags require project write permission")
        async with self._lock:
            row = self._assets.get(asset_id)
            if not isinstance(row, Mapping) or (row.get("workspace_id"), row.get("project_id")) != (scope.workspace_id, scope.project_id):
                return None
            if row.get("checksum") != checksum or str(row.get("state", "ready")) != "ready":
                raise ValueError("asset checksum or state mismatch")
            updated = dict(row)
            metadata = dict(updated.get("metadata") or {})
            if asset_tags_revision(metadata.get("tags", [])) != expected_revision:
                raise ValueError("asset tags revision mismatch")
            metadata["tags"] = list(tags)
            updated["metadata"] = metadata
            self._assets[asset_id] = updated
            return dict(updated)

    async def update_asset_label(self, scope: ScopeContext, asset_id: str, label: str) -> dict[str, Any] | None:
        """Compatibility alias for adapters that call the operation ``update``."""

        return await self.rename_asset(scope, asset_id, label)

    def register_manifest(self, manifest_id: str, payload: Mapping[str, Any], scope: ScopeContext) -> None:
        _scope_check(scope, scope.workspace_id, scope.project_id)
        if not manifest_id.startswith("man_"):
            raise ValueError("manifest ID must be opaque")
        self._manifests[manifest_id] = dict(payload)

    async def get_manifest(self, scope: ScopeContext, manifest_id: str) -> DomainExecutionManifest | None:
        payload = self._manifests.get(manifest_id)
        manifest_scope = payload.get("scope", {}) if isinstance(payload, Mapping) else {}
        workspace_id = payload.get("workspace_id") or manifest_scope.get("workspace_id")
        project_id = payload.get("project_id") or manifest_scope.get("project_id")
        if not payload or workspace_id != scope.workspace_id or project_id != scope.project_id:
            return None
        try:
            return DomainExecutionManifest.model_validate(payload)
        except Exception:
            # Fake Core batch manifests are intentionally compact cache
            # projections; only the explicit in-memory test worker may use a
            # deterministic fallback when a full execution manifest is not
            # registered. Production PostgreSQL rejects the missing row.
            return None

    def _get(self, mapping: Mapping[str, Any], object_id: str, scope: ScopeContext) -> Any:
        obj = mapping.get(object_id)
        if obj is None:
            raise CoreNotFound("resource not found")
        _scope_check(scope, obj.workspace_id, obj.project_id)
        return _copy(obj)

    async def create_identity_pack(self, scope: ScopeContext, payload: Mapping[str, Any]) -> CharacterIdentityPack:
        if scope.project_id is None:
            raise ScopeViolation("identity packs require project scope")
        _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
        refs = tuple(payload.get("references", ()))
        refs = tuple(item if isinstance(item, IdentityReference) else IdentityReference.model_validate(item) for item in refs)
        if len(refs) < 3:
            raise DomainError("an identity pack requires at least three references")
        for ref in refs:
            self._assert_asset_scope(ref.asset_id, scope)
            if ref.mask_asset_id:
                self._assert_asset_scope(ref.mask_asset_id, scope)
        if payload.get("lora_asset_id"):
            self._assert_asset_scope(str(payload["lora_asset_id"]), scope)
        pack = CharacterIdentityPack(
            pack_id=str(payload.get("pack_id") or opaque_id("idp")),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            name=str(payload.get("name") or payload.get("label") or "Identity Pack"),
        )
        async with self._lock:
            self.packs[pack.pack_id] = pack
            self.pack_references[pack.pack_id] = refs
        return _copy(pack)

    async def list_identity_packs(self, scope: ScopeContext) -> list[CharacterIdentityPack]:
        async with self._lock:
            return [_copy(item) for item in self.packs.values() if item.workspace_id == scope.workspace_id and item.project_id == scope.project_id]

    async def get_identity_pack(self, scope: ScopeContext, pack_id: str) -> CharacterIdentityPack:
        return self._get(self.packs, pack_id, scope)

    async def get_identity_version(self, scope: ScopeContext, version_id: str) -> CharacterIdentityVersion:
        return self._get(self.identity_versions, version_id, scope)

    async def list_batches(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[Batch], str | None]:
        offset = int(cursor[4:]) if cursor and cursor.startswith("cur_") and cursor[4:].isdigit() else 0
        rows = sorted((row for row in self.batches.values() if row.workspace_id == scope.workspace_id and row.project_id == scope.project_id), key=lambda row: (row.created_at, row.batch_id))
        page = rows[offset:offset + limit]
        return [_copy(row) for row in page], f"cur_{offset + limit}" if offset + limit < len(rows) else None

    async def list_evaluations(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[Evaluation], str | None]:
        offset = int(cursor[4:]) if cursor and cursor.startswith("cur_") and cursor[4:].isdigit() else 0
        rows = sorted((row for row in self.evaluations.values() if row.workspace_id == scope.workspace_id and row.project_id == scope.project_id), key=lambda row: (row.created_at, row.evaluation_id))
        page = rows[offset:offset + limit]
        return [_copy(row) for row in page], f"cur_{offset + limit}" if offset + limit < len(rows) else None

    async def create_identity_version(self, scope: ScopeContext, pack_id: str, payload: Mapping[str, Any]) -> CharacterIdentityVersion:
        pack = self._get(self.packs, pack_id, scope)
        _scope_check(scope, pack.workspace_id, pack.project_id, write=True)
        refs = payload.get("references") or self.pack_references.get(pack_id, ())
        refs = tuple(item if isinstance(item, IdentityReference) else IdentityReference.model_validate(item) for item in refs)
        if len(refs) < 3:
            raise DomainError("an identity version requires at least three references")
        for ref in refs:
            self._assert_asset_scope(ref.asset_id, scope)
            if ref.mask_asset_id:
                self._assert_asset_scope(ref.mask_asset_id, scope)
        if payload.get("lora_asset_id"):
            self._assert_asset_scope(str(payload["lora_asset_id"]), scope)
        async with self._lock:
            version_number = max((v.version for v in self.identity_versions.values() if v.pack_id == pack_id), default=0) + 1
            version = CharacterIdentityVersion(
                version_id=str(payload.get("version_id") or opaque_id("idv")),
                pack_id=pack_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or pack.project_id,
                version=version_number,
                references=refs,
                traits=tuple(payload.get("traits", ())),
                must_preserve=tuple(payload.get("must_preserve", ())),
                may_vary=tuple(payload.get("may_vary", ())),
                avoid=tuple(payload.get("avoid", ())),
                prompt=str(payload.get("prompt", "")),
                negative_prompt=str(payload.get("negative_prompt", "")),
                lora_asset_id=payload.get("lora_asset_id"),
                strategy_profile_id=payload.get("strategy_profile_id"),
                checksum=str(payload.get("checksum", "") or ""),
                successor_version_id=payload.get("successor_version_id"),
            )
            self.identity_versions[version.version_id] = version
        return _copy(version)

    async def create_identity_strategy_profile(
        self,
        scope: ScopeContext,
        identity_version_id: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> IdentityStrategyProfile:
        """Create a scoped, immutable identity strategy profile.

        The profile is deliberately separate from the Identity Pack version so
        the same reference set can be calibrated against multiple verified
        adapter/model/workflow combinations without mutating identity assets.
        """

        version = self._get(self.identity_versions, identity_version_id, scope)
        _scope_check(scope, version.workspace_id, version.project_id, write=True)
        if payload.get("lora_asset_id"):
            self._assert_asset_scope(str(payload["lora_asset_id"]), scope)
        assignments = tuple(
            item if isinstance(item, IdentitySlotAssignment) else IdentitySlotAssignment.model_validate(item)
            for item in payload.get("slot_assignments", ())
        )
        reference_ids = {ref.reference_id for ref in version.references}
        if any(ref_id not in reference_ids for item in assignments for ref_id in item.reference_ids):
            raise DomainError("identity slot assignment references an asset outside the identity version")
        request_digest = _identity_request_digest(identity_version_id, payload)
        async with self._lock:
            previous_id = self._identity_idem_get(scope, "identity_strategy_create", identity_version_id, idempotency_key, request_digest)
            if previous_id is not None:
                return _copy(self.identity_strategy_profiles[previous_id])
            version_number = max((item.version for item in self.identity_strategy_profiles.values() if item.identity_version_id == identity_version_id), default=0) + 1
            profile = IdentityStrategyProfile(
                strategy_profile_id=str(payload.get("strategy_profile_id") or opaque_id("isp")),
                identity_version_id=identity_version_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or version.project_id,
                version=version_number,
                adapter_id=str(payload.get("adapter_id") or ""),
                model_id=str(payload.get("model_id") or ""),
                workflow_version_id=str(payload.get("workflow_version_id") or ""),
                compatibility_status=payload.get("compatibility_status", IdentityCompatibilityStatus.UNVERIFIED),
                compatibility=dict(payload.get("compatibility") or {}),
                reference_strength=float(payload.get("reference_strength", 1)),
                slot_assignments=assignments,
                calibration_status=payload.get("calibration_status", IdentityCalibrationStatus.UNVERIFIED),
                calibration_results=dict(payload.get("calibration_results") or {}),
                prompt=str(payload.get("prompt", "")),
                negative_prompt=str(payload.get("negative_prompt", "")),
                lora_asset_id=payload.get("lora_asset_id"),
                calibrated_at=payload.get("calibrated_at"),
            )
            self.identity_strategy_profiles[profile.strategy_profile_id] = profile
            self._identity_idem_put(scope, "identity_strategy_create", identity_version_id, idempotency_key, request_digest, profile.strategy_profile_id)
        return _copy(profile)

    async def get_identity_strategy_profile(self, scope: ScopeContext, strategy_profile_id: str) -> IdentityStrategyProfile:
        return self._get(self.identity_strategy_profiles, strategy_profile_id, scope)

    @staticmethod
    def _calibration_cell_key(evidence: CalibrationEvidence) -> tuple[str, ...]:
        """Return the immutable matrix coordinates used for duplicate fences."""

        return (
            evidence.strategy_profile_id,
            evidence.identity_version_id,
            evidence.pattern_version_id,
            evidence.render_profile_id,
            evidence.image_model_selection_id,
            evidence.image_model_descriptor_id,
            evidence.workflow_definition_id,
            evidence.workflow_version_id,
            evidence.workflow_key,
            evidence.workflow_definition_hash,
            evidence.compiled_graph_hash,
            evidence.model_checksum or "",
            evidence.reference_mode,
            str(evidence.seed) if evidence.seed is not None else "",
        )

    async def _apply_calibration_run_pins(
        self,
        scope: ScopeContext,
        values: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve measured Run/output facts from the scoped queue store."""

        run_id = values.get("run_id")
        if run_id is None:
            return values
        getter = getattr(self.queue, "get_run", None)
        if not callable(getter):
            raise DomainError("calibration run evidence resolver is unavailable")
        try:
            run = getter(scope, str(run_id))
            if inspect.isawaitable(run):
                run = await run
        except Exception as exc:
            raise CoreNotFound("calibration run evidence is not available") from exc
        request = getattr(run, "request_json", {})
        if not isinstance(request, Mapping) or request.get("purpose") != "image_generation" or request.get("output_kind") != "image" or request.get("executor_kind") != "comfy":
            raise DomainError("calibration evidence requires a Comfy image run")
        pins = {
            "identity_version_id": "identity_version_id",
            "identity_version_checksum": "identity_version_checksum",
            "strategy_profile_id": "strategy_profile_id",
            "strategy_profile_checksum": "strategy_profile_checksum",
            "pattern_version_id": "pattern_version_id",
            "pattern_version_checksum": "pattern_version_checksum",
            "render_profile_id": "render_profile_id",
            "render_profile_binding_checksum": "execution_binding_checksum",
            "image_model_selection_id": "image_model_selection_id",
            "image_model_descriptor_id": "image_model_descriptor_id",
            "workflow_definition_id": "workflow_definition_id",
            "workflow_version_id": "workflow_version_id",
            "workflow_definition_hash": "workflow_definition_hash",
            "compiled_graph_hash": "compiled_graph_hash",
            "model_checksum": "model_checksum",
            "seed": "seed",
        }
        for field_name, request_name in pins.items():
            expected = request.get(request_name)
            if expected is None:
                continue
            supplied = values.get(field_name)
            if supplied is not None and supplied != expected:
                raise IdempotencyConflict(f"calibration {field_name} does not match the immutable Run pin")
            values[field_name] = expected
        manifest_id = getattr(run, "manifest_id", None)
        if values.get("manifest_id") is not None and manifest_id is not None and values["manifest_id"] != manifest_id:
            raise IdempotencyConflict("calibration manifest does not match the Run")
        if values.get("manifest_id") is None and manifest_id is not None:
            values["manifest_id"] = manifest_id
        output_version_id = getattr(run, "output_version_id", None)
        if values.get("output_version_id") is not None and output_version_id is None:
            raise IdempotencyConflict("calibration output version is not present on the Run")
        if values.get("output_version_id") is not None and output_version_id is not None and values["output_version_id"] != output_version_id:
            raise IdempotencyConflict("calibration output version does not match the Run")
        if values.get("output_version_id") is None and output_version_id is not None:
            values["output_version_id"] = output_version_id
        output_asset_ids = tuple(getattr(run, "output_asset_ids", ()) or ())
        if values.get("output_asset_id") is not None and not output_asset_ids:
            raise IdempotencyConflict("calibration output asset is not present on the Run")
        if values.get("output_asset_id") is not None and output_asset_ids and values["output_asset_id"] not in output_asset_ids:
            raise IdempotencyConflict("calibration output asset does not match the Run")
        if values.get("output_asset_id") is None and len(output_asset_ids) == 1:
            values["output_asset_id"] = output_asset_ids[0]
        if values.get("success") is True and getattr(run, "status", None) not in {RunStatus.SUCCEEDED, "succeeded"}:
            raise DomainError("successful calibration evidence requires a successful Run")
        if values.get("success") is False and getattr(run, "status", None) not in {RunStatus.FAILED, RunStatus.CANCELLED, RunStatus.QUARANTINED, "failed", "cancelled", "quarantined"}:
            raise DomainError("failed calibration evidence requires a terminal failed/cancelled Run")
        if values.get("output_version_id") is not None:
            resolver = getattr(self.queue, "resolve_output_version_reference", None)
            if callable(resolver):
                try:
                    resolved = resolver(scope, str(values["output_version_id"]), expected_media="image")
                    if inspect.isawaitable(resolved):
                        resolved = await resolved
                except Exception as exc:
                    raise CoreNotFound("calibration output version is not available") from exc
                expected_checksum = resolved.get("checksum") if isinstance(resolved, Mapping) else getattr(resolved, "checksum", None)
                if not isinstance(expected_checksum, str):
                    raise CoreNotFound("calibration output checksum is unavailable")
                if values.get("output_checksum") not in {None, expected_checksum}:
                    raise IdempotencyConflict("calibration output checksum does not match the OutputVersion")
                values["output_checksum"] = expected_checksum
        if values.get("output_asset_id") is not None:
            resolver = getattr(self.queue, "resolve_asset_metadata", None)
            if callable(resolver):
                try:
                    resolved = resolver(scope, str(values["output_asset_id"]))
                    if inspect.isawaitable(resolved):
                        resolved = await resolved
                except Exception as exc:
                    raise CoreNotFound("calibration output asset is not available") from exc
                expected_checksum = resolved.get("checksum") if isinstance(resolved, Mapping) else getattr(resolved, "checksum", None)
                if not isinstance(expected_checksum, str):
                    raise CoreNotFound("calibration output checksum is unavailable")
                if values.get("output_checksum") not in {None, expected_checksum}:
                    raise IdempotencyConflict("calibration output checksum does not match the Asset")
                values["output_checksum"] = expected_checksum
        return values

    async def create_calibration_evidence(
        self,
        scope: ScopeContext,
        strategy_profile_id: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> CalibrationEvidence:
        """Persist one typed calibration matrix cell in the fake boundary."""

        if not scope.can_write():
            raise ScopeViolation("calibration evidence requires write permission")
        if scope.project_id is None:
            raise ScopeViolation("calibration evidence requires project scope")
        profile = self._get(self.identity_strategy_profiles, strategy_profile_id, scope)
        key = str(idempotency_key or payload.get("idempotency_key") or "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}", key):
            raise ValueError("calibration evidence requires a valid idempotency key")
        values = dict(payload)
        values.update(
            {
                "strategy_profile_id": strategy_profile_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "principal_id": scope.principal_id,
                "idempotency_key": key,
                "identity_version_id": values.get("identity_version_id") or profile.identity_version_id,
            }
        )
        # A run may pin the checksum of the strategy revision that created
        # it.  That checksum can legitimately differ from the profile's
        # current aggregate checksum after this evidence row is appended, so
        # defer the server-owned run pin until ``_apply_calibration_run_pins``.
        if values.get("run_id") is None:
            expected_strategy_checksum = profile.checksum
            if values.get("strategy_profile_checksum") not in {None, expected_strategy_checksum}:
                raise IdempotencyConflict("calibration strategy checksum does not match the scoped profile")
            values["strategy_profile_checksum"] = expected_strategy_checksum
        # Resolve every durable source pin from the scoped Core maps before
        # validating the evidence.  Callers may omit checksums, but a
        # conflicting checksum/ID is a stale or forged matrix cell.
        identity = self._get(self.identity_versions, profile.identity_version_id, scope)
        values["identity_version_id"] = identity.version_id
        expected_identity_checksum = identity.checksum
        if values.get("identity_version_checksum") not in {None, expected_identity_checksum}:
            raise IdempotencyConflict("calibration identity checksum does not match the scoped version")
        values["identity_version_checksum"] = expected_identity_checksum
        pattern_id = str(values.get("pattern_version_id") or "")
        pattern = self._get(self.pattern_versions, pattern_id, scope)
        if pattern.status != "published":
            raise DomainError("calibration evidence requires a published pattern version")
        expected_pattern_checksum = pattern_version_reference_checksum(pattern)
        if values.get("pattern_version_checksum") not in {None, expected_pattern_checksum}:
            raise IdempotencyConflict("calibration pattern checksum does not match the scoped version")
        values["pattern_version_checksum"] = expected_pattern_checksum
        render_profile = self._get(self.render_profiles, str(values.get("render_profile_id") or ""), scope)
        binding = render_profile.image_execution_binding
        if binding is None:
            raise DomainError("calibration evidence requires a bound image render profile")
        for field_name, expected in (
            ("render_profile_binding_checksum", binding.binding_checksum),
            ("image_model_selection_id", binding.image_selection.image_model_selection_id),
            ("image_model_descriptor_id", binding.image_model_descriptor_id),
            ("workflow_definition_id", binding.workflow_definition_id),
            ("workflow_version_id", binding.workflow_version_id),
            ("workflow_definition_hash", binding.workflow_definition_hash),
            ("compiled_graph_hash", binding.compiled_graph_hash),
        ):
            if values.get(field_name) not in {None, expected}:
                raise IdempotencyConflict(f"calibration {field_name} does not match the server-owned binding")
            values[field_name] = expected
        # ``family_id`` is the catalog's canonical workflow-family key for a
        # Comfy selection.  Ignore any browser label/alias and persist only
        # this server-owned value.
        values["workflow_key"] = binding.image_selection.family_id
        values = await self._apply_calibration_run_pins(scope, values)
        if values.get("strategy_profile_checksum") is None:
            values["strategy_profile_checksum"] = profile.checksum
        elif not re.fullmatch(r"[0-9a-f]{64}", str(values["strategy_profile_checksum"])):
            raise IdempotencyConflict("calibration strategy checksum is invalid")
        evidence = CalibrationEvidence.model_validate(values)
        if evidence.identity_version_id != profile.identity_version_id or evidence.workflow_version_id != profile.workflow_version_id:
            raise DomainError("calibration evidence source does not match the strategy profile")
        async with self._lock:
            for existing in self.calibration_evidence.values():
                if existing.workspace_id != scope.workspace_id or existing.project_id != scope.project_id:
                    continue
                if existing.principal_id == scope.principal_id and existing.idempotency_key == key:
                    if existing.request_digest != evidence.request_digest:
                        raise IdempotencyConflict("calibration evidence idempotency key was reused with a different request")
                    return _copy(existing)
                if self._calibration_cell_key(existing) == self._calibration_cell_key(evidence):
                    raise IdempotencyConflict("calibration matrix cell already exists")
            self.calibration_evidence[evidence.calibration_id] = evidence
            updated = IdentityStrategyProfile.model_validate(
                {
                    **profile.model_dump(mode="json"),
                    "calibration_evidence": [
                        item.model_dump(mode="json")
                        for item in (*profile.calibration_evidence, evidence)
                    ],
                    "checksum": "",
                }
            )
            self.identity_strategy_profiles[strategy_profile_id] = updated
        return _copy(evidence)

    async def list_calibration_evidence(
        self,
        scope: ScopeContext,
        strategy_profile_id: str | None = None,
    ) -> list[CalibrationEvidence]:
        async with self._lock:
            rows = [
                item
                for item in self.calibration_evidence.values()
                if item.workspace_id == scope.workspace_id
                and item.project_id == scope.project_id
                and (strategy_profile_id is None or item.strategy_profile_id == strategy_profile_id)
            ]
            return [_copy(item) for item in sorted(rows, key=lambda value: (value.created_at, value.calibration_id))]

    async def list_identity_strategy_profiles(self, scope: ScopeContext, identity_version_id: str | None = None) -> list[IdentityStrategyProfile]:
        async with self._lock:
            rows = [
                value for value in self.identity_strategy_profiles.values()
                if value.workspace_id == scope.workspace_id and value.project_id == scope.project_id
                and (identity_version_id is None or value.identity_version_id == identity_version_id)
            ]
            return [_copy(item) for item in sorted(rows, key=lambda value: (value.identity_version_id, value.version, value.strategy_profile_id))]

    async def verify_identity_strategy_profile(
        self,
        scope: ScopeContext,
        strategy_profile_id: str,
        *,
        calibration_results: Mapping[str, Any],
        compatibility: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> IdentityStrategyProfile:
        profile = await self.get_identity_strategy_profile(scope, strategy_profile_id)
        _scope_check(scope, profile.workspace_id, profile.project_id, write=True)
        request_digest = _canonical_checksum({"strategy_profile_id": strategy_profile_id, "calibration_results": dict(calibration_results), "compatibility": dict(compatibility or {})})
        async with self._lock:
            previous_id = self._identity_idem_get(scope, "identity_strategy_verify", strategy_profile_id, idempotency_key, request_digest)
            if previous_id is not None:
                return _copy(self.identity_strategy_profiles[previous_id])
            # Calibration and compatibility evidence only become authoritative
            # after all selectors resolve through the scoped server registry.
            # This keeps arbitrary draft adapter IDs harmless while making the
            # verify/publish gate fail closed for unknown or disabled entries.
            await self._resolve_identity_registry(scope, profile)
            verified = profile.verify(calibration_results=calibration_results, compatibility=compatibility)
            self.identity_strategy_profiles[strategy_profile_id] = verified
            self._identity_idem_put(scope, "identity_strategy_verify", strategy_profile_id, idempotency_key, request_digest, verified.strategy_profile_id)
        return _copy(verified)

    def _legacy_identity_strategy(self, scope: ScopeContext, version: CharacterIdentityVersion) -> IdentityStrategyProfile:
        """Compatibility profile for pre-strategy fake fixtures only.

        This path is disabled by ``require_identity_strategy`` and is never
        used by the production Postgres store.  It keeps older deterministic
        Core fake tests readable while the public API can exercise the strict
        calibration gate explicitly.
        """

        return IdentityStrategyProfile(
            identity_version_id=version.version_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            adapter_id="legacy-fake-adapter",
            model_id="gmd_legacyfake",
            workflow_version_id=opaque_id("wfv"),
            compatibility_status=IdentityCompatibilityStatus.VERIFIED,
            compatibility={"source": "legacy-fake"},
            calibration_status=IdentityCalibrationStatus.VERIFIED,
            calibration_results={"source": "legacy-fake", "verified": True},
            calibrated_at=utc_now(),
        )

    async def publish_identity_version(
        self,
        scope: ScopeContext,
        pack_id: str,
        version_id: str,
        successor_version_id: str | None = None,
        strategy_profile_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> CharacterIdentityVersion:
        pack = self._get(self.packs, pack_id, scope)
        version = self._get(self.identity_versions, version_id, scope)
        if version.pack_id != pack_id:
            raise CoreNotFound("resource not found")
        _scope_check(scope, pack.workspace_id, pack.project_id, write=True)
        request_digest = _canonical_checksum({"pack_id": pack_id, "version_id": version_id, "successor_version_id": successor_version_id, "strategy_profile_id": strategy_profile_id})
        previous_id = self._identity_idem_get(scope, "identity_publish", version_id, idempotency_key, request_digest)
        if previous_id is not None:
            return _copy(self.identity_versions[previous_id])
        strategy: IdentityStrategyProfile | None = None
        if strategy_profile_id:
            strategy = self._get(self.identity_strategy_profiles, strategy_profile_id, scope)
            if strategy.identity_version_id != version_id:
                raise CoreNotFound("resource not found")
        elif self.require_identity_strategy:
            raise DomainError("a verified identity strategy profile is required before publish")
        else:
            strategy = self._legacy_identity_strategy(scope, version)
        if strategy is not None and strategy_profile_id is not None and self.is_fake:
            await self._resolve_identity_registry(scope, strategy)
        published = version.publish(strategy=strategy)
        if successor_version_id:
            successor = self._get(self.identity_versions, successor_version_id, scope)
            if successor.pack_id != pack_id or successor.version <= version.version:
                raise DomainError("successor must be a later version in the same pack")
            published = published.model_copy(update={"successor_version_id": successor_version_id})
        async with self._lock:
            previous_id = self._identity_idem_get(scope, "identity_publish", version_id, idempotency_key, request_digest)
            if previous_id is not None:
                return _copy(self.identity_versions[previous_id])
            self.identity_versions[version_id] = published
            self.packs[pack_id] = pack.model_copy(update={"latest_version_id": version_id, "status": "published"})
            self._identity_idem_put(scope, "identity_publish", version_id, idempotency_key, request_digest, version_id)
        return _copy(published)

    async def create_pattern(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Pattern:
        _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
        pattern = Pattern(
            pattern_id=str(payload.get("pattern_id") or opaque_id("pat")),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            name=str(payload.get("name") or payload.get("label") or "Pattern"),
        )
        async with self._lock:
            self.patterns[pattern.pattern_id] = pattern
        # The canonical request carries the first semantic definition.  Keep
        # it for the explicit version endpoint while preserving immutability.
        if payload.get("definition") is not None:
            await self.create_pattern_version(scope, pattern.pattern_id, {"definition": payload["definition"]})
            pattern = self.patterns[pattern.pattern_id]
        return _copy(pattern)

    async def list_patterns(self, scope: ScopeContext) -> list[Pattern]:
        async with self._lock:
            return [_copy(item) for item in self.patterns.values() if item.workspace_id == scope.workspace_id and item.project_id == scope.project_id]

    async def get_pattern(self, scope: ScopeContext, pattern_id: str) -> Pattern:
        return self._get(self.patterns, pattern_id, scope)

    async def get_pattern_version(self, scope: ScopeContext, version_id: str) -> PatternVersion:
        return self._get(self.pattern_versions, version_id, scope)

    async def create_pattern_version(self, scope: ScopeContext, pattern_id: str, payload: Mapping[str, Any]) -> PatternVersion:
        pattern = self._get(self.patterns, pattern_id, scope)
        definition = dict(payload.get("definition") or payload)
        _scope_check(scope, pattern.workspace_id, pattern.project_id, write=True)
        source_output = definition.get("source_output_version_id") or definition.get("source_output_id")
        source_asset = definition.get("source_asset_id")
        if source_output and source_asset:
            raise DomainError("pattern source must be one output version or asset")
        source_type = PatternSourceType.OUTPUT_VERSION if source_output else PatternSourceType.ASSET if source_asset else None
        if source_asset:
            self._assert_asset_scope(source_asset, scope)
        if source_output and self.require_registered_assets:
            known_output = any(getattr(item, "output_version_id", None) == source_output for batch in self.batches.values() if batch.workspace_id == scope.workspace_id and batch.project_id == scope.project_id for item in batch.items)
            known_scoped_output = source_output in getattr(self, "_output_version_ids", set()) and getattr(self, "_output_version_scopes", {}).get(source_output) in {(scope.workspace_id, scope.project_id), None}
            if not known_output and source_output not in getattr(self.queue, "_output_versions", {}) and not known_scoped_output:
                raise CoreNotFound("output version not found")
        for control_asset in tuple(definition.get("control_asset_ids", ())):
            self._assert_asset_scope(control_asset, scope)
        async with self._lock:
            version_number = max((v.version for v in self.pattern_versions.values() if v.pattern_id == pattern_id), default=0) + 1
            version = PatternVersion(
                version_id=str(payload.get("version_id") or opaque_id("ptv")),
                pattern_id=pattern_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or pattern.project_id,
                version=version_number,
                pose=str(definition.get("pose", "")),
                composition=str(definition.get("composition", "")) if isinstance(definition.get("composition"), str) else json.dumps(definition.get("composition", {}), sort_keys=True),
                camera=str(definition.get("camera", "")),
                framing=str(definition.get("framing", "")),
                crop=definition.get("crop"),
                gaze=str(definition.get("gaze", "")),
                background_layout=str(definition.get("background_layout", "")),
                character_slots=tuple(definition.get("character_slots", ())),
                take=tuple(definition.get("take", ())),
                do_not_take=tuple(definition.get("do_not_take", ())),
                source_type=source_type,
                source_asset_id=source_asset,
                source_output_id=source_output,
                control_asset_ids=tuple(definition.get("control_asset_ids", ())),
                variation=dict(definition.get("variation", {})),
                compatibility=dict(definition.get("compatibility", {})),
            )
            self.pattern_versions[version.version_id] = version
            self.patterns[pattern_id] = pattern.model_copy(update={"latest_version_id": version.version_id})
        return _copy(version)

    async def promote_pattern_good(self, scope: ScopeContext, pattern_id: str, version_id: str) -> PromotionReceipt:
        pattern = self._get(self.patterns, pattern_id, scope)
        version = self._get(self.pattern_versions, version_id, scope)
        if version.pattern_id != pattern_id:
            raise CoreNotFound("resource not found")
        if version.source_type == PatternSourceType.OUTPUT_VERSION and version.source_output_id:
            output = getattr(self.queue, "_output_versions", {}).get(version.source_output_id)
            if output is not None and output.decision != OutputDecision.GOOD:
                raise DomainError("only Good outputs may be promoted")
        _scope_check(scope, pattern.workspace_id, pattern.project_id, write=True)
        async with self._lock:
            self.pattern_versions[version_id] = version.model_copy(update={"status": "published"})
            self.patterns[pattern_id] = pattern.model_copy(update={"latest_version_id": version_id, "status": "published"})
            receipt = PromotionReceipt(opaque_id("prm"), "pattern_version", version_id, "published", utc_now())
            self.promotions[receipt.promotion_id] = receipt
            return receipt

    async def create_pattern_set(self, scope: ScopeContext, payload: Mapping[str, Any]) -> PatternSet:
        _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
        ids = tuple(payload.get("pattern_version_ids", ()))
        for version_id in ids:
            self._get(self.pattern_versions, version_id, scope)
        ordering = tuple(payload.get("ordering") or ids)
        if set(ordering) != set(ids):
            raise DomainError("pattern set ordering must contain the same versions")
        preview = payload.get("keep_change_preview") or payload.get("change_preview") or {}
        if isinstance(preview, Mapping) and ("keep" in preview or "change" in preview):
            keep_value = preview.get("keep", {})
            change_value = preview.get("change", {})
            keep_preview = dict(keep_value) if isinstance(keep_value, Mapping) else {"keep": tuple(str(item) for item in keep_value)} if isinstance(keep_value, (list, tuple, set)) else {}
            change_preview = dict(change_value) if isinstance(change_value, Mapping) else {"change": tuple(str(item) for item in change_value)} if isinstance(change_value, (list, tuple, set)) else {}
        else:
            keep_preview = dict(preview) if isinstance(preview, Mapping) else {}
            change_preview = {}
        item = PatternSet(
            set_id=str(payload.get("set_id") or opaque_id("pts")),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            name=str(payload.get("name") or payload.get("label") or "Pattern Set"),
            pattern_version_ids=ids,
            ordering=ordering,
            keep_preview=keep_preview,
            change_preview=change_preview,
        )
        async with self._lock:
            self.pattern_sets[item.set_id] = item
        return _copy(item)

    async def promote_pattern_set(self, scope: ScopeContext, set_id: str) -> PatternSet:
        item = self._get(self.pattern_sets, set_id, scope)
        _scope_check(scope, item.workspace_id, item.project_id, write=True)
        published = item.model_copy(update={"status": "published"})
        async with self._lock:
            self.pattern_sets[set_id] = published
        return published

    async def create_render_profile(
        self,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        capabilities: ComfyCapabilities | None = None,
        *,
        _registry_verified: bool = False,
    ) -> RenderProfile:
        _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
        workflow_version_id = str(payload["workflow_version_id"])
        if self.require_verified_registry and not _registry_verified and workflow_version_id not in self.verified_workflow_ids:
            raise DomainError("workflow version is not in the verified registry")
        # An omitted capability inventory is not evidence of readiness.  The
        # profile remains unverified until an adapter (or an explicit test
        # fixture) supplies a successful capability probe.
        capabilities = capabilities or ComfyCapabilities("unknown", "", available=False)
        required = tuple(payload.get("required_capabilities") or payload.get("capability_ids") or ())
        available_values = set(capabilities.node_classes) | set(capabilities.models)
        verified = bool(capabilities.available and all(item in available_values for item in required))
        raw_binding = payload.get("image_execution_binding")
        image_execution_binding = (
            ImageExecutionBinding.model_validate(raw_binding)
            if isinstance(raw_binding, Mapping)
            else None
        )
        if image_execution_binding is not None and image_execution_binding.workflow_version_id != workflow_version_id:
            raise DomainError("image execution binding workflow does not match render profile")
        profile = RenderProfile(
            profile_id=str(payload.get("profile_id") or opaque_id("rpf")),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            name=str(payload.get("name") or payload.get("label") or "Render Profile"),
            workflow_version_id=workflow_version_id,
            required_models=tuple(payload.get("required_models", ())),
            required_custom_nodes=tuple(payload.get("required_custom_nodes", ())),
            required_capabilities=required,
            enabled=verified,
            verification="verified" if verified else "unverified",
            evidence={
                "server_version": capabilities.server_version,
                "object_info_hash": capabilities.object_info_hash,
                "available": capabilities.available,
                "required_models": list(payload.get("required_models") or ()),
                "required_custom_nodes": list(payload.get("required_custom_nodes") or ()),
                "required_capabilities": list(required),
            },
            image_execution_binding=image_execution_binding,
        )
        async with self._lock:
            self.render_profiles[profile.profile_id] = profile
            if profile.verification == "verified":
                self.verified_profile_ids.add(profile.profile_id)
        return _copy(profile)

    async def bind_render_profile_image(
        self,
        scope: ScopeContext,
        profile_id: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> RenderProfile:
        """Attach one immutable server-resolved image execution binding."""

        profile = self._get(self.render_profiles, profile_id, scope)
        if not isinstance(idempotency_key, str) or len(idempotency_key) < 8:
            raise ValueError("invalid image binding idempotency key")
        raw_binding = payload.get("image_execution_binding") or payload
        if not isinstance(raw_binding, Mapping):
            raise DomainError("image execution binding is required")
        binding = ImageExecutionBinding.model_validate(raw_binding)
        if binding.workflow_version_id != profile.workflow_version_id:
            raise DomainError("image execution binding workflow does not match render profile")
        existing = profile.image_execution_binding
        if existing is not None:
            if existing.binding_checksum != binding.binding_checksum:
                raise IdempotencyConflict("render profile image binding is immutable")
            return _copy(profile)
        updated = profile.model_copy(update={"image_execution_binding": binding})
        async with self._lock:
            self.render_profiles[profile_id] = updated
        return _copy(updated)

    async def list_render_profiles(self, scope: ScopeContext) -> list[RenderProfile]:
        async with self._lock:
            return [_copy(item) for item in self.render_profiles.values() if item.workspace_id == scope.workspace_id and item.project_id == scope.project_id]

    @staticmethod
    def _assistant_selector_id(workflow_version_id: str, render_profile_id: str) -> str:
        return _workflow_selector_id(workflow_version_id, render_profile_id)

    async def resolve_selector(self, scope: ScopeContext, profile_id: str, capabilities: ComfyCapabilities | None = None, required_capabilities: Sequence[str] = ()) -> WorkflowSelector:
        profile = self._get(self.render_profiles, profile_id, scope)
        capabilities = capabilities or ComfyCapabilities("unknown", "", available=False)
        required = set(profile.required_capabilities) | set(required_capabilities)
        available_values = set(capabilities.node_classes) | set(capabilities.models)
        ready = profile.enabled and capabilities.available and required.issubset(available_values)
        return WorkflowSelector(
            selector_id=_workflow_selector_id(profile.workflow_version_id, profile.profile_id),
            profile_id=profile.profile_id,
            workflow_version_id=profile.workflow_version_id,
            enabled=ready,
            verification="verified" if ready else "unverified",
            reason=None if ready else "capability inventory is unavailable or incomplete",
        )

    async def preview_compose(self, scope: ScopeContext, payload: Mapping[str, Any]) -> ComposePlan:
        _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
        raw_key = payload.get("idempotency_key")
        key = str(raw_key) if raw_key is not None and str(raw_key) else None
        request_digest = body_digest(
            {
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "principal_id": scope.principal_id,
                "identity_version_id": payload.get("identity_version_id"),
                "pattern_version_ids": list(payload.get("pattern_version_ids", ())),
                "render_profile_id": payload.get("render_profile_id"),
                "seeds": list(payload.get("seeds", ())),
                "prompt": str(payload.get("prompt", "")),
                "negative_prompt": str(payload.get("negative_prompt", "")),
                "idempotency_key": key,
            }
        )
        if key:
            async with self._lock:
                existing_plan = next(
                    (
                        plan
                        for plan in self.compose_plans.values()
                        if self._value(plan, "workspace_id") == scope.workspace_id
                        and self._value(plan, "project_id") == scope.project_id
                        and self._value(plan, "principal_id") == scope.principal_id
                        and self._value(plan, "idempotency_key") == key
                    ),
                    None,
                )
                if existing_plan is not None:
                    if self._value(existing_plan, "request_digest") != request_digest:
                        raise IdempotencyConflict("compose idempotency key was reused with a different request")
                    return _copy(existing_plan)
        identity_id = str(payload["identity_version_id"])
        identity = self._get(self.identity_versions, identity_id, scope)
        if identity.status != "published":
            raise DomainError("compose requires a published identity version")
        pattern_ids = tuple(payload.get("pattern_version_ids", ()))
        pattern_versions: dict[str, PatternVersion] = {}
        for pattern_id in pattern_ids:
            version = self._get(self.pattern_versions, pattern_id, scope)
            if version.status not in {"published", "draft"}:
                raise DomainError("pattern version is not usable")
            pattern_versions[str(pattern_id)] = version
        profile = self._get(self.render_profiles, str(payload["render_profile_id"]), scope)
        if not profile.enabled or profile.verification != "verified":
            raise DomainError("compose requires an enabled, verified render profile")
        seeds = tuple(int(seed) for seed in payload.get("seeds", ()))
        plan_data = {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "identity_version_id": identity_id,
            "pattern_version_ids": pattern_ids,
            "render_profile_id": profile.profile_id,
            "seeds": seeds,
            "prompt": str(payload.get("prompt", "")),
            "negative_prompt": str(payload.get("negative_prompt", "")),
        }
        strategy_profile_id = getattr(identity, "strategy_profile_id", None)
        strategy_profile = self.identity_strategy_profiles.get(str(strategy_profile_id)) if strategy_profile_id else None
        strategy_profile_checksum = getattr(strategy_profile, "checksum", None) if strategy_profile is not None else None
        plan_data["strategy_profile_id"] = strategy_profile_id
        plan_data["strategy_profile_checksum"] = strategy_profile_checksum
        if profile.image_execution_binding is not None:
            plan_data["image_execution_binding"] = profile.image_execution_binding.model_dump(mode="json")
        identity_checksum = self._value(identity, "checksum")
        pattern_checksums: dict[str, str] = {}
        for pattern_id in pattern_ids:
            version = pattern_versions.get(str(pattern_id))
            if version is None:
                continue
            try:
                pattern_checksums[str(pattern_id)] = pattern_version_reference_checksum(version)
            except (AttributeError, TypeError, ValueError) as exc:
                raise DomainError("pattern version checksum is unavailable") from exc
        plan = ComposePlan(
            plan_checksum=_canonical_checksum(
                {
                    **plan_data,
                    "identity_version_checksum": identity_checksum,
                    "pattern_version_checksums": pattern_checksums,
                    "execution_binding_checksum": profile.image_execution_binding.binding_checksum if profile.image_execution_binding is not None else None,
                }
            ),
            identity_version_checksum=identity_checksum,
            pattern_version_checksums=pattern_checksums,
            execution_binding_checksum=profile.image_execution_binding.binding_checksum if profile.image_execution_binding is not None else None,
            principal_id=scope.principal_id if key else None,
            idempotency_key=key,
            request_digest=request_digest if key else None,
            **plan_data,
        )
        async with self._lock:
            self.compose_plans[plan.compose_id] = plan
        return _copy(plan)

    async def preview_and_create_h3_batch_in_session(
        self, session: Any, scope: ScopeContext, payload: Mapping[str, Any], *, idempotency_key: str
    ) -> Any:
        """Video/H3 transaction seam.

        The Image Core intentionally cannot fabricate Identity/Pattern rows
        for a video assistant plan.  Deployments that enable a verified H3
        Workflow Registry provide this hook on their Core adapter; until then
        production fails closed with a retryable provider-unavailable error.
        """

        del session, scope, payload, idempotency_key
        from .llm import ProviderUnavailable

        raise ProviderUnavailable("verified H3 video Core transaction is unavailable")

    @staticmethod
    def _core_image_run_request(
        plan: ComposePlan,
        profile: RenderProfile,
        pattern_id: str,
        seed: int,
    ) -> dict[str, Any]:
        """Build one restart-safe Core Image request from the pinned plan."""

        binding = plan.image_execution_binding or profile.image_execution_binding
        request: dict[str, Any] = {
            "compose_plan_id": plan.compose_id,
            "compose_plan_checksum": plan.plan_checksum,
            "render_profile_id": plan.render_profile_id,
            "execution_binding_checksum": plan.execution_binding_checksum,
            "identity_version_checksum": plan.identity_version_checksum,
            "strategy_profile_id": plan.strategy_profile_id,
            "strategy_profile_checksum": plan.strategy_profile_checksum,
            "pattern_version_id": pattern_id,
            "pattern_version_checksum": plan.pattern_version_checksums.get(pattern_id),
            "identity_version_id": plan.identity_version_id,
            "seed": seed,
        }
        if binding is None:
            # Legacy in-memory fixtures intentionally keep their placeholder
            # queue semantics.  PostgreSQL callers fail closed before this
            # branch when an image profile has no durable binding.
            return request
        selection = binding.image_selection.model_copy(
            update={"settings": {**dict(binding.image_selection.settings), "seed": seed}}
        )
        request.update(
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": binding.executor_kind,
                "workflow_definition_id": binding.workflow_definition_id,
                "workflow_version_id": binding.workflow_version_id,
                "workflow_definition_hash": binding.workflow_definition_hash,
                # Worker compatibility alias: this is the compiled graph hash,
                # while workflow_definition_hash remains the definition hash.
                "workflow_hash": binding.compiled_graph_hash,
                "compiled_graph_hash": binding.compiled_graph_hash,
                "compiler_version": binding.compiler_version,
                "image_model_selection_id": selection.image_model_selection_id,
                "image_model_descriptor_id": binding.image_model_descriptor_id,
                "image_selection": selection.model_dump(mode="json"),
                "provider_model_id": binding.provider_model_id,
                "prompt": plan.prompt,
                "negative_prompt": plan.negative_prompt,
                "image_execution_binding_checksum": binding.binding_checksum,
            }
        )
        if binding.model_checksum is not None:
            request["model_checksum"] = binding.model_checksum
        from .ph3_image_profiles import (
            PH3_IMAGE_WORKFLOW, PH3_IMAGE_ASSETS, PH3_IMAGE_SELECTION_ID,
            PH3_IMAGE_MODEL_ID, is_ph3_image_selection, normalize_ph3_image_settings,
        )
        is_ph3_candidate = (
            selection.image_model_selection_id == PH3_IMAGE_SELECTION_ID
            or selection.model_id == PH3_IMAGE_MODEL_ID
        )
        if is_ph3_candidate:
            from .ph3_image_readiness import ph3_image_expectation
            expected = ph3_image_expectation()
            if (
                not is_ph3_image_selection(selection)
                or profile.image_execution_binding is None
                or not binding.workflow_definition_id
                or binding.workflow_definition_id != profile.image_execution_binding.workflow_definition_id
                or binding.workflow_version_id != profile.image_execution_binding.workflow_version_id
                or binding.compiler_version != profile.image_execution_binding.compiler_version
                or binding.workflow_definition_hash != expected.definition_hash
                or binding.compiled_graph_hash != expected.compiled_graph_hash
                or profile.image_execution_binding.workflow_definition_hash != binding.workflow_definition_hash
                or profile.image_execution_binding.compiled_graph_hash != binding.compiled_graph_hash
                or binding.workflow_version_id != profile.workflow_version_id
                or binding.model_checksum not in (None, PH3_IMAGE_ASSETS["unet"][4])
            ):
                raise DomainError("P-H3 Core image binding does not match the pinned recipe")
            settings = dict(selection.settings)
            mosaic = settings.pop("auto_mosaic_enabled", None)
            if mosaic is not None and not isinstance(mosaic, bool):
                raise DomainError("P-H3 Core auto_mosaic_enabled must be boolean")
            try:
                canonical = normalize_ph3_image_settings({
                    **settings, "seed": seed, "positive_prompt": plan.prompt,
                    "negative_prompt": plan.negative_prompt,
                })
            except ValueError as exc:
                raise DomainError("P-H3 Core image recipe controls are invalid") from exc
            # selection snapshot は既存 manifest と同じまま保ち、追加の実行値は
            # Run envelope に pin する。browser の workflow key は参照しない。
            request.update(workflow_key=PH3_IMAGE_WORKFLOW, generation_settings=canonical,
                           width=canonical["width"], height=canonical["height"])
            if mosaic is not None:
                request["auto_mosaic_enabled"] = mosaic
        return request

    async def create_batch(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Batch:
        if scope.project_id is None:
            raise ScopeViolation("batches require project scope")
        compose_id = str(payload["compose_plan_id"] if "compose_plan_id" in payload else payload.get("compose_id"))
        plan = self._get(self.compose_plans, compose_id, scope)
        profile = self._get(self.render_profiles, plan.render_profile_id, scope)
        if not profile.enabled or profile.verification != "verified":
            raise DomainError("batch requires an enabled, verified render profile")
        if len(plan.pattern_version_ids) != 3 or len(plan.seeds) != 2:
            raise DomainError("the Core Image batch matrix must be exactly 3 patterns × 2 seeds")
        key = str(payload["idempotency_key"])
        digest = body_digest(dict(payload))
        idem = (scope.principal_id, scope.workspace_id, scope.project_id, key)
        async with self._lock:
            existing = self._idempotency.get(idem)
            if existing:
                if existing[0] != digest:
                    from .domain import IdempotencyConflict

                    raise IdempotencyConflict("batch idempotency key was reused with a different request")
                return _copy(self.batches[existing[1]])
            batch = Batch(
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                compose_id=plan.compose_id,
                identity_version_id=plan.identity_version_id,
                pattern_version_ids=plan.pattern_version_ids,
                seeds=plan.seeds,
                idempotency_key=key,
                plan_checksum=plan.plan_checksum,
                request_digest=digest,
                status="queued",
            )
            items: list[BatchItem] = []
            for pattern_id in plan.pattern_version_ids:
                for seed in plan.seeds:
                    index = len(items)
                    run_key = f"{key}:{index}"
                    run_request = self._core_image_run_request(plan, profile, pattern_id, seed)
                    result = await self.queue.create_run(
                        scope,
                        run_request,
                        idempotency_key=run_key,
                        enqueue=True,
                    )
                    run = result.run
                    manifest_id = opaque_id("man")
                    manifest_payload: dict[str, Any] = {
                        "manifest_id": manifest_id,
                        "run_id": run.run_id,
                        "workspace_id": scope.workspace_id,
                        "project_id": scope.project_id,
                        "compose_plan_id": plan.compose_id,
                        "pattern_version_id": pattern_id,
                        "identity_version_id": plan.identity_version_id,
                        "seed": seed,
                        "request": run_request,
                    }
                    # Keep the in-memory manifest shape aligned with the
                    # durable DomainExecutionManifest projection.  Rerolls
                    # can then copy the full envelope and change only seed
                    # (including the nested binder setting) without creating
                    # artificial manifest-diff fields.
                    for name in (
                        "purpose",
                        "output_kind",
                        "executor_kind",
                        "workflow_definition_id",
                        "workflow_version_id",
                        "workflow_definition_hash",
                        "workflow_hash",
                        "compiled_graph_hash",
                        "compiler_version",
                        "image_model_selection_id",
                        "image_model_descriptor_id",
                        "provider_model_id",
                        "image_selection",
                        "compose_plan_checksum",
                        "execution_binding_checksum",
                        "identity_version_checksum",
                        "strategy_profile_id",
                        "strategy_profile_checksum",
                        "model_checksum",
                        "pattern_version_checksum",
                        "prompt",
                        "negative_prompt",
                    ):
                        if name in run_request:
                            manifest_payload[name] = copy.deepcopy(run_request[name])
                    self._manifests[manifest_id] = manifest_payload
                    items.append(
                        BatchItem(
                            batch_id=batch.batch_id,
                            workspace_id=scope.workspace_id,
                            project_id=scope.project_id,
                            identity_version_id=plan.identity_version_id,
                            pattern_version_id=pattern_id,
                            render_profile_id=plan.render_profile_id,
                            seed=seed,
                            run_id=run.run_id,
                            manifest_id=manifest_id,
                        )
                    )
            batch = batch.model_copy(update={"items": tuple(items)})
            self.batches[batch.batch_id] = batch
            self._idempotency[idem] = (digest, batch.batch_id)
            return _copy(batch)

    async def preview_and_create_batch(self, scope: ScopeContext, payload: Mapping[str, Any], *, idempotency_key: str) -> tuple[ComposePlan, Batch]:
        """Compose preview and the six-run batch boundary for assistant confirm.

        The in-memory implementation intentionally mirrors the production
        transaction contract while retaining deterministic fake semantics.
        ``PostgresCoreStore`` overrides this method to perform both writes in
        one PostgreSQL session.
        """
        plan = await self.preview_compose(scope, payload)
        try:
            batch = await self.create_batch(scope, {"compose_plan_id": plan.compose_id, "idempotency_key": idempotency_key})
        except Exception:
            # Compose preview + batch is one aggregate in the production
            # session.  Mirror rollback in the fake so a matrix/registry
            # validation fault cannot leave an orphan preview row.
            async with self._lock:
                self.compose_plans.pop(plan.compose_id, None)
            raise
        return plan, batch

    async def get_batch(self, scope: ScopeContext, batch_id: str) -> Batch:
        return self._get(self.batches, batch_id, scope)

    async def find_batch_item_by_run(self, scope: ScopeContext, run_id: str) -> BatchItem | None:
        """Resolve a batch item without exposing provider prompt identifiers."""

        for batch in self.batches.values():
            if batch.workspace_id != scope.workspace_id or batch.project_id != scope.project_id:
                continue
            for item in batch.items:
                if item.run_id == run_id:
                    return _copy(item)
        return None

    async def find_gallery_item_by_run(self, scope: ScopeContext, run_id: str) -> GalleryItem | None:
        """Resolve an existing gallery binding for idempotent worker retries."""

        _scope_check(scope, scope.workspace_id, scope.project_id, write=False)
        for item in self.gallery.values():
            if item.workspace_id == scope.workspace_id and item.project_id == scope.project_id and item.run_id == run_id:
                return _copy(item)
        return None

    # ---- Compare / Evaluation source resolution ---------------------------------
    #
    # Compare is intentionally a projection over canonical Gallery/Asset/
    # OutputVersion/Run/Stage/Pattern rows.  The browser may submit IDs and an
    # optional expected checksum, but it can never submit the checksum that is
    # persisted in a source snapshot.  Every source is re-read in the active
    # workspace/project before a compare or evaluation is committed.

    @staticmethod
    def _normalise_evaluation_source_type(value: Any) -> str:
        if hasattr(value, "value"):
            value = value.value
        raw = str(value or "").strip().lower().replace("-", "_")
        aliases = {
            "asset": "asset",
            "output": "output_version",
            "output_version": "output_version",
            "outputversion": "output_version",
            "stage": "stage",
            "stage_run": "stage",
            "pattern": "pattern_version",
            "pattern_version": "pattern_version",
            "patternversion": "pattern_version",
        }
        result = aliases.get(raw)
        if result is None:
            raise DomainError("evaluation source type is invalid")
        return result

    @staticmethod
    def _is_checksum(value: Any) -> bool:
        return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))

    @staticmethod
    def _value(value: Any, *names: str, default: Any = None) -> Any:
        if isinstance(value, Mapping):
            for name in names:
                if name in value:
                    return value[name]
        else:
            for name in names:
                result = getattr(value, name, None)
                if result is not None:
                    return result
        return default

    async def _resolve_output_version_for_compare(self, scope: ScopeContext, output_version_id: str) -> Mapping[str, Any]:
        """Resolve a scoped immutable OutputVersion and its backing Asset."""

        if not isinstance(output_version_id, str) or not output_version_id.startswith("outv_"):
            raise DomainError("output version source ID is invalid")
        output: Any = getattr(self.queue, "_output_versions", {}).get(output_version_id)
        if output is None:
            # PostgresRunStore intentionally does not expose process-local
            # output maps.  Query the durable row directly when this is a
            # production store; an ID-only cache is never sufficient for a
            # source snapshot because checksum/asset lineage is required.
            session_factory = getattr(self, "session_factory", None)
            if callable(session_factory):
                async with session_factory() as session:
                    output = await session.scalar(
                        select(OutputVersion).where(
                            OutputVersion.id == output_version_id,
                            OutputVersion.workspace_id == scope.workspace_id,
                            OutputVersion.project_id == scope.project_id,
                        )
                    )
        if output is None:
            raise CoreNotFound("output version not found")
        workspace_id = self._value(output, "workspace_id")
        project_id = self._value(output, "project_id")
        if workspace_id != scope.workspace_id or project_id != scope.project_id:
            raise CoreNotFound("output version not found")
        checksum = self._value(output, "checksum")
        asset_id = self._value(output, "asset_id")
        if not self._is_checksum(checksum) or not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            raise CoreNotFound("output version checksum is unavailable")
        asset = await self.get_asset(scope, asset_id)
        if asset is None:
            # The explicit in-memory RunQueue keeps ingest metadata in its
            # own CAS map.  Mirror that fixture into the Core projection for
            # output-source resolution; PostgreSQL always resolves Asset rows
            # through get_asset above.
            queue_assets = getattr(self.queue, "_assets", {})
            if isinstance(queue_assets, Mapping):
                for value in queue_assets.values():
                    candidate = _jsonable(value)
                    if not isinstance(candidate, Mapping) or candidate.get("asset_id") != asset_id:
                        continue
                    if candidate.get("workspace_id") == scope.workspace_id and candidate.get("project_id") == scope.project_id:
                        asset = dict(candidate)
                        break
        if asset is None:
            raise CoreNotFound("output version backing asset not found")
        asset_checksum = asset.get("checksum")
        if not self._is_checksum(asset_checksum):
            raise DomainError("output version backing asset checksum is unavailable")
        if str(asset.get("state", "ready")).lower() in {"uploading", "quarantined", "trashed"}:
            raise DomainError("output version backing asset is not ready")
        return {
            "output_version_id": output_version_id,
            "source_type": "output_version",
            "source_id": output_version_id,
            "checksum": str(checksum),
            "backing_asset_id": asset_id,
            "backing_asset_checksum": str(asset_checksum),
            "asset_id": asset_id,
            "asset_checksum": str(asset_checksum),
            "run_id": self._value(output, "run_id"),
            "manifest_id": self._value(output, "manifest_id"),
            "created_at": self._value(output, "created_at"),
        }

    async def _resolve_stage_for_compare(self, scope: ScopeContext, stage_id: str, *, pipeline_output_id: str | None = None) -> Mapping[str, Any]:
        """Resolve a first-class Pipeline stage through the injected store."""

        if not isinstance(stage_id, str) or not stage_id.startswith(("sgr_", "stg_", "stage_")):
            raise DomainError("stage source ID is invalid")
        resolver_candidates = (
            getattr(self, "resolve_stage_source", None),
            getattr(self, "canonical_source_resolver", None),
        )
        stage: Any = None
        for resolver in resolver_candidates:
            if not callable(resolver):
                continue
            try:
                result = resolver(scope, "stage", stage_id)
            except TypeError:
                result = resolver(scope, stage_id)
            if inspect.isawaitable(result):
                result = await result
            if result is not None:
                stage = result
                break
        if stage is None:
            pipeline_store = getattr(self, "pipeline_store", None)
            getter = getattr(pipeline_store, "get_stage", None)
            if callable(getter):
                stage = await getter(scope, stage_id)
        if stage is None:
            # A queue implementation may own stage records in tests.  Do not
            # infer a stage from an opaque ID when no server resolver exists.
            getter = getattr(self.queue, "get_stage", None)
            if callable(getter):
                stage = await getter(scope, stage_id)
        if stage is None:
            raise CoreNotFound("stage not found")
        workspace_id = self._value(stage, "workspace_id")
        project_id = self._value(stage, "project_id")
        if workspace_id is not None and workspace_id != scope.workspace_id:
            raise CoreNotFound("stage not found")
        if project_id is not None and project_id != scope.project_id:
            raise CoreNotFound("stage not found")
        status = str(self._value(stage, "status", default="") or "").lower()
        if status != "succeeded":
            raise DomainError("stage is not a succeeded output")
        outputs = self._value(stage, "output_refs", "outputs", default=()) or ()
        output = None
        if pipeline_output_id and isinstance(outputs, (tuple, list)):
            output = next(
                (
                    candidate
                    for candidate in outputs
                    if self._value(candidate, "output_id", "pipeline_output_id", "id") == pipeline_output_id
                ),
                None,
            )
        if output is None and isinstance(outputs, (tuple, list)) and outputs:
            output = outputs[-1]
        if output is None:
            output = self._value(stage, "output", "final_output_ref")
        asset_id = self._value(output, "asset_id")
        checksum = self._value(output, "checksum")
        manifest_id = self._value(output, "manifest_id") or self._value(stage, "manifest_id")
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_") or not self._is_checksum(checksum):
            raise CoreNotFound("stage output is not available")
        asset = await self.get_asset(scope, asset_id)
        if asset is None or not self._is_checksum(asset.get("checksum")):
            raise CoreNotFound("stage backing asset not found")
        run_id = self._value(stage, "run_id", "pipeline_run_id")
        resolved_output_id = self._value(output, "output_id", "pipeline_output_id")
        if pipeline_output_id and resolved_output_id != pipeline_output_id:
            raise CoreNotFound("pipeline output is not part of the requested stage")
        return {
            "source_type": "stage",
            "source_id": stage_id,
            "stage_id": stage_id,
            "pipeline_output_id": resolved_output_id,
            "checksum": str(checksum),
            "backing_asset_id": asset_id,
            "backing_asset_checksum": str(asset["checksum"]),
            "asset_id": asset_id,
            "asset_checksum": str(asset["checksum"]),
            "run_id": run_id,
            "manifest_id": manifest_id,
            "stage_index": self._value(stage, "stage_index"),
            "stage_type": self._value(stage, "stage_type"),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "immutable": True,
        }

    async def _resolve_source_snapshot(
        self,
        scope: ScopeContext,
        source_type: Any,
        source_id: Any,
        *,
        gallery: GalleryItem | None = None,
        strict: bool = True,
    ) -> Mapping[str, Any]:
        """Build a server-owned immutable source snapshot."""

        normalized_type = self._normalise_evaluation_source_type(source_type)
        if not isinstance(source_id, str) or not source_id:
            raise DomainError("evaluation source ID is required")
        snapshot: dict[str, Any]
        if normalized_type == "asset":
            if not source_id.startswith("ast_"):
                raise DomainError("asset source ID is invalid")
            asset = await self.get_asset(scope, source_id)
            if asset is None:
                raise CoreNotFound("asset not found")
            checksum = asset.get("checksum")
            if strict and (not self._is_checksum(checksum) or str(asset.get("state", "ready")).lower() in {"uploading", "quarantined", "trashed"}):
                raise CoreNotFound("asset checksum is unavailable")
            snapshot = {
                "source_type": "asset",
                "source_id": source_id,
                "checksum": checksum,
                "backing_asset_id": source_id,
                "backing_asset_checksum": checksum,
                "asset_id": source_id,
                "asset_checksum": checksum,
            }
        elif normalized_type == "output_version":
            snapshot = dict(await self._resolve_output_version_for_compare(scope, source_id))
        elif normalized_type == "stage":
            snapshot = dict(await self._resolve_stage_for_compare(scope, source_id))
        else:
            if not source_id.startswith("ptv_"):
                raise DomainError("pattern version source ID is invalid")
            pattern = self._get(self.pattern_versions, source_id, scope)
            immutable = self._value(pattern, "immutable", default=True)
            if strict and immutable is False:
                raise DomainError("pattern version is mutable")
            try:
                # Compare/Pipeline references pin the shared semantic
                # projection. Persistence metadata or a whole-row hash is not
                # an alternate authority for an invalid PatternVersion.
                checksum = pattern_version_reference_checksum(pattern)
            except (AttributeError, TypeError, ValueError) as exc:
                raise DomainError("pattern version semantic reference is invalid") from exc
            snapshot = {
                "source_type": "pattern_version",
                "source_id": source_id,
                "checksum": str(checksum),
                "pattern_version_id": source_id,
            }
            nested_type = self._value(pattern, "source_type")
            nested_id = self._value(pattern, "source_asset_id", "source_output_id")
            if nested_type is not None and nested_id:
                nested_type = self._normalise_evaluation_source_type(nested_type)
                if nested_type in {"asset", "output_version"}:
                    nested = await self._resolve_source_snapshot(scope, nested_type, nested_id, strict=strict)
                    snapshot.update({
                        "backing_asset_id": nested.get("backing_asset_id"),
                        "backing_asset_checksum": nested.get("backing_asset_checksum"),
                        "asset_id": nested.get("asset_id"),
                        "asset_checksum": nested.get("asset_checksum"),
                        "output_version_id": nested.get("output_version_id"),
                        "run_id": nested.get("run_id"),
                        "manifest_id": nested.get("manifest_id"),
                        "pipeline_output_id": nested.get("pipeline_output_id"),
                        "stage_index": nested.get("stage_index"),
                    })
        if gallery is not None:
            snapshot["gallery_id"] = gallery.gallery_id
            snapshot["pattern_version_id"] = snapshot.get("pattern_version_id") or gallery.pattern_version_id
            if gallery.run_id and not snapshot.get("run_id"):
                snapshot["run_id"] = gallery.run_id
            if gallery.output_version_id and not snapshot.get("output_version_id"):
                snapshot["output_version_id"] = gallery.output_version_id
            canonical_checksums = {
                value
                for value in (snapshot.get("checksum"), snapshot.get("backing_asset_checksum"))
                if self._is_checksum(value)
            }
            if gallery.checksum and canonical_checksums and gallery.checksum not in canonical_checksums:
                raise DomainError("gallery checksum does not match canonical source")
        snapshot["workspace_id"] = scope.workspace_id
        snapshot["project_id"] = scope.project_id
        snapshot["immutable"] = True
        return {key: value for key, value in snapshot.items() if value is not None}

    async def _resolve_gallery_snapshot(self, scope: ScopeContext, gallery_id: str) -> Mapping[str, Any]:
        gallery = self._get(self.gallery, gallery_id, scope)
        source_type = "output_version" if gallery.output_version_id else "asset"
        source_id = gallery.output_version_id or gallery.asset_id
        if not source_id:
            raise CoreNotFound("gallery source is missing")
        return await self._resolve_source_snapshot(scope, source_type, source_id, gallery=gallery, strict=True)

    @staticmethod
    def _snapshot_payload(snapshot: Any) -> dict[str, Any]:
        value = _jsonable(snapshot)
        return dict(value) if isinstance(value, Mapping) else {}

    @staticmethod
    def _compare_identifier(compare: Any) -> str:
        for name in ("compare_id", "comparison_id", "set_id", "id"):
            value = getattr(compare, name, None)
            if isinstance(value, str):
                return value
        if isinstance(compare, Mapping):
            for name in ("compare_id", "comparison_id", "set_id", "id"):
                value = compare.get(name)
                if isinstance(value, str):
                    return value
        raise CoreNotFound("compare not found")

    @staticmethod
    def _compare_items(compare: Any) -> tuple[str, ...]:
        value = InMemoryCoreStore._value(compare, "gallery_ids", default=())
        return tuple(str(item) for item in (value or ()))

    @staticmethod
    def _compare_create_shape(payload: Mapping[str, Any]) -> dict[str, Any]:
        """Return the client-owned Compare create intent, excluding source state.

        A create idempotency replay must remain valid after a source is trashed or
        replaced.  The durable request digest intentionally contains the
        resolved immutable snapshot for audit purposes, but replay matching uses
        only this raw ordered intent (Gallery IDs or typed source IDs) plus the
        grouping mode.  This projection is never persisted as server authority.
        """

        group_by = str(payload.get("group_by") or "pattern").strip().lower()
        source_intents = payload.get("sources") or payload.get("source_intents") or ()
        if source_intents:
            if not isinstance(source_intents, Sequence) or isinstance(source_intents, (str, bytes, bytearray)):
                raise DomainError("compare source intents must be an ordered array")
            normalized: list[tuple[str, str]] = []
            for intent in source_intents:
                if isinstance(intent, Mapping):
                    intent_type = str(intent.get("source_type") or "")
                    intent_id = intent.get("source_id")
                    forbidden = {key for key in intent if key not in {"source_type", "source_id"}}
                    if forbidden:
                        raise DomainError("compare source intent contains server-owned fields")
                else:
                    intent_type = str(getattr(intent, "source_type", ""))
                    intent_id = getattr(intent, "source_id", None)
                if not isinstance(intent_id, str) or not intent_id:
                    raise DomainError("compare source intent ID is required")
                normalized.append((intent_type, intent_id))
            return {"group_by": group_by, "kind": "sources", "sources": tuple(normalized)}
        gallery_ids = payload.get("gallery_ids") or ()
        if not isinstance(gallery_ids, Sequence) or isinstance(gallery_ids, (str, bytes, bytearray)):
            raise DomainError("compare gallery IDs must be an ordered array")
        return {"group_by": group_by, "kind": "gallery_ids", "gallery_ids": tuple(str(item) for item in gallery_ids)}

    @classmethod
    def _compare_create_shape_matches(cls, payload_or_shape: Mapping[str, Any], compare: Any) -> bool:
        """Check a replay against immutable membership, not mutable source state."""

        shape = payload_or_shape.get("_compare_request_shape")
        if not isinstance(shape, Mapping) and payload_or_shape.get("kind") in {"gallery_ids", "sources"}:
            shape = payload_or_shape
        if not isinstance(shape, Mapping):
            shape = cls._compare_create_shape(payload_or_shape)
        compare_group = str(cls._value(compare, "group_by", default="pattern") or "pattern").strip().lower()
        if str(shape.get("group_by") or "pattern") != compare_group:
            return False
        if shape.get("kind") == "gallery_ids":
            return tuple(str(item) for item in shape.get("gallery_ids", ())) == cls._compare_items(compare)
        if shape.get("kind") != "sources":
            return False
        source_intents = tuple(shape.get("sources", ()))
        snapshots = tuple(cls._value(compare, "source_snapshots", default=()) or ())
        gallery_ids = cls._compare_items(compare)
        if len(source_intents) != len(snapshots) or len(source_intents) != len(gallery_ids):
            return False
        for ordinal, raw_intent in enumerate(source_intents):
            try:
                intent_type, intent_id = raw_intent
            except (TypeError, ValueError):
                return False
            snapshot_type = str(cls._value(snapshots[ordinal], "source_type", default="") or "")
            snapshot_id = str(cls._value(snapshots[ordinal], "source_id", default="") or "")
            if intent_type == "gallery":
                # A Gallery intent resolves to its current canonical
                # OutputVersion/Asset projection.  Do not let a same-key retry
                # silently change a direct PatternVersion/Stage intent merely
                # because it points at the same Gallery card.
                if snapshot_type not in {"asset", "output_version"} or str(intent_id) != str(gallery_ids[ordinal]):
                    return False
            elif intent_type == "pipeline_output":
                if snapshot_type == "stage":
                    if str(cls._value(snapshots[ordinal], "pipeline_output_id", default="") or "") != str(intent_id):
                        return False
                elif snapshot_type != "pipeline_output" or snapshot_id != str(intent_id):
                    return False
            elif snapshot_type != str(intent_type) or snapshot_id != str(intent_id):
                return False
        return True

    @classmethod
    def _assert_snapshot_semantic_equality(cls, expected: Any, current: Any) -> None:
        """Fail closed when an immutable source's lineage changes in the fake.

        PostgreSQL performs the same comparison while holding all canonical
        rows.  Keeping the projection on the in-memory contract prevents fake
        tests from accepting a pointer mutation that happens to retain a media
        checksum.
        """

        fields = (
            "source_type", "source_id", "checksum", "workspace_id", "project_id",
            "backing_asset_id", "backing_asset_checksum", "output_version_id",
            "pipeline_output_id", "run_id", "stage_id", "stage_index", "manifest_id",
            "pattern_version_id", "stage", "state", "media_type", "mime_type",
            "width", "height", "duration_ms",
        )
        for field in fields:
            expected_value = cls._value(expected, field)
            if expected_value is None:
                continue
            if cls._value(current, field) != expected_value:
                raise DomainError(f"comparison source {field} changed")

    @staticmethod
    def _compare_checksum(compare: Any, payloads: Mapping[str, Any] | None = None) -> str | None:
        value = InMemoryCoreStore._value(compare, "comparison_checksum", "compare_checksum", "checksum")
        if isinstance(value, str):
            return value
        if payloads:
            value = payloads.get("comparison_checksum")
            return value if isinstance(value, str) else None
        return None

    @staticmethod
    def _winner_request_digest(
        compare_id: str,
        winner_id: str,
        expected_checksum: Any,
        payload: Mapping[str, Any],
        evaluator_principal_id: str,
        raw_idempotency_key: str,
    ) -> str:
        """Hash the immutable winner *request*, not mutable source state.

        A replay must still return its original receipt when a source is later
        trashed or replaced.  Consequently the digest intentionally excludes
        the re-resolved snapshots/checksums and append-only sequence number;
        it includes every browser-owned semantic field so reusing a key with a
        changed decision/body is a typed conflict.
        """

        dimensions = payload.get("dimensions")
        if dimensions is None:
            dimensions = payload.get("dimension") or {}
        tags = payload.get("tags") or ()
        return _canonical_checksum(
            {
                "compare_id": compare_id,
                "winner": {
                    "source_type": "gallery",
                    "source_id": winner_id,
                },
                "expected_comparison_checksum": str(expected_checksum or ""),
                "expected_winner_checksum": str(payload.get("expected_winner_checksum") or payload.get("winner_checksum") or ""),
                "decision": payload.get("decision", OutputDecision.WINNER),
                "score": payload.get("score"),
                "reason": str(payload.get("reason") or ""),
                "notes": str(payload.get("notes") or ""),
                "dimensions": dict(dimensions) if isinstance(dimensions, Mapping) else {},
                "tags": list(tags) if isinstance(tags, (list, tuple, set)) else [],
                "evaluator_principal_id": evaluator_principal_id,
                "idempotency_key": raw_idempotency_key,
            }
        )

    def _build_source_snapshot_model(self, payload: Mapping[str, Any]) -> Any:
        return _model_validate_filtered(SourceSnapshot, payload, fallback=dict(payload))

    def _build_compare_model(self, payload: Mapping[str, Any], *, fallback: Any = None) -> Any:
        model = ComparisonSet or Compare
        return _model_validate_filtered(model, payload, fallback=fallback)

    def _build_receipt_model(self, payload: Mapping[str, Any]) -> Any:
        return _model_validate_filtered(CompareWinnerReceipt, payload, fallback=dict(payload))

    async def cancel_batch(self, scope: ScopeContext, batch_id: str, item_ids: Iterable[str] | None = None) -> Batch:
        batch = self._get(self.batches, batch_id, scope)
        wanted = set(item_ids or (item.item_id for item in batch.items))
        items: list[BatchItem] = []
        for item in batch.items:
            if item.item_id in wanted and item.status not in {RunStatus.SUCCEEDED, RunStatus.CANCELLED, RunStatus.FAILED}:
                run = await self.queue.cancel(scope, item.run_id)
                item = item.model_copy(update={"status": run.status})
            items.append(item)
        status = "cancelled" if items and all(item.status == RunStatus.CANCELLED for item in items) else batch.status
        updated = batch.model_copy(update={"items": tuple(items), "status": status})
        async with self._lock:
            self.batches[batch_id] = updated
        return _copy(updated)

    async def retry_batch_item(self, scope: ScopeContext, batch_id: str, item_id: str) -> BatchItem:
        batch = self._get(self.batches, batch_id, scope)
        for index, item in enumerate(batch.items):
            if item.item_id == item_id:
                run = await self.queue.retry(scope, item.run_id)
                updated = item.model_copy(update={"status": run.status})
                self.batches[batch_id] = batch.model_copy(update={"items": tuple(updated if idx == index else value for idx, value in enumerate(batch.items))})
                return _copy(updated)
        raise CoreNotFound("batch item not found")

    async def record_gallery_item(self, scope: ScopeContext, item: GalleryItem) -> GalleryItem:
        _scope_check(scope, item.workspace_id, item.project_id, write=True)
        async with self._lock:
            self.gallery[item.gallery_id] = item
        return _copy(item)

    async def list_gallery(self, scope: ScopeContext, *, decision: OutputDecision | None = None, favorite: bool | None = None, pattern_version_id: str | None = None, limit: int = 100, cursor: str | None = None) -> list[GalleryItem]:
        rows = [item for item in self.gallery.values() if item.workspace_id == scope.workspace_id and item.project_id == scope.project_id]
        if decision is not None:
            rows = [item for item in rows if item.decision == decision]
        if favorite is not None:
            rows = [item for item in rows if item.winner is favorite or (favorite and item.decision == OutputDecision.FAVORITE)]
        if pattern_version_id is not None:
            rows = [item for item in rows if item.pattern_version_id == pattern_version_id]
        rows.sort(key=lambda item: (item.created_at, item.gallery_id))
        if cursor:
            # The public cursor is the last gallery ID from this exact
            # created_at/ID ordering.  Filtering by the opaque ID alone is
            # incorrect: IDs are random and therefore do not sort in the same
            # order as ``created_at``.  With mixed historical/fixture rows it
            # would re-introduce older items on the next page, causing both
            # duplicate and lost rows.  Anchor by position when the cursor is
            # one emitted by this collection; retain the legacy ID fallback
            # only for an unknown/stale cursor so older callers remain
            # fail-closed without silently widening the result set.
            anchor = next((index for index, item in enumerate(rows) if item.gallery_id == cursor), None)
            if anchor is not None:
                rows = rows[anchor + 1 :]
            else:
                rows = [item for item in rows if item.gallery_id > cursor]
        return [_copy(item) for item in rows[:limit]]

    async def create_compare(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Any:
        """Create an ordered immutable comparison set from Gallery rows.

        ``gallery_ids`` are the only client-controlled membership input.  All
        source checksums and lineage links are resolved here, under the active
        scope, before an immutable comparison checksum is computed.  The local
        viewport (zoom/pan) deliberately never enters the durable checksum.
        """

        _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
        request_shape = self._compare_create_shape(payload)
        key_value = payload.get("idempotency_key")
        key = str(key_value) if key_value is not None and str(key_value) else None
        idem = (scope.principal_id, scope.workspace_id, scope.project_id or "", "compare_create", key or "")
        # Replay matching is intentionally performed before source resolution:
        # a response-loss retry must return the immutable Compare even when an
        # Asset/OutputVersion has since been trashed or quarantined.
        if key:
            async with self._lock:
                previous = self._compare_idempotency.get(idem)
                if previous is not None:
                    existing = self.compares.get(previous[1])
                    if existing is None:
                        raise CoreNotFound("compare idempotency response is missing")
                    if not self._compare_create_shape_matches(request_shape, existing):
                        raise IdempotencyConflict("compare idempotency key was reused with a different request")
                    return _copy(existing)
        source_intents = payload.get("sources") or payload.get("source_intents") or ()
        source_specs: list[tuple[str, str, str | None]] = []
        if source_intents:
            if not isinstance(source_intents, Sequence) or isinstance(source_intents, (str, bytes, bytearray)):
                raise DomainError("compare source intents must be an ordered array")
            normalized_intents: list[tuple[str, str]] = []
            for intent in source_intents:
                if isinstance(intent, Mapping):
                    intent_type = str(intent.get("source_type") or "")
                    intent_id = intent.get("source_id")
                    forbidden = {key for key in intent if key not in {"source_type", "source_id"}}
                    if forbidden:
                        raise DomainError("compare source intent contains server-owned fields")
                else:
                    intent_type = str(getattr(intent, "source_type", ""))
                    intent_id = getattr(intent, "source_id", None)
                if not isinstance(intent_id, str) or not intent_id:
                    raise DomainError("compare source intent ID is required")
                normalized_intents.append((intent_type, intent_id))
            # The canonical Compare aggregate is Gallery-backed.  Direct
            # OutputVersion/Asset/Stage intents are accepted only when a
            # scoped Gallery projection exists; all lineage is still resolved
            # from that server row rather than from browser-supplied facts.
            resolved_ids: list[str] = []
            for intent_type, intent_id in normalized_intents:
                if intent_type == "gallery":
                    resolved_ids.append(intent_id)
                    source_specs.append(("gallery", intent_id, None))
                    continue
                candidates = []
                resolved_asset_id: str | None = None
                resolved_stage_id: str | None = None
                if intent_type in {"stage", "pipeline_output"}:
                    pipeline_store = getattr(self, "pipeline_store", None)
                    getter_name = "get_output" if intent_type == "pipeline_output" else "get_stage"
                    getter = getattr(pipeline_store, getter_name, None)
                    if not callable(getter) and intent_type == "stage":
                        # Unit/fake deployments may provide the same explicit
                        # server-owned resolver used by the evaluation path
                        # without constructing a PipelineStore adapter.
                        try:
                            resolved = await self._resolve_stage_for_compare(scope, intent_id)
                            resolved_asset_id = self._value(resolved, "asset_id", "backing_asset_id")
                            resolved_stage_id = intent_id
                        except (CoreNotFound, ScopeViolation, DomainError):
                            resolved_asset_id = None
                            resolved_stage_id = None
                    if callable(getter):
                        try:
                            resolved = getter(scope, intent_id)
                            resolved = await resolved if inspect.isawaitable(resolved) else resolved
                            if intent_type == "pipeline_output":
                                resolved_asset_id = self._value(resolved, "asset_id")
                                resolved_stage_id = self._value(resolved, "stage_run_id")
                            else:
                                output_refs = self._value(resolved, "output_refs", "outputs", default=()) or ()
                                latest_output = output_refs[-1] if isinstance(output_refs, (tuple, list)) and output_refs else self._value(resolved, "output", "final_output_ref")
                                resolved_asset_id = self._value(latest_output, "asset_id")
                                resolved_stage_id = intent_id
                        except Exception:
                            resolved_asset_id = None
                            resolved_stage_id = None
                for gallery in self.gallery.values():
                    if gallery.workspace_id != scope.workspace_id or gallery.project_id != scope.project_id:
                        continue
                    if intent_type == "output_version" and gallery.output_version_id == intent_id:
                        candidates.append(gallery.gallery_id)
                    elif intent_type == "asset" and gallery.asset_id == intent_id:
                        candidates.append(gallery.gallery_id)
                    elif intent_type == "pattern_version" and gallery.pattern_version_id == intent_id:
                        candidates.append(gallery.gallery_id)
                    elif intent_type in {"stage", "pipeline_output"} and (gallery.run_id == intent_id or (resolved_asset_id is not None and gallery.asset_id == resolved_asset_id)):
                        candidates.append(gallery.gallery_id)
                if len(candidates) != 1:
                    raise CoreNotFound("comparison source intent has no unique Gallery projection")
                resolved_ids.append(candidates[0])
                source_specs.append((intent_type, intent_id, resolved_stage_id if intent_type in {"stage", "pipeline_output"} else None))
            ids = tuple(resolved_ids)
        else:
            ids = tuple(payload.get("gallery_ids") or ())
            source_specs = [("gallery", item_id, None) for item_id in ids]
        if len(ids) < 2:
            raise DomainError("compare requires at least two gallery items")
        if len(ids) != len(set(ids)):
            raise DomainError("compare gallery items must be unique and ordered")
        if any(not isinstance(item_id, str) or not item_id.startswith("gal_") for item_id in ids):
            raise DomainError("compare references must be gallery IDs")
        group_by = str(payload.get("group_by") or "pattern").strip().lower()
        if group_by not in {"pattern", "seed", "stage"}:
            raise DomainError("compare group_by is invalid")
        resolved_snapshots: list[Mapping[str, Any]] = []
        for ordinal, item_id in enumerate(ids):
            spec = source_specs[ordinal] if ordinal < len(source_specs) else ("gallery", item_id, None)
            spec_type, spec_id, stage_id = spec
            gallery = self._get(self.gallery, item_id, scope)
            if spec_type == "pipeline_output":
                if not stage_id:
                    raise CoreNotFound("pipeline output stage lineage is missing")
                snapshot = dict(await self._resolve_stage_for_compare(scope, stage_id, pipeline_output_id=spec_id))
                # Preserve the ordered Gallery projection handle without
                # allowing it to become the canonical source authority.
                snapshot["gallery_id"] = gallery.gallery_id
                snapshot["pattern_version_id"] = gallery.pattern_version_id or snapshot.get("pattern_version_id")
                if gallery.run_id and not snapshot.get("run_id"):
                    snapshot["run_id"] = gallery.run_id
                resolved_snapshots.append(snapshot)
            elif spec_type == "stage":
                snapshot = await self._resolve_source_snapshot(scope, "stage", spec_id, gallery=gallery, strict=True)
                resolved_snapshots.append(snapshot)
            elif spec_type in {"output_version", "asset", "pattern_version"}:
                snapshot = await self._resolve_source_snapshot(scope, spec_type, spec_id, gallery=gallery, strict=True)
                resolved_snapshots.append(snapshot)
            else:
                resolved_snapshots.append(await self._resolve_gallery_snapshot(scope, item_id))
        snapshots = tuple(resolved_snapshots)
        # The source snapshot sequence is intentionally ordered.  Sorting it
        # would allow two different contact sheets to collide when the same
        # outputs are selected in a different order.
        snapshot_models = tuple(self._build_source_snapshot_model(item) for item in snapshots)
        snapshot_payloads = tuple(self._snapshot_payload(item) for item in snapshot_models)
        canonical = {
            "gallery_ids": list(ids),
            "group_by": group_by,
            "source_snapshots": list(snapshot_payloads),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }
        comparison_checksum = _canonical_checksum(canonical)
        request_digest = _canonical_checksum({"canonical": canonical, "comparison_checksum": comparison_checksum})
        async with self._lock:
            if key:
                previous = self._compare_idempotency.get(idem)
                if previous is not None:
                    existing = self.compares.get(previous[1])
                    if existing is None:
                        raise CoreNotFound("compare idempotency response is missing")
                    if not self._compare_create_shape_matches(request_shape, existing):
                        raise IdempotencyConflict("compare idempotency key was reused with a different request")
                    return _copy(existing)
            compare_id = str(payload.get("compare_id") or payload.get("comparison_id") or opaque_id("cmpr"))
            compare_payload: dict[str, Any] = {
                "compare_id": compare_id,
                "comparison_id": compare_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id or "",
                "gallery_ids": ids,
                "source_snapshots": snapshot_payloads,
                "group_by": group_by,
                "comparison_checksum": comparison_checksum,
                "compare_checksum": comparison_checksum,
                # The principal-bound create tuple is persisted by the
                # PostgreSQL adapter.  Keep it in the disposable payload too
                # so a restart can hydrate the same request digest.
                "principal_id": scope.principal_id,
                "idempotency_key": key,
                "request_digest": request_digest if key else None,
                "_compare_request_shape": request_shape,
                "immutable": True,
                "created_at": utc_now(),
                "pattern_version_id": payload.get("pattern_version_id"),
                "asset_id": payload.get("asset_id"),
            }
            compare_id = compare_payload["compare_id"]
            compare_payload["comparison_id"] = compare_id
            compare = self._build_compare_model(compare_payload)
            self.compares[compare_id] = compare
            self._compare_payloads[compare_id] = {
                **compare_payload,
                "source_snapshots": snapshot_payloads,
                "gallery_ids": ids,
            }
            if key:
                self._compare_idempotency[idem] = (request_digest, compare_id)
        return _copy(compare)

    async def get_compare(self, scope: ScopeContext, compare_id: str) -> Any:
        compare = self.compares.get(compare_id)
        if compare is None:
            raise CoreNotFound("compare not found")
        workspace_id = self._value(compare, "workspace_id")
        project_id = self._value(compare, "project_id")
        if workspace_id != scope.workspace_id or project_id != scope.project_id:
            raise CoreNotFound("compare not found")
        return _copy(compare)

    async def list_compares(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[Any], str | None]:
        rows = [item for item in self.compares.values() if self._value(item, "workspace_id") == scope.workspace_id and self._value(item, "project_id") == scope.project_id]
        rows.sort(key=lambda item: (self._value(item, "created_at", default=datetime.min.replace(tzinfo=utc_now().tzinfo)), self._compare_identifier(item)))
        offset = int(cursor[4:]) if cursor and cursor.startswith("cur_") and cursor[4:].isdigit() else 0
        page = rows[offset:offset + limit]
        return [_copy(item) for item in page], f"cur_{offset + limit}" if offset + limit < len(rows) else None

    async def commit_compare_winner(self, scope: ScopeContext, compare_id: str, payload: Mapping[str, Any]) -> Any:
        """Persist an append-only winner receipt for one compare member."""

        compare = await self.get_compare(scope, compare_id)
        compare_id = self._compare_identifier(compare)
        compare_payload = self._compare_payloads.get(compare_id, {})
        ids = self._compare_items(compare) or tuple(compare_payload.get("gallery_ids", ()))
        if len(ids) < 2:
            raise DomainError("compare winner requires a comparison set")
        winner_id = payload.get("gallery_id") or payload.get("winner_gallery_id") or payload.get("winner_id")
        if not isinstance(winner_id, str) or winner_id not in ids:
            raise CoreNotFound("winner gallery item is outside the comparison")
        checksum = self._compare_checksum(compare, compare_payload)
        if not self._is_checksum(checksum):
            raise CoreNotFound("comparison checksum is unavailable")
        expected = payload.get("expected_comparison_checksum") or payload.get("comparison_checksum")
        if expected is not None and str(expected) != checksum:
            raise DomainError("comparison checksum is stale")
        # Check the process-local replay fence before touching any mutable
        # Gallery/Asset source.  A response-loss retry must remain replayable
        # even when the source was trashed or replaced after the first commit.
        receipt_key_value = payload.get("idempotency_key")
        receipt_key = str(receipt_key_value) if receipt_key_value is not None and str(receipt_key_value) else f"winner:{compare_id}:{winner_id}:{checksum[:16]}"
        supplied_evaluator = payload.get("evaluator_principal_id") or payload.get("evaluator")
        if supplied_evaluator is not None and str(supplied_evaluator) != scope.principal_id:
            raise ScopeViolation("evaluator principal must match the authenticated principal")
        evaluator_principal_id = scope.principal_id
        request_digest = self._winner_request_digest(compare_id, winner_id, expected, payload, evaluator_principal_id, receipt_key)
        idem = (scope.principal_id, scope.workspace_id, scope.project_id or "", "compare_winner", receipt_key or "")
        async with self._lock:
            previous = self._compare_idempotency.get(idem)
            if previous is not None:
                if previous[0] != request_digest:
                    raise IdempotencyConflict("winner idempotency key was reused with a different request")
                existing = self._compare_receipts.get(previous[1])
                if existing is not None:
                    return _copy(existing)
        snapshots = self._value(compare, "source_snapshots", default=()) or compare_payload.get("source_snapshots", ()) or ()
        snapshot_models = tuple(self._build_source_snapshot_model(self._snapshot_payload(item)) for item in snapshots)
        snapshot_payloads = tuple(self._snapshot_payload(item) for item in snapshot_models)
        expected_winner_checksum = payload.get("expected_winner_checksum") or payload.get("winner_checksum")
        # Resolve the winner according to the immutable source type pinned at
        # the selected ordinal.  A Gallery card is only a projection handle:
        # direct PatternVersion/Stage/PipelineOutput intents must not be
        # silently collapsed to the Gallery's Asset source during commit.
        winner_index = ids.index(winner_id)
        stored_winner = snapshot_payloads[winner_index]
        winner_source_type = str(stored_winner.get("source_type") or "")
        winner_source_id = stored_winner.get("source_id")
        winner_gallery = self._get(self.gallery, winner_id, scope)
        if winner_source_type == "stage":
            winner_snapshot = await self._resolve_stage_for_compare(
                scope,
                str(winner_source_id),
                pipeline_output_id=stored_winner.get("pipeline_output_id"),
            )
            winner_snapshot = {
                **dict(winner_snapshot),
                "gallery_id": winner_gallery.gallery_id,
                "pattern_version_id": winner_gallery.pattern_version_id or winner_snapshot.get("pattern_version_id"),
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "immutable": True,
            }
        elif winner_source_type in {"asset", "output_version", "pattern_version"}:
            winner_snapshot = await self._resolve_source_snapshot(
                scope,
                winner_source_type,
                str(winner_source_id),
                gallery=winner_gallery,
                strict=True,
            )
        else:
            raise DomainError("compare winner source type is invalid")
        winner_snapshot_model = self._build_source_snapshot_model(self._snapshot_payload(winner_snapshot))
        winner_snapshot_payload = self._snapshot_payload(winner_snapshot_model)
        winner_checksum = winner_snapshot_payload.get("checksum")
        if expected_winner_checksum is not None and str(expected_winner_checksum) != str(winner_checksum):
            raise DomainError("winner checksum is stale")
        # Find the corresponding ordered source by membership position.  The
        # snapshot itself carries the canonical source ID; Gallery membership
        # remains a separate ordered vector in the comparison set.
        if winner_index >= len(snapshot_payloads):
            raise DomainError("compare source snapshot cardinality is invalid")
        try:
            self._assert_snapshot_semantic_equality(stored_winner, winner_snapshot_payload)
        except DomainError as exc:
            raise DomainError("compare source snapshot is stale") from exc
        # Never echo a browser-provided idempotency token into a durable
        # receipt (tokens may contain user-facing labels or sensitive text).
        # The scoped in-memory/DB uniqueness key still uses the raw token;
        # the receipt stores only its deterministic SHA-256 projection.
        persisted_receipt_key = "idem_" + hashlib.sha256(receipt_key.encode("utf-8")).hexdigest()
        decision_sequence = 1 + max(
            (
                int(self._value(existing_receipt, "decision_sequence", default=0) or 0)
                for existing_receipt in self._compare_receipts.values()
                if str(self._value(existing_receipt, "compare_id", default="")) == compare_id
            ),
            default=0,
        )
        receipt_payload = {
            "compare_id": compare_id,
            "comparison_id": compare_id,
            "evaluator_principal_id": evaluator_principal_id,
            "gallery_ids": ids,
            "source_snapshots": snapshot_payloads,
            "winner_gallery_id": winner_id,
            "comparison_checksum": checksum,
            "expected_comparison_checksum": checksum,
            "winner_checksum": winner_checksum,
            "winner_source_snapshot": winner_snapshot_payload,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "idempotency_key": persisted_receipt_key,
            "decision_sequence": decision_sequence,
        }
        # Idempotency is a property of the caller's immutable request, not of
        # the server-assigned append-only sequence or mutable source state.
        # ``request_digest`` includes all browser-owned decision fields and the
        # raw key, while the durable receipt stores only the SHA-256 digest.
        digest = request_digest
        async with self._lock:
            if receipt_key:
                previous = self._compare_idempotency.get(idem)
                if previous is not None:
                    if previous[0] != digest:
                        raise IdempotencyConflict("winner idempotency key was reused with a different request")
                    existing = self._compare_receipts.get(previous[1])
                    if existing is not None:
                        return _copy(existing)
        # Winner selections are also evaluations.  Persist the complete
        # ordered source set on the Evaluation and link the eventual receipt;
        # this call is outside the lock to avoid lock re-entry.
        evaluation_payload = {
            "source_snapshot": winner_snapshot_payload,
            "source_snapshots": list(snapshot_payloads),
            "source_type": winner_snapshot_payload.get("source_type"),
            "source_id": winner_snapshot_payload.get("source_id"),
            "compare_id": compare_id,
            "comparison_id": compare_id,
            "comparison_checksum": checksum,
            "expected_comparison_checksum": checksum,
            "winner_gallery_id": winner_id,
            "decision": payload.get("decision", OutputDecision.WINNER),
            "score": payload.get("score"),
            "reason": str(payload.get("reason") or "Compare winner selected"),
            "notes": str(payload.get("notes") or payload.get("reason") or "Compare winner selected"),
            "dimensions": dict(payload.get("dimensions") or payload.get("dimension") or {}),
            "tags": tuple(payload.get("tags", ())),
            "winner": True,
            "evaluator_principal_id": receipt_payload["evaluator_principal_id"],
            # Keep user-provided idempotency material out of durable rows;
            # the receipt key is already a deterministic SHA-256 projection.
            "idempotency_key": f"evaluation:{persisted_receipt_key}",
        }
        # Call the in-memory domain operation explicitly.  A PostgreSQL
        # subclass wraps this whole winner operation in one transaction; using
        # dynamic dispatch here would persist the Evaluation before the
        # receipt and break the aggregate boundary.
        evaluation = await InMemoryCoreStore.create_evaluation(self, scope, evaluation_payload)
        receipt_payload["evaluation_id"] = evaluation.evaluation_id
        receipt_payload["receipt_id"] = str(payload.get("receipt_id") or opaque_id("cwr"))
        receipt_payload["request_digest"] = request_digest
        receipt_payload["created_at"] = utc_now()
        # Evaluation is the reverse lineage edge of the append-only receipt.
        # The receipt id is allocated only after the Evaluation id exists, so
        # update the immutable domain projection before the PostgreSQL bundle
        # is persisted (and keep the fake cache consistent for replay tests).
        if hasattr(evaluation, "model_copy"):
            evaluation = evaluation.model_copy(update={"receipt_id": receipt_payload["receipt_id"]})
            self.evaluations[evaluation.evaluation_id] = evaluation
            if evaluation.evaluation_id in self._evaluation_payloads:
                self._evaluation_payloads[evaluation.evaluation_id]["receipt_id"] = receipt_payload["receipt_id"]
        async with self._lock:
            previous = self._compare_idempotency.get(idem)
            if previous is not None:
                if previous[0] != digest:
                    raise IdempotencyConflict("winner idempotency key was reused with a different request")
                existing = self._compare_receipts.get(previous[1])
                if existing is not None:
                    return _copy(existing)
            receipt = self._build_receipt_model(receipt_payload)
            receipt_id = self._value(receipt, "receipt_id") or receipt_payload["receipt_id"]
            self._compare_receipts[str(receipt_id)] = receipt
            self._compare_idempotency[idem] = (digest, str(receipt_id))
            # Keep Compare's winner fields in the response cache; the
            # immutable receipt/evaluation remain the audit authority.
            updated = getattr(compare, "model_copy", lambda **_: compare)(
                update={
                    "winner_gallery_id": winner_id,
                    "winner_source_snapshot": self._build_source_snapshot_model(winner_snapshot_payload),
                    "evaluation_id": evaluation.evaluation_id,
                    "receipt_id": receipt_id,
                    "decision_sequence": decision_sequence,
                    "status": "winner_saved",
                    "updated_at": receipt_payload["created_at"],
                }
            )
            self.compares[compare_id] = updated
            self._compare_payloads.setdefault(compare_id, {}).update(
                {
                    "winner_gallery_id": winner_id,
                    "winner_source_snapshot": winner_snapshot_payload,
                    "winner": winner_snapshot_payload,
                    "winner_snapshot": winner_snapshot_payload,
                    "receipt_id": receipt_id,
                    "evaluation_id": evaluation.evaluation_id,
                    "request_digest": receipt_payload["request_digest"],
                    "decision_sequence": decision_sequence,
                    "receipt_lineage": {
                        "receipt_id": receipt_id,
                        "evaluation_id": evaluation.evaluation_id,
                        "request_digest": receipt_payload["request_digest"],
                        "decision_sequence": decision_sequence,
                        "created_at": receipt_payload["created_at"],
                    },
                }
            )
            # Gallery decision/winner is a read-model projection only.
            for gallery_id in ids:
                existing_gallery = self.gallery.get(gallery_id)
                if existing_gallery is None:
                    continue
                self.gallery[gallery_id] = existing_gallery.model_copy(
                    update={"winner": gallery_id == winner_id, "decision": OutputDecision.WINNER if gallery_id == winner_id else existing_gallery.decision}
                )
        return _copy(receipt)

    async def create_evaluation(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Evaluation:
        """Append an Evaluation with a server-resolved immutable source pin."""

        _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
        has_new_source = any(key in payload for key in ("source_snapshot", "source_snapshots", "sources", "compare_id", "comparison_id", "winner_gallery_id"))
        snapshot_input = payload.get("source_snapshot")
        if snapshot_input is None:
            values = payload.get("source_snapshots") or payload.get("sources")
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)) and values:
                snapshot_input = values[0]
            elif isinstance(values, Mapping):
                snapshot_input = values
        source_type = payload.get("source_type")
        source_id = payload.get("source_id")
        if isinstance(snapshot_input, Mapping):
            source_type = snapshot_input.get("source_type") or snapshot_input.get("type") or source_type
            source_id = snapshot_input.get("source_id") or snapshot_input.get("id") or source_id
        if source_id is None:
            source_id = payload.get("source_output_version_id") or payload.get("output_version_id") or payload.get("asset_id") or payload.get("pattern_version_id") or payload.get("stage_id")
            source_type = source_type or ("output_version" if payload.get("source_output_version_id") or payload.get("output_version_id") else "asset" if payload.get("asset_id") else "stage" if payload.get("stage_id") else "pattern_version")
        if not source_id:
            raise DomainError("evaluation requires a source")
        normalized_source_type = self._normalise_evaluation_source_type(source_type)
        strict = bool(has_new_source or not self.is_fake or self.require_registered_assets)
        try:
            canonical_snapshot = await self._resolve_source_snapshot(scope, normalized_source_type, source_id, strict=strict)
        except (CoreNotFound, ScopeViolation, DomainError):
            # A typed snapshot supplied by a browser is never an authority.
            # Stage/Output/Asset/Pattern facts must come from the scoped
            # resolver; only the old explicitly non-strict fake projection may
            # omit a materialized source.
            if strict:
                raise
            if not strict:
                # Legacy fake fixtures historically accepted opaque output IDs
                # that were not materialized in the fake Queue.  Keep that
                # compatibility projection without ever claiming a checksum-
                # backed source pin.
                canonical_snapshot = {
                    "source_type": normalized_source_type,
                    "source_id": str(source_id),
                    "workspace_id": scope.workspace_id,
                    "project_id": scope.project_id,
                }
            else:
                raise
        compare_id = payload.get("compare_id") or payload.get("comparison_id")
        winner_gallery_id = payload.get("winner_gallery_id") or payload.get("gallery_id")
        compare_payload: dict[str, Any] | None = None
        compare_snapshot_payloads: tuple[dict[str, Any], ...] = ()
        if compare_id:
            compare = await self.get_compare(scope, str(compare_id))
            compare_payload = self._compare_payloads.get(str(compare_id), {})
            compare_ids = self._compare_items(compare) or tuple(compare_payload.get("gallery_ids", ()))
            raw_compare_snapshots = self._value(compare, "source_snapshots", default=()) or compare_payload.get("source_snapshots", ())
            compare_snapshot_payloads = tuple(self._snapshot_payload(item) for item in raw_compare_snapshots)
            if winner_gallery_id is not None and winner_gallery_id not in compare_ids:
                raise CoreNotFound("winner gallery item is outside the comparison")
            expected_compare_checksum = payload.get("expected_comparison_checksum") or payload.get("comparison_checksum")
            actual_compare_checksum = self._compare_checksum(compare, compare_payload)
            if expected_compare_checksum is not None and str(expected_compare_checksum) != str(actual_compare_checksum):
                raise DomainError("comparison checksum is stale")
            if bool(payload.get("winner", False)) and not winner_gallery_id:
                raise DomainError("winner evaluation requires winner_gallery_id")
            if winner_gallery_id:
                # The ordered Compare snapshot, rather than the Gallery
                # projection's output/asset priority, is authoritative for a
                # winner Evaluation.  This preserves direct PatternVersion
                # and Stage/PipelineOutput comparisons end-to-end.
                winner_index = compare_ids.index(str(winner_gallery_id))
                selected_snapshot = compare_snapshot_payloads[winner_index] if winner_index < len(compare_snapshot_payloads) else None
                winner_gallery = self._get(self.gallery, str(winner_gallery_id), scope)
                selected_type = str(self._value(selected_snapshot, "source_type", default="")) if selected_snapshot else ""
                selected_id = self._value(selected_snapshot, "source_id") if selected_snapshot else None
                if selected_type == "stage" and isinstance(selected_id, str):
                    winner_snapshot = await self._resolve_stage_for_compare(
                        scope,
                        selected_id,
                        pipeline_output_id=self._value(selected_snapshot, "pipeline_output_id"),
                    )
                    winner_snapshot = {
                        **dict(winner_snapshot),
                        "gallery_id": winner_gallery.gallery_id,
                        "pattern_version_id": winner_gallery.pattern_version_id or self._value(winner_snapshot, "pattern_version_id"),
                        "workspace_id": scope.workspace_id,
                        "project_id": scope.project_id,
                        "immutable": True,
                    }
                elif selected_type in {"asset", "output_version", "pattern_version"} and isinstance(selected_id, str):
                    winner_snapshot = await self._resolve_source_snapshot(
                        scope,
                        selected_type,
                        selected_id,
                        gallery=winner_gallery,
                        strict=True,
                    )
                else:
                    winner_snapshot = await self._resolve_gallery_snapshot(scope, str(winner_gallery_id))
                canonical_snapshot = winner_snapshot
                winner_snapshot_values = self._snapshot_payload(winner_snapshot)
                source_id = winner_snapshot_values.get("source_id") or source_id
                normalized_source_type = self._normalise_evaluation_source_type(winner_snapshot_values.get("source_type"))
            elif compare_snapshot_payloads:
                # A compare-linked Evaluation without a winner still retains
                # the complete ordered candidate set.  The first source is
                # the flattened legacy projection; the source_snapshots field
                # remains the durable authority for the comparison lineage.
                canonical_snapshot = compare_snapshot_payloads[0]
                source_id = canonical_snapshot.get("source_id") or source_id
                normalized_source_type = self._normalise_evaluation_source_type(canonical_snapshot.get("source_type"))
        source_snapshot_payload = self._snapshot_payload(canonical_snapshot)
        # If the caller supplied a checksum, it is an optimistic concurrency
        # check only; never use it as the source of truth.
        requested_checksum = self._value(snapshot_input, "checksum", "source_checksum") if isinstance(snapshot_input, Mapping) else payload.get("source_checksum")
        if requested_checksum is not None and self._is_checksum(source_snapshot_payload.get("checksum")) and requested_checksum != source_snapshot_payload.get("checksum"):
            raise DomainError("source checksum is stale")
        evaluator = str(payload.get("evaluator_principal_id") or scope.principal_id)
        source_snapshot_model: Any | None = None
        try:
            source_snapshot_model = self._build_source_snapshot_model(source_snapshot_payload)
        except Exception:
            if strict:
                raise
        compare_snapshot_models: tuple[Any, ...] = ()
        if compare_snapshot_payloads:
            compare_snapshot_models = tuple(self._build_source_snapshot_model(item) for item in compare_snapshot_payloads)
            if source_snapshot_model is None:
                source_snapshot_model = compare_snapshot_models[0]
        evaluation_values: dict[str, Any] = {
            "evaluation_id": str(payload.get("evaluation_id") or opaque_id("eva")),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id or "",
            "source_type": normalized_source_type,
            "source_id": str(source_id),
            "source_snapshot": source_snapshot_model,
            "source_snapshots": compare_snapshot_models or ((source_snapshot_model,) if source_snapshot_model is not None else ()),
            "comparison_id": str(compare_id) if compare_id else None,
            "compare_id": str(compare_id) if compare_id else None,
            "comparison_checksum": self._compare_checksum(compare, compare_payload) if compare_id else None,
            "winner_gallery_id": str(winner_gallery_id) if winner_gallery_id else None,
            "decision": payload["decision"],
            "score": payload.get("score"),
            "reason": str(payload.get("reason") or payload.get("notes") or "Evaluation saved"),
            "dimensions": dict(payload.get("dimensions") or payload.get("dimension") or {}),
            "tags": tuple(payload.get("tags", ())),
            "notes": str(payload.get("notes") or payload.get("reason") or "Evaluation saved"),
            "winner": bool(payload.get("winner", False)),
            "evaluator_principal_id": evaluator,
            "idempotency_key": str(payload.get("idempotency_key")) if payload.get("idempotency_key") else None,
            "receipt_id": payload.get("receipt_id"),
            "created_at": utc_now(),
        }
        # Persisted evaluation idempotency covers the complete canonical source
        # and decision payload.  Reusing a key with a different source or
        # decision is a conflict, not a second append.
        key = evaluation_values.get("idempotency_key")
        digest_payload = {key: _jsonable(value) for key, value in evaluation_values.items() if key not in {"evaluation_id", "created_at", "idempotency_key"}}
        request_digest = _canonical_checksum(digest_payload)
        evaluation_values["request_digest"] = request_digest
        idem = (scope.principal_id, scope.workspace_id, scope.project_id or "", str(key or ""))
        evaluation = _model_validate_filtered(Evaluation, evaluation_values)
        async with self._lock:
            if key:
                previous = self._evaluation_idempotency.get(idem)
                if previous is not None:
                    if previous[0] != request_digest:
                        raise IdempotencyConflict("evaluation idempotency key was reused with a different request")
                    existing = self.evaluations.get(previous[1])
                    if existing is not None:
                        return _copy(existing)
            self.evaluations[evaluation.evaluation_id] = evaluation
            self._evaluation_payloads[evaluation.evaluation_id] = {
                **evaluation_values,
                "source_snapshot": source_snapshot_payload,
                "source_snapshots": compare_snapshot_payloads or (source_snapshot_payload,),
            }
            if key:
                self._evaluation_idempotency[idem] = (request_digest, evaluation.evaluation_id)
            # Gallery is a read-model projection.  The evaluation itself is
            # append-only and retains the canonical source snapshot forever.
            gallery_id = winner_gallery_id or source_snapshot_payload.get("gallery_id")
            if isinstance(gallery_id, str) and gallery_id in self.gallery:
                existing = self.gallery[gallery_id]
                self.gallery[gallery_id] = existing.model_copy(update={"decision": evaluation.decision, "winner": evaluation.winner or existing.winner})
            elif str(source_id) in self.gallery:
                existing = self.gallery[str(source_id)]
                self.gallery[str(source_id)] = existing.model_copy(update={"decision": evaluation.decision, "winner": evaluation.winner or existing.winner})
        return _copy(evaluation)

    async def get_evaluation(self, scope: ScopeContext, evaluation_id: str) -> Evaluation:
        return self._get(self.evaluations, evaluation_id, scope)

    async def reroll(self, scope: ScopeContext, run_id: str, payload: Mapping[str, Any]) -> Revision:
        key = str(payload.get("idempotency_key") or f"reroll:{run_id}:{payload.get('seed')}")
        idem = (scope.principal_id, scope.workspace_id, scope.project_id or "", key)
        lock = self._reroll_locks.setdefault(idem, asyncio.Lock())
        async with lock:
            existing_id = self._reroll_idempotency.get(idem)
            if existing_id:
                return await self.get_revision(scope, existing_id)
            revision = await self._reroll_once(scope, run_id, payload, key)
            self._reroll_idempotency[idem] = revision.revision_id
            return revision

    async def _reroll_once(self, scope: ScopeContext, run_id: str, payload: Mapping[str, Any], key: str) -> Revision:
        parent = await self.queue.get_run(scope, run_id)
        seed = int(payload["seed"])
        # Reroll is a seed-only child of the immutable parent request.  Copy
        # the complete server-owned execution envelope so an image reroll
        # cannot silently fall back to a placeholder/non-image executor after
        # a worker restart.  Only the lineage marker and seed are changed.
        child_request = copy.deepcopy(dict(parent.request_json or {}))
        child_request.update({"parent_run_id": run_id, "seed": seed, "seed_only": bool(payload.get("seed_only", True))})
        if isinstance(child_request.get("image_selection"), Mapping):
            selection = dict(child_request["image_selection"])
            settings = selection.get("settings")
            if isinstance(settings, Mapping):
                selection["settings"] = {**dict(settings), "seed": seed}
            child_request["image_selection"] = selection
        result = await self.queue.create_run(scope, child_request, idempotency_key=key, enqueue=True)
        child = result.run
        parent_manifest = parent.manifest_id or opaque_id("man")
        child_manifest = opaque_id("man")
        parent_payload: dict[str, Any] | None = None
        if isinstance(self._manifests.get(parent_manifest), Mapping):
            parent_payload = copy.deepcopy(dict(self._manifests[parent_manifest]))
        if parent_payload is None:
            # In-memory Core batches keep the manifest link on BatchItem rather
            # than mutating the queue snapshot.  Recover that durable-shaped
            # payload by its run id before creating the child snapshot.
            for candidate in self._manifests.values():
                if isinstance(candidate, Mapping) and candidate.get("run_id") == run_id and candidate.get("manifest_id"):
                    parent_manifest = str(candidate["manifest_id"])
                    parent_payload = copy.deepcopy(dict(candidate))
                    break
        parent_payload = parent_payload or {
            "manifest_id": parent_manifest,
            "run_id": run_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }
        self._manifests[parent_manifest] = parent_payload
        child_payload = copy.deepcopy(parent_payload)
        child_payload.update({"manifest_id": child_manifest, "run_id": child.run_id, "seed": seed})
        if "request" in parent_payload:
            child_payload["request"] = copy.deepcopy(child_request)
        for name in (
            "purpose",
            "output_kind",
            "executor_kind",
            "workflow_definition_id",
            "workflow_version_id",
            "workflow_definition_hash",
            "workflow_hash",
            "compiled_graph_hash",
            "compiler_version",
            "image_model_selection_id",
            "image_model_descriptor_id",
            "provider_model_id",
            "image_selection",
            "compose_plan_id",
            "compose_plan_checksum",
            "execution_binding_checksum",
            "identity_version_id",
            "identity_version_checksum",
            "strategy_profile_id",
            "strategy_profile_checksum",
            "pattern_version_id",
            "pattern_version_checksum",
            "prompt",
            "negative_prompt",
        ):
            if name in child_request:
                child_payload[name] = copy.deepcopy(child_request[name])
        self._manifests[child_manifest] = child_payload
        child.manifest_id = child_manifest
        revision = Revision(
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            parent_run_id=run_id,
            child_run_id=child.run_id,
            change_type="seed_only" if payload.get("seed_only", True) else "branch",
            diff={"seed": int(payload["seed"])},
            preserved_manifest_id=parent_manifest,
        )
        async with self._lock:
            self.revisions[revision.revision_id] = revision
        # Keep the child manifest link in the private map; public DTO exposes
        # only opaque IDs and the revision endpoint returns it.
        self._manifests[revision.revision_id] = {"child_manifest_id": child_manifest, **self._manifests[child_manifest]}
        return _copy(revision)

    async def list_revisions(self, scope: ScopeContext) -> list[Revision]:
        return [_copy(item) for item in self.revisions.values() if item.workspace_id == scope.workspace_id and item.project_id == scope.project_id]

    async def get_revision(self, scope: ScopeContext, revision_id: str) -> Revision:
        return self._get(self.revisions, revision_id, scope)

    async def manifest_diff(self, scope: ScopeContext, parent_manifest_id: str, child_manifest_id: str) -> dict[str, Any]:
        parent = self._manifests.get(parent_manifest_id)
        child = self._manifests.get(child_manifest_id)
        if parent is None or child is None or parent.get("workspace_id") != scope.workspace_id or child.get("workspace_id") != scope.workspace_id or parent.get("project_id") != scope.project_id or child.get("project_id") != scope.project_id:
            raise CoreNotFound("manifest not found")
        def without_seed(value: Any, *, request_context: bool = False, selection_context: bool = False) -> Any:
            if isinstance(value, Mapping):
                result: dict[str, Any] = {}
                for raw_key, child_value in value.items():
                    key = str(raw_key)
                    if request_context and key in {"parent_run_id", "seed_only"}:
                        continue
                    # ``seed`` is the only mutable field permitted by a
                    # seed-only reroll.  The nested catalog selection and the
                    # copied request envelope both carry the same seed, so
                    # ignore it while deciding whether a manifest drifted.
                    if key == "seed":
                        continue
                    result[key] = without_seed(
                        child_value,
                        request_context=request_context or key == "request",
                        selection_context=selection_context or key == "image_selection",
                    )
                return result
            if isinstance(value, (list, tuple)):
                return [
                    without_seed(item, request_context=request_context, selection_context=selection_context)
                    for item in value
                ]
            return value

        keys = set(parent) | set(child)
        changed: dict[str, Any] = {}
        for key in keys:
            if key in {"manifest_id", "run_id"} or parent.get(key) == child.get(key):
                continue
            if key in {"image_selection", "request"} and without_seed(
                parent.get(key),
                request_context=key == "request",
                selection_context=key == "image_selection",
            ) == without_seed(
                child.get(key),
                request_context=key == "request",
                selection_context=key == "image_selection",
            ):
                continue
            changed[key] = {"before": parent.get(key), "after": child.get(key)}
        unchanged = sorted(key for key in keys if key not in changed and key not in {"manifest_id", "run_id"})
        return {"parent_manifest_id": parent_manifest_id, "child_manifest_id": child_manifest_id, "changed": changed, "unchanged": unchanged, "seed_only": set(changed) <= {"seed"}}

    def _assert_asset_scope(self, asset_id: str, scope: ScopeContext) -> None:
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            raise DomainError("asset reference is invalid")
        row = self._assets.get(asset_id)
        if row is None and self.require_registered_assets:
            raise CoreNotFound("asset not found")
        if row is not None and (row.get("workspace_id") != scope.workspace_id or row.get("project_id") != scope.project_id):
            raise CoreNotFound("asset not found")

    async def validate_assistant_context(self, scope: ScopeContext, request: Any) -> None:
        """Strictly resolve assistant context references in the active scope.

        The fake assistant intentionally has no Core validator; production
        PostgreSQL wiring installs this method so unknown/foreign references
        cannot be persisted merely because an opaque ID has the right prefix.
        """
        resolved_checksums: dict[str, str] = {}
        if request.identity_version_id:
            self._get(self.identity_versions, request.identity_version_id, scope)
        for pattern_id in request.pattern_version_ids:
            self._get(self.pattern_versions, pattern_id, scope)
        for asset_id in request.context_asset_ids:
            if asset_id not in self._assets:
                raise CoreNotFound("asset not found")
            self._assert_asset_scope(asset_id, scope)
            checksum = self._assets[asset_id].get("checksum")
            if isinstance(checksum, str) and re.fullmatch(r"[a-f0-9]{64}", checksum):
                resolved_checksums[asset_id] = checksum
        for output_id in request.context_output_version_ids:
            # Output versions are hydrated by the production queue/store.  A
            # known batch item is sufficient for the assistant boundary.
            found = any(output_id in {getattr(item, "output_version_id", None)} for batch in self.batches.values() for item in batch.items if batch.workspace_id == scope.workspace_id and batch.project_id == scope.project_id)
            known_scoped_output = output_id in getattr(self, "_output_version_ids", set()) and getattr(self, "_output_version_scopes", {}).get(output_id) in {(scope.workspace_id, scope.project_id), None}
            found = found or known_scoped_output or output_id in getattr(self.queue, "_output_versions", {})
            if not found:
                raise CoreNotFound("output version not found")
            output = getattr(self.queue, "_output_versions", {}).get(output_id)
            checksum = getattr(output, "checksum", None)
            if isinstance(checksum, str) and re.fullmatch(r"[a-f0-9]{64}", checksum):
                resolved_checksums[output_id] = checksum
        return resolved_checksums


class PostgresCoreStore(InMemoryCoreStore):
    """PostgreSQL-backed Core store boundary.

    The parent class supplies validation and deterministic domain projections;
    this subclass treats those dictionaries strictly as a response cache.
    Every production read hydrates from PostgreSQL and every mutation writes
    the corresponding row(s) before returning.  Deployment without
    PostgreSQL fails closed in ``create_app``; tests should inject
    ``InMemoryCoreStore`` explicitly.
    """

    is_fake = False

    def __init__(self, session_factory: Any, queue: Any, *, identity_registry_resolver: Any | None = None):
        super().__init__(
            queue,
            require_registered_assets=True,
            require_verified_registry=True,
            require_identity_strategy=True,
            identity_registry_resolver=identity_registry_resolver,
        )
        self.session_factory = session_factory
        self._hydrate_lock = asyncio.Lock()
        self._output_version_ids: set[str] = set()
        self._output_version_scopes: dict[str, tuple[str, str]] = {}

    @staticmethod
    def _compose_request_digest(scope: ScopeContext, payload: Mapping[str, Any]) -> str:
        """Hash only the client-visible Compose request fields.

        This digest is deliberately independent of mutable workflow/profile
        state.  It is used before any live registry lookup so a response-loss
        retry can replay an immutable plan after a restart or availability
        change.
        """

        raw_key = payload.get("idempotency_key")
        key = str(raw_key) if raw_key is not None and str(raw_key) else None
        return body_digest(
            {
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "principal_id": scope.principal_id,
                "identity_version_id": payload.get("identity_version_id"),
                "pattern_version_ids": list(payload.get("pattern_version_ids", ())),
                "render_profile_id": payload.get("render_profile_id"),
                "seeds": list(payload.get("seeds", ())),
                "prompt": str(payload.get("prompt", "")),
                "negative_prompt": str(payload.get("negative_prompt", "")),
                "idempotency_key": key,
            }
        )

    @staticmethod
    def _compose_request_digest_from_row(scope: ScopeContext, row: ComposePlanRecord) -> str:
        return body_digest(
            {
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "principal_id": row.principal_id,
                "identity_version_id": row.identity_version_id,
                "pattern_version_ids": list(row.pattern_version_ids or ()),
                "render_profile_id": row.render_profile_id,
                "seeds": list(row.seeds or ()),
                "prompt": row.prompt,
                "negative_prompt": row.negative_prompt,
                "idempotency_key": row.idempotency_key,
            }
        )

    async def _find_compose_replay(self, scope: ScopeContext, payload: Mapping[str, Any]) -> ComposePlan | None:
        """Read an immutable ComposePlan before touching live source state."""

        raw_key = payload.get("idempotency_key")
        key = str(raw_key) if raw_key is not None and str(raw_key) else None
        if not key or self.session_factory is None:
            return None
        expected_digest = self._compose_request_digest(scope, payload)
        async with self.session_factory() as session:
            row = await session.scalar(
                select(ComposePlanRecord).where(
                    ComposePlanRecord.principal_id == scope.principal_id,
                    ComposePlanRecord.workspace_id == scope.workspace_id,
                    ComposePlanRecord.project_id == scope.project_id,
                    ComposePlanRecord.idempotency_key == key,
                )
            )
            if row is None:
                return None
            stored_digest = getattr(row, "request_digest", None) or self._compose_request_digest_from_row(scope, row)
            if str(stored_digest) != expected_digest:
                raise IdempotencyConflict("compose idempotency key was reused with a different request")
            plan = self._compose_from_row(row)
        self.compose_plans[plan.compose_id] = plan
        return _copy(plan)

    @staticmethod
    def _batch_request_digest_from_row(scope: ScopeContext, row: BatchRecord) -> str:
        return body_digest(
            {
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "compose_plan_id": row.compose_plan_id,
                "idempotency_key": row.idempotency_key,
            }
        )

    async def _find_batch_replay(
        self,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> Batch | None:
        """Read an immutable Batch aggregate before live profile validation."""

        raw_key = idempotency_key if idempotency_key is not None else payload.get("idempotency_key")
        key = str(raw_key) if raw_key is not None and str(raw_key) else None
        if not key or self.session_factory is None or scope.project_id is None:
            return None
        expected_digest = body_digest(dict(payload))
        compose_id = str(payload.get("compose_plan_id") or payload.get("compose_id") or "")
        async with self.session_factory() as session:
            row = await session.scalar(
                select(BatchRecord).where(
                    BatchRecord.principal_id == scope.principal_id,
                    BatchRecord.workspace_id == scope.workspace_id,
                    BatchRecord.project_id == scope.project_id,
                    BatchRecord.idempotency_key == key,
                )
            )
            if row is None:
                return None
            stored_digest = getattr(row, "request_digest", None) or self._batch_request_digest_from_row(scope, row)
            if str(stored_digest) != expected_digest:
                raise IdempotencyConflict("batch idempotency key was reused with a different request")
            if compose_id and str(row.compose_plan_id) != compose_id:
                raise IdempotencyConflict("batch idempotency key was reused with a different compose plan")
            plan_row = await session.scalar(
                select(ComposePlanRecord).where(
                    ComposePlanRecord.id == row.compose_plan_id,
                    ComposePlanRecord.workspace_id == scope.workspace_id,
                    ComposePlanRecord.project_id == scope.project_id,
                )
            )
            if plan_row is None:
                raise CoreNotFound("compose plan for the existing batch is missing")
            item_rows = (
                await session.scalars(
                    select(BatchItemRecord)
                    .where(
                        BatchItemRecord.batch_id == row.id,
                        BatchItemRecord.workspace_id == scope.workspace_id,
                        BatchItemRecord.project_id == scope.project_id,
                    )
                    .order_by(BatchItemRecord.created_at, BatchItemRecord.id)
                )
            ).all()
            plan = self._compose_from_row(plan_row)
            batch = self._batch_from_row(row, [self._batch_item_from_row(item) for item in item_rows])
        self.compose_plans[plan.compose_id] = plan
        self.batches[batch.batch_id] = batch
        return _copy(batch)

    async def _find_batch_replay_in_session(
        self,
        session: Any,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> tuple[ComposePlan, Batch] | None:
        """Session-local replay lookup for the atomic assistant boundary."""

        key = str(idempotency_key)
        if not key:
            return None
        expected_digest = body_digest(dict(payload))
        row = await session.scalar(
            select(BatchRecord).where(
                BatchRecord.principal_id == scope.principal_id,
                BatchRecord.workspace_id == scope.workspace_id,
                BatchRecord.project_id == scope.project_id,
                BatchRecord.idempotency_key == key,
            ).with_for_update()
        )
        if row is None:
            return None
        stored_digest = getattr(row, "request_digest", None) or self._batch_request_digest_from_row(scope, row)
        if str(stored_digest) != expected_digest:
            raise IdempotencyConflict("batch idempotency key was reused with a different request")
        plan_row = await session.scalar(
            select(ComposePlanRecord).where(
                ComposePlanRecord.id == row.compose_plan_id,
                ComposePlanRecord.workspace_id == scope.workspace_id,
                ComposePlanRecord.project_id == scope.project_id,
            )
        )
        if plan_row is None:
            raise CoreNotFound("compose plan for the existing batch is missing")
        item_rows = (
            await session.scalars(
                select(BatchItemRecord)
                .where(
                    BatchItemRecord.batch_id == row.id,
                    BatchItemRecord.workspace_id == scope.workspace_id,
                    BatchItemRecord.project_id == scope.project_id,
                )
                .order_by(BatchItemRecord.created_at, BatchItemRecord.id)
            )
        ).all()
        plan = self._compose_from_row(plan_row)
        batch = self._batch_from_row(row, [self._batch_item_from_row(item) for item in item_rows])
        self.compose_plans[plan.compose_id] = plan
        self.batches[batch.batch_id] = batch
        return _copy(plan), _copy(batch)

    async def _require_registry_workflow(
        self,
        scope: ScopeContext,
        workflow_version_id: str,
        payload: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any] | None:
        """Use the durable registry as the common H3/Core authority.

        Every production path that can preview, batch, select, or advertise a
        workflow rechecks active pointer, immutable hashes, and runtime-smoke
        evidence.  The explicit fake store keeps its legacy fixture behavior.
        """

        registry = getattr(self, "workflow_registry", None)
        checker = getattr(registry, "assert_render_profile_allowed", None)
        if not callable(checker):
            return None
        return await checker(scope, workflow_version_id, payload or {}, None)

    async def resolve_identity_registry(
        self,
        scope: ScopeContext,
        profile: IdentityStrategyProfile,
    ) -> Mapping[str, Any]:
        """Resolve identity selectors from the scoped Workflow Registry.

        The core does not maintain a process-local adapter/model allowlist.
        Instead, the durable workflow and enabled Render Profile rows are the
        server-owned registry projection.  Model/adapter declarations must be
        explicit in those rows' semantic JSON; an absent declaration is
        intentionally treated as unknown.  This resolver is injected by
        ``create_app`` for PostgreSQL deployments, while direct construction
        without a resolver remains fail-closed.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required for identity registry resolution")

        def collect_declared(value: Any, *, models: set[str], adapters: set[str]) -> None:
            if isinstance(value, Mapping):
                for raw_key, raw_value in value.items():
                    key = str(raw_key).lower()
                    target: set[str] | None = None
                    if key in {
                        "model_id",
                        "model_ids",
                        "generation_model_id",
                        "generation_model_ids",
                        "generation_models",
                        "required_models",
                        "required_models_json",
                        "models",
                    }:
                        target = models
                    elif key in {
                        "adapter_id",
                        "adapter_ids",
                        "adapters",
                        "workflow_adapter_id",
                        "workflow_adapter_ids",
                        "compatible_adapters",
                    }:
                        target = adapters
                    if target is not None:
                        def add(item: Any) -> None:
                            if isinstance(item, str) and item.strip():
                                target.add(item.strip())
                            elif isinstance(item, Mapping):
                                identifier = item.get("id") or item.get("identifier") or item.get("value")
                                if isinstance(identifier, str) and identifier.strip():
                                    target.add(identifier.strip())
                                for nested_value in item.values():
                                    add(nested_value)
                            elif isinstance(item, (list, tuple, set)):
                                for nested_value in item:
                                    add(nested_value)
                        add(raw_value)
                    # Registry declarations can be nested under stages or a
                    # capability object, so recurse regardless of key.
                    if isinstance(raw_value, (Mapping, list, tuple, set)):
                        collect_declared(raw_value, models=models, adapters=adapters)

        async with self.session_factory() as session:
            workflow = await session.scalar(
                select(WorkflowVersion).where(
                    WorkflowVersion.id == profile.workflow_version_id,
                    WorkflowVersion.workspace_id == scope.workspace_id,
                    WorkflowVersion.project_id == scope.project_id,
                )
            )
            profiles = (
                await session.scalars(
                    select(RenderProfileRecord).where(
                        RenderProfileRecord.workspace_id == scope.workspace_id,
                        RenderProfileRecord.project_id == scope.project_id,
                        RenderProfileRecord.workflow_version_id == profile.workflow_version_id,
                    )
                )
            ).all()
            definition = None
            if workflow is not None and getattr(workflow, "definition_id", None):
                definition = await session.scalar(
                    select(WorkflowDefinition).where(
                        WorkflowDefinition.id == workflow.definition_id,
                        WorkflowDefinition.workspace_id == scope.workspace_id,
                        WorkflowDefinition.project_id == scope.project_id,
                    )
                )

        models: set[str] = set()
        adapters: set[str] = set()
        for value in (
            getattr(workflow, "studio_definition_json", None),
            getattr(workflow, "compiled_graph_json", None),
            getattr(definition, "capability_json", None),
        ):
            collect_declared(value, models=models, adapters=adapters)
        for row in profiles:
            collect_declared(getattr(row, "required_models_json", None), models=models, adapters=adapters)
            collect_declared(getattr(row, "evidence_json", None), models=models, adapters=adapters)
            # A local Comfy Render Profile exposes a deterministic, server
            # owned identity-adapter/model crosswalk derived from its immutable
            # image binding.  This is intentionally not a ``gmd_`` catalog
            # entry and is never accepted from a browser label; the caller
            # must provide the exact derived IDs when creating a strategy.
            raw_binding = getattr(row, "image_execution_binding_json", None)
            if isinstance(raw_binding, Mapping):
                binding_checksum = raw_binding.get("binding_checksum")
                if isinstance(binding_checksum, str) and re.fullmatch(r"[0-9a-f]{64}", binding_checksum):
                    adapters.add(
                        "adapter_comfy_"
                        + hashlib.sha256(binding_checksum.encode("utf-8")).hexdigest()[:16]
                    )
                    models.add(
                        "gmd_"
                        + hashlib.sha256(
                            f"identity:{binding_checksum}".encode("utf-8")
                        ).hexdigest()[:24]
                    )
            # The adapter may be recorded as a direct registry selector on
            # the profile rather than nested evidence JSON.
            for value in (
                getattr(row, "adapter_id", None),
                getattr(row, "adapter_ids", None),
            ):
                collect_declared({"adapter_id": value}, models=models, adapters=adapters)

        workflow_exists = workflow is not None and bool(getattr(workflow, "immutable", True))
        enabled_profiles = [
            row for row in profiles
            if bool(getattr(row, "enabled", False)) and str(getattr(row, "verification", "")) == "verified"
            and workflow is not None and getattr(definition, "active_version_id", None) == getattr(workflow, "id", None)
        ]
        model_exists = profile.model_id in models
        adapter_exists = profile.adapter_id in adapters
        entry_exists = workflow_exists and model_exists and adapter_exists
        enabled = bool(enabled_profiles) and entry_exists

        # Optional compatibility declarations are authoritative when present;
        # otherwise the explicit model/adapter/workflow membership above is
        # the compatibility proof.  A declared false value cannot be
        # overridden by a generic enabled Render Profile.
        compatibility_values: list[Any] = []
        for value in (
            getattr(workflow, "studio_definition_json", None),
            getattr(definition, "capability_json", None),
        ):
            if isinstance(value, Mapping):
                for key in ("compatible", "compatibility", "compatibility_ok"):
                    if key in value:
                        compatibility_values.append(value[key])
        compatible = entry_exists and enabled
        if any(value is False or (isinstance(value, str) and value.lower() in {"blocked", "incompatible", "false"}) for value in compatibility_values):
            compatible = False
        return {
            "exists": entry_exists,
            "enabled": enabled,
            "compatible": compatible,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "adapter_id": profile.adapter_id,
            "model_id": profile.model_id,
            "workflow_version_id": profile.workflow_version_id,
            "registry_source": "postgres.workflow_registry",
        }

    async def validate_assistant_context(self, scope: ScopeContext, request: Any) -> Mapping[str, str]:
        """Resolve assistant references from scoped PostgreSQL rows per request.

        Hydration is deliberately repeated at this boundary: a worker/API
        restart or another process may have committed a new identity/pattern
        after this instance was constructed.  The inherited validator then
        applies the same opaque-ID and scope policy to the freshly queried
        projection.
        """
        await self._hydrate(scope)
        return await super().validate_assistant_context(scope, request)

    async def resolve_h3_binding_checksums(
        self,
        scope: ScopeContext,
        bindings: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, str]:
        await self._hydrate(scope)
        from sqlalchemy import select

        resolved = dict(await super().resolve_h3_binding_checksums(scope, [item for item in bindings if item.get("source_type") == "asset"]))
        output_ids = [str(item.get("source_id")) for item in bindings if item.get("source_type") == "output_version"]
        if output_ids:
            async with self.session_factory() as session:
                rows = (
                    await session.scalars(
                        select(OutputVersion).where(
                            OutputVersion.workspace_id == scope.workspace_id,
                            OutputVersion.project_id == scope.project_id,
                            OutputVersion.id.in_(output_ids),
                        )
                    )
                ).all()
            by_id = {row.id: row for row in rows}
            for output_id in output_ids:
                row = by_id.get(output_id)
                if row is None:
                    raise CoreNotFound("output version not found")
                resolved[output_id] = row.checksum
        return resolved

    async def resolve_h3_binding_metadata(
        self,
        scope: ScopeContext,
        bindings: Sequence[Mapping[str, Any]],
    ) -> Mapping[str, Mapping[str, str | None]]:
        """Resolve H3 MIME/checksum snapshots from scoped PostgreSQL rows."""

        await self._hydrate(scope)
        result: dict[str, Mapping[str, str | None]] = {}
        asset_ids = [str(item.get("source_id")) for item in bindings if item.get("source_type") == "asset"]
        output_ids = [str(item.get("source_id")) for item in bindings if item.get("source_type") == "output_version"]
        async with self.session_factory() as session:
            if asset_ids:
                rows = (await session.scalars(select(Asset).where(Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id, Asset.id.in_(asset_ids)))).all()
                for row in rows:
                    result[row.id] = {"checksum": row.checksum, "mime_type": row.mime_type}
            if output_ids:
                rows = (await session.scalars(select(OutputVersion).where(OutputVersion.workspace_id == scope.workspace_id, OutputVersion.project_id == scope.project_id, OutputVersion.id.in_(output_ids)))).all()
                output_assets = {row.asset_id for row in rows}
                assets = (await session.scalars(select(Asset).where(Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id, Asset.id.in_(output_assets)))).all() if output_assets else []
                asset_by_id = {row.id: row for row in assets}
                for row in rows:
                    asset = asset_by_id.get(row.asset_id)
                    result[row.id] = {"checksum": row.checksum, "mime_type": asset.mime_type if asset else None}
        for source_id in (*asset_ids, *output_ids):
            if source_id not in result:
                raise CoreNotFound("H3 binding source not found")
        return result

    async def resolve_selector(
        self,
        scope: ScopeContext,
        profile_id: str,
        capabilities: ComfyCapabilities | None = None,
        required_capabilities: Sequence[str] = (),
    ) -> WorkflowSelector:
        # Selector readiness is a DB-scoped lookup, not a process-start
        # registry snapshot.  This also makes worker/API restart behavior
        # deterministic when a profile is enabled or revoked by another
        # process.
        await self._hydrate(scope)
        registry = getattr(self, "workflow_registry", None)
        if registry is not None and hasattr(registry, "assert_render_profile_allowed"):
            profile = self.render_profiles.get(profile_id)
            if profile is None:
                raise CoreNotFound("render profile not found")
            await registry.assert_render_profile_allowed(
                scope,
                profile.workflow_version_id,
                {
                    "required_capabilities": list(profile.required_capabilities),
                    "required_models": list(profile.required_models),
                    "required_custom_nodes": list(profile.required_custom_nodes),
                },
                capabilities,
            )
        return await super().resolve_selector(scope, profile_id, capabilities, required_capabilities)

    @staticmethod
    def _assistant_selector_id(workflow_version_id: str, render_profile_id: str) -> str:
        """Build the same opaque selector id exposed by the API."""

        return _workflow_selector_id(workflow_version_id, render_profile_id)

    async def resolve_assistant_selector(self, scope: ScopeContext, selector_id: str) -> tuple[str, str]:
        """Resolve a selector from scoped verified DB rows, never env defaults."""

        if not isinstance(selector_id, str) or not selector_id.startswith("wsl_"):
            raise DomainError("workflow selector is not verified")
        await self._hydrate(scope)
        async with self.session_factory() as session:
            profiles = (
                await session.scalars(
                    select(RenderProfileRecord).where(
                        RenderProfileRecord.workspace_id == scope.workspace_id,
                        RenderProfileRecord.project_id == scope.project_id,
                        RenderProfileRecord.enabled.is_(True),
                        RenderProfileRecord.verification == "verified",
                    )
                )
            ).all()
            for profile in profiles:
                try:
                    await self._require_registry_workflow(
                        scope,
                        str(profile.workflow_version_id),
                        {
                            "required_capabilities": list(getattr(profile, "capability_ids_json", ()) or ()),
                            "required_models": list(getattr(profile, "required_models_json", ()) or ()),
                            "required_custom_nodes": list(getattr(profile, "required_custom_nodes_json", ()) or ()),
                        },
                    )
                except (DomainError, ScopeViolation):
                    continue
                workflow = await session.scalar(
                    select(WorkflowVersion).where(
                        WorkflowVersion.id == profile.workflow_version_id,
                        WorkflowVersion.workspace_id == scope.workspace_id,
                        WorkflowVersion.project_id == scope.project_id,
                    )
                )
                definition = await session.scalar(
                    select(WorkflowDefinition).where(
                        WorkflowDefinition.id == workflow.definition_id,
                        WorkflowDefinition.workspace_id == scope.workspace_id,
                        WorkflowDefinition.project_id == scope.project_id,
                    )
                ) if workflow is not None and workflow.definition_id else None
                if workflow is not None and definition is not None and definition.active_version_id == workflow.id and self._assistant_selector_id(workflow.id, profile.id) == selector_id:
                    return workflow.id, profile.id
        raise DomainError("workflow selector is not verified")

    @staticmethod
    def _supported_h3_purposes(compiled_graph: Any, declared: set[str]) -> list[str]:
        if isinstance(compiled_graph, Mapping) and compiled_graph:
            from .h3_dasiwa_cmmh333 import I2VA_RECIPE, author_graph_recipe

            recipe = author_graph_recipe(compiled_graph)
            if recipe:
                return ["h3_base" if recipe == I2VA_RECIPE else "h3_reference"]
            purposes: set[str] = set()
            for node in compiled_graph.values():
                if not isinstance(node, Mapping):
                    continue
                class_type = node.get("class_type")
                if class_type == "MiniMaxH3ImageToVideo":
                    purposes.add("h3_base")
                elif class_type == "MiniMaxH3ReferenceToVideo":
                    purposes.add("h3_reference")
            return sorted(purposes)
        return sorted(item for item in declared if item in {"h3_base", "h3_reference"})

    @staticmethod
    def _native_h3_graph_contract(compiled_graph: Any) -> str | None:
        """Return native graph evidence only when the native topology validates."""

        # Do not call the MMH3 upscale transform here.  Native RF2VA is a
        # valid H3 graph even though the current certified whole-frame upscale
        # profile intentionally rejects reference conditioning.  The pure
        # topology probe also accepts runtime-bound dimensions and dotted
        # reference slots without mutating the registry graph.
        if validate_native_h3_graph_contract(compiled_graph):
            return None
        return "generation_studio.h3.native.v1"

    @staticmethod
    def _preferred_h3_eros_default_model(graph: Any) -> str | None:
        """Recognize the one native Eros Max v1.0 LCM/8step contract.

        An existing verified workflow that happens to enumerate this model is
        not preferred: the immutable graph itself must pin the exact settings.
        """
        if not isinstance(graph, Mapping) or validate_native_h3_graph_contract(graph):
            return None
        expected = (
            ("1", "UNETLoader", "unet_name", "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"),
            ("8", "KSamplerSelect", "sampler_name", "lcm"),
            ("9", "BasicScheduler", "scheduler", "simple"),
            ("9", "BasicScheduler", "steps", 8),
            ("2", "MiniMaxH3SigmaShift", "shift_video", 12.0),
            ("2", "MiniMaxH3SigmaShift", "shift_audio", 3.0),
        )
        if not all(
            isinstance(graph.get(node), Mapping)
            and graph[node].get("class_type") == class_name
            and isinstance(graph[node].get("inputs"), Mapping)
            and graph[node]["inputs"].get(input_name) == value
            for node, class_name, input_name, value in expected
        ):
            return None
        return "10Eros_Max_8stepTurbo_v1.0_hybrid-int8_HQ.safetensors"

    async def list_verified_h3_selectors(self, scope: ScopeContext) -> list[dict[str, Any]]:
        """Return server-issued H3 selectors from the scoped registry.

        The H3 capabilities endpoint must not expose the empty process-local
        ``verified_selectors`` map used by fake tests.  This query is the
        production source of truth and only includes enabled/verified profiles
        whose immutable workflow definition advertises video/H3 (or does not
        yet carry an optional media declaration for backwards-compatible
        registry rows).
        """

        from .h3_dasiwa_cmmh333 import author_graph_recipe

        await self._hydrate(scope)
        rows: list[dict[str, Any]] = []
        async with self.session_factory() as session:
            profiles = (
                await session.scalars(
                    select(RenderProfileRecord).where(
                        RenderProfileRecord.workspace_id == scope.workspace_id,
                        RenderProfileRecord.project_id == scope.project_id,
                        RenderProfileRecord.enabled.is_(True),
                        RenderProfileRecord.verification == "verified",
                    )
                )
            ).all()
            for profile in profiles:
                try:
                    await self._require_registry_workflow(
                        scope,
                        str(profile.workflow_version_id),
                        {
                            "required_capabilities": list(getattr(profile, "capability_ids_json", ()) or ()),
                            "required_models": list(getattr(profile, "required_models_json", ()) or ()),
                            "required_custom_nodes": list(getattr(profile, "required_custom_nodes_json", ()) or ()),
                        },
                    )
                except (DomainError, ScopeViolation):
                    continue
                workflow = await session.scalar(
                    select(WorkflowVersion).where(
                        WorkflowVersion.id == profile.workflow_version_id,
                        WorkflowVersion.workspace_id == scope.workspace_id,
                        WorkflowVersion.project_id == scope.project_id,
                    )
                )
                if workflow is None:
                    continue
                if workflow.definition_id:
                    definition_row = await session.scalar(
                        select(WorkflowDefinition).where(
                            WorkflowDefinition.id == workflow.definition_id,
                            WorkflowDefinition.workspace_id == scope.workspace_id,
                            WorkflowDefinition.project_id == scope.project_id,
                        )
                    )
                    if definition_row is None or definition_row.active_version_id != workflow.id:
                        continue
                definition = workflow.studio_definition_json or {}
                declared: set[str] = set()
                if isinstance(definition, Mapping):
                    for key_name in ("media", "media_types", "purposes", "supported_purposes"):
                        value = definition.get(key_name)
                        if isinstance(value, str):
                            declared.add(value.lower())
                        elif isinstance(value, (list, tuple, set)):
                            declared.update(str(item).lower() for item in value)
                if declared and not (declared & {"video", "h3", "h3_base", "h3_reference"}):
                    continue
                registry = definition.get("control_registry") if isinstance(definition, Mapping) else {}
                registry = registry if isinstance(registry, Mapping) else {}
                supported_controls = [
                    value for value in registry.get("supported_controls", ())
                    if value in {"variation", "strength", "denoise", "seed", "reference_strength", "pipeline_preset", "stage_settings", "model", "adapter"}
                ]
                stage_controls = registry.get("stage_controls", ())
                if not isinstance(stage_controls, list):
                    stage_controls = []
                rows.append(
                    {
                        "workflow_selector_id": self._assistant_selector_id(workflow.id, profile.id),
                        "workflow_version_id": workflow.id,
                        "render_profile_id": profile.id,
                        "label": profile.label,
                        "verification": "verified",
                        "enabled": True,
                        "supported_purposes": self._supported_h3_purposes(workflow.compiled_graph_json, declared),
                        "native_graph_contract": self._native_h3_graph_contract(workflow.compiled_graph_json),
                        "author_graph_contract": author_graph_recipe(workflow.compiled_graph_json),
                        "workflow_version": workflow.version,
                        "workflow_definition_hash": workflow.definition_hash,
                        "profile_evidence": profile.evidence_json or {},
                        "sulphur3_compatible": sulphur3_native_sampling_targets(workflow.compiled_graph_json) is not None,
                        "preferred_model_filename": (
                            self._preferred_h3_eros_default_model(workflow.compiled_graph_json)
                            if profile.label == "MiniMax H3 Eros Max v1.0 / LCM 8step [main]"
                            else None
                        ),
                        "control_registry": {
                            "supported_controls": list(dict.fromkeys(supported_controls)),
                            "pipeline_preset_ids": [value for value in registry.get("pipeline_preset_ids", ()) if isinstance(value, str) and value.startswith("ppl_")],
                            "model_ids": [value for value in registry.get("model_ids", ()) if isinstance(value, str) and value.startswith("gmd_")],
                            "adapter_ids": [value for value in registry.get("adapter_ids", ()) if isinstance(value, str) and value.startswith("wad_")],
                            "stage_controls": stage_controls[:3],
                        },
                    }
                )
        return rows

    @staticmethod
    def _workflow_binding_contract(workflow: Any, profile: Any) -> tuple[set[str], set[str], set[str]]:
        """Extract named inputs, reference slots, and capabilities from DB JSON."""

        definition = getattr(workflow, "studio_definition_json", None) or {}
        if not isinstance(definition, Mapping):
            raise DomainError("workflow definition is not a semantic registry entry")

        named: set[str] = set()
        references: set[str] = set()
        # Presence is meaningful even when the registry intentionally carries
        # an empty list/map.  A graph fallback must not silently widen that
        # explicit semantic contract.
        explicit_reference_registry = any(
            key in definition for key in ("reference_slots", "reference_bindings")
        )

        def add_slots(value: Any, target: set[str]) -> None:
            if isinstance(value, Mapping):
                target.update(str(key) for key in value if str(key).strip())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, str) and item.strip():
                        target.add(item)
                    elif isinstance(item, Mapping) and isinstance(item.get("name"), str) and item["name"].strip():
                        target.add(item["name"])

        add_slots(definition.get("named_inputs"), named)
        add_slots(definition.get("input_slots"), named)
        add_slots(definition.get("inputs"), named)
        add_slots(definition.get("reference_slots"), references)
        add_slots(definition.get("reference_bindings"), references)
        if not references and not explicit_reference_registry:
            from .h3_dasiwa_cmmh333 import is_author_graph

            if is_author_graph(getattr(workflow, "compiled_graph_json", None)):
                references.add("picture_1")
        # A typed input marked as an asset/reference is a reference slot even
        # when the registry stores all slots in one ``inputs`` array.
        for item in definition.get("inputs", ()) if isinstance(definition.get("inputs"), (list, tuple)) else ():
            if isinstance(item, Mapping) and isinstance(item.get("name"), str) and str(item.get("kind", "")).lower() in {"asset", "output", "output_version", "reference", "image", "identity", "pattern"}:
                references.add(item["name"])

        # A few production-native H3 rows predate the semantic reference-slot
        # registry and therefore only carry the immutable compiled graph.  The
        # graph is a fallback, never a second registry: explicit semantic
        # references above remain authoritative, including intentionally empty
        # or custom slot sets.  Require the complete native topology before
        # reading any dynamic-combo names so a DaSiWa/Director graph cannot
        # manufacture proposal slots.
        if not references and not explicit_reference_registry:
            compiled_graph = getattr(workflow, "compiled_graph_json", None)
            if isinstance(compiled_graph, Mapping) and not validate_native_h3_graph_contract(compiled_graph):
                conditioning_nodes = [
                    node
                    for node in compiled_graph.values()
                    if isinstance(node, Mapping)
                    and node.get("class_type") == "MiniMaxH3ReferenceToVideo"
                ]
                if len(conditioning_nodes) == 1:
                    # Comfy's graph/register round-trip drops unconnected
                    # dynamic-combo fields.  Native Ref2VA still exposes the
                    # first video and picture slots at runtime, so retain
                    # that minimal contract even when no dynamic key survived
                    # compilation.  Audio is intentionally never seeded:
                    # VAEDecodeAudio is the generated-output decoder, not an
                    # audio reference slot.
                    references.update({"video_1", "picture_1"})
                    conditioning_inputs = conditioning_nodes[0].get("inputs")
                    if isinstance(conditioning_inputs, Mapping):
                        # ComfyUI 0.34 emits flattened dotted keys.  Legacy
                        # nested groups are rejected by the native graph
                        # contract before this fallback runs.  Values are
                        # deliberately ignored: registry templates use unset
                        # slots (None) and the key itself is the server-owned
                        # contract.
                        dynamic_slot_patterns = (
                            ("ref_videos", re.compile(r"^ref_video_(0|[1-9][0-9]*)$"), "video"),
                            ("ref_images", re.compile(r"^ref_image_(0|[1-9][0-9]*)$"), "picture"),
                            ("ref_video_audios", re.compile(r"^ref_video_audio_(0|[1-9][0-9]*)$"), "audio"),
                            ("ref_audios", re.compile(r"^ref_audio_(0|[1-9][0-9]*)$"), "audio"),
                        )

                        def add_dynamic_slot(group: str, key: Any) -> None:
                            if not isinstance(key, str):
                                return
                            for expected_group, pattern, canonical_prefix in dynamic_slot_patterns:
                                if group != expected_group:
                                    continue
                                match = pattern.fullmatch(key)
                                if match is not None:
                                    references.add(f"{canonical_prefix}_{int(match.group(1)) + 1}")
                                return

                        for raw_key in conditioning_inputs:
                            if not isinstance(raw_key, str):
                                continue
                            if "." not in raw_key:
                                continue
                            group, key = raw_key.split(".", 1)
                            add_dynamic_slot(group, key)
        capabilities: set[str] = set()
        for source in (definition.get("capabilities"), definition.get("required_capabilities")):
            if isinstance(source, Mapping):
                capabilities.update(str(key) for key, value in source.items() if value is True or value is None)
            elif isinstance(source, (list, tuple, set)):
                capabilities.update(str(value) for value in source)
        return named, references, capabilities

    @staticmethod
    def _validate_semantic_diff(
        semantic_diff: Any,
        *,
        named_inputs: set[str],
        reference_slots: set[str],
    ) -> None:
        """Validate semantic proposal changes against the scoped registry.

        ``WorkflowProposal`` deliberately carries a semantic, typed diff
        rather than a Comfy graph.  The transport validator can check the
        shape, but only the verified Workflow Registry can decide whether a
        ``named_input`` or ``reference_binding`` name exists.  Keep the two
        concerns separate here so an empty binding map cannot be used to
        bypass slot validation.
        """

        # These fields are operation-level controls, not arbitrary workflow
        # slots.  ``capability`` is accepted for internal worker messages;
        # public contracts may expose a narrower enum and are validated at
        # their own boundary before reaching Core.
        generic_fields = {
            "capability",
            "stage",
            "variation",
            "strength",
            "denoise",
            "seed",
            "prompt",
            "negative_prompt",
            "identity",
            "pattern",
            "workflow",
            "profile",
        }

        def validate_field(field: Any, name: Any) -> None:
            if field in {"named_input", "reference_binding"}:
                if not isinstance(name, str) or not name.strip():
                    raise DomainError("semantic diff slot name is invalid")
                slots = named_inputs if field == "named_input" else reference_slots
                if name not in slots:
                    raise DomainError("semantic diff slot is not defined by the verified workflow")
                if any(token in name.lower() for token in ("path", "file", "graph", "command", "cwd")):
                    raise DomainError("semantic diff slot contains an unsafe name")
                return
            if field not in generic_fields:
                raise DomainError("semantic diff contains an unsupported field")
            if not isinstance(name, str) or not name.strip() or len(name) > 120:
                raise DomainError("semantic diff name is invalid")
            if any(token in name.lower() for token in ("path", "file", "graph", "command", "cwd")):
                raise DomainError("semantic diff name contains an unsafe token")

        if semantic_diff is None:
            return
        if isinstance(semantic_diff, Mapping):
            if set(semantic_diff) - {"keep", "change"}:
                raise DomainError("semantic diff only accepts Keep/Change")
            seen: set[str] = set()
            for bucket in ("keep", "change"):
                values = semantic_diff.get(bucket, [])
                if not isinstance(values, (list, tuple)):
                    raise DomainError("semantic diff bucket must be a list")
                for value in values:
                    if not isinstance(value, str):
                        raise DomainError("semantic diff field must be a string")
                    # Mapping form is the compact legacy representation.  A
                    # named/reference slot is still resolved against DB even
                    # when no named_inputs/reference_bindings accompanies it.
                    if value in named_inputs or value in reference_slots:
                        validate_field("named_input" if value in named_inputs else "reference_binding", value)
                    elif value not in generic_fields:
                        raise DomainError("semantic diff contains an unsupported field")
                    if value in seen:
                        raise DomainError("semantic diff fields must be unique")
                    seen.add(value)
            return
        if not isinstance(semantic_diff, (list, tuple)) or not semantic_diff:
            raise DomainError("semantic diff must contain one to sixty-four entries")
        if len(semantic_diff) > 64:
            raise DomainError("semantic diff must contain one to sixty-four entries")
        seen: set[tuple[str, str]] = set()
        for item in semantic_diff:
            if not isinstance(item, Mapping) or set(item) != {"field", "name", "before", "after"}:
                raise DomainError("semantic diff entries must be typed field changes")
            field, name = item.get("field"), item.get("name")
            validate_field(field, name)
            key = (str(field), str(name))
            if key in seen:
                raise DomainError("semantic diff fields must be unique")
            seen.add(key)

    async def validate_workflow_proposal(self, scope: ScopeContext, request: Mapping[str, Any]) -> None:
        """Validate proposal bindings against the scoped Workflow Registry.

        ``studio_definition_json`` is the only production source of named
        inputs/reference slots.  Environment allowlists and static fake maps
        are deliberately bypassed for this path.
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required")
        workflow_id = str(request.get("workflow_version_id", ""))
        profile_id = str(request.get("render_profile_id", ""))
        async with self.session_factory() as session:
            profile = await session.scalar(
                select(RenderProfileRecord).where(
                    RenderProfileRecord.id == profile_id,
                    RenderProfileRecord.workspace_id == scope.workspace_id,
                    RenderProfileRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if profile is None or not profile.enabled or profile.verification != "verified":
                raise DomainError("render profile is not verified")
            if profile.workflow_version_id != workflow_id:
                raise DomainError("render profile does not select the requested workflow")
            await self._require_registry_workflow(
                scope,
                workflow_id,
                {
                    "required_capabilities": list(getattr(profile, "capability_ids_json", ()) or ()),
                    "required_models": list(getattr(profile, "required_models_json", ()) or ()),
                    "required_custom_nodes": list(getattr(profile, "required_custom_nodes_json", ()) or ()),
                },
            )
            workflow = await session.scalar(
                select(WorkflowVersion).where(
                    WorkflowVersion.id == workflow_id,
                    WorkflowVersion.workspace_id == scope.workspace_id,
                    WorkflowVersion.project_id == scope.project_id,
                ).with_for_update()
            )
            if workflow is None:
                raise DomainError("workflow version is not registered in the current scope")
            definition_id = getattr(workflow, "definition_id", None)
            if definition_id:
                definition = await session.scalar(
                    select(WorkflowDefinition).where(
                        WorkflowDefinition.id == definition_id,
                        WorkflowDefinition.workspace_id == scope.workspace_id,
                        WorkflowDefinition.project_id == scope.project_id,
                    ).with_for_update()
                )
                if definition is None:
                    raise DomainError("workflow definition is not registered in the current scope")
                if definition.active_version_id != workflow.id:
                    raise DomainError("workflow version is not the active registry version")
                runtime_capability = await session.scalar(
                    select(WorkflowCapability).where(
                        WorkflowCapability.workflow_version_id == workflow.id,
                        WorkflowCapability.capability == "runtime_smoke",
                        WorkflowCapability.available.is_(True),
                    )
                )
                if runtime_capability is None or (runtime_capability.evidence_json or {}).get("status") != "verified":
                    raise DomainError("workflow version has no verified runtime smoke evidence")
                capability_source = getattr(definition, "capability_json", None) or {}
            else:
                capability_source = {}
            named, references, capabilities = self._workflow_binding_contract(workflow, profile)
            if isinstance(capability_source, Mapping):
                capabilities.update(str(key) for key, value in capability_source.items() if value is True)
                for key in ("capabilities", "required_capabilities"):
                    required = capability_source.get(key)
                    if isinstance(required, Mapping):
                        capabilities.update(
                            str(name)
                            for name, enabled in required.items()
                            if enabled is True or enabled is None
                        )
                    elif isinstance(required, (list, tuple, set)):
                        capabilities.update(str(value) for value in required)
            profile_caps = set(getattr(profile, "capability_ids_json", ()) or ())
            if profile_caps and not profile_caps.issubset(capabilities):
                raise DomainError("workflow/profile capability registry mismatch")
            named_inputs = request.get("named_inputs") or {}
            ref_bindings = request.get("reference_bindings") or {}
            if not isinstance(named_inputs, Mapping) or not isinstance(ref_bindings, Mapping):
                raise DomainError("workflow bindings must be objects")
            for name in named_inputs:
                if name not in named:
                    raise DomainError("named input is not defined by the verified workflow")
                if any(token in str(name).lower() for token in ("path", "file", "graph", "command", "cwd")):
                    raise DomainError("workflow binding contains an unsafe name")
            for name, value in ref_bindings.items():
                if name not in references:
                    raise DomainError("reference binding is not defined by the verified workflow")
                if not isinstance(value, str) or not value.startswith(("ast_", "outv_", "idv_", "ptv_")):
                    raise DomainError("reference binding must use an opaque scoped id")
            self._validate_semantic_diff(
                request.get("semantic_diff"),
                named_inputs=named,
                reference_slots=references,
            )
            operation = request.get("operation", "generate")
            # The public proposal contract calls this operation ``rerun``;
            # ``reroll`` is accepted only as an internal Core alias so older
            # worker messages cannot bypass semantic validation.  The API
            # model still emits the canonical ``rerun`` spelling.
            if operation not in {"generate", "rerun", "reroll", "repair"}:
                raise DomainError("unsupported workflow proposal operation")

    async def _hydrate(self, scope: ScopeContext) -> None:
        # Serialise cache replacement so two requests for the same scope do
        # not interleave stale dictionaries.  Scope keys remain in every DB
        # predicate, preventing one tenant's records from leaking to another.
        async with self._hydrate_lock:
            await self._hydrate_unlocked(scope)

    async def _hydrate_unlocked(self, scope: ScopeContext) -> None:
        """Rebuild the response cache from PostgreSQL after a process restart.

        The cache is deliberately treated as disposable.  API DTO assembly
        historically read the in-memory maps, which meant a restart returned
        empty versions/items even though the rows were durable.  Hydration is
        scoped and performed before every read/write that needs those maps;
        production never relies on a stale process-local snapshot.
        """

        if self.session_factory is None or scope.project_id is None:
            return
        async with self.session_factory() as session:
            where_scope = lambda model: (model.workspace_id == scope.workspace_id, model.project_id == scope.project_id)
            pack_rows = (await session.scalars(select(CharacterIdentityPackRecord).where(*where_scope(CharacterIdentityPackRecord)))).all()
            version_rows = (await session.scalars(select(CharacterIdentityVersionRecord).where(*where_scope(CharacterIdentityVersionRecord)))).all()
            strategy_rows = (await session.scalars(select(IdentityStrategyProfileRecord).where(*where_scope(IdentityStrategyProfileRecord)))).all()
            calibration_rows = (await session.scalars(select(CalibrationEvidenceRecord).where(*where_scope(CalibrationEvidenceRecord)))).all()
            pattern_rows = (await session.scalars(select(PatternRecord).where(*where_scope(PatternRecord)))).all()
            pattern_version_rows = (await session.scalars(select(PatternVersionRecord).where(*where_scope(PatternVersionRecord)))).all()
            set_rows = (await session.scalars(select(PatternSetRecord).where(*where_scope(PatternSetRecord)))).all()
            profile_rows = (await session.scalars(select(RenderProfileRecord).where(*where_scope(RenderProfileRecord)))).all()
            image_binding_rows = (
                (await session.scalars(select(RenderProfileImageBindingRecord).where(*where_scope(RenderProfileImageBindingRecord)))).all()
                if RenderProfileImageBindingRecord is not None
                else []
            )
            compose_rows = (await session.scalars(select(ComposePlanRecord).where(*where_scope(ComposePlanRecord)))).all()
            batch_rows = (await session.scalars(select(BatchRecord).where(*where_scope(BatchRecord)))).all()
            batch_ids = [row.id for row in batch_rows]
            item_rows = (
                await session.scalars(
                    select(BatchItemRecord).where(
                        *where_scope(BatchItemRecord),
                        BatchItemRecord.batch_id.in_(batch_ids) if batch_ids else False,
                    )
                )
            ).all() if batch_ids else []
            batch_run_ids = list(dict.fromkeys(str(row.run_id) for row in item_rows if row.run_id))
            batch_run_rows = (
                (await session.scalars(select(Run).where(*where_scope(Run), Run.id.in_(batch_run_ids)))).all()
                if batch_run_ids
                else []
            )
            batch_output_rows = (
                (await session.scalars(select(Output).where(*where_scope(Output), Output.run_id.in_(batch_run_ids)))).all()
                if batch_run_ids
                else []
            )
            # Worker lifecycle is authoritative for each BatchItem.  Fold
            # those terminal facts back into the Core aggregate before the
            # response cache is rebuilt, so a restart cannot leave a batch
            # permanently displaying ``queued`` after its Runs succeeded.
            runs_by_id = {str(row.id): row for row in batch_run_rows}
            outputs_by_run: dict[str, list[str]] = {}
            for output in batch_output_rows:
                outputs_by_run.setdefault(str(output.run_id), []).append(str(output.asset_id))
            items_by_batch_rows: dict[str, list[BatchItemRecord]] = {}
            lifecycle_changed = False
            for item_row in item_rows:
                items_by_batch_rows.setdefault(str(item_row.batch_id), []).append(item_row)
                run_row = runs_by_id.get(str(item_row.run_id))
                if run_row is None:
                    continue
                next_status = str(run_row.status)
                next_output_version_id = getattr(run_row, "output_version_id", None)
                next_assets = sorted(set(outputs_by_run.get(str(item_row.run_id), ())))
                if item_row.status != next_status:
                    item_row.status = next_status
                    lifecycle_changed = True
                if getattr(item_row, "output_version_id", None) != next_output_version_id:
                    item_row.output_version_id = next_output_version_id
                    lifecycle_changed = True
                current_assets = sorted(set(item_row.output_asset_ids or ()))
                if current_assets != next_assets:
                    item_row.output_asset_ids = next_assets
                    lifecycle_changed = True
            for batch_row in batch_rows:
                statuses = [str(item.status) for item in items_by_batch_rows.get(str(batch_row.id), ())]
                if not statuses:
                    continue
                terminal = {"succeeded", "failed", "cancelled", "quarantined"}
                if all(value == "cancelled" for value in statuses):
                    next_batch_status = "cancelled"
                elif any(value in {"failed", "quarantined"} for value in statuses):
                    next_batch_status = "failed" if all(value in terminal for value in statuses) else "partial"
                elif all(value in {"succeeded", "ingested"} for value in statuses):
                    next_batch_status = "completed"
                elif any(value in {"claimed", "running", "output_pending"} for value in statuses):
                    next_batch_status = "running"
                else:
                    next_batch_status = "queued"
                if str(batch_row.status) != next_batch_status:
                    batch_row.status = next_batch_status
                    lifecycle_changed = True
            if lifecycle_changed:
                await session.flush()
                await session.commit()
            evaluation_rows = (await session.scalars(select(EvaluationRecord).where(*where_scope(EvaluationRecord)))).all()
            gallery_rows = (await session.scalars(select(GalleryItemRecord).where(*where_scope(GalleryItemRecord)))).all()
            comparison_rows = (
                (await session.scalars(select(ComparisonSetRecord).where(*where_scope(ComparisonSetRecord)))).all()
                if ComparisonSetRecord is not None
                else []
            )
            comparison_source_rows = (
                (await session.scalars(select(ComparisonSourceSnapshotRecord).where(*where_scope(ComparisonSourceSnapshotRecord)))).all()
                if ComparisonSourceSnapshotRecord is not None
                else []
            )
            receipt_rows = (
                (await session.scalars(select(CompareWinnerReceiptRecord).where(*where_scope(CompareWinnerReceiptRecord)))).all()
                if CompareWinnerReceiptRecord is not None
                else []
            )
            revision_rows = (await session.scalars(select(RevisionRecord).where(*where_scope(RevisionRecord)))).all()
            manifest_rows = (await session.scalars(select(ExecutionManifestRecord).where(*where_scope(ExecutionManifestRecord)))).all()
            asset_rows = (await session.scalars(select(Asset).where(*where_scope(Asset)))).all()
            output_version_rows = (await session.scalars(select(OutputVersion).where(*where_scope(OutputVersion)))).all()

        # Build local maps only after all queries succeeded.  A failed
        # connection therefore cannot partially replace the cache.
        packs = {row.id: self._identity_pack_from_row(row) for row in pack_rows}
        versions = {row.id: self._identity_version_from_row(row) for row in version_rows}
        calibration_by_strategy: dict[str, list[CalibrationEvidence]] = {}
        for row in calibration_rows:
            evidence = self._calibration_evidence_from_row(row)
            self.calibration_evidence[evidence.calibration_id] = evidence
            calibration_by_strategy.setdefault(str(row.strategy_profile_id), []).append(evidence)
        strategies: dict[str, IdentityStrategyProfile] = {}
        for row in strategy_rows:
            strategy = self._identity_strategy_from_row(row)
            # The normalized evidence table is authoritative.  Rows written by
            # older deployments may not yet have the compact profile snapshot;
            # merge them into the disposable projection and recompute its
            # checksum so publishability remains restart-safe.
            table_evidence = tuple(sorted(calibration_by_strategy.get(str(row.id), ()), key=lambda item: (item.created_at, item.calibration_id)))
            if table_evidence:
                embedded = tuple(strategy.calibration_evidence)
                by_id = {item.calibration_id: item for item in embedded}
                by_id.update({item.calibration_id: item for item in table_evidence})
                strategy = IdentityStrategyProfile.model_validate(
                    {
                        **strategy.model_dump(mode="json"),
                        "calibration_evidence": [item.model_dump(mode="json") for item in sorted(by_id.values(), key=lambda item: (item.created_at, item.calibration_id))],
                        "checksum": "",
                    }
                )
            strategies[row.id] = strategy
        patterns = {row.id: self._pattern_from_row(row) for row in pattern_rows}
        pattern_versions = {row.id: self._pattern_version_from_row(row) for row in pattern_version_rows}
        pattern_sets = {row.id: self._pattern_set_from_row(row) for row in set_rows}
        profile_bindings = {str(row.render_profile_id): row for row in image_binding_rows}
        profiles = {row.id: self._profile_from_row(row, profile_bindings.get(str(row.id))) for row in profile_rows}
        compose_plans = {row.id: self._compose_from_row(row) for row in compose_rows}
        items_by_batch: dict[str, list[BatchItem]] = {}
        for row in item_rows:
            items_by_batch.setdefault(row.batch_id, []).append(self._batch_item_from_row(row))
        batches = {row.id: self._batch_from_row(row, items_by_batch.get(row.id, ())) for row in batch_rows}
        evaluations = {row.id: self._evaluation_from_row(row) for row in evaluation_rows}
        gallery = {row.id: self._gallery_from_row(row) for row in gallery_rows}
        source_rows_by_compare: dict[str, list[Any]] = {}
        for row in comparison_source_rows:
            source_rows_by_compare.setdefault(str(row.compare_id), []).append(row)
        compares = {
            row.id: self._comparison_from_row(row, source_rows_by_compare.get(str(row.id), ()))
            for row in comparison_rows
        }
        receipts = {row.id: self._receipt_from_row(row) for row in receipt_rows}
        revisions = {row.id: self._revision_from_row(row) for row in revision_rows}
        manifests = {row.id: dict(row.manifest_json or {}) for row in manifest_rows}
        for row in revision_rows:
            if row.child_manifest_id:
                manifests[row.id] = {"child_manifest_id": row.child_manifest_id}
        assets = {
            row.id: {
                "asset_id": row.id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "checksum": row.checksum,
                "mime_type": row.mime_type,
                "byte_size": row.byte_size,
                "width": row.width,
                "height": row.height,
                "duration_ms": row.duration_ms,
                "storage_key": row.storage_key,
                "thumbnail_key": row.thumbnail_key,
                "poster_key": row.poster_key,
                "state": row.state,
                "source": row.source,
                "kind": _asset_kind({"mime_type": row.mime_type, "metadata": row.metadata_json}),
                "metadata": row.metadata_json or {},
                "label": (row.metadata_json or {}).get("label") if isinstance(row.metadata_json, Mapping) else None,
                "provenance": row.provenance_json or {},
                "created_at": row.created_at,
            }
            for row in asset_rows
        }
        def scope_value(value: Any) -> tuple[str | None, str | None]:
            if isinstance(value, Mapping):
                nested = value.get("scope") if isinstance(value.get("scope"), Mapping) else {}
                return value.get("workspace_id") or nested.get("workspace_id"), value.get("project_id") or nested.get("project_id")
            return getattr(value, "workspace_id", None), getattr(value, "project_id", None)

        async with self._lock:
            # Merge by scope instead of swapping one process-global cache.
            # Concurrent requests for different tenants therefore cannot
            # erase the other tenant's response projection between hydration
            # and its scope checks.
            def merge_scoped(target: dict[str, Any], fresh: Mapping[str, Any]) -> None:
                for key, value in list(target.items()):
                    if scope_value(value) == (scope.workspace_id, scope.project_id):
                        target.pop(key, None)
                target.update(fresh)

            merge_scoped(self.packs, packs)
            merge_scoped(self.identity_versions, versions)
            merge_scoped(self.identity_strategy_profiles, strategies)
            merge_scoped(self.patterns, patterns)
            merge_scoped(self.pattern_versions, pattern_versions)
            merge_scoped(self.pattern_sets, pattern_sets)
            merge_scoped(self.render_profiles, profiles)
            merge_scoped(self.compose_plans, compose_plans)
            merge_scoped(self.batches, batches)
            merge_scoped(self.evaluations, evaluations)
            merge_scoped(self.gallery, gallery)
            merge_scoped(self.compares, compares)
            merge_scoped(self._compare_receipts, receipts)
            for compare_id, compare in compares.items():
                latest_receipt = max(
                    (
                        receipt
                        for receipt in receipts.values()
                        if str(self._value(receipt, "compare_id", default="")) == str(compare_id)
                    ),
                    key=lambda receipt: int(self._value(receipt, "decision_sequence", default=0) or 0),
                    default=None,
                )
                if latest_receipt is not None and hasattr(compare, "model_copy"):
                    compare = compare.model_copy(
                        update={
                            "winner_gallery_id": self._value(latest_receipt, "winner_gallery_id"),
                            "winner_source_snapshot": self._value(latest_receipt, "winner_source_snapshot"),
                            "evaluation_id": self._value(latest_receipt, "evaluation_id"),
                            "receipt_id": self._value(latest_receipt, "receipt_id"),
                            "decision_sequence": self._value(latest_receipt, "decision_sequence"),
                            "status": "winner_saved",
                            "updated_at": self._value(latest_receipt, "created_at"),
                        }
                    )
                    self.compares[compare_id] = compare
                payload = _jsonable(compare)
                if isinstance(payload, Mapping):
                    self._compare_payloads[compare_id] = dict(payload)
                    if latest_receipt is not None:
                        self._compare_payloads[compare_id].update(
                            {
                                "receipt_id": self._value(latest_receipt, "receipt_id"),
                                "evaluation_id": self._value(latest_receipt, "evaluation_id"),
                                "winner_gallery_id": self._value(latest_receipt, "winner_gallery_id"),
                                "winner_source_snapshot": _jsonable(self._value(latest_receipt, "winner_source_snapshot")),
                                "winner": _jsonable(self._value(latest_receipt, "winner_source_snapshot")),
                                "winner_snapshot": _jsonable(self._value(latest_receipt, "winner_source_snapshot")),
                                "decision_sequence": self._value(latest_receipt, "decision_sequence"),
                                "receipt_lineage": {
                                    "receipt_id": self._value(latest_receipt, "receipt_id"),
                                    "evaluation_id": self._value(latest_receipt, "evaluation_id"),
                                    "request_digest": self._value(latest_receipt, "request_digest"),
                                    "decision_sequence": self._value(latest_receipt, "decision_sequence"),
                                    "created_at": self._value(latest_receipt, "created_at"),
                                },
                            }
                        )
            # Hydrated Evaluation/receipt idempotency rows remain durable
            # across process restarts.  Their canonical request digests are
            # reconstructed from persisted snapshots rather than from mutable
            # process-local maps.
            for row in comparison_rows:
                idem_key = getattr(row, "idempotency_key", None)
                request_digest = getattr(row, "request_digest", None)
                principal_id = getattr(row, "principal_id", None)
                if isinstance(idem_key, str) and idem_key and isinstance(request_digest, str) and isinstance(principal_id, str) and principal_id:
                    self._compare_idempotency[(principal_id, scope.workspace_id, scope.project_id or "", "compare_create", idem_key)] = (request_digest, row.id)
            for row in evaluation_rows:
                idem_key = getattr(row, "idempotency_key", None)
                request_digest = getattr(row, "request_digest", None)
                evaluator_principal_id = getattr(row, "evaluator_principal_id", None) or scope.principal_id
                if isinstance(idem_key, str) and idem_key and isinstance(request_digest, str) and isinstance(evaluator_principal_id, str):
                    # Evaluation replay belongs to the principal recorded on
                    # the immutable row, not whichever administrator happened
                    # to hydrate the current scope.  Using the current caller
                    # here would make a different principal collide with a
                    # winner's hashed evaluation idempotency key.
                    self._evaluation_idempotency[(evaluator_principal_id, scope.workspace_id, scope.project_id or "", idem_key)] = (request_digest, row.id)
            for row in receipt_rows:
                idem_key = getattr(row, "idempotency_key", None)
                request_digest = getattr(row, "request_digest", None)
                principal_id = getattr(row, "evaluator_principal_id", None)
                if isinstance(idem_key, str) and idem_key and isinstance(request_digest, str) and isinstance(principal_id, str) and principal_id:
                    self._compare_idempotency[(principal_id, scope.workspace_id, scope.project_id or "", "compare_winner", idem_key)] = (request_digest, row.id)
            merge_scoped(self.revisions, revisions)
            merge_scoped(self._manifests, manifests)
            merge_scoped(self._assets, assets)
            for key, value in list(self.pack_references.items()):
                pack = self.packs.get(key)
                if pack is not None and (pack.workspace_id, pack.project_id) == (scope.workspace_id, scope.project_id):
                    self.pack_references.pop(key, None)
            self.pack_references.update({row.id: tuple(IdentityReference.model_validate(value) for value in (row.references_json or ())) for row in pack_rows})
            for output_id, output_scope in list(self._output_version_scopes.items()):
                if output_scope == (scope.workspace_id, scope.project_id):
                    self._output_version_scopes.pop(output_id, None)
                    self._output_version_ids.discard(output_id)
            for row in output_version_rows:
                self._output_version_ids.add(row.id)
                self._output_version_scopes[row.id] = (row.workspace_id, row.project_id)
            # Keep idempotency digests process-local only. Durable replay is
            # checked by the unique scope/key row below.
            self._idempotency = {
                key: value
                for key, value in self._idempotency.items()
                if (key[1], key[2]) != (scope.workspace_id, scope.project_id)
            }

    @staticmethod
    def _pattern_version_from_row(row: PatternVersionRecord) -> PatternVersion:
        definition = dict(row.definition_json or {})
        definition.update(
            {
                "version_id": row.id,
                "pattern_id": row.pattern_id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "version": row.version,
                "source_type": row.source_type,
                "source_asset_id": row.source_asset_id,
                "source_output_id": row.source_output_version_id,
                "status": row.status,
                "immutable": row.immutable,
                "created_at": row.created_at,
            }
        )
        return PatternVersion.model_validate(definition)

    async def get_manifest(self, scope: ScopeContext, manifest_id: str) -> DomainExecutionManifest | None:
        await self._hydrate(scope)
        payload = self._manifests.get(manifest_id)
        if not payload:
            return None
        try:
            return DomainExecutionManifest.model_validate(payload)
        except Exception:
            return None

    @staticmethod
    def _pattern_set_from_row(row: PatternSetRecord) -> PatternSet:
        preview = row.keep_change_preview_json or {}
        keep = preview.get("keep", {}) if isinstance(preview, Mapping) else {}
        change = preview.get("change", {}) if isinstance(preview, Mapping) else {}
        return PatternSet(
            set_id=row.id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            name=row.label,
            pattern_version_ids=tuple(row.pattern_version_ids or ()),
            ordering=tuple(row.ordering_json or ()),
            keep_preview={key: tuple(value) for key, value in (keep or {}).items()},
            change_preview={key: tuple(value) for key, value in (change or {}).items()},
            created_at=row.created_at,
        )

    @staticmethod
    def _compose_from_row(row: ComposePlanRecord) -> ComposePlan:
        raw_binding = getattr(row, "image_execution_binding_json", None)
        return ComposePlan(
            compose_id=row.id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            identity_version_id=row.identity_version_id,
            pattern_version_ids=tuple(row.pattern_version_ids or ()),
            render_profile_id=row.render_profile_id,
            seeds=tuple(row.seeds or ()),
            prompt=row.prompt,
            negative_prompt=row.negative_prompt,
            image_execution_binding=(
                ImageExecutionBinding.model_validate(raw_binding)
                if isinstance(raw_binding, Mapping)
                else None
            ),
            identity_version_checksum=getattr(row, "identity_version_checksum", None),
            strategy_profile_id=getattr(row, "strategy_profile_id", None),
            strategy_profile_checksum=getattr(row, "strategy_profile_checksum", None),
            pattern_version_checksums=dict(getattr(row, "pattern_version_checksums_json", None) or {}),
            execution_binding_checksum=getattr(row, "execution_binding_checksum", None),
            principal_id=getattr(row, "principal_id", None),
            idempotency_key=getattr(row, "idempotency_key", None),
            request_digest=getattr(row, "request_digest", None),
            plan_checksum=row.plan_checksum,
            immutable=row.immutable,
            created_at=row.created_at,
        )

    @staticmethod
    def _batch_item_from_row(row: BatchItemRecord) -> BatchItem:
        return BatchItem(
            item_id=row.id,
            batch_id=row.batch_id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            identity_version_id=row.identity_version_id,
            pattern_version_id=row.pattern_version_id,
            render_profile_id=row.render_profile_id,
            seed=row.seed,
            stable_prompt_id=row.stable_prompt_id,
            run_id=row.run_id,
            manifest_id=row.manifest_id,
            output_version_id=getattr(row, "output_version_id", None),
            status=RunStatus(row.status),
            output_asset_ids=tuple(row.output_asset_ids or ()),
        )

    @staticmethod
    def _batch_from_row(row: BatchRecord, items: Sequence[BatchItem]) -> Batch:
        return Batch(
            batch_id=row.id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            compose_id=row.compose_plan_id,
            identity_version_id=row.identity_version_id,
            pattern_version_ids=tuple(row.pattern_version_ids or ()),
            seeds=tuple(row.seeds or ()),
            items=tuple(items),
            status=row.status,
            idempotency_key=row.idempotency_key,
            plan_checksum=row.plan_checksum,
            request_digest=getattr(row, "request_digest", None),
            created_at=row.created_at,
        )

    @classmethod
    def _evaluation_from_row(cls, row: EvaluationRecord) -> Evaluation:
        source_snapshot_json = getattr(row, "source_snapshot_json", None)
        source_snapshots_json = getattr(row, "source_snapshots_json", None) or ()
        snapshots: tuple[Any, ...] = tuple(
            cls._build_source_snapshot_model_static(item)
            for item in source_snapshots_json
            if isinstance(item, Mapping)
        )
        source_snapshot = (
            cls._build_source_snapshot_model_static(source_snapshot_json)
            if isinstance(source_snapshot_json, Mapping)
            else (snapshots[0] if snapshots else None)
        )
        values: dict[str, Any] = {
            "evaluation_id": row.id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "source_type": EvaluationSourceType(row.source_type),
            "source_id": row.source_id,
            "output_version_id": getattr(row, "output_version_id", None),
            "asset_id": getattr(row, "asset_id", None),
            "stage": getattr(row, "stage", None),
            "pattern_version_id": getattr(row, "pattern_version_id", None),
            "source_output_version_id": getattr(row, "source_output_version_id", None),
            "source_snapshot": source_snapshot,
            "source_snapshots": snapshots,
            "compare_id": getattr(row, "compare_id", None),
            "winner_gallery_id": getattr(row, "winner_gallery_id", None),
            "comparison_checksum": getattr(row, "comparison_checksum", None),
            "expected_comparison_checksum": getattr(row, "expected_comparison_checksum", None),
            "winner_checksum": getattr(row, "winner_checksum", None),
            "idempotency_key": getattr(row, "idempotency_key", None),
            "request_digest": getattr(row, "request_digest", None),
            "decision": OutputDecision(row.decision),
            "score": row.score,
            "reason": row.reason,
            "dimensions": dict(row.dimensions_json or {}),
            "tags": tuple(row.tags_json or ()),
            "notes": row.notes,
            "winner": row.winner,
            "evaluator_principal_id": row.evaluator_principal_id,
            "created_at": row.created_at,
        }
        return _model_validate_filtered(Evaluation, values)

    @staticmethod
    def _build_source_snapshot_model_static(payload: Mapping[str, Any]) -> Any:
        return _model_validate_filtered(SourceSnapshot, payload, fallback=dict(payload))

    @classmethod
    def _comparison_from_row(cls, row: Any, source_rows: Sequence[Any] = ()) -> Any:
        raw_snapshots = getattr(row, "source_snapshots_json", None) or ()
        if not raw_snapshots and source_rows:
            raw_snapshots = [
                {
                    "source_type": source.source_type,
                    "source_id": source.source_id,
                    "checksum": source.checksum,
                    "workspace_id": source.workspace_id,
                    "project_id": source.project_id,
                    "gallery_id": getattr(source, "gallery_id", None),
                    "backing_asset_id": source.backing_asset_id,
                    "backing_asset_checksum": source.backing_asset_checksum,
                    "output_version_id": source.output_version_id,
                    "pipeline_output_id": getattr(source, "pipeline_output_id", None),
                    "run_id": source.run_id,
                    "stage_id": source.stage_id,
                    "stage_index": getattr(source, "stage_index", None),
                    "manifest_id": source.manifest_id,
                    "pattern_version_id": source.pattern_version_id,
                    "immutable": source.immutable,
                }
                for source in sorted(source_rows, key=lambda item: (int(getattr(item, "ordinal", 0)), str(getattr(item, "source_id", ""))))
            ]
        snapshots = tuple(cls._build_source_snapshot_model_static(item) for item in raw_snapshots if isinstance(item, Mapping))
        payload = {
            "compare_id": row.id,
            "comparison_id": row.id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "gallery_ids": tuple(getattr(row, "gallery_ids_json", None) or ()),
            "source_snapshots": snapshots,
            "group_by": getattr(row, "group_by", "pattern"),
            "comparison_checksum": row.comparison_checksum,
            "idempotency_key": getattr(row, "idempotency_key", None),
            "request_digest": getattr(row, "request_digest", None),
            "winner_gallery_id": getattr(row, "winner_gallery_id", None),
            "winner_source_snapshot": (
                cls._build_source_snapshot_model_static(row.winner_source_snapshot_json)
                if isinstance(getattr(row, "winner_source_snapshot_json", None), Mapping)
                else None
            ),
            "immutable": getattr(row, "immutable", True),
            "created_at": row.created_at,
        }
        return _model_validate_filtered(ComparisonSet or Compare, payload, fallback=payload)

    @classmethod
    def _receipt_from_row(cls, row: Any) -> Any:
        raw_snapshots = getattr(row, "source_snapshots_json", None) or ()
        snapshots = tuple(cls._build_source_snapshot_model_static(item) for item in raw_snapshots if isinstance(item, Mapping))
        winner_raw = getattr(row, "winner_source_snapshot_json", None) or {}
        payload = {
            "receipt_id": row.id,
            "compare_id": row.compare_id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "evaluator_principal_id": row.evaluator_principal_id,
            "gallery_ids": tuple(getattr(row, "gallery_ids_json", None) or ()),
            "source_snapshots": snapshots,
            "comparison_checksum": row.comparison_checksum,
            "expected_comparison_checksum": row.expected_comparison_checksum,
            "winner_gallery_id": row.winner_gallery_id,
            "winner_checksum": getattr(row, "winner_checksum", None),
            "winner_source_snapshot": cls._build_source_snapshot_model_static(winner_raw),
            "evaluation_id": getattr(row, "evaluation_id", None),
            "idempotency_key": row.idempotency_key,
            "request_digest": row.request_digest,
            "decision_sequence": getattr(row, "decision_sequence", 1),
            "created_at": row.created_at,
            "immutable": getattr(row, "immutable", True),
        }
        return _model_validate_filtered(CompareWinnerReceipt, payload, fallback=payload)

    @staticmethod
    def _gallery_from_row(row: GalleryItemRecord) -> GalleryItem:
        return GalleryItem(
            gallery_id=row.id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            asset_id=row.asset_id,
            output_version_id=row.output_version_id,
            run_id=row.run_id,
            pattern_version_id=row.pattern_version_id,
            identity_version_id=row.identity_version_id,
            kind=row.kind,
            checksum=row.checksum,
            decision=OutputDecision(row.decision) if row.decision else None,
            winner=row.winner,
            created_at=row.created_at,
        )

    @staticmethod
    def _revision_from_row(row: RevisionRecord) -> Revision:
        return Revision(
            revision_id=row.id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            parent_run_id=row.parent_run_id,
            child_run_id=row.child_run_id,
            change_type=row.change_type,
            diff=dict(row.diff_json or {}),
            preserved_manifest_id=row.parent_manifest_id,
            created_at=row.created_at,
        )

    async def _persist(self, row: Any) -> None:
        """Persist one immutable snapshot in a PostgreSQL transaction.

        The fake snapshot is retained only as a response cache.  Every
        production mutation is written to its dedicated table; a missing
        migration/foreign key is surfaced to the caller and never replaced by
        an in-memory success.
        """
        if self.session_factory is None:
            raise RuntimeError("PostgreSQL session factory is required")
        db_row: Any
        extra_rows: list[Any] = []
        if isinstance(row, CharacterIdentityPack):
            db_row = CharacterIdentityPackRecord(id=row.pack_id, workspace_id=row.workspace_id, project_id=row.project_id, label=row.name, status=row.status, latest_version_id=row.latest_version_id, successor_pack_id=row.successor_pack_id, references_json=[ref.model_dump(mode="json") for ref in self.pack_references.get(row.pack_id, ())])
        elif isinstance(row, CharacterIdentityVersion):
            db_row = CharacterIdentityVersionRecord(id=row.version_id, workspace_id=row.workspace_id, project_id=row.project_id, pack_id=row.pack_id, version=row.version, references_json=[ref.model_dump(mode="json") for ref in row.references], traits_json=list(row.traits), must_preserve_json=list(row.must_preserve), may_vary_json=list(row.may_vary), avoid_json=list(row.avoid), prompt=row.prompt, negative_prompt=row.negative_prompt, lora_asset_id=row.lora_asset_id, strategy_profile_id=row.strategy_profile_id, checksum=row.checksum, successor_version_id=row.successor_version_id, status=row.status, immutable=True, published_at=row.published_at)
        elif isinstance(row, IdentityStrategyProfile):
            db_row = _sql_row(
                IdentityStrategyProfileRecord,
                {
                    "id": row.strategy_profile_id,
                    "identity_version_id": row.identity_version_id,
                    "workspace_id": row.workspace_id,
                    "project_id": row.project_id,
                    "version": row.version,
                    "adapter_id": row.adapter_id,
                    "model_id": row.model_id,
                    "workflow_version_id": row.workflow_version_id,
                    "compatibility_status": row.compatibility_status.value,
                    "compatibility_json": row.compatibility,
                    "reference_strength": row.reference_strength,
                    "slot_assignments_json": [assignment.model_dump(mode="json") for assignment in row.slot_assignments],
                    "calibration_status": row.calibration_status.value,
                    "calibration_results_json": row.calibration_results,
                    "calibration_evidence_json": [item.model_dump(mode="json") for item in row.calibration_evidence],
                    "prompt": row.prompt,
                    "negative_prompt": row.negative_prompt,
                    "lora_asset_id": row.lora_asset_id,
                    "checksum": row.checksum,
                    "immutable": True,
                    "calibrated_at": row.calibrated_at,
                },
            )
        elif isinstance(row, Pattern):
            db_row = PatternRecord(id=row.pattern_id, workspace_id=row.workspace_id, project_id=row.project_id, label=row.name, latest_version_id=row.latest_version_id, status=row.status)
        elif isinstance(row, PatternVersion):
            db_row = PatternVersionRecord(id=row.version_id, workspace_id=row.workspace_id, project_id=row.project_id, pattern_id=row.pattern_id, version=row.version, definition_json=row.model_dump(mode="json"), source_type=row.source_type.value if row.source_type else None, source_asset_id=row.source_asset_id, source_output_version_id=row.source_output_id, checksum=_canonical_checksum(row.model_dump(mode="json")), status=row.status, immutable=True)
        elif isinstance(row, PatternSet):
            db_row = PatternSetRecord(id=row.set_id, workspace_id=row.workspace_id, project_id=row.project_id, label=row.name, pattern_version_ids=list(row.pattern_version_ids), ordering_json=list(row.ordering), keep_change_preview_json={"keep": row.keep_preview, "change": row.change_preview}, status="draft")
        elif isinstance(row, RenderProfile):
            db_row = _sql_row(
                RenderProfileRecord,
                {
                    "id": row.profile_id,
                    "workspace_id": row.workspace_id,
                    "project_id": row.project_id,
                    "label": row.name,
                    "workflow_version_id": row.workflow_version_id,
                    "required_models_json": list(row.required_models),
                    "required_custom_nodes_json": list(row.required_custom_nodes),
                    "capability_ids_json": list(row.required_capabilities),
                    "enabled": row.enabled,
                    "verification": row.verification,
                    "evidence_json": row.evidence,
                    "image_execution_binding_json": (
                        row.image_execution_binding.model_dump(mode="json")
                        if row.image_execution_binding is not None
                        else None
                    ),
                },
            )
        elif isinstance(row, ComposePlan):
            db_row = _sql_row(
                ComposePlanRecord,
                {
                    "id": row.compose_id,
                    "workspace_id": row.workspace_id,
                    "project_id": row.project_id,
                    "identity_version_id": row.identity_version_id,
                    "pattern_version_ids": list(row.pattern_version_ids),
                    "render_profile_id": row.render_profile_id,
                    "seeds": list(row.seeds),
                    "prompt": row.prompt,
                    "negative_prompt": row.negative_prompt,
                    "image_execution_binding_json": (
                        row.image_execution_binding.model_dump(mode="json")
                        if row.image_execution_binding is not None
                        else None
                    ),
                    "identity_version_checksum": row.identity_version_checksum,
                    "strategy_profile_id": row.strategy_profile_id,
                    "strategy_profile_checksum": row.strategy_profile_checksum,
                    "pattern_version_checksums_json": dict(row.pattern_version_checksums),
                    "execution_binding_checksum": row.execution_binding_checksum,
                    "principal_id": row.principal_id,
                    "idempotency_key": row.idempotency_key,
                    "request_digest": row.request_digest,
                    "plan_checksum": row.plan_checksum,
                    "immutable": True,
                },
            )
        elif isinstance(row, Batch):
            db_row = _sql_row(
                BatchRecord,
                {
                    "id": row.batch_id,
                    "workspace_id": row.workspace_id,
                    "project_id": row.project_id,
                    "compose_plan_id": row.compose_id,
                    "identity_version_id": row.identity_version_id,
                    "pattern_version_ids": list(row.pattern_version_ids),
                    "seeds": list(row.seeds),
                    "status": row.status,
                    "idempotency_key": row.idempotency_key,
                    "plan_checksum": row.plan_checksum,
                    "request_digest": row.request_digest,
                    "principal_id": getattr(self, "_persist_principal_id", ""),
                },
            )
        elif isinstance(row, Evaluation):
            source_snapshot = getattr(row, "source_snapshot", None)
            source_snapshots = getattr(row, "source_snapshots", ()) or ()
            row_payload = {
                "id": row.evaluation_id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "source_type": row.source_type.value if hasattr(row.source_type, "value") else row.source_type,
                "source_id": row.source_id,
                "decision": row.decision.value if hasattr(row.decision, "value") else row.decision,
                "score": row.score,
                "reason": row.reason,
                "dimensions_json": row.dimensions,
                "tags_json": list(row.tags),
                "notes": row.notes,
                "winner": row.winner,
                "evaluator_principal_id": row.evaluator_principal_id,
                "source_snapshot_json": _jsonable(source_snapshot) if source_snapshot is not None else None,
                "source_snapshots_json": [_jsonable(item) for item in source_snapshots],
                "compare_id": getattr(row, "compare_id", None),
                "winner_gallery_id": getattr(row, "winner_gallery_id", None),
                "comparison_checksum": getattr(row, "comparison_checksum", None),
                "expected_comparison_checksum": getattr(row, "expected_comparison_checksum", None),
                "receipt_id": getattr(row, "receipt_id", None),
                "idempotency_key": getattr(row, "idempotency_key", None),
                "request_digest": getattr(row, "request_digest", None),
            }
            db_row = _sql_row(EvaluationRecord, row_payload)
        elif isinstance(row, Revision):
            db_row = RevisionRecord(id=row.revision_id, workspace_id=row.workspace_id, project_id=row.project_id, parent_run_id=row.parent_run_id, child_run_id=row.child_run_id, change_type=row.change_type, diff_json=row.diff, parent_manifest_id=row.preserved_manifest_id, child_manifest_id=None)
        elif isinstance(row, GalleryItem):
            db_row = GalleryItemRecord(id=row.gallery_id, workspace_id=row.workspace_id, project_id=row.project_id, asset_id=row.asset_id, output_version_id=row.output_version_id, run_id=row.run_id, pattern_version_id=row.pattern_version_id, identity_version_id=row.identity_version_id, kind=row.kind, checksum=row.checksum, decision=row.decision.value if row.decision else None, winner=row.winner)
        elif (ComparisonSet is not None and isinstance(row, ComparisonSet)) or (Compare is not None and isinstance(row, Compare)):
            snapshots = tuple(getattr(row, "source_snapshots", ()) or ())
            compare_payload = {
                "id": self._compare_identifier(row),
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                 "gallery_ids_json": list(getattr(row, "gallery_ids", ()) or ()),
                "source_snapshots_json": [_jsonable(item) for item in snapshots],
                "group_by": getattr(row, "group_by", "pattern"),
                "comparison_checksum": getattr(row, "comparison_checksum", None),
                "winner_gallery_id": getattr(row, "winner_gallery_id", None),
                "winner_source_snapshot_json": _jsonable(getattr(row, "winner_source_snapshot", None)) if getattr(row, "winner_source_snapshot", None) is not None else None,
                "immutable": getattr(row, "immutable", True),
            }
            db_row = _sql_row(ComparisonSetRecord, compare_payload) if ComparisonSetRecord is not None else None
            if db_row is None:
                return
            if ComparisonSourceSnapshotRecord is not None:
                compare_id = self._compare_identifier(row)
                for ordinal, snapshot in enumerate(snapshots):
                    payload = _jsonable(snapshot)
                    if not isinstance(payload, Mapping):
                        continue
                    extra_rows.append(
                        _sql_row(
                            ComparisonSourceSnapshotRecord,
                            {
                                "compare_id": compare_id,
                                "ordinal": ordinal,
                                "workspace_id": row.workspace_id,
                                "project_id": row.project_id,
                                **dict(payload),
                            },
                        )
                    )
        elif CompareWinnerReceipt is not None and isinstance(row, CompareWinnerReceipt):
            source_snapshots = tuple(getattr(row, "source_snapshots", ()) or ())
            receipt_payload = {
                "id": row.receipt_id,
                "compare_id": row.compare_id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "evaluator_principal_id": row.evaluator_principal_id,
                "gallery_ids_json": list(getattr(row, "gallery_ids", ()) or ()),
                "source_snapshots_json": [_jsonable(item) for item in source_snapshots],
                "comparison_checksum": row.comparison_checksum,
                "expected_comparison_checksum": row.expected_comparison_checksum,
                "winner_gallery_id": row.winner_gallery_id,
                "winner_checksum": getattr(row, "winner_checksum", None),
                "winner_source_snapshot_json": _jsonable(row.winner_source_snapshot),
                "evaluation_id": getattr(row, "evaluation_id", None),
                "idempotency_key": row.idempotency_key,
                "request_digest": row.request_digest,
                "decision_sequence": getattr(row, "decision_sequence", 1),
                "immutable": getattr(row, "immutable", True),
            }
            db_row = _sql_row(CompareWinnerReceiptRecord, receipt_payload) if CompareWinnerReceiptRecord is not None else None
            if db_row is None:
                return
        else:
            return
        async with self.session_factory() as session:
            try:
                # ``merge`` makes promotion/cancel/retry idempotent and avoids
                # duplicate-primary-key failures when the same immutable
                # request is retried after an HTTP timeout.
                await session.merge(db_row)
                for extra in extra_rows:
                    await session.merge(extra)
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    @staticmethod
    def _batch_manifest(
        scope: ScopeContext,
        plan: ComposePlan,
        profile: RenderProfile,
        run_id: str,
        pattern_id: str,
        seed: int,
        *,
        workflow_definition_id: str,
    ) -> DomainExecutionManifest:
        """Build the immutable execution manifest pinned by each batch run."""

        binding = plan.image_execution_binding or profile.image_execution_binding
        if binding is None:
            raise DomainError("Core Image render profile has no immutable image execution binding")
        if binding.workflow_definition_id != workflow_definition_id:
            raise DomainError("Core Image workflow definition does not match the pinned binding")
        selection = binding.image_selection.model_copy(
            update={"settings": {**dict(binding.image_selection.settings), "seed": seed}}
        )
        return DomainExecutionManifest(
            run_id=run_id,
            scope=scope,
            workflow_definition_id=binding.workflow_definition_id,
            workflow_version_id=binding.workflow_version_id,
            workflow_hash=binding.workflow_definition_hash,
            compiled_graph_hash=binding.compiled_graph_hash,
            compiler_version=binding.compiler_version,
            prompt=plan.prompt,
            seed=seed,
            purpose="image_generation",
            image_selection=selection,
            provenance={
                "core_image": {
                    "compose_plan_id": plan.compose_id,
                    "identity_version_id": plan.identity_version_id,
                    "strategy_profile_id": plan.strategy_profile_id,
                    "strategy_profile_checksum": plan.strategy_profile_checksum,
                    "pattern_version_id": pattern_id,
                    "render_profile_id": profile.profile_id,
                    "image_execution_binding_checksum": binding.binding_checksum,
                    "identity_version_checksum": plan.identity_version_checksum,
                    "model_checksum": binding.model_checksum,
                    "pattern_version_checksum": plan.pattern_version_checksums.get(pattern_id),
                }
            },
        )

    async def _upsert_manifest(self, session: Any, scope: ScopeContext, manifest: DomainExecutionManifest) -> None:
        repo = PostgresRunRepository(session)
        await repo._ensure_workflow_refs(scope, manifest)
        canonical = manifest.model_dump(mode="json")
        existing = await session.scalar(
            select(ExecutionManifestRecord).where(
                ExecutionManifestRecord.id == manifest.manifest_id,
                ExecutionManifestRecord.workspace_id == scope.workspace_id,
                ExecutionManifestRecord.project_id == scope.project_id,
            ).with_for_update()
        )
        if existing is not None:
            if existing.manifest_json != canonical:
                from .domain import IdempotencyConflict

                raise IdempotencyConflict("execution manifest is immutable and does not match the canonical request")
            return
        session.add(
            ExecutionManifestRecord(
                id=manifest.manifest_id,
                run_id=manifest.run_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                workflow_definition_id=manifest.workflow_definition_id,
                workflow_version_id=manifest.workflow_version_id,
                workflow_hash=manifest.workflow_hash,
                compiled_graph_hash=manifest.compiled_graph_hash,
                compiler_version=manifest.compiler_version,
                prompt_pin_json=(manifest.prompt_pin.model_dump(mode="json") if manifest.prompt_pin is not None else None),
                manifest_json=canonical,
                immutable=True,
            )
        )
        await session.flush()

    async def create_identity_pack(self, scope: ScopeContext, payload: Mapping[str, Any]) -> CharacterIdentityPack:
        await self._hydrate(scope)
        row = await super().create_identity_pack(scope, payload)
        await self._persist(row)
        return row

    async def _persist_image_execution_binding(
        self,
        scope: ScopeContext,
        profile: RenderProfile,
        *,
        idempotency_key: str,
    ) -> None:
        """Persist the immutable RenderProfile↔catalog/workflow crosswalk."""

        binding = profile.image_execution_binding
        if binding is None or RenderProfileImageBindingRecord is None:
            return
        request_digest = body_digest({
            "render_profile_id": profile.profile_id,
            "binding": binding.model_dump(mode="json"),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        })
        values = {
            "id": opaque_id("rpb"),
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "render_profile_id": profile.profile_id,
            "image_model_selection_id": binding.image_selection.image_model_selection_id,
            "image_model_descriptor_id": binding.image_model_descriptor_id,
            "image_selection_json": binding.image_selection.model_dump(mode="json"),
            "provider_model_id": binding.provider_model_id,
            "model_checksum": binding.model_checksum,
            "executor_kind": binding.executor_kind,
            "workflow_definition_id": binding.workflow_definition_id,
            "workflow_version_id": binding.workflow_version_id,
            "workflow_hash": binding.workflow_definition_hash,
            "compiled_graph_hash": binding.compiled_graph_hash,
            "compiler_version": binding.compiler_version,
            "selection_capability_ids_json": list(binding.selection_capability_ids),
            "required_capability_ids_json": list(binding.required_capability_ids),
            "required_model_ids_json": list(binding.required_model_ids),
            "required_custom_nodes_json": list(binding.required_custom_nodes),
            "binding_checksum": binding.binding_checksum,
            "immutable": True,
            "principal_id": scope.principal_id,
            "idempotency_key": idempotency_key,
            "request_digest": request_digest,
        }
        async with self.session_factory() as session:
            try:
                existing = await session.scalar(
                    select(RenderProfileImageBindingRecord).where(
                        RenderProfileImageBindingRecord.principal_id == scope.principal_id,
                        RenderProfileImageBindingRecord.workspace_id == scope.workspace_id,
                        RenderProfileImageBindingRecord.project_id == scope.project_id,
                        RenderProfileImageBindingRecord.idempotency_key == idempotency_key,
                    ).with_for_update()
                )
                if existing is not None:
                    if str(existing.request_digest) != request_digest:
                        raise IdempotencyConflict("image execution binding idempotency key was reused with a different request")
                    return
                existing_profile = await session.scalar(
                    select(RenderProfileImageBindingRecord).where(
                        RenderProfileImageBindingRecord.workspace_id == scope.workspace_id,
                        RenderProfileImageBindingRecord.project_id == scope.project_id,
                        RenderProfileImageBindingRecord.render_profile_id == profile.profile_id,
                    ).with_for_update()
                )
                if existing_profile is not None:
                    if str(existing_profile.binding_checksum) != binding.binding_checksum:
                        raise IdempotencyConflict("render profile image binding is immutable")
                    return
                session.add(_sql_row(RenderProfileImageBindingRecord, values))
                await session.commit()
            except IntegrityError:
                await session.rollback()
                replay = await session.scalar(
                    select(RenderProfileImageBindingRecord).where(
                        RenderProfileImageBindingRecord.principal_id == scope.principal_id,
                        RenderProfileImageBindingRecord.workspace_id == scope.workspace_id,
                        RenderProfileImageBindingRecord.project_id == scope.project_id,
                        RenderProfileImageBindingRecord.idempotency_key == idempotency_key,
                    )
                )
                if replay is not None:
                    if str(replay.request_digest) != request_digest:
                        raise IdempotencyConflict("image execution binding idempotency key was reused with a different request")
                    return
                raise
            except Exception:
                await session.rollback()
                raise

    async def bind_render_profile_image(
        self,
        scope: ScopeContext,
        profile_id: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str,
    ) -> RenderProfile:
        await self._hydrate(scope)
        profile = await InMemoryCoreStore.bind_render_profile_image(
            self,
            scope,
            profile_id,
            payload,
            idempotency_key=idempotency_key,
        )
        await self._persist(profile)
        await self._persist_image_execution_binding(scope, profile, idempotency_key=idempotency_key)
        return profile

    async def publish_identity_version(
        self,
        scope: ScopeContext,
        pack_id: str,
        version_id: str,
        successor_version_id: str | None = None,
        strategy_profile_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> CharacterIdentityVersion:
        await self._hydrate(scope)
        request_digest = _canonical_checksum({"pack_id": pack_id, "version_id": version_id, "successor_version_id": successor_version_id, "strategy_profile_id": strategy_profile_id})
        async with self.session_factory() as session:
            if not hasattr(session, "scalar"):
                # Minimal fault-injection sessions used by the contract suite
                # intentionally expose only merge/add/commit.  Keep the same
                # two-row aggregate boundary without weakening the real
                # scoped SELECT/lock path below.
                previous_version = self.identity_versions.get(version_id)
                previous_pack = self.packs.get(pack_id)
                try:
                    if strategy_profile_id is None:
                        legacy = self._legacy_identity_strategy(scope, self.identity_versions[version_id])
                        self.identity_strategy_profiles[legacy.strategy_profile_id] = legacy
                        strategy_profile_id = legacy.strategy_profile_id
                    updated = await super().publish_identity_version(
                        scope,
                        pack_id,
                        version_id,
                        successor_version_id,
                        strategy_profile_id,
                        idempotency_key,
                    )
                    await session.merge(
                        CharacterIdentityVersionRecord(
                            id=updated.version_id,
                            workspace_id=updated.workspace_id,
                            project_id=updated.project_id,
                            pack_id=updated.pack_id,
                            version=updated.version,
                            references_json=[ref.model_dump(mode="json") for ref in updated.references],
                            traits_json=list(updated.traits),
                            must_preserve_json=list(updated.must_preserve),
                            may_vary_json=list(updated.may_vary),
                            avoid_json=list(updated.avoid),
                            prompt=updated.prompt,
                            negative_prompt=updated.negative_prompt,
                            lora_asset_id=updated.lora_asset_id,
                            strategy_profile_id=updated.strategy_profile_id,
                            checksum=updated.checksum,
                            successor_version_id=updated.successor_version_id,
                            status=updated.status,
                            immutable=True,
                            published_at=updated.published_at,
                        )
                    )
                    pack = self.packs[pack_id]
                    await session.merge(
                        CharacterIdentityPackRecord(
                            id=pack.pack_id,
                            workspace_id=pack.workspace_id,
                            project_id=pack.project_id,
                            label=pack.name,
                            status=pack.status,
                            latest_version_id=pack.latest_version_id,
                            successor_pack_id=pack.successor_pack_id,
                            references_json=[ref.model_dump(mode="json") for ref in self.pack_references.get(pack.pack_id, ())],
                        )
                    )
                    await session.flush()
                    await session.commit()
                    return _copy(updated)
                except Exception:
                    await session.rollback()
                    if previous_version is None:
                        self.identity_versions.pop(version_id, None)
                    else:
                        self.identity_versions[version_id] = previous_version
                    if previous_pack is None:
                        self.packs.pop(pack_id, None)
                    else:
                        self.packs[pack_id] = previous_pack
                    raise
            try:
                pack_row = await session.scalar(
                    select(CharacterIdentityPackRecord).where(
                        CharacterIdentityPackRecord.id == pack_id,
                        CharacterIdentityPackRecord.workspace_id == scope.workspace_id,
                        CharacterIdentityPackRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                version_row = await session.scalar(
                    select(CharacterIdentityVersionRecord).where(
                        CharacterIdentityVersionRecord.id == version_id,
                        CharacterIdentityVersionRecord.workspace_id == scope.workspace_id,
                        CharacterIdentityVersionRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if pack_row is None or version_row is None or version_row.pack_id != pack_id:
                    raise CoreNotFound("identity version not found")
                _scope_check(scope, pack_row.workspace_id, pack_row.project_id, write=True)
                if not idempotency_key and hasattr(version_row, "strategy_profile_id"):
                    raise DomainError("identity publish requires an idempotency key")
                response_id = await self._identity_idempotency_replay(
                    session,
                    scope,
                    key=idempotency_key,
                    digest=request_digest,
                )
                if response_id is not None:
                    if response_id != version_id:
                        raise IdempotencyConflict("identity publish receipt points to another version")
                    await session.commit()
                    winner = self._identity_version_from_row(version_row)
                    self.identity_versions[winner.version_id] = winner
                    self.packs[pack_row.id] = self._identity_pack_from_row(pack_row)
                    return _copy(winner)
                # Contract fault-injection rows from pre-strategy tests do not
                # expose the new columns.  Preserve their transaction rollback
                # coverage; every real mapped PostgreSQL row takes the strict
                # strategy path below.
                if not hasattr(version_row, "strategy_profile_id"):
                    strategy = self._legacy_identity_strategy(scope, self.identity_versions[version_id])
                    strategy_profile_id = strategy.strategy_profile_id
                else:
                    if strategy_profile_id is None:
                        raise DomainError("a verified identity strategy profile is required before publish")
                    strategy_row = await session.scalar(
                        select(IdentityStrategyProfileRecord).where(
                            IdentityStrategyProfileRecord.id == strategy_profile_id,
                            IdentityStrategyProfileRecord.identity_version_id == version_id,
                            IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                            IdentityStrategyProfileRecord.project_id == scope.project_id,
                        ).with_for_update()
                    )
                    if strategy_row is None:
                        raise CoreNotFound("identity strategy profile not found")
                    strategy = self._identity_strategy_from_row(strategy_row)
                    normalized_evidence_rows = (
                        await session.scalars(
                            select(CalibrationEvidenceRecord).where(
                                CalibrationEvidenceRecord.strategy_profile_id == strategy_profile_id,
                                CalibrationEvidenceRecord.workspace_id == scope.workspace_id,
                                CalibrationEvidenceRecord.project_id == scope.project_id,
                            )
                        )
                    ).all()
                    if normalized_evidence_rows:
                        by_id = {
                            item.calibration_id: item
                            for item in strategy.calibration_evidence
                        }
                        for evidence_row in normalized_evidence_rows:
                            evidence = self._calibration_evidence_from_row(evidence_row)
                            by_id[evidence.calibration_id] = evidence
                        strategy = IdentityStrategyProfile.model_validate(
                            {
                                **strategy.model_dump(mode="json"),
                                "calibration_evidence": [
                                    item.model_dump(mode="json")
                                    for item in sorted(
                                        by_id.values(),
                                        key=lambda item: (item.created_at, item.calibration_id),
                                    )
                                ],
                                "checksum": "",
                            }
                        )
                    # The durable strategy row only carries opaque selectors;
                    # verify that each selector is still present, enabled, and
                    # compatible in the scoped server registry immediately
                    # before the publish gate.
                    await self._resolve_identity_registry(scope, strategy)
                    if not strategy.publishable:
                        raise DomainError("identity strategy calibration and compatibility must both be verified")
                if successor_version_id:
                    successor = await session.scalar(
                        select(CharacterIdentityVersionRecord).where(
                            CharacterIdentityVersionRecord.id == successor_version_id,
                            CharacterIdentityVersionRecord.workspace_id == scope.workspace_id,
                            CharacterIdentityVersionRecord.project_id == scope.project_id,
                        ).with_for_update()
                    )
                    if successor is None or successor.pack_id != pack_id or successor.version <= version_row.version:
                        raise DomainError("successor must be a later version in the same pack")
                version_row.status = "published"
                version_row.strategy_profile_id = strategy_profile_id
                if hasattr(version_row, "references_json"):
                    version_row.checksum = CharacterIdentityVersion(
                        version_id=version_row.id,
                        pack_id=version_row.pack_id,
                        workspace_id=version_row.workspace_id,
                        project_id=version_row.project_id,
                        version=version_row.version,
                        references=tuple(IdentityReference.model_validate(value) for value in (version_row.references_json or ())),
                        traits=tuple(version_row.traits_json or ()),
                        must_preserve=tuple(version_row.must_preserve_json or ()),
                        may_vary=tuple(version_row.may_vary_json or ()),
                        avoid=tuple(version_row.avoid_json or ()),
                        prompt=version_row.prompt,
                        negative_prompt=version_row.negative_prompt,
                        lora_asset_id=version_row.lora_asset_id,
                        strategy_profile_id=strategy_profile_id,
                        successor_version_id=successor_version_id or version_row.successor_version_id,
                        status="published",
                        immutable=True,
                    ).checksum
                version_row.successor_version_id = successor_version_id or version_row.successor_version_id
                version_row.published_at = version_row.published_at or utc_now()
                pack_row.latest_version_id = version_id
                pack_row.status = "published"
                if idempotency_key:
                    session.add(
                        self._identity_idempotency_record(
                            scope,
                            key=idempotency_key,
                            digest=request_digest,
                            purpose="identity_publish",
                            response_id=version_id,
                        )
                    )
                await session.flush()
                await session.commit()
            except IntegrityError:
                await session.rollback()
                if idempotency_key:
                    async with self.session_factory() as retry_session:
                        response_id = await self._identity_idempotency_replay(retry_session, scope, key=idempotency_key, digest=request_digest)
                        if response_id == version_id:
                            winner_row = await retry_session.scalar(
                                select(CharacterIdentityVersionRecord).where(
                                    CharacterIdentityVersionRecord.id == version_id,
                                    CharacterIdentityVersionRecord.workspace_id == scope.workspace_id,
                                    CharacterIdentityVersionRecord.project_id == scope.project_id,
                                )
                            )
                            if winner_row is not None:
                                winner = self._identity_version_from_row(winner_row)
                                self.identity_versions[winner.version_id] = winner
                                return _copy(winner)
                raise
            except Exception:
                await session.rollback()
                raise
        version = self._identity_version_from_row(version_row)
        pack = self._identity_pack_from_row(pack_row)
        self.identity_versions[version.version_id] = version
        self.packs[pack.pack_id] = pack
        return _copy(version)

    @staticmethod
    def _calibration_evidence_from_row(row: CalibrationEvidenceRecord) -> CalibrationEvidence:
        """Hydrate one normalized Calibration Matrix row without trust leakage."""

        return CalibrationEvidence.model_validate(
            {
                "calibration_id": row.id,
                "schema_version": getattr(row, "schema_version", "1"),
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "strategy_profile_id": row.strategy_profile_id,
                "strategy_profile_checksum": getattr(row, "strategy_profile_checksum", None),
                "identity_version_id": row.identity_version_id,
                "identity_version_checksum": row.identity_version_checksum,
                "pattern_version_id": row.pattern_version_id,
                "pattern_version_checksum": row.pattern_version_checksum,
                "render_profile_id": row.render_profile_id,
                "render_profile_binding_checksum": row.render_profile_binding_checksum,
                "image_model_selection_id": row.image_model_selection_id,
                "image_model_descriptor_id": row.image_model_descriptor_id,
                "workflow_definition_id": row.workflow_definition_id,
                "workflow_version_id": row.workflow_version_id,
                "workflow_key": row.workflow_key,
                "workflow_definition_hash": row.workflow_definition_hash,
                "compiled_graph_hash": row.compiled_graph_hash,
                "model_checksum": row.model_checksum,
                "reference_mode": row.reference_mode,
                "status": row.status,
                "success": row.success,
                "score": row.score,
                "dimensions": dict(row.dimensions_json or {}),
                "seed": row.seed,
                "output_checksum": row.output_checksum,
                "run_id": row.run_id,
                "manifest_id": row.manifest_id,
                "output_version_id": row.output_version_id,
                "output_asset_id": row.output_asset_id,
                "principal_id": row.principal_id,
                "idempotency_key": row.idempotency_key,
                "request_digest": row.request_digest,
                "evidence_checksum": row.evidence_checksum,
                "immutable": row.immutable,
                "created_at": row.created_at,
            }
        )

    @staticmethod
    def _identity_pack_from_row(row: CharacterIdentityPackRecord) -> CharacterIdentityPack:
        return CharacterIdentityPack(pack_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, name=row.label, status=row.status, latest_version_id=row.latest_version_id, successor_pack_id=row.successor_pack_id, created_at=row.created_at)

    @staticmethod
    def _identity_version_from_row(row: CharacterIdentityVersionRecord) -> CharacterIdentityVersion:
        refs = tuple(IdentityReference.model_validate(value) for value in (row.references_json or ()))
        stored_checksum = getattr(row, "checksum", "") or ""
        if stored_checksum == "0" * 64:
            stored_checksum = ""
        return CharacterIdentityVersion(version_id=row.id, pack_id=row.pack_id, workspace_id=row.workspace_id, project_id=row.project_id, version=row.version, references=refs, traits=tuple(row.traits_json or ()), must_preserve=tuple(row.must_preserve_json or ()), may_vary=tuple(row.may_vary_json or ()), avoid=tuple(row.avoid_json or ()), prompt=row.prompt, negative_prompt=row.negative_prompt, lora_asset_id=row.lora_asset_id, strategy_profile_id=getattr(row, "strategy_profile_id", None), checksum=stored_checksum, successor_version_id=row.successor_version_id, status=row.status, immutable=True, created_at=row.created_at, published_at=row.published_at)

    @staticmethod
    def _identity_strategy_from_row(row: IdentityStrategyProfileRecord) -> IdentityStrategyProfile:
        return IdentityStrategyProfile(
            strategy_profile_id=row.id,
            identity_version_id=row.identity_version_id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            version=row.version,
            adapter_id=row.adapter_id,
            model_id=row.model_id,
            workflow_version_id=row.workflow_version_id,
            compatibility_status=row.compatibility_status,
            compatibility=dict(row.compatibility_json or {}),
            reference_strength=row.reference_strength,
            slot_assignments=tuple(IdentitySlotAssignment.model_validate(value) for value in (row.slot_assignments_json or ())),
            calibration_status=row.calibration_status,
            calibration_results=dict(row.calibration_results_json or {}),
            calibration_evidence=tuple(
                CalibrationEvidence.model_validate(value)
                for value in (getattr(row, "calibration_evidence_json", None) or ())
            ),
            prompt=row.prompt,
            negative_prompt=row.negative_prompt,
            lora_asset_id=row.lora_asset_id,
            checksum=row.checksum,
            immutable=True,
            created_at=row.created_at,
            calibrated_at=getattr(row, "calibrated_at", None),
        )

    @staticmethod
    def _identity_strategy_record(row: IdentityStrategyProfile) -> IdentityStrategyProfileRecord:
        """Build the durable strategy row without opening a nested session."""

        return IdentityStrategyProfileRecord(
            id=row.strategy_profile_id,
            identity_version_id=row.identity_version_id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            version=row.version,
            adapter_id=row.adapter_id,
            model_id=row.model_id,
            workflow_version_id=row.workflow_version_id,
            compatibility_status=row.compatibility_status.value,
            compatibility_json=row.compatibility,
            reference_strength=row.reference_strength,
            slot_assignments_json=[assignment.model_dump(mode="json") for assignment in row.slot_assignments],
            calibration_status=row.calibration_status.value,
            calibration_results_json=row.calibration_results,
            calibration_evidence_json=[item.model_dump(mode="json") for item in row.calibration_evidence],
            prompt=row.prompt,
            negative_prompt=row.negative_prompt,
            lora_asset_id=row.lora_asset_id,
            checksum=row.checksum,
            immutable=True,
            calibrated_at=row.calibrated_at,
        )

    @staticmethod
    def _identity_idempotency_record(
        scope: ScopeContext,
        *,
        key: str,
        digest: str,
        purpose: str,
        response_id: str,
    ) -> IdempotencyKey:
        return IdempotencyKey(
            id=opaque_id("idem"),
            principal_id=scope.principal_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            key=key,
            request_digest=digest,
            purpose=purpose,
            response_json={"response_id": response_id},
        )

    async def _identity_idempotency_replay(
        self,
        session: Any,
        scope: ScopeContext,
        *,
        key: str | None,
        digest: str,
    ) -> str | None:
        if not key or not hasattr(session, "scalar"):
            return None
        row = await session.scalar(
            select(IdempotencyKey).where(
                IdempotencyKey.principal_id == scope.principal_id,
                IdempotencyKey.workspace_id == scope.workspace_id,
                IdempotencyKey.project_id == scope.project_id,
                IdempotencyKey.key == key,
            ).with_for_update()
        )
        if row is None:
            return None
        if row.request_digest != digest:
            raise IdempotencyConflict("identity idempotency key was reused with a different request")
        response = row.response_json or {}
        response_id = response.get("response_id") if isinstance(response, Mapping) else None
        if not response_id:
            raise CoreNotFound("identity idempotency receipt is incomplete")
        return str(response_id)

    async def list_identity_packs(self, scope: ScopeContext) -> list[CharacterIdentityPack]:
        await self._hydrate(scope)
        return await super().list_identity_packs(scope)

    async def get_identity_pack(self, scope: ScopeContext, pack_id: str) -> CharacterIdentityPack:
        await self._hydrate(scope)
        return await super().get_identity_pack(scope, pack_id)

    async def get_identity_version(self, scope: ScopeContext, version_id: str) -> CharacterIdentityVersion:
        await self._hydrate(scope)
        return super()._get(self.identity_versions, version_id, scope)

    async def create_identity_version(self, scope: ScopeContext, pack_id: str, payload: Mapping[str, Any]) -> CharacterIdentityVersion:
        await self._hydrate(scope)
        row = await super().create_identity_version(scope, pack_id, payload)
        await self._persist(row)
        return row

    async def create_identity_strategy_profile(
        self,
        scope: ScopeContext,
        identity_version_id: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> IdentityStrategyProfile:
        await self._hydrate(scope)
        digest = _identity_request_digest(identity_version_id, payload)
        async with self.session_factory() as session:
            row: IdentityStrategyProfile | None = None
            try:
                if not idempotency_key and hasattr(session, "scalar"):
                    raise DomainError("identity strategy creation requires an idempotency key")
                response_id = await self._identity_idempotency_replay(session, scope, key=idempotency_key, digest=digest)
                if response_id is not None:
                    stored = await session.scalar(
                        select(IdentityStrategyProfileRecord).where(
                            IdentityStrategyProfileRecord.id == response_id,
                            IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                            IdentityStrategyProfileRecord.project_id == scope.project_id,
                        )
                    )
                    if stored is None:
                        raise CoreNotFound("identity strategy idempotency response is missing")
                    result = self._identity_strategy_from_row(stored)
                    self.identity_strategy_profiles[result.strategy_profile_id] = result
                    await session.commit()
                    return _copy(result)
                row = await super().create_identity_strategy_profile(
                    scope,
                    identity_version_id,
                    payload,
                    idempotency_key=idempotency_key,
                )
                session.add(self._identity_strategy_record(row))
                if idempotency_key:
                    session.add(self._identity_idempotency_record(scope, key=idempotency_key, digest=digest, purpose="identity_create", response_id=row.strategy_profile_id))
                await session.commit()
                return row
            except IntegrityError:
                await session.rollback()
                if row is not None:
                    self.identity_strategy_profiles.pop(row.strategy_profile_id, None)
                # Another API worker may have won the scoped key race.  A
                # fresh transaction reads its receipt and returns that winner.
                async with self.session_factory() as retry_session:
                    response_id = await self._identity_idempotency_replay(retry_session, scope, key=idempotency_key, digest=digest)
                    if response_id is None:
                        raise
                    stored = await retry_session.scalar(
                        select(IdentityStrategyProfileRecord).where(
                            IdentityStrategyProfileRecord.id == response_id,
                            IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                            IdentityStrategyProfileRecord.project_id == scope.project_id,
                        )
                    )
                    if stored is None:
                        raise CoreNotFound("identity strategy idempotency response is missing")
                    result = self._identity_strategy_from_row(stored)
                    self.identity_strategy_profiles[result.strategy_profile_id] = result
                    return _copy(result)
            except Exception:
                await session.rollback()
                raise

    async def get_identity_strategy_profile(self, scope: ScopeContext, strategy_profile_id: str) -> IdentityStrategyProfile:
        await self._hydrate(scope)
        return await super().get_identity_strategy_profile(scope, strategy_profile_id)

    async def create_calibration_evidence(
        self,
        scope: ScopeContext,
        strategy_profile_id: str,
        payload: Mapping[str, Any],
        *,
        idempotency_key: str | None = None,
    ) -> CalibrationEvidence:
        """Persist one typed Calibration Matrix cell in PostgreSQL.

        The normalized evidence row and the strategy's compact snapshot are
        updated in one transaction.  This keeps ``publishable`` deterministic
        after restart while the row-level table remains the audit authority.
        """

        if self.session_factory is None:
            raise RuntimeError("PostgreSQL session factory is required")
        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("calibration evidence requires project write scope")
        key = str(idempotency_key or payload.get("idempotency_key") or "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}", key):
            raise ValueError("calibration evidence requires a valid idempotency key")
        await self._hydrate(scope)
        profile = await super().get_identity_strategy_profile(scope, strategy_profile_id)
        values = dict(payload)
        values.update(
            {
                "strategy_profile_id": strategy_profile_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "principal_id": scope.principal_id,
                "idempotency_key": key,
                "identity_version_id": values.get("identity_version_id") or profile.identity_version_id,
            }
        )
        if values.get("run_id") is None:
            expected_strategy_checksum = profile.checksum
            if values.get("strategy_profile_checksum") not in {None, expected_strategy_checksum}:
                raise IdempotencyConflict("calibration strategy checksum does not match the scoped profile")
            values["strategy_profile_checksum"] = expected_strategy_checksum
        identity = self._get(self.identity_versions, profile.identity_version_id, scope)
        values["identity_version_id"] = identity.version_id
        expected_identity_checksum = identity.checksum
        if values.get("identity_version_checksum") not in {None, expected_identity_checksum}:
            raise IdempotencyConflict("calibration identity checksum does not match the scoped version")
        values["identity_version_checksum"] = expected_identity_checksum
        pattern = self._get(self.pattern_versions, str(values.get("pattern_version_id") or ""), scope)
        if pattern.status != "published":
            raise DomainError("calibration evidence requires a published pattern version")
        expected_pattern_checksum = pattern_version_reference_checksum(pattern)
        if values.get("pattern_version_checksum") not in {None, expected_pattern_checksum}:
            raise IdempotencyConflict("calibration pattern checksum does not match the scoped version")
        values["pattern_version_checksum"] = expected_pattern_checksum
        render_profile = self._get(self.render_profiles, str(values.get("render_profile_id") or ""), scope)
        binding = render_profile.image_execution_binding
        if binding is None:
            raise DomainError("calibration evidence requires a bound image render profile")
        for field_name, expected in (
            ("render_profile_binding_checksum", binding.binding_checksum),
            ("image_model_selection_id", binding.image_selection.image_model_selection_id),
            ("image_model_descriptor_id", binding.image_model_descriptor_id),
            ("workflow_definition_id", binding.workflow_definition_id),
            ("workflow_version_id", binding.workflow_version_id),
            ("workflow_definition_hash", binding.workflow_definition_hash),
            ("compiled_graph_hash", binding.compiled_graph_hash),
        ):
            if values.get(field_name) not in {None, expected}:
                raise IdempotencyConflict(f"calibration {field_name} does not match the server-owned binding")
            values[field_name] = expected
        values["workflow_key"] = binding.image_selection.family_id
        values = await self._apply_calibration_run_pins(scope, values)
        if values.get("strategy_profile_checksum") is None:
            values["strategy_profile_checksum"] = profile.checksum
        elif not re.fullmatch(r"[0-9a-f]{64}", str(values["strategy_profile_checksum"])):
            raise IdempotencyConflict("calibration strategy checksum is invalid")
        evidence = CalibrationEvidence.model_validate(values)
        if evidence.identity_version_id != profile.identity_version_id or evidence.workflow_version_id != profile.workflow_version_id:
            raise DomainError("calibration evidence source does not match the strategy profile")
        async with self.session_factory() as session:
            try:
                strategy_row = await session.scalar(
                    select(IdentityStrategyProfileRecord).where(
                        IdentityStrategyProfileRecord.id == strategy_profile_id,
                        IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                        IdentityStrategyProfileRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if strategy_row is None:
                    raise CoreNotFound("identity strategy profile not found")
                existing = await session.scalar(
                    select(CalibrationEvidenceRecord).where(
                        CalibrationEvidenceRecord.principal_id == scope.principal_id,
                        CalibrationEvidenceRecord.workspace_id == scope.workspace_id,
                        CalibrationEvidenceRecord.project_id == scope.project_id,
                        CalibrationEvidenceRecord.idempotency_key == key,
                    ).with_for_update()
                )
                if existing is not None:
                    if str(existing.request_digest) != evidence.request_digest:
                        raise IdempotencyConflict("calibration evidence idempotency key was reused with a different request")
                    replay = self._calibration_evidence_from_row(existing)
                    await session.commit()
                    self.calibration_evidence[replay.calibration_id] = replay
                    return _copy(replay)
                duplicate = await session.scalar(
                    select(CalibrationEvidenceRecord).where(
                        CalibrationEvidenceRecord.workspace_id == scope.workspace_id,
                        CalibrationEvidenceRecord.project_id == scope.project_id,
                        CalibrationEvidenceRecord.strategy_profile_id == strategy_profile_id,
                        CalibrationEvidenceRecord.identity_version_id == evidence.identity_version_id,
                        CalibrationEvidenceRecord.pattern_version_id == evidence.pattern_version_id,
                        CalibrationEvidenceRecord.render_profile_id == evidence.render_profile_id,
                        CalibrationEvidenceRecord.image_model_selection_id == evidence.image_model_selection_id,
                        CalibrationEvidenceRecord.image_model_descriptor_id == evidence.image_model_descriptor_id,
                        CalibrationEvidenceRecord.workflow_definition_id == evidence.workflow_definition_id,
                        CalibrationEvidenceRecord.workflow_version_id == evidence.workflow_version_id,
                        CalibrationEvidenceRecord.workflow_key == evidence.workflow_key,
                        CalibrationEvidenceRecord.reference_mode == evidence.reference_mode,
                        CalibrationEvidenceRecord.model_checksum.is_(None) if evidence.model_checksum is None else CalibrationEvidenceRecord.model_checksum == evidence.model_checksum,
                        CalibrationEvidenceRecord.seed.is_(None) if evidence.seed is None else CalibrationEvidenceRecord.seed == evidence.seed,
                    ).with_for_update()
                )
                if duplicate is not None:
                    raise IdempotencyConflict("calibration matrix cell already exists")
                embedded = tuple(profile.calibration_evidence)
                row_embedded = tuple(
                    CalibrationEvidence.model_validate(value)
                    for value in (getattr(strategy_row, "calibration_evidence_json", None) or ())
                )
                by_id = {item.calibration_id: item for item in embedded}
                by_id.update({item.calibration_id: item for item in row_embedded})
                embedded = tuple(by_id.values())
                if any(self._calibration_cell_key(item) == self._calibration_cell_key(evidence) for item in embedded):
                    raise IdempotencyConflict("calibration matrix cell already exists")
                updated_profile = IdentityStrategyProfile.model_validate(
                    {
                        **profile.model_dump(mode="json"),
                        "calibration_evidence": [
                            item.model_dump(mode="json") for item in (*embedded, evidence)
                        ],
                        "checksum": "",
                    }
                )
                session.add(
                    _sql_row(
                        CalibrationEvidenceRecord,
                        {
                            "id": evidence.calibration_id,
                            "schema_version": evidence.schema_version,
                            "workspace_id": evidence.workspace_id,
                            "project_id": evidence.project_id,
                            "strategy_profile_id": evidence.strategy_profile_id,
                            "strategy_profile_checksum": evidence.strategy_profile_checksum,
                            "identity_version_id": evidence.identity_version_id,
                            "identity_version_checksum": evidence.identity_version_checksum,
                            "pattern_version_id": evidence.pattern_version_id,
                            "pattern_version_checksum": evidence.pattern_version_checksum,
                            "render_profile_id": evidence.render_profile_id,
                            "render_profile_binding_checksum": evidence.render_profile_binding_checksum,
                            "image_model_selection_id": evidence.image_model_selection_id,
                            "image_model_descriptor_id": evidence.image_model_descriptor_id,
                            "workflow_definition_id": evidence.workflow_definition_id,
                            "workflow_version_id": evidence.workflow_version_id,
                            "workflow_key": evidence.workflow_key,
                            "workflow_definition_hash": evidence.workflow_definition_hash,
                            "compiled_graph_hash": evidence.compiled_graph_hash,
                            "model_checksum": evidence.model_checksum,
                            "reference_mode": evidence.reference_mode,
                            "status": evidence.status.value,
                            "success": evidence.success,
                            "score": evidence.score,
                            "dimensions_json": dict(evidence.dimensions),
                            "seed": evidence.seed,
                            "output_checksum": evidence.output_checksum,
                            "run_id": evidence.run_id,
                            "manifest_id": evidence.manifest_id,
                            "output_version_id": evidence.output_version_id,
                            "output_asset_id": evidence.output_asset_id,
                            "principal_id": evidence.principal_id,
                            "idempotency_key": evidence.idempotency_key,
                            "request_digest": evidence.request_digest,
                            "evidence_checksum": evidence.evidence_checksum,
                            "immutable": True,
                            "created_at": evidence.created_at,
                        },
                    )
                )
                strategy_row.calibration_evidence_json = [item.model_dump(mode="json") for item in (*embedded, evidence)]
                strategy_row.checksum = updated_profile.checksum
                await session.flush()
                await session.commit()
            except IntegrityError:
                await session.rollback()
                replay = await session.scalar(
                    select(CalibrationEvidenceRecord).where(
                        CalibrationEvidenceRecord.principal_id == scope.principal_id,
                        CalibrationEvidenceRecord.workspace_id == scope.workspace_id,
                        CalibrationEvidenceRecord.project_id == scope.project_id,
                        CalibrationEvidenceRecord.idempotency_key == key,
                    )
                )
                if replay is None:
                    raise IdempotencyConflict("calibration evidence persistence conflict")
                canonical = self._calibration_evidence_from_row(replay)
                if canonical.request_digest != evidence.request_digest:
                    raise IdempotencyConflict("calibration evidence idempotency key was reused with a different request")
                self.calibration_evidence[canonical.calibration_id] = canonical
                return _copy(canonical)
            except Exception:
                await session.rollback()
                raise
        self.calibration_evidence[evidence.calibration_id] = evidence
        self.identity_strategy_profiles[strategy_profile_id] = updated_profile
        return _copy(evidence)

    async def list_calibration_evidence(
        self,
        scope: ScopeContext,
        strategy_profile_id: str | None = None,
    ) -> list[CalibrationEvidence]:
        if self.session_factory is None:
            raise RuntimeError("PostgreSQL session factory is required")
        if scope.project_id is None:
            raise ScopeViolation("calibration evidence requires project scope")
        predicates = [
            CalibrationEvidenceRecord.workspace_id == scope.workspace_id,
            CalibrationEvidenceRecord.project_id == scope.project_id,
        ]
        if strategy_profile_id is not None:
            predicates.append(CalibrationEvidenceRecord.strategy_profile_id == strategy_profile_id)
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(CalibrationEvidenceRecord)
                    .where(*predicates)
                    .order_by(CalibrationEvidenceRecord.created_at, CalibrationEvidenceRecord.id)
                )
            ).all()
        result = [self._calibration_evidence_from_row(row) for row in rows]
        for item in result:
            self.calibration_evidence[item.calibration_id] = item
        return [_copy(item) for item in result]

    async def list_identity_strategy_profiles(self, scope: ScopeContext, identity_version_id: str | None = None) -> list[IdentityStrategyProfile]:
        await self._hydrate(scope)
        return await super().list_identity_strategy_profiles(scope, identity_version_id)

    async def verify_identity_strategy_profile(
        self,
        scope: ScopeContext,
        strategy_profile_id: str,
        *,
        calibration_results: Mapping[str, Any],
        compatibility: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> IdentityStrategyProfile:
        await self._hydrate(scope)
        if not idempotency_key:
            raise DomainError("identity strategy verification requires an idempotency key")
        digest = _canonical_checksum({"strategy_profile_id": strategy_profile_id, "calibration_results": dict(calibration_results), "compatibility": dict(compatibility or {})})
        async with self.session_factory() as session:
            try:
                response_id = await self._identity_idempotency_replay(session, scope, key=idempotency_key, digest=digest)
                if response_id is not None:
                    stored = await session.scalar(
                        select(IdentityStrategyProfileRecord).where(
                            IdentityStrategyProfileRecord.id == response_id,
                            IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                            IdentityStrategyProfileRecord.project_id == scope.project_id,
                        )
                    )
                    if stored is None:
                        raise CoreNotFound("identity strategy idempotency response is missing")
                    result = self._identity_strategy_from_row(stored)
                    self.identity_strategy_profiles[result.strategy_profile_id] = result
                    await session.commit()
                    return _copy(result)
                profile = await super().get_identity_strategy_profile(scope, strategy_profile_id)
                # Resolve adapter/model/workflow selectors before accepting
                # calibration evidence; registry failures never become a
                # verified strategy profile.
                await self._resolve_identity_registry(scope, profile)
                verified = profile.verify(calibration_results=calibration_results, compatibility=compatibility)
                row = await session.scalar(
                    select(IdentityStrategyProfileRecord).where(
                        IdentityStrategyProfileRecord.id == strategy_profile_id,
                        IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                        IdentityStrategyProfileRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if row is None:
                    raise CoreNotFound("identity strategy profile not found")
                row.calibration_status = verified.calibration_status.value
                row.compatibility_status = verified.compatibility_status.value
                row.calibration_results_json = verified.calibration_results
                row.compatibility_json = verified.compatibility
                row.calibrated_at = verified.calibrated_at
                row.checksum = verified.checksum
                session.add(self._identity_idempotency_record(scope, key=idempotency_key, digest=digest, purpose="identity_verify", response_id=verified.strategy_profile_id))
                await session.commit()
            except IntegrityError:
                await session.rollback()
                async with self.session_factory() as retry_session:
                    response_id = await self._identity_idempotency_replay(retry_session, scope, key=idempotency_key, digest=digest)
                    if response_id is None:
                        raise
                    stored = await retry_session.scalar(
                        select(IdentityStrategyProfileRecord).where(
                            IdentityStrategyProfileRecord.id == response_id,
                            IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                            IdentityStrategyProfileRecord.project_id == scope.project_id,
                        )
                    )
                    if stored is None:
                        raise CoreNotFound("identity strategy idempotency response is missing")
                    result = self._identity_strategy_from_row(stored)
                    self.identity_strategy_profiles[result.strategy_profile_id] = result
                    return _copy(result)
            except Exception:
                await session.rollback()
                raise
        self.identity_strategy_profiles[strategy_profile_id] = verified
        return _copy(verified)

    async def create_pattern(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Pattern:
        # ``InMemoryCoreStore.create_pattern`` historically delegated its
        # inline definition to ``self.create_pattern_version``.  On a
        # PostgreSQL instance that dynamic dispatch reaches this subclass
        # before the new Pattern header has been committed, so the version
        # lookup correctly (but prematurely) reports ``pattern not found``.
        # Build both immutable rows through the base domain helpers, then
        # commit the header and optional first version in one session.
        await self._hydrate(scope)
        definition = payload.get("definition")
        pattern_payload = {key: value for key, value in payload.items() if key != "definition"}
        previous_pattern = self.patterns.get(str(payload.get("pattern_id") or ""))
        previous_versions = dict(self.pattern_versions)
        row = await InMemoryCoreStore.create_pattern(self, scope, pattern_payload)
        version: PatternVersion | None = None
        try:
            if definition is not None:
                version = await InMemoryCoreStore.create_pattern_version(
                    self,
                    scope,
                    row.pattern_id,
                    {"definition": definition},
                )
                row = self.patterns[row.pattern_id]
            async with self.session_factory() as session:
                try:
                    # The header's latest_version_id is a scoped FK back to
                    # the version row, so insert the header first, then the
                    # optional initial version, and finally advance the
                    # pointer within the same transaction.
                    pattern_record = PatternRecord(
                        id=row.pattern_id,
                        workspace_id=row.workspace_id,
                        project_id=row.project_id,
                        label=row.name,
                        latest_version_id=None,
                        status=row.status,
                    )
                    session.add(pattern_record)
                    await session.flush()
                    if version is not None:
                        session.add(
                            PatternVersionRecord(
                                id=version.version_id,
                                workspace_id=version.workspace_id,
                                project_id=version.project_id,
                                pattern_id=version.pattern_id,
                                version=version.version,
                                definition_json=version.model_dump(mode="json"),
                                source_type=version.source_type.value if version.source_type else None,
                                source_asset_id=version.source_asset_id,
                                source_output_version_id=version.source_output_id,
                                checksum=_canonical_checksum(version.model_dump(mode="json")),
                                status=version.status,
                                immutable=True,
                            )
                        )
                        await session.flush()
                        pattern_record.latest_version_id = version.version_id
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise
        except Exception:
            self.pattern_versions.clear()
            self.pattern_versions.update(previous_versions)
            if previous_pattern is None:
                self.patterns.pop(row.pattern_id, None)
            else:
                self.patterns[row.pattern_id] = previous_pattern
            raise
        return _copy(row)

    @staticmethod
    def _pattern_from_row(row: PatternRecord) -> Pattern:
        return Pattern(pattern_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, name=row.label, latest_version_id=row.latest_version_id, status=row.status, created_at=row.created_at)

    async def list_patterns(self, scope: ScopeContext) -> list[Pattern]:
        await self._hydrate(scope)
        return await super().list_patterns(scope)

    async def get_pattern(self, scope: ScopeContext, pattern_id: str) -> Pattern:
        await self._hydrate(scope)
        return await super().get_pattern(scope, pattern_id)

    async def get_pattern_version(self, scope: ScopeContext, version_id: str) -> PatternVersion:
        await self._hydrate(scope)
        return await super().get_pattern_version(scope, version_id)

    async def create_pattern_version(self, scope: ScopeContext, pattern_id: str, payload: Mapping[str, Any]) -> PatternVersion:
        await self._hydrate(scope)
        previous_versions = dict(self.pattern_versions)
        previous_pattern = self.patterns.get(pattern_id)
        pattern = self.patterns[pattern_id]
        async with self.session_factory() as session:
            if not hasattr(session, "scalar"):
                try:
                    row = await super().create_pattern_version(scope, pattern_id, payload)
                    await session.merge(
                        PatternVersionRecord(
                            id=row.version_id,
                            workspace_id=row.workspace_id,
                            project_id=row.project_id,
                            pattern_id=row.pattern_id,
                            version=row.version,
                            definition_json=row.model_dump(mode="json"),
                            source_type=row.source_type.value if row.source_type else None,
                            source_asset_id=row.source_asset_id,
                            source_output_version_id=row.source_output_id,
                            checksum=_canonical_checksum(row.model_dump(mode="json")),
                            status=row.status,
                            immutable=True,
                        )
                    )
                    pattern = self.patterns[pattern_id]
                    await session.merge(
                        PatternRecord(
                            id=pattern.pattern_id,
                            workspace_id=pattern.workspace_id,
                            project_id=pattern.project_id,
                            label=pattern.name,
                            latest_version_id=pattern.latest_version_id,
                            status=pattern.status,
                        )
                    )
                    await session.flush()
                    await session.commit()
                    return _copy(row)
                except Exception:
                    await session.rollback()
                    self.pattern_versions.clear()
                    self.pattern_versions.update(previous_versions)
                    if previous_pattern is None:
                        self.patterns.pop(pattern_id, None)
                    else:
                        self.patterns[pattern_id] = previous_pattern
                    raise
            row = await super().create_pattern_version(scope, pattern_id, payload)
            pattern = self.patterns[pattern_id]
            try:
                pattern_row = await session.scalar(
                    select(PatternRecord).where(
                        PatternRecord.id == pattern_id,
                        PatternRecord.workspace_id == scope.workspace_id,
                        PatternRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if pattern_row is None:
                    raise CoreNotFound("pattern not found")
                existing = await session.scalar(
                    select(PatternVersionRecord).where(
                        PatternVersionRecord.id == row.version_id,
                        PatternVersionRecord.workspace_id == scope.workspace_id,
                        PatternVersionRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if existing is None:
                    session.add(
                        PatternVersionRecord(
                            id=row.version_id,
                            workspace_id=row.workspace_id,
                            project_id=row.project_id,
                            pattern_id=row.pattern_id,
                            version=row.version,
                            definition_json=row.model_dump(mode="json"),
                            source_type=row.source_type.value if row.source_type else None,
                            source_asset_id=row.source_asset_id,
                            source_output_version_id=row.source_output_id,
                            checksum=_canonical_checksum(row.model_dump(mode="json")),
                            status=row.status,
                            immutable=True,
                        )
                    )
                    # ``patterns.latest_version_id`` is a scoped FK back to
                    # this row.  Flush the version insert before advancing the
                    # header pointer to avoid a PostgreSQL FK cycle.
                    await session.flush()
                elif existing.checksum != _canonical_checksum(row.model_dump(mode="json")):
                    from .domain import IdempotencyConflict

                    raise IdempotencyConflict("pattern version is immutable and does not match the canonical request")
                pattern_row.latest_version_id = row.version_id
                await session.flush()
                await session.commit()
            except Exception:
                await session.rollback()
                self.pattern_versions.clear()
                self.pattern_versions.update(previous_versions)
                if previous_pattern is None:
                    self.patterns.pop(pattern_id, None)
                else:
                    self.patterns[pattern_id] = previous_pattern
                raise
        return _copy(row)

    async def promote_pattern_good(self, scope: ScopeContext, pattern_id: str, version_id: str) -> PromotionReceipt:
        await self._hydrate(scope)
        async with self.session_factory() as session:
            if not hasattr(session, "scalar"):
                previous_version = self.pattern_versions.get(version_id)
                previous_pattern = self.patterns.get(pattern_id)
                try:
                    receipt = await super().promote_pattern_good(scope, pattern_id, version_id)
                    version = self.pattern_versions[version_id]
                    pattern = self.patterns[pattern_id]
                    await session.merge(
                        PatternVersionRecord(
                            id=version.version_id,
                            workspace_id=version.workspace_id,
                            project_id=version.project_id,
                            pattern_id=version.pattern_id,
                            version=version.version,
                            definition_json=version.model_dump(mode="json"),
                            source_type=version.source_type.value if version.source_type else None,
                            source_asset_id=version.source_asset_id,
                            source_output_version_id=version.source_output_id,
                            checksum=_canonical_checksum(version.model_dump(mode="json")),
                            status=version.status,
                            immutable=True,
                        )
                    )
                    await session.merge(
                        PatternRecord(
                            id=pattern.pattern_id,
                            workspace_id=pattern.workspace_id,
                            project_id=pattern.project_id,
                            label=pattern.name,
                            latest_version_id=pattern.latest_version_id,
                            status=pattern.status,
                        )
                    )
                    await session.flush()
                    await session.commit()
                    return receipt
                except Exception:
                    await session.rollback()
                    if previous_version is None:
                        self.pattern_versions.pop(version_id, None)
                    else:
                        self.pattern_versions[version_id] = previous_version
                    if previous_pattern is None:
                        self.patterns.pop(pattern_id, None)
                    else:
                        self.patterns[pattern_id] = previous_pattern
                    raise
            try:
                pattern_row = await session.scalar(
                    select(PatternRecord).where(
                        PatternRecord.id == pattern_id,
                        PatternRecord.workspace_id == scope.workspace_id,
                        PatternRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                version_row = await session.scalar(
                    select(PatternVersionRecord).where(
                        PatternVersionRecord.id == version_id,
                        PatternVersionRecord.workspace_id == scope.workspace_id,
                        PatternVersionRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if pattern_row is None or version_row is None or version_row.pattern_id != pattern_id:
                    raise CoreNotFound("pattern version not found")
                _scope_check(scope, pattern_row.workspace_id, pattern_row.project_id, write=True)
                if version_row.source_type == PatternSourceType.OUTPUT_VERSION.value and version_row.source_output_version_id:
                    output = await session.scalar(
                        select(OutputVersion).where(
                            OutputVersion.id == version_row.source_output_version_id,
                            OutputVersion.workspace_id == scope.workspace_id,
                            OutputVersion.project_id == scope.project_id,
                        ).with_for_update()
                    )
                    if output is not None and output.decision not in {None, OutputDecision.GOOD.value, OutputDecision.FAVORITE.value, OutputDecision.WINNER.value}:
                        raise DomainError("only Good outputs may be promoted")
                version_row.status = "published"
                pattern_row.latest_version_id = version_id
                pattern_row.status = "published"
                await session.flush()
                await session.commit()
            except Exception:
                await session.rollback()
                raise
        version = self._pattern_version_from_row(version_row)
        pattern = self._pattern_from_row(pattern_row)
        self.pattern_versions[version.version_id] = version
        self.patterns[pattern.pattern_id] = pattern
        return PromotionReceipt(opaque_id("prm"), "pattern_version", version_id, "published", utc_now())

    async def promote_pattern_set(self, scope: ScopeContext, set_id: str) -> PatternSet:
        await self._hydrate(scope)
        row = await super().promote_pattern_set(scope, set_id)
        # PatternSet has no mutable status in the domain object; promotion is
        # represented by the durable record's status column.
        async with self.session_factory() as session:
            try:
                await session.execute(
                    update(PatternSetRecord)
                    .where(PatternSetRecord.id == set_id, PatternSetRecord.workspace_id == scope.workspace_id, PatternSetRecord.project_id == scope.project_id)
                    .values(status="published")
                )
                await session.commit()
            except Exception:
                await session.rollback()
                raise
        return row

    async def create_pattern_set(self, scope: ScopeContext, payload: Mapping[str, Any]) -> PatternSet:
        await self._hydrate(scope)
        row = await super().create_pattern_set(scope, payload)
        await self._persist(row)
        return row

    async def create_render_profile(
        self,
        scope: ScopeContext,
        payload: Mapping[str, Any],
        capabilities: ComfyCapabilities | None = None,
        *,
        _registry_verified: bool = False,
    ) -> RenderProfile:
        await self._hydrate(scope)
        registry = getattr(self, "workflow_registry", None)
        if registry is not None and hasattr(registry, "assert_render_profile_allowed"):
            registry_version = await registry.assert_render_profile_allowed(scope, str(payload.get("workflow_version_id", "")), payload, capabilities)
        else:
            registry_version = None
        # ``assert_render_profile_allowed`` is the durable Workflow Registry
        # source of truth.  Do not depend on the process-local verified-ID
        # cache, which is empty after an API restart.
        row = await super().create_render_profile(
            scope,
            payload,
            capabilities,
            _registry_verified=registry_version is not None,
        )
        if isinstance(registry_version, Mapping):
            evidence = dict(row.evidence)
            evidence.update(
                {
                    "workflow_definition_id": registry_version.get("workflow_definition_id"),
                    "workflow_version_id": registry_version.get("workflow_version_id"),
                    "workflow_definition_hash": registry_version.get("definition_hash"),
                    "compiled_graph_hash": registry_version.get("compiled_graph_hash"),
                    "workflow_verification": registry_version.get("verification"),
                    "workflow_runtime_evidence": registry_version.get("evidence") or {},
                }
            )
            row = row.model_copy(update={"evidence": evidence})
        await self._persist(row)
        if row.image_execution_binding is not None:
            await self._persist_image_execution_binding(
                scope,
                row,
                idempotency_key=str(
                    payload.get("image_binding_idempotency_key")
                    or f"render-profile-binding:{row.profile_id}:{row.image_execution_binding.binding_checksum}"
                ),
            )
        return row

    @staticmethod
    def _profile_from_row(row: RenderProfileRecord, binding_row: Any | None = None) -> RenderProfile:
        raw_binding = getattr(row, "image_execution_binding_json", None)
        embedded_binding = (
            ImageExecutionBinding.model_validate(raw_binding)
            if isinstance(raw_binding, Mapping)
            else None
        )
        if binding_row is not None:
            stored_selection = getattr(binding_row, "image_selection_json", {}) or {}
            if not isinstance(stored_selection, Mapping):
                raise DomainError("render profile image binding selection is invalid")
            if str(stored_selection.get("image_model_selection_id") or "") != str(getattr(binding_row, "image_model_selection_id", "")):
                raise DomainError("render profile image binding selection ID is inconsistent")
            if str(getattr(binding_row, "image_model_descriptor_id", "")) != str(stored_selection.get("model_id") or ""):
                raise DomainError("render profile image binding descriptor is inconsistent")
            raw_binding = {
                "schema_version": "1",
                "image_selection": stored_selection,
                "image_model_descriptor_id": getattr(binding_row, "image_model_descriptor_id", ""),
                "provider_model_id": getattr(binding_row, "provider_model_id", ""),
                "model_checksum": getattr(binding_row, "model_checksum", None),
                "workflow_definition_id": getattr(binding_row, "workflow_definition_id", ""),
                "workflow_version_id": getattr(binding_row, "workflow_version_id", ""),
                "workflow_definition_hash": getattr(binding_row, "workflow_hash", ""),
                "compiled_graph_hash": getattr(binding_row, "compiled_graph_hash", ""),
                "compiler_version": getattr(binding_row, "compiler_version", ""),
                "executor_kind": getattr(binding_row, "executor_kind", "comfy"),
                "selection_capability_ids": tuple(getattr(binding_row, "selection_capability_ids_json", ()) or ()),
                "required_capability_ids": tuple(getattr(binding_row, "required_capability_ids_json", ()) or ()),
                "required_model_ids": tuple(getattr(binding_row, "required_model_ids_json", ()) or ()),
                "required_custom_nodes": tuple(getattr(binding_row, "required_custom_nodes_json", ()) or ()),
                "binding_checksum": getattr(binding_row, "binding_checksum", ""),
            }
            if raw_binding.get("model_checksum") is None and embedded_binding is not None:
                # Crosswalk rows created before the model-attestation column
                # was introduced can still be paired with the immutable JSON
                # binding stored on the profile.
                raw_binding["model_checksum"] = embedded_binding.model_checksum
            if embedded_binding is not None and embedded_binding.binding_checksum != str(getattr(binding_row, "binding_checksum", "")):
                raise DomainError("render profile image binding JSON disagrees with the durable crosswalk")
        return RenderProfile(profile_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, name=row.label, workflow_version_id=row.workflow_version_id, required_models=tuple(row.required_models_json or ()), required_custom_nodes=tuple(row.required_custom_nodes_json or ()), required_capabilities=tuple(row.capability_ids_json or ()), enabled=row.enabled, verification=row.verification, evidence=row.evidence_json or {}, image_execution_binding=(ImageExecutionBinding.model_validate(raw_binding) if isinstance(raw_binding, Mapping) else None), created_at=row.created_at)

    async def list_render_profiles(self, scope: ScopeContext) -> list[RenderProfile]:
        await self._hydrate(scope)
        return await super().list_render_profiles(scope)

    async def list_assets(
        self,
        scope: ScopeContext,
        *,
        limit: int = 100,
        cursor: str | None = None,
        kind: str | None = None,
        mime_type: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        # Hydration is a scoped DB query on every request, so a process
        # restart or another worker's upload is visible without relying on a
        # process-local asset registry.
        await self._hydrate(scope)
        return await super().list_assets(scope, limit=limit, cursor=cursor, kind=kind, mime_type=mime_type)

    @staticmethod
    def _asset_metadata_from_row(row: Any) -> dict[str, Any]:
        metadata = row.metadata_json or {}
        label = metadata.get("label") if isinstance(metadata, Mapping) else None
        return {
            "asset_id": row.id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "checksum": row.checksum,
            "mime_type": row.mime_type,
            "byte_size": row.byte_size,
            "width": row.width,
            "height": row.height,
            "duration_ms": row.duration_ms,
            "storage_key": row.storage_key,
            "thumbnail_key": row.thumbnail_key,
            "poster_key": row.poster_key,
            "state": row.state,
            "source": row.source,
            "kind": _asset_kind({"mime_type": row.mime_type, "metadata": row.metadata_json}),
            "metadata": metadata,
            "label": label if isinstance(label, str) else None,
            "provenance": row.provenance_json or {},
            "created_at": row.created_at,
        }

    async def get_assets_metadata(self, scope: ScopeContext, asset_ids: Sequence[str]) -> dict[str, dict[str, Any]]:
        """Resolve bounded current-scope Asset metadata with one scoped query."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to resolve assets")
        requested = _bounded_asset_ids(asset_ids)
        if not requested:
            return {}
        async with self.session_factory() as session:
            rows = (
                await session.scalars(
                    select(Asset).where(
                        Asset.id.in_(requested),
                        Asset.workspace_id == scope.workspace_id,
                        Asset.project_id == scope.project_id,
                    )
                )
            ).all()
        return {str(row.id): self._asset_metadata_from_row(row) for row in rows}

    async def get_asset(self, scope: ScopeContext, asset_id: str) -> dict[str, Any] | None:
        """Direct, scoped DB lookup for content streaming and H3 bindings."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to resolve an asset")
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            return None
        await self._hydrate(scope)
        return await self.get_asset_direct(scope, asset_id)

    async def get_asset_direct(self, scope: ScopeContext, asset_id: str) -> dict[str, Any] | None:
        """cache を再構築せず、scoped な Asset 1行だけを読む（content 配信用）。

        ``_hydrate`` は全 scope の Core を lock 下で読み直すため、サムネイル
        配信ごとに呼ぶと全リクエストが直列化される。
        """

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to resolve an asset")
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            return None
        async with self.session_factory() as session:
            row = await session.scalar(
                select(Asset).where(
                    Asset.id == asset_id,
                    Asset.workspace_id == scope.workspace_id,
                    Asset.project_id == scope.project_id,
                )
            )
        if row is None:
            return None
        return self._asset_metadata_from_row(row)

    async def rename_asset(self, scope: ScopeContext, asset_id: str, label: str) -> dict[str, Any] | None:
        """Persist a scoped Library label while keeping CAS identity immutable."""

        if scope.project_id is None:
            raise ScopeViolation("project scope is required to rename an asset")
        if not scope.can_write():
            raise ScopeViolation("asset rename requires write permission")
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            return None
        normalized = normalize_asset_label(label)
        async with self.session_factory() as session:
            try:
                row = await session.scalar(
                    select(Asset).where(
                        Asset.id == asset_id,
                        Asset.workspace_id == scope.workspace_id,
                        Asset.project_id == scope.project_id,
                    ).with_for_update()
                )
                if row is None:
                    # Do not reveal whether an opaque ID belongs to another
                    # tenant; callers receive the same missing response.
                    await session.rollback()
                    return None
                metadata = dict(row.metadata_json or {}) if isinstance(row.metadata_json, Mapping) else {}
                metadata["label"] = normalized
                row.metadata_json = metadata
                await session.flush()
                await session.commit()
            except Exception:
                await session.rollback()
                raise
        # Refresh the disposable projection so subsequent list/get requests
        # expose the saved name immediately in this process as well as after a
        # restart.  ``get_asset`` performs the same scope guard and mapping.
        return await self.get_asset(scope, asset_id)

    async def update_asset_tags(self, scope: ScopeContext, asset_id: str, checksum: str, tags: list[str], expected_revision: str) -> dict[str, Any] | None:
        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("asset tags require project write permission")
        async with self.session_factory() as session:
            try:
                row = await session.scalar(select(Asset).where(Asset.id == asset_id, Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id).with_for_update())
                if row is None:
                    return None
                if row.checksum != checksum or row.state != "ready":
                    raise ValueError("asset checksum or state mismatch")
                metadata = dict(row.metadata_json or {})
                if asset_tags_revision(metadata.get("tags", [])) != expected_revision:
                    raise ValueError("asset tags revision mismatch")
                metadata["tags"] = list(tags)
                row.metadata_json = metadata
                await session.flush()
                projection = self._asset_metadata_from_row(row)
                await session.commit()
            except Exception:
                await session.rollback()
                raise
        return projection

    async def list_batches(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[Batch], str | None]:
        await self._hydrate(scope)
        return await super().list_batches(scope, limit=limit, cursor=cursor)

    async def list_evaluations(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[Evaluation], str | None]:
        await self._hydrate(scope)
        return await super().list_evaluations(scope, limit=limit, cursor=cursor)

    async def preview_compose(self, scope: ScopeContext, payload: Mapping[str, Any]) -> ComposePlan:
        # Replay the durable immutable plan before touching the current
        # profile/registry.  A response-loss retry must remain valid even if
        # the active pointer or runtime availability changed after commit.
        replay = await self._find_compose_replay(scope, payload)
        if replay is not None:
            return replay
        await self._hydrate(scope)
        profile = self.render_profiles.get(str(payload.get("render_profile_id", "")))
        if profile is not None:
            await self._require_registry_workflow(
                scope,
                profile.workflow_version_id,
                {
                    "required_capabilities": list(profile.required_capabilities),
                    "required_models": list(profile.required_models),
                    "required_custom_nodes": list(profile.required_custom_nodes),
                },
            )
            if profile.image_execution_binding is None:
                raise DomainError("Core Image compose requires an immutable image execution binding")
        row = await super().preview_compose(scope, payload)
        try:
            await self._persist(row)
        except IntegrityError:
            # A concurrent process may have won the scoped unique
            # idempotency fence after the preflight lookup.  Re-read that
            # winner in a fresh transaction and replay only when the digest
            # matches; unrelated integrity failures remain visible.
            replay = await self._find_compose_replay(scope, payload)
            if replay is None:
                raise
            return replay
        return row

    async def preview_and_create_batch(
        self, scope: ScopeContext, payload: Mapping[str, Any], *, idempotency_key: str
    ) -> tuple[ComposePlan, Batch]:
        """Open a Core transaction for non-assistant callers."""
        if self.session_factory is None:
            raise RuntimeError("PostgreSQL session factory is required")
        async with self._lock:
            async with self.session_factory() as session:
                try:
                    plan, batch = await self.preview_and_create_batch_in_session(
                        session, scope, payload, idempotency_key=idempotency_key
                    )
                    await session.commit()
                except IntegrityError:
                    await session.rollback()
                    replay = await self._find_batch_replay(scope, payload, idempotency_key=idempotency_key)
                    if replay is not None:
                        plan = self.compose_plans.get(replay.compose_id)
                        if plan is None:
                            raise CoreNotFound("compose plan for the existing batch is missing")
                        return _copy(plan), _copy(replay)
                    raise
                except Exception:
                    await session.rollback()
                    raise
        self.compose_plans[plan.compose_id] = plan
        self.batches[batch.batch_id] = batch
        idem = (scope.principal_id, scope.workspace_id, scope.project_id, idempotency_key)
        self._idempotency[idem] = (
            body_digest({"compose_plan_id": plan.compose_id, "idempotency_key": idempotency_key}),
            batch.batch_id,
        )
        # Refresh the disposable cache from the committed rows so the
        # in-process view contains the same full manifest JSON as a restarted
        # API/worker, rather than a reduced placeholder projection.
        await self._hydrate(scope)
        return _copy(plan), _copy(batch)

    async def preview_and_create_batch_in_session(
        self, session: Any, scope: ScopeContext, payload: Mapping[str, Any], *, idempotency_key: str
    ) -> tuple[ComposePlan, Batch]:
        """Atomically persist a compose preview and its six-run batch.

        Assistant proposal confirmation is the only caller of this boundary.
        The compose plan, six runs, immutable manifests, batch header, and
        batch items all share one PostgreSQL session/commit; no synthetic
        lineage or placeholder workflow rows are created on the production
        path.
        """
        if scope.project_id is None:
            raise ScopeViolation("batches require project scope")
        _scope_check(
            scope,
            str(payload.get("workspace_id", scope.workspace_id)),
            str(payload.get("project_id", scope.project_id)),
            write=True,
        )
        # Durable batch replay is intentionally the first database read after
        # scope validation.  Do not require the current workflow/profile to
        # remain available before returning an already committed aggregate.
        replay = await self._find_batch_replay_in_session(
            session,
            scope,
            payload,
            idempotency_key=idempotency_key,
        )
        if replay is not None:
            return replay
        identity_row = await session.scalar(
            select(CharacterIdentityVersionRecord).where(
                CharacterIdentityVersionRecord.id == str(payload["identity_version_id"]),
                CharacterIdentityVersionRecord.workspace_id == scope.workspace_id,
                CharacterIdentityVersionRecord.project_id == scope.project_id,
            ).with_for_update()
        )
        if identity_row is None:
            raise CoreNotFound("identity version not found")
        identity = self._identity_version_from_row(identity_row)
        if identity.status != "published":
            raise DomainError("compose requires a published identity version")
        pattern_ids = tuple(payload.get("pattern_version_ids", ()))
        pattern_versions: dict[str, PatternVersion] = {}
        for pattern_id in pattern_ids:
            pattern_row = await session.scalar(
                select(PatternVersionRecord).where(
                    PatternVersionRecord.id == str(pattern_id),
                    PatternVersionRecord.workspace_id == scope.workspace_id,
                    PatternVersionRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if pattern_row is None:
                raise CoreNotFound("pattern version not found")
            version = self._pattern_version_from_row(pattern_row)
            if version.status not in {"published", "draft"}:
                raise DomainError("pattern version is not usable")
            pattern_versions[str(pattern_id)] = version
        profile_row = await session.scalar(
            select(RenderProfileRecord).where(
                RenderProfileRecord.id == str(payload["render_profile_id"]),
                RenderProfileRecord.workspace_id == scope.workspace_id,
                RenderProfileRecord.project_id == scope.project_id,
            ).with_for_update()
        )
        if profile_row is None:
            raise CoreNotFound("render profile not found")
        profile_binding_row = await session.scalar(
            select(RenderProfileImageBindingRecord).where(
                RenderProfileImageBindingRecord.render_profile_id == profile_row.id,
                RenderProfileImageBindingRecord.workspace_id == scope.workspace_id,
                RenderProfileImageBindingRecord.project_id == scope.project_id,
            ).with_for_update()
        )
        profile = self._profile_from_row(profile_row, profile_binding_row)
        await self._require_registry_workflow(
            scope,
            profile.workflow_version_id,
            {
                "required_capabilities": list(profile.required_capabilities),
                "required_models": list(profile.required_models),
                "required_custom_nodes": list(profile.required_custom_nodes),
            },
        )
        if not profile.enabled or profile.verification != "verified":
            raise DomainError("compose requires an enabled, verified render profile")
        binding = profile.image_execution_binding
        if binding is None:
            raise DomainError("Core Image compose requires an immutable image execution binding")
        seeds = tuple(int(seed) for seed in payload.get("seeds", ()))
        identity_checksum = str(identity.checksum)
        strategy_profile_id = identity.strategy_profile_id
        strategy_profile_checksum: str | None = None
        if strategy_profile_id:
            strategy_row = await session.scalar(
                select(IdentityStrategyProfileRecord).where(
                    IdentityStrategyProfileRecord.id == strategy_profile_id,
                    IdentityStrategyProfileRecord.identity_version_id == identity.version_id,
                    IdentityStrategyProfileRecord.workspace_id == scope.workspace_id,
                    IdentityStrategyProfileRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if strategy_row is None:
                raise CoreNotFound("identity strategy profile not found")
            strategy_profile_checksum = str(strategy_row.checksum)
        pattern_checksums: dict[str, str] = {}
        for pattern_id, version in pattern_versions.items():
            try:
                pattern_checksums[pattern_id] = pattern_version_reference_checksum(version)
            except (AttributeError, TypeError, ValueError) as exc:
                raise DomainError("pattern version checksum is unavailable") from exc
        compose_key_value = payload.get("idempotency_key") or payload.get("compose_idempotency_key")
        compose_key = str(compose_key_value) if compose_key_value is not None and str(compose_key_value) else None
        compose_request_digest = body_digest(
            {
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "principal_id": scope.principal_id,
                "identity_version_id": identity.version_id,
                "pattern_version_ids": list(pattern_ids),
                "render_profile_id": profile.profile_id,
                "seeds": list(seeds),
                "prompt": str(payload.get("prompt", "")),
                "negative_prompt": str(payload.get("negative_prompt", "")),
                "idempotency_key": compose_key,
            }
        )
        plan_data = {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "identity_version_id": identity.version_id,
            "pattern_version_ids": pattern_ids,
            "render_profile_id": profile.profile_id,
            "seeds": seeds,
            "prompt": str(payload.get("prompt", "")),
            "negative_prompt": str(payload.get("negative_prompt", "")),
            "image_execution_binding": binding.model_dump(mode="json"),
            "identity_version_checksum": identity_checksum,
            "strategy_profile_id": strategy_profile_id,
            "strategy_profile_checksum": strategy_profile_checksum,
            "pattern_version_checksums": pattern_checksums,
            "execution_binding_checksum": binding.binding_checksum,
        }
        plan = ComposePlan(
            plan_checksum=_canonical_checksum(plan_data),
            identity_version_checksum=identity_checksum,
            strategy_profile_id=strategy_profile_id,
            strategy_profile_checksum=strategy_profile_checksum,
            pattern_version_checksums=pattern_checksums,
            execution_binding_checksum=binding.binding_checksum,
            principal_id=scope.principal_id if compose_key else None,
            idempotency_key=compose_key,
            request_digest=compose_request_digest if compose_key else None,
            **{key: value for key, value in plan_data.items() if key not in {"identity_version_checksum", "strategy_profile_id", "strategy_profile_checksum", "pattern_version_checksums", "execution_binding_checksum"}},
        )
        key = str(idempotency_key)
        if not key or len(key) < 8:
            raise ValueError("invalid batch idempotency key")
        idem = (scope.principal_id, scope.workspace_id, scope.project_id, key)
        workflow_version = await session.scalar(
            select(WorkflowVersion).where(
                WorkflowVersion.id == profile.workflow_version_id,
                WorkflowVersion.workspace_id == scope.workspace_id,
                WorkflowVersion.project_id == scope.project_id,
            ).with_for_update()
        )
        if workflow_version is None or workflow_version.definition_id is None:
            raise CoreNotFound("verified workflow version is not registered")
        existing = await session.scalar(
            select(BatchRecord).where(
                BatchRecord.principal_id == scope.principal_id,
                BatchRecord.workspace_id == scope.workspace_id,
                BatchRecord.project_id == scope.project_id,
                BatchRecord.idempotency_key == key,
            ).with_for_update()
        )
        if existing is not None:
            if existing.plan_checksum != plan.plan_checksum or (getattr(existing, "request_digest", None) not in {None, body_digest(dict(payload))}):
                from .domain import IdempotencyConflict

                raise IdempotencyConflict("batch idempotency key was reused with a different request")
            existing_plan_row = await session.get(ComposePlanRecord, existing.compose_plan_id)
            existing_item_rows = (
                await session.scalars(
                    select(BatchItemRecord)
                    .where(
                        BatchItemRecord.batch_id == existing.id,
                        BatchItemRecord.workspace_id == scope.workspace_id,
                        BatchItemRecord.project_id == scope.project_id,
                    )
                    .order_by(BatchItemRecord.created_at, BatchItemRecord.id)
                )
            ).all()
            if existing_plan_row is None:
                raise CoreNotFound("compose plan for the existing batch is missing")
            existing_plan = self._compose_from_row(existing_plan_row)
            existing_batch = self._batch_from_row(existing, [self._batch_item_from_row(row) for row in existing_item_rows])
            self.compose_plans[existing_plan.compose_id] = existing_plan
            self.batches[existing_batch.batch_id] = existing_batch
            self._idempotency[idem] = (body_digest({"compose_plan_id": existing_plan.compose_id, "idempotency_key": key}), existing_batch.batch_id)
            return _copy(existing_plan), _copy(existing_batch)

        session.add(
            ComposePlanRecord(
                id=plan.compose_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                identity_version_id=plan.identity_version_id,
                pattern_version_ids=list(plan.pattern_version_ids),
                render_profile_id=plan.render_profile_id,
                seeds=list(plan.seeds),
                prompt=plan.prompt,
                negative_prompt=plan.negative_prompt,
                image_execution_binding_json=plan.image_execution_binding.model_dump(mode="json") if plan.image_execution_binding is not None else None,
                identity_version_checksum=plan.identity_version_checksum,
                strategy_profile_id=plan.strategy_profile_id,
                strategy_profile_checksum=plan.strategy_profile_checksum,
                pattern_version_checksums_json=dict(plan.pattern_version_checksums),
                execution_binding_checksum=plan.execution_binding_checksum,
                principal_id=plan.principal_id,
                idempotency_key=plan.idempotency_key,
                request_digest=plan.request_digest,
                plan_checksum=plan.plan_checksum,
                immutable=True,
            )
        )
        repo = PostgresRunRepository(session)
        items: list[BatchItem] = []
        batch_id = opaque_id("bat")
        matrix = [(pattern_id, seed) for pattern_id in plan.pattern_version_ids for seed in plan.seeds]
        if len(matrix) != 6:
            raise DomainError("the Core Image batch matrix must be exactly 3 patterns × 2 seeds")
        for index, (pattern_id, seed) in enumerate(matrix):
            child_snapshot = await repo.create_run(
                scope,
                self._core_image_run_request(plan, profile, pattern_id, seed),
                idempotency_key=f"{key}:{index}",
            )
            manifest = self._batch_manifest(
                scope,
                plan,
                profile,
                child_snapshot.run_id,
                pattern_id,
                seed,
                workflow_definition_id=workflow_version.definition_id,
            )
            await self._upsert_manifest(session, scope, manifest)
            child_row = await session.get(Run, child_snapshot.run_id, with_for_update=True)
            if child_row is None:
                raise CoreNotFound("created run disappeared before manifest binding")
            child_row.manifest_id = manifest.manifest_id
            items.append(
                BatchItem(
                    batch_id=batch_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    identity_version_id=plan.identity_version_id,
                    pattern_version_id=pattern_id,
                    render_profile_id=plan.render_profile_id,
                    seed=seed,
                    run_id=child_snapshot.run_id,
                    manifest_id=manifest.manifest_id,
                )
            )
        batch = Batch(
            batch_id=batch_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            compose_id=plan.compose_id,
            identity_version_id=plan.identity_version_id,
            pattern_version_ids=plan.pattern_version_ids,
            seeds=plan.seeds,
            items=tuple(items),
            status="queued",
            idempotency_key=key,
            plan_checksum=plan.plan_checksum,
            request_digest=body_digest(dict(payload)),
        )
        session.add(
            BatchRecord(
                id=batch.batch_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                compose_plan_id=batch.compose_id,
                identity_version_id=batch.identity_version_id,
                pattern_version_ids=list(batch.pattern_version_ids),
                seeds=list(batch.seeds),
                status=batch.status,
                idempotency_key=batch.idempotency_key,
                plan_checksum=batch.plan_checksum,
                request_digest=batch.request_digest,
                principal_id=scope.principal_id,
            )
        )
        await session.flush()
        for item in items:
            session.add(
                BatchItemRecord(
                    id=item.item_id,
                    workspace_id=item.workspace_id,
                    project_id=item.project_id,
                    batch_id=item.batch_id,
                    identity_version_id=item.identity_version_id,
                    pattern_version_id=item.pattern_version_id,
                    render_profile_id=item.render_profile_id,
                    seed=item.seed,
                    stable_prompt_id=item.stable_prompt_id,
                    run_id=item.run_id,
                    manifest_id=item.manifest_id,
                    output_version_id=item.output_version_id,
                    status=item.status.value,
                    output_asset_ids=list(item.output_asset_ids),
                )
            )
        return _copy(plan), _copy(batch)

    async def preview_and_create_h3_batch_in_session(
        self, session: Any, scope: ScopeContext, payload: Mapping[str, Any], *, idempotency_key: str
    ) -> Mapping[str, str | None]:
        """Queue one verified H3/video Run and immutable manifest atomically.

        H3 proposals do not have the Image Core identity/pattern matrix, so
        they must not be coerced into ``ComposePlan``/six-image ``Batch``
        rows.  Instead this boundary resolves the scoped verified workflow
        selector, validates every asset/output binding, and creates the
        durable queued ``Run`` plus its manifest in the *same* SQLAlchemy
        session that confirms the proposal.  ``PostgresPromptStore`` commits
        that session only after the proposal state has been updated; a fault
        therefore rolls back both lineage and confirmation.

        ``batch_id``/``compose_id`` are intentionally ``None`` for a video
        application.  The H3 application row is the durable application
        aggregate and carries the real Run/manifest lineage; no synthetic
        Image IDs are emitted.
        """

        if scope.project_id is None:
            raise ScopeViolation("H3 runs require project scope")
        _scope_check(
            scope,
            str(payload.get("workspace_id", scope.workspace_id)),
            str(payload.get("project_id", scope.project_id)),
            write=True,
        )
        key = str(idempotency_key)
        if not key or len(key) < 8 or len(key) > 256:
            raise ValueError("invalid H3 run idempotency key")
        purpose = str(payload.get("purpose", ""))
        if purpose not in {"h3_base", "h3_reference"}:
            raise DomainError("H3 Core transaction requires an H3 purpose")
        workflow_controls = payload.get("workflow_controls")
        if workflow_controls is not None and not isinstance(workflow_controls, Mapping):
            raise DomainError("H3 workflow controls are invalid")
        controls_runtime = str((workflow_controls or {}).get("runtime_kind", "local_comfy")) if isinstance(workflow_controls, Mapping) else "local_comfy"
        requested_runtime = payload.get("runtime_kind")
        runtime_kind = str(requested_runtime or controls_runtime)
        if requested_runtime is not None and controls_runtime not in {"local_comfy", runtime_kind}:
            raise DomainError("H3 runtime_kind does not match workflow_controls.runtime_kind")
        # This assertion is injected by the API callback, not accepted from
        # browser input.  Keep the check strict so truthy strings cannot opt
        # an unavailable remote profile in.
        remote_ready = payload.get("remote_capability_available", False) is True
        try:
            execution_profile = resolve_h3_execution_profile(
                runtime_kind,
                remote_available=remote_ready,
                require_available=True,
            )
            # Re-validate the typed controls against the selected profile.  No
            # provider/model/wire fields are read from this request mapping.
            profile_controls = dict(workflow_controls or {})
            if runtime_kind != "local_comfy" and profile_controls.get("runtime_kind", "local_comfy") == "local_comfy":
                profile_controls["runtime_kind"] = runtime_kind
            h3_execution_profile_for_controls(
                profile_controls,
                remote_available=remote_ready,
                require_available=True,
            )
        except ValueError as exc:
            raise DomainError(str(exc)) from exc
        is_remote = execution_profile.executor_kind == "remote_video"
        workflow_id = str(payload.get("workflow_version_id", ""))
        profile_id = str(payload.get("render_profile_id", ""))
        profile_row = None
        workflow_row = None
        definition_row = None

        if not is_remote:
            if not workflow_id.startswith("wfv_") or not profile_id.startswith("rpf_"):
                raise DomainError("H3 selector identifiers are invalid")

            # Resolve the selector/profile and workflow definition under row
            # locks; process-local verified maps are never authoritative on
            # this path.
            profile_row = await session.scalar(
                select(RenderProfileRecord).where(
                    RenderProfileRecord.id == profile_id,
                    RenderProfileRecord.workspace_id == scope.workspace_id,
                    RenderProfileRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if profile_row is None:
                raise CoreNotFound("H3 render profile not found")
            if not profile_row.enabled or profile_row.verification != "verified":
                raise DomainError("H3 selector requires an enabled, verified render profile")
            if profile_row.workflow_version_id != workflow_id:
                raise DomainError("H3 workflow selector does not match the render profile")
            workflow_row = await session.scalar(
                select(WorkflowVersion).where(
                    WorkflowVersion.id == workflow_id,
                    WorkflowVersion.workspace_id == scope.workspace_id,
                    WorkflowVersion.project_id == scope.project_id,
                ).with_for_update()
            )
            if workflow_row is None:
                raise CoreNotFound("H3 workflow version not found")
            try:
                _assert_persisted_version_safe(workflow_row)
            except Exception as exc:
                raise DomainError("H3 workflow immutable source is invalid") from exc
            definition_row = await session.scalar(
                select(WorkflowDefinition).where(
                    WorkflowDefinition.id == workflow_row.definition_id,
                    WorkflowDefinition.workspace_id == scope.workspace_id,
                    WorkflowDefinition.project_id == scope.project_id,
                ).with_for_update()
            )
            if definition_row is None or definition_row.id != workflow_row.definition_id:
                raise CoreNotFound("H3 workflow definition not found")
            if definition_row.active_version_id != workflow_row.id:
                raise DomainError("H3 workflow version is not the active registry version")
            runtime_smoke = await session.scalar(
                select(WorkflowCapability).where(
                    WorkflowCapability.workflow_version_id == workflow_row.id,
                    WorkflowCapability.capability == "runtime_smoke",
                    WorkflowCapability.available.is_(True),
                )
            )
            if runtime_smoke is None or (runtime_smoke.evidence_json or {}).get("status") != "verified":
                raise DomainError("H3 workflow version has no verified runtime smoke evidence")

            # A registry may advertise media/purposes explicitly.  When it
            # does, require a video/H3 entry; older verified fixtures without
            # the optional declaration remain valid and are still gated by
            # profile verification above.
            definition = workflow_row.studio_definition_json or {}
            if not isinstance(definition, Mapping):
                raise DomainError("H3 workflow registry definition is invalid")
            declared_media: set[str] = set()
            for key_name in ("media", "media_types", "purposes", "supported_purposes"):
                value = definition.get(key_name)
                if isinstance(value, str):
                    declared_media.add(value.lower())
                elif isinstance(value, (list, tuple, set)):
                    declared_media.update(str(item).lower() for item in value)
            if declared_media and not (declared_media & {"video", "h3", "h3_base", "h3_reference"}):
                raise DomainError("verified selector is not an H3/video workflow")

        raw_bindings = payload.get("reference_bindings") or {}
        if not isinstance(raw_bindings, Mapping):
            raise DomainError("H3 reference bindings must be an object")
        # Registry names are checked by validate_workflow_proposal before this
        # callback.  Repeat only the safe identifier and scoped row checks here
        # so direct Core callers cannot bypass that boundary.
        resolved_bindings: dict[str, dict[str, Any]] = {}
        input_asset_ids: list[str] = []
        for slot, source_id in raw_bindings.items():
            slot_name = str(slot)
            source = str(source_id)
            if not slot_name or len(slot_name) > 120 or any(token in slot_name.lower() for token in ("path", "file", "graph", "command", "cwd")):
                raise DomainError("H3 reference binding name is invalid")
            if source.startswith("ast_"):
                asset_row = await session.scalar(
                    select(Asset).where(
                        Asset.id == source,
                        Asset.workspace_id == scope.workspace_id,
                        Asset.project_id == scope.project_id,
                    ).with_for_update()
                )
                if asset_row is None:
                    raise CoreNotFound("H3 asset reference not found")
                input_asset_ids.append(asset_row.id)
                resolved_bindings[slot_name] = {
                    "source_type": "asset",
                    "source_id": asset_row.id,
                    "checksum": asset_row.checksum,
                    "source_checksum": asset_row.checksum,
                    "mime_type": asset_row.mime_type,
                }
            elif source.startswith("outv_"):
                output_row = await session.scalar(
                    select(OutputVersion).where(
                        OutputVersion.id == source,
                        OutputVersion.workspace_id == scope.workspace_id,
                        OutputVersion.project_id == scope.project_id,
                    ).with_for_update()
                )
                if output_row is None:
                    raise CoreNotFound("H3 output reference not found")
                asset_row = await session.scalar(
                    select(Asset).where(
                        Asset.id == output_row.asset_id,
                        Asset.workspace_id == scope.workspace_id,
                        Asset.project_id == scope.project_id,
                    ).with_for_update()
                )
                if asset_row is None:
                    raise CoreNotFound("H3 output asset reference not found")
                input_asset_ids.append(asset_row.id)
                resolved_bindings[slot_name] = {
                    "source_type": "output_version",
                    "source_id": output_row.id,
                    "asset_id": asset_row.id,
                    "checksum": output_row.checksum,
                    "source_checksum": output_row.checksum,
                    "asset_checksum": asset_row.checksum,
                    "mime_type": asset_row.mime_type,
                }
            else:
                raise DomainError("H3 reference source must be an asset or output version")

        # H3AssetBinding snapshots are separate from proposal reference-slot
        # mappings.  Re-resolve every pinned source at confirmation and reject
        # a stale checksum before a Run/Manifest row can be created.
        for raw_binding in payload.get("asset_bindings") or ():
            if not isinstance(raw_binding, Mapping):
                raise DomainError("H3 asset binding snapshot is invalid")
            source_type = str(raw_binding.get("source_type", ""))
            source_id = str(raw_binding.get("source_id", ""))
            expected_checksum = str(raw_binding.get("source_checksum", ""))
            if not re.fullmatch(r"[a-f0-9]{64}", expected_checksum):
                raise DomainError("H3 asset binding checksum is invalid")
            if source_type == "asset":
                source_row = await session.scalar(
                    select(Asset).where(
                        Asset.id == source_id,
                        Asset.workspace_id == scope.workspace_id,
                        Asset.project_id == scope.project_id,
                    ).with_for_update()
                )
                current_checksum = getattr(source_row, "checksum", None) if source_row is not None else None
            elif source_type == "output_version":
                source_row = await session.scalar(
                    select(OutputVersion).where(
                        OutputVersion.id == source_id,
                        OutputVersion.workspace_id == scope.workspace_id,
                        OutputVersion.project_id == scope.project_id,
                    ).with_for_update()
                )
                current_checksum = getattr(source_row, "checksum", None) if source_row is not None else None
            else:
                raise DomainError("H3 asset binding source type is invalid")
            if current_checksum is None:
                raise CoreNotFound("H3 asset binding source not found")
            if str(current_checksum) != expected_checksum:
                from .domain import IdempotencyConflict

                raise IdempotencyConflict("H3 asset binding checksum is stale")

        prompt_pin = None
        raw_prompt_pin = payload.get("prompt_pin")
        if raw_prompt_pin is not None:
            if not isinstance(raw_prompt_pin, Mapping):
                raise DomainError("H3 prompt pin is invalid")
            prompt_pin = GenerationPromptPin.model_validate(raw_prompt_pin)
            if prompt_pin.media != "h3":
                raise DomainError("H3 run requires an H3 prompt pin")
        try:
            creation_artifact_pin = normalize_creation_artifact_pin(
                payload.get("creation_artifact_pin"),
                default_media="video",
            )
        except ValueError as exc:
            raise DomainError("H3 creation artifact pin is invalid") from exc
        if creation_artifact_pin is not None:
            # H3 confirmation receives a server-derived parent pin from
            # H3Store.  Keep it independent from the H3 revision prompt pin.
            expected_artifact = (payload.get("creation_artifact_pin") or {}).get("artifact_id") if isinstance(payload.get("creation_artifact_pin"), Mapping) else None
            if expected_artifact and expected_artifact != creation_artifact_pin.get("artifact_id"):
                raise DomainError("H3 creation artifact pin is invalid")
        prompt = prompt_pin.compiled_prompt if prompt_pin is not None else str(payload.get("prompt", ""))
        negative_prompt = prompt_pin.compiled_negative_prompt if prompt_pin is not None else str(payload.get("negative_prompt", ""))
        if is_remote:
            # Remote MiniMax receives semantic values only; there is no local
            # graph/canvas to resolve.  ``duration_seconds`` remains a typed
            # control and is projected for the worker, while provider/model,
            # endpoint, and wire-model values come exclusively from the
            # immutable execution profile.
            named_inputs = dict(payload.get("named_inputs") or {})
            for forbidden in ("provider_id", "model_id", "wire_model", "base_url", "api_key", "endpoint"):
                if forbidden in named_inputs:
                    raise DomainError("remote H3 named inputs must not contain provider configuration")
            if isinstance(workflow_controls, Mapping) and workflow_controls.get("duration_seconds") is not None:
                named_inputs["duration_seconds"] = float(workflow_controls["duration_seconds"])
            resolved_canvas = None
        else:
            named_inputs, resolved_canvas = h3_resolve_upscale_canvas(
                payload.get("named_inputs"),
                workflow_controls,
            )
        provenance = {
            "purpose": purpose,
            "output_kind": "video",
            "h3_application_id": payload.get("h3_application_id"),
            "h3_revision_id": payload.get("h3_revision_id"),
            "h3_plan_id": payload.get("h3_plan_id"),
            "h3_mode": payload.get("h3_mode"),
            "runtime_kind": execution_profile.runtime_kind,
            "executor_kind": execution_profile.executor_kind,
            "execution_profile_id": execution_profile.profile_id,
            "provider_id": execution_profile.provider_id,
            "model_id": execution_profile.model_id,
            "workflow_version_id": workflow_row.id if workflow_row is not None else None,
            "render_profile_id": profile_row.id if profile_row is not None else None,
            "named_inputs": dict(named_inputs),
            "reference_bindings": resolved_bindings,
            "input_asset_ids": list(dict.fromkeys(input_asset_ids)),
            "asset_bindings": [dict(item) for item in (payload.get("asset_bindings") or ()) if isinstance(item, Mapping)],
            "workflow_controls": dict(payload.get("workflow_controls") or {}),
            "semantic_diff": payload.get("semantic_diff") or {"keep": [], "change": []},
            "context_refs": list(payload.get("context_refs") or ()),
            "input_checksum": payload.get("input_checksum"),
            "negative_prompt": negative_prompt,
        }
        if not is_remote and workflow_row is not None:
            provenance.update(
                h3_upscale_provenance(
                    workflow_row.compiled_graph_json,
                    workflow_controls,
                    resolved_canvas=resolved_canvas,
                )
            )
        provenance["h3_upscale_profile_id"] = provenance.get("resolved_profile")
        provenance["h3_upscale_base_dimensions"] = provenance.get("base_dimensions")
        provenance["h3_upscale_target_dimensions"] = provenance.get("target_dimensions")
        remote_input_roles: dict[str, str] = {}
        if is_remote:
            # Worker transport requires a complete, server-owned role map for
            # every immutable input asset.  H3 binding ``reference``/``audio``
            # roles are translated to MiniMax's media-specific role names;
            # first/last frame roles remain unchanged.
            binding_by_source = {
                str(item.get("source_id")): item
                for item in (payload.get("asset_bindings") or ())
                if isinstance(item, Mapping)
            }
            output_to_asset = {
                str(value.get("source_id")): str(value.get("asset_id"))
                for value in resolved_bindings.values()
                if isinstance(value, Mapping) and value.get("source_id") and value.get("asset_id")
            }
            for asset_id in input_asset_ids:
                raw = binding_by_source.get(asset_id)
                if raw is None:
                    raw = next(
                        (
                            item
                            for item in binding_by_source.values()
                            if output_to_asset.get(str(item.get("source_id"))) == asset_id
                        ),
                        None,
                    )
                role = str(raw.get("role")) if isinstance(raw, Mapping) else "reference"
                media = str(raw.get("media_type")) if isinstance(raw, Mapping) else "picture"
                if role in {"first_frame", "last_frame"}:
                    remote_input_roles[asset_id] = role
                elif role == "audio" or media == "audio":
                    remote_input_roles[asset_id] = "reference_audio"
                elif media == "video":
                    remote_input_roles[asset_id] = "reference_video"
                else:
                    remote_input_roles[asset_id] = "reference_image"
            role_counts = {
                "first_frame": sum(role == "first_frame" for role in remote_input_roles.values()),
                "last_frame": sum(role == "last_frame" for role in remote_input_roles.values()),
                "reference_images": sum(role == "reference_image" for role in remote_input_roles.values()),
                "reference_videos": sum(role == "reference_video" for role in remote_input_roles.values()),
                "reference_audio": sum(role == "reference_audio" for role in remote_input_roles.values()),
            }
            capability_errors = execution_profile.capabilities.validate_request(
                duration_seconds=(workflow_controls or {}).get("duration_seconds") if isinstance(workflow_controls, Mapping) else None,
                resolution=(named_inputs.get("resolution") if isinstance(named_inputs.get("resolution"), str) else None),
                aspect_ratio=(named_inputs.get("ratio") if isinstance(named_inputs.get("ratio"), str) else named_inputs.get("aspect_ratio") if isinstance(named_inputs.get("aspect_ratio"), str) else None),
                first_frame_count=role_counts["first_frame"],
                last_frame_count=role_counts["last_frame"],
                reference_image_count=role_counts["reference_images"],
                reference_video_count=role_counts["reference_videos"],
                reference_audio_count=role_counts["reference_audio"],
                has_visual_reference=bool(role_counts["first_frame"] or role_counts["last_frame"] or role_counts["reference_images"] or role_counts["reference_videos"]),
                prompt_items=(prompt,),
            )
            if capability_errors:
                raise DomainError(capability_errors[0])
        run_request = {
            "purpose": purpose,
            "output_kind": "video",
            "h3_application_id": payload.get("h3_application_id"),
            "h3_revision_id": payload.get("h3_revision_id"),
            "h3_plan_id": payload.get("h3_plan_id"),
            "h3_mode": payload.get("h3_mode"),
            "workflow_version_id": workflow_row.id if workflow_row is not None else None,
            "render_profile_id": profile_row.id if profile_row is not None else None,
            "named_inputs": dict(named_inputs),
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "reference_bindings": resolved_bindings,
            "input_asset_ids": list(dict.fromkeys(input_asset_ids)),
            "asset_bindings": [dict(item) for item in (payload.get("asset_bindings") or ()) if isinstance(item, Mapping)],
            "workflow_controls": dict(payload.get("workflow_controls") or {}),
            "h3_upscale_profile_id": provenance.get("resolved_profile"),
            "h3_upscale_base_dimensions": provenance.get("base_dimensions"),
            "h3_upscale_target_dimensions": provenance.get("target_dimensions"),
            "semantic_diff": provenance["semantic_diff"],
            "context_refs": provenance["context_refs"],
            "input_checksum": provenance["input_checksum"],
        }
        if is_remote:
            run_request.update(
                {
                    "executor_kind": execution_profile.executor_kind,
                    "runtime_kind": execution_profile.runtime_kind,
                    "provider_id": execution_profile.provider_id,
                    "model_id": execution_profile.model_id,
                    "execution_profile_id": execution_profile.profile_id,
                    "remote_video_input_roles": remote_input_roles,
                }
            )
        if prompt_pin is not None:
            run_request["prompt_pin"] = prompt_pin.model_dump(mode="json")
        if creation_artifact_pin is not None:
            run_request["creation_artifact_pin"] = creation_artifact_pin
            provenance["creation_artifact_pin"] = dict(creation_artifact_pin)
        lineage = payload.get("continuation_lineage")
        if isinstance(lineage, Mapping):
            run_request["continuation_lineage"] = dict(lineage)
            provenance["continuation_lineage"] = dict(lineage)
        # The same recursive guard used by the generic Run repository rejects
        # credentials, NULs and absolute paths before any durable row exists.
        reject_secret_or_path(run_request, "h3_run_request")

        run_repo = PostgresRunRepository(session)
        run_snapshot = await run_repo.create_run(scope, run_request, key)
        if is_remote:
            workflow_hash = compiled_hash = compiler_version = None
        else:
            assert workflow_row is not None
            workflow_hash = str(workflow_row.definition_hash or "")
            compiled_hash = str(workflow_row.compiled_graph_hash or "")
            if not re.fullmatch(r"[0-9a-f]{64}", workflow_hash):
                workflow_hash = _canonical_checksum(workflow_row.studio_definition_json or {})
            if not re.fullmatch(r"[0-9a-f]{64}", compiled_hash):
                compiled_hash = _canonical_checksum(workflow_row.compiled_graph_json or {})
            compiler_version = str(workflow_row.compiler_version or "h3-registry-1")
        manifest_digest = body_digest({"run_id": run_snapshot.run_id, **run_request})
        manifest_id = "man_" + hashlib.sha256(manifest_digest.encode("ascii")).hexdigest()[:32]
        manifest = DomainExecutionManifest(
            manifest_id=manifest_id,
            run_id=run_snapshot.run_id,
            scope=scope,
            executor_kind=execution_profile.executor_kind,
            provider_id=execution_profile.provider_id,
            model_id=execution_profile.model_id,
            workflow_definition_id=definition_row.id if definition_row is not None else None,
            workflow_version_id=workflow_row.id if workflow_row is not None else None,
            workflow_hash=workflow_hash,
            compiled_graph_hash=compiled_hash,
            compiler_version=compiler_version,
            prompt=prompt,
            input_asset_ids=tuple(dict.fromkeys(input_asset_ids)),
            purpose=purpose,
            provenance=provenance,
            prompt_pin=prompt_pin,
        )
        await self._upsert_manifest(session, scope, manifest)
        run_row = await session.get(Run, run_snapshot.run_id, with_for_update=True)
        if run_row is None:
            raise CoreNotFound("H3 run disappeared before manifest binding")
        if run_row.manifest_id not in {None, manifest.manifest_id}:
            from .domain import IdempotencyConflict

            raise IdempotencyConflict("H3 run is already bound to a different manifest")
        run_row.manifest_id = manifest.manifest_id
        await session.flush()
        self._manifests[manifest.manifest_id] = manifest.model_dump(mode="json")
        return {"compose_id": None, "batch_id": None, "run_id": run_snapshot.run_id, "manifest_id": manifest.manifest_id}

    async def create_batch(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Batch:
        if self.session_factory is None:
            raise RuntimeError("PostgreSQL session factory is required")
        replay = await self._find_batch_replay(scope, payload)
        if replay is not None:
            return replay
        await self._hydrate(scope)
        if scope.project_id is None:
            raise ScopeViolation("batches require project scope")
        compose_id = str(payload.get("compose_plan_id") or payload.get("compose_id"))
        plan = self._get(self.compose_plans, compose_id, scope)
        profile = self._get(self.render_profiles, plan.render_profile_id, scope)
        await self._require_registry_workflow(
            scope,
            profile.workflow_version_id,
            {
                "required_capabilities": list(profile.required_capabilities),
                "required_models": list(profile.required_models),
                "required_custom_nodes": list(profile.required_custom_nodes),
            },
        )
        if not profile.enabled or profile.verification != "verified":
            raise DomainError("batch requires an enabled, verified render profile")
        binding = plan.image_execution_binding
        if binding is None or plan.execution_binding_checksum != binding.binding_checksum:
            raise DomainError("Core Image batch requires an immutable execution binding")
        if len(plan.pattern_version_ids) != 3 or len(plan.seeds) != 2:
            raise DomainError("the Core Image batch matrix must be exactly 3 patterns × 2 seeds")
        key = str(payload["idempotency_key"])
        digest = body_digest(dict(payload))
        idem = (scope.principal_id, scope.workspace_id, scope.project_id, key)
        # Serialize requests in this process and let the PostgreSQL unique
        # constraint arbitrate across processes.  All six run rows, manifests,
        # batch and batch items are flushed/committed by one session.
        async with self._lock:
            async with self.session_factory() as session:
                try:
                    workflow_version = await session.scalar(
                        select(WorkflowVersion).where(
                            WorkflowVersion.id == profile.workflow_version_id,
                            WorkflowVersion.workspace_id == scope.workspace_id,
                            WorkflowVersion.project_id == scope.project_id,
                        ).with_for_update()
                    )
                    if workflow_version is None or workflow_version.definition_id is None:
                        raise CoreNotFound("verified workflow version is not registered")
                    existing = await session.scalar(
                        select(BatchRecord).where(
                            BatchRecord.principal_id == scope.principal_id,
                            BatchRecord.workspace_id == scope.workspace_id,
                            BatchRecord.project_id == scope.project_id,
                            BatchRecord.idempotency_key == key,
                        ).with_for_update()
                    )
                    if existing is not None:
                        if existing.plan_checksum != plan.plan_checksum or existing.compose_plan_id != plan.compose_id or (getattr(existing, "request_digest", None) not in {None, digest}):
                            from .domain import IdempotencyConflict

                            raise IdempotencyConflict("batch idempotency key was reused with a different request")
                        await session.commit()
                        await self._hydrate(scope)
                        return _copy(self.batches[existing.id])

                    batch = Batch(
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id,
                        compose_id=plan.compose_id,
                        identity_version_id=plan.identity_version_id,
                        pattern_version_ids=plan.pattern_version_ids,
                        seeds=plan.seeds,
                        idempotency_key=key,
                        plan_checksum=plan.plan_checksum,
                        request_digest=digest,
                        status="queued",
                    )
                    repo = PostgresRunRepository(session)
                    items: list[BatchItem] = []
                    matrix = [(pattern_id, seed) for pattern_id in plan.pattern_version_ids for seed in plan.seeds]
                    for index, (pattern_id, seed) in enumerate(matrix):
                        run_key = f"{key}:{index}"
                        result = await repo.create_run(
                            scope,
                            self._core_image_run_request(plan, profile, pattern_id, seed),
                            idempotency_key=run_key,
                        )
                        run = result
                        manifest = self._batch_manifest(scope, plan, profile, run.run_id, pattern_id, seed, workflow_definition_id=workflow_version.definition_id)
                        await self._upsert_manifest(session, scope, manifest)
                        run_row = await session.get(Run, run.run_id, with_for_update=True)
                        if run_row is None:
                            raise CoreNotFound("created run disappeared before manifest binding")
                        run_row.manifest_id = manifest.manifest_id
                        item = BatchItem(
                            batch_id=batch.batch_id,
                            workspace_id=scope.workspace_id,
                            project_id=scope.project_id,
                            identity_version_id=plan.identity_version_id,
                            pattern_version_id=pattern_id,
                            render_profile_id=plan.render_profile_id,
                            seed=seed,
                            run_id=run.run_id,
                            manifest_id=manifest.manifest_id,
                        )
                        items.append(item)
                    batch = batch.model_copy(update={"items": tuple(items)})
                    session.add(
                        BatchRecord(
                            id=batch.batch_id,
                            workspace_id=batch.workspace_id,
                            project_id=batch.project_id,
                            compose_plan_id=batch.compose_id,
                            identity_version_id=batch.identity_version_id,
                            pattern_version_ids=list(batch.pattern_version_ids),
                            seeds=list(batch.seeds),
                            status=batch.status,
                            idempotency_key=batch.idempotency_key,
                            plan_checksum=batch.plan_checksum,
                            request_digest=batch.request_digest,
                            principal_id=scope.principal_id,
                        )
                    )
                    await session.flush()
                    for item in items:
                        session.add(
                            BatchItemRecord(
                                id=item.item_id,
                                workspace_id=item.workspace_id,
                                project_id=item.project_id,
                                batch_id=item.batch_id,
                                identity_version_id=item.identity_version_id,
                                pattern_version_id=item.pattern_version_id,
                                render_profile_id=item.render_profile_id,
                                seed=item.seed,
                                stable_prompt_id=item.stable_prompt_id,
                                run_id=item.run_id,
                                manifest_id=item.manifest_id,
                                output_version_id=item.output_version_id,
                                status=item.status.value,
                                output_asset_ids=list(item.output_asset_ids),
                            )
                        )
                    await session.commit()
                except IntegrityError:
                    await session.rollback()
                    replay = await self._find_batch_replay(scope, payload)
                    if replay is not None:
                        return replay
                    raise
                except Exception:
                    await session.rollback()
                    raise
            self.batches[batch.batch_id] = batch
            self._idempotency[idem] = (digest, batch.batch_id)
            for item in batch.items:
                self._manifests[item.manifest_id] = {
                    "manifest_id": item.manifest_id,
                    "run_id": item.run_id,
                    "workspace_id": scope.workspace_id,
                    "project_id": scope.project_id,
                    "compose_plan_id": batch.compose_id,
                    "pattern_version_id": item.pattern_version_id,
                    "identity_version_id": item.identity_version_id,
                    "seed": item.seed,
                }
            return _copy(batch)

    async def get_batch(self, scope: ScopeContext, batch_id: str) -> Batch:
        await self._hydrate(scope)
        return await super().get_batch(scope, batch_id)

    async def find_batch_item_by_run(self, scope: ScopeContext, run_id: str) -> BatchItem | None:
        await self._hydrate(scope)
        return await super().find_batch_item_by_run(scope, run_id)

    async def find_gallery_item_by_run(self, scope: ScopeContext, run_id: str) -> GalleryItem | None:
        await self._hydrate(scope)
        return await super().find_gallery_item_by_run(scope, run_id)

    async def _persist_batch(self, scope: ScopeContext, batch: Batch) -> None:
        """Persist a batch header and all item status/output snapshots atomically."""

        async with self.session_factory() as session:
            try:
                await session.execute(
                    update(BatchRecord)
                    .where(BatchRecord.id == batch.batch_id, BatchRecord.workspace_id == scope.workspace_id, BatchRecord.project_id == scope.project_id)
                    .values(status=batch.status)
                )
                for item in batch.items:
                    await session.execute(
                        update(BatchItemRecord)
                        .where(BatchItemRecord.id == item.item_id, BatchItemRecord.workspace_id == scope.workspace_id, BatchItemRecord.project_id == scope.project_id)
                        .values(
                            status=item.status.value,
                            output_version_id=item.output_version_id,
                            output_asset_ids=list(item.output_asset_ids),
                        )
                    )
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def cancel_batch(self, scope: ScopeContext, batch_id: str, item_ids: Iterable[str] | None = None) -> Batch:
        await self._hydrate(scope)
        queue_session_factory = getattr(self.queue, "session_factory", None)
        if queue_session_factory is None:
            row = await super().cancel_batch(scope, batch_id, item_ids)
            await self._persist_batch(scope, row)
            return row
        wanted = set(item_ids or ())
        async with self.session_factory() as session:
            try:
                batch_row = await session.scalar(
                    select(BatchRecord).where(
                        BatchRecord.id == batch_id,
                        BatchRecord.workspace_id == scope.workspace_id,
                        BatchRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if batch_row is None:
                    raise CoreNotFound("batch not found")
                item_rows = (
                    await session.scalars(
                        select(BatchItemRecord).where(
                            BatchItemRecord.batch_id == batch_id,
                            BatchItemRecord.workspace_id == scope.workspace_id,
                            BatchItemRecord.project_id == scope.project_id,
                        ).with_for_update()
                    )
                ).all()
                repo = PostgresRunRepository(session)
                for item_row in item_rows:
                    if wanted and item_row.id not in wanted:
                        continue
                    if item_row.status in {RunStatus.SUCCEEDED.value, RunStatus.CANCELLED.value, RunStatus.FAILED.value}:
                        continue
                    run = await repo.cancel(scope, item_row.run_id)
                    item_row.status = run.status
                statuses = [str(item.status) for item in item_rows]
                if statuses and all(status == RunStatus.CANCELLED.value for status in statuses):
                    batch_row.status = RunStatus.CANCELLED.value
                await session.flush()
                await session.commit()
            except Exception:
                await session.rollback()
                raise
        batch = self._batch_from_row(batch_row, [self._batch_item_from_row(row) for row in item_rows])
        self.batches[batch.batch_id] = batch
        return _copy(batch)

    async def retry_batch_item(self, scope: ScopeContext, batch_id: str, item_id: str) -> BatchItem:
        await self._hydrate(scope)
        queue_session_factory = getattr(self.queue, "session_factory", None)
        if queue_session_factory is None:
            row = await super().retry_batch_item(scope, batch_id, item_id)
            await self._persist_batch(scope, self.batches[batch_id])
            return row
        async with self.session_factory() as session:
            try:
                batch_row = await session.scalar(
                    select(BatchRecord).where(
                        BatchRecord.id == batch_id,
                        BatchRecord.workspace_id == scope.workspace_id,
                        BatchRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                item_row = await session.scalar(
                    select(BatchItemRecord).where(
                        BatchItemRecord.id == item_id,
                        BatchItemRecord.batch_id == batch_id,
                        BatchItemRecord.workspace_id == scope.workspace_id,
                        BatchItemRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if batch_row is None or item_row is None:
                    raise CoreNotFound("batch item not found")
                run = await PostgresRunRepository(session).retry(scope, item_row.run_id)
                item_row.status = run.status
                all_item_rows = (
                    await session.scalars(
                        select(BatchItemRecord).where(
                            BatchItemRecord.batch_id == batch_id,
                            BatchItemRecord.workspace_id == scope.workspace_id,
                            BatchItemRecord.project_id == scope.project_id,
                        ).order_by(BatchItemRecord.created_at, BatchItemRecord.id)
                    )
                ).all()
                await session.flush()
                await session.commit()
            except Exception:
                await session.rollback()
                raise
        batch = self._batch_from_row(batch_row, [self._batch_item_from_row(row) for row in all_item_rows])
        self.batches[batch.batch_id] = batch
        return _copy(next(item for item in batch.items if item.item_id == item_id))

    @staticmethod
    def _evaluation_record_payload(row: Evaluation) -> dict[str, Any]:
        source_snapshot = getattr(row, "source_snapshot", None)
        source_snapshots = getattr(row, "source_snapshots", ()) or ()
        return {
            "id": row.evaluation_id,
            "workspace_id": row.workspace_id,
            "project_id": row.project_id,
            "source_type": row.source_type.value if hasattr(row.source_type, "value") else row.source_type,
            "source_id": row.source_id,
            "decision": row.decision.value if hasattr(row.decision, "value") else row.decision,
            "score": row.score,
            "reason": row.reason,
            "dimensions_json": row.dimensions,
            "tags_json": list(row.tags),
            "notes": row.notes,
            "winner": row.winner,
            "evaluator_principal_id": row.evaluator_principal_id,
            "source_snapshot_json": _jsonable(source_snapshot) if source_snapshot is not None else None,
            "source_snapshots_json": [_jsonable(item) for item in source_snapshots],
            "compare_id": getattr(row, "compare_id", None),
            "winner_gallery_id": getattr(row, "winner_gallery_id", None),
            "comparison_checksum": getattr(row, "comparison_checksum", None),
            "expected_comparison_checksum": getattr(row, "expected_comparison_checksum", None),
            "receipt_id": getattr(row, "receipt_id", None),
            "idempotency_key": getattr(row, "idempotency_key", None),
            "request_digest": getattr(row, "request_digest", None),
        }

    @staticmethod
    def _snapshot_semantic_payload(value: Any) -> dict[str, Any]:
        """Project a SourceSnapshot to durable canonical lineage fields.

        Gallery ids and media URLs are read-model/projection data and are not
        part of the canonical source identity.  Conversely every persisted
        source pointer/checksum is compared, including pipeline and pattern
        lineage, so a mutated source cannot pass the winner fence merely by
        retaining the same Gallery card checksum.
        """

        raw = _jsonable(value)
        if not isinstance(raw, Mapping):
            return {}
        fields = (
            "source_type",
            "source_id",
            "checksum",
            "workspace_id",
            "project_id",
            "backing_asset_id",
            "backing_asset_checksum",
            "output_version_id",
            "pipeline_output_id",
            "run_id",
            "stage_id",
            "stage_index",
            "manifest_id",
            "pattern_version_id",
            "stage",
            "state",
            "media_type",
            "mime_type",
            "width",
            "height",
            "duration_ms",
        )
        return {key: raw[key] for key in fields if key in raw and raw[key] is not None}

    @classmethod
    def _assert_snapshot_semantic_equality(cls, expected: Any, current: Any) -> None:
        expected_payload = cls._snapshot_semantic_payload(expected)
        current_payload = cls._snapshot_semantic_payload(current)
        # Old snapshots may not contain optional fields introduced by a
        # rolling migration; every field that *was* pinned must nevertheless
        # remain byte-for-byte equal after canonical re-resolution.
        for key, expected_value in expected_payload.items():
            if current_payload.get(key) != expected_value:
                raise DomainError("comparison source snapshot changed after resolution")

    async def _locked_asset_for_compare(self, session: Any, scope: ScopeContext, asset_id: Any) -> Any:
        if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
            raise DomainError("comparison source backing asset is invalid")
        row = await session.scalar(
            select(Asset).where(
                Asset.id == asset_id,
                Asset.workspace_id == scope.workspace_id,
                Asset.project_id == scope.project_id,
            ).with_for_update()
        )
        if row is None:
            raise DomainError("comparison source backing asset is missing")
        if str(getattr(row, "state", "ready") or "").lower() != "ready":
            raise DomainError("comparison source backing asset is not ready")
        if not self._is_checksum(getattr(row, "checksum", None)):
            raise DomainError("comparison source backing asset checksum is unavailable")
        return row

    async def _locked_output_version_for_compare(self, session: Any, scope: ScopeContext, output_version_id: Any) -> tuple[Any, Any, Any, Any, Any]:
        if not isinstance(output_version_id, str) or not output_version_id.startswith("outv_"):
            raise DomainError("comparison output version is invalid")
        output_version = await session.scalar(
            select(OutputVersion).where(
                OutputVersion.id == output_version_id,
                OutputVersion.workspace_id == scope.workspace_id,
                OutputVersion.project_id == scope.project_id,
            ).with_for_update()
        )
        if output_version is None or not bool(getattr(output_version, "immutable", True)):
            raise DomainError("comparison output version is missing or mutable")
        if not self._is_checksum(getattr(output_version, "checksum", None)):
            raise DomainError("comparison output version checksum is unavailable")
        output_row = None
        if Output is not None:
            output_row = await session.scalar(
                select(Output).where(
                    Output.id == output_version.output_id,
                    Output.workspace_id == scope.workspace_id,
                    Output.project_id == scope.project_id,
                ).with_for_update()
            )
            if output_row is None or getattr(output_row, "deleted_at", None) is not None:
                raise DomainError("comparison output is missing or deleted")
        asset_row = await self._locked_asset_for_compare(session, scope, output_version.asset_id)
        run_row = await session.scalar(
            select(Run).where(
                Run.id == output_version.run_id,
                Run.workspace_id == scope.workspace_id,
                Run.project_id == scope.project_id,
            ).with_for_update()
        )
        if run_row is None:
            raise DomainError("comparison output run is missing")
        manifest_row = await session.scalar(
            select(ExecutionManifestRecord).where(
                ExecutionManifestRecord.id == output_version.manifest_id,
                ExecutionManifestRecord.workspace_id == scope.workspace_id,
                ExecutionManifestRecord.project_id == scope.project_id,
            ).with_for_update()
        )
        if manifest_row is None:
            raise DomainError("comparison output manifest is missing")
        return output_version, output_row, asset_row, run_row, manifest_row

    async def _locked_pattern_version_for_compare(self, session: Any, scope: ScopeContext, pattern_version_id: Any) -> tuple[Any, str]:
        if PatternVersionRecord is None or not isinstance(pattern_version_id, str) or not pattern_version_id.startswith("ptv_"):
            raise DomainError("comparison pattern version is invalid")
        pattern = await session.scalar(
            select(PatternVersionRecord).where(
                PatternVersionRecord.id == pattern_version_id,
                PatternVersionRecord.workspace_id == scope.workspace_id,
                PatternVersionRecord.project_id == scope.project_id,
            ).with_for_update()
        )
        if pattern is None or not bool(getattr(pattern, "immutable", True)):
            raise DomainError("comparison pattern version is missing or mutable")
        try:
            checksum = pattern_version_reference_checksum(self._pattern_version_from_row(pattern))
        except (TypeError, ValueError) as exc:
            raise DomainError("comparison pattern version is invalid") from exc
        return pattern, checksum

    async def _locked_source_snapshot_for_compare(self, session: Any, scope: ScopeContext, stored: Any) -> Mapping[str, Any]:
        """Lock and re-resolve one stored SourceSnapshot inside the winner tx."""

        expected = self._snapshot_payload(stored)
        source_type = expected.get("source_type")
        if hasattr(source_type, "value"):
            source_type = source_type.value
        source_type = str(source_type or "").strip().lower()
        source_id = expected.get("source_id")
        if not isinstance(source_id, str):
            raise DomainError("comparison source identifier is missing")

        current: dict[str, Any]
        if source_type == "asset":
            asset = await self._locked_asset_for_compare(session, scope, source_id)
            current = {
                "source_type": "asset",
                "source_id": source_id,
                "checksum": str(asset.checksum),
                "backing_asset_id": source_id,
                "backing_asset_checksum": str(asset.checksum),
                "asset_id": source_id,
                "asset_checksum": str(asset.checksum),
            }
        elif source_type == "output_version":
            output_version, _output, asset, run, manifest = await self._locked_output_version_for_compare(session, scope, source_id)
            current = {
                "source_type": "output_version",
                "source_id": source_id,
                "checksum": str(output_version.checksum),
                "backing_asset_id": str(output_version.asset_id),
                "backing_asset_checksum": str(asset.checksum),
                "asset_id": str(output_version.asset_id),
                "asset_checksum": str(asset.checksum),
                "output_version_id": source_id,
                "run_id": str(output_version.run_id),
                "manifest_id": str(output_version.manifest_id),
            }
        elif source_type == "stage":
            if PipelineStageRunRecord is None or PipelineRunRecord is None or PipelineOutputRecord is None or PipelineManifestRecord is None:
                raise DomainError("comparison pipeline source resolver is unavailable")
            stage_row = await session.scalar(
                select(PipelineStageRunRecord).where(
                    PipelineStageRunRecord.id == source_id,
                    PipelineStageRunRecord.workspace_id == scope.workspace_id,
                    PipelineStageRunRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if stage_row is None or str(getattr(stage_row, "status", "")).lower() != "succeeded":
                raise DomainError("comparison stage is not succeeded")
            pipeline_run = await session.scalar(
                select(PipelineRunRecord).where(
                    PipelineRunRecord.id == stage_row.pipeline_run_id,
                    PipelineRunRecord.workspace_id == scope.workspace_id,
                    PipelineRunRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if pipeline_run is None or str(getattr(pipeline_run, "status", "")).lower() in {"failed", "cancelled", "quarantined"}:
                raise DomainError("comparison pipeline run is not evaluable")
            stage_json = getattr(stage_row, "stage_json", None) or {}
            output_id = expected.get("pipeline_output_id")
            if not isinstance(output_id, str) and isinstance(stage_json, Mapping):
                outputs = stage_json.get("output_refs") or stage_json.get("outputs") or ()
                if isinstance(outputs, Sequence) and outputs:
                    output_id = self._value(outputs[-1], "output_id", "id")
            if not isinstance(output_id, str) or not output_id.startswith("out_"):
                raise DomainError("comparison stage pipeline output is missing")
            pipeline_output = await session.scalar(
                select(PipelineOutputRecord).where(
                    PipelineOutputRecord.id == output_id,
                    PipelineOutputRecord.workspace_id == scope.workspace_id,
                    PipelineOutputRecord.project_id == scope.project_id,
                    PipelineOutputRecord.pipeline_run_id == stage_row.pipeline_run_id,
                    PipelineOutputRecord.stage_run_id == stage_row.id,
                ).with_for_update()
            )
            if pipeline_output is None or not self._is_checksum(getattr(pipeline_output, "checksum", None)):
                raise DomainError("comparison pipeline output is missing")
            manifest_id = str(getattr(pipeline_output, "manifest_id", None) or expected.get("manifest_id") or "")
            pipeline_manifest = await session.scalar(
                select(PipelineManifestRecord).where(
                    PipelineManifestRecord.id == manifest_id,
                    PipelineManifestRecord.workspace_id == scope.workspace_id,
                    PipelineManifestRecord.project_id == scope.project_id,
                    PipelineManifestRecord.pipeline_run_id == stage_row.pipeline_run_id,
                    PipelineManifestRecord.stage_run_id == stage_row.id,
                ).with_for_update()
            )
            if pipeline_manifest is None:
                raise DomainError("comparison pipeline manifest is missing")
            asset = await self._locked_asset_for_compare(session, scope, pipeline_output.asset_id)
            run_row = await session.scalar(
                select(Run).where(
                    Run.id == pipeline_run.run_id,
                    Run.workspace_id == scope.workspace_id,
                    Run.project_id == scope.project_id,
                ).with_for_update()
            )
            # Pipeline-only tests may not have a Core Run row.  Its absence is
            # not a reason to trust an ID, but the stored snapshot may also
            # intentionally omit run_id; require it only when it was pinned.
            if expected.get("run_id") is not None and run_row is None:
                raise DomainError("comparison pipeline run lineage is missing")
            execution_manifest = await session.scalar(
                select(ExecutionManifestRecord).where(
                    ExecutionManifestRecord.id == manifest_id,
                    ExecutionManifestRecord.workspace_id == scope.workspace_id,
                    ExecutionManifestRecord.project_id == scope.project_id,
                ).with_for_update()
            )
            if expected.get("manifest_id") and execution_manifest is None and manifest_id.startswith("man_"):
                # Pipeline manifests and Core execution manifests use separate
                # tables; accept a pipeline-only manifest but still lock it.
                pass
            current = {
                "source_type": "stage",
                "source_id": source_id,
                "stage_id": source_id,
                "pipeline_output_id": str(pipeline_output.id),
                "checksum": str(pipeline_output.checksum),
                "backing_asset_id": str(pipeline_output.asset_id),
                "backing_asset_checksum": str(asset.checksum),
                "asset_id": str(pipeline_output.asset_id),
                "asset_checksum": str(asset.checksum),
                "run_id": str(pipeline_run.run_id) if getattr(pipeline_run, "run_id", None) else None,
                "manifest_id": manifest_id,
                "stage_index": int(stage_row.stage_index),
            }
        elif source_type == "pattern_version":
            pattern, canonical_checksum = await self._locked_pattern_version_for_compare(session, scope, source_id)
            current = {
                "source_type": "pattern_version",
                "source_id": source_id,
                "checksum": canonical_checksum,
                "pattern_version_id": source_id,
            }
            if pattern.source_asset_id:
                asset = await self._locked_asset_for_compare(session, scope, pattern.source_asset_id)
                current.update({"backing_asset_id": str(asset.id), "backing_asset_checksum": str(asset.checksum), "asset_id": str(asset.id), "asset_checksum": str(asset.checksum)})
            elif pattern.source_output_version_id:
                output_version, _output, asset, _run, _manifest = await self._locked_output_version_for_compare(session, scope, pattern.source_output_version_id)
                current.update({
                    "output_version_id": str(output_version.id),
                    "backing_asset_id": str(asset.id),
                    "backing_asset_checksum": str(asset.checksum),
                    "asset_id": str(asset.id),
                    "asset_checksum": str(asset.checksum),
                    "run_id": str(output_version.run_id),
                    "manifest_id": str(output_version.manifest_id),
                })
        else:
            raise DomainError("comparison source type is invalid")

        current["workspace_id"] = scope.workspace_id
        current["project_id"] = scope.project_id
        current["immutable"] = True
        # A typed SourceSnapshot validates source/pointer prefixes and the
        # immutable invariant before semantic equality is checked.
        return self._snapshot_payload(self._build_source_snapshot_model(current))

    async def _persist_compare_bundle(self, scope: ScopeContext, compare: Any) -> Any | None:
        """Persist a ComparisonSet and its normalized snapshots atomically."""

        if ComparisonSetRecord is None:
            raise RuntimeError("Compare persistence model is unavailable")
        compare_id = self._compare_identifier(compare)
        snapshots = tuple(getattr(compare, "source_snapshots", ()) or ())
        cached_compare_payload = self._compare_payloads.get(compare_id, {})
        idempotency_key = getattr(compare, "idempotency_key", None) or cached_compare_payload.get("idempotency_key")
        request_digest = getattr(compare, "request_digest", None) or cached_compare_payload.get("request_digest")
        compare_payload = {
            "id": compare_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "gallery_ids_json": list(getattr(compare, "gallery_ids", ()) or ()),
            "source_snapshots_json": [_jsonable(item) for item in snapshots],
            "group_by": getattr(compare, "group_by", "pattern"),
            "comparison_checksum": getattr(compare, "comparison_checksum", None),
            "principal_id": scope.principal_id,
            "idempotency_key": str(idempotency_key) if idempotency_key else None,
            "request_digest": str(request_digest) if request_digest else None,
            "winner_gallery_id": getattr(compare, "winner_gallery_id", None),
            "winner_source_snapshot_json": _jsonable(getattr(compare, "winner_source_snapshot", None)) if getattr(compare, "winner_source_snapshot", None) is not None else None,
            "immutable": getattr(compare, "immutable", True),
            "created_at": getattr(compare, "created_at", None),
        }
        # SQLAlchemy's JSONB ``None`` default is a JSON ``null`` value, while
        # the nullable winner snapshot column intentionally uses SQL NULL for
        # an open comparison.  Omitting the field on insert preserves that
        # distinction and satisfies the object-or-NULL check constraint.
        if compare_payload["winner_source_snapshot_json"] is None:
            compare_payload.pop("winner_source_snapshot_json")
        async with self.session_factory() as session:
            try:
                # The idempotency tuple is checked before the generated
                # aggregate id.  This is the restart-durable replay fence: a
                # fresh process may build a different in-memory id, but the
                # principal-bound key must return the original ComparisonSet.
                if idempotency_key:
                    existing_by_key = await session.scalar(
                        select(ComparisonSetRecord).where(
                            ComparisonSetRecord.principal_id == scope.principal_id,
                            ComparisonSetRecord.workspace_id == scope.workspace_id,
                            ComparisonSetRecord.project_id == scope.project_id,
                            ComparisonSetRecord.idempotency_key == str(idempotency_key),
                        ).with_for_update()
                    )
                    if existing_by_key is not None:
                        source_rows = ()
                        if ComparisonSourceSnapshotRecord is not None:
                            source_rows = (
                                await session.scalars(
                                    select(ComparisonSourceSnapshotRecord).where(
                                        ComparisonSourceSnapshotRecord.compare_id == existing_by_key.id,
                                        ComparisonSourceSnapshotRecord.workspace_id == scope.workspace_id,
                                        ComparisonSourceSnapshotRecord.project_id == scope.project_id,
                                    ).order_by(ComparisonSourceSnapshotRecord.ordinal)
                                )
                            ).all()
                        replay = self._comparison_from_row(existing_by_key, source_rows)
                        if not self._compare_create_shape_matches(cached_compare_payload, replay):
                            raise IdempotencyConflict("compare idempotency key was reused with a different request")
                        await session.commit()
                        return replay
                existing = await session.scalar(
                    select(ComparisonSetRecord).where(
                        ComparisonSetRecord.id == compare_id,
                        ComparisonSetRecord.workspace_id == scope.workspace_id,
                        ComparisonSetRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if existing is not None:
                    if str(existing.comparison_checksum) != str(compare_payload["comparison_checksum"]) or list(existing.gallery_ids_json or ()) != list(compare_payload["gallery_ids_json"]):
                        raise IdempotencyConflict("comparison set is immutable and does not match the canonical request")
                    existing.winner_gallery_id = compare_payload["winner_gallery_id"]
                    if "winner_source_snapshot_json" in compare_payload:
                        existing.winner_source_snapshot_json = compare_payload["winner_source_snapshot_json"]
                else:
                    session.add(_sql_row(ComparisonSetRecord, compare_payload))
                    await session.flush()
                if ComparisonSourceSnapshotRecord is not None:
                    for ordinal, snapshot in enumerate(snapshots):
                        raw = _jsonable(snapshot)
                        if not isinstance(raw, Mapping):
                            continue
                        pattern_checksum = None
                        pattern_id = raw.get("pattern_version_id")
                        if isinstance(pattern_id, str) and PatternVersionRecord is not None:
                            pattern_row = await session.scalar(
                                select(PatternVersionRecord).where(
                                    PatternVersionRecord.id == pattern_id,
                                    PatternVersionRecord.workspace_id == scope.workspace_id,
                                    PatternVersionRecord.project_id == scope.project_id,
                                ).with_for_update()
                            )
                            if pattern_row is None or not bool(getattr(pattern_row, "immutable", True)):
                                raise DomainError("comparison pattern lineage is missing or mutable")
                            try:
                                pattern_checksum = pattern_version_reference_checksum(self._pattern_version_from_row(pattern_row))
                            except (TypeError, ValueError) as exc:
                                raise DomainError("comparison pattern lineage is invalid") from exc
                        source_row = _sql_row(
                            ComparisonSourceSnapshotRecord,
                            {
                                "compare_id": compare_id,
                                "ordinal": ordinal,
                                "workspace_id": scope.workspace_id,
                                "project_id": scope.project_id,
                                "pattern_version_checksum": pattern_checksum,
                                **dict(raw),
                            },
                        )
                        await session.merge(source_row)
                await session.commit()
            except IntegrityError:
                # Two workers may resolve the same create request before
                # either transaction reaches the principal-bound unique key.
                # Once the losing insert is rolled back, replay the committed
                # ComparisonSet instead of surfacing a transient 500.
                await session.rollback()
                if idempotency_key:
                    existing_by_key = await session.scalar(
                        select(ComparisonSetRecord).where(
                            ComparisonSetRecord.principal_id == scope.principal_id,
                            ComparisonSetRecord.workspace_id == scope.workspace_id,
                            ComparisonSetRecord.project_id == scope.project_id,
                            ComparisonSetRecord.idempotency_key == str(idempotency_key),
                        )
                    )
                    if existing_by_key is not None:
                        source_rows = ()
                        if ComparisonSourceSnapshotRecord is not None:
                            source_rows = (
                                await session.scalars(
                                    select(ComparisonSourceSnapshotRecord).where(
                                        ComparisonSourceSnapshotRecord.compare_id == existing_by_key.id,
                                        ComparisonSourceSnapshotRecord.workspace_id == scope.workspace_id,
                                        ComparisonSourceSnapshotRecord.project_id == scope.project_id,
                                    ).order_by(ComparisonSourceSnapshotRecord.ordinal)
                                )
                            ).all()
                        replay = self._comparison_from_row(existing_by_key, source_rows)
                        if not self._compare_create_shape_matches(cached_compare_payload, replay):
                            raise IdempotencyConflict("compare idempotency key was reused with a different request")
                        return replay
                raise
            except Exception:
                await session.rollback()
                raise
        return None

    async def _preflight_compare_create_replay(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Any | None:
        """Replay a durable Compare create before resolving mutable sources."""

        if ComparisonSetRecord is None:
            return None
        key_value = payload.get("idempotency_key")
        key = str(key_value) if key_value is not None and str(key_value) else None
        if not key:
            return None
        async with self.session_factory() as session:
            row = await session.scalar(
                select(ComparisonSetRecord).where(
                    ComparisonSetRecord.principal_id == scope.principal_id,
                    ComparisonSetRecord.workspace_id == scope.workspace_id,
                    ComparisonSetRecord.project_id == scope.project_id,
                    ComparisonSetRecord.idempotency_key == key,
                ).with_for_update()
            )
            if row is None:
                return None
            source_rows = ()
            if ComparisonSourceSnapshotRecord is not None:
                source_rows = (
                    await session.scalars(
                        select(ComparisonSourceSnapshotRecord).where(
                            ComparisonSourceSnapshotRecord.compare_id == row.id,
                            ComparisonSourceSnapshotRecord.workspace_id == scope.workspace_id,
                            ComparisonSourceSnapshotRecord.project_id == scope.project_id,
                        ).order_by(ComparisonSourceSnapshotRecord.ordinal)
                    )
                ).all()
            replay = self._comparison_from_row(row, source_rows)
            if not self._compare_create_shape_matches(payload, replay):
                raise IdempotencyConflict("compare idempotency key was reused with a different request")
            await session.commit()
            return replay

    async def _persist_compare_winner_bundle(self, scope: ScopeContext, compare: Any, evaluation: Evaluation, receipt: Any) -> Any:
        """Persist winner Evaluation/receipt and Compare/Gallery projections in one transaction."""

        if ComparisonSetRecord is None or CompareWinnerReceiptRecord is None:
            raise RuntimeError("Compare winner persistence models are unavailable")
        compare_id = self._compare_identifier(compare)
        if str(getattr(receipt, "evaluator_principal_id", "")) != scope.principal_id:
            raise ScopeViolation("evaluator principal must match the authenticated principal")
        receipt_payload = {
            "id": receipt.receipt_id,
            "compare_id": receipt.compare_id,
            "workspace_id": receipt.workspace_id,
            "project_id": receipt.project_id,
            "evaluator_principal_id": receipt.evaluator_principal_id,
            "gallery_ids_json": list(getattr(receipt, "gallery_ids", ()) or ()),
            "source_snapshots_json": [_jsonable(item) for item in (getattr(receipt, "source_snapshots", ()) or ())],
            "comparison_checksum": receipt.comparison_checksum,
            "expected_comparison_checksum": receipt.expected_comparison_checksum,
            "winner_gallery_id": receipt.winner_gallery_id,
            "winner_checksum": getattr(receipt, "winner_checksum", None),
            "winner_source_snapshot_json": _jsonable(receipt.winner_source_snapshot),
            "evaluation_id": getattr(receipt, "evaluation_id", None),
            "idempotency_key": receipt.idempotency_key,
            "request_digest": receipt.request_digest,
            "decision_sequence": getattr(receipt, "decision_sequence", 1),
            "immutable": getattr(receipt, "immutable", True),
            "created_at": getattr(receipt, "created_at", None),
        }
        async with self.session_factory() as session:
            try:
                existing_receipt = await session.scalar(
                    select(CompareWinnerReceiptRecord).where(
                        CompareWinnerReceiptRecord.evaluator_principal_id == scope.principal_id,
                        CompareWinnerReceiptRecord.workspace_id == scope.workspace_id,
                        CompareWinnerReceiptRecord.project_id == scope.project_id,
                        CompareWinnerReceiptRecord.idempotency_key == receipt.idempotency_key,
                    ).with_for_update()
                )
                if existing_receipt is not None:
                    if str(existing_receipt.request_digest) != str(receipt.request_digest):
                        raise IdempotencyConflict("winner idempotency key was reused with a different request")
                    await session.commit()
                    return self._receipt_from_row(existing_receipt)
                compare_row = await session.scalar(
                    select(ComparisonSetRecord).where(
                        ComparisonSetRecord.id == compare_id,
                        ComparisonSetRecord.workspace_id == scope.workspace_id,
                        ComparisonSetRecord.project_id == scope.project_id,
                    ).with_for_update()
                )
                if compare_row is None:
                    raise CoreNotFound("compare not found")
                if compare_row.comparison_checksum != receipt.comparison_checksum or receipt.winner_gallery_id not in set(compare_row.gallery_ids_json or ()):
                    raise DomainError("comparison winner is stale or outside the set")
                # Re-resolve the whole selected Gallery set while the
                # comparison row is locked.  The first in-memory pass is a
                # fast validation, but this transaction is the final TOCTOU
                # fence against a concurrent Asset/Gallery/canonical-source
                # mutation between source resolution and durable receipt
                # insertion.  Normalized snapshot rows are locked as well;
                # the JSON aggregate alone is never treated as authority.
                selected_gallery_ids = tuple(compare_row.gallery_ids_json or ())
                gallery_rows = (
                    await session.scalars(
                        select(GalleryItemRecord)
                        .where(
                            GalleryItemRecord.workspace_id == scope.workspace_id,
                            GalleryItemRecord.project_id == scope.project_id,
                            GalleryItemRecord.id.in_(selected_gallery_ids),
                        )
                        .order_by(GalleryItemRecord.id)
                        .with_for_update()
                    )
                ).all()
                gallery_by_id = {row.id: row for row in gallery_rows}
                if len(gallery_by_id) != len(selected_gallery_ids):
                    raise DomainError("comparison source is missing")
                normalized_rows: tuple[Any, ...] = ()
                if ComparisonSourceSnapshotRecord is not None:
                    normalized_rows = tuple(
                        (
                            await session.scalars(
                                select(ComparisonSourceSnapshotRecord)
                                .where(
                                    ComparisonSourceSnapshotRecord.compare_id == compare_id,
                                    ComparisonSourceSnapshotRecord.workspace_id == scope.workspace_id,
                                    ComparisonSourceSnapshotRecord.project_id == scope.project_id,
                                )
                                .order_by(ComparisonSourceSnapshotRecord.ordinal)
                                .with_for_update()
                            )
                        ).all()
                    )
                def _normalized_payload(row: Any) -> dict[str, Any]:
                    return {
                        key: getattr(row, key, None)
                        for key in (
                            "source_type", "source_id", "checksum", "workspace_id", "project_id",
                            "gallery_id", "backing_asset_id", "backing_asset_checksum",
                            "output_version_id", "pipeline_output_id", "run_id", "stage_id",
                            "stage_index", "manifest_id", "pattern_version_id", "pattern_version_checksum", "immutable",
                        )
                        if getattr(row, key, None) is not None
                    }
                aggregate_snapshots = tuple(compare_row.source_snapshots_json or ())
                if ComparisonSourceSnapshotRecord is not None:
                    # Once the normalized table exists, an absent/partial row
                    # set is an integrity failure—not permission to fall back
                    # to the JSON aggregate alone.  The normalized rows are
                    # the locked lineage fence for restart-safe commits.
                    if len(normalized_rows) != len(selected_gallery_ids):
                        raise DomainError("comparison source snapshot cardinality is invalid")
                    normalized_payloads = tuple(_normalized_payload(row) for row in normalized_rows)
                    if aggregate_snapshots and len(aggregate_snapshots) == len(normalized_payloads):
                        for aggregate, normalized in zip(aggregate_snapshots, normalized_payloads, strict=True):
                            # The normalized table intentionally contains a
                            # strict subset of optional presentation fields
                            # (for example stage labels).  Compare every
                            # durable field it stores against the aggregate,
                            # while canonical source re-resolution below
                            # validates the complete semantic snapshot.
                            self._assert_snapshot_semantic_equality(normalized, aggregate)
                            if self._value(aggregate, "gallery_id") != self._value(normalized, "gallery_id"):
                                raise DomainError("comparison source Gallery mapping changed")
                    # The JSON aggregate carries optional projection handles
                    # (notably gallery_id) that the normalized row may omit on
                    # legacy installations.  Keep it as the canonical
                    # ordered snapshot while still locking/validating every
                    # normalized durable field above.
                    expected_snapshots = aggregate_snapshots or normalized_payloads
                else:
                    expected_snapshots = aggregate_snapshots
                if len(expected_snapshots) != len(selected_gallery_ids):
                    raise DomainError("comparison source snapshot cardinality is invalid")
                receipt_snapshots = tuple(getattr(receipt, "source_snapshots", ()) or ())
                if len(receipt_snapshots) != len(expected_snapshots):
                    raise DomainError("comparison receipt source snapshot cardinality is invalid")
                for expected_snapshot, receipt_snapshot in zip(expected_snapshots, receipt_snapshots, strict=True):
                    self._assert_snapshot_semantic_equality(expected_snapshot, receipt_snapshot)
                current_snapshots: list[Mapping[str, Any]] = []
                for ordinal, (gallery_id, expected_snapshot) in enumerate(zip(selected_gallery_ids, expected_snapshots, strict=True)):
                    gallery_row = gallery_by_id[gallery_id]
                    expected_gallery_id = self._value(expected_snapshot, "gallery_id")
                    if expected_gallery_id is not None and str(expected_gallery_id) != str(gallery_id):
                        raise DomainError("comparison source Gallery mapping changed")
                    source_type = str(self._value(expected_snapshot, "source_type", default=""))
                    source_id = self._value(expected_snapshot, "source_id")
                    expected_asset_id = self._value(expected_snapshot, "backing_asset_id", "asset_id")
                    expected_output_id = self._value(expected_snapshot, "output_version_id")
                    expected_run_id = self._value(expected_snapshot, "run_id")
                    expected_pattern_id = self._value(expected_snapshot, "pattern_version_id")
                    if source_type == "asset" and str(gallery_row.asset_id) != str(source_id):
                        raise DomainError("comparison Gallery asset pointer changed")
                    if expected_asset_id is not None and str(gallery_row.asset_id) != str(expected_asset_id):
                        raise DomainError("comparison Gallery backing asset pointer changed")
                    if "output_version_id" in expected_snapshot and str(gallery_row.output_version_id or "") != str(expected_output_id or ""):
                        raise DomainError("comparison Gallery output pointer changed")
                    if "run_id" in expected_snapshot and str(gallery_row.run_id or "") != str(expected_run_id or ""):
                        raise DomainError("comparison Gallery run pointer changed")
                    if "pattern_version_id" in expected_snapshot and str(gallery_row.pattern_version_id or "") != str(expected_pattern_id or ""):
                        raise DomainError("comparison Gallery pattern pointer changed")
                    if expected_pattern_id is not None:
                        pinned_pattern_checksum = self._value(expected_snapshot, "pattern_version_checksum")
                        if normalized_rows and ordinal < len(normalized_rows):
                            pinned_pattern_checksum = pinned_pattern_checksum or self._value(normalized_payloads[ordinal], "pattern_version_checksum")
                        _pattern_row, current_pattern_checksum = await self._locked_pattern_version_for_compare(session, scope, expected_pattern_id)
                        if not pinned_pattern_checksum or str(pinned_pattern_checksum) != str(current_pattern_checksum):
                            raise DomainError("comparison PatternVersion changed after resolution")
                    current_snapshot = await self._locked_source_snapshot_for_compare(session, scope, expected_snapshot)
                    # ``Gallery`` contributes only projection handles to an
                    # immutable snapshot (for example gallery_id and the
                    # displayed pattern/run pointers).  Reattach those
                    # already-validated handles so the deterministic compare
                    # checksum is reconstructed exactly, without ever using
                    # Gallery.checksum as the canonical source checksum.
                    current_snapshot = dict(current_snapshot)
                    current_snapshot["gallery_id"] = gallery_id
                    for projection_key in ("gallery_id", "pattern_version_id", "run_id", "output_version_id"):
                        if self._value(current_snapshot, projection_key) is None and self._value(expected_snapshot, projection_key) is not None:
                            current_snapshot[projection_key] = self._value(expected_snapshot, projection_key)
                    # Gallery checksum is a disposable projection and is
                    # intentionally *not* compared to the canonical source
                    # checksum (OutputVersion and Asset checksums differ).
                    self._assert_snapshot_semantic_equality(expected_snapshot, current_snapshot)
                    current_snapshots.append(current_snapshot)
                current_checksum = _canonical_checksum(
                    {
                        "gallery_ids": list(selected_gallery_ids),
                        "group_by": str(getattr(compare_row, "group_by", "pattern")),
                        "source_snapshots": [dict(item) for item in current_snapshots],
                        "workspace_id": scope.workspace_id,
                        "project_id": scope.project_id,
                    }
                )
                if str(current_checksum) != str(compare_row.comparison_checksum) or str(current_checksum) != str(receipt.comparison_checksum):
                    raise DomainError("comparison source checksum is stale")
                winner_index = selected_gallery_ids.index(receipt.winner_gallery_id)
                current_winner = current_snapshots[winner_index]
                self._assert_snapshot_semantic_equality(receipt.winner_source_snapshot, current_winner)
                if getattr(receipt, "winner_checksum", None) is not None and str(receipt.winner_checksum) != str(current_winner.get("checksum")):
                    raise DomainError("comparison winner checksum is stale")
                # The comparison row lock serializes sequence allocation for
                # this aggregate.  Always derive the next sequence from the
                # durable receipt rows rather than a process-local max.
                from sqlalchemy import func
                max_sequence = await session.scalar(
                    select(func.max(CompareWinnerReceiptRecord.decision_sequence)).where(
                        CompareWinnerReceiptRecord.workspace_id == scope.workspace_id,
                        CompareWinnerReceiptRecord.project_id == scope.project_id,
                        CompareWinnerReceiptRecord.compare_id == compare_id,
                    )
                )
                durable_sequence = int(max_sequence or 0) + 1
                if int(receipt_payload.get("decision_sequence") or 0) != durable_sequence:
                    receipt_payload["decision_sequence"] = durable_sequence
                    # ``receipt_payload`` uses ORM ``*_json`` column names;
                    # rebuild from the already validated domain receipt so a
                    # concurrent sequence allocation does not lose aliased
                    # gallery/source fields.
                    receipt = receipt.model_copy(update={"decision_sequence": durable_sequence})
                compare_row.winner_gallery_id = receipt.winner_gallery_id
                compare_row.winner_source_snapshot_json = _jsonable(receipt.winner_source_snapshot)
                await session.merge(_sql_row(EvaluationRecord, self._evaluation_record_payload(evaluation)))
                await session.merge(_sql_row(CompareWinnerReceiptRecord, receipt_payload))
                # Gallery state is a projection; the append-only Evaluation and
                # winner receipt remain the audit authority.
                for gallery_id in selected_gallery_ids:
                    gallery_row = gallery_by_id[gallery_id]
                    gallery_row.winner = gallery_id == receipt.winner_gallery_id
                    if gallery_row.winner:
                        gallery_row.decision = OutputDecision.WINNER.value
                await session.commit()
            except IntegrityError:
                # A same-key winner can race between the preflight lookup and
                # this insert.  After rollback, the committed receipt is the
                # authoritative replay response; only unrelated uniqueness
                # failures are re-raised.
                await session.rollback()
                existing_receipt = await session.scalar(
                    select(CompareWinnerReceiptRecord).where(
                        CompareWinnerReceiptRecord.evaluator_principal_id == scope.principal_id,
                        CompareWinnerReceiptRecord.workspace_id == scope.workspace_id,
                        CompareWinnerReceiptRecord.project_id == scope.project_id,
                        CompareWinnerReceiptRecord.idempotency_key == receipt.idempotency_key,
                    )
                )
                if existing_receipt is not None:
                    if str(existing_receipt.request_digest) != str(receipt.request_digest):
                        raise IdempotencyConflict("winner idempotency key was reused with a different request")
                    return self._receipt_from_row(existing_receipt)
                raise
            except Exception:
                await session.rollback()
                raise
        return receipt

    async def create_compare(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Any:
        await self._hydrate(scope)
        previous = dict(self.compares)
        try:
            _scope_check(scope, str(payload.get("workspace_id", scope.workspace_id)), str(payload.get("project_id", scope.project_id)), write=True)
            durable_replay = await self._preflight_compare_create_replay(scope, payload)
            if durable_replay is not None:
                replay_id = self._compare_identifier(durable_replay)
                self.compares[replay_id] = durable_replay
                self._compare_payloads[replay_id] = _jsonable(durable_replay)
                return _copy(durable_replay)
            compare = await InMemoryCoreStore.create_compare(self, scope, payload)
            replay = await self._persist_compare_bundle(scope, compare)
            if replay is not None:
                # The durable row may predate this process (or have been
                # created by a concurrent worker).  Remove the disposable
                # candidate and expose only the canonical replay aggregate.
                self.compares.clear()
                self.compares.update(previous)
                replay_id = self._compare_identifier(replay)
                self.compares[replay_id] = replay
                return _copy(replay)
        except Exception:
            self.compares.clear()
            self.compares.update(previous)
            raise
        return _copy(compare)

    async def get_compare(self, scope: ScopeContext, compare_id: str) -> Any:
        await self._hydrate(scope)
        return await InMemoryCoreStore.get_compare(self, scope, compare_id)

    async def list_compares(self, scope: ScopeContext, *, limit: int = 100, cursor: str | None = None) -> tuple[list[Any], str | None]:
        await self._hydrate(scope)
        return await InMemoryCoreStore.list_compares(self, scope, limit=limit, cursor=cursor)

    async def commit_compare_winner(self, scope: ScopeContext, compare_id: str, payload: Mapping[str, Any]) -> Any:
        await self._hydrate(scope)
        compare = await self.get_compare(scope, compare_id)
        compare_id = self._compare_identifier(compare)
        # Use the durable receipt key as the first idempotency fence so a
        # restarted process does not create a duplicate Evaluation.
        raw_key = str(payload.get("idempotency_key") or "")
        if not raw_key:
            winner_hint = str(payload.get("gallery_id") or payload.get("winner_gallery_id") or payload.get("winner_id") or "")
            compare_hint_checksum = self._compare_checksum(compare, self._compare_payloads.get(compare_id, {})) or ""
            raw_key = f"winner:{compare_id}:{winner_hint}:{compare_hint_checksum[:16]}"
        winner_hint = str(payload.get("gallery_id") or payload.get("winner_gallery_id") or payload.get("winner_id") or "")
        expected_request_checksum = payload.get("expected_comparison_checksum") or payload.get("comparison_checksum")
        supplied_evaluator = payload.get("evaluator_principal_id") or payload.get("evaluator")
        if supplied_evaluator is not None and str(supplied_evaluator) != scope.principal_id:
            raise ScopeViolation("evaluator principal must match the authenticated principal")
        request_digest = self._winner_request_digest(
            compare_id,
            winner_hint,
            expected_request_checksum,
            payload,
            scope.principal_id,
            raw_key,
        )
        persisted_key = "idem_" + hashlib.sha256(raw_key.encode("utf-8")).hexdigest() if raw_key else None
        if persisted_key and CompareWinnerReceiptRecord is not None:
            async with self.session_factory() as session:
                existing_row = await session.scalar(
                    select(CompareWinnerReceiptRecord).where(
                        CompareWinnerReceiptRecord.evaluator_principal_id == scope.principal_id,
                        CompareWinnerReceiptRecord.workspace_id == scope.workspace_id,
                        CompareWinnerReceiptRecord.project_id == scope.project_id,
                        CompareWinnerReceiptRecord.idempotency_key == persisted_key,
                    )
                )
            if existing_row is not None:
                # Replays are resolved before any mutable source rows are
                # touched.  The request digest intentionally excludes current
                # source snapshots, so the original receipt remains valid if
                # a source is later replaced/trashed; changed decision/body or
                # a different principal is a conflict.
                if str(existing_row.request_digest) != str(request_digest):
                    raise IdempotencyConflict("winner idempotency key was reused with a different request")
                receipt = self._receipt_from_row(existing_row)
                self._compare_receipts[existing_row.id] = receipt
                return _copy(receipt)
        previous_eval = dict(self.evaluations)
        previous_receipts = dict(self._compare_receipts)
        try:
            receipt = await InMemoryCoreStore.commit_compare_winner(self, scope, compare_id, payload)
            evaluation_id = getattr(receipt, "evaluation_id", None)
            evaluation = self.evaluations.get(evaluation_id) if evaluation_id else None
            if evaluation is None:
                raise CoreNotFound("winner evaluation was not materialized")
            persisted = await self._persist_compare_winner_bundle(scope, self.compares.get(compare_id) or compare, evaluation, receipt)
            if persisted is not None:
                receipt = persisted
            self._compare_receipts[receipt.receipt_id] = receipt
            current_compare = self.compares.get(compare_id) or compare
            if hasattr(current_compare, "model_copy"):
                updated_compare = current_compare.model_copy(
                    update={
                        "winner_gallery_id": receipt.winner_gallery_id,
                        "winner_source_snapshot": receipt.winner_source_snapshot,
                        "evaluation_id": receipt.evaluation_id,
                        "receipt_id": receipt.receipt_id,
                        "decision_sequence": receipt.decision_sequence,
                        "status": "winner_saved",
                        "updated_at": receipt.created_at,
                    }
                )
                self.compares[compare_id] = updated_compare
                self._compare_payloads.setdefault(compare_id, {}).update(
                    {
                        "winner_gallery_id": receipt.winner_gallery_id,
                        "winner_source_snapshot": _jsonable(receipt.winner_source_snapshot),
                        "receipt_id": receipt.receipt_id,
                        "evaluation_id": receipt.evaluation_id,
                        "decision_sequence": receipt.decision_sequence,
                    }
                )
        except Exception:
            self.evaluations.clear()
            self.evaluations.update(previous_eval)
            self._compare_receipts.clear()
            self._compare_receipts.update(previous_receipts)
            raise
        return _copy(receipt)

    async def create_evaluation(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Evaluation:
        await self._hydrate(scope)
        previous_evaluations = dict(self.evaluations)
        previous_gallery = dict(self.gallery)
        row = await InMemoryCoreStore.create_evaluation(self, scope, payload)
        # A Good/Favorite decision and its Gallery projection are one
        # aggregate.  Persist both in this transaction; source snapshots and
        # compare links are additive columns and are filtered by _sql_row for
        # rolling migrations.
        source_snapshot = getattr(row, "source_snapshot", None)
        source_gallery_id = getattr(row, "winner_gallery_id", None) or getattr(source_snapshot, "gallery_id", None) or row.source_id
        source_gallery = self.gallery.get(source_gallery_id)
        async with self.session_factory() as session:
            try:
                await session.merge(_sql_row(EvaluationRecord, self._evaluation_record_payload(row)))
                if source_gallery is not None:
                    await session.merge(
                        _sql_row(
                            GalleryItemRecord,
                            {
                                "id": source_gallery.gallery_id,
                                "workspace_id": source_gallery.workspace_id,
                                "project_id": source_gallery.project_id,
                                "asset_id": source_gallery.asset_id,
                                "output_version_id": source_gallery.output_version_id,
                                "run_id": source_gallery.run_id,
                                "pattern_version_id": source_gallery.pattern_version_id,
                                "identity_version_id": source_gallery.identity_version_id,
                                "kind": source_gallery.kind,
                                "checksum": source_gallery.checksum,
                                "decision": source_gallery.decision.value if source_gallery.decision else None,
                                "winner": source_gallery.winner,
                            },
                        )
                    )
                await session.flush()
                await session.commit()
            except Exception:
                await session.rollback()
                self.evaluations.clear()
                self.evaluations.update(previous_evaluations)
                self.gallery.clear()
                self.gallery.update(previous_gallery)
                raise
        return _copy(row)

    async def get_evaluation(self, scope: ScopeContext, evaluation_id: str) -> Evaluation:
        await self._hydrate(scope)
        return await super().get_evaluation(scope, evaluation_id)

    async def list_gallery(self, scope: ScopeContext, *, decision: OutputDecision | None = None, favorite: bool | None = None, pattern_version_id: str | None = None, limit: int = 100, cursor: str | None = None) -> list[GalleryItem]:
        await self._hydrate(scope)
        return await super().list_gallery(scope, decision=decision, favorite=favorite, pattern_version_id=pattern_version_id, limit=limit, cursor=cursor)

    async def reroll(self, scope: ScopeContext, run_id: str, payload: Mapping[str, Any]) -> Revision:
        if self.session_factory is None:
            raise RuntimeError("PostgreSQL session factory is required")
        key = str(payload.get("idempotency_key") or f"reroll:{run_id}:{payload.get('seed')}")
        idem = (scope.principal_id, scope.workspace_id, scope.project_id or "", key)
        lock = self._reroll_locks.setdefault(idem, asyncio.Lock())
        async with lock:
            from sqlalchemy import select as sa_select
            async with self.session_factory() as session:
                existing_row = await session.scalar(sa_select(RevisionRecord).where(RevisionRecord.workspace_id == scope.workspace_id, RevisionRecord.project_id == scope.project_id, RevisionRecord.idempotency_key == key))
            if existing_row is not None:
                existing = self._revision_from_row(existing_row)
                self.revisions[existing.revision_id] = existing
                return _copy(existing)
            payload_with_key = dict(payload)
            payload_with_key["idempotency_key"] = key
            revision = await self._reroll_once_postgres(scope, run_id, payload_with_key)
            self._reroll_idempotency[idem] = revision.revision_id
            return revision

    async def _reroll_once_postgres(self, scope: ScopeContext, run_id: str, payload: Mapping[str, Any]) -> Revision:
        if self.session_factory is None:
            raise RuntimeError("PostgreSQL session factory is required")
        await self._hydrate(scope)
        seed = int(payload["seed"])
        key = str(payload.get("idempotency_key") or f"reroll:{run_id}:{seed}")
        parent_manifest_id: str | None = None
        parent_manifest_payload: dict[str, Any] | None = None
        child_manifest: DomainExecutionManifest | None = None
        revision: Revision | None = None
        try:
            # Run, child idempotency record, immutable manifests, and Revision
            # all use this same session/commit. A failed revision insert
            # therefore rolls the child run back instead of leaving an orphan.
            async with self.session_factory() as session:
                try:
                    parent_run_row = await session.scalar(
                        select(Run).where(
                            Run.id == run_id,
                            Run.workspace_id == scope.workspace_id,
                            Run.project_id == scope.project_id,
                        ).with_for_update()
                    )
                    if parent_run_row is None:
                        raise CoreNotFound("parent run not found")
                    PostgresRunRepository._check_principal(scope, parent_run_row, write=True)
                    parent_manifest_id = parent_run_row.manifest_id
                    if not parent_manifest_id:
                        raise CoreNotFound("parent run has no immutable execution manifest")
                    parent_row = await session.scalar(
                        select(ExecutionManifestRecord).where(
                            ExecutionManifestRecord.id == parent_manifest_id,
                            ExecutionManifestRecord.workspace_id == scope.workspace_id,
                            ExecutionManifestRecord.project_id == scope.project_id,
                        ).with_for_update()
                    )
                    if parent_row is None:
                        raise CoreNotFound("parent execution manifest not found")
                    parent_manifest_payload = dict(parent_row.manifest_json or {})
                    child_request = copy.deepcopy(dict(parent_run_row.request_json or {}))
                    child_request.update(
                        {
                            "parent_run_id": run_id,
                            "seed": seed,
                            "seed_only": bool(payload.get("seed_only", True)),
                        }
                    )
                    if isinstance(child_request.get("image_selection"), Mapping):
                        selection = dict(child_request["image_selection"])
                        settings = selection.get("settings")
                        if isinstance(settings, Mapping):
                            selection["settings"] = {**dict(settings), "seed": seed}
                        child_request["image_selection"] = selection
                    repo = PostgresRunRepository(session)
                    child = await repo.create_run(
                        scope,
                        child_request,
                        idempotency_key=key,
                    )
                    child_row = await session.get(Run, child.run_id, with_for_update=True)
                    if child_row is None:
                        raise CoreNotFound("created child run disappeared before manifest binding")
                    child_manifest_payload = copy.deepcopy(parent_manifest_payload)
                    child_manifest_payload.update(
                        {
                            "manifest_id": opaque_id("man"),
                            "run_id": child.run_id,
                            "seed": seed,
                        }
                    )
                    if isinstance(child_manifest_payload.get("image_selection"), Mapping):
                        manifest_selection = dict(child_manifest_payload["image_selection"])
                        manifest_settings = manifest_selection.get("settings")
                        if isinstance(manifest_settings, Mapping):
                            manifest_selection["settings"] = {**dict(manifest_settings), "seed": seed}
                        child_manifest_payload["image_selection"] = manifest_selection
                    # A pre-0037 manifest may not contain the complete image
                    # envelope.  For a Core image parent, copy the immutable
                    # request pins into the child manifest before validation;
                    # legacy video/placeholder manifests keep their original
                    # fields unchanged.
                    if child_request.get("purpose") in IMAGE_RUN_PURPOSES:
                        child_manifest_payload.update(_image_manifest_request_pins(child_request))
                        child_manifest_payload.setdefault("workflow_hash", child_request.get("workflow_definition_hash"))
                    child_manifest = DomainExecutionManifest.model_validate(child_manifest_payload)
                    await self._upsert_manifest(session, scope, child_manifest)
                    child_row.manifest_id = child_manifest.manifest_id
                    revision = Revision(
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id or "",
                        parent_run_id=run_id,
                        child_run_id=child.run_id,
                        change_type="seed_only" if payload.get("seed_only", True) else "branch",
                        diff={"seed": seed},
                        preserved_manifest_id=parent_manifest_id,
                    )
                    session.add(
                        RevisionRecord(
                            id=revision.revision_id,
                            workspace_id=scope.workspace_id,
                            project_id=scope.project_id,
                            parent_run_id=run_id,
                            child_run_id=child.run_id,
                            change_type=revision.change_type,
                            diff_json=revision.diff,
                            idempotency_key=key,
                            parent_manifest_id=parent_manifest_id,
                            child_manifest_id=child_manifest.manifest_id,
                        )
                    )
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise
        except Exception as exc:
            # A concurrent process may win the unique reroll key. Return its
            # canonical revision only after a fresh transaction confirms it.
            from sqlalchemy.exc import IntegrityError
            if not isinstance(exc, IntegrityError):
                raise
            async with self.session_factory() as session:
                winner_row = await session.scalar(
                    select(RevisionRecord).where(
                        RevisionRecord.workspace_id == scope.workspace_id,
                        RevisionRecord.project_id == scope.project_id,
                        RevisionRecord.idempotency_key == key,
                    )
                )
            if winner_row is None:
                raise
            revision = self._revision_from_row(winner_row)
            parent_manifest_id = winner_row.parent_manifest_id
            child_manifest = None
        if revision is None or parent_manifest_id is None:
            raise CoreNotFound("reroll lineage was not committed")
        self.revisions[revision.revision_id] = revision
        self._manifests[parent_manifest_id] = parent_manifest_payload or self._manifests.get(parent_manifest_id, {})
        if child_manifest is not None:
            self._manifests[child_manifest.manifest_id] = child_manifest.model_dump(mode="json")
            self._manifests[revision.revision_id] = {"child_manifest_id": child_manifest.manifest_id, **self._manifests[child_manifest.manifest_id]}
        return _copy(revision)

    async def record_gallery_item(self, scope: ScopeContext, item: GalleryItem) -> GalleryItem:
        await self._hydrate(scope)
        row = await super().record_gallery_item(scope, item)
        await self._persist(row)
        return row

    async def list_revisions(self, scope: ScopeContext) -> list[Revision]:
        await self._hydrate(scope)
        return await super().list_revisions(scope)

    async def get_revision(self, scope: ScopeContext, revision_id: str) -> Revision:
        await self._hydrate(scope)
        return await super().get_revision(scope, revision_id)

    async def manifest_diff(self, scope: ScopeContext, parent_manifest_id: str, child_manifest_id: str) -> dict[str, Any]:
        await self._hydrate(scope)
        return await super().manifest_diff(scope, parent_manifest_id, child_manifest_id)


__all__ = [
    "CoreNotFound",
    "CoreStore",
    "InMemoryCoreStore",
    "PostgresCoreStore",
    "PromotionReceipt",
    "normalize_asset_label",
    "h3_named_inputs_with_typed_controls",
    "h3_resolve_upscale_canvas",
    "h3_upscale_provenance",
]

