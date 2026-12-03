"""Standalone, deterministic three-stage Generation Studio pipeline.

This module deliberately contains an in-memory implementation.  It is used by
the fake/E2E contract tests as a small reference implementation for the
production queue and worker services.  The public objects are typed and
content-addressed; callers can never submit a raw ComfyUI graph or a local
filesystem path to this boundary.

The stages are intentionally boring and explicit:

``composition`` -> ``identity_replace`` -> ``repair``

Only the first stage is shared by runs with different character identities.
Consequently the same composition can be rendered for several identities
without silently changing the immutable composition draft.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from enum import StrEnum
from typing import Any, Iterable, Literal, Mapping, Sequence

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain import (
    CharacterIdentityVersion,
    ExecutionManifest,
    FencingError,
    ImageExecutionBinding,
    IdentityReference,
    IdempotencyConflict,
    InvalidTransition,
    MembershipRole,
    RunStatus,
    ScopeContext,
    ScopeViolation,
    PatternVersion,
    IdentityReferenceRole,
    body_digest,
    pattern_version_reference_checksum,
)


_OPAQUE = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{8,160}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_IDEMPOTENCY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_ABSOLUTE = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$))")
_SAFE_BINDING_HASH_KEYS = frozenset({"compiled_graph_hash", "expected_template_hash"})
_SAFE_BINDING_SEQUENCE_KEYS = frozenset({"required_custom_nodes"})
_SECRET_KEY = re.compile(
    r"(?:token|secret|password|cookie|authorization|api[_-]?key|credential|private[_-]?key)", re.I
)
_RAW_KEY = re.compile(r"(?:^|[_-])(graph|nodes?|links?|path|filepath|file_path|cwd|command|shell)(?:$|[_-])", re.I)


class PipelineError(Exception):
    """Base class for fake pipeline errors."""


class StaleInputError(PipelineError):
    """A source checksum changed after a run was created."""


class PipelineNotFound(PipelineError):
    pass


class StageNotFound(PipelineError):
    pass


class InvalidPipelineInput(PipelineError):
    pass


class UnsupportedPipelineImageModel(InvalidPipelineInput):
    """通常の固定画像 recipe と三段 denoise Pipeline の意味を混同しない。"""

    code = "unsupported_pipeline_model"


def ensure_pipeline_image_binding_supported(binding: Any) -> None:
    """server-owned binding と復元済み snapshot の P-H3 を実行前に拒否する。"""
    if isinstance(binding, BaseModel):
        binding = binding.model_dump(mode="python")
    if not isinstance(binding, Mapping):
        return
    from .ph3_image_profiles import PH3_IMAGE_SELECTION_ID, PH3_IMAGE_MODEL_ID
    selected = binding.get("image_selection")
    selected = selected.model_dump(mode="python") if isinstance(selected, BaseModel) else selected
    selected = selected if isinstance(selected, Mapping) else {}
    if (
        selected.get("image_model_selection_id") == PH3_IMAGE_SELECTION_ID
        or selected.get("model_id") == PH3_IMAGE_MODEL_ID
        or binding.get("workflow_definition_id") == "wfd_builtin_image_ph3"
    ):
        raise UnsupportedPipelineImageModel(
            "P-H3-Image は固定8-stepの画像生成・編集用です。denoiseを使う三段Pipelineには対応していません。通常の画像生成またはCore Imageを使用してください。"
        )


def ensure_pipeline_image_settings_supported(settings: Any) -> None:
    if not isinstance(settings, Mapping):
        return
    for key in ("image_execution_binding", "execution_binding", "render_profile_image_binding"):
        ensure_pipeline_image_binding_supported(settings.get(key))


def ensure_pipeline_image_run_supported(run: Any) -> None:
    """旧Runの全stage manifest復元元も変更操作より前に検査する。"""
    def field(value: Any, name: str) -> Any:
        return value.get(name) if isinstance(value, Mapping) else getattr(value, name, None)
    ensure_pipeline_image_settings_supported(field(run, "settings"))
    for stage in field(run, "stage_runs") or ():
        manifest = field(stage, "manifest")
        execution = field(manifest, "execution_manifest")
        ensure_pipeline_image_settings_supported(field(execution, "provenance"))


def ensure_pipeline_workflow_supported(record: Any) -> None:
    """binding無しの旧Runでも、正規RegistryのP-H3 graphをcompile前に拒否。"""
    from .moss_image_readiness import record_mapping
    from .ph3_image_readiness import ph3_image_expectation
    value = record_mapping(record)
    if value is None:
        raise InvalidPipelineInput("pipeline workflow is unavailable")
    expected = ph3_image_expectation()
    graph = value.get("compiled_graph")
    if (
        value.get("definition_hash") == expected.definition_hash
        or value.get("compiled_graph_hash") == expected.compiled_graph_hash
        or isinstance(graph, Mapping) and any(
            isinstance(node, Mapping) and node.get("class_type") == "PH3ImageConditioning"
            for node in graph.values()
        )
    ):
        from .ph3_image_profiles import PH3_IMAGE_SELECTION_ID
        ensure_pipeline_image_binding_supported({"image_selection": {"image_model_selection_id": PH3_IMAGE_SELECTION_ID}})


async def ensure_pipeline_workflow_versions_supported(registry: Any, scope: ScopeContext, versions: Iterable[str], *, allow_fake_builtins: bool = False) -> None:
    """read-only scoped RegistryでP-H3選択を永続変更前に拒否する。"""
    import inspect
    from .workflow import WorkflowRegistry
    # 固定fake/dev stageは実Comfyに送られず、scoped Registry登録を持たない。
    fake_versions = {stage.workflow_definition_version for stage in default_stage_contracts()} if allow_fake_builtins is True else set()
    for version in set(versions):
        if not isinstance(version, str) or not version.startswith("wfv_"):
            raise InvalidPipelineInput("pipeline workflow is unavailable")
        if version in fake_versions:
            continue
        getter = getattr(registry, "get_version", None)
        if callable(getter):
            # Scoped lookupの失敗をlegacy無scope getで迂回しない。
            record = getter(scope, version)
        elif type(registry) is WorkflowRegistry:
            record = registry.get(version)
        else:
            raise InvalidPipelineInput("pipeline workflow is unavailable")
        if inspect.isawaitable(record):
            record = await record
        ensure_pipeline_workflow_supported(record)


class _PipelineStageNotReady(InvalidTransition):
    """Queued stage is blocked on an upstream durable receipt."""


class StageRunStatus(StrEnum):
    QUEUED = "queued"
    CLAIMED = "claimed"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    QUARANTINED = "quarantined"
    SKIPPED = "skipped"
    INVALIDATED = "invalidated"


class PipelineRunStatus(StrEnum):
    DRAFT = "draft"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    QUARANTINED = "quarantined"


def _digest(value: Any) -> str:
    """SHA-256 of a canonical JSON value."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


# This value is an explicit server-owned contract for the graph topology
# binder.  Any change to the worker's node-extension algorithm must bump it so
# an immutable Stage snapshot cannot silently acquire a different topology on
# restart or rerun.
# v4 adds the server-owned IPAdapter identity-conditioning chain used by the
# formal Stage-2 topology.  The transform version is part of every immutable
# Stage snapshot so a worker restart cannot silently apply the pre-v4
# ImageBlend fallback (which was not an identity conditioner) to a new run.
PIPELINE_GRAPH_TRANSFORM_VERSION = "studio.comfy.pipeline-graph-bind/v4"


def _pipeline_graph_binding_hash(contract: Any) -> str:
    """Return the immutable expected binding hash for one Stage contract.

    The hash covers the Registry version and semantic Stage contract while
    excluding the self-referential ``graph_binding`` entry.  The final
    provider graph is separately attested by ``bound_graph_hash`` in the
    execution manifest; this digest pins the worker transform/version that is
    allowed to produce it.
    """

    if isinstance(contract, BaseModel):
        body = contract.model_dump(mode="json")
    elif isinstance(contract, Mapping):
        body = dict(contract)
    else:
        body = {}
    bindings = body.get("bindings")
    if isinstance(bindings, Mapping):
        bindings = dict(bindings)
        bindings.pop("graph_binding", None)
        body["bindings"] = bindings
    body["graph_transform_version"] = PIPELINE_GRAPH_TRANSFORM_VERSION
    return _digest(body)


def _id(prefix: str, serial: int) -> str:
    # The domain's opaque-id grammar requires at least eight characters after
    # the underscore.  A monotonic serial is deterministic within a store.
    return f"{prefix}_{serial:016x}"


def _source_digest(scope: ScopeContext, ref_type: str, ref_id: str) -> str:
    return _digest({"scope": _scope_key(scope), "ref_type": ref_type, "ref_id": ref_id})


def _scope_key(scope: ScopeContext) -> tuple[str, str, str]:
    """Stable tenant key; session rotation must not hide durable resources."""

    return (scope.principal_id, scope.workspace_id, scope.project_id or "")


def _normalise_ref_type(value: str) -> str:
    aliases = {
        "asset": "asset",
        "output": "output",
        "output_version": "output",
        "outv": "output",
        "pattern": "pattern",
        "pattern_version": "pattern",
        "identity": "identity",
        "identity_version": "identity",
        "manifest": "manifest",
    }
    try:
        return aliases[value.lower()]
    except (KeyError, AttributeError):
        raise ValueError(f"unsupported pipeline ref type: {value!r}") from None


def _expected_prefix(ref_type: str) -> tuple[str, ...]:
    return {
        "asset": ("ast_",),
        "output": ("out_", "outv_"),
        "pattern": ("ptv_",),
        "identity": ("idv_",),
        "manifest": ("man_",),
    }[_normalise_ref_type(ref_type)]


def _scan_safe(value: Any, path: str = "") -> None:
    """Reject secrets, raw graph payloads, and local paths recursively."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            if _SECRET_KEY.search(key_text):
                raise ValueError(f"secret-like field is not accepted: {path}/{key_text}")
            # ``compiled_graph_hash`` is a scalar provenance pin, not a raw
            # graph payload.  Allow its strict SHA-256 form inside a
            # server-owned image binding while continuing to reject graph,
            # node, link, and path fields everywhere else in user settings.
            safe_binding_field = (
                (
                    key_text in _SAFE_BINDING_HASH_KEYS
                    and isinstance(child, str)
                    and _HEX64.fullmatch(child)
                )
                or (
                    key_text in _SAFE_BINDING_SEQUENCE_KEYS
                    and isinstance(child, (list, tuple))
                )
                or (key_text == "graph_binding" and isinstance(child, Mapping))
            )
            if _RAW_KEY.search(key_text) and not safe_binding_field:
                raise ValueError(f"raw graph/path operation is not accepted: {path}/{key_text}")
            _scan_safe(child, f"{path}/{key_text}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _scan_safe(child, f"{path}/{index}")
    elif isinstance(value, str):
        if "\x00" in value or _ABSOLUTE.search(value) or "file://" in value.lower():
            raise ValueError(f"unsafe path value is not accepted: {path}")


def _validate_crop(value: Any) -> dict[str, float]:
    """Validate normalized crop coordinates at the domain boundary.

    JSON Schema can constrain each component but cannot express the rectangle
    edge invariant.  Keeping this check in the store prevents a malformed
    crop from reaching a worker or being captured in a manifest.
    """
    if not isinstance(value, Mapping) or set(value) != {"x", "y", "width", "height"}:
        raise ValueError("crop must contain x, y, width, and height")
    result: dict[str, float] = {}
    for key in ("x", "y", "width", "height"):
        component = value[key]
        if isinstance(component, bool) or not isinstance(component, (int, float)):
            raise TypeError(f"crop.{key} must be numeric")
        number = float(component)
        if not 0.0 <= number <= 1.0:
            raise ValueError(f"crop.{key} must be normalized")
        if key in {"width", "height"} and number <= 0.0:
            raise ValueError(f"crop.{key} must be greater than zero")
        result[key] = number
    if result["x"] + result["width"] > 1.0 or result["y"] + result["height"] > 1.0:
        raise ValueError("crop rectangle exceeds normalized bounds")
    return result


def _stage_parameters(settings: Mapping[str, Any] | None) -> dict[str, Any]:
    """Select typed run controls passed to the provider/compiler.

    Lease/execution policy flags are persisted beside the run but are not
    generation parameters. Keeping this projection in one helper prevents a
    PostgreSQL worker from accidentally submitting a seed-only graph.
    """

    return {
        str(key): value
        for key, value in dict(settings or {}).items()
        if key not in {"skip_optional_stages", "pin_intermediate"}
    }


def _check_opaque(value: str, prefix: str | None = None) -> str:
    if not isinstance(value, str) or not _OPAQUE.fullmatch(value):
        raise ValueError("identifier must be an opaque server-issued ID")
    if prefix and not value.startswith(prefix):
        raise ValueError(f"identifier must start with {prefix}")
    return value


class PipelineRef(BaseModel):
    """Checksum-pinned reference to an approved Studio object."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ref_type: str
    ref_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: str | None = Field(default=None, min_length=1, max_length=80)

    @field_validator("ref_type", mode="before")
    @classmethod
    def canonical_type(cls, value: str) -> str:
        return _normalise_ref_type(value)

    @field_validator("ref_id")
    @classmethod
    def opaque_ref(cls, value: str) -> str:
        return _check_opaque(value)

    @model_validator(mode="after")
    def ref_type_matches_id(self) -> "PipelineRef":
        if not self.ref_id.startswith(_expected_prefix(self.ref_type)):
            raise ValueError(f"{self.ref_type} reference has the wrong identifier type")
        if self.role is not None:
            _scan_safe(self.role)
        return self

    @property
    def source_type(self) -> str:
        return self.ref_type

    @property
    def source_ref_version_id(self) -> str:
        return self.ref_id

StageRef = PipelineRef


class PipelineCompositionSource(BaseModel):
    """Untrusted REUSE-01 intent; checksum authority remains server-side."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version", "pattern_version"]
    source_id: str
    weight: float = Field(default=1.0, gt=0.0, le=1.0)
    mode: Literal["keep", "change"] = "change"

    @field_validator("source_id")
    @classmethod
    def opaque_source_id(cls, value: str) -> str:
        return _check_opaque(value)

    @model_validator(mode="after")
    def source_type_matches_id(self) -> "PipelineCompositionSource":
        prefix = {
            "asset": "ast_",
            "output_version": "outv_",
            "pattern_version": "ptv_",
        }[self.source_type]
        if not self.source_id.startswith(prefix):
            raise ValueError("composition source type does not match source identifier")
        return self


# REUSE-02 deliberately keeps the browser intent separate from the durable
# checksum pin.  ``PipelineStyleSource`` is the only shape accepted from a
# caller; ``PipelineStyleBinding`` is built by the server-side resolver below
# and is the shape persisted on a plan/run/manifest.
class PipelineStyleSource(BaseModel):
    """Untrusted style-source intent used by the REUSE-02 boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version", "pattern_version"]
    source_id: str
    weight: float = Field(default=1.0, gt=0.0, le=1.0)
    mode: Literal["keep", "change"] = "change"

    @field_validator("source_id")
    @classmethod
    def opaque_source_id(cls, value: str) -> str:
        return _check_opaque(value)

    @model_validator(mode="after")
    def source_type_matches_id(self) -> "PipelineStyleSource":
        prefix = {
            "asset": "ast_",
            "output_version": "outv_",
            "pattern_version": "ptv_",
        }[self.source_type]
        if not self.source_id.startswith(prefix):
            raise ValueError("style source type does not match source identifier")
        return self


class PipelineStyleBinding(BaseModel):
    """Server-owned immutable style reference pinned to a pipeline.

    The prefixed field names are intentional.  They make a style binding
    unambiguous when it is projected beside the existing composition binding
    and, more importantly, prevent a browser payload from masquerading as a
    generic ``PipelineRef``.  Convenience accessors are provided for internal
    code, while ``model_dump`` always emits the canonical prefixed shape.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    style_source_type: Literal["asset", "output_version", "pattern_version"]
    style_source_id: str
    style_source_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    style_asset_id: str | None = None
    style_asset_checksum: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    style_weight: float = Field(default=1.0, gt=0.0, le=1.0)
    style_mode: Literal["keep", "change"] = "change"

    @field_validator("style_source_id")
    @classmethod
    def source_id_opaque(cls, value: str) -> str:
        return _check_opaque(value)

    @field_validator("style_asset_id")
    @classmethod
    def asset_id_opaque(cls, value: str | None) -> str | None:
        return None if value is None else _check_opaque(value, "ast_")

    @model_validator(mode="after")
    def binding_integrity(self) -> "PipelineStyleBinding":
        expected_prefix = {
            "asset": "ast_",
            "output_version": "outv_",
            "pattern_version": "ptv_",
        }[self.style_source_type]
        if not self.style_source_id.startswith(expected_prefix):
            raise ValueError("style source type does not match source identifier")
        if (self.style_asset_id is None) != (self.style_asset_checksum is None):
            raise ValueError("style backing Asset binding is incomplete")
        if self.style_source_type == "asset":
            if self.style_asset_id is None:
                raise ValueError("Asset style source requires a backing Asset")
            if self.style_source_id != self.style_asset_id or self.style_source_checksum != self.style_asset_checksum:
                raise ValueError("Asset style source does not match its backing Asset")
        return self

    # Internal convenience accessors.  They are properties rather than model
    # fields so browser serialization cannot send unprefixed aliases.
    @property
    def source_type(self) -> str:
        return self.style_source_type

    @property
    def source_id(self) -> str:
        return self.style_source_id

    @property
    def source_checksum(self) -> str:
        return self.style_source_checksum

    @property
    def backing_asset_id(self) -> str | None:
        return self.style_asset_id

    @property
    def backing_asset_checksum(self) -> str | None:
        return self.style_asset_checksum

    @property
    def weight(self) -> float:
        return self.style_weight

    @property
    def mode(self) -> str:
        return self.style_mode


# REUSE-03 follows the same trust boundary as REUSE-02, but identity is a
# run-owned selector rather than a plan-owned style pin.  The browser sends an
# intent containing only the immutable version identifier and the requested
# operation.  All bytes/checksums/scope/readiness values are resolved by the
# store and represented by ``PipelineIdentityBinding`` below.
class PipelineIdentitySource(BaseModel):
    """Untrusted identity-version intent accepted from a caller."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["identity_version"] = "identity_version"
    source_id: str
    mode: Literal["keep", "change"] = "change"

    @field_validator("source_id")
    @classmethod
    def opaque_source_id(cls, value: str) -> str:
        return _check_opaque(value, "idv_")


class PipelineIdentityAssetBinding(BaseModel):
    """Immutable CAS pin for one identity backing Asset.

    ``role`` is resolved from the published Identity Version rather than from
    browser input.  The default keeps pre-role snapshots wire-compatible;
    non-reference roles are serialized explicitly and therefore cannot be
    silently routed through the reference-image path.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: Literal["reference", "mask", "lora"] = Field(
        default="reference",
        exclude_if=lambda value: value == "reference",
    )
    # Preserve the published IdentityReference semantic role (face/body/style
    # etc.) independently from the transport role consumed by Comfy.  It is
    # optional for legacy compact bindings and never browser-authoritative.
    source_role: IdentityReferenceRole | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )

    @field_validator("asset_id")
    @classmethod
    def asset_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "ast_")


# A couple of adapters historically called this object an ``AssetRef``.  Keep
# the aliases importable, but serialize only the canonical ``asset_id`` /
# ``checksum`` fields above.
PipelineIdentityAssetRef = PipelineIdentityAssetBinding


class PipelineIdentityBinding(BaseModel):
    """Server-owned, checksum-pinned identity version and backing Assets.

    ``backing_assets`` is normalised to a deterministic tuple sorted by Asset
    identifier (and checksum as a defensive tiebreaker).  ``ready`` is not a
    caller assertion: resolvers set it only after checking every referenced
    Asset and the immutable/published version/pack state.  The binding digest
    covers all canonical fields except itself.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["identity_version"] = "identity_version"
    identity_version_id: str
    identity_version_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    backing_assets: tuple[PipelineIdentityAssetBinding, ...] = ()
    workspace_id: str
    project_id: str
    ready: bool = True
    binding_checksum: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")

    @field_validator("identity_version_id")
    @classmethod
    def identity_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "idv_")

    @field_validator("workspace_id")
    @classmethod
    def workspace_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "wsp_")

    @field_validator("project_id")
    @classmethod
    def project_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "prj_")

    @model_validator(mode="after")
    def canonical_binding(self) -> "PipelineIdentityBinding":
        if self.source_type != "identity_version":
            raise ValueError("identity binding source_type must be identity_version")
        if self.ready is not True:
            # A binding is created only after resolver readiness checks.  A
            # false value must never become a persisted/worker-visible pin.
            raise ValueError("identity binding must be ready")
        if not self.backing_assets:
            raise ValueError("identity binding requires at least one backing Asset")
        canonical_assets = tuple(
            sorted(self.backing_assets, key=lambda item: (item.asset_id, item.checksum))
        )
        if len({item.asset_id for item in canonical_assets}) != len(canonical_assets):
            raise ValueError("identity backing Assets must be unique")
        if canonical_assets != self.backing_assets:
            object.__setattr__(self, "backing_assets", canonical_assets)
        body = {
            "source_type": self.source_type,
            "identity_version_id": self.identity_version_id,
            "identity_version_checksum": self.identity_version_checksum,
            "backing_assets": [item.model_dump(mode="json") for item in canonical_assets],
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "ready": True,
        }
        expected = _digest(body)
        if self.binding_checksum == "0" * 64:
            object.__setattr__(self, "binding_checksum", expected)
        elif self.binding_checksum != expected:
            raise ValueError("identity binding checksum does not match canonical content")
        return self

    @property
    def source_id(self) -> str:
        """Compatibility accessor; not emitted as a serialized alias."""

        return self.identity_version_id

    @property
    def source_checksum(self) -> str:
        return self.identity_version_checksum

    @property
    def backing_asset_refs(self) -> tuple[PipelineRef, ...]:
        return tuple(
            PipelineRef(
                ref_type="asset",
                ref_id=item.asset_id,
                checksum=item.checksum,
                role=("identity_asset" if item.role == "reference" else f"identity_{item.role}"),
            )
            for item in self.backing_assets
        )

    @property
    def identity_ref(self) -> PipelineRef:
        """Project the server binding into the legacy ``PipelineRef`` shape."""

        return PipelineRef(ref_type="identity", ref_id=self.identity_version_id, checksum=self.identity_version_checksum)


# Internal key set used when validating nested stage bindings.  The nested
# object itself remains the only canonical identity authority on a stage.
_IDENTITY_BINDING_KEYS = frozenset(
    {
        "source_type",
        "identity_version_id",
        "identity_version_checksum",
        "backing_assets",
        "workspace_id",
        "project_id",
        "ready",
        "binding_checksum",
    }
)


_STYLE_BINDING_KEYS = frozenset(
    {
        "style_source_type",
        "style_source_id",
        "style_source_checksum",
        "style_asset_id",
        "style_asset_checksum",
        "style_weight",
        "style_mode",
    }
)


_COMPOSITION_BINDING_KEYS = frozenset(
    {
        "composition_source_type",
        "composition_source_id",
        "composition_source_checksum",
        "composition_asset_id",
        "composition_asset_checksum",
        "composition_weight",
        "composition_mode",
    }
)


class CasAssetRef(BaseModel):
    """Typed content-addressed storage reference.

    ``storage_key`` is an opaque CAS key, not a path supplied by a caller.  It
    is generated by the service and cannot point outside the service's CAS.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    storage_key: str = Field(min_length=8, max_length=256)
    kind: Literal["source", "intermediate", "final", "output"] = "intermediate"
    stage_run_id: str | None = None
    pinned: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("asset_id")
    @classmethod
    def asset_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "ast_")

    @field_validator("stage_run_id")
    @classmethod
    def stage_id_opaque(cls, value: str | None) -> str | None:
        return None if value is None else _check_opaque(value, "sgr_")

    @field_validator("storage_key")
    @classmethod
    def cas_key_safe(cls, value: str) -> str:
        if "\\" in value or value.startswith(("/", "\\")) or ".." in value.split("/"):
            raise ValueError("CAS storage key must be relative and server generated")
        if value.startswith(("file:", "http:", "https:")):
            raise ValueError("CAS storage key cannot be a URI")
        return value

    @model_validator(mode="after")
    def safe_metadata(self) -> "CasAssetRef":
        _scan_safe(self.metadata)
        return self


class PipelineOutputRef(BaseModel):
    """Immutable output receipt backed by a typed CAS asset."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output_id: str
    asset_id: str
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    stage_run_id: str
    manifest_id: str
    kind: Literal["intermediate", "final"] = "intermediate"
    source_output_id: str | None = None
    pinned: bool = False
    cas_ref: CasAssetRef

    @field_validator("output_id")
    @classmethod
    def output_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "out_")

    @field_validator("asset_id")
    @classmethod
    def output_asset_opaque(cls, value: str) -> str:
        return _check_opaque(value, "ast_")

    @field_validator("stage_run_id")
    @classmethod
    def output_stage_opaque(cls, value: str) -> str:
        return _check_opaque(value, "sgr_")

    @field_validator("manifest_id")
    @classmethod
    def output_manifest_opaque(cls, value: str) -> str:
        return _check_opaque(value, "man_")

    @field_validator("source_output_id")
    @classmethod
    def source_output_opaque(cls, value: str | None) -> str | None:
        return None if value is None else _check_opaque(value, "out_")

    @model_validator(mode="after")
    def output_checksum_matches_cas(self) -> "PipelineOutputRef":
        if self.cas_ref.asset_id != self.asset_id or self.cas_ref.checksum != self.checksum:
            raise ValueError("output and CAS checksums must match")
        if self.cas_ref.stage_run_id != self.stage_run_id:
            raise ValueError("output and CAS stage references must match")
        return self

    @property
    def asset_ref(self) -> CasAssetRef:
        return self.cas_ref


class PipelineStageContract(BaseModel):
    """Public, constrained operation contract for one pipeline stage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    stage_index: int = Field(ge=1, le=3)
    stage_type: Literal[
        "composition",
        "identity_replace",
        "img2img",
        "inpaint",
        "repair",
        "upscale",
        "external_handoff",
        "custom",
    ]
    adapter: str = Field(min_length=1, max_length=120)
    workflow_definition_version: str
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    bindings: dict[str, Any] = Field(default_factory=dict)
    constraints: dict[str, Any] = Field(default_factory=dict)
    capability_requirements: tuple[str, ...] = ()
    retry_policy: dict[str, Any] = Field(default_factory=dict)
    optional: bool = False
    required: bool = True

    @field_validator("stage_id")
    @classmethod
    def stage_opaque(cls, value: str) -> str:
        return _check_opaque(value, "stg_")

    @field_validator("workflow_definition_version")
    @classmethod
    def workflow_opaque(cls, value: str) -> str:
        return _check_opaque(value, "wfv_")

    @field_validator("adapter", "inputs", "outputs", "capability_requirements")
    @classmethod
    def semantic_values_safe(cls, value: Any) -> Any:
        _scan_safe(value)
        return value

    @model_validator(mode="after")
    def operation_payload_safe(self) -> "PipelineStageContract":
        if self.optional and self.required:
            # A stage may be a default-required stage or an optional stage,
            # never both.  This avoids ambiguous skip semantics.
            raise ValueError("stage cannot be both optional and required")
        _scan_safe({"bindings": self.bindings, "constraints": self.constraints, "retry_policy": self.retry_policy})
        return self

    @property
    def identity_binding(self) -> PipelineIdentityBinding | None:
        """Read-only projection of the nested REUSE-03 stage binding."""

        raw = self.bindings.get("identity_binding")
        if raw is None:
            return None
        try:
            return raw if isinstance(raw, PipelineIdentityBinding) else PipelineIdentityBinding.model_validate(raw)
        except (TypeError, ValueError):
            return None


PipelineStage = PipelineStageContract


def default_stage_contracts() -> tuple[PipelineStageContract, ...]:
    return (
        PipelineStageContract(
            stage_id="stg_composition_0001",
            stage_index=1,
            stage_type="composition",
            adapter="fake.composition.v1",
            workflow_definition_version="wfv_fake_comp_0001",
            inputs=("pattern",),
            outputs=("composition_draft",),
            constraints={"identity_neutral": True},
            optional=False,
            required=True,
        ),
        PipelineStageContract(
            stage_id="stg_identity_replace_0001",
            stage_index=2,
            stage_type="identity_replace",
            adapter="fake.identity_replace.v1",
            workflow_definition_version="wfv_fake_identity_0001",
            inputs=("composition_draft", "identity"),
            outputs=("character_replaced",),
            constraints={"preserve": ("pose", "camera", "framing", "background_layout")},
            optional=False,
            required=True,
        ),
        PipelineStageContract(
            stage_id="stg_polish_repair_0001",
            stage_index=3,
            stage_type="repair",
            adapter="fake.anima_polish.v1",
            workflow_definition_version="wfv_fake_polish_0001",
            inputs=("character_replaced",),
            outputs=("final_output",),
            constraints={"repair": True},
            optional=True,
            required=False,
        ),
    )


class PipelinePlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    pipeline_id: str
    workspace_id: str
    project_id: str
    pattern_ref: PipelineRef
    # Optional server-owned REUSE-02 style pin.  The browser can submit only
    # ``PipelineStyleSource``; this immutable binding is resolved by the
    # store and retained in every subsequent aggregate snapshot.
    style_binding: PipelineStyleBinding | None = None
    stage_contracts: tuple[PipelineStageContract, ...] = Field(default_factory=default_stage_contracts)
    idempotency_key: str
    # ``0`` is accepted as a construction sentinel and replaced by the
    # calculated digest in the immutable model.  Persisted plans always carry
    # the real checksum.
    plan_checksum: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    name: str = "Three-stage Generation Pipeline"

    @field_validator("pipeline_id")
    @classmethod
    def pipeline_opaque(cls, value: str) -> str:
        return _check_opaque(value, "pip_")

    @field_validator("workspace_id", "project_id")
    @classmethod
    def scope_ids(cls, value: str, info: Any) -> str:
        return _check_opaque(value, "wsp_" if info.field_name == "workspace_id" else "prj_")

    @field_validator("idempotency_key")
    @classmethod
    def idempotency_safe(cls, value: str) -> str:
        if not _IDEMPOTENCY.fullmatch(value):
            raise ValueError("idempotency key is malformed")
        return value

    @model_validator(mode="after")
    def stage_order_and_checksum(self) -> "PipelinePlan":
        stages = tuple(sorted(self.stage_contracts, key=lambda item: item.stage_index))
        if len(stages) != 3 or tuple(item.stage_index for item in stages) != (1, 2, 3):
            raise ValueError("a pipeline requires exactly three ordered stages")
        if stages[0].stage_type != "composition" or stages[1].stage_type != "identity_replace":
            raise ValueError("stages 1 and 2 must be composition and identity_replace")
        if stages[2].stage_type not in {"repair", "img2img", "inpaint", "upscale"}:
            raise ValueError("stage 3 must be a polish/repair operation")
        if stages[0].stage_id != self.stage_contracts[0].stage_id or stages != self.stage_contracts:
            object.__setattr__(self, "stage_contracts", stages)
        plan_body: dict[str, Any] = {
            "pipeline_id": self.pipeline_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "pattern_ref": self.pattern_ref.model_dump(mode="json"),
            "stage_contracts": [stage.model_dump(mode="json") for stage in stages],
            "name": self.name,
        }
        # Keep the no-style checksum byte-compatible with pre-REUSE-02 plans;
        # a present pin is intentionally part of the immutable digest.
        if self.style_binding is not None:
            plan_body["style_binding"] = self.style_binding.model_dump(mode="json")
        expected = _digest(plan_body)
        # Callers may provide a checksum for a persisted plan.  ``0`` is a
        # convenient sentinel when constructing a request; normal persisted
        # plans always carry the calculated digest.
        if self.plan_checksum == "0" * 64:
            object.__setattr__(self, "plan_checksum", expected)
        elif self.plan_checksum != expected:
            raise ValueError("plan checksum does not match the immutable plan body")
        return self

    @property
    def pattern_version_id(self) -> str:
        return self.pattern_ref.ref_id


class PipelineManifest(BaseModel):
    """Stage manifest wrapping the existing execution-manifest contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    manifest_id: str
    run_id: str
    pipeline_run_id: str
    stage_run_id: str
    stage_index: int = Field(ge=1, le=3)
    stage_type: str
    parent_manifest_id: str | None = None
    execution_manifest: ExecutionManifest
    style_binding: PipelineStyleBinding | None = None
    identity_binding: PipelineIdentityBinding | None = None
    input_refs: tuple[PipelineRef | PipelineOutputRef, ...] = ()
    output_refs: tuple[PipelineOutputRef, ...] = ()
    parameters: dict[str, Any] = Field(default_factory=dict)
    crop: Any | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    manifest_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")

    @field_validator("manifest_id")
    @classmethod
    def manifest_opaque(cls, value: str) -> str:
        return _check_opaque(value, "man_")

    @field_validator("run_id")
    @classmethod
    def run_opaque(cls, value: str) -> str:
        return _check_opaque(value, "run_")

    @field_validator("pipeline_run_id")
    @classmethod
    def pipeline_run_opaque(cls, value: str) -> str:
        return _check_opaque(value, "prun_")

    @field_validator("stage_run_id")
    @classmethod
    def stage_run_opaque(cls, value: str) -> str:
        return _check_opaque(value, "sgr_")

    @field_validator("parent_manifest_id")
    @classmethod
    def parent_manifest_opaque(cls, value: str | None) -> str | None:
        return None if value is None else _check_opaque(value, "man_")

    @model_validator(mode="after")
    def manifest_integrity(self) -> "PipelineManifest":
        if self.execution_manifest.manifest_id != self.manifest_id:
            raise ValueError("execution manifest ID mismatch")
        if self.identity_binding is not None:
            if (
                self.identity_binding.workspace_id != self.execution_manifest.scope.workspace_id
                or self.identity_binding.project_id != self.execution_manifest.scope.project_id
            ):
                raise ValueError("identity binding is outside manifest scope")
        _scan_safe({"parameters": self.parameters})
        return self


class PipelineExecutionReceipt(BaseModel):
    """Typed result returned by a production pipeline executor.

    A provider completion is more than a CAS output.  The executor has
    already resolved an immutable workflow-registry version and built an
    :class:`~generation_studio.domain.ExecutionManifest` from that version.
    Keeping both values together prevents the PostgreSQL completion path from
    accidentally replacing the registry-bound manifest with the deterministic
    in-memory fake manifest.

    ``manifest`` is accepted as a backwards-compatible input alias; the
    canonical field on the typed receipt is ``execution_manifest``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    output: PipelineOutputRef
    execution_manifest: ExecutionManifest = Field(
        validation_alias=AliasChoices("execution_manifest", "manifest"),
        serialization_alias="execution_manifest",
    )

    @property
    def manifest(self) -> ExecutionManifest:
        """Compatibility accessor used by older worker adapters."""

        return self.execution_manifest


# Names used by worker adapters while the receipt contract was introduced.
PipelineCompletionReceipt = PipelineExecutionReceipt


class PipelineStageRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage_run_id: str
    pipeline_run_id: str
    run_id: str
    stage_index: int = Field(ge=1, le=3)
    stage_type: str
    contract: PipelineStageContract
    input_refs: tuple[PipelineRef | PipelineOutputRef, ...] = ()
    output_refs: tuple[PipelineOutputRef, ...] = ()
    manifest_id: str | None = None
    manifest: PipelineManifest | None = None
    status: str = StageRunStatus.QUEUED.value
    attempt: int = Field(default=0, ge=0)
    fencing_token: int = Field(default=0, ge=0)
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    cancel_requested: bool = False
    error_code: str | None = None
    error_detail: str | None = None
    skipped: bool = False
    pinned_intermediate: bool = False
    reused_from_stage_run_id: str | None = None
    invalidated_reason: str | None = None

    @field_validator("stage_run_id")
    @classmethod
    def stage_run_opaque(cls, value: str) -> str:
        return _check_opaque(value, "sgr_")

    @field_validator("pipeline_run_id")
    @classmethod
    def stage_pipeline_opaque(cls, value: str) -> str:
        return _check_opaque(value, "prun_")

    @field_validator("run_id")
    @classmethod
    def stage_run_root_opaque(cls, value: str) -> str:
        return _check_opaque(value, "run_")


class PipelineRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_run_id: str
    run_id: str
    pipeline_id: str
    workspace_id: str
    project_id: str
    # New REUSE-03 runs retain both the caller intent and the resolved binding
    # on the Run aggregate.  ``identity_ref`` remains a derived compatibility
    # projection for legacy consumers and is never an independent authority.
    identity_source: PipelineIdentitySource | None = None
    identity_binding: PipelineIdentityBinding | None = None
    identity_ref: PipelineRef | None = None
    style_binding: PipelineStyleBinding | None = None
    status: str = PipelineRunStatus.QUEUED.value
    stage_runs: tuple[PipelineStageRun, ...] = ()
    parent_run_id: str | None = None
    invalidation_from_stage: int | None = None
    invalidated_stage_indices: tuple[int, ...] = ()
    idempotency_key: str
    request_checksum: str
    seed: int | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    cancel_requested: bool = False
    final_output_ref: PipelineOutputRef | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("pipeline_run_id")
    @classmethod
    def pipeline_run_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "prun_")

    @field_validator("run_id")
    @classmethod
    def root_run_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "run_")

    @field_validator("pipeline_id")
    @classmethod
    def plan_id_opaque(cls, value: str) -> str:
        return _check_opaque(value, "pip_")

    @field_validator("workspace_id", "project_id")
    @classmethod
    def run_scope_ids(cls, value: str, info: Any) -> str:
        return _check_opaque(value, "wsp_" if info.field_name == "workspace_id" else "prj_")

    @model_validator(mode="after")
    def safe_run_payload(self) -> "PipelineRun":
        if self.identity_binding is not None:
            binding = self.identity_binding
            if self.identity_source is None:
                # Hydrating a pre-REUSE-03 snapshot may have the binding but no
                # intent mode.  ``change`` is the conservative compatibility
                # projection: it still applies identity at Stage 2 and does
                # not permit a root Keep operation.
                object.__setattr__(
                    self,
                    "identity_source",
                    PipelineIdentitySource(source_id=binding.identity_version_id, mode="change"),
                )
            elif self.identity_source.source_id != binding.identity_version_id:
                raise ValueError("identity source does not match resolved binding")
            if (
                binding.workspace_id != self.workspace_id
                or binding.project_id != self.project_id
            ):
                raise ValueError("identity binding is outside the run scope")
            derived = binding.identity_ref
            if self.identity_ref is None:
                object.__setattr__(self, "identity_ref", derived)
            elif self.identity_ref != derived:
                raise ValueError("identity_ref must be derived from identity_binding")
        elif self.identity_source is not None:
            # A browser intent without a server-owned binding is never a valid
            # durable run snapshot.  The store resolves the intent before
            # constructing this model.
            raise ValueError("identity source requires a resolved identity binding")
        if self.identity_ref is None:
            raise ValueError("identity reference is required")
        _scan_safe(self.settings)
        return self

    @property
    def stage_run_objects(self) -> tuple[PipelineStageRun, ...]:
        return self.stage_runs


def _equivalent_receipt_value(left: Any, right: Any) -> bool:
    """Compare receipt aliases without trusting a first-seen candidate."""

    if left is right:
        return True
    try:
        if isinstance(left, BaseModel) and isinstance(right, BaseModel):
            return left.model_dump(mode="json") == right.model_dump(mode="json")
        if isinstance(left, BaseModel) and isinstance(right, Mapping):
            return left.model_dump(mode="json") == dict(right)
        if isinstance(left, Mapping) and isinstance(right, BaseModel):
            return dict(left) == right.model_dump(mode="json")
        if isinstance(left, Mapping) and isinstance(right, Mapping):
            return dict(left) == dict(right)
        result = left == right
        return bool(result) if isinstance(result, (bool, int)) else False
    except Exception:
        return False


def _unique_receipt_candidate(candidates: Sequence[Any], *, kind: str) -> Any | None:
    """Return one candidate or reject an ambiguous completion envelope."""

    if not candidates:
        return None
    first = candidates[0]
    if any(not _equivalent_receipt_value(first, candidate) for candidate in candidates[1:]):
        raise ValueError(f"executor completion has conflicting {kind} aliases")
    return first


def _coerce_execution_manifest(value: Any) -> ExecutionManifest | None:
    """Extract an immutable execution manifest from a worker result.

    Worker implementations have existed in two generations: the current
    typed receipt and older adapters that returned a small mapping/object with
    ``manifest`` or ``execution_manifest`` beside the output.  This parser is
    intentionally narrow (it never treats arbitrary output metadata as a
    manifest unless it is a valid :class:`ExecutionManifest`) while keeping
    restart compatibility for both shapes.
    """

    if value is None:
        return None
    if isinstance(value, ExecutionManifest):
        return value
    if isinstance(value, PipelineManifest):
        return value.execution_manifest
    if isinstance(value, PipelineExecutionReceipt):
        return value.execution_manifest
    if isinstance(value, Mapping):
        # A typed receipt/wrapper may nest the execution manifest under either
        # canonical or legacy names.  Avoid recursing into the same mapping.
        nested_candidates: list[Any] = []
        for key in ("execution_manifest", "manifest", "executionManifest", "manifest_json"):
            nested = value.get(key)
            if nested is not None and nested is not value:
                nested_candidates.append(nested)
        nested_value = _unique_receipt_candidate(nested_candidates, kind="execution manifest")
        if nested_value is not None:
            extracted = _coerce_execution_manifest(nested_value)
            if extracted is None:
                raise ValueError("executor completion manifest is not typed")
            return extracted
        try:
            return ExecutionManifest.model_validate(value)
        except (TypeError, ValueError):
            return None
    # Dataclass/SDK receipts use attributes rather than a mapping.  Access is
    # deliberately guarded so malformed provider objects fail closed below.
    for name in ("execution_manifest", "manifest"):
        nested = getattr(value, name, None)
        if nested is not None and nested is not value:
            extracted = _coerce_execution_manifest(nested)
            if extracted is not None:
                return extracted
    return None


def _coerce_pipeline_output(value: Any) -> PipelineOutputRef | None:
    """Validate the output half of a production completion receipt."""

    if value is None:
        return None
    if isinstance(value, PipelineOutputRef):
        return value
    try:
        return PipelineOutputRef.model_validate(value)
    except (TypeError, ValueError):
        return None


def _executor_completion_parts(value: Any) -> tuple[PipelineOutputRef | None, ExecutionManifest | None]:
    """Normalize typed, mapping, tuple, and SDK-style executor completions."""

    if isinstance(value, PipelineExecutionReceipt):
        return value.output, value.execution_manifest
    output_candidates: list[Any] = []
    manifest_candidates: list[Any] = []
    if isinstance(value, PipelineOutputRef):
        output_candidates.append(value)
    elif isinstance(value, Mapping):
        for key in ("output", "output_ref", "pipeline_output", "result"):
            if key in value:
                output_candidates.append(value.get(key))
        for key in ("execution_manifest", "manifest", "executionManifest", "manifest_json"):
            if key in value:
                manifest_candidates.append(value.get(key))
        if not output_candidates:
            output_candidates.append(value)
    elif isinstance(value, (tuple, list)):
        for item in value:
            if isinstance(item, (ExecutionManifest, PipelineManifest)):
                manifest_candidates.append(item)
            elif isinstance(item, Mapping):
                if "workflow_definition_id" in item or any(key in item for key in ("execution_manifest", "executionManifest", "manifest_json")):
                    manifest_candidates.append(item)
                else:
                    output_candidates.append(item)
            elif any(getattr(item, name, None) is not None for name in ("execution_manifest", "manifest")):
                manifest_candidates.append(item)
            else:
                output_candidates.append(item)
    else:
        for name in ("output", "output_ref", "pipeline_output"):
            candidate = getattr(value, name, None)
            if candidate is not None:
                output_candidates.append(candidate)
        for name in ("execution_manifest", "manifest"):
            candidate = getattr(value, name, None)
            if candidate is not None:
                manifest_candidates.append(candidate)
    output_value = _unique_receipt_candidate(output_candidates, kind="output")
    manifest_value = _unique_receipt_candidate(manifest_candidates, kind="execution manifest")
    output = _coerce_pipeline_output(output_value)
    manifest = _coerce_execution_manifest(manifest_value)
    if output_value is not None and output is None:
        raise ValueError("executor completion output is not typed")
    if manifest_value is not None and manifest is None:
        raise ValueError("executor completion manifest is not typed")
    return output, manifest


def _manifest_checksum(manifest: PipelineManifest) -> str:
    """Checksum the public pipeline wrapper without losing execution fields."""

    body: dict[str, Any] = {
        "manifest_id": manifest.manifest_id,
        "run_id": manifest.run_id,
        "pipeline_run_id": manifest.pipeline_run_id,
        "stage_run_id": manifest.stage_run_id,
        "stage_index": manifest.stage_index,
        "stage_type": manifest.stage_type,
        "parent_manifest_id": manifest.parent_manifest_id,
        "execution_manifest": manifest.execution_manifest.model_dump(mode="json"),
        "input_refs": [ref.model_dump(mode="json") for ref in manifest.input_refs],
        "output_refs": [ref.model_dump(mode="json") for ref in manifest.output_refs],
        "parameters": manifest.parameters,
        "crop": manifest.crop,
    }
    if manifest.style_binding is not None:
        body["style_binding"] = manifest.style_binding.model_dump(mode="json")
    if manifest.identity_binding is not None:
        body["identity_binding"] = manifest.identity_binding.model_dump(mode="json")
    return _digest(body)


class InMemoryPipelineStore:
    """Deterministic fake store and worker boundary for the pipeline contract."""

    def __init__(
        self,
        composition_source_resolver: Any | None = None,
        style_source_resolver: Any | None = None,
        identity_source_resolver: Any | None = None,
    ) -> None:
        self.composition_source_resolver = composition_source_resolver
        # Style resolution has its own seam so a production adapter can
        # enforce media-specific readiness/lineage rules.  Falling back to
        # the composition resolver keeps the in-memory contract ergonomic for
        # tests that use one canonical source registry, while a missing
        # resolver still fails closed at plan creation.
        self.style_source_resolver = style_source_resolver
        # REUSE-03 identity resolution is intentionally a separate seam.  It
        # must not fall back to style/composition resolvers because those
        # objects have different readiness and lineage guarantees.
        self.identity_source_resolver = identity_source_resolver
        self.plans: dict[tuple[tuple[str, str, str], str], PipelinePlan] = {}
        self.runs: dict[tuple[tuple[str, str, str], str], PipelineRun] = {}
        self.stage_runs: dict[tuple[tuple[str, str, str], str], PipelineStageRun] = {}
        self.manifests: dict[tuple[tuple[str, str, str], str], PipelineManifest] = {}
        self.outputs: dict[tuple[tuple[str, str, str], str], PipelineOutputRef] = {}
        self.assets: dict[tuple[tuple[str, str, str], str], CasAssetRef] = {}
        self.sources: dict[tuple[tuple[str, str, str], str, str], str] = {}
        # Optional in-memory canonical identity rows used by fake tests and
        # local adapters.  PostgreSQL overrides resolution from Core tables.
        self.identity_sources: dict[tuple[tuple[str, str, str], str], dict[str, Any]] = {}
        self.plan_idempotency: dict[tuple[tuple[str, str, str], str], tuple[str, str]] = {}
        self.run_idempotency: dict[tuple[tuple[str, str, str], str, str], tuple[str, str]] = {}
        self.rerun_idempotency: dict[tuple[tuple[str, str, str], str, str], tuple[str, str]] = {}
        self.composition_cache: dict[tuple[tuple[str, str, str], str, str], PipelineStageRun] = {}
        self._serial = 0

    # ---- identity/scope helpers -------------------------------------------------
    def _next(self, prefix: str) -> str:
        self._serial += 1
        return _id(prefix, self._serial)

    @staticmethod
    def _assert_scope(scope: ScopeContext, workspace_id: str, project_id: str) -> None:
        if scope.workspace_id != workspace_id or scope.project_id != project_id:
            raise ScopeViolation("object is outside the resolved Studio scope")

    @staticmethod
    def _require_write(scope: ScopeContext, *, trusted_worker: bool = False) -> None:
        if trusted_worker:
            if scope.role == MembershipRole.WORKER:
                return
            raise ScopeViolation("trusted pipeline worker scope is required")
        if scope.can_write():
            return
        raise ScopeViolation("pipeline write permission is required")

    @staticmethod
    def _coerce_scope(scope: ScopeContext | Mapping[str, Any]) -> ScopeContext:
        return scope if isinstance(scope, ScopeContext) else ScopeContext.model_validate(scope)

    @staticmethod
    def _scope_key_visible(key: Any, scope: ScopeContext) -> bool:
        """Match current and pre-Phase1 keys without reintroducing sessions."""

        if not isinstance(key, tuple):
            return False
        if len(key) == 3:
            principal_id, workspace_id, project_id = key
        elif len(key) == 4:  # legacy process-local projection key
            principal_id, _session_id, workspace_id, project_id = key
        else:
            return False
        if (workspace_id, project_id) != (scope.workspace_id, scope.project_id or ""):
            return False
        return scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} or principal_id == scope.principal_id

    def _lookup_resource(self, mapping: Mapping[Any, Any], scope: ScopeContext, resource_id: str, *, error: type[Exception]) -> Any:
        direct = mapping.get((_scope_key(scope), resource_id))
        if direct is not None:
            return direct
        for key, value in mapping.items():
            if not isinstance(key, tuple) or len(key) != 2 or key[1] != resource_id:
                continue
            if self._scope_key_visible(key[0], scope):
                return value
        raise error(resource_id)

    def _scoped_rows(self, mapping: Mapping[Any, Any], scope: ScopeContext) -> list[Any]:
        rows: list[Any] = []
        for key, value in mapping.items():
            if isinstance(key, tuple) and len(key) == 2 and self._scope_key_visible(key[0], scope):
                rows.append(value)
        return rows

    def _source_key(self, scope: ScopeContext, ref_type: str, ref_id: str) -> tuple[Any, str, str]:
        return (_scope_key(scope), _normalise_ref_type(ref_type), ref_id)

    def _current_checksum(self, scope: ScopeContext, ref_type: str, ref_id: str) -> str:
        canonical = _normalise_ref_type(ref_type)
        direct = self.sources.get((_scope_key(scope), canonical, ref_id))
        if direct is not None:
            return direct
        for key, checksum in self.sources.items():
            if not isinstance(key, tuple) or len(key) != 3 or key[1:] != (canonical, ref_id):
                continue
            if self._scope_key_visible(key[0], scope):
                return checksum
        return _source_digest(scope, canonical, ref_id)

    def _ensure_source(self, scope: ScopeContext, ref_type: str, ref_id: str, checksum: str | None = None) -> PipelineRef:
        canonical = _normalise_ref_type(ref_type)
        _check_opaque(ref_id)
        if not ref_id.startswith(_expected_prefix(canonical)):
            raise ValueError(f"{canonical} source has wrong identifier prefix")
        digest = checksum or self._current_checksum(scope, canonical, ref_id)
        if not _HEX64.fullmatch(digest):
            raise ValueError("source checksum must be SHA-256")
        self.sources[self._source_key(scope, canonical, ref_id)] = digest
        return PipelineRef(ref_type=canonical, ref_id=ref_id, checksum=digest)

    @staticmethod
    def _composition_binding_from_contract(contract: PipelineStageContract) -> dict[str, Any] | None:
        composition_keys = {str(key) for key in contract.bindings if str(key).startswith("composition_")}
        if not composition_keys:
            return None
        if not composition_keys.issubset(_COMPOSITION_BINDING_KEYS):
            raise InvalidPipelineInput("composition binding contains an unsupported field")

        required = {
            "composition_source_type",
            "composition_source_id",
            "composition_source_checksum",
            "composition_weight",
            "composition_mode",
        }
        if not required.issubset(composition_keys):
            raise InvalidPipelineInput("composition binding is incomplete")

        source_type = contract.bindings["composition_source_type"]
        source_id = contract.bindings["composition_source_id"]
        source_checksum = contract.bindings["composition_source_checksum"]
        weight = contract.bindings["composition_weight"]
        mode = contract.bindings["composition_mode"]

        if source_type not in {"asset", "output_version", "pattern_version"}:
            raise InvalidPipelineInput("composition source type is invalid")
        if not isinstance(source_id, str):
            raise InvalidPipelineInput("composition source identifier is invalid")
        expected_prefix = {
            "asset": "ast_",
            "output_version": "outv_",
            "pattern_version": "ptv_",
        }[source_type]
        if not source_id.startswith(expected_prefix):
            raise InvalidPipelineInput("composition source identifier does not match its type")
        if not isinstance(source_checksum, str) or _HEX64.fullmatch(source_checksum) is None:
            raise InvalidPipelineInput("composition source checksum is invalid")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not 0.0 < float(weight) <= 1.0:
            raise InvalidPipelineInput("composition source weight is invalid")
        if mode not in {"keep", "change"}:
            raise InvalidPipelineInput("composition mode is invalid")

        asset_id = contract.bindings.get("composition_asset_id")
        asset_checksum = contract.bindings.get("composition_asset_checksum")
        if (asset_id is None) != (asset_checksum is None):
            raise InvalidPipelineInput("composition backing Asset binding is incomplete")
        if asset_id is not None:
            if not isinstance(asset_id, str) or not asset_id.startswith("ast_"):
                raise InvalidPipelineInput("composition backing Asset identifier is invalid")
            if not isinstance(asset_checksum, str) or _HEX64.fullmatch(asset_checksum) is None:
                raise InvalidPipelineInput("composition backing Asset checksum is invalid")
        if mode == "keep" and asset_id is None:
            raise InvalidPipelineInput("Keep composition requires a canonical backing Asset")
        if source_type == "asset":
            if asset_id is None:
                raise InvalidPipelineInput("Asset composition source requires a backing Asset")
            if source_id != asset_id or source_checksum != asset_checksum:
                raise InvalidPipelineInput("Asset composition source does not match its backing Asset")

        result: dict[str, Any] = {
            "composition_source_type": source_type,
            "composition_source_id": source_id,
            "composition_source_checksum": source_checksum,
            "composition_weight": float(weight),
            "composition_mode": mode,
        }
        if asset_id is not None:
            result["composition_asset_id"] = asset_id
            result["composition_asset_checksum"] = asset_checksum
        return result

    @classmethod
    def _composition_binding_for_plan(cls, plan: PipelinePlan) -> dict[str, Any] | None:
        stage_one = next((stage for stage in plan.stage_contracts if stage.stage_index == 1), None)
        stage_two = next((stage for stage in plan.stage_contracts if stage.stage_index == 2), None)
        if stage_one is None or stage_two is None:
            raise InvalidPipelineInput("pipeline composition stages are unavailable")
        first = cls._composition_binding_from_contract(stage_one)
        second = cls._composition_binding_from_contract(stage_two)
        if first != second:
            raise InvalidPipelineInput("pipeline composition bindings are inconsistent")
        return first

    @staticmethod
    def _composition_refs(binding: Mapping[str, Any] | None) -> tuple[PipelineRef, ...]:
        if binding is None:
            return ()
        ref_type = {
            "asset": "asset",
            "output_version": "output",
            "pattern_version": "pattern",
        }[str(binding["composition_source_type"])]
        source = PipelineRef(
            ref_type=ref_type,
            ref_id=str(binding["composition_source_id"]),
            checksum=str(binding["composition_source_checksum"]),
            role="composition_source",
        )
        refs: list[PipelineRef] = [source]
        asset_id = binding.get("composition_asset_id")
        asset_checksum = binding.get("composition_asset_checksum")
        if asset_id is not None and asset_checksum is not None:
            asset = PipelineRef(
                ref_type="asset",
                ref_id=str(asset_id),
                checksum=str(asset_checksum),
                role="composition_asset",
            )
            if (asset.ref_type, asset.ref_id, asset.checksum) != (
                source.ref_type,
                source.ref_id,
                source.checksum,
            ):
                refs.append(asset)
        return tuple(refs)

    async def _resolve_composition_binding(
        self,
        scope: ScopeContext,
        source: PipelineCompositionSource,
    ) -> dict[str, Any]:
        resolver = self.composition_source_resolver
        if resolver is None:
            raise InvalidPipelineInput("composition source resolver is unavailable")
        resolved = resolver(scope, source.source_type, source.source_id)
        if hasattr(resolved, "__await__"):
            resolved = await resolved
        if not isinstance(resolved, Mapping):
            raise InvalidPipelineInput("composition source resolver returned an invalid result")

        source_value = resolved.get("source_ref")
        if source_value is None:
            raise InvalidPipelineInput("composition source resolver returned no source")
        canonical_source = (
            source_value
            if isinstance(source_value, PipelineRef)
            else PipelineRef.model_validate(source_value)
        )
        expected_ref_type = {
            "asset": "asset",
            "output_version": "output",
            "pattern_version": "pattern",
        }[source.source_type]
        if canonical_source.ref_type != expected_ref_type or canonical_source.ref_id != source.source_id:
            raise InvalidPipelineInput("composition source resolver returned a different source")
        if source.source_type == "output_version" and not canonical_source.ref_id.startswith("outv_"):
            raise InvalidPipelineInput("composition output source must be an OutputVersion")

        raw_asset = resolved.get("resolved_asset_ref")
        resolved_asset: PipelineRef | None = None
        if raw_asset is not None:
            resolved_asset = raw_asset if isinstance(raw_asset, PipelineRef) else PipelineRef.model_validate(raw_asset)
            if resolved_asset.ref_type != "asset":
                raise InvalidPipelineInput("composition backing media must be an Asset")

        if source.source_type == "asset":
            if resolved_asset is None:
                raise InvalidPipelineInput("Asset composition source requires a canonical backing Asset")
            if (
                canonical_source.ref_id != resolved_asset.ref_id
                or canonical_source.checksum != resolved_asset.checksum
            ):
                raise InvalidPipelineInput("Asset composition source does not match its backing Asset")
        if source.mode == "keep" and resolved_asset is None:
            raise InvalidPipelineInput("Keep composition requires a canonical backing Asset")

        binding: dict[str, Any] = {
            "composition_source_type": source.source_type,
            "composition_source_id": canonical_source.ref_id,
            "composition_source_checksum": canonical_source.checksum,
            "composition_weight": float(source.weight),
            "composition_mode": source.mode,
        }
        if resolved_asset is not None:
            binding["composition_asset_id"] = resolved_asset.ref_id
            binding["composition_asset_checksum"] = resolved_asset.checksum
        return binding

    async def _assert_composition_current(self, scope: ScopeContext, plan: PipelinePlan) -> None:
        binding = self._composition_binding_for_plan(plan)
        if binding is None:
            return
        source = PipelineCompositionSource(
            source_type=str(binding["composition_source_type"]),
            source_id=str(binding["composition_source_id"]),
            weight=float(binding["composition_weight"]),
            mode=str(binding["composition_mode"]),
        )
        try:
            current = await self._resolve_composition_binding(scope, source)
        except (PipelineNotFound, ScopeViolation, InvalidPipelineInput, ValueError) as exc:
            raise StaleInputError("composition source is no longer current") from exc
        if current != binding:
            raise StaleInputError("composition source checksum or backing Asset changed")

    # ---- REUSE-02 style binding -----------------------------------------------
    @staticmethod
    def _style_binding_from_contract(contract: PipelineStageContract) -> dict[str, Any] | None:
        """Validate/extract the server-owned style fields on a stage contract."""

        style_keys = {str(key) for key in contract.bindings if str(key).startswith("style_")}
        if not style_keys:
            return None
        if not style_keys.issubset(_STYLE_BINDING_KEYS):
            raise InvalidPipelineInput("style binding contains an unsupported field")
        if not _STYLE_BINDING_KEYS.intersection(style_keys):
            return None
        required = {
            "style_source_type",
            "style_source_id",
            "style_source_checksum",
            "style_weight",
            "style_mode",
        }
        if not required.issubset(style_keys):
            raise InvalidPipelineInput("style binding is incomplete")
        try:
            binding = PipelineStyleBinding.model_validate(
                {
                    key: contract.bindings[key]
                    for key in style_keys
                    if key in _STYLE_BINDING_KEYS
                }
            )
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("style binding is invalid") from exc
        return binding.model_dump(mode="json")

    @classmethod
    def _style_binding_for_plan(cls, plan: PipelinePlan) -> PipelineStyleBinding | None:
        """Return the immutable plan pin and reject stage-level forgeries."""

        binding = plan.style_binding
        stage_bindings = [
            cls._style_binding_from_contract(stage)
            for stage in plan.stage_contracts
            if any(str(key).startswith("style_") for key in stage.bindings)
        ]
        if binding is None:
            if stage_bindings:
                raise InvalidPipelineInput("style stage binding requires a server-owned plan binding")
            return None
        canonical = binding.model_dump(mode="json")
        if stage_bindings and any(item != canonical for item in stage_bindings):
            raise InvalidPipelineInput("style stage binding does not match the plan pin")
        return binding

    @staticmethod
    def _style_refs(binding: PipelineStyleBinding | None) -> tuple[PipelineRef, ...]:
        """Project a style pin into typed references for named stage inputs."""

        if binding is None:
            return ()
        ref_type = {
            "asset": "asset",
            "output_version": "output",
            "pattern_version": "pattern",
        }[binding.style_source_type]
        source = PipelineRef(
            ref_type=ref_type,
            ref_id=binding.style_source_id,
            checksum=binding.style_source_checksum,
            role="style_source",
        )
        refs: list[PipelineRef] = [source]
        if binding.style_asset_id is not None and binding.style_asset_checksum is not None:
            asset = PipelineRef(
                ref_type="asset",
                ref_id=binding.style_asset_id,
                checksum=binding.style_asset_checksum,
                role="style_asset",
            )
            if (asset.ref_id, asset.checksum) != (source.ref_id, source.checksum):
                refs.append(asset)
        return tuple(refs)

    @staticmethod
    def _style_stage_bindings(binding: PipelineStyleBinding | None) -> dict[str, Any]:
        return {} if binding is None else binding.model_dump(mode="json")

    @classmethod
    def _stage_contract_with_style(
        cls,
        contract: PipelineStageContract,
        binding: PipelineStyleBinding | None,
    ) -> PipelineStageContract:
        """Attach a server-owned style pin to the effective stage contract."""

        if binding is None:
            return contract
        updates = cls._style_stage_bindings(binding)
        return contract.model_copy(update={"bindings": {**contract.bindings, **updates}})

    @staticmethod
    def _validate_resolver_scope(scope: ScopeContext, resolved: Mapping[str, Any]) -> None:
        """Reject resolver payloads that explicitly claim another scope."""

        for key, expected in (("workspace_id", scope.workspace_id), ("project_id", scope.project_id or "")):
            if key in resolved and resolved.get(key) is not None and str(resolved.get(key)) != expected:
                raise ScopeViolation("style source is outside the current scope")
        metadata = resolved.get("metadata")
        if isinstance(metadata, Mapping):
            for key, expected in (("workspace_id", scope.workspace_id), ("project_id", scope.project_id or "")):
                if key in metadata and metadata.get(key) is not None and str(metadata.get(key)) != expected:
                    raise ScopeViolation("style source metadata is outside the current scope")

    @staticmethod
    def _validate_resolver_readiness(resolved: Mapping[str, Any], *, label: str) -> None:
        """Honor explicit readiness/immutability markers from a source adapter."""

        for key in ("ready", "source_ready", "asset_ready"):
            if key in resolved and resolved.get(key) is False:
                raise InvalidPipelineInput(f"{label} is not ready")
        for key in ("immutable", "source_immutable", "asset_immutable"):
            if key in resolved and resolved.get(key) is False:
                raise InvalidPipelineInput(f"{label} is mutable")
        # A status field is optional for the small fake resolver.  When an
        # adapter supplies one, only known non-terminal/quarantined states are
        # accepted as a ready immutable source.
        status = resolved.get("state", resolved.get("source_state"))
        if status is not None and str(status).lower() in {"uploading", "quarantined", "trashed", "deleted"}:
            raise InvalidPipelineInput(f"{label} is not ready")

    async def _resolve_style_binding(
        self,
        scope: ScopeContext,
        source: PipelineStyleSource,
    ) -> PipelineStyleBinding:
        """Resolve an untrusted style intent to a checksum-pinned binding."""

        resolver = self.style_source_resolver or self.composition_source_resolver
        if resolver is None:
            raise InvalidPipelineInput("style source resolver is unavailable")
        try:
            resolved = resolver(scope, source.source_type, source.source_id)
        except TypeError:
            # A few test/server adapters expose a single typed argument.  The
            # fallback is narrow and still validates the returned mapping.
            resolved = resolver(scope, source)
        if hasattr(resolved, "__await__"):
            resolved = await resolved
        if not isinstance(resolved, Mapping):
            raise InvalidPipelineInput("style source resolver returned an invalid result")
        self._validate_resolver_scope(scope, resolved)

        source_value = resolved.get("source_ref") or resolved.get("style_source_ref")
        if source_value is None:
            raise InvalidPipelineInput("style source resolver returned no source")
        if isinstance(source_value, PipelineRef):
            canonical_source = source_value
        else:
            try:
                canonical_source = PipelineRef.model_validate(source_value)
            except (TypeError, ValueError) as exc:
                raise InvalidPipelineInput("style source resolver returned an invalid source") from exc
        expected_ref_type = {
            "asset": "asset",
            "output_version": "output",
            "pattern_version": "pattern",
        }[source.source_type]
        if canonical_source.ref_type != expected_ref_type or canonical_source.ref_id != source.source_id:
            raise InvalidPipelineInput("style source resolver returned a different source")
        self._validate_resolver_readiness(resolved, label="style source")

        raw_asset = (
            resolved.get("resolved_asset_ref")
            or resolved.get("style_asset_ref")
            or resolved.get("backing_asset_ref")
        )
        resolved_asset: PipelineRef | None = None
        if raw_asset is not None:
            try:
                resolved_asset = raw_asset if isinstance(raw_asset, PipelineRef) else PipelineRef.model_validate(raw_asset)
            except (TypeError, ValueError) as exc:
                raise InvalidPipelineInput("style backing Asset is invalid") from exc
            if resolved_asset.ref_type != "asset":
                raise InvalidPipelineInput("style backing media must be an Asset")
            self._validate_resolver_readiness(
                resolved.get("asset") if isinstance(resolved.get("asset"), Mapping) else resolved,
                label="style backing Asset",
            )

        if source.source_type == "asset":
            if resolved_asset is None:
                raise InvalidPipelineInput("Asset style source requires a canonical backing Asset")
            if canonical_source.ref_id != resolved_asset.ref_id or canonical_source.checksum != resolved_asset.checksum:
                raise InvalidPipelineInput("Asset style source does not match its backing Asset")
        elif source.source_type == "output_version":
            if resolved_asset is None:
                raise InvalidPipelineInput("OutputVersion style source requires a canonical backing Asset")

        binding_payload: dict[str, Any] = {
            "style_source_type": source.source_type,
            "style_source_id": canonical_source.ref_id,
            "style_source_checksum": canonical_source.checksum,
            "style_weight": float(source.weight),
            "style_mode": source.mode,
        }
        if resolved_asset is not None:
            binding_payload["style_asset_id"] = resolved_asset.ref_id
            binding_payload["style_asset_checksum"] = resolved_asset.checksum
        try:
            return PipelineStyleBinding.model_validate(binding_payload)
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("resolved style binding is invalid") from exc

    async def _assert_style_current(self, scope: ScopeContext, plan: PipelinePlan) -> None:
        """Re-resolve the style source immediately before side effects."""

        binding = self._style_binding_for_plan(plan)
        if binding is None:
            return
        source = PipelineStyleSource(
            source_type=binding.style_source_type,
            source_id=binding.style_source_id,
            weight=binding.style_weight,
            mode=binding.style_mode,
        )
        try:
            current = await self._resolve_style_binding(scope, source)
        except (PipelineNotFound, ScopeViolation, InvalidPipelineInput, ValueError) as exc:
            raise StaleInputError("style source is no longer current") from exc
        if current != binding:
            raise StaleInputError("style source checksum or backing Asset changed")

    # ---- REUSE-03 identity binding ---------------------------------------------
    @staticmethod
    def _identity_binding_from_contract(contract: PipelineStageContract) -> dict[str, Any] | None:
        """Extract a nested server-owned identity binding from a stage.

        Identity fields are deliberately nested because ``source_type`` is a
        generic semantic key used by several binding families.  A stage-level
        browser payload cannot become authoritative merely by placing a
        checksum-shaped value in ``bindings``.
        """

        if "identity_binding" not in contract.bindings:
            # Reject identity-looking top-level aliases rather than silently
            # accepting a forged stage contract.
            if any(str(key).startswith("identity_") for key in contract.bindings):
                raise InvalidPipelineInput("identity binding must be nested and server-owned")
            return None
        raw = contract.bindings.get("identity_binding")
        if not isinstance(raw, Mapping):
            raise InvalidPipelineInput("identity binding is invalid")
        if not set(raw).issubset(_IDENTITY_BINDING_KEYS):
            raise InvalidPipelineInput("identity binding contains an unsupported field")
        try:
            binding = PipelineIdentityBinding.model_validate(raw)
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("identity binding is invalid") from exc
        return binding.model_dump(mode="json")

    @classmethod
    def _identity_binding_for_run(cls, run: PipelineRun) -> PipelineIdentityBinding | None:
        binding = run.identity_binding
        if binding is None:
            return None
        if run.identity_source is None or run.identity_source.source_id != binding.identity_version_id:
            raise InvalidPipelineInput("run identity source and binding are inconsistent")
        if run.identity_ref != binding.identity_ref:
            raise InvalidPipelineInput("run identity_ref is not derived from identity binding")
        return binding

    @classmethod
    def _identity_stage_bindings(cls, binding: PipelineIdentityBinding | None) -> dict[str, Any]:
        return {} if binding is None else {"identity_binding": binding.model_dump(mode="json")}

    @classmethod
    def _stage_contract_with_identity(
        cls,
        contract: PipelineStageContract,
        binding: PipelineIdentityBinding | None,
    ) -> PipelineStageContract:
        if binding is None:
            return contract
        updates = cls._identity_stage_bindings(binding)
        return contract.model_copy(update={"bindings": {**contract.bindings, **updates}})

    @classmethod
    def _stage_contract_with_graph_binding(
        cls,
        contract: PipelineStageContract,
    ) -> PipelineStageContract:
        """Attach the immutable server-owned graph transform pin.

        Plans are allowed to describe semantic named inputs, but the graph
        topology transform is worker-owned.  Reject a caller-supplied pin and
        materialise one deterministic version/hash on every Stage snapshot.
        """

        if "graph_binding" in contract.bindings:
            raise InvalidPipelineInput("pipeline graph binding is server-owned")
        graph_binding = {
            "transform_version": PIPELINE_GRAPH_TRANSFORM_VERSION,
            "expected_template_hash": _pipeline_graph_binding_hash(contract),
        }
        return contract.model_copy(
            update={"bindings": {**contract.bindings, "graph_binding": graph_binding}}
        )

    @staticmethod
    def _identity_refs(binding: PipelineIdentityBinding | None) -> tuple[PipelineRef, ...]:
        """Project an identity binding into the Stage-2 named input refs."""

        if binding is None:
            return ()
        return (
            binding.identity_ref,
            *binding.backing_asset_refs,
        )

    @staticmethod
    def _identity_source_from_value(value: PipelineIdentitySource | Mapping[str, Any]) -> PipelineIdentitySource:
        if isinstance(value, PipelineIdentitySource):
            return value
        try:
            return PipelineIdentitySource.model_validate(value)
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("identity source is invalid") from exc

    @staticmethod
    def _identity_asset_values(raw_assets: Any) -> list[Any]:
        if raw_assets is None:
            return []
        if isinstance(raw_assets, Mapping):
            # Adapters may provide ``{asset_id: checksum}`` for a compact
            # resolver response.  A single typed asset object remains a single
            # item rather than a map of its fields.
            if "asset_id" in raw_assets or "id" in raw_assets:
                return [raw_assets]
            return [{"asset_id": key, "checksum": value} for key, value in raw_assets.items()]
        if isinstance(raw_assets, (list, tuple, set)):
            return list(raw_assets)
        return [raw_assets]

    async def _resolve_identity_binding(
        self,
        scope: ScopeContext,
        source: PipelineIdentitySource,
    ) -> PipelineIdentityBinding:
        """Resolve an identity intent to a scoped immutable binding.

        The resolver is the authority for publication and Asset readiness.  A
        small in-memory registry is supported for fake tests; PostgreSQL
        overrides the resolver with Core table predicates below.
        """

        resolver = self.identity_source_resolver
        if resolver is None:
            value = self.identity_sources.get((_scope_key(scope), source.source_id))
            if value is None:
                raise InvalidPipelineInput("identity source resolver is unavailable")
            resolved: Any = value
        else:
            try:
                resolved = resolver(scope, source.source_type, source.source_id)
            except TypeError:
                resolved = resolver(scope, source)
            if hasattr(resolved, "__await__"):
                resolved = await resolved
        if isinstance(resolved, PipelineIdentityBinding):
            if (
                resolved.identity_version_id != source.source_id
                or resolved.workspace_id != scope.workspace_id
                or resolved.project_id != (scope.project_id or "")
            ):
                raise ScopeViolation("identity source is outside the current scope")
            return resolved
        if not isinstance(resolved, Mapping):
            raise InvalidPipelineInput("identity source resolver returned an invalid result")
        self._validate_resolver_scope(scope, resolved)

        # Resolver adapters may return a typed identity object beside the
        # source ref, or the compact source fields directly.
        identity_value = resolved.get("identity_version")
        if isinstance(identity_value, BaseModel):
            identity_data: dict[str, Any] = identity_value.model_dump(mode="json")
        elif isinstance(identity_value, Mapping):
            identity_data = dict(identity_value)
        else:
            identity_data = {}

        for container in (resolved, identity_data):
            for key in ("ready", "identity_ready"):
                if key in container and container.get(key) is False:
                    raise InvalidPipelineInput("identity version is not ready")
            for key in ("immutable", "identity_immutable"):
                if key in container and container.get(key) is False:
                    raise InvalidPipelineInput("identity version is mutable")
            status = container.get("status", container.get("identity_status"))
            if status is not None and str(status).lower() != "published":
                raise InvalidPipelineInput("identity version is not published")
            pack_status = container.get("pack_status")
            if pack_status is not None and str(pack_status).lower() != "published":
                raise InvalidPipelineInput("identity pack is not published")
            if str(container.get("pack_state", "")).lower() == "archived":
                raise InvalidPipelineInput("identity pack is archived")

        source_value = (
            resolved.get("identity_source_ref")
            or resolved.get("source_ref")
            or resolved.get("identity_version_ref")
        )
        if source_value is None:
            identity_id = identity_data.get("version_id") or resolved.get("identity_version_id") or source.source_id
            identity_checksum = identity_data.get("checksum") or resolved.get("identity_version_checksum")
            if identity_checksum is None:
                # A resolver may expose a source registry checksum while
                # keeping the response compact.
                identity_checksum = self._current_checksum(scope, "identity", str(identity_id))
            source_value = {"ref_type": "identity", "ref_id": identity_id, "checksum": identity_checksum}
        try:
            canonical_source = source_value if isinstance(source_value, PipelineRef) else PipelineRef.model_validate(source_value)
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("identity source resolver returned an invalid source") from exc
        if canonical_source.ref_type != "identity" or canonical_source.ref_id != source.source_id:
            raise InvalidPipelineInput("identity source resolver returned a different source")

        raw_assets = resolved.get("backing_assets")
        if raw_assets is None:
            raw_assets = resolved.get("identity_backing_assets")
        if raw_assets is None:
            # Derive only approved references.  Rejected references are
            # editorial history and should not make a published binding
            # unusable when their old Asset is removed.
            refs = identity_data.get("references") or resolved.get("references") or ()
            derived: list[dict[str, Any]] = []
            for item in refs:
                if isinstance(item, BaseModel):
                    item = item.model_dump(mode="json")
                if not isinstance(item, Mapping):
                    continue
                if item.get("approved", True) is False or item.get("rejected", False) is True:
                    continue
                if item.get("asset_id"):
                    # Identity reference roles (face/body/style/etc.) all
                    # consume the reference-image slot at the provider
                    # boundary.  Keep the semantic distinction explicit only
                    # for mask/LoRA assets, which must never be blended as a
                    # reference image by accident.
                    derived.append(
                        {
                            "asset_id": item["asset_id"],
                            "checksum": item.get("checksum") or item.get("asset_checksum"),
                            "role": "reference",
                            "source_role": item.get("role") or item.get("source_role"),
                        }
                    )
                if item.get("mask_asset_id"):
                    derived.append(
                        {
                            "asset_id": item["mask_asset_id"],
                            "checksum": item.get("mask_checksum"),
                            "role": "mask",
                            "source_role": "mask",
                        }
                    )
            lora_id = identity_data.get("lora_asset_id") or resolved.get("lora_asset_id")
            if lora_id:
                derived.append(
                    {
                        "asset_id": lora_id,
                        "checksum": resolved.get("lora_asset_checksum"),
                        "role": "lora",
                        "source_role": "lora",
                    }
                )
            raw_assets = derived

        assets: dict[str, PipelineIdentityAssetBinding] = {}
        for raw in self._identity_asset_values(raw_assets):
            if isinstance(raw, PipelineIdentityAssetBinding):
                item = raw
            else:
                if isinstance(raw, PipelineRef):
                    role = str(raw.role or "")
                    raw = {
                        "asset_id": raw.ref_id,
                        "checksum": raw.checksum,
                        "role": role.removeprefix("identity_") or "reference",
                        "source_role": None,
                    }
                elif isinstance(raw, BaseModel):
                    raw = raw.model_dump(mode="json")
                if not isinstance(raw, Mapping):
                    raise InvalidPipelineInput("identity backing Asset is invalid")
                asset_id = raw.get("asset_id") or raw.get("id")
                asset_checksum = raw.get("checksum") or raw.get("asset_checksum")
                asset_role = str(raw.get("role") or raw.get("asset_role") or "reference").lower()
                if asset_role == "identity_asset":
                    asset_role = "reference"
                if asset_role not in {"reference", "mask", "lora"}:
                    raise InvalidPipelineInput("identity backing Asset role is invalid")
                source_role_raw = raw.get("source_role")
                try:
                    source_role = (
                        source_role_raw
                        if isinstance(source_role_raw, IdentityReferenceRole)
                        else IdentityReferenceRole(str(source_role_raw))
                    ) if source_role_raw is not None else None
                except (TypeError, ValueError) as exc:
                    raise InvalidPipelineInput("identity backing Asset source role is invalid") from exc
                if asset_checksum is None:
                    try:
                        asset_checksum = self._current_checksum(scope, "asset", str(asset_id))
                    except (PipelineNotFound, StaleInputError) as exc:
                        raise InvalidPipelineInput("identity backing Asset checksum is unavailable") from exc
                try:
                    item = PipelineIdentityAssetBinding(
                        asset_id=str(asset_id),
                        checksum=str(asset_checksum),
                        role=asset_role,
                        source_role=source_role,
                    )
                except (TypeError, ValueError) as exc:
                    raise InvalidPipelineInput("identity backing Asset is invalid") from exc
                self._validate_resolver_scope(scope, raw)
                for key in ("ready", "asset_ready"):
                    if key in raw and raw.get(key) is False:
                        raise InvalidPipelineInput("identity backing Asset is not ready")
                if raw.get("state") is not None and str(raw.get("state")).lower() != "ready":
                    raise InvalidPipelineInput("identity backing Asset is not ready")
            previous = assets.get(item.asset_id)
            if previous is not None and previous != item:
                raise InvalidPipelineInput("identity backing Asset role is ambiguous")
            assets[item.asset_id] = item
        if not assets:
            raise InvalidPipelineInput("published identity has no approved backing Assets")

        workspace_id = str(resolved.get("workspace_id") or identity_data.get("workspace_id") or scope.workspace_id)
        project_id = str(resolved.get("project_id") or identity_data.get("project_id") or scope.project_id or "")
        if (workspace_id, project_id) != (scope.workspace_id, scope.project_id or ""):
            raise ScopeViolation("identity source is outside the current scope")
        try:
            return PipelineIdentityBinding(
                source_type="identity_version",
                identity_version_id=canonical_source.ref_id,
                identity_version_checksum=canonical_source.checksum,
                backing_assets=tuple(sorted(assets.values(), key=lambda item: (item.asset_id, item.checksum))),
                workspace_id=workspace_id,
                project_id=project_id,
                ready=True,
            )
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("resolved identity binding is invalid") from exc

    async def _assert_identity_current(
        self,
        scope: ScopeContext,
        value: PipelineRun | PipelineIdentityBinding | PipelineRef,
    ) -> None:
        """Re-resolve identity immediately before Stage-2 side effects."""

        if isinstance(value, PipelineRun):
            binding = self._identity_binding_for_run(value)
            if binding is not None:
                source = value.identity_source or PipelineIdentitySource(source_id=binding.identity_version_id)
                try:
                    current = await self._resolve_identity_binding(scope, source)
                except (PipelineNotFound, ScopeViolation, InvalidPipelineInput, ValueError) as exc:
                    raise StaleInputError("identity source is no longer current") from exc
                if current != binding:
                    raise StaleInputError("identity version checksum or backing Asset changed")
                return
            ref = value.identity_ref
        elif isinstance(value, PipelineIdentityBinding):
            source = PipelineIdentitySource(source_id=value.identity_version_id)
            try:
                current = await self._resolve_identity_binding(scope, source)
            except (PipelineNotFound, ScopeViolation, InvalidPipelineInput, ValueError) as exc:
                raise StaleInputError("identity source is no longer current") from exc
            if current != value:
                raise StaleInputError("identity version checksum or backing Asset changed")
            return
        else:
            ref = value
        if ref is None:
            raise StaleInputError("identity reference is missing")
        current_checksum = self._current_checksum(scope, "identity", ref.ref_id)
        if current_checksum != ref.checksum:
            raise StaleInputError("identity checksum is stale")

    # ---- source/CAS registration -------------------------------------------------
    async def register_source(
        self,
        scope: ScopeContext | Mapping[str, Any],
        ref_type: str,
        ref_id: str,
        checksum: str | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> PipelineRef:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        ref = self._ensure_source(scope, ref_type, ref_id, checksum)
        if ref.ref_type == "asset":
            cas = CasAssetRef(
                asset_id=ref.ref_id,
                checksum=ref.checksum,
                storage_key=f"cas/{ref.checksum}",
                kind="source",
                metadata=dict(metadata or {}),
            )
            self.assets[(_scope_key(scope), ref.ref_id)] = cas
        return ref

    async def register_asset(
        self,
        scope: ScopeContext | Mapping[str, Any],
        asset_id: str,
        checksum: str | None = None,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> CasAssetRef:
        self._require_write(self._coerce_scope(scope))
        ref = await self.register_source(scope, "asset", asset_id, checksum, metadata=metadata)
        return self.assets[(_scope_key(self._coerce_scope(scope)), asset_id)]

    async def update_source_checksum(
        self,
        scope: ScopeContext | Mapping[str, Any],
        ref_type: str,
        ref_id: str,
        checksum: str,
    ) -> PipelineRef:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        return await self.register_source(scope, ref_type, ref_id, checksum)

    async def register_identity_version(
        self,
        scope: ScopeContext | Mapping[str, Any],
        identity_version_id: str,
        checksum: str,
        *,
        backing_assets: Iterable[Mapping[str, Any] | PipelineIdentityAssetBinding | PipelineRef] = (),
        status: str = "published",
        immutable: bool = True,
        pack_status: str = "published",
        lora_asset_id: str | None = None,
    ) -> PipelineIdentityBinding:
        """Register a compact canonical identity row for fake/local tests.

        Production callers use :class:`PostgresPipelineStore` and Core tables;
        this helper merely gives the in-memory store an explicit resolver
        surface instead of accepting a checksum-only browser assertion.
        """

        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj)
        identity_id = _check_opaque(identity_version_id, "idv_")
        source_ref = PipelineRef(ref_type="identity", ref_id=identity_id, checksum=checksum)
        values: list[dict[str, Any]] = []
        for value in backing_assets:
            if isinstance(value, PipelineIdentityAssetBinding):
                values.append(value.model_dump(mode="json"))
            elif isinstance(value, PipelineRef):
                transport_role = str(value.role or "").removeprefix("identity_") or "reference"
                values.append(
                    {
                        "asset_id": value.ref_id,
                        "checksum": value.checksum,
                        "role": transport_role,
                    }
                )
            else:
                values.append(dict(value))
        if lora_asset_id:
            values.append({"asset_id": lora_asset_id, "role": "lora", "source_role": "lora"})
        payload: dict[str, Any] = {
            "source_ref": source_ref.model_dump(mode="json"),
            "identity_version_id": identity_id,
            "identity_version_checksum": checksum,
            "backing_assets": values,
            "workspace_id": scope_obj.workspace_id,
            "project_id": scope_obj.project_id or "",
            "status": status,
            "immutable": immutable,
            "pack_status": pack_status,
        }
        self.identity_sources[(_scope_key(scope_obj), identity_id)] = payload
        self._ensure_source(scope_obj, "identity", identity_id, checksum)
        for item in values:
            asset_id = str(item.get("asset_id") or item.get("id") or "")
            asset_checksum = item.get("checksum") or item.get("asset_checksum")
            if asset_id and asset_checksum:
                self._ensure_source(scope_obj, "asset", asset_id, str(asset_checksum))
        return await self._resolve_identity_binding(
            scope_obj,
            PipelineIdentitySource(source_id=identity_id, mode="change"),
        )

    # Alias used by a few fake adapters that model Core's terminology.
    register_identity_source = register_identity_version

    # ---- plan/run creation -------------------------------------------------------
    def _build_plan(
        self,
        scope: ScopeContext,
        payload: PipelinePlan | Mapping[str, Any] | None,
        idempotency_key: str | None,
    ) -> PipelinePlan:
        if isinstance(payload, PipelinePlan):
            self._assert_scope(scope, payload.workspace_id, payload.project_id)
            # A typed server snapshot may be replayed by a trusted caller,
            # but a browser-created stage binding must never be accepted as a
            # source of truth.  Validate the optional pin and reject any
            # forged style fields embedded in stage contracts.
            self._style_binding_for_plan(payload)
            composition = self._composition_binding_for_plan(payload)
            if payload.style_binding is not None and composition is not None and composition.get("composition_mode") == "keep":
                raise InvalidPipelineInput("composition Keep cannot be combined with a style source")
            return payload
        body = dict(payload or {})
        # Do not silently ignore an unsafe extension field.  In particular a
        # caller must not smuggle a raw ComfyUI graph/path alongside a valid
        # named stage contract.
        _scan_safe(body)
        pattern_ref_value = body.get("pattern_ref")
        if pattern_ref_value is None:
            pattern_id = body.get("pattern_version_id") or body.get("pattern_id")
            if not pattern_id:
                raise ValueError("pattern_ref or pattern_version_id is required")
            pattern_ref_value = self._ensure_source(scope, "pattern", pattern_id)
        elif not isinstance(pattern_ref_value, PipelineRef):
            pattern_ref_value = PipelineRef.model_validate(pattern_ref_value)
        current = self._current_checksum(scope, "pattern", pattern_ref_value.ref_id)
        if pattern_ref_value.checksum != current:
            # Explicit refs are immutable snapshots; do not silently rewrite a
            # caller's stale checksum.
            raise StaleInputError("pattern checksum is stale")
        style_binding_value = body.get("style_binding")
        if style_binding_value is not None and not isinstance(style_binding_value, PipelineStyleBinding):
            raise InvalidPipelineInput("style binding is server-owned")
        style_binding = style_binding_value
        stages_value = body.get("stage_contracts")
        stages = tuple(default_stage_contracts() if stages_value is None else (PipelineStageContract.model_validate(x) for x in stages_value))
        requested_idem = idempotency_key or body.get("idempotency_key")
        # Reconstructing a request with the same idempotency key must produce
        # the same server identifier before body-digest comparison.  Without
        # this lookup a second ``create_pipeline`` call would allocate a new
        # ``pip_`` ID and be mistaken for a conflict.
        prior_plan = self.plan_idempotency.get((_scope_key(scope), requested_idem)) if requested_idem else None
        plan_id = body.get("pipeline_id") or (prior_plan[0] if prior_plan else self._next("pip"))
        idem = requested_idem or f"plan-{plan_id}-0001"
        name = body.get("name", "Three-stage Generation Pipeline")
        plan_body: dict[str, Any] = {
            "pipeline_id": plan_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "pattern_ref": pattern_ref_value.model_dump(mode="json"),
            "stage_contracts": [stage.model_dump(mode="json") for stage in stages],
            "name": name,
        }
        if style_binding is not None:
            plan_body["style_binding"] = style_binding.model_dump(mode="json")
        checksum = _digest(plan_body)
        return PipelinePlan(
            pipeline_id=plan_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            pattern_ref=pattern_ref_value,
            style_binding=style_binding,
            stage_contracts=stages,
            idempotency_key=idem,
            plan_checksum=checksum,
            name=name,
        )

    async def create_pipeline(
        self,
        scope: ScopeContext | Mapping[str, Any],
        payload: PipelinePlan | Mapping[str, Any] | None = None,
        *,
        idempotency_key: str | None = None,
    ) -> PipelinePlan:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        if isinstance(payload, PipelinePlan):
            plan = self._build_plan(scope, payload, idempotency_key)
        else:
            body = dict(payload or {})
            raw_source = body.pop("composition_source", None)
            raw_style_source = body.pop("style_source", None)
            if "style_binding" in body:
                # ``style_binding`` is a response/persistence field.  A
                # browser request may not provide a checksum or stage-level
                # binding and have it treated as canonical.
                raise InvalidPipelineInput("style binding is server-owned")
            stages_value = body.get("stage_contracts")
            stages = tuple(
                default_stage_contracts()
                if stages_value is None
                else (PipelineStageContract.model_validate(item) for item in stages_value)
            )
            if any(
                any(
                    str(key).startswith("composition_") or str(key).startswith("style_")
                    for key in stage.bindings
                )
                for stage in stages
            ):
                raise InvalidPipelineInput("composition/style binding is server-owned")
            composition_source: PipelineCompositionSource | None = None
            if raw_source is not None:
                composition_source = (
                    raw_source
                    if isinstance(raw_source, PipelineCompositionSource)
                    else PipelineCompositionSource.model_validate(raw_source)
                )
                if composition_source.mode == "keep" and raw_style_source is not None:
                    # Do not call either resolver on this contradictory
                    # request; validation must be side-effect free.
                    raise InvalidPipelineInput("composition Keep cannot be combined with a style source")
                binding = await self._resolve_composition_binding(scope, composition_source)
                stages = tuple(
                    stage.model_copy(
                        update={"bindings": {**stage.bindings, **binding}}
                    )
                    if stage.stage_index in {1, 2}
                    else stage
                    for stage in stages
                )
                body["stage_contracts"] = [stage.model_dump(mode="json") for stage in stages]
            if raw_style_source is not None:
                style_source = (
                    raw_style_source
                    if isinstance(raw_style_source, PipelineStyleSource)
                    else PipelineStyleSource.model_validate(raw_style_source)
                )
                style_binding = await self._resolve_style_binding(scope, style_source)
                style_fields = style_binding.model_dump(mode="json")
                stages = tuple(
                    stage.model_copy(update={"bindings": {**stage.bindings, **style_fields}})
                    if style_binding.style_mode == "change" or stage.stage_index == 1
                    else stage
                    for stage in stages
                )
                body["stage_contracts"] = [stage.model_dump(mode="json") for stage in stages]
                body["style_binding"] = style_binding
            plan = self._build_plan(scope, body, idempotency_key)
        key = (_scope_key(scope), plan.idempotency_key)
        digest = plan.plan_checksum
        previous = self.plan_idempotency.get(key)
        if previous:
            if previous[1] != digest:
                raise IdempotencyConflict("pipeline idempotency key was reused with a different body")
            return self.plans[(_scope_key(scope), previous[0])]
        existing = self.plans.get((_scope_key(scope), plan.pipeline_id))
        if existing and existing.plan_checksum != digest:
            raise IdempotencyConflict("pipeline identifier already exists with a different body")
        self.plans[(_scope_key(scope), plan.pipeline_id)] = plan
        self.plan_idempotency[key] = (plan.pipeline_id, digest)
        return plan

    async def get_pipeline(self, scope: ScopeContext | Mapping[str, Any], pipeline_id: str) -> PipelinePlan:
        scope = self._coerce_scope(scope)
        return self._lookup_resource(self.plans, scope, pipeline_id, error=PipelineNotFound)

    async def create_run(
        self,
        scope: ScopeContext | Mapping[str, Any],
        pipeline_id: str,
        *,
        identity_source: PipelineIdentitySource | Mapping[str, Any] | None = None,
        identity_version_id: str | None = None,
        identity_ref: PipelineRef | Mapping[str, Any] | None = None,
        idempotency_key: str = "run-default-0001",
        execute: bool = True,
        skip_optional_stages: Iterable[int] = (),
        pin_intermediate: Iterable[int] = (),
        settings: Mapping[str, Any] | None = None,
        seed: int | None = None,
        failure_stage: int | None = None,
        crop: Any | None = None,
    ) -> PipelineRun:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        plan = await self.get_pipeline(scope, pipeline_id)
        await self._assert_composition_current(scope, plan)
        await self._assert_style_current(scope, plan)
        if not _IDEMPOTENCY.fullmatch(idempotency_key):
            raise ValueError("idempotency key is malformed")
        resolved_identity_source: PipelineIdentitySource | None = None
        identity_binding: PipelineIdentityBinding | None = None
        if identity_source is not None:
            if identity_ref is not None or identity_version_id is not None:
                raise InvalidPipelineInput("identity_source cannot be combined with identity_ref")
            resolved_identity_source = self._identity_source_from_value(identity_source)
            # A root run has no parent identity to keep.  Reject before
            # resolver/source allocation so the request is side-effect free.
            if resolved_identity_source.mode == "keep":
                raise InvalidPipelineInput("root identity Keep requires a parent run")
            identity_binding = await self._resolve_identity_binding(scope, resolved_identity_source)
            identity_ref = identity_binding.identity_ref
            self._ensure_source(scope, "identity", identity_ref.ref_id, identity_ref.checksum)
            for asset in identity_binding.backing_assets:
                self._ensure_source(scope, "asset", asset.asset_id, asset.checksum)
        else:
            if identity_ref is None:
                if identity_version_id is None:
                    raise ValueError("identity_version_id or identity_ref is required")
                identity_ref = self._ensure_source(scope, "identity", identity_version_id)
            elif not isinstance(identity_ref, PipelineRef):
                identity_ref = PipelineRef.model_validate(identity_ref)
            if identity_ref.ref_type != "identity":
                raise ValueError("identity_ref must be an identity reference")
            known_identity = self.sources.get(self._source_key(scope, "identity", identity_ref.ref_id))
            if known_identity is not None and identity_ref.checksum != known_identity:
                raise StaleInputError("identity checksum is stale")
            identity_ref = self._ensure_source(scope, "identity", identity_ref.ref_id, identity_ref.checksum)
        skip = tuple(sorted(set(int(x) for x in skip_optional_stages)))
        pin = tuple(sorted(set(int(x) for x in pin_intermediate)))
        if any(index not in {1, 2, 3} for index in skip + pin):
            raise ValueError("stage index must be 1, 2, or 3")
        cfg = dict(settings or {})
        if crop is not None:
            cfg["crop"] = crop
        if "crop" in cfg:
            cfg["crop"] = _validate_crop(cfg["crop"])
        _scan_safe(cfg)
        request = {
            "pipeline_id": pipeline_id,
            "identity_ref": identity_ref.model_dump(mode="json"),
            "skip": skip,
            "pin": pin,
            "settings": cfg,
            "seed": seed,
            "failure_stage": failure_stage,
        }
        if resolved_identity_source is not None:
            request["identity_source"] = resolved_identity_source.model_dump(mode="json")
            request["identity_binding"] = identity_binding.model_dump(mode="json") if identity_binding is not None else None
        composition_binding = self._composition_binding_for_plan(plan)
        if composition_binding is not None:
            request["composition_binding"] = composition_binding
        style_binding = self._style_binding_for_plan(plan)
        if style_binding is not None:
            request["style_binding"] = style_binding.model_dump(mode="json")
        request_checksum = _digest(request)
        key = (_scope_key(scope), pipeline_id, idempotency_key)
        previous = self.run_idempotency.get(key)
        if previous:
            if previous[1] != request_checksum:
                raise IdempotencyConflict("run idempotency key was reused with a different body")
            return self.runs[(_scope_key(scope), previous[0])]

        pattern_ref = plan.pattern_ref
        # Capture the checksum at submission; execution re-checks the current
        # source registry before each claim.
        if pattern_ref.checksum != self._current_checksum(scope, "pattern", pattern_ref.ref_id):
            raise StaleInputError("pattern checksum is stale")
        run = PipelineRun(
            pipeline_run_id=self._next("prun"),
            run_id=self._next("run"),
            pipeline_id=plan.pipeline_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            identity_source=resolved_identity_source,
            identity_binding=identity_binding,
            identity_ref=identity_ref,
            style_binding=style_binding,
            status=PipelineRunStatus.QUEUED.value,
            idempotency_key=idempotency_key,
            request_checksum=request_checksum,
            seed=seed,
            settings={**cfg, "skip_optional_stages": skip, "pin_intermediate": pin},
        )
        self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
        self.run_idempotency[key] = (run.pipeline_run_id, request_checksum)
        try:
            self._materialize_stage_runs(scope, run, plan, skip_optional_stages=skip, pin_intermediate=pin)
            if execute:
                await self._execute_run_for_user(scope, run.pipeline_run_id, failure_stage=failure_stage)
            return run
        except Exception:
            # Materialisation is part of the create transaction.  A malformed
            # optional-stage request must not leave orphan stage rows or an
            # idempotency winner that replays a partial aggregate.
            self.runs.pop((_scope_key(scope), run.pipeline_run_id), None)
            self.run_idempotency.pop(key, None)
            for stage_key, stage_value in list(self.stage_runs.items()):
                if stage_key[0] == _scope_key(scope) and stage_value.pipeline_run_id == run.pipeline_run_id:
                    self.stage_runs.pop(stage_key, None)
            raise

    async def create_pipeline_run(self, *args: Any, **kwargs: Any) -> PipelineRun:
        return await self.create_run(*args, **kwargs)

    async def run_pipeline(self, *args: Any, **kwargs: Any) -> PipelineRun:
        return await self.create_run(*args, **kwargs)

    def _materialize_stage_runs(
        self,
        scope: ScopeContext,
        run: PipelineRun,
        plan: PipelinePlan,
        *,
        skip_optional_stages: Iterable[int] = (),
        pin_intermediate: Iterable[int] = (),
        from_stage: int = 1,
        upstream: Sequence[PipelineStageRun] = (),
    ) -> tuple[PipelineStageRun, ...]:
        skip = set(skip_optional_stages)
        pin = set(pin_intermediate)
        # Reruns retain upstream receipts by identifier/checksum, but the
        # stage DTO itself is mutable while a worker advances a run.  Copy the
        # upstream snapshot so a child rerun cannot mutate the parent's
        # published Stage 1 state through a shared Python object.
        stages: list[PipelineStageRun] = [item.model_copy(deep=True) for item in upstream]
        previous_output: PipelineOutputRef | None = stages[-1].output_refs[-1] if stages and stages[-1].output_refs else None
        composition_binding = self._composition_binding_for_plan(plan)
        composition_refs = self._composition_refs(composition_binding)
        style_binding = self._style_binding_for_plan(plan)
        style_refs = self._style_refs(style_binding)
        identity_binding = self._identity_binding_for_run(run)
        identity_refs = self._identity_refs(identity_binding)
        keep_composition = bool(
            composition_binding is not None
            and composition_binding["composition_mode"] == "keep"
        )
        for contract in plan.stage_contracts:
            if contract.stage_index < from_stage:
                continue
            inputs: tuple[PipelineRef | PipelineOutputRef, ...]
            if contract.stage_index == 1:
                stage_one_inputs: list[PipelineRef | PipelineOutputRef] = [plan.pattern_ref]
                for item in composition_refs:
                    if not any(
                        isinstance(existing, PipelineRef)
                        and (
                            existing.ref_type,
                            existing.ref_id,
                            existing.checksum,
                        )
                        == (item.ref_type, item.ref_id, item.checksum)
                        for existing in stage_one_inputs
                    ):
                        stage_one_inputs.append(item)
                for item in style_refs:
                    if not any(
                        isinstance(existing, PipelineRef)
                        and (
                            existing.ref_type,
                            existing.ref_id,
                            existing.checksum,
                        )
                        == (item.ref_type, item.ref_id, item.checksum)
                        for existing in stage_one_inputs
                    ):
                        stage_one_inputs.append(item)
                inputs = tuple(stage_one_inputs)
            elif contract.stage_index == 2:
                if keep_composition:
                    asset_refs = tuple(
                        item
                        for item in composition_refs
                        if item.ref_type == "asset"
                    )
                    if not asset_refs:
                        raise InvalidPipelineInput("Keep composition has no canonical backing Asset")
                    semantic_refs = tuple(
                        item
                        for item in composition_refs
                        if item.ref_type != "asset"
                    )
                    inputs = (*semantic_refs, *asset_refs, *(identity_refs or (run.identity_ref,)))
                else:
                    inputs = tuple(x for x in (previous_output, *(identity_refs or (run.identity_ref,))) if x is not None)
                if style_binding is not None and style_binding.style_mode == "change":
                    inputs = (*inputs, *style_refs)
            else:
                inputs = (previous_output,) if previous_output is not None else ()
                if style_binding is not None and style_binding.style_mode == "change":
                    inputs = (*inputs, *style_refs)
            effective_contract = self._stage_contract_with_style(
                contract,
                style_binding if style_binding is not None and (
                    contract.stage_index == 1 or style_binding.style_mode == "change"
                ) else None,
            )
            if contract.stage_index >= 2:
                effective_contract = self._stage_contract_with_identity(effective_contract, identity_binding)
            effective_contract = self._stage_contract_with_graph_binding(effective_contract)
            stage = PipelineStageRun(
                stage_run_id=self._next("sgr"),
                pipeline_run_id=run.pipeline_run_id,
                run_id=run.run_id,
                stage_index=contract.stage_index,
                stage_type=contract.stage_type,
                contract=effective_contract,
                input_refs=inputs,
                status=StageRunStatus.QUEUED.value,
                pinned_intermediate=contract.stage_index in pin,
            )
            if contract.stage_index == 1 and keep_composition:
                stage.status = StageRunStatus.SKIPPED.value
                stage.skipped = True
            elif contract.stage_index in skip:
                if not contract.optional:
                    raise InvalidPipelineInput(f"stage {contract.stage_index} is required and cannot be skipped")
                stage.status = StageRunStatus.SKIPPED.value
                stage.skipped = True
            stages.append(stage)
            self.stage_runs[(_scope_key(scope), stage.stage_run_id)] = stage
            # A freshly materialised stage has no output yet.  When this is a
            # partial rerun, however, ``previous_output`` is the immutable
            # upstream receipt and is intentionally carried into the next
            # stage's typed input binding.
            previous_output = stage.output_refs[-1] if stage.output_refs else None
        run.stage_runs = tuple(stages)
        self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
        return tuple(stages)

    # ---- execution and lifecycle -------------------------------------------------
    def _get_run(self, scope: ScopeContext, pipeline_run_id: str) -> PipelineRun:
        run = self._lookup_resource(self.runs, scope, pipeline_run_id, error=PipelineNotFound)
        self._assert_scope(scope, run.workspace_id, run.project_id)
        return run

    def _get_stage(self, scope: ScopeContext, stage_run_id: str) -> PipelineStageRun:
        return self._lookup_resource(self.stage_runs, scope, stage_run_id, error=StageNotFound)

    def _check_snapshot(self, scope: ScopeContext, run: PipelineRun, stage: PipelineStageRun) -> None:
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        expected: list[PipelineRef] = [plan.pattern_ref]
        if stage.stage_index >= 2:
            identity_binding = self._identity_binding_for_run(run)
            identity_refs = self._identity_refs(identity_binding)
            expected.extend(identity_refs or ((run.identity_ref,) if run.identity_ref is not None else ()))
            expected_identity_binding = identity_binding.model_dump(mode="json") if identity_binding is not None else None
            materialized_identity_binding = self._identity_binding_from_contract(stage.contract)
            if expected_identity_binding != materialized_identity_binding:
                stage.status = StageRunStatus.QUARANTINED.value
                stage.error_code = "stale_input"
                stage.error_detail = "identity binding changed after stage materialization"
                run.status = PipelineRunStatus.QUARANTINED.value
                self._replace_run_stages(run, stage)
                self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
                raise StaleInputError(stage.error_detail)
        elif self._identity_binding_from_contract(stage.contract) is not None:
            stage.status = StageRunStatus.QUARANTINED.value
            stage.error_code = "stale_input"
            stage.error_detail = "identity binding is not allowed on Stage 1"
            run.status = PipelineRunStatus.QUARANTINED.value
            self._replace_run_stages(run, stage)
            self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
            raise StaleInputError(stage.error_detail)
        # A style pin is a first-class immutable input as well.  The resolver
        # is re-checked asynchronously by ``_claim_stage_unchecked`` before
        # this snapshot check; here we verify that the materialized stage did
        # not lose or forge the exact server-owned binding/ref projection in
        # the meantime.  Keep mode is intentionally Stage-1-only, while
        # Change mode is present on every stage.
        style_binding = self._style_binding_for_plan(plan)
        if style_binding is not None and (
            stage.stage_index == 1 or style_binding.style_mode == "change"
        ):
            expected_style_binding = style_binding.model_dump(mode="json")
            materialized_style_binding = self._style_binding_from_contract(stage.contract)
            if materialized_style_binding != expected_style_binding:
                stage.status = StageRunStatus.QUARANTINED.value
                stage.error_code = "stale_input"
                stage.error_detail = "style binding changed after stage materialization"
                run.status = PipelineRunStatus.QUARANTINED.value
                self._replace_run_stages(run, stage)
                self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
                raise StaleInputError(stage.error_detail)
            expected_style_refs = self._style_refs(style_binding)
            for style_ref in expected_style_refs:
                if not any(
                    isinstance(candidate, PipelineRef)
                    and candidate.ref_type == style_ref.ref_type
                    and candidate.ref_id == style_ref.ref_id
                    and candidate.checksum == style_ref.checksum
                    for candidate in stage.input_refs
                ):
                    stage.status = StageRunStatus.QUARANTINED.value
                    stage.error_code = "stale_input"
                    stage.error_detail = "style input reference is missing"
                    run.status = PipelineRunStatus.QUARANTINED.value
                    self._replace_run_stages(run, stage)
                    self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
                    raise StaleInputError(stage.error_detail)
        for ref in expected:
            try:
                current_checksum = self._current_checksum(scope, ref.ref_type, ref.ref_id)
            except StaleInputError as exc:
                # A production source row can disappear between owner
                # creation and worker claim.  Treat that exactly like a
                # changed checksum; the PostgreSQL lock helper persists the
                # quarantine before propagating the typed error.
                stage.status = StageRunStatus.QUARANTINED.value
                stage.error_code = "stale_input"
                stage.error_detail = str(exc)
                run.status = PipelineRunStatus.QUARANTINED.value
                self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
                raise
            if ref.checksum != current_checksum:
                stage.status = StageRunStatus.QUARANTINED.value
                stage.error_code = "stale_input"
                stage.error_detail = f"{ref.ref_type}:{ref.ref_id} checksum changed"
                run.status = PipelineRunStatus.QUARANTINED.value
                self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
                raise StaleInputError(stage.error_detail)

    def _stage_by_index(self, run: PipelineRun, stage_index: int) -> PipelineStageRun:
        for stage in run.stage_runs:
            if stage.stage_index == stage_index:
                return stage
        raise StageNotFound(str(stage_index))

    def _replace_run_stages(self, run: PipelineRun, stage: PipelineStageRun) -> None:
        run.stage_runs = tuple(stage if item.stage_run_id == stage.stage_run_id else item for item in run.stage_runs)

    async def claim_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        worker_id: str,
        *,
        lease_seconds: int = 60,
    ) -> PipelineStageRun:
        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        return await self._claim_stage_unchecked(scope_obj, stage_run_id, worker_id, lease_seconds=lease_seconds)

    async def _claim_stage_unchecked(
        self,
        scope: ScopeContext,
        stage_run_id: str,
        worker_id: str,
        *,
        lease_seconds: int = 60,
    ) -> PipelineStageRun:
        stage = self._get_stage(scope, stage_run_id)
        run = self._get_run(scope, stage.pipeline_run_id)
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        # Re-resolve all immutable source pins immediately before taking a
        # lease.  A style row may mutate/disappear after run creation; that
        # must quarantine the queued stage rather than allowing a worker claim
        # (and, subsequently, a provider call) to proceed.
        try:
            await self._assert_composition_current(scope, plan)
            await self._assert_style_current(scope, plan)
            if stage.stage_index >= 2:
                await self._assert_identity_current(scope, run)
        except StaleInputError as exc:
            stage.status = StageRunStatus.QUARANTINED.value
            stage.error_code = "stale_input"
            stage.error_detail = str(exc)
            stage.lease_owner = None
            stage.lease_expires_at = None
            self._replace_run_stages(run, stage)
            run.status = PipelineRunStatus.QUARANTINED.value
            self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
            raise
        if stage.skipped:
            return stage
        if stage.status != StageRunStatus.QUEUED.value:
            raise InvalidTransition(f"stage {stage.stage_index} is not queued")
        self._check_snapshot(scope, run, stage)
        stage.attempt += 1
        stage.fencing_token += 1
        stage.lease_owner = worker_id
        stage.lease_expires_at = datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)
        stage.status = StageRunStatus.CLAIMED.value
        self._replace_run_stages(run, stage)
        run.status = PipelineRunStatus.RUNNING.value
        return stage

    def _assert_lease(self, stage: PipelineStageRun, worker_id: str, fencing_token: int) -> None:
        if stage.lease_owner != worker_id or stage.fencing_token != fencing_token:
            raise FencingError("stale worker fencing token or lease owner")
        if stage.lease_expires_at and stage.lease_expires_at < datetime.now(timezone.utc):
            raise FencingError("stage lease has expired")

    @staticmethod
    def _validate_execution_manifest_lineage(
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        execution_manifest: ExecutionManifest,
    ) -> None:
        """Check that a provider manifest belongs to this fenced stage.

        The execution manifest itself is immutable and registry-bound; this
        validation only checks its aggregate bindings.  In particular, it
        never replaces workflow IDs, hashes, provenance, backend settings, or
        seed values with values derived by the fake store.
        """

        if execution_manifest.run_id != run.run_id:
            raise ScopeViolation("execution manifest belongs to another run")
        manifest_scope = execution_manifest.scope
        if (
            manifest_scope.principal_id != scope.principal_id
            or manifest_scope.workspace_id != scope.workspace_id
            or manifest_scope.project_id != scope.project_id
        ):
            raise ScopeViolation("execution manifest is outside current scope")
        if execution_manifest.workflow_version_id != stage.contract.workflow_definition_version:
            raise InvalidPipelineInput("execution manifest workflow version is not bound to stage")
        expected_inputs = tuple(
            ref.asset_id if isinstance(ref, PipelineOutputRef) else ref.ref_id
            for ref in stage.input_refs
            if (isinstance(ref, PipelineOutputRef) or getattr(ref, "ref_type", None) == "asset")
        )
        if tuple(execution_manifest.input_asset_ids) != expected_inputs:
            raise InvalidPipelineInput("execution manifest inputs do not match stage lineage")
        if run.identity_binding is not None and stage.stage_index >= 2:
            provenance = execution_manifest.provenance
            expected_binding = run.identity_binding.model_dump(mode="json")
            if not isinstance(provenance, Mapping) or provenance.get("identity_binding") != expected_binding:
                raise InvalidPipelineInput("execution manifest identity binding is missing or inconsistent")
        # A production image Pipeline pins the Render Profile crosswalk in
        # the worker-owned run settings and repeats the exact snapshot on the
        # submitted manifest.  Keep this comparison at the durable completion
        # fence so a provider receipt cannot silently drift to another model
        # selection after a restart.
        settings = run.settings if isinstance(run.settings, Mapping) else {}
        image_binding_raw = next(
            (
                settings.get(key)
                for key in (
                    "image_execution_binding",
                    "execution_binding",
                    "render_profile_image_binding",
                )
                if settings.get(key) is not None
            ),
            None,
        )
        if image_binding_raw is not None:
            try:
                image_binding = (
                    image_binding_raw
                    if isinstance(image_binding_raw, ImageExecutionBinding)
                    else ImageExecutionBinding.model_validate(image_binding_raw)
                )
            except (TypeError, ValueError) as exc:
                raise InvalidPipelineInput("pipeline image execution binding is invalid") from exc
            provenance = execution_manifest.provenance
            if not isinstance(provenance, Mapping):
                raise InvalidPipelineInput("pipeline image execution binding provenance is missing")
            observed = next(
                (
                    provenance.get(key)
                    for key in (
                        "image_execution_binding",
                        "execution_binding",
                        "render_profile_image_binding",
                    )
                    if provenance.get(key) is not None
                ),
                None,
            )
            if observed is None:
                raise InvalidPipelineInput("pipeline image execution binding provenance is missing")
            try:
                observed_binding = (
                    observed
                    if isinstance(observed, ImageExecutionBinding)
                    else ImageExecutionBinding.model_validate(observed)
                )
            except (TypeError, ValueError) as exc:
                raise InvalidPipelineInput("pipeline image execution binding provenance is invalid") from exc
            if observed_binding.model_dump(mode="json") != image_binding.model_dump(mode="json"):
                raise InvalidPipelineInput("pipeline image execution binding changed before completion")

        # Production image completion must carry the exact graph proof emitted
        # by PipelineExecutor.  The durable fence intentionally validates only
        # opaque digests and semantic policy values; raw provider graph data
        # never enters the aggregate snapshot.
        if execution_manifest.executor_kind == "comfy" and image_binding_raw is not None:
            provenance = execution_manifest.provenance
            graph_pin = stage.contract.bindings.get("graph_binding")
            observed_graph_pin = provenance.get("pipeline_graph_binding") if isinstance(provenance, Mapping) else None
            if not isinstance(graph_pin, Mapping) or not isinstance(observed_graph_pin, Mapping):
                raise InvalidPipelineInput("pipeline graph binding proof is missing")
            if dict(observed_graph_pin) != dict(graph_pin):
                raise InvalidPipelineInput("pipeline graph binding proof changed before completion")
            expected_template_hash = graph_pin.get("expected_template_hash")
            if (
                graph_pin.get("transform_version") != PIPELINE_GRAPH_TRANSFORM_VERSION
                or not isinstance(expected_template_hash, str)
                or not _HEX64.fullmatch(expected_template_hash)
                or expected_template_hash != _pipeline_graph_binding_hash(stage.contract)
            ):
                raise InvalidPipelineInput("pipeline graph binding proof is invalid")
            bound_graph_hash = provenance.get("bound_graph_hash") if isinstance(provenance, Mapping) else None
            if not isinstance(bound_graph_hash, str) or not _HEX64.fullmatch(bound_graph_hash):
                raise InvalidPipelineInput("bound provider graph hash is missing")
            if stage.stage_index >= 2:
                pipeline_provenance = provenance.get("pipeline") if isinstance(provenance, Mapping) else None
                if not isinstance(pipeline_provenance, Mapping):
                    raise InvalidPipelineInput("pipeline semantic provenance is missing")
                expected_operation = (
                    "identity_replace"
                    if stage.stage_type == "identity_replace"
                    else "repair_img2img"
                    if stage.stage_type == "repair"
                    else stage.stage_type
                )
                if pipeline_provenance.get("operation") != expected_operation:
                    raise InvalidPipelineInput("pipeline operation provenance does not match Stage")
                denoise = pipeline_provenance.get("denoise")
                if isinstance(denoise, bool) or not isinstance(denoise, (int, float)) or not 0.0 < float(denoise) < 1.0:
                    raise InvalidPipelineInput("pipeline denoise provenance is invalid")
                if stage.stage_index == 3 and float(denoise) > 0.6:
                    raise InvalidPipelineInput("pipeline repair denoise provenance is too strong")

    async def start_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
    ) -> PipelineStageRun:
        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        return await self._start_stage_unchecked(scope_obj, stage_run_id, worker_id, fencing_token)

    async def _start_stage_unchecked(
        self,
        scope: ScopeContext,
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
    ) -> PipelineStageRun:
        stage = self._get_stage(scope, stage_run_id)
        self._assert_lease(stage, worker_id, fencing_token)
        if stage.status != StageRunStatus.CLAIMED.value:
            raise InvalidTransition("stage must be claimed before it starts")
        stage.status = StageRunStatus.RUNNING.value
        self._replace_run_stages(self._get_run(scope, stage.pipeline_run_id), stage)
        return stage

    async def complete_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        output: PipelineOutputRef | None = None,
        execution_manifest: ExecutionManifest | Mapping[str, Any] | None = None,
        strict_executor_output: bool = False,
        parameters: Mapping[str, Any] | None = None,
        crop: Any | None = None,
    ) -> PipelineStageRun:
        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        return await self._complete_stage_unchecked(
            scope_obj,
            stage_run_id,
            worker_id,
            fencing_token,
            output=output,
            execution_manifest=execution_manifest,
            strict_executor_output=strict_executor_output,
            parameters=parameters,
            crop=crop,
        )

    async def _complete_stage_unchecked(
        self,
        scope: ScopeContext,
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        output: PipelineOutputRef | None = None,
        execution_manifest: ExecutionManifest | Mapping[str, Any] | None = None,
        strict_executor_output: bool = False,
        parameters: Mapping[str, Any] | None = None,
        crop: Any | None = None,
    ) -> PipelineStageRun:
        stage = self._get_stage(scope, stage_run_id)
        self._assert_lease(stage, worker_id, fencing_token)
        if stage.status not in {StageRunStatus.CLAIMED.value, StageRunStatus.RUNNING.value}:
            raise InvalidTransition("stage is not running")
        run = self._get_run(scope, stage.pipeline_run_id)
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        # Re-assert the immutable style pin immediately before synthesising a
        # fake receipt (the production path performs the same guard before
        # invoking its external executor).  A source mutation in the window
        # between claim and completion must quarantine rather than produce an
        # output from stale style bytes.
        try:
            await self._assert_style_current(scope, plan)
            if stage.stage_index >= 2:
                await self._assert_identity_current(scope, run)
        except StaleInputError as exc:
            stage.status = StageRunStatus.QUARANTINED.value
            stage.error_code = "stale_input"
            stage.error_detail = str(exc)
            stage.lease_owner = None
            stage.lease_expires_at = None
            self._replace_run_stages(run, stage)
            run.status = PipelineRunStatus.QUARANTINED.value
            self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
            raise
        parent_output = next((item for item in stage.input_refs if isinstance(item, PipelineOutputRef)), None)
        parent_manifest_id = parent_output.manifest_id if parent_output is not None else None
        supplied_execution_manifest = _coerce_execution_manifest(execution_manifest)
        if execution_manifest is not None and supplied_execution_manifest is None:
            raise InvalidPipelineInput("executor completion manifest is not valid")
        if supplied_execution_manifest is not None:
            self._validate_execution_manifest_lineage(scope, run, stage, supplied_execution_manifest)
            if output is not None and output.manifest_id != supplied_execution_manifest.manifest_id:
                # A real executor's immutable receipt and output must agree on
                # the manifest identity.  Rewriting either value would sever
                # provider provenance and make retries non-idempotent.
                raise InvalidPipelineInput("executor output and execution manifest IDs differ")
        if output is None:
            output, manifest = self._make_output(
                scope,
                run,
                stage,
                execution_manifest=supplied_execution_manifest,
                parameters=parameters,
                crop=crop,
                parent_manifest_id=parent_manifest_id,
            )
        else:
            # Worker supplied outputs are still server-owned typed receipts;
            # callers may not smuggle a receipt from another run/stage or
            # change its CAS checksum/manifest relationship.
            if output.stage_run_id != stage.stage_run_id:
                raise ScopeViolation("pipeline output belongs to another stage")
            if output.cas_ref.stage_run_id != stage.stage_run_id or output.cas_ref.asset_id != output.asset_id or output.cas_ref.checksum != output.checksum:
                raise InvalidPipelineInput("pipeline output CAS binding is inconsistent")
            if output.kind != ("final" if stage.stage_index == 3 else "intermediate"):
                raise InvalidPipelineInput("pipeline output kind does not match stage")
            metadata = output.cas_ref.metadata
            if strict_executor_output:
                if metadata.get("workspace_id") != scope.workspace_id or metadata.get("project_id") != scope.project_id:
                    raise ScopeViolation("pipeline output scope binding is required and inconsistent")
            elif metadata.get("workspace_id") not in {None, scope.workspace_id} or metadata.get("project_id") not in {None, scope.project_id}:
                raise ScopeViolation("pipeline output is outside current scope")
            if strict_executor_output and metadata.get("manifest_id") != output.manifest_id:
                raise InvalidPipelineInput("pipeline output CAS manifest binding is required")
            if not strict_executor_output and metadata.get("manifest_id") not in {None, output.manifest_id}:
                raise InvalidPipelineInput("pipeline output CAS manifest binding is inconsistent")
            if strict_executor_output:
                expected_source = parent_output.output_id if parent_output is not None else None
                if output.source_output_id != expected_source:
                    raise InvalidPipelineInput("pipeline output source lineage is required and inconsistent")
            elif parent_output is not None and output.source_output_id not in {None, parent_output.output_id}:
                raise InvalidPipelineInput("pipeline output source lineage is inconsistent")
            if supplied_execution_manifest is None:
                manifest = self._make_manifest(
                    scope,
                    run,
                    stage,
                    (output,),
                    parameters=parameters,
                    crop=crop,
                    parent_manifest_id=parent_manifest_id,
                )
            else:
                manifest = self._make_manifest_from_execution(
                    run,
                    stage,
                    (output,),
                    execution_manifest=supplied_execution_manifest,
                    parameters=parameters,
                    crop=crop,
                    parent_manifest_id=parent_manifest_id,
                )
            # Legacy/fake callers may provide an output with a placeholder
            # manifest ID.  Keep that compatibility only when no immutable
            # executor manifest was supplied.  A production receipt takes the
            # strict branch above and can never be rewritten here.
            if output.manifest_id != manifest.manifest_id:
                if supplied_execution_manifest is not None:
                    raise InvalidPipelineInput("executor output and pipeline manifest IDs differ")
                cas_ref = output.cas_ref.model_copy(
                    update={"metadata": {**output.cas_ref.metadata, "manifest_id": manifest.manifest_id}}
                )
                output = output.model_copy(update={"manifest_id": manifest.manifest_id, "cas_ref": cas_ref})
                manifest = manifest.model_copy(update={"output_refs": (output,)})
                manifest = manifest.model_copy(update={"manifest_checksum": _manifest_checksum(manifest)})
        stage.output_refs = (output,)
        stage.manifest = manifest
        stage.manifest_id = manifest.manifest_id
        stage.status = StageRunStatus.SUCCEEDED.value
        stage.lease_owner = None
        stage.lease_expires_at = None
        self.outputs[(_scope_key(scope), output.output_id)] = output
        self.assets[(_scope_key(scope), output.asset_id)] = output.cas_ref
        self.manifests[(_scope_key(scope), manifest.manifest_id)] = manifest
        self._replace_run_stages(run, stage)
        self._refresh_downstream_inputs(run, stage)
        return stage

    @staticmethod
    def _refresh_downstream_inputs(run: PipelineRun, completed: PipelineStageRun) -> None:
        """Bind a completed typed receipt to the next stage.

        Stage contracts expose named slots rather than a raw graph.  Updating
        these bindings after publication also means a failed/invalidated stage
        cannot leave a stale graph edge in the run object.
        """

        style_refs = InMemoryPipelineStore._style_refs(run.style_binding)
        propagate_style = run.style_binding is not None and run.style_binding.style_mode == "change"
        identity_refs = InMemoryPipelineStore._identity_refs(run.identity_binding)
        for candidate in run.stage_runs:
            if candidate.stage_index == completed.stage_index + 1 and completed.output_refs:
                if candidate.stage_index == 2:
                    refs: tuple[PipelineRef | PipelineOutputRef, ...] = (
                        completed.output_refs[-1],
                        *(identity_refs or ((run.identity_ref,) if run.identity_ref is not None else ())),
                    )
                else:
                    refs = (completed.output_refs[-1],)
                if propagate_style:
                    refs = (*refs, *style_refs)
                candidate.input_refs = refs
                break

    async def fail_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        reason: str = "STAGE_FAILED",
        detail: str | None = None,
        quarantine: bool = False,
    ) -> PipelineStageRun:
        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        return await self._fail_stage_unchecked(
            scope_obj,
            stage_run_id,
            worker_id,
            fencing_token,
            reason=reason,
            detail=detail,
            quarantine=quarantine,
        )

    async def _fail_stage_unchecked(
        self,
        scope: ScopeContext,
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
        *,
        reason: str = "STAGE_FAILED",
        detail: str | None = None,
        quarantine: bool = False,
    ) -> PipelineStageRun:
        stage = self._get_stage(scope, stage_run_id)
        self._assert_lease(stage, worker_id, fencing_token)
        if stage.status not in {StageRunStatus.CLAIMED.value, StageRunStatus.RUNNING.value}:
            raise InvalidTransition("stage is not running")
        run = self._get_run(scope, stage.pipeline_run_id)
        stage.status = StageRunStatus.QUARANTINED.value if quarantine else StageRunStatus.FAILED.value
        # StageRun transport codes are bounded lowercase identifiers.  Keep
        # free-form diagnostics in ``error_detail`` instead of leaking them
        # into the contract field.
        code = re.sub(r"[^a-z0-9_]+", "_", str(reason).lower()).strip("_") or "stage_failed"
        stage.error_code = code[:64]
        stage.error_detail = detail
        stage.lease_owner = None
        stage.lease_expires_at = None
        self._replace_run_stages(run, stage)
        run.status = PipelineRunStatus.QUARANTINED.value if quarantine else PipelineRunStatus.FAILED.value
        return stage

    async def cancel_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        *,
        worker_id: str | None = None,
        fencing_token: int | None = None,
    ) -> PipelineStageRun:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        return await self._cancel_stage_unchecked(
            scope,
            stage_run_id,
            worker_id=worker_id,
            fencing_token=fencing_token,
        )

    async def cancel_stage_worker(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        *,
        worker_id: str | None = None,
        fencing_token: int | None = None,
    ) -> PipelineStageRun:
        """Cancel a provider attempt through the trusted worker boundary.

        User-facing cancellation remains on :meth:`cancel_stage` and uses the
        normal membership write policy.  Provider cancellation, however, is a
        worker-internal transition and must not rely on an editor/owner scope
        being passed through the executor.
        """

        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        return await self._cancel_stage_unchecked(
            scope_obj,
            stage_run_id,
            worker_id=worker_id,
            fencing_token=fencing_token,
        )

    async def _cancel_stage_unchecked(
        self,
        scope: ScopeContext,
        stage_run_id: str,
        *,
        worker_id: str | None = None,
        fencing_token: int | None = None,
    ) -> PipelineStageRun:
        stage = self._get_stage(scope, stage_run_id)
        if worker_id is not None and fencing_token is not None:
            self._assert_lease(stage, worker_id, fencing_token)
        if stage.status in {StageRunStatus.SUCCEEDED.value, StageRunStatus.SKIPPED.value}:
            raise InvalidTransition("completed stage cannot be cancelled")
        stage.cancel_requested = True
        stage.status = StageRunStatus.CANCELLED.value
        stage.lease_owner = None
        stage.lease_expires_at = None
        run = self._get_run(scope, stage.pipeline_run_id)
        self._replace_run_stages(run, stage)
        run.status = PipelineRunStatus.CANCELLED.value
        run.cancel_requested = True
        return stage

    async def retry_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        *,
        reason: str = "manual_retry",
    ) -> PipelineStageRun:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        stage = self._get_stage(scope, stage_run_id)
        if stage.status not in {
            StageRunStatus.FAILED.value,
            StageRunStatus.QUARANTINED.value,
            StageRunStatus.CANCELLED.value,
        }:
            raise InvalidTransition("only failed, quarantined, or cancelled stages can retry")
        stage.status = StageRunStatus.QUEUED.value
        stage.cancel_requested = False
        stage.error_code = None
        stage.error_detail = None
        stage.invalidated_reason = reason
        stage.lease_owner = None
        stage.lease_expires_at = None
        run = self._get_run(scope, stage.pipeline_run_id)
        self._replace_run_stages(run, stage)
        run.status = PipelineRunStatus.QUEUED.value
        run.cancel_requested = False
        return stage

    @staticmethod
    def _trusted_worker_scope(scope: ScopeContext) -> ScopeContext:
        """Return the server-owned worker identity for fake convenience paths."""

        return ScopeContext(
            principal_id="prn_pipeline_worker_0001",
            session_id="ses_pipeline_worker_0001",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            role=MembershipRole.WORKER,
            policy_version=scope.policy_version,
        )

    async def execute_run(
        self,
        scope: ScopeContext | Mapping[str, Any],
        pipeline_run_id: str,
        *,
        worker_id: str = "wrk_fake_worker_0001",
        failure_stage: int | None = None,
    ) -> PipelineRun:
        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        return await self._execute_run_unchecked(scope_obj, pipeline_run_id, worker_id=worker_id, failure_stage=failure_stage)

    async def _execute_run_for_user(
        self,
        scope: ScopeContext,
        pipeline_run_id: str,
        *,
        worker_id: str = "wrk_fake_worker_0001",
        failure_stage: int | None = None,
    ) -> PipelineRun:
        """Execute a fake convenience run through an explicit service worker.

        User creation remains a general write, but it never upgrades the
        caller's ScopeContext to WORKER.  The private transition uses the
        server-owned worker identity for authorization while retaining the
        caller scope as the storage/lineage key.
        """

        worker_scope = self._trusted_worker_scope(scope)
        self._require_write(worker_scope, trusted_worker=True)
        return await self._execute_run_unchecked(scope, pipeline_run_id, worker_id=worker_id, failure_stage=failure_stage)

    async def _execute_run_unchecked(
        self,
        scope: ScopeContext,
        pipeline_run_id: str,
        *,
        worker_id: str = "wrk_fake_worker_0001",
        failure_stage: int | None = None,
    ) -> PipelineRun:
        run = self._get_run(scope, pipeline_run_id)
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        await self._assert_style_current(scope, plan)
        for stage in run.stage_runs:
            if run.cancel_requested:
                break
            if stage.skipped or stage.status == StageRunStatus.SKIPPED.value:
                continue
            if stage.status == StageRunStatus.SUCCEEDED.value:
                continue
            if stage.status != StageRunStatus.QUEUED.value:
                continue
            # Stage 1 is identity-neutral and can be reused safely across
            # runs.  Cache only successful, checksum-pinned receipts; a cache
            # hit never re-runs the composition adapter.
            if stage.stage_index == 1:
                cache_key = self._composition_cache_key(scope, run)
                cached = self.composition_cache.get(cache_key)
                if cached is not None and cached.status == StageRunStatus.SUCCEEDED.value:
                    cached_outputs = cached.output_refs
                    if stage.pinned_intermediate and any(not item.pinned for item in cached_outputs):
                        cached_outputs = tuple(
                            item.model_copy(
                                update={
                                    "pinned": True,
                                    "cas_ref": item.cas_ref.model_copy(update={"pinned": True}),
                                }
                            )
                            for item in cached_outputs
                        )
                    stage.output_refs = cached_outputs
                    stage.manifest = cached.manifest
                    stage.manifest_id = cached.manifest_id
                    stage.reused_from_stage_run_id = cached.stage_run_id
                    stage.status = StageRunStatus.SUCCEEDED.value
                    self._replace_run_stages(run, stage)
                    self._refresh_downstream_inputs(run, stage)
                    continue
            claimed = await self._claim_stage_unchecked(scope, stage.stage_run_id, worker_id)
            token = claimed.fencing_token
            await self._start_stage_unchecked(scope, stage.stage_run_id, worker_id, token)
            if failure_stage == stage.stage_index:
                await self._fail_stage_unchecked(scope, stage.stage_run_id, worker_id, token, reason="fake_failure")
                break
            await self._complete_stage_unchecked(scope, stage.stage_run_id, worker_id, token, crop=run.settings.get("crop"))
            if stage.stage_index == 1:
                self.composition_cache[self._composition_cache_key(scope, run)] = stage
        if run.cancel_requested:
            run.status = PipelineRunStatus.CANCELLED.value
        elif any(item.status == StageRunStatus.QUARANTINED.value for item in run.stage_runs):
            run.status = PipelineRunStatus.QUARANTINED.value
        elif any(item.status == StageRunStatus.FAILED.value for item in run.stage_runs):
            run.status = PipelineRunStatus.FAILED.value
        elif all(item.status in {StageRunStatus.SUCCEEDED.value, StageRunStatus.SKIPPED.value} for item in run.stage_runs):
            run.status = PipelineRunStatus.SUCCEEDED.value
            finals = [item for item in run.stage_runs if item.stage_index == 3 and item.output_refs]
            run.final_output_ref = finals[0].output_refs[-1] if finals else None
        else:
            run.status = PipelineRunStatus.QUEUED.value
        self.runs[(_scope_key(scope), run.pipeline_run_id)] = run
        return run

    def _composition_cache_key(self, scope: ScopeContext, run: PipelineRun) -> tuple[Any, str, str]:
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        # Skip/pin flags are execution policy, not composition content.  They
        # must not prevent identity-neutral reuse.
        settings = {
            key: value
            for key, value in run.settings.items()
            if key not in {"skip_optional_stages", "pin_intermediate"}
        }
        cache_body: dict[str, Any] = {"pattern": plan.pattern_ref.checksum, "settings": settings, "seed": run.seed}
        composition_binding = self._composition_binding_for_plan(plan)
        if composition_binding is not None:
            cache_body["composition_binding"] = composition_binding
        if run.style_binding is not None:
            cache_body["style_binding"] = run.style_binding.model_dump(mode="json")
        return (_scope_key(scope), run.pipeline_id, _digest(cache_body))

    def _make_manifest(
        self,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        output_refs: tuple[PipelineOutputRef, ...],
        *,
        execution_manifest: ExecutionManifest | None = None,
        parameters: Mapping[str, Any] | None = None,
        crop: Any | None = None,
        parent_manifest_id: str | None = None,
    ) -> PipelineManifest:
        if execution_manifest is None:
            # Only the deterministic in-memory store uses this branch.  The
            # PostgreSQL worker supplies the registry-bound manifest returned
            # by its executor and therefore never reaches these fake IDs.
            manifest_id = self._next("man")
            workflow_hash = _digest({"adapter": stage.contract.adapter, "stage": stage.stage_index})
            execution = ExecutionManifest(
                manifest_id=manifest_id,
                run_id=run.run_id,
                scope=scope,
                workflow_definition_id=f"wfd_fake_{stage.stage_type}_0001",
                workflow_version_id=stage.contract.workflow_definition_version,
                workflow_hash=workflow_hash,
                compiled_graph_hash=_digest({"workflow_hash": workflow_hash, "contract": stage.contract.model_dump(mode="json")}),
                compiler_version="pipeline.fake.v1",
                prompt="",
                seed=run.seed,
                input_asset_ids=tuple(
                    ref.asset_id if isinstance(ref, PipelineOutputRef) else ref.ref_id
                    for ref in stage.input_refs
                    if (isinstance(ref, PipelineOutputRef) and ref.asset_id.startswith("ast_"))
                    or (isinstance(ref, PipelineRef) and ref.ref_type == "asset")
                ),
                model_checksums=(),
                custom_nodes=(),
                provenance=(
                    {
                        **(
                            {"style_binding": run.style_binding.model_dump(mode="json")}
                            if run.style_binding is not None
                            else {}
                        ),
                        **(
                            {"identity_binding": run.identity_binding.model_dump(mode="json")}
                            if run.identity_binding is not None and stage.stage_index >= 2
                            else {}
                        ),
                    }
                ),
            )
        else:
            # Preserve the executor's immutable object byte-for-byte at the
            # field level.  Only the surrounding PipelineManifest checksum is
            # derived here; registry IDs/hashes/provenance are not rebuilt.
            execution = execution_manifest
            manifest_id = execution.manifest_id
        body = {
            "manifest_id": manifest_id,
            "run_id": run.run_id,
            "pipeline_run_id": run.pipeline_run_id,
            "stage_run_id": stage.stage_run_id,
            "stage_index": stage.stage_index,
            "stage_type": stage.stage_type,
            "parent_manifest_id": parent_manifest_id,
            "execution_manifest": execution.model_dump(mode="json"),
            "input_refs": [ref.model_dump(mode="json") for ref in stage.input_refs],
            "output_refs": [ref.model_dump(mode="json") for ref in output_refs],
            "parameters": dict(parameters or {}),
            "crop": crop.model_dump(mode="json") if isinstance(crop, BaseModel) else crop,
        }
        if run.style_binding is not None:
            body["style_binding"] = run.style_binding.model_dump(mode="json")
        if run.identity_binding is not None and stage.stage_index >= 2:
            body["identity_binding"] = run.identity_binding.model_dump(mode="json")
        manifest_checksum = _digest(body)
        return PipelineManifest(
            manifest_id=manifest_id,
            run_id=run.run_id,
            pipeline_run_id=run.pipeline_run_id,
            stage_run_id=stage.stage_run_id,
            stage_index=stage.stage_index,
            stage_type=stage.stage_type,
            parent_manifest_id=parent_manifest_id,
            execution_manifest=execution,
            style_binding=run.style_binding,
            identity_binding=run.identity_binding if stage.stage_index >= 2 else None,
            input_refs=stage.input_refs,
            output_refs=output_refs,
            parameters=dict(parameters or {}),
            crop=crop,
            manifest_checksum=manifest_checksum,
        )

    @staticmethod
    def _make_manifest_from_execution(
        run: PipelineRun,
        stage: PipelineStageRun,
        output_refs: tuple[PipelineOutputRef, ...],
        *,
        execution_manifest: ExecutionManifest,
        parameters: Mapping[str, Any] | None = None,
        crop: Any | None = None,
        parent_manifest_id: str | None = None,
    ) -> PipelineManifest:
        """Wrap an executor-owned manifest without rebuilding its contents."""

        manifest = PipelineManifest(
            manifest_id=execution_manifest.manifest_id,
            run_id=run.run_id,
            pipeline_run_id=run.pipeline_run_id,
            stage_run_id=stage.stage_run_id,
            stage_index=stage.stage_index,
            stage_type=stage.stage_type,
            parent_manifest_id=parent_manifest_id,
            execution_manifest=execution_manifest,
            style_binding=run.style_binding,
            identity_binding=run.identity_binding if stage.stage_index >= 2 else None,
            input_refs=stage.input_refs,
            output_refs=output_refs,
            parameters=dict(parameters or {}),
            crop=crop,
            # ``PipelineManifest`` is immutable, so checksum the wrapper only
            # after all output refs are bound.  The nested execution manifest
            # is included verbatim in the digest.
            manifest_checksum="0" * 64,
        )
        return manifest.model_copy(update={"manifest_checksum": _manifest_checksum(manifest)})

    def _make_output(
        self,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        *,
        execution_manifest: ExecutionManifest | None = None,
        parameters: Mapping[str, Any] | None = None,
        crop: Any | None = None,
        parent_manifest_id: str | None = None,
    ) -> tuple[PipelineOutputRef, PipelineManifest]:
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        # Identity is intentionally omitted from stage-1's digest.  This is
        # the invariant that enables a composition to be reused for another
        # Character Identity Pack.
        input_payload = [
            ref.model_dump(mode="json") for ref in stage.input_refs
            if stage.stage_index != 1 or not (isinstance(ref, PipelineRef) and ref.ref_type == "identity")
        ]
        if stage.stage_index == 1 and self._composition_binding_for_plan(plan) is None:
            input_payload = [plan.pattern_ref.model_dump(mode="json")]
        payload: dict[str, Any] = {
            "stage_index": stage.stage_index,
            "stage_type": stage.stage_type,
            "inputs": input_payload,
            "settings": dict(parameters or run.settings),
            "seed": run.seed,
            "pipeline_id": run.pipeline_id,
        }
        # Preserve pre-REUSE-02 output digests when no style is selected;
        # present style pins are deliberately part of the CAS identity.
        if run.style_binding is not None:
            payload["style_binding"] = run.style_binding.model_dump(mode="json")
        if stage.stage_index == 1:
            payload["identity_neutral"] = True
        checksum = _digest(payload)
        asset_id = self._next("ast")
        output_id = self._next("out")
        cas = CasAssetRef(
            asset_id=asset_id,
            checksum=checksum,
            storage_key=f"cas/{checksum}",
            kind="final" if stage.stage_index == 3 else "intermediate",
            stage_run_id=stage.stage_run_id,
            pinned=stage.pinned_intermediate,
            metadata=self._stage_metadata(scope, run, stage, crop),
        )
        output = PipelineOutputRef(
            output_id=output_id,
            asset_id=asset_id,
            checksum=checksum,
            stage_run_id=stage.stage_run_id,
            # A production executor has already allocated the immutable
            # manifest ID.  The fake path uses a placeholder and replaces it
            # once ``_make_manifest`` allocates its local ID below.
            manifest_id=execution_manifest.manifest_id if execution_manifest is not None else "man_placeholder_0001",
            kind="final" if stage.stage_index == 3 else "intermediate",
            source_output_id=next(
                (ref.output_id for ref in stage.input_refs if isinstance(ref, PipelineOutputRef)),
                None,
            ),
            pinned=stage.pinned_intermediate,
            cas_ref=cas,
        )
        if execution_manifest is None:
            manifest = self._make_manifest(
                scope,
                run,
                stage,
                (output,),
                parameters=parameters,
                crop=crop,
                parent_manifest_id=parent_manifest_id,
            )
        else:
            manifest = self._make_manifest_from_execution(
                run,
                stage,
                (output,),
                execution_manifest=execution_manifest,
                parameters=parameters,
                crop=crop,
                parent_manifest_id=parent_manifest_id,
            )
        # Output and CAS refs are immutable.  Rebuild them once with the real
        # manifest ID rather than mutating an already-published object.
        cas = cas.model_copy(update={"metadata": {**cas.metadata, "manifest_id": manifest.manifest_id}})
        output = output.model_copy(update={"manifest_id": manifest.manifest_id, "cas_ref": cas})
        manifest = manifest.model_copy(update={"output_refs": (output,)})
        manifest = manifest.model_copy(update={"manifest_checksum": _manifest_checksum(manifest)})
        return output, manifest

    @staticmethod
    def _stage_metadata(scope: ScopeContext, run: PipelineRun, stage: PipelineStageRun, crop: Any | None) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "stage_index": stage.stage_index,
            "stage_type": stage.stage_type,
            "kind": "final" if stage.stage_index == 3 else "intermediate",
        }
        if stage.stage_index == 1:
            metadata.update({"identity_neutral": True, "composition": "draft", "crop": crop})
        elif stage.stage_index == 2:
            metadata.update({"identity_ref": run.identity_ref.ref_id, "composition_preserved": True})
        else:
            metadata.update({"polish_or_repair": True})
        if run.style_binding is not None:
            metadata["style_binding"] = run.style_binding.model_dump(mode="json")
        if run.identity_binding is not None and stage.stage_index >= 2:
            metadata["identity_binding"] = run.identity_binding.model_dump(mode="json")
        _scan_safe(metadata)
        return metadata

    # ---- reuse, rerun, invalidation, lineage ------------------------------------
    async def rerun_from_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        pipeline_run_id: str,
        *,
        stage_index: int = 2,
        identity_source: PipelineIdentitySource | Mapping[str, Any] | None = None,
        identity_version_id: str | None = None,
        identity_ref: PipelineRef | Mapping[str, Any] | None = None,
        seed: int | None = None,
        settings: Mapping[str, Any] | None = None,
        skip_optional_stages: Iterable[int] = (),
        pin_intermediate: Iterable[int] = (),
        idempotency_key: str | None = None,
        crop: Any | None = None,
        execute: bool = True,
    ) -> PipelineRun:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        if stage_index not in {1, 2, 3}:
            raise ValueError("stage_index must be 1, 2, or 3")
        parent = self._get_run(scope, pipeline_run_id)
        plan = self._lookup_resource(self.plans, scope, parent.pipeline_id, error=PipelineNotFound)
        await self._assert_composition_current(scope, plan)
        await self._assert_style_current(scope, plan)
        if parent.identity_binding is not None and stage_index >= 2:
            await self._assert_identity_current(scope, parent)

        resolved_identity_source: PipelineIdentitySource | None = None
        child_binding: PipelineIdentityBinding | None = parent.identity_binding
        if identity_source is not None:
            if identity_ref is not None or identity_version_id is not None:
                raise InvalidPipelineInput("identity_source cannot be combined with identity_ref")
            resolved_identity_source = self._identity_source_from_value(identity_source)
            if resolved_identity_source.mode == "keep":
                # Keep is a lineage operation, not a selector.  It may only
                # reuse the exact parent binding, never a sibling identity ID.
                if parent.identity_binding is None or resolved_identity_source.source_id != parent.identity_binding.identity_version_id:
                    raise InvalidPipelineInput("identity Keep requires the parent identity binding")
                child_binding = parent.identity_binding
            else:
                # Identity replacement starts at Stage 2.  A repair-only or
                # composition rerun cannot silently alter the character.
                if stage_index != 2:
                    raise InvalidPipelineInput("identity Change requires rerun from Stage 2")
                child_binding = await self._resolve_identity_binding(scope, resolved_identity_source)
            child_identity = child_binding.identity_ref if child_binding is not None else parent.identity_ref
            if child_identity is None:
                raise InvalidPipelineInput("identity binding did not produce an identity reference")
            self._ensure_source(scope, "identity", child_identity.ref_id, child_identity.checksum)
            if child_binding is not None:
                for asset in child_binding.backing_assets:
                    self._ensure_source(scope, "asset", asset.asset_id, asset.checksum)
        else:
            if identity_ref is None and identity_version_id is not None:
                identity_ref = self._ensure_source(scope, "identity", identity_version_id)
            child_identity = parent.identity_ref if identity_ref is None else (
                identity_ref if isinstance(identity_ref, PipelineRef) else PipelineRef.model_validate(identity_ref)
            )
            if child_identity is None:
                raise InvalidPipelineInput("identity reference is required")
            if parent.identity_binding is not None:
                if child_identity != parent.identity_binding.identity_ref:
                    raise InvalidPipelineInput("identity_ref cannot replace a bound identity without identity_source")
                child_binding = parent.identity_binding
                resolved_identity_source = parent.identity_source
            known_identity = self.sources.get(self._source_key(scope, "identity", child_identity.ref_id))
            if known_identity is not None and child_identity.checksum != known_identity:
                raise StaleInputError("identity checksum is stale")
            child_identity = self._ensure_source(scope, "identity", child_identity.ref_id, child_identity.checksum)
            if child_binding is not None:
                for asset in child_binding.backing_assets:
                    self._ensure_source(scope, "asset", asset.asset_id, asset.checksum)
        cfg = dict(settings if settings is not None else parent.settings)
        # Rerun controls may replace ordinary generation settings, but the
        # worker-owned image binding is immutable for the lineage.  Preserve
        # the parent's snapshot and reject any direct caller attempt to swap
        # it, even when this domain method is invoked without the HTTP route.
        if settings is not None:
            parent_settings = parent.settings if isinstance(parent.settings, Mapping) else {}
            for key in (
                "render_profile_id",
                "image_execution_binding",
                "execution_binding",
                "render_profile_image_binding",
            ):
                parent_value = parent_settings.get(key)
                if parent_value is None:
                    continue
                if key in settings and settings[key] != parent_value:
                    raise InvalidPipelineInput("pipeline image binding cannot change during rerun")
                cfg[key] = parent_value
        cfg.pop("skip_optional_stages", None)
        cfg.pop("pin_intermediate", None)
        if crop is not None:
            cfg["crop"] = crop
        idem = idempotency_key or f"rerun-{pipeline_run_id}-{stage_index:02d}-0001"
        body = {
            "parent": pipeline_run_id,
            "stage_index": stage_index,
            "identity": child_identity.model_dump(mode="json"),
            "seed": seed if seed is not None else parent.seed,
            "settings": cfg,
            "skip": tuple(sorted(set(skip_optional_stages))),
            "pin": tuple(sorted(set(pin_intermediate))),
        }
        if resolved_identity_source is not None:
            body["identity_source"] = resolved_identity_source.model_dump(mode="json")
        if child_binding is not None:
            body["identity_binding"] = child_binding.model_dump(mode="json")
        composition_binding = self._composition_binding_for_plan(plan)
        if composition_binding is not None:
            body["composition_binding"] = composition_binding
        if parent.style_binding is not None:
            body["style_binding"] = parent.style_binding.model_dump(mode="json")
        digest = _digest(body)
        key = (_scope_key(scope), pipeline_run_id, idem)
        previous = self.rerun_idempotency.get(key)
        if previous:
            if previous[1] != digest:
                raise IdempotencyConflict("rerun idempotency key conflict")
            return self._lookup_resource(self.runs, scope, previous[0], error=PipelineNotFound)
        child = PipelineRun(
            pipeline_run_id=self._next("prun"),
            run_id=self._next("run"),
            pipeline_id=parent.pipeline_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            identity_source=resolved_identity_source,
            identity_binding=child_binding,
            identity_ref=child_identity,
            style_binding=parent.style_binding,
            status=PipelineRunStatus.QUEUED.value,
            parent_run_id=parent.run_id,
            invalidation_from_stage=stage_index,
            invalidated_stage_indices=tuple(range(stage_index, 4)),
            idempotency_key=idem,
            request_checksum=digest,
            seed=seed if seed is not None else parent.seed,
            settings={**cfg, "skip_optional_stages": tuple(sorted(set(skip_optional_stages))), "pin_intermediate": tuple(sorted(set(pin_intermediate)))},
        )
        self.runs[(_scope_key(scope), child.pipeline_run_id)] = child
        self.rerun_idempotency[key] = (child.pipeline_run_id, digest)
        upstream = tuple(stage for stage in parent.stage_runs if stage.stage_index < stage_index)
        try:
            self._materialize_stage_runs(
                scope,
                child,
                plan,
                skip_optional_stages=skip_optional_stages,
                pin_intermediate=pin_intermediate,
                from_stage=stage_index,
                upstream=upstream,
            )
            # Materialising a child with upstream stage objects is intentional:
            # immutable receipts are retained exactly; the parent is untouched.
            if execute:
                await self._execute_run_for_user(scope, child.pipeline_run_id)
            return child
        except Exception:
            # Rerun materialisation/execution is one aggregate operation.  A
            # failed child must not leave an orphan run, stage rows, or an
            # idempotency winner that replays partial state.
            self.runs.pop((_scope_key(scope), child.pipeline_run_id), None)
            self.rerun_idempotency.pop(key, None)
            for stage_key, stage_value in list(self.stage_runs.items()):
                if stage_key[0] == _scope_key(scope) and stage_value.pipeline_run_id == child.pipeline_run_id:
                    self.stage_runs.pop(stage_key, None)
            raise

    async def invalidate_downstream(
        self,
        scope: ScopeContext | Mapping[str, Any],
        pipeline_run_id: str,
        *,
        from_stage: int,
        reason: str = "upstream_changed",
    ) -> dict[str, Any]:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        if from_stage not in {1, 2, 3}:
            raise ValueError("from_stage must be 1, 2, or 3")
        run = self._get_run(scope, pipeline_run_id)
        affected: list[str] = []
        for stage in run.stage_runs:
            if stage.stage_index >= from_stage and stage.status in {
                StageRunStatus.SUCCEEDED.value,
                StageRunStatus.FAILED.value,
                StageRunStatus.QUARANTINED.value,
            }:
                stage.status = StageRunStatus.QUEUED.value
                stage.output_refs = ()
                stage.manifest = None
                stage.manifest_id = None
                stage.invalidated_reason = reason
                affected.append(stage.stage_run_id)
                self._replace_run_stages(run, stage)
        run.invalidation_from_stage = from_stage
        run.invalidated_stage_indices = tuple(range(from_stage, 4))
        run.status = PipelineRunStatus.QUEUED.value
        run.final_output_ref = None
        return {"from_stage": from_stage, "affected_stage_run_ids": tuple(affected), "reason": reason}

    async def pin_intermediate(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str, stage_index: int) -> PipelineOutputRef:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        run = self._get_run(scope, pipeline_run_id)
        stage = self._stage_by_index(run, stage_index)
        if not stage.output_refs:
            raise InvalidTransition("stage has no output to pin")
        output = stage.output_refs[-1]
        output = output.model_copy(update={"pinned": True, "cas_ref": output.cas_ref.model_copy(update={"pinned": True})})
        stage.output_refs = (output,)
        stage.pinned_intermediate = True
        self.outputs[(_scope_key(scope), output.output_id)] = output
        self.assets[(_scope_key(scope), output.asset_id)] = output.cas_ref
        self._replace_run_stages(run, stage)
        if stage_index == 3:
            run.final_output_ref = output
        return output

    async def invalidate_for_change(
        self,
        scope: ScopeContext | Mapping[str, Any],
        pipeline_run_id: str,
        *,
        change_type: str,
    ) -> dict[str, Any]:
        mapping = {"pattern": 1, "composition": 1, "asset": 1, "style": 1, "identity": 2, "character": 2, "polish": 3, "repair": 3, "workflow": 3, "profile": 3, "seed": 3}
        try:
            start = mapping[change_type.lower()]
        except KeyError:
            raise ValueError("unsupported invalidation change type") from None
        return await self.invalidate_downstream(scope, pipeline_run_id, from_stage=start, reason=change_type)

    async def cancel_run(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str) -> PipelineRun:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        run = self._get_run(scope, pipeline_run_id)
        run.cancel_requested = True
        for stage in run.stage_runs:
            if stage.status in {StageRunStatus.QUEUED.value, StageRunStatus.CLAIMED.value, StageRunStatus.RUNNING.value}:
                stage.status = StageRunStatus.CANCELLED.value
                stage.cancel_requested = True
                stage.lease_owner = None
                stage.lease_expires_at = None
                self._replace_run_stages(run, stage)
        run.status = PipelineRunStatus.CANCELLED.value
        return run

    async def retry_run(
        self,
        scope: ScopeContext | Mapping[str, Any],
        pipeline_run_id: str,
        *,
        execute: bool = True,
    ) -> PipelineRun:
        scope = self._coerce_scope(scope)
        self._require_write(scope)
        run = self._get_run(scope, pipeline_run_id)
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        await self._assert_composition_current(scope, plan)
        await self._assert_style_current(scope, plan)
        for stage in run.stage_runs:
            if stage.status in {StageRunStatus.FAILED.value, StageRunStatus.QUARANTINED.value, StageRunStatus.CANCELLED.value}:
                await self.retry_stage(scope, stage.stage_run_id)
        run.cancel_requested = False
        run.status = PipelineRunStatus.QUEUED.value
        if not execute:
            return run
        return await self._execute_run_for_user(scope, pipeline_run_id)

    async def recover_expired_leases(self, scope: ScopeContext | Mapping[str, Any], *, max_attempts: int = 3) -> tuple[str, ...]:
        """Fence expired stage leases and make them retryable/terminal."""
        scope = self._coerce_scope(scope)
        self._require_write(scope, trusted_worker=True)
        now = datetime.now(timezone.utc)
        recovered: list[str] = []
        for stage in list(self.stage_runs.values()):
            if stage.pipeline_run_id not in {run.pipeline_run_id for run in self.runs.values() if run.workspace_id == scope.workspace_id and run.project_id == (scope.project_id or "") }:
                continue
            if stage.status not in {StageRunStatus.CLAIMED.value, StageRunStatus.RUNNING.value} or not stage.lease_expires_at or stage.lease_expires_at > now:
                continue
            stage.lease_owner = None
            stage.lease_expires_at = None
            stage.error_code = "lease_expired"
            stage.attempt += 1
            stage.status = StageRunStatus.FAILED.value if stage.attempt >= max_attempts else StageRunStatus.QUEUED.value
            run = self._get_run(scope, stage.pipeline_run_id)
            self._replace_run_stages(run, stage)
            if stage.status == StageRunStatus.FAILED.value:
                run.status = PipelineRunStatus.FAILED.value
            recovered.append(stage.stage_run_id)
        return tuple(recovered)

    # ---- retrieval helpers -------------------------------------------------------
    async def get_run(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str) -> PipelineRun:
        return self._get_run(self._coerce_scope(scope), pipeline_run_id)

    async def get_stage(self, scope: ScopeContext | Mapping[str, Any], stage_run_id: str) -> PipelineStageRun:
        return self._get_stage(self._coerce_scope(scope), stage_run_id)

    async def get_manifest(self, scope: ScopeContext | Mapping[str, Any], manifest_id: str) -> PipelineManifest:
        scope = self._coerce_scope(scope)
        return self._lookup_resource(self.manifests, scope, manifest_id, error=PipelineNotFound)

    async def get_output(self, scope: ScopeContext | Mapping[str, Any], output_id: str) -> PipelineOutputRef:
        scope = self._coerce_scope(scope)
        return self._lookup_resource(self.outputs, scope, output_id, error=PipelineNotFound)

    async def get_lineage(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str) -> dict[str, Any]:
        scope = self._coerce_scope(scope)
        run = self._get_run(scope, pipeline_run_id)
        chain: list[dict[str, Any]] = []
        for stage in sorted(run.stage_runs, key=lambda item: item.stage_index, reverse=True):
            chain.append(
                {
                    "stage_index": stage.stage_index,
                    "stage_type": stage.stage_type,
                    "stage_run_id": stage.stage_run_id,
                    "status": stage.status,
                    "inputs": tuple(stage.input_refs),
                    "outputs": tuple(stage.output_refs),
                    "manifest": stage.manifest,
                    "reused_from_stage_run_id": stage.reused_from_stage_run_id,
                }
            )
        return {"pipeline_run_id": run.pipeline_run_id, "run_id": run.run_id, "stages": tuple(chain), "final_output": run.final_output_ref}

    async def list_pipelines(
        self,
        scope: ScopeContext | Mapping[str, Any],
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> tuple[list[PipelinePlan], str | None]:
        scope = self._coerce_scope(scope)
        offset = 0
        if cursor:
            if not cursor.startswith("cur_") or not cursor[4:].isdigit():
                raise ValueError("invalid pipeline cursor")
            offset = int(cursor[4:])
        rows = self._scoped_rows(self.plans, scope)
        rows.sort(key=lambda item: (item.created_at, item.pipeline_id))
        page = rows[offset : offset + limit]
        return page, (f"cur_{offset + limit}" if offset + limit < len(rows) else None)

    async def list_runs(
        self,
        scope: ScopeContext | Mapping[str, Any],
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> tuple[list[PipelineRun], str | None]:
        scope = self._coerce_scope(scope)
        offset = 0
        if cursor:
            if not cursor.startswith("cur_") or not cursor[4:].isdigit():
                raise ValueError("invalid pipeline cursor")
            offset = int(cursor[4:])
        rows = self._scoped_rows(self.runs, scope)
        rows.sort(key=lambda item: (item.created_at, item.pipeline_run_id))
        page = rows[offset : offset + limit]
        return page, (f"cur_{offset + limit}" if offset + limit < len(rows) else None)

    async def process_next(self, scope: ScopeContext | Mapping[str, Any], *, worker_id: str = "wrk_fake_pipeline_0001") -> PipelineRun | None:
        """Claim and deterministically complete one queued stage.

        This is the fake worker boundary.  Production overrides it with a
        PostgreSQL row-lock/fencing implementation, while keeping the same
        public lifecycle semantics for restart and cancellation tests.
        """
        scope = self._coerce_scope(scope)
        self._require_write(scope, trusted_worker=True)
        for run in sorted(
            self._scoped_rows(self.runs, scope),
            key=lambda item: (item.created_at, item.pipeline_run_id),
        ):
            for stage in run.stage_runs:
                if stage.status != StageRunStatus.QUEUED.value or stage.skipped:
                    continue
                claimed = await self.claim_stage(scope, stage.stage_run_id, worker_id)
                await self.start_stage(scope, stage.stage_run_id, worker_id, claimed.fencing_token)
                await self.complete_stage(
                    scope,
                    stage.stage_run_id,
                    worker_id,
                    claimed.fencing_token,
                    parameters=_stage_parameters(run.settings),
                    crop=run.settings.get("crop"),
                )
                if all(item.status in {StageRunStatus.SUCCEEDED.value, StageRunStatus.SKIPPED.value} for item in run.stage_runs):
                    run.status = PipelineRunStatus.SUCCEEDED.value
                    finals = [item for item in run.stage_runs if item.stage_index == 3 and item.output_refs]
                    run.final_output_ref = finals[0].output_refs[-1] if finals else None
                return run
        return None


class ComfyPipelineExecutor:
    """Compatibility bridge for the production :class:`PipelineExecutor`.

    ``PostgresPipelineStore`` historically received this small adapter from
    the API process.  It submitted a semantic envelope to Comfy and then
    raised ``PipelineError`` while waiting for a worker to ingest the output.
    That behaviour made the store's ``process_next`` path permanently
    ``pending`` even when a real registry/CAS executor was available.

    The worker's :class:`~generation_studio.pipeline_executor.PipelineExecutor`
    is now the single execution implementation.  This class deliberately
    remains a thin compatibility seam: callers may inject that executor (or
    expose it as ``adapter.pipeline_executor``), and the bridge forwards the
    typed ``PipelineExecutionReceipt`` unchanged.  When no production
    executor is configured it fails closed *before* contacting Comfy; it never
    creates a placeholder manifest, fake checksum, or synthetic output.
    """

    def __init__(
        self,
        adapter: Any,
        *,
        executor: Any | None = None,
        production_executor: Any | None = None,
    ):
        if executor is not None and production_executor is not None and executor is not production_executor:
            raise ValueError("executor and production_executor must refer to the same object")
        self.adapter = adapter
        self.executor = production_executor if production_executor is not None else executor

    def _production_executor(self) -> Any:
        """Resolve the one registry/CAS-backed executor for this bridge.

        The API and worker processes can construct their own dependency graph,
        so this seam accepts either an explicit executor or an adapter-owned
        one.  Generic Comfy adapters do not satisfy this contract by
        themselves; treating ``submit`` as sufficient would reintroduce the
        old ``output pending`` placeholder path.
        """

        candidate = self.executor
        if candidate is None:
            candidate = getattr(self.adapter, "pipeline_executor", None)
        if candidate is None and not callable(getattr(self.adapter, "submit", None)):
            # A caller may pass an already-constructed PipelineExecutor as the
            # sole argument.  Distinguish it from a plain Comfy adapter by
            # requiring the worker-owned stage method and the absence of the
            # low-level provider submit seam.
            candidate = self.adapter if callable(getattr(self.adapter, "execute_stage", None)) else None
        if candidate is self:
            candidate = None
        if candidate is None:
            raise PipelineError(
                "production pipeline executor is not configured; "
                "wire PipelineExecutor with Workflow Registry and CAS"
            )
        if not any(
            callable(getattr(candidate, name, None))
            for name in ("execute_stage", "run_stage", "execute")
        ):
            raise PipelineError("production pipeline executor does not expose execute_stage")
        return candidate

    async def execute_stage(
        self,
        *,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        parameters: Mapping[str, Any] | None = None,
        crop: Any | None = None,
    ) -> PipelineExecutionReceipt:
        executor = self._production_executor()
        execute_stage = next(
            getattr(executor, name)
            for name in ("execute_stage", "run_stage", "execute")
            if callable(getattr(executor, name, None))
        )
        # The production executor owns workflow resolution/compilation,
        # Comfy submit/poll/cancel, CAS ingest, canonical output lineage, and
        # the exact ExecutionManifest.  Do not reconstruct or amend any of
        # those values in this compatibility layer.
        result = execute_stage(
            scope=scope,
            run=run,
            stage=stage,
            parameters=parameters,
            crop=crop,
        )
        if hasattr(result, "__await__"):
            result = await result
        output, execution_manifest = _executor_completion_parts(result)
        if output is None or execution_manifest is None:
            raise PipelineError(
                "production pipeline executor returned no typed output/manifest"
            )
        return result

    # Names used by worker adapters that call stage runners directly.
    run_stage = execute_stage
    execute = execute_stage


class PostgresPipelineStore(InMemoryPipelineStore):
    """PostgreSQL-backed Pipeline repository.

    The typed in-memory projection is intentionally retained as a request
    cache, but every mutation is persisted as immutable JSON snapshots in one
    SQLAlchemy transaction.  ``load_scope`` reconstructs all plans, runs,
    stage receipts, manifests, outputs, source checksums and idempotency maps
    after an API/worker restart; production never silently falls back to the
    fake store.
    """

    is_fake = False

    def __init__(self, session_factory: Any, executor: Any | None = None):
        self.session_factory = session_factory
        super().__init__(
            composition_source_resolver=self._resolve_canonical_composition_source,
            style_source_resolver=self._resolve_canonical_style_source,
            identity_source_resolver=self._resolve_canonical_identity_source,
        )
        # A production Comfy/CAS executor is required for stage completion.
        # ``None`` is intentionally fail-closed rather than synthesizing the
        # deterministic in-memory artifact used by the fake store.
        self.executor = executor
        self._hydrated_scopes: set[tuple[str, str]] = set()
        # Pipeline DTOs intentionally do not expose ownership.  Keep the
        # server-owned principal column alongside each aggregate so a request
        # from another member can never rewrite it during ``_persist``.
        self._owners: dict[str, dict[str, str]] = {
            "plan": {}, "source": {}, "run": {}, "stage": {},
            "manifest": {}, "output": {},
        }

    @staticmethod
    def _scope_pair(scope: ScopeContext) -> tuple[str, str]:
        return (scope.workspace_id, scope.project_id or "")

    def _current_checksum(self, scope: ScopeContext, ref_type: str, ref_id: str) -> str:
        """Return a checksum from the durable Pipeline source registry only.

        The in-memory implementation intentionally has a deterministic
        fallback for contract tests.  A PostgreSQL worker must never invent a
        checksum from its own principal/session, because that would make an
        owner-created snapshot fail after a process restart or worker handoff.
        Missing rows therefore fail closed before a lease/attempt can be
        acquired.
        """

        canonical = _normalise_ref_type(ref_type)
        direct = self.sources.get((_scope_key(scope), canonical, ref_id))
        if direct is not None:
            return direct
        for key, checksum in self.sources.items():
            if not isinstance(key, tuple) or len(key) != 3 or key[1:] != (canonical, ref_id):
                continue
            if self._scope_key_visible(key[0], scope):
                return checksum
        raise StaleInputError(f"{canonical}:{ref_id} pipeline source registry entry is missing")

    @staticmethod
    def _pattern_version_from_record(row: Any) -> PatternVersion:
        """Reconstruct a domain PatternVersion without trusting row.checksum."""

        definition = dict(getattr(row, "definition_json", {}) or {})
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

    @staticmethod
    def _identity_version_from_record(row: Any) -> CharacterIdentityVersion:
        """Reconstruct and validate a domain CharacterIdentityVersion row."""

        refs = tuple(IdentityReference.model_validate(value) for value in (row.references_json or ()))
        stored_checksum = str(getattr(row, "checksum", "") or "")
        if stored_checksum == "0" * 64:
            stored_checksum = ""
        return CharacterIdentityVersion(
            version_id=row.id,
            pack_id=row.pack_id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            version=row.version,
            references=refs,
            traits=tuple(row.traits_json or ()),
            must_preserve=tuple(row.must_preserve_json or ()),
            may_vary=tuple(row.may_vary_json or ()),
            avoid=tuple(row.avoid_json or ()),
            prompt=row.prompt,
            negative_prompt=row.negative_prompt,
            lora_asset_id=row.lora_asset_id,
            strategy_profile_id=getattr(row, "strategy_profile_id", None),
            checksum=stored_checksum,
            successor_version_id=row.successor_version_id,
            status=row.status,
            immutable=True,
            created_at=row.created_at,
            published_at=row.published_at,
        )

    async def _resolve_explicit_pattern_ref(
        self,
        scope: ScopeContext,
        value: PipelineRef | Mapping[str, Any] | str,
    ) -> PipelineRef:
        """Resolve a client Pattern ref against the scoped Core row."""

        supplied_checksum: str | None = None
        role: str | None = None
        if isinstance(value, PipelineRef):
            ref = value
            supplied_checksum = ref.checksum
            role = ref.role
        elif isinstance(value, Mapping):
            ref = PipelineRef.model_validate(value)
            supplied_checksum = ref.checksum
            role = ref.role
        else:
            ref = None
            value = str(value)
        ref_id = ref.ref_id if ref is not None else str(value)
        if ref is not None and ref.ref_type != "pattern":
            raise InvalidPipelineInput("pattern_ref must be a pattern reference")
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")

        from sqlalchemy import select
        from .models import PatternVersionRecord

        async with self.session_factory() as session:
            row = await session.scalar(
                select(PatternVersionRecord).where(
                    PatternVersionRecord.id == ref_id,
                    PatternVersionRecord.workspace_id == scope.workspace_id,
                    PatternVersionRecord.project_id == scope.project_id,
                )
            )
        if row is None:
            raise PipelineNotFound(ref_id)
        if not bool(row.immutable):
            raise InvalidPipelineInput("pattern version is not immutable")
        try:
            version = self._pattern_version_from_record(row)
            canonical_checksum = pattern_version_reference_checksum(version)
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("pattern version is invalid") from exc
        if supplied_checksum is not None and supplied_checksum != canonical_checksum:
            raise StaleInputError("pattern checksum is stale")
        return PipelineRef(ref_type="pattern", ref_id=ref_id, checksum=canonical_checksum, role=role)

    async def _resolve_explicit_identity_ref(
        self,
        scope: ScopeContext,
        value: PipelineRef | Mapping[str, Any] | str,
    ) -> PipelineRef:
        """Resolve a client Identity ref against the scoped Core row."""

        supplied_checksum: str | None = None
        role: str | None = None
        if isinstance(value, PipelineRef):
            ref = value
            supplied_checksum = ref.checksum
            role = ref.role
        elif isinstance(value, Mapping):
            ref = PipelineRef.model_validate(value)
            supplied_checksum = ref.checksum
            role = ref.role
        else:
            ref = None
            value = str(value)
        ref_id = ref.ref_id if ref is not None else str(value)
        if ref is not None and ref.ref_type != "identity":
            raise InvalidPipelineInput("identity_ref must be an identity reference")
        if scope.project_id is None:
            raise ScopeViolation("project scope is required")

        from sqlalchemy import select
        from .models import CharacterIdentityVersionRecord

        async with self.session_factory() as session:
            row = await session.scalar(
                select(CharacterIdentityVersionRecord).where(
                    CharacterIdentityVersionRecord.id == ref_id,
                    CharacterIdentityVersionRecord.workspace_id == scope.workspace_id,
                    CharacterIdentityVersionRecord.project_id == scope.project_id,
                )
            )
        if row is None:
            raise PipelineNotFound(ref_id)
        if not bool(row.immutable):
            raise InvalidPipelineInput("identity version is not immutable")
        try:
            version = self._identity_version_from_record(row)
            canonical_checksum = version.checksum
        except (TypeError, ValueError) as exc:
            raise InvalidPipelineInput("identity version is invalid") from exc
        if supplied_checksum is not None and supplied_checksum != canonical_checksum:
            raise StaleInputError("identity checksum is stale")
        return PipelineRef(ref_type="identity", ref_id=ref_id, checksum=canonical_checksum, role=role)

    def _seed_pipeline_source(self, scope: ScopeContext, ref: PipelineRef, *, owner: str) -> PipelineRef:
        """Register a canonical source and retain its aggregate owner."""

        canonical = self._ensure_source(scope, ref.ref_type, ref.ref_id, ref.checksum)
        owner_key = f"{canonical.ref_type}:{canonical.ref_id}"
        self._owners["source"].setdefault(owner_key, owner)
        return canonical

    async def _prepare_mutation_sources(
        self,
        scope: ScopeContext,
        method: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Resolve and seed explicit Pattern/Identity refs before a mutation.

        ``load_scope`` has already replaced the process projection when this
        runs.  Seeding here ensures the inherited domain method sees the
        canonical checksum while ``_persist`` writes the source row before
        its Plan/Run aggregate in one commit.
        """

        if method == "create_pipeline":
            payload = args[0] if args else None
            if isinstance(payload, PipelinePlan):
                canonical = await self._resolve_explicit_pattern_ref(scope, payload.pattern_ref)
                self._seed_pipeline_source(scope, canonical, owner=scope.principal_id)
                if canonical != payload.pattern_ref:
                    document = payload.model_dump(mode="json")
                    document["pattern_ref"] = canonical.model_dump(mode="json")
                    document["plan_checksum"] = "0" * 64
                    payload = PipelinePlan.model_validate(document)
                return (payload, *args[1:]), kwargs
            body = dict(payload) if isinstance(payload, Mapping) else {}
            raw_ref = body.get("pattern_ref")
            if raw_ref is None:
                raw_ref = body.get("pattern_version_id") or body.get("pattern_id")
            if raw_ref is not None:
                canonical = await self._resolve_explicit_pattern_ref(scope, raw_ref)
                self._seed_pipeline_source(scope, canonical, owner=scope.principal_id)
                body["pattern_ref"] = canonical.model_dump(mode="json")
                return (body, *args[1:]), kwargs
            return args, kwargs

        if method in {"create_run", "rerun_from_stage"}:
            if not args:
                return args, kwargs
            pipeline_or_run_id = str(args[0])
            if method == "create_run":
                plan = self._lookup_resource(self.plans, scope, pipeline_or_run_id, error=PipelineNotFound)
                owner = self._owners["plan"].get(plan.pipeline_id, scope.principal_id)
            else:
                parent = self._get_run(scope, pipeline_or_run_id)
                plan = self._lookup_resource(self.plans, scope, parent.pipeline_id, error=PipelineNotFound)
                owner = self._owners["run"].get(parent.pipeline_run_id, scope.principal_id)

            canonical_pattern = await self._resolve_explicit_pattern_ref(scope, plan.pattern_ref)
            if canonical_pattern.checksum != plan.pattern_ref.checksum:
                raise StaleInputError("pattern checksum is stale")
            self._seed_pipeline_source(scope, canonical_pattern, owner=owner)

            next_kwargs = dict(kwargs)
            raw_identity_source = next_kwargs.get("identity_source")
            if raw_identity_source is not None:
                identity_source = self._identity_source_from_value(raw_identity_source)
                if method == "create_run" and identity_source.mode == "keep":
                    raise InvalidPipelineInput("root identity Keep requires a parent run")
                if method == "rerun_from_stage" and identity_source.mode == "keep":
                    if parent.identity_binding is None or identity_source.source_id != parent.identity_binding.identity_version_id:
                        raise InvalidPipelineInput("identity Keep requires the parent identity binding")
                    binding = parent.identity_binding
                else:
                    binding = await self._resolve_identity_binding(scope, identity_source)
                identity_ref = binding.identity_ref
                self._seed_pipeline_source(scope, identity_ref, owner=owner)
                for asset in binding.backing_assets:
                    self._seed_pipeline_source(
                        scope,
                        PipelineRef(ref_type="asset", ref_id=asset.asset_id, checksum=asset.checksum),
                        owner=owner,
                    )
                next_kwargs["identity_source"] = identity_source
                # A browser intent and a compatibility identity_ref are
                # mutually exclusive; the inherited method derives the latter
                # from the server binding.
                next_kwargs.pop("identity_ref", None)
                next_kwargs.pop("identity_version_id", None)
            else:
                raw_identity = next_kwargs.get("identity_ref")
                if raw_identity is None:
                    raw_identity = next_kwargs.get("identity_version_id")
                if raw_identity is None and method == "rerun_from_stage":
                    raw_identity = parent.identity_ref
                if raw_identity is not None:
                    canonical_identity = await self._resolve_explicit_identity_ref(scope, raw_identity)
                    self._seed_pipeline_source(scope, canonical_identity, owner=owner)
                    next_kwargs["identity_ref"] = canonical_identity
            return args, next_kwargs

        return args, kwargs

    async def _resolve_canonical_composition_source(
        self,
        scope: ScopeContext | Mapping[str, Any],
        source_type: str,
        source_id: str,
    ) -> Mapping[str, Any]:
        """Resolve REUSE-01 from existing scoped immutable Studio rows."""

        scope_obj = self._coerce_scope(scope)
        if scope_obj.project_id is None:
            raise ScopeViolation("project scope is required")

        from sqlalchemy import select
        from .models import Asset, OutputVersion, PatternVersionRecord

        async with self.session_factory() as session:
            async def resolve_asset(asset_id: str) -> PipelineRef:
                row = await session.scalar(
                    select(Asset).where(
                        Asset.id == asset_id,
                        Asset.workspace_id == scope_obj.workspace_id,
                        Asset.project_id == scope_obj.project_id,
                    )
                )
                if row is None:
                    raise PipelineNotFound(asset_id)
                checksum = str(row.checksum or "")
                if (
                    str(row.state) != "ready"
                    or not str(row.mime_type or "").lower().startswith("image/")
                    or _HEX64.fullmatch(checksum) is None
                ):
                    raise InvalidPipelineInput("composition Asset is not a ready canonical image")
                return PipelineRef(ref_type="asset", ref_id=str(row.id), checksum=checksum)

            async def resolve_output(output_version_id: str) -> tuple[PipelineRef, PipelineRef]:
                row = await session.scalar(
                    select(OutputVersion).where(
                        OutputVersion.id == output_version_id,
                        OutputVersion.workspace_id == scope_obj.workspace_id,
                        OutputVersion.project_id == scope_obj.project_id,
                    )
                )
                if row is None:
                    raise PipelineNotFound(output_version_id)
                checksum = str(row.checksum or "")
                if not bool(row.immutable) or _HEX64.fullmatch(checksum) is None:
                    raise InvalidPipelineInput("composition OutputVersion is not immutable")
                asset = await resolve_asset(str(row.asset_id))
                if asset.checksum != checksum:
                    raise InvalidPipelineInput("composition OutputVersion checksum does not match its Asset")
                return (
                    PipelineRef(ref_type="output", ref_id=str(row.id), checksum=checksum),
                    asset,
                )

            if source_type == "asset":
                asset = await resolve_asset(source_id)
                return {"source_ref": asset, "resolved_asset_ref": asset}

            if source_type == "output_version":
                source_ref, asset = await resolve_output(source_id)
                return {"source_ref": source_ref, "resolved_asset_ref": asset}

            if source_type == "pattern_version":
                row = await session.scalar(
                    select(PatternVersionRecord).where(
                        PatternVersionRecord.id == source_id,
                        PatternVersionRecord.workspace_id == scope_obj.workspace_id,
                        PatternVersionRecord.project_id == scope_obj.project_id,
                    )
                )
                if row is None:
                    raise PipelineNotFound(source_id)
                if not bool(row.immutable):
                    raise InvalidPipelineInput("composition PatternVersion is not immutable")
                try:
                    pattern_version = self._pattern_version_from_record(row)
                    checksum = pattern_version_reference_checksum(pattern_version)
                except (TypeError, ValueError) as exc:
                    raise InvalidPipelineInput("composition PatternVersion is invalid") from exc

                asset: PipelineRef | None = None
                row_source_type = str(row.source_type) if row.source_type is not None else None
                if row_source_type is None:
                    if row.source_asset_id is not None or row.source_output_version_id is not None:
                        raise InvalidPipelineInput("composition PatternVersion lineage is malformed")
                elif row_source_type == "asset":
                    if row.source_asset_id is None or row.source_output_version_id is not None:
                        raise InvalidPipelineInput("composition PatternVersion Asset lineage is malformed")
                    asset = await resolve_asset(str(row.source_asset_id))
                elif row_source_type == "output_version":
                    if row.source_output_version_id is None or row.source_asset_id is not None:
                        raise InvalidPipelineInput("composition PatternVersion OutputVersion lineage is malformed")
                    _output, asset = await resolve_output(str(row.source_output_version_id))
                else:
                    raise InvalidPipelineInput("composition PatternVersion source type is unsupported")

                return {
                    "source_ref": PipelineRef(
                        ref_type="pattern",
                        ref_id=str(row.id),
                        checksum=checksum,
                    ),
                    "resolved_asset_ref": asset,
                }

            raise InvalidPipelineInput("composition source type is unsupported")

    async def _resolve_canonical_style_source(
        self,
        scope: ScopeContext | Mapping[str, Any],
        source_type: str,
        source_id: str,
    ) -> Mapping[str, Any]:
        """Resolve REUSE-02 against scoped immutable Asset/Output/Pattern rows.

        Style bindings intentionally share the existing Core tables rather
        than adding a parallel queue or migration.  The source checksum is
        the immutable version checksum; a backing Asset (when present) keeps
        its own CAS checksum because an OutputVersion/PatternVersion semantic
        checksum need not equal the media bytes checksum.
        """

        scope_obj = self._coerce_scope(scope)
        if scope_obj.project_id is None:
            raise ScopeViolation("project scope is required")

        from sqlalchemy import select
        from .models import Asset, OutputVersion, PatternVersionRecord

        async with self.session_factory() as session:
            async def resolve_asset(asset_id: str) -> PipelineRef:
                row = await session.scalar(
                    select(Asset).where(
                        Asset.id == asset_id,
                        Asset.workspace_id == scope_obj.workspace_id,
                        Asset.project_id == scope_obj.project_id,
                    )
                )
                if row is None:
                    raise PipelineNotFound(asset_id)
                checksum = str(row.checksum or "")
                if (
                    str(row.state) != "ready"
                    or not str(row.mime_type or "").lower().startswith("image/")
                    or _HEX64.fullmatch(checksum) is None
                ):
                    raise InvalidPipelineInput("style Asset is not a ready canonical image")
                return PipelineRef(ref_type="asset", ref_id=str(row.id), checksum=checksum)

            async def resolve_output(output_version_id: str) -> tuple[PipelineRef, PipelineRef]:
                row = await session.scalar(
                    select(OutputVersion).where(
                        OutputVersion.id == output_version_id,
                        OutputVersion.workspace_id == scope_obj.workspace_id,
                        OutputVersion.project_id == scope_obj.project_id,
                    )
                )
                if row is None:
                    raise PipelineNotFound(output_version_id)
                checksum = str(row.checksum or "")
                if not bool(row.immutable) or _HEX64.fullmatch(checksum) is None:
                    raise InvalidPipelineInput("style OutputVersion is not immutable")
                asset = await resolve_asset(str(row.asset_id))
                return PipelineRef(ref_type="output", ref_id=str(row.id), checksum=checksum), asset

            if source_type == "asset":
                asset = await resolve_asset(source_id)
                return {"source_ref": asset, "resolved_asset_ref": asset}
            if source_type == "output_version":
                source_ref, asset = await resolve_output(source_id)
                return {"source_ref": source_ref, "resolved_asset_ref": asset}
            if source_type != "pattern_version":
                raise InvalidPipelineInput("style source type is unsupported")

            row = await session.scalar(
                select(PatternVersionRecord).where(
                    PatternVersionRecord.id == source_id,
                    PatternVersionRecord.workspace_id == scope_obj.workspace_id,
                    PatternVersionRecord.project_id == scope_obj.project_id,
                )
            )
            if row is None:
                raise PipelineNotFound(source_id)
            if not bool(row.immutable):
                raise InvalidPipelineInput("style PatternVersion is not immutable")
            try:
                pattern_version = self._pattern_version_from_record(row)
                checksum = pattern_version_reference_checksum(pattern_version)
            except (TypeError, ValueError) as exc:
                raise InvalidPipelineInput("style PatternVersion is invalid") from exc

            asset: PipelineRef | None = None
            row_source_type = str(row.source_type) if row.source_type is not None else None
            if row_source_type is None:
                if row.source_asset_id is not None or row.source_output_version_id is not None:
                    raise InvalidPipelineInput("style PatternVersion lineage is malformed")
            elif row_source_type == "asset":
                if row.source_asset_id is None or row.source_output_version_id is not None:
                    raise InvalidPipelineInput("style PatternVersion Asset lineage is malformed")
                asset = await resolve_asset(str(row.source_asset_id))
            elif row_source_type == "output_version":
                if row.source_output_version_id is None or row.source_asset_id is not None:
                    raise InvalidPipelineInput("style PatternVersion OutputVersion lineage is malformed")
                _output, asset = await resolve_output(str(row.source_output_version_id))
            else:
                raise InvalidPipelineInput("style PatternVersion source type is unsupported")
            return {
                "source_ref": PipelineRef(ref_type="pattern", ref_id=str(row.id), checksum=checksum),
                "resolved_asset_ref": asset,
            }

    async def _resolve_canonical_identity_source(
        self,
        scope: ScopeContext | Mapping[str, Any],
        source_type: str,
        source_id: str,
    ) -> Mapping[str, Any]:
        """Resolve a published Identity Version and all approved backing Assets.

        The query predicates include workspace/project on every Core table.  A
        missing or cross-scope row intentionally has the same not-found result
        so callers cannot probe another tenant's identity catalogue.
        """

        scope_obj = self._coerce_scope(scope)
        if source_type != "identity_version" or scope_obj.project_id is None:
            raise PipelineNotFound(source_id)

        from sqlalchemy import select
        from .models import Asset, CharacterIdentityPackRecord, CharacterIdentityVersionRecord

        async with self.session_factory() as session:
            version_row = await session.scalar(
                select(CharacterIdentityVersionRecord).where(
                    CharacterIdentityVersionRecord.id == source_id,
                    CharacterIdentityVersionRecord.workspace_id == scope_obj.workspace_id,
                    CharacterIdentityVersionRecord.project_id == scope_obj.project_id,
                )
            )
            if version_row is None:
                raise PipelineNotFound(source_id)
            pack_row = await session.scalar(
                select(CharacterIdentityPackRecord).where(
                    CharacterIdentityPackRecord.id == version_row.pack_id,
                    CharacterIdentityPackRecord.workspace_id == scope_obj.workspace_id,
                    CharacterIdentityPackRecord.project_id == scope_obj.project_id,
                )
            )
            if pack_row is None:
                raise PipelineNotFound(source_id)
            if (
                not bool(version_row.immutable)
                or str(version_row.status).lower() != "published"
                or str(pack_row.status).lower() != "published"
            ):
                raise InvalidPipelineInput("identity version is not a published immutable pack")

            try:
                version = self._identity_version_from_record(version_row)
            except (TypeError, ValueError) as exc:
                raise InvalidPipelineInput("identity version is invalid") from exc
            if version.status != "published" or not version.immutable:
                raise InvalidPipelineInput("identity version is not published")

            # Only approved, non-rejected references participate in generation;
            # rejected editorial history must not make an otherwise published
            # version unusable.  Masks and the optional version LoRA are still
            # concrete CAS dependencies and are pinned below.
            asset_requirements: dict[str, set[tuple[str, str]]] = {}
            for identity_ref in version.references:
                if not identity_ref.approved or identity_ref.rejected:
                    continue
                # Reference and mask bytes are image inputs.  Keep this
                # requirement separate from the optional LoRA dependency,
                # which is intentionally allowed to use a non-image MIME
                # type.  If one Asset is reused for both roles, the stricter
                # image requirement wins.
                source_role = str(getattr(identity_ref.role, "value", identity_ref.role) or "reference")
                asset_requirements.setdefault(identity_ref.asset_id, set()).add(("reference", source_role))
                if identity_ref.mask_asset_id:
                    asset_requirements.setdefault(identity_ref.mask_asset_id, set()).add(("mask", "mask"))
            if version.lora_asset_id:
                # ``source_role`` is reserved for IdentityReference semantic
                # roles.  LoRA is a transport/model role only and has no
                # corresponding IdentityReferenceRole enum value.
                asset_requirements.setdefault(version.lora_asset_id, set()).add(("lora", ""))
            asset_ids = sorted(asset_requirements)
            if not asset_ids:
                raise InvalidPipelineInput("published identity has no approved backing Assets")

            assets: list[dict[str, str]] = []
            for asset_id in asset_ids:
                asset_row = await session.scalar(
                    select(Asset).where(
                        Asset.id == asset_id,
                        Asset.workspace_id == scope_obj.workspace_id,
                        Asset.project_id == scope_obj.project_id,
                    )
                )
                if asset_row is None:
                    raise PipelineNotFound(asset_id)
                checksum = str(asset_row.checksum or "")
                if str(asset_row.state).lower() != "ready" or _HEX64.fullmatch(checksum) is None:
                    raise InvalidPipelineInput("identity backing Asset is not ready")
                roles = asset_requirements[asset_id]
                if len(roles) != 1:
                    # A single CAS object cannot safely be both a reference
                    # and a mask/LoRA input: the provider topology would be
                    # ambiguous after restart.  Require the identity author
                    # to publish distinct role-specific Assets instead.
                    raise InvalidPipelineInput("identity backing Asset has ambiguous roles")
                role, source_role = next(iter(roles))
                if role in {"reference", "mask"} and not str(asset_row.mime_type or "").lower().startswith("image/"):
                    raise InvalidPipelineInput("identity reference and mask Assets must be images")
                assets.append(
                    {
                        "asset_id": asset_id,
                        "checksum": checksum,
                        "role": role,
                        "source_role": source_role or None,
                    }
                )

            source_ref = PipelineRef(
                ref_type="identity",
                ref_id=str(version.version_id),
                checksum=version.checksum,
            )
            return {
                "source_ref": source_ref,
                "identity_version_ref": source_ref,
                "identity_version_id": str(version.version_id),
                "identity_version_checksum": version.checksum,
                "backing_assets": assets,
                "workspace_id": scope_obj.workspace_id,
                "project_id": scope_obj.project_id,
                "status": "published",
                "immutable": True,
                "pack_status": "published",
                "ready": True,
            }

    def _observe_id(self, value: str) -> None:
        try:
            self._serial = max(self._serial, int(value.rsplit("_", 1)[1], 16))
        except (ValueError, IndexError):
            return

    async def load_scope(self, scope: ScopeContext | Mapping[str, Any]) -> None:
        scope = self._coerce_scope(scope)
        pair = self._scope_pair(scope)
        from sqlalchemy import select
        from .models import (
            PipelineManifestRecord,
            PipelineOutputRecord,
            PipelinePlanRecord,
            PipelineRunRecord,
            PipelineSourceRecord,
            PipelineStageRunRecord,
        )

        async with self.session_factory() as session:
            def scoped(model: Any) -> Any:
                stmt = select(model).where(model.workspace_id == pair[0], model.project_id == pair[1])
                if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
                    stmt = stmt.where(model.principal_id == scope.principal_id)
                return stmt

            plans = (await session.scalars(scoped(PipelinePlanRecord))).all()
            sources = (await session.scalars(scoped(PipelineSourceRecord))).all()
            runs = (await session.scalars(scoped(PipelineRunRecord))).all()
            manifests = (await session.scalars(scoped(PipelineManifestRecord))).all()
            outputs = (await session.scalars(scoped(PipelineOutputRecord))).all()
            # Stage rows are queried as an integrity check; run_json remains
            # the canonical aggregate snapshot and carries stage manifests.
            await session.scalars(scoped(PipelineStageRunRecord))

        scope_key = _scope_key(scope)
        # DB rows are authoritative across workers/restarts.  Replace the
        # scoped projection on every read rather than treating the first
        # hydration as a process-local cache forever.
        for mapping in (self.plans, self.sources, self.runs, self.stage_runs, self.manifests, self.outputs, self.assets):
            for key in list(mapping):
                if key[0] == scope_key:
                    mapping.pop(key, None)
        for key in list(self.plan_idempotency):
            if key and isinstance(key[0], tuple) and key[0][1:3] == pair:
                self.plan_idempotency.pop(key, None)
        for key in list(self.run_idempotency):
            if key and isinstance(key[0], tuple) and key[0][1:3] == pair:
                self.run_idempotency.pop(key, None)
        for key in list(self.rerun_idempotency):
            if key and isinstance(key[0], tuple) and key[0][1:3] == pair:
                self.rerun_idempotency.pop(key, None)
        for row in plans:
            plan = PipelinePlan.model_validate(row.plan_json)
            self.plans[(scope_key, plan.pipeline_id)] = plan
            self._owners["plan"][plan.pipeline_id] = str(row.principal_id)
            self.plan_idempotency[(scope_key, plan.idempotency_key)] = (plan.pipeline_id, plan.plan_checksum)
            self._observe_id(plan.pipeline_id)
        for row in sources:
            self.sources[(scope_key, str(row.ref_type), str(row.ref_id))] = str(row.checksum)
            self._owners["source"][f"{row.ref_type}:{row.ref_id}"] = str(row.principal_id)
            self._observe_id(str(row.id))
            if str(row.ref_type) == "asset":
                try:
                    self.assets[(scope_key, str(row.ref_id))] = CasAssetRef(
                        asset_id=str(row.ref_id),
                        checksum=str(row.checksum),
                        storage_key=f"cas/{row.checksum}",
                        kind="source",
                        metadata=dict(row.metadata_json or {}),
                    )
                except ValueError:
                    pass
        root_to_pipeline: dict[str, str] = {}
        for row in runs:
            run = PipelineRun.model_validate(row.run_json)
            self.runs[(scope_key, run.pipeline_run_id)] = run
            self._owners["run"][run.pipeline_run_id] = str(row.principal_id)
            self.run_idempotency[(scope_key, run.pipeline_id, run.idempotency_key)] = (run.pipeline_run_id, run.request_checksum)
            self._observe_id(run.pipeline_run_id)
            self._observe_id(run.run_id)
            root_to_pipeline[run.run_id] = run.pipeline_run_id
            for stage in run.stage_runs:
                self.stage_runs[(scope_key, stage.stage_run_id)] = stage
                self._owners["stage"][stage.stage_run_id] = str(row.principal_id)
                self._observe_id(stage.stage_run_id)
                if stage.manifest is not None:
                    self.manifests[(scope_key, stage.manifest.manifest_id)] = stage.manifest
                    self._owners["manifest"][stage.manifest.manifest_id] = str(row.principal_id)
                for output in stage.output_refs:
                    self.outputs[(scope_key, output.output_id)] = output
                    self._owners["output"][output.output_id] = str(row.principal_id)
                    self.assets[(scope_key, output.asset_id)] = output.cas_ref
                    self._observe_id(output.output_id)
                    self._observe_id(output.asset_id)
        # Rerun idempotency is keyed by the parent pipeline-run ID in memory,
        # while PostgreSQL persists the child row's ``parent_run_id`` as the
        # parent root Run ID.  Reconstruct this index during every hydrate so
        # same-key reruns replay after an API/worker restart instead of
        # colliding with the durable unique constraint and surfacing 409.
        for row in runs:
            run = PipelineRun.model_validate(row.run_json)
            if run.parent_run_id:
                parent_pipeline_id = root_to_pipeline.get(run.parent_run_id)
                if parent_pipeline_id is not None:
                    self.rerun_idempotency[
                        (scope_key, parent_pipeline_id, run.idempotency_key)
                    ] = (run.pipeline_run_id, run.request_checksum)
        # Rows are authoritative if an older snapshot omitted nested refs.
        for row in manifests:
            try:
                manifest = PipelineManifest.model_validate(row.manifest_json)
                self.manifests[(scope_key, manifest.manifest_id)] = manifest
                self._owners["manifest"][manifest.manifest_id] = str(row.principal_id)
            except ValueError:
                continue
        for row in outputs:
            try:
                output = PipelineOutputRef.model_validate(row.output_json)
                self.outputs[(scope_key, output.output_id)] = output
                self._owners["output"][output.output_id] = str(row.principal_id)
                self.assets[(scope_key, output.asset_id)] = output.cas_ref
            except ValueError:
                continue
        self._hydrated_scopes.add(pair)

    async def _persist(self, scope: ScopeContext) -> None:
        from .models import (
            PipelineManifestRecord,
            PipelineOutputRecord,
            PipelinePlanRecord,
            PipelineRunRecord,
            PipelineSourceRecord,
            PipelineStageRunRecord,
        )

        scope_key = _scope_key(scope)
        pair = self._scope_pair(scope)
        async with self.session_factory() as session:
            for (source_scope, ref_type, ref_id), checksum in self.sources.items():
                if not self._scope_key_visible(source_scope, scope):
                    continue
                cas = self.assets.get((scope_key, ref_id))
                source_id = _digest({"scope": pair, "type": ref_type, "id": ref_id})[:64]
                owner = self._owners["source"].get(f"{ref_type}:{ref_id}", scope.principal_id)
                existing_source = await session.get(PipelineSourceRecord, source_id)
                if existing_source is not None:
                    existing_owner = str(getattr(existing_source, "principal_id", "") or "")
                    if not existing_owner:
                        # A legacy nullable owner is not safe to claim from a
                        # different request context.  Keep the source
                        # fail-closed until an operator performs an
                        # authoritative ownership backfill.
                        raise ScopeViolation("pipeline source ownership is missing")
                    if existing_owner != owner:
                        raise ScopeViolation("pipeline source ownership conflict")
                    if existing_owner != scope.principal_id and str(getattr(existing_source, "checksum", "")) != checksum:
                        # Administrative reads may hydrate another principal's
                        # immutable source, but a checksum change is still a
                        # mutation by a different principal and must not
                        # rewrite that source's durable lineage.
                        raise ScopeViolation("pipeline source is owned by another principal")
                    owner = existing_owner
                await session.merge(
                    PipelineSourceRecord(
                        id=source_id,
                        principal_id=owner,
                        workspace_id=pair[0],
                        project_id=pair[1],
                        ref_type=ref_type,
                        ref_id=ref_id,
                        checksum=checksum,
                        metadata_json=dict(cas.metadata if cas is not None else {}),
                    )
                )
            for (key, _), plan in self.plans.items():
                if key != scope_key:
                    continue
                body = plan.model_dump(mode="json")
                await session.merge(PipelinePlanRecord(
                    id=plan.pipeline_id,
                    principal_id=self._owners["plan"].get(plan.pipeline_id, scope.principal_id),
                    workspace_id=pair[0], project_id=pair[1],
                    pattern_ref_json=plan.pattern_ref.model_dump(mode="json"),
                    stage_contracts_json=[item.model_dump(mode="json") for item in plan.stage_contracts],
                    plan_json=body, idempotency_key=plan.idempotency_key,
                    plan_checksum=plan.plan_checksum,
                ))
            for (key, _), run in self.runs.items():
                if key != scope_key:
                    continue
                body = run.model_dump(mode="json")
                await session.merge(PipelineRunRecord(
                    id=run.pipeline_run_id,
                    principal_id=self._owners["run"].get(run.pipeline_run_id, scope.principal_id),
                    workspace_id=pair[0], project_id=pair[1],
                    pipeline_id=run.pipeline_id, run_id=run.run_id,
                    parent_run_id=run.parent_run_id, status=run.status,
                    request_checksum=run.request_checksum,
                    idempotency_key=run.idempotency_key,
                    identity_ref_json=run.identity_ref.model_dump(mode="json"),
                    run_json=body,
                ))
                for stage in run.stage_runs:
                    # Partial reruns carry immutable upstream stage snapshots
                    # in the child Run JSON, but those StageRun/Manifest/
                    # Output rows remain owned by the parent run.  Persisting
                    # the copied IDs again would move their composite FK to
                    # the child (or race the parent's manifest) and mutate the
                    # very lineage the rerun promises to preserve.
                    if stage.pipeline_run_id != run.pipeline_run_id:
                        continue
                    await session.merge(PipelineStageRunRecord(
                        id=stage.stage_run_id,
                        principal_id=self._owners["stage"].get(stage.stage_run_id, self._owners["run"].get(run.pipeline_run_id, scope.principal_id)),
                        workspace_id=pair[0], project_id=pair[1],
                        pipeline_run_id=run.pipeline_run_id,
                        stage_index=stage.stage_index, status=stage.status,
                        stage_json=stage.model_dump(mode="json"),
                        fencing_token=stage.fencing_token,
                        lease_owner=stage.lease_owner,
                        lease_expires_at=stage.lease_expires_at,
                    ))
                    if stage.manifest is not None:
                        manifest = stage.manifest
                        await session.merge(PipelineManifestRecord(
                            id=manifest.manifest_id,
                            principal_id=self._owners["manifest"].get(manifest.manifest_id, self._owners["run"].get(run.pipeline_run_id, scope.principal_id)),
                            workspace_id=pair[0], project_id=pair[1],
                            pipeline_run_id=run.pipeline_run_id,
                            stage_run_id=stage.stage_run_id,
                            manifest_checksum=manifest.manifest_checksum,
                            parent_manifest_id=manifest.parent_manifest_id,
                            manifest_json=manifest.model_dump(mode="json"),
                        ))
                    for output in stage.output_refs:
                        await session.merge(PipelineOutputRecord(
                            id=output.output_id,
                            principal_id=self._owners["output"].get(output.output_id, self._owners["run"].get(run.pipeline_run_id, scope.principal_id)),
                            workspace_id=pair[0], project_id=pair[1],
                            pipeline_run_id=run.pipeline_run_id,
                            stage_run_id=stage.stage_run_id,
                            manifest_id=output.manifest_id,
                            asset_id=output.asset_id,
                            checksum=output.checksum,
                            output_json=output.model_dump(mode="json"),
                            pinned=output.pinned,
                        ))
            await session.commit()
        self._hydrated_scopes.add(pair)

    async def _mutate(self, scope: ScopeContext | Mapping[str, Any], method: str, *args: Any, **kwargs: Any) -> Any:
        scope_obj = self._coerce_scope(scope)
        await self.load_scope(scope_obj)
        args, kwargs = await self._prepare_mutation_sources(scope_obj, method, tuple(args), dict(kwargs))
        if method in {"create_run", "rerun_from_stage", "retry_run"} and kwargs.get("execute", True):
            # PostgreSQL workers own stage execution.  The fake convenience
            # path is never invoked by a durable mutation, even when an API
            # caller omits the optional ``execute`` flag.
            kwargs = {**kwargs, "execute": False}
        result = await getattr(super(), method)(scope_obj, *args, **kwargs)
        # Aggregate DTOs do not expose principal ownership.  When an
        # administrative caller creates a Run or rerun, retain the owning
        # principal of its parent Plan/Run instead of assigning the row to the
        # caller merely because that caller performed the mutation.
        if method == "create_run":
            owner = self._owners["plan"].get(getattr(result, "pipeline_id", ""), scope_obj.principal_id)
            self._owners["run"][getattr(result, "pipeline_run_id", "")] = owner
            for stage in getattr(result, "stage_runs", ()):
                self._owners["stage"][stage.stage_run_id] = owner
        elif method == "rerun_from_stage":
            parent_id = getattr(result, "parent_run_id", None)
            owner = self._owners["run"].get(parent_id, scope_obj.principal_id)
            self._owners["run"][getattr(result, "pipeline_run_id", "")] = owner
            for stage in getattr(result, "stage_runs", ()):
                self._owners["stage"][stage.stage_run_id] = owner
        try:
            await self._persist(scope_obj)
        except Exception as exc:
            # A concurrent worker may have won a scoped unique idempotency
            # insert after this process built its aggregate.  Discard the
            # local projection, rehydrate the winner, and replay only when
            # the canonical digest matches; a changed body remains a typed
            # 409 conflict rather than leaking an IntegrityError/500.
            from sqlalchemy.exc import IntegrityError

            if not isinstance(exc, IntegrityError):
                raise
            await self.load_scope(scope_obj)
            if method == "create_pipeline":
                idem = getattr(result, "idempotency_key", None)
                previous = self.plan_idempotency.get((_scope_key(scope_obj), idem)) if idem else None
                if previous is not None:
                    if previous[1] != getattr(result, "plan_checksum", None):
                        raise IdempotencyConflict("pipeline idempotency key was reused with a different body") from exc
                    return self.plans[(_scope_key(scope_obj), previous[0])]
            elif method == "create_run":
                idem = getattr(result, "idempotency_key", None)
                pipeline_id = getattr(result, "pipeline_id", None)
                previous = self.run_idempotency.get((_scope_key(scope_obj), pipeline_id, idem)) if idem and pipeline_id else None
                if previous is not None:
                    if previous[1] != getattr(result, "request_checksum", None):
                        raise IdempotencyConflict("pipeline run idempotency key was reused with a different body") from exc
                    return self.runs[(_scope_key(scope_obj), previous[0])]
            elif method == "rerun_from_stage":
                idem = getattr(result, "idempotency_key", None)
                parent_id = getattr(result, "parent_run_id", None)
                previous = self.rerun_idempotency.get((_scope_key(scope_obj), parent_id, idem)) if idem and parent_id else None
                if previous is not None:
                    if previous[1] != getattr(result, "request_checksum", None):
                        raise IdempotencyConflict("pipeline rerun idempotency key was reused with a different body") from exc
                    return self.runs[(_scope_key(scope_obj), previous[0])]
            raise
        return result

    async def _persist_shared_final_output(
        self,
        session: Any,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        output: PipelineOutputRef,
    ) -> None:
        """Project a completed Pipeline final into the shared media ledger.

        Pipeline stages have their own manifest/output tables, but the
        Library/Compare surfaces read the shared ``runs``/``outputs``/
        ``output_versions``/``gallery_items`` tables.  Only the final stage is
        projected: ``execution_manifests`` intentionally permits one manifest
        per run, while intermediate stage lineage remains in ``pipeline_*``.
        All rows are written in the caller's stage transaction, so retries are
        deterministic and cannot expose a partial shared projection.
        """
        if stage.stage_index != 3 or output.kind != "final":
            return

        from sqlalchemy import select
        from .models import (
            Asset,
            CharacterIdentityVersionRecord,
            ExecutionManifest as ExecutionManifestRecord,
            GalleryItemRecord,
            IdempotencyKey,
            Output as OutputRecord,
            OutputVersion as OutputVersionRecord,
            PatternVersionRecord,
            Run as RunRecord,
        )

        pair = self._scope_pair(scope)
        owner = self._owners["run"].get(run.pipeline_run_id, scope.principal_id)
        cas = output.cas_ref
        metadata = dict(cas.metadata or {})
        mime_type = str(metadata.get("mime_type") or "application/octet-stream")[:127]
        byte_size_raw = metadata.get("byte_size", 0)
        try:
            byte_size = max(0, int(byte_size_raw))
        except (TypeError, ValueError):
            byte_size = 0

        # The Pipeline run id is deliberately reused as the shared Run id so
        # the submitted ExecutionManifest and OutputVersion retain one stable
        # lineage key.  A deterministic idempotency row makes process-restart
        # retries safe without colliding with user-created queue Runs.
        shared_run = await session.scalar(
            select(RunRecord).where(
                RunRecord.id == run.run_id,
                RunRecord.workspace_id == pair[0],
                RunRecord.project_id == pair[1],
            ).with_for_update()
        )
        if shared_run is None:
            idem_key = f"pipeline-{run.run_id}"
            idem_id = "idem_" + hashlib.sha256(idem_key.encode("utf-8")).hexdigest()[:32]
            idem = await session.scalar(
                select(IdempotencyKey).where(
                    IdempotencyKey.id == idem_id,
                    IdempotencyKey.workspace_id == pair[0],
                    IdempotencyKey.project_id == pair[1],
                ).with_for_update()
            )
            if idem is None:
                idem = IdempotencyKey(
                    id=idem_id,
                    principal_id=owner,
                    workspace_id=pair[0],
                    project_id=pair[1],
                    key=idem_key,
                    request_digest=run.request_checksum,
                    response_json={"run_id": run.run_id, "pipeline_run_id": run.pipeline_run_id},
                )
                session.add(idem)
                await session.flush()
            elif idem.request_digest != run.request_checksum:
                raise IdempotencyConflict("pipeline shared Run idempotency digest changed")
            shared_run = RunRecord(
                id=run.run_id,
                principal_id=owner,
                workspace_id=pair[0],
                project_id=pair[1],
                idempotency_key=idem.key,
                request_digest=run.request_checksum,
                request_json={
                    "source": "pipeline",
                    "pipeline_run_id": run.pipeline_run_id,
                    "pipeline_id": run.pipeline_id,
                    "pipeline_stage_run_id": stage.stage_run_id,
                    "pipeline_pattern_version_id": (
                        self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound).pattern_ref.ref_id
                    ),
                    "pipeline_identity_version_id": (
                        run.identity_ref.ref_id if run.identity_ref is not None else None
                    ),
                },
                status="queued",
                idempotency_id=idem.id,
            )
            session.add(shared_run)
            await session.flush()
        else:
            if str(shared_run.principal_id) != str(owner):
                raise ScopeViolation("pipeline shared Run ownership conflict")
            request_snapshot = shared_run.request_json if isinstance(shared_run.request_json, Mapping) else {}
            if (
                shared_run.request_digest != run.request_checksum
                or request_snapshot.get("source") != "pipeline"
                or request_snapshot.get("pipeline_run_id") != run.pipeline_run_id
                or request_snapshot.get("pipeline_id") != run.pipeline_id
            ):
                raise IdempotencyConflict("pipeline shared Run semantic lineage changed")

        execution = stage.manifest.execution_manifest if stage.manifest is not None else None
        if execution is None:
            raise InvalidPipelineInput("final pipeline stage is missing execution manifest")
        manifest_row = await session.scalar(
            select(ExecutionManifestRecord).where(
                ExecutionManifestRecord.id == execution.manifest_id,
                ExecutionManifestRecord.workspace_id == pair[0],
                ExecutionManifestRecord.project_id == pair[1],
            ).with_for_update()
        )
        canonical_execution = execution.model_dump(mode="json")
        if manifest_row is None:
            manifest_row = ExecutionManifestRecord(
                id=execution.manifest_id,
                run_id=run.run_id,
                workspace_id=pair[0],
                project_id=pair[1],
                executor_kind=execution.executor_kind,
                workflow_definition_id=execution.workflow_definition_id,
                workflow_version_id=execution.workflow_version_id,
                workflow_hash=execution.workflow_hash,
                compiled_graph_hash=execution.compiled_graph_hash,
                compiler_version=execution.compiler_version,
                provider_id=execution.provider_id,
                model_id=execution.model_id,
                prompt_pin_json=(execution.prompt_pin.model_dump(mode="json") if execution.prompt_pin is not None else None),
                manifest_json=canonical_execution,
                immutable=True,
            )
            session.add(manifest_row)
            await session.flush()
        elif manifest_row.manifest_json != canonical_execution:
            raise IdempotencyConflict("pipeline execution manifest is immutable and does not match")

        asset = await session.scalar(
            select(Asset).where(
                Asset.id == output.asset_id,
                Asset.workspace_id == pair[0],
                Asset.project_id == pair[1],
            ).with_for_update()
        )
        if asset is not None:
            # A retry may find the shared Asset by its deterministic ID.  Do
            # not treat that existence as sufficient: the CAS object and all
            # immutable media metadata must still match the current final
            # output before the shared lineage is reused.
            if (
                asset.checksum != output.checksum
                or asset.state != "ready"
                or asset.storage_key != cas.storage_key
                or str(asset.mime_type).lower() != mime_type.lower()
                or int(asset.byte_size) != byte_size
            ):
                raise IdempotencyConflict("pipeline shared Asset metadata changed")
        if asset is None:
            existing_by_checksum = await session.scalar(
                select(Asset).where(
                    Asset.workspace_id == pair[0],
                    Asset.project_id == pair[1],
                    Asset.checksum == output.checksum,
                ).with_for_update()
            )
            if existing_by_checksum is not None:
                # CAS publication is content-addressed while Asset IDs are
                # transient.  A rerun or a second pipeline may therefore
                # produce a fresh ``ast_*`` for bytes already represented in
                # the shared ledger; converge to the canonical checksum row
                # after applying the same immutable metadata fence above.
                if (
                    existing_by_checksum.state != "ready"
                    or existing_by_checksum.storage_key != cas.storage_key
                    or str(existing_by_checksum.mime_type).lower() != mime_type.lower()
                    or int(existing_by_checksum.byte_size) != byte_size
                ):
                    raise IdempotencyConflict("pipeline shared Asset checksum metadata changed")
                asset = existing_by_checksum
            else:
                asset = Asset(
                    id=output.asset_id,
                    workspace_id=pair[0],
                    project_id=pair[1],
                    checksum=output.checksum,
                    mime_type=mime_type,
                    byte_size=byte_size,
                    storage_key=cas.storage_key,
                    state="ready",
                    source="pipeline",
                    metadata_json=metadata,
                    provenance_json={"pipeline_run_id": run.pipeline_run_id, "stage_run_id": stage.stage_run_id},
                )
            if existing_by_checksum is None:
                session.add(asset)
                await session.flush()

        output_row = await session.scalar(
            select(OutputRecord).where(
                OutputRecord.id == output.output_id,
                OutputRecord.workspace_id == pair[0],
                OutputRecord.project_id == pair[1],
            ).with_for_update()
        )
        if output_row is None:
            output_row = OutputRecord(
                id=output.output_id,
                workspace_id=pair[0],
                project_id=pair[1],
                asset_id=asset.id,
                run_id=run.run_id,
                # Shared Output.stage_run_id has a Run FK and cannot carry a
                # pipeline ``sgr_*`` identifier; stage lineage is retained in
                # PipelineOutputRecord and provenance_json instead.
                stage_run_id=None,
                manifest_id=manifest_row.id,
                source_output_id=None,
                checksum=output.checksum,
                winner=False,
            )
            session.add(output_row)
            await session.flush()
        elif (str(output_row.asset_id), str(output_row.run_id), str(output_row.manifest_id), str(output_row.checksum)) != (str(asset.id), run.run_id, str(manifest_row.id), output.checksum):
            raise IdempotencyConflict("pipeline shared Output lineage changed")

        output_version_id = "outv_" + hashlib.sha256(output.output_id.encode("utf-8")).hexdigest()[:32]
        output_version = await session.scalar(
            select(OutputVersionRecord).where(
                OutputVersionRecord.id == output_version_id,
                OutputVersionRecord.workspace_id == pair[0],
                OutputVersionRecord.project_id == pair[1],
            ).with_for_update()
        )
        if output_version is None:
            output_version = OutputVersionRecord(
                id=output_version_id,
                workspace_id=pair[0],
                project_id=pair[1],
                schema_version="1.0",
                output_id=output_row.id,
                version=1,
                asset_id=asset.id,
                run_id=run.run_id,
                manifest_id=manifest_row.id,
                checksum=output.checksum,
                provenance_json={
                    "source": "pipeline",
                    "pipeline_run_id": run.pipeline_run_id,
                    "pipeline_stage_run_id": stage.stage_run_id,
                    "pipeline_output_id": output.output_id,
                    "source_pipeline_output_id": output.source_output_id,
                    "cas_metadata": metadata,
                },
                immutable=True,
            )
            session.add(output_version)
            await session.flush()
        elif (str(output_version.output_id), str(output_version.asset_id), str(output_version.run_id), str(output_version.manifest_id), str(output_version.checksum)) != (str(output_row.id), str(asset.id), run.run_id, str(manifest_row.id), output.checksum):
            raise IdempotencyConflict("pipeline OutputVersion lineage changed")

        # Gallery references are optional on source lineage.  Populate only
        # rows that exist in this scope so a pipeline can still complete when
        # a legacy source record was imported without identity metadata.
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        pattern_id = plan.pattern_ref.ref_id
        pattern_exists = await session.scalar(
            select(PatternVersionRecord.id).where(
                PatternVersionRecord.id == pattern_id,
                PatternVersionRecord.workspace_id == pair[0],
                PatternVersionRecord.project_id == pair[1],
            )
        )
        identity_id = run.identity_ref.ref_id if run.identity_ref is not None else None
        identity_exists = None
        if identity_id is not None:
            identity_exists = await session.scalar(
                select(CharacterIdentityVersionRecord.id).where(
                    CharacterIdentityVersionRecord.id == identity_id,
                    CharacterIdentityVersionRecord.workspace_id == pair[0],
                    CharacterIdentityVersionRecord.project_id == pair[1],
                )
            )
        gallery_id = "gal_" + hashlib.sha256(output.output_id.encode("utf-8")).hexdigest()[:32]
        gallery = await session.scalar(
            select(GalleryItemRecord).where(
                GalleryItemRecord.id == gallery_id,
                GalleryItemRecord.workspace_id == pair[0],
                GalleryItemRecord.project_id == pair[1],
            ).with_for_update()
        )
        if gallery is None:
            session.add(GalleryItemRecord(
                id=gallery_id,
                workspace_id=pair[0],
                project_id=pair[1],
                asset_id=asset.id,
                output_version_id=output_version.id,
                run_id=run.run_id,
                pattern_version_id=str(pattern_exists) if pattern_exists is not None else None,
                identity_version_id=str(identity_exists) if identity_exists is not None else None,
                kind="final",
                checksum=output.checksum,
                winner=False,
            ))
        elif (str(gallery.asset_id), str(gallery.output_version_id), str(gallery.run_id)) != (str(asset.id), str(output_version.id), run.run_id):
            raise IdempotencyConflict("pipeline Gallery lineage changed")

        shared_run.status = "succeeded"
        shared_run.manifest_id = manifest_row.id
        shared_run.output_version_id = output_version.id
        shared_run.request_json = {
            **(shared_run.request_json or {}),
            "output_asset_ids": [asset.id],
            "output_version_ids": [output_version.id],
        }
        await session.flush()

    async def _persist_stage_transaction(self, session: Any, scope: ScopeContext, stage: PipelineStageRun, run: PipelineRun) -> None:
        """Persist a stage aggregate while its row lock is held.

        Pipeline workers must never perform the state transition in the
        process-local projection and then open a second transaction.  This
        helper is intentionally small and uses the same SQLAlchemy session as
        the ``SELECT .. FOR UPDATE SKIP LOCKED`` in the lifecycle methods.
        """
        from .models import PipelineManifestRecord, PipelineOutputRecord, PipelineRunRecord, PipelineStageRunRecord

        pair = self._scope_pair(scope)
        stage_row = await session.get(PipelineStageRunRecord, stage.stage_run_id)
        if stage_row is None:
            # A scoped SELECT is performed by the caller; this is only a
            # defensive guard for adapters with a stale identity map.
            raise StageNotFound(stage.stage_run_id)
        stage_row.status = stage.status
        stage_row.stage_json = stage.model_dump(mode="json")
        stage_row.fencing_token = stage.fencing_token
        stage_row.lease_owner = stage.lease_owner
        stage_row.lease_expires_at = stage.lease_expires_at
        run_row = await session.get(PipelineRunRecord, run.pipeline_run_id)
        if run_row is not None:
            run_row.status = run.status
            run_row.run_json = run.model_dump(mode="json")
            run_row.fencing_token = getattr(run_row, "fencing_token", 0)
            run_row.lease_owner = getattr(run_row, "lease_owner", None)
            run_row.lease_expires_at = getattr(run_row, "lease_expires_at", None)
        if stage.manifest is not None:
            manifest = stage.manifest
            await session.merge(PipelineManifestRecord(
                id=manifest.manifest_id,
                principal_id=self._owners["manifest"].get(manifest.manifest_id, self._owners["run"].get(run.pipeline_run_id, scope.principal_id)),
                workspace_id=pair[0], project_id=pair[1],
                pipeline_run_id=run.pipeline_run_id,
                stage_run_id=stage.stage_run_id,
                manifest_checksum=manifest.manifest_checksum,
                parent_manifest_id=manifest.parent_manifest_id,
                manifest_json=manifest.model_dump(mode="json"),
            ))
            for output in stage.output_refs:
                await session.merge(PipelineOutputRecord(
                    id=output.output_id,
                    principal_id=self._owners["output"].get(output.output_id, self._owners["run"].get(run.pipeline_run_id, scope.principal_id)),
                    workspace_id=pair[0], project_id=pair[1],
                    pipeline_run_id=run.pipeline_run_id,
                    stage_run_id=stage.stage_run_id,
                    manifest_id=output.manifest_id,
                    asset_id=output.asset_id,
                    checksum=output.checksum,
                    output_json=output.model_dump(mode="json"),
                    pinned=output.pinned,
                ))
                await self._persist_shared_final_output(session, scope, run, stage, output)

    async def _locked_stage_transition(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        operation: str,
        *args: Any,
        **kwargs: Any,
    ) -> PipelineStageRun:
        """Run a stage mutation under a database row lock and CAS fence."""
        from sqlalchemy import select
        from .models import PipelineRunRecord, PipelineStageRunRecord

        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        await self.load_scope(scope_obj)
        pair = self._scope_pair(scope_obj)
        async with self.session_factory() as session:
            # ``skip_locked`` lets a second worker move on instead of
            # duplicating a stage while the first worker owns its lease.
            row = await session.scalar(
                select(PipelineStageRunRecord)
                .where(
                    PipelineStageRunRecord.id == stage_run_id,
                    PipelineStageRunRecord.workspace_id == pair[0],
                    PipelineStageRunRecord.project_id == pair[1],
                )
                .with_for_update(skip_locked=True)
            )
            if row is None:
                raise StageNotFound(stage_run_id)
            # Stage status/fence alone is not enough to establish readiness:
            # a downstream row may still be queued while its upstream output
            # is being committed by another worker.  Lock the aggregate row,
            # hydrate the authoritative run snapshot, and evaluate
            # dependencies in the same transaction before any claim side
            # effect.  This closes the claim-vs-upstream-commit race across
            # worker processes/restarts.
            run_row = await session.scalar(
                select(PipelineRunRecord)
                .where(
                    PipelineRunRecord.id == row.pipeline_run_id,
                    PipelineRunRecord.workspace_id == pair[0],
                    PipelineRunRecord.project_id == pair[1],
                )
                .with_for_update(skip_locked=False)
            )
            if run_row is None:
                raise PipelineNotFound(str(row.pipeline_run_id))
            authoritative_run = self._sync_run_snapshot_from_row(scope_obj, run_row)
            current = self._get_stage(scope_obj, stage_run_id)
            # Compare the row we locked with the process projection before any
            # transition.  A stale worker must not overwrite a newer lease or
            # terminal/cancelled state from another process.
            if (
                str(row.status) != str(current.status)
                or int(row.fencing_token or 0) != int(current.fencing_token)
                or row.lease_owner != current.lease_owner
                or (row.lease_expires_at is not None and current.lease_expires_at is not None and row.lease_expires_at != current.lease_expires_at)
            ):
                raise FencingError("database stage fence does not match process snapshot")
            if operation == "claim_stage" and not self._stage_dependencies_ready(authoritative_run, current):
                raise _PipelineStageNotReady(
                    "stage is waiting for upstream stage outputs"
                )
            # The transition functions validate the in-memory state and
            # fencing token.  The locked row is the authoritative CAS guard;
            # no other process can update this stage until commit/rollback.
            try:
                if operation == "claim_stage":
                    result = await InMemoryPipelineStore.claim_stage(self, scope_obj, stage_run_id, *args, **kwargs)
                elif operation == "start_stage":
                    result = await InMemoryPipelineStore.start_stage(self, scope_obj, stage_run_id, *args, **kwargs)
                elif operation == "complete_stage":
                    result = await self._complete_stage_with_executor(scope_obj, stage_run_id, *args, **kwargs)
                elif operation == "cancel_stage_worker":
                    worker_id = args[0] if args else kwargs.get("worker_id")
                    fencing_token = args[1] if len(args) > 1 else kwargs.get("fencing_token")
                    result = await InMemoryPipelineStore._cancel_stage_unchecked(
                        self,
                        scope_obj,
                        stage_run_id,
                        worker_id=worker_id,
                        fencing_token=fencing_token,
                    )
                else:  # pragma: no cover - private helper guard
                    raise InvalidTransition(f"unsupported locked pipeline operation: {operation}")
                run = self._get_run(scope_obj, result.pipeline_run_id)
                if operation == "complete_stage":
                    # Stage transitions are persisted one row at a time.  The
                    # inherited domain method updates the completed stage and
                    # downstream input refs, but the PostgreSQL aggregate
                    # status must be recomputed before the same transaction
                    # commits so a three-stage run cannot remain ``running``
                    # after all stages have succeeded.
                    statuses = {item.status for item in run.stage_runs}
                    if run.cancel_requested or any(
                        item.status == StageRunStatus.CANCELLED.value
                        for item in run.stage_runs
                    ):
                        run.status = PipelineRunStatus.CANCELLED.value
                    elif StageRunStatus.QUARANTINED.value in statuses:
                        run.status = PipelineRunStatus.QUARANTINED.value
                    elif StageRunStatus.FAILED.value in statuses:
                        run.status = PipelineRunStatus.FAILED.value
                    elif all(
                        item.status in {
                            StageRunStatus.SUCCEEDED.value,
                            StageRunStatus.SKIPPED.value,
                        }
                        for item in run.stage_runs
                    ):
                        run.status = PipelineRunStatus.SUCCEEDED.value
                        finals = [
                            item
                            for item in run.stage_runs
                            if item.stage_index == 3 and item.output_refs
                        ]
                        run.final_output_ref = finals[0].output_refs[-1] if finals else None
                    else:
                        run.status = PipelineRunStatus.RUNNING.value
                await self._persist_stage_transaction(session, scope_obj, result, run)
                await session.commit()
                return result
            except StaleInputError as exc:
                if operation in {"claim_stage", "complete_stage"}:
                    # Snapshot rejection must be durable.  Without this
                    # row-lock-local commit, the SQL transaction rolls back
                    # the in-memory quarantine and every worker retries the
                    # same queued stage forever.
                    stale_stage = self._get_stage(scope_obj, stage_run_id)
                    stale_run = self._get_run(scope_obj, stale_stage.pipeline_run_id)
                    stale_stage.status = StageRunStatus.QUARANTINED.value
                    stale_stage.error_code = "stale_input"
                    stale_stage.error_detail = str(exc)
                    stale_stage.lease_owner = None
                    stale_stage.lease_expires_at = None
                    self._replace_run_stages(stale_run, stale_stage)
                    stale_run.status = PipelineRunStatus.QUARANTINED.value
                    await self._persist_stage_transaction(session, scope_obj, stale_stage, stale_run)
                    await session.commit()
                raise

    async def _complete_stage_with_executor(
        self,
        scope: ScopeContext,
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
        **kwargs: Any,
    ) -> PipelineStageRun:
        """Complete a stage only from a configured production executor.

        The executor owns Comfy submission and CAS ingestion.  It returns a
        typed completion receipt containing a ``PipelineOutputRef`` and the
        registry-bound ``ExecutionManifest``; the domain method then validates
        lineage and persists that exact manifest.  No fake checksum/artifact
        is generated on the PostgreSQL path.
        """
        if self.executor is None:
            raise PipelineError("pipeline executor is not configured")
        stage = self._get_stage(scope, stage_run_id)
        run = self._get_run(scope, stage.pipeline_run_id)
        plan = self._lookup_resource(self.plans, scope, run.pipeline_id, error=PipelineNotFound)
        await self._assert_style_current(scope, plan)
        # Identity bindings are immutable CAS pins for Stage 2+ work.  Re-
        # resolve the version and every backing Asset while the stage row lock
        # is held, immediately before invoking the external provider, so a
        # mutation after claim cannot produce a side effect from stale bytes.
        if stage.stage_index >= 2:
            await self._assert_identity_current(scope, run)
        execute_stage = getattr(self.executor, "execute_stage", None) or getattr(self.executor, "run_stage", None) or getattr(self.executor, "execute", None)
        if execute_stage is None:
            raise PipelineError("pipeline executor does not expose execute_stage")
        output = execute_stage(scope=scope, run=run, stage=stage, parameters=kwargs.get("parameters"), crop=kwargs.get("crop"))
        if hasattr(output, "__await__"):
            output = await output
        output, execution_manifest = _executor_completion_parts(output)
        if output is None:
            raise PipelineError("pipeline executor returned no typed output")
        if execution_manifest is None:
            # PipelineExecutor versions predating PipelineExecutionReceipt
            # still expose the real workflow registry.  Reconstructing this
            # narrow manifest is safe only from that immutable registry (never
            # from stage contract adapter names or fake hashes), and preserves
            # the provider-assigned manifest ID carried by the output.
            execution_manifest = await self._registry_execution_manifest(
                scope,
                run,
                stage,
                output,
                parameters=kwargs.get("parameters"),
            )
        if execution_manifest is None:
            raise PipelineError("pipeline executor returned no execution manifest")
        if execution_manifest.workflow_definition_id.startswith("wfd_fake_") or execution_manifest.compiler_version == "pipeline.fake.v1":
            raise PipelineError("pipeline executor returned a fake execution manifest")
        return await InMemoryPipelineStore.complete_stage(
            self,
            scope,
            stage_run_id,
            worker_id,
            fencing_token,
            output=output,
            execution_manifest=execution_manifest,
            strict_executor_output=True,
            parameters=kwargs.get("parameters"),
            crop=kwargs.get("crop"),
        )

    async def _registry_execution_manifest(
        self,
        scope: ScopeContext,
        run: PipelineRun,
        stage: PipelineStageRun,
        output: PipelineOutputRef,
        *,
        parameters: Mapping[str, Any] | None = None,
    ) -> ExecutionManifest | None:
        """Build a real manifest from a verified registry for legacy receipts.

        This compatibility path is intentionally fail-closed.  It requires a
        registry record with immutable hashes and never consults the stage's
        adapter name, local files, or caller-supplied graph.  New executors
        should return :class:`PipelineExecutionReceipt` directly so all
        provenance (including provider-specific settings) survives unchanged.
        """

        metadata = dict(output.cas_ref.metadata or {})
        registry = getattr(self.executor, "workflow_registry", None)
        try:
            from .workflow import PostgresWorkflowRegistry as WorkflowPostgresWorkflowRegistry
        except Exception:
            WorkflowPostgresWorkflowRegistry = None
        try:
            # The production executor keeps a thin, independently imported
            # registry adapter for its worker boundary.  It performs the same
            # immutable/active/runtime-smoke checks as the workflow module's
            # registry, but is a distinct Python class.
            from .pipeline_executor import PostgresWorkflowRegistry as ExecutorPostgresWorkflowRegistry
        except Exception:
            ExecutorPostgresWorkflowRegistry = None
        trusted_registry_types = tuple(
            item for item in (WorkflowPostgresWorkflowRegistry, ExecutorPostgresWorkflowRegistry) if item is not None
        )
        if not trusted_registry_types or not isinstance(registry, trusted_registry_types):
            # CAS metadata is provider output, not a registry authority.  A
            # fake/in-memory registry must never make a PostgreSQL completion
            # look durable merely because it returned real-looking IDs.
            return None
        getter = getattr(registry, "get", None)
        if not callable(getter):
            return None
        try:
            try:
                record = getter(stage.contract.workflow_definition_version, scope=scope)
            except TypeError:
                record = getter(stage.contract.workflow_definition_version)
            if hasattr(record, "__await__"):
                record = await record
        except Exception:
            return None
        required = ("definition_id", "version_id", "definition_hash", "compiled_graph_hash", "compiler_version")
        if any(not isinstance(getattr(record, name, None), str) or not getattr(record, name) for name in required):
            return None
        if not str(record.definition_id).startswith("wfd_") or not str(record.version_id).startswith("wfv_"):
            return None
        if not _HEX64.fullmatch(str(record.definition_hash)) or not _HEX64.fullmatch(str(record.compiled_graph_hash)):
            return None
        try:
            from .workflow import build_manifest

            prompt = ""
            prompt_builder = getattr(self.executor, "_prompt", None)
            if callable(prompt_builder):
                candidate = prompt_builder(run, stage, parameters)
                if isinstance(candidate, str):
                    prompt = candidate
            input_asset_ids = tuple(
                ref.asset_id if isinstance(ref, PipelineOutputRef) else ref.ref_id
                for ref in stage.input_refs
                if isinstance(ref, PipelineOutputRef) or getattr(ref, "ref_type", None) == "asset"
            )
            manifest = build_manifest(
                scope=scope,
                run_id=run.run_id,
                record=record,
                prompt=prompt,
                seed=run.seed,
                input_asset_ids=input_asset_ids,
            ).model_copy(update={"manifest_id": output.manifest_id})
            provenance = metadata.get("execution_manifest_provenance")
            if isinstance(provenance, Mapping):
                manifest = manifest.model_copy(update={"provenance": dict(provenance)})
            return manifest
        except Exception:
            return None

    async def create_pipeline(self, scope: ScopeContext | Mapping[str, Any], payload: Any = None, *, idempotency_key: str | None = None) -> PipelinePlan:
        # PostgreSQL session enforces scoped idempotency uniqueness and
        # reselects the winner after an IntegrityError race.
        return await self._mutate(scope, "create_pipeline", payload, idempotency_key=idempotency_key)

    async def create_run(self, scope: ScopeContext | Mapping[str, Any], pipeline_id: str, **kwargs: Any) -> PipelineRun:
        # The mutation is committed in one async session transaction.
        return await self._mutate(scope, "create_run", pipeline_id, **{**kwargs, "execute": False})

    async def rerun_from_stage(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str, **kwargs: Any) -> PipelineRun:
        return await self._mutate(scope, "rerun_from_stage", pipeline_run_id, **{**kwargs, "execute": False})

    async def invalidate_downstream(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str, **kwargs: Any) -> dict[str, Any]:
        return await self._mutate(scope, "invalidate_downstream", pipeline_run_id, **kwargs)

    async def cancel_run(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str) -> PipelineRun:
        return await self._mutate(scope, "cancel_run", pipeline_run_id)

    async def retry_run(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str) -> PipelineRun:
        # Retrying a durable PostgreSQL run only resets failed stage rows.  A
        # worker must claim and execute each queued stage through the real
        # executor; invoking the inherited convenience path here would
        # synthesize fake manifests before the worker has a registry receipt.
        return await self._mutate(scope, "retry_run", pipeline_run_id, execute=False)

    async def retry_stage(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        *,
        reason: str = "manual_retry",
    ) -> PipelineStageRun:
        """Reset one failed stage under a PostgreSQL row lock.

        The in-memory implementation remains the state-transition primitive,
        but the lock, fence comparison, and durable aggregate write belong to
        this store.  No provider output or manifest is created by a retry.
        """

        from sqlalchemy import select
        from .models import PipelineStageRunRecord

        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj)
        await self.load_scope(scope_obj)
        pair = self._scope_pair(scope_obj)
        async with self.session_factory() as session:
            row = await session.scalar(
                select(PipelineStageRunRecord)
                .where(
                    PipelineStageRunRecord.id == stage_run_id,
                    PipelineStageRunRecord.workspace_id == pair[0],
                    PipelineStageRunRecord.project_id == pair[1],
                )
                .with_for_update(skip_locked=False)
            )
            if row is None:
                raise StageNotFound(stage_run_id)
            current = self._get_stage(scope_obj, stage_run_id)
            if (
                str(row.status) != str(current.status)
                or int(row.fencing_token or 0) != int(current.fencing_token)
                or row.lease_owner != current.lease_owner
            ):
                raise FencingError("database stage fence does not match process snapshot")
            if current.status not in {
                StageRunStatus.FAILED.value,
                StageRunStatus.QUARANTINED.value,
                StageRunStatus.CANCELLED.value,
            }:
                raise InvalidTransition("only failed, quarantined, or cancelled stages can retry")
            current.status = StageRunStatus.QUEUED.value
            current.cancel_requested = False
            current.error_code = None
            current.error_detail = None
            current.invalidated_reason = reason
            current.lease_owner = None
            current.lease_expires_at = None
            run = self._get_run(scope_obj, current.pipeline_run_id)
            self._replace_run_stages(run, current)
            run.status = PipelineRunStatus.QUEUED.value
            run.cancel_requested = False
            result = current
            await self._persist_stage_transaction(session, scope_obj, result, run)
            await session.commit()
            return result

    async def execute_run(
        self,
        scope: ScopeContext | Mapping[str, Any],
        pipeline_run_id: str,
        *,
        worker_id: str = "wrk_fake_worker_0001",
        failure_stage: int | None = None,
    ) -> PipelineRun:
        del scope, pipeline_run_id, worker_id, failure_stage
        raise PipelineError("PostgreSQL pipeline execution is worker-owned; use process_next")

    async def _execute_run_for_user(
        self,
        scope: ScopeContext,
        pipeline_run_id: str,
        *,
        worker_id: str = "wrk_fake_worker_0001",
        failure_stage: int | None = None,
    ) -> PipelineRun:
        del scope, pipeline_run_id, worker_id, failure_stage
        raise PipelineError("PostgreSQL pipeline execution is worker-owned; use process_next")

    async def pin_intermediate(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str, stage_index: int) -> PipelineOutputRef:
        return await self._mutate(scope, "pin_intermediate", pipeline_run_id, stage_index)

    async def claim_stage(self, scope: ScopeContext | Mapping[str, Any], stage_run_id: str, worker_id: str, **kwargs: Any) -> PipelineStageRun:
        return await self._locked_stage_transition(scope, stage_run_id, "claim_stage", worker_id, **kwargs)

    async def start_stage(self, scope: ScopeContext | Mapping[str, Any], stage_run_id: str, worker_id: str, fencing_token: int) -> PipelineStageRun:
        return await self._locked_stage_transition(scope, stage_run_id, "start_stage", worker_id, fencing_token)

    async def complete_stage(self, scope: ScopeContext | Mapping[str, Any], stage_run_id: str, worker_id: str, fencing_token: int, **kwargs: Any) -> PipelineStageRun:
        return await self._locked_stage_transition(scope, stage_run_id, "complete_stage", worker_id, fencing_token, **kwargs)

    async def cancel_stage_worker(
        self,
        scope: ScopeContext | Mapping[str, Any],
        stage_run_id: str,
        *,
        worker_id: str | None = None,
        fencing_token: int | None = None,
    ) -> PipelineStageRun:
        return await self._locked_stage_transition(
            scope,
            stage_run_id,
            "cancel_stage_worker",
            worker_id,
            fencing_token,
        )

    async def _fail_stage_after_executor_error(
        self,
        scope: ScopeContext,
        stage_run_id: str,
        worker_id: str,
        fencing_token: int,
        exc: BaseException,
    ) -> PipelineStageRun:
        """Fence a failed production executor attempt before returning.

        A Comfy/CAS adapter can fail after a stage has been claimed.  Leaving
        that row RUNNING makes the lease invisible to the worker's bounded
        recovery loop and permits a stale completion to win later.  Re-read
        and lock the authoritative row, then transition the in-memory
        projection and the row in one transaction.  If another worker won the
        fence, its terminal state is preserved and no failure overwrite is
        attempted.
        """
        from sqlalchemy import select
        from .models import PipelineStageRunRecord

        pair = self._scope_pair(scope)
        async with self.session_factory() as session:
            row = await session.scalar(
                select(PipelineStageRunRecord)
                .where(
                    PipelineStageRunRecord.id == stage_run_id,
                    PipelineStageRunRecord.workspace_id == pair[0],
                    PipelineStageRunRecord.project_id == pair[1],
                )
                .with_for_update(skip_locked=False)
            )
            current = self._get_stage(scope, stage_run_id)
            if row is None:
                raise StageNotFound(stage_run_id)
            if (
                str(row.status) != str(current.status)
                or int(row.fencing_token or 0) != int(fencing_token)
                or row.lease_owner != worker_id
            ):
                # Another worker has advanced/terminalized this stage.  Do
                # not mask its result with a stale executor failure.
                return current
            reason = re.sub(r"[^a-z0-9_]+", "_", type(exc).__name__.lower()).strip("_") or "executor_failed"
            failed = await InMemoryPipelineStore.fail_stage(
                self,
                scope,
                stage_run_id,
                worker_id,
                fencing_token,
                reason=reason[:64],
                detail="pipeline executor failed; retry is required",
                quarantine=False,
            )
            run = self._get_run(scope, failed.pipeline_run_id)
            await self._persist_stage_transaction(session, scope, failed, run)
            await session.commit()
            return failed

    @staticmethod
    def _stage_dependencies_ready(
        run: PipelineRun,
        stage: PipelineStageRun,
    ) -> bool:
        """Return whether every upstream stage has a durable input receipt.

        Queue rows are independent records, so a ``queued`` downstream row
        can be visible while its predecessor is still running.  A worker must
        not claim that row until each required predecessor is terminal
        ``succeeded`` with an output reference.  The only intentional
        exception is a Stage-1 ``Keep composition`` skip, whose semantic
        Asset/Pattern refs are already materialized directly on Stage 2.
        """

        if stage.stage_index <= 1:
            return True
        for upstream in run.stage_runs:
            if upstream.stage_index >= stage.stage_index:
                continue
            if (
                upstream.status == StageRunStatus.SUCCEEDED.value
                and bool(upstream.output_refs)
            ):
                continue
            if (
                upstream.status == StageRunStatus.SKIPPED.value
                and upstream.contract.optional
                and not upstream.contract.required
            ):
                continue
            # ``Keep composition`` intentionally marks the identity-neutral
            # Stage 1 as skipped while carrying canonical source refs directly
            # into Stage 2.  Do not treat that as a missing upstream output.
            if (
                upstream.stage_index == 1
                and upstream.status == StageRunStatus.SKIPPED.value
                and any(
                    isinstance(ref, PipelineRef)
                    and ref.ref_type in {"asset", "output", "pattern"}
                    for ref in stage.input_refs
                )
            ):
                continue
            return False
        return True

    def _sync_run_snapshot_from_row(
        self,
        scope: ScopeContext,
        row: Any,
    ) -> PipelineRun:
        """Replace the local aggregate with a locked authoritative snapshot."""

        try:
            run = PipelineRun.model_validate(row.run_json)
        except (TypeError, ValueError) as exc:
            raise PipelineError("pipeline run snapshot is invalid") from exc
        scope_key = _scope_key(scope)
        self.runs[(scope_key, run.pipeline_run_id)] = run
        for stage in run.stage_runs:
            self.stage_runs[(scope_key, stage.stage_run_id)] = stage
        return run

    async def process_next(self, scope: ScopeContext | Mapping[str, Any], *, worker_id: str = "wrk_pipeline_0001") -> PipelineRun | None:
        # Do not delegate to the in-memory deterministic worker.  Select one
        # queued stage with a real database lock, then use the fenced methods
        # above; each transition remains durable and restart-safe.
        from sqlalchemy import exists, or_, select
        from sqlalchemy.orm import aliased
        from .models import PipelineStageRunRecord

        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        await self.load_scope(scope_obj)
        pair = self._scope_pair(scope_obj)
        blocked_ids: set[str] = set()
        upstream_row = aliased(PipelineStageRunRecord)
        blocked_upstream = exists(
            select(upstream_row.id).where(
                upstream_row.workspace_id == PipelineStageRunRecord.workspace_id,
                upstream_row.project_id == PipelineStageRunRecord.project_id,
                upstream_row.pipeline_run_id == PipelineStageRunRecord.pipeline_run_id,
                upstream_row.stage_index < PipelineStageRunRecord.stage_index,
                upstream_row.status.not_in(
                    (
                        StageRunStatus.SUCCEEDED.value,
                        StageRunStatus.SKIPPED.value,
                    )
                ),
            )
        )
        while True:
            async with self.session_factory() as session:
                statement = (
                    select(PipelineStageRunRecord)
                    .where(
                        PipelineStageRunRecord.workspace_id == pair[0],
                        PipelineStageRunRecord.project_id == pair[1],
                        PipelineStageRunRecord.status == StageRunStatus.QUEUED.value,
                        or_(
                            PipelineStageRunRecord.stage_index == 1,
                            ~blocked_upstream,
                        ),
                    )
                    .order_by(PipelineStageRunRecord.created_at, PipelineStageRunRecord.id)
                    .with_for_update(skip_locked=True)
                )
                if blocked_ids:
                    statement = statement.where(~PipelineStageRunRecord.id.in_(blocked_ids))
                row = await session.scalar(statement)
                if row is None:
                    return None
                stage_id = str(row.id)
            # Cheap eligibility filter from the latest hydrated projection.
            # The locked claim below repeats this check against the
            # authoritative Run row to close a concurrent upstream commit
            # race; this first pass prevents a blocked downstream row from
            # starving an independent queued stage in the same tick.
            try:
                candidate_stage = self._get_stage(scope_obj, stage_id)
                candidate_run = self._get_run(scope_obj, candidate_stage.pipeline_run_id)
            except (StageNotFound, PipelineNotFound):
                blocked_ids.add(stage_id)
                continue
            if not self._stage_dependencies_ready(candidate_run, candidate_stage):
                blocked_ids.add(stage_id)
                continue
            try:
                stage = await self.claim_stage(scope_obj, stage_id, worker_id)
                break
            except _PipelineStageNotReady:
                # Keep the queued row eligible for a later worker tick, but
                # inspect the next candidate in this tick so a blocked
                # downstream stage cannot starve an independent Stage 1.
                blocked_ids.add(stage_id)
        await self.start_stage(scope_obj, stage_id, worker_id, stage.fencing_token)
        run_snapshot = self._get_run(scope_obj, stage.pipeline_run_id)
        try:
            await self.complete_stage(
                scope_obj,
                stage_id,
                worker_id,
                stage.fencing_token,
                parameters=_stage_parameters(run_snapshot.settings),
                crop=run_snapshot.settings.get("crop"),
            )
        except Exception as exc:
            # Executor/provider errors are durable stage failures, not worker
            # process crashes or dangling RUNNING leases.
            await self._fail_stage_after_executor_error(scope_obj, stage_id, worker_id, stage.fencing_token, exc)
        return await self.get_run(scope_obj, stage.pipeline_run_id)

    async def recover_expired_leases(self, scope: ScopeContext | Mapping[str, Any], *, max_attempts: int = 3) -> tuple[str, ...]:
        from sqlalchemy import select
        from .models import PipelineStageRunRecord

        scope_obj = self._coerce_scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        await self.load_scope(scope_obj)
        pair = self._scope_pair(scope_obj)
        now = datetime.now(timezone.utc)
        async with self.session_factory() as session:
            rows = (await session.scalars(
                select(PipelineStageRunRecord)
                .where(
                    PipelineStageRunRecord.workspace_id == pair[0],
                    PipelineStageRunRecord.project_id == pair[1],
                    PipelineStageRunRecord.status.in_((StageRunStatus.CLAIMED.value, StageRunStatus.RUNNING.value)),
                    PipelineStageRunRecord.lease_expires_at.is_not(None),
                    PipelineStageRunRecord.lease_expires_at < now,
                )
                .with_for_update(skip_locked=True)
            )).all()
            # Keep the lock until the state transition and aggregate snapshot
            # are written.  Releasing it before the in-memory mutation lets a
            # second recovery worker observe the same expired lease and race
            # the first worker's retry/terminal decision.
            recovered: list[str] = []
            for row in rows:
                stage = self._get_stage(scope_obj, str(row.id))
                if (
                    str(row.status) != str(stage.status)
                    or int(row.fencing_token or 0) != int(stage.fencing_token)
                    or row.lease_owner != stage.lease_owner
                ):
                    continue
                stage.lease_owner = None
                stage.lease_expires_at = None
                stage.error_code = "lease_expired"
                stage.attempt += 1
                stage.status = StageRunStatus.FAILED.value if stage.attempt >= max_attempts else StageRunStatus.QUEUED.value
                run = self._get_run(scope_obj, stage.pipeline_run_id)
                self._replace_run_stages(run, stage)
                if stage.status == StageRunStatus.FAILED.value:
                    run.status = PipelineRunStatus.FAILED.value
                else:
                    run.status = PipelineRunStatus.QUEUED.value
                await self._persist_stage_transaction(session, scope_obj, stage, run)
                recovered.append(stage.stage_run_id)
            if recovered:
                await session.commit()
            return tuple(recovered)

    async def get_pipeline(self, scope: ScopeContext | Mapping[str, Any], pipeline_id: str) -> PipelinePlan:
        scope_obj = self._coerce_scope(scope); await self.load_scope(scope_obj)
        return await super().get_pipeline(scope_obj, pipeline_id)

    async def get_run(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str) -> PipelineRun:
        scope_obj = self._coerce_scope(scope); await self.load_scope(scope_obj)
        return await super().get_run(scope_obj, pipeline_run_id)

    async def get_stage(self, scope: ScopeContext | Mapping[str, Any], stage_run_id: str) -> PipelineStageRun:
        scope_obj = self._coerce_scope(scope); await self.load_scope(scope_obj)
        return await super().get_stage(scope_obj, stage_run_id)

    async def get_manifest(self, scope: ScopeContext | Mapping[str, Any], manifest_id: str) -> PipelineManifest:
        """Hydrate one manifest through a scoped PostgreSQL predicate."""

        from sqlalchemy import select
        from .models import PipelineManifestRecord

        scope_obj = self._coerce_scope(scope)
        predicates = [
            PipelineManifestRecord.id == manifest_id,
            PipelineManifestRecord.workspace_id == scope_obj.workspace_id,
            PipelineManifestRecord.project_id == (scope_obj.project_id or ""),
        ]
        if scope_obj.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            predicates.append(PipelineManifestRecord.principal_id == scope_obj.principal_id)
        async with self.session_factory() as session:
            row = await session.scalar(select(PipelineManifestRecord).where(*predicates))
        if row is None:
            raise PipelineNotFound(manifest_id)
        try:
            return PipelineManifest.model_validate(row.manifest_json)
        except ValueError as exc:
            raise PipelineNotFound(manifest_id) from exc

    async def get_output(self, scope: ScopeContext | Mapping[str, Any], output_id: str) -> PipelineOutputRef:
        """Hydrate one immutable output receipt through PostgreSQL scope."""

        from sqlalchemy import select
        from .models import PipelineOutputRecord

        scope_obj = self._coerce_scope(scope)
        predicates = [
            PipelineOutputRecord.id == output_id,
            PipelineOutputRecord.workspace_id == scope_obj.workspace_id,
            PipelineOutputRecord.project_id == (scope_obj.project_id or ""),
        ]
        if scope_obj.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
            predicates.append(PipelineOutputRecord.principal_id == scope_obj.principal_id)
        async with self.session_factory() as session:
            row = await session.scalar(select(PipelineOutputRecord).where(*predicates))
        if row is None:
            raise PipelineNotFound(output_id)
        try:
            return PipelineOutputRef.model_validate(row.output_json)
        except ValueError as exc:
            raise PipelineNotFound(output_id) from exc

    async def get_lineage(self, scope: ScopeContext | Mapping[str, Any], pipeline_run_id: str) -> dict[str, Any]:
        scope_obj = self._coerce_scope(scope); await self.load_scope(scope_obj)
        return await super().get_lineage(scope_obj, pipeline_run_id)

    async def list_pipelines(self, scope: ScopeContext | Mapping[str, Any], **kwargs: Any) -> tuple[list[PipelinePlan], str | None]:
        scope_obj = self._coerce_scope(scope); await self.load_scope(scope_obj)
        return await super().list_pipelines(scope_obj, **kwargs)

    async def list_runs(self, scope: ScopeContext | Mapping[str, Any], **kwargs: Any) -> tuple[list[PipelineRun], str | None]:
        scope_obj = self._coerce_scope(scope); await self.load_scope(scope_obj)
        return await super().list_runs(scope_obj, **kwargs)


# Names used by early prototypes and by downstream contract tests.
PipelineService = InMemoryPipelineStore
InMemoryPipelineService = InMemoryPipelineStore
PipelineAssetRef = CasAssetRef
StageRun = PipelineStageRun
PipelineStageRef = PipelineRef
PipelineStaleInputError = StaleInputError
PipelineStatus = PipelineRunStatus


__all__ = [
    "CasAssetRef",
    "InMemoryPipelineService",
    "InMemoryPipelineStore",
    "PostgresPipelineStore",
    "ComfyPipelineExecutor",
    "InvalidPipelineInput",
    "PipelineAssetRef",
    "PipelineError",
    "PipelineCompletionReceipt",
    "PipelineExecutionReceipt",
    "PipelineManifest",
    "PipelineNotFound",
    "PipelineOutputRef",
    "PipelinePlan",
    "PipelineRef",
    "PipelineRun",
    "PipelineStyleBinding",
    "PipelineStyleSource",
    "PipelineIdentityAssetBinding",
    "PipelineIdentityAssetRef",
    "PipelineIdentityBinding",
    "PipelineIdentitySource",
    "PipelineRunStatus",
    "PipelineService",
    "PipelineStageRef",
    "PipelineStage",
    "PipelineStageContract",
    "PipelineStageRun",
    "PipelineRunStatus",
    "PipelineStatus",
    "RunStatus",
    "StageNotFound",
    "StageRef",
    "StageRun",
    "StageRunStatus",
    "StaleInputError",
    "PipelineStaleInputError",
    "default_stage_contracts",
]
