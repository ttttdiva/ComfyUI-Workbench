"""HTTP boundary for the generic Variation Prompt Program (V2) API.

The V1 flat-axis router remains in :mod:`apps.api.variation_routes`.  This
module is deliberately additive: it owns only the namespaced component,
program/schema, and immutable Prompt Program preview resources.  Persistence
and solving are delegated to the injected prompt-program store; no browser
request is allowed to become a Run without a saved Combination binding.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
import hashlib
import inspect
import json
import re
import unicodedata
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from apps.api.image_generation_contracts import (
    IMAGE_GENERATION_PROMPT_MAX_LENGTH,
    ImageGenerationSemanticRequest,
)
from generation_studio.anima_role_ref_kv import BASE_FILENAME, ROLE_REF_KV_MODES
from generation_studio.moss_image_profiles import resolve_moss_image_profile
from generation_studio.creative_prompt import GenerationPromptPin
from generation_studio.domain import ScopeContext
from generation_studio.image_semantics import (
    ImageGenerationSemantics,
    ImageStructuredCapabilities,
    project_saved_combination_to_image_semantics,
    validate_image_semantics_for_capabilities,
)
from generation_studio.security import reject_prompt_source, reject_secret_or_path
from generation_studio.prompt_fragment_resolution import PromptFragmentResolutionError, resolve_prompt_fragments
from generation_studio.variation_dynamic_prompt import VariationProgramError
from generation_studio.variation_program import (
    canonical_compiled_prompt_frame_projection,
    canonical_compiled_prompt_program_plan_projection,
    canonical_prompt_program_member_projection,
    CompiledPromptFrame,
    CompiledPromptProgramPlan,
    CompiledPromptStructure,
    PinnedPromptFragment,
    PromptCharacterPlacement,
    PromptFragmentProvenance,
)
from generation_studio.variation_starter_library import starter_prompt_bundles, starter_scene_sets


V2_SCHEMA_VERSION = "2.0"
VARIATION_COMPONENTS_PATH = "/api/v1/variation-components"
VARIATION_COMPONENT_PATH = f"{VARIATION_COMPONENTS_PATH}/{{component_id}}"
VARIATION_PROGRAMS_PATH = "/api/v1/variation-programs"
VARIATION_PROGRAM_PATH = f"{VARIATION_PROGRAMS_PATH}/{{program_id}}"
VARIATION_SCHEMAS_PATH = "/api/v1/variation-prompt-schemas"
VARIATION_SCHEMA_PATH = f"{VARIATION_SCHEMAS_PATH}/{{schema_id}}"
VARIATION_PROGRAM_PREVIEWS_PATH = "/api/v1/variation-program-previews"
VARIATION_PROGRAM_PREVIEW_PATH = f"{VARIATION_PROGRAM_PREVIEWS_PATH}/{{preview_id}}"
VARIATION_PROMPT_BUNDLES_PATH = "/api/v1/variation-prompt-bundles"
VARIATION_SCENE_SETS_PATH = "/api/v1/variation-scene-sets"

_IDEMPOTENCY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
_ROLE_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*$")
_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{2,175}$")


def _idempotency(value: str) -> str:
    if not _IDEMPOTENCY_RE.fullmatch(value):
        raise ValueError("idempotency_key is invalid")
    return value


def _normal_namespace(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip().casefold()
    if len(value) > 512 or "\\" in value or value.startswith("/") or "//" in value:
        raise ValueError("namespace_path is invalid")
    if any(part in {".", ".."} for part in value.split("/")):
        raise ValueError("namespace_path is invalid")
    if not _NAMESPACE_RE.fullmatch(value):
        raise ValueError("namespace_path is invalid")
    return value


class PromptTemplateSegmentWire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_key: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,79}$")
    category: str = Field(min_length=1, max_length=80)
    template_source: str = Field(min_length=1, max_length=100_000)
    weight: float = Field(default=1.0, ge=-10.0, le=10.0)
    literal_tag: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    @field_validator("weight")
    @classmethod
    def finite_weight(cls, value: float) -> float:
        if value != value or value in {float("inf"), float("-inf")} or value == 0:
            raise ValueError("segment weight must be finite and non-zero")
        return value


class PromptCompatibilityWire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provides: tuple[str, ...] = Field(default=(), max_length=128)
    requires_all: tuple[str, ...] = Field(default=(), max_length=128)
    requires_any: tuple[str, ...] = Field(default=(), max_length=128)
    excludes: tuple[str, ...] = Field(default=(), max_length=128)


MaterialCategory = Literal["character", "style", "prop", "background", "outfit"]


def _normal_handle(value: str | None) -> str | None:
    if value is None:
        return None
    value = unicodedata.normalize("NFKC", value)
    if not 1 <= len(value) <= 64 or any(not (ch.isalpha() or ch.isnumeric() or ch in "_-") for ch in value):
        raise ValueError("handle is invalid")
    return value


class MaterialReferenceAssetWire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    asset_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{2,175}$")
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    role: Literal["primary", "outfit", "face", "full_body", "style", "other"]
    label: str | None = None
    note: str | None = None


class PromptComponentRevisionWire(BaseModel):
    """Flat revision fields accepted by create and append endpoints.

    Keeping this wire model independent from the domain module lets clients
    use the API during an additive deploy while the database adapter is being
    upgraded.  The store performs the authoritative AST/metadata validation.
    """

    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=160)
    template_source: str = Field(default="", max_length=100_000)
    default_category: str | None = Field(default=None, max_length=80)
    positive_segments: tuple[PromptTemplateSegmentWire, ...] = Field(default=(), max_length=256)
    negative_template_source: str = Field(default="", max_length=100_000)
    natural_text: str | None = Field(default=None, max_length=100_000)
    reference_assets: tuple[MaterialReferenceAssetWire, ...] = Field(default=(), max_length=16)
    provenance: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict, max_length=64)
    exports: dict[str, Any] = Field(default_factory=dict, max_length=64)
    compatibility: PromptCompatibilityWire = Field(default_factory=PromptCompatibilityWire)
    metadata: dict[str, Any] = Field(default_factory=lambda: {"kind": "generic"}, max_length=128)
    base_weight: float = Field(default=1.0, gt=0, le=1_000_000)
    quality_score: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def source_contract(self) -> "PromptComponentRevisionWire":
        from generation_studio.variation_style import StyleBinding

        binding = self.metadata.get("style_binding")
        if binding is not None:
            if self.metadata.get("kind", "generic") != "generic":
                raise ValueError("style_binding requires generic metadata")
            binding = StyleBinding.model_validate(binding)
        if self.template_source and not self.default_category:
            raise ValueError("default_category is required with template_source")
        if not self.template_source and not self.positive_segments and not self.negative_template_source and not self.exports and self.metadata.get("kind", "generic") == "generic" and not (binding and binding.executable) and not (self.natural_text or "").strip() and not self.reference_assets:
            raise ValueError("component revision has no executable content")
        asset_ids = [asset.asset_id for asset in self.reference_assets]
        if len(set(asset_ids)) != len(asset_ids):
            raise ValueError("reference asset IDs must be unique")
        keys = [segment.segment_key for segment in self.positive_segments]
        if len(set(keys)) != len(keys):
            raise ValueError("positive segment keys must be unique")
        try:
            reject_prompt_source(self.template_source, "variation.template_source")
            reject_prompt_source(self.negative_template_source, "variation.negative_template_source")
            if self.natural_text is not None:
                reject_prompt_source(self.natural_text, "variation.natural_text")
            for segment in self.positive_segments:
                reject_prompt_source(segment.template_source, "variation.positive_segment")
        except ValueError as exc:
            raise ValueError("component revision contains an unsafe prompt source") from exc
        if self.metadata.get("kind") not in {"generic", "character", "outfit", "pose"}:
            raise ValueError("metadata kind is invalid")
        try:
            reject_secret_or_path(self.parameters, "variation.parameters")
            reject_secret_or_path(self.exports, "variation.exports")
            reject_secret_or_path(self.metadata, "variation.metadata")
            reject_secret_or_path(self.provenance, "variation.provenance")
        except ValueError as exc:
            raise ValueError("component revision contains an unsafe path or secret") from exc
        return self


class PromptComponentCreateRequest(PromptComponentRevisionWire):
    model_config = ConfigDict(extra="forbid")

    material_category: MaterialCategory | None = None
    handle: str | None = None
    aliases: tuple[str, ...] = ()
    _handle_safe = field_validator("handle")(_normal_handle)

    component_kind: Literal["selectable", "fragment"] = "selectable"
    role_id: str | None = Field(default=None, max_length=64)
    # Import-friendly aliases.  The clean-room TOML fixtures use
    # ``collection_key``/``provides_labels``; normalize them into the generic
    # role/compatibility fields without creating a Character-specific API.
    collection_key: str | None = Field(default=None, max_length=64)
    provides_labels: tuple[str, ...] = Field(default=(), max_length=128)
    requires_all_labels: tuple[str, ...] = Field(default=(), max_length=128)
    requires_any_labels: tuple[str, ...] = Field(default=(), max_length=128)
    excludes_labels: tuple[str, ...] = Field(default=(), max_length=128)
    definition: dict[str, Any] | None = Field(default=None, max_length=128)
    namespace_path: str
    idempotency_key: str = Field(min_length=8, max_length=256)
    revision: PromptComponentRevisionWire | None = None

    @model_validator(mode="before")
    @classmethod
    def merge_nested_revision(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and isinstance(value.get("revision"), Mapping):
            merged = dict(value)
            nested = dict(value["revision"])
            for key, child in nested.items():
                merged.setdefault(key, child)
            return merged
        return value

    @field_validator("role_id")
    @classmethod
    def role_safe(cls, value: str | None) -> str | None:
        if value is not None and not _ROLE_RE.fullmatch(value):
            raise ValueError("role_id is invalid")
        return value

    @field_validator("namespace_path")
    @classmethod
    def namespace_safe(cls, value: str) -> str:
        return _normal_namespace(value)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)

    @model_validator(mode="after")
    def component_contract(self) -> "PromptComponentCreateRequest":
        if self.component_kind == "selectable" and self.role_id is None and self.collection_key is None:
            raise ValueError("selectable components require role_id")
        if self.component_kind == "fragment" and (self.role_id is not None or self.collection_key is not None):
            raise ValueError("fragment components cannot have role_id")
        if self.revision is not None:
            # Nested revision is a convenience for generated clients.  Flat
            # fields remain accepted for compatibility with importers.
            return self
        return self


class PromptComponentPatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    material_category: MaterialCategory | None = None
    handle: str | None = None
    aliases: tuple[str, ...] = ()
    _handle_safe = field_validator("handle")(_normal_handle)


class ResolveMentionsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    handles: tuple[str, ...] = Field(max_length=200)


class PromptComponentBulkCreateItem(PromptComponentRevisionWire):
    """Canonical item contract for one atomic component bulk request."""

    model_config = ConfigDict(extra="forbid")

    component_kind: Literal["selectable", "fragment"] = "selectable"
    role_id: str | None = Field(default=None, max_length=64)
    namespace_path: str

    @field_validator("role_id")
    @classmethod
    def role_safe(cls, value: str | None) -> str | None:
        if value is not None and not _ROLE_RE.fullmatch(value):
            raise ValueError("role_id is invalid")
        return value

    @field_validator("namespace_path")
    @classmethod
    def namespace_safe(cls, value: str) -> str:
        return _normal_namespace(value)

    @model_validator(mode="after")
    def component_contract(self) -> "PromptComponentBulkCreateItem":
        if self.component_kind == "selectable" and self.role_id is None:
            raise ValueError("selectable components require role_id")
        if self.component_kind == "fragment" and self.role_id is not None:
            raise ValueError("fragment components cannot have role_id")
        return self


class WildcardParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["txt", "yaml", "json"]
    namespace_path: str = Field(min_length=1, max_length=240)
    content: str = Field(min_length=1, max_length=1024 * 1024)


class WildcardExpandRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_source: str = Field(min_length=1, max_length=100_000)
    mode: Literal["random", "sequential"] = "random"
    count: int = Field(default=10, ge=1, le=100)
    master_seed: int = Field(default=0, ge=0, le=2**53)
    offset: int = Field(default=0, ge=0, le=1_000_000)


class PromptComponentBulkCreateRequest(BaseModel):
    """Canonical atomic/idempotent bulk creation request."""

    model_config = ConfigDict(extra="forbid")

    components: tuple[PromptComponentBulkCreateItem, ...] = Field(min_length=1, max_length=200)
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)

    @model_validator(mode="after")
    def unique_namespaces(self) -> "PromptComponentBulkCreateRequest":
        namespaces = [item.namespace_path for item in self.components]
        if len(namespaces) != len(set(namespaces)):
            raise ValueError("bulk component namespaces must be unique")
        return self


class PromptComponentRevisionResponse(BaseModel):
    """Single canonical immutable component revision response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_revision_id: str
    component_id: str
    revision: int = Field(ge=1)
    label: str
    template_source: str = ""
    positive_segments: tuple[PromptTemplateSegmentWire, ...] = ()
    negative_template_source: str = ""
    natural_text: str | None = None
    reference_assets: tuple[MaterialReferenceAssetWire, ...] = ()
    provenance: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, Any] = Field(default_factory=dict)
    exports: dict[str, Any] = Field(default_factory=dict)
    compatibility: PromptCompatibilityWire = Field(default_factory=PromptCompatibilityWire)
    metadata: dict[str, Any] = Field(default_factory=dict)
    base_weight: float = Field(gt=0, le=1_000_000)
    quality_score: float = Field(ge=0, le=1)
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    immutable: Literal[True] = True
    created_by_principal_id: str
    created_at: datetime


class PromptComponentResponse(BaseModel):
    """Canonical aggregate response without legacy identity aliases."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str
    workspace_id: str
    project_id: str
    component_kind: Literal["selectable", "fragment"]
    role_id: str | None = None
    namespace_path: str
    material_category: MaterialCategory | None = None
    handle: str | None = None
    aliases: tuple[str, ...] = ()
    status: Literal["active", "archived"]
    latest_revision_id: str
    latest_revision: PromptComponentRevisionResponse
    revisions: tuple[PromptComponentRevisionResponse, ...]


class PromptComponentCatalogEntry(BaseModel):
    """本文を含まない素材棚の表示情報。"""
    model_config = ConfigDict(extra="forbid", frozen=True)
    component_id: str
    latest_revision_id: str
    namespace_path: str
    component_kind: Literal["selectable", "fragment"]
    role_id: str | None
    status: Literal["active", "archived"]
    label: str


class PromptComponentRevisionRequest(PromptComponentRevisionWire):
    model_config = ConfigDict(extra="forbid")

    expected_latest_revision_id: str
    idempotency_key: str = Field(min_length=8, max_length=256)
    provides_labels: tuple[str, ...] = Field(default=(), max_length=128)
    requires_all_labels: tuple[str, ...] = Field(default=(), max_length=128)
    requires_any_labels: tuple[str, ...] = Field(default=(), max_length=128)
    excludes_labels: tuple[str, ...] = Field(default=(), max_length=128)
    definition: dict[str, Any] | None = Field(default=None, max_length=128)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)


class PromptResourceStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_latest_revision_id: str | None = None


class PromptProgramStageWire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str = Field(min_length=1, max_length=80, pattern=r"^[a-z][a-z0-9_.-]{0,79}$")
    kind: Literal["select_one", "select_optional", "for_each_slot_select_one"]
    role_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_.-]{0,63}$")
    depends_on: tuple[str, ...] = Field(default=(), max_length=64)
    slot_count_source_stage_id: str | None = None
    provides_party_size: bool = False
    required: bool = True
    default_namespace_prefixes: tuple[str, ...] = Field(default=(), max_length=32)
    default_requires_labels: tuple[str, ...] = Field(default=(), max_length=128)
    render_order: int = Field(default=0, ge=-10_000, le=10_000)


class PromptProgramRevisionWire(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=160)
    program_kind: str = Field(min_length=1, max_length=64)
    stages: tuple[PromptProgramStageWire, ...] = Field(min_length=1, max_length=64)
    required_role_ids: tuple[str, ...] = Field(default=(), max_length=64)
    max_party_size: int = Field(default=3, ge=1, le=8)
    compiler_version: Literal["prompt-program-v2"] = "prompt-program-v2"

    @model_validator(mode="after")
    def stage_contract(self) -> "PromptProgramRevisionWire":
        ids = [stage.stage_id for stage in self.stages]
        if len(set(ids)) != len(ids):
            raise ValueError("program stage IDs must be unique")
        stage_ids = set(ids)
        for stage in self.stages:
            if any(dep not in stage_ids for dep in stage.depends_on):
                raise ValueError("program stage dependency is unknown")
            if stage.kind == "for_each_slot_select_one" and not stage.slot_count_source_stage_id:
                raise ValueError("foreach stage requires slot_count_source_stage_id")
        return self


class PromptProgramCreateRequest(PromptProgramRevisionWire):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)


class PromptProgramRevisionRequest(PromptProgramRevisionWire):
    model_config = ConfigDict(extra="forbid")

    expected_latest_revision_id: str
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)


class PromptSchemaTagWire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tag_id: str = Field(min_length=1, max_length=80)
    prompt: str = Field(default="", max_length=400)
    category: str = Field(min_length=1, max_length=80)
    emits_text: bool = True


class PromptSchemaTransformWire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str = Field(min_length=1, max_length=80)
    priority: int = Field(default=0, ge=-10_000, le=10_000)
    scope: Literal["scene", "each_slot"] = "scene"
    when_all_labels: tuple[str, ...] = Field(default=(), max_length=128)
    when_any_labels: tuple[str, ...] = Field(default=(), max_length=128)
    when_none_labels: tuple[str, ...] = Field(default=(), max_length=128)
    add_atoms: tuple[dict[str, Any], ...] = Field(default=(), max_length=128)
    suppress_atom_keys: tuple[str, ...] = Field(default=(), max_length=128)
    add_negative_atoms: tuple[dict[str, Any], ...] = Field(default=(), max_length=128)
    suppress_negative_atom_keys: tuple[str, ...] = Field(default=(), max_length=128)
    reason: str = Field(min_length=1, max_length=500)


class PromptSchemaRevisionWire(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=160)
    compiler_version: Literal["prompt-program-v2"] = "prompt-program-v2"
    prompt_dialect: Literal["stable_diffusion", "plain"]
    category_order: tuple[str, ...] = Field(min_length=1, max_length=256)
    reusable_tags: tuple[PromptSchemaTagWire, ...] = Field(default=(), max_length=20_000)
    transform_rules: tuple[PromptSchemaTransformWire, ...] = Field(default=(), max_length=2_000)

    @model_validator(mode="after")
    def categories_unique(self) -> "PromptSchemaRevisionWire":
        if len(set(self.category_order)) != len(self.category_order):
            raise ValueError("category_order must be unique")
        if len({rule.rule_id for rule in self.transform_rules}) != len(self.transform_rules):
            raise ValueError("transform rule IDs must be unique")
        return self


class PromptSchemaCreateRequest(PromptSchemaRevisionWire):
    model_config = ConfigDict(extra="forbid")

    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)


class PromptSchemaRevisionRequest(PromptSchemaRevisionWire):
    model_config = ConfigDict(extra="forbid")

    expected_latest_revision_id: str
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)


class PromptStageSelectionOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str = Field(min_length=1, max_length=80)
    slot_index: int | None = Field(default=None, ge=0, le=7)
    mode: Literal["random", "fixed", "off"] = "random"
    fixed_component_revision_id: str | None = None
    include_namespace_prefixes: tuple[str, ...] = Field(default=(), max_length=32)
    exclude_namespace_prefixes: tuple[str, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def fixed_contract(self) -> "PromptStageSelectionOverride":
        if self.mode == "fixed" and not self.fixed_component_revision_id:
            raise ValueError("fixed stage override requires component revision")
        if self.mode != "fixed" and self.fixed_component_revision_id is not None:
            raise ValueError("fixed component revision is only valid in fixed mode")
        return self


class PromptProgramPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["2.0"] = V2_SCHEMA_VERSION
    image_request: ImageGenerationSemanticRequest
    program_revision_id: str = Field(min_length=4, max_length=176)
    prompt_schema_revision_id: str = Field(min_length=4, max_length=176)
    requested_party_size: int | None = Field(default=None, ge=1, le=3)
    stage_overrides: tuple[PromptStageSelectionOverride, ...] = Field(default=(), max_length=128)
    sample_count: int = Field(default=12, ge=1, le=64)
    master_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    context_labels: tuple[str, ...] = Field(default=(), max_length=128)
    scoring: dict[str, Any] = Field(default_factory=dict, max_length=32)
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)

    @model_validator(mode="after")
    def override_unique(self) -> "PromptProgramPreviewRequest":
        keys = [(item.stage_id, item.slot_index) for item in self.stage_overrides]
        if len(set(keys)) != len(keys):
            raise ValueError("stage overrides must be unique per stage and slot")
        return self


class PromptProgramLock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str = Field(min_length=1, max_length=80)
    slot_index: int | None = Field(default=None, ge=0, le=7)


class PromptProgramRerollRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_combination_id: str = Field(min_length=4, max_length=176)
    locks: tuple[PromptProgramLock, ...] = Field(default=(), max_length=128)
    # ``locked_stages`` is retained as a wire alias used by early clients;
    # both forms are normalized to ``locks`` before reaching the store.
    locked_stages: tuple[PromptProgramLock, ...] | None = Field(default=None, max_length=128)
    sample_count: int = Field(default=12, ge=1, le=64)
    master_seed: int | None = Field(default=None, ge=0, le=2**63 - 1)
    scoring: dict[str, Any] | None = Field(default=None, max_length=32)
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)

    @model_validator(mode="after")
    def normalize_locks(self) -> "PromptProgramRerollRequest":
        locks = self.locks
        if self.locked_stages is not None:
            if locks and locks != self.locked_stages:
                raise ValueError("locks and locked_stages disagree")
            locks = self.locked_stages
        if len({(lock.stage_id, lock.slot_index) for lock in locks}) != len(locks):
            raise ValueError("locks must be unique")
        return self.model_copy(update={"locks": locks})


class PromptProgramSubmitRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    combination_ids: tuple[str, ...] = Field(min_length=1, max_length=16)
    idempotency_key: str = Field(min_length=8, max_length=256)

    @field_validator("idempotency_key")
    @classmethod
    def key_safe(cls, value: str) -> str:
        return _idempotency(value)

    @model_validator(mode="after")
    def unique_ids(self) -> "PromptProgramSubmitRequest":
        if len(set(self.combination_ids)) != len(self.combination_ids):
            raise ValueError("combination_ids must be unique")
        return self


class PromptBundleComponentIdentityResponse(BaseModel):
    """Identity-only component projection used by Direct Compose drafts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str
    component_revision_id: str
    revision: int = Field(ge=1)
    component_kind: Literal["selectable", "fragment"]
    role_id: str | None = None
    namespace_path: str
    label: str


class PromptBundleRoleOverrideResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    role_id: str
    slot_index: int | None = Field(default=None, ge=0, le=2)
    mode: Literal["fixed"] = "fixed"
    fixed_component_revision_id: str
    component: PromptBundleComponentIdentityResponse


class PromptBundleFragmentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str
    component_revision_id: str
    revision: int = Field(ge=1)
    component_kind: Literal["fragment"] = "fragment"
    namespace_path: str
    label: str


class PromptBundleResponse(BaseModel):
    """Resolved bundle metadata; prompt/template text never crosses this API."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    label: str
    description: str = ""
    party_size: int = Field(default=1, ge=1, le=3)
    available: bool
    unavailable_reasons: tuple[str, ...] = ()
    role_overrides: tuple[PromptBundleRoleOverrideResponse, ...] = ()
    fragments: tuple[PromptBundleFragmentResponse, ...] = ()


class VariationSceneSetResponse(BaseModel):
    """Ordered Situation namespace projection for a Character Scene set."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    label: str
    description: str = ""
    namespace_prefix: str
    steps: tuple[str, ...] = ()


def _scope_from_context(value: Any) -> ScopeContext:
    value = getattr(value, "scope", value)
    if isinstance(value, ScopeContext):
        return value
    try:
        return ScopeContext.model_validate(value)
    except Exception as exc:  # pragma: no cover - defensive auth boundary
        raise HTTPException(status_code=401, detail="authentication required") from exc


async def _auth_call(dependency: Callable[..., Any], request: Request) -> Any:
    try:
        result = dependency(request)
    except TypeError:
        result = dependency()
    return await result if inspect.isawaitable(result) else result


async def _store_call(store: Any, names: Sequence[str], *args: Any, **kwargs: Any) -> Any:
    if store is None or store.__class__.__name__ == "StoreUnavailable":
        raise _program_error("variation_program_not_configured", "Variation Prompt Program persistence is unavailable", 503, retryable=True)
    method = next((getattr(store, name, None) for name in names if callable(getattr(store, name, None))), None)
    if method is None:
        raise _program_error("variation_program_not_configured", "Variation Prompt Program persistence is unavailable", 503, retryable=True)
    result = method(*args, **kwargs)
    return await result if inspect.isawaitable(result) else result


def _public(value: Any) -> Any:
    """Return safe JSON projections and remove server-owned execution pins."""

    if isinstance(value, BaseModel):
        return _public(value.model_dump(mode="json"))
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        private = {
            "canonical_image_request_json",
            "canonical_image_request",
            "provider_id",
            "external_model_id",
            "provider_model_id",
            "workflow_id",
            "workflow_definition_id",
            "filesystem_path",
            "raw_graph",
            "principal_id",
            "workspace_id",
            "project_id",
            "request_digest",
            "max_prompt_length",
        }
        return {str(key): _public(child) for key, child in value.items() if key not in private and not str(key).startswith("_")}
    if isinstance(value, (tuple, list)):
        return [_public(item) for item in value]
    return value


def _json_safe(value: Any) -> Any:
    """Convert a component store result without changing its field names."""

    if isinstance(value, BaseModel):
        return _json_safe(value.model_dump(mode="json"))
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Mapping):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(item) for item in value]
    return value


_DIRECT_COMPOSE_BUNDLE_ROLES = frozenset({
    "pose",
    "character",
    "outfit",
    "expression",
    "situation",
    "composition",
    "background",
    "camera",
    "lighting",
})
_DIRECT_COMPOSE_SLOT_ROLES = frozenset({"character", "outfit", "expression"})


def _bundle_reference(value: Any, *, role_id: str | None = None, slot_index: int | None = None) -> dict[str, Any]:
    """Normalize one untrusted bundle reference without retaining prompt text."""

    if isinstance(value, str):
        return {
            "namespace_path": value,
            **({"role_id": role_id} if role_id else {}),
            **({"slot_index": slot_index} if slot_index is not None else {}),
        }
    if not isinstance(value, Mapping):
        return {
            **({"role_id": role_id} if role_id else {}),
            **({"slot_index": slot_index} if slot_index is not None else {}),
        }
    nested = value.get("component") or value.get("identity")
    source = dict(nested) if isinstance(nested, Mapping) else {}
    # The outer descriptor wins for bundle-specific role/slot fields, while
    # identity fields can be supplied either flat or under ``component``.
    for key, child in value.items():
        if key not in {"component", "identity"}:
            source[key] = child
    if role_id and not source.get("role_id") and not source.get("role"):
        source["role_id"] = role_id
    if slot_index is not None and source.get("slot_index") is None:
        source["slot_index"] = slot_index
    return source


def _bundle_role_entries(definition: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = definition.get("role_overrides")
    if raw is None:
        raw = definition.get("roles")
    if raw is None:
        raw = definition.get("stage_overrides")
    entries: list[dict[str, Any]] = []
    if isinstance(raw, Mapping):
        for role_key, value in raw.items():
            values = value if isinstance(value, list) else [value]
            for item in values:
                role_id = str(role_key).strip().casefold()
                if isinstance(item, Mapping):
                    role_id = str(item.get("role_id") or item.get("role") or role_id).strip().casefold()
                    stage_id = str(item.get("stage_id") or role_id).strip().casefold()
                    slot_index = item.get("slot_index")
                else:
                    stage_id = role_id
                    slot_index = None
                entries.append({
                    "role_id": role_id,
                    "stage_id": stage_id,
                    "slot_index": slot_index,
                    "reference": _bundle_reference(item, role_id=role_id),
                })
        return entries
    if isinstance(raw, (list, tuple)):
        for item in raw:
            if not isinstance(item, Mapping):
                entries.append({"role_id": "", "stage_id": "", "slot_index": None, "reference": _bundle_reference(item)})
                continue
            role_id = str(item.get("role_id") or item.get("role") or "").strip().casefold()
            stage_id = str(item.get("stage_id") or role_id).strip().casefold()
            entries.append({
                "role_id": role_id,
                "stage_id": stage_id,
                "slot_index": item.get("slot_index"),
                "reference": _bundle_reference(item, role_id=role_id or None),
            })
    return entries


def _bundle_fragment_entries(definition: Mapping[str, Any]) -> list[Any]:
    raw = definition.get("fragments")
    if raw is None:
        raw = definition.get("fragment_refs")
    if isinstance(raw, Mapping):
        return list(raw.values())
    if isinstance(raw, (list, tuple)):
        return list(raw)
    return []


def _bundle_component_records(values: Sequence[Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for value in values:
        source = _json_safe(value)
        if not isinstance(source, Mapping):
            continue
        source = dict(source)
        latest = source.get("latest_revision")
        revisions = [item for item in source.get("revisions", ()) if isinstance(item, Mapping)]
        if isinstance(latest, Mapping) and not any(
            str(item.get("component_revision_id") or item.get("id") or "")
            == str(latest.get("component_revision_id") or latest.get("id") or "")
            for item in revisions
        ):
            revisions.append(latest)
        if not revisions and isinstance(latest, Mapping):
            revisions = [latest]
        records.append({
            "component_id": str(source.get("component_id") or source.get("id") or ""),
            "component_kind": str(source.get("component_kind") or ""),
            "role_id": str(source.get("role_id") or "").strip().casefold() or None,
            "namespace_path": str(source.get("namespace_path") or "").strip().casefold(),
            "status": str(source.get("status") or "active").strip().casefold(),
            "revisions": [dict(item) for item in revisions],
        })
    return records


def _resolve_bundle_component(
    reference: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    expected_role: str | None,
    fragment: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    role_id = str(reference.get("role_id") or reference.get("role") or expected_role or "").strip().casefold() or None
    if fragment:
        if reference.get("role_id") or reference.get("role"):
            return None, "fragment_role_invalid"
    elif role_id not in _DIRECT_COMPOSE_BUNDLE_ROLES:
        return None, "bundle_role_unknown"
    namespace = reference.get("namespace_path") or reference.get("namespace")
    if namespace:
        try:
            namespace = _normal_namespace(str(namespace))
        except ValueError:
            return None, "namespace_invalid"
    component_id = str(reference.get("component_id") or reference.get("id") or "").strip()
    candidates = [item for item in records if (
        (component_id and str(item.get("component_id") or "") == component_id)
        or (namespace and str(item.get("namespace_path") or "") == namespace)
    )]
    if component_id and namespace:
        candidates = [item for item in candidates if str(item.get("component_id") or "") == component_id and str(item.get("namespace_path") or "") == namespace]
    if not candidates:
        return None, "component_not_found"
    component = candidates[0]
    if component.get("status") != "active":
        return None, "component_unavailable"
    kind = str(component.get("component_kind") or "")
    if fragment and kind != "fragment":
        return None, "component_kind_mismatch"
    if not fragment and kind != "selectable":
        return None, "component_kind_mismatch"
    if not fragment and str(component.get("role_id") or "").casefold() != role_id:
        return None, "component_role_mismatch"
    revision_id = str(reference.get("component_revision_id") or reference.get("revision_id") or "").strip()
    revision_number = reference.get("revision")
    if revision_number is None:
        revision_number = reference.get("revision_number")
    if revision_number is None and reference.get("version") is not None:
        version = reference.get("version")
        if isinstance(version, int):
            revision_number = version
        elif isinstance(version, str) and re.fullmatch(r"v?\d+", version.strip(), flags=re.IGNORECASE):
            revision_number = int(version.strip().lstrip("vV"))
        elif not revision_id:
            revision_id = str(version).strip()
    if not revision_id and revision_number is None:
        return None, "component_revision_required"
    if revision_number is not None:
        try:
            revision_number = int(revision_number)
        except (TypeError, ValueError):
            return None, "component_revision_unknown"
        if revision_number < 1:
            return None, "component_revision_unknown"
    revisions = [item for item in component.get("revisions", ()) if isinstance(item, Mapping)]
    # An explicitly pinned immutable revision is authoritative.  In
    # particular, a stale/foreign immutable ID must not silently resolve to a
    # same-numbered revision; numeric-only definitions retain their legacy
    # compatibility path below.
    revision = next((item for item in revisions if revision_id and str(item.get("component_revision_id") or item.get("id") or "") == revision_id), None)
    if revision is None and not revision_id and revision_number is not None:
        revision = next((item for item in revisions if int(item.get("revision", 0) or 0) == revision_number), None)
    if revision is None:
        return None, "component_revision_not_found"
    resolved_revision_id = str(revision.get("component_revision_id") or revision.get("id") or "").strip()
    if not resolved_revision_id:
        return None, "component_revision_unknown"
    resolved_revision_number = int(revision.get("revision", revision_number or 0) or 0)
    if resolved_revision_number < 1:
        return None, "component_revision_unknown"
    label = str(revision.get("label") or component.get("namespace_path") or resolved_revision_id).strip()
    identity: dict[str, Any] = {
        "component_id": str(component.get("component_id") or ""),
        "component_revision_id": resolved_revision_id,
        "revision": resolved_revision_number,
        "component_kind": kind,
        "namespace_path": str(component.get("namespace_path") or ""),
        "label": label,
    }
    if not fragment:
        identity["role_id"] = role_id
    return identity, None


def _resolve_prompt_bundle(
    definition: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    *,
    scope: ScopeContext | None = None,
) -> PromptBundleResponse | None:
    bundle_id = str(definition.get("id") or definition.get("bundle_id") or "").strip()
    label = str(definition.get("label") or definition.get("name") or "").strip()
    if not bundle_id or not label:
        return None
    description = str(definition.get("description") or "").strip()
    reasons: list[str] = []
    declared_scope = definition.get("scope")
    if declared_scope is not None:
        if not isinstance(declared_scope, Mapping):
            reasons.append("bundle_scope_unavailable")
        else:
            declared_workspace = str(declared_scope.get("workspace_id") or "").strip()
            declared_project = str(declared_scope.get("project_id") or "").strip()
            if not declared_workspace or not declared_project or scope is None:
                reasons.append("bundle_scope_unavailable")
            elif declared_workspace != scope.workspace_id or declared_project != scope.project_id:
                reasons.append("bundle_scope_mismatch")
    raw_party = definition.get("party_size")
    explicit_party = raw_party is not None
    try:
        party_size = int(raw_party) if raw_party is not None else 1
    except (TypeError, ValueError):
        party_size = 1
        reasons.append("bundle_party_size_invalid")
    if party_size < 1 or party_size > 3:
        reasons.append("bundle_party_size_invalid")
        party_size = min(3, max(1, party_size))
    declared_party_size = party_size
    resolved_overrides: list[PromptBundleRoleOverrideResponse] = []
    seen_overrides: set[tuple[str, int | None]] = set()
    for entry in _bundle_role_entries(definition):
        role_id = str(entry.get("role_id") or "").strip().casefold()
        stage_id = str(entry.get("stage_id") or role_id).strip().casefold()
        slot_value = entry.get("slot_index")
        try:
            slot_index = int(slot_value) if slot_value is not None else None
        except (TypeError, ValueError):
            slot_index = None
            reasons.append("slot_index_invalid")
        if slot_index is not None and (slot_index < 0 or slot_index > 2):
            reasons.append("slot_index_invalid")
            slot_index = None
        if role_id in _DIRECT_COMPOSE_SLOT_ROLES and slot_index is not None:
            if explicit_party and slot_index >= declared_party_size:
                reasons.append("slot_index_out_of_party_size")
            else:
                party_size = max(party_size, slot_index + 1)
        # A role/slot identifies one Direct Compose override.  The stage name
        # is a presentation/projection field and must not permit two entries
        # for the same role and slot under aliases.
        key = (role_id, slot_index)
        if key in seen_overrides:
            reasons.append("duplicate_role_override")
            continue
        seen_overrides.add(key)
        identity, reason = _resolve_bundle_component(entry.get("reference", {}), records, expected_role=role_id or None, fragment=False)
        if identity is None:
            reasons.append(reason or "component_unavailable")
            continue
        if explicit_party and slot_index is not None and slot_index >= declared_party_size:
            reasons.append("slot_index_out_of_party_size")
            continue
        resolved_overrides.append(PromptBundleRoleOverrideResponse(
            stage_id=stage_id,
            role_id=role_id,
            slot_index=slot_index,
            fixed_component_revision_id=identity["component_revision_id"],
            component=PromptBundleComponentIdentityResponse.model_validate(identity),
        ))
    resolved_fragments: list[PromptBundleFragmentResponse] = []
    seen_fragment_refs: set[tuple[str, str]] = set()
    seen_fragment_identities: set[tuple[str, str]] = set()
    for raw in _bundle_fragment_entries(definition):
        reference = _bundle_reference(raw)
        component_key = str(reference.get("component_id") or reference.get("id") or "").strip()
        namespace_key = str(reference.get("namespace_path") or reference.get("namespace") or "").strip().casefold()
        duplicate_key = (component_key, namespace_key)
        if duplicate_key != ("", "") and duplicate_key in seen_fragment_refs:
            reasons.append("duplicate_fragment")
            continue
        if duplicate_key != ("", ""):
            seen_fragment_refs.add(duplicate_key)
        identity, reason = _resolve_bundle_component(reference, records, expected_role=None, fragment=True)
        if identity is None:
            reasons.append(reason or "fragment_unavailable")
            continue
        resolved_key = (str(identity.get("component_id") or ""), str(identity.get("namespace_path") or "").casefold())
        if resolved_key in seen_fragment_identities:
            reasons.append("duplicate_fragment")
            continue
        seen_fragment_identities.add(resolved_key)
        resolved_fragments.append(PromptBundleFragmentResponse.model_validate(identity))
    unique_reasons = tuple(dict.fromkeys(reasons))
    available = not unique_reasons
    return PromptBundleResponse(
        id=bundle_id,
        label=label,
        description=description,
        party_size=party_size,
        available=available,
        unavailable_reasons=unique_reasons,
        role_overrides=tuple(resolved_overrides) if available else (),
        fragments=tuple(resolved_fragments) if available else (),
    )


def _scene_set_projection(value: Any) -> VariationSceneSetResponse | None:
    source = _json_safe(value)
    if not isinstance(source, Mapping):
        return None
    set_id = str(source.get("id") or source.get("scene_set_id") or "").strip()
    label = str(source.get("label") or source.get("name") or "").strip()
    namespace_prefix = str(source.get("namespace_prefix") or source.get("namespacePrefix") or "").strip()
    if not set_id or not label or not namespace_prefix:
        return None
    try:
        namespace_prefix = _normal_namespace(namespace_prefix)
    except ValueError:
        return None
    raw_steps = source.get("steps") or ()
    steps: list[str] = []
    if isinstance(raw_steps, (list, tuple)):
        for item in raw_steps:
            if isinstance(item, Mapping):
                step_id = str(item.get("id") or item.get("step_id") or "").strip()
            else:
                step_id = str(item).strip()
            if step_id:
                steps.append(step_id)
    return VariationSceneSetResponse(
        id=set_id,
        label=label,
        description=str(source.get("description") or "").strip(),
        namespace_prefix=namespace_prefix,
        steps=tuple(steps),
    )


def _canonical_component_response(value: Any) -> dict[str, Any]:
    """Return one explicit V2 component shape at the HTTP boundary."""

    source = _json_safe(value)
    if not isinstance(source, Mapping):
        raise ValueError("Prompt Component store returned a non-object result")
    component_id = source.get("component_id")
    revision_values = [item for item in source.get("revisions", ()) if isinstance(item, Mapping)]
    latest_value = source.get("latest_revision")
    if not isinstance(latest_value, Mapping):
        latest_value = revision_values[-1] if revision_values else None
    if latest_value is None:
        raise ValueError("Prompt Component store returned no latest revision")

    def revision_payload(item: Mapping[str, Any]) -> dict[str, Any]:
        return PromptComponentRevisionResponse.model_validate(
            {
                "component_revision_id": item.get("component_revision_id"),
                "component_id": item.get("component_id", component_id),
                "revision": item.get("revision", 1),
                "label": item.get("label"),
                "template_source": item.get("template_source", ""),
                "positive_segments": item.get("positive_segments", ()),
                "negative_template_source": item.get("negative_template_source", ""),
                "natural_text": item.get("natural_text"),
                "reference_assets": item.get("reference_assets", ()),
                "provenance": item.get("provenance", {}),
                "parameters": item.get("parameters", {}),
                "exports": item.get("exports", {}),
                "compatibility": item.get("compatibility", {}),
                "metadata": item.get("metadata", {}),
                "base_weight": item.get("base_weight", 1.0),
                "quality_score": item.get("quality_score", 0.5),
                "checksum": item.get("checksum"),
                "immutable": item.get("immutable", True),
                "created_by_principal_id": item.get("created_by_principal_id", ""),
                "created_at": item.get("created_at"),
            }
        ).model_dump(mode="json")

    revisions = tuple(revision_payload(item) for item in revision_values)
    latest = revision_payload(latest_value)
    if not revisions:
        revisions = (latest,)
    return PromptComponentResponse.model_validate(
        {
            "component_id": component_id,
            "workspace_id": source.get("workspace_id"),
            "project_id": source.get("project_id"),
            "component_kind": source.get("component_kind"),
            "role_id": source.get("role_id"),
            "namespace_path": source.get("namespace_path"),
            "material_category": source.get("material_category"),
            "handle": source.get("handle"),
            "aliases": source.get("aliases", ()),
            "status": source.get("status"),
            "latest_revision_id": source.get("latest_revision_id", latest["component_revision_id"]),
            "latest_revision": latest,
            "revisions": revisions,
        }
    ).model_dump(mode="json")


def _preview_public(value: Any) -> Any:
    """Project a saved V2 Preview into its stable public shape."""

    result = _public(value)
    if not isinstance(result, Mapping):
        return result
    result = dict(result)
    program_revision_id = result.get("program_revision_id") or result.get("prompt_program_revision_id")
    schema_revision_id = result.get("prompt_schema_revision_id")
    if "program" not in result and program_revision_id:
        result["program"] = {
            "id": result.get("program_id"),
            "revision_id": program_revision_id,
            "label": result.get("program_label", ""),
            "checksum": result.get("program_checksum"),
        }
    if "prompt_schema" not in result and schema_revision_id:
        result["prompt_schema"] = {
            "id": result.get("prompt_schema_id"),
            "revision_id": schema_revision_id,
            "label": result.get("prompt_schema_label", ""),
            "checksum": result.get("prompt_schema_checksum"),
        }
    result.pop("canonical_image_request", None)
    result.pop("canonical_image_request_json", None)
    return result


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


PROGRAM_KIND_DIRECT_COMPOSE = "direct_compose"


def _program_kind(value: Any) -> str | None:
    """Return the immutable program kind from a revision projection.

    Program revisions are returned as domain models by the Postgres store,
    while lightweight contract-test stores commonly return a mapping (and
    some rolling-deploy projections wrap the immutable definition in a
    ``definition`` object).  Normalize all of those shapes here; importantly,
    do not infer Direct Compose from a display label.
    """

    kind = _field(value, "program_kind")
    if kind is None:
        definition = _field(value, "definition") or _field(value, "definition_json")
        kind = _field(definition, "program_kind") if definition is not None else None
    if kind is None:
        return None
    kind_value = getattr(kind, "value", kind)
    return str(kind_value).strip().casefold() or None


def _is_direct_compose(value: Any) -> bool:
    return _program_kind(value) == PROGRAM_KIND_DIRECT_COMPOSE


def _trace_checksum(combination: Any) -> str:
    """Return the persisted trace checksum, deriving one for old snapshots.

    Older Preview rows predate a dedicated trace checksum.  Deriving a stable
    digest from their immutable trace fields keeps provenance complete without
    changing the stored Combination shape or exposing raw template sources.
    """

    existing = _field(combination, "trace_checksum")
    if existing:
        return str(existing)
    compiled_plan = _field(combination, "compiled_plan_json", _field(combination, "compiled_plan", {}))
    trace_source = compiled_plan if isinstance(compiled_plan, Mapping) else combination
    trace_payload = {
        key: _field(trace_source, key, _field(combination, key, ()))
        for key in (
            "variable_traces",
            "reference_traces",
            "choice_traces",
            "rule_traces",
            "fired_rules",
            "visibility_traces",
            "backtracking_traces",
            "contributions",
            "frames",
            "shared_revision_pins",
            "shared_revisions",
            "common_execution",
            "structured",
            "rejection_summary",
        )
    }
    try:
        encoded = json.dumps(trace_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        encoded = repr(trace_payload)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


_WORKER_ATOM_FIELDS = (
    "atom_key", "text", "category", "weight", "literal_tag", "channel", "component_id",
    "component_revision_id", "component_checksum", "stage_id", "slot_index",
    "frame_index", "rule_id", "labels", "suppressed",
)
_WORKER_PIN_FIELDS = (
    "stage_id", "role_id", "slot_index", "component_id", "component_revision_id",
    "component_checksum", "namespace_path", "label", "selection_mode", "locked", "score",
)
_WORKER_FRAME_FIELDS = (
    "frame_index", "source_order", "frame_id", "pose_frame_checksum", "structured",
    "common_positive_prompt", "common_negative_prompt", "slot_prompts",
    "slot_negative_prompts", "common_prompt", "positive_prompt", "negative_prompt",
    "flat_positive_prompt", "flat_negative_prompt", "placements", "fired_rules",
    "visibility_traces", "backtracking_traces",
)


def _worker_atom_projection(value: Any) -> dict[str, Any]:
    raw = _public(value)
    if not isinstance(raw, Mapping):
        raise ValueError("worker Variation atom must be an object")
    if "literal_tag" in raw and not isinstance(raw["literal_tag"], bool):
        raise ValueError("worker Variation atom literal_tag must be boolean")
    return {key: raw[key] for key in _WORKER_ATOM_FIELDS if key in raw}


def _worker_pin_projection(value: Any) -> dict[str, Any]:
    raw = _public(value)
    if not isinstance(raw, Mapping):
        raise ValueError("worker Variation component pin must be an object")
    return {key: raw[key] for key in _WORKER_PIN_FIELDS if key in raw}


def _worker_frame_slot_projection(value: Any) -> dict[str, Any]:
    raw = _public(value)
    if not isinstance(raw, Mapping):
        raise ValueError("worker Variation frame slot must be an object")
    result = {
        key: raw[key]
        for key in ("slot_index", "placement", "provides_labels", "positive_prompt", "negative_prompt")
        if key in raw
    }
    result["positive_atoms"] = [_worker_atom_projection(item) for item in raw.get("positive_atoms", ())]
    result["negative_atoms"] = [_worker_atom_projection(item) for item in raw.get("negative_atoms", ())]
    return result


def _worker_frame_projection(value: Any) -> dict[str, Any]:
    raw = _public(value)
    if not isinstance(raw, Mapping):
        raise ValueError("worker Variation frame must be an object")
    result = {key: raw[key] for key in _WORKER_FRAME_FIELDS if key in raw}
    result["common_positive_atoms"] = [_worker_atom_projection(item) for item in raw.get("common_positive_atoms", ())]
    result["common_negative_atoms"] = [_worker_atom_projection(item) for item in raw.get("common_negative_atoms", ())]
    result["slot_overrides"] = [_worker_frame_slot_projection(item) for item in raw.get("slot_overrides", ())]
    result["shared_revision_pins"] = [_worker_pin_projection(item) for item in raw.get("shared_revision_pins", ())]
    return result


def _worker_frames_projection(value: Any) -> tuple[dict[str, Any], ...]:
    if value is None or value == "" or value == () or value == []:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("worker Variation frames must be an array")
    return tuple(_worker_frame_projection(item) for item in value)


def _worker_pins_projection(value: Any) -> tuple[dict[str, Any], ...]:
    if value is None or value == "" or value == () or value == []:
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError("worker Variation component pins must be an array")
    return tuple(_worker_pin_projection(item) for item in value)


def _program_error(code: str, message: str, status_code: int, *, retryable: bool = False, details: Mapping[str, Any] | None = None) -> HTTPException:
    detail: dict[str, Any] = {"code": code, "message": message, "retryable": retryable, "action": None}
    if details:
        detail.update(dict(details))
    return HTTPException(status_code=status_code, detail=detail)


def _map_error(exc: Exception) -> HTTPException:
    if exc.__class__.__name__ == "PromptTemplateSyntaxError":
        details = {}
        for field in ("line", "column", "offset"):
            value = getattr(exc, field, None)
            if isinstance(value, int):
                details[field] = value
        return _program_error("variation_template_syntax_error", "Variation template syntax is invalid", 422, details=details)
    if isinstance(exc, HTTPException):
        detail = exc.detail
        if isinstance(detail, Mapping) and str(detail.get("code", "")).startswith("variation_"):
            return exc
        marker = " ".join(str(item) for item in detail.values()).casefold() if isinstance(detail, Mapping) else str(detail).casefold()
        if exc.status_code == 403:
            return _program_error("variation_program_forbidden", "Variation Prompt Program mutation requires editor access", 403)
        if exc.status_code == 404:
            return exc
        if exc.status_code == 409:
            return _program_error("variation_program_idempotency_conflict", "Variation Prompt Program request conflicts with an existing resource", 409)
        if exc.status_code >= 500:
            return _program_error("variation_program_not_configured", "Variation Prompt Program persistence is unavailable", 503, retryable=True)
    else:
        # Domain solver errors carry a stable machine-readable detail code.
        # Preserve it at the HTTP boundary instead of reducing a Direct
        # Compose validation failure to the generic 503 fallback.
        domain_detail = getattr(exc, "detail", None)
        if isinstance(domain_detail, Mapping):
            code = str(domain_detail.get("code", ""))
            if code.startswith("variation_"):
                details = {key: value for key, value in domain_detail.items() if key != "code"}
                return _program_error(code, str(exc), 422, details=details)
        marker = str(exc).casefold()
        name = exc.__class__.__name__.casefold()
        if "notfound" in name or "not found" in marker or "scope" in marker:
            return _program_error("variation_program_not_found", "Variation Prompt Program resource was not found", 404)
        if "revision" in name and ("conflict" in name or "stale" in marker):
            return _program_error("variation_program_revision_conflict", "Variation Prompt Program revision is stale", 409)
        if "idempot" in name or "idempot" in marker or "conflict" in name or "already exists" in marker or "duplicate" in marker:
            return _program_error("variation_program_idempotency_conflict", "Variation Prompt Program request conflicts with an existing resource", 409)
    if any(token in marker for token in ("syntax", "parse", "template")):
        return _program_error("variation_template_syntax_error", "Variation template syntax is invalid", 422)
    if "unknown reference" in marker or "unknown ref" in marker:
        return _program_error("variation_template_unknown_reference", "Variation template reference is unknown", 422)
    if "cycle" in marker or "recursion" in marker:
        return _program_error("variation_template_reference_cycle", "Variation template references contain a cycle", 422)
    if "parameter" in marker and "missing" in marker:
        return _program_error("variation_template_missing_parameter", "Variation template parameter is missing", 422)
    if "variable" in marker and "missing" in marker:
        return _program_error("variation_template_missing_variable", "Variation template variable is missing", 422)
    if "role" in marker and "mismatch" in marker:
        return _program_error("variation_component_role_mismatch", "Variation component role does not match the stage", 422)
    if "stage" in marker and ("override" in marker or "invalid" in marker):
        return _program_error("variation_program_stage_override_invalid", "Variation Prompt Program stage override is invalid", 422)
    if "program" in marker and "cycle" in marker:
        return _program_error("variation_program_cycle", "Variation Prompt Program contains a cycle", 422)
    if "schema" in marker and "categor" in marker:
        return _program_error("variation_prompt_category_unknown", "Variation Prompt Schema category is unknown", 422)
    if "fixed" in marker and "scope" in marker:
        return _program_error("variation_fixed_component_scope_mismatch", "Fixed component is outside the requested stage or slot", 422)
    if "search budget" in marker:
        return _program_error("variation_program_search_budget_exhausted", "Variation Prompt Program search budget was exhausted", 409)
    if "space" in marker or "exhaust" in marker:
        return _program_error("variation_program_space_exhausted", "No compatible Prompt Program combinations are available", 409)
    if "asset" in marker and any(token in marker for token in ("unavailable", "outside", "ready", "checksum", "missing")):
        return _program_error("variation_program_input_asset_unavailable", "A pinned input asset is no longer available", 409)
    if "unsupported feature combination" in marker or "regional multi-character" in marker:
        return _program_error("variation_unsupported_feature_combination", "The selected provider cannot execute regional multi-character conditioning with the requested edit mode", 422)
    if "does not support character" in marker or "character prompts" in marker:
        return _program_error("variation_image_capability_unavailable", "The selected image provider does not support this structured Character Scene", 422)
    if "forbidden" in marker or "permission" in marker or "access" in marker:
        return _program_error("variation_program_forbidden", "Variation Prompt Program mutation requires editor access", 403)
    if isinstance(exc, (ValueError, TypeError)):
        return _program_error("variation_program_invalid", "Variation Prompt Program request is invalid", 422)
    return _program_error("variation_program_not_configured", "Variation Prompt Program persistence is unavailable", 503, retryable=True)


def _require_write(scope: ScopeContext) -> None:
    if not scope.can_write():
        raise _program_error("variation_program_forbidden", "Variation Prompt Program mutation requires editor access", 403)


def _dump(payload: BaseModel, *, exclude: set[str] | None = None) -> dict[str, Any]:
    return payload.model_dump(mode="json", exclude=exclude or set())


def _derived_run_key(operation_key: str, preview_id: str, combination_id: str) -> str:
    digest = hashlib.sha256(f"variation-program:{operation_key}:{preview_id}:{combination_id}".encode("utf-8")).hexdigest()
    return f"variation-program-run-{digest}"


def _run_id(value: Any) -> str | None:
    for key in ("image_generation_id", "run_id", "id"):
        candidate = _field(value, key)
        if candidate:
            return str(candidate)
    return None


async def _lookup_run(lookup: Callable[..., Any] | None, scope: ScopeContext, *, run_id: str | None = None, idempotency_key: str | None = None) -> Any | None:
    if lookup is None:
        return None
    attempts = []
    if run_id:
        attempts.extend([((scope, run_id), {}), ((), {"scope": scope, "run_id": run_id})])
    if idempotency_key:
        attempts.extend([((scope, idempotency_key), {}), ((), {"scope": scope, "idempotency_key": idempotency_key})])
    for args, kwargs in attempts:
        try:
            value = lookup(*args, **kwargs)
            return await value if inspect.isawaitable(value) else value
        except Exception:
            continue
    return None


async def _get_program_revision(store: Any, scope: ScopeContext, revision_id: str) -> Any | None:
    """Fetch a pinned Prompt Program revision when the adapter exposes it.

    The V2 route remains usable with a minimal persistence adapter during a
    rolling deploy.  In that case ``None`` is returned and callers retain the
    historical generic behavior.  Any adapter that advertises the getter is
    authoritative, so lookup failures are allowed to propagate as stable API
    errors rather than silently treating a missing Direct Program as generic.
    """

    getter = getattr(store, "get_program_revision", None)
    if not callable(getter):
        return None
    result = getter(scope, revision_id)
    return await result if inspect.isawaitable(result) else result


def _validate_program_mode(payload: PromptProgramPreviewRequest, program_revision: Any | None) -> bool:
    """Validate mode-dependent Preview invariants and return Direct status."""

    direct = _is_direct_compose(program_revision)
    # ``seed`` is an image-generation control, not the Variation sampler's
    # master seed.  It is accepted only after the server has fetched and
    # identified a Direct Compose revision.  Minimal stores cannot prove that
    # identity and therefore fail closed for seeded requests.
    if payload.image_request.seed is not None and not direct:
        raise _program_error("variation_program_invalid", "Variation master seed is server-owned", 422)
    if direct:
        if payload.sample_count != 1:
            raise _program_error(
                "variation_program_direct_compose_invalid",
                "Direct Compose preview must request exactly one sample",
                422,
            )
        random_overrides = [item.stage_id for item in payload.stage_overrides if item.mode == "random"]
        if random_overrides:
            raise _program_error(
                "variation_direct_random_not_allowed",
                "Direct Compose does not permit random stage overrides",
                422,
                details={"stage_ids": random_overrides},
            )
    return direct


def _component_payload(payload: PromptComponentCreateRequest) -> dict[str, Any]:
    raw = _dump(payload, exclude={"idempotency_key", "revision"})
    for alias in ("collection_key", "provides_labels", "requires_all_labels", "requires_any_labels", "excludes_labels", "definition"):
        raw.pop(alias, None)
    nested = _dump(payload.revision) if payload.revision is not None else {}
    for key, value in nested.items():
        raw.setdefault(key, value)
    raw["revision"] = nested or {key: raw[key] for key in ("label", "template_source", "default_category", "positive_segments", "negative_template_source", "natural_text", "reference_assets", "provenance", "parameters", "exports", "compatibility", "metadata", "base_weight", "quality_score") if key in raw}
    if payload.collection_key and not raw.get("role_id"):
        raw["role_id"] = payload.collection_key
    if payload.definition is not None:
        raw["metadata"] = payload.definition
        raw["revision"]["metadata"] = payload.definition
    aliases = {
        "provides": payload.provides_labels,
        "requires_all": payload.requires_all_labels,
        "requires_any": payload.requires_any_labels,
        "excludes": payload.excludes_labels,
    }
    if any(aliases.values()):
        compatibility = dict(raw.get("compatibility") or {})
        for key, values in aliases.items():
            if values:
                compatibility[key] = list(values)
        raw["compatibility"] = compatibility
        raw["revision"]["compatibility"] = compatibility
    return raw


def _revision_payload(payload: BaseModel) -> dict[str, Any]:
    raw = _dump(payload, exclude={"expected_latest_revision_id", "idempotency_key"})
    aliases = {
        "provides": getattr(payload, "provides_labels", ()),
        "requires_all": getattr(payload, "requires_all_labels", ()),
        "requires_any": getattr(payload, "requires_any_labels", ()),
        "excludes": getattr(payload, "excludes_labels", ()),
    }
    for alias in ("provides_labels", "requires_all_labels", "requires_any_labels", "excludes_labels", "definition"):
        raw.pop(alias, None)
    if any(aliases.values()):
        compatibility = dict(raw.get("compatibility") or {})
        for key, values in aliases.items():
            if values:
                compatibility[key] = list(values)
        raw["compatibility"] = compatibility
    definition = getattr(payload, "definition", None)
    if definition is not None:
        raw["metadata"] = definition
    return raw


def _renderer_target_from_snapshot(*values: Any) -> str | None:
    """Resolve the server-owned prompt renderer from a prepared snapshot."""

    for value in values:
        if value is None:
            continue
        # Local Comfy selections are server-owned even when their provider_id
        # is intentionally empty.  Make the Stable Diffusion renderer
        # explicit before inspecting optional provider/model aliases so
        # weighted atoms are never compiled with the plain dialect.
        executor = str(_field(value, "executor_kind", _field(value, "executor", "")) or "").casefold().replace("-", "_")
        if executor in {"comfy", "comfyui"}:
            return "stable_diffusion"
        direct = _field(value, "renderer_target") or _field(value, "prompt_renderer_target")
        if direct:
            text = str(getattr(direct, "value", direct)).casefold().replace("-", "_")
            if text in {"plain", "stable_diffusion", "sd", "novelai", "nai", "novel_ai"}:
                return "stable_diffusion" if text in {"sd", "stable_diffusion"} else ("novelai" if text in {"novelai", "nai", "novel_ai"} else "plain")
        nested = _field(value, "image_selection") or _field(value, "selection") or _field(value, "provider")
        nested_values = (nested, value)
        for candidate in nested_values:
            executor_kind = str(_field(candidate, "executor_kind", _field(candidate, "executor", "")) or "").casefold()
            if executor_kind in {"comfy", "comfyui"}:
                # Comfy selections are server-owned even when an older
                # catalog projection omits provider/model labels.  The typed
                # solver must not fall back to the plain dialect in that
                # case, because weighted atoms are provider syntax.
                return "stable_diffusion"
            provider = str(_field(candidate, "provider_id", "") or "").casefold()
            model = str(_field(candidate, "provider_model_id", _field(candidate, "model_id", "")) or "").casefold()
            if provider == "novelai" or provider.startswith("nai") or model.startswith("nai-"):
                return "novelai"
            if provider in {"sd", "stable_diffusion", "comfy", "comfyui"} or model.startswith("sd"):
                return "stable_diffusion"
    return None


def _saved_prompt_profile(combination: Any) -> Any:
    """Restore only a known version from the immutable Combination snapshot."""
    compiled = _field(combination, "compiled_plan_json", {})
    common = _field(compiled, "common_execution", {})
    enabled = _field(common, "prompt_profile_rules_enabled")
    if enabled is None or enabled is False:
        return None
    if enabled is not True:
        raise _program_error("variation_program_invalid", "Saved prompt profile setting is invalid", 422)
    from generation_studio.prompt_profiles import PROMPT_PROFILES

    profile_id = _field(common, "prompt_profile_id")
    profile = PROMPT_PROFILES.get(profile_id) if isinstance(profile_id, str) else None
    if profile is None or profile.profile_version != _field(common, "prompt_profile_version"):
        raise _program_error("variation_program_invalid", "Saved prompt profile is unavailable", 422)
    return profile


def _plan_mapping(value: Any) -> dict[str, Any]:
    """Return a JSON-shaped solver plan without exposing object internals."""

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    raise _program_error("variation_program_invalid", "Compiled Variation plan must be an object", 422)


def _ordered_compiled_frames(value: Any) -> tuple[dict[str, Any], ...]:
    """Validate and normalize the server-owned source frame order."""

    if value is None or value == "" or value == () or value == []:
        return ()
    if not isinstance(value, (list, tuple)):
        raise _program_error("variation_program_invalid", "Compiled Variation frames must be an array", 422)
    try:
        frames = [
            item if isinstance(item, CompiledPromptFrame) else CompiledPromptFrame.model_validate(item)
            for item in value
        ]
    except (TypeError, ValueError) as exc:
        # A typed frame is the only accepted multi-frame persistence shape;
        # in particular, raw Comfy graphs and filesystem paths cannot cross
        # into compiled_plan_json.
        raise _program_error("variation_program_invalid", "Compiled Variation frame is invalid", 422) from exc
    frames.sort(key=lambda item: (item.source_order, item.frame_index))
    if [item.frame_index for item in frames] != list(range(len(frames))):
        raise _program_error("variation_program_invalid", "Compiled Variation frames are not contiguous", 422)
    if [item.source_order for item in frames] != list(range(1, len(frames) + 1)):
        raise _program_error("variation_program_invalid", "Compiled Variation frames are not in source order", 422)
    return tuple(canonical_compiled_prompt_frame_projection(item) for item in frames)


def _component_pin_records(value: Any, *, field: str) -> tuple[dict[str, Any], ...]:
    """Normalize immutable component revision pins for persistence."""

    if value is None or value == "" or value == () or value == [] or value == {}:
        return ()
    if isinstance(value, Mapping):
        values = (value,)
    elif isinstance(value, (list, tuple)):
        values = tuple(value)
    else:
        raise _program_error("variation_program_invalid", f"{field} must be an array", 422)
    try:
        return tuple(canonical_prompt_program_member_projection(item) for item in values)
    except (TypeError, ValueError) as exc:
        raise _program_error("variation_program_invalid", f"{field} contains an invalid revision pin", 422) from exc


def _placement_records(value: Any, *, field: str) -> tuple[Any, ...]:
    """Normalize typed Character placements used by the execution plan."""

    if value is None or value == "" or value == () or value == []:
        return ()
    if not isinstance(value, (list, tuple)):
        raise _program_error("variation_program_invalid", f"{field} must be an array", 422)
    normalized: list[Any] = []
    try:
        for item in value:
            normalized.append(
                None
                if item is None
                else (
                    item.model_dump(mode="json")
                    if isinstance(item, PromptCharacterPlacement)
                    else PromptCharacterPlacement.model_validate(item).model_dump(mode="json")
                )
            )
    except (TypeError, ValueError) as exc:
        raise _program_error("variation_program_invalid", f"{field} contains an invalid placement", 422) from exc
    return tuple(normalized)


def _fragment_pin_records(value: Any, *, field: str) -> tuple[dict[str, Any], ...]:
    """Normalize compiler-owned Prompt Component fragment revision pins."""

    if value is None or value == "" or value == () or value == [] or value == {}:
        return ()
    if isinstance(value, Mapping):
        values = (value,)
    elif isinstance(value, (list, tuple)):
        values = tuple(value)
    else:
        raise _program_error("variation_program_invalid", f"{field} must be an array", 422)
    normalized: list[dict[str, Any]] = []
    try:
        for item in values:
            raw = item.model_dump(mode="json") if isinstance(item, BaseModel) else dict(item)
            if "namespace_path" not in raw and raw.get("namespace"):
                raw["namespace_path"] = raw["namespace"]
            if "checksum" not in raw and raw.get("component_checksum"):
                raw["checksum"] = raw["component_checksum"]
            normalized.append(PinnedPromptFragment.model_validate(raw).model_dump(mode="json"))
    except (TypeError, ValueError) as exc:
        raise _program_error("variation_program_invalid", f"{field} contains an invalid fragment pin", 422) from exc
    return tuple(normalized)


def _fragment_provenance_records(value: Any) -> tuple[dict[str, Any], ...]:
    """Normalize selected Prompt Library fragment provenance without text."""

    if value is None or value == "" or value == () or value == [] or value == {}:
        return ()
    if isinstance(value, Mapping):
        values = (value,)
    elif isinstance(value, (list, tuple)):
        values = tuple(value)
    else:
        raise _program_error("variation_program_invalid", "Prompt fragment provenance must be an array", 422)
    normalized: list[dict[str, Any]] = []
    try:
        for item in values:
            raw = item.model_dump(mode="json") if isinstance(item, BaseModel) else dict(item)
            if "namespace" not in raw and raw.get("namespace_path"):
                raw["namespace"] = raw["namespace_path"]
            if "checksum" not in raw and raw.get("component_checksum"):
                raw["checksum"] = raw["component_checksum"]
            pin = PromptFragmentProvenance.model_validate(raw)
            normalized.append(pin.model_dump(mode="json", exclude_none=True))
    except (TypeError, ValueError) as exc:
        raise _program_error("variation_program_invalid", "Prompt fragment provenance is invalid", 422) from exc
    return tuple(normalized)


def _compiled_plan_snapshot(
    plan: Mapping[str, Any],
    *,
    frames: tuple[dict[str, Any], ...],
    shared_revision_pins: tuple[dict[str, Any], ...],
    structured: dict[str, Any] | None,
    shared_revisions: Mapping[str, Any],
    base_positive_prompt: str,
    base_negative_prompt: str,
    fragment_positive_prompt: str,
    fragment_negative_prompt: str,
    prompt_fragment_provenance: tuple[dict[str, Any], ...],
    fragments_compiled_into_base: bool,
    image_model_selection_id: str | None,
    common_execution: Mapping[str, Any],
) -> dict[str, Any]:
    """Build the closed, typed JSON envelope stored on a Combination."""

    fields = set(getattr(CompiledPromptProgramPlan, "model_fields", {}) or {})
    required = {
        "program_revision_id",
        "program_checksum",
        "prompt_schema_revision_id",
        "prompt_schema_checksum",
        "party_size",
    }
    if required <= set(plan):
        try:
            typed = CompiledPromptProgramPlan.model_validate(
                {key: plan[key] for key in fields if key in plan}
            )
            snapshot = canonical_compiled_prompt_program_plan_projection(typed)
        except (TypeError, ValueError) as exc:
            raise _program_error("variation_program_invalid", "Compiled Variation plan is invalid", 422) from exc
    else:
        # Minimal adapters used during a rolling deploy may return only the
        # legacy flat fields. Preserve those known fields while refusing all
        # unknown graph/path/secret-bearing keys.
        snapshot = {
            key: _public(plan[key])
            for key in fields
            if key in plan
        }

    if structured is not None:
        snapshot["structured"] = structured
    if "frames" in plan or frames:
        snapshot["frames"] = list(frames)
    snapshot["shared_revision_pins"] = list(shared_revision_pins)
    if snapshot.get("members"):
        try:
            snapshot["members"] = [
                canonical_prompt_program_member_projection(item)
                for item in snapshot["members"]
            ]
        except (TypeError, ValueError) as exc:
            raise _program_error("variation_program_invalid", "Compiled Variation members are invalid", 422) from exc
    snapshot["shared_revisions"] = _public(dict(shared_revisions))
    snapshot["base_positive_prompt"] = base_positive_prompt
    snapshot["base_negative_prompt"] = base_negative_prompt
    snapshot["fragment_positive_prompt"] = fragment_positive_prompt
    snapshot["fragment_negative_prompt"] = fragment_negative_prompt
    snapshot["prompt_fragment_provenance"] = list(prompt_fragment_provenance)
    snapshot["fragments_compiled_into_base"] = fragments_compiled_into_base
    snapshot["image_model_selection_id"] = image_model_selection_id
    snapshot["common_execution"] = _public(dict(common_execution))

    # The plan compiler owns these labels/IDs in the solver result. Keep them
    # as scalar metadata for restart/replay, without copying arbitrary plan
    # extensions into JSONB.
    for key in ("program_id", "program_label", "prompt_schema_id", "prompt_schema_label"):
        if key in plan:
            value = _public(plan[key])
            if isinstance(value, (str, int, float, bool)) or value is None:
                snapshot[key] = value
    try:
        reject_secret_or_path(snapshot, "variation.compiled_plan")
    except ValueError as exc:
        raise _program_error("variation_program_invalid", "Compiled Variation plan contains an unsafe value", 422) from exc
    return snapshot


def _saved_structured_prompt(combination: Any) -> Mapping[str, Any] | None:
    structured = _field(combination, "structured") or _field(combination, "structured_prompt") or _field(combination, "structured_semantics")
    if isinstance(structured, BaseModel):
        structured = structured.model_dump(mode="json")
    if isinstance(structured, Mapping):
        return structured
    compiled = _field(combination, "compiled_plan_json", {})
    structured = _field(compiled, "structured")
    if isinstance(structured, BaseModel):
        structured = structured.model_dump(mode="json")
    return structured if isinstance(structured, Mapping) else None


def _saved_capabilities(*values: Any) -> ImageStructuredCapabilities | None:
    for value in values:
        if value is None:
            continue
        candidates = (
            _field(value, "structured_capabilities"),
            _field(value, "image_structured_capabilities"),
            _field(_field(value, "image_selection"), "structured_capabilities"),
            _field(_field(value, "selection"), "structured_capabilities"),
            _field(_field(value, "capability"), "structured_capabilities"),
        )
        for candidate in candidates:
            if candidate is None:
                continue
            try:
                return candidate if isinstance(candidate, ImageStructuredCapabilities) else ImageStructuredCapabilities.model_validate(candidate)
            except (TypeError, ValueError):
                raise _program_error("variation_image_capability_invalid", "Saved image capability metadata is invalid", 422)
    return None


async def _compile_preview_plans(
    store: Any,
    scope: ScopeContext,
    payload: PromptProgramPreviewRequest,
    *,
    fragment_revision_pins: Sequence[Mapping[str, Any]] = (),
    renderer_target: str | None = None,
    profile: Any = None,
) -> tuple[dict[str, Any], ...] | None:
    """Compile immutable Prompt Program plans when the V2 store is capable.

    The persistence adapter intentionally does not own solver logic.  During a
    rolling deploy a lightweight contract-test store may only persist a caller
    supplied preview; in that case ``None`` preserves the adapter's behavior.
    Production V2 stores expose all three read methods below, so every durable
    Preview is solver-produced before it is saved.
    """

    getter_program = getattr(store, "get_program_revision", None)
    getter_schema = getattr(store, "get_schema_revision", None)
    lister = getattr(store, "list_components", None)
    if not all(callable(item) for item in (getter_program, getter_schema, lister)):
        return None
    try:
        program_raw = getter_program(scope, payload.program_revision_id)
        schema_raw = getter_schema(scope, payload.prompt_schema_revision_id)
        components_raw = lister(scope, include_revisions=True)
        if inspect.isawaitable(program_raw):
            program_raw = await program_raw
        if inspect.isawaitable(schema_raw):
            schema_raw = await schema_raw
        if inspect.isawaitable(components_raw):
            components_raw = await components_raw
        from generation_studio.variation_program import (
            PromptComponentRevision,
            PromptProgramRevision,
            PromptProgramSolveRequest,
            PromptStageOverride,
            PromptSchemaRevision,
            PromptProgramSolver,
        )

        program = program_raw if isinstance(program_raw, PromptProgramRevision) else PromptProgramRevision.model_validate(program_raw)
        schema = schema_raw if isinstance(schema_raw, PromptSchemaRevision) else PromptSchemaRevision.model_validate(schema_raw)
        _validate_program_mode(payload, program)
        revisions: list[PromptComponentRevision] = []
        component_maps: list[dict[str, Any]] = []
        fixed_revision_ids = {item.fixed_component_revision_id for item in payload.stage_overrides if item.fixed_component_revision_id}
        fragment_revision_ids = {item.component_revision_id for item in payload.image_request.prompt_fragments}
        historical_fragment_revision_ids = {
            str(_field(item, "component_revision_id", ""))
            for item in fragment_revision_pins
            if _field(item, "component_revision_id")
        }
        pinned_revision_ids = (
            fixed_revision_ids
            | fragment_revision_ids
            | historical_fragment_revision_ids
        )
        for stable in components_raw or ():
            stable_map = stable.model_dump(mode="json") if isinstance(stable, BaseModel) else dict(stable) if isinstance(stable, Mapping) else {}
            if stable_map:
                component_maps.append(stable_map)
            latest = stable_map.get("latest_revision")
            all_revisions = stable_map.get("revisions")
            if isinstance(latest, Mapping):
                nested = [latest]
                # A fixed stage may intentionally pin an immutable historical
                # revision.  Include only those explicit pins; random stages
                # never see stale rows as candidates.
                if isinstance(all_revisions, (tuple, list)):
                    latest_id = latest.get("component_revision_id", latest.get("id"))
                    nested.extend(
                        item
                        for item in all_revisions
                        if isinstance(item, Mapping)
                        and item.get("component_revision_id", item.get("id")) in pinned_revision_ids
                        and item.get("component_revision_id", item.get("id")) != latest_id
                    )
            elif isinstance(all_revisions, (tuple, list)):
                nested = list(all_revisions[-1:])
            elif isinstance(all_revisions, Mapping):
                nested = [all_revisions]
            else:
                nested = ()
            if not nested:
                if stable_map.get("component_revision_id"):
                    nested = (stable_map,)
                else:
                    nested = ()
            for revision_raw in nested:
                revision_map = revision_raw.model_dump(mode="json") if isinstance(revision_raw, BaseModel) else dict(revision_raw)
                merged = dict(stable_map)
                merged.update(revision_map)
                # The stable component status is authoritative for every
                # revision snapshot.  Revisions are immutable and may still
                # carry the historical `active` value after their parent was
                # archived; never let that resurrect a fixed Direct ref.
                if str(stable_map.get("status", "")).casefold() == "archived":
                    merged["status"] = "archived"
                # The persistence projection uses ``id`` aliases in a few
                # rows; the domain model accepts the explicit public names.
                if "component_revision_id" not in merged and merged.get("id"):
                    merged["component_revision_id"] = merged["id"]
                if "component_id" not in merged and stable_map.get("component_id"):
                    merged["component_id"] = stable_map["component_id"]
                fields = set(getattr(PromptComponentRevision, "model_fields", {}) or {})
                if fields:
                    merged = {key: value for key, value in merged.items() if key in fields}
                try:
                    revisions.append(PromptComponentRevision.model_validate(merged))
                except (TypeError, ValueError):
                    # A malformed/incomplete component must fail closed when
                    # a real store is present rather than silently reducing
                    # the candidate pool.
                    raise _program_error("variation_component_definition_invalid", "Variation component definition is invalid", 422)
        overrides: dict[str, Any] = {}
        for item in payload.stage_overrides:
            # Domain solver currently models one override per stage.  The
            # API still validates stage+slot locks; the persisted plan pins
            # every selected member, and reroll applies slot locks later.
            override_key = f"{item.stage_id}:{item.slot_index}" if item.slot_index is not None else item.stage_id
            overrides[override_key] = PromptStageOverride(
                mode=item.mode,
                component_revision_id=item.fixed_component_revision_id,
                namespace_prefixes=item.include_namespace_prefixes,
            )
        request = PromptProgramSolveRequest(
            master_seed=payload.master_seed if payload.master_seed is not None else 0,
            sample_count=payload.sample_count,
            requested_party_size=payload.requested_party_size,
            stage_overrides=overrides,
            context_labels=payload.context_labels,
            renderer_target=renderer_target,
        )
        stage_map = {stage.stage_id: stage for stage in getattr(program, "stages", ())}
        for item in payload.stage_overrides:
            stage = stage_map.get(item.stage_id)
            if stage is None:
                raise _program_error("variation_program_stage_override_invalid", "Variation Prompt Program stage is unknown", 422)
            foreach = str(getattr(getattr(stage, "kind", None), "value", getattr(stage, "kind", ""))) == "for_each_slot_select_one"
            if foreach and item.slot_index is None:
                raise _program_error("variation_program_stage_override_invalid", "Slot stage override requires slot_index", 422)
            if not foreach and item.slot_index is not None:
                raise _program_error("variation_program_stage_override_invalid", "Scene stage override cannot specify slot_index", 422)
            if item.mode == "off" and getattr(stage, "required", True):
                raise _program_error("variation_program_stage_override_invalid", "Required stage cannot be disabled", 422)
            if item.mode == "fixed":
                candidate = next((revision for revision in revisions if revision.component_revision_id == item.fixed_component_revision_id), None)
                if candidate is None:
                    raise _program_error("variation_fixed_component_scope_mismatch", "Fixed component revision is missing or outside the requested scope", 422)
                status_value = getattr(getattr(candidate, "status", None), "value", getattr(candidate, "status", None))
                if str(status_value or "").casefold() == "archived":
                    raise _program_error("variation_fixed_component_archived", "Fixed component revision is archived", 422)
                if candidate.role_id != stage.role_id:
                    raise _program_error("variation_fixed_component_scope_mismatch", "Fixed component is outside the requested stage scope", 422)
                if stage.role_id == "pose" and payload.requested_party_size is not None:
                    party_size = _field(getattr(candidate, "metadata", None), "party_size")
                    if party_size != payload.requested_party_size:
                        raise _program_error("variation_fixed_pose_party_size_mismatch", "Fixed Pose does not match requested party size", 422)
        plans = PromptProgramSolver(program_revision=program, schema_revision=schema, components=revisions, profile=profile).solve(request)
        result: list[dict[str, Any]] = []
        for plan_index, plan in enumerate(plans):
            item = plan.model_dump(mode="json")
            if profile is not None:
                item.update(prompt_profile_rules_enabled=True, prompt_profile_id=profile.profile_id, prompt_profile_version=profile.profile_version)
            item["program_id"] = getattr(program, "prompt_program_id", None)
            item["program_label"] = getattr(program, "label", "")
            item["prompt_schema_id"] = getattr(schema, "prompt_schema_id", None)
            item["prompt_schema_label"] = getattr(schema, "label", "")
            if payload.image_request.prompt_fragments:
                try:
                    fragment_resolution = resolve_prompt_fragments(
                        payload.image_request.prompt_fragments,
                        revisions,
                        components=component_maps,
                        workspace_id=scope.workspace_id,
                        project_id=scope.project_id,
                        master_seed=payload.master_seed if payload.master_seed is not None else 0,
                        combination_ordinal=plan_index,
                        pinned_revisions=fragment_revision_pins,
                    )
                except PromptFragmentResolutionError as exc:
                    raise _program_error("variation_fragment_resolution_failed", "Prompt Library fragment could not be resolved", 422) from exc
                item["fragment_positive_prompt"] = fragment_resolution.positive
                item["fragment_negative_prompt"] = fragment_resolution.negative
                item["prompt_fragment_provenance"] = list(fragment_resolution.provenance)
            result.append(item)
        return tuple(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise _map_error(exc) from exc


def _plan_combinations(
    plans: Sequence[Mapping[str, Any] | BaseModel],
    image_request: ImageGenerationSemanticRequest,
    fixed_revision_ids: set[str] | None = None,
    *,
    master_seed: int = 0,
    fragments_compiled_into_base: bool = False,
) -> list[dict[str, Any]]:
    """Build immutable Combination snapshots from compiled solver plans."""

    base_positive = image_request.prompt.strip()
    base_negative = image_request.negative_prompt.strip()
    fixed_revision_ids = fixed_revision_ids or set()
    combinations: list[dict[str, Any]] = []
    for ordinal, raw_plan in enumerate(plans):
        plan = _plan_mapping(raw_plan)
        raw_shared_pins = plan.get("shared_revision_pins", ())
        if raw_shared_pins in (None, "", (), [], {}):
            raw_shared_pins = tuple(
                item
                for item in (plan.get("members", ()) or ())
                if _field(item, "role_id") in {"character", "outfit", "background"}
            )
        shared_revision_pins = _component_pin_records(
            raw_shared_pins,
            field="shared_revision_pins",
        )
        shared_components: dict[str, Any] = {}
        for pin in shared_revision_pins:
            role = str(pin.get("role_id") or "component")
            slot = pin.get("slot_index")
            key = f"{role}:{slot}" if slot is not None else role
            shared_components[key] = {
                "role_id": role,
                "slot_index": slot,
                "component_id": pin.get("component_id"),
                "component_revision_id": pin.get("component_revision_id"),
                "component_checksum": pin.get("component_checksum"),
            }
        frames = _ordered_compiled_frames(plan.get("frames"))
        structured_raw = plan.get("structured")
        structured: dict[str, Any] | None = None
        if structured_raw not in (None, "", {}, ()):
            try:
                structured = (
                    structured_raw.model_dump(mode="json")
                    if isinstance(structured_raw, CompiledPromptStructure)
                    else CompiledPromptStructure.model_validate(structured_raw).model_dump(mode="json")
                )
            except (TypeError, ValueError) as exc:
                raise _program_error("variation_program_invalid", "Compiled Variation structured prompt is invalid", 422) from exc
        placements = _placement_records(plan.get("placements"), field="placements")
        fragment_revisions = _fragment_pin_records(
            plan.get("pinned_fragment_revisions"),
            field="pinned_fragment_revisions",
        )
        prompt_fragment_provenance = _fragment_provenance_records(
            plan.get("prompt_fragment_provenance")
        )

        def compiled_text(name: str) -> str:
            value = plan.get(name, "")
            if value is None:
                return ""
            if not isinstance(value, str):
                raise _program_error("variation_program_invalid", f"Compiled Variation {name} is invalid", 422)
            try:
                reject_prompt_source(value, f"variation.{name}")
            except ValueError as exc:
                raise _program_error("variation_program_invalid", f"Compiled Variation {name} is unsafe", 422) from exc
            return value.strip()

        compiled_positive = compiled_text("flat_positive_prompt")
        compiled_negative = compiled_text("flat_negative_prompt")
        fragment_positive_compiled = compiled_text("fragment_positive_prompt")
        fragment_negative_compiled = compiled_text("fragment_negative_prompt")
        renderer_target = str(plan.get("renderer_target", "plain") or "plain")
        renderer_version = str(plan.get("renderer_version", "typed-prompt-v1") or "typed-prompt-v1")
        if renderer_target not in {"plain", "stable_diffusion", "novelai"}:
            raise _program_error("variation_program_invalid", "Compiled Variation renderer target is invalid", 422)
        if not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", renderer_version):
            raise _program_error("variation_program_invalid", "Compiled Variation renderer version is invalid", 422)
        material_in_base = bool(fragments_compiled_into_base or plan.get("fragments_compiled_into_base", False))
        fragment_execution_pins = [
            {
                "namespace_path": item["namespace"],
                "component_id": item["component_id"],
                "component_revision_id": item["component_revision_id"],
                "component_checksum": item.get("checksum", ""),
                **({"revision": item["revision"]} if "revision" in item else {}),
                **({"selection_order": item["selection_order"]} if "selection_order" in item else {}),
            }
            for item in prompt_fragment_provenance
        ]
        common_execution: dict[str, Any] = {
            "schema_version": "variation-sequence.common.v1",
            "base_positive_prompt": image_request.prompt,
            "base_negative_prompt": image_request.negative_prompt,
            "fragment_positive_prompt": fragment_positive_compiled,
            "fragment_negative_prompt": fragment_negative_compiled,
            "fragments_compiled_into_base": material_in_base,
            "pinned_fragment_revisions": fragment_execution_pins,
            "shared_revision_pins": list(shared_revision_pins),
            "renderer_target": renderer_target,
            "renderer_version": renderer_version,
        }
        if plan.get("prompt_profile_rules_enabled"):
            common_execution.update({key: plan[key] for key in ("prompt_profile_rules_enabled", "prompt_profile_id", "prompt_profile_version")})
        if fragment_positive_compiled or fragment_negative_compiled or prompt_fragment_provenance:
            common_execution["fragment_contribution"] = {
                "positive_prompt": fragment_positive_compiled,
                "negative_prompt": fragment_negative_compiled,
                "provenance": list(prompt_fragment_provenance),
            }
        shared_revisions = {
            "components": shared_components,
            "frames": list(frames),
            "image_semantics": image_request.image_semantics.model_dump(mode="json"),
        }
        compiled_plan = _compiled_plan_snapshot(
            plan,
            frames=frames,
            shared_revision_pins=shared_revision_pins,
            structured=structured,
            shared_revisions=shared_revisions,
            base_positive_prompt=image_request.prompt,
            base_negative_prompt=image_request.negative_prompt,
            fragment_positive_prompt=fragment_positive_compiled,
            fragment_negative_prompt=fragment_negative_compiled,
            prompt_fragment_provenance=prompt_fragment_provenance,
            fragments_compiled_into_base=material_in_base,
            image_model_selection_id=image_request.image_model_selection_id,
            common_execution=common_execution,
        )
        # Prompt Library fragments are compiled on the server before the
        # immutable Combination is persisted. Keeping them as a separate plan
        # field preserves identity/provenance while making preview text match
        # the prompt that submit will enqueue.
        # The normal helper contract receives the original identity-only
        # request, so fragment text is appended here after the manual base.
        #
        # create_program_preview may instead supply the server-prepared
        # canonical base. That base already contains Preset -> manual ->
        # fragment text in canonical order; preserve fragment provenance in
        # the plan/Combination but do not append its rendered text twice.
        fragment_positive = (
            ""
            if material_in_base
            else fragment_positive_compiled
        )
        fragment_negative = (
            ""
            if material_in_base
            else fragment_negative_compiled
        )
        positive_prompt = ", ".join(item for item in (base_positive, fragment_positive, compiled_positive) if item)
        negative_prompt = ", ".join(item for item in (base_negative, fragment_negative, compiled_negative) if item)
        if not positive_prompt:
            raise _program_error("variation_program_invalid", "Compiled variation prompt is empty", 422)
        if len(positive_prompt) > IMAGE_GENERATION_PROMPT_MAX_LENGTH or len(negative_prompt) > IMAGE_GENERATION_PROMPT_MAX_LENGTH:
            raise _program_error("variation_program_invalid", "Compiled variation prompt is too large", 422)
        sample_seed = int.from_bytes(hashlib.sha256(f"{master_seed}:combination:{ordinal}:{plan.get('plan_checksum', '')}".encode("utf-8")).digest()[:8], "big") & (2**63 - 1)
        members: list[dict[str, Any]] = []
        for raw_member in plan.get("members", ()) or ():
            member = canonical_prompt_program_member_projection(raw_member)
            member["label"] = member.get("label") or member.get("namespace_path", "")
            member["mode"] = "fixed" if member.get("component_revision_id") in fixed_revision_ids else "random"
            members.append(member)
        combinations.append(
            {
                "ordinal": ordinal,
                "party_size": plan.get("party_size"),
                "pose_frame_index": plan.get("pose_frame_index"),
                "pose_frame_id": plan.get("pose_frame_id"),
                "pose_frame_checksum": plan.get("pose_frame_checksum"),
                "frames": list(frames),
                "shared_revision_pins": shared_revision_pins,
                "shared_revisions": shared_revisions,
                "image_model_selection_id": image_request.image_model_selection_id,
                "renderer_target": renderer_target,
                "renderer_version": renderer_version,
                "placements": placements,
                "base_positive_prompt": image_request.prompt,
                "base_negative_prompt": image_request.negative_prompt,
                "members": members,
                "common_prompt": plan.get("common_prompt", ""),
                "slot_prompts": plan.get("slot_prompts", ()),
                "common_negative_prompt": plan.get("common_negative_prompt", ""),
                "slot_negative_prompts": plan.get("slot_negative_prompts", ()),
                # The immutable structured plan is the execution authority;
                # positive_prompt/negative_prompt below are only its flat
                # projection for legacy consumers and display.
                "structured": structured,
                "positive_prompt": positive_prompt,
                "negative_prompt": negative_prompt,
                "sample_seed": sample_seed,
                "combination_checksum": plan.get("plan_checksum"),
                "compiled_plan_json": compiled_plan,
                "compiled_plan_checksum": plan.get("plan_checksum"),
                "variable_traces": plan.get("variable_traces", ()),
                "reference_traces": plan.get("reference_traces", ()),
                "choice_traces": plan.get("choice_traces", ()),
                "rule_traces": plan.get("fired_rules", ()),
                "fired_rules": plan.get("fired_rules", ()),
                "visibility_traces": plan.get("visibility_traces", ()),
                "backtracking_traces": plan.get("backtracking_traces", ()),
                "contributions": plan.get("contributions", ()),
                "rejection_summary": plan.get("rejection_summary", {}),
                # Keep the compiler's own reference pins in their native
                # persistence shape. User-selected snippets use a separate
                # provenance list so the SQL adapter can normalize both
                # without dropping either lineage source.
                "fragment_revisions": fragment_revisions,
                "prompt_fragment_provenance": prompt_fragment_provenance,
                "fragment_positive_prompt": fragment_positive_compiled,
                "fragment_negative_prompt": fragment_negative_compiled,
                "fragments_compiled_into_base": material_in_base,
                "common_execution": common_execution,
            }
        )
    return combinations


def create_variation_program_router(
    store: Any,
    auth_dependency: Callable[..., Any],
    *,
    prepare_image_request: Callable[..., Any] | None = None,
    enqueue_image_request: Callable[..., Any] | None = None,
    run_lookup: Callable[..., Any] | None = None,
    prompt_profile_rules_enabled: Callable[..., Any] | None = None,
    selection_resolver: Callable[..., Any] | None = None,
    prefix: str = "",
) -> APIRouter:
    """Create authenticated V2 routes over an injected durable store."""

    router = APIRouter(prefix=prefix)

    async def require_scope(request: Request) -> ScopeContext:
        try:
            return _scope_from_context(await _auth_call(auth_dependency, request))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=401, detail="authentication required") from exc

    @router.get(VARIATION_SCENE_SETS_PATH, response_model=list[VariationSceneSetResponse])
    async def list_scene_sets(scope: ScopeContext = Depends(require_scope)) -> Any:
        """Return the server-owned, ordered Situation namespace catalog."""

        # ``scope`` is deliberately consumed by the authenticated dependency;
        # the starter catalog itself is immutable and contains no project data.
        _ = scope
        return [projected for item in starter_scene_sets() if (projected := _scene_set_projection(item)) is not None]

    @router.get(VARIATION_PROMPT_BUNDLES_PATH, response_model=list[PromptBundleResponse])
    async def list_prompt_bundles(scope: ScopeContext = Depends(require_scope)) -> Any:
        """Resolve optional bundle identities against the current project.

        No optional definition file means an intentionally empty catalog.  A
        store outage or unresolved identity keeps the bundle visible as
        unavailable while returning no component references or prompt text.
        """

        definitions = starter_prompt_bundles()
        if not definitions:
            return []
        try:
            values = await _store_call(
                store,
                ("list_components", "list_prompt_components"),
                scope,
                component_kind=None,
                role_id=None,
                status="active",
                namespace_prefix=None,
                include_revisions=True,
            )
        except Exception:
            values = ()
        records = _bundle_component_records(values if isinstance(values, Sequence) else ())
        result: list[PromptBundleResponse] = []
        for definition in definitions:
            if not isinstance(definition, Mapping):
                continue
            projected = _resolve_prompt_bundle(definition, records, scope=scope)
            if projected is not None:
                result.append(projected)
        return result

    async def resolve_preview_profile(scope: ScopeContext, canonical: Any) -> Any:
        if prompt_profile_rules_enabled is None:
            return None
        enabled = prompt_profile_rules_enabled(scope)
        if inspect.isawaitable(enabled):
            enabled = await enabled
        if not enabled:
            return None
        selection = _field(canonical, "image_selection") or _field(canonical, "selection") or canonical
        selection_id = _field(selection, "image_model_selection_id") or _field(canonical, "image_model_selection_id")
        if selection_resolver is not None and selection_id:
            selection = selection_resolver(selection_id, scope)
            if inspect.isawaitable(selection):
                selection = await selection
        from generation_studio.prompt_profiles import resolve_prompt_profile
        return resolve_prompt_profile(
            executor=_field(selection, "executor_kind", _field(canonical, "executor_kind")),
            provider_id=_field(selection, "provider_id"),
            family=_field(selection, "family_id", _field(selection, "family")),
            base_model_label=_field(selection, "base_model_label"),
        )

    async def validate_reference_assets(request: Request, scope: ScopeContext, assets: Sequence[MaterialReferenceAssetWire]) -> None:
        if not assets:
            return
        studio = getattr(request.app.state, "studio", None)
        core = getattr(studio, "core_store", None)
        resolver = getattr(core, "get_asset", None)
        if not callable(resolver):
            raise _program_error("variation_program_not_configured", "Asset persistence is unavailable", 503, retryable=True)
        for reference in assets:
            asset = resolver(scope, reference.asset_id)
            if inspect.isawaitable(asset):
                asset = await asset
            if not isinstance(asset, Mapping) or asset.get("checksum") != reference.checksum:
                raise _program_error("variation_component_asset_invalid", "Reference asset is unavailable or its checksum does not match", 422)

    # --- Components ---------------------------------------------------------
    @router.get(f"{VARIATION_COMPONENTS_PATH}/catalog", response_model=list[PromptComponentCatalogEntry])
    async def list_component_catalog(scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            return await _store_call(store, ("list_component_catalog",), scope)
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.get(VARIATION_COMPONENTS_PATH, response_model=list[PromptComponentResponse])
    async def list_components(
        component_kind: Literal["selectable", "fragment"] | None = Query(default=None),
        role_id: str | None = Query(default=None),
        status_filter: Literal["active", "archived"] | None = Query(default=None, alias="status"),
        namespace_prefix: str | None = Query(default=None),
        include_revisions: bool = Query(default=False),
        material_category: MaterialCategory | None = Query(default=None),
        scope: ScopeContext = Depends(require_scope),
    ) -> Any:
        try:
            # The canonical response is an immutable aggregate.  Always
            # hydrate the pinned revision fields so the response shape does
            # not change with a legacy flat-list projection flag.
            rows = await _store_call(store, ("list_components", "list_prompt_components"), scope, component_kind=component_kind, role_id=role_id, status=status_filter, namespace_prefix=namespace_prefix, include_revisions=True)
            projected = [_canonical_component_response(row) for row in rows]
            return [row for row in projected if material_category is None or row["material_category"] == material_category]
        except Exception as exc:
            raise _map_error(exc) from exc

    # Static path intentionally precedes ``/{component_id}`` for OpenAPI and
    # Starlette routing correctness.
    @router.post(f"{VARIATION_COMPONENTS_PATH}/validate-template", response_model=None)
    async def validate_template(payload: Mapping[str, Any], scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            _require_write(scope)
            validator = next((getattr(store, name, None) for name in ("validate_template", "validate_component_template") if callable(getattr(store, name, None))), None)
            if validator is None:
                # Parsing itself is side-effect free and can be served during
                # a rolling deploy even when the persistence adapter has not
                # added a convenience validator method yet.  Reference
                # closure resolution remains store-owned at Preview time.
                from generation_studio.variation_dynamic_prompt import parse_prompt_template

                source = payload.get("template_source")
                if not isinstance(source, str) or not source.strip():
                    raise _program_error("variation_template_syntax_error", "Variation template source is required", 422)
                parsed = parse_prompt_template(source)
                ast = getattr(parsed, "ast", parsed)
                return {"valid": True, "ast": _public(ast), "checksum": hashlib.sha256(source.encode("utf-8")).hexdigest()}
            result = validator(scope, dict(payload))
            projected = _public(await result if inspect.isawaitable(result) else result)
            if isinstance(projected, Mapping) and "valid" not in projected:
                projected = {"valid": True, **dict(projected)}
            return projected
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(f"{VARIATION_COMPONENTS_PATH}/wildcards/parse", response_model=None)
    async def parse_wildcards(payload: WildcardParseRequest, scope: ScopeContext = Depends(require_scope)) -> Any:
        """Convert a TXT/YAML/JSON wildcard file into fragment drafts (no writes)."""

        from generation_studio.wildcard_collections import parse_wildcard_source

        try:
            _require_write(scope)
            drafts, errors = parse_wildcard_source(payload.content, payload.format, payload.namespace_path)
        except VariationProgramError as exc:
            raise _program_error(exc.code, str(exc)[:240], 422) from exc
        except Exception as exc:
            raise _map_error(exc) from exc
        return {"items": [draft.as_payload() for draft in drafts], "errors": errors}

    @router.post(f"{VARIATION_COMPONENTS_PATH}/expand", response_model=None)
    async def expand_components_template(payload: WildcardExpandRequest, scope: ScopeContext = Depends(require_scope)) -> Any:
        """Render concrete prompts from a template against active fragments.

        Read-only preview used before Queue/Batch submission; it never creates
        a Run and never changes a component.
        """

        from generation_studio.wildcard_collections import expand_template, fragment_resolver

        try:
            rows = await _store_call(store, ("list_components", "list_prompt_components"), scope, component_kind="fragment", role_id=None, status="active", namespace_prefix=None, include_revisions=True)
            resolver = fragment_resolver(_canonical_component_response(row) for row in rows)
            return expand_template(payload.template_source, resolver=resolver, mode=payload.mode, count=payload.count, master_seed=payload.master_seed, offset=payload.offset)
        except VariationProgramError as exc:
            detail = getattr(exc, "detail", None)
            details = {key: value for key, value in detail.items() if key in {"line", "column", "offset"}} if isinstance(detail, Mapping) else {}
            path = getattr(exc, "namespace_path", None)
            if path:
                details["namespace_path"] = path
            raise _program_error(exc.code, str(exc)[:240], 422, details=details) from exc
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(f"{VARIATION_COMPONENTS_PATH}/bulk", response_model=list[PromptComponentResponse], status_code=status.HTTP_201_CREATED)
    async def bulk_create_components(payload: PromptComponentBulkCreateRequest, request: Request, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            _require_write(scope)
            for item in payload.components:
                await validate_reference_assets(request, scope, item.reference_assets)
            rows = await _store_call(
                store,
                ("bulk_create_components",),
                scope,
                tuple(_dump(item) for item in payload.components),
                idempotency_key=payload.idempotency_key,
            )
            return [_canonical_component_response(row) for row in rows]
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(VARIATION_COMPONENTS_PATH, response_model=PromptComponentResponse, status_code=status.HTTP_201_CREATED)
    async def create_component(payload: PromptComponentCreateRequest, request: Request, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            _require_write(scope)
            await validate_reference_assets(request, scope, payload.reference_assets)
            if payload.revision is not None:
                await validate_reference_assets(request, scope, payload.revision.reference_assets)
            row = await _store_call(store, ("create_component", "create_prompt_component"), scope, _component_payload(payload), idempotency_key=payload.idempotency_key)
            return _canonical_component_response(row)
        except Exception as exc:
            raise _map_error(exc) from exc

    async def _mention_rows(scope: ScopeContext) -> list[dict[str, Any]]:
        lister = getattr(store, "list_material_mentions", None)
        if callable(lister):
            # handle 付き素材だけを軽量に読む。全 component の hydrate は件数に比例して遅い。
            result = []
            for item in await lister(scope):
                assets = [dict(asset) for asset in (item.get("reference_assets_json") or []) if isinstance(asset, Mapping)]
                result.append({
                    "component_id": item["component_id"],
                    "latest_revision_id": item["latest_revision_id"],
                    "handle": item["handle"],
                    "aliases": list(item.get("aliases_json") or []),
                    "material_category": item.get("material_category"),
                    "status": item.get("status"),
                    "latest_revision": {"label": item.get("label") or "", "checksum": item.get("checksum") or "", "reference_assets": assets},
                })
            return result
        rows = await _store_call(store, ("list_components", "list_prompt_components"), scope, component_kind=None, role_id=None, status=None, namespace_prefix=None, include_revisions=True)
        return [_canonical_component_response(row) for row in rows]

    def _mention(row: Mapping[str, Any]) -> dict[str, Any]:
        revision = row["latest_revision"]
        assets = revision.get("reference_assets", ())
        primary = next((asset for asset in assets if asset.get("role") == "primary"), assets[0] if assets else None)
        return {"component_id": row["component_id"], "latest_revision_id": row["latest_revision_id"],
                "checksum": revision["checksum"], "handle": row["handle"], "label": revision["label"],
                "material_category": row["material_category"], "primary_asset_id": primary.get("asset_id") if primary else None}

    @router.get(f"{VARIATION_COMPONENTS_PATH}/mentions")
    async def search_mentions(q: str = Query(default=""), category: MaterialCategory | None = Query(default=None), scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            needle = unicodedata.normalize("NFKC", q).casefold()
            rows = await _mention_rows(scope)
            return [_mention(row) for row in rows if row["handle"] is not None and (category is None or row["material_category"] == category)
                    and any(needle in unicodedata.normalize("NFKC", value).casefold() for value in
                            (row["handle"] or "", row["latest_revision"]["label"], *row["aliases"]))][:20]
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(f"{VARIATION_COMPONENTS_PATH}/resolve-mentions")
    async def resolve_mentions(payload: ResolveMentionsRequest, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            rows = await _mention_rows(scope)
            indexed = {row["handle"].casefold(): row for row in rows if row["handle"]}
            items, unresolved = [], []
            for handle in payload.handles:
                row = indexed.get(unicodedata.normalize("NFKC", handle).casefold())
                if row is None:
                    unresolved.append(handle)
                else:
                    items.append(_mention(row))
            return {"items": items, "unresolved": unresolved}
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.patch(VARIATION_COMPONENT_PATH, response_model=PromptComponentResponse)
    async def patch_component(component_id: str, payload: PromptComponentPatchRequest, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            _require_write(scope)
            row = await _store_call(store, ("update_component",), scope, component_id, payload.model_dump(mode="json", exclude_unset=True))
            return _canonical_component_response(row)
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.get(VARIATION_COMPONENT_PATH, response_model=PromptComponentResponse)
    async def get_component(component_id: str, include_revisions: bool = Query(default=True), scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            return _canonical_component_response(await _store_call(store, ("get_component", "get_prompt_component"), scope, component_id, include_revisions=True))
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(f"{VARIATION_COMPONENT_PATH}/revisions", response_model=PromptComponentResponse, status_code=status.HTTP_201_CREATED)
    async def append_component_revision(component_id: str, payload: PromptComponentRevisionRequest, request: Request, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            _require_write(scope)
            await validate_reference_assets(request, scope, payload.reference_assets)
            row = await _store_call(store, ("append_component_revision", "create_component_revision"), scope, component_id, _revision_payload(payload), expected_latest_revision_id=payload.expected_latest_revision_id, idempotency_key=payload.idempotency_key)
            return _canonical_component_response(row)
        except Exception as exc:
            raise _map_error(exc) from exc

    async def _component_status(component_id: str, payload: PromptResourceStatusRequest, scope: ScopeContext, target: str) -> Any:
        _require_write(scope)
        return _canonical_component_response(await _store_call(store, (target,), scope, component_id, expected_latest_revision_id=payload.expected_latest_revision_id))

    @router.post(f"{VARIATION_COMPONENT_PATH}/archive", response_model=PromptComponentResponse)
    async def archive_component(component_id: str, payload: PromptResourceStatusRequest | None = None, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            return await _component_status(component_id, payload or PromptResourceStatusRequest(), scope, "archive_component")
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(f"{VARIATION_COMPONENT_PATH}/restore", response_model=PromptComponentResponse)
    async def restore_component(component_id: str, payload: PromptResourceStatusRequest | None = None, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            return await _component_status(component_id, payload or PromptResourceStatusRequest(), scope, "restore_component")
        except Exception as exc:
            raise _map_error(exc) from exc

    # --- Program and Schema resources --------------------------------------
    def _resource_routes(base: str, item_path: str, kind: Literal["program", "schema"]) -> None:
        # The handler is shared by Program and Schema resources.  FastAPI
        # requires a path parameter name to match the function signature, so
        # normalize the internal placeholder while keeping the public route
        # constants (and resulting URL) stable.
        item_path = re.sub(r"\{[^}]+\}", "{resource_id}", item_path)
        if kind == "program":
            create_model = PromptProgramCreateRequest
            revision_model = PromptProgramRevisionRequest
            list_names = ("list_programs", "list_prompt_programs")
            create_names = ("create_program", "create_prompt_program")
            get_names = ("get_program", "get_prompt_program")
            append_names = ("append_program_revision", "create_program_revision")
            archive_name, restore_name = "archive_program", "restore_program"
        else:
            create_model = PromptSchemaCreateRequest
            revision_model = PromptSchemaRevisionRequest
            list_names = ("list_schemas", "list_prompt_schemas")
            create_names = ("create_schema", "create_prompt_schema")
            get_names = ("get_schema", "get_prompt_schema")
            append_names = ("append_schema_revision", "create_schema_revision")
            archive_name, restore_name = "archive_schema", "restore_schema"

        @router.get(base, response_model=None)
        async def _list_resource(include_revisions: bool = Query(default=False), scope: ScopeContext = Depends(require_scope)) -> Any:
            try:
                try:
                    rows = await _store_call(store, list_names, scope, include_revisions=include_revisions)
                except TypeError:
                    # Program/Schema stores expose immutable revisions by
                    # default and therefore may not accept the component
                    # list's include_revisions filter.
                    rows = await _store_call(store, list_names, scope)
                return _public(rows)
            except Exception as exc:
                raise _map_error(exc) from exc

        @router.post(base, response_model=None, status_code=status.HTTP_201_CREATED)
        async def _create_resource(payload: dict[str, Any], scope: ScopeContext = Depends(require_scope)) -> Any:
            try:
                _require_write(scope)
                typed = create_model.model_validate(payload)
                data = _dump(typed, exclude={"idempotency_key"})
                row = await _store_call(store, create_names, scope, data, idempotency_key=typed.idempotency_key)
                return _public(row)
            except Exception as exc:
                raise _map_error(exc) from exc

        @router.get(item_path, response_model=None)
        async def _get_resource(resource_id: str, include_revisions: bool = Query(default=True), scope: ScopeContext = Depends(require_scope)) -> Any:
            try:
                return _public(await _store_call(store, get_names, scope, resource_id, include_revisions=include_revisions))
            except Exception as exc:
                raise _map_error(exc) from exc

        @router.post(f"{item_path}/revisions", response_model=None, status_code=status.HTTP_201_CREATED)
        async def _append_resource_revision(resource_id: str, payload: dict[str, Any], scope: ScopeContext = Depends(require_scope)) -> Any:
            try:
                _require_write(scope)
                typed = revision_model.model_validate(payload)
                data = _revision_payload(typed)
                row = await _store_call(store, append_names, scope, resource_id, data, expected_latest_revision_id=typed.expected_latest_revision_id, idempotency_key=typed.idempotency_key)
                return _public(row)
            except Exception as exc:
                raise _map_error(exc) from exc

        @router.post(f"{item_path}/archive", response_model=None)
        async def _archive_resource(resource_id: str, payload: PromptResourceStatusRequest | None = None, scope: ScopeContext = Depends(require_scope)) -> Any:
            try:
                _require_write(scope)
                return _public(await _store_call(store, (archive_name,), scope, resource_id, expected_latest_revision_id=(payload or PromptResourceStatusRequest()).expected_latest_revision_id))
            except Exception as exc:
                raise _map_error(exc) from exc

        @router.post(f"{item_path}/restore", response_model=None)
        async def _restore_resource(resource_id: str, payload: PromptResourceStatusRequest | None = None, scope: ScopeContext = Depends(require_scope)) -> Any:
            try:
                _require_write(scope)
                return _public(await _store_call(store, (restore_name,), scope, resource_id, expected_latest_revision_id=(payload or PromptResourceStatusRequest()).expected_latest_revision_id))
            except Exception as exc:
                raise _map_error(exc) from exc

    _resource_routes(VARIATION_PROGRAMS_PATH, VARIATION_PROGRAM_PATH, "program")
    _resource_routes(VARIATION_SCHEMAS_PATH, VARIATION_SCHEMA_PATH, "schema")

    # --- V2 Preview ---------------------------------------------------------
    async def _hydrate_preview_refs(scope: ScopeContext, row: Any) -> Any:
        """Fill stable Program/Schema IDs when a SQL projection stores only revision pins."""

        if not isinstance(row, Mapping):
            return row
        data = dict(row)
        program = data.get("program") if isinstance(data.get("program"), Mapping) else {}
        schema = data.get("prompt_schema") if isinstance(data.get("prompt_schema"), Mapping) else {}
        getter_program = getattr(store, "get_program_revision", None)
        getter_schema = getattr(store, "get_schema_revision", None)
        program_revision_id = data.get("program_revision_id") or data.get("prompt_program_revision_id")
        if callable(getter_program) and program_revision_id and (not program.get("id") or not program.get("label")):
            try:
                revision = getter_program(scope, program_revision_id)
                if inspect.isawaitable(revision):
                    revision = await revision
                program = {
                    "id": _field(revision, "prompt_program_id"),
                    "revision_id": program_revision_id,
                    "label": _field(revision, "label", ""),
                    "checksum": _field(revision, "checksum"),
                }
                data["program"] = program
            except Exception:
                pass
        if callable(getter_schema) and data.get("prompt_schema_revision_id") and (not schema.get("id") or not schema.get("label")):
            try:
                revision = getter_schema(scope, data["prompt_schema_revision_id"])
                if inspect.isawaitable(revision):
                    revision = await revision
                schema = {
                    "id": _field(revision, "prompt_schema_id"),
                    "revision_id": data["prompt_schema_revision_id"],
                    "label": _field(revision, "label", ""),
                    "checksum": _field(revision, "checksum"),
                }
                data["prompt_schema"] = schema
            except Exception:
                pass
        # List projections intentionally omit combinations, but the browser
        # summary adapter still needs stable labels/counts for saved previews.
        if program_revision_id:
            data.setdefault("program_revision_id", program_revision_id)
        if isinstance(data.get("program"), Mapping):
            resolved_program = data["program"]
            data.setdefault("program_id", resolved_program.get("id"))
            data.setdefault("program_label", resolved_program.get("label", ""))
            data.setdefault("program_checksum", resolved_program.get("checksum"))
        if isinstance(data.get("prompt_schema"), Mapping):
            resolved_schema = data["prompt_schema"]
            data.setdefault("prompt_schema_id", resolved_schema.get("id"))
            data.setdefault("prompt_schema_label", resolved_schema.get("label", ""))
            data.setdefault("prompt_schema_checksum", resolved_schema.get("checksum"))
        if "combination_count" not in data and "requested_count" in data:
            data["combination_count"] = data.get("requested_count")
        return data

    @router.post(VARIATION_PROGRAM_PREVIEWS_PATH, response_model=None, status_code=status.HTTP_201_CREATED)
    async def create_program_preview(raw_payload: dict[str, Any], scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            _require_write(scope)
            payload = PromptProgramPreviewRequest.model_validate(raw_payload)
            program_revision = await _get_program_revision(store, scope, payload.program_revision_id)
            direct_compose = _validate_program_mode(payload, program_revision)
            if payload.master_seed is None:
                # Seed authority stays server-side while idempotency remains
                # replayable: derive the omitted seed from the outer key,
                # never from browser input or Python's process RNG state.
                derived_seed = int.from_bytes(hashlib.sha256(payload.idempotency_key.encode("utf-8")).digest()[:8], "big") & (2**63 - 1)
                payload = payload.model_copy(update={"master_seed": derived_seed})
            image_request = ImageGenerationSemanticRequest.model_validate(payload.image_request)
            if image_request.seed is not None and not direct_compose:
                raise _program_error("variation_program_invalid", "Variation master seed is server-owned", 422)
            canonical = None
            if prepare_image_request is not None:
                canonical = prepare_image_request(image_request, scope, allow_empty_prompt=True)
                if inspect.isawaitable(canonical):
                    canonical = await canonical
            # Keep the browser/public projection identity-only, but render
            # Combination prompt text from the same server-prepared base that
            # will later be used by submit.
            #
            # _prepare_image_generation_payload has already applied:
            #   Preset positive -> manual Positive -> Prompt Fragments
            # to canonical["prompt"]. Role components remain the V2
            # compiler's responsibility below.
            combination_image_request = image_request
            fragments_compiled_into_base = False
            if isinstance(canonical, Mapping):
                canonical_positive = canonical.get("prompt")
                canonical_negative = canonical.get("negative_prompt")
                if isinstance(canonical_positive, str) and isinstance(canonical_negative, str):
                    combination_image_request = image_request.model_copy(
                        update={
                            "prompt": canonical_positive,
                            "negative_prompt": canonical_negative,
                        }
                    )
                    fragments_compiled_into_base = bool(image_request.prompt_fragments)
            data = _dump(payload)
            # Deliberately preserve the submitted identity-only projection.
            # Do not replace this with combination_image_request/canonical.
            data["image_request"] = image_request.model_dump(mode="json")
            plans = await _compile_preview_plans(
                store,
                scope,
                payload,
                renderer_target=_renderer_target_from_snapshot(canonical),
                profile=await resolve_preview_profile(scope, canonical),
            )
            if plans is not None:
                if direct_compose and len(plans) != 1:
                    raise _program_error(
                        "variation_program_direct_compose_invalid",
                        "Direct Compose preview must produce exactly one combination",
                        422,
                        details={"combination_count": len(plans)},
                    )
                fixed_ids = {item.fixed_component_revision_id for item in payload.stage_overrides if item.mode == "fixed"}
                data["combinations"] = _plan_combinations(
                    plans,
                    combination_image_request,
                    fixed_ids,
                    master_seed=payload.master_seed or 0,
                    fragments_compiled_into_base=fragments_compiled_into_base,
                )
                if plans:
                    data["program_checksum"] = plans[0].get("program_checksum")
                    data["prompt_schema_checksum"] = plans[0].get("prompt_schema_checksum")
                    data["program"] = {
                        "id": plans[0].get("program_id"),
                        "revision_id": plans[0].get("program_revision_id"),
                        "label": plans[0].get("program_label", ""),
                        "checksum": plans[0].get("program_checksum"),
                    }
                    data["prompt_schema"] = {
                        "id": plans[0].get("prompt_schema_id"),
                        "revision_id": plans[0].get("prompt_schema_revision_id"),
                        "label": plans[0].get("prompt_schema_label", ""),
                        "checksum": plans[0].get("prompt_schema_checksum"),
                    }
                data["master_seed"] = payload.master_seed if payload.master_seed is not None else 0
            row = await _store_call(store, ("create_preview", "create_program_preview", "save_preview"), scope, data, public_image_request=data["image_request"], canonical_image_request=canonical, max_prompt_length=IMAGE_GENERATION_PROMPT_MAX_LENGTH)
            if direct_compose:
                combinations = _field(row, "combinations")
                combination_rows = tuple(combinations) if combinations is not None else ()
                if combinations is None or len(combination_rows) != 1:
                    raise _program_error(
                        "variation_program_direct_compose_invalid",
                        "Direct Compose preview must contain exactly one combination",
                        422,
                        details={"combination_count": len(combination_rows)},
                    )
            return _preview_public(await _hydrate_preview_refs(scope, row))
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.get(VARIATION_PROGRAM_PREVIEWS_PATH, response_model=None)
    async def list_program_previews(limit: int = Query(default=20, ge=1, le=100), scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            rows = await _store_call(store, ("list_previews", "list_program_previews"), scope, limit=limit)
            return [_preview_public(await _hydrate_preview_refs(scope, row)) for row in rows]
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.get(VARIATION_PROGRAM_PREVIEW_PATH, response_model=None)
    async def get_program_preview(preview_id: str, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            row = await _store_call(store, ("get_preview", "get_program_preview"), scope, preview_id)
            return _preview_public(await _hydrate_preview_refs(scope, row))
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(f"{VARIATION_PROGRAM_PREVIEW_PATH}/reroll", response_model=None, status_code=status.HTTP_201_CREATED)
    async def reroll_program_preview(preview_id: str, raw_payload: dict[str, Any], scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            _require_write(scope)
            payload = PromptProgramRerollRequest.model_validate(raw_payload)
            reroller = next((getattr(store, name, None) for name in ("reroll_preview", "reroll_program_preview") if callable(getattr(store, name, None))), None)
            if reroller is not None:
                row = reroller(scope, preview_id, _dump(payload, exclude={"locked_stages"}), max_prompt_length=IMAGE_GENERATION_PROMPT_MAX_LENGTH)
                if inspect.isawaitable(row):
                    row = await row
                return _preview_public(row)

            # The persistence adapters intentionally keep solving pure.  A
            # small fallback here supports reroll during rolling deploys when
            # an adapter has save/get primitives but not an orchestration
            # convenience method yet.
            parent = await _store_call(store, ("get_preview", "get_program_preview"), scope, preview_id)
            source_combination = await _store_call(store, ("get_combination",), scope, preview_id, payload.source_combination_id)
            image_raw = _field(parent, "public_image_request") or _field(parent, "image_request") or {"prompt": ""}
            image_request = ImageGenerationSemanticRequest.model_validate(image_raw)
            member_by_key = {
                (str(_field(member, "stage_id", "")), _field(member, "slot_index")): member
                for member in (_field(source_combination, "members", ()) or ())
            }
            fixed_ids: set[str] = set()
            stage_overrides: list[dict[str, Any]] = []
            for lock in payload.locks:
                member = member_by_key.get((lock.stage_id, lock.slot_index))
                if member is None:
                    raise _program_error("variation_program_stage_override_invalid", "Locked stage is not present in the source Combination", 422)
                revision_id = _field(member, "component_revision_id")
                if not revision_id:
                    raise _program_error("variation_fixed_component_scope_mismatch", "Locked component revision is missing", 422)
                fixed_ids.add(str(revision_id))
                stage_overrides.append({"stage_id": lock.stage_id, "slot_index": lock.slot_index, "mode": "fixed", "fixed_component_revision_id": revision_id})
            # Unlocked stages are random; the immutable source Combination is
            # preserved through parent/source IDs in the new Preview snapshot.
            request = PromptProgramPreviewRequest.model_validate(
                {
                    "schema_version": "2.0",
                    "image_request": image_request.model_dump(mode="json"),
                    "program_revision_id": _field(parent, "program_revision_id") or _field(parent, "prompt_program_revision_id"),
                    "prompt_schema_revision_id": _field(parent, "prompt_schema_revision_id"),
                    "requested_party_size": _field(parent, "requested_party_size"),
                    "stage_overrides": stage_overrides,
                    "sample_count": payload.sample_count,
                    "master_seed": payload.master_seed if payload.master_seed is not None else _field(parent, "master_seed", 0),
                    "context_labels": tuple(_field(parent, "context_labels", ()) or ()),
                    "scoring": payload.scoring or _field(parent, "scoring", {}) or {},
                    "idempotency_key": payload.idempotency_key,
                }
            )
            parent_fragment_pins = (
                _field(parent, "fragment_revisions", ())
                or _field(parent, "pinned_fragment_revisions", ())
                or ()
            )
            if not parent_fragment_pins:
                pin_loader = next(
                    (
                        getattr(store, name, None)
                        for name in (
                            "list_preview_fragment_revisions",
                            "get_preview_fragment_revisions",
                        )
                        if callable(getattr(store, name, None))
                    ),
                    None,
                )
                if pin_loader is not None:
                    parent_fragment_pins = pin_loader(scope, preview_id)
                    if inspect.isawaitable(parent_fragment_pins):
                        parent_fragment_pins = await parent_fragment_pins

            canonical = _field(parent, "canonical_image_request")
            plans = await _compile_preview_plans(
                store,
                scope,
                request,
                fragment_revision_pins=tuple(parent_fragment_pins or ()),
                renderer_target=_renderer_target_from_snapshot(canonical, parent),
                profile=await resolve_preview_profile(scope, canonical),
            )
            if plans is None:
                raise _program_error("variation_program_not_configured", "Variation Prompt Program solver is unavailable", 503, retryable=True)
            data = request.model_dump(mode="json")
            data.update(
                {
                    "parent_preview_id": preview_id,
                    "source_combination_id": payload.source_combination_id,
                    "combinations": _plan_combinations(plans, image_request, fixed_ids, master_seed=request.master_seed or 0),
                    "program_checksum": plans[0].get("program_checksum") if plans else None,
                    "prompt_schema_checksum": plans[0].get("prompt_schema_checksum") if plans else None,
                }
            )
            row = await _store_call(store, ("save_preview", "create_preview"), scope, data, public_image_request=data["image_request"], canonical_image_request=canonical, max_prompt_length=IMAGE_GENERATION_PROMPT_MAX_LENGTH)
            return _preview_public(await _hydrate_preview_refs(scope, row))
        except Exception as exc:
            raise _map_error(exc) from exc

    @router.post(f"{VARIATION_PROGRAM_PREVIEW_PATH}/submit", response_model=None, status_code=status.HTTP_202_ACCEPTED)
    async def submit_program_preview(preview_id: str, raw_payload: dict[str, Any], scope: ScopeContext = Depends(require_scope)) -> Any:
        completed: dict[str, Any] = {}
        try:
            _require_write(scope)
            payload = PromptProgramSubmitRequest.model_validate(raw_payload)
            if enqueue_image_request is None:
                raise _program_error("variation_program_not_configured", "Variation image enqueue is unavailable", 503, retryable=True)
            preview = await _hydrate_preview_refs(
                scope,
                await _store_call(store, ("get_preview", "get_program_preview"), scope, preview_id),
            )
            program_revision_id = _field(preview, "program_revision_id") or _field(preview, "prompt_program_revision_id")
            program_revision = None
            if program_revision_id:
                program_revision = await _get_program_revision(store, scope, str(program_revision_id))
            # A few rolling-deploy adapters return only the public Preview
            # projection.  If the immutable revision getter is unavailable,
            # use an explicit program kind carried by that saved projection;
            # never infer Direct Compose from its label.
            if program_revision is None:
                projection_revision = _field(preview, "program_revision") or _field(preview, "program")
                program_revision = projection_revision if _program_kind(projection_revision) else preview
            direct_compose = _is_direct_compose(program_revision)
            character_scene = _program_kind(program_revision) == "character_scene"
            if direct_compose:
                if len(payload.combination_ids) != 1:
                    raise _program_error(
                        "variation_program_direct_compose_invalid",
                        "Direct Compose submit requires exactly one combination",
                        422,
                        details={"combination_count": len(payload.combination_ids)},
                    )
                saved_combinations = _field(preview, "combinations")
                if saved_combinations is not None and len(tuple(saved_combinations)) != 1:
                    raise _program_error(
                        "variation_program_direct_compose_invalid",
                        "Direct Compose preview must contain exactly one combination",
                        422,
                    )
            claimer = getattr(store, "claim_submit_operation", None)
            if callable(claimer):
                result = claimer(scope, preview_id=preview_id, combination_ids=payload.combination_ids, operation_idempotency_key=payload.idempotency_key)
                if inspect.isawaitable(result):
                    await result
            combinations: dict[str, Any] = {}
            for combination_id in payload.combination_ids:
                combinations[combination_id] = await _store_call(store, ("get_combination",), scope, preview_id, combination_id)

            public_request = _field(preview, "public_image_request") or _field(preview, "image_request")
            if not isinstance(public_request, Mapping):
                raise _program_error("variation_program_invalid", "Saved Prompt Program Preview image request is invalid", 422)
            canonical = _field(preview, "canonical_image_request")
            pending_jobs: list[tuple[str, str, Any, Mapping[str, Any]]] = []

            for combination_id in payload.combination_ids:
                binding = None
                getter = getattr(store, "get_run_binding", None)
                if callable(getter):
                    binding = getter(scope, combination_id=combination_id, operation_idempotency_key=payload.idempotency_key)
                    if inspect.isawaitable(binding):
                        binding = await binding
                derived_key = _derived_run_key(payload.idempotency_key, preview_id, combination_id)
                if binding is not None:
                    run_id = _run_id(binding)
                    completed[combination_id] = {"combination_id": combination_id, "run_id": run_id, "replayed": True}
                    continue
                existing = await _lookup_run(run_lookup, scope, idempotency_key=derived_key)
                if existing is not None:
                    run_id = _run_id(existing)
                    binder = getattr(store, "bind_run", None)
                    if callable(binder):
                        result = binder(scope, preview_id=preview_id, combination_id=combination_id, run_id=run_id, operation_idempotency_key=payload.idempotency_key, derived_run_idempotency_key=derived_key)
                        if inspect.isawaitable(result):
                            await result
                    completed[combination_id] = {"combination_id": combination_id, "run_id": run_id, "job": _public(existing), "replayed": True}
                    continue

                combination = combinations[combination_id]
                saved_profile = _saved_prompt_profile(combination)
                # Direct Compose character directives and provider-level
                # Advanced Characters are independent sources.  Never choose
                # an implicit precedence at submit time: fail closed before
                # preparing or enqueueing the image request.
                saved_semantics = _field(public_request, "image_semantics") or _field(public_request, "imageSemantics")
                if saved_semantics is None:
                    saved_semantics = _field(canonical, "image_semantics") or _field(canonical, "imageSemantics")
                saved_semantics_model = ImageGenerationSemantics.model_validate(saved_semantics or {})
                advanced_characters = saved_semantics_model.characters
                has_direct_character = any(
                    _field(member, "role_id") == "character"
                    for member in (_field(combination, "members", ()) or ())
                )
                if direct_compose and has_direct_character and advanced_characters:
                    raise _program_error(
                        "variation_direct_character_conflict",
                        "Character is specified both by slash commands and Advanced Characters. Clear one source before generating.",
                        422,
                    )
                structured = _saved_structured_prompt(combination)
                structured_slots = tuple(_field(structured, "slots", ()) or ()) if structured is not None else ()
                # The structured Combination is the authority when present;
                # keep the program-kind check only as a compatibility hint
                # for old rolling-deploy projections that omitted the typed
                # slots entirely.
                owns_v2_characters = bool(structured_slots or (character_scene and has_direct_character))
                if owns_v2_characters and advanced_characters:
                    raise _program_error(
                        "variation_character_ownership_conflict",
                        "Character is specified both by Variation V2 and Advanced Characters. Clear one source before generating.",
                        422,
                    )
                semantic = dict(public_request)
                canonical_settings = _field(canonical, "generation_settings", {}) or {}
                canonical_selection = _field(canonical, "image_selection", {})
                canonical_selection_settings = _field(canonical_selection, "settings", {}) or {}
                canonical_reference_mode = _field(canonical_settings, "reference_mode") or _field(canonical_selection_settings, "reference_mode")
                role_ref = isinstance(canonical_reference_mode, str) and canonical_reference_mode in ROLE_REF_KV_MODES
                moss_profile = resolve_moss_image_profile(canonical_selection)
                snapref_moss = moss_profile is not None and moss_profile.is_snapref
                reference_character_flatten = bool(direct_compose and (role_ref or snapref_moss) and structured_slots)
                if reference_character_flatten and role_ref:
                    checkpoint = _field(canonical, "provider_model_id")
                    if (_field(canonical, "executor_kind") != "comfy" or not isinstance(checkpoint, str)
                            or checkpoint.replace("\\", "/").rsplit("/", 1)[-1] != BASE_FILENAME):
                        raise _program_error("variation_image_capability_unavailable", "Role Ref KV requires Anima Base v1.0", 422)
                if reference_character_flatten:
                    # Direct Compose supplies the default full-frame placement even without a Pose directive.
                    placement = _field(structured_slots[0], "placement")
                    default_placement = PromptCharacterPlacement.fallback(0, 1).model_dump(mode="json")
                    if (len(structured_slots) != 1 or int(_field(combination, "party_size", len(structured_slots)) or len(structured_slots)) != 1
                            or not saved_semantics_model.empty
                            or (placement is not None and placement != default_placement)
                            or any(_field(structured_slots[0], key) for key in ("position", "center", "region", "mask", "action_tags"))):
                        label = "SnapRef Moss" if snapref_moss else "Role Ref KV"
                        raise _program_error("variation_character_semantics_invalid", f"{label} Direct Compose supports one unplaced character without edit or mask semantics", 422)
                if owns_v2_characters and structured_slots:
                    compiled_plan_for_structure = _field(combination, "compiled_plan_json", {})
                    if not isinstance(compiled_plan_for_structure, Mapping):
                        compiled_plan_for_structure = {}
                    slot_rows: list[dict[str, Any]] = []
                    stored_slot_prompts = tuple(_field(combination, "slot_prompts", _field(compiled_plan_for_structure, "slot_prompts", ())) or ())
                    stored_slot_negatives = tuple(_field(combination, "slot_negative_prompts", _field(compiled_plan_for_structure, "slot_negative_prompts", ())) or ())
                    for index, raw_slot in enumerate(structured_slots):
                        row = dict(raw_slot) if isinstance(raw_slot, Mapping) else {}
                        row.setdefault("slot_index", index)
                        row.setdefault("positive_prompt", stored_slot_prompts[index] if index < len(stored_slot_prompts) else "")
                        row.setdefault("negative_prompt", stored_slot_negatives[index] if index < len(stored_slot_negatives) else "")
                        slot_rows.append(row)
                    capabilities = _saved_capabilities(canonical, public_request, combination)
                    compiled_renderer_target = _field(
                        _field(combination, "compiled_plan_json", {}),
                        "renderer_target",
                        _field(structured, "renderer_target", "plain"),
                    )
                    compiled_renderer_version = _field(
                        _field(combination, "compiled_plan_json", {}),
                        "renderer_version",
                        _field(structured, "renderer_version", "typed-prompt-v1"),
                    )
                    try:
                        projected_semantics = project_saved_combination_to_image_semantics(
                            saved_semantics_model,
                            slot_rows,
                            party_size=int(_field(combination, "party_size", len(slot_rows)) or len(slot_rows)),
                            capabilities=None if reference_character_flatten else capabilities,
                            renderer_target=str(compiled_renderer_target or "plain"),
                            renderer_version=str(compiled_renderer_version or "typed-prompt-v1"),
                            profile=saved_profile,
                        )
                    except ValueError as exc:
                        raise _program_error("variation_character_semantics_invalid", str(exc), 422) from exc
                    common = _field(structured, "common", {})
                    base_positive = _field(combination, "base_positive_prompt", _field(compiled_plan_for_structure, "base_positive_prompt", _field(canonical, "prompt", _field(public_request, "prompt", ""))))
                    base_negative = _field(combination, "base_negative_prompt", _field(compiled_plan_for_structure, "base_negative_prompt", _field(canonical, "negative_prompt", _field(public_request, "negative_prompt", ""))))
                    common_positive = _field(common, "positive_prompt", _field(combination, "common_prompt", _field(compiled_plan_for_structure, "common_prompt", "")))
                    common_negative = _field(common, "negative_prompt", _field(combination, "common_negative_prompt", _field(compiled_plan_for_structure, "common_negative_prompt", "")))
                    semantic["prompt"] = ", ".join(item.strip() for item in (str(base_positive or ""), str(common_positive or "")) if item.strip())
                    semantic["negative_prompt"] = ", ".join(item.strip() for item in (str(base_negative or ""), str(common_negative or "")) if item.strip())
                    semantic["image_semantics"] = projected_semantics.model_dump(mode="json")
                    if prepare_image_request is None and capabilities is None:
                        raise _program_error(
                            "variation_image_capability_unavailable",
                            "Image provider capability is unavailable for Variation Character Scene",
                            422,
                        )
                else:
                    semantic["prompt"] = _field(combination, "positive_prompt", _field(combination, "common_prompt", ""))
                    semantic["negative_prompt"] = _field(combination, "negative_prompt", "")
                # The immutable Combination already contains the server-
                # compiled fragment text.  Do not ask the image preflight to
                # evaluate those identities a second time with the sampled
                # image seed; provenance remains in the Combination/lineage.
                # PostgreSQL persists the immutable compiled plan on the
                # Combination row, while the additive provenance projection
                # is reconstructed from its child pin table.  Inspect both
                # surfaces before deciding whether Prompt Library snippets
                # have already been compiled; otherwise a one-of-lines
                # fragment would be evaluated a second time with the image
                # seed during submit.
                compiled_plan_for_prompt = _field(combination, "compiled_plan_json", {})
                has_compiled_fragments = (
                    _field(compiled_plan_for_prompt, "fragment_positive_prompt", "")
                    or _field(compiled_plan_for_prompt, "fragment_negative_prompt", "")
                    or _field(compiled_plan_for_prompt, "prompt_fragment_provenance", ())
                    or _field(compiled_plan_for_prompt, "pinned_fragment_revisions", ())
                )
                if _field(combination, "fragment_revisions") or _field(combination, "pinned_fragment_revisions") or _field(combination, "prompt_fragment_provenance") or has_compiled_fragments:
                    semantic["prompt_fragments"] = ()
                saved_image_seed = _field(public_request, "seed")
                # Variations intentionally use the deterministic Combination
                # sample seed as their image seed.  Direct Compose separates
                # those concerns: an explicit image seed saved on the
                # Preview is authoritative, while the Combination sample
                # seed remains compiler/provenance metadata.
                semantic["seed"] = saved_image_seed if direct_compose and saved_image_seed is not None else _field(combination, "sample_seed")
                # Preview preparation already resolved recommendation Preset
                # revisions and pinned the actual prompt/settings. Preserve
                # that immutable result for submit; passing the same refs a
                # second time would append recommendation overlays twice.
                recommendation_resolution = _field(canonical, "recommendation_resolution", {})
                if isinstance(recommendation_resolution, Mapping) and recommendation_resolution.get("resolved") is True:
                    canonical_prompt = _field(canonical, "prompt")
                    canonical_negative_prompt = _field(canonical, "negative_prompt")
                    # The canonical preview prompt contains the resolved
                    # recommendation overlay. Preserve the Combination's
                    # role/common contribution when rebuilding the submit
                    # prompt; replacing it with the canonical base drops
                    # Direct/Scene role text.
                    if isinstance(canonical_prompt, str):
                        if owns_v2_characters and structured_slots:
                            common_positive = _field(
                                _field(structured, "common", {}),
                                "positive_prompt",
                                _field(combination, "common_prompt", _field(compiled_plan_for_prompt, "common_prompt", "")),
                            )
                            semantic["prompt"] = ", ".join(
                                item.strip()
                                for item in (canonical_prompt, str(common_positive or ""))
                                if item and item.strip()
                            )
                        else:
                            current_prompt = str(semantic.get("prompt") or "")
                            base_prompt = _field(
                                combination,
                                "base_positive_prompt",
                                _field(compiled_plan_for_prompt, "base_positive_prompt", ""),
                            )
                            suffix = ""
                            if isinstance(base_prompt, str) and base_prompt and current_prompt.startswith(base_prompt):
                                suffix = current_prompt[len(base_prompt):].lstrip(" ,\n")
                            if suffix:
                                semantic["prompt"] = ", ".join(item for item in (canonical_prompt.strip(), suffix) if item)
                            elif not base_prompt:
                                common_role = _field(combination, "common_prompt", _field(compiled_plan_for_prompt, "common_prompt", ""))
                                semantic["prompt"] = ", ".join(item.strip() for item in (canonical_prompt, str(common_role or "")) if item and item.strip()) or current_prompt
                            elif current_prompt == base_prompt or not current_prompt:
                                semantic["prompt"] = canonical_prompt
                    if isinstance(canonical_negative_prompt, str):
                        if owns_v2_characters and structured_slots:
                            common_negative = _field(
                                _field(structured, "common", {}),
                                "negative_prompt",
                                _field(combination, "common_negative_prompt", _field(compiled_plan_for_prompt, "common_negative_prompt", "")),
                            )
                            semantic["negative_prompt"] = ", ".join(
                                item.strip()
                                for item in (canonical_negative_prompt, str(common_negative or ""))
                                if item and item.strip()
                            )
                        else:
                            current_negative = str(semantic.get("negative_prompt") or "")
                            base_negative = _field(
                                combination,
                                "base_negative_prompt",
                                _field(compiled_plan_for_prompt, "base_negative_prompt", ""),
                            )
                            suffix_negative = ""
                            if isinstance(base_negative, str) and base_negative and current_negative.startswith(base_negative):
                                suffix_negative = current_negative[len(base_negative):].lstrip(" ,\n")
                            if suffix_negative:
                                semantic["negative_prompt"] = ", ".join(item for item in (canonical_negative_prompt.strip(), suffix_negative) if item)
                            elif not base_negative:
                                common_role_negative = _field(combination, "common_negative_prompt", _field(compiled_plan_for_prompt, "common_negative_prompt", ""))
                                semantic["negative_prompt"] = ", ".join(item.strip() for item in (canonical_negative_prompt, str(common_role_negative or "")) if item and item.strip()) or current_negative
                            elif current_negative == base_negative or not current_negative:
                                semantic["negative_prompt"] = canonical_negative_prompt
                    for key in (
                        "recommendation_preset_refs",
                        "recommendation_switches",
                        "model_settings_enabled",
                        "model_prompt_enabled",
                        "recommendation_lora_switches",
                    ):
                        semantic.pop(key, None)
                if reference_character_flatten:
                    character = projected_semantics.characters[0]
                    semantic["prompt"] = ", ".join(part.strip() for part in (semantic.get("prompt", ""), character.prompt) if part and part.strip())
                    semantic["negative_prompt"] = ", ".join(part.strip() for part in (semantic.get("negative_prompt", ""), character.negative_prompt) if part and part.strip())
                    semantic["image_semantics"] = saved_semantics_model.model_dump(mode="json")
                image_semantic = ImageGenerationSemanticRequest.model_validate(semantic)
                prepared: Any = None
                if prepare_image_request is not None:
                    prepared = prepare_image_request(image_semantic, scope, allow_empty_prompt=False)
                    if inspect.isawaitable(prepared):
                        prepared = await prepared
                if isinstance(canonical, Mapping):
                    merged = dict(canonical)
                    if isinstance(prepared, Mapping):
                        for key in ("input_asset_ids", "attachment_roles", "aspect_ratio", "width", "height", "size_preset_id", "accept_metered_generation"):
                            if key in prepared:
                                merged[key] = prepared[key]
                    prepared = merged
                elif not isinstance(prepared, Mapping):
                    prepared = semantic
                else:
                    prepared = dict(prepared)
                prepared["prompt"] = semantic["prompt"]
                prepared["negative_prompt"] = semantic["negative_prompt"]
                prepared["seed"] = semantic["seed"]
                if reference_character_flatten:
                    prompt_settings = {
                        "positive_prompt": semantic["prompt"],
                        "negative_prompt": semantic["negative_prompt"],
                        "seed": semantic["seed"],
                    }
                    prepared["generation_settings"] = {**(prepared.get("generation_settings") or {}), **prompt_settings}
                    for key in ("image_selection", "semantic_image_selection"):
                        if isinstance(selection_snapshot := prepared.get(key), Mapping):
                            prepared[key] = {
                                **selection_snapshot,
                                "settings": {**(selection_snapshot.get("settings") or {}), **prompt_settings},
                            }
                    if isinstance(prompt_pin := prepared.get("prompt_pin"), Mapping):
                        prepared["prompt_pin"] = GenerationPromptPin.model_validate({
                            **prompt_pin,
                            "compiled_prompt": semantic["prompt"],
                            "compiled_negative_prompt": semantic["negative_prompt"],
                            "compiled_prompt_checksum": None,
                            "settings": {**(prompt_pin.get("settings") or {}), **prompt_settings},
                            "settings_checksum": None,
                        }).model_dump(mode="json")
                    if isinstance(profile_trace := prepared.get("prompt_profile_provenance"), Mapping):
                        prepared["prompt_profile_provenance"] = {
                            **profile_trace,
                            "provider_prompt": semantic["prompt"],
                            "provider_negative_prompt": semantic["negative_prompt"],
                        }
                # Canonical Preview preparation carries the original
                # identity-only semantic envelope.  Re-attach the projected
                # Variation Character semantics after the merge so the
                # immutable provider-neutral structure cannot disappear at
                # Preview -> submit.
                if "image_semantics" in semantic:
                    prepared["image_semantics"] = semantic["image_semantics"]
                lineage_members: list[dict[str, Any]] = []
                for raw_member in (_field(combination, "members", ()) or ()):
                    member = raw_member.model_dump(mode="json") if isinstance(raw_member, BaseModel) else dict(raw_member) if isinstance(raw_member, Mapping) else {}
                    lineage_members.append(
                        {
                            "stage_id": member.get("stage_id"),
                            "role_id": member.get("role_id"),
                            "slot_index": member.get("slot_index"),
                            "component_id": member.get("component_id"),
                            "component_revision_id": member.get("component_revision_id"),
                            "component_checksum": member.get("component_checksum"),
                            "namespace_path": member.get("namespace_path", ""),
                            "label": member.get("label", member.get("namespace_path", "component")),
                            "selection_mode": member.get("selection_mode", "fixed" if member.get("locked") else "random"),
                            "score": member.get("score", {}),
                        }
                    )
                compiled_plan = _field(combination, "compiled_plan_json", {})
                if not isinstance(compiled_plan, Mapping):
                    compiled_plan = {}
                pinned_fragments = _field(combination, "fragment_revisions")
                if pinned_fragments is None:
                    pinned_fragments = _field(combination, "pinned_fragment_revisions")
                if pinned_fragments is None:
                    pinned_fragments = _field(compiled_plan, "pinned_fragment_revisions", _field(preview, "fragment_revisions", ()))
                user_fragment_provenance = _field(combination, "prompt_fragment_provenance", ()) or _field(compiled_plan, "prompt_fragment_provenance", ()) or _field(preview, "prompt_fragment_provenance", ()) or ()
                normalized_fragment_pins: list[dict[str, Any]] = []
                for raw_fragment in tuple(pinned_fragments or ()) + tuple(user_fragment_provenance):
                    path = _field(raw_fragment, "namespace_path", _field(raw_fragment, "namespace", ""))
                    component_id = _field(raw_fragment, "component_id", "")
                    revision_id = _field(raw_fragment, "component_revision_id", "")
                    checksum_value = _field(raw_fragment, "component_checksum", _field(raw_fragment, "checksum", ""))
                    if path and component_id and revision_id and checksum_value:
                        pin = {"namespace_path": path, "component_id": component_id, "component_revision_id": revision_id, "checksum": checksum_value}
                        revision_number = _field(raw_fragment, "revision")
                        selection_order = _field(raw_fragment, "selection_order")
                        if isinstance(revision_number, int) and not isinstance(revision_number, bool):
                            pin["revision"] = revision_number
                        if isinstance(selection_order, int) and not isinstance(selection_order, bool):
                            pin["selection_order"] = selection_order
                        normalized_fragment_pins.append(pin)
                pinned_fragments = tuple(normalized_fragment_pins)
                worker_frames = _worker_frames_projection(
                    _field(combination, "frames", _field(compiled_plan, "frames", ()))
                )
                worker_shared_pins = _worker_pins_projection(
                    _field(combination, "shared_revision_pins", _field(compiled_plan, "shared_revision_pins", ()))
                )
                provenance = {
                    "schema_version": V2_SCHEMA_VERSION,
                    "preview_id": preview_id,
                    "combination_id": combination_id,
                    "program_id": _field(preview, "program_id"),
                    "program_revision_id": _field(preview, "program_revision_id"),
                    "prompt_schema_id": _field(preview, "prompt_schema_id"),
                    "prompt_schema_revision_id": _field(preview, "prompt_schema_revision_id"),
                    "program_checksum": _field(preview, "program_checksum"),
                    "prompt_schema_checksum": _field(preview, "prompt_schema_checksum"),
                    "compiler_version": _field(preview, "compiler_version", "prompt-program-v2"),
                    "master_seed": _field(preview, "master_seed", 0),
                    "combination_checksum": _field(combination, "combination_checksum"),
                    "sample_seed": _field(combination, "sample_seed"),
                    "trace_checksum": _trace_checksum(combination),
                    "ordinal": _field(combination, "ordinal"),
                    "party_size": _field(combination, "party_size", 1),
                    "pose_frame_index": _field(combination, "pose_frame_index"),
                    "pose_frame_id": _field(combination, "pose_frame_id", _field(compiled_plan, "pose_frame_id")),
                    "pose_frame_checksum": _field(combination, "pose_frame_checksum", _field(compiled_plan, "pose_frame_checksum")),
                    "frames": worker_frames,
                    **(
                        {
                            "pose_frame_count": len(worker_frames)
                        }
                        if worker_frames
                        else {}
                    ),
                    "shared_revision_pins": worker_shared_pins,
                    "placements": _public(_field(combination, "placements", _field(compiled_plan, "placements", ())) or ()),
                    "compiled_plan_checksum": _field(combination, "compiled_plan_checksum", _field(combination, "combination_checksum")),
                    "renderer_target": _field(compiled_plan, "renderer_target", _field(_field(combination, "structured", {}), "renderer_target", "plain")),
                    "renderer_version": _field(compiled_plan, "renderer_version", _field(_field(combination, "structured", {}), "renderer_version", "typed-prompt-v1")),
                    "structured_prompt": _public(_saved_structured_prompt(combination) or {}),
                    "rule_traces": _public(_field(combination, "rule_traces", _field(compiled_plan, "fired_rules", ())) or ()),
                    "visibility_traces": _public(_field(combination, "visibility_traces", _field(compiled_plan, "visibility_traces", ())) or ()),
                    "backtracking_traces": _public(_field(combination, "backtracking_traces", _field(compiled_plan, "backtracking_traces", ())) or ()),
                    "members": _public(lineage_members),
                    "pinned_fragments": _public(pinned_fragments),
                }
                if saved_profile is not None:
                    provenance.update({
                        "prompt_profile_rules_enabled": True,
                        "prompt_profile_id": saved_profile.profile_id,
                        "prompt_profile_version": saved_profile.profile_version,
                    })
                # Preflight every new Combination first.  Capability and
                # semantic failures therefore cannot leave an earlier item
                # queued while a later item is rejected.
                pending_jobs.append((combination_id, derived_key, prepared, provenance))

            for combination_id, derived_key, prepared, provenance in pending_jobs:
                job = enqueue_image_request(prepared, idempotency_key=derived_key, current_scope=scope, server_provenance=provenance)
                if inspect.isawaitable(job):
                    job = await job
                run_id = _run_id(job)
                completed[combination_id] = {"combination_id": combination_id, "run_id": run_id, "job": _public(job), "replayed": False}
                binder = getattr(store, "bind_run", None)
                if callable(binder):
                    result = binder(scope, preview_id=preview_id, combination_id=combination_id, run_id=run_id, operation_idempotency_key=payload.idempotency_key, derived_run_idempotency_key=derived_key)
                    if inspect.isawaitable(result):
                        await result
            return {"preview_id": preview_id, "items": [completed[item] for item in payload.combination_ids]}
        except Exception as exc:
            if completed:
                raise _program_error("variation_program_submit_incomplete", "One or more selected Combinations could not be submitted", 503, retryable=True, details={"completed_combination_ids": list(completed)}) from exc
            raise _map_error(exc) from exc

    return router


__all__ = [
    "V2_SCHEMA_VERSION",
    "VARIATION_COMPONENTS_PATH",
    "VARIATION_COMPONENT_PATH",
    "VARIATION_PROGRAMS_PATH",
    "VARIATION_PROGRAM_PATH",
    "VARIATION_SCHEMAS_PATH",
    "VARIATION_SCHEMA_PATH",
    "VARIATION_PROGRAM_PREVIEWS_PATH",
    "VARIATION_PROGRAM_PREVIEW_PATH",
    "VARIATION_PROMPT_BUNDLES_PATH",
    "VARIATION_SCENE_SETS_PATH",
    "PromptComponentCreateRequest",
    "PromptComponentBulkCreateItem",
    "PromptComponentBulkCreateRequest",
    "PromptComponentRevisionResponse",
    "PromptComponentResponse",
    "PromptComponentRevisionWire",
    "PromptComponentRevisionRequest",
    "PromptCompatibilityWire",
    "PromptTemplateSegmentWire",
    "PromptProgramCreateRequest",
    "PromptProgramRevisionWire",
    "PromptProgramRevisionRequest",
    "PromptProgramStageWire",
    "PromptSchemaCreateRequest",
    "PromptSchemaRevisionWire",
    "PromptSchemaRevisionRequest",
    "PromptProgramPreviewRequest",
    "PromptStageSelectionOverride",
    "PromptProgramRerollRequest",
    "PromptProgramSubmitRequest",
    "PromptProgramLock",
    "PromptBundleComponentIdentityResponse",
    "PromptBundleRoleOverrideResponse",
    "PromptBundleFragmentResponse",
    "PromptBundleResponse",
    "VariationSceneSetResponse",
    "create_variation_program_router",
]
