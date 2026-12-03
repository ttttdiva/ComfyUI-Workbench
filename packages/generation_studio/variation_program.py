"""Generic Prompt Component Library and immutable Prompt Program core.

This module is the pure V2 domain layer.  Persistence, HTTP, workers and UI
adapters may wrap these contracts, but they must not reimplement template
evaluation or selection.  Components and revisions are intentionally generic:
adding a Character is a data-only operation and does not alter a Program or a
Prompt Schema.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Iterable, Literal, Mapping, Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from .security import reject_prompt_source, reject_secret_or_path
from .variation_dynamic_prompt import (
    MAX_AST_NODES,
    ParsedPromptTemplate,
    PromptBindNode,
    PromptChoiceTrace,
    PromptConditionalNode,
    PromptEvaluationMode,
    PromptEvaluationResult,
    PromptInlineAtomNode,
    PromptNode,
    PromptReferenceNode,
    PromptReferenceTrace,
    PromptSchemaTagNode,
    PromptSequenceNode,
    PromptTemplateExpansionLimitError,
    PromptTemplateFragmentOnlyError,
    PromptTemplateMissingParameterError,
    PromptTemplateParser,
    PromptTemplateReferenceCycleError,
    PromptVariableTrace,
    VariationProgramError,
    evaluate_prompt_template,
    parse_prompt_template,
)
from .variation_style import StyleBinding

ROLE_POSE = "pose"
ROLE_CHARACTER = "character"
ROLE_OUTFIT = "outfit"
ROLE_EXPRESSION = "expression"
ROLE_BACKGROUND = "background"
ROLE_CAMERA = "camera"
ROLE_LIGHTING = "lighting"
ROLE_SITUATION = "situation"
ROLE_COMPOSITION = "composition"
PROGRAM_KIND_DIRECT_COMPOSE = "direct_compose"
REQUESTED_PARTY_SIZE_SOURCE = "$requested_party_size"
PROMPT_RENDERER_VERSION = "typed-prompt-v1"
# Server-owned builtin identities.  Persistence/provisioning imports these
# constants so a restart cannot silently allocate a random replacement.
DIRECT_COMPOSE_PROGRAM_ID = "vpg_direct_compose"
DIRECT_COMPOSE_PROGRAM_REVISION_ID = "vpgr_direct_compose_v1"
DEFAULT_PROMPT_SCHEMA_ID = "vps_default"
DEFAULT_PROMPT_SCHEMA_REVISION_ID = "vpsr_default_v1"
BUILTIN_REQUIRED_ROLES = (ROLE_POSE, ROLE_CHARACTER, ROLE_OUTFIT, ROLE_EXPRESSION, ROLE_BACKGROUND)
BUILTIN_ROLE_ORDER = (
    ROLE_POSE,
    ROLE_CHARACTER,
    ROLE_OUTFIT,
    ROLE_EXPRESSION,
    ROLE_SITUATION,
    ROLE_COMPOSITION,
    ROLE_BACKGROUND,
    ROLE_CAMERA,
    ROLE_LIGHTING,
)

_ROLE_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
_NAMESPACE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]*(?:/[a-z0-9][a-z0-9_.-]*)*$")
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.:-]{0,79}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def normalize_namespace_path(value: str) -> str:
    """Normalize and validate a stable hierarchical component path."""

    if not isinstance(value, str):
        raise ValueError("namespace path must be a string")
    value = unicodedata.normalize("NFKC", value).strip().casefold()
    if not value or len(value) > 512 or "\\" in value or value.startswith("/"):
        raise ValueError("invalid namespace path")
    parts = value.split("/")
    if any(part in {"", ".", ".."} for part in parts) or not _NAMESPACE_RE.fullmatch(value):
        raise ValueError("invalid namespace path")
    return value


def normalize_role_id(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    if not _ROLE_RE.fullmatch(value):
        raise ValueError("invalid role id")
    return value


def normalize_label(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).strip().casefold()
    if not value or len(value) > 160 or any(ord(ch) < 32 for ch in value):
        raise ValueError("invalid compatibility label")
    return value


def _labels(values: Sequence[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError("labels must be an array")
    return tuple(sorted({normalize_label(str(item)) for item in values}))


class PromptComponentKind(StrEnum):
    SELECTABLE = "selectable"
    FRAGMENT = "fragment"


class PromptComponentStatus(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class PromptCompatibility(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provides: tuple[str, ...] = ()
    requires_all: tuple[str, ...] = ()
    requires_any: tuple[str, ...] = ()
    excludes: tuple[str, ...] = ()

    @field_validator("provides", "requires_all", "requires_any", "excludes", mode="before")
    @classmethod
    def normalize_labels(cls, value: Sequence[str] | None) -> tuple[str, ...]:
        return _labels(value)

    @model_validator(mode="after")
    def validate_overlap(self) -> "PromptCompatibility":
        if set(self.provides) & set(self.excludes):
            raise ValueError("compatibility provides/excludes overlap")
        if set(self.requires_all) & set(self.excludes):
            raise ValueError("compatibility requires/excludes overlap")
        return self


class PromptParameterDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    required: bool = False
    default: str | None = Field(default=None, max_length=400)


class PromptExportDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    expression: PromptNode
    mode: PromptEvaluationMode = PromptEvaluationMode.ONCE


class GenericComponentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["generic"] = "generic"
    # A small, provider-neutral hint used by the Prompt Library simple editor.
    # The template itself remains the canonical source; this field is only for
    # round-trip display/provenance and never causes browser-side evaluation.
    mode: Literal["literal", "one-of-lines"] = "literal"
    allow_duplicate: bool = False
    identity_version_id: str | None = None
    style_binding: StyleBinding | None = None

    @model_serializer(mode="wrap")
    def serialize_metadata(self, handler: Any) -> dict[str, Any]:
        # 既存RevisionのJSONとchecksumは、Style未指定時には変更しない。
        result = handler(self)
        if self.style_binding is None:
            result.pop("style_binding", None)
        return result


class CharacterComponentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["character"] = "character"
    allow_duplicate_in_scene: bool = False
    identity_version_id: str | None = None
    mode: Literal["literal", "one-of-lines"] = "literal"


class WearableStateDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    add_nodes: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    suppress_atom_keys: tuple[str, ...] = ()


class WearableDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    nodes: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    regions: tuple[str, ...] = ()
    states: dict[str, WearableStateDefinition] = Field(default_factory=dict, max_length=64)


class OutfitComponentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["outfit"] = "outfit"
    wearables: dict[str, WearableDefinition] = Field(default_factory=dict, max_length=128)
    mode: Literal["literal", "one-of-lines"] = "literal"


class PromptCharacterCenter(BaseModel):
    """Provider-neutral normalized center for one Character slot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)

    @field_validator("x", "y", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("character center values must be finite numbers")
        return float(value)


class PromptCharacterRegion(BaseModel):
    """Optional normalized region consumed by local regional conditioning."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    @field_validator("x", "y", "width", "height", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("character region values must be finite numbers")
        return float(value)

    @model_validator(mode="after")
    def inside_canvas(self) -> "PromptCharacterRegion":
        if self.x + self.width > 1.0 or self.y + self.height > 1.0:
            raise ValueError("character region must stay within the normalized canvas")
        return self


class PromptCharacterPlacement(BaseModel):
    """Immutable, provider-neutral placement for a Character slot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    center: PromptCharacterCenter
    region: PromptCharacterRegion | None = None

    @classmethod
    def fallback(cls, slot_index: int, party_size: int) -> "PromptCharacterPlacement":
        if party_size not in {1, 2, 3} or slot_index < 0 or slot_index >= party_size:
            raise ValueError("character placement supports party sizes one through three")
        width = 1.0 / float(party_size)
        return cls(
            center=PromptCharacterCenter(x=(float(slot_index) + 0.5) * width, y=0.5),
            region=PromptCharacterRegion(x=float(slot_index) * width, y=0.0, width=width, height=1.0),
        )


class PoseSlotPlacement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_index: int = Field(ge=0, le=7)
    placement: PromptCharacterPlacement



class PoseSlotOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_index: int = Field(ge=0, le=7)
    nodes: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    negative_nodes: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    provides_labels: tuple[str, ...] = Field(default=(), max_length=64)
    placement: PromptCharacterPlacement | None = None

    @field_validator("provides_labels", mode="before")
    @classmethod
    def normalize_provides(cls, value: Sequence[str] | None) -> tuple[str, ...]:
        return _labels(value)


class PoseSlotRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_index: int = Field(ge=0, le=7)
    requires_all_labels: tuple[str, ...] = ()
    requires_any_labels: tuple[str, ...] = ()
    excludes_labels: tuple[str, ...] = ()

    @field_validator("requires_all_labels", "requires_any_labels", "excludes_labels", mode="before")
    @classmethod
    def normalize_required(cls, value: Sequence[str] | None) -> tuple[str, ...]:
        return _labels(value)


class PoseSlotVisibility(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_index: int = Field(ge=0, le=7)
    visible_regions: tuple[str, ...] = ()
    hidden_regions: tuple[str, ...] = ()
    out_of_frame_regions: tuple[str, ...] = ()


class PoseWearableStateRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_index: int = Field(ge=0, le=7)
    wearable_slot: str
    state: str


class PoseFrameDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    frame_id: str = Field(default="", max_length=160)
    nodes: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    negative_nodes: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    slot_overrides: tuple[PoseSlotOverride, ...] = ()
    slot_placements: tuple[PoseSlotPlacement, ...] = ()

    @field_validator("frame_id")
    @classmethod
    def frame_id_safe(cls, value: str) -> str:
        value = str(value or "").strip()
        if value and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,159}", value):
            raise ValueError("pose frame_id is invalid")
        return value

class PoseComponentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["pose"] = "pose"
    party_size: int = Field(ge=1, le=8)
    mode: Literal["literal", "one-of-lines"] = "literal"
    frames: tuple[PoseFrameDefinition, ...] = Field(default=(), max_length=64)
    slot_overrides: tuple[PoseSlotOverride, ...] = ()
    slot_placements: tuple[PoseSlotPlacement, ...] = ()
    slot_requirements: tuple[PoseSlotRequirement, ...] = ()
    visibility: tuple[PoseSlotVisibility, ...] = ()
    wearable_state_requirements: tuple[PoseWearableStateRequirement, ...] = ()

    @model_validator(mode="after")
    def validate_slots(self) -> "PoseComponentMetadata":
        frame_ids = [frame.frame_id for frame in self.frames if frame.frame_id]
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("pose frame IDs must be unique")
        entries: list[int] = []
        for item in self.slot_overrides:
            entries.append(item.slot_index)
        for item in self.slot_requirements:
            entries.append(item.slot_index)
        for item in self.visibility:
            entries.append(item.slot_index)
        for item in self.wearable_state_requirements:
            entries.append(item.slot_index)
        for item in self.slot_placements:
            entries.append(item.slot_index)
        for frame in self.frames:
            entries.extend(item.slot_index for item in frame.slot_overrides)
            entries.extend(item.slot_index for item in frame.slot_placements)
        if any(slot >= self.party_size for slot in entries):
            raise ValueError("pose slot index exceeds party size")
        return self


PromptComponentMetadata = GenericComponentMetadata | CharacterComponentMetadata | OutfitComponentMetadata | PoseComponentMetadata


class PromptTemplateSegmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_key: str = Field(min_length=1, max_length=80)
    category: str = Field(min_length=1, max_length=80)
    template_source: str = Field(min_length=1, max_length=100_000)
    weight: float = Field(default=1.0, ge=-10, le=10)
    # 明示したタグだけをprovider向けに描画し、既存の自由文checksumは変えない。
    literal_tag: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def valid_literal_tag(self) -> "PromptTemplateSegmentInput":
        if self.literal_tag:
            from .character_catalog_import import validate_catalog_tag

            if validate_catalog_tag(self.template_source) != self.template_source:
                raise ValueError("literal tag must use its canonical spelling")
        return self

    @field_validator("segment_key")
    @classmethod
    def valid_key(cls, value: str) -> str:
        if not _SEGMENT_RE.fullmatch(value):
            raise ValueError("invalid prompt segment key")
        return value

    @field_validator("weight")
    @classmethod
    def finite_weight(cls, value: float) -> float:
        if not math.isfinite(value) or value == 0:
            raise ValueError("segment weight must be finite and non-zero")
        return value


def _metadata_for_role(role_id: str, metadata: PromptComponentMetadata) -> PromptComponentMetadata:
    if getattr(metadata, "style_binding", None) is not None and role_id != "style":
        raise ValueError("style_binding is only valid for the style role")
    expected = {ROLE_CHARACTER: "character", ROLE_OUTFIT: "outfit", ROLE_POSE: "pose"}.get(role_id, "generic")
    actual = getattr(metadata, "kind", "generic")
    # Role metadata is optional for the normal data-only Character path.  A
    # generic/omitted metadata payload is promoted to the empty role-specific
    # shape so adding one selectable Character never requires a schema or
    # program edit.  Explicitly mismatched metadata remains fail-closed.
    if actual == "generic" and expected != "generic":
        mode = getattr(metadata, "mode", "literal")
        if expected == "character":
            return CharacterComponentMetadata(
                mode=mode,
                allow_duplicate_in_scene=bool(getattr(metadata, "allow_duplicate", False)),
                identity_version_id=getattr(metadata, "identity_version_id", None),
            )
        if expected == "outfit":
            return OutfitComponentMetadata(mode=mode)
        if expected == "pose":
            return PoseComponentMetadata(party_size=1, mode=mode)
    if actual != expected:
        raise ValueError(f"role {role_id} requires {expected} metadata")
    return metadata


MaterialCategory = Literal["character", "style", "prop", "background", "outfit"]


def normalize_material_handle(value: str | None) -> str | None:
    if value is None:
        return None
    value = unicodedata.normalize("NFKC", value)
    if not 1 <= len(value) <= 64 or any(not (c.isalpha() or c.isnumeric() or c in "_-") for c in value):
        raise ValueError("invalid material handle")
    return value


class MaterialReferenceAsset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    asset_id: str = Field(min_length=1)
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: Literal["primary", "outfit", "face", "full_body", "style", "other"]
    label: str | None = None
    note: str | None = None


class PromptComponentRevisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=160)
    template_source: str = Field(default="", max_length=100_000)
    default_category: str | None = Field(default=None, max_length=80)
    positive_segments: tuple[PromptTemplateSegmentInput, ...] = Field(default=(), max_length=256)
    negative_template_source: str = Field(default="", max_length=100_000)
    natural_text: str | None = Field(default=None, max_length=100_000)
    reference_assets: tuple[MaterialReferenceAsset, ...] = Field(default=(), max_length=16)
    provenance: dict[str, Any] = Field(default_factory=dict)
    parameters: dict[str, PromptParameterDefinition] = Field(default_factory=dict, max_length=64)
    exports: dict[str, PromptExportDefinition] = Field(default_factory=dict, max_length=64)
    compatibility: PromptCompatibility = Field(default_factory=PromptCompatibility)
    metadata: PromptComponentMetadata = Field(default_factory=GenericComponentMetadata)
    base_weight: float = Field(default=1.0, gt=0, le=1_000_000)
    quality_score: float = Field(default=0.5, ge=0, le=1)

    @field_validator("label")
    @classmethod
    def clean_label(cls, value: str) -> str:
        return value.strip()

    @field_validator("template_source", "negative_template_source")
    @classmethod
    def validate_source(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("template contains NUL")
        if len(value) > 100_000:
            raise ValueError("template is too large")
        reject_prompt_source(value, "variation.template_source")
        return value

    @field_validator("natural_text")
    @classmethod
    def validate_natural_text(cls, value: str | None) -> str | None:
        if value is not None:
            if "\x00" in value:
                raise ValueError("natural text contains NUL")
            reject_prompt_source(value, "variation.natural_text")
        return value

    @model_validator(mode="after")
    def validate_templates(self, info: ValidationInfo) -> "PromptComponentRevisionInput":
        if self.template_source and not self.default_category:
            raise ValueError("default_category is required with template_source")
        binding = getattr(self.metadata, "style_binding", None)
        material_content = bool((info.context or {}).get("material_category")) and bool((self.natural_text or "").strip() or self.reference_assets)
        if not self.template_source and not self.positive_segments and not self.negative_template_source and not self.exports and not (binding and binding.executable) and not material_content:
            raise ValueError("component revision has no prompt content")
        reject_secret_or_path(self.provenance, "variation.provenance")
        ids = [asset.asset_id for asset in self.reference_assets]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate reference asset")
        keys = [segment.segment_key for segment in self.positive_segments]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate prompt segment key")
        for source in [self.template_source, self.negative_template_source, *(s.template_source for s in self.positive_segments)]:
            reject_prompt_source(source, "variation.template_source")
            if source:
                parse_prompt_template(source)
        if not math.isfinite(self.base_weight) or not math.isfinite(self.quality_score):
            raise ValueError("component weight and score must be finite")
        return self


class PromptComponent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str
    workspace_id: str = ""
    project_id: str = ""
    component_kind: PromptComponentKind = PromptComponentKind.SELECTABLE
    role_id: str | None = None
    namespace_path: str
    material_category: MaterialCategory | None = None
    handle: str | None = None
    aliases: tuple[str, ...] = ()
    status: PromptComponentStatus = PromptComponentStatus.ACTIVE
    latest_revision_id: str = ""
    created_by_principal_id: str = ""
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @field_validator("handle")
    @classmethod
    def valid_handle(cls, value: str | None) -> str | None:
        return normalize_material_handle(value)

    @field_validator("namespace_path")
    @classmethod
    def valid_namespace(cls, value: str) -> str:
        return normalize_namespace_path(value)

    @field_validator("role_id")
    @classmethod
    def valid_role(cls, value: str | None) -> str | None:
        return normalize_role_id(value) if value is not None else None

    @model_validator(mode="after")
    def validate_kind_role(self) -> "PromptComponent":
        if self.component_kind == PromptComponentKind.SELECTABLE and not self.role_id:
            raise ValueError("selectable component requires role_id")
        if self.component_kind == PromptComponentKind.FRAGMENT and self.role_id is not None:
            raise ValueError("fragment component cannot have role_id")
        return self


class PromptComponentRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component_revision_id: str
    component_id: str
    workspace_id: str = ""
    project_id: str = ""
    revision: int = Field(default=1, ge=1)
    label: str
    template_source: str = ""
    default_category: str | None = None
    positive_segments: tuple[PromptTemplateSegmentInput, ...] = ()
    negative_template_source: str = ""
    natural_text: str | None = None
    reference_assets: tuple[MaterialReferenceAsset, ...] = Field(default=(), max_length=16)
    provenance: dict[str, Any] = Field(default_factory=dict)
    material_category: MaterialCategory | None = None
    positive_segment_asts: tuple[PromptNode, ...] = ()
    negative_template_ast: PromptNode | None = None
    parameters: dict[str, PromptParameterDefinition] = Field(default_factory=dict)
    exports: dict[str, PromptExportDefinition] = Field(default_factory=dict)
    compatibility: PromptCompatibility = Field(default_factory=PromptCompatibility)
    metadata: PromptComponentMetadata = Field(default_factory=GenericComponentMetadata)
    base_weight: float = Field(default=1.0, gt=0, le=1_000_000)
    quality_score: float = Field(default=0.5, ge=0, le=1)
    namespace_path: str = ""
    role_id: str | None = None
    component_kind: PromptComponentKind = PromptComponentKind.SELECTABLE
    status: PromptComponentStatus = PromptComponentStatus.ACTIVE
    checksum: str = ""
    immutable: Literal[True] = True
    created_by_principal_id: str = ""
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="before")
    @classmethod
    def compile_ast_defaults(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        if not data.get("positive_segments") and data.get("template_source"):
            category = data.get("default_category") or "default"
            data["positive_segments"] = (PromptTemplateSegmentInput(segment_key="default", category=category, template_source=data["template_source"]),)
        segments = data.get("positive_segments", ())
        if not data.get("positive_segment_asts") and segments:
            compiled = []
            for segment in segments:
                source = segment.template_source if hasattr(segment, "template_source") else segment.get("template_source", "") if isinstance(segment, Mapping) else ""
                compiled.append(parse_prompt_template(source).ast)
            data["positive_segment_asts"] = tuple(compiled)
        if data.get("negative_template_source") and not data.get("negative_template_ast"):
            data["negative_template_ast"] = parse_prompt_template(data["negative_template_source"]).ast
        return data

    @field_validator("namespace_path")
    @classmethod
    def normalize_namespace(cls, value: str) -> str:
        return normalize_namespace_path(value) if value else value

    @model_validator(mode="after")
    def validate_revision(self) -> "PromptComponentRevision":
        if self.immutable is not True:
            raise ValueError("component revisions are immutable")
        if self.role_id:
            object.__setattr__(self, "metadata", _metadata_for_role(self.role_id, self.metadata))
        binding = getattr(self.metadata, "style_binding", None)
        if binding is not None and (self.role_id != "style" or self.component_kind != PromptComponentKind.SELECTABLE):
            raise ValueError("style_binding is only valid for selectable style components")
        material_content = bool(self.material_category) and bool((self.natural_text or "").strip() or self.reference_assets)
        if not self.positive_segments and not self.negative_template_source and not self.exports and not (binding and binding.executable) and not material_content:
            raise ValueError("component revision has no prompt content")
        if not self.checksum:
            payload = self.model_dump(mode="json", exclude={"checksum", "created_at", "material_category"})
            for key in ("reference_assets", "provenance"):
                if not payload.get(key):
                    payload.pop(key, None)
            if not payload.get("natural_text"):
                payload.pop("natural_text", None)
            object.__setattr__(self, "checksum", _sha(payload))
        elif not _HEX64_RE.fullmatch(self.checksum):
            raise ValueError("invalid component checksum")
        return self

    @classmethod
    def from_input(
        cls,
        *,
        component: PromptComponent,
        revision_id: str,
        revision: int,
        input: PromptComponentRevisionInput,
        created_by_principal_id: str = "",
    ) -> "PromptComponentRevision":
        normalized_metadata = _metadata_for_role(component.role_id or "", input.metadata)
        segments: list[PromptTemplateSegmentInput] = list(input.positive_segments)
        if input.template_source:
            segments.insert(0, PromptTemplateSegmentInput(segment_key="default", category=input.default_category or "default", template_source=input.template_source))
        segment_asts = tuple(parse_prompt_template(segment.template_source).ast for segment in segments)
        return cls(
            component_revision_id=revision_id,
            component_id=component.component_id,
            workspace_id=component.workspace_id,
            project_id=component.project_id,
            revision=revision,
            label=input.label,
            template_source=input.template_source,
            default_category=input.default_category,
            positive_segments=tuple(segments),
            negative_template_source=input.negative_template_source,
            natural_text=input.natural_text,
            reference_assets=input.reference_assets,
            provenance=input.provenance,
            material_category=component.material_category,
            positive_segment_asts=segment_asts,
            negative_template_ast=parse_prompt_template(input.negative_template_source).ast if input.negative_template_source else None,
            parameters=input.parameters,
            exports=input.exports,
            compatibility=input.compatibility,
            metadata=normalized_metadata,
            base_weight=input.base_weight,
            quality_score=input.quality_score,
            namespace_path=component.namespace_path,
            role_id=component.role_id,
            component_kind=component.component_kind,
            status=component.status,
            created_by_principal_id=created_by_principal_id,
        )


def compute_prompt_component_revision_checksum(value: PromptComponentRevision | PromptComponentRevisionInput | Mapping[str, Any]) -> str:
    if isinstance(value, PromptComponentRevision):
        payload = value.model_dump(mode="json", exclude={"checksum", "created_at", "material_category"})
    elif isinstance(value, PromptComponentRevisionInput):
        payload = value.model_dump(mode="json")
    else:
        payload = PromptComponentRevisionInput.model_validate(value).model_dump(mode="json")
    if not payload.get("natural_text"):
        payload.pop("natural_text", None)
    for key in ("reference_assets", "provenance"):
        if not payload.get(key):
            payload.pop(key, None)
    return _sha(payload)


class PromptSchemaStatus(StrEnum):
    ACTIVE = "active"
    ARCHIVED = "archived"


class PromptSchemaTagDefinition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    tag_id: str
    prompt: str = Field(default="", max_length=400)
    category: str
    emits_text: bool = True

    @field_validator("tag_id", "category")
    @classmethod
    def valid_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("schema tag fields cannot be empty")
        return value.strip()


class PromptRuleScope(StrEnum):
    SCENE = "scene"
    EACH_SLOT = "each_slot"


class PromptTagTransformRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str
    priority: int = 0
    scope: PromptRuleScope
    when_all_labels: tuple[str, ...] = ()
    when_any_labels: tuple[str, ...] = ()
    when_none_labels: tuple[str, ...] = ()
    add_atoms: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    suppress_atom_keys: tuple[str, ...] = ()
    add_negative_atoms: tuple[PromptInlineAtomNode | PromptSchemaTagNode, ...] = ()
    suppress_negative_atom_keys: tuple[str, ...] = ()
    reason: str = ""

    @model_validator(mode="before")
    @classmethod
    def normalize_scope_aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        scope = str(getattr(data.get("scope"), "value", data.get("scope", "scene"))).strip().casefold().replace("-", "_")
        if scope in {"slot", "per_slot", "eachslot"}:
            data["scope"] = PromptRuleScope.EACH_SLOT
        elif scope in {"global", "common"}:
            data["scope"] = PromptRuleScope.SCENE
        if "add_negative_nodes" in data and "add_negative_atoms" not in data:
            data["add_negative_atoms"] = data.pop("add_negative_nodes")
        if "suppress_negative_tag_ids" in data and "suppress_negative_atom_keys" not in data:
            data["suppress_negative_atom_keys"] = data.pop("suppress_negative_tag_ids")
        return data

    @field_validator("when_all_labels", "when_any_labels", "when_none_labels", mode="before")
    @classmethod
    def normalize_rule_labels(cls, value: Sequence[str] | None) -> tuple[str, ...]:
        return _labels(value)


class PromptSchemaRevisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=160)
    compiler_version: Literal["prompt-program-v2"] = "prompt-program-v2"
    prompt_dialect: Literal["stable_diffusion", "plain"]
    category_order: tuple[str, ...] = Field(min_length=1, max_length=256)
    reusable_tags: tuple[PromptSchemaTagDefinition, ...] = Field(default=(), max_length=20_000)
    transform_rules: tuple[PromptTagTransformRule, ...] = Field(default=(), max_length=2_000)

    @model_validator(mode="after")
    def validate_schema(self) -> "PromptSchemaRevisionInput":
        if len(set(self.category_order)) != len(self.category_order):
            raise ValueError("schema category order must be unique")
        categories = set(self.category_order)
        if any(tag.category not in categories for tag in self.reusable_tags):
            raise ValueError("schema tag category is unknown")
        ids = [tag.tag_id for tag in self.reusable_tags]
        if len(ids) != len(set(ids)):
            raise ValueError("schema tag IDs must be unique")
        return self


class PromptSchema(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_schema_id: str
    workspace_id: str = ""
    project_id: str = ""
    status: PromptSchemaStatus = PromptSchemaStatus.ACTIVE
    latest_revision_id: str = ""
    created_by_principal_id: str = ""
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class PromptSchemaRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_schema_revision_id: str
    prompt_schema_id: str
    workspace_id: str = ""
    project_id: str = ""
    revision: int = Field(default=1, ge=1)
    label: str
    compiler_version: Literal["prompt-program-v2"] = "prompt-program-v2"
    prompt_dialect: Literal["stable_diffusion", "plain"]
    category_order: tuple[str, ...]
    reusable_tags: tuple[PromptSchemaTagDefinition, ...] = ()
    transform_rules: tuple[PromptTagTransformRule, ...] = ()
    checksum: str = ""
    immutable: Literal[True] = True
    created_by_principal_id: str = ""
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def checksum_default(self) -> "PromptSchemaRevision":
        if not self.checksum:
            object.__setattr__(self, "checksum", _sha(self.model_dump(mode="json", exclude={"checksum", "created_at"})))
        elif not _HEX64_RE.fullmatch(self.checksum):
            raise ValueError("invalid schema checksum")
        return self

    @classmethod
    def from_input(
        cls,
        *,
        schema: PromptSchema,
        revision_id: str,
        revision: int,
        input: PromptSchemaRevisionInput,
        created_by_principal_id: str = "",
    ) -> "PromptSchemaRevision":
        return cls(
            prompt_schema_revision_id=revision_id,
            prompt_schema_id=schema.prompt_schema_id,
            workspace_id=schema.workspace_id,
            project_id=schema.project_id,
            revision=revision,
            created_by_principal_id=created_by_principal_id,
            **input.model_dump(),
        )


class PromptProgramStageKind(StrEnum):
    SELECT_ONE = "select_one"
    SELECT_OPTIONAL = "select_optional"
    FOR_EACH_SLOT_SELECT_ONE = "for_each_slot_select_one"


class PromptProgramStage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    kind: PromptProgramStageKind
    role_id: str
    depends_on: tuple[str, ...] = ()
    slot_count_source_stage_id: str | None = None
    provides_party_size: bool = False
    required: bool = True
    default_namespace_prefixes: tuple[str, ...] = ()
    default_requires_labels: tuple[str, ...] = ()
    render_order: int = Field(ge=-10_000, le=10_000)

    @field_validator("stage_id")
    @classmethod
    def valid_stage_id(cls, value: str) -> str:
        value = str(value).strip()
        if not value or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", value):
            raise ValueError("invalid stage id")
        return value

    @field_validator("role_id")
    @classmethod
    def valid_stage_role(cls, value: str) -> str:
        return normalize_role_id(value)

    @field_validator("default_requires_labels", mode="before")
    @classmethod
    def normalize_stage_labels(cls, value: Sequence[str] | None) -> tuple[str, ...]:
        return _labels(value)

    @model_validator(mode="after")
    def validate_stage(self) -> "PromptProgramStage":
        if self.kind == PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE and not self.slot_count_source_stage_id:
            raise ValueError("foreach stage requires slot count source")
        if self.kind != PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE and self.slot_count_source_stage_id:
            raise ValueError("only foreach stages accept slot count source")
        if self.kind == PromptProgramStageKind.SELECT_OPTIONAL and self.required:
            raise ValueError("optional stage cannot be required")
        if self.provides_party_size and self.kind != PromptProgramStageKind.SELECT_ONE:
            raise ValueError("party size source must be select_one")
        return self


class PromptProgramRevisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1, max_length=160)
    program_kind: str = Field(min_length=1, max_length=64)
    stages: tuple[PromptProgramStage, ...] = Field(min_length=1, max_length=64)
    required_role_ids: tuple[str, ...] = ()
    max_party_size: int = Field(default=3, ge=1, le=8)
    compiler_version: Literal["prompt-program-v2"] = "prompt-program-v2"

    @field_validator("required_role_ids", mode="before")
    @classmethod
    def normalize_required_roles(cls, value: Sequence[str] | None) -> tuple[str, ...]:
        return tuple(dict.fromkeys(normalize_role_id(item) for item in (value or ())))

    @model_validator(mode="after")
    def validate_program(self) -> "PromptProgramRevisionInput":
        stage_ids = [stage.stage_id for stage in self.stages]
        if len(stage_ids) != len(set(stage_ids)):
            raise ValueError("program stage IDs must be unique")
        by_id = set(stage_ids)
        for stage in self.stages:
            if any(dep not in by_id for dep in stage.depends_on):
                raise ValueError("program stage dependency is unknown")
            if stage.slot_count_source_stage_id:
                if stage.slot_count_source_stage_id == REQUESTED_PARTY_SIZE_SOURCE:
                    # Direct Compose derives slot count from the request rather
                    # than from a synthetic Pose stage.  Keep this sentinel
                    # deliberately narrow so existing Variation programs do
                    # not accidentally opt into request-driven semantics.
                    if self.program_kind != PROGRAM_KIND_DIRECT_COMPOSE or stage.kind != PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE:
                        raise ValueError("requested party size source is only valid for direct compose foreach stages")
                elif stage.slot_count_source_stage_id not in by_id:
                    raise ValueError("program slot count source is unknown")
        # Dependency DAG check.
        visiting: set[str] = set()
        visited: set[str] = set()
        graph = {
            stage.stage_id: set(stage.depends_on)
            | ({stage.slot_count_source_stage_id} if stage.slot_count_source_stage_id and stage.slot_count_source_stage_id != REQUESTED_PARTY_SIZE_SOURCE else set())
            for stage in self.stages
        }

        def visit(key: str) -> None:
            if key in visiting:
                raise ValueError("program stage cycle")
            if key in visited:
                return
            visiting.add(key)
            for dep in graph[key]:
                visit(dep)
            visiting.remove(key)
            visited.add(key)

        for key in graph:
            visit(key)
        if len({stage.stage_id for stage in self.stages if stage.provides_party_size}) > 1:
            raise ValueError("program may have only one party size source")
        if any(role not in {stage.role_id for stage in self.stages} for role in self.required_role_ids):
            raise ValueError("required role has no stage")
        return self


class PromptProgram(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_program_id: str
    workspace_id: str = ""
    project_id: str = ""
    status: PromptComponentStatus = PromptComponentStatus.ACTIVE
    latest_revision_id: str = ""
    created_by_principal_id: str = ""
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)


class PromptProgramRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt_program_revision_id: str
    prompt_program_id: str
    workspace_id: str = ""
    project_id: str = ""
    revision: int = Field(default=1, ge=1)
    label: str
    program_kind: str
    stages: tuple[PromptProgramStage, ...]
    required_role_ids: tuple[str, ...] = ()
    max_party_size: int = Field(default=3, ge=1, le=8)
    compiler_version: Literal["prompt-program-v2"] = "prompt-program-v2"
    checksum: str = ""
    immutable: Literal[True] = True
    created_by_principal_id: str = ""
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def validate_and_checksum(self) -> "PromptProgramRevision":
        PromptProgramRevisionInput(
            label=self.label,
            program_kind=self.program_kind,
            stages=self.stages,
            required_role_ids=self.required_role_ids,
            max_party_size=self.max_party_size,
            compiler_version=self.compiler_version,
        )
        if not self.checksum:
            object.__setattr__(self, "checksum", _sha(self.model_dump(mode="json", exclude={"checksum", "created_at"})))
        elif not _HEX64_RE.fullmatch(self.checksum):
            raise ValueError("invalid program checksum")
        return self

    @classmethod
    def from_input(
        cls,
        *,
        program: PromptProgram,
        revision_id: str,
        revision: int,
        input: PromptProgramRevisionInput,
        created_by_principal_id: str = "",
    ) -> "PromptProgramRevision":
        return cls(
            prompt_program_revision_id=revision_id,
            prompt_program_id=program.prompt_program_id,
            workspace_id=program.workspace_id,
            project_id=program.project_id,
            revision=revision,
            created_by_principal_id=created_by_principal_id,
            **input.model_dump(),
        )


def builtin_character_scene_program_input() -> PromptProgramRevisionInput:
    """Return the immutable built-in Pose-first scene blueprint definition."""

    return PromptProgramRevisionInput(
        label="Character Scene Pose-first",
        program_kind="character_scene",
        required_role_ids=BUILTIN_REQUIRED_ROLES,
        max_party_size=3,
        stages=(
            PromptProgramStage(stage_id="pose", kind=PromptProgramStageKind.SELECT_ONE, role_id=ROLE_POSE, provides_party_size=True, render_order=100),
            PromptProgramStage(stage_id="character", kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE, role_id=ROLE_CHARACTER, slot_count_source_stage_id="pose", render_order=200),
            PromptProgramStage(stage_id="outfit", kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE, role_id=ROLE_OUTFIT, depends_on=("character",), slot_count_source_stage_id="pose", render_order=300),
            PromptProgramStage(stage_id="expression", kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE, role_id=ROLE_EXPRESSION, depends_on=("character",), slot_count_source_stage_id="pose", render_order=400),
            PromptProgramStage(stage_id="background", kind=PromptProgramStageKind.SELECT_ONE, role_id=ROLE_BACKGROUND, depends_on=("pose",), render_order=500),
            PromptProgramStage(stage_id="camera", kind=PromptProgramStageKind.SELECT_OPTIONAL, role_id=ROLE_CAMERA, depends_on=("pose",), required=False, render_order=600),
            PromptProgramStage(stage_id="lighting", kind=PromptProgramStageKind.SELECT_OPTIONAL, role_id=ROLE_LIGHTING, depends_on=("background",), required=False, render_order=700),
        ),
    )


def builtin_character_scene_program_revision(
    *, program_id: str = "vpg_character_scene", revision_id: str = "vpgr_character_scene_v1"
) -> PromptProgramRevision:
    return PromptProgramRevision.from_input(
        program=PromptProgram(prompt_program_id=program_id),
        revision_id=revision_id,
        revision=1,
        input=builtin_character_scene_program_input(),
    )


def builtin_character_scene_collection_program_input() -> PromptProgramRevisionInput:
    """Pose-first Character Scene plus optional situation/composition stages.

    The original Character Scene v1 blueprint remains checksum-locked.  This
    collection program keeps the same kind and required roles, then inserts
    optional situation/composition between expression and background.
    """

    return PromptProgramRevisionInput(
        label="Character Scene Collection",
        program_kind="character_scene",
        required_role_ids=BUILTIN_REQUIRED_ROLES,
        max_party_size=3,
        stages=(
            PromptProgramStage(stage_id="pose", kind=PromptProgramStageKind.SELECT_ONE, role_id=ROLE_POSE, provides_party_size=True, render_order=100),
            PromptProgramStage(stage_id="character", kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE, role_id=ROLE_CHARACTER, slot_count_source_stage_id="pose", render_order=200),
            PromptProgramStage(stage_id="outfit", kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE, role_id=ROLE_OUTFIT, depends_on=("character",), slot_count_source_stage_id="pose", render_order=300),
            PromptProgramStage(stage_id="expression", kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE, role_id=ROLE_EXPRESSION, depends_on=("character",), slot_count_source_stage_id="pose", render_order=400),
            PromptProgramStage(stage_id="situation", kind=PromptProgramStageKind.SELECT_OPTIONAL, role_id=ROLE_SITUATION, depends_on=("pose",), required=False, render_order=450),
            PromptProgramStage(stage_id="composition", kind=PromptProgramStageKind.SELECT_OPTIONAL, role_id=ROLE_COMPOSITION, depends_on=("pose",), required=False, render_order=460),
            PromptProgramStage(stage_id="background", kind=PromptProgramStageKind.SELECT_ONE, role_id=ROLE_BACKGROUND, depends_on=("pose",), render_order=500),
            PromptProgramStage(stage_id="camera", kind=PromptProgramStageKind.SELECT_OPTIONAL, role_id=ROLE_CAMERA, depends_on=("pose",), required=False, render_order=600),
            PromptProgramStage(stage_id="lighting", kind=PromptProgramStageKind.SELECT_OPTIONAL, role_id=ROLE_LIGHTING, depends_on=("background",), required=False, render_order=700),
        ),
    )


def builtin_character_scene_collection_program_revision(
    *, program_id: str = "vpg_character_scene_set", revision_id: str = "vpgr_character_scene_set_v1"
) -> PromptProgramRevision:
    return PromptProgramRevision.from_input(
        program=PromptProgram(prompt_program_id=program_id),
        revision_id=revision_id,
        revision=1,
        input=builtin_character_scene_collection_program_input(),
    )


def builtin_direct_compose_program_input() -> PromptProgramRevisionInput:
    """Return the request-driven, no-random-fill Direct Compose blueprint."""

    return PromptProgramRevisionInput(
        label="Direct Compose",
        program_kind=PROGRAM_KIND_DIRECT_COMPOSE,
        required_role_ids=(),
        max_party_size=3,
        stages=(
            PromptProgramStage(
                stage_id="pose",
                kind=PromptProgramStageKind.SELECT_OPTIONAL,
                role_id=ROLE_POSE,
                required=False,
                render_order=100,
            ),
            PromptProgramStage(
                stage_id="character",
                kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE,
                role_id=ROLE_CHARACTER,
                required=False,
                slot_count_source_stage_id=REQUESTED_PARTY_SIZE_SOURCE,
                render_order=200,
            ),
            PromptProgramStage(
                stage_id="outfit",
                kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE,
                role_id=ROLE_OUTFIT,
                required=False,
                slot_count_source_stage_id=REQUESTED_PARTY_SIZE_SOURCE,
                render_order=300,
            ),
            PromptProgramStage(
                stage_id="expression",
                kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE,
                role_id=ROLE_EXPRESSION,
                required=False,
                slot_count_source_stage_id=REQUESTED_PARTY_SIZE_SOURCE,
                render_order=400,
            ),
            PromptProgramStage(
                stage_id="situation",
                kind=PromptProgramStageKind.SELECT_OPTIONAL,
                role_id=ROLE_SITUATION,
                required=False,
                render_order=500,
            ),
            PromptProgramStage(
                stage_id="composition",
                kind=PromptProgramStageKind.SELECT_OPTIONAL,
                role_id=ROLE_COMPOSITION,
                required=False,
                render_order=600,
            ),
            PromptProgramStage(
                stage_id="background",
                kind=PromptProgramStageKind.SELECT_OPTIONAL,
                role_id=ROLE_BACKGROUND,
                required=False,
                render_order=700,
            ),
            PromptProgramStage(
                stage_id="camera",
                kind=PromptProgramStageKind.SELECT_OPTIONAL,
                role_id=ROLE_CAMERA,
                required=False,
                render_order=800,
            ),
            PromptProgramStage(
                stage_id="lighting",
                kind=PromptProgramStageKind.SELECT_OPTIONAL,
                role_id=ROLE_LIGHTING,
                required=False,
                render_order=900,
            ),
        ),
    )


def builtin_direct_compose_program_revision(
    *, program_id: str = DIRECT_COMPOSE_PROGRAM_ID, revision_id: str = DIRECT_COMPOSE_PROGRAM_REVISION_ID
) -> PromptProgramRevision:
    return PromptProgramRevision.from_input(
        program=PromptProgram(prompt_program_id=program_id),
        revision_id=revision_id,
        revision=1,
        input=builtin_direct_compose_program_input(),
    )


def builtin_prompt_schema_input() -> PromptSchemaRevisionInput:
    """Return the server-owned default Prompt Schema blueprint.

    The schema intentionally contains only the stable category contract.  The
    Prompt Component library supplies role/tag definitions as data, so the
    builtin can be provisioned on an empty database without seeding any
    user-owned components.
    """

    return PromptSchemaRevisionInput(
        label="Default Prompt Schema",
        compiler_version="prompt-program-v2",
        prompt_dialect="plain",
        category_order=("positive", "common", "slot", "negative"),
        reusable_tags=(),
        transform_rules=(),
    )


def builtin_prompt_schema_revision(
    *, schema_id: str = DEFAULT_PROMPT_SCHEMA_ID, revision_id: str = DEFAULT_PROMPT_SCHEMA_REVISION_ID
) -> PromptSchemaRevision:
    """Return the immutable default Prompt Schema revision."""

    return PromptSchemaRevision.from_input(
        schema=PromptSchema(prompt_schema_id=schema_id),
        revision_id=revision_id,
        revision=1,
        input=builtin_prompt_schema_input(),
    )


# More explicit aliases are useful to startup/provisioning callers and keep
# compatibility with early design notes that called this the "default"
# schema.  They intentionally return fresh immutable Pydantic instances.
builtin_default_prompt_schema_input = builtin_prompt_schema_input
builtin_default_prompt_schema_revision = builtin_prompt_schema_revision


def topological_program_stages(program: PromptProgramRevision | PromptProgramRevisionInput) -> tuple[PromptProgramStage, ...]:
    stages = tuple(program.stages)
    by_id = {stage.stage_id: stage for stage in stages}
    remaining = set(by_id)
    ordered: list[PromptProgramStage] = []
    while remaining:
        ready = [
            by_id[key]
            for key in remaining
            if set(by_id[key].depends_on)
            | ({by_id[key].slot_count_source_stage_id} if by_id[key].slot_count_source_stage_id and by_id[key].slot_count_source_stage_id != REQUESTED_PARTY_SIZE_SOURCE else set())
            <= (set(by_id) - remaining)
        ]
        if not ready:
            raise VariationProgramError("program stage cycle", detail={"code": "variation_program_cycle"})
        ready.sort(key=lambda stage: (stage.render_order, stage.stage_id))
        ordered.extend(ready)
        remaining -= {stage.stage_id for stage in ready}
    # ``render_order`` is part of the immutable program contract and is used
    # as the stable tie-break for otherwise independent stages.  Built-in
    # scene stages therefore remain Pose -> Character -> Outfit -> Expression
    # -> Background even though Background only depends on Pose.
    ordered.sort(key=lambda stage: (stage.render_order, stage.stage_id))
    return tuple(ordered)


class PromptProgramMember(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    role_id: str
    slot_index: int | None = None
    component_id: str
    component_revision_id: str
    namespace_path: str = ""
    component_checksum: str = ""
    locked: bool = False
    score: float = 0.0


class PinnedPromptFragment(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    namespace_path: str
    component_id: str = ""
    component_revision_id: str
    checksum: str = ""

    @field_validator("namespace_path")
    @classmethod
    def namespace_safe(cls, value: str) -> str:
        return normalize_namespace_path(value)

    @field_validator("checksum")
    @classmethod
    def checksum_safe(cls, value: str) -> str:
        value = str(value or "")
        if value and not _HEX64_RE.fullmatch(value):
            raise ValueError("pinned fragment checksum is invalid")
        return value


class PromptFragmentProvenance(BaseModel):
    """Public pin for a Prompt Library fragment selected for an image."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str = Field(min_length=1, max_length=176)
    component_revision_id: str = Field(min_length=1, max_length=176)
    revision: int | None = Field(default=None, ge=1)
    checksum: str = ""
    namespace: str = Field(min_length=1, max_length=512)
    selection_order: int | None = Field(default=None, ge=0, le=255)

    @field_validator("namespace")
    @classmethod
    def namespace_safe(cls, value: str) -> str:
        return normalize_namespace_path(value)

    @field_validator("checksum")
    @classmethod
    def checksum_safe(cls, value: str) -> str:
        value = str(value or "")
        if value and not _HEX64_RE.fullmatch(value):
            raise ValueError("prompt fragment checksum is invalid")
        return value


class PromptVisibilityTrace(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_index: int
    atom_key: str
    suppressed: bool
    reason: str
    rule_id: str = ""
    priority: int = 0


class FiredPromptRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    rule_id: str
    scope: str
    reason: str = ""
    priority: int = 0
    slot_index: int | None = None
    action: Literal["add", "suppress", "add_and_suppress", "match"] = "match"
    atom_keys: tuple[str, ...] = ()
    condition_labels: tuple[str, ...] = ()


class PromptBacktrackingTrace(BaseModel):
    """Deterministic, bounded stage-local search provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    slot_index: int | None = None
    attempt: int = Field(ge=1)
    component_revision_id: str = ""
    reason: str
    locked: bool = False


class CompiledPromptSection(BaseModel):
    """Immutable typed positive/negative atoms for one scene scope."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: Literal["common", "slot"]
    slot_index: int | None = None
    placement: PromptCharacterPlacement | None = None
    renderer_target: Literal["plain", "stable_diffusion", "novelai"] = "plain"
    renderer_version: str = PROMPT_RENDERER_VERSION
    positive_atoms: tuple["RenderedPromptAtom", ...] = ()
    negative_atoms: tuple["RenderedPromptAtom", ...] = ()

    @model_validator(mode="after")
    def valid_scope(self) -> "CompiledPromptSection":
        if self.scope == "common" and self.slot_index is not None:
            raise ValueError("common prompt section cannot have a slot index")
        if self.scope == "slot" and self.slot_index is None:
            raise ValueError("slot prompt section requires a slot index")
        if self.scope == "common" and self.placement is not None:
            raise ValueError("common prompt section cannot have Character placement")
        return self

    def positive_prompt(self, *, target: str | None = None, version: str | None = None, profile: "PromptProfile | None" = None) -> str:
        target = target or self.renderer_target
        version = version or self.renderer_version
        atoms = tuple(atom for atom in self.positive_atoms if not atom.suppressed and atom.text.strip())
        if profile is None or profile.text_mode == "tags":
            return render_typed_prompt_atoms(atoms, target=target, version=version, profile=profile)
        natural = {
            (atom.component_revision_id, atom.stage_id, atom.slot_index): atom.natural_text
            for atom in atoms if atom.natural_text and atom.component_revision_id
        }
        if profile.text_mode == "hybrid":
            tags = render_typed_prompt_atoms(atoms, target=target, version=version, profile=profile)
            return ", ".join(part for part in (tags, *natural.values()) if part)
        rendered: list[str] = []
        emitted: set[tuple[str, str, int | None]] = set()
        for atom in atoms:
            key = (atom.component_revision_id, atom.stage_id, atom.slot_index)
            if key in natural:
                if key not in emitted:
                    rendered.append(natural[key])
                    emitted.add(key)
            else:
                rendered.append(render_typed_prompt_atom(atom, target=target, version=version, profile=profile))
        return ", ".join(part for part in rendered if part.strip())

    def negative_prompt(self, *, target: str | None = None, version: str | None = None, profile: "PromptProfile | None" = None) -> str:
        target = target or self.renderer_target
        version = version or self.renderer_version
        return render_typed_prompt_atoms(
            (atom for atom in self.negative_atoms if not atom.suppressed and atom.text.strip()),
            target=target, version=version, profile=profile,
        )


class RenderedPromptAtom(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    atom_key: str
    text: str
    category: str
    weight: float = 1.0
    literal_tag: bool = Field(default=False, strict=True, exclude_if=lambda value: not value)
    natural_text: str | None = Field(default=None, exclude_if=lambda value: not value)
    channel: Literal["positive", "negative"] = "positive"
    component_id: str = ""
    component_revision_id: str = ""
    component_checksum: str = ""
    stage_id: str = ""
    slot_index: int | None = None
    frame_index: int | None = None
    rule_id: str = ""
    labels: tuple[str, ...] = ()
    suppressed: bool = False


class RenderedPromptContribution(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str = ""
    component_revision_id: str
    component_checksum: str = ""
    stage_id: str
    slot_index: int | None = None
    positive_atoms: tuple[RenderedPromptAtom, ...] = ()
    negative_atoms: tuple[RenderedPromptAtom, ...] = ()
    negative_fragments: tuple[str, ...] = ()
    provided_labels: tuple[str, ...] = ()
    variable_traces: tuple[PromptVariableTrace, ...] = ()
    reference_traces: tuple[PromptReferenceTrace, ...] = ()
    choice_traces: tuple[PromptChoiceTrace, ...] = ()


class CompiledPromptStructure(BaseModel):
    """Structured prompt authority persisted inside a Combination snapshot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    common: CompiledPromptSection
    slots: tuple[CompiledPromptSection, ...] = ()
    renderer_target: Literal["plain", "stable_diffusion", "novelai"] = "plain"
    renderer_version: str = PROMPT_RENDERER_VERSION

    @model_validator(mode="after")
    def slots_are_ordered(self) -> "CompiledPromptStructure":
        if self.common.scope != "common":
            raise ValueError("structured prompt common section has invalid scope")
        indices = [item.slot_index for item in self.slots]
        if indices != list(range(len(indices))):
            raise ValueError("structured prompt slots must be ordered and contiguous")
        for expected, section in enumerate(self.slots):
            if section.slot_index != expected:
                raise ValueError("structured prompt slot index is not contiguous")
        return self


class CompiledPromptFrameSlot(BaseModel):
    """Frame-local typed semantics for one Character slot."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    slot_index: int = Field(ge=0, le=7)
    placement: PromptCharacterPlacement | None = None
    positive_atoms: tuple[RenderedPromptAtom, ...] = ()
    negative_atoms: tuple[RenderedPromptAtom, ...] = ()
    provides_labels: tuple[str, ...] = ()
    positive_prompt: str = ""
    negative_prompt: str = ""


class CompiledPromptFrame(BaseModel):
    """Immutable source-order Pose frame materialized by the solver.

    ``structured`` is the complete typed plan for this frame.  The explicit
    common/slot projections are intentionally frame-local: shared Character,
    Outfit, and Background identities remain in ``shared_revision_pins`` and
    are not flattened into a browser-authored prompt.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    frame_index: int = Field(ge=0, le=63)
    source_order: int = Field(ge=1, le=64)
    frame_id: str = Field(min_length=1, max_length=160)
    pose_frame_checksum: str = ""
    structured: CompiledPromptStructure
    common_positive_atoms: tuple[RenderedPromptAtom, ...] = ()
    common_negative_atoms: tuple[RenderedPromptAtom, ...] = ()
    common_positive_prompt: str = ""
    common_negative_prompt: str = ""
    slot_overrides: tuple[CompiledPromptFrameSlot, ...] = ()
    placements: tuple[PromptCharacterPlacement | None, ...] = ()
    shared_revision_pins: tuple[PromptProgramMember, ...] = ()
    fired_rules: tuple[FiredPromptRule, ...] = ()
    visibility_traces: tuple[PromptVisibilityTrace, ...] = ()
    backtracking_traces: tuple[PromptBacktrackingTrace, ...] = ()

    @field_validator("frame_id")
    @classmethod
    def frame_id_safe(cls, value: str) -> str:
        value = str(value or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:@-]{0,159}", value):
            raise ValueError("compiled pose frame_id is invalid")
        return value

    @field_validator("pose_frame_checksum")
    @classmethod
    def checksum_safe(cls, value: str) -> str:
        value = str(value or "")
        if value and not _HEX64_RE.fullmatch(value):
            raise ValueError("compiled pose frame checksum is invalid")
        return value

class CompiledPromptProgramPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["2.0"] = "2.0"
    compiler_version: Literal["prompt-program-v2"] = "prompt-program-v2"
    program_revision_id: str
    program_checksum: str
    prompt_schema_revision_id: str
    prompt_schema_checksum: str
    party_size: int
    pose_frame_index: int | None = None
    pose_frame_id: str | None = None
    pose_frame_checksum: str | None = None
    frames: tuple[CompiledPromptFrame, ...] = Field(default=(), max_length=64)
    structured: CompiledPromptStructure | None = None
    renderer_target: Literal["plain", "stable_diffusion", "novelai"] = "plain"
    renderer_version: str = PROMPT_RENDERER_VERSION
    placements: tuple[PromptCharacterPlacement | None, ...] = ()
    members: tuple[PromptProgramMember, ...] = ()
    shared_revision_pins: tuple[PromptProgramMember, ...] = ()
    pinned_fragment_revisions: tuple[PinnedPromptFragment, ...] = ()
    common_prompt: str = ""
    slot_prompts: tuple[str, ...] = ()
    common_negative_prompt: str = ""
    slot_negative_prompts: tuple[str, ...] = ()
    flat_positive_prompt: str = ""
    flat_negative_prompt: str = ""
    variable_traces: tuple[PromptVariableTrace, ...] = ()
    reference_traces: tuple[PromptReferenceTrace, ...] = ()
    choice_traces: tuple[PromptChoiceTrace, ...] = ()
    fired_rules: tuple[FiredPromptRule, ...] = ()
    visibility_traces: tuple[PromptVisibilityTrace, ...] = ()
    backtracking_traces: tuple[PromptBacktrackingTrace, ...] = ()
    contributions: tuple[RenderedPromptContribution, ...] = ()
    # These fields are filled by the API boundary after the pure solver has
    # compiled the role plan.  Keeping them in the typed plan DTO prevents
    # the persisted Combination envelope from depending on its flat prompt
    # projection for the base request or Prompt Library lineage.
    base_positive_prompt: str = ""
    base_negative_prompt: str = ""
    fragment_positive_prompt: str = ""
    fragment_negative_prompt: str = ""
    prompt_fragment_provenance: tuple[PromptFragmentProvenance, ...] = ()
    fragments_compiled_into_base: bool = False
    image_model_selection_id: str | None = None
    common_execution: dict[str, Any] = Field(default_factory=dict)
    rejection_summary: dict[str, Any] = Field(default_factory=dict)
    plan_checksum: str = ""

    @model_validator(mode="after")
    def checksum_default(self) -> "CompiledPromptProgramPlan":
        if not self.plan_checksum:
            object.__setattr__(self, "plan_checksum", _sha(self.model_dump(mode="json", exclude={"plan_checksum"})))
        return self

    @property
    def common_positive_atoms(self) -> tuple[RenderedPromptAtom, ...]:
        return self.structured.common.positive_atoms if self.structured is not None else ()

    @property
    def common_negative_atoms(self) -> tuple[RenderedPromptAtom, ...]:
        return self.structured.common.negative_atoms if self.structured is not None else ()

    @property
    def slot_sections(self) -> tuple[CompiledPromptSection, ...]:
        return self.structured.slots if self.structured is not None else ()

def canonical_prompt_program_member_projection(value: PromptProgramMember | Mapping[str, Any]) -> dict[str, Any]:
    """Return the durable/public member shape without the checksum alias."""

    member = value if isinstance(value, PromptProgramMember) else PromptProgramMember.model_validate(value)
    return member.model_dump(mode="json")


def canonical_compiled_prompt_frame_slot_projection(value: CompiledPromptFrameSlot | Mapping[str, Any]) -> dict[str, Any]:
    """Return one compiled frame slot without node compatibility fields."""

    slot = value if isinstance(value, CompiledPromptFrameSlot) else CompiledPromptFrameSlot.model_validate(value)
    return slot.model_dump(mode="json")


def canonical_compiled_prompt_frame_projection(value: CompiledPromptFrame | Mapping[str, Any]) -> dict[str, Any]:
    """Return a compiled frame with only its canonical typed projections."""

    frame = value if isinstance(value, CompiledPromptFrame) else CompiledPromptFrame.model_validate(value)
    return frame.model_dump(mode="json")


def canonical_compiled_prompt_program_plan_projection(value: CompiledPromptProgramPlan | Mapping[str, Any]) -> dict[str, Any]:
    """Return the immutable plan envelope with canonical nested shapes."""

    plan = value if isinstance(value, CompiledPromptProgramPlan) else CompiledPromptProgramPlan.model_validate(value)
    return plan.model_dump(mode="json")


CompiledPromptSection.model_rebuild()
CompiledPromptStructure.model_rebuild()
CompiledPromptFrameSlot.model_rebuild()
CompiledPromptFrame.model_rebuild()
CompiledPromptProgramPlan.model_rebuild()


class PromptProgramMemberView(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    role_id: str
    slot_index: int | None = None
    component_id: str
    component_revision_id: str
    namespace_path: str = ""
    label: str = ""
    mode: Literal["random", "fixed"] = "random"
    component_checksum: str = ""
    locked: bool = False
    score: float | dict[str, Any] = Field(default_factory=dict)


class PromptProgramCombinationView(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    combination_id: str
    ordinal: int
    party_size: int
    pose_frame_index: int | None = None
    pose_frame_id: str | None = None
    pose_frame_checksum: str | None = None
    frames: tuple[CompiledPromptFrame, ...] = ()
    shared_revision_pins: tuple[PromptProgramMember, ...] = ()
    shared_revisions: dict[str, Any] = Field(default_factory=dict)
    image_model_selection_id: str | None = None
    renderer_target: Literal["plain", "stable_diffusion", "novelai"] = "plain"
    renderer_version: str = PROMPT_RENDERER_VERSION
    structured: CompiledPromptStructure | None = None
    placements: tuple[PromptCharacterPlacement | None, ...] = ()
    base_positive_prompt: str = ""
    base_negative_prompt: str = ""
    members: tuple[PromptProgramMemberView, ...] = ()
    common_prompt: str = ""
    slot_prompts: tuple[str, ...] = ()
    common_negative_prompt: str = ""
    slot_negative_prompts: tuple[str, ...] = ()
    positive_prompt: str = ""
    negative_prompt: str = ""
    sample_seed: int
    combination_checksum: str | None = None
    compiled_plan_json: dict[str, Any] = Field(default_factory=dict)
    compiled_plan_checksum: str | None = None
    fragment_revisions: tuple[PinnedPromptFragment, ...] = ()
    prompt_fragment_provenance: tuple[PromptFragmentProvenance, ...] = ()
    fragment_positive_prompt: str = ""
    fragment_negative_prompt: str = ""
    fragments_compiled_into_base: bool = False
    common_execution: dict[str, Any] = Field(default_factory=dict)
    variable_traces: tuple[dict[str, Any], ...] = ()
    reference_traces: tuple[dict[str, Any], ...] = ()
    choice_traces: tuple[dict[str, Any], ...] = ()
    rule_traces: tuple[dict[str, Any], ...] = ()
    fired_rules: tuple[FiredPromptRule, ...] = ()
    visibility_traces: tuple[dict[str, Any], ...] = ()
    backtracking_traces: tuple[PromptBacktrackingTrace, ...] = ()
    contributions: tuple[RenderedPromptContribution, ...] = ()
    rejection_summary: dict[str, Any] = Field(default_factory=dict)


class PromptProgramPreviewView(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["2.0"] = "2.0"
    preview_id: str
    parent_preview_id: str | None = None
    source_combination_id: str | None = None
    program: dict[str, Any]
    prompt_schema: dict[str, Any]
    master_seed: int
    sample_count: int
    image_request: dict[str, Any]
    stage_overrides: tuple[PromptStageSelectionOverride, ...] = ()
    combinations: tuple[PromptProgramCombinationView, ...] = ()
    created_at: datetime = Field(default_factory=_now)


class PromptStageOverride(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["random", "fixed", "off"] = "random"
    component_revision_id: str | None = None
    namespace_prefixes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_override(self) -> "PromptStageOverride":
        if self.mode == "fixed" and not self.component_revision_id:
            raise ValueError("fixed stage override requires revision id")
        if self.mode != "fixed" and self.component_revision_id:
            raise ValueError("only fixed stage override accepts revision id")
        return self


class PromptStageSelectionOverride(BaseModel):
    """Public V2 preview override (stage plus optional slot)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage_id: str
    slot_index: int | None = Field(default=None, ge=0, le=7)
    mode: Literal["random", "fixed", "off"] = "random"
    fixed_component_revision_id: str | None = None
    include_namespace_prefixes: tuple[str, ...] = ()
    exclude_namespace_prefixes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_selection(self) -> "PromptStageSelectionOverride":
        if self.mode == "fixed" and not self.fixed_component_revision_id:
            raise ValueError("fixed stage selection requires component revision")
        if self.mode != "fixed" and self.fixed_component_revision_id:
            raise ValueError("only fixed stage selection accepts component revision")
        return self


class PromptProgramPreviewRequest(BaseModel):
    """Domain-level V2 Preview request kept independent from FastAPI wires."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["2.0"] = "2.0"
    image_request: Any
    program_revision_id: str
    prompt_schema_revision_id: str
    requested_party_size: int | None = Field(default=None, ge=1, le=8)
    stage_overrides: tuple[PromptStageSelectionOverride, ...] = Field(default=(), max_length=128)
    sample_count: int = Field(default=12, ge=1, le=64)
    master_seed: int | None = Field(default=None, ge=0, le=(1 << 63) - 1)
    context_labels: tuple[str, ...] = Field(default=(), max_length=128)
    scoring: Mapping[str, Any] = Field(default_factory=dict)
    idempotency_key: str = Field(min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")


class PromptProgramSolveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    master_seed: int = 0
    sample_count: int = Field(default=1, ge=1, le=64)
    requested_party_size: int | None = Field(default=None, ge=1, le=8)
    fixed_slot_count: int | None = Field(default=None, ge=0, le=8)
    stage_overrides: dict[str, PromptStageOverride] = Field(default_factory=dict)
    context_labels: tuple[str, ...] = ()
    combination_ordinal: int = Field(default=0, ge=0)
    max_search_nodes: int = Field(default=50_000, ge=1, le=50_000)
    renderer_target: Literal["plain", "stable_diffusion", "novelai"] | None = None
    renderer_version: str = PROMPT_RENDERER_VERSION

    @field_validator("renderer_version")
    @classmethod
    def renderer_version_safe(cls, value: str) -> str:
        value = str(value).strip()
        if not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", value):
            raise ValueError("renderer_version is invalid")
        return value

    @field_validator("context_labels", mode="before")
    @classmethod
    def normalize_context(cls, value: Sequence[str] | None) -> tuple[str, ...]:
        return _labels(value)


PromptProgramPreviewView.model_rebuild(_types_namespace={"PromptStageSelectionOverride": PromptStageSelectionOverride})


class PromptProgramSolveError(VariationProgramError):
    code = "variation_program_space_exhausted"


def _component_is_eligible(
    component: PromptComponentRevision,
    *,
    role_id: str,
    context: set[str],
    namespace_prefixes: Sequence[str] = (),
    fixed: bool = False,
) -> tuple[bool, str | None]:
    if component.status != PromptComponentStatus.ACTIVE and not fixed:
        return False, "component_archived"
    if component.component_kind != PromptComponentKind.SELECTABLE:
        return False, "component_not_selectable"
    if component.role_id != role_id:
        return False, "role_mismatch"
    if namespace_prefixes and not any(component.namespace_path == prefix or component.namespace_path.startswith(prefix.rstrip("/") + "/") for prefix in namespace_prefixes):
        return False, "namespace_filter"
    compatibility = component.compatibility
    if not set(compatibility.requires_all) <= context:
        return False, "requires_all"
    if compatibility.requires_any and not set(compatibility.requires_any).intersection(context):
        return False, "requires_any"
    if set(compatibility.excludes).intersection(context):
        return False, "excludes"
    return True, None


def _deterministic_rank(component: PromptComponentRevision, *, seed: int, path: str) -> tuple[float, str]:
    digest = hashlib.sha256(f"{seed}:{path}:{component.component_revision_id}".encode("utf-8")).digest()
    value = (int.from_bytes(digest[:8], "big") + 0.5) / 2**64
    effective = max(component.base_weight * (0.5 + component.quality_score), 1e-12)
    return (-math.log(max(value, 1e-15)) / effective, component.component_revision_id)


def _schema_tag_nodes(schema: PromptSchemaRevision) -> dict[str, Any]:
    return {
        f"schema:{tag.tag_id}": {"text": tag.prompt, "category": tag.category}
        for tag in schema.reusable_tags
        if tag.emits_text and tag.prompt
    }


def normalize_prompt_renderer_target(value: Any, *, default: str = "plain") -> Literal["plain", "stable_diffusion", "novelai"]:
    """Normalize the small provider renderer target vocabulary."""

    raw = getattr(value, "value", value)
    if isinstance(value, Mapping):
        raw = value.get("renderer_target", value.get("target", value.get("provider_id", raw)))
    text = str(raw or default).strip().casefold().replace("-", "_")
    if text in {"nai", "novel_ai", "novelai", "nai_diffusion"} or text.startswith("novelai") or text.startswith("nai_"):
        return "novelai"
    if text in {"sd", "sd1", "sdxl", "stable_diffusion", "stable_diffusion_xl"}:
        return "stable_diffusion"
    if text in {"plain", "text", "none"}:
        return "plain"
    if default in {"plain", "stable_diffusion", "novelai"}:
        return default  # type: ignore[return-value]
    return "plain"


_NAI_EMPHASIS_RE = re.compile(r"(?P<weight>\d+(?:\.\d+)?)::(?P<body>(?:(?!::).)+?)::")
_SD_EMPHASIS_RE = re.compile(r"\((?P<body>(?:[^():]|\\[():])+):(?P<weight>\d+(?:\.\d+)?)\)")


def rewrite_prompt_emphasis(text: str, *, target: str) -> str:
    """Rewrite NovelAI ``w::tags::`` and A1111/Comfy ``(tags:w)`` for one renderer.

    Library source keeps the NovelAI form used in past working prompts.
    ComfyUI CLIPTextEncode understands A1111 attention ``(tag:1.5)``.
    """

    if not isinstance(text, str) or not text:
        return text
    renderer = normalize_prompt_renderer_target(target)

    def nai_to_sd(match: re.Match[str]) -> str:
        weight = match.group("weight")
        parts = [part.strip() for part in match.group("body").split(",") if part.strip()]
        if not parts:
            return match.group(0)
        return ", ".join(f"({part}:{weight})" for part in parts)

    def sd_to_nai(match: re.Match[str]) -> str:
        return f"{match.group('weight')}::{match.group('body').strip()}::"

    def to_plain_nai(match: re.Match[str]) -> str:
        return match.group("body").strip()

    def to_plain_sd(match: re.Match[str]) -> str:
        return match.group("body").strip()

    if renderer == "stable_diffusion":
        return _NAI_EMPHASIS_RE.sub(nai_to_sd, text)
    if renderer == "novelai":
        return _SD_EMPHASIS_RE.sub(sd_to_nai, text)
    text = _NAI_EMPHASIS_RE.sub(to_plain_nai, text)
    return _SD_EMPHASIS_RE.sub(to_plain_sd, text)


def render_typed_prompt_atom(
    atom: RenderedPromptAtom | Mapping[str, Any],
    *,
    target: str = "plain",
    version: str = PROMPT_RENDERER_VERSION,
    profile: "PromptProfile | None" = None,
) -> str:
    """Render one typed atom for a provider while preserving free text.

    The renderer intentionally has no wildcard/template behavior.  Weight
    syntax is emitted only for typed weighted atoms; ordinary text is returned
    after dialect rewrite of NovelAI/Comfy emphasis already present in the
    source string.
    """

    if str(version) != PROMPT_RENDERER_VERSION:
        raise VariationProgramError("unsupported typed prompt renderer version", detail={"code": "variation_prompt_renderer_version_unsupported", "renderer_version": version})
    typed = atom if isinstance(atom, RenderedPromptAtom) else RenderedPromptAtom.model_validate(atom)
    text = typed.text
    renderer = normalize_prompt_renderer_target(target)
    if profile is not None:
        # inherit は系統を判定できないモデル用で、従来の renderer_target の重み記法を保つ。
        renderer = {"sd": "stable_diffusion", "novelai": "novelai", "none": "plain", "inherit": renderer}[profile.weight_syntax]
        if profile.artist_tag_format:
            def artist_tag(match: re.Match[str]) -> str:
                return profile.artist_tag_format.replace("{name}", match.group("name"))
            text = re.sub(r"(?<![\w@])artist:(?P<name>[^,():\s]+)", artist_tag, text, flags=re.IGNORECASE)
            # @ は動的プロンプトや通常文でも使うため、単一タグまたは artist カテゴリだけを絵師として扱う。
            if typed.literal_tag or typed.category.casefold() == "artist":
                text = re.sub(r"(?<![\w@])@(?P<name>[^,():\s]+)", artist_tag, text)
        if profile.separator_policy == "strict_comma_space":
            text = ", ".join(part.strip() for part in text.split(",") if part.strip())
    if typed.literal_tag:
        from .character_catalog_import import validate_catalog_tag
        from .tag_dictionary import display_tag_name

        # 保存・hydration後も単一タグを検証し、括弧を強調構文へ再解釈しない。
        canonical = validate_catalog_tag(typed.text)
        if canonical != typed.text:
            raise VariationProgramError("literal tag must use its canonical spelling")
        if profile is None:
            text = display_tag_name(canonical)
        else:
            text = display_tag_name(text)
        if renderer == "stable_diffusion":
            text = text.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")
        if typed.weight == 1:
            return text
        if renderer == "plain":
            return text
        weight = format(typed.weight, ".12g")
        return f"{weight}::{text}::" if renderer == "novelai" else f"({text}:{weight})"
    if profile is not None and profile.escape_parentheses:
        # 既存の重み構文は維持し、それ以外の括弧だけをエスケープする。
        pieces = re.split(r"(\([^():]+:\d+(?:\.\d+)?\)|\d+(?:\.\d+)?::(?:(?!::).)+?::)", text)
        for index in range(0, len(pieces), 2):
            pieces[index] = re.sub(r"(?<!\\)([()])", r"\\\1", pieces[index])
        text = "".join(pieces)
    if typed.weight == 1:
        return rewrite_prompt_emphasis(text, target=renderer)
    if renderer == "plain":
        return rewrite_prompt_emphasis(text, target=renderer)
    weight = format(typed.weight, ".12g")
    if renderer == "novelai":
        emitted = f"{weight}::{text}::"
    else:
        emitted = f"({text}:{weight})"
    return rewrite_prompt_emphasis(emitted, target=renderer)


def render_free_text_prompt(text: str, *, profile: "PromptProfile", target: str = "plain") -> str:
    # 自由文は括弧をエスケープせず、自然文への変換もしない。
    from dataclasses import replace

    return render_typed_prompt_atom(
        RenderedPromptAtom(atom_key="free_text", text=text, category="free_text"),
        target=target,
        profile=replace(profile, escape_parentheses=False),
    )


def render_typed_prompt_atoms(
    atoms: Iterable[RenderedPromptAtom | Mapping[str, Any]],
    *,
    target: str = "plain",
    version: str = PROMPT_RENDERER_VERSION,
    profile: "PromptProfile | None" = None,
) -> str:
    return ", ".join(
        rendered
        for rendered in (render_typed_prompt_atom(atom, target=target, version=version, profile=profile) for atom in atoms)
        if rendered.strip()
    )


class PromptProgramSolver:
    """Pure deterministic Pose-first solver and prompt compiler."""

    def __init__(
        self,
        *,
        program_revision: PromptProgramRevision,
        schema_revision: PromptSchemaRevision,
        components: Iterable[PromptComponentRevision] = (),
        master_seed: int = 0,
        resolver: Any = None,
        renderer_target: str | None = None,
        renderer_version: str = PROMPT_RENDERER_VERSION,
        profile: "PromptProfile | None" = None,
    ):
        self.profile = profile
        self.program_revision = program_revision
        self.schema_revision = schema_revision
        self.components = tuple(components)
        self.master_seed = master_seed
        self.external_resolver = resolver
        self.renderer_target = normalize_prompt_renderer_target(
            renderer_target or getattr(schema_revision, "prompt_dialect", "plain")
        )
        self.renderer_version = str(renderer_version or PROMPT_RENDERER_VERSION)

    def _resolve_fragment(self, path: str, arguments: Mapping[str, str], state: Any) -> Any:
        candidates = [item for item in self.components if item.namespace_path == path and item.component_kind == PromptComponentKind.FRAGMENT and item.status == PromptComponentStatus.ACTIVE]
        if candidates:
            candidates.sort(key=lambda item: (item.revision, item.component_revision_id), reverse=True)
            item = candidates[0]
            if arguments:
                for name, definition in item.parameters.items():
                    if name not in arguments and definition.required and definition.default is None:
                        raise PromptTemplateMissingParameterError(name, path)
            for name, definition in item.parameters.items():
                if definition.required and name not in arguments and definition.default is None:
                    raise PromptTemplateMissingParameterError(name, path)
            if item.positive_segments:
                # A fragment's multiple segments are concatenated in declared
                # order; segment categories are deliberately not inferred.
                return {
                    "revision_id": item.component_revision_id,
                    "template_source": " ".join(segment.template_source for segment in item.positive_segments),
                    "_arguments": dict(arguments),
                }
            return {"revision_id": item.component_revision_id, "template_source": item.template_source, "_arguments": dict(arguments)}
        if self.external_resolver is not None:
            if callable(self.external_resolver):
                return self.external_resolver(path, dict(arguments), state)
            if isinstance(self.external_resolver, Mapping) and path in self.external_resolver:
                return self.external_resolver[path]
        raise PromptTemplateFragmentOnlyError(f"unknown fragment: {path}")

    def _candidates(self, stage: PromptProgramStage, context: set[str], override: PromptStageOverride | None, fixed_revision_id: str | None = None, *, seed: int | None = None) -> tuple[PromptComponentRevision, ...]:
        prefix = override.namespace_prefixes if override else stage.default_namespace_prefixes
        fixed = fixed_revision_id or (override.component_revision_id if override and override.mode == "fixed" else None)
        rows = [item for item in self.components if not fixed or item.component_revision_id == fixed]
        selected: list[PromptComponentRevision] = []
        for item in rows:
            ok, _ = _component_is_eligible(item, role_id=stage.role_id, context=context, namespace_prefixes=prefix, fixed=bool(fixed))
            if ok:
                selected.append(item)
        selected.sort(key=lambda item: _deterministic_rank(item, seed=self.master_seed if seed is None else seed, path=f"candidate:{stage.stage_id}"))
        return tuple(selected)

    def _select_pose(self, stage: PromptProgramStage, context: set[str], request: PromptProgramSolveRequest) -> tuple[PromptComponentRevision, ...]:
        candidates = self._candidates(stage, context, request.stage_overrides.get(stage.stage_id), seed=request.master_seed)
        result: list[PromptComponentRevision] = []
        for candidate in candidates:
            metadata = candidate.metadata
            party = metadata.party_size if isinstance(metadata, PoseComponentMetadata) else None
            if party is None:
                continue
            if request.requested_party_size is not None and party != request.requested_party_size:
                continue
            if request.fixed_slot_count is not None and party < request.fixed_slot_count:
                continue
            if party > self.program_revision.max_party_size:
                continue
            result.append(candidate)
        return tuple(result)

    def solve(self, request: PromptProgramSolveRequest | None = None, **kwargs: Any) -> tuple[CompiledPromptProgramPlan, ...]:
        if request is None:
            request_values = {"master_seed": self.master_seed, "renderer_version": self.renderer_version, **kwargs}
            request = PromptProgramSolveRequest(**request_values)
        elif kwargs:
            request = request.model_copy(update=kwargs)
            if "renderer_version" not in kwargs and request.renderer_version == PROMPT_RENDERER_VERSION and self.renderer_version != PROMPT_RENDERER_VERSION:
                request = request.model_copy(update={"renderer_version": self.renderer_version})
        elif request.renderer_version == PROMPT_RENDERER_VERSION and self.renderer_version != PROMPT_RENDERER_VERSION:
            # A solver-level renderer version is the immutable default for a
            # request that did not explicitly opt into another version.  The
            # request model keeps the public default for wire compatibility.
            request = request.model_copy(update={"renderer_version": self.renderer_version})
        ordered = topological_program_stages(self.program_revision)
        if self.program_revision.program_kind == PROGRAM_KIND_DIRECT_COMPOSE:
            return self._solve_direct_compose(ordered, request)
        pose_stage = next((stage for stage in ordered if stage.provides_party_size), None)
        if pose_stage is None:
            raise PromptProgramSolveError("program has no party-size pose stage")
        base_context = set(request.context_labels) | {f"program:{self.program_revision.prompt_program_id}", f"program-revision:{self.program_revision.prompt_program_revision_id}"}
        pose_candidates = self._select_pose(pose_stage, base_context, request)
        if not pose_candidates:
            raise PromptProgramSolveError("no pose satisfies party-size constraints")
        plans: list[CompiledPromptProgramPlan] = []
        seen: set[str] = set()
        search_budget = [0]
        # Candidate decisions share one bounded budget.  A finite attempt limit
        # also prevents an impossible sample request from repeatedly
        # revisiting the same pose/candidate combination forever.
        attempt_limit = min(
            request.max_search_nodes,
            request.sample_count * max(4, len(pose_candidates)),
        )
        for ordinal in range(attempt_limit):
            if len(plans) >= request.sample_count:
                break
            pose = pose_candidates[ordinal % len(pose_candidates)]
            plan = self._solve_one(ordered, pose, request, ordinal, base_context, search_budget=search_budget)
            if plan is None:
                if search_budget[0] >= request.max_search_nodes:
                    raise PromptProgramSolveError(
                        "solver search budget exhausted",
                        detail={"code": "variation_program_search_budget_exhausted"},
                    )
                continue
            if plan.plan_checksum in seen:
                continue
            seen.add(plan.plan_checksum)
            plans.append(plan)
        if len(plans) < request.sample_count:
            raise PromptProgramSolveError("required stage has no compatible candidate", detail={"requested": request.sample_count, "actual": len(plans)})
        return tuple(plans)

    preview = solve
    generate = solve

    def _solve_direct_compose(
        self,
        ordered: Sequence[PromptProgramStage],
        request: PromptProgramSolveRequest,
    ) -> tuple[CompiledPromptProgramPlan, ...]:
        """Solve Direct Compose with explicit fixed/off selections only.

        Direct Compose intentionally does not use the Pose-first candidate
        search.  The requested party size controls foreach stages directly,
        and every selected revision is resolved by its immutable ID.  Missing
        overrides are equivalent to ``off``; a random override is an explicit
        contract error rather than an invitation to fill from the candidate
        pool.
        """

        party_size = request.requested_party_size or 1
        if party_size < 1 or party_size > min(self.program_revision.max_party_size, 3):
            raise PromptProgramSolveError(
                "direct compose party size is outside the supported range",
                detail={"code": "variation_direct_party_size_invalid", "requested_party_size": party_size},
            )

        # Validate override keys before solving so malformed scope cannot be
        # silently ignored (for example, a common-stage override carrying a
        # slot index).
        stage_by_id = {stage.stage_id: stage for stage in ordered}
        for key in request.stage_overrides:
            stage_id, separator, slot_text = key.partition(":")
            stage = stage_by_id.get(stage_id)
            if stage is None:
                raise PromptProgramSolveError(
                    "direct compose stage override is unknown",
                    detail={"code": "variation_direct_stage_override_invalid", "stage_id": stage_id},
                )
            if not separator:
                # Common-stage key; foreach keys are rejected in the pass
                # below so their slot requirement is explicit.
                continue
            if stage.kind != PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE:
                raise PromptProgramSolveError(
                    "direct compose scene stage override cannot specify slot",
                    detail={"code": "variation_direct_stage_override_scope_mismatch", "stage_id": stage_id},
                )
            try:
                slot_index = int(slot_text)
            except (TypeError, ValueError):
                raise PromptProgramSolveError(
                    "direct compose slot index is invalid",
                    detail={"code": "variation_direct_stage_override_invalid", "stage_id": stage_id},
                ) from None
            if slot_index < 0 or slot_index >= party_size:
                raise PromptProgramSolveError(
                    "direct compose slot index is outside requested party",
                    detail={"code": "variation_direct_stage_override_scope_mismatch", "stage_id": stage_id, "slot_index": slot_index},
                )

        # A key without a colon is valid only for non-foreach stages.  For
        # foreach stages, requiring explicit slot keys avoids accidentally
        # applying one immutable character revision to every slot.
        for stage_id, override in request.stage_overrides.items():
            stage = stage_by_id.get(stage_id)
            if stage is not None and stage.kind == PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE:
                raise PromptProgramSolveError(
                    "direct compose slot stage override requires slot index",
                    detail={"code": "variation_direct_stage_override_scope_mismatch", "stage_id": stage_id},
                )

        base_context = set(request.context_labels) | {
            f"program:{self.program_revision.prompt_program_id}",
            f"program-revision:{self.program_revision.prompt_program_revision_id}",
            f"party-size:{party_size}",
        }
        selected: dict[tuple[str, int | None], PromptComponentRevision] = {}
        members: list[PromptProgramMember] = []
        context = set(base_context)
        slot_selected: dict[int, dict[str, PromptComponentRevision]] = defaultdict(dict)
        pose_meta: PoseComponentMetadata | None = None

        def direct_failure(message: str, *, code: str, **detail: Any) -> None:
            payload = {"code": code, **detail}
            raise PromptProgramSolveError(message, detail=payload)

        def resolve_fixed(stage: PromptProgramStage, slot_index: int | None, override: PromptStageOverride) -> PromptComponentRevision:
            revision_id = override.component_revision_id
            if not revision_id:
                direct_failure(
                    "direct compose fixed stage override requires component revision",
                    code="variation_direct_fixed_component_missing",
                    stage_id=stage.stage_id,
                    slot_index=slot_index,
                )
            matches = [item for item in self.components if item.component_revision_id == revision_id]
            if len(matches) != 1:
                direct_failure(
                    "direct compose fixed component revision is missing or ambiguous",
                    code="variation_fixed_component_missing",
                    stage_id=stage.stage_id,
                    slot_index=slot_index,
                    component_revision_id=revision_id,
                )
            candidate = matches[0]
            if candidate.status != PromptComponentStatus.ACTIVE:
                direct_failure(
                    "direct compose fixed component revision is archived",
                    code="variation_fixed_component_archived",
                    stage_id=stage.stage_id,
                    slot_index=slot_index,
                    component_revision_id=revision_id,
                )
            ok, reason = _component_is_eligible(
                candidate,
                role_id=stage.role_id,
                context=context_for(stage, slot_index),
                namespace_prefixes=override.namespace_prefixes,
                fixed=False,
            )
            if not ok:
                direct_failure(
                    "direct compose fixed component is incompatible with the requested stage",
                    code="variation_fixed_component_scope_mismatch" if reason in {"role_mismatch", "component_not_selectable", "namespace_filter"} else "variation_fixed_component_incompatible",
                    stage_id=stage.stage_id,
                    slot_index=slot_index,
                    component_revision_id=revision_id,
                    reason=reason,
                )
            return candidate

        def context_for(stage: PromptProgramStage, slot_index: int | None) -> set[str]:
            result = set(context)
            result.update({f"role:{stage.role_id}"})
            if slot_index is not None:
                result.add(f"slot:{slot_index}")
                for prior in slot_selected.get(slot_index, {}).values():
                    result.update(prior.compatibility.provides)
            return result

        for stage in ordered:
            is_foreach = stage.kind == PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE
            slot_values: Iterable[int | None] = range(party_size) if is_foreach else (None,)
            for slot_index in slot_values:
                key = f"{stage.stage_id}:{slot_index}" if is_foreach else stage.stage_id
                override = request.stage_overrides.get(key)
                if override is None:
                    # Direct mode treats unmentioned stages as explicitly off.
                    continue
                if override.mode == "random":
                    direct_failure(
                        "random stage selection is not allowed for direct compose",
                        code="variation_direct_random_not_allowed",
                        stage_id=stage.stage_id,
                        slot_index=slot_index,
                    )
                if override.mode == "off":
                    if stage.required:
                        direct_failure(
                            "required direct compose stage cannot be disabled",
                            code="variation_direct_required_stage_off",
                            stage_id=stage.stage_id,
                            slot_index=slot_index,
                        )
                    continue

                candidate = resolve_fixed(stage, slot_index, override)
                metadata = candidate.metadata
                if stage.role_id == ROLE_POSE:
                    if not isinstance(metadata, PoseComponentMetadata):
                        direct_failure(
                            "direct compose pose metadata is invalid",
                            code="variation_fixed_pose_metadata_invalid",
                            component_revision_id=candidate.component_revision_id,
                        )
                    if metadata.party_size != party_size:
                        direct_failure(
                            "fixed Pose does not match requested party size",
                            code="variation_fixed_pose_party_size_mismatch",
                            requested_party_size=party_size,
                            pose_party_size=metadata.party_size,
                        )
                    pose_meta = metadata
                    selected[(stage.role_id, None)] = candidate
                    members.append(
                        PromptProgramMember(
                            stage_id=stage.stage_id,
                            role_id=stage.role_id,
                            slot_index=None,
                            component_id=candidate.component_id,
                            component_revision_id=candidate.component_revision_id,
                            namespace_path=candidate.namespace_path,
                            component_checksum=candidate.checksum,
                            locked=True,
                            score=candidate.base_weight * candidate.quality_score,
                        )
                    )
                    context.update(candidate.compatibility.provides)
                    context.update({f"role:{stage.role_id}", f"component:{candidate.component_id}", f"path:{candidate.namespace_path}"})
                    continue

                reqs = ()
                if pose_meta is not None and slot_index is not None:
                    reqs = tuple(item for item in pose_meta.slot_requirements if item.slot_index == slot_index)
                    if not self._passes_pose_requirements(candidate, reqs, context_for(stage, slot_index)):
                        direct_failure(
                            "fixed component does not satisfy Pose slot requirements",
                            code="variation_fixed_component_incompatible",
                            stage_id=stage.stage_id,
                            slot_index=slot_index,
                            component_revision_id=candidate.component_revision_id,
                        )
                    if stage.role_id == ROLE_OUTFIT:
                        state_requirements = tuple(item for item in pose_meta.wearable_state_requirements if item.slot_index == slot_index)
                        if not self._passes_wearable_requirements(candidate, state_requirements):
                            direct_failure(
                                "fixed outfit does not satisfy Pose wearable requirements",
                                code="variation_fixed_component_incompatible",
                                stage_id=stage.stage_id,
                                slot_index=slot_index,
                                component_revision_id=candidate.component_revision_id,
                            )

                if stage.role_id == ROLE_CHARACTER and slot_index is not None:
                    used_ids = {
                        prior.component_id
                        for values in slot_selected.values()
                        for role, prior in values.items()
                        if role == ROLE_CHARACTER
                    }
                    if candidate.component_id in used_ids and not (
                        isinstance(candidate.metadata, CharacterComponentMetadata) and candidate.metadata.allow_duplicate_in_scene
                    ):
                        direct_failure(
                            "duplicate Character is not allowed in a Direct Compose party",
                            code="variation_fixed_component_incompatible",
                            stage_id=stage.stage_id,
                            slot_index=slot_index,
                            component_revision_id=candidate.component_revision_id,
                        )

                selected[(stage.role_id, slot_index)] = candidate
                if slot_index is not None:
                    slot_selected[slot_index][stage.role_id] = candidate
                # Slot-local compatibility labels must not leak into another
                # party slot; common stages intentionally contribute to the
                # scene context for subsequent common stages.
                if slot_index is None:
                    context.update(candidate.compatibility.provides)
                    context.update({f"component:{candidate.component_id}", f"path:{candidate.namespace_path}"})
                members.append(
                    PromptProgramMember(
                        stage_id=stage.stage_id,
                        role_id=stage.role_id,
                        slot_index=slot_index,
                        component_id=candidate.component_id,
                        component_revision_id=candidate.component_revision_id,
                        namespace_path=candidate.namespace_path,
                        component_checksum=candidate.checksum,
                        locked=True,
                        score=candidate.base_weight * candidate.quality_score,
                    )
                )

        plan = self._compile_plan(
            ordered,
            selected,
            members,
            pose_meta,
            party_size,
            request,
            request.combination_ordinal,
            {},
        )
        # Direct Compose has no random search dimension.  A request for more
        # than one sample therefore reuses the exact same compiled plan rather
        # than introducing random fills or silently changing fixed refs.
        return tuple(plan for _ in range(request.sample_count))

    def _solve_one(
        self,
        ordered: Sequence[PromptProgramStage],
        pose: PromptComponentRevision,
        request: PromptProgramSolveRequest,
        ordinal: int,
        base_context: set[str],
        *,
        search_budget: list[int] | None = None,
    ) -> CompiledPromptProgramPlan | None:
        metadata = pose.metadata
        if not isinstance(metadata, PoseComponentMetadata):
            return None
        party_size = metadata.party_size
        scene_context = set(base_context) | {f"party-size:{party_size}"} | set(pose.compatibility.provides) | {f"role:{ROLE_POSE}", f"component:{pose.component_id}", f"path:{pose.namespace_path}"}
        pose_stage_id = next((item.stage_id for item in ordered if item.provides_party_size), "pose")
        selected: dict[tuple[str, int | None], PromptComponentRevision] = {("pose", None): pose, (pose_stage_id, None): pose}
        rejection: dict[str, int] = defaultdict(int)
        backtracking: list[PromptBacktrackingTrace] = []
        # ``solve`` shares this mutable counter across Pose alternatives so
        # max_search_nodes bounds the complete request.  Keeping a local
        # fallback preserves the private helper's useful standalone behavior.
        budget = search_budget if search_budget is not None else [0]
        stage_slots: list[tuple[PromptProgramStage, int | None]] = []
        for stage in ordered:
            if stage.stage_id == pose_stage_id:
                continue
            slots = range(party_size) if stage.kind == PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE else (None,)
            stage_slots.extend((stage, slot) for slot in slots)

        def context_for(stage: PromptProgramStage, slot: int | None) -> set[str]:
            result = set(scene_context) | {f"role:{stage.role_id}"}
            if slot is not None:
                result.add(f"slot:{slot}")
            for (selected_role, selected_slot), component in selected.items():
                if selected_role == ROLE_POSE:
                    continue
                if selected_slot is None or selected_slot == slot:
                    result.update(component.compatibility.provides)
                    if selected_slot is None:
                        result.update({f"role:{selected_role}", f"component:{component.component_id}", f"path:{component.namespace_path}"})
            return result

        def candidate_rows(stage: PromptProgramStage, slot: int | None, override: PromptStageOverride | None) -> tuple[PromptComponentRevision, ...]:
            slot_context = context_for(stage, slot)
            if override and override.mode == "off":
                return ()
            candidates = self._candidates(stage, slot_context, override, seed=request.master_seed)
            if stage.default_requires_labels:
                candidates = tuple(candidate for candidate in candidates if set(stage.default_requires_labels) <= slot_context)
            requirements = tuple(item for item in metadata.slot_requirements if item.slot_index == slot) if slot is not None else ()
            candidates = tuple(candidate for candidate in candidates if self._passes_pose_requirements(candidate, requirements, slot_context))
            if stage.role_id == ROLE_OUTFIT and slot is not None:
                state_requirements = tuple(item for item in metadata.wearable_state_requirements if item.slot_index == slot)
                candidates = tuple(candidate for candidate in candidates if self._passes_wearable_requirements(candidate, state_requirements))
            if stage.role_id == ROLE_CHARACTER:
                used_ids = {item.component_id for (role, _), item in selected.items() if role == ROLE_CHARACTER}
                candidates = tuple(
                    candidate
                    for candidate in candidates
                    if isinstance(candidate.metadata, CharacterComponentMetadata)
                    and (candidate.metadata.allow_duplicate_in_scene or candidate.component_id not in used_ids)
                )
            return candidates

        def search(index: int) -> bool:
            if index >= len(stage_slots):
                return True
            if budget[0] >= request.max_search_nodes:
                raise PromptProgramSolveError(
                    "solver search budget exhausted",
                    detail={"code": "variation_program_search_budget_exhausted"},
                )
            stage, slot = stage_slots[index]
            key = (stage.role_id, slot)
            override = request.stage_overrides.get(f"{stage.stage_id}:{slot}") or request.stage_overrides.get(stage.stage_id)
            locked = bool(override and override.mode == "fixed")
            if override and override.mode == "off":
                if stage.required:
                    rejection[stage.stage_id] += 1
                    return False
                return search(index + 1)

            candidates = candidate_rows(stage, slot, override)
            if not candidates:
                rejection[stage.stage_id] += 1
                if stage.required or locked:
                    return False
                # Optional stages may be omitted if no compatible candidate
                # remains; this branch is deterministic and is explored only
                # after all candidate choices fail.
                return search(index + 1)

            offset = (ordinal + (slot or 0)) % len(candidates)
            ordered_candidates = tuple(candidates[offset:]) + tuple(candidates[:offset])
            for attempt, candidate in enumerate(ordered_candidates, start=1):
                if budget[0] >= request.max_search_nodes:
                    raise PromptProgramSolveError(
                        "solver search budget exhausted",
                        detail={"code": "variation_program_search_budget_exhausted"},
                    )
                budget[0] += 1
                selected[key] = candidate
                if search(index + 1):
                    return True
                selected.pop(key, None)
                backtracking.append(
                    PromptBacktrackingTrace(
                        stage_id=stage.stage_id,
                        slot_index=slot,
                        attempt=attempt,
                        component_revision_id=candidate.component_revision_id,
                        reason="downstream_stage_incompatible",
                        locked=locked,
                    )
                )
            if not stage.required and not locked:
                return search(index + 1)
            return False

        if not search(0):
            return None

        members: list[PromptProgramMember] = []
        pose_override = request.stage_overrides.get(pose_stage_id) or request.stage_overrides.get("pose")
        members.append(
            PromptProgramMember(
                stage_id=pose_stage_id,
                role_id=ROLE_POSE,
                component_id=pose.component_id,
                component_revision_id=pose.component_revision_id,
                namespace_path=pose.namespace_path,
                component_checksum=pose.checksum,
                locked=bool(pose_override and pose_override.mode == "fixed"),
                score=pose.base_weight * pose.quality_score,
            )
        )
        for stage, slot in stage_slots:
            component = selected.get((stage.role_id, slot))
            if component is None:
                continue
            override = request.stage_overrides.get(f"{stage.stage_id}:{slot}") or request.stage_overrides.get(stage.stage_id)
            members.append(
                PromptProgramMember(
                    stage_id=stage.stage_id,
                    role_id=stage.role_id,
                    slot_index=slot,
                    component_id=component.component_id,
                    component_revision_id=component.component_revision_id,
                    namespace_path=component.namespace_path,
                    component_checksum=component.checksum,
                    locked=bool(override and override.mode == "fixed"),
                    score=component.base_weight * component.quality_score,
                )
            )
        plan = self._compile_plan(ordered, selected, members, metadata, party_size, request, ordinal, rejection, backtracking)
        return plan

    @staticmethod
    def _passes_pose_requirements(candidate: PromptComponentRevision, requirements: Sequence[PoseSlotRequirement], context: set[str]) -> bool:
        for requirement in requirements:
            labels = set(context) | set(candidate.compatibility.provides)
            if not set(requirement.requires_all_labels) <= labels:
                return False
            if requirement.requires_any_labels and not set(requirement.requires_any_labels).intersection(labels):
                return False
            if set(requirement.excludes_labels).intersection(labels):
                return False
        return True

    @staticmethod
    def _passes_wearable_requirements(candidate: PromptComponentRevision, requirements: Sequence[PoseWearableStateRequirement]) -> bool:
        if not requirements:
            return True
        if not isinstance(candidate.metadata, OutfitComponentMetadata):
            return False
        for requirement in requirements:
            wearable = candidate.metadata.wearables.get(requirement.wearable_slot)
            if wearable is None or requirement.state not in wearable.states:
                return False
        return True

    def _compile_plan(
        self,
        ordered: Sequence[PromptProgramStage],
        selected: Mapping[tuple[str, int | None], PromptComponentRevision],
        members: Sequence[PromptProgramMember],
        pose_meta: PoseComponentMetadata | None,
        party_size: int,
        request: PromptProgramSolveRequest,
        ordinal: int,
        rejection: Mapping[str, int],
        backtracking: Sequence[PromptBacktrackingTrace] = (),
        *,
        frame_index_override: int | None = None,
        materialize_frames: bool = True,
    ) -> CompiledPromptProgramPlan:
        schema_resolver = _schema_tag_nodes(self.schema_revision)
        fragment_revisions: dict[str, PromptComponentRevision] = {}
        contributions: list[RenderedPromptContribution] = []
        variable_traces: list[PromptVariableTrace] = []
        reference_traces: list[PromptReferenceTrace] = []
        choice_traces: list[PromptChoiceTrace] = []
        visibility_traces: list[PromptVisibilityTrace] = []
        common_atoms: list[RenderedPromptAtom] = []
        slot_atoms: dict[int, list[RenderedPromptAtom]] = defaultdict(list)
        common_negative_atoms: list[RenderedPromptAtom] = []
        slot_negative_atoms: dict[int, list[RenderedPromptAtom]] = defaultdict(list)
        program_variables: dict[str, str] = {}
        pose = next(
            (
                component
                for (role_id, slot_index), component in selected.items()
                if role_id == ROLE_POSE and slot_index is None
            ),
            None,
        )
        pose_stage_id = next((member.stage_id for member in members if member.role_id == ROLE_POSE and member.slot_index is None), "pose")
        frame_index = None
        frame_id: str | None = None
        frame_checksum: str | None = None
        frame_definition: PoseFrameDefinition | None = None
        if pose is not None and pose_meta is not None and pose_meta.frames:
            frame_index = (
                frame_index_override
                if frame_index_override is not None
                else int(hashlib.sha256(f"{request.master_seed}:frame:{ordinal}:{pose.component_revision_id}".encode()).hexdigest()[:8], 16) % len(pose_meta.frames)
            )
            if frame_index < 0 or frame_index >= len(pose_meta.frames):
                raise VariationProgramError("pose frame index is outside the source frame order")
            frame_definition = pose_meta.frames[frame_index]
            frame_id = frame_definition.frame_id.strip() or f"{pose.component_revision_id}:frame:{frame_index}"
            frame_checksum = _sha(frame_definition.model_dump(mode="json"))
        for member in members:
            component = selected.get((member.role_id, member.slot_index))
            if component is None:
                continue
            resolver = dict(schema_resolver)
            resolver.update({path: {"revision_id": item.component_revision_id, "template_source": item.positive_segments[0].template_source if item.positive_segments else item.template_source} for path, item in ((fragment.namespace_path, fragment) for fragment in self.components if fragment.component_kind == PromptComponentKind.FRAGMENT)})
            resolver.update(self.external_resolver if isinstance(self.external_resolver, Mapping) else {})
            labels = set(component.compatibility.provides) | {f"role:{member.role_id}"}
            component_variables = dict(program_variables)
            segment_results = [
                PromptEvaluationResult(rendered_text=segment.template_source) if segment.literal_tag else evaluate_prompt_template(
                    segment.template_source,
                    resolver=resolver,
                    master_seed=request.master_seed,
                    combination_ordinal=request.combination_ordinal + ordinal,
                    stage_id=member.stage_id,
                    slot_index=member.slot_index,
                    component_revision_id=component.component_revision_id,
                    labels=labels,
                    variables=component_variables,
                )
                for segment in component.positive_segments
            ]
            for result in segment_results:
                component_variables.update(result.variables)
            atoms = tuple(
                RenderedPromptAtom(
                    atom_key=f"{component.component_revision_id}:segment:{segment.segment_key}",
                    text=result.rendered_text,
                    category=segment.category,
                    weight=segment.weight,
                    literal_tag=segment.literal_tag,
                    component_id=component.component_id,
                    component_revision_id=component.component_revision_id,
                    component_checksum=component.checksum,
                    stage_id=member.stage_id,
                    slot_index=member.slot_index,
                    # Character/Outfit/Background component atoms are shared
                    # across every source Pose frame; the Pose component's
                    # own base atoms remain frame-local.
                    # The Pose revision's base component is shared across
                    # source frames; only explicit frame nodes below are
                    # frame-local.
                    frame_index=(
                        frame_index
                        if frame_index is not None
                        and (pose_meta is None or len(pose_meta.frames) < 2 or member.role_id == ROLE_POSE)
                        else None
                    ),
                    labels=tuple(sorted(labels)),
                )
                for segment, result in zip(component.positive_segments, segment_results)
                if result.rendered_text.strip()
            )
            # Outfit metadata is typed and therefore safe to compile without
            # guessing garment state or visibility from raw prompt text.
            if member.role_id == ROLE_OUTFIT and member.slot_index is not None and pose_meta is not None and isinstance(component.metadata, OutfitComponentMetadata):
                extra_atoms: list[RenderedPromptAtom] = []
                hidden_regions: set[str] = set()
                visibility = next((item for item in pose_meta.visibility if item.slot_index == member.slot_index), None)
                if visibility:
                    hidden_regions.update(visibility.out_of_frame_regions)
                state_by_wearable = {item.wearable_slot: item.state for item in pose_meta.wearable_state_requirements if item.slot_index == member.slot_index}
                for wearable_slot, wearable in component.metadata.wearables.items():
                    suppress_wearable = bool(wearable.regions and set(wearable.regions) <= hidden_regions)
                    nodes = list(wearable.nodes)
                    state_name = state_by_wearable.get(wearable_slot)
                    if state_name and state_name in wearable.states:
                        state = wearable.states[state_name]
                        nodes.extend(state.add_nodes)
                        suppressed_keys = set(state.suppress_atom_keys)
                    else:
                        suppressed_keys = set()
                    for node_index, node in enumerate(nodes):
                        text, category, key, weight = self._render_typed_node(node, schema_resolver)
                        atom_key = f"{component.component_revision_id}:{wearable_slot}:{key}"
                        suppressed = suppress_wearable or key in suppressed_keys or atom_key in suppressed_keys
                        extra_atoms.append(
                            RenderedPromptAtom(
                                atom_key=atom_key,
                                text=text,
                                category=category,
                                weight=weight,
                                component_id=component.component_id,
                                component_revision_id=component.component_revision_id,
                                component_checksum=component.checksum,
                                stage_id=member.stage_id,
                                slot_index=member.slot_index,
                                frame_index=(
                                    frame_index
                                    if frame_index is not None
                                    and (pose_meta is None or len(pose_meta.frames) < 2 or member.role_id == ROLE_POSE)
                                    else None
                                ),
                                labels=tuple(sorted(labels)),
                                suppressed=suppressed,
                            )
                        )
                        if suppressed and suppress_wearable:
                            visibility_traces.append(PromptVisibilityTrace(slot_index=member.slot_index, atom_key=atom_key, suppressed=True, reason="wearable_out_of_frame"))
                atoms = tuple((*atoms, *extra_atoms))
            if self.profile is not None and component.natural_text and component.natural_text.strip() and atoms:
                atoms = tuple(atom.model_copy(update={"natural_text": component.natural_text.strip()}) for atom in atoms)
            negative_result = evaluate_prompt_template(component.negative_template_source, resolver=resolver, master_seed=request.master_seed, combination_ordinal=request.combination_ordinal + ordinal, stage_id=member.stage_id, slot_index=member.slot_index, component_revision_id=component.component_revision_id, labels=labels, variables=component_variables) if component.negative_template_source else None
            negative_atoms: tuple[RenderedPromptAtom, ...] = ()
            if negative_result and negative_result.rendered_text.strip():
                negative_atoms = (
                    RenderedPromptAtom(
                        atom_key=f"{component.component_revision_id}:negative",
                        text=negative_result.rendered_text.strip(),
                        category="negative",
                        channel="negative",
                        component_id=component.component_id,
                        component_revision_id=component.component_revision_id,
                        component_checksum=component.checksum,
                        stage_id=member.stage_id,
                        slot_index=member.slot_index,
                        frame_index=(
                            frame_index
                            if frame_index is not None
                            and (pose_meta is None or len(pose_meta.frames) < 2 or member.role_id == ROLE_POSE)
                            else None
                        ),
                        labels=tuple(sorted(labels)),
                    ),
                )
            for result in segment_results:
                variable_traces.extend(result.variable_traces)
                reference_traces.extend(result.reference_traces)
                choice_traces.extend(result.choice_traces)
                for trace in result.reference_traces:
                    if trace.resolved_component_revision_id:
                        found = next((item for item in self.components if item.component_revision_id == trace.resolved_component_revision_id), None)
                        if found:
                            fragment_revisions[found.namespace_path] = found
            # Only explicit exports cross the component/stage boundary.
            for export_name, export in component.exports.items():
                export_result = evaluate_prompt_template(
                    export.expression,
                    resolver=resolver,
                    master_seed=request.master_seed,
                    combination_ordinal=request.combination_ordinal + ordinal,
                    stage_id=member.stage_id,
                    slot_index=member.slot_index,
                    component_revision_id=component.component_revision_id,
                    labels=labels,
                    variables=component_variables,
                )
                exported = export_result.rendered_text
                program_variables[str(export_name)] = exported
                program_variables[f"scene.{export_name}"] = exported
                if member.slot_index is not None:
                    program_variables[f"slot.{member.slot_index}.{member.stage_id}.{export_name}"] = exported
            contribution = RenderedPromptContribution(
                component_id=component.component_id,
                component_revision_id=component.component_revision_id,
                component_checksum=component.checksum,
                stage_id=member.stage_id,
                slot_index=member.slot_index,
                positive_atoms=atoms,
                negative_atoms=negative_atoms,
                negative_fragments=(negative_result.rendered_text,) if negative_result else (),
                provided_labels=tuple(sorted(labels)),
                variable_traces=tuple(sum((list(result.variable_traces) for result in segment_results), [])),
                reference_traces=tuple(sum((list(result.reference_traces) for result in segment_results), [])),
                choice_traces=tuple(sum((list(result.choice_traces) for result in segment_results), [])),
            )
            contributions.append(contribution)
            if member.slot_index is None:
                common_atoms.extend(atoms)
                common_negative_atoms.extend(negative_atoms)
            else:
                slot_atoms[member.slot_index].extend(atoms)
                slot_negative_atoms[member.slot_index].extend(negative_atoms)
        # Include pose frame/slot override atoms as typed contributions.
        if pose is not None and pose_meta is not None and frame_definition is not None and frame_index is not None:
            frame = frame_definition
            for node in frame.nodes:
                text, category, key, weight = self._render_typed_node(node, schema_resolver)
                if text:
                    common_atoms.append(RenderedPromptAtom(atom_key=key, text=text, category=category, weight=weight, component_id=pose.component_id, component_revision_id=pose.component_revision_id, component_checksum=pose.checksum, stage_id=pose_stage_id, frame_index=frame_index, labels=tuple(_labels(getattr(node, "labels", ()) or ()))))
            for node in frame.negative_nodes:
                text, category, key, weight = self._render_typed_node(node, schema_resolver)
                if text:
                    common_negative_atoms.append(
                        RenderedPromptAtom(
                            atom_key=f"{key}:negative",
                            text=text,
                            category=category,
                            weight=weight,
                            channel="negative",
                            component_id=pose.component_id,
                            component_revision_id=pose.component_revision_id,
                            component_checksum=pose.checksum,
                            stage_id=pose_stage_id,
                            frame_index=frame_index,
                            labels=tuple(_labels(getattr(node, "labels", ()) or ())),
                        )
                    )
            for override in frame.slot_overrides:
                if override.slot_index >= party_size:
                    continue
                for node in override.nodes:
                    text, category, key, weight = self._render_typed_node(node, schema_resolver)
                    if text:
                        slot_atoms[override.slot_index].append(RenderedPromptAtom(atom_key=key, text=text, category=category, weight=weight, component_id=pose.component_id, component_revision_id=pose.component_revision_id, component_checksum=pose.checksum, stage_id=pose_stage_id, slot_index=override.slot_index, frame_index=frame_index, labels=tuple(_labels(getattr(node, "labels", ()) or ()))))
                for node in override.negative_nodes:
                    text, category, key, weight = self._render_typed_node(node, schema_resolver)
                    if text:
                        slot_negative_atoms[override.slot_index].append(
                            RenderedPromptAtom(
                                atom_key=f"{key}:negative",
                                text=text,
                                category=category,
                                weight=weight,
                                channel="negative",
                                component_id=pose.component_id,
                                component_revision_id=pose.component_revision_id,
                                component_checksum=pose.checksum,
                                stage_id=pose_stage_id,
                                slot_index=override.slot_index,
                                frame_index=frame_index,
                                labels=tuple(_labels(getattr(node, "labels", ()) or ())),
                            )
                        )

        # Pose slot overrides are typed contributions and participate in the
        # same rule pass as component atoms.
        for override in (pose_meta.slot_overrides if pose_meta is not None else ()):
            if override.slot_index >= party_size:
                continue
            for node in override.nodes:
                text, category, key, weight = self._render_typed_node(node, schema_resolver)
                if text:
                    slot_atoms[override.slot_index].append(RenderedPromptAtom(atom_key=key, text=text, category=category, weight=weight, component_id=pose.component_id if pose else "", component_revision_id=pose.component_revision_id if pose else "", component_checksum=pose.checksum if pose else "", stage_id=pose_stage_id, slot_index=override.slot_index, frame_index=frame_index, labels=tuple(_labels(getattr(node, "labels", ()) or ()))))
            for node in override.negative_nodes:
                text, category, key, weight = self._render_typed_node(node, schema_resolver)
                if text:
                    slot_negative_atoms[override.slot_index].append(
                        RenderedPromptAtom(
                            atom_key=f"{key}:negative",
                            text=text,
                            category=category,
                            weight=weight,
                            channel="negative",
                            component_id=pose.component_id if pose else "",
                            component_revision_id=pose.component_revision_id if pose else "",
                            component_checksum=pose.checksum if pose else "",
                            stage_id=pose_stage_id,
                            slot_index=override.slot_index,
                            frame_index=frame_index,
                            labels=tuple(_labels(getattr(node, "labels", ()) or ())),
                        )
                    )

        # Apply schema-owned typed transform rules after all component and
        # frame contributions are materialized.  Rules are evaluated by
        # descending priority and rule ID, which gives equal-priority rules a
        # stable tie-break across database orderings.
        rule_specs: list[tuple[int, str, str, set[str], set[str], set[str], tuple[Any, ...], set[str], tuple[Any, ...], set[str], str]] = []
        for raw_rule in getattr(self.schema_revision, "transform_rules", ()) or ():
            if isinstance(raw_rule, Mapping):
                priority = int(raw_rule.get("priority", 0) or 0)
                rule_id = str(raw_rule.get("rule_id", "rule"))
                scope_value = raw_rule.get("scope", "scene")
                scope = str(getattr(scope_value, "value", scope_value)).strip().casefold().replace("-", "_")
                scope = "each_slot" if scope in {"slot", "per_slot", "eachslot"} else "scene" if scope in {"global", "common"} else scope
                when_all = set(_labels(raw_rule.get("when_all_labels", raw_rule.get("when_all_tag_ids", ())) or ()))
                when_any = set(_labels(raw_rule.get("when_any_labels", raw_rule.get("when_any_tag_ids", ())) or ()))
                when_none = set(_labels(raw_rule.get("when_none_labels", raw_rule.get("when_none_tag_ids", ())) or ()))
                add = tuple(raw_rule.get("add_atoms", raw_rule.get("add_nodes", ())) or ())
                suppress = set(raw_rule.get("suppress_atom_keys", raw_rule.get("suppress_tag_ids", ())) or ())
                add_negative = tuple(raw_rule.get("add_negative_atoms", raw_rule.get("add_negative_nodes", ())) or ())
                suppress_negative = set(raw_rule.get("suppress_negative_atom_keys", raw_rule.get("suppress_negative_tag_ids", ())) or ())
                reason = str(raw_rule.get("reason", "typed transform rule"))
            else:
                priority = int(getattr(raw_rule, "priority", 0) or 0)
                rule_id = str(getattr(raw_rule, "rule_id", "rule"))
                scope_value = getattr(raw_rule, "scope", "scene")
                scope = str(getattr(scope_value, "value", scope_value)).strip().casefold().replace("-", "_")
                scope = "each_slot" if scope in {"slot", "per_slot", "eachslot"} else "scene" if scope in {"global", "common"} else scope
                when_all = set(_labels(getattr(raw_rule, "when_all_labels", ()) or ()))
                when_any = set(_labels(getattr(raw_rule, "when_any_labels", ()) or ()))
                when_none = set(_labels(getattr(raw_rule, "when_none_labels", ()) or ()))
                add = tuple(getattr(raw_rule, "add_atoms", ()) or ())
                suppress = set(getattr(raw_rule, "suppress_atom_keys", ()) or ())
                add_negative = tuple(getattr(raw_rule, "add_negative_atoms", ()) or ())
                suppress_negative = set(getattr(raw_rule, "suppress_negative_atom_keys", ()) or ())
                reason = str(getattr(raw_rule, "reason", "typed transform rule"))
            rule_specs.append((priority, rule_id, scope, when_all, when_any, when_none, add, suppress, add_negative, suppress_negative, reason))
        rule_specs.sort(key=lambda item: (-item[0], item[1]))
        fired_rules: list[FiredPromptRule] = []

        scene_labels: set[str] = set(request.context_labels) | {
            f"program:{self.program_revision.prompt_program_id}",
            f"program-revision:{self.program_revision.prompt_program_revision_id}",
            f"party-size:{party_size}",
        }

        def node_labels(nodes: Sequence[Any]) -> set[str]:
            result: set[str] = set()
            for node in nodes:
                result.update(_labels(getattr(node, "labels", ()) or ()))
            return result

        for item in selected.values():
            scene_labels.update(item.compatibility.provides)
        if pose_meta is not None:
            scene_labels.update(node_labels(frame_definition.nodes if frame_definition is not None else ()))
            scene_labels.update(node_labels(frame_definition.negative_nodes if frame_definition is not None else ()))
        # Per-slot conditions inherit request/Pose/common-stage labels and the
        # current slot's labels.  They must not inherit labels supplied only by
        # a different slot, while scene conditions may inspect the aggregate
        # scene snapshot above.
        slot_base_labels = set(request.context_labels) | {
            f"program:{self.program_revision.prompt_program_id}",
            f"program-revision:{self.program_revision.prompt_program_revision_id}",
            f"party-size:{party_size}",
        }
        for (role, selected_slot), item in selected.items():
            if selected_slot is None:
                slot_base_labels.update(item.compatibility.provides)
        if pose_meta is not None:
            slot_base_labels.update(node_labels(frame_definition.nodes if frame_definition is not None else ()))
            slot_base_labels.update(node_labels(frame_definition.negative_nodes if frame_definition is not None else ()))

        def rule_matches(rule: tuple[Any, ...], labels: set[str]) -> bool:
            _priority, _rule_id, _scope, when_all, when_any, when_none, *_rest = rule
            return bool(
                (not when_all or when_all <= labels)
                and (not when_any or bool(when_any & labels))
                and not (when_none & labels)
            )

        def typed_rule_node(node: Any) -> PromptInlineAtomNode | PromptSchemaTagNode:
            if isinstance(node, (PromptInlineAtomNode, PromptSchemaTagNode)):
                return node
            if isinstance(node, Mapping):
                kind = str(node.get("kind", "atom"))
                if kind == "schema_tag" or "tag_id" in node:
                    return PromptSchemaTagNode.model_validate(node)
                return PromptInlineAtomNode.model_validate(node)
            raise VariationProgramError("typed transform atom is invalid")

        def add_rule_atoms(
            target: list[RenderedPromptAtom],
            nodes: Sequence[Any],
            *,
            rule_id: str,
            slot_index: int | None,
            channel: Literal["positive", "negative"],
        ) -> tuple[str, ...]:
            keys: list[str] = []
            for node in nodes:
                typed = typed_rule_node(node)
                text, category, key, weight = self._render_typed_node(typed, schema_resolver)
                if not text:
                    continue
                atom_key = f"rule:{rule_id}:{key}"
                keys.append(atom_key)
                target.append(
                    RenderedPromptAtom(
                        atom_key=atom_key,
                        text=text,
                        category=category,
                        weight=weight,
                        channel=channel,
                        stage_id="rule",
                        slot_index=slot_index,
                        frame_index=frame_index,
                        rule_id=rule_id,
                        labels=tuple(_labels(getattr(typed, "labels", ()) or ())),
                    )
                )
            return tuple(keys)

        def matches_atom(atom: RenderedPromptAtom, keys: set[str]) -> bool:
            if not keys:
                return False
            full_key = atom.atom_key
            unsuffixed = full_key.removesuffix(":negative")
            candidates = {
                full_key,
                unsuffixed,
                full_key.rsplit(":", 1)[-1],
                unsuffixed.rsplit(":", 1)[-1],
            }
            return bool(candidates & keys)

        def apply_rules(
            target: list[RenderedPromptAtom],
            negative_target: list[RenderedPromptAtom],
            *,
            labels: set[str],
            slot_index: int | None,
        ) -> None:
            for rule in rule_specs:
                priority, rule_id, scope, _when_all, _when_any, _when_none, add_nodes, suppress, add_negative, suppress_negative, reason = rule
                expected_scope = "each_slot" if slot_index is not None else "scene"
                if scope not in {expected_scope, "slot" if slot_index is not None else "scene"} or not rule_matches(rule, labels):
                    continue
                added = add_rule_atoms(target, add_nodes, rule_id=rule_id, slot_index=slot_index, channel="positive")
                added_negative = add_rule_atoms(negative_target, add_negative, rule_id=rule_id, slot_index=slot_index, channel="negative")
                suppressed_keys: list[str] = []
                for index, atom in enumerate(tuple(target)):
                    if matches_atom(atom, suppress) and not atom.suppressed:
                        target[index] = atom.model_copy(update={"suppressed": True, "rule_id": rule_id})
                        suppressed_keys.append(atom.atom_key)
                        visibility_traces.append(PromptVisibilityTrace(slot_index=slot_index if slot_index is not None else -1, atom_key=atom.atom_key, suppressed=True, reason=reason or rule_id, rule_id=rule_id, priority=priority))
                for index, atom in enumerate(tuple(negative_target)):
                    if matches_atom(atom, suppress_negative) and not atom.suppressed:
                        negative_target[index] = atom.model_copy(update={"suppressed": True, "rule_id": rule_id})
                        suppressed_keys.append(atom.atom_key)
                        visibility_traces.append(PromptVisibilityTrace(slot_index=slot_index if slot_index is not None else -1, atom_key=atom.atom_key, suppressed=True, reason=reason or rule_id, rule_id=rule_id, priority=priority))
                action = "add_and_suppress" if (added or added_negative) and suppressed_keys else "add" if (added or added_negative) else "suppress" if suppressed_keys else "match"
                fired_rules.append(FiredPromptRule(rule_id=rule_id, scope=scope, reason=reason, priority=priority, slot_index=slot_index, action=action, atom_keys=tuple((*added, *added_negative, *suppressed_keys)), condition_labels=tuple(sorted(labels))))

        apply_rules(common_atoms, common_negative_atoms, labels=scene_labels, slot_index=None)
        for slot in range(party_size):
            slot_labels = set(slot_base_labels) | {f"slot:{slot}"}
            for (role, selected_slot), item in selected.items():
                if selected_slot == slot:
                    slot_labels.update(item.compatibility.provides)
            for pose_override in (pose_meta.slot_overrides if pose_meta is not None else ()):
                if pose_override.slot_index == slot:
                    slot_labels.update(pose_override.provides_labels)
                    slot_labels.update(node_labels(pose_override.nodes))
                    slot_labels.update(node_labels(pose_override.negative_nodes))
            if pose_meta is not None and frame_index is not None and pose_meta.frames:
                for pose_override in pose_meta.frames[frame_index].slot_overrides:
                    if pose_override.slot_index == slot:
                        slot_labels.update(pose_override.provides_labels)
                        slot_labels.update(node_labels(pose_override.nodes))
                        slot_labels.update(node_labels(pose_override.negative_nodes))
            apply_rules(slot_atoms[slot], slot_negative_atoms[slot], labels=slot_labels, slot_index=slot)
        renderer_target = normalize_prompt_renderer_target(request.renderer_target or self.renderer_target)
        renderer_version = request.renderer_version or self.renderer_version
        category_index = {category: index for index, category in enumerate(self.schema_revision.category_order)}
        all_atoms = [*common_atoms, *(atom for values in slot_atoms.values() for atom in values)]
        for atom in all_atoms:
            if atom.category not in category_index:
                raise VariationProgramError("unknown prompt category", detail={"code": "variation_prompt_category_unknown", "category": atom.category})
        for atom in [*common_negative_atoms, *(atom for values in slot_negative_atoms.values() for atom in values)]:
            if atom.category not in category_index:
                raise VariationProgramError("unknown prompt category", detail={"code": "variation_prompt_category_unknown", "category": atom.category})
        def atom_sort(atom: RenderedPromptAtom) -> tuple[Any, ...]:
            stage_order = next((stage.render_order for stage in ordered if stage.stage_id == atom.stage_id), 0)
            if self.program_revision.program_kind == PROGRAM_KIND_DIRECT_COMPOSE:
                # Direct Compose exposes an explicit stage sequence; preserve
                # that sequence for common-role output instead of allowing an
                # arbitrary schema category order to move Situation or
                # Composition ahead of/behind their declared render order.
                return (stage_order, atom.slot_index if atom.slot_index is not None else -1, category_index.get(atom.category, 10_000), atom.atom_key)
            return (category_index.get(atom.category, 10_000), stage_order, atom.slot_index if atom.slot_index is not None else -1, atom.atom_key)
        common_atoms.sort(key=atom_sort)
        for values in slot_atoms.values():
            values.sort(key=atom_sort)
        common_negative_atoms.sort(key=atom_sort)
        for values in slot_negative_atoms.values():
            values.sort(key=atom_sort)
        def slot_placement(slot_index: int) -> PromptCharacterPlacement | None:
            if pose_meta is None:
                return PromptCharacterPlacement.fallback(slot_index, party_size) if party_size in {1, 2, 3} else None
            if frame_index is not None and pose_meta.frames:
                frame_override = next((item for item in pose_meta.frames[frame_index].slot_overrides if item.slot_index == slot_index and item.placement is not None), None)
                if frame_override is not None:
                    return frame_override.placement
                frame_declared = next((item for item in pose_meta.frames[frame_index].slot_placements if item.slot_index == slot_index), None)
                if frame_declared is not None:
                    return frame_declared.placement
            top_override = next((item for item in pose_meta.slot_overrides if item.slot_index == slot_index and item.placement is not None), None)
            if top_override is not None:
                return top_override.placement
            declared = next((item for item in pose_meta.slot_placements if item.slot_index == slot_index), None)
            if declared is not None:
                return declared.placement
            return PromptCharacterPlacement.fallback(slot_index, party_size) if party_size in {1, 2, 3} else None

        common_section = CompiledPromptSection(
            scope="common",
            renderer_target=renderer_target,
            renderer_version=renderer_version,
            positive_atoms=tuple(common_atoms),
            negative_atoms=tuple(common_negative_atoms),
        )
        slot_sections = tuple(
            CompiledPromptSection(
                scope="slot",
                slot_index=index,
                placement=slot_placement(index),
                renderer_target=renderer_target,
                renderer_version=renderer_version,
                positive_atoms=tuple(slot_atoms[index]),
                negative_atoms=tuple(slot_negative_atoms[index]),
            )
            for index in range(party_size)
        )
        structured = CompiledPromptStructure(
            common=common_section,
            slots=slot_sections,
            renderer_target=renderer_target,
            renderer_version=renderer_version,
        )
        common_prompt = common_section.positive_prompt(target=renderer_target, version=renderer_version, profile=self.profile)
        slot_prompts = tuple(section.positive_prompt(target=renderer_target, version=renderer_version, profile=self.profile) for section in slot_sections)
        common_negative_prompt = common_section.negative_prompt(target=renderer_target, version=renderer_version, profile=self.profile)
        slot_negative_prompts = tuple(section.negative_prompt(target=renderer_target, version=renderer_version, profile=self.profile) for section in slot_sections)
        flat_positive = ", ".join(item for item in (common_prompt, *slot_prompts) if item)
        flat_negative = ", ".join(item for item in (common_negative_prompt, *slot_negative_prompts) if item)
        pinned = tuple(PinnedPromptFragment(namespace_path=path, component_id=item.component_id, component_revision_id=item.component_revision_id, checksum=item.checksum) for path, item in sorted(fragment_revisions.items()))
        compiled_plan = CompiledPromptProgramPlan(
            program_revision_id=self.program_revision.prompt_program_revision_id,
            program_checksum=self.program_revision.checksum,
            prompt_schema_revision_id=self.schema_revision.prompt_schema_revision_id,
            prompt_schema_checksum=self.schema_revision.checksum,
            party_size=party_size,
            pose_frame_index=frame_index,
            pose_frame_id=frame_id,
            pose_frame_checksum=frame_checksum,
            structured=structured,
            renderer_target=renderer_target,
            renderer_version=renderer_version,
            placements=tuple(section.placement for section in slot_sections),
            members=tuple(members),
            shared_revision_pins=tuple(
                member
                for member in members
                if member.role_id in {ROLE_CHARACTER, ROLE_OUTFIT, ROLE_BACKGROUND}
            ),
            pinned_fragment_revisions=pinned,
            common_prompt=common_prompt,
            slot_prompts=slot_prompts,
            common_negative_prompt=common_negative_prompt,
            slot_negative_prompts=slot_negative_prompts,
            flat_positive_prompt=flat_positive,
            flat_negative_prompt=flat_negative,
            variable_traces=tuple(variable_traces),
            reference_traces=tuple(reference_traces),
            choice_traces=tuple(choice_traces),
            fired_rules=tuple(fired_rules),
            visibility_traces=tuple(visibility_traces),
            backtracking_traces=tuple(backtracking),
            contributions=tuple(contributions),
            rejection_summary=dict(rejection),
        )
        if materialize_frames and pose is not None and pose_meta is not None and len(pose_meta.frames) >= 2:
            frame_plans = tuple(
                self._compile_plan(
                    ordered,
                    selected,
                    members,
                    pose_meta,
                    party_size,
                    request,
                    ordinal,
                    rejection,
                    backtracking,
                    frame_index_override=source_index,
                    materialize_frames=False,
                )
                for source_index in range(len(pose_meta.frames))
            )
            frames: list[CompiledPromptFrame] = []
            for source_index, frame_plan in enumerate(frame_plans):
                structured_plan = frame_plan.structured
                if structured_plan is None:
                    raise VariationProgramError("multi-frame Pose plan is missing structured semantics")
                # Keep only frame-local typed atoms in the frame projection.
                # Shared Character/Outfit/Background atoms remain in the
                # immutable plan and shared revision pins; copying them into
                # every frame would flatten shared authority into Sequence
                # display text.
                common_positive_atoms = tuple(
                    atom for atom in structured_plan.common.positive_atoms
                    if atom.frame_index == source_index
                )
                common_negative_atoms = tuple(
                    atom for atom in structured_plan.common.negative_atoms
                    if atom.frame_index == source_index
                )
                frame_slots = tuple(
                    CompiledPromptFrameSlot(
                        slot_index=slot_index,
                        placement=section.placement,
                        positive_atoms=tuple(
                            atom for atom in section.positive_atoms
                            if atom.frame_index == source_index
                        ),
                        negative_atoms=tuple(
                            atom for atom in section.negative_atoms
                            if atom.frame_index == source_index
                        ),
                        positive_prompt=section.model_copy(update={"positive_atoms": tuple(atom for atom in section.positive_atoms if atom.frame_index == source_index)}).positive_prompt(profile=self.profile),
                        negative_prompt=section.model_copy(update={"negative_atoms": tuple(atom for atom in section.negative_atoms if atom.frame_index == source_index)}).negative_prompt(profile=self.profile),
                    )
                    for slot_index, section in enumerate(structured_plan.slots)
                )
                definition = pose_meta.frames[source_index]
                frames.append(
                    CompiledPromptFrame(
                        frame_index=source_index,
                        source_order=source_index + 1,
                        frame_id=frame_plan.pose_frame_id or f"{pose.component_revision_id}:frame:{source_index}",
                        pose_frame_checksum=frame_plan.pose_frame_checksum or "",
                        structured=structured_plan,
                        common_positive_atoms=common_positive_atoms,
                        common_negative_atoms=common_negative_atoms,
                        common_positive_prompt=structured_plan.common.model_copy(update={"positive_atoms": common_positive_atoms}).positive_prompt(profile=self.profile),
                        common_negative_prompt=structured_plan.common.model_copy(update={"negative_atoms": common_negative_atoms}).negative_prompt(profile=self.profile),
                        slot_overrides=frame_slots,
                        placements=tuple(section.placement for section in structured_plan.slots),
                        shared_revision_pins=tuple(
                            member
                            for member in frame_plan.members
                            if member.role_id in {ROLE_CHARACTER, ROLE_OUTFIT, ROLE_BACKGROUND}
                        ),
                        fired_rules=frame_plan.fired_rules,
                        visibility_traces=frame_plan.visibility_traces,
                        backtracking_traces=frame_plan.backtracking_traces,
                    )
                )
                # Keep this local assertion close to materialization: a
                # malformed source frame must never be silently re-ordered.
                if definition.frame_id and frames[-1].frame_id != definition.frame_id:
                    raise VariationProgramError("pose frame identity changed during materialization")
            compiled_plan = compiled_plan.model_copy(update={"frames": tuple(frames)})
            compiled_plan = compiled_plan.model_copy(
                update={
                    "plan_checksum": _sha(
                        compiled_plan.model_dump(mode="json", exclude={"plan_checksum"})
                    )
                }
            )
        return compiled_plan

    @staticmethod
    def _render_typed_node(node: PromptInlineAtomNode | PromptSchemaTagNode, schema: Mapping[str, str]) -> tuple[str, str, str, float]:
        if isinstance(node, PromptInlineAtomNode):
            return (node.text_template if node.emits_text else "", node.category, node.atom_key, node.weight)
        tag = next((key for key in schema if key == f"schema:{node.tag_id}"), None)
        if tag is None:
            raise VariationProgramError(f"unknown schema tag: {node.tag_id}")
        value = schema[tag]
        if isinstance(value, Mapping):
            return (str(value.get("text", "")), str(value.get("category", "default")), f"schema:{node.tag_id}", node.weight)
        return (str(value), "default", f"schema:{node.tag_id}", node.weight)

    @staticmethod
    def _render_atom(atom: RenderedPromptAtom, *, target: str = "plain", version: str = PROMPT_RENDERER_VERSION) -> str:
        return render_typed_prompt_atom(atom, target=target, version=version)


def solve_prompt_program(*, program_revision: PromptProgramRevision, schema_revision: PromptSchemaRevision, components: Iterable[PromptComponentRevision], request: PromptProgramSolveRequest | None = None, **kwargs: Any) -> tuple[CompiledPromptProgramPlan, ...]:
    return PromptProgramSolver(program_revision=program_revision, schema_revision=schema_revision, components=components).solve(request, **kwargs)


def compile_prompt_program(*, program_revision: PromptProgramRevision, schema_revision: PromptSchemaRevision, components: Iterable[PromptComponentRevision], request: PromptProgramSolveRequest | None = None, **kwargs: Any) -> tuple[CompiledPromptProgramPlan, ...]:
    return solve_prompt_program(program_revision=program_revision, schema_revision=schema_revision, components=components, request=request, **kwargs)


def evaluate_generic_prompt_program(
    template_source: str,
    *,
    fragments: Iterable[PromptComponentRevision] = (),
    master_seed: int = 0,
    combination_ordinal: int = 0,
    variables: Mapping[str, Any] | None = None,
    parameters: Mapping[str, Any] | None = None,
) -> Any:
    """Evaluate a generic template against immutable DB-backed fragments."""

    resolver: dict[str, dict[str, Any]] = {}
    for fragment in fragments:
        if getattr(fragment, "component_kind", PromptComponentKind.FRAGMENT) != PromptComponentKind.FRAGMENT:
            continue
        path = getattr(fragment, "namespace_path", "")
        if not path:
            continue
        segments = getattr(fragment, "positive_segments", ()) or ()
        source = " ".join(getattr(segment, "template_source", "") for segment in segments) or getattr(fragment, "template_source", "")
        resolver[path] = {"revision_id": getattr(fragment, "component_revision_id", ""), "template_source": source}
    return evaluate_prompt_template(
        template_source,
        resolver=resolver,
        master_seed=master_seed,
        combination_ordinal=combination_ordinal,
        variables=variables,
        parameters=parameters,
    )


# Short aliases used by API/importer integrations.
PromptComponentRevisionInputModel = PromptComponentRevisionInput
PromptProgramRevisionInputModel = PromptProgramRevisionInput
PromptSchemaRevisionInputModel = PromptSchemaRevisionInput
PromptSolver = PromptProgramSolver
ComponentKind = PromptComponentKind


__all__ = [
    "BUILTIN_REQUIRED_ROLES",
    "BUILTIN_ROLE_ORDER",
    "PROMPT_RENDERER_VERSION",
    "CompiledPromptFrame",
    "CompiledPromptFrameSlot",
    "CompiledPromptSection",
    "CompiledPromptStructure",
    "CompiledPromptProgramPlan",
    "CharacterComponentMetadata",
    "ComponentKind",
    "GenericComponentMetadata",
    "OutfitComponentMetadata",
    "PoseSlotPlacement",
    "PromptCharacterCenter",
    "PromptCharacterPlacement",
    "PromptCharacterRegion",
    "PROGRAM_KIND_DIRECT_COMPOSE",
    "DIRECT_COMPOSE_PROGRAM_ID",
    "DIRECT_COMPOSE_PROGRAM_REVISION_ID",
    "DEFAULT_PROMPT_SCHEMA_ID",
    "DEFAULT_PROMPT_SCHEMA_REVISION_ID",
    "PinnedPromptFragment",
    "PoseComponentMetadata",
    "PoseFrameDefinition",
    "PoseSlotOverride",
    "PoseSlotRequirement",
    "PoseSlotVisibility",
    "PoseWearableStateRequirement",
    "PromptCompatibility",
    "PromptComponent",
    "PromptComponentKind",
    "PromptComponentRevision",
    "PromptComponentRevisionInput",
    "PromptComponentRevisionInputModel",
    "PromptComponentStatus",
    "PromptExportDefinition",
    "PromptInlineAtomNode",
    "PromptParameterDefinition",
    "PromptFragmentProvenance",
    "PromptProgram",
    "PromptProgramMember",
    "PromptProgramMemberView",
    "PromptProgramCombinationView",
    "PromptProgramPreviewRequest",
    "PromptProgramPreviewView",
    "PromptProgramRevision",
    "PromptProgramRevisionInput",
    "PromptProgramRevisionInputModel",
    "PromptProgramSolveError",
    "PromptProgramSolveRequest",
    "PromptProgramSolver",
    "PromptProgramStage",
    "PromptProgramStageKind",
    "PromptBacktrackingTrace",
    "PromptRuleScope",
    "PromptSchema",
    "PromptSchemaRevision",
    "PromptSchemaRevisionInput",
    "PromptSchemaRevisionInputModel",
    "PromptSchemaStatus",
    "PromptSchemaTagDefinition",
    "PromptStageOverride",
    "PromptStageSelectionOverride",
    "PromptTagTransformRule",
    "PromptTemplateSegmentInput",
    "PromptVariableTrace",
    "PromptVisibilityTrace",
    "FiredPromptRule",
    "REQUESTED_PARTY_SIZE_SOURCE",
    "RenderedPromptAtom",
    "RenderedPromptContribution",
    "VariationProgramError",
    "WearableDefinition",
    "WearableStateDefinition",
    "builtin_character_scene_collection_program_input",
    "builtin_character_scene_collection_program_revision",
    "builtin_character_scene_program_input",
    "builtin_character_scene_program_revision",
    "builtin_direct_compose_program_input",
    "builtin_direct_compose_program_revision",
    "builtin_prompt_schema_input",
    "builtin_prompt_schema_revision",
    "builtin_default_prompt_schema_input",
    "builtin_default_prompt_schema_revision",
    "canonical_compiled_prompt_frame_projection",
    "canonical_compiled_prompt_frame_slot_projection",
    "canonical_compiled_prompt_program_plan_projection",
    "canonical_prompt_program_member_projection",
    "compile_prompt_program",
    "compute_prompt_component_revision_checksum",
    "evaluate_generic_prompt_program",
    "normalize_prompt_renderer_target",
    "rewrite_prompt_emphasis",
    "render_typed_prompt_atom",
    "normalize_label",
    "normalize_namespace_path",
    "normalize_role_id",
    "render_typed_prompt_atoms",
    "ROLE_COMPOSITION",
    "ROLE_SITUATION",
    "solve_prompt_program",
    "topological_program_stages",
]
