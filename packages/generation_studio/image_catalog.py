"""Server-owned catalog for ordinary image generation.

The catalog is deliberately separate from the provider and workflow layers.
It exposes stable opaque identifiers to a browser while retaining the
provider's concrete model/checkpoint enum only in this process.  Catalog
entries are data-driven: adding a future family registers descriptors rather
than adding a family-name branch to an API handler.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from .anima_reference import (
    ANYTEST_ID,
    INPAINT_ID,
    default_reference_patch,
    inspect_reference,
    reference_options,
)
from .anima_reference import V2_MODE, inspect_reference_v2
from .anima_role_ref_kv import ROLE_REF_KV_MODES, inspect_role_ref_kv
from .snapref import SNAPREF_ADAPTER_ID, SNAPREF_MODE, V2S_MODE as SNAPREF_V2S_MODE, V2S_MODES as SNAPREF_V2S_MODES, inspect_snapref, inspect_snapref_v2s
from .comfy import (
    ComfyCapabilities,
    comfy_checkpoint_name_for_model,
    comfy_checkpoint_options,
    comfy_lora_options,
    comfy_sampler_options,
    comfy_scheduler_options,
)
from .ph3_image_profiles import (
    PH3_IMAGE_WORKFLOW, PH3_IMAGE_FAMILY_KEY, PH3_IMAGE_MODEL_KEY, PH3_IMAGE_MODEL_ID,
    PH3_IMAGE_SELECTION_ID, PH3_IMAGE_REQUIRED_NODES, PH3_IMAGE_DEFAULTS, PH3_IMAGE_ASSETS,
    PH3_IMAGE_MAX_INPUTS, live_ph3_image_asset, ph3_image_missing_components, normalize_ph3_image_settings,
)
from .flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_FILENAME,
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_MODEL_KEY,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_ENCODER_FILENAME,
    FLUX3_KLEIN_FAMILY_KEY,
    FLUX3_KLEIN_MAX_REFERENCES,
    FLUX3_KLEIN_PROFILES,
    FLUX3_KLEIN_SD_FILENAME,
    FLUX3_KLEIN_SD_MODEL_ID,
    FLUX3_KLEIN_SD_MODEL_KEY,
    FLUX3_KLEIN_SD_SELECTION_ID,
    FLUX3_KLEIN_VAE_FILENAME,
    FLUX3_KLEIN_WORKFLOW,
    flux3_klein_live_model_name,
    flux3_klein_missing_components,
    flux3_klein_required_nodes,
    is_flux3_klein_selection,
)
from .image_profile_rules import (
    ANIMA_LAVENDER_EXTRA_NODES,
    ANIMA_LAVENDER_NODE_INPUTS,
    ANIMA_LAVENDER_WORKFLOW,
    ANIMA_MODEL_PROFILES,
    anima_inventory_matches,
    anima_profile_for_checkpoint,
    lavender_author_recommendation_metadata,
)
from .image_quality import image_quality_availability_payload, image_quality_controls
from .image_recommendations import (
    CatalogRecommendationDefinition,
    ImageRecommendationProjection,
    recommendation_projection,
)
from .image_semantics import (
    IMAGE_MAX_TOTAL_INPUT_ASSETS,
    IMAGE_MAX_VIBES,
    ImageStructuredCapabilities,
)
from .lora_library import configured_model_roots, model_recommendation_metadata
from .moss_image_profiles import (
    MOSS_IMAGE_FAMILY_KEY,
    MOSS_IMAGE_MAX_REFERENCES,
    MOSS_IMAGE_PROFILES,
    MOSS_IMAGE_WORKFLOW,
    MOSS_KALOSCOPE_ARTIST_WORKFLOW,
    MOSS_KALOSCOPE_FAMILY_KEY,
    MOSS_KALOSCOPE_PROFILES,
    MOSS_SERENITY_FAMILY_KEY,
    MOSS_SERENITY_PROFILES,
    MOSS_SERENITY_WORKFLOW,
    MOSS_SNAPREF_CONTROL_RANGES,
    MossImageProfile,
    moss_image_dmd_lora_for_adapter,
    moss_image_dmd_lora_live_candidates,
    moss_image_live_model_name,
    moss_image_missing_components,
    moss_image_profile_for_model_key,
    moss_image_required_nodes,
    moss_image_serenity_missing_capabilities,
    moss_kaloscope_missing_capabilities,
)
from .novelai_image_provider import (
    NOVELAI_DEFAULT_API_MODEL_ID,
    NOVELAI_PROVIDER_ID,
    NOVELAI_V4_5_MODEL_ID,
    NOVELAI_V5_CURATED_API_MODEL_ID,
    NOVELAI_V5_CURATED_MODEL_ID,
    NOVELAI_V5_FULL_API_MODEL_ID,
    NOVELAI_V5_FULL_MODEL_ID,
    NovelAIImageConfig,
)
from .qwen_image21_provider import (
    QWEN_IMAGE21_ANYANGLE_MODEL_ID,
    QWEN_IMAGE21_ANYANGLE_PROMPT,
    QWEN_IMAGE21_ANYANGLE_RECIPE_ID,
    QWEN_IMAGE21_ANYANGLE_SCALE,
    QWEN_IMAGE21_MODEL_ID,
    QWEN_IMAGE21_PROVIDER_ID,
)
from .qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_EDIT_OPERATION,
    QWEN_IMAGE21_COMFY_FAMILY_ID,
    QWEN_IMAGE21_COMFY_OPERATIONS,
    QWEN_IMAGE21_COMFY_PROFILES,
    QWEN_IMAGE21_COMFY_T2I_OPERATION,
    qwen_image21_comfy_missing_components,
    qwen_image21_comfy_required_nodes,
)

try:
    from .image_profile_rules import sdxl_checkpoint_defaults
except ImportError:  # pragma: no cover - compatibility for partial installs
    sdxl_checkpoint_defaults = None  # type: ignore[assignment]


IMAGE_AVAILABILITY_CODES = frozenset(
    {
        "credential_missing",
        "credential_invalid",
        "connection_failed",
        "browser_connection_required",
        "browser_login_required",
        "browser_unavailable",
        "comfy_unavailable",
        "model_missing",
        "lora_missing",
        "lora_invalid",
        "workflow_unavailable",
        "required_node_missing",
        "unsupported_reference_mode",
        "unsupported_feature_combination",
    }
)
# Keep this pure catalog capability list local rather than importing the
# workflow binder (which would create a catalog↔workflow import cycle).
_STANDARD_NODE_CLASSES = frozenset(
    {
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }
)
ANIMA_REFERENCE_MODE_NONE = "none"
ANIMA_REFERENCE_MODE_LLLITE = "anima_lllite"
ANIMA_REFERENCE_PATCH_ID = "anima_lllite_v1"

# CheckpointLoaderSimple is a shared ComfyUI bucket, not an SDXL type system.
# This workstation intentionally maps video/detection/other image families into
# that bucket through extra_model_paths.yaml.  The builtin SDXL graph must not
# advertise entries that are known to require a different architecture.
_NON_SDXL_CHECKPOINT_MARKERS = (
    "dasiwawan",
    "wan2.",
    "wan\\",
    "wan/",
    "sam3",
    "sam_3",
    "flux1-",
    "minimax_h3",
    "ltx",
)


def _is_builtin_sdxl_checkpoint_name(value: str) -> bool:
    normalized = str(value or "").strip().casefold().replace("\\", "/")
    if not normalized or anima_profile_for_checkpoint(value) is not None:
        return False
    return not any(marker in normalized for marker in _NON_SDXL_CHECKPOINT_MARKERS)
# Native cloud image adapters expose only the documented, server-owned
# controls below.  Keep these values in the catalog as semantic options; the
# worker owns the concrete provider/model wire pair.
BFL_IMAGE_PROVIDER_ID = "bfl"
BFL_IMAGE_MODEL_ID = "flux-3-image"
BFL_IMAGE_ASPECT_RATIOS = (
    "21:9", "2:1", "16:9", "3:2", "7:5", "4:3", "5:4", "1:1",
    "4:5", "3:4", "5:7", "2:3", "9:16", "1:2", "9:21",
)
# 1.5kは公式価格が未公開のため初期アプリでは受け付けない。
BFL_IMAGE_RESOLUTIONS = ("768sq", "1k", "2k", "4k")
BFL_IMAGE_DEFAULTS = {"resolution": "1k", "aspect_ratio": "1:1", "grounding": False, "safety_tolerance": 4, "version": "latest"}
BFL_REGION_CAPABILITIES = ImageStructuredCapabilities(
    region_layout=True, region_edit=True,
    region_operations=("create", "keep", "move", "replace", "remove"),
)
OPENAI_IMAGE_PROVIDER_ID = "openai"
OPENAI_IMAGE_MODEL_ID = "gpt-image-2"
GEMINI_IMAGE_PROVIDER_ID = "google"
GEMINI_IMAGE_MODEL_ID = "gemini-3.1-flash-image"
CHATGPT_BROWSER_PROVIDER_ID = "chatgpt_browser"
CHATGPT_BROWSER_MODEL_ID = "chatgpt-web-images"
GEMINI_BROWSER_PROVIDER_ID = "gemini_browser"
GEMINI_BROWSER_MODEL_ID = "nano-banana-web"
OPENAI_IMAGE_ASPECT_RATIOS = ("1:1", "3:2", "2:3")
CHATGPT_BROWSER_IMAGE_ASPECT_RATIOS = ("1:1", "16:9", "9:16", "3:2", "2:3")
GEMINI_IMAGE_ASPECT_RATIOS = (
    "1:1", "1:4", "1:8", "2:3", "3:2", "3:4", "4:1", "4:3",
    "4:5", "5:4", "8:1", "9:16", "16:9", "21:9",
)
# Standard Comfy nodes used by the server-owned local Canvas inpaint branch.
# These are optional at catalog time: the ordinary text-to-image selection
# remains available when the connected runtime does not expose them.
_LOCAL_INPAINT_NODE_CLASSES = frozenset(
    {
        "LoadImage",
        "ImageToMask",
        "VAEEncode",
        "SetLatentNoiseMask",
        "ImageCompositeMasked",
    }
)
# Core conditioning transforms used by the optional server-owned local
# multi-character graph.  They remain optional so a runtime without these
# exact live classes can still advertise ordinary SDXL text-to-image and,
# independently, local inpaint when its own node set is present.
_LOCAL_REGIONAL_NODE_CLASSES = frozenset(
    {
        "ConditioningSetAreaPercentage",
        "ConditioningCombine",
    }
)
_LOCAL_OPTIONAL_NODE_CLASSES = _LOCAL_INPAINT_NODE_CLASSES | _LOCAL_REGIONAL_NODE_CLASSES
_ID_RE = re.compile(r"^(?:ien|ifm|imd|ims|sam|sch)_[A-Za-z0-9_-]{8,160}$")
_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$")
_SECRET_RE = re.compile(r"(?:token|secret|password|credential|authorization|api[_-]?key|cookie)", re.IGNORECASE)
_ABSOLUTE_PATH_RE = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[/\\])\.\.(?:[/\\]|$))")


def novelai_structured_capabilities(
    canonical_model_id: str,
) -> ImageStructuredCapabilities:
    """Return the Workbench-exposed semantic feature projection for NovelAI."""

    if canonical_model_id == NOVELAI_V5_FULL_MODEL_ID:
        return ImageStructuredCapabilities(
            multi_character=True,
            max_character_prompts=22,
            character_positioning=True,
            character_action_tags=True,
            per_character_negative_prompt=True,
            image_to_image=True,
            inpaint_mode="native",
            vibe_transfer=False,
            max_vibes=0,
            precise_reference_version="v5",
            alpha_output=True,
        )

    if canonical_model_id == NOVELAI_V5_CURATED_MODEL_ID:
        return ImageStructuredCapabilities(
            multi_character=True,
            max_character_prompts=22,
            character_positioning=True,
            character_action_tags=True,
            per_character_negative_prompt=True,
            image_to_image=True,
            inpaint_mode="fallback",
            vibe_transfer=False,
            max_vibes=0,
            precise_reference_version="v5",
            alpha_output=True,
        )

    if canonical_model_id == NOVELAI_V4_5_MODEL_ID:
        return ImageStructuredCapabilities(
            multi_character=True,
            max_character_prompts=6,
            character_positioning=True,
            character_action_tags=True,
            per_character_negative_prompt=True,
            image_to_image=True,
            inpaint_mode="native",
            vibe_transfer=True,
            max_vibes=IMAGE_MAX_VIBES,
            alpha_output=False,
        )

    return ImageStructuredCapabilities()


def deterministic_image_id(prefix: Literal["ien", "ifm", "imd", "ims", "sam", "sch"], canonical_key: str) -> str:
    """Return a deterministic opaque ID from a server-owned canonical key."""

    if prefix not in {"ien", "ifm", "imd", "ims", "sam", "sch"}:
        raise ValueError("unsupported image catalog ID prefix")
    if not isinstance(canonical_key, str) or not canonical_key or len(canonical_key) > 512:
        raise ValueError("invalid image catalog canonical key")
    if "\x00" in canonical_key or _SECRET_RE.search(canonical_key) or _ABSOLUTE_PATH_RE.search(canonical_key):
        raise ValueError("unsafe image catalog canonical key")
    digest = hashlib.sha256(f"generation-studio:{prefix}:{canonical_key}".encode()).hexdigest()[:32]
    return f"{prefix}_{digest}"


class ImageAvailabilityIssue(BaseModel):
    """A typed, actionable reason why one catalog item cannot run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    message: str = Field(min_length=1, max_length=500)
    action: str = Field(default="", max_length=500)
    retryable: bool = False

    @field_validator("code")
    @classmethod
    def validate_code(cls, value: str) -> str:
        if value not in IMAGE_AVAILABILITY_CODES:
            raise ValueError("unknown image availability issue code")
        return value


class ImageControlOption(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    option_id: str
    label: str = Field(min_length=1, max_length=240)

    @field_validator("option_id")
    @classmethod
    def validate_option_id(cls, value: str) -> str:
        if not isinstance(value, str) or not value or "\x00" in value or _SECRET_RE.search(value):
            raise ValueError("invalid image control option ID")
        return value


class ImageControlSpec(BaseModel):
    """Generic renderer contract for a supported image generation control."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    control_id: str = Field(validation_alias=AliasChoices("control_id", "key", "name"))
    label: str = Field(min_length=1, max_length=160)
    control_type: str = Field(default="text", validation_alias=AliasChoices("control_type", "kind", "type"))
    options: tuple[ImageControlOption, ...] = ()
    default: Any = None
    minimum: float | int | None = None
    maximum: float | int | None = None
    step: float | int | None = None
    required: bool = False

    @field_validator("control_id")
    @classmethod
    def validate_control_id(cls, value: str) -> str:
        if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", value):
            raise ValueError("invalid image control ID")
        return value

    @field_validator("control_type")
    @classmethod
    def validate_control_type(cls, value: str) -> str:
        allowed = {"text", "textarea", "integer", "number", "boolean", "select", "asset"}
        if value not in allowed:
            raise ValueError("unsupported image control type")
        return value

    @field_validator("options", mode="before")
    @classmethod
    def normalize_options(cls, value: Any) -> tuple[Any, ...]:
        if value is None:
            return ()
        if isinstance(value, (Mapping, str, bytes, bytearray)):
            raise ValueError("image control options must be an array")  # noqa: TRY004
        result: list[Any] = []
        for item in value:
            if isinstance(item, str):
                result.append({"option_id": item, "label": item})
            elif isinstance(item, Mapping):
                option_id = item.get("option_id", item.get("id", item.get("value")))
                label = item.get("label", option_id)
                result.append({"option_id": option_id, "label": label})
            else:
                raise ValueError("invalid image control option")  # noqa: TRY004
        return tuple(result)

    @property
    def key(self) -> str:
        return self.control_id

    @property
    def kind(self) -> str:
        return self.control_type


class ImageEngineDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    engine_id: str
    label: str = Field(min_length=1, max_length=160)
    family_ids: tuple[str, ...] = ()
    executor_kind: str
    available: bool = False
    issues: tuple[ImageAvailabilityIssue, ...] = ()


class ImageFamilyDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    family_id: str
    engine_id: str
    label: str = Field(min_length=1, max_length=160)
    model_ids: tuple[str, ...] = ()
    executor_kind: str
    workflow_binding: Mapping[str, Any] = Field(default_factory=dict)
    controls: tuple[ImageControlSpec, ...] = ()
    defaults: Mapping[str, Any] = Field(default_factory=dict)
    available: bool = False
    issues: tuple[ImageAvailabilityIssue, ...] = ()


class ImageAttachmentRole(BaseModel):
    """Server-declared generic image attachment role metadata."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_.-]{0,63}$")
    label: str | None = Field(default=None, min_length=1, max_length=160)
    description: str | None = Field(default=None, max_length=500)
    enabled: bool = True
    available: bool = True
    verification: Literal["configured", "unconfigured", "unverified", "verified", "fake", "blocked"] = "verified"


class ImageLoraOption(BaseModel):
    """UI-safe LoRA choice from the connected ComfyUI inventory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_id: str = Field(pattern=r"^wad_[A-Za-z0-9_-]{8,160}$")
    label: str = Field(min_length=1, max_length=240)
    default_strength: float | None = Field(default=None, ge=-2, le=2)
    display_name: str | None = None
    category: str | None = None
    preview_url: str | None = None
    base_model_label: str | None = Field(default=None, max_length=120)
    recommendation_available: bool = False
    recommendation_source_ref: str | None = Field(default=None, max_length=1000)
    recommendation_revision: str | None = Field(default=None, max_length=200)
    recommendation: ImageRecommendationProjection | None = None


class ImageInputSlotSpec(BaseModel):
    """Ordered, server-owned input slot for a fixed image recipe."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_.-]{0,63}$")
    label: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=500)
    image_number: int = Field(ge=1, le=32)
    required: bool = True
    min_items: int = Field(default=1, ge=0, le=32)
    max_items: int = Field(default=1, ge=0, le=32)


class ImageFixedRecipeParameters(BaseModel):
    """Immutable parameters that the browser must not override."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lora_strength: float
    scale: float


class ImageFixedRecipe(BaseModel):
    """Server-owned fixed prompt/slots projection for specialized local models."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    recipe_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_]{0,63}$")
    prompt: str = Field(min_length=1, max_length=32_000)
    prompt_editable: bool = False
    input_slots: tuple[ImageInputSlotSpec, ...] = ()
    fixed_parameters: ImageFixedRecipeParameters
    notices: tuple[str, ...] = ()


class ImageModelDescriptor(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    image_model_selection_id: str
    engine_id: str
    family_id: str
    label: str = Field(min_length=1, max_length=240)
    executor_kind: str
    # Execution transport is a server-owned policy projection.  Browser
    # entries are intentionally distinct from API entries even when they
    # belong to the same provider family.
    transport: Literal["browser", "api", "local"] = "local"
    provider_family: str | None = Field(default=None, max_length=160)
    default_for_provider: bool = False
    max_input_assets: int = Field(default=0, ge=0, le=IMAGE_MAX_TOTAL_INPUT_ASSETS)
    max_reference_assets: int = Field(
        default=0,
        ge=0,
        le=IMAGE_MAX_TOTAL_INPUT_ASSETS,
    )
    # Native cloud image calls are metered for every operation.  Keep the
    # policy on the server-issued selection instead of asking clients to infer
    # billing from provider/model labels.
    requires_metered_confirmation: bool = False
    structured_capabilities: ImageStructuredCapabilities = Field(
        default_factory=ImageStructuredCapabilities
    )
    # Optional server-owned attachment roles.  The browser may expose these
    # as compact role choices, but it must never invent provider semantics.
    # An empty tuple means that the selection has no generic role lane.
    supported_attachment_roles: tuple[str | ImageAttachmentRole, ...] = ()
    lora_options: tuple[ImageLoraOption, ...] = ()
    max_loras: int = Field(default=0, ge=0, le=4)
    lora_selection_required: bool = False
    base_model_label: str | None = Field(default=None, max_length=120)
    recommendation_available: bool = False
    recommendation: ImageRecommendationProjection | None = None
    quality_availability: Mapping[str, Any] = Field(default_factory=dict)
    controls: tuple[ImageControlSpec, ...] = ()
    defaults: Mapping[str, Any] = Field(default_factory=dict)
    operation_defaults: Mapping[str, Mapping[str, Any]] = Field(default_factory=dict)
    capabilities: tuple[str, ...] = ()
    fixed_recipe: ImageFixedRecipe | None = None
    available: bool = False
    issues: tuple[ImageAvailabilityIssue, ...] = ()

    @property
    def selection_id(self) -> str:
        return self.image_model_selection_id


class ImageModelSelection(BaseModel):
    """Flattened executable selection for clients that do not need hierarchy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_model_selection_id: str
    engine_id: str
    family_id: str
    model_id: str
    label: str = Field(min_length=1, max_length=240)
    executor_kind: str
    # ``transport`` and ``provider_family`` let the UI group the browser
    # lane with its API alternative without inferring behavior from labels.
    transport: Literal["browser", "api", "local"] = "local"
    provider_family: str | None = Field(default=None, max_length=160)
    default_for_provider: bool = False
    # Public, selection-level reference capacity.  This is deliberately not
    # inferred from the top-level capability projection: executors differ
    # (for example, NovelAI V4.5 exposes three generic references while V5
    # exposes none; Anima LLLite has its own explicit reference lane).
    max_input_assets: int = Field(default=0, ge=0, le=IMAGE_MAX_TOTAL_INPUT_ASSETS)
    max_reference_assets: int = Field(
        default=0,
        ge=0,
        le=IMAGE_MAX_TOTAL_INPUT_ASSETS,
    )
    # A selection-level semantic flag for the generic reference picker.  The
    # browser must not infer metered billing from a provider/model label: the
    # server-owned catalog explicitly opts the exact NovelAI V4.5 builtin into
    # the confirmation gate and keeps every other selection false.
    generic_reference_requires_metered_confirmation: bool = False
    # Unlike the generic NovelAI reference surcharge above, this flag applies
    # to every operation for a native cloud image selection.
    requires_metered_confirmation: bool = False
    structured_capabilities: ImageStructuredCapabilities = Field(
        default_factory=ImageStructuredCapabilities
    )
    # Capability-declared generic attachment roles.  Keep this separate from
    # structured Img2Img/Inpaint/Vibe semantics, which have their own typed
    # contracts above.
    supported_attachment_roles: tuple[str | ImageAttachmentRole, ...] = ()
    lora_options: tuple[ImageLoraOption, ...] = ()
    max_loras: int = Field(default=0, ge=0, le=4)
    lora_selection_required: bool = False
    base_model_label: str | None = Field(default=None, max_length=120)
    recommendation_available: bool = False
    recommendation: ImageRecommendationProjection | None = None
    quality_availability: Mapping[str, Any] = Field(default_factory=dict)
    controls: tuple[ImageControlSpec, ...] = ()
    defaults: Mapping[str, Any] = Field(default_factory=dict)
    operation_defaults: Mapping[str, Mapping[str, Any]] = Field(default_factory=dict)
    fixed_recipe: ImageFixedRecipe | None = None
    available: bool = False
    issues: tuple[ImageAvailabilityIssue, ...] = ()

    @property
    def selection_id(self) -> str:
        return self.image_model_selection_id


class ImageCatalogSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    engines: tuple[ImageEngineDescriptor, ...] = ()
    families: tuple[ImageFamilyDescriptor, ...] = ()
    models: tuple[ImageModelDescriptor, ...] = ()
    selections: tuple[ImageModelSelection, ...] = ()
    controls: tuple[ImageControlSpec, ...] = ()
    defaults: Mapping[str, Any] = Field(default_factory=dict)
    # Optional convenience projection for provider-aware selectors.  The
    # selection-level ``default_for_provider`` flag remains authoritative.
    provider_defaults: Mapping[str, str] = Field(default_factory=dict)
    # The server may pin a provider family for selector-less new operations
    # (for example an explicit global ChatGPT/Gemini browser choice). Existing
    # user selections remain authoritative in the UI.
    preferred_provider_family: str | None = Field(default=None, max_length=160)
    available: bool = False
    issues: tuple[ImageAvailabilityIssue, ...] = ()
    server_time: datetime = Field(default_factory=lambda: datetime.now(UTC))

    def flatten(self) -> tuple[ImageModelSelection, ...]:
        return self.selections


class ImageSelectionRequest(BaseModel):
    """Opaque client selection; concrete provider values are never accepted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_model_selection_id: str | None = None
    engine_id: str | None = None
    family_id: str | None = None
    model_id: str | None = None
    generation_settings: Mapping[str, Any] = Field(default_factory=dict, validation_alias=AliasChoices("generation_settings", "settings"))

    @field_validator("image_model_selection_id", "engine_id", "family_id", "model_id")
    @classmethod
    def validate_ids(cls, value: str | None) -> str | None:
        if value is not None and (
            not isinstance(value, str)
            or not _ID_RE.fullmatch(value)
            or "\x00" in value
            or len(value) > 200
        ):
            raise ValueError("invalid image selection ID")
        return value

    @model_validator(mode="after")
    def require_selection_reference(self) -> ImageSelectionRequest:
        if not self.image_model_selection_id and not (self.engine_id and self.family_id):
            raise ValueError("image model selection is required")
        if self.image_model_selection_id and any((self.engine_id, self.family_id, self.model_id)):
            # The flattened ID is authoritative; accepting contradictory
            # hierarchy IDs would make idempotency and retry semantics unclear.
            raise ValueError("do not mix flattened and hierarchical image selection")
        return self


class ResolvedImageSelection(BaseModel):
    """Server-only concrete selection used to construct an immutable run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_model_selection_id: str
    engine_id: str
    family_id: str
    model_id: str
    executor_kind: Literal["remote_image", "comfy"]
    transport: Literal["browser", "api", "local"] = "local"
    provider_family: str | None = Field(default=None, max_length=160)
    default_for_provider: bool = False
    provider_id: str | None = None
    provider_model_id: str | None = None
    external_model_id: str | None = None
    max_input_assets: int = Field(default=0, ge=0, le=IMAGE_MAX_TOTAL_INPUT_ASSETS)
    max_reference_assets: int = Field(
        default=0,
        ge=0,
        le=IMAGE_MAX_TOTAL_INPUT_ASSETS,
    )
    requires_metered_confirmation: bool = False
    structured_capabilities: ImageStructuredCapabilities = Field(
        default_factory=ImageStructuredCapabilities
    )
    supported_attachment_roles: tuple[str | ImageAttachmentRole, ...] = ()
    workflow_binding: Mapping[str, Any] = Field(default_factory=dict)
    settings: Mapping[str, Any] = Field(default_factory=dict)
    fixed_recipe: ImageFixedRecipe | None = None

    @property
    def selection_id(self) -> str:
        return self.image_model_selection_id

    @property
    def canonical_model_id(self) -> str | None:
        return self.provider_model_id

    @computed_field
    @property
    def available(self) -> Literal[True]:
        return True


@dataclass(frozen=True)
class _CatalogEntry:
    engine_key: str
    engine_label: str
    engine_id: str
    family_key: str
    family_label: str
    family_id: str
    model_key: str
    model_label: str
    model_id: str
    selection_id: str
    executor_kind: Literal["remote_image", "comfy"]
    transport: Literal["browser", "api", "local"]
    provider_family: str | None
    default_for_provider: bool
    provider_id: str | None
    provider_model_id: str | None
    external_model_id: str | None
    workflow_binding: Mapping[str, Any]
    controls: tuple[ImageControlSpec, ...]
    defaults: Mapping[str, Any]
    capabilities: tuple[str, ...]
    max_input_assets: int
    max_reference_assets: int
    structured_capabilities: ImageStructuredCapabilities
    kind: str
    supported_attachment_roles: tuple[str | ImageAttachmentRole, ...]
    fixed_recipe: ImageFixedRecipe | None = None
    lora_supported: bool = True
    operation_defaults: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)


def _catalog_base_model_label(entry: _CatalogEntry) -> str | None:
    """Project a family label without inferring a provider recommendation."""

    text = " ".join(str(entry.family_label or entry.family_key).split())
    folded = text.casefold()
    for marker, label in (
        ("sdxl", "SDXL"),
        ("anima", "Anima"),
        ("flux", "Flux"),
        ("qwen", "Qwen"),
        ("novelai", "NovelAI"),
        # MOSS 系の family_id は不透明 ID なので、Prompt Profile の判定に使える label を出す。
        ("serenity", "MOSS Serenity"),
        ("moss", "MOSS-Image"),
    ):
        if marker in folded:
            return label
    return None


def _moss_dmd_live_lora_options(
    capabilities: ComfyCapabilities | None,
    profile: MossImageProfile | None,
) -> tuple[tuple[str, str, float], ...]:
    """Return only allowlisted DMD adapters present in live object_info."""

    if capabilities is None or profile is None or not profile.uses_dmd_lora:
        return ()
    if "LoraLoaderModelOnly" not in set(capabilities.node_classes):
        return ()
    live = comfy_lora_options(capabilities)
    live_names = tuple(item.label for item in live)
    candidate_names = moss_image_dmd_lora_live_candidates(profile, live_names)
    by_name = {item.label: item for item in live}
    result: list[tuple[str, str, float]] = []
    for option in profile.dmd_loras:
        names = candidate_names.get(option.adapter_id, ())
        if not names:
            continue
        live_item = by_name.get(names[0])
        if live_item is not None:
            # Keep the profile-owned opaque ID stable while exposing the
            # single live spelling of the canonical allowlisted path after
            # case/separator normalization. The binder resolves that ID back
            # to this live spelling; the browser never authorizes another path.
            result.append((option.adapter_id, live_item.label, option.default_strength))
    return tuple(result)


def _control(control_id: str, label: str, control_type: str, *, default: Any = None, options: Sequence[Any] = (), minimum: float | None = None, maximum: float | None = None, step: float | None = None) -> ImageControlSpec:
    return ImageControlSpec(control_id=control_id, label=label, control_type=control_type, default=default, options=tuple(options), minimum=minimum, maximum=maximum, step=step)


def _auto_mosaic_control() -> ImageControlSpec:
    """Common post-generation switch; it never becomes provider wire data."""

    return _control("auto_mosaic_enabled", "Auto mosaic", "boolean", default=False)


def _safe_settings(value: Mapping[str, Any]) -> dict[str, Any]:
    """Copy JSON-safe settings and reject secret/path-like values."""

    forbidden_keys = {"provider_id", "provider_model_id", "provider_family", "transport", "default_for_provider", "executor_kind", "workflow_definition_id", "workflow_version_id", "workflow", "raw_graph", "graph", "checkpoint", "ckpt_name", "checkpoint_path", "api_model_id", "novelai_api_model_id"}

    def clean(item: Any, key: str = "settings", *, nested: bool = False) -> Any:
        if isinstance(item, Mapping):
            if nested:
                raise ValueError("nested image settings are not supported")
            result: dict[str, Any] = {}
            for raw_key, child in item.items():
                name = str(raw_key)
                if _SECRET_RE.search(name) or name.casefold() in forbidden_keys:
                    raise ValueError(f"secret-like image setting: {key}.{name}")
                result[name] = clean(child, f"{key}.{name}", nested=True)
            return result
        if isinstance(item, (list, tuple)):
            return [clean(child, f"{key}[]", nested=True) for child in item]
        if item is None or isinstance(item, (str, bool, int)):
            if isinstance(item, str) and ("\x00" in item or _ABSOLUTE_PATH_RE.search(item)):
                raise ValueError("unsafe image setting")
            return item
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError("non-finite image setting")
            return item
        raise ValueError("image settings must be JSON-safe")

    if not isinstance(value, Mapping):
        raise ValueError("image settings must be an object")  # noqa: TRY004
    return clean(value)


def _validate_flux3_klein_settings(
    settings: Mapping[str, Any],
    controls: Sequence[ImageControlSpec],
) -> None:
    """Reject controls that the native Klein graph does not actually bind."""

    by_id = {control.control_id: control for control in controls}
    unknown = set(settings) - set(by_id)
    if unknown:
        raise ValueError(
            f"unsupported control for the selected FLUX.3 Image Klein model: {sorted(unknown)[0]}"
        )
    for name, value in settings.items():
        control = by_id[name]
        if control.control_type == "integer" and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError(f"FLUX.3 Image Klein control {name} must be an integer")
        if control.control_type == "number" and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ValueError(f"FLUX.3 Image Klein control {name} must be numeric")
        if control.control_type == "boolean" and not isinstance(value, bool):
            raise ValueError(f"FLUX.3 Image Klein control {name} must be a boolean")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if control.minimum is not None and value < control.minimum:
                raise ValueError(f"FLUX.3 Image Klein control {name} is below its minimum")
            if control.maximum is not None and value > control.maximum:
                raise ValueError(f"FLUX.3 Image Klein control {name} is above its maximum")


def _validate_moss_image_settings(
    settings: Mapping[str, Any],
    controls: Sequence[ImageControlSpec],
    profile: MossImageProfile | None = None,
    capabilities: ComfyCapabilities | None = None,
) -> None:
    """Reject controls that the native MOSS-Image graph does not actually bind."""

    by_id = {control.control_id: control for control in controls}
    dmd_keys = {
        "lora_1_id",
        "lora_1_strength",
        "lora_1_enabled",
    } if profile is not None and profile.uses_dmd_lora else set()
    unknown = set(settings) - set(by_id) - dmd_keys
    if unknown:
        raise ValueError(
            f"unsupported control for the selected MOSS-Image model: {sorted(unknown)[0]}"
        )
    for name, value in settings.items():
        if name in dmd_keys:
            if name == "lora_1_id":
                live_ids = {
                    item[0]
                    for item in (_moss_dmd_live_lora_options(capabilities, profile) if capabilities is not None else ())
                }
                if not isinstance(value, str) or (
                    moss_image_dmd_lora_for_adapter(profile, value) is None
                    and value not in live_ids
                ):
                    raise ValueError("MOSS-Image DMD LoRA selection is not allowlisted")
            elif name == "lora_1_enabled":
                if not isinstance(value, bool):
                    raise ValueError("MOSS-Image DMD LoRA enabled flag must be a boolean")
            elif (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or not -2 <= float(value) <= 2
            ):
                raise ValueError("MOSS-Image DMD LoRA strength is invalid")
            elif profile is not None and profile.requires_dmd_lora and float(value) != 1.0:
                raise ValueError("MOSS Serenity Turbo DMD LoRA strength is fixed at 1.0")
            continue
        control = by_id[name]
        if control.control_type == "integer" and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            raise ValueError(f"MOSS-Image control {name} must be an integer")
        if control.control_type == "number" and (
            isinstance(value, bool) or not isinstance(value, (int, float))
        ):
            raise ValueError(f"MOSS-Image control {name} must be numeric")
        if control.control_type == "boolean" and not isinstance(value, bool):
            raise ValueError(f"MOSS-Image control {name} must be a boolean")
        if control.control_type in {"text", "textarea"} and (
            not isinstance(value, str)
            or "\x00" in value
            or len(value) > (4096 if control.control_type == "textarea" else 256)
        ):
            raise ValueError(f"MOSS-Image control {name} must be bounded text")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if control.minimum is not None and value < control.minimum:
                raise ValueError(f"MOSS-Image control {name} is below its minimum")
            if control.maximum is not None and value > control.maximum:
                raise ValueError(f"MOSS-Image control {name} is above its maximum")


def normalize_bfl_image_settings(settings: Mapping[str, Any], *, aspect_ratio: str | None = None, region_plan: Any = None) -> dict[str, Any]:
    """FLUX 3の公開controlsを検証し、server既定をRunへpinする。"""
    allowed = set(BFL_IMAGE_DEFAULTS)
    if set(settings) - allowed:
        raise ValueError("unsupported control for the selected BFL image model")
    result = {**BFL_IMAGE_DEFAULTS, **dict(settings)}
    if result["version"] != "latest":
        raise ValueError("BFL image version must be latest")
    if result["resolution"] not in BFL_IMAGE_RESOLUTIONS:
        raise ValueError("BFL image resolution is unsupported (1.5k pricing is not available)")
    if not isinstance(result["grounding"], bool):
        raise ValueError("BFL image grounding must be a boolean")  # noqa: TRY004 - semantic validation
    safety = result["safety_tolerance"]
    if isinstance(safety, bool) or not isinstance(safety, int) or not 0 <= safety <= 4:
        raise ValueError("BFL image safety_tolerance must be an integer from 0 through 4")
    if aspect_ratio is not None:
        if "aspect_ratio" in settings and settings["aspect_ratio"] != aspect_ratio:
            raise ValueError("BFL image aspect_ratio is specified more than once")
        result["aspect_ratio"] = aspect_ratio
    if region_plan is not None:
        target = region_plan.target_aspect_ratio
        if (aspect_ratio is not None or "aspect_ratio" in settings) and result["aspect_ratio"] != target:
            raise ValueError("region target_aspect_ratio conflicts with generation aspect_ratio")
        result["aspect_ratio"] = target
    if result["aspect_ratio"] not in BFL_IMAGE_ASPECT_RATIOS:
        raise ValueError("BFL image aspect_ratio is unsupported")
    return result


def _lazy_model_roots(roots: Callable[[], tuple[Path, ...]]) -> Iterator[Path]:
    yield from roots()


def _model_sidecar_present(
    provider_model_id: str, *, roots: tuple[Path, ...] | Callable[[], tuple[Path, ...]] | None = None,
) -> bool:
    """Tell missing sidecars apart from an unreadable sidecar without leaking paths."""

    relative = str(provider_model_id or "").strip().replace("\\", "/")
    if (
        not relative
        or relative.startswith(("/", "//"))
        or re.match(r"^[A-Za-z]:", relative)
        or "\x00" in relative
        or any(part in {"", ".", ".."} for part in relative.split("/"))
    ):
        return False
    try:
        resolved_roots = configured_model_roots() if roots is None else roots() if callable(roots) else roots
    except (OSError, ValueError, RuntimeError):
        return True
    for root in resolved_roots:
        try:
            model = (root / relative).resolve(strict=True)
        except FileNotFoundError:
            continue
        except (OSError, ValueError, RuntimeError):
            return True
        if not model.is_file() or not model.is_relative_to(root):
            return True
        candidates = (
            model.with_name(model.name + ".civitai.info"),
            model.with_suffix(".civitai.info"),
            model.with_name(model.name + ".json"),
            model.with_suffix(".json"),
        )
        for candidate in dict.fromkeys(candidates):
            try:
                candidate.lstat()
            except FileNotFoundError:
                continue
            except (OSError, ValueError, RuntimeError):
                return True
            return True
    return False


class ImageCatalogRegistry:
    """Data-driven registry and resolver for image engine/family/model entries."""

    def __init__(
        self,
        *,
        capabilities: ComfyCapabilities | None = None,
        comfy_capabilities: ComfyCapabilities | None = None,
        novelai_credential_configured: bool = False,
        novelai_credentials_configured: bool | None = None,
        novelai_credential_valid: bool | None = None,
        openai_credential_configured: bool = False,
        openai_credentials_configured: bool | None = None,
        gemini_credential_configured: bool = False,
        gemini_credentials_configured: bool | None = None,
        bfl_credential_configured: bool = False,
        browser_status: Mapping[str, Mapping[str, Any]] | None = None,
        preferred_provider_family: str | None = None,
        default_novelai_api_model_id: str | None = NOVELAI_DEFAULT_API_MODEL_ID,
        include_comfy: bool = True,
        qwen_image21_issue: str | None = "model_missing",
        qwen_image21_anyangle_issue: str | None = "lora_missing",
        recommendation_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if isinstance(novelai_credential_configured, str):
            raise TypeError("catalog accepts credential status, not plaintext credentials")
        if isinstance(openai_credential_configured, str) or isinstance(gemini_credential_configured, str) or not isinstance(bfl_credential_configured, bool):
            raise TypeError("catalog accepts credential status, not plaintext credentials")
        self.qwen_image21_issue = qwen_image21_issue
        self.qwen_image21_anyangle_issue = qwen_image21_anyangle_issue
        self.recommendation_metadata = {
            str(resource_id): (
                value.model_dump(mode="python")
                if isinstance(value, BaseModel)
                else dict(value)
            )
            for resource_id, value in (recommendation_metadata or {}).items()
            if isinstance(value, (Mapping, BaseModel))
        }
        self.capabilities = capabilities or comfy_capabilities
        if novelai_credentials_configured is not None:
            novelai_credential_configured = novelai_credentials_configured
        if openai_credentials_configured is not None:
            openai_credential_configured = openai_credentials_configured
        if gemini_credentials_configured is not None:
            gemini_credential_configured = gemini_credentials_configured
        self.novelai_credential_configured = bool(novelai_credential_configured)
        self.novelai_credential_valid = novelai_credential_valid
        self.openai_credential_configured = bool(openai_credential_configured)
        self.gemini_credential_configured = bool(gemini_credential_configured)
        self.bfl_credential_configured = bfl_credential_configured
        family_aliases = {
            "chatgpt": "chatgpt",
            "chatgpt_browser": "chatgpt",
            "openai": "chatgpt",
            "gemini": "gemini",
            "gemini_browser": "gemini",
            "google": "gemini",
            "novelai": "novelai",
            "comfyui": "comfyui",
            "comfyui-local": "comfyui",
            "local": "comfyui",
        }
        raw_preferred_family = str(preferred_provider_family).strip().lower() if preferred_provider_family is not None else ""
        self.preferred_provider_family = family_aliases.get(raw_preferred_family)
        # Browser status is injected by the runtime/transport owner.  The
        # catalog only consumes the safe readiness projection and never
        # receives browser cookies, session tokens, or page contents.
        browser_status_keys = {"available", "reason_code", "connected", "logged_in", "browser_ready"}
        self.browser_status: dict[str, Mapping[str, Any]] = {
            str(provider_id): {
                key: value[key]
                for key in browser_status_keys
                if key in value and isinstance(value[key], (str, bool))
            }
            for provider_id, value in (browser_status or {}).items()
            if isinstance(value, Mapping)
        }
        if default_novelai_api_model_id is not None and default_novelai_api_model_id not in {
            NOVELAI_DEFAULT_API_MODEL_ID,
            NOVELAI_V5_CURATED_API_MODEL_ID,
            NOVELAI_V5_FULL_API_MODEL_ID,
        }:
            raise ValueError("default_novelai_api_model_id is not a supported NovelAI model")
        self._default_novelai_api_model_id = default_novelai_api_model_id
        self._entries: list[_CatalogEntry] = []
        self._engine_labels: dict[str, tuple[str, str, Literal["remote_image", "comfy"]]] = {}
        self._family_meta: dict[str, tuple[str, str, str, Mapping[str, Any], tuple[ImageControlSpec, ...], Mapping[str, Any]]] = {}
        self._family_keys: dict[str, tuple[str, str]] = {}
        self._register_builtin_novelai()
        self._register_builtin_cloud()
        self._register_builtin_bfl()
        self._register_builtin_qwen_image21()
        self._register_builtin_browser()
        if include_comfy:
            self._register_builtin_comfy()
            self._register_builtin_anima()
            # Klein has its own workflow and exact live object_info contract;
            # it must remain visible independently of the SDXL checkpoint
            # placeholder/registration path above.
            self._register_builtin_flux3_klein()
            self._register_builtin_ph3_image()
            self._register_builtin_moss_image()
            self._register_builtin_moss_serenity()
            self._register_builtin_moss_kaloscope()
            self._register_builtin_qwen_image21_comfy()

    @classmethod
    def builtin(cls, **kwargs: Any) -> ImageCatalogRegistry:
        return cls(**kwargs)

    @classmethod
    def from_runtime(cls, **kwargs: Any) -> ImageCatalogRegistry:
        return cls(**kwargs)

    def _engine(self, key: str, label: str, executor_kind: Literal["remote_image", "comfy"]) -> tuple[str, str]:
        engine_id = deterministic_image_id("ien", key)
        self._engine_labels[key] = (engine_id, label, executor_kind)
        return engine_id, label

    def _family(self, engine_key: str, key: str, label: str, executor_kind: Literal["remote_image", "comfy"], *, workflow_binding: Mapping[str, Any] | None = None, controls: Sequence[ImageControlSpec] = (), defaults: Mapping[str, Any] | None = None) -> tuple[str, str]:
        family_id = deterministic_image_id("ifm", f"{engine_key}:{key}")
        engine_id = self._engine_labels[engine_key][0]
        family_controls = tuple(controls)
        if not any(control.control_id == "auto_mosaic_enabled" for control in family_controls):
            family_controls = family_controls + (_auto_mosaic_control(),)
        self._family_meta[family_id] = (engine_key, label, executor_kind, dict(workflow_binding or {}), family_controls, dict(defaults or {}))
        self._family_keys[family_id] = (engine_key, key)
        return family_id, engine_id

    def _append_model(
        self,
        *,
        engine_key: str,
        family_key: str,
        family_label: str,
        model_key: str,
        model_label: str,
        executor_kind: Literal["remote_image", "comfy"],
        provider_id: str | None,
        provider_model_id: str | None,
        external_model_id: str | None,
        transport: Literal["browser", "api", "local"] | None = None,
        provider_family: str | None = None,
        default_for_provider: bool = False,
        workflow_binding: Mapping[str, Any],
        controls: Sequence[ImageControlSpec],
        defaults: Mapping[str, Any],
        capabilities: Sequence[str] = (),
        max_input_assets: int = 0,
        max_reference_assets: int = 0,
        structured_capabilities: ImageStructuredCapabilities | Mapping[str, Any] | None = None,
        supported_attachment_roles: Sequence[str | ImageAttachmentRole | Mapping[str, Any]] = (),
        kind: str,
        public_model_id: str | None = None,
        fixed_recipe: ImageFixedRecipe | None = None,
        lora_supported: bool = True,
        operation_defaults: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        engine_id = self._engine_labels[engine_key][0]
        family_id = deterministic_image_id("ifm", f"{engine_key}:{family_key}")
        model_id = public_model_id or deterministic_image_id("imd", f"{engine_key}:{family_key}:{model_key}")
        selection_id = deterministic_image_id("ims", f"{engine_key}:{family_key}:{model_key}")
        if not isinstance(max_input_assets, int) or not 0 <= max_input_assets <= IMAGE_MAX_TOTAL_INPUT_ASSETS:
            raise ValueError(
                f"max_input_assets must be between 0 and {IMAGE_MAX_TOTAL_INPUT_ASSETS}"
            )
        if not isinstance(max_reference_assets, int) or not 0 <= max_reference_assets <= IMAGE_MAX_TOTAL_INPUT_ASSETS:
            raise ValueError(
                f"max_reference_assets must be between 0 and {IMAGE_MAX_TOTAL_INPUT_ASSETS}"
            )
        structured = (
            structured_capabilities
            if isinstance(structured_capabilities, ImageStructuredCapabilities)
            else ImageStructuredCapabilities.model_validate(
                structured_capabilities or {}
            )
        )
        role_values_list: list[str | ImageAttachmentRole] = []
        for raw_role in supported_attachment_roles:
            if isinstance(raw_role, ImageAttachmentRole):
                role = raw_role
            elif isinstance(raw_role, Mapping):
                role_payload = dict(raw_role)
                role_payload.setdefault("role", role_payload.get("value") or role_payload.get("id"))
                role_payload.pop("id", None)
                role_payload.pop("value", None)
                role = ImageAttachmentRole.model_validate(role_payload)
            else:
                role_text = str(raw_role).strip()
                if not re.fullmatch(r"^[a-z][a-z0-9_.-]{0,63}$", role_text):
                    raise ValueError("supported_attachment_roles contains an invalid role")
                role = role_text
            identity = role.role if isinstance(role, ImageAttachmentRole) else role
            if any((existing.role if isinstance(existing, ImageAttachmentRole) else existing) == identity for existing in role_values_list):
                continue
            role_values_list.append(role)
        role_values = tuple(role_values_list)
        resolved_transport = transport or ("local" if executor_kind == "comfy" else "api")
        resolved_provider_family = provider_family
        if resolved_provider_family is None:
            if provider_id == NOVELAI_PROVIDER_ID:
                resolved_provider_family = "novelai"
            elif executor_kind == "comfy":
                resolved_provider_family = "comfyui"
        entry_controls = tuple(controls)
        if not any(control.control_id == "auto_mosaic_enabled" for control in entry_controls):
            entry_controls = entry_controls + (_auto_mosaic_control(),)
        self._entries.append(
            _CatalogEntry(
                engine_key,
                self._engine_labels[engine_key][1],
                engine_id,
                family_key,
                family_label,
                family_id,
                model_key,
                model_label,
                model_id,
                selection_id,
                executor_kind,
                resolved_transport,
                resolved_provider_family,
                bool(default_for_provider),
                provider_id,
                provider_model_id,
                external_model_id,
                dict(workflow_binding),
                entry_controls,
                dict(defaults),
                tuple(capabilities),
                max_input_assets,
                max_reference_assets,
                structured,
                kind,
                role_values,
                fixed_recipe,
                bool(lora_supported),
                dict(operation_defaults or {}),
            )
        )

    def _register_builtin_novelai(self) -> None:
        engine_key = "novelai"
        self._engine(engine_key, "NovelAI", "remote_image")
        family_defs = (
            ("v5-full", "NovelAI V5 Full", NOVELAI_V5_FULL_MODEL_ID),
            ("v5-curated", "NovelAI V5 Curated", NOVELAI_V5_CURATED_MODEL_ID),
            ("v4.5-full", "NovelAI V4.5 Full", NOVELAI_V4_5_MODEL_ID),
        )
        for family_key, family_label, canonical_model_id in family_defs:
            config = NovelAIImageConfig(model_id=canonical_model_id)
            structured = novelai_structured_capabilities(canonical_model_id)
            sampler_default = config.sampler or "k_euler_ancestral"
            noise_schedule_default = config.noise_schedule or "karras"
            defaults = {name: getattr(config, name) for name in ("width", "height", "steps", "quality_toggle", "scale")}
            if config.params_version is not None:
                defaults.update({"params_version": config.params_version})
            defaults.update(
                {
                    "sampler": sampler_default,
                    "quality_toggle": config.quality_toggle,
                    "cfg_rescale": 0.0,
                    "decrisper": False,
                    "smea": "none",
                }
            )
            if canonical_model_id == NOVELAI_V4_5_MODEL_ID:
                defaults["noise_schedule"] = noise_schedule_default
            controls = (
                _control("width", "Width", "integer", default=config.width, minimum=64, maximum=2048, step=64),
                _control("height", "Height", "integer", default=config.height, minimum=64, maximum=2048, step=64),
                _control("steps", "Steps", "integer", default=config.steps, minimum=1, maximum=28, step=1),
                _control("scale", "Guidance", "number", default=config.scale, minimum=0, maximum=50, step=0.1),
                _control(
                    "sampler",
                    "Sampler",
                    "select",
                    default=sampler_default,
                    options=(
                        "k_euler_ancestral",
                        "k_euler",
                        "k_dpmpp_2m",
                        "k_dpmpp_2s_ancestral",
                        "k_dpmpp_sde",
                        "k_dpmpp_2m_sde",
                        "ddim",
                    ),
                ),
                _control(
                    "quality_toggle",
                    "Add Quality Tags",
                    "boolean",
                    default=config.quality_toggle,
                ),
                _control(
                    "cfg_rescale",
                    "Prompt Guidance Rescale",
                    "number",
                    default=0.0,
                    minimum=0.0,
                    maximum=1.0,
                    step=0.02,
                ),
                _control("decrisper", "Decrisper", "boolean", default=False),
                _control(
                    "smea",
                    "SMEA",
                    "select",
                    default="none",
                    options=("none", "SMEA", "SMEA+DYN"),
                ),
            )
            if canonical_model_id == NOVELAI_V4_5_MODEL_ID:
                controls = controls + (
                    _control(
                        "noise_schedule",
                        "Noise Schedule",
                        "select",
                        default=noise_schedule_default,
                        options=("native", "karras", "exponential", "polyexponential"),
                    ),
                )
            self._family(
                engine_key,
                family_key,
                family_label,
                "remote_image",
                controls=controls,
                defaults=defaults,
            )
            self._append_model(
                engine_key=engine_key,
                family_key=family_key,
                family_label=family_label,
                model_key=canonical_model_id,
                model_label=family_label,
                executor_kind="remote_image",
                provider_id=NOVELAI_PROVIDER_ID,
                provider_model_id=canonical_model_id,
                external_model_id=config.api_model_id or NOVELAI_DEFAULT_API_MODEL_ID,
                workflow_binding={},
                controls=controls,
                defaults=defaults,
                capabilities=("text_to_image",),
                max_input_assets=IMAGE_MAX_TOTAL_INPUT_ASSETS,
                # V5 は Workbench の総入力上限まで参照可能。V4.5 は従来の3枚。
                max_reference_assets=(
                    3 if canonical_model_id == NOVELAI_V4_5_MODEL_ID
                    else IMAGE_MAX_TOTAL_INPUT_ASSETS
                ),
                supported_attachment_roles=("reference",),
                structured_capabilities=structured,
                kind="novelai_builtin",
            )
    def _register_builtin_qwen_image21(self) -> None:
        engine, family = "local_diffusers", "qwen-image-2.1"
        label = "Qwen-Image-2.1 · 7B（ローカル / 研究・評価用）"
        controls = (
            _control("width", "幅", "number", default=1024, minimum=256, maximum=2048, step=32),
            _control("height", "高さ", "number", default=1024, minimum=256, maximum=2048, step=32),
            _control("steps", "Steps", "number", default=40, minimum=1, maximum=80, step=1),
            _control("scale", "Guidance（標準 1）", "number", default=1.0, minimum=1.0, maximum=10.0, step=0.1),
            _control("alpha_output", "背景を透過（RGBA PNG）", "boolean", default=False),
        )
        defaults = {"width": 1024, "height": 1024, "steps": 40, "scale": 1.0, "alpha_output": False}
        self._engine(engine, "ローカル Diffusers", "remote_image")
        self._family(engine, family, label, "remote_image", controls=controls, defaults=defaults)
        self._append_model(
            engine_key=engine, family_key=family, family_label=label,
            model_key=QWEN_IMAGE21_MODEL_ID, model_label=label,
            executor_kind="remote_image", transport="local", provider_family="qwen",
            provider_id=QWEN_IMAGE21_PROVIDER_ID, provider_model_id=QWEN_IMAGE21_MODEL_ID,
            external_model_id=None, workflow_binding={}, controls=controls, defaults=defaults,
            capabilities=("text_to_image", "reference_edit", "alpha_output"),
            max_input_assets=10, max_reference_assets=10,
            structured_capabilities=ImageStructuredCapabilities(alpha_output=True),
            supported_attachment_roles=("reference",), kind="qwen_image21_builtin",
        )
        anyangle_label = "Qwen-Image-2.1 + AnyAngle（カメラ角度転写 / ローカル）"
        anyangle_controls = (
            _control("width", "幅", "number", default=1024, minimum=256, maximum=2048, step=32),
            _control("height", "高さ", "number", default=1024, minimum=256, maximum=2048, step=32),
            _control("steps", "Steps", "number", default=40, minimum=20, maximum=80, step=1),
        )
        anyangle_defaults = {
            "width": 1024,
            "height": 1024,
            "steps": 40,
            "scale": QWEN_IMAGE21_ANYANGLE_SCALE,
            "alpha_output": False,
        }
        anyangle_recipe = ImageFixedRecipe(
            recipe_id=QWEN_IMAGE21_ANYANGLE_RECIPE_ID,
            prompt=QWEN_IMAGE21_ANYANGLE_PROMPT,
            prompt_editable=False,
            input_slots=(
                ImageInputSlotSpec(
                    role="camera_guide",
                    label="Camera guide",
                    description="Blender、Tripo、Gaussian Splat、3Dモデルなどからレンダーした目的カメラ角度。",
                    image_number=1,
                    required=True,
                    min_items=1,
                    max_items=1,
                ),
                ImageInputSlotSpec(
                    role="source_image",
                    label="Original image",
                    description="キャラクター、画風、衣装、背景を維持する元の高品質画像。",
                    image_number=2,
                    required=True,
                    min_items=1,
                    max_items=1,
                ),
            ),
            fixed_parameters=ImageFixedRecipeParameters(
                lora_strength=1.0,
                scale=QWEN_IMAGE21_ANYANGLE_SCALE,
            ),
            notices=(
                "Image 1がカメラガイド、Image 2が元画像",
                "3Dガイドの空間配置や顔が崩れている場合、出力も崩れやすい",
                "LoRA強度とCFGは固定",
            ),
        )
        self._append_model(
            engine_key=engine,
            family_key=family,
            family_label=label,
            model_key=QWEN_IMAGE21_ANYANGLE_MODEL_ID,
            model_label=anyangle_label,
            executor_kind="remote_image",
            transport="local",
            provider_family="qwen",
            default_for_provider=False,
            provider_id=QWEN_IMAGE21_PROVIDER_ID,
            provider_model_id=QWEN_IMAGE21_ANYANGLE_MODEL_ID,
            external_model_id=None,
            workflow_binding={},
            controls=anyangle_controls,
            defaults=anyangle_defaults,
            capabilities=("reference_edit", "camera_angle_transfer"),
            max_input_assets=2,
            max_reference_assets=2,
            structured_capabilities=ImageStructuredCapabilities(),
            supported_attachment_roles=("camera_guide", "source_image"),
            kind="qwen_image21_anyangle",
            fixed_recipe=anyangle_recipe,
        )

    def _register_builtin_cloud(self) -> None:
        """Register the two native cloud image selections.

        Public descriptors contain opaque IDs and semantic controls only.  The
        provider IDs and wire model IDs stay in the server-owned entry and are
        returned only through ``resolve`` to the worker/API composition root.
        """

        openai_engine = "openai"
        self._engine(openai_engine, "OpenAI", "remote_image")
        openai_family = "gpt-image-2"
        openai_family_label = "ChatGPT API · GPT Image 2"
        openai_controls = (
            _control("quality", "Quality", "select", default="medium", options=("low", "medium", "high")),
            _control("size", "Size", "select", default="1024x1024", options=("1024x1024", "1536x1024", "1024x1536")),
            _control("aspect_ratio", "Aspect ratio", "select", default="1:1", options=CHATGPT_BROWSER_IMAGE_ASPECT_RATIOS),
            _control("output_format", "Output format", "select", default="png", options=("png",)),
        )
        self._family(openai_engine, openai_family, openai_family_label, "remote_image", controls=openai_controls, defaults={"quality": "medium", "size": "1024x1024", "aspect_ratio": "1:1", "output_format": "png"})
        self._append_model(
            engine_key=openai_engine,
            family_key=openai_family,
            family_label=openai_family_label,
            model_key=OPENAI_IMAGE_MODEL_ID,
            model_label=openai_family_label,
            executor_kind="remote_image",
            provider_id=OPENAI_IMAGE_PROVIDER_ID,
            provider_model_id=OPENAI_IMAGE_MODEL_ID,
            external_model_id=None,
            transport="api",
            provider_family="chatgpt",
            workflow_binding={},
            controls=openai_controls,
            defaults={"quality": "medium", "size": "1024x1024", "aspect_ratio": "1:1", "output_format": "png"},
            capabilities=("text_to_image", "reference_edit", "inpaint"),
            max_input_assets=4,
            max_reference_assets=3,
            structured_capabilities=ImageStructuredCapabilities(inpaint_mode="native"),
            supported_attachment_roles=("reference",),
            kind="openai_builtin",
        )

        gemini_engine = "google"
        self._engine(gemini_engine, "Google Gemini", "remote_image")
        gemini_family = "gemini-3.1-flash-image"
        gemini_family_label = "Gemini API · Gemini 3.1 Flash Image"
        gemini_controls = (
            _control("image_size", "Image size", "select", default="1K", options=("1K",)),
            _control("aspect_ratio", "Aspect ratio", "select", default="1:1", options=GEMINI_IMAGE_ASPECT_RATIOS),
            _control("output_format", "Output format", "select", default="png", options=("png",)),
        )
        self._family(gemini_engine, gemini_family, gemini_family_label, "remote_image", controls=gemini_controls, defaults={"image_size": "1K", "aspect_ratio": "1:1", "output_format": "png"})
        self._append_model(
            engine_key=gemini_engine,
            family_key=gemini_family,
            family_label=gemini_family_label,
            model_key=GEMINI_IMAGE_MODEL_ID,
            model_label=gemini_family_label,
            executor_kind="remote_image",
            provider_id=GEMINI_IMAGE_PROVIDER_ID,
            provider_model_id=GEMINI_IMAGE_MODEL_ID,
            external_model_id=None,
            transport="api",
            provider_family="gemini",
            workflow_binding={},
            controls=gemini_controls,
            defaults={"image_size": "1K", "aspect_ratio": "1:1", "output_format": "png"},
            capabilities=("text_to_image", "reference_edit"),
            max_input_assets=3,
            max_reference_assets=3,
            structured_capabilities=ImageStructuredCapabilities(),
            supported_attachment_roles=("reference",),
            kind="gemini_builtin",
        )

    def _register_builtin_bfl(self) -> None:
        label = "BFL API · FLUX 3 Image"
        controls = (
            _control("resolution", "解像度", "select", default="1k", options=BFL_IMAGE_RESOLUTIONS),
            _control("aspect_ratio", "縦横比", "select", default="1:1", options=BFL_IMAGE_ASPECT_RATIOS),
            _control("grounding", "外部検索による補助", "boolean", default=False),
            _control("safety_tolerance", "安全性の許容度", "integer", default=4, minimum=0, maximum=4, step=1),
        )
        self._engine(BFL_IMAGE_PROVIDER_ID, "Black Forest Labs", "remote_image")
        self._family(BFL_IMAGE_PROVIDER_ID, BFL_IMAGE_MODEL_ID, label, "remote_image", controls=controls, defaults=BFL_IMAGE_DEFAULTS)
        self._append_model(
            engine_key=BFL_IMAGE_PROVIDER_ID, family_key=BFL_IMAGE_MODEL_ID,
            family_label=label, model_key=BFL_IMAGE_MODEL_ID, model_label=label,
            executor_kind="remote_image", provider_id=BFL_IMAGE_PROVIDER_ID,
            provider_model_id=BFL_IMAGE_MODEL_ID, external_model_id=None,
            transport="api", provider_family="bfl", workflow_binding={},
            controls=controls, defaults=BFL_IMAGE_DEFAULTS,
            capabilities=("text_to_image", "reference_edit", "region_layout", "region_edit"),
            max_input_assets=10, max_reference_assets=10,
            structured_capabilities=BFL_REGION_CAPABILITIES,
            supported_attachment_roles=("reference",), kind="bfl_builtin",
        )

    def _register_builtin_browser(self) -> None:
        """Register browser-operated ChatGPT and Nano Banana selections.

        These rows intentionally sit beside their API alternatives.  Browser
        readiness is injected as a safe status projection, so a missing
        browser session never becomes an API credential error and never
        causes an implicit API fallback.
        """

        chatgpt_engine = "chatgpt"
        self._engine(chatgpt_engine, "ChatGPT", "remote_image")
        chatgpt_family = "chatgpt-web-images"
        chatgpt_family_label = "ChatGPT Web · Image generation"
        chatgpt_controls = (
            _control("aspect_ratio", "Aspect ratio", "select", default="1:1", options=OPENAI_IMAGE_ASPECT_RATIOS),
        )
        self._family(
            chatgpt_engine,
            chatgpt_family,
            chatgpt_family_label,
            "remote_image",
            controls=chatgpt_controls,
            defaults={"aspect_ratio": "1:1"},
        )
        self._append_model(
            engine_key=chatgpt_engine,
            family_key=chatgpt_family,
            family_label=chatgpt_family_label,
            model_key=CHATGPT_BROWSER_MODEL_ID,
            model_label=chatgpt_family_label,
            executor_kind="remote_image",
            provider_id=CHATGPT_BROWSER_PROVIDER_ID,
            provider_model_id=CHATGPT_BROWSER_MODEL_ID,
            external_model_id=None,
            transport="browser",
            provider_family="chatgpt",
            default_for_provider=True,
            workflow_binding={},
            controls=chatgpt_controls,
            defaults={"aspect_ratio": "1:1"},
            capabilities=("text_to_image", "reference_edit"),
            max_input_assets=3,
            max_reference_assets=3,
            # Native mask editing is not available through the browser lane;
            # references remain the only declared attachment role.
            structured_capabilities=ImageStructuredCapabilities(inpaint_mode="unsupported"),
            supported_attachment_roles=("reference",),
            kind="chatgpt_browser",
        )

        gemini_engine = "gemini"
        self._engine(gemini_engine, "Gemini", "remote_image")
        gemini_family = "nano-banana-web"
        gemini_family_label = "Nano Banana Web · Image generation"
        gemini_controls = (
            _control("aspect_ratio", "Aspect ratio", "select", default="1:1", options=GEMINI_IMAGE_ASPECT_RATIOS),
        )
        self._family(
            gemini_engine,
            gemini_family,
            gemini_family_label,
            "remote_image",
            controls=gemini_controls,
            defaults={"aspect_ratio": "1:1"},
        )
        self._append_model(
            engine_key=gemini_engine,
            family_key=gemini_family,
            family_label=gemini_family_label,
            model_key=GEMINI_BROWSER_MODEL_ID,
            model_label=gemini_family_label,
            executor_kind="remote_image",
            provider_id=GEMINI_BROWSER_PROVIDER_ID,
            provider_model_id=GEMINI_BROWSER_MODEL_ID,
            external_model_id=None,
            transport="browser",
            provider_family="gemini",
            default_for_provider=True,
            workflow_binding={},
            controls=gemini_controls,
            defaults={"aspect_ratio": "1:1"},
            capabilities=("text_to_image", "reference_edit"),
            max_input_assets=3,
            max_reference_assets=3,
            # Nano Banana Web currently has no native mask control.
            structured_capabilities=ImageStructuredCapabilities(inpaint_mode="unsupported"),
            supported_attachment_roles=("reference",),
            kind="gemini_browser",
        )

    def _register_builtin_comfy(self) -> None:
        engine_key = "comfyui-local"
        self._engine(engine_key, "ComfyUI Local", "comfy")
        controls: tuple[ImageControlSpec, ...] = (
            _control("width", "Width", "integer", default=1024, minimum=64, maximum=4096, step=64),
            _control("height", "Height", "integer", default=1024, minimum=64, maximum=4096, step=64),
            _control("seed", "Seed", "integer", default=0, minimum=0, maximum=9223372036854775807),
            _control("steps", "Steps", "integer", default=28, minimum=1, maximum=150),
            _control("cfg", "Guidance", "number", default=7.0, minimum=0, maximum=30, step=0.1),
            _control("denoise", "Denoise", "number", default=1.0, minimum=0, maximum=1, step=0.01),
        )
        family_key = "sdxl-illustrious"
        family_label = "SDXL / Illustrious"
        self._family(engine_key, family_key, family_label, "comfy", workflow_binding={"workflow": "builtin_sdxl"}, controls=controls)
        options = comfy_checkpoint_options(self.capabilities) if self.capabilities is not None else ()
        if self.capabilities is not None:
            options = tuple(
                option
                for option in options
                if _is_builtin_sdxl_checkpoint_name(
                    comfy_checkpoint_name_for_model(option.model_id, self.capabilities) or option.label
                )
            )
        samplers = comfy_sampler_options(self.capabilities) if self.capabilities is not None else ()
        schedulers = comfy_scheduler_options(self.capabilities) if self.capabilities is not None else ()
        local_inpaint_ready = bool(
            self.capabilities is not None
            and self.capabilities.available
            and _LOCAL_INPAINT_NODE_CLASSES.issubset(set(self.capabilities.node_classes))
        )
        local_regional_ready = bool(
            self.capabilities is not None
            and self.capabilities.available
            and _LOCAL_REGIONAL_NODE_CLASSES.issubset(set(self.capabilities.node_classes))
        )
        quality_availability = image_quality_availability_payload(self.capabilities, workflow_kind="sdxl")
        controlnet_ready = bool(quality_availability.get("controlnet", {}).get("available"))
        local_capabilities = tuple(
            sorted(
                _STANDARD_NODE_CLASSES
                | (_LOCAL_REGIONAL_NODE_CLASSES if local_regional_ready else frozenset())
                | (_LOCAL_INPAINT_NODE_CLASSES if local_inpaint_ready else frozenset())
            )
        )
        local_structured_capabilities = ImageStructuredCapabilities(
            # Local SDXL consumes the normalized region for the graph while
            # retaining the provider-neutral center in immutable semantics.
            # Mark positioning as supported as well so the shared semantic
            # validator accepts a slot carrying both center and region.
            multi_character=local_regional_ready,
            max_character_prompts=3 if local_regional_ready else 0,
            character_positioning=local_regional_ready,
            character_region_fallback=local_regional_ready,
            per_character_negative_prompt=local_regional_ready,
            inpaint_mode="fallback" if local_inpaint_ready else "unsupported",
            inpaint_strength=local_inpaint_ready,
        )
        local_max_input_assets = max(2 if local_inpaint_ready else 0, 1 if controlnet_ready else 0)
        local_max_reference_assets = 1 if controlnet_ready else 0
        local_supported_attachment_roles = ("pose_structure",) if controlnet_ready else ()
        dynamic_controls = controls + (
            _control("sampler_name", "Sampler", "select", default=(samplers[0].label if samplers else "euler"), options=tuple({"option_id": item.option_id, "label": item.label} for item in samplers)),
            _control("scheduler", "Scheduler", "select", default=(schedulers[0].label if schedulers else "normal"), options=tuple({"option_id": item.option_id, "label": item.label} for item in schedulers)),
        )
        if not options:
            # Keep the local engine visible in the unified selector even when
            # ComfyUI is offline or has no checkpoint inventory.  The opaque
            # placeholder is never executable; `_issues_for` projects the
            # concrete comfy_unavailable/required_node_missing reason.
            self._append_model(
                engine_key=engine_key,
                family_key=family_key,
                family_label=family_label,
                model_key="__unavailable_checkpoint__",
                model_label="No live checkpoint available",
                executor_kind="comfy",
                provider_id=None,
                provider_model_id=None,
                external_model_id=None,
                workflow_binding={"workflow": "builtin_sdxl"},
                controls=dynamic_controls,
                defaults={},
                capabilities=tuple(sorted(_STANDARD_NODE_CLASSES)),
                max_input_assets=0,
                kind="comfy_checkpoint",
            )
            return
        for option in options:
            raw_checkpoint_name = comfy_checkpoint_name_for_model(option.model_id, self.capabilities) if self.capabilities is not None else None
            raw_checkpoint_name = raw_checkpoint_name or option.label
            # Keep the opaque selection identity stable across platforms: the
            # live provider enum may use Windows ``\\`` separators, while the
            # canonical model identity has always used safe ``/`` separators.
            # Store the raw spelling separately for the graph binder below.
            canonical_checkpoint_name = raw_checkpoint_name.replace("\\", "/")
            selection_id = deterministic_image_id("ims", f"{engine_key}:{family_key}:{canonical_checkpoint_name}")
            defaults = {"checkpoint": option.model_id}
            if sdxl_checkpoint_defaults is not None:
                tuned, _label, _source = sdxl_checkpoint_defaults({}, raw_checkpoint_name)
                defaults.update({key: value for key, value in tuned.items() if key != "checkpoint"})
            entry = next((item for item in self._entries if item.selection_id == selection_id), None)
            if entry is not None:
                # Refresh the optional inpaint projection when a live Comfy
                # capability snapshot changes, while preserving the exact
                # model/selection identity and prior model-missing behavior.
                if entry.kind == "comfy_checkpoint":
                    self._entries[self._entries.index(entry)] = replace(
                        entry,
                        capabilities=local_capabilities,
                        max_input_assets=local_max_input_assets,
                        max_reference_assets=local_max_reference_assets,
                        structured_capabilities=local_structured_capabilities,
                        supported_attachment_roles=local_supported_attachment_roles,
                    )
                continue
            self._append_model(engine_key=engine_key, family_key=family_key, family_label=family_label, model_key=canonical_checkpoint_name, model_label=option.label, executor_kind="comfy", provider_id=None, provider_model_id=raw_checkpoint_name, external_model_id=None, workflow_binding={"workflow": "builtin_sdxl"}, controls=dynamic_controls, defaults=defaults, capabilities=local_capabilities, max_input_assets=local_max_input_assets, max_reference_assets=local_max_reference_assets, structured_capabilities=local_structured_capabilities, supported_attachment_roles=local_supported_attachment_roles, kind="comfy_checkpoint", public_model_id=option.model_id)

    def _register_builtin_ph3_image(self) -> None:
        engine_key = "comfyui-local"
        if engine_key not in self._engine_labels:
            self._engine(engine_key, "ComfyUI Local", "comfy")
        controls = (
            _control("width", "幅", "integer", default=2048, minimum=64, maximum=8192, step=32),
            _control("height", "高さ", "integer", default=2048, minimum=64, maximum=8192, step=32),
            _control("seed", "Seed", "integer", default=0, minimum=0, maximum=9223372036854775807),
            _control("prompt_upsampling_enabled", "プロンプト拡張", "boolean", default=True),
        )
        self._family(engine_key, PH3_IMAGE_FAMILY_KEY, "P-H3-Image · MiniMax-H3", "comfy", workflow_binding={"workflow": PH3_IMAGE_WORKFLOW}, controls=controls)
        runtime_name = live_ph3_image_asset(self.capabilities, "unet") or PH3_IMAGE_ASSETS["unet"][2].rsplit("/", 1)[-1]
        entry = next((item for item in self._entries if item.selection_id == PH3_IMAGE_SELECTION_ID), None)
        if entry is not None:
            self._entries[self._entries.index(entry)] = replace(entry, provider_model_id=runtime_name)
            return
        self._append_model(
            engine_key=engine_key, family_key=PH3_IMAGE_FAMILY_KEY, family_label="P-H3-Image · MiniMax-H3",
            model_key=PH3_IMAGE_MODEL_KEY, model_label="P-H3-Image W4A8 · 画像生成・参照編集 / 8step",
            executor_kind="comfy", provider_id=None, provider_model_id=runtime_name, external_model_id=None,
            workflow_binding={"workflow": PH3_IMAGE_WORKFLOW}, controls=controls, defaults=PH3_IMAGE_DEFAULTS,
            capabilities=tuple(sorted(PH3_IMAGE_REQUIRED_NODES)), max_input_assets=PH3_IMAGE_MAX_INPUTS,
            max_reference_assets=PH3_IMAGE_MAX_INPUTS, supported_attachment_roles=("reference",),
            structured_capabilities=ImageStructuredCapabilities(image_to_image=False, inpaint_mode="unsupported", vibe_transfer=False, region_layout=False),
            kind="comfy_ph3_image", public_model_id=PH3_IMAGE_MODEL_ID, lora_supported=False,
        )

    def _register_builtin_flux3_klein(self) -> None:
        """Register both exact Klein variants independently of SDXL entries.

        The official graph is a separate native Flux 3 workflow.  Keeping
        this registration independent means an unavailable/empty SDXL
        checkpoint enum cannot hide the two opaque Klein selections, and a
        missing distilled file does not make the Base variant unavailable (or
        vice versa).
        """

        engine_key = "comfyui-local"
        if engine_key not in self._engine_labels:
            self._engine(engine_key, "ComfyUI Local", "comfy")
        controls: tuple[ImageControlSpec, ...] = (
            _control("width", "Width", "integer", default=1024, minimum=64, maximum=4096, step=16),
            _control("height", "Height", "integer", default=1024, minimum=64, maximum=4096, step=16),
            _control("seed", "Seed", "integer", default=0, minimum=0, maximum=9223372036854775807),
            # The official TextGenerate node is server-owned.  The UI may
            # toggle it, while the exact W4A8 model is resolved from the live
            # Comfy inventory and recorded in execution provenance.
            _control("prompt_upsampling_enabled", "Prompt upsampling", "boolean", default=True),
            _control("face_refine_enabled", "Face refine", "boolean", default=False),
            _control("hand_refine_enabled", "Hand refine", "boolean", default=False),
        )
        self._family(
            engine_key,
            FLUX3_KLEIN_FAMILY_KEY,
            "FLUX.3 Image Klein 5.6B",
            "comfy",
            workflow_binding={"workflow": FLUX3_KLEIN_WORKFLOW},
            controls=controls,
        )
        structured = ImageStructuredCapabilities(
            region_layout=True,
            region_edit=True,
            region_operations=("create", "keep", "move", "replace", "remove"),
            # Generic reference editing is exposed through the native graph;
            # a typed diffusion ``ImageToImageSpec`` is intentionally not
            # declared until the graph/worker contract implements strength
            # and noise semantics end to end.
            image_to_image=False,
            inpaint_mode="unsupported",
            vibe_transfer=False,
        )
        for profile in FLUX3_KLEIN_PROFILES:
            required_nodes = tuple(sorted(flux3_klein_required_nodes(profile)))
            runtime_unet = flux3_klein_live_model_name(
                self.capabilities,
                profile,
                node="UNETLoader",
                field="unet_name",
            )
            runtime_name = runtime_unet or profile.filename
            profile_controls = controls + (
                _control(
                    "steps",
                    "Steps",
                    "integer",
                    default=profile.default_steps,
                    minimum=1,
                    maximum=150,
                ),
                _control(
                    "cfg",
                    "Guidance",
                    "number",
                    default=profile.default_cfg,
                    minimum=0,
                    maximum=30,
                    step=0.1,
                ),
            )
            entry = next(
                (
                    item
                    for item in self._entries
                    if item.selection_id == profile.selection_id
                ),
                None,
            )
            if entry is not None:
                self._entries[self._entries.index(entry)] = replace(
                    entry,
                    controls=profile_controls,
                    provider_model_id=runtime_name,
                    capabilities=required_nodes,
                    max_input_assets=FLUX3_KLEIN_MAX_REFERENCES,
                    max_reference_assets=FLUX3_KLEIN_MAX_REFERENCES,
                    structured_capabilities=structured,
                    supported_attachment_roles=("reference",),
                    lora_supported=False,
                )
                continue
            self._append_model(
                engine_key=engine_key,
                family_key=FLUX3_KLEIN_FAMILY_KEY,
                family_label="FLUX.3 Image Klein 5.6B",
                model_key=profile.model_key,
                model_label=profile.label,
                executor_kind="comfy",
                provider_id=None,
                provider_model_id=runtime_name,
                external_model_id=None,
                workflow_binding={"workflow": FLUX3_KLEIN_WORKFLOW},
                controls=profile_controls,
                defaults=profile.defaults,
                capabilities=required_nodes,
                max_input_assets=FLUX3_KLEIN_MAX_REFERENCES,
                max_reference_assets=FLUX3_KLEIN_MAX_REFERENCES,
                structured_capabilities=structured,
                supported_attachment_roles=("reference",),
                kind="comfy_flux3_klein",
                public_model_id=profile.model_id,
                lora_supported=False,
            )

    def _register_builtin_qwen_image21_comfy(self) -> None:
        """Register the four native Qwen-Image-2.1 Comfy profiles.

        The opaque engine/family/model/selection IDs are derived from the
        same canonical keys the core profile module uses, so a resolved
        catalog selection round-trips through
        ``resolve_qwen_image21_comfy_profile`` unchanged.  Availability is
        computed per profile in ``_issues_for`` from the core live
        missing-component contract; no live enum value is ever resolved
        into the entry identity, and the pinned dedicated LoRA is part of
        the profile rather than a generic LoRA option.
        """

        engine_key = "comfyui-local"
        if engine_key not in self._engine_labels:
            self._engine(engine_key, "ComfyUI Local", "comfy")
        family_label = "Qwen-Image-2.1（ComfyUI / ローカル）"
        labels = {
            "qwen21-comfy-normal": "Qwen-Image-2.1 標準（ComfyUI）",
            "qwen21-comfy-noct-v4": "Qwen-Image-2.1 Noct V4（ComfyUI）",
            "qwen21-comfy-noct-anime-v1": "Qwen-Image-2.1 Noct Anime V1（ComfyUI）",
            "qwen21-comfy-thesealpacas-v2": "Qwen-Image-2.1 + TheseAlpacas LoRA V2（ComfyUI）",
        }
        family_controls: tuple[ImageControlSpec, ...] = (
            _control("width", "幅", "integer", default=1024, minimum=256, maximum=2048, step=32),
            _control("height", "高さ", "integer", default=1024, minimum=256, maximum=2048, step=32),
            _control("seed", "Seed", "integer", minimum=0, maximum=18446744073709551615),
            _control("steps", "Steps", "integer", default=40, minimum=1, maximum=80, step=1),
            _control("cfg", "Guidance", "number", default=1.0, minimum=1.0, maximum=10.0, step=0.1),
        )
        self._family(
            engine_key,
            QWEN_IMAGE21_COMFY_FAMILY_ID,
            family_label,
            "comfy",
            controls=family_controls,
        )
        for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
            controls: tuple[ImageControlSpec, ...] = (
                _control("width", "幅", "integer", default=profile.default_width, minimum=256, maximum=2048, step=32),
                _control("height", "高さ", "integer", default=profile.default_height, minimum=256, maximum=2048, step=32),
                _control("seed", "Seed", "integer", minimum=0, maximum=18446744073709551615),
                _control("steps", "Steps", "integer", default=profile.default_steps, minimum=1, maximum=80, step=1),
                _control("cfg", "Guidance", "number", default=profile.default_cfg, minimum=1.0, maximum=10.0, step=0.1),
            )
            defaults: dict[str, Any] = {
                "width": profile.default_width,
                "height": profile.default_height,
                "steps": profile.default_steps,
                "cfg": profile.default_cfg,
                "sampler_name": profile.sampler_name,
                "scheduler": profile.scheduler,
                "denoise": profile.denoise,
            }
            if profile.has_lora:
                controls = controls + (
                    _control("lora_strength", "専用LoRA強度", "number", default=profile.lora_strength_default, minimum=0.0, maximum=2.0, step=0.05),
                )
                defaults["lora_strength"] = profile.lora_strength_default
            # The license facts stay visible in the public label: the base
            # weights are non-commercial research/evaluation only, and the
            # dedicated LoRA has Civitai author permissions.
            label = f"{labels[profile.key]}（{profile.license}・非商用）"
            if profile.has_lora:
                label = f"{label} / LoRA: Civitai作者許諾"
            required_nodes = tuple(
                sorted(
                    set(qwen_image21_comfy_required_nodes(profile, operation=QWEN_IMAGE21_COMFY_T2I_OPERATION))
                    | set(qwen_image21_comfy_required_nodes(profile, operation=QWEN_IMAGE21_COMFY_EDIT_OPERATION))
                )
            )
            self._append_model(
                engine_key=engine_key,
                family_key=QWEN_IMAGE21_COMFY_FAMILY_ID,
                family_label=family_label,
                model_key=profile.key,
                model_label=label,
                executor_kind="comfy",
                provider_id=None,
                provider_model_id=profile.provider_model_id,
                external_model_id=None,
                transport="local",
                provider_family="qwen",
                workflow_binding={"workflow": profile.workflow},
                controls=controls,
                defaults=defaults,
                operation_defaults={"image_edit": {"cfg": profile.edit_default_cfg}},
                capabilities=required_nodes,
                max_input_assets=10,
                max_reference_assets=10,
                structured_capabilities=ImageStructuredCapabilities(),
                supported_attachment_roles=("reference",),
                kind="comfy_qwen_image21",
                lora_supported=False,
            )

    def _register_builtin_moss_image(self) -> None:
        """Register native MOSS-Image selections independently of SDXL/Anima."""

        engine_key = "comfyui-local"
        if engine_key not in self._engine_labels:
            self._engine(engine_key, "ComfyUI Local", "comfy")
        controls: tuple[ImageControlSpec, ...] = (
            _control("width", "Width", "integer", default=1024, minimum=64, maximum=4096, step=16),
            _control("height", "Height", "integer", default=1024, minimum=64, maximum=4096, step=16),
            _control("seed", "Seed", "integer", default=0, minimum=0, maximum=9223372036854775807),
        )
        self._family(
            engine_key,
            MOSS_IMAGE_FAMILY_KEY,
            "MOSS-Image",
            "comfy",
            workflow_binding={"workflow": MOSS_IMAGE_WORKFLOW},
            controls=controls,
        )
        structured = ImageStructuredCapabilities(
            image_to_image=False,
            inpaint_mode="unsupported",
            vibe_transfer=False,
            region_layout=False,
        )
        for profile in MOSS_IMAGE_PROFILES:
            required_nodes = tuple(sorted(moss_image_required_nodes(profile)))
            runtime_unet = moss_image_live_model_name(
                self.capabilities,
                profile,
                node="UNETLoader",
                field="unet_name",
            )
            runtime_name = runtime_unet or profile.filename
            profile_controls = controls + (
                _control(
                    "steps",
                    "Steps",
                    "integer",
                    default=profile.default_steps,
                    minimum=profile.default_steps if profile.is_dmd else 1,
                    maximum=profile.default_steps if profile.is_dmd else 150,
                ),
                _control(
                    "cfg",
                    "Guidance",
                    "number",
                    default=profile.default_cfg,
                    minimum=profile.default_cfg if profile.is_dmd else 0,
                    maximum=profile.default_cfg if profile.is_dmd else 30,
                    step=1.0 if profile.is_dmd else 0.1,
                ),
            )
            if profile.is_snapref:
                profile_controls += tuple(
                    _control(name, label, "number", default=default, minimum=0, maximum=maximum, step=0.05)
                    for (name, (default, maximum)), label in zip(
                        MOSS_SNAPREF_CONTROL_RANGES.items(),
                        ("SnapRef Strength", "SnapRef Fidelity", *(f"Reference {index} Weight" for index in range(1, profile.max_reference_assets + 1))),
                        strict=True,
                    )
                )
            supported_roles = ("reference",) if profile.max_reference_assets else ()
            entry = next(
                (
                    item
                    for item in self._entries
                    if item.selection_id == profile.selection_id
                ),
                None,
            )
            if entry is not None:
                self._entries[self._entries.index(entry)] = replace(
                    entry,
                    controls=profile_controls,
                    provider_model_id=runtime_name,
                    capabilities=required_nodes,
                    max_input_assets=profile.max_reference_assets,
                    max_reference_assets=profile.max_reference_assets,
                    structured_capabilities=structured,
                    supported_attachment_roles=supported_roles,
                    lora_supported=profile.is_dmd,
                )
                continue
            self._append_model(
                engine_key=engine_key,
                family_key=MOSS_IMAGE_FAMILY_KEY,
                family_label="MOSS-Image",
                model_key=profile.model_key,
                model_label=profile.label,
                executor_kind="comfy",
                provider_id=None,
                provider_model_id=runtime_name,
                external_model_id=None,
                workflow_binding={"workflow": MOSS_IMAGE_WORKFLOW},
                controls=profile_controls,
                defaults=profile.defaults,
                capabilities=required_nodes,
                max_input_assets=profile.max_reference_assets,
                max_reference_assets=profile.max_reference_assets,
                structured_capabilities=structured,
                supported_attachment_roles=supported_roles,
                kind="comfy_moss_image_dmd" if profile.is_dmd else "comfy_moss_image",
                public_model_id=profile.model_id,
                lora_supported=profile.is_dmd,
            )

    def _register_builtin_moss_serenity(self) -> None:
        """Register Serenity's separate native INT8 family and presets."""

        engine_key = "comfyui-local"
        if engine_key not in self._engine_labels:
            self._engine(engine_key, "ComfyUI Local", "comfy")
        family_controls: tuple[ImageControlSpec, ...] = (
            _control("seed", "Seed", "integer", default=0, minimum=0, maximum=9223372036854775807),
        )
        self._family(
            engine_key,
            MOSS_SERENITY_FAMILY_KEY,
            "MOSS Serenity",
            "comfy",
            workflow_binding={"workflow": MOSS_SERENITY_WORKFLOW},
            controls=family_controls,
        )
        structured = ImageStructuredCapabilities(
            image_to_image=False,
            inpaint_mode="unsupported",
            vibe_transfer=False,
            region_layout=False,
        )
        for profile in MOSS_SERENITY_PROFILES:
            profile_controls_base: tuple[ImageControlSpec, ...] = (
                _control("width", "Width", "integer", default=profile.default_width, minimum=64, maximum=4096, step=16),
                _control("height", "Height", "integer", default=profile.default_height, minimum=64, maximum=4096, step=16),
                *family_controls,
            )
            required_nodes = tuple(sorted(moss_image_required_nodes(profile)))
            runtime_unet = moss_image_live_model_name(
                self.capabilities,
                profile,
                node="UNETLoader",
                field="unet_name",
            )
            runtime_name = runtime_unet or profile.filename
            profile_controls = profile_controls_base + (
                _control(
                    "steps",
                    "Steps",
                    "integer",
                    default=profile.default_steps,
                    minimum=profile.default_steps,
                    maximum=profile.default_steps,
                ),
                _control(
                    "cfg",
                    "Guidance",
                    "number",
                    default=profile.default_cfg,
                    minimum=profile.default_cfg,
                    maximum=profile.default_cfg,
                    step=0.1,
                ),
            )
            entry = next(
                (item for item in self._entries if item.selection_id == profile.selection_id),
                None,
            )
            if entry is not None:
                self._entries[self._entries.index(entry)] = replace(
                    entry,
                    controls=profile_controls,
                    provider_model_id=runtime_name,
                    capabilities=required_nodes,
                    max_input_assets=MOSS_IMAGE_MAX_REFERENCES,
                    max_reference_assets=MOSS_IMAGE_MAX_REFERENCES,
                    structured_capabilities=structured,
                    supported_attachment_roles=(),
                    lora_supported=profile.uses_dmd_lora,
                )
                continue
            self._append_model(
                engine_key=engine_key,
                family_key=MOSS_SERENITY_FAMILY_KEY,
                family_label="MOSS Serenity",
                model_key=profile.model_key,
                model_label=profile.label,
                executor_kind="comfy",
                provider_id=None,
                provider_model_id=runtime_name,
                external_model_id=None,
                workflow_binding={"workflow": MOSS_SERENITY_WORKFLOW},
                controls=profile_controls,
                defaults=profile.defaults,
                capabilities=required_nodes,
                max_input_assets=MOSS_IMAGE_MAX_REFERENCES,
                max_reference_assets=MOSS_IMAGE_MAX_REFERENCES,
                structured_capabilities=structured,
                supported_attachment_roles=(),
                kind="comfy_moss_serenity",
                public_model_id=profile.model_id,
                lora_supported=profile.uses_dmd_lora,
            )

    def _register_builtin_moss_kaloscope(self) -> None:
        """Expose only the named-artist and weighted-mix MOSS Base lanes."""

        engine_key = "comfyui-local"
        if engine_key not in self._engine_labels:
            self._engine(engine_key, "ComfyUI Local", "comfy")
        family_controls: tuple[ImageControlSpec, ...] = (
            _control("width", "Width", "integer", default=512, minimum=64, maximum=4096, step=16),
            _control("height", "Height", "integer", default=512, minimum=64, maximum=4096, step=16),
            _control("seed", "Seed", "integer", default=0, minimum=0, maximum=9223372036854775807),
        )
        self._family(
            engine_key,
            MOSS_KALOSCOPE_FAMILY_KEY,
            "Kaloscope MOSS · Base BF16",
            "comfy",
            workflow_binding={"workflow": MOSS_KALOSCOPE_ARTIST_WORKFLOW},
            controls=family_controls,
        )
        structured = ImageStructuredCapabilities(
            image_to_image=False,
            inpaint_mode="unsupported",
            vibe_transfer=False,
            region_layout=False,
        )
        for profile in MOSS_KALOSCOPE_PROFILES:
            if profile.is_kaloscope_reference:
                style_controls = (
                    _control("steps", "Steps", "integer", default=profile.default_steps, minimum=1, maximum=150),
                    _control("cfg", "Text CFG", "number", default=profile.default_cfg, minimum=0, maximum=30, step=0.1),
                    _control("style_strength", "Style strength", "number", default=1.0, minimum=0.0, maximum=1.0, step=0.05),
                )
            else:
                artist_control = (
                    _control(
                        "artist_tags",
                        "Weighted artists",
                        "textarea",
                        default=profile.artist_tags,
                    )
                    if profile.is_kaloscope_mix
                    else _control(
                        "artist_name",
                        "Artist name or alias",
                        "text",
                        default=profile.artist_name,
                    )
                )
                style_controls = (
                    _control("steps", "Steps", "integer", default=profile.default_steps, minimum=1, maximum=150),
                    _control("cfg", "Text CFG", "number", default=profile.default_cfg, minimum=0, maximum=30, step=0.1),
                    artist_control,
                )
            profile_controls = family_controls + style_controls
            required_nodes = tuple(sorted(moss_image_required_nodes(profile)))
            runtime_unet = moss_image_live_model_name(
                self.capabilities,
                profile,
                node="UNETLoader",
                field="unet_name",
            )
            runtime_name = runtime_unet or profile.filename
            entry = next((item for item in self._entries if item.selection_id == profile.selection_id), None)
            if entry is not None:
                self._entries[self._entries.index(entry)] = replace(
                    entry,
                    controls=profile_controls,
                    provider_model_id=runtime_name,
                    capabilities=required_nodes,
                    max_input_assets=1 if profile.is_kaloscope_reference else 0,
                    max_reference_assets=1 if profile.is_kaloscope_reference else 0,
                    structured_capabilities=structured,
                    supported_attachment_roles=("reference",) if profile.is_kaloscope_reference else (),
                    lora_supported=False,
                )
                continue
            self._append_model(
                engine_key=engine_key,
                family_key=MOSS_KALOSCOPE_FAMILY_KEY,
                family_label="Kaloscope MOSS · Base BF16",
                model_key=profile.model_key,
                model_label=profile.label,
                executor_kind="comfy",
                provider_id=None,
                provider_model_id=runtime_name,
                external_model_id=None,
                workflow_binding={"workflow": profile.workflow},
                controls=profile_controls,
                defaults=profile.defaults,
                capabilities=required_nodes,
                max_input_assets=1 if profile.is_kaloscope_reference else 0,
                max_reference_assets=1 if profile.is_kaloscope_reference else 0,
                structured_capabilities=structured,
                supported_attachment_roles=("reference",) if profile.is_kaloscope_reference else (),
                kind="comfy_moss_image",
                public_model_id=profile.model_id,
                lora_supported=False,
            )

    def _register_builtin_anima(self) -> None:
        """明示Anima profileをモデル単位で登録し、既存Cat TowerのIDを保持する。"""

        engine_key = "comfyui-local"
        if engine_key not in self._engine_labels:
            self._engine(engine_key, "ComfyUI Local", "comfy")
        controls: tuple[ImageControlSpec, ...] = (
            _control("width", "Width", "integer", default=1536, minimum=64, maximum=4096, step=64),
            _control("height", "Height", "integer", default=1280, minimum=64, maximum=4096, step=64),
            _control("seed", "Seed", "integer", default=0, minimum=0, maximum=9223372036854775807),
            _control("steps", "Steps", "integer", default=30, minimum=1, maximum=150),
            _control("cfg", "Guidance", "number", default=4.0, minimum=0, maximum=30, step=0.1),
            _control("denoise", "Denoise", "number", default=1.0, minimum=0, maximum=1, step=0.01),
        )
        samplers = comfy_sampler_options(self.capabilities) if self.capabilities is not None else ()
        schedulers = comfy_scheduler_options(self.capabilities) if self.capabilities is not None else ()
        reference_patch_ready = any(
            inspect_reference(self.capabilities, patch_id).ready
            for patch_id in (ANYTEST_ID, INPAINT_ID)
        )
        reference_default = default_reference_patch(self.capabilities)
        reference_option_label = (
            "Anima Kawai LLLite (one reference image)"
            if reference_patch_ready
            else "Anima Kawai LLLite unavailable until its node/patch is detected (fail-closed)"
        )
        controls = controls + (
            _control("sampler_name", "Sampler", "select", default="er_sde", options=tuple({"option_id": item.option_id, "label": item.label} for item in samplers)),
            _control("scheduler", "Scheduler", "select", default="simple", options=tuple({"option_id": item.option_id, "label": item.label} for item in schedulers)),
            # Input assets are supplied through the typed request
            # ``input_asset_ids`` field.  These controls only carry opaque
            # semantic intent; worker-side preflight resolves the concrete
            # ModelPatchLoader enum and staged Comfy input name.
            _control(
                "reference_mode",
                "Reference mode",
                "select",
                default=ANIMA_REFERENCE_MODE_NONE,
                options=(
                    {"option_id": ANIMA_REFERENCE_MODE_NONE, "label": "Text only"},
                    {
                        "option_id": ANIMA_REFERENCE_MODE_LLLITE,
                        "label": reference_option_label,
                    },
                ),
            ),
            _control(
                "reference_patch_id",
                "Reference adapter",
                "select",
                default=reference_default,
                options=reference_options(self.capabilities),
            ),
            _control("reference_v2_strength", "Adapter strength", "number", default=1.0, minimum=0, maximum=2, step=0.05),
            _control("reference_v2_guidance", "Reference guidance", "number", default=4.5, minimum=0, maximum=20, step=0.1),
            _control("reference_v2_end", "Reference end", "number", default=1.0, minimum=0, maximum=1, step=0.01),
            _control("reference_v2_correction", "Correction", "select", default="apg", options=tuple({"option_id": x, "label": x} for x in ("apg", "rescale", "none"))),
            _control("reference_strength", "Reference strength", "number", default=0.8, minimum=-10, maximum=10, step=0.01),
            _control("reference_start_percent", "Reference start", "number", default=0.0, minimum=0, maximum=1, step=0.001),
            _control("reference_end_percent", "Reference end", "number", default=1.0, minimum=0, maximum=1, step=0.001),
        )
        unet_values = (
            (self.capabilities.node_input_enums or {}).get("UNETLoader", {}).get("unet_name", ())
            if self.capabilities is not None else ()
        )
        base_nodes = ("UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage")
        for profile in ANIMA_MODEL_PROFILES:
            defaults = dict(profile.defaults)
            profile_controls = controls
            snapref_profile = True
            v2_status = inspect_reference_v2(self.capabilities)
            snapref_status = inspect_snapref(self.capabilities, SNAPREF_ADAPTER_ID)
            snapref_v2s_status = inspect_snapref_v2s(self.capabilities)
            supported_patches = tuple(patch for patch, supported in (
                (ANYTEST_ID, profile.reference_supported), (INPAINT_ID, profile.kawai_inpaint_supported),
            ) if supported)
            profile_reference_ready = any(inspect_reference(self.capabilities, patch).ready for patch in supported_patches) or snapref_status.ready or snapref_v2s_status.ready or v2_status.ready
            if supported_patches:
                defaults["reference_patch_id"] = default_reference_patch(self.capabilities, supported_patches)
                profile_controls = tuple(
                    control.model_copy(update={"options": tuple(option for option in control.options if option.option_id in supported_patches)})
                    if control.control_id == "reference_patch_id" else control
                    for control in profile_controls
                )
            else:
                profile_controls = tuple(
                    control.model_copy(update={"options": tuple(option for option in control.options if option.option_id != ANIMA_REFERENCE_MODE_LLLITE)})
                    if control.control_id == "reference_mode" else control
                    for control in controls
                    if control.control_id not in {"reference_patch_id", "reference_strength", "reference_start_percent", "reference_end_percent"}
                )
            if snapref_profile:
                label = "SnapRef char · snapref_v1b.safetensors · one reference image"
                if not snapref_status.ready:
                    label += " - " + snapref_status.message
                profile_controls = tuple(
                    control.model_copy(update={"options": (*control.options, ImageControlOption(option_id=SNAPREF_MODE, label=label))})
                    if control.control_id == "reference_mode" else control
                    for control in profile_controls
                )
            if snapref_v2s_status.ready:
                profile_controls = tuple(
                    control.model_copy(update={"options": (*control.options, ImageControlOption(option_id=SNAPREF_V2S_MODE, label="SnapRef v2s PRE1 (Style / Character / Character & Style)"))})
                    if control.control_id == "reference_mode" else control
                    for control in profile_controls
                ) + (
                    _control("snapref_mode", "SnapRef mode", "select", default="Style", options=tuple({"option_id": mode, "label": mode} for mode in SNAPREF_V2S_MODES)),
                    _control("snapref_fidelity", "SnapRef Fidelity", "number", default=1.0, minimum=0, maximum=1, step=0.05),
                    *(_control(f"snapref_strength_{i}", f"Reference {i} Strength", "number", default=1.0, minimum=0, maximum=2, step=0.05) for i in range(1, 9)),
                )
            v2_label = "Anima Ref Adapter v2 · recommended: Base v1.0, er_sde 30 steps, CFG 4.5, guidance 4.5, apg; other models unverified"
            if not v2_status.ready:
                v2_label += " - " + v2_status.message
            profile_controls = tuple(
                control.model_copy(update={"options": (*control.options, ImageControlOption(option_id=V2_MODE, label=v2_label[:240]))})
                if control.control_id == "reference_mode" else control
                for control in profile_controls
            )
            role_ref_base = profile.filename == "anima-base-v1.0.safetensors"
            role_ref_statuses = {
                mode: inspect_role_ref_kv(self.capabilities, mode, profile.filename)
                for mode in sorted(ROLE_REF_KV_MODES)
            } if role_ref_base else {}
            if role_ref_base:
                labels = {
                    "anima_role_ref_kv_v2": "Role Ref KV v2 (official) - character",
                    "anima_role_ref_kv_v3": "Role Ref KV v3 (official) - character + optional pose",
                    "anima_role_ref_kv_sdpose": "Role Ref KV SDPose - v3 (clkara)",
                }
                options = tuple(
                    ImageControlOption(option_id=mode, label=(labels[mode] + (" - " + status.message if not status.ready else ""))[:240])
                    for mode, status in role_ref_statuses.items() if status.ready
                )
                profile_controls = tuple(
                    control.model_copy(update={"options": (*control.options, *options)})
                    if control.control_id == "reference_mode" else control
                    for control in profile_controls
                ) + (_control("reference_role_ref_kv_strength", "Role Ref KV strength", "number", default=1.0, minimum=0.0, maximum=2.0, step=0.05),)
            profile_controls = tuple(
                control.model_copy(update={"default": defaults[control.control_id]})
                if control.control_id in defaults else control
                for control in profile_controls
            )
            binding = {"workflow": profile.workflow}
            self._family(engine_key, profile.family_key, profile.family_label, "comfy", workflow_binding=binding, controls=profile_controls, defaults=defaults)
            matches = anima_inventory_matches(profile, unet_values)
            # 選択IDは固定filename由来。実行名だけexact raw enumへ更新する。
            runtime_name = matches[0] if len(matches) == 1 else profile.filename
            nodes = base_nodes + (ANIMA_LAVENDER_EXTRA_NODES if profile.workflow == ANIMA_LAVENDER_WORKFLOW else ())
            role_ref_ready = any(status.ready for status in role_ref_statuses.values())
            pose_ref_ready = any(role_ref_statuses.get(mode) and role_ref_statuses[mode].ready for mode in (
                "anima_role_ref_kv_v3", "anima_role_ref_kv_sdpose",
            ))
            reference_count = 8 if snapref_v2s_status.ready else (2 if pose_ref_ready else (1 if profile_reference_ready or role_ref_ready else 0))
            reference_roles = ("reference", "pose_structure") if pose_ref_ready else (("reference",) if reference_count else ())
            selection_id = deterministic_image_id("ims", f"{engine_key}:{profile.family_key}:{profile.filename}")
            entry = next((item for item in self._entries if item.selection_id == selection_id), None)
            if entry is not None:
                self._entries[self._entries.index(entry)] = replace(
                    entry, controls=profile_controls, defaults=defaults,
                    provider_model_id=runtime_name, capabilities=nodes,
                    max_input_assets=reference_count, max_reference_assets=reference_count,
                    supported_attachment_roles=reference_roles,
                )
                continue
            self._append_model(
                engine_key=engine_key, family_key=profile.family_key, family_label=profile.family_label,
                model_key=profile.filename, model_label=profile.label, executor_kind="comfy",
                provider_id=None, provider_model_id=runtime_name, external_model_id=None,
                workflow_binding=binding, controls=profile_controls, defaults=defaults,
                capabilities=nodes, max_input_assets=reference_count,
                max_reference_assets=reference_count, kind="comfy_anima",
                supported_attachment_roles=reference_roles,
            )

    def register_engine(self, descriptor: ImageEngineDescriptor | None = None, *, key: str | None = None, label: str | None = None, executor_kind: Literal["remote_image", "comfy"] = "comfy") -> str:
        """Register a future engine without changing catalog resolution code."""

        if descriptor is not None:
            key = key or descriptor.engine_id
            label = label or descriptor.label
            executor_kind = descriptor.executor_kind  # type: ignore[assignment]
        if not key or not label:
            raise ValueError("engine key and label are required")
        if not _KEY_RE.fullmatch(key):
            raise ValueError("invalid engine key")
        engine_id, _ = self._engine(key, label, executor_kind)
        return engine_id

    def register_family(self, descriptor: ImageFamilyDescriptor | None = None, *, engine_key: str | None = None, key: str | None = None, label: str | None = None, executor_kind: Literal["remote_image", "comfy"] = "comfy", controls: Sequence[ImageControlSpec] = (), defaults: Mapping[str, Any] | None = None, workflow_binding: Mapping[str, Any] | None = None) -> str:
        if descriptor is not None:
            engine_key = engine_key or descriptor.engine_id
            key = key or descriptor.family_id
            label = label or descriptor.label
            executor_kind = descriptor.executor_kind  # type: ignore[assignment]
            controls = descriptor.controls
            defaults = descriptor.defaults
            workflow_binding = descriptor.workflow_binding
        if not engine_key or not key or not label:
            raise ValueError("family engine/key/label are required")
        if engine_key not in self._engine_labels:
            self.register_engine(key=engine_key, label=engine_key, executor_kind=executor_kind)
        family_id, _ = self._family(engine_key, key, label, executor_kind, workflow_binding=workflow_binding, controls=controls, defaults=defaults)
        return family_id

    def register_model(
        self,
        descriptor: ImageModelDescriptor | None = None,
        *,
        engine_key: str | None = None,
        family_key: str | None = None,
        engine_id: str | None = None,
        family_id: str | None = None,
        key: str | None = None,
        label: str | None = None,
        executor_kind: Literal["remote_image", "comfy"] = "comfy",
        provider_id: str | None = None,
        provider_model_id: str | None = None,
        external_model_id: str | None = None,
        workflow_binding: Mapping[str, Any] | None = None,
        controls: Sequence[ImageControlSpec] = (),
        defaults: Mapping[str, Any] | None = None,
        capabilities: Sequence[str] = (),
        max_input_assets: int = 0,
        max_reference_assets: int = 0,
        structured_capabilities: ImageStructuredCapabilities | Mapping[str, Any] | None = None,
        supported_attachment_roles: Sequence[str | ImageAttachmentRole | Mapping[str, Any]] = (),
    ) -> str:
        """Register a future model/checkpoint without changing API logic.

        Callers may use canonical ``engine_key``/``family_key`` values or the
        opaque IDs from descriptors.  Concrete provider values remain server
        fields and are never added to the public descriptor.
        """

        if descriptor is not None:
            engine_id = engine_id or descriptor.engine_id
            family_id = family_id or descriptor.family_id
            key = key or descriptor.model_id
            label = label or descriptor.label
            executor_kind = descriptor.executor_kind  # type: ignore[assignment]
            controls = descriptor.controls
            defaults = descriptor.defaults
            capabilities = descriptor.capabilities
            max_input_assets = descriptor.max_input_assets
            max_reference_assets = descriptor.max_reference_assets
            structured_capabilities = descriptor.structured_capabilities
            supported_attachment_roles = descriptor.supported_attachment_roles
        if engine_key is None and engine_id is not None:
            engine_key = next((name for name, item in self._engine_labels.items() if item[0] == engine_id), None)
        if family_key is None and family_id is not None:
            found = self._family_keys.get(family_id)
            if found:
                engine_key = engine_key or found[0]
                family_key = found[1]
        if not engine_key or not family_key or not key or not label:
            raise ValueError("model engine/family/key/label are required")
        if engine_key not in self._engine_labels:
            self.register_engine(key=engine_key, label=engine_key, executor_kind=executor_kind)
        expected_family_id = deterministic_image_id("ifm", f"{engine_key}:{family_key}")
        if expected_family_id not in self._family_meta:
            self.register_family(engine_key=engine_key, key=family_key, label=family_key, executor_kind=executor_kind, controls=controls, defaults=defaults, workflow_binding=workflow_binding)
        family_label = self._family_meta[expected_family_id][1]
        self._append_model(engine_key=engine_key, family_key=family_key, family_label=family_label, model_key=key, model_label=label, executor_kind=executor_kind, provider_id=provider_id, provider_model_id=provider_model_id, external_model_id=external_model_id, workflow_binding=workflow_binding or self._family_meta[expected_family_id][3], controls=controls or self._family_meta[expected_family_id][4], defaults=defaults or self._family_meta[expected_family_id][5], capabilities=capabilities, max_input_assets=max_input_assets, max_reference_assets=max_reference_assets, structured_capabilities=structured_capabilities, supported_attachment_roles=supported_attachment_roles, kind="future", public_model_id=descriptor.model_id if descriptor is not None else None)
        return self._entries[-1].model_id

    def _issues_for(self, entry: _CatalogEntry) -> tuple[ImageAvailabilityIssue, ...]:
        issues: list[ImageAvailabilityIssue] = []
        if entry.transport == "browser":
            status = self.browser_status.get(entry.provider_id or "")
            # ``available`` is only an operator hint. The effective browser
            # probe must also attest that the browser/MCP surface is ready;
            # accepting a marker-only ``available=true`` would make a stale
            # or disconnected desktop look executable.
            browser_ready = isinstance(status, Mapping) and status.get("browser_ready") is True
            available = isinstance(status, Mapping) and status.get("available") is True and browser_ready
            if not available:
                reason_code = str(status.get("reason_code") or "").strip() if isinstance(status, Mapping) else ""
                if reason_code not in {"browser_connection_required", "browser_login_required", "browser_unavailable"}:
                    connected = status.get("connected") if isinstance(status, Mapping) else None
                    logged_in = status.get("logged_in") if isinstance(status, Mapping) else None
                    if status is None or connected is False or not browser_ready:
                        reason_code = "browser_connection_required"
                    elif logged_in is False:
                        reason_code = "browser_login_required"
                    else:
                        reason_code = "browser_unavailable"
                message_by_code = {
                    "browser_connection_required": "The browser session for this image provider is not connected.",
                    "browser_login_required": "Log in to this image provider in the browser before generating.",
                    "browser_unavailable": "Browser image generation is currently unavailable.",
                }
                action_by_code = {
                    "browser_connection_required": "Connect the logged-in browser session and refresh the catalog.",
                    "browser_login_required": "Log in to the provider in the browser and refresh the catalog.",
                    "browser_unavailable": "Restore the browser image-generation session and refresh the catalog.",
                }
                issues.append(ImageAvailabilityIssue(code=reason_code, message=message_by_code[reason_code], action=action_by_code[reason_code], retryable=True))
        elif entry.kind == "qwen_image21_builtin":
            if self.qwen_image21_issue is not None:
                issues.append(ImageAvailabilityIssue(
                    code=self.qwen_image21_issue,
                    message="Qwen-Image-2.1の公式重みまたは専用推論環境が未準備です。",
                    action="scripts/setup-qwen-image21.ps1とモデル取得を完了し、一覧を更新してください。",
                    retryable=True,
                ))
        elif entry.kind == "qwen_image21_anyangle":
            if self.qwen_image21_anyangle_issue is not None:
                code = self.qwen_image21_anyangle_issue
                if code in {"model_missing", "connection_failed"}:
                    message = "Qwen-Image-2.1の公式重みまたは専用推論環境が未準備です。"
                    action = "scripts/setup-qwen-image21.ps1とモデル取得を完了し、一覧を更新してください。"
                elif code == "lora_missing":
                    message = "AnyAngle adapter is missing."
                    action = "Install the AnyAngle adapter and refresh the catalog."
                elif code == "lora_invalid":
                    message = "AnyAngle adapter receipt or runtime support is invalid."
                    action = "Reinstall the AnyAngle adapter and refresh the catalog."
                else:
                    message = "AnyAngle adapter is unavailable."
                    action = "Refresh the catalog after repairing the AnyAngle adapter."
                issues.append(ImageAvailabilityIssue(
                    code=code,
                    message=message,
                    action=action,
                    retryable=True,
                ))
        elif entry.kind == "novelai_builtin":
            if not self.novelai_credential_configured:
                issues.append(ImageAvailabilityIssue(code="credential_missing", message="NovelAI credential is not configured.", action="Set NOVELAI_PERSISTENT_API_TOKEN in the repository root .env, then restart with stop.bat and run.bat."))
            elif self.novelai_credential_valid is False:
                issues.append(ImageAvailabilityIssue(code="credential_invalid", message="NovelAI credential could not be validated.", action="Reconnect NovelAI from the server settings.", retryable=True))
        elif entry.kind == "openai_builtin":
            if not self.openai_credential_configured:
                issues.append(ImageAvailabilityIssue(code="credential_missing", message="OpenAI image API is disabled or its credential is not configured.", action="Paid API: explicitly set GENERATION_STUDIO_OPENAI_IMAGES_ENABLED=true and OPENAI_API_KEY in .env, then restart."))
        elif entry.kind == "gemini_builtin":
            if not self.gemini_credential_configured:
                issues.append(ImageAvailabilityIssue(code="credential_missing", message="Gemini image credential is not configured.", action="Set GEMINI_API_KEY in the repository root .env, then restart with stop.bat and run.bat."))
        elif entry.kind == "bfl_builtin":
            if not self.bfl_credential_configured:
                issues.append(ImageAvailabilityIssue(code="credential_missing", message="BFL APIキーが未設定です。", action="管理者設定からBFL APIキーを保存してください。"))
        elif entry.kind == "comfy_ph3_image":
            missing = ph3_image_missing_components(self.capabilities)
            if missing:
                first = missing[0]
                code = "comfy_unavailable" if first == "comfy_unavailable" else "model_missing" if ".safetensors" in first else "required_node_missing"
                issues.append(ImageAvailabilityIssue(code=code, message=f"P-H3-Image の依存が不足しています: {first}", action="対応ComfyUI本体・専用4モデルを導入し、実機検証後に再読込してください。", retryable=True))
        elif entry.kind == "comfy_flux3_klein":
            missing = flux3_klein_missing_components(self.capabilities, entry.model_key)
            if missing == ("comfy_unavailable",):
                issues.append(ImageAvailabilityIssue(code="comfy_unavailable", message="Local ComfyUI is unavailable.", action="Start ComfyUI 0.41+ and refresh the catalog.", retryable=True))
            elif missing:
                first = missing[0]
                if first.startswith("ambiguous:"):
                    issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message="FLUX.3 Image Klein has ambiguous live model enum paths.", action="Keep one exact model enum path for each Klein file and refresh the catalog."))
                elif first.startswith(("UNETLoader.unet_name=", "CLIPLoader.clip_name=", "VAELoader.vae_name=")):
                    issues.append(ImageAvailabilityIssue(code="model_missing", message=f"FLUX.3 Image Klein model asset is missing from the live ComfyUI inventory: {first.split('=', 1)[1]}.", action="Install the exact Klein INT8 model files and refresh the catalog."))
                else:
                    issues.append(ImageAvailabilityIssue(code="required_node_missing", message=f"ComfyUI is missing a required FLUX.3 Image Klein node: {first}.", action="Update ComfyUI to 0.41+ and refresh the live object_info catalog."))
        elif entry.kind == "comfy_qwen_image21":
            profile = QWEN_IMAGE21_COMFY_PROFILES.get(entry.model_key)
            if profile is None:
                issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message="Qwen-Image-2.1 Comfy profile is not registered.", action="Refresh the catalog."))
            else:
                missing: list[str] = []
                for operation in QWEN_IMAGE21_COMFY_OPERATIONS:
                    for item in qwen_image21_comfy_missing_components(self.capabilities, profile, operation=operation):
                        if item not in missing:
                            missing.append(item)
                if missing == ["comfy_unavailable"]:
                    issues.append(ImageAvailabilityIssue(code="comfy_unavailable", message="Local ComfyUI is unavailable.", action="Start ComfyUI and refresh the catalog.", retryable=True))
                elif missing:
                    first = missing[0]
                    if first.startswith("ambiguous:"):
                        issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message="Qwen-Image-2.1 Comfy has ambiguous live model enum paths.", action="Keep one exact model enum path for each Qwen-Image-2.1 Comfy file and refresh the catalog."))
                    elif first.startswith("lora="):
                        issues.append(ImageAvailabilityIssue(code="lora_missing", message=f"Qwen-Image-2.1 Comfy dedicated LoRA is missing from the live ComfyUI inventory: {first.split('=', 1)[1]}.", action="Install the exact pinned LoRA file and refresh the catalog."))
                    elif first.startswith(("UNETLoader.unet_name=", "CLIPLoader.clip_name=", "VAELoader.vae_name=")):
                        issues.append(ImageAvailabilityIssue(code="model_missing", message=f"Qwen-Image-2.1 Comfy model asset is missing from the live ComfyUI inventory: {first.split('=', 1)[1]}.", action="Install the exact Qwen-Image-2.1 Comfy model files and refresh the catalog."))
                    else:
                        issues.append(ImageAvailabilityIssue(code="required_node_missing", message=f"ComfyUI is missing a required Qwen-Image-2.1 Comfy node or schema fact: {first}.", action="Update ComfyUI and refresh the live object_info catalog."))
        elif entry.kind in {"comfy_moss_image", "comfy_moss_image_dmd", "comfy_moss_serenity"}:
            profile = moss_image_profile_for_model_key(entry.model_key)
            missing = moss_image_missing_components(self.capabilities, profile or entry.model_key)
            if profile is not None and profile.is_serenity:
                missing = missing + moss_image_serenity_missing_capabilities(self.capabilities, profile)
            elif profile is not None and profile.is_kaloscope:
                missing = missing + moss_kaloscope_missing_capabilities(self.capabilities, profile)
            if missing == ("comfy_unavailable",):
                issues.append(ImageAvailabilityIssue(code="comfy_unavailable", message="Local ComfyUI is unavailable.", action="Start ComfyUI 0.41+ and refresh the catalog.", retryable=True))
            elif missing:
                first = missing[0]
                if first.startswith("ambiguous:"):
                    label = "Kaloscope MOSS" if profile is not None and profile.is_kaloscope else "MOSS Serenity" if profile is not None and profile.is_serenity else "MOSS-Image"
                    issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message=f"{label} has ambiguous live model enum paths.", action=f"Keep one exact live enum path for each {label} file and refresh the catalog."))
                elif first == "LoraLoaderModelOnly":
                    issues.append(ImageAvailabilityIssue(code="required_node_missing", message="ComfyUI does not expose the model-only LoRA node required by MOSS Serenity Turbo.", action="Update ComfyUI to a build exposing LoraLoaderModelOnly, then refresh the catalog."))
                elif first.startswith("lora="):
                    issues.append(ImageAvailabilityIssue(code="lora_missing", message="MOSS Serenity Turbo requires the lodestones MOSS-Image Base 8-step DMD LoRA.", action="Install only lodestones/MOSS-Image-Base-8-steps-dmd/lora.safetensors in the ComfyUI LoRA inventory and refresh the catalog."))
                elif first.startswith(("node_input:", "node_enum:")):
                    detail = first.split(":", 1)[1]
                    if profile is not None and profile.is_kaloscope and detail.startswith(("KaloscopeStyleAdapterLoader.checkpoint=", "KaloscopeStyleArtist.bank=", "KaloscopeStyleArtistMix.bank=")):
                        issues.append(ImageAvailabilityIssue(code="model_missing", message=f"Kaloscope MOSS asset is missing from the live ComfyUI inventory: {detail.split('=', 1)[1]}.", action="Install the exact Kaloscope adapter and artist-v1 bank files, then refresh the catalog."))
                    else:
                        label = "Kaloscope MOSS" if profile is not None and profile.is_kaloscope else "MOSS Serenity"
                        issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message=f"{label} native node contract is unavailable: {detail}.", action="Update ComfyUI and install the pinned Kaloscope node when required, then refresh the catalog."))
                elif first.startswith(("UNETLoader.unet_name=", "CLIPLoader.clip_name=", "VAELoader.vae_name=")):
                    label = "Kaloscope MOSS" if profile is not None and profile.is_kaloscope else "MOSS Serenity" if profile is not None and profile.is_serenity else "MOSS-Image"
                    issues.append(ImageAvailabilityIssue(code="model_missing", message=f"{label} model asset is missing from the live ComfyUI inventory: {first.split('=', 1)[1]}.", action=f"Install the exact {label} model files and refresh the catalog."))
                elif first.startswith(("KaloscopeStyleAdapterLoader.checkpoint=", "KaloscopeStyleArtist.bank=", "KaloscopeStyleArtistMix.bank=")):
                    issues.append(ImageAvailabilityIssue(code="model_missing", message=f"Kaloscope MOSS style asset is missing from the live ComfyUI inventory: {first.split('=', 1)[1]}.", action="Install the exact Kaloscope adapter and artist-v1 bank files, then refresh the catalog."))
                else:
                    label = "Kaloscope MOSS" if profile is not None and profile.is_kaloscope else "MOSS Serenity" if profile is not None and profile.is_serenity else "MOSS-Image"
                    issues.append(ImageAvailabilityIssue(code="required_node_missing", message=f"ComfyUI is missing a required {label} node: {first}.", action=f"Update ComfyUI to 0.41+ and refresh the live object_info catalog for {label}."))
        elif entry.kind == "comfy_checkpoint":
            if self.capabilities is None or not self.capabilities.available:
                issues.append(ImageAvailabilityIssue(code="comfy_unavailable", message="Local ComfyUI is unavailable.", action="Start ComfyUI and refresh the catalog.", retryable=True))
            elif not (set(entry.capabilities) - _LOCAL_OPTIONAL_NODE_CLASSES).issubset(set(self.capabilities.node_classes)):
                missing = sorted((set(entry.capabilities) - _LOCAL_OPTIONAL_NODE_CLASSES) - set(self.capabilities.node_classes))
                issues.append(ImageAvailabilityIssue(code="required_node_missing", message=f"ComfyUI is missing a required standard node: {missing[0]}.", action="Install or enable the standard ComfyUI node and refresh the catalog."))
            elif comfy_checkpoint_name_for_model(entry.model_id, self.capabilities) is None:
                issues.append(ImageAvailabilityIssue(code="model_missing", message="The selected checkpoint is no longer in the live ComfyUI inventory.", action="Refresh the catalog and choose an available checkpoint."))
        elif entry.kind == "comfy_anima":
            if self.capabilities is None or not self.capabilities.available:
                issues.append(ImageAvailabilityIssue(code="comfy_unavailable", message="Local ComfyUI is unavailable.", action="Start ComfyUI and refresh the catalog.", retryable=True))
            else:
                missing_nodes = sorted(set(entry.capabilities) - set(self.capabilities.node_classes))
                if missing_nodes:
                    issues.append(ImageAvailabilityIssue(code="required_node_missing", message=f"ComfyUI is missing an Anima node: {missing_nodes[0]}.", action="Install or enable the Anima-compatible node and refresh the catalog."))
                enums = self.capabilities.node_input_enums or {}
                missing_parts = []
                profile = anima_profile_for_checkpoint(entry.provider_model_id or "")
                if profile is not None and len(anima_inventory_matches(profile, enums.get("UNETLoader", {}).get("unet_name", ()))) > 1:
                    issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message="The selected Anima model has ambiguous duplicate inventory paths.", action="Keep one unambiguous model path and refresh the catalog."))
                if profile is not None and profile.workflow == ANIMA_LAVENDER_WORKFLOW and not missing_nodes:
                    inputs = self.capabilities.node_inputs or {}
                    contract_ready = all(required.issubset(set(inputs.get(node, ()))) for node, required in ANIMA_LAVENDER_NODE_INPUTS.items())
                    for name in ("sampler_name", "scheduler"):
                        live_values = enums.get("KSampler", {}).get(name, ())
                        contract_ready = contract_ready and profile.defaults[name] in live_values
                    if not contract_ready:
                        issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message="Lavender workflow node/sampling contract is unavailable.", action="Check the installed node schemas and refresh the catalog."))
                if profile is not None and profile.family_key == "anima-cat-tower-plus" and any(profile.defaults[name] not in enums.get("KSampler", {}).get(name, ()) for name in ("sampler_name", "scheduler")):
                    issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message="Cat Tower Plus base-derived sampling defaults are unavailable.", action="Check the installed Anima-2.9B-compatible runtime and refresh the catalog."))
                live_sampling = enums.get("KSampler", {})
                if (
                    profile is not None
                    and profile.workflow != ANIMA_LAVENDER_WORKFLOW
                    and profile.family_key != "anima-cat-tower-plus"
                    and isinstance(live_sampling, Mapping)
                    and "KSampler" in enums
                ):
                    # KSampler全体が無い旧capability snapshotは従来互換で
                    # 保留するが、明示されたpartial schemaはfail-closedにする。
                    missing_sampling = next(
                        (
                            name
                            for name in ("sampler_name", "scheduler")
                            if profile.defaults.get(name) not in enums.get("KSampler", {}).get(name, ())
                        ),
                        None,
                    )
                    if missing_sampling is not None:
                        issues.append(ImageAvailabilityIssue(code="workflow_unavailable", message="Anima profile sampling defaults are unavailable in the live KSampler enum.", action="Check the installed ComfyUI sampler/scheduler enum and refresh the catalog."))
                if entry.provider_model_id not in set(enums.get("UNETLoader", {}).get("unet_name", ())):
                    missing_parts.append(entry.provider_model_id or "animaCatTower_v01.safetensors")
                if "qwen_3_06b_base.safetensors" not in set(enums.get("CLIPLoader", {}).get("clip_name", ())):
                    missing_parts.append("qwen_3_06b_base.safetensors")
                if "qwen_image_vae.safetensors" not in set(enums.get("VAELoader", {}).get("vae_name", ())):
                    missing_parts.append("qwen_image_vae.safetensors")
                if missing_parts:
                    issues.append(ImageAvailabilityIssue(code="model_missing", message=f"Anima model part is missing from the live ComfyUI inventory: {missing_parts[0]}.", action="Refresh ComfyUI model paths and the catalog."))
        return tuple(issues)

    def _recommendation_for_entry(
        self,
        entry: _CatalogEntry,
        *,
        base_model_label: str | None,
        roots: Callable[[], tuple[Path, ...]],
    ) -> ImageRecommendationProjection:
        raw = next(
            (
                self.recommendation_metadata[resource_id]
                for resource_id in (entry.selection_id, entry.model_id)
                if resource_id in self.recommendation_metadata
            ),
            None,
        )
        if raw is None and entry.executor_kind == "comfy" and entry.provider_model_id:
            metadata, reason = model_recommendation_metadata(
                entry.provider_model_id,
                entry.selection_id,
                roots=_lazy_model_roots(roots),
            )
            if metadata is not None:
                raw = {
                    "source_ref": metadata.source_ref,
                    "revision": metadata.revision,
                    "settings": dict(metadata.settings),
                    "positive_prompt": metadata.positive_prompt,
                    "negative_prompt": metadata.negative_prompt,
                    "base_model_label": metadata.base_model_label,
                }
            elif entry.kind == "comfy_anima":
                builtin = lavender_author_recommendation_metadata(
                    entry.provider_model_id,
                    selection_id=entry.selection_id,
                )
                if builtin is not None and (
                    reason == "model_missing"
                    or (
                        reason == "recommendation_sidecar_missing"
                        and not _model_sidecar_present(entry.provider_model_id, roots=roots)
                    )
                ):
                    raw = builtin
        if raw is None:
            return ImageRecommendationProjection(base_model_label=base_model_label)
        data = dict(raw)
        data.setdefault("kind", "catalog_recommendation")
        data.setdefault("resource_kind", "model")
        data.setdefault("resource_id", entry.selection_id)
        try:
            definition = CatalogRecommendationDefinition.model_validate(data)
            return recommendation_projection(definition, base_model_label=base_model_label)
        except (TypeError, ValueError):
            return ImageRecommendationProjection(base_model_label=base_model_label)

    def _recommendation_for_lora(
        self,
        adapter_id: str,
        *,
        base_model_label: str | None,
    ) -> ImageRecommendationProjection:
        raw = self.recommendation_metadata.get(adapter_id)
        if raw is None:
            return ImageRecommendationProjection(base_model_label=base_model_label)
        data = dict(raw)
        data.setdefault("kind", "catalog_recommendation")
        data.setdefault("resource_kind", "lora")
        data.setdefault("resource_id", adapter_id)
        try:
            definition = CatalogRecommendationDefinition.model_validate(data)
            return recommendation_projection(definition, base_model_label=base_model_label)
        except (TypeError, ValueError):
            return ImageRecommendationProjection(base_model_label=base_model_label)

    def snapshot(self, *, capabilities: ComfyCapabilities | None = None, server_time: datetime | None = None) -> ImageCatalogSnapshot:
        if capabilities is not None:
            self.capabilities = capabilities
            # Keep prior entries so a retry against a now-disappeared
            # checkpoint resolves to a typed ``model_missing`` issue instead
            # of silently selecting another live model.
            self._register_builtin_comfy()
            self._register_builtin_anima()
            self._register_builtin_flux3_klein()
            self._register_builtin_ph3_image()
            self._register_builtin_moss_image()
            self._register_builtin_moss_serenity()
            self._register_builtin_moss_kaloscope()
        roots_result: tuple[Path, ...] | Exception | None = None

        def snapshot_roots() -> tuple[Path, ...]:
            nonlocal roots_result
            if roots_result is None:
                try:
                    roots_result = configured_model_roots()
                except (OSError, ValueError, RuntimeError) as exc:
                    roots_result = exc
            if isinstance(roots_result, Exception):
                raise roots_result
            return roots_result

        entries = list(self._entries)
        models: list[ImageModelDescriptor] = []
        selections: list[ImageModelSelection] = []
        by_family: dict[str, list[_CatalogEntry]] = {}
        for entry in entries:
            by_family.setdefault(entry.family_id, []).append(entry)
            issues = self._issues_for(entry)
            requires_metered_confirmation = entry.kind in {"openai_builtin", "gemini_builtin", "bfl_builtin"}
            anima_profile = anima_profile_for_checkpoint(entry.provider_model_id or "") if entry.kind == "comfy_anima" else None
            moss_profile = moss_image_profile_for_model_key(entry.model_key) if entry.kind in {"comfy_moss_image", "comfy_moss_image_dmd", "comfy_moss_serenity"} else None
            base_model_label = _catalog_base_model_label(entry)
            model_recommendation = self._recommendation_for_entry(
                entry,
                base_model_label=base_model_label,
                roots=snapshot_roots,
            )
            quality_controls: tuple[ImageControlSpec, ...] = ()
            quality_availability: Mapping[str, Any] = {}
            if entry.executor_kind == "comfy" and entry.kind not in {"comfy_ph3_image", "comfy_flux3_klein", "comfy_moss_image", "comfy_moss_image_dmd", "comfy_moss_serenity", "comfy_qwen_image21"}:
                workflow_kind = "anima" if entry.kind == "comfy_anima" else "sdxl"
                quality_controls = tuple(
                    ImageControlSpec.model_validate(item)
                    for item in image_quality_controls(self.capabilities, workflow_kind=workflow_kind)
                )
                quality_availability = image_quality_availability_payload(
                    self.capabilities,
                    workflow_kind=workflow_kind,
                )
            projected_controls = entry.controls + quality_controls
            live_lora_options = (
                _moss_dmd_live_lora_options(self.capabilities, moss_profile)
                if moss_profile is not None and moss_profile.uses_dmd_lora
                else tuple(
                    (item.adapter_id, item.label, None)
                    for item in comfy_lora_options(self.capabilities)
                ) if self.capabilities is not None else ()
            )
            lora_options = (
                tuple(
                    ImageLoraOption(
                        adapter_id=adapter_id,
                        label=(moss_profile_lora.label if moss_profile_lora is not None else label),
                        default_strength=default_strength,
                        base_model_label=lora_recommendation.base_model_label,
                        recommendation_available=lora_recommendation.available,
                        recommendation_source_ref=lora_recommendation.source_ref,
                        recommendation_revision=lora_recommendation.revision,
                        recommendation=lora_recommendation if (lora_recommendation.available or lora_recommendation.source_ref or lora_recommendation.base_model_label) else None,
                    )
                    for adapter_id, label, default_strength in live_lora_options
                    for moss_profile_lora in (
                        next((item for item in (moss_profile.dmd_loras if moss_profile is not None and moss_profile.uses_dmd_lora else ()) if item.adapter_id == adapter_id), None),
                    )
                    for lora_recommendation in (
                        self._recommendation_for_lora(
                            adapter_id,
                            base_model_label=None,
                        ),
                    )
                )
                if entry.executor_kind == "comfy"
                and entry.lora_supported
                and self.capabilities is not None
                and self.capabilities.available
                and "LoraLoaderModelOnly" in set(self.capabilities.node_classes)
                and (anima_profile is None or anima_profile.lora_supported)
                else ()
            )
            max_loras = 1 if moss_profile is not None and moss_profile.uses_dmd_lora else 4 if lora_options else 0
            selection_defaults = dict(entry.defaults)
            descriptor = ImageModelDescriptor(model_id=entry.model_id, image_model_selection_id=entry.selection_id, engine_id=entry.engine_id, family_id=entry.family_id, label=entry.model_label, executor_kind=entry.executor_kind, transport=entry.transport, provider_family=entry.provider_family, default_for_provider=entry.default_for_provider, max_input_assets=entry.max_input_assets, max_reference_assets=entry.max_reference_assets, requires_metered_confirmation=requires_metered_confirmation, structured_capabilities=entry.structured_capabilities, supported_attachment_roles=entry.supported_attachment_roles, lora_options=lora_options, max_loras=max_loras, lora_selection_required=entry.kind == "comfy_moss_image_dmd" or bool(moss_profile is not None and moss_profile.requires_dmd_lora), base_model_label=(model_recommendation.base_model_label or base_model_label), recommendation_available=model_recommendation.available, recommendation=(model_recommendation if (model_recommendation.available or model_recommendation.source_ref or model_recommendation.base_model_label) else None), quality_availability=quality_availability, controls=projected_controls, defaults=selection_defaults, operation_defaults=entry.operation_defaults, capabilities=entry.capabilities, fixed_recipe=entry.fixed_recipe, available=not issues, issues=issues)
            models.append(descriptor)
            selections.append(ImageModelSelection(image_model_selection_id=entry.selection_id, engine_id=entry.engine_id, family_id=entry.family_id, model_id=entry.model_id, label=entry.model_label, executor_kind=entry.executor_kind, transport=entry.transport, provider_family=entry.provider_family, default_for_provider=entry.default_for_provider, max_input_assets=entry.max_input_assets, max_reference_assets=entry.max_reference_assets, generic_reference_requires_metered_confirmation=entry.provider_id == NOVELAI_PROVIDER_ID and entry.kind == "novelai_builtin", requires_metered_confirmation=requires_metered_confirmation, structured_capabilities=entry.structured_capabilities, supported_attachment_roles=entry.supported_attachment_roles, lora_options=lora_options, max_loras=max_loras, lora_selection_required=entry.kind == "comfy_moss_image_dmd" or bool(moss_profile is not None and moss_profile.requires_dmd_lora), base_model_label=(model_recommendation.base_model_label or base_model_label), recommendation_available=model_recommendation.available, recommendation=(model_recommendation if (model_recommendation.available or model_recommendation.source_ref or model_recommendation.base_model_label) else None), quality_availability=quality_availability, controls=projected_controls, defaults=selection_defaults, operation_defaults=entry.operation_defaults, fixed_recipe=entry.fixed_recipe, available=not issues, issues=issues))
        families: list[ImageFamilyDescriptor] = []
        for family_id, (engine_key, label, executor_kind, workflow_binding, controls, defaults) in self._family_meta.items():
            family_entries = by_family.get(family_id, [])
            family_issues: list[ImageAvailabilityIssue] = []
            if executor_kind == "comfy" and (self.capabilities is None or not self.capabilities.available):
                family_issues.append(ImageAvailabilityIssue(code="comfy_unavailable", message="Local ComfyUI is unavailable.", action="Start ComfyUI and refresh the catalog.", retryable=True))
            families.append(ImageFamilyDescriptor(family_id=family_id, engine_id=self._engine_labels[engine_key][0], label=label, model_ids=tuple(entry.model_id for entry in family_entries), executor_kind=executor_kind, workflow_binding=workflow_binding, controls=controls, defaults=defaults, available=any(item.available for item in models if item.family_id == family_id), issues=tuple(family_issues)))
        engines: list[ImageEngineDescriptor] = []
        for engine_key, (engine_id, label, executor_kind) in self._engine_labels.items():
            engine_families = [family for family in families if family.engine_id == engine_id]
            engine_issues = tuple(issue for family in engine_families for issue in family.issues)
            engines.append(ImageEngineDescriptor(engine_id=engine_id, label=label, family_ids=tuple(family.family_id for family in engine_families), executor_kind=executor_kind, available=any(family.available for family in engine_families), issues=engine_issues))
        all_issues: list[ImageAvailabilityIssue] = []
        for item in (*engines, *families, *models):
            all_issues.extend(item.issues)
        deduped_issues: list[ImageAvailabilityIssue] = []
        seen_issue_keys: set[tuple[str, str]] = set()
        for issue in all_issues:
            key = (issue.code, issue.message)
            if key not in seen_issue_keys:
                seen_issue_keys.add(key)
                deduped_issues.append(issue)
        all_controls: list[ImageControlSpec] = []
        seen_controls: set[str] = set()
        for item in models:
            for control in item.controls:
                if control.control_id not in seen_controls:
                    seen_controls.add(control.control_id)
                    all_controls.append(control)
        default_payload = {item.image_model_selection_id: dict(item.defaults) for item in selections}
        # Registration order is presentation/internal data, not a default
        # policy. An explicit server-level ChatGPT/Gemini preference selects
        # that provider's browser default even while it is unavailable; the
        # UI must surface the browser issue rather than silently choosing its
        # API sibling. With no explicit preference, preserve the historical
        # NovelAI/local default policy.
        default_selection_id = next(
            (
                selection.image_model_selection_id
                for entry, selection in zip(entries, selections)
                if self.preferred_provider_family
                and entry.provider_family == self.preferred_provider_family
                and entry.transport == "browser"
                and entry.default_for_provider
            ),
            None,
        )
        if default_selection_id is None:
            default_selection_id = next(
                (
                    selection.image_model_selection_id
                    for entry, selection in zip(entries, selections)
                    if entry.kind == "novelai_builtin"
                    and entry.external_model_id == self._default_novelai_api_model_id
                    and selection.available
                ),
                None,
            )
        if default_selection_id is None:
            default_selection_id = next(
                (
                    selection.image_model_selection_id
                    for entry, selection in zip(entries, selections)
                    if entry.kind.startswith("novelai") or entry.kind.startswith("comfy")
                ),
                None,
            )
        if default_selection_id is None:
            default_selection_id = next(
                (item.image_model_selection_id for item in selections if item.available),
                None,
            )
        defaults = {"selections": default_payload}
        if default_selection_id is not None:
            defaults["image_model_selection_id"] = default_selection_id
        provider_defaults = {
            entry.provider_family: selection.image_model_selection_id
            for entry, selection in zip(entries, selections)
            if entry.provider_family and entry.default_for_provider
        }
        return ImageCatalogSnapshot(engines=tuple(engines), families=tuple(families), models=tuple(models), selections=tuple(selections), controls=tuple(all_controls), defaults=defaults, provider_defaults=provider_defaults, preferred_provider_family=self.preferred_provider_family, available=any(item.available for item in selections), issues=tuple(deduped_issues), server_time=server_time or datetime.now(UTC))

    refresh = snapshot
    get_snapshot = snapshot

    def resolve(self, selection: ImageSelectionRequest | Mapping[str, Any] | str, *, capabilities: ComfyCapabilities | None = None) -> ResolvedImageSelection:
        request = selection if isinstance(selection, ImageSelectionRequest) else ImageSelectionRequest(image_model_selection_id=selection) if isinstance(selection, str) else ImageSelectionRequest.model_validate(selection)
        if capabilities is not None:
            self.snapshot(capabilities=capabilities)
        entry: _CatalogEntry | None = None
        if request.image_model_selection_id:
            entry = next((item for item in self._entries if item.selection_id == request.image_model_selection_id), None)
            if entry is None:
                # A few server-side callers retain the model ID rather than
                # the flattened selection ID; accepting it here is safe
                # because both values are opaque and exact-match resolved.
                entry = next((item for item in self._entries if item.model_id == request.image_model_selection_id), None)
        else:
            # IDs are opaque, so resolve through the descriptor mapping rather
            # than attempting to reverse a hash.
            candidates = [item for item in self._entries if item.engine_id == request.engine_id and item.family_id == request.family_id]
            if request.model_id:
                candidates = [item for item in candidates if item.model_id == request.model_id]
            if len(candidates) == 1:
                entry = candidates[0]
        if entry is None:
            raise ValueError("image model selection not found")
        issues = self._issues_for(entry)
        if issues:
            # Preserve a machine-readable issue code for API projection.
            error = ValueError(issues[0].code)
            error.issue = issues[0]
            raise error
        settings = _safe_settings(request.generation_settings)
        if entry.kind == "comfy_qwen_image21":
            from .qwen_image21_comfy_workflows import (
                normalize_qwen_image21_comfy_settings,
            )

            profile = QWEN_IMAGE21_COMFY_PROFILES.get(entry.model_key)
            if profile is None:
                raise ValueError("qwen_image21_comfy_profile_missing")
            mosaic = settings.pop("auto_mosaic_enabled", False)
            if not isinstance(mosaic, bool):
                raise ValueError("auto_mosaic_enabled must be a boolean")
            normalized = normalize_qwen_image21_comfy_settings(
                settings,
                profile=profile,
                operation=QWEN_IMAGE21_COMFY_T2I_OPERATION,
            )
            # Preserve omission for operation-aware API defaults and seed derivation.
            for key in ("seed", "cfg"):
                if key not in settings:
                    normalized.pop(key, None)
            settings = {**normalized, "auto_mosaic_enabled": mosaic}
        if entry.kind == "comfy_ph3_image":
            mosaic = settings.pop("auto_mosaic_enabled", False)
            if not isinstance(mosaic, bool):
                raise ValueError("auto_mosaic_enabled must be a boolean")
            settings = {**normalize_ph3_image_settings(settings), "auto_mosaic_enabled": mosaic}
        if entry.kind in {"comfy_anima", "comfy_flux3_klein"}:
            if entry.kind == "comfy_flux3_klein":
                _validate_flux3_klein_settings(settings, entry.controls)
            if "negative" in settings and "negative_prompt" not in settings:
                settings["negative_prompt"] = settings["negative"]
            settings = {**entry.defaults, **settings}
        if entry.kind == "comfy_moss_image":
            _validate_moss_image_settings(settings, entry.controls, moss_image_profile_for_model_key(entry.model_key), self.capabilities)
            if "negative" in settings and "negative_prompt" not in settings:
                settings["negative_prompt"] = settings["negative"]
            settings = {**entry.defaults, **settings}
        if entry.kind == "comfy_moss_image_dmd":
            profile = moss_image_profile_for_model_key(entry.model_key)
            _validate_moss_image_settings(settings, entry.controls, profile, self.capabilities)
            if "negative" in settings and "negative_prompt" not in settings:
                settings["negative_prompt"] = settings["negative"]
            settings = {**entry.defaults, **settings}
        if entry.kind == "comfy_moss_serenity":
            profile = moss_image_profile_for_model_key(entry.model_key)
            _validate_moss_image_settings(settings, entry.controls, profile, self.capabilities)
            if "negative" in settings and "negative_prompt" not in settings:
                settings["negative_prompt"] = settings["negative"]
            settings = {**entry.defaults, **settings}
        if entry.kind == "bfl_builtin":
            # 既定値の完全pinはregion frameを解決したAPI共通境界で行う。
            normalize_bfl_image_settings({key: value for key, value in settings.items() if key != "auto_mosaic_enabled"})
        return ResolvedImageSelection(image_model_selection_id=entry.selection_id, engine_id=entry.engine_id, family_id=entry.family_id, model_id=entry.model_id, executor_kind=entry.executor_kind, transport=entry.transport, provider_family=entry.provider_family, default_for_provider=entry.default_for_provider, provider_id=entry.provider_id, provider_model_id=entry.provider_model_id, external_model_id=entry.external_model_id, max_input_assets=entry.max_input_assets, max_reference_assets=entry.max_reference_assets, requires_metered_confirmation=entry.kind in {"openai_builtin", "gemini_builtin", "bfl_builtin"}, structured_capabilities=entry.structured_capabilities, supported_attachment_roles=entry.supported_attachment_roles, workflow_binding=entry.workflow_binding, settings=settings, fixed_recipe=entry.fixed_recipe)

    resolve_selection = resolve
    resolve_selection_id = resolve
    resolve_image_model_selection = resolve



def body_repair_anima_selection_id() -> str:
    """Kawai専用Base v1.0の独立selection。旧Cat identityは変更しない。"""

    return deterministic_image_id(
        "ims",
        (
            "comfyui-local:"
            "anima-base-v1:"
            "anima-base-v1.0.safetensors"
        ),
    )


def build_image_catalog(**kwargs: Any) -> ImageCatalogRegistry:
    return ImageCatalogRegistry(**kwargs)


def builtin_image_catalog(**kwargs: Any) -> ImageCatalogRegistry:
    return ImageCatalogRegistry(**kwargs)


def flatten_image_catalog(snapshot: ImageCatalogSnapshot | ImageCatalogRegistry) -> tuple[ImageModelSelection, ...]:
    if isinstance(snapshot, ImageCatalogRegistry):
        snapshot = snapshot.snapshot()
    return snapshot.selections


stable_image_id = deterministic_image_id


def image_engine_id(canonical_key: str) -> str:
    return deterministic_image_id("ien", canonical_key)


def image_family_id(canonical_key: str) -> str:
    return deterministic_image_id("ifm", canonical_key)


def image_model_id(canonical_key: str) -> str:
    return deterministic_image_id("imd", canonical_key)


__all__ = [
    "BFL_IMAGE_PROVIDER_ID",
    "BFL_IMAGE_MODEL_ID",
    "BFL_IMAGE_ASPECT_RATIOS",
    "BFL_IMAGE_RESOLUTIONS",
    "BFL_IMAGE_DEFAULTS",
    "BFL_REGION_CAPABILITIES",
    "FLUX3_KLEIN_BASE_FILENAME",
    "FLUX3_KLEIN_BASE_MODEL_ID",
    "FLUX3_KLEIN_BASE_MODEL_KEY",
    "FLUX3_KLEIN_BASE_SELECTION_ID",
    "FLUX3_KLEIN_ENCODER_FILENAME",
    "FLUX3_KLEIN_FAMILY_KEY",
    "FLUX3_KLEIN_PROFILES",
    "FLUX3_KLEIN_SD_FILENAME",
    "FLUX3_KLEIN_SD_MODEL_ID",
    "FLUX3_KLEIN_SD_MODEL_KEY",
    "FLUX3_KLEIN_SD_SELECTION_ID",
    "FLUX3_KLEIN_VAE_FILENAME",
    "FLUX3_KLEIN_WORKFLOW",
    "normalize_bfl_image_settings",
    "CHATGPT_BROWSER_IMAGE_ASPECT_RATIOS",
    "CHATGPT_BROWSER_MODEL_ID",
    "CHATGPT_BROWSER_PROVIDER_ID",
    "GEMINI_BROWSER_MODEL_ID",
    "GEMINI_BROWSER_PROVIDER_ID",
    "GEMINI_IMAGE_ASPECT_RATIOS",
    "GEMINI_IMAGE_MODEL_ID",
    "GEMINI_IMAGE_PROVIDER_ID",
    "IMAGE_AVAILABILITY_CODES",
    "OPENAI_IMAGE_ASPECT_RATIOS",
    "OPENAI_IMAGE_MODEL_ID",
    "OPENAI_IMAGE_PROVIDER_ID",
    "ImageAttachmentRole",
    "ImageAvailabilityIssue",
    "ImageCatalogRegistry",
    "ImageCatalogSnapshot",
    "ImageControlOption",
    "ImageControlSpec",
    "ImageEngineDescriptor",
    "ImageFamilyDescriptor",
    "ImageFixedRecipe",
    "ImageFixedRecipeParameters",
    "ImageInputSlotSpec",
    "ImageLoraOption",
    "ImageModelDescriptor",
    "ImageModelSelection",
    "ImageRecommendationProjection",
    "ImageSelectionRequest",
    "ResolvedImageSelection",
    "body_repair_anima_selection_id",
    "build_image_catalog",
    "builtin_image_catalog",
    "deterministic_image_id",
    "flatten_image_catalog",
    "image_engine_id",
    "image_family_id",
    "image_model_id",
    "novelai_structured_capabilities",
    "is_flux3_klein_selection",
    "stable_image_id",
]

