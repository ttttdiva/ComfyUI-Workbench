"""Shared semantic image-generation request contracts.

The public ``ImageGenerationRequest`` keeps the historical manual-generation
idempotency field.  Variation previews use ``ImageGenerationSemanticRequest``
so the same catalog/asset/size validation can run without accepting a browser
owned run key (the server derives one when a saved Combination is submitted).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from generation_studio.image_provider import IMAGE_PROMPT_MAX_LENGTH
from generation_studio.llm import MaterialBinding
from generation_studio.image_recommendations import (
    RecommendationPresetReference,
    RecommendationSwitches,
)
from generation_studio.image_save_settings import ImageSaveSettings
from generation_studio.image_semantics import (
    IMAGE_MAX_TOTAL_INPUT_ASSETS,
    ImageGenerationSemantics,
)
from generation_studio.security import reject_secret_or_path
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from apps.api.external_image_contracts import ExternalImageOperation

NOVELAI_MIN_DIMENSION = 64
NOVELAI_MAX_DIMENSION = 2048
NOVELAI_SIZE_ALIGNMENT = 64
IMAGE_GENERATION_PROMPT_MAX_LENGTH = IMAGE_PROMPT_MAX_LENGTH

ImageAspectRatio = Annotated[str, Field(pattern=r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$")]
AssetId = Annotated[str, Field(min_length=10, max_length=176, pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")]


class PromptFragmentReference(BaseModel):
    """Identity-only reference to a server-owned Prompt Library fragment."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str = Field(min_length=4, max_length=176, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{3,175}$")
    component_revision_id: str = Field(min_length=4, max_length=176, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{3,175}$")
    label: str | None = Field(default=None, max_length=160)
    namespace_path: str | None = Field(default=None, max_length=512)

    @model_validator(mode="after")
    def safe_projection(self) -> PromptFragmentReference:
        reject_secret_or_path(self.model_dump(mode="json"), "image_generation.prompt_fragments")
        return self


class MaterialBindingWire(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    handle: str
    component_id: str
    component_revision_id: str
    checksum: str

    @model_validator(mode="after")
    def validate_binding(self) -> MaterialBindingWire:
        validated = MaterialBinding.model_validate(self.model_dump())
        object.__setattr__(self, "handle", validated.handle)
        return self


class CreationArtifactPin(BaseModel):
    """Immutable server-owned Project Creation revision pin.

    Browsers may send the opaque identity they currently display, but the API
    resolves it through the canonical Assistant/PromptDraft store before a
    Run is queued.  The normalized object is then persisted in ``request_json``
    for restart-safe artifact lineage; it never contains a storage path.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    artifact_id: str = Field(pattern=r"^(?:art|pdr|vpl)_[A-Za-z0-9_-]{8,160}$")
    revision_id: str = Field(min_length=8, max_length=176, pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{7,175}$")
    revision_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    # The compact browser shape may omit media; the image endpoint infers it
    # from the resolved Assistant revision and the Run boundary can infer it
    # from output_kind.  When supplied, it is still validated server-side.
    media: Literal["image", "video"] | None = None

    @model_validator(mode="after")
    def safe_pin(self) -> "CreationArtifactPin":
        reject_secret_or_path(self.model_dump(mode="json"), "image_generation.creation_artifact_pin")
        return self


class ExternalPresetReference(BaseModel):
    """Identity-only preset reference accepted from trusted external orchestrators."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    preset_id: str = Field(pattern=r"^pst_[A-Za-z0-9_-]{8,160}$")
    revision_policy: Literal["latest_at_submission", "pinned"] = "latest_at_submission"
    preset_revision_id: str | None = Field(
        default=None, pattern=r"^psr_[A-Za-z0-9_-]{8,160}$"
    )

    @model_validator(mode="after")
    def revision_pin_is_consistent(self) -> "ExternalPresetReference":
        if self.revision_policy == "pinned" and self.preset_revision_id is None:
            raise ValueError("pinned preset reference requires preset_revision_id")
        if self.revision_policy == "latest_at_submission" and self.preset_revision_id is not None:
            raise ValueError("latest_at_submission must not include preset_revision_id")
        return self


class ExternalPromptOverlay(BaseModel):
    """Per-run creative intent layered on top of an immutable preset revision."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    positive: str = Field(default="", max_length=IMAGE_PROMPT_MAX_LENGTH)
    negative_additions: str = Field(default="", max_length=IMAGE_PROMPT_MAX_LENGTH)

    @model_validator(mode="after")
    def safe_overlay(self) -> "ExternalPromptOverlay":
        reject_secret_or_path(self.model_dump(mode="json"), "external_image_generation.prompt_overlay")
        return self


class ExternalGenerationProvenance(BaseModel):
    """Small cross-system provenance projection; never provider/runtime data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    origin_system: str = Field(min_length=1, max_length=64, pattern=r"^[a-z][a-z0-9_.-]{0,63}$")
    automation_run_id: str | None = Field(default=None, max_length=176, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,175}$")
    candidate_id: str | None = Field(default=None, max_length=176, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,175}$")
    correlation_id: str | None = Field(default=None, max_length=176, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,175}$")

    @model_validator(mode="after")
    def safe_projection(self) -> "ExternalGenerationProvenance":
        reject_secret_or_path(self.model_dump(mode="json", exclude_none=True), "external_image_generation.provenance")
        return self


class ExternalImageGenerationRequest(BaseModel):
    """Preset-centric semantic request for external workflow owners such as AoiTalk."""

    model_config = ConfigDict(extra="forbid")

    preset: ExternalPresetReference
    prompt_overlay: ExternalPromptOverlay = Field(default_factory=ExternalPromptOverlay)
    provenance: ExternalGenerationProvenance
    image_semantics: ExternalImageOperation | None = Field(default=None, exclude_if=lambda value: value is None)
    idempotency_key: str = Field(
        min_length=8, max_length=256, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$"
    )



class ImageGenerationSemanticRequest(BaseModel):
    """Provider-neutral image request shared by manual and Variation flows.

    ``prompt`` deliberately permits the empty string.  Manual requests are
    represented by the strict subclass below; Variation preview validates the
    compiled prompt after candidate fragments are selected.
    """

    model_config = ConfigDict(extra="forbid")

    prompt: str = Field(default="", max_length=IMAGE_PROMPT_MAX_LENGTH)
    material_bindings: tuple[MaterialBindingWire, ...] = Field(default=(), max_length=8)

    @field_validator("material_bindings")
    @classmethod
    def unique_material_handles(cls, value: tuple[MaterialBindingWire, ...]) -> tuple[MaterialBindingWire, ...]:
        handles = [binding.handle.casefold() for binding in value]
        if len(set(handles)) != len(handles):
            raise ValueError("material_bindings handles must be unique")
        return value
    negative_prompt: str = Field(default="", max_length=IMAGE_PROMPT_MAX_LENGTH)
    seed: int | None = Field(default=None, strict=True, ge=0, le=2**63 - 1)
    # The DTO carries the full provider-input envelope.  The shared prepare
    # boundary applies the separate three-item generic-reference ceiling after
    # semantic Img2Img/Inpaint/Vibe assets are excluded.
    input_asset_ids: tuple[AssetId, ...] = Field(default=(), max_length=IMAGE_MAX_TOTAL_INPUT_ASSETS)
    attachment_roles: dict[str, str] = Field(default_factory=dict, max_length=IMAGE_MAX_TOTAL_INPUT_ASSETS)
    image_model_selection_id: str | None = Field(
        default=None,
        min_length=10,
        max_length=176,
        pattern=r"^(?:ims|imd|ien)_[A-Za-z0-9_-]{8,160}$",
    )
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    image_save: ImageSaveSettings | None = None
    image_semantics: ImageGenerationSemantics = Field(
        default_factory=ImageGenerationSemantics
    )
    prompt_fragments: tuple[PromptFragmentReference, ...] = Field(default=(), max_length=64)
    preset_ids: tuple[str, ...] = Field(default=(), max_length=64)
    recommendation_preset_refs: tuple[RecommendationPresetReference, ...] = Field(default=(), max_length=64)
    recommendation_switches: RecommendationSwitches = Field(
        default_factory=RecommendationSwitches,
        validation_alias=AliasChoices("recommendation_switches", "recommendationSwitches"),
    )
    model_settings_enabled: bool | None = None
    model_prompt_enabled: bool | None = None
    recommendation_lora_switches: dict[str, Any] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("recommendation_lora_switches", "loraRecommendationSwitches"),
    )
    size_preset_id: Literal["normal_square", "normal_landscape", "normal_portrait", "custom"] = "normal_square"
    width: int | None = Field(default=None, strict=True, ge=NOVELAI_MIN_DIMENSION, le=NOVELAI_MAX_DIMENSION, multiple_of=NOVELAI_SIZE_ALIGNMENT)
    height: int | None = Field(default=None, strict=True, ge=NOVELAI_MIN_DIMENSION, le=NOVELAI_MAX_DIMENSION, multiple_of=NOVELAI_SIZE_ALIGNMENT)
    accept_metered_generation: bool = Field(default=False, strict=True)
    aspect_ratio: ImageAspectRatio | None = Field(default=None, max_length=32)
    # Optional Workstream 1 bridge.  When supplied, the server resolves the
    # current assistant artifact/revision and ignores divergent prompt text.
    assistant_artifact_id: str | None = Field(default=None, pattern=r"^(?:art|pdr|vpl)_[A-Za-z0-9_-]{8,160}$")
    assistant_revision_id: str | None = Field(default=None, min_length=8, max_length=176)
    assistant_revision_checksum: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")
    # Unified Create bridge.  The server validates this against the canonical
    # Assistant/PromptDraft revision and writes the normalized pin to Run
    # request_json; arbitrary browser-expanded prompt text is never trusted.
    creation_artifact_pin: CreationArtifactPin | None = None

    @model_validator(mode="before")
    @classmethod
    def reject_recommendation_alias_conflicts(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        for canonical, aliases in (
            ("recommendation_switches", ("recommendation_switches", "recommendationSwitches")),
            ("recommendation_lora_switches", ("recommendation_lora_switches", "loraRecommendationSwitches")),
        ):
            if sum(key in value for key in aliases) > 1:
                raise ValueError(f"{canonical} contains conflicting aliases")
        return value

    @field_validator("prompt")
    @classmethod
    def prompt_safe(cls, value: str) -> str:
        try:
            reject_secret_or_path(value, "image_generation.prompt")
        except ValueError as exc:
            raise ValueError("prompt contains unsafe path/control value") from exc
        return value

    @field_validator("negative_prompt")
    @classmethod
    def negative_prompt_safe(cls, value: str) -> str:
        try:
            reject_secret_or_path(value, "image_generation.negative_prompt")
        except ValueError as exc:
            raise ValueError("negative_prompt contains unsafe path/control value") from exc
        return value

    @field_validator("seed", mode="before")
    @classmethod
    def seed_safe(cls, value: Any) -> Any:
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError("seed must be an integer")
        return value

    @field_validator("input_asset_ids")
    @classmethod
    def input_assets_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(values)) != len(values):
            raise ValueError("input_asset_ids must be unique")
        return values

    @field_validator("prompt_fragments")
    @classmethod
    def prompt_fragments_unique(cls, values: tuple[PromptFragmentReference, ...]) -> tuple[PromptFragmentReference, ...]:
        # Preserve insertion order, including intentional duplicate snippets.
        # The server applies the existing fragment ``allow_duplicate``
        # metadata after resolving the immutable revision; rejecting here
        # would make the browser contract unable to express that policy.
        return values

    @field_validator("preset_ids")
    @classmethod
    def preset_ids_safe(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        if any(not re.fullmatch(r"^pst_[A-Za-z0-9_-]{8,160}$", value) for value in values):
            raise ValueError("preset_ids must be opaque Preset IDs")
        return values

    @field_validator("attachment_roles")
    @classmethod
    def attachment_roles_safe(cls, value: dict[str, str]) -> dict[str, str]:
        for asset_id, role in value.items():
            if not re.fullmatch(r"^ast_[A-Za-z0-9_-]{8,160}$", str(asset_id)):
                raise ValueError("attachment_roles keys must be opaque Asset IDs")
            # Generic roles are capability data, not a browser-inferred
            # provider enum.  The selected server catalog validates the
            # allowlist after this syntactic boundary; keeping the token
            # bounded here lets a future declared role cross the API without
            # weakening ID/path safety.
            if not isinstance(role, str) or not re.fullmatch(r"^[a-z][a-z0-9_.-]{0,63}$", role):
                raise ValueError("attachment role is invalid")
        return dict(value)

    @field_validator("generation_settings")
    @classmethod
    def generation_settings_safe(cls, value: dict[str, Any]) -> dict[str, Any]:
        if len(value) > 64:
            raise ValueError("generation_settings has too many controls")
        if "image_save" in value:
            raise ValueError("image_save must be provided as a top-level field")
        reject_secret_or_path(value, "image_generation.generation_settings")

        def _scalar(item: Any, depth: int = 0) -> None:
            if depth > 4:
                raise ValueError("generation_settings nesting is too deep")
            if item is None or isinstance(item, (str, int, float, bool)):
                return
            if isinstance(item, (list, tuple)):
                if len(item) > 128:
                    raise ValueError("generation_settings list is too long")
                for child in item:
                    _scalar(child, depth + 1)
                return
            raise ValueError("generation_settings must contain JSON-safe scalar/list values")

        for item in value.values():
            _scalar(item)
        return dict(value)

    @model_validator(mode="after")
    def custom_dimensions_only_for_custom(self) -> ImageGenerationSemanticRequest:
        if self.model_settings_enabled is not None or self.model_prompt_enabled is not None or self.recommendation_lora_switches:
            model_switch = self.recommendation_switches.model.model_copy(
                update={
                    **({"settings_enabled": self.model_settings_enabled} if self.model_settings_enabled is not None else {}),
                    **({"prompt_enabled": self.model_prompt_enabled} if self.model_prompt_enabled is not None else {}),
                }
            )
            lora_switches = dict(self.recommendation_switches.loras)
            for resource_id, value in self.recommendation_lora_switches.items():
                lora_switches[str(resource_id)] = value
            object.__setattr__(
                self,
                "recommendation_switches",
                RecommendationSwitches.model_validate({"model": model_switch, "loras": lora_switches}),
            )
        has_dimensions = self.width is not None or self.height is not None
        if self.size_preset_id == "custom" and (self.width is None or self.height is None):
            raise ValueError("width and height are required for the custom size preset")
        if self.size_preset_id != "custom" and has_dimensions:
            raise ValueError("width and height are accepted only with the custom size preset")
        if self.image_semantics.region_plan is not None:
            if any(asset_id not in self.input_asset_ids for asset_id in self.image_semantics.referenced_asset_ids()):
                raise ValueError("region source asset must be included in input_asset_ids")
            ratio = self.image_semantics.region_plan.target_aspect_ratio
            if self.aspect_ratio is not None and self.aspect_ratio != ratio:
                raise ValueError("region target_aspect_ratio conflicts with generation aspect_ratio")
            if "aspect_ratio" in self.generation_settings and self.generation_settings["aspect_ratio"] != ratio:
                raise ValueError("region target_aspect_ratio conflicts with generation aspect_ratio")
        if any(asset_id not in self.input_asset_ids for asset_id in self.attachment_roles):
            raise ValueError("attachment_roles must reference input_asset_ids")
        if self.assistant_artifact_id is not None and (self.assistant_revision_id is None or self.assistant_revision_checksum is None):
            raise ValueError("assistant artifact generation requires revision ID and checksum")
        if self.assistant_artifact_id is None and (self.assistant_revision_id is not None or self.assistant_revision_checksum is not None):
            raise ValueError("assistant revision fields require assistant_artifact_id")
        if self.creation_artifact_pin is not None:
            if self.creation_artifact_pin.media == "image" and self.assistant_artifact_id is not None and self.creation_artifact_pin.artifact_id != self.assistant_artifact_id:
                raise ValueError("creation artifact pin does not match assistant artifact")
            if self.assistant_artifact_id is not None and (
                self.creation_artifact_pin.revision_id != self.assistant_revision_id
                or self.creation_artifact_pin.revision_checksum != self.assistant_revision_checksum
            ):
                raise ValueError("creation artifact pin does not match assistant revision")
        return self

    @field_validator("aspect_ratio")
    @classmethod
    def aspect_ratio_safe(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"[1-9][0-9]{0,2}:[1-9][0-9]{0,2}", value):
            raise ValueError("aspect_ratio must use width:height notation")
        return value


class ImageGenerationRequest(ImageGenerationSemanticRequest):
    """Public image-generation submit request.

    Preserve the historical requirement that an ordinary manual request has
    non-empty free-text, while allowing identity-only Preset / Prompt Library
    requests to enter the canonical server prepare path. The server resolves
    those identities and rejects the request if they still compile to an
    empty prompt.
    """

    prompt: str = Field(default="", max_length=IMAGE_PROMPT_MAX_LENGTH)
    idempotency_key: str = Field(
        min_length=8,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$",
    )

    @model_validator(mode="after")
    def require_prompt_source(self) -> ImageGenerationRequest:
        if (
            not self.prompt.strip()
            and not self.preset_ids
            and not self.recommendation_preset_refs
            and not self.prompt_fragments
            and self.assistant_artifact_id is None
            and self.creation_artifact_pin is None
        ):
            raise ValueError(
                "image generation requires prompt text, a generation preset, "
                "or a Prompt Library fragment"
            )
        return self


__all__ = ["IMAGE_GENERATION_PROMPT_MAX_LENGTH", "CreationArtifactPin", "ExternalGenerationProvenance", "ExternalImageGenerationRequest", "ExternalPresetReference", "ExternalPromptOverlay", "ImageGenerationRequest", "ImageGenerationSemanticRequest", "ImageSaveSettings", "PromptFragmentReference"]
