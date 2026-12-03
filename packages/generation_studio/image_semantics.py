from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


IMAGE_ASSET_ID_RE = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")

IMAGE_MAX_CHARACTER_PROMPTS_V5 = 22
IMAGE_MAX_CHARACTER_PROMPTS_V45 = 6
IMAGE_MAX_VIBES = 16
IMAGE_MAX_REGIONS = 64
ImageRegionOperation = Literal["create", "keep", "move", "replace", "remove"]
IMAGE_MAX_GENERIC_REFERENCES = 10
IMAGE_MAX_TOTAL_INPUT_ASSETS = 18
IMAGE_MAX_CHARACTER_ACTION_TAGS = 16

IMAGE_STRUCTURED_PROMPT_MAX_LENGTH = 32_000
_NOVELAI_ACTION_TAG_RE = re.compile(r"(?:source|target|mutual)#\S.*")


def _safe_text(value: str, field: str, *, allow_empty: bool = True) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not allow_empty and not value.strip():
        raise ValueError(f"{field} must not be empty")
    if len(value) > IMAGE_STRUCTURED_PROMPT_MAX_LENGTH:
        raise ValueError(f"{field} is too long")
    if "\x00" in value:
        raise ValueError(f"{field} contains a NUL character")
    return value


def _asset_id(value: str, field: str) -> str:
    if not isinstance(value, str) or not IMAGE_ASSET_ID_RE.fullmatch(value):
        raise ValueError(f"{field} must be an opaque image Asset ID")
    return value


def normalized_box_coordinates(box: Any, *, scale: int = 1000) -> tuple[int, int, int, int]:
    """正規化boxをhalf-upで上・左・下・右へ量子化する共通規約。"""
    x, y, width, height = (Decimal(str(getattr(box, key))) for key in ("x", "y", "width", "height"))
    result = tuple(int((value * scale).quantize(Decimal(1), rounding=ROUND_HALF_UP)) for value in (y, x, y + height, x + width))
    top, left, bottom, right = result
    if top >= bottom or left >= right:
        raise ValueError("region box has zero area after coordinate quantization")
    return result


class ImageNormalizedBox(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    @field_validator("x", "y", "width", "height", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("region box values must be finite numbers")
        return float(value)

    @model_validator(mode="after")
    def stays_within_canvas(self) -> ImageNormalizedBox:
        if Decimal(str(self.x)) + Decimal(str(self.width)) > 1 or Decimal(str(self.y)) + Decimal(str(self.height)) > 1:
            raise ValueError("region box must stay within normalized canvas")
        normalized_box_coordinates(self)
        return self


class ImageEditRegion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    region_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    operation: ImageRegionOperation
    description: str = Field(min_length=1, max_length=IMAGE_STRUCTURED_PROMPT_MAX_LENGTH)
    source_asset_id: str | None = None
    source_box: ImageNormalizedBox | None = None
    target_box: ImageNormalizedBox | None = None

    @field_validator("description")
    @classmethod
    def description_safe(cls, value: str) -> str:
        return _safe_text(value, "region description", allow_empty=False)

    @field_validator("source_asset_id")
    @classmethod
    def source_safe(cls, value: str | None) -> str | None:
        return _asset_id(value, "region source_asset_id") if value is not None else None

    @model_validator(mode="after")
    def operation_fields(self) -> ImageEditRegion:
        if self.operation == "create":
            if self.source_asset_id is not None or self.source_box is not None or self.target_box is None:
                raise ValueError("create region requires target_box and forbids source fields")
        else:
            if self.source_asset_id is None or self.source_box is None:
                raise ValueError("edit region requires source_asset_id and source_box")
            if self.operation == "remove":
                if self.target_box is not None:
                    raise ValueError("remove region forbids target_box")
            elif self.target_box is None:
                raise ValueError("edit region requires target_box")
            elif self.operation == "keep" and self.target_box != self.source_box:
                raise ValueError("keep region target_box must equal source_box")
        return self


class ImageRegionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    kind: Literal["layout", "edit"]
    target_aspect_ratio: str = Field(pattern=r"^[1-9][0-9]{0,2}:[1-9][0-9]{0,2}$")
    regions: tuple[ImageEditRegion, ...] = Field(min_length=1, max_length=IMAGE_MAX_REGIONS)

    @field_validator("schema_version", mode="before")
    @classmethod
    def schema_version_safe(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("region schema_version must be integer 1")  # noqa: TRY004 - Pydantic validation error
        return value

    @model_validator(mode="after")
    def coherent(self) -> ImageRegionPlan:
        ids = [region.region_id for region in self.regions]
        if len(ids) != len(set(ids)):
            raise ValueError("region IDs must be unique")
        if self.kind == "layout" and any(region.operation != "create" for region in self.regions):
            raise ValueError("layout region plan supports create regions only")
        return self


class ImageCharacterPosition(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)

    @field_validator("x", "y", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("character position must be numeric")
        return float(value)


class ImageCharacterRegion(BaseModel):
    """Provider-neutral normalized fallback region for one character slot.

    ``x``/``y`` identify the upper-left corner and ``width``/``height`` are
    normalized dimensions.  Providers that only understand a point may use
    the companion ``ImageCharacterPosition`` while providers with a region
    primitive can consume this optional fallback directly.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    width: float = Field(gt=0.0, le=1.0)
    height: float = Field(gt=0.0, le=1.0)

    @field_validator("x", "y", "width", "height", mode="before")
    @classmethod
    def finite_number(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError("character region values must be finite numbers")
        return float(value)

    @model_validator(mode="after")
    def stays_within_canvas(self) -> "ImageCharacterRegion":
        if self.x + self.width > 1.0 or self.y + self.height > 1.0:
            raise ValueError("character region must stay within normalized canvas")
        return self


class ImageCharacterPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    # Optional display name for the character card and provenance.  It is
    # never part of a provider prompt; omitted when unset so request digests
    # of older clients are unchanged.
    label: str | None = Field(default=None, max_length=80, exclude_if=lambda value: value is None)
    prompt: str = Field(min_length=1, max_length=IMAGE_STRUCTURED_PROMPT_MAX_LENGTH)
    negative_prompt: str = Field(
        default="",
        max_length=IMAGE_STRUCTURED_PROMPT_MAX_LENGTH,
    )
    # NovelAI's action tags are kept as user-authored strings.  The provider
    # appends them to the character caption in this exact order; no tag body
    # is generated or completed by Workbench.
    action_tags: tuple[str, ...] = Field(
        default=(),
        max_length=IMAGE_MAX_CHARACTER_ACTION_TAGS,
        exclude_if=lambda value: not value,
    )
    position: ImageCharacterPosition | None = None
    region: ImageCharacterRegion | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def accept_provider_neutral_placement_aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        placement = data.get("placement")
        if isinstance(placement, Mapping):
            if "position" not in data and "center" in placement:
                data["position"] = placement["center"]
            if "region" not in data and "region" in placement:
                data["region"] = placement["region"]
            data.pop("placement", None)
        elif placement is not None:
            if "position" not in data:
                center = getattr(placement, "center", None) or getattr(placement, "position", None)
                if center is not None:
                    data["position"] = center
            if "region" not in data:
                region = getattr(placement, "region", None)
                if region is not None:
                    data["region"] = region
            data.pop("placement", None)
        if "position" not in data and "center" in data:
            data["position"] = data.pop("center")
        return data

    @property
    def center(self) -> ImageCharacterPosition | None:
        return self.position

    @property
    def normalized_region(self) -> ImageCharacterRegion | None:
        return self.region

    @field_validator("prompt")
    @classmethod
    def prompt_safe(cls, value: str) -> str:
        return _safe_text(value, "character prompt", allow_empty=False)

    @field_validator("label")
    @classmethod
    def label_safe(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        if "\n" in value or "\r" in value:
            raise ValueError("character label must be a single line")
        return _safe_text(value.strip(), "character label", allow_empty=False)

    @field_validator("negative_prompt")
    @classmethod
    def negative_safe(cls, value: str) -> str:
        return _safe_text(value, "character negative prompt")

    @field_validator("action_tags", mode="before")
    @classmethod
    def action_tags_safe(cls, value: Any) -> tuple[str, ...]:
        # ``None`` is accepted for old saved drafts that used an optional
        # field.  The canonical API shape remains an array of strings.
        if value is None:
            return ()
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise TypeError("character action_tags must be an array of strings")
        if len(value) > IMAGE_MAX_CHARACTER_ACTION_TAGS:
            raise ValueError(
                f"character action_tags supports up to {IMAGE_MAX_CHARACTER_ACTION_TAGS} tags"
            )
        result: list[str] = []
        for tag in value:
            if not isinstance(tag, str):
                raise TypeError("character action tag must be a string")
            tag = _safe_text(tag, "character action tag", allow_empty=False)
            if any(control in tag for control in ("\r", "\n", "\t")):
                raise ValueError("character action tag must be a single line")
            if not _NOVELAI_ACTION_TAG_RE.fullmatch(tag):
                raise ValueError(
                    "character action tag must start with source#, target#, or mutual#"
                )
            result.append(tag)
        return tuple(result)


class ImageToImageSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str
    strength: float = Field(default=0.70, ge=0.01, le=0.99)
    noise: float = Field(default=0.0, ge=0.0, le=0.99)

    @field_validator("asset_id")
    @classmethod
    def asset_safe(cls, value: str) -> str:
        return _asset_id(value, "image_to_image.asset_id")

    @field_validator("strength", "noise", mode="before")
    @classmethod
    def numeric_safe(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("image-to-image controls must be numeric")
        return float(value)


class ImageInpaintSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str
    mask_asset_id: str
    add_original_image: bool = True
    strength: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False, exclude_if=lambda value: value is None)

    @field_validator("strength", mode="before")
    @classmethod
    def strength_safe(cls, value: Any) -> Any:
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError("inpaint strength must be numeric")
        return value

    @field_validator("asset_id")
    @classmethod
    def asset_safe(cls, value: str) -> str:
        return _asset_id(value, "inpaint.asset_id")

    @field_validator("mask_asset_id")
    @classmethod
    def mask_safe(cls, value: str) -> str:
        return _asset_id(value, "inpaint.mask_asset_id")

    @field_validator("add_original_image", mode="before")
    @classmethod
    def add_original_safe(cls, value: Any) -> Any:
        if not isinstance(value, bool):
            raise ValueError("add_original_image must be a boolean")
        return value

    @model_validator(mode="after")
    def source_and_mask_are_distinct(self) -> "ImageInpaintSpec":
        if self.asset_id == self.mask_asset_id:
            raise ValueError("inpaint source and mask must be different assets")
        return self


class ImageVibeReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str
    information_extracted: float = Field(default=1.0, ge=0.01, le=1.0)
    strength: float = Field(default=0.6, ge=0.01, le=1.0)

    @field_validator("asset_id")
    @classmethod
    def asset_safe(cls, value: str) -> str:
        return _asset_id(value, "vibe.asset_id")

    @field_validator("information_extracted", "strength", mode="before")
    @classmethod
    def numeric_safe(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("vibe controls must be numeric")
        return float(value)


class PreciseReferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str
    mode: Literal["character", "style", "character_and_style", "costume"] = "character_and_style"
    strength: float = Field(default=1.0, ge=0.0, le=5.0)
    fidelity: float = Field(default=1.0, ge=0.0, le=1.0)
    prefer_same_outfit: bool | None = Field(default=None, strict=True, exclude_if=lambda value: value is None)

    @field_validator("asset_id")
    @classmethod
    def asset_safe(cls, value: str) -> str:
        return _asset_id(value, "precise_reference.asset_id")

    @field_validator("strength", "fidelity", mode="before")
    @classmethod
    def numeric_safe(cls, value: Any) -> Any:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("precise reference controls must be numeric")
        return float(value)


class ImageStructuredCapabilities(BaseModel):
    """
    Public semantic feature projection.

    This describes what Workbench currently exposes for a model,
    not every feature the upstream provider may theoretically support.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    multi_character: bool = False
    max_character_prompts: int = Field(default=0, ge=0, le=IMAGE_MAX_CHARACTER_PROMPTS_V5)
    character_positioning: bool = False
    # Omit the false default so existing non-NovelAI capability projections
    # retain their historical JSON shape.  NovelAI catalog entries opt in.
    character_action_tags: bool = Field(default=False, exclude_if=lambda value: value is False)
    # Omit the false default from public capability snapshots so existing
    # catalog contracts remain byte-for-byte stable; an explicitly enabled
    # fallback is still serialized and validated.
    character_region_fallback: bool = Field(default=False, exclude_if=lambda value: value is False)
    # Local regional Character conditioning may coexist with inpaint only
    # after the complete server-owned graph has been runtime-verified.
    regional_character_inpaint: bool = Field(default=False, exclude_if=lambda value: value is False)
    per_character_negative_prompt: bool = False

    image_to_image: bool = False

    # unsupported: Workbench must reject it
    # native: selected model has its own active inpainting path
    # fallback: Workbench uses the provider's documented fallback model
    inpaint_mode: Literal["unsupported", "native", "fallback"] = "unsupported"
    inpaint_strength: bool = Field(default=False, exclude_if=lambda value: value is False)

    vibe_transfer: bool = False
    max_vibes: int = Field(default=0, ge=0, le=IMAGE_MAX_VIBES)

    precise_reference_version: Literal["v5"] | None = Field(default=None, exclude_if=lambda value: value is None)
    alpha_output: bool = False
    region_layout: bool = Field(default=False, exclude_if=lambda value: value is False)
    region_edit: bool = Field(default=False, exclude_if=lambda value: value is False)
    region_operations: tuple[ImageRegionOperation, ...] = Field(default=(), exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def coherent(self) -> "ImageStructuredCapabilities":
        if self.region_operations and not (self.region_layout or self.region_edit):
            raise ValueError("region_operations requires region support")
        if (self.region_layout or self.region_edit) and not self.region_operations:
            raise ValueError("region support requires region_operations")
        if len(self.region_operations) != len(set(self.region_operations)):
            raise ValueError("region_operations must be unique")
        if not self.multi_character and self.max_character_prompts:
            raise ValueError("max_character_prompts requires multi_character")
        if not self.vibe_transfer and self.max_vibes:
            raise ValueError("max_vibes requires vibe_transfer")
        return self


class ImageGenerationSemantics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    characters: tuple[ImageCharacterPrompt, ...] = Field(
        default=(),
        max_length=IMAGE_MAX_CHARACTER_PROMPTS_V5,
    )
    preserve_character_order: bool = True
    region_plan: ImageRegionPlan | None = Field(default=None, exclude_if=lambda value: value is None)

    image_to_image: ImageToImageSpec | None = None
    inpaint: ImageInpaintSpec | None = None

    vibes: tuple[ImageVibeReference, ...] = Field(
        default=(),
        max_length=IMAGE_MAX_VIBES,
    )

    precise_references: tuple[PreciseReferenceInput, ...] = Field(
        default=(), max_length=IMAGE_MAX_TOTAL_INPUT_ASSETS, exclude_if=lambda value: not value,
    )

    @field_validator("precise_references")
    @classmethod
    def unique_precise_references(cls, value: tuple[PreciseReferenceInput, ...]) -> tuple[PreciseReferenceInput, ...]:
        if len({item.asset_id for item in value}) != len(value):
            raise ValueError("precise reference asset IDs must be unique")
        return value

    @field_validator("preserve_character_order", mode="before")
    @classmethod
    def order_safe(cls, value: Any) -> Any:
        if not isinstance(value, bool):
            raise ValueError("preserve_character_order must be a boolean")
        return value

    @field_validator("vibes")
    @classmethod
    def unique_vibes(
        cls,
        value: tuple[ImageVibeReference, ...],
    ) -> tuple[ImageVibeReference, ...]:
        asset_ids = [item.asset_id for item in value]
        if len(asset_ids) != len(set(asset_ids)):
            raise ValueError("vibe asset IDs must be unique")
        return value

    @model_validator(mode="after")
    def one_edit_mode(self) -> "ImageGenerationSemantics":
        if self.region_plan is not None and (self.characters or self.image_to_image is not None or self.inpaint is not None or self.vibes):
            raise ValueError("region_plan cannot be combined with characters, image_to_image, inpaint or vibes")
        if self.precise_references and (self.image_to_image is not None or self.inpaint is not None or self.vibes or self.region_plan is not None):
            raise ValueError("precise references cannot be mixed with image edits or Vibe Transfer")
        if self.image_to_image is not None and self.inpaint is not None:
            raise ValueError("image_to_image and inpaint are mutually exclusive")
        return self

    def referenced_asset_ids(self) -> tuple[str, ...]:
        result: list[str] = []

        def add(value: str) -> None:
            if value not in result:
                result.append(value)

        if self.image_to_image is not None:
            add(self.image_to_image.asset_id)

        if self.inpaint is not None:
            add(self.inpaint.asset_id)
            add(self.inpaint.mask_asset_id)

        for vibe in self.vibes:
            add(vibe.asset_id)

        for reference in self.precise_references:
            add(reference.asset_id)

        if self.region_plan is not None:
            for region in self.region_plan.regions:
                if region.source_asset_id is not None:
                    add(region.source_asset_id)

        return tuple(result)

    @property
    def empty(self) -> bool:
        return not (
            self.region_plan is not None
            or self.characters
            or self.image_to_image is not None
            or self.inpaint is not None
            or self.vibes
            or self.precise_references
        )


def validate_image_semantics_for_capabilities(
    semantics: ImageGenerationSemantics,
    capabilities: ImageStructuredCapabilities | Mapping[str, Any],
) -> None:
    caps = (
        capabilities
        if isinstance(capabilities, ImageStructuredCapabilities)
        else ImageStructuredCapabilities.model_validate(capabilities)
    )

    if semantics.region_plan is not None:
        semantics.one_edit_mode()
        plan = semantics.region_plan
        if (plan.kind == "layout" and not caps.region_layout) or (plan.kind == "edit" and not caps.region_edit):
            raise ValueError("the selected image model does not support this region plan")
        if any(region.operation not in caps.region_operations for region in plan.regions):
            raise ValueError("the selected image model does not support this region operation")

    if semantics.characters:
        if semantics.inpaint is not None and caps.character_region_fallback and not caps.regional_character_inpaint:
            raise ValueError(
                "unsupported feature combination: regional multi-character + inpaint"
            )
        if not caps.multi_character:
            raise ValueError("the selected image model does not support character prompts")
        if len(semantics.characters) > caps.max_character_prompts:
            raise ValueError(
                f"the selected image model supports up to "
                f"{caps.max_character_prompts} character prompts"
            )
        if any(item.position is not None for item in semantics.characters):
            if not caps.character_positioning and not (
                caps.character_region_fallback
                and all(item.region is not None for item in semantics.characters)
            ):
                raise ValueError(
                    "the selected image model does not support character positioning"
                )
        if any(item.region is not None for item in semantics.characters):
            if not (caps.character_positioning or caps.character_region_fallback):
                raise ValueError(
                    "the selected image model does not support character regions"
                )
        if any(item.negative_prompt for item in semantics.characters):
            if not caps.per_character_negative_prompt:
                raise ValueError(
                    "the selected image model does not support per-character negative prompts"
                )
        if any(item.action_tags for item in semantics.characters) and not caps.character_action_tags:
            raise ValueError(
                "the selected image model does not support NovelAI action tags"
            )

    if semantics.image_to_image is not None and not caps.image_to_image:
        raise ValueError("the selected image model does not support image-to-image")

    if semantics.inpaint is not None and semantics.inpaint.strength is not None and not caps.inpaint_strength:
        raise ValueError("the selected image model does not support inpaint strength")
    if semantics.inpaint is not None and caps.inpaint_mode == "unsupported":
        raise ValueError("the selected image model does not support inpainting")

    if semantics.vibes:
        if not caps.vibe_transfer:
            raise ValueError("the selected image model does not support Vibe Transfer")
        if len(semantics.vibes) > caps.max_vibes:
            raise ValueError(
                f"the selected image model supports up to {caps.max_vibes} vibes"
            )


def default_character_center(slot_index: int, party_size: int) -> ImageCharacterPosition:
    """Return a deterministic center for a one-to-three slot composition."""

    if party_size not in {1, 2, 3} or slot_index < 0 or slot_index >= party_size:
        raise ValueError("character placement supports party sizes one through three")
    return ImageCharacterPosition(
        x=(float(slot_index) + 0.5) / float(party_size),
        y=0.5,
    )


def default_character_region(slot_index: int, party_size: int) -> ImageCharacterRegion:
    """Return the deterministic normalized column fallback for one slot."""

    if party_size not in {1, 2, 3} or slot_index < 0 or slot_index >= party_size:
        raise ValueError("character placement supports party sizes one through three")
    return ImageCharacterRegion(
        x=float(slot_index) / float(party_size),
        y=0.0,
        width=1.0 / float(party_size),
        height=1.0,
    )


def _mapping_value(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _render_typed_atom(atom: Any, *, target: str, version: str, profile: Any = None) -> str:
    if bool(_mapping_value(atom, "suppressed", False)):
        return ""
    if profile is not None:
        from .variation_program import render_typed_prompt_atom

        return render_typed_prompt_atom(atom, target=target, version=version, profile=profile)
    text = _mapping_value(atom, "text", "")
    if not isinstance(text, str):
        return ""
    if bool(_mapping_value(atom, "suppressed", False)) or not text.strip():
        return ""
    weight = _mapping_value(atom, "weight", 1.0)
    try:
        weight_value = float(weight)
    except (TypeError, ValueError):
        raise ValueError("typed prompt atom weight is invalid") from None
    if weight_value == 1.0:
        return text
    if version != "typed-prompt-v1":
        raise ValueError("unsupported typed prompt renderer version")
    normalized_target = str(target or "plain").strip().casefold().replace("-", "_")
    if normalized_target in {"plain", "text"}:
        return text
    rendered_weight = format(weight_value, ".12g")
    if normalized_target in {"novelai", "nai", "novel_ai", "nai_diffusion"}:
        return f"{rendered_weight}::{text}::"
    if normalized_target in {"stable_diffusion", "sd", "sdxl", "stable_diffusion_xl"}:
        return f"({text}:{rendered_weight})"
    raise ValueError("unsupported typed prompt renderer target")


def _slot_prompt(value: Any, name: str, *, target: str = "plain", version: str = "typed-prompt-v1", profile: Any = None) -> str:
    direct = _mapping_value(value, name)
    atoms_name = "positive_atoms" if name == "positive_prompt" else "negative_atoms"
    atoms = _mapping_value(value, atoms_name, ()) or ()
    if profile is not None and atoms:
        from .variation_program import CompiledPromptSection

        section = CompiledPromptSection(scope="common", **{atoms_name: atoms})
        text = (section.positive_prompt if name == "positive_prompt" else section.negative_prompt)(
            target=target, version=version, profile=profile
        )
        return text or (direct.strip() if isinstance(direct, str) else "")
    rendered: list[str] = []
    for atom in atoms:
        text = _render_typed_atom(atom, target=target, version=version, profile=profile)
        if text:
            rendered.append(text)
    if rendered:
        return ", ".join(rendered)
    return direct.strip() if isinstance(direct, str) else ""


def _slot_placement(value: Any) -> tuple[Any, Any]:
    placement = _mapping_value(value, "placement")
    center = _mapping_value(value, "center") or _mapping_value(value, "position")
    region = _mapping_value(value, "region")
    if placement is not None:
        center = center or _mapping_value(placement, "center") or _mapping_value(placement, "position")
        region = region or _mapping_value(placement, "region")
    return center, region


def project_variation_character_semantics(
    semantics: ImageGenerationSemantics | Mapping[str, Any],
    slots: Sequence[Any],
    *,
    party_size: int,
    include_region_fallback: bool = True,
    capabilities: ImageStructuredCapabilities | Mapping[str, Any] | None = None,
    renderer_target: str = "plain",
    renderer_version: str = "typed-prompt-v1",
    profile: Any = None,
) -> ImageGenerationSemantics:
    """Project saved Variation V2 slot sections into typed image semantics.

    The caller supplies immutable Combination slot sections.  Existing
    Img2Img, Inpaint, Vibe, and other structured fields are copied unchanged;
    only the Variation-owned character channel is added.  Manual character
    input is rejected at this boundary so a caller cannot silently choose
    precedence between two character owners.
    """

    base = semantics if isinstance(semantics, ImageGenerationSemantics) else ImageGenerationSemantics.model_validate(semantics)
    ordered = list(slots)
    if not ordered:
        return base
    if party_size not in {1, 2, 3} or len(ordered) > party_size:
        raise ValueError("Variation Character Scene party size is outside the supported range")
    if base.characters:
        raise ValueError("manual characters conflict with Variation V2 character ownership")
    if base.region_plan is not None:
        raise ValueError("region_plan cannot be combined with Variation V2 character prompts")

    normalized: list[tuple[int, Any]] = []
    for ordinal, raw in enumerate(ordered):
        raw_index = _mapping_value(raw, "slot_index", ordinal)
        if isinstance(raw_index, bool) or not isinstance(raw_index, int):
            raise ValueError("Variation character slot index is invalid")
        normalized.append((raw_index, raw))
    normalized.sort(key=lambda item: item[0])
    expected = list(range(len(normalized)))
    if [item[0] for item in normalized] != expected:
        raise ValueError("Variation character slots must be contiguous and ordered")

    characters: list[ImageCharacterPrompt] = []
    for slot_index, raw in normalized:
        prompt = _slot_prompt(raw, "positive_prompt", target=renderer_target, version=renderer_version, profile=profile)
        if not prompt:
            raise ValueError("Variation character slot has no positive prompt")
        negative = _slot_prompt(raw, "negative_prompt", target=renderer_target, version=renderer_version, profile=profile)
        center_raw, region_raw = _slot_placement(raw)
        center = ImageCharacterPosition.model_validate(center_raw) if center_raw is not None else default_character_center(slot_index, party_size)
        region = ImageCharacterRegion.model_validate(region_raw) if region_raw is not None else (
            default_character_region(slot_index, party_size) if include_region_fallback else None
        )
        characters.append(
            ImageCharacterPrompt(
                prompt=prompt,
                negative_prompt=negative,
                position=center,
                region=region,
            )
        )

    projected = base.model_copy(update={"characters": tuple(characters), "preserve_character_order": True})
    if capabilities is not None:
        validate_image_semantics_for_capabilities(projected, capabilities)
    return projected


# Explicit name for API callers that work from a saved immutable Combination.
project_saved_combination_to_image_semantics = project_variation_character_semantics


__all__ = [
    "IMAGE_MAX_CHARACTER_ACTION_TAGS",
    "IMAGE_MAX_CHARACTER_PROMPTS_V5",
    "IMAGE_MAX_CHARACTER_PROMPTS_V45",
    "IMAGE_MAX_GENERIC_REFERENCES",
    "IMAGE_MAX_TOTAL_INPUT_ASSETS",
    "IMAGE_MAX_VIBES",
    "ImageCharacterPosition",
    "ImageCharacterRegion",
    "ImageCharacterPrompt",
    "ImageGenerationSemantics",
    "ImageNormalizedBox",
    "ImageEditRegion",
    "ImageRegionPlan",
    "ImageRegionOperation",
    "IMAGE_MAX_REGIONS",
    "normalized_box_coordinates",
    "ImageInpaintSpec",
    "ImageStructuredCapabilities",
    "ImageToImageSpec",
    "ImageVibeReference",
    "PreciseReferenceInput",
    "default_character_center",
    "default_character_region",
    "project_saved_combination_to_image_semantics",
    "project_variation_character_semantics",
    "validate_image_semantics_for_capabilities",
]
