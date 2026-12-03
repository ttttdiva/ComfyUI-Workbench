"""Standalone NovelAI Diffusion V5 manga planning boundary.

The manga manifest is deliberately a *planning* contract.  It contains no
provider request body, authentication material, file paths, or assumptions
about NovelAI's private positioning/text APIs.  A manifest may be produced by
an LLM, but it is parsed into these closed Pydantic models and is validated
again before the deterministic compiler is allowed to run.

NovelAI's V5 guide describes useful prompt language. The page compiler keeps
provider-neutral positioning/text fields pending, while the separate panel
compiler emits short single-panel prompts for the verified worker adapter and
the compositor guarantees the final page geometry.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from .domain import body_digest
from .security import reject_secret_or_path

MANGA_KIND = "manga_generation_manifest"
MANGA_SCHEMA_VERSION = 1
MANGA_COMPILER_VERSION = "novelai-manga-compiler-1"
MANGA_MODEL_FAMILY = "nai-diffusion-v5"
MANGA_MAX_PANELS = 4
# The first MVP intentionally keeps character composition bounded at two
# characters. The V5 article's tested 22-character ceiling belongs to a
# future schema/profile version, not this canonical MVP envelope.
MANGA_MAX_CHARACTERS = 2
MANGA_CAPABILITY_MAX_CHARACTERS = MANGA_MAX_CHARACTERS

_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_SHA256_RE = re.compile(r"^[a-f0-9]{64}$")


def _safe_text(value: Any, field: str, *, max_length: int = 12_000) -> str:
    """Validate one user/LLM text value without trusting it as provider data."""

    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise ValueError(f"{field} must be non-empty text of at most {max_length} characters")
    # This checks paths, NULs, and secret-looking mapping keys when called on a
    # complete manifest.  Calling it on a scalar catches path/NUL values here.
    reject_secret_or_path(value, field)
    return value.strip()


def _safe_optional_text(value: Any, field: str, *, max_length: int = 12_000) -> str | None:
    if value is None:
        return None
    return _safe_text(value, field, max_length=max_length)


def _preserve_text(value: Any, field: str, *, max_length: int = 4_000) -> str:
    """Validate exact visible text without normalizing user whitespace."""

    if not isinstance(value, str) or not value.strip() or len(value) > max_length:
        raise ValueError(f"{field} must be non-empty text of at most {max_length} characters")
    reject_secret_or_path(value, field)
    return value


def _id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"{field} must be a stable identifier")
    return value


def _tags(values: Sequence[str], field: str) -> tuple[str, ...]:
    result = tuple(
        _safe_text(value, f"{field}[{index}]", max_length=240) for index, value in enumerate(values)
    )
    if len(result) > 128:
        raise ValueError(f"{field} may contain at most 128 tags")
    if len(result) != len(set(result)):
        raise ValueError(f"{field} must not contain duplicate tags")
    return result


def _tupleize_json_arrays(value: Any) -> Any:
    """Normalize JSON arrays before Pydantic strict tuple validation.

    ``strict=True`` is useful at the API boundary for rejecting coercive
    scalar conversions, but JSON has arrays rather than Python tuples.  Only
    arrays are normalized; scalar types and unknown keys remain strict and
    are still handled by the closed models below.
    """

    if isinstance(value, Mapping):
        return {key: _tupleize_json_arrays(child) for key, child in value.items()}
    if isinstance(value, list):
        return tuple(_tupleize_json_arrays(child) for child in value)
    return value


class MangaRect(BaseModel):
    """Normalized ``x, y, width, height`` rectangle in the page coordinate space."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(gt=0.0, le=1.0)
    h: float = Field(gt=0.0, le=1.0)

    @model_validator(mode="after")
    def stays_inside_page(self) -> MangaRect:
        values = (self.x, self.y, self.w, self.h)
        if any(not math.isfinite(value) for value in values):
            raise ValueError("rectangle values must be finite")
        if self.x + self.w > 1.0 + 1e-9 or self.y + self.h > 1.0 + 1e-9:
            raise ValueError("rectangle must stay inside the normalized page")
        return self


class MangaStoryBible(BaseModel):
    """Small, provider-neutral story context generated from a user brief."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    premise: str | None = None
    setting: str | None = None
    tone: str | None = None
    arc: str | None = None
    ending: str | None = None

    @model_validator(mode="after")
    def has_content(self) -> MangaStoryBible:
        values = (self.premise, self.setting, self.tone, self.arc, self.ending)
        if not any(value is not None and value.strip() for value in values):
            raise ValueError("story_bible must contain at least one story field")
        for name, value in (
            ("premise", self.premise),
            ("setting", self.setting),
            ("tone", self.tone),
            ("arc", self.arc),
            ("ending", self.ending),
        ):
            if value is not None:
                _safe_text(value, f"story_bible.{name}")
        return self


class NovelAICharacterPrompt(BaseModel):
    """Human/LLM-authored character prompt, kept separate from page prose."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    natural_language: str
    tags: tuple[str, ...] = Field(default=(), max_length=64)

    @field_validator("natural_language")
    @classmethod
    def safe_natural_language(cls, value: str) -> str:
        return _safe_text(value, "novelai_prompt.natural_language")

    @field_validator("tags")
    @classmethod
    def safe_tags(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _tags(value, "novelai_prompt.tags")


class MangaCharacter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str
    appearance: str
    wardrobe: str
    accessories: str = "none"
    novelai_prompt: NovelAICharacterPrompt

    @field_validator("id")
    @classmethod
    def stable_id(cls, value: str) -> str:
        return _id(value, "character.id")

    @field_validator("name", "appearance", "wardrobe", "accessories")
    @classmethod
    def safe_fields(cls, value: str, info: Any) -> str:
        return _safe_text(value, f"character.{info.field_name}")


class MangaBackground(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    location: str
    description: str
    continuity_ref: str | None = None

    @field_validator("location", "description")
    @classmethod
    def safe_fields(cls, value: str, info: Any) -> str:
        return _safe_text(value, f"background.{info.field_name}")

    @field_validator("continuity_ref")
    @classmethod
    def safe_ref(cls, value: str | None) -> str | None:
        return _safe_optional_text(value, "background.continuity_ref", max_length=64)


class MangaPanelCharacter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    character_id: str
    position: MangaCharacterPosition
    expression: str
    pose: str
    action: str
    gaze: str
    interaction_target: str | None = None

    @field_validator("character_id")
    @classmethod
    def stable_character_id(cls, value: str) -> str:
        return _id(value, "panel.characters.character_id")

    @field_validator("expression", "pose", "action", "gaze")
    @classmethod
    def safe_fields(cls, value: str, info: Any) -> str:
        return _safe_text(value, f"panel.characters.{info.field_name}", max_length=2_000)

    @field_validator("interaction_target")
    @classmethod
    def safe_target(cls, value: str | None) -> str | None:
        return _safe_optional_text(value, "panel.characters.interaction_target", max_length=64)


class MangaCharacterPosition(BaseModel):
    """Provider-neutral placement; no claimed NovelAI positioning API shape."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    rect: MangaRect


class MangaTextBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    type: Literal["dialogue", "narration", "caption", "label", "sound_effect"]
    speaker: str | None = None
    text: str
    position: MangaRect
    style: str

    @field_validator("id")
    @classmethod
    def stable_id(cls, value: str) -> str:
        return _id(value, "text_block.id")

    @field_validator("speaker")
    @classmethod
    def stable_speaker(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if not value.strip():
            raise ValueError("speaker is required when supplied")
        return _id(value, "text_block.speaker")

    @field_validator("text")
    @classmethod
    def safe_text(cls, value: str) -> str:
        return _preserve_text(value, "text_block.text")

    @field_validator("style")
    @classmethod
    def safe_style(cls, value: str) -> str:
        return _safe_text(value, "text_block.style", max_length=1_000)


class MangaPanel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    reading_order: int = Field(ge=1, le=MANGA_MAX_PANELS)
    geometry: MangaRect
    purpose: str
    shot: str
    camera: str
    background: MangaBackground
    characters: tuple[MangaPanelCharacter, ...] = Field(default=(), max_length=MANGA_MAX_CHARACTERS)
    text_blocks: tuple[MangaTextBlock, ...] = Field(default=(), max_length=16)
    sound_effects: tuple[str, ...] = Field(default=(), max_length=16)

    @field_validator("id")
    @classmethod
    def stable_id(cls, value: str) -> str:
        return _id(value, "panel.id")

    @field_validator("purpose", "shot", "camera")
    @classmethod
    def safe_fields(cls, value: str, info: Any) -> str:
        return _safe_text(value, f"panel.{info.field_name}", max_length=2_000)

    @field_validator("sound_effects")
    @classmethod
    def safe_sound_effects(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return _tags(value, "panel.sound_effects")


class MangaPage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: Literal[1] = 1
    layout: str
    panels: tuple[MangaPanel, ...] = Field(min_length=1, max_length=MANGA_MAX_PANELS)

    @field_validator("layout")
    @classmethod
    def safe_layout(cls, value: str) -> str:
        return _safe_text(value, "page.layout", max_length=256)


class NovelAIModelSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    family: Literal["nai-diffusion-v5"]
    variant: Literal["curated", "full"]
    # The exact external API id is intentionally nullable and not allowlisted
    # here.  It must be resolved by a verified provider capability adapter.
    api_model_id: str | None = None

    @field_validator("api_model_id")
    @classmethod
    def safe_api_model_id(cls, value: str | None) -> str | None:
        return _safe_optional_text(value, "generation.model.api_model_id", max_length=256)


class MangaSeedPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["random", "fixed", "derived"]
    seed: int | None = Field(default=None, ge=0, le=2**63 - 1)

    @model_validator(mode="after")
    def valid_seed(self) -> MangaSeedPolicy:
        if self.mode == "fixed" and self.seed is None:
            raise ValueError("fixed seed policy requires a seed")
        if self.mode == "random" and self.seed is not None:
            raise ValueError("random seed policy must not contain a seed")
        return self


class MangaGenerationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    model: NovelAIModelSelection
    seed_policy: MangaSeedPolicy
    positive_tags: tuple[str, ...] = Field(default=(), max_length=128)
    negative_tags: tuple[str, ...] = Field(default=(), max_length=128)
    visual_complexity: str
    transparent_background: bool = False
    has_alpha: bool = False

    @field_validator("positive_tags", "negative_tags")
    @classmethod
    def safe_tags(cls, value: tuple[str, ...], info: Any) -> tuple[str, ...]:
        return _tags(value, f"generation.{info.field_name}")

    @field_validator("visual_complexity")
    @classmethod
    def safe_visual_complexity(cls, value: str) -> str:
        return _safe_text(value, "generation.visual_complexity", max_length=128)


class MangaGenerationManifest(BaseModel):
    """Canonical one-page NovelAI V5 manga planning manifest."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["manga_generation_manifest"] = MANGA_KIND
    schema_version: Literal[1] = MANGA_SCHEMA_VERSION
    title: str
    brief: str
    style: str
    reading_direction: Literal["rtl", "ltr", "auto", "right_to_left", "left_to_right"]
    story_bible: MangaStoryBible
    characters: tuple[MangaCharacter, ...] = Field(
        min_length=1, max_length=MANGA_MAX_CHARACTERS
    )
    pages: tuple[MangaPage, ...] = Field(min_length=1, max_length=1)
    generation: MangaGenerationSettings

    @model_validator(mode="before")
    @classmethod
    def normalize_json_arrays(cls, value: Any) -> Any:
        return _tupleize_json_arrays(value)

    @field_validator("title", "brief", "style")
    @classmethod
    def safe_fields(cls, value: str, info: Any) -> str:
        return _safe_text(value, f"manifest.{info.field_name}")

    @model_validator(mode="after")
    def valid_cross_references(self) -> MangaGenerationManifest:
        errors = _manifest_semantic_errors(self, max_characters=MANGA_MAX_CHARACTERS)
        if errors:
            raise ValueError(errors[0]["message"])
        return self


class CompiledCharacterPromptBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    character_id: str
    name: str
    natural_language: str
    prompt: str
    tags: tuple[str, ...] = ()


class CompiledNovelAIPrompt(BaseModel):
    """Deterministic provider-neutral compiler result."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_positive: str
    page_negative: str
    character_prompt_blocks: tuple[CompiledCharacterPromptBlock, ...]
    position_prose: str
    positioning_api: Literal["pending"] = "pending"
    text_instructions: str
    provider_payload_pending: bool = True
    provider_payload_status: Literal["pending"] = "pending"
    manifest_hash: str
    compiler_version: Literal["novelai-manga-compiler-1"] = MANGA_COMPILER_VERSION

    @field_validator("manifest_hash")
    @classmethod
    def valid_hash(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("manifest_hash must be a lowercase SHA-256")
        return value

    @model_validator(mode="after")
    def no_provider_secrets(self) -> CompiledNovelAIPrompt:
        reject_secret_or_path(self.model_dump(mode="python"), "compiled_manga_prompt")
        return self

    @property
    def positive_prompt(self) -> str:
        return self.page_positive

    @property
    def negative_prompt(self) -> str:
        return self.page_negative


class CompiledNovelAIPanelPrompt(BaseModel):
    """One-panel prompt used by the deterministic composition fallback."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    panel_id: str
    reading_order: int = Field(ge=1, le=MANGA_MAX_PANELS)
    positive_prompt: str
    negative_prompt: str
    dialogue: tuple[str, ...] = ()
    manifest_hash: str
    compiler_version: Literal["novelai-manga-compiler-1"] = MANGA_COMPILER_VERSION

    @field_validator("manifest_hash")
    @classmethod
    def valid_hash(cls, value: str) -> str:
        if not _SHA256_RE.fullmatch(value):
            raise ValueError("manifest_hash must be a lowercase SHA-256")
        return value

    @model_validator(mode="after")
    def no_provider_secrets(self) -> CompiledNovelAIPanelPrompt:
        reject_secret_or_path(self.model_dump(mode="python"), "compiled_manga_panel_prompt")
        return self


def _rect_overlap(left: MangaRect, right: MangaRect) -> bool:
    x_overlap = min(left.x + left.w, right.x + right.w) - max(left.x, right.x)
    y_overlap = min(left.y + left.h, right.y + right.h) - max(left.y, right.y)
    return x_overlap > 1e-9 and y_overlap > 1e-9


def _manifest_semantic_errors(
    manifest: MangaGenerationManifest,
    *,
    max_characters: int = MANGA_MAX_CHARACTERS,
) -> list[dict[str, str]]:
    """Return deterministic cross-reference and geometry errors."""

    errors: list[dict[str, str]] = []
    character_ids = [character.id for character in manifest.characters]
    if len(character_ids) != len(set(character_ids)):
        errors.append(
            {
                "code": "duplicate_character_id",
                "field": "characters",
                "message": "character IDs must be unique",
            }
        )
    if len(character_ids) > max_characters:
        errors.append(
            {
                "code": "max_characters",
                "field": "characters",
                "message": f"at most {max_characters} characters are supported",
            }
        )

    page = manifest.pages[0]
    panels = page.panels
    panel_ids = [panel.id for panel in panels]
    if len(panel_ids) != len(set(panel_ids)):
        errors.append(
            {
                "code": "duplicate_panel_id",
                "field": "pages[0].panels",
                "message": "panel IDs must be unique",
            }
        )
    orders = [panel.reading_order for panel in panels]
    if len(orders) != len(set(orders)):
        errors.append(
            {
                "code": "duplicate_reading_order",
                "field": "pages[0].panels",
                "message": "reading_order values must be unique",
            }
        )
    elif sorted(orders) != list(range(1, len(orders) + 1)):
        errors.append(
            {
                "code": "reading_order_sequence",
                "field": "pages[0].panels",
                "message": "reading_order must be contiguous from 1",
            }
        )
    for index, left in enumerate(panels):
        for right in panels[index + 1 :]:
            if _rect_overlap(left.geometry, right.geometry):
                errors.append(
                    {
                        "code": "panel_overlap",
                        "field": "pages[0].panels",
                        "message": f"panels {left.id} and {right.id} overlap",
                    }
                )
    panel_id_set = set(panel_ids)
    character_id_set = set(character_ids)
    text_ids: list[str] = []
    for panel_index, panel in enumerate(panels):
        ref = panel.background.continuity_ref
        if ref is not None and ref not in panel_id_set:
            errors.append(
                {
                    "code": "unknown_panel_id",
                    "field": f"pages[0].panels[{panel_index}].background.continuity_ref",
                    "message": f"unknown panel ID: {ref}",
                }
            )
        seen_panel_characters: set[str] = set()
        for character_index, placement in enumerate(panel.characters):
            field = f"pages[0].panels[{panel_index}].characters[{character_index}]"
            if placement.character_id not in character_id_set:
                errors.append(
                    {
                        "code": "unknown_character_id",
                        "field": field,
                        "message": f"unknown character ID: {placement.character_id}",
                    }
                )
            if placement.character_id in seen_panel_characters:
                errors.append(
                    {
                        "code": "duplicate_panel_character",
                        "field": field,
                        "message": "a character may appear once per panel",
                    }
                )
            seen_panel_characters.add(placement.character_id)
            if (
                placement.interaction_target is not None
                and placement.interaction_target not in character_id_set
            ):
                errors.append(
                    {
                        "code": "unknown_interaction_target",
                        "field": field,
                        "message": f"unknown interaction target: {placement.interaction_target}",
                    }
                )
        for text_index, block in enumerate(panel.text_blocks):
            field = f"pages[0].panels[{panel_index}].text_blocks[{text_index}]"
            if block.id in text_ids:
                errors.append(
                    {
                        "code": "duplicate_text_block_id",
                        "field": field,
                        "message": f"duplicate text block ID: {block.id}",
                    }
                )
            text_ids.append(block.id)
            if block.type == "dialogue" and block.speaker is None:
                errors.append(
                    {
                        "code": "speaker_required",
                        "field": field,
                        "message": "dialogue text blocks require a speaker",
                    }
                )
            if block.speaker is not None and block.speaker not in character_id_set:
                errors.append(
                    {
                        "code": "unknown_speaker_id",
                        "field": field,
                        "message": f"unknown speaker ID: {block.speaker}",
                    }
                )
    return errors


def validate_manga_manifest(
    value: MangaGenerationManifest | Mapping[str, Any],
    *,
    max_characters: int = MANGA_MAX_CHARACTERS,
) -> list[dict[str, str]]:
    """Return stable semantic errors without allowing an LLM shape through.

    ``max_characters`` is an explicit capability argument for a future V5
    ceiling.  The MVP default is two and the compiler always uses that
    default unless a caller intentionally validates a larger capability.
    """

    try:
        if isinstance(value, MangaGenerationManifest):
            manifest = value
        elif isinstance(value, Mapping):
            reject_secret_or_path(value, "manga.manifest")
            manifest = MangaGenerationManifest.model_validate(value)
        else:
            return [{"code": "shape", "field": "manifest", "message": "manifest must be an object"}]
    except (ValidationError, ValueError, TypeError) as exc:
        # Pydantic's root validator stores the original ValueError under
        # ``ctx.error``.  Keep that message so semantic callers receive a
        # stable code instead of only the generic "1 validation error" line.
        message = ""
        error_location: str = ""
        if isinstance(exc, ValidationError):
            details = exc.errors()
            if details:
                error_location = ".".join(str(part) for part in details[0].get("loc", ()))
                context = details[0].get("ctx", {})
                original = context.get("error") if isinstance(context, Mapping) else None
                if isinstance(original, Exception):
                    message = str(original)
                elif isinstance(original, str):
                    message = original
                if not message:
                    message = str(details[0].get("msg", ""))
        if not message:
            message = str(exc).splitlines()[0] if str(exc) else "manifest is invalid"
        lowered = message.lower()
        if "extra inputs are not permitted" in lowered or "extra_forbidden" in lowered:
            code = "extra_field"
        elif ("character" in lowered and "at most" in lowered) or (
            error_location == "characters" and "at most" in lowered
        ):
            code = "max_characters"
        elif "rectangle" in lowered or "geometry" in error_location or "position" in error_location:
            code = "geometry_out_of_range"
        elif "duplicate character" in lowered:
            code = "duplicate_character_id"
        elif "duplicate panel" in lowered:
            code = "duplicate_panel_id"
        elif "unknown panel" in lowered:
            code = "unknown_panel_id"
        elif "unknown character" in lowered:
            code = "unknown_character_id"
        elif "unknown speaker" in lowered:
            code = "unknown_speaker_id"
        elif "unknown interaction" in lowered:
            code = "unknown_interaction_target"
        elif "duplicate text" in lowered:
            code = "duplicate_text_block_id"
        elif "once per panel" in lowered:
            code = "duplicate_panel_character"
        elif "speaker" in lowered and "require" in lowered:
            code = "speaker_required"
        elif "overlap" in lowered:
            code = "panel_overlap"
        elif "reading_order" in lowered and "unique" in lowered:
            code = "duplicate_reading_order"
        elif "contiguous" in lowered:
            code = "reading_order_sequence"
        elif "reading_order" in lowered:
            code = "reading_order"
        else:
            code = "shape"
        return [{"code": code, "field": "manifest", "message": message}]
    errors = _manifest_semantic_errors(manifest, max_characters=max_characters)
    return errors


def _surface(text: str) -> str:
    """Collapse user/LLM whitespace before embedding it in compiler prose."""

    return " ".join(text.split())


def _story_lines(story: MangaStoryBible) -> list[str]:
    result: list[str] = []
    for label, value in (
        ("Premise", story.premise),
        ("Setting", story.setting),
        ("Tone", story.tone),
        ("Arc", story.arc),
        ("Ending", story.ending),
    ):
        if value is not None:
            result.append(f"{label}: {_surface(value)}")
    return result


def compile_novelai_manga_prompt(
    value: MangaGenerationManifest | Mapping[str, Any],
) -> CompiledNovelAIPrompt:
    """Compile a validated manifest to deterministic NovelAI-oriented prose.

    The returned object intentionally stops before provider payload assembly:
    NovelAI's exact V5 API model ID, positioning syntax, and text-block API are
    not guessed here.
    """

    manifest = (
        value
        if isinstance(value, MangaGenerationManifest)
        else MangaGenerationManifest.model_validate(value)
    )
    errors = validate_manga_manifest(manifest)
    if errors:
        raise ValueError("manga manifest is invalid: " + errors[0]["code"])
    manifest_hash = body_digest(manifest.model_dump(mode="json"))
    page = manifest.pages[0]
    direction = {
        "rtl": "right-to-left",
        "right_to_left": "right-to-left",
        "ltr": "left-to-right",
        "left_to_right": "left-to-right",
        "auto": "provider-neutral",
    }[manifest.reading_direction]
    positive_lines = [
        "NovelAI manga page composition.",
        f"Title: {_surface(manifest.title)}.",
        f"Style: {_surface(manifest.style)}.",
        f"Reading direction: {direction}.",
        f"Visual complexity: {_surface(manifest.generation.visual_complexity)}.",
        f"Brief: {_surface(manifest.brief)}.",
        *(_story_lines(manifest.story_bible)),
        f"Page layout: {_surface(page.layout)}.",
    ]
    for panel in sorted(page.panels, key=lambda item: item.reading_order):
        positive_lines.extend(
            (
                f"Panel {panel.reading_order}: purpose {_surface(panel.purpose)}; shot {_surface(panel.shot)}; camera {_surface(panel.camera)};",
                f"background {_surface(panel.background.location)} — {_surface(panel.background.description)}.",
            )
        )
        for placement in panel.characters:
            positive_lines.append(
                f"Place character {placement.character_id}: {_surface(placement.action)}, {_surface(placement.pose)}, "
                f"{_surface(placement.expression)}, gaze {_surface(placement.gaze)}."
            )
    positive_lines.append("Character identities and panel order are fixed by the typed manifest.")
    positive_lines.extend(f"Tag: {_surface(tag)}." for tag in manifest.generation.positive_tags)
    page_positive = "\n".join(positive_lines)
    page_negative = ", ".join(manifest.generation.negative_tags)

    blocks: list[CompiledCharacterPromptBlock] = []
    for character in manifest.characters:
        prompt = "; ".join(
            (
                _surface(character.novelai_prompt.natural_language),
                f"appearance: {_surface(character.appearance)}",
                f"wardrobe: {_surface(character.wardrobe)}",
                f"accessories: {_surface(character.accessories)}",
            )
        )
        blocks.append(
            CompiledCharacterPromptBlock(
                character_id=character.id,
                name=character.name,
                natural_language=character.novelai_prompt.natural_language,
                prompt=prompt,
                tags=character.novelai_prompt.tags,
            )
        )

    position_lines = [
        "Panel positioning prose (provider-neutral; positioning_api=pending):",
        "The exact NovelAI positioning API is intentionally unresolved; do not synthesize a provider payload.",
    ]
    for panel in sorted(page.panels, key=lambda item: item.reading_order):
        rect = panel.geometry
        position_lines.append(
            f"Panel {panel.reading_order} rect x={rect.x:g}, y={rect.y:g}, w={rect.w:g}, h={rect.h:g}."
        )
        for placement in panel.characters:
            rect = placement.position.rect
            position_lines.append(
                f"Character {placement.character_id} in panel {panel.reading_order} rect "
                f"x={rect.x:g}, y={rect.y:g}, w={rect.w:g}, h={rect.h:g}."
            )
    position_prose = "\n".join(position_lines)

    text_lines = [
        "Text instructions (provider-neutral; text-block API=pending):",
        "Text is content to place, not a guessed NovelAI API request.",
    ]
    for panel in sorted(page.panels, key=lambda item: item.reading_order):
        for block in panel.text_blocks:
            speaker = f" speaker={block.speaker}" if block.speaker is not None else ""
            rect = block.position
            text_lines.append(
                f"Panel {panel.reading_order} block {block.id} type={block.type}{speaker} "
                f"style={_surface(block.style)} rect x={rect.x:g}, y={rect.y:g}, w={rect.w:g}, h={rect.h:g}: "
                f"exact text={block.text}"
            )
    text_instructions = "\n".join(text_lines)
    compiled = CompiledNovelAIPrompt(
        page_positive=page_positive,
        page_negative=page_negative,
        character_prompt_blocks=tuple(blocks),
        position_prose=position_prose,
        text_instructions=text_instructions,
        manifest_hash=manifest_hash,
    )
    reject_secret_or_path(compiled.model_dump(mode="python"), "compiled_manga_prompt")
    return compiled


def compile_novelai_manga_panel_prompts(
    value: MangaGenerationManifest | Mapping[str, Any],
) -> tuple[CompiledNovelAIPanelPrompt, ...]:
    """Compile one short, single-panel prompt per manifest panel.

    This is intentionally separate from the whole-page compiler.  V5 can
    render the local character/action/dialogue constraints reliably, while
    exact page geometry is guaranteed by :func:`compose_manga_panels` after
    the four remote outputs return.
    """

    manifest = (
        value
        if isinstance(value, MangaGenerationManifest)
        else MangaGenerationManifest.model_validate(value)
    )
    errors = validate_manga_manifest(manifest)
    if errors:
        raise ValueError("manga manifest is invalid: " + errors[0]["code"])
    manifest_hash = body_digest(manifest.model_dump(mode="json"))
    characters = {character.id: character for character in manifest.characters}
    page = manifest.pages[0]
    compiled: list[CompiledNovelAIPanelPrompt] = []
    for panel in sorted(page.panels, key=lambda item: item.reading_order):
        positive_lines = [
            "Single Japanese manga panel, one panel only.",
            f"Style: {_surface(manifest.style)}.",
            f"Setting: {_surface(panel.background.location)} — {_surface(panel.background.description)}.",
            f"Shot: {_surface(panel.shot)}; camera: {_surface(panel.camera)}.",
            "Keep the same character appearance and outfit throughout the story.",
        ]
        for placement in panel.characters:
            character = characters[placement.character_id]
            positive_lines.append(
                f"{character.name}: {_surface(character.appearance)}, {_surface(character.wardrobe)}, "
                f"{_surface(character.accessories)}; {_surface(placement.action)}, "
                f"{_surface(placement.pose)}, {_surface(placement.expression)}, gaze {_surface(placement.gaze)}."
            )
        dialogue: list[str] = []
        for block in panel.text_blocks:
            dialogue.append(block.text)
            speaker = characters[block.speaker].name if block.speaker is not None else "narrator"
            positive_lines.append(
                f"One clear speech bubble spoken by {speaker} contains exactly the quoted text \"{block.text}\"."
            )
        if not dialogue:
            positive_lines.append("No dialogue is required for this panel.")
        negative = list(manifest.generation.negative_tags)
        negative.extend(
            (
                "multiple panels",
                "comic page layout",
                "extra people",
                "missing character",
                "extra speech bubbles",
                "English text",
                "prompt text",
                "instruction text",
                "garbled text",
                "watermark",
            )
        )
        compiled.append(
            CompiledNovelAIPanelPrompt(
                panel_id=panel.id,
                reading_order=panel.reading_order,
                positive_prompt="\n".join(positive_lines),
                negative_prompt=", ".join(dict.fromkeys(negative)),
                dialogue=tuple(dialogue),
                manifest_hash=manifest_hash,
            )
        )
    return tuple(compiled)


# Names used by API/worker integrations can remain explicit without coupling
# this module to an existing provider adapter.
MangaManifest = MangaGenerationManifest
NovelAIMangaManifest = MangaGenerationManifest
compile_manga_prompt = compile_novelai_manga_prompt
compile_manga_panel_prompts = compile_novelai_manga_panel_prompts
validate_novelai_manga_manifest = validate_manga_manifest


__all__ = [
    "MANGA_CAPABILITY_MAX_CHARACTERS",
    "MANGA_COMPILER_VERSION",
    "MANGA_KIND",
    "MANGA_MAX_CHARACTERS",
    "MANGA_MAX_PANELS",
    "MANGA_MODEL_FAMILY",
    "MANGA_SCHEMA_VERSION",
    "CompiledCharacterPromptBlock",
    "CompiledNovelAIPanelPrompt",
    "CompiledNovelAIPrompt",
    "MangaBackground",
    "MangaCharacter",
    "MangaCharacterPosition",
    "MangaGenerationManifest",
    "MangaGenerationSettings",
    "MangaManifest",
    "MangaPage",
    "MangaPanel",
    "MangaPanelCharacter",
    "MangaRect",
    "MangaSeedPolicy",
    "MangaStoryBible",
    "MangaTextBlock",
    "NovelAICharacterPrompt",
    "NovelAIMangaManifest",
    "NovelAIModelSelection",
    "compile_manga_prompt",
    "compile_manga_panel_prompts",
    "compile_novelai_manga_panel_prompts",
    "compile_novelai_manga_prompt",
    "validate_manga_manifest",
    "validate_novelai_manga_manifest",
]
