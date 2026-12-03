"""Standalone Scenario / CG Album domain contracts.

The mobile chat bridge had a useful story editor, but its implementation was
bound to SQLite and an ``asyncio`` background service.  This module keeps the
*semantic* part of that workflow in the Generation Studio domain instead:

* story JSON is normalised through typed, bounded models;
* situations have builtin/user/pinned/resettable lifecycle rules;
* a scenario draft has one common ``image_model_selection_id``;
* every scene request receives a copy of the resolved selection and therefore
  remains immutable when the album default changes; and
* queue/provider integration is represented by small synchronous hooks.  The
  API/worker can connect those hooks to the existing Run/Queue/CAS lifecycle
  without this module importing the mobile bridge or starting a task.

No provider or family names are used to decide execution here.  The catalog
resolver supplies the executor and workflow/provider details for a selected
opaque image-model ID.  Consequently a future family can be registered by the
catalog without a Scenario code change.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .image_semantics import (
    IMAGE_MAX_GENERIC_REFERENCES,
    IMAGE_MAX_TOTAL_INPUT_ASSETS,
    ImageGenerationSemantics,
    ImageStructuredCapabilities,
)


# ---------------------------------------------------------------------------
# Story schema and pure helpers
# ---------------------------------------------------------------------------

MAX_SCENES = 12
DEFAULT_SCENE_COUNT = 6
MAX_PROMPT_CHARS = 5000
MAX_DIALOGUE_CHARS = 500
MAX_DESCRIPTION_CHARS = 1200

# Billing acknowledgement belongs to the current generation operation.  It
# may be present in an old Scenario receipt, but must not be inherited by a
# later Generate/Regenerate request without a fresh explicit acknowledgement.
_OPERATION_CONSENT_KEYS = frozenset({"accept_metered_generation", "metered"})


def _strip_operation_consent(value: Any) -> Any:
    """Copy an inherited settings value while removing billing consent."""

    if isinstance(value, Mapping):
        return {
            str(key): _strip_operation_consent(item)
            for key, item in value.items()
            if str(key) not in _OPERATION_CONSENT_KEYS
        }
    if isinstance(value, list):
        return [_strip_operation_consent(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_strip_operation_consent(item) for item in value)
    return copy.deepcopy(value)


STORY_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["title", "summary", "scenes"],
    "properties": {
        "title": {"type": "string", "minLength": 1, "maxLength": 120},
        "summary": {"type": "string", "maxLength": 600},
        "scenes": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_SCENES,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "ordinal",
                    "title",
                    "description",
                    "visual_prompt",
                    "negative_prompt",
                    "speaker",
                    "dialogue",
                    "placement",
                ],
                "properties": {
                    "ordinal": {"type": "integer", "minimum": 1, "maximum": MAX_SCENES},
                    "title": {"type": "string", "minLength": 1, "maxLength": 100},
                    "description": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_DESCRIPTION_CHARS,
                    },
                    "visual_prompt": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_PROMPT_CHARS,
                    },
                    "negative_prompt": {"type": "string", "maxLength": MAX_PROMPT_CHARS},
                    "speaker": {"type": "string", "maxLength": 80},
                    "dialogue": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_DIALOGUE_CHARS,
                    },
                    "placement": {"type": "string", "enum": ["bottom", "top", "center"]},
                },
            },
        },
    },
}

PROMPT_REFRESH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scenes"],
    "properties": {
        "scenes": {
            "type": "array",
            "minItems": 1,
            "maxItems": MAX_SCENES,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["ordinal", "visual_prompt", "negative_prompt"],
                "properties": {
                    "ordinal": {"type": "integer", "minimum": 1, "maximum": MAX_SCENES},
                    "visual_prompt": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": MAX_PROMPT_CHARS,
                    },
                    "negative_prompt": {"type": "string", "maxLength": MAX_PROMPT_CHARS},
                },
            },
        }
    },
}


class StoryScene(BaseModel):
    """One editable scene in a typed Story draft."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ordinal: int = Field(ge=1, le=MAX_SCENES)
    title: str = Field(min_length=1, max_length=100)
    description: str = Field(min_length=1, max_length=MAX_DESCRIPTION_CHARS)
    visual_prompt: str = Field(min_length=1, max_length=MAX_PROMPT_CHARS)
    negative_prompt: str = Field(default="", max_length=MAX_PROMPT_CHARS)
    speaker: str = Field(max_length=80)
    dialogue: str = Field(min_length=1, max_length=MAX_DIALOGUE_CHARS)
    placement: str

    @field_validator("title", "description", "visual_prompt", "negative_prompt", "speaker", "dialogue")
    @classmethod
    def trim_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("placement")
    @classmethod
    def placement_value(cls, value: str) -> str:
        if value not in {"bottom", "top", "center"}:
            return "bottom"
        return value

    # Compatibility with the legacy dictionary-shaped editor payload.  Typed
    # callers should prefer attributes/model_dump, while API adapters can use
    # ``scene["visual_prompt"]`` during migration.
    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


class Story(BaseModel):
    """Validated Story JSON with deterministic scene ordinals."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str = Field(min_length=1, max_length=120)
    summary: str = Field(max_length=600)
    scenes: tuple[StoryScene, ...] = Field(min_length=1, max_length=MAX_SCENES)

    @field_validator("title", "summary")
    @classmethod
    def trim_header(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def scene_ordinals_are_sequential(self) -> "Story":
        if tuple(scene.ordinal for scene in self.scenes) != tuple(range(1, len(self.scenes) + 1)):
            raise ValueError("story scene ordinals must be sequential")
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)


def _clip(value: Any, limit: int) -> str:
    return str(value or "").strip()[:limit]


def clamp_scene_count(value: Any, default: int = DEFAULT_SCENE_COUNT) -> int:
    try:
        return max(1, min(MAX_SCENES, int(value)))
    except (TypeError, ValueError):
        return default


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from an LLM response, accepting markdown fences."""

    text = (raw_text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    candidates = [text]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        candidates.append(text[start : end + 1])
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ValueError("LLM response did not contain a valid JSON object.")


def _story_input(data: Mapping[str, Any] | Story) -> dict[str, Any]:
    return copy.deepcopy(data.as_dict() if isinstance(data, Story) else dict(data))


def normalize_story(data: Mapping[str, Any] | Story, page_count: int | None = None) -> Story:
    """Validate and normalise legacy/LLM Story JSON.

    Older builtin stories did not carry ``description``.  For compatibility,
    a missing/blank description is derived from the scene title or visual
    prompt before typed validation.  Supplied ordinals are deliberately
    rewritten to their array order so scene identity cannot be duplicated by
    an LLM response.
    """

    compatible = _story_input(data)
    scenes = compatible.get("scenes")
    if not isinstance(scenes, list):
        raise ValueError("Invalid story JSON at scenes: must be an array")
    prepared: list[dict[str, Any]] = []
    for index, raw_scene in enumerate(scenes, start=1):
        if not isinstance(raw_scene, Mapping):
            raise ValueError(f"Invalid story JSON at scenes.{index - 1}: must be an object")
        scene = dict(raw_scene)
        if not str(scene.get("description") or "").strip():
            scene["description"] = str(scene.get("title") or "").strip() or str(
                scene.get("visual_prompt") or ""
            ).strip()
        scene["ordinal"] = index
        prepared.append(scene)
    compatible["scenes"] = prepared
    try:
        story = Story.model_validate(compatible)
    except Exception as exc:
        # Keep the old helper's concise, path-oriented ValueError contract.
        raise ValueError(f"Invalid story JSON: {exc}") from exc
    if page_count is not None and len(story.scenes) != clamp_scene_count(page_count):
        raise ValueError(
            f"LLM returned {len(story.scenes)} scenes; {clamp_scene_count(page_count)} were requested."
        )
    return story


def fit_preset_story(story: Mapping[str, Any] | Story, page_count: int, character_name: str) -> Story:
    """Expand/repeat a saved Situation to the requested scene count."""

    target = clamp_scene_count(page_count)
    source = normalize_story(story)
    fitted: list[dict[str, Any]] = []
    for index in range(target):
        source_scene = source.scenes[index % len(source.scenes)].model_dump(mode="json")
        continuation = index // len(source.scenes)
        source_scene["ordinal"] = index + 1
        if continuation:
            source_scene["title"] = f"{source_scene['title']}・続き{continuation + 1}"
            source_scene["visual_prompt"] += (
                ", a distinct continuation moment, alternate expression and composition, "
                f"panel {index + 1}"
            )
        limits = {
            "title": 100,
            "description": MAX_DESCRIPTION_CHARS,
            "visual_prompt": MAX_PROMPT_CHARS,
            "negative_prompt": MAX_PROMPT_CHARS,
            "speaker": 80,
            "dialogue": MAX_DIALOGUE_CHARS,
        }
        for key, limit in limits.items():
            source_scene[key] = _clip(
                str(source_scene.get(key) or "").replace("{{character}}", character_name), limit
            )
        fitted.append(source_scene)
    return normalize_story(
        {
            "title": _clip(source.title.replace("{{character}}", character_name), 120),
            "summary": _clip(source.summary.replace("{{character}}", character_name), 600),
            "scenes": fitted,
        },
        target,
    )


def apply_prompt_refresh(
    story: Mapping[str, Any] | Story,
    data: Mapping[str, Any],
    ordinals: Sequence[int] | None = None,
) -> Story:
    """Apply only LLM prompt updates for eligible description-edited scenes.

    The caller computes ``ordinals`` by comparing the previous draft with the
    human edit.  A scene with a changed ``visual_prompt`` or
    ``negative_prompt`` is intentionally absent, so a human prompt can never
    be silently replaced by refresh output.
    """

    normalized = normalize_story(story)
    if not isinstance(data, Mapping) or not isinstance(data.get("scenes"), list):
        raise ValueError("Invalid refreshed prompt JSON at scenes: must be an array")
    expected = (
        sorted({int(value) for value in ordinals})
        if ordinals is not None
        else [scene.ordinal for scene in normalized.scenes]
    )
    refreshed = data["scenes"]
    if len(refreshed) != len(expected):
        raise ValueError("Refreshed prompt scene count does not match the draft.")
    actual: list[int] = []
    by_ordinal: dict[int, Mapping[str, Any]] = {}
    for item in refreshed:
        if not isinstance(item, Mapping):
            raise ValueError("Invalid refreshed prompt scene")
        try:
            ordinal = int(item["ordinal"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Invalid refreshed prompt ordinal") from exc
        if "visual_prompt" not in item or "negative_prompt" not in item:
            raise ValueError("Refreshed scenes require visual_prompt and negative_prompt")
        if not str(item.get("visual_prompt") or "").strip():
            raise ValueError("Refreshed visual_prompt must not be empty")
        if len(str(item.get("visual_prompt") or "")) > MAX_PROMPT_CHARS:
            raise ValueError("Refreshed visual_prompt is too long")
        if len(str(item.get("negative_prompt") or "")) > MAX_PROMPT_CHARS:
            raise ValueError("Refreshed negative_prompt is too long")
        actual.append(ordinal)
        by_ordinal[ordinal] = item
    if actual != expected:
        raise ValueError("Refreshed prompt ordinals are out of order.")
    merged = normalized.as_dict()
    for scene in merged["scenes"]:
        item = by_ordinal.get(int(scene["ordinal"]))
        if item is not None:
            scene["visual_prompt"] = _clip(item.get("visual_prompt"), MAX_PROMPT_CHARS)
            scene["negative_prompt"] = _clip(item.get("negative_prompt"), MAX_PROMPT_CHARS)
    return normalize_story(merged)


def build_story_messages(
    *,
    character: Mapping[str, Any],
    direction: str,
    page_count: int,
    output_language: str = "Japanese",
) -> tuple[str, str]:
    """Build provider-neutral prompts for an LLM Story planner."""

    count = clamp_scene_count(page_count)
    name = _clip(character.get("name"), 80)
    context = _clip(character.get("positive_prompt"), 3000)
    system = (
        "You design coherent scene plans for an illustrated CG album. Return JSON only and obey "
        "the supplied JSON Schema. Create a clear beginning, development, and satisfying final "
        "beat. Every panel must be visually distinct while preserving the same character and "
        "outfit. Write visual_prompt as production-ready English image tags. Do not repeat the "
        "character's base prompt or LoRA names in visual_prompt; the host application appends "
        "those safely. Dialogue must be natural, concise, and written in the requested language."
    )
    user = (
        f"Character name: {name}\n"
        f"Character context (do not copy verbatim): {context}\n"
        f"Creative direction: {_clip(direction, 2000) or 'Create an appealing original situation.'}\n"
        f"Number of scenes: exactly {count}\n"
        f"Dialogue language: {output_language}\nDescription language: {output_language}\n"
        "Use one dialogue line per scene. The speaker should normally be the character name. "
        "Choose placement from bottom, top, or center so it avoids the main face.\n"
        f"JSON Schema:\n{json.dumps(STORY_JSON_SCHEMA, ensure_ascii=False, separators=(',', ':'))}"
    )
    return system, user


def build_prompt_refresh_messages(
    *, character: Mapping[str, Any], story: Mapping[str, Any] | Story, ordinals: Sequence[int] | None = None
) -> tuple[str, str]:
    """Build a refresh request containing only eligible edited scenes."""

    normalized = normalize_story(story)
    targets = set(ordinals) if ordinals is not None else None
    source = [
        {
            "ordinal": scene.ordinal,
            "description": scene.description,
            "current_visual_prompt": scene.visual_prompt,
            "current_negative_prompt": scene.negative_prompt,
        }
        for scene in normalized.scenes
        if targets is None or scene.ordinal in targets
    ]
    system = (
        "You convert edited natural-language CG scene descriptions into production-ready English "
        "visual prompts. Return JSON only and obey the supplied schema. Preserve the registered "
        "character and outfit without repeating the host's character base prompt. Do not add "
        "dialogue, captions, speech bubbles, signatures, or visible text."
    )
    user = (
        f"Character name: {_clip(character.get('name'), 80)}\n"
        f"Character context (do not copy verbatim): {_clip(character.get('positive_prompt'), 3000)}\n"
        f"Edited scenes:\n{json.dumps(source, ensure_ascii=False)}\n"
        "Return exactly one entry per listed scene, in the same order, reusing the same ordinal "
        "values. Do not add entries for scenes that are not listed.\n"
        f"JSON Schema:\n{json.dumps(PROMPT_REFRESH_SCHEMA, ensure_ascii=False, separators=(',', ':'))}"
    )
    return system, user


# ---------------------------------------------------------------------------
# Situation and immutable execution contracts
# ---------------------------------------------------------------------------


class ScenarioError(ValueError):
    """Base class for expected Scenario validation failures."""


class SituationNotFound(ScenarioError):
    pass


class ModelUnavailableError(ScenarioError):
    """Raised before queueing when a catalog selection is unavailable."""

    def __init__(self, message: str, *, selection_id: str = "", issues: Sequence[Any] = ()) -> None:
        super().__init__(message)
        self.selection_id = selection_id
        self.issues = tuple(issues)


class PromptRefreshError(ScenarioError):
    pass


class ScenarioConflict(ScenarioError):
    pass


class Situation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    title: str = Field(min_length=1, max_length=120)
    summary: str = Field(default="", max_length=600)
    source: str = Field(default="user", max_length=40)
    story: Story
    pinned: bool = False
    resettable: bool = False
    revision: int = Field(default=1, ge=1)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="before")
    @classmethod
    def normalise_story(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and not isinstance(value.get("story"), Story):
            value = dict(value)
            value["story"] = normalize_story(value.get("story") or {})
        return value

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


class ImageSelectionSnapshot(BaseModel):
    """Secret/path-free resolved image selection stored in each scene request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_model_selection_id: str = Field(min_length=1, max_length=200)
    engine_id: str | None = Field(default=None, max_length=160)
    family_id: str | None = Field(default=None, max_length=160)
    model_id: str | None = Field(default=None, max_length=200)
    executor_kind: str | None = Field(default=None, max_length=80)
    provider_id: str | None = Field(default=None, max_length=160)
    # Concrete server-only model string used by the worker.  The public
    # ``model_id`` remains the catalog identifier; keeping both avoids model
    # drift while still allowing Comfy checkpoint IDs to stay opaque.
    provider_model_id: str | None = Field(default=None, max_length=200)
    external_model_id: str | None = Field(default=None, max_length=200)
    max_input_assets: int = Field(
        default=0,
        strict=True,
        ge=0,
        le=IMAGE_MAX_TOTAL_INPUT_ASSETS,
    )
    max_reference_assets: int = Field(
        default=IMAGE_MAX_GENERIC_REFERENCES,
        strict=True,
        ge=0,
        le=IMAGE_MAX_GENERIC_REFERENCES,
    )
    # Capability metadata is server-resolved and travels with the in-memory
    # selection snapshot so Sequence-generated structured semantics can be
    # preflighted against the exact catalog entry.  ``exclude_if`` keeps the
    # field absent for legacy hand-built snapshots that do not provide it.
    structured_capabilities: ImageStructuredCapabilities | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    # Native cloud image calls are paid for every operation.  This server
    # resolved policy is exposed to UI/catalog consumers; it is never inferred
    # from a provider label in the browser.
    requires_metered_confirmation: bool = False
    novelai_api_model_id: str | None = Field(default=None, max_length=200)
    workflow_definition_id: str | None = Field(default=None, max_length=200)
    workflow_version_id: str | None = Field(default=None, max_length=200)
    workflow_hash: str | None = Field(default=None, max_length=128)
    compiler_version: str | None = Field(default=None, max_length=100)
    workflow_binding: dict[str, Any] = Field(default_factory=dict)
    settings: dict[str, Any] = Field(default_factory=dict)
    available: bool = True
    issues: tuple[dict[str, Any], ...] = ()

    @model_validator(mode="before")
    @classmethod
    def legacy_reference_capacity(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and "max_input_assets" not in value:
            value = dict(value)
            # Pre-catalog trusted snapshots allowed the historical three
            # references. New catalog resolutions always include an explicit
            # 0/0/1 capacity and therefore never take this compatibility path.
            value["max_input_assets"] = 3
        if isinstance(value, Mapping) and "max_reference_assets" not in value:
            value = dict(value)
            value["max_reference_assets"] = IMAGE_MAX_GENERIC_REFERENCES
        return value

    @field_validator(
        "image_model_selection_id",
        "engine_id",
        "family_id",
        "model_id",
        "executor_kind",
        "provider_id",
        "provider_model_id",
        "external_model_id",
        "novelai_api_model_id",
        "workflow_definition_id",
        "workflow_version_id",
        "workflow_hash",
        "compiler_version",
    )
    @classmethod
    def safe_identifier(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value or ".." in value or value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", value):
            raise ValueError("selection identifiers must not contain paths")
        return value

    @field_validator("settings", mode="before")
    @classmethod
    def safe_settings(cls, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("selection settings must be an object")
        cloned = copy.deepcopy(dict(value))
        _reject_secrets_or_paths(cloned)
        return cloned

    @field_validator("workflow_binding", mode="before")
    @classmethod
    def safe_workflow_binding(cls, value: Any) -> dict[str, Any]:
        cloned = copy.deepcopy(dict(value or {}))
        _reject_secrets_or_paths(cloned)
        return cloned

    @field_validator("issues", mode="before")
    @classmethod
    def issue_objects(cls, value: Any) -> tuple[dict[str, Any], ...]:
        if value is None:
            return ()
        result: list[dict[str, Any]] = []
        for item in value:
            if isinstance(item, Mapping):
                result.append(copy.deepcopy(dict(item)))
            else:
                result.append({"message": str(item)})
        return tuple(result)


class ScenarioStatus(StrEnum):
    DRAFT = "draft"
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class SceneOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    output_version_id: str
    run_id: str
    asset_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("metadata", mode="before")
    @classmethod
    def safe_metadata(cls, value: Any) -> dict[str, Any]:
        cloned = copy.deepcopy(dict(value or {}))
        _reject_secrets_or_paths(cloned)
        return cloned


class SceneRunRequest(BaseModel):
    """Provider-neutral request passed to the existing Run/Queue adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    scenario_id: str
    scene_id: str
    # Sequence generalizes the legacy 12-scene Situation contract to 128
    # ordered items. Keep Story/Scenario validation bounded separately while
    # allowing the shared provider-neutral Run request to carry that identity.
    scene_ordinal: int = Field(ge=1, le=128)
    scene_title: str = ""
    scene_description: str = ""
    speaker: str = ""
    dialogue: str = ""
    dialogue_placement: str = "bottom"
    purpose: str = "image_generation"
    image_model_selection_id: str
    selection: ImageSelectionSnapshot
    # Flattened convenience fields mirror the existing Run/Manifest contract;
    # they are copied from ``selection`` by the builder and never accepted
    # from a browser payload.
    executor_kind: str
    provider_id: str | None = None
    provider_model_id: str | None = None
    external_model_id: str | None = None
    max_input_assets: int = Field(
        default=0,
        strict=True,
        ge=0,
        le=IMAGE_MAX_TOTAL_INPUT_ASSETS,
    )
    workflow_definition_id: str | None = None
    workflow_version_id: str | None = None
    prompt: str = Field(min_length=1, max_length=100_000)
    negative_prompt: str = Field(default="", max_length=100_000)
    seed: int | None = None
    input_asset_ids: tuple[str, ...] = ()
    # Server-compiled structured image controls.  The flat prompt fields are
    # retained as the provider/display projection; this envelope is the
    # immutable execution authority for typed image semantics.
    image_semantics: ImageGenerationSemantics = Field(
        default_factory=ImageGenerationSemantics,
        exclude_if=lambda value: value.empty,
    )
    generation_settings: dict[str, Any] = Field(default_factory=dict)
    # Structured Prompt Component identities used by a Sequence scene.  The
    # compiled ``prompt`` remains the provider-facing text, while this
    # identity-only map keeps role/slot/revision provenance attached to the
    # immutable Run request without copying component source into the draft.
    prompt_component_bindings: dict[str, Any] = Field(default_factory=dict)
    idempotency_key: str
    regeneration_of_run_id: str | None = None

    @model_validator(mode="before")
    @classmethod
    def legacy_reference_capacity(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and "max_input_assets" not in value:
            value = dict(value)
            selection = value.get("selection")
            value["max_input_assets"] = selection.get("max_input_assets", 3) if isinstance(selection, Mapping) else 3
        return value

    @field_validator("generation_settings", mode="before")
    @classmethod
    def safe_generation_settings(cls, value: Any) -> dict[str, Any]:
        cloned = copy.deepcopy(dict(value or {}))
        _reject_secrets_or_paths(cloned)
        return cloned

    @field_validator("image_semantics", mode="before")
    @classmethod
    def safe_image_semantics(cls, value: Any) -> ImageGenerationSemantics:
        if value is None:
            return ImageGenerationSemantics()
        if isinstance(value, ImageGenerationSemantics):
            return value
        try:
            return ImageGenerationSemantics.model_validate(
                value.model_dump(mode="json") if isinstance(value, BaseModel) else value
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("image_semantics is invalid") from exc

    @field_validator("prompt_component_bindings", mode="before")
    @classmethod
    def safe_prompt_component_bindings(cls, value: Any) -> dict[str, Any]:
        cloned = copy.deepcopy(dict(value or {}))
        _reject_secrets_or_paths(cloned)
        return cloned

    @field_validator("input_asset_ids", mode="before")
    @classmethod
    def immutable_assets(cls, value: Any) -> tuple[str, ...]:
        refs = tuple(str(item) for item in (value or ()))
        for ref in refs:
            if not ref or "\x00" in ref or ref.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:[\\/]", ref) or ".." in ref:
                raise ValueError("input assets must be server-issued references")
        if len(refs) > IMAGE_MAX_TOTAL_INPUT_ASSETS:
            raise ValueError(
                f"a scene accepts at most {IMAGE_MAX_TOTAL_INPUT_ASSETS} input assets"
            )
        if any(not re.fullmatch(r"ast_[A-Za-z0-9_-]{8,160}", ref) for ref in refs):
            raise ValueError("input assets must be opaque ast_ identifiers")
        return refs

    @model_validator(mode="after")
    def input_capacity(self) -> "SceneRunRequest":
        if len(self.input_asset_ids) > self.max_input_assets:
            raise ValueError(f"up to {self.max_input_assets} reference images are supported")
        return self

    def model_dump(self, *args: Any, **kwargs: Any) -> dict[str, Any]:  # type: ignore[override]
        data = super().model_dump(*args, **kwargs)
        selected = data.get("selection") or {}
        data["image_selection"] = {
            key: selected[key]
            for key in (
                "image_model_selection_id",
                "engine_id",
                "family_id",
                "model_id",
                "max_input_assets",
                "max_reference_assets",
                "settings",
            )
            if key in selected
        }
        # Pydantic represents tuple issue/settings fields as lists in JSON mode;
        # callers should always receive a request-shaped object either way.
        return data

    def __getitem__(self, key: str) -> Any:
        return self.to_request_dict()[key]

    @property
    def image_selection(self) -> ImageSelectionSnapshot:
        """Canonical nested name used by :class:`ExecutionManifest`."""

        return self.selection

    def to_request_dict(self) -> dict[str, Any]:
        data = self.model_dump(mode="json")
        # Keep the full server-side ``selection`` for the worker adapter, but
        # project the canonical manifest spelling to semantic fields only.
        # Provider/model/workflow concrete values remain in their dedicated
        # top-level execution fields and are never mixed into the nested
        # ImageExecutionSelection contract.
        selected = data["selection"]
        data["image_selection"] = {
            key: selected[key]
            for key in (
                "image_model_selection_id",
                "engine_id",
                "family_id",
                "model_id",
                "max_input_assets",
                "max_reference_assets",
                "settings",
            )
        }
        # Keep the explicit manifest spelling alongside the legacy nested
        # alias.  Sequence's canonical enricher may consume/replace
        # ``image_selection`` while the worker restart boundary reads this
        # server-owned semantic snapshot from ``semantic_image_selection``.
        data["semantic_image_selection"] = data["image_selection"]
        return data


class SceneRunRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    scene_id: str
    scene_ordinal: int
    request: SceneRunRequest
    status: str = "queued"
    outputs: tuple[SceneOutput, ...] = ()
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ScenarioScene(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scene_id: str
    ordinal: int
    story: StoryScene
    runs: tuple[SceneRunRecord, ...] = ()

    @property
    def latest_run(self) -> SceneRunRecord | None:
        return self.runs[-1] if self.runs else None

    @property
    def outputs(self) -> tuple[SceneOutput, ...]:
        return tuple(output for run in self.runs for output in run.outputs)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


class ScenarioSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    character_id: str | None = None
    character: dict[str, Any] = Field(default_factory=dict)
    situation_id: str | None = None
    scene_count: int = Field(ge=1, le=MAX_SCENES)
    image_model_selection_id: str
    status: ScenarioStatus = ScenarioStatus.DRAFT
    title: str = ""
    story: Story | None = None
    scenes: tuple[ScenarioScene, ...] = ()
    error: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_validator(mode="after")
    def scene_shape(self) -> "ScenarioSnapshot":
        if self.story is not None and len(self.story.scenes) != self.scene_count:
            raise ValueError("scenario story count does not match scene_count")
        if self.scenes and len(self.scenes) != self.scene_count:
            raise ValueError("scenario scene count does not match scene_count")
        return self

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


# ---------------------------------------------------------------------------
# In-memory seams
# ---------------------------------------------------------------------------


def _reject_secrets_or_paths(value: Any, *, _key: str = "") -> None:
    """Reject values that must never enter a request/manifest snapshot."""

    secret_key = re.compile(r"(?:token|secret|password|credential|api[_-]?key|authorization|cookie)", re.I)
    path_key = re.compile(r"(?:path|filename|filepath|file_name|raw_graph|graph)", re.I)
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = str(key)
            if secret_key.search(name):
                raise ValueError(f"secret field is not allowed: {name}")
            if path_key.search(name) and child not in (None, "", False):
                raise ValueError(f"filesystem/raw graph field is not allowed: {name}")
            _reject_secrets_or_paths(child, _key=name)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _reject_secrets_or_paths(child, _key=_key)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_urlsafe(12)}"


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    return {key: getattr(value, key) for key in dir(value) if not key.startswith("_") and not callable(getattr(value, key))}


def _field(value: Any, *names: str, default: Any = None) -> Any:
    if value is None:
        return default
    mapping = _as_mapping(value)
    for name in names:
        if name in mapping:
            return mapping[name]
        try:
            candidate = getattr(value, name)
        except AttributeError:
            continue
        if candidate is not None:
            return candidate
    return default


def _selection_snapshot(selection: Any, selection_id: str | None = None) -> ImageSelectionSnapshot:
    """Project any catalog ``ResolvedImageSelection`` shape into our contract."""

    mapping = _as_mapping(selection)
    nested = _field(selection, "selection", "resolved", default=None)
    if nested is not None and nested is not selection:
        nested_mapping = _as_mapping(nested)
        merged = dict(nested_mapping)
        merged.update({key: value for key, value in mapping.items() if value is not None})
        mapping = merged
    selected_id = selection_id or _field(
        selection,
        "image_model_selection_id",
        "selection_id",
        "id",
        "public_id",
        default="",
    )
    if not selected_id:
        raise ValueError("resolved image selection is missing image_model_selection_id")
    issues = _field(selection, "issues", "availability_issues", default=()) or ()
    settings = _field(selection, "settings", "generation_settings", "defaults", default={}) or {}
    snapshot = ImageSelectionSnapshot(
        image_model_selection_id=str(selected_id),
        engine_id=_field(selection, "engine_id", "engine", default=None),
        family_id=_field(selection, "family_id", "family", default=None),
        model_id=_field(selection, "model_id", "model", "checkpoint_id", default=None),
        executor_kind=_field(selection, "executor_kind", "executor", default=None),
        provider_id=_field(selection, "provider_id", "provider", default=None),
        provider_model_id=_field(selection, "provider_model_id", "canonical_model_id", default=None),
        external_model_id=_field(selection, "external_model_id", "external_api_model_id", default=None),
        max_input_assets=_field(selection, "max_input_assets", "maxInputAssets", "_max_input_assets", default=3),
        max_reference_assets=_field(
            selection,
            "max_reference_assets",
            "maxReferenceAssets",
            "_max_reference_assets",
            default=IMAGE_MAX_GENERIC_REFERENCES,
        ),
        structured_capabilities=(
            _field(
                selection,
                "structured_capabilities",
                "structuredCapabilities",
                "image_structured_capabilities",
                default=None,
            )
        ),
        requires_metered_confirmation=bool(
            _field(
                selection,
                "requires_metered_confirmation",
                "requiresMeteredConfirmation",
                default=False,
            )
        ),
        novelai_api_model_id=_field(selection, "novelai_api_model_id", default=None),
        workflow_definition_id=_field(selection, "workflow_definition_id", "workflow_id", default=None),
        workflow_version_id=_field(selection, "workflow_version_id", "workflow_version", default=None),
        workflow_hash=_field(selection, "workflow_hash", default=None),
        compiler_version=_field(selection, "compiler_version", default=None),
        workflow_binding=_copy(_field(selection, "workflow_binding", default={}) or {}),
        settings=_copy(settings),
        available=bool(_field(selection, "available", "is_available", default=True)),
        issues=issues,
    )
    return snapshot


class ImageSelectionResolver(Protocol):
    """Minimal catalog seam consumed by Scenario; no provider knowledge."""

    def resolve(self, selection_id: str) -> Any: ...


class RunQueueHook(Protocol):
    """Hook to the existing Run/Queue service, invoked once per scene."""

    def __call__(self, request: SceneRunRequest) -> Any: ...


class PromptRefreshHook(Protocol):
    """Hook returning a PROMPT_REFRESH_SCHEMA object for eligible ordinals."""

    def __call__(self, *, character: Mapping[str, Any], story: Story, ordinals: Sequence[int]) -> Any: ...


@dataclass
class InMemoryScenarioStore:
    """Small test/durable-adapter seam, intentionally not SQLite or a worker."""

    include_defaults: bool = True
    situations: dict[str, Situation] = field(default_factory=dict)
    scenarios: dict[str, ScenarioSnapshot] = field(default_factory=dict)
    characters: dict[str, dict[str, Any]] = field(default_factory=dict)
    _builtin_situations: dict[str, Situation] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.include_defaults and not self.situations:
            for payload in _default_situations():
                situation = Situation.model_validate(payload)
                self.situations[situation.id] = situation
                self._builtin_situations[situation.id] = situation

    # Situation CRUD -----------------------------------------------------
    def list_situations(self) -> list[dict[str, Any]]:
        rows = sorted(
            self.situations.values(),
            key=lambda item: (-int(item.pinned), -int(item.source in {"builtin", "builtin_edited"}), item.title),
        )
        return [row.model_dump(mode="json") for row in rows]

    def get_situation(self, situation_id: str) -> dict[str, Any] | None:
        item = self.situations.get(str(situation_id))
        return item.model_dump(mode="json") if item else None

    def save_situation(self, payload: Mapping[str, Any], situation_id: str | None = None) -> dict[str, Any]:
        story = normalize_story(payload.get("story") or {})
        title = _clip(payload.get("title") or story.title, 120)
        summary = _clip(payload.get("summary") or story.summary, 600)
        if not title:
            raise ScenarioError("シチュエーション名は必須です。")
        source = _clip(payload.get("source") or "user", 40) or "user"
        existing = self.situations.get(str(situation_id)) if situation_id else None
        if existing is not None and existing.source in {"builtin", "builtin_edited"}:
            source = "builtin_edited"
        if existing is None and situation_id:
            raise SituationNotFound("Situation not found.")
        for other in self.situations.values():
            if (existing is None or other.id != existing.id) and other.title.casefold() == title.casefold():
                raise ScenarioConflict("Situation title already exists.")
        now = _now()
        row = Situation(
            id=str(situation_id or _new_id("sit")),
            title=title,
            summary=summary,
            source=source,
            story=story,
            pinned=existing.pinned if existing else bool(payload.get("pinned")),
            resettable=bool(str(situation_id or "") in self._builtin_situations),
            revision=(existing.revision + 1 if existing else 1),
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        self.situations[row.id] = row
        return row.model_dump(mode="json")

    def delete_situation(self, situation_id: str) -> bool:
        row = self.situations.get(str(situation_id))
        if row is None:
            return False
        if row.source in {"builtin", "builtin_edited"} or row.id in self._builtin_situations:
            raise ScenarioError("組み込みシチュエーションは削除できません。「初期化」で元の内容へ戻せます。")
        del self.situations[row.id]
        return True

    def reset_situation(self, situation_id: str) -> dict[str, Any]:
        original = self._builtin_situations.get(str(situation_id))
        if original is None:
            raise ScenarioError("初期化できるのは組み込みシチュエーションだけです。")
        current = self.situations.get(original.id)
        now = _now()
        restored = original.model_copy(
            update={
                "revision": (current.revision + 1 if current else 1),
                "pinned": current.pinned if current else original.pinned,
                "updated_at": now,
            }
        )
        self.situations[original.id] = restored
        return restored.model_dump(mode="json")

    def set_situation_pinned(self, situation_id: str, pinned: bool) -> dict[str, Any]:
        row = self.situations.get(str(situation_id))
        if row is None:
            raise SituationNotFound("Situation not found.")
        row = row.model_copy(update={"pinned": bool(pinned), "updated_at": _now()})
        self.situations[row.id] = row
        return row.model_dump(mode="json")

    # Character and scenario persistence seams --------------------------
    def save_character(self, payload: Mapping[str, Any], character_id: str | None = None) -> dict[str, Any]:
        row = {
            "id": str(character_id or payload.get("id") or _new_id("char")),
            "name": _clip(payload.get("name"), 80),
            "positive_prompt": _clip(payload.get("positive_prompt"), 20_000),
            "negative_prompt": _clip(payload.get("negative_prompt"), 20_000),
            "loras": _copy(payload.get("loras") or []),
        }
        if not row["name"] or not row["positive_prompt"]:
            raise ScenarioError("character name and positive_prompt are required")
        self.characters[row["id"]] = row
        return _copy(row)

    def get_character(self, character_id: str) -> dict[str, Any] | None:
        return _copy(self.characters.get(str(character_id)))

    def save_scenario(self, scenario: ScenarioSnapshot) -> ScenarioSnapshot:
        self.scenarios[scenario.id] = scenario
        return scenario.model_copy(deep=True)

    def get_scenario(self, scenario_id: str) -> ScenarioSnapshot | None:
        scenario = self.scenarios.get(str(scenario_id))
        return scenario.model_copy(deep=True) if scenario else None

    def list_scenarios(self) -> list[ScenarioSnapshot]:
        return [scenario.model_copy(deep=True) for scenario in self.scenarios.values()]


# Backward-friendly name for API adapters/tests.
ScenarioStore = InMemoryScenarioStore


# ---------------------------------------------------------------------------
# Provider-agnostic request construction
# ---------------------------------------------------------------------------


def _resolve_selection(resolver: Any, selection_id: str) -> Any:
    if resolver is None:
        return None
    if isinstance(resolver, Mapping):
        if selection_id not in resolver:
            raise ModelUnavailableError("選択した画像モデルは利用できません。", selection_id=selection_id)
        return resolver[selection_id]
    for method_name in ("resolve_selection", "resolve", "get", "lookup"):
        method = getattr(resolver, method_name, None)
        if method is None:
            continue
        try:
            value = method(selection_id)
        except ModelUnavailableError:
            raise
        except Exception as exc:
            # ImageCatalogRegistry attaches a typed ``issue`` to resolution
            # errors.  Preserve that machine-readable reason for API callers
            # instead of leaking provider internals or returning a generic
            # queue failure.
            issue = getattr(exc, "issue", None)
            issues = (issue,) if issue is not None else ()
            message = str(getattr(issue, "message", "") or str(exc) or "選択した画像モデルは利用できません。")
            action = str(getattr(issue, "action", "") or "")
            if action:
                message = f"{message} ({action})"
            raise ModelUnavailableError(message, selection_id=selection_id, issues=issues) from exc
        if inspect.isawaitable(value):
            raise ScenarioError("Scenario resolver must be synchronous")
        if value is None:
            raise ModelUnavailableError("選択した画像モデルは利用できません。", selection_id=selection_id)
        return value
    raise ScenarioError("image selection resolver has no resolve method")


def resolve_image_selection(
    image_model_selection_id: str,
    *,
    resolver: Any = None,
    resolved_selection: Any = None,
) -> ImageSelectionSnapshot:
    """Resolve a public opaque ID into an immutable semantic snapshot."""

    selection = resolved_selection if resolved_selection is not None else _resolve_selection(resolver, image_model_selection_id)
    if selection is None:
        # Drafts may be authored before the catalog is available.  Generation
        # still rejects this unresolved selection unless a resolver supplies it.
        return ImageSelectionSnapshot(image_model_selection_id=str(image_model_selection_id))
    snapshot = _selection_snapshot(selection, image_model_selection_id)
    if not snapshot.available:
        messages = [str(issue.get("message") or issue) for issue in snapshot.issues]
        message = messages[0] if messages else "選択した画像モデルは利用できません。"
        action = str(snapshot.issues[0].get("action") or "") if snapshot.issues else ""
        if action:
            message = f"{message} ({action})"
        raise ModelUnavailableError(message, selection_id=image_model_selection_id, issues=snapshot.issues)
    if not snapshot.executor_kind:
        raise ModelUnavailableError("画像モデルの実行方式を解決できません。", selection_id=image_model_selection_id)
    return snapshot


def _join_prompts(*values: Any) -> str:
    return ", ".join(text for value in values if (text := str(value or "").strip()))


def build_scene_run_request(
    *,
    scenario_id: str,
    scene_id: str,
    scene: StoryScene | Mapping[str, Any],
    image_model_selection_id: str,
    resolved_selection: Any = None,
    selection_resolver: Any = None,
    character: Mapping[str, Any] | None = None,
    generation_settings: Mapping[str, Any] | None = None,
    input_asset_ids: Iterable[str] = (),
    prompt_component_bindings: Mapping[str, Any] | None = None,
    image_semantics: ImageGenerationSemantics | Mapping[str, Any] | None = None,
    run_id: str | None = None,
    regeneration_of_run_id: str | None = None,
    seed: int | None = None,
    idempotency_key: str | None = None,
) -> SceneRunRequest:
    """Create one immutable, provider-neutral scene request.

    ``selection`` is captured exactly once by the caller and copied into the
    request.  No family/provider switch appears here; the executor is simply
    the value resolved by the catalog.
    """

    typed_scene = scene if isinstance(scene, StoryScene) else StoryScene.model_validate(scene)
    selection = resolve_image_selection(
        image_model_selection_id,
        resolver=selection_resolver,
        resolved_selection=resolved_selection,
    )
    if not selection.executor_kind:
        raise ModelUnavailableError(
            "画像モデルの実行方式を解決できません。",
            selection_id=image_model_selection_id,
            issues=selection.issues,
        )
    settings = _copy(dict(generation_settings or {}))
    _reject_secrets_or_paths(settings)
    if settings:
        # Catalog defaults are part of the resolved selection; explicit
        # generation controls override them in the immutable scene snapshot.
        selection = selection.model_copy(
            update={
                "settings": {
                    **_strip_operation_consent(selection.settings),
                    **settings,
                }
            },
            deep=True,
        )
    elif selection.settings:
        # A catalog/cache snapshot may contain legacy billing bits.  Keep them
        # out of a new request unless they came from the current settings
        # layer above.
        selection = selection.model_copy(
            update={"settings": _strip_operation_consent(selection.settings)},
            deep=True,
        )
    character = character or {}
    typed_image_semantics = (
        image_semantics
        if isinstance(image_semantics, ImageGenerationSemantics)
        else ImageGenerationSemantics.model_validate(
            image_semantics.model_dump(mode="json")
            if isinstance(image_semantics, BaseModel)
            else image_semantics or {}
        )
    )
    prompt = _join_prompts(character.get("positive_prompt"), typed_scene.visual_prompt)
    if not prompt:
        raise ScenarioError("scene prompt is empty")
    negative = _join_prompts(character.get("negative_prompt"), typed_scene.negative_prompt)
    request_id = str(run_id or _new_id("run"))
    # Include a random run nonce so same-model regeneration cannot collide with
    # the previous idempotency key while preserving the same semantic selection.
    digest_payload = {
        "scenario_id": scenario_id,
        "scene_id": scene_id,
        "ordinal": typed_scene.ordinal,
        "selection": selection.model_dump(mode="json"),
        "prompt": prompt,
        "negative_prompt": negative,
        "settings": settings,
        "seed": seed,
        "regeneration_of": regeneration_of_run_id,
        "nonce": secrets.token_hex(8),
    }
    if not typed_image_semantics.empty:
        digest_payload["image_semantics"] = typed_image_semantics.model_dump(mode="json")
    digest = hashlib.sha256(json.dumps(digest_payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    request = SceneRunRequest(
        run_id=request_id,
        scenario_id=scenario_id,
        scene_id=scene_id,
        scene_ordinal=typed_scene.ordinal,
        scene_title=typed_scene.title,
        scene_description=typed_scene.description,
        speaker=typed_scene.speaker,
        dialogue=typed_scene.dialogue,
        dialogue_placement=typed_scene.placement,
        image_model_selection_id=image_model_selection_id,
        selection=selection,
        executor_kind=selection.executor_kind,
        provider_id=selection.provider_id,
        provider_model_id=selection.provider_model_id,
        external_model_id=selection.external_model_id,
        max_input_assets=selection.max_input_assets,
        workflow_definition_id=selection.workflow_definition_id,
        workflow_version_id=selection.workflow_version_id,
        prompt=prompt,
        negative_prompt=negative,
        seed=seed,
        input_asset_ids=tuple(str(item) for item in input_asset_ids),
        image_semantics=typed_image_semantics,
        generation_settings=settings,
        prompt_component_bindings=copy.deepcopy(dict(prompt_component_bindings or {})),
        idempotency_key=idempotency_key or f"scenario-{scenario_id}-{typed_scene.ordinal}-{digest[:24]}",
        regeneration_of_run_id=regeneration_of_run_id,
    )
    return request


# Alias used by some API adapters.
build_image_scene_run_request = build_scene_run_request


def build_scene_manifest_payload(request: SceneRunRequest) -> dict[str, Any]:
    """Return the server-side payload needed to construct an immutable Run.

    This is intentionally a payload helper rather than an ``ExecutionManifest``
    constructor: scope, manifest IDs, workflow hashes and CAS references are
    owned by the existing API/core repositories.  The helper makes the exact
    Scenario-to-Run seam explicit for those adapters.
    """

    data = request.to_request_dict()
    data["selection"] = data["image_selection"]
    data["semantic_image_selection"] = data["image_selection"]
    return data


def build_scene_run_requests(
    *,
    scenario_id: str,
    scenes: Sequence[StoryScene | Mapping[str, Any]],
    image_model_selection_id: str,
    resolved_selection: Any = None,
    selection_resolver: Any = None,
    character: Mapping[str, Any] | None = None,
    generation_settings: Mapping[str, Any] | None = None,
    input_asset_ids: Iterable[str] = (),
    seed: int | None = None,
) -> tuple[SceneRunRequest, ...]:
    """Build a sequential set of requests from one captured selection."""

    captured = resolve_image_selection(
        image_model_selection_id,
        resolver=selection_resolver,
        resolved_selection=resolved_selection,
    )
    result: list[SceneRunRequest] = []
    for index, scene in enumerate(scenes, 1):
        typed = scene if isinstance(scene, StoryScene) else StoryScene.model_validate(scene)
        scene_id = f"scene_{scenario_id}_{typed.ordinal}"
        result.append(
            build_scene_run_request(
                scenario_id=scenario_id,
                scene_id=scene_id,
                scene=typed,
                image_model_selection_id=image_model_selection_id,
                resolved_selection=captured,
                character=character,
                generation_settings=generation_settings,
                input_asset_ids=input_asset_ids,
                seed=(seed + index - 1) if seed is not None else None,
            )
        )
    return tuple(result)


# ---------------------------------------------------------------------------
# Scenario service
# ---------------------------------------------------------------------------


@dataclass
class _ScenarioState:
    snapshot: ScenarioSnapshot
    baseline_story: Story
    default_selection: ImageSelectionSnapshot | None = None


class ScenarioService:
    """Pure Scenario orchestration with Run/Queue integration hooks.

    ``run_queue_hook`` is deliberately optional.  Without it ``generate``
    returns immutable queued requests for an API layer to persist/submit; with
    it, a hook may return ``{"output_version_id": ..., ...}`` and the scene is
    marked succeeded.  This keeps this domain module deterministic and avoids
    replacing the existing PostgreSQL/worker lifecycle with an in-process task.
    """

    def __init__(
        self,
        *,
        store: InMemoryScenarioStore | None = None,
        selection_resolver: Any = None,
        catalog: Any = None,
        run_queue_hook: RunQueueHook | None = None,
        preflight_hook: Callable[[SceneRunRequest], Any] | None = None,
        prompt_refresh_hook: PromptRefreshHook | None = None,
    ) -> None:
        self.store = store or InMemoryScenarioStore()
        self.selection_resolver = selection_resolver if selection_resolver is not None else catalog
        self.run_queue_hook = run_queue_hook
        # The API may install a synchronous semantic preflight that shares the
        # canonical image boundary without making this domain module depend on
        # FastAPI or a particular RunStore.  It runs before any Scenario state
        # is changed; an exception therefore leaves the draft untouched.
        self.preflight_hook = preflight_hook
        self.prompt_refresh_hook = prompt_refresh_hook
        self._states: dict[str, _ScenarioState] = {}

    # Situation forwarding -----------------------------------------------
    def list_situations(self) -> list[dict[str, Any]]:
        return self.store.list_situations()

    def get_situation(self, situation_id: str) -> dict[str, Any] | None:
        return self.store.get_situation(situation_id)

    def save_situation(self, payload: Mapping[str, Any], situation_id: str | None = None) -> dict[str, Any]:
        return self.store.save_situation(payload, situation_id)

    def delete_situation(self, situation_id: str) -> bool:
        return self.store.delete_situation(situation_id)

    def reset_situation(self, situation_id: str) -> dict[str, Any]:
        return self.store.reset_situation(situation_id)

    def set_situation_pinned(self, situation_id: str, pinned: bool) -> dict[str, Any]:
        return self.store.set_situation_pinned(situation_id, pinned)

    def promote_story_to_situation(self, story: Mapping[str, Any] | Story, *, title: str = "", summary: str = "") -> dict[str, Any]:
        normalized = normalize_story(story)
        return self.store.save_situation(
            {
                "title": title or normalized.title,
                "summary": summary or normalized.summary,
                "source": "llm_registered",
                "story": normalized.as_dict(),
            }
        )

    # Draft lifecycle ----------------------------------------------------
    def create_draft(
        self,
        *,
        character: Mapping[str, Any] | None = None,
        character_id: str | None = None,
        situation_id: str | None = None,
        scene_count: int = DEFAULT_SCENE_COUNT,
        page_count: int | None = None,
        image_model_selection_id: str,
        mode: str = "preset",
        story: Mapping[str, Any] | Story | None = None,
        story_generator: Callable[..., Any] | None = None,
        direction: str = "",
        output_language: str = "Japanese",
        review_before_generation: bool = True,
    ) -> ScenarioSnapshot:
        count = clamp_scene_count(page_count if page_count is not None else scene_count)
        if not str(image_model_selection_id or "").strip():
            raise ScenarioError("画像モデルを選択してください。")
        if character is None and character_id:
            character = self.store.get_character(character_id)
        character = _copy(character or {})
        if not character.get("name"):
            raise ScenarioError("先にキャラクターを登録・選択してください。")
        mode = str(mode or "preset")
        if mode not in {"preset", "llm"}:
            raise ScenarioError("mode must be preset or llm")
        selected_story: Story
        if story is not None:
            selected_story = normalize_story(story, count)
        elif mode == "preset":
            if not situation_id:
                raise SituationNotFound("Situationを選択してください。")
            situation = self.store.get_situation(situation_id)
            if situation is None:
                raise SituationNotFound("Situation not found.")
            selected_story = fit_preset_story(situation["story"], count, str(character.get("name")))
        elif story_generator is not None:
            try:
                generated = story_generator(
                    character=character,
                    direction=direction,
                    page_count=count,
                    output_language=output_language,
                )
            except TypeError:
                # A tiny compatibility affordance for test/API adapters that
                # expose the older positional callback shape.
                generated = story_generator(character, direction, count)
            if inspect.isawaitable(generated):
                raise ScenarioError("Scenario story_generator must be synchronous")
            # Legacy providers return (raw_json, provider_snapshot).
            if isinstance(generated, tuple) and generated:
                generated = generated[0]
            if isinstance(generated, str):
                generated = extract_json_object(generated)
            selected_story = normalize_story(generated, count)
        else:
            raise ScenarioError("LLM mode requires story or story_generator")
        scenario_id = _new_id("scn")
        scenes = tuple(
            ScenarioScene(
                scene_id=_new_id("scene"),
                ordinal=scene.ordinal,
                story=scene,
            )
            for scene in selected_story.scenes
        )
        snapshot = ScenarioSnapshot(
            id=scenario_id,
            character_id=character_id,
            character=character,
            situation_id=situation_id,
            scene_count=count,
            image_model_selection_id=str(image_model_selection_id),
            status=ScenarioStatus.DRAFT,
            title=selected_story.title,
            story=selected_story,
            scenes=scenes,
        )
        state = _ScenarioState(snapshot=snapshot, baseline_story=selected_story)
        # Resolve at draft time when a catalog is available to expose an issue
        # early, but do not queue or invoke a provider here.
        if self.selection_resolver is not None:
            state.default_selection = resolve_image_selection(
                snapshot.image_model_selection_id,
                resolver=self.selection_resolver,
            )
        self._states[scenario_id] = state
        self.store.save_scenario(snapshot)
        return snapshot.model_copy(deep=True)

    # Legacy/API spelling aliases.  The mobile bridge accepted one payload
    # object; keeping this thin adapter makes migration straightforward while
    # the canonical domain method remains typed keyword-only.
    create_story_draft = create_draft

    def create(self, payload: Mapping[str, Any] | None = None, **kwargs: Any) -> ScenarioSnapshot:
        values = dict(payload or {})
        values.update(kwargs)
        if "scene_count" not in values and "page_count" in values:
            values["scene_count"] = values.pop("page_count")
        if "image_model_selection_id" not in values:
            # A selector is mandatory for the formal workflow.  Keep an empty
            # value here only so the typed create_draft error is actionable.
            values["image_model_selection_id"] = str(values.pop("image_model_selection_id", ""))
        return self.create_draft(**values)

    create_album = create

    def get(self, scenario_id: str) -> ScenarioSnapshot | None:
        state = self._states.get(str(scenario_id))
        if state is not None:
            return state.snapshot.model_copy(deep=True)
        return self.store.get_scenario(scenario_id)

    def get_scenario(self, scenario_id: str) -> ScenarioSnapshot | None:
        return self.get(scenario_id)

    def set_default_image_model(self, scenario_id: str, image_model_selection_id: str) -> ScenarioSnapshot:
        state = self._require_state(scenario_id)
        # This intentionally changes only the album default.  Existing run
        # requests hold their own ImageSelectionSnapshot copies.
        updated = state.snapshot.model_copy(
            update={"image_model_selection_id": str(image_model_selection_id), "updated_at": _now()},
            deep=True,
        )
        state.snapshot = updated
        state.default_selection = None
        if self.selection_resolver is not None:
            state.default_selection = resolve_image_selection(str(image_model_selection_id), resolver=self.selection_resolver)
        self.store.save_scenario(updated)
        return updated.model_copy(deep=True)

    set_image_model_selection = set_default_image_model

    def edit_story(self, scenario_id: str, story: Mapping[str, Any] | Story) -> ScenarioSnapshot:
        state = self._require_state(scenario_id)
        normalized = normalize_story(story, state.snapshot.scene_count)
        scenes = tuple(
            scene.model_copy(update={"story": normalized.scenes[index]}, deep=True)
            for index, scene in enumerate(state.snapshot.scenes)
        )
        state.snapshot = state.snapshot.model_copy(
            update={"story": normalized, "title": normalized.title, "scenes": scenes, "updated_at": _now()},
            deep=True,
        )
        self.store.save_scenario(state.snapshot)
        return state.snapshot.model_copy(deep=True)

    save_story_edit = edit_story
    review_edit = edit_story

    # Generation ---------------------------------------------------------
    def _eligible_refresh_ordinals(self, state: _ScenarioState, story: Story) -> list[int]:
        previous = {scene.ordinal: scene for scene in state.baseline_story.scenes}
        result: list[int] = []
        for scene in story.scenes:
            before = previous.get(scene.ordinal)
            if before is None:
                continue
            description_changed = before.description != scene.description
            prompt_edited = before.visual_prompt != scene.visual_prompt or before.negative_prompt != scene.negative_prompt
            if description_changed and not prompt_edited:
                result.append(scene.ordinal)
        return result

    def _refresh_story_if_needed(self, state: _ScenarioState, story: Story) -> Story:
        ordinals = self._eligible_refresh_ordinals(state, story)
        if not ordinals or self.prompt_refresh_hook is None:
            return story
        try:
            try:
                refreshed = self.prompt_refresh_hook(
                    character=state.snapshot.character,
                    story=story,
                    ordinals=ordinals,
                )
            except TypeError:
                refreshed = self.prompt_refresh_hook(state.snapshot.character, story, ordinals)  # type: ignore[misc]
            if inspect.isawaitable(refreshed):
                raise ScenarioError("Scenario prompt_refresh_hook must be synchronous")
            if isinstance(refreshed, str):
                refreshed = extract_json_object(refreshed)
            return apply_prompt_refresh(story, refreshed, ordinals)
        except Exception as exc:
            raise PromptRefreshError(str(exc)) from exc

    def generate(
        self,
        scenario_id: str,
        *,
        story: Mapping[str, Any] | Story | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] = (),
        seed: int | None = None,
        run_queue_hook: RunQueueHook | None = None,
    ) -> ScenarioSnapshot:
        state = self._require_state(scenario_id)
        if state.snapshot.status not in {ScenarioStatus.DRAFT, ScenarioStatus.FAILED}:
            raise ScenarioConflict("編集待ちの構成だけ画像生成を開始できます。")
        current_story = normalize_story(story or state.snapshot.story or {}, state.snapshot.scene_count)
        current_story = self._refresh_story_if_needed(state, current_story)
        retrying_failed = state.snapshot.status == ScenarioStatus.FAILED
        # Resolve once before creating *any* run, so an unavailable selection
        # cannot leave a partially queued album.
        # Refresh through the current server resolver for every Generate.
        # The durable Scenario snapshot may outlive a worker/API restart, and
        # its cached selection can lack the latest workflow refs/provider
        # resolution even though the opaque selection ID is unchanged.
        selection = (
            resolve_image_selection(state.snapshot.image_model_selection_id, resolver=self.selection_resolver)
            if self.selection_resolver is not None
            else state.default_selection
        )
        if selection is None or selection.image_model_selection_id != state.snapshot.image_model_selection_id:
            selection = resolve_image_selection(state.snapshot.image_model_selection_id, resolver=self.selection_resolver)
        run_hook = run_queue_hook if run_queue_hook is not None else self.run_queue_hook
        preflight_hook = self.preflight_hook
        run_records: list[SceneRunRecord] = []
        scene_rows: dict[int, ScenarioScene] = {}
        run_selection_id = state.snapshot.image_model_selection_id
        source_snapshot = state.snapshot
        # Capture the selection snapshot once.  A hook is allowed to mutate the
        # album default for a later user action, but never this run's scenes.
        selection = ImageSelectionSnapshot.model_validate(selection.model_dump(mode="python"))
        planned: list[tuple[StoryScene, ScenarioScene, SceneRunRequest]] = []
        for scene in current_story.scenes:
            existing_scene = next(item for item in source_snapshot.scenes if item.ordinal == scene.ordinal)
            # A partial queue failure may have already committed canonical Runs
            # for some scenes.  Retrying the Scenario must not duplicate those
            # queued/running/completed scenes; an explicit scene regeneration
            # remains the opt-in path for another Run.
            if retrying_failed and existing_scene.latest_run is not None and existing_scene.latest_run.status in {"queued", "running", "succeeded", "completed"}:
                scene_rows[scene.ordinal] = existing_scene.model_copy(update={"story": scene}, deep=True)
                continue
            request = build_scene_run_request(
                scenario_id=source_snapshot.id,
                scene_id=existing_scene.scene_id,
                scene=scene,
                image_model_selection_id=run_selection_id,
                resolved_selection=selection,
                character=source_snapshot.character,
                generation_settings=generation_settings,
                input_asset_ids=input_asset_ids,
                seed=(seed + scene.ordinal - 1) if seed is not None else None,
            )
            # Validate every semantic request before any Scenario state is
            # changed.  In particular, billing consent and unsupported native
            # controls cannot leave a provisional latest Run behind.
            if preflight_hook is not None:
                preflight_result = preflight_hook(request)
                if inspect.isawaitable(preflight_result):
                    raise ScenarioError("Scenario preflight_hook must be synchronous")
            planned.append((scene, existing_scene, request))

        # Queue hooks may return canonical Run IDs or outputs.  All semantic
        # validation above has completed before this loop, and the aggregate is
        # committed only after every planned scene has a complete receipt.
        for scene, existing_scene, request in planned:
            result = run_hook(request) if run_hook is not None else None
            if inspect.isawaitable(result):
                raise ScenarioError("Scenario run_queue_hook must be synchronous")
            status = "queued"
            outputs: tuple[SceneOutput, ...] = ()
            if isinstance(result, Mapping):
                status = str(result.get("status") or ("succeeded" if result.get("output_version_id") else "queued"))
                if result.get("output_version_id"):
                    outputs = (
                        SceneOutput(
                            output_version_id=str(result["output_version_id"]),
                            run_id=request.run_id,
                            asset_id=str(result["asset_id"]) if result.get("asset_id") else None,
                            metadata=result.get("metadata") or {},
                        ),
                    )
            record = SceneRunRecord(
                run_id=request.run_id,
                scene_id=existing_scene.scene_id,
                scene_ordinal=scene.ordinal,
                request=request,
                status=status,
                outputs=outputs,
            )
            run_records.append(record)
            scene_rows[scene.ordinal] = existing_scene.model_copy(update={"story": scene, "runs": (*existing_scene.runs, record)}, deep=True)
        scenes = [scene_rows[scene.ordinal] for scene in current_story.scenes]
        final_status = ScenarioStatus.COMPLETED if run_records and all(item.status in {"succeeded", "completed"} for item in run_records) else ScenarioStatus.QUEUED
        # A concurrent/user hook may change the album default while these
        # scene requests are being built.  Preserve that new default on the
        # aggregate, but never rewrite the captured run selection.
        current_default_id = state.snapshot.image_model_selection_id
        state.snapshot = state.snapshot.model_copy(
            update={"status": final_status, "image_model_selection_id": current_default_id, "story": current_story, "title": current_story.title, "scenes": tuple(scenes), "updated_at": _now()},
            deep=True,
        )
        state.baseline_story = current_story
        if current_default_id == run_selection_id:
            state.default_selection = selection
        self.store.save_scenario(state.snapshot)
        return state.snapshot.model_copy(deep=True)

    def start_generation(self, scenario_id: str, payload: Mapping[str, Any] | None = None, **kwargs: Any) -> ScenarioSnapshot:
        values = dict(payload or {})
        values.update(kwargs)
        story = values.pop("story", None)
        if "generation_settings" not in values and "generation" in values:
            values["generation_settings"] = values.pop("generation")
        return self.generate(scenario_id, story=story, **values)

    queue = generate

    def regenerate_scene(
        self,
        scenario_id: str,
        ordinal: int,
        *,
        story: Mapping[str, Any] | Story | None = None,
        image_model_selection_id: str | None = None,
        generation_settings: Mapping[str, Any] | None = None,
        input_asset_ids: Iterable[str] | None = None,
        seed: int | None = None,
        run_queue_hook: RunQueueHook | None = None,
    ) -> ScenarioSnapshot:
        state = self._require_state(scenario_id)
        try:
            scene_row = next(item for item in state.snapshot.scenes if item.ordinal == int(ordinal))
        except StopIteration as exc:
            raise ScenarioError("再生成できるシーンが見つかりません。") from exc
        edited_story = normalize_story(story, state.snapshot.scene_count) if story is not None else state.snapshot.story
        if edited_story is None:
            raise ScenarioError("シーン構成がありません。")
        edited_scene = next((item for item in edited_story.scenes if item.ordinal == int(ordinal)), None)
        if edited_scene is None:
            raise ScenarioError("再生成するシーンがStoryにありません。")
        scene_row = scene_row.model_copy(update={"story": edited_scene}, deep=True)
        selected_id = str(image_model_selection_id or state.snapshot.image_model_selection_id)
        previous = scene_row.latest_run
        effective_settings = (
            generation_settings
            if generation_settings is not None
            else (
                _strip_operation_consent(previous.request.generation_settings)
                if previous is not None
                else None
            )
        )
        effective_assets = (
            tuple(input_asset_ids)
            if input_asset_ids is not None
            else (previous.request.input_asset_ids if previous is not None else ())
        )
        selection = resolve_image_selection(selected_id, resolver=self.selection_resolver) if self.selection_resolver is not None else (
            state.default_selection if selected_id == state.snapshot.image_model_selection_id and state.default_selection else ImageSelectionSnapshot(image_model_selection_id=selected_id)
        )
        request = build_scene_run_request(
            scenario_id=state.snapshot.id,
            scene_id=scene_row.scene_id,
            scene=scene_row.story,
            image_model_selection_id=selected_id,
            resolved_selection=selection,
            character=state.snapshot.character,
            generation_settings=effective_settings,
            input_asset_ids=effective_assets,
            seed=seed,
            regeneration_of_run_id=previous.run_id if previous else None,
        )
        if self.preflight_hook is not None:
            preflight_result = self.preflight_hook(request)
            if inspect.isawaitable(preflight_result):
                raise ScenarioError("Scenario preflight_hook must be synchronous")
        hook = run_queue_hook if run_queue_hook is not None else self.run_queue_hook
        result = hook(request) if hook is not None else None
        if inspect.isawaitable(result):
            raise ScenarioError("Scenario run_queue_hook must be synchronous")
        status = "queued"
        outputs: tuple[SceneOutput, ...] = ()
        if isinstance(result, Mapping):
            status = str(result.get("status") or ("succeeded" if result.get("output_version_id") else "queued"))
            if result.get("output_version_id"):
                outputs = (
                    SceneOutput(
                        output_version_id=str(result["output_version_id"]),
                        run_id=request.run_id,
                        asset_id=str(result["asset_id"]) if result.get("asset_id") else None,
                        metadata=result.get("metadata") or {},
                    ),
                )
        record = SceneRunRecord(
            run_id=request.run_id,
            scene_id=scene_row.scene_id,
            scene_ordinal=scene_row.ordinal,
            request=request,
            status=status,
            outputs=outputs,
        )
        updated_scene = scene_row.model_copy(update={"runs": (*scene_row.runs, record)}, deep=True)
        scenes = tuple(updated_scene if item.ordinal == scene_row.ordinal else item for item in state.snapshot.scenes)
        if edited_story is not None:
            scenes = tuple(
                item.model_copy(update={"story": edited_story.scenes[item.ordinal - 1]}, deep=True)
                for item in scenes
            )
        state.snapshot = state.snapshot.model_copy(update={"story": edited_story, "title": edited_story.title, "scenes": scenes, "updated_at": _now()}, deep=True)
        state.baseline_story = edited_story
        self.store.save_scenario(state.snapshot)
        return state.snapshot.model_copy(deep=True)

    regenerate_page = regenerate_scene

    def _require_state(self, scenario_id: str) -> _ScenarioState:
        state = self._states.get(str(scenario_id))
        if state is None:
            raise ScenarioError("Scenario not found.")
        return state


# ---------------------------------------------------------------------------
# Builtin situations (copied semantic defaults, no mobile import)
# ---------------------------------------------------------------------------


def _default_story(title: str, summary: str, scenes: Sequence[tuple[str, str, str]]) -> dict[str, Any]:
    return {
        "title": title,
        "summary": summary,
        "scenes": [
            {
                "ordinal": index,
                "title": scene_title,
                "description": description,
                "visual_prompt": prompt,
                "negative_prompt": "",
                "speaker": "{{character}}",
                "dialogue": "一緒に過ごせてうれしいね。",
                "placement": "bottom" if index % 2 else "top",
            }
            for index, (scene_title, description, prompt) in enumerate(scenes, 1)
        ],
    }


def _default_situations() -> tuple[dict[str, Any], ...]:
    quiet = _default_story(
        "{{character}}と静かなカフェで",
        "雨上がりの午後、カフェで交わす穏やかな時間。",
        (
            ("窓辺で待つ", "雨上がりの午後、窓際の席で待っている。", "cozy cafe, rain-speckled window, warm afternoon light, medium shot"),
            ("注文を選ぶ", "メニューを開いて、どれにしようか迷っている。", "holding a cafe menu, coffee and dessert, soft ambient light"),
            ("カップ越しの笑顔", "カップを両手で持ち、穏やかに微笑む。", "lifting a ceramic coffee cup, gentle smile, warm bokeh, close-up"),
            ("窓の外は夕暮れ", "夕焼けの窓辺で、少し名残惜しそうにする。", "cafe window at sunset, profile view, elegant rim light"),
            ("帰り支度", "席を立ってコートを羽織りながら笑う。", "standing beside cafe table, putting on coat, evening interior"),
            ("次の約束", "薄暮の街角で振り返り、次の約束を切り出す。", "outside a cafe at blue hour, city lights, bright smile, wide shot"),
        ),
    )
    festival = _default_story(
        "{{character}}と夏祭り",
        "にぎやかな屋台通りから花火の余韻まで。",
        (
            ("鳥居の前", "夕暮れの鳥居の下で待っている。", "summer festival entrance, torii gate, paper lanterns, yukata"),
            ("屋台通り", "りんご飴を手に、屋台の明かりの中ではしゃぐ。", "festival food stalls, colorful lantern glow, candied apple"),
            ("金魚すくい", "金魚すくいの屋台で水面を真剣に見つめる。", "goldfish scooping stall, focused expression, water reflections"),
            ("静かな参道", "人混みを抜けた参道を並んで歩く。", "quiet shrine path, rows of lanterns, walking side by side"),
            ("花火が開く", "頭上の花火を見上げ、光に照らされる。", "large fireworks overhead, colored light on face, night sky"),
            ("帰り道の余韻", "祭りの終わり、星空の下で振り返る。", "festival ending, dim lanterns, starry sky, tender smile"),
        ),
    )
    return (
        {"id": "quiet-cafe", "title": "静かなカフェで待ち合わせ", "summary": "{{character}}との待ち合わせから、少し距離が縮まるまでの6場面。", "source": "builtin", "story": quiet},
        {"id": "summer-festival", "title": "夏祭りの夜", "summary": "屋台、金魚、花火を巡る王道の夏祭りCG集。", "source": "builtin", "story": festival},
    )


__all__ = [
    "DEFAULT_SCENE_COUNT",
    "MAX_SCENES",
    "MAX_PROMPT_CHARS",
    "PROMPT_REFRESH_SCHEMA",
    "STORY_JSON_SCHEMA",
    "StoryScene",
    "Story",
    "normalize_story",
    "fit_preset_story",
    "apply_prompt_refresh",
    "extract_json_object",
    "build_story_messages",
    "build_prompt_refresh_messages",
    "ScenarioError",
    "SituationNotFound",
    "ModelUnavailableError",
    "PromptRefreshError",
    "ScenarioConflict",
    "Situation",
    "ImageSelectionSnapshot",
    "SceneOutput",
    "SceneRunRequest",
    "SceneRunRecord",
    "ScenarioScene",
    "ScenarioSnapshot",
    "ImageSelectionResolver",
    "RunQueueHook",
    "PromptRefreshHook",
    "InMemoryScenarioStore",
    "ScenarioStore",
    "resolve_image_selection",
    "build_scene_run_request",
    "build_image_scene_run_request",
    "build_scene_manifest_payload",
    "build_scene_run_requests",
    "ScenarioStatus",
    "ScenarioService",
]
