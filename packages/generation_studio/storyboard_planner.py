"""Typed whole-Storyboard planning and safe Sequence projection.

The planner boundary is deliberately provider agnostic.  A configured
Assistant/LLM adapter can implement :class:`StoryboardPlannerProvider` and
return JSON-shaped data; this module validates that data, compiles only the
dynamic scene delta, and applies a reviewed proposal through the existing
Sequence revision boundary.

Planning is read-only.  Applying a proposal is the only operation here that
can mutate a Sequence, and it delegates the final write to
``SequenceService.update`` so existing run/output lineage remains server
owned.
"""

from __future__ import annotations

import copy
import asyncio
import hashlib
import inspect
import json
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator
from pydantic_core import PydanticCustomError

from .scenario import extract_json_object
from .storyboard_prompt_contract import (
    STORYBOARD_PLAN_REQUEST_PHRASE,
    output_language_instruction,
    storyboard_prompt_too_large,
)
from .sequence import (
    MAX_SEQUENCE_ITEMS,
    SequenceConflict,
    SequenceError,
    SequenceItem,
    SequenceService,
    SequenceSnapshot,
    _validate_operation_idempotency_key,
)
from .variation_program import (
    CompiledPromptFrame,
    canonical_compiled_prompt_frame_projection,
    canonical_prompt_program_member_projection,
)


STORYBOARD_PLANNER_CONTRACT_VERSION = "storyboard-planner.v1"
STORYBOARD_PLANNER_MAX_SCENES = 12
MAX_SCENE_TAGS = 48
MAX_TAG_LENGTH = 160
MAX_DIRECTION_LENGTH = 2_000
MAX_CONTEXT_REFS = 16
MAX_CLOTHING_REGIONS = 16
MAX_PROPOSAL_ID_LENGTH = 200
MAX_SOURCE_FIELD_LENGTH = 200
MAX_APPLIED_OPERATIONS = 32
MAX_STORY_TEXT_LENGTH = 16_000

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}$")
_SEQUENCE_ITEM_ID_RE = re.compile(r"^sqi_[A-Za-z0-9_-]{1,160}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
_SCENE_REPAIR_SUFFIX = "-scene-repair"
_SCENE_REPAIR_MARKER_RE = re.compile(
    r"storyboard_id=(?P<storyboard_id>[A-Za-z0-9][A-Za-z0-9_.:-]{0,199}) "
    r"base_revision=(?P<base_revision>\d+) "
    r"material_digest=(?P<material_digest>[0-9a-f]{64}|)"
)

# Formal output fields of StoryboardReusableCharacterContext.  The LLM
# output contract for ``context`` is exactly these fields; anything else
# (in particular the input-only catalog below) is rejected by the strict
# validation at the server boundary.
_OUTPUT_CONTEXT_FIELDS: tuple[str, ...] = (
    "character_name",
    "character_id",
    "character_alias",
    "aliases",
    "base_positive",
    "base_negative",
    "global_style",
    "invariant_outfit",
    "baseline_emotion",
    "quality_constraints",
    "identity_component_refs",
)

# Input-only catalog data.  These fields live on StoryboardPlannerRequest
# (and in the prompt payload) and must never be echoed into the output
# ``context``.  Keys are the snake_case name plus its camelCase alias.
_INPUT_ONLY_CONTEXT_FIELDS: dict[str, str] = {
    "character_candidates": "character_candidates",
    "characterCandidates": "character_candidates",
    "character_query": "character_query",
    "characterQuery": "character_query",
    "explicit_character_id": "explicit_character_id",
    "explicitCharacterId": "explicit_character_id",
}

# Upper bound for the empty-input-only repair: at most one repair per
# input-only field, so a proposal that echoes more than this is left
# untouched and still fails closed at strict validation.
_INPUT_ONLY_CONTEXT_REPAIR_MAX = 3


def _output_context_contract_instruction(request: StoryboardPlannerRequest) -> str:
    """Tell the LLM the exact output ``context`` schema for this request.

    The input-only catalog (character_candidates / character_query /
    explicit_character_id) and the output reusable context are different
    contracts: the catalog selects a Character, the output context only
    carries the reusable material listed below.  The resolution sentence
    is included only when a Character was actually supplied, so a request
    without a registered Character never mentions ``character_candidates```
    as something the model should produce.
    """

    if request.character_query or request.character_candidates or request.explicit_character_id:
        character_instruction = (
            "When character_candidates are supplied, resolve the natural-language Character "
            "only from those candidates: explicit_character_id always wins, an ambiguous match "
            "must return character_resolution.status=ambiguous with candidates, and a missing "
            "match must return character_resolution.status=missing plus a concrete "
            "character_proposal with a meaningful positive_prompt. Never invent a catalog id "
            "or component revision. Put resolution results only in character_resolution, "
            "character_proposal, context.character_id and context.identity_component_refs. "
        )
    else:
        character_instruction = "No character candidates are supplied in this request. "
    return (
        character_instruction
        + "The output context contains only these fields: "
        + ", ".join(_OUTPUT_CONTEXT_FIELDS)
        + ". character_candidates, character_query and explicit_character_id are input-only "
        "catalog data: never put them in the output context or anywhere else in the output. "
    )


# A Sequence item remains the durable home for this payload.  The dotted
# versioned key makes the authority explicit without introducing a second
# Sequence type or a Storyboard-only table.
STORYBOARD_SCENE_ENVELOPE_VERSION = "storyboard_planner_scene.v1"
STORYBOARD_SCENE_ENVELOPE_KEY = STORYBOARD_SCENE_ENVELOPE_VERSION


def _copy(value: Any) -> Any:
    return copy.deepcopy(value)


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, BaseModel):
        return value.model_dump(mode="python")
    return {}


def _object_value(value: Any, *names: str, default: Any = None) -> Any:
    """Read a field from either a typed PromptStore record or a fake mapping."""

    source = _mapping(value)
    for name in names:
        if name in source:
            return source[name]
        try:
            found = getattr(value, name)
        except AttributeError:
            continue
        if found is not None:
            return found
    return default


def _text(value: Any, label: str, limit: int, *, required: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    normalized = value.strip()
    if required and not normalized:
        raise ValueError(f"{label} is required")
    if len(normalized) > limit:
        raise ValueError(f"{label} is too long")
    if any(ord(character) < 32 and character not in "\t\n\r" for character in normalized):
        raise ValueError(f"{label} contains a control character")
    return normalized


# 追記2 案3: 人数・castはserver側 scene_selection[ordinal] が正。LLM出力の
# constraints/negative_delta/dynamic_tags には残さない（negative混入を防ぐ）。
_RESERVED_SCENE_KEYS = frozenset({"party_size", "cast", "character_count"})
_RESERVED_SCENE_KEY_ALIASES = frozenset({"partysize", "party size", "cast", "charactercount", "character count", "character_count", "party_size"})
_RESERVED_SCENE_STRING_RE = re.compile(r"^\s*(?:party[\s_-]?size|character[\s_-]?count|cast)\s*[:=]", re.IGNORECASE)
_RESERVED_SCENE_FIELD_SOURCES = ("partySize", "characterCount")
_RESERVED_SCENE_COLLECTIONS = (
    "constraints",
    "negative_delta",
    "dynamic_tags",
    "dynamicTags",
    "dynamic_scene_tags",
    "dynamicSceneTags",
    "scene_tags",
)


def _is_reserved_scene_key(key: Any) -> bool:
    return str(key).strip().lower() in _RESERVED_SCENE_KEY_ALIASES


def _is_reserved_scene_string(value: Any) -> bool:
    return isinstance(value, str) and bool(_RESERVED_SCENE_STRING_RE.match(value))


def _strip_reserved_scene_fields(scene: Mapping[str, Any]) -> dict[str, Any]:
    """scene dictから人数・castの予約語（キーと"party_size: N"形式の文字列）を除く。"""

    cleaned = {
        key: value
        for key, value in scene.items()
        if key not in _RESERVED_SCENE_KEYS and key not in _RESERVED_SCENE_FIELD_SOURCES
    }
    for key in _RESERVED_SCENE_COLLECTIONS:
        value = cleaned.get(key)
        if isinstance(value, list):
            cleaned[key] = [entry for entry in value if not _is_reserved_scene_string(entry)]
        elif isinstance(value, tuple):
            cleaned[key] = tuple(entry for entry in value if not _is_reserved_scene_string(entry))
    return cleaned


def _flatten_constraint_mapping(value: Mapping[str, Any]) -> list[str]:
    items: list[str] = []
    for key, item in value.items():
        if isinstance(item, bool) or item is None:
            continue
        if _is_reserved_scene_key(key):
            continue
        if isinstance(item, (str, int, float)):
            text = f"{key}: {item}".strip()
            if text:
                items.append(text[:MAX_TAG_LENGTH])
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes, bytearray)):
            for entry in item:
                if isinstance(entry, str) and entry.strip():
                    items.append(entry.strip()[:MAX_TAG_LENGTH])
    return items


# StoryboardScene の alias 定義と同じ優先順。
_SCENE_COLLECTION_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("negative_delta", ("negativeDelta", "negative_constraints", "negativeConstraints")),
    ("constraints", ("sceneConstraints",)),
    ("clothing_reinforcement", ("clothingReinforcement", "outfitReinforcement")),
)


def _string_array(value: Any) -> list[Any]:
    """LLMが配列の代わりに返した文やオブジェクトを、タグ配列へ寄せる。"""

    if value is None:
        return []
    if isinstance(value, Mapping):
        return _flatten_constraint_mapping(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, list):
                return parsed
            if isinstance(parsed, Mapping):
                return _flatten_constraint_mapping(parsed)
        return [text]
    return value if isinstance(value, list) else [value]


def _clothing_array(value: Any) -> list[Any]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text[0] in "[{":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, (list, Mapping)):
                return _clothing_array(parsed)
        return [{"region": "outfit", "tags": [text[:MAX_TAG_LENGTH]]}]
    if isinstance(value, Mapping):
        return [value]
    if not isinstance(value, list):
        return []
    clothes: list[Any] = []
    for raw_clothing in value:
        if isinstance(raw_clothing, Mapping) and "tag" in raw_clothing and "tags" not in raw_clothing:
            item = dict(raw_clothing)
            item["tags"] = [item.pop("tag")]
            clothes.append(item)
        elif isinstance(raw_clothing, str) and raw_clothing.strip():
            clothes.append({"region": "outfit", "tags": [raw_clothing.strip()[:MAX_TAG_LENGTH]]})
        else:
            clothes.append(raw_clothing)
    return clothes


def _bounded_strings(value: Any, label: str, *, max_items: int = MAX_SCENE_TAGS) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise ValueError(f"{label} must be an array")
    if len(value) > max_items:
        raise ValueError(f"{label} has too many entries")
    result: list[str] = []
    for index, item in enumerate(value):
        text = _text(item, f"{label}[{index}]", MAX_TAG_LENGTH, required=True)
        if text not in result:
            result.append(text)
    return tuple(result)


# モデルが返した JSON null を、任意文字列 field の空文字へ限定修復する上限。
# 任意 field は既定が空文字であり、null を "" へ寄せても意味は捏造しない。
# 必須 field（title/description）や列挙 field（placement）の null は修復しない。
_SCENE_NULL_TEXT_FIELDS: tuple[str, ...] = (
    "expression",
    "pose_action",
    "composition_camera",
    "environment_background",
    "speaker",
    "dialogue",
)
# alias 綴りも同じ field として扱う（モデル境界の正規化と同一の対応表）。
_SCENE_NULL_TEXT_ALIASES: dict[str, tuple[str, ...]] = {
    "pose_action": ("poseAction", "pose", "action"),
    "composition_camera": ("compositionCamera", "composition", "camera"),
    "environment_background": ("environmentBackground", "environment", "background"),
    "speaker": ("speakerName",),
}
_SCENE_NULL_REPAIR_MAX_PER_SCENE = 3
_SCENE_NULL_REPAIR_MAX_TOTAL = 18


def _repair_proposal_null_scene_texts(result: dict[str, Any]) -> int:
    """Replace JSON null with "" in optional scene text fields, bounded.

    Only ``None`` is repaired, and only for the optional text fields whose
    contract default is already "".  A scene with more than
    ``_SCENE_NULL_REPAIR_MAX_PER_SCENE`` nulls, or a proposal with more than
    ``_SCENE_NULL_REPAIR_MAX_TOTAL`` nulls, is left untouched so the strict
    validation still fails closed instead of silently rewriting a response
    that is null almost everywhere.  Returns the repaired field count (0
    when nothing was repaired or the repair was refused).
    """

    scenes = result.get("scenes")
    # JSON 由来は list だが、Python 呼び出し側は tuple を渡すことがある
    # （StoryboardPlannerProposal の scenes は tuple 型）。どちらも修復対象にする。
    if not isinstance(scenes, (list, tuple)):
        return 0
    repairs: list[tuple[int, str]] = []
    for index, raw_scene in enumerate(scenes):
        if not isinstance(raw_scene, Mapping):
            continue
        per_scene = 0
        for field in _SCENE_NULL_TEXT_FIELDS:
            for key in (field, *_SCENE_NULL_TEXT_ALIASES.get(field, ())):
                if key in raw_scene and raw_scene[key] is None:
                    repairs.append((index, key))
                    per_scene += 1
        if per_scene > _SCENE_NULL_REPAIR_MAX_PER_SCENE:
            return 0
    if len(repairs) > _SCENE_NULL_REPAIR_MAX_TOTAL:
        return 0
    if not repairs:
        return 0
    repaired_scenes: list[Any] = list(scenes)
    for index, key in repairs:
        scene = repaired_scenes[index]
        if isinstance(scene, Mapping):
            repaired_scenes[index] = {**scene, key: ""}
    result["scenes"] = repaired_scenes
    logging.getLogger(__name__).warning(
        "storyboard planner repaired null optional scene text fields: count=%s",
        len(repairs),
    )
    return len(repairs)


def _alias(data: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in data:
            return data[name]
    return default


class StoryboardPlannerError(SequenceError):
    """Expected planner validation or lifecycle failure."""


class StoryboardPlanningPending(StoryboardPlannerError):
    """The durable PromptStore job is still being processed."""

    def __init__(self, job_id: str) -> None:
        super().__init__("Storyboard planning is pending")
        self.job_id = job_id


class StoryboardPlannerValidationError(StoryboardPlannerError):
    """The Assistant output cannot cross the typed planner boundary."""

    def __init__(self, message: str, *, issues: Sequence[Mapping[str, Any]] = ()) -> None:
        super().__init__(message)
        self.issues = tuple(dict(issue) for issue in issues)
        self.code = "invalid_storyboard_proposal"


_JSON_CLOSERS = {"]": "[", "}": "{"}


def _repair_stray_closers(text: str) -> str | None:
    """文字列外で、開き括弧と対応しない閉じ括弧の直後に正しい閉じ括弧が続く場合だけ、その迷子を捨てる。

    ローカルLLMが ``["a","b"}]}`` のように配列末尾へ余分な ``}`` を書く崩れを想定する。
    それ以外の崩れ（途中切れ・値の欠落など）は直さず None を返す。
    """

    out: list[str] = []
    stack: list[str] = []
    changed = False
    in_string = escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            stack.append(char)
        elif char in _JSON_CLOSERS:
            if stack and stack[-1] == _JSON_CLOSERS[char]:
                stack.pop()
            else:
                ahead = index + 1
                while ahead < len(text) and text[ahead] in " \t\r\n":
                    ahead += 1
                following = text[ahead] if ahead < len(text) else ""
                if stack and following in _JSON_CLOSERS and _JSON_CLOSERS[following] == stack[-1]:
                    changed = True
                    index += 1
                    continue
                return None
        out.append(char)
        index += 1
    return "".join(out) if changed and not stack and not in_string else None


def _parse_storyboard_proposal_json(raw_text: str) -> dict[str, Any]:
    """Read a Storyboard JSON object from LLM text that may include think tags or fences."""

    text = str(raw_text or "")
    text = _THINK_BLOCK_RE.sub("", text)
    open_match = _THINK_OPEN_RE.search(text)
    if open_match is not None:
        brace = text.find("{", open_match.start())
        near_start = not text[: open_match.start()].strip()
        if brace >= 0 and near_start:
            text = text[brace:]
    try:
        return extract_json_object(text)
    except ValueError as exc:
        start, end = text.find("{"), text.rfind("}")
        repaired = _repair_stray_closers(text[start : end + 1]) if 0 <= start < end else None
        if repaired is not None:
            try:
                parsed = json.loads(repaired)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                return parsed
        raise StoryboardPlannerValidationError("Assistant returned malformed Storyboard JSON") from exc


def _planning_request_id(digest_payload: Mapping[str, Any]) -> str:
    return "storyboard-plan-" + hashlib.sha256(
        _canonical_json(digest_payload).encode("utf-8")
    ).hexdigest()[:48]


def _material_selection_digest(material_selection: Any) -> str:
    if material_selection is None:
        return ""
    payload = (
        material_selection.model_dump(mode="json")
        if isinstance(material_selection, BaseModel)
        else material_selection
    )
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _scene_repair_marker(storyboard_id: str, base_revision: int, material_digest: str) -> str:
    return (
        f"storyboard_id={storyboard_id} "
        f"base_revision={base_revision} "
        f"material_digest={material_digest}"
    )


def _language_suffix(direction: str | None) -> str:
    instruction = output_language_instruction(direction)
    return f" {instruction}" if instruction else ""


def _material_identity_summary(material_selection: Any) -> dict[str, Any] | None:
    """素材のid/label/revision/人数だけ。テンプレ本文は含めない。"""

    if material_selection is None:
        return None
    dumped = material_selection.model_dump(mode="json") if hasattr(material_selection, "model_dump") else dict(material_selection)
    summary: dict[str, Any] = {}
    for role, value in dumped.items():
        if not isinstance(value, Mapping):
            continue
        summary[role] = {
            key: value[key]
            for key in ("candidate_id", "component_revision_id", "label", "revision", "party_size")
            if value.get(key) is not None
        }
    return summary


def _parse_scene_repair_marker(text: str) -> tuple[str, int, str] | None:
    # 指示文などに同形の文字列が混ざっても、末尾に置いた本物のmarkerを採る。
    matches = list(_SCENE_REPAIR_MARKER_RE.finditer(str(text or "")))
    if not matches:
        return None
    match = matches[-1]
    return match.group("storyboard_id"), int(match.group("base_revision")), match.group("material_digest")


def _scenes_match_requested_count(result: Mapping[str, Any] | None, scene_count: int) -> bool:
    if not isinstance(result, Mapping):
        return False
    scenes = result.get("scenes")
    return isinstance(scenes, list) and len(scenes) == scene_count


class StoryboardHistoryConflict(SequenceConflict):
    """A proposal would remove a scene that owns immutable history."""

    def __init__(self, message: str = "The proposal would remove a scene with output history.") -> None:
        super().__init__(message)
        self.code = "storyboard_history_conflict"


class StoryboardPromptComponentRef(BaseModel):
    """Identity-only Prompt Component reference used in planner context."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    component_id: str = Field(min_length=1, max_length=200)
    component_revision_id: str = Field(min_length=1, max_length=200)
    checksum: str | None = Field(default=None, max_length=128)
    label: str | None = Field(default=None, max_length=240)
    role: str | None = Field(default=None, max_length=80)

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("componentId", "component_id"),
            ("componentRevisionId", "component_revision_id"),
            ("revision_id", "component_revision_id"),
            ("revisionId", "component_revision_id"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data

    @field_validator("component_id", "component_revision_id", "checksum", "label", "role")
    @classmethod
    def bounded_text(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        limit = {
            "component_id": 200,
            "component_revision_id": 200,
            "checksum": 128,
            "label": 240,
            "role": 80,
        }.get(info.field_name, 240)
        return _text(value, info.field_name, limit, required=info.field_name in {"component_id", "component_revision_id"})


class StoryboardCharacterCandidate(BaseModel):
    """A scope-owned Character candidate supplied to the planner.

    The planner receives identity-only component references.  Prompt text is
    deliberately kept out of this model so the LLM cannot manufacture a
    component revision or make a cross-project selection from an opaque id.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    character_id: str = Field(min_length=1, max_length=200)
    name: str = Field(min_length=1, max_length=256)
    canonical_tag: str = Field(default="", max_length=160)
    aliases: tuple[str, ...] = Field(default=(), max_length=64)
    works: tuple[str, ...] = Field(default=(), max_length=64)
    identity_component_refs: tuple[StoryboardPromptComponentRef, ...] = Field(default=(), max_length=MAX_CONTEXT_REFS)

    @model_validator(mode="before")
    @classmethod
    def aliases_input(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("id", "character_id"),
            ("characterId", "character_id"),
            ("canonicalTag", "canonical_tag"),
            ("ja_aliases", "aliases"),
            ("jaAliases", "aliases"),
            ("workNames", "works"),
            ("identityComponentRefs", "identity_component_refs"),
            ("prompt_component_refs", "identity_component_refs"),
            ("promptComponentRefs", "identity_component_refs"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data

    @field_validator("character_id", "name", "canonical_tag")
    @classmethod
    def bounded_identity_text(cls, value: str, info: Any) -> str:
        limit = 200 if info.field_name == "character_id" else 256 if info.field_name == "name" else 160
        return _text(value, f"character_candidate.{info.field_name}", limit, required=info.field_name != "canonical_tag")

    @field_validator("aliases", "works", mode="before")
    @classmethod
    def bounded_candidate_lists(cls, value: Any, info: Any) -> tuple[str, ...]:
        return _bounded_strings(value, f"character_candidate.{info.field_name}", max_items=64)


class StoryboardCharacterProposal(BaseModel):
    """Meaningful Character material proposed when the catalog has no match.

    This is review data only.  It has no persistence effect until a caller
    explicitly Applies the containing storyboard proposal.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=160)
    aliases: tuple[str, ...] = Field(default=(), max_length=32)
    canonical_tag: str | None = Field(default=None, max_length=160)
    positive_prompt: str = Field(min_length=1, max_length=4_000)
    negative_prompt: str = Field(default="", max_length=4_000)
    global_style: str | None = Field(default=None, max_length=2_000)
    invariant_outfit: str | None = Field(default=None, max_length=2_000)
    quality_constraints: str | None = Field(default=None, max_length=2_000)

    @model_validator(mode="before")
    @classmethod
    def aliases_input(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("characterName", "name"),
            ("ja_aliases", "aliases"),
            ("jaAliases", "aliases"),
            ("canonicalTag", "canonical_tag"),
            ("positivePrompt", "positive_prompt"),
            ("prompt", "positive_prompt"),
            ("basePositive", "positive_prompt"),
            ("negativePrompt", "negative_prompt"),
            ("baseNegative", "negative_prompt"),
            ("globalStyle", "global_style"),
            ("invariantOutfit", "invariant_outfit"),
            ("qualityConstraints", "quality_constraints"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data

    @field_validator("name", "positive_prompt", "negative_prompt", "global_style", "invariant_outfit", "quality_constraints")
    @classmethod
    def bounded_proposal_text(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        limits = {
            "name": 160,
            "positive_prompt": 4_000,
            "negative_prompt": 4_000,
            "global_style": 2_000,
            "invariant_outfit": 2_000,
            "quality_constraints": 2_000,
        }
        return _text(value, f"character_proposal.{info.field_name}", limits[info.field_name], required=info.field_name in {"name", "positive_prompt"})

    @field_validator("aliases", mode="before")
    @classmethod
    def bounded_aliases(cls, value: Any) -> tuple[str, ...]:
        return _bounded_strings(value, "character_proposal.aliases", max_items=32)


class StoryboardCharacterResolution(BaseModel):
    """Server-visible result of natural-language Character resolution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["selected", "matched", "resolved", "ambiguous", "missing", "proposed", "unresolved"]
    query: str = Field(default="", max_length=512)
    character_id: str | None = Field(default=None, max_length=200)
    candidates: tuple[StoryboardCharacterCandidate, ...] = Field(default=(), max_length=32)
    proposed_character: StoryboardCharacterProposal | None = None
    reason: str | None = Field(default=None, max_length=500)

    @model_validator(mode="before")
    @classmethod
    def aliases_input(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("resolutionStatus", "status"),
            ("characterQuery", "query"),
            ("requestedName", "query"),
            ("characterId", "character_id"),
            ("selectedCharacterId", "character_id"),
            ("choices", "candidates"),
            ("proposedCharacter", "proposed_character"),
            ("characterProposal", "proposed_character"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data

    @field_validator("query", "reason")
    @classmethod
    def bounded_resolution_text(cls, value: str | None, info: Any) -> str | None:
        return None if value is None else _text(value, f"character_resolution.{info.field_name}", 512 if info.field_name == "query" else 500)

    @model_validator(mode="after")
    def status_shape(self) -> "StoryboardCharacterResolution":
        if self.status in {"selected", "matched", "resolved"} and not self.character_id:
            raise ValueError("character resolution requires character_id for a selected match")
        if self.status == "ambiguous" and len(self.candidates) < 2:
            raise ValueError("ambiguous character resolution requires at least two candidates")
        if self.status in {"missing", "proposed"} and self.proposed_character is None:
            raise ValueError("missing character resolution requires proposed_character")
        if self.status in {"missing", "proposed"} and self.character_id is not None:
            raise ValueError("missing character resolution cannot carry character_id")
        return self


_CONTEXT_PROSE_FIELDS = (
    "base_positive",
    "base_negative",
    "global_style",
    "invariant_outfit",
    "baseline_emotion",
    "quality_constraints",
)


class StoryboardReusableCharacterContext(BaseModel):
    """Reusable material supplied to planning and kept outside scene deltas."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    character_name: str | None = Field(default=None, max_length=160)
    character_id: str | None = Field(default=None, max_length=200)
    character_alias: str | None = Field(default=None, max_length=160)
    aliases: tuple[str, ...] = Field(default=(), max_length=32)
    base_positive: str | None = Field(default=None, max_length=4_000)
    base_negative: str | None = Field(default=None, max_length=4_000)
    global_style: str | None = Field(default=None, max_length=2_000)
    invariant_outfit: str | None = Field(default=None, max_length=2_000)
    baseline_emotion: str | None = Field(default=None, max_length=2_000)
    quality_constraints: str | None = Field(default=None, max_length=2_000)
    identity_component_refs: tuple[StoryboardPromptComponentRef, ...] = Field(default=(), max_length=MAX_CONTEXT_REFS)

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, value: Any) -> Any:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("characterName", "character_name"),
            ("characterId", "character_id"),
            ("characterAlias", "character_alias"),
            ("characterAliases", "aliases"),
            ("basePositive", "base_positive"),
            ("character_appearance", "base_positive"),
            ("characterAppearance", "base_positive"),
            ("appearance", "base_positive"),
            ("baseNegative", "base_negative"),
            ("globalStyle", "global_style"),
            ("invariantOutfit", "invariant_outfit"),
            ("outfit_appearance", "invariant_outfit"),
            ("outfitAppearance", "invariant_outfit"),
            ("clothing_appearance", "invariant_outfit"),
            ("clothingAppearance", "invariant_outfit"),
            ("clothing", "invariant_outfit"),
            ("outfit", "invariant_outfit"),
            ("qualityConstraints", "quality_constraints"),
            ("identityComponentRefs", "identity_component_refs"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        # ローカルLLMは説明文の欄を ["high detail", "soft light"] のような文字列配列で返すことがある。
        # 文字列だけの配列は ", " で1つの文にまとめる（ID・名前の欄や、文字列以外を含む配列は直さず検証で落とす）。
        for key in _CONTEXT_PROSE_FIELDS:
            item = data.get(key)
            if isinstance(item, (list, tuple)) and item and all(isinstance(part, str) for part in item):
                data[key] = ", ".join(part.strip() for part in item if part.strip())
        return data

    @field_validator(
        "character_name",
        "character_id",
        "character_alias",
        "base_positive",
        "base_negative",
        "global_style",
        "invariant_outfit",
        "baseline_emotion",
        "quality_constraints",
    )
    @classmethod
    def bounded_context_text(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        limit = {
            "character_name": 160,
            "character_id": 200,
            "character_alias": 160,
            "base_positive": 4_000,
            "base_negative": 4_000,
            "global_style": 2_000,
            "invariant_outfit": 2_000,
            "baseline_emotion": 2_000,
            "quality_constraints": 2_000,
        }[info.field_name]
        return _text(value, f"context.{info.field_name}", limit)

    @field_validator("aliases", mode="before")
    @classmethod
    def bounded_context_aliases(cls, value: Any) -> tuple[str, ...]:
        return _bounded_strings(value, "context.aliases", max_items=32)


class StoryboardMaterialSelectionValue(BaseModel):
    """既存Variation候補のidentity-onlyな選択値。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_id: str | None = Field(default=None, max_length=200)
    component_revision_id: str | None = Field(default=None, max_length=200)
    label: str | None = Field(default=None, max_length=400)
    revision: int | str | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"label": value}
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("id", "candidate_id"),
            ("candidateId", "candidate_id"),
            ("component_id", "candidate_id"),
            ("componentId", "candidate_id"),
            ("candidateRevisionId", "component_revision_id"),
            ("candidate_revision_id", "component_revision_id"),
            ("componentRevisionId", "component_revision_id"),
            ("revisionId", "revision"),
            ("name", "label"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data

    @model_validator(mode="after")
    def requires_identity_or_label(self) -> "StoryboardMaterialSelectionValue":
        if not any((self.candidate_id, self.component_revision_id, self.label)):
            raise ValueError("material selection requires an id or label")
        return self


class StoryboardPoseMaterialSelectionValue(StoryboardMaterialSelectionValue):
    """抽選Poseのidentityと、plannerへ渡すparty_size/template。"""

    party_size: int = Field(default=1, ge=1, le=8)
    template: str = Field(default="", max_length=100_000)

    @field_validator("template")
    @classmethod
    def bounded_pose_template(cls, value: str) -> str:
        return _text(value, "material.pose.template", 100_000)


class StoryboardMaterialSelection(BaseModel):
    """場所・登場人物・衣装・感情と、任意の抽選Pose。抽選は既存Programが所有する。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    location: StoryboardMaterialSelectionValue
    character: StoryboardMaterialSelectionValue
    outfit: StoryboardMaterialSelectionValue
    emotion: StoryboardMaterialSelectionValue
    pose: StoryboardPoseMaterialSelectionValue | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_roles(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("place", "location"),
            ("background", "location"),
            ("characters", "character"),
            ("expression", "emotion"),
            ("feeling", "emotion"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data


class StoryboardClothingReinforcement(BaseModel):
    """Region-specific outfit reinforcement selected for one scene."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    region: str = Field(min_length=1, max_length=64)
    tags: tuple[str, ...] = Field(default=(), max_length=MAX_SCENE_TAGS)

    @model_validator(mode="before")
    @classmethod
    def normalize_input(cls, value: Any) -> Any:
        if value == "none" or value is None:
            return {"region": "none", "tags": ()}
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        if "region" not in data and "name" in data:
            data["region"] = data["name"]
        return data

    @field_validator("region")
    @classmethod
    def bounded_region(cls, value: str) -> str:
        return _text(value, "clothing_reinforcement.region", 64, required=True)

    @field_validator("tags", mode="before")
    @classmethod
    def normalized_tags(cls, value: Any) -> tuple[str, ...]:
        return _bounded_strings(value, "clothing_reinforcement.tags")


class StoryboardSceneDelta(BaseModel):
    """Typed dynamic content for one planned scene.

    Fields intentionally exclude reusable Character/global material.  That
    material remains on ``SequenceSnapshot.character`` and global bindings.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    ordinal: int = Field(default=1, ge=1, le=STORYBOARD_PLANNER_MAX_SCENES)
    item_id: str | None = Field(default=None, max_length=200)
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=1_200)
    dynamic_tags: tuple[str, ...] = Field(default=(), max_length=MAX_SCENE_TAGS)
    pose_action: str = Field(default="", max_length=500)
    uses_drawn_pose: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    expression: str = Field(default="", max_length=240)
    composition_camera: str = Field(default="", max_length=500)
    environment_background: str = Field(default="", max_length=500)
    clothing_reinforcement: tuple[StoryboardClothingReinforcement, ...] = Field(default=(), max_length=MAX_CLOTHING_REGIONS)
    negative_delta: tuple[str, ...] = Field(default=(), max_length=MAX_SCENE_TAGS)
    constraints: tuple[str, ...] = Field(default=(), max_length=MAX_SCENE_TAGS)
    speaker: str = Field(default="", max_length=160)
    dialogue: str = Field(default="", max_length=2_000)
    placement: str = Field(default="bottom", max_length=32)

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        aliases = {
            "itemId": "item_id",
            "sceneIntent": "description",
            "scene_intent": "description",
            "dynamicTags": "dynamic_tags",
            "dynamic_tags": "dynamic_tags",
            "dynamic_scene_tags": "dynamic_tags",
            "dynamicSceneTags": "dynamic_tags",
            "scene_tags": "dynamic_tags",
            "poseAction": "pose_action",
            "pose": "pose_action",
            "action": "pose_action",
            "usesDrawnPose": "uses_drawn_pose",
            "drawn_pose": "uses_drawn_pose",
            "useDrawnPose": "uses_drawn_pose",
            "compositionCamera": "composition_camera",
            "composition": "composition_camera",
            "camera": "composition_camera",
            "environmentBackground": "environment_background",
            "environment": "environment_background",
            "background": "environment_background",
            "clothingReinforcement": "clothing_reinforcement",
            "clothing_reinforcement": "clothing_reinforcement",
            "outfitReinforcement": "clothing_reinforcement",
            "negativeDelta": "negative_delta",
            "negative_constraints": "negative_delta",
            "negativeConstraints": "negative_delta",
            "sceneConstraints": "constraints",
            "speakerName": "speaker",
            "dialoguePlacement": "placement",
        }
        for source, target in aliases.items():
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        # 明示極性の正規化: constraints のオブジェクトエントリは polarity の
        # 宣言でのみ振り分ける（文字列の否定語からは極性を推定しない）。
        # 宣言なし・不正な polarity は検証エラーにして fail-closed にする。
        raw_constraints = data.get("constraints")
        if isinstance(raw_constraints, (list, tuple)):
            plain_entries: list[Any] = []
            declared_negative: list[Any] = []
            for entry in raw_constraints:
                if isinstance(entry, Mapping):
                    polarity = str(entry.get("polarity") or "").strip().lower()
                    if polarity not in {"positive", "negative"}:
                        raise ValueError(
                            "scene.constraints object entries must declare polarity as 'positive' or 'negative'"
                        )
                    (declared_negative if polarity == "negative" else plain_entries).append(entry.get("text"))
                else:
                    plain_entries.append(entry)
            data["constraints"] = plain_entries
            if declared_negative:
                data["negative_delta"] = [*_string_array(data.get("negative_delta")), *declared_negative]
        return data

    @field_validator("title", "description", "pose_action", "expression", "composition_camera", "environment_background", "speaker", "dialogue", "placement")
    @classmethod
    def bounded_text(cls, value: str, info: Any) -> str:
        limits = {
            "title": 120,
            "description": 1_200,
            "pose_action": 500,
            "expression": 240,
            "composition_camera": 500,
            "environment_background": 500,
            "speaker": 160,
            "dialogue": 2_000,
            "placement": 32,
        }
        return _text(value, f"scene.{info.field_name}", limits[info.field_name], required=info.field_name in {"title", "description"})

    @field_validator("dynamic_tags", "negative_delta", "constraints", mode="before")
    @classmethod
    def bounded_tag_lists(cls, value: Any, info: Any) -> tuple[str, ...]:
        return _bounded_strings(value, f"scene.{info.field_name}")

    @field_validator("placement")
    @classmethod
    def allowed_placement(cls, value: str) -> str:
        if value not in {"top", "bottom", "center", "none"}:
            raise ValueError("scene.placement is invalid")
        return value

    @field_validator("item_id")
    @classmethod
    def valid_item_id(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        value = value.strip()
        if not _SEQUENCE_ITEM_ID_RE.fullmatch(value):
            raise ValueError("scene.item_id must use the sqi_ prefix")
        return value


class StoryboardSceneProposal(StoryboardSceneDelta):
    """Compatibility name used by the browser planner contract."""


class StoryboardPlannerSource(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provider_id: str | None = Field(default=None, max_length=MAX_SOURCE_FIELD_LENGTH)
    model_id: str | None = Field(default=None, max_length=MAX_SOURCE_FIELD_LENGTH)
    profile_id: str | None = Field(default=None, max_length=MAX_SOURCE_FIELD_LENGTH)
    # PromptStore lineage is kept independently from the Assistant artifact
    # aliases below.  The former identifies the durable queue/draft/revision
    # chain; the latter is the pin consumed by existing image/video contracts.
    prompt_generation_job_id: str | None = Field(default=None, max_length=200)
    prompt_draft_id: str | None = Field(default=None, max_length=200)
    prompt_revision_id: str | None = Field(default=None, max_length=200)
    prompt_input_checksum: str | None = Field(default=None, max_length=128)
    prompt_revision_checksum: str | None = Field(default=None, max_length=128)
    prompt_revision_number: int | None = Field(default=None, ge=1)
    operation_idempotency_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$",
    )
    # Existing Assistant artifact lineage is additive to the planner source;
    # it remains the same artifact/revision/checksum triple used by image and
    # video Assistant projections.
    assistant_artifact_id: str | None = Field(default=None, max_length=200)
    assistant_revision_id: str | None = Field(default=None, max_length=200)
    assistant_revision_checksum: str | None = Field(default=None, max_length=128)

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("providerId", "provider_id"),
            ("modelId", "model_id"),
            ("profileId", "profile_id"),
            ("promptGenerationJobId", "prompt_generation_job_id"),
            ("prompt_job_id", "prompt_generation_job_id"),
            ("promptJobId", "prompt_generation_job_id"),
            ("promptDraftId", "prompt_draft_id"),
            ("promptRevisionId", "prompt_revision_id"),
            ("promptInputChecksum", "prompt_input_checksum"),
            ("promptRevisionChecksum", "prompt_revision_checksum"),
            ("promptRevisionNumber", "prompt_revision_number"),
            ("operationIdempotencyKey", "operation_idempotency_key"),
            ("assistantArtifactId", "assistant_artifact_id"),
            ("assistantRevisionId", "assistant_revision_id"),
            ("assistantRevisionChecksum", "assistant_revision_checksum"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data

    @field_validator(
        "provider_id",
        "model_id",
        "profile_id",
        "prompt_generation_job_id",
        "prompt_draft_id",
        "prompt_revision_id",
        "prompt_input_checksum",
        "prompt_revision_checksum",
        "operation_idempotency_key",
        "assistant_artifact_id",
        "assistant_revision_id",
        "assistant_revision_checksum",
    )
    @classmethod
    def bounded_source_text(cls, value: str | None, info: Any) -> str | None:
        limit = 256 if info.field_name == "operation_idempotency_key" else max(
            MAX_SOURCE_FIELD_LENGTH,
            128 if info.field_name.endswith("checksum") else 0,
        )
        return None if value is None else _text(value, f"source.{info.field_name}", limit)

    @model_validator(mode="after")
    def assistant_lineage_is_complete(self) -> "StoryboardPlannerSource":
        values = (self.assistant_artifact_id, self.assistant_revision_id, self.assistant_revision_checksum)
        if any(value is not None for value in values) and not all(value is not None for value in values):
            raise ValueError("Assistant artifact, revision, and checksum must be supplied together")
        prompt_values = (self.prompt_generation_job_id, self.prompt_draft_id, self.prompt_revision_id)
        if any(value is not None for value in prompt_values) and not all(value is not None for value in prompt_values):
            raise ValueError("PromptStore job, draft, and revision lineage must be supplied together")
        for field_name in ("prompt_input_checksum", "prompt_revision_checksum", "assistant_revision_checksum"):
            value = getattr(self, field_name)
            if value is not None and not _HEX64_RE.fullmatch(value):
                raise ValueError(f"source.{field_name} must be a lowercase SHA-256 checksum")
        if self.prompt_revision_checksum is not None and self.assistant_revision_checksum is not None and self.prompt_revision_checksum != self.assistant_revision_checksum:
            raise ValueError("PromptStore and Assistant revision checksums must match")
        if self.prompt_draft_id is not None and self.assistant_artifact_id is not None and self.prompt_draft_id != self.assistant_artifact_id:
            raise ValueError("PromptStore draft and Assistant artifact IDs must match")
        if self.prompt_revision_id is not None and self.assistant_revision_id is not None and self.prompt_revision_id != self.assistant_revision_id:
            raise ValueError("PromptStore and Assistant revision IDs must match")
        return self

    @property
    def prompt_job_id(self) -> str | None:
        """Compatibility spelling used by older Assistant projections."""

        return self.prompt_generation_job_id


# 固定された提案ルート検証コードだけを安全な診断に公開する。
STORYBOARD_PROPOSAL_ROOT_ERROR_CODES = frozenset({
    "storyboard_scene_count_invalid",
    "storyboard_scene_ordinals_invalid",
    "storyboard_scene_item_ids_duplicate",
})


class StoryboardPlannerProposal(BaseModel):
    """Versioned, reviewable whole-Storyboard proposal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    proposal_id: str = Field(min_length=1, max_length=MAX_PROPOSAL_ID_LENGTH)
    # A provider response must carry the version explicitly.  In particular,
    # do not default a missing version here: that would turn an untyped/legacy
    # response into an apparently valid proposal at the server boundary.
    contract_version: str = Field(min_length=1, max_length=64)
    storyboard_id: str = Field(min_length=1, max_length=200)
    base_revision: int = Field(ge=1)
    requested_scene_count: int = Field(ge=1, le=STORYBOARD_PLANNER_MAX_SCENES)
    direction: str = Field(default="", max_length=MAX_DIRECTION_LENGTH)
    # 連続Sceneを束ねる本文。旧providerは未返却でも後方互換で空文字を許可し、
    # automationはこの値をSequence provenanceへ保存する。
    story_text: str = Field(default="", max_length=MAX_STORY_TEXT_LENGTH)
    context: StoryboardReusableCharacterContext = Field(default_factory=StoryboardReusableCharacterContext)
    character_id: str | None = Field(default=None, max_length=200)
    character_resolution: StoryboardCharacterResolution | None = None
    character_proposal: StoryboardCharacterProposal | None = None
    scenes: tuple[StoryboardSceneProposal, ...] = Field(min_length=1, max_length=STORYBOARD_PLANNER_MAX_SCENES)
    created_at: datetime | None = None
    source: StoryboardPlannerSource | None = None

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        aliases = {
            "proposalId": "proposal_id",
            "contractVersion": "contract_version",
            "storyboardId": "storyboard_id",
            "sequence_id": "storyboard_id",
            "sequenceId": "storyboard_id",
            "baseRevision": "base_revision",
            "requestedSceneCount": "requested_scene_count",
            "scene_count": "requested_scene_count",
            "story": "story_text",
            "narrative": "story_text",
            "storyText": "story_text",
            "narrativeText": "story_text",
            "createdAt": "created_at",
            "characterResolution": "character_resolution",
            "characterProposal": "character_proposal",
            "proposedCharacter": "character_proposal",
            "characterId": "character_id",
        }
        for source, target in aliases.items():
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        if "context_refs" in data and "context" not in data:
            data["context"] = data["context_refs"]
        resolution = data.get("character_resolution")
        if isinstance(resolution, Mapping) and data.get("character_proposal") is None:
            proposed = (
                resolution.get("proposed_character")
                or resolution.get("proposedCharacter")
                or resolution.get("character_proposal")
            )
            if proposed is not None:
                data["character_proposal"] = proposed
        elif isinstance(resolution, Mapping) and data.get("character_proposal") is not None:
            # Accept providers that return the proposed Character beside the
            # resolution envelope while retaining one typed nested source.
            nested_resolution = dict(resolution)
            nested_resolution.setdefault("proposed_character", data["character_proposal"])
            data["character_resolution"] = nested_resolution
        data.pop("context_refs", None)
        return data

    @field_validator("proposal_id", "storyboard_id")
    @classmethod
    def valid_identity(cls, value: str, info: Any) -> str:
        value = _text(value, f"proposal.{info.field_name}", MAX_PROPOSAL_ID_LENGTH, required=True)
        if not _SAFE_ID_RE.fullmatch(value):
            raise ValueError(f"proposal.{info.field_name} contains unsupported characters")
        return value

    @field_validator("contract_version")
    @classmethod
    def supported_version(cls, value: str) -> str:
        if value != STORYBOARD_PLANNER_CONTRACT_VERSION:
            raise ValueError("Assistant plan version is unsupported")
        return value

    @field_validator("direction")
    @classmethod
    def bounded_direction(cls, value: str) -> str:
        return _text(value, "proposal.direction", MAX_DIRECTION_LENGTH)

    @field_validator("story_text")
    @classmethod
    def bounded_story_text(cls, value: str) -> str:
        return _text(value, "proposal.story_text", MAX_STORY_TEXT_LENGTH)

    @model_validator(mode="after")
    def scene_count_and_ordinals(self) -> "StoryboardPlannerProposal":
        if len(self.scenes) != self.requested_scene_count:
            raise PydanticCustomError("storyboard_scene_count_invalid", "Assistant plan scene count is invalid")
        if tuple(scene.ordinal for scene in self.scenes) != tuple(range(1, len(self.scenes) + 1)):
            raise PydanticCustomError("storyboard_scene_ordinals_invalid", "Assistant plan scene ordinals must be sequential")
        item_ids = [scene.item_id for scene in self.scenes if scene.item_id]
        if len(item_ids) != len(set(item_ids)):
            raise PydanticCustomError("storyboard_scene_item_ids_duplicate", "Assistant plan scene item IDs must be unique")
        return self


# The shorter aliases are useful to provider adapters and keep the domain
# discoverable without creating a second schema.
StoryboardProposal = StoryboardPlannerProposal
StoryboardScenePlan = StoryboardSceneProposal


class StoryboardPlannerRequest(BaseModel):
    """Provider-neutral planning input for a configured Assistant adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    storyboard_id: str = Field(min_length=1, max_length=200)
    base_revision: int = Field(ge=1)
    direction: str = Field(default="", max_length=MAX_DIRECTION_LENGTH)
    scene_count: int = Field(ge=1, le=STORYBOARD_PLANNER_MAX_SCENES)
    context: StoryboardReusableCharacterContext = Field(default_factory=StoryboardReusableCharacterContext)
    # Variation Programが選んだ素材identity/labelだけをLLM企画へ渡す。
    # prompt/LoRAの組立はSequence側で引き続き行う。
    material_selection: StoryboardMaterialSelection | None = None
    # The catalog is resolved by the authenticated route and these are
    # identity-only candidates for the same planner call.  Empty defaults
    # preserve the pre-existing scene-only planner contract.
    character_query: str | None = Field(default=None, max_length=512)
    character_candidates: tuple[StoryboardCharacterCandidate, ...] = Field(default=(), max_length=200)
    explicit_character_id: str | None = Field(default=None, max_length=200)
    image_model_selection_id: str | None = Field(default=None, max_length=200)
    provider_id: str | None = Field(default=None, max_length=64)
    model_id: str | None = Field(default=None, max_length=128)
    external_egress_approved: bool = False
    operation_idempotency_key: str | None = Field(
        default=None,
        min_length=8,
        max_length=256,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$",
    )

    @model_validator(mode="before")
    @classmethod
    def aliases(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        for source, target in (
            ("storyboardId", "storyboard_id"),
            ("sequence_id", "storyboard_id"),
            ("sequenceId", "storyboard_id"),
            ("baseRevision", "base_revision"),
            ("sceneCount", "scene_count"),
            ("materialSelection", "material_selection"),
            ("materials", "material_selection"),
            ("characterQuery", "character_query"),
            ("characterCandidates", "character_candidates"),
            ("explicitCharacterId", "explicit_character_id"),
            ("characterId", "explicit_character_id"),
            ("imageModelSelectionId", "image_model_selection_id"),
            ("providerId", "provider_id"),
            ("modelId", "model_id"),
            ("operationIdempotencyKey", "operation_idempotency_key"),
            ("idempotency_key", "operation_idempotency_key"),
        ):
            if source in data and target not in data:
                data[target] = data[source]
            if source != target:
                data.pop(source, None)
        return data

    @field_validator("storyboard_id")
    @classmethod
    def valid_storyboard_id(cls, value: str) -> str:
        return _text(value, "request.storyboard_id", 200, required=True)

    @field_validator("direction")
    @classmethod
    def bounded_request_direction(cls, value: str) -> str:
        return _text(value, "request.direction", MAX_DIRECTION_LENGTH)

    @field_validator("character_query")
    @classmethod
    def bounded_character_query(cls, value: str | None) -> str | None:
        return None if value is None else _text(value, "request.character_query", 512)

    @field_validator("explicit_character_id")
    @classmethod
    def bounded_explicit_character_id(cls, value: str | None) -> str | None:
        return None if value is None else _text(value, "request.explicit_character_id", 200)

    @field_validator("image_model_selection_id", "provider_id", "model_id")
    @classmethod
    def bounded_selection_text(cls, value: str | None, info: Any) -> str | None:
        if value is None:
            return None
        limit = {"image_model_selection_id": 200, "provider_id": 64, "model_id": 128}[info.field_name]
        normalized = _text(value, f"request.{info.field_name}", limit)
        # ``None`` means "not supplied" and may use the server environment
        # selection.  Preserve an explicitly supplied empty provider/model so
        # it cannot be silently replaced by an environment default.
        return normalized if info.field_name in {"provider_id", "model_id"} else normalized or None

    @model_validator(mode="after")
    def provider_model_pair(self) -> "StoryboardPlannerRequest":
        if bool(self.provider_id) != bool(self.model_id):
            raise ValueError("request.provider_id and request.model_id must be supplied together")
        return self


class StoryboardPlannerProvider(Protocol):
    """Minimal seam implemented by the existing Assistant/LLM abstraction."""

    def plan_scenes(self, request: StoryboardPlannerRequest) -> Any: ...


def _request_has_character(request: StoryboardPlannerRequest) -> bool:
    """Return True when a registered character is in play for this plan.

    The planning prompt must only demand hair/facial/clothing continuity
    when a character was actually selected (explicit query, candidates,
    explicit id, reusable-context pins, or a pinned character material).
    A short-text story with no character selection must not be pushed
    towards inventing a person.
    """
    if request.character_query or request.character_candidates or request.explicit_character_id:
        return True
    if request.context.character_id or request.context.identity_component_refs:
        return True
    selection = request.material_selection
    if selection is not None:
        character = selection.character
        if character.candidate_id or character.component_revision_id:
            return True
    return False


# Polarity of the per-scene ``constraints`` field, stated once so the
# planning prompt and the compiler agree.  Polarity is declared, never
# inferred from the wording of an entry: ``constraints`` holds affirmative
# requirements (positive prompt) and ``negative_delta`` holds exclusions
# only.  A constraint entry that must carry its own polarity is written as
# an object {"text": ..., "polarity": "positive"|"negative"} and is routed
# at the model boundary (see StoryboardSceneDelta.aliases); plain strings
# are kept verbatim as requirements, whatever negation words they contain.
_SCENE_POLARITY_INSTRUCTION = (
    "constraints holds affirmative requirements for the scene (added to the positive prompt): the required "
    "subject, mood, setting, or style, written as plain strings. negative_delta holds only exclusions "
    "(added to the negative prompt), as short English tags such as 'no people'. Declare polarity by "
    "field: never rely on negation words inside a plain string to move it to the negative prompt; if one "
    "entry must carry its own polarity, write it as an object {\"text\": ..., \"polarity\": \"positive\" "
    "or \"negative\"}. Never put a required subject, mood, or style into negative_delta. "
)


# モデルが文字列 field に JSON null を返す不整合への契約。非適用 field は
# 意味を捏造せず空文字で出し、null は使わない。修復プロンプト側も同じ文言を使う。
_SCENE_NULL_TEXT_INSTRUCTION = (
    "Every scene string field must be a JSON string; never use null for a string field. "
    "When a field does not apply to a scene \u2014 for example expression when the scene shows no person "
    'or animal face, or speaker and dialogue when nobody speaks \u2014 write "" (an empty string), not null. '
    "Do not invent a value to fill a field that does not apply."
)


def _scene_subject_instruction(request: StoryboardPlannerRequest) -> str:
    """Appearance/subject instruction shared by the plan and repair prompts.

    With a registered character in play, ask for concrete appearance
    continuity in the reusable context and preserve the pins.  Without
    one, registration says nothing about the cast: the original request
    itself decides who or what appears, so its protagonist — a person, an
    animal, an object, or a landscape, registered or not — is the
    invariant subject.  It must be decided once, kept in
    context.base_positive, and repeated as a short English tag in every
    scene's dynamic_tags, so the subject survives in every generated
    image, and no cast member the original request does not contain is
    added.
    """
    if _request_has_character(request):
        appearance_instruction = (
            "Decide concrete appearance details for the character (hair color, hair style, facial features) and "
            "clothing (colors, textures, style) once for the whole story without contradicting the selected "
            "materials or registered character, and provide them in context (base_positive and invariant_outfit). "
            "Preserve all registered character attributes if already provided. "
        )
    else:
        appearance_instruction = (
            "No registered character is selected for this story, but that alone does not decide the cast: "
            "the original request itself decides who or what appears. Keep every protagonist and subject "
            "the original request names — a person, an animal, an object, or a landscape, whether it is a "
            "registered character or not — and do not add any person, animal, or character that the "
            "original request does not contain. If the original request features a person, decide that "
            "person's concrete appearance (hair, facial features, clothing) once and keep it consistent; "
            "if it features no person, do not ask for hair, facial features, or clothing. Decide the "
            "single invariant subject (the protagonist of the original request) once for the whole story, "
            "provide its short English description in context (base_positive), and repeat its short English "
            "tag in every scene's dynamic_tags so the subject is kept in every generated image. Leave "
            "clothing_reinforcement empty when the story has no person; never fill it with a placeholder "
            "such as '該当なし'. "
        )
    return appearance_instruction + _SCENE_POLARITY_INSTRUCTION


class PromptStoreStoryboardProvider:
    """Bridge the existing server-owned PromptStore into the planner seam.

    The planner never talks to a provider endpoint directly.  PromptStore
    remains responsible for catalog resolution, versioned assets, provider
    policy, durable job fencing, and typed Assistant revisions.  This adapter
    only projects the completed structured output into the Storyboard contract.
    """

    def __init__(
        self,
        prompt_store: Any,
        *,
        scope: Any = None,
        wait_seconds: float = 330.0,
        poll_seconds: float = 0.25,
        legacy_fake_fallback: bool | None = None,
        recovery_job_id: str | None = None,
        on_job_created: Callable[[str], Any] | None = None,
        overall_deadline: datetime | None = None,
    ) -> None:
        self.prompt_store = prompt_store
        self.scope = scope
        self.recovery_job_id = recovery_job_id
        self.on_job_created = on_job_created
        self.overall_deadline = overall_deadline
        if wait_seconds <= 0 or wait_seconds > 900 or poll_seconds <= 0 or poll_seconds > 5:
            raise ValueError("PromptStore Storyboard wait settings are outside the safe range")
        self.wait_seconds = float(wait_seconds)
        self.poll_seconds = float(poll_seconds)
        if legacy_fake_fallback is None:
            # The compatibility path is deliberately limited to the explicit
            # in-memory PromptStore seam.  A production store that happens to
            # expose a ``fake`` capability must not silently select it.
            legacy_fake_fallback = bool(
                getattr(prompt_store, "is_fake", False)
                or getattr(prompt_store, "legacy_storyboard_fake_fallback", False)
            )
            if not legacy_fake_fallback:
                try:
                    from .llm import InMemoryPromptStore
                except ImportError:  # pragma: no cover - source-tree invocation
                    InMemoryPromptStore = None  # type: ignore[assignment]
                # Use exact type here.  A PostgreSQL adapter may inherit from
                # the in-memory implementation for shared helpers, but it is
                # still a production persistence boundary and must not inherit
                # the fake provider fallback implicitly.
                legacy_fake_fallback = InMemoryPromptStore is not None and type(prompt_store) is InMemoryPromptStore
        self.legacy_fake_fallback = bool(legacy_fake_fallback)

    @staticmethod
    def _prompt_store_unavailable(message: str, exc: Exception | None = None) -> StoryboardPlannerError:
        error = StoryboardPlannerUnavailable(message)
        setattr(error, "code", "storyboard_planner_unavailable")
        setattr(error, "retryable", True)
        if exc is not None:
            error.__cause__ = exc
        return error

    @staticmethod
    def _provider_rows(store: Any) -> list[Any]:
        registry = getattr(store, "providers", None)
        capabilities = getattr(registry, "capabilities", None)
        if not callable(capabilities):
            return []
        try:
            return list(capabilities())
        except Exception:
            return []

    @staticmethod
    def _aliases(row: Any) -> tuple[set[str], set[str]]:
        return (
            {
                str(value)
                for value in (
                    _object_value(row, "provider_id"),
                    _object_value(row, "public_provider_id"),
                )
                if value
            },
            {
                str(value)
                for value in (
                    _object_value(row, "model_id"),
                    _object_value(row, "public_model_id"),
                )
                if value
            },
        )

    def _select_provider(self, request: StoryboardPlannerRequest) -> tuple[str, str]:
        rows = [
            row
            for row in self._provider_rows(self.prompt_store)
            if _object_value(row, "enabled", default=True) is True
            and (self.legacy_fake_fallback or str(_object_value(row, "provider_kind", default="") or "") != "fake")
            and (self.legacy_fake_fallback or str(_object_value(row, "provider_id", default="") or "") != "fake")
        ]
        requested_provider = (
            request.provider_id
            if request.provider_id is not None
            else os.environ.get("GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER", "")
        ).strip()
        requested_model = (
            request.model_id
            if request.model_id is not None
            else os.environ.get("GENERATION_STUDIO_ASSISTANT_LLM_MODEL", "")
        ).strip()
        if (request.provider_id is not None or request.model_id is not None) and (
            not requested_provider or not requested_model
        ):
            raise StoryboardPlannerError("Storyboard Assistant provider and model must be selected together")
        if bool(requested_provider) != bool(requested_model):
            raise StoryboardPlannerError("Storyboard Assistant provider and model must be selected together")

        if requested_provider and requested_model:
            for row in rows:
                providers, models = self._aliases(row)
                if requested_provider in providers and requested_model in models:
                    provider_id = str(_object_value(row, "provider_id", default="") or "").strip()
                    model_id = str(_object_value(row, "model_id", default="") or "").strip()
                    if provider_id and model_id:
                        return provider_id, model_id
            raise StoryboardPlannerError("Storyboard Assistant provider/model is not in the server-owned catalog")

        # No caller/environment selection: use the server-owned catalog order.
        # Local/default rows are preferred for the normal path; if all rows are
        # unavailable, retaining the first configured row lets PromptStore's
        # readiness gate return the authoritative unavailable error without
        # substituting another provider/model.
        local = [
            row
            for row in rows
            if _object_value(row, "local_only", default=False) is True
            and _object_value(row, "status", default="available") in {"available", "ready", "configured", "unavailable"}
        ]
        selected = next(iter(local), None) or next((row for row in rows if _object_value(row, "default", default=False) is True), None) or next(iter(rows), None)
        if selected is None:
            raise StoryboardPlannerError("Storyboard Assistant provider/model catalog is unavailable")
        provider_id = str(_object_value(selected, "provider_id", default="") or "").strip()
        model_id = str(_object_value(selected, "model_id", default="") or "").strip()
        if not provider_id or not model_id:
            raise StoryboardPlannerError("Storyboard Assistant provider/model catalog is unavailable")
        return provider_id, model_id

    @staticmethod
    def _prompt(request: StoryboardPlannerRequest) -> str:
        context = request.context.model_dump(mode="json")
        payload = {
            "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
            "storyboard_id": request.storyboard_id,
            "base_revision": request.base_revision,
            "direction": request.direction,
            "scene_count": request.scene_count,
            "context": context,
            "material_selection": (
                request.material_selection.model_dump(mode="json")
                if request.material_selection is not None
                else None
            ),
            "image_model_selection_id": request.image_model_selection_id,
            "provider_id": request.provider_id,
            "model_id": request.model_id,
        }
        if request.character_query:
            payload["character_query"] = request.character_query
        if request.character_candidates:
            payload["character_candidates"] = [
                candidate.model_dump(mode="json")
                for candidate in request.character_candidates
            ]
        if request.explicit_character_id:
            payload["explicit_character_id"] = request.explicit_character_id
        if request.character_query or request.character_candidates or request.explicit_character_id:
            payload["character_resolution_contract"] = {
                "explicit_selection_wins": True,
                "same_scope_only": True,
                "ambiguous_requires_choice": True,
                "missing_requires_proposal": True,
                "resolution_statuses": ["selected", "matched", "ambiguous", "missing", "proposed"],
                "response_fields": [
                    "character_resolution",
                    "character_proposal",
                    "context.character_id",
                    "context.identity_component_refs",
                ],
            }
        extra_instruction = (
            " The selected material identities are already fixed by the server. "
            "Do not return character_resolution or character_proposal; "
            "return the story, scene intent, and reusable context in context. "
            "Arrays such as negative_delta and constraints must be arrays; "
            "clothing_reinforcement objects use region and tags (an array)."
            if not (request.character_query or request.character_candidates or request.explicit_character_id)
            else ""
        )
        pose_material = request.material_selection.pose if request.material_selection is not None else None
        pose_instruction = ""
        scene_pose_fields = "pose_action, expression, composition_camera, environment_background, "
        if pose_material is not None:
            party_size = int(pose_material.party_size)
            scene_pose_fields = (
                "pose_action, uses_drawn_pose, expression, composition_camera, environment_background, "
            )
            pose_instruction = (
                " uses_drawn_pose is true only when that scene depicts the drawn pose. "
                "It may be true on every scene, true on some scenes, or false on every scene. "
                "Do not paste the pose template into pose_action. "
                f"Scenes that depict the drawn pose must match party_size {party_size}."
            )
        subject_instruction = _scene_subject_instruction(request)
        text = (
            f"{STORYBOARD_PLAN_REQUEST_PHRASE}. Put the complete serialized "
            "Storyboard JSON object in the Prompt Assistant output's positive string; "
            "do not replace it with an image prompt. The outer response must still use "
            "the Prompt Assistant's required positive/negative/notes/suggestions format. "
            "Inside positive, use contract_version "
            f"{STORYBOARD_PLANNER_CONTRACT_VERSION!r}, storyboard_id {request.storyboard_id!r}, "
            f"base_revision {request.base_revision}, and exactly {request.scene_count} scenes. "
            "Provide one coherent story_text for the complete sequence; legacy callers may "
            "leave it empty, but never put the whole story in a scene prompt. "
            + subject_instruction
            + "Each scene requires ordinal, item_id when known, title, description, dynamic_tags, "
            f"{scene_pose_fields}"
            "clothing_reinforcement (zero or more region/tag objects), negative_delta, and "
            "constraints. "
            + _SCENE_NULL_TEXT_INSTRUCTION
            + "scenes must be an array of exactly the requested number of scene objects; "
            "an empty array is not allowed, and scene text must not be placed in notes or suggestions. "
            "Keep reusable Character context outside scene deltas. "
            + _output_context_contract_instruction(request)
            + extra_instruction + pose_instruction
            + _language_suffix(request.direction) + "\n"
            + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        if storyboard_prompt_too_large(text):
            raise StoryboardPlannerValidationError("Storyboard Assistant context is too large")
        return text

    @staticmethod
    def _scene_repair_prompt(
        request: StoryboardPlannerRequest,
        *,
        frozen_base_revision: int,
        material_digest: str,
    ) -> str:
        marker = _scene_repair_marker(request.storyboard_id, frozen_base_revision, material_digest)
        # 修復でも指示文・素材identity・文脈を渡す（無いと英語や無関係な場所で書かれる）。
        # 素材はid/label/人数だけで、テンプレ本文は渡さない。
        payload = {
            "direction": request.direction,
            "scene_count": request.scene_count,
            "material_selection": _material_identity_summary(request.material_selection),
            "context": request.context.model_dump(mode="json"),
        }
        text = (
            f"{STORYBOARD_PLAN_REQUEST_PHRASE}. "
            "前回の scenes は空・件数不一致、またはJSONの括弧が壊れていた。"
            "配列は ] 、オブジェクトは } で閉じ、括弧の対応を確認する。"
            "positive の中の Storyboard JSON の scenes に、要求された件数のシーンオブジェクトを入れる。"
            "notes や suggestions にシーンを逃がさない。空配列は不可。"
            f" scene_count={request.scene_count}."
            f" contract_version={STORYBOARD_PLANNER_CONTRACT_VERSION}."
            f" storyboard_id={request.storyboard_id}."
            f" base_revision={frozen_base_revision}."
            " Each scene requires ordinal, title, description, dynamic_tags, pose_action, "
            "uses_drawn_pose, expression, composition_camera, environment_background, "
            "clothing_reinforcement, negative_delta, and constraints. "
            + _output_context_contract_instruction(request)
            + _SCENE_NULL_TEXT_INSTRUCTION
            + _scene_subject_instruction(request)
            + " uses_drawn_pose is true only when that scene depicts the drawn pose."
            " It may be true on every scene, true on some scenes, or false on every scene."
            " 人数・cast・party_size は出力に書かない（server側で決める）。"
            " 下のJSONの direction・material_selection・context に従う。"
            f"{_language_suffix(request.direction)}\n"
            + json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            + f"\n{marker}"
        )
        if storyboard_prompt_too_large(text):
            raise StoryboardPlannerValidationError("Storyboard Assistant context is too large")
        return text

    async def _notify_job_created(self, job: Any) -> None:
        if self.on_job_created is None:
            return
        saved = self.on_job_created(str(_object_value(job, "job_id")))
        if inspect.isawaitable(saved):
            await saved

    async def _enforce_planning_deadline(self, job: Any, *, recovering: bool) -> None:
        if self.overall_deadline is None or datetime.now(timezone.utc) < self.overall_deadline:
            return
        completed_at = _object_value(job, "updated_at")
        if not (
            recovering
            and _object_value(job, "status") == "succeeded"
            and not _object_value(job, "cancel_requested", default=False)
            and isinstance(completed_at, datetime)
            and completed_at.tzinfo is not None
            and completed_at <= self.overall_deadline
        ):
            if _object_value(job, "status") in {"queued", "running", "recovering"}:
                cancel = getattr(self.prompt_store, "cancel_job", None)
                if callable(cancel):
                    result = cancel(self.scope, _object_value(job, "job_id"))
                    if inspect.isawaitable(result):
                        await result
            raise StoryboardPlannerError("Storyboard planning deadline exceeded")

    async def _complete_prompt_job(self, job: Any, *, force_wait: bool = False) -> Any:
        if (
            force_wait
            or self.recovery_job_id is not None
            or getattr(self.prompt_store, "session_factory", None) is not None
        ):
            return await self._wait(job)
        process = getattr(self.prompt_store, "process_job", None)
        if not callable(process):
            raise self._prompt_store_unavailable("PromptStore cannot process Assistant planning")
        try:
            completed = process(self.scope, _object_value(job, "job_id"), worker_id="wrk_storyboard_planner")
            return await completed if inspect.isawaitable(completed) else completed
        except StoryboardPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable("PromptStore Storyboard job could not be processed", exc) from exc

    async def _load_completed_revision(self, completed: Any) -> tuple[Any, Any, Any]:
        get_draft = getattr(self.prompt_store, "get_draft", None)
        completed_draft_id = _object_value(completed, "draft_id", "prompt_draft_id")
        if not callable(get_draft) or not completed_draft_id:
            if not callable(get_draft):
                raise self._prompt_store_unavailable("PromptStore draft reader is unavailable")
            raise StoryboardPlannerError("Assistant typed revision is unavailable")
        try:
            draft = get_draft(self.scope, completed_draft_id)
            draft = await draft if inspect.isawaitable(draft) else draft
        except StoryboardPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable("PromptStore Storyboard draft is unavailable", exc) from exc
        revisions = _object_value(draft, "revisions", default=()) or ()
        current_revision_id = _object_value(draft, "current_revision_id", "prompt_revision_id")
        revision = next(
            (
                item
                for item in revisions
                if _object_value(item, "revision_id", "prompt_revision_id") == current_revision_id
            ),
            None,
        )
        if revision is None:
            raise StoryboardPlannerError("Assistant typed revision is unavailable")
        return draft, revision, _object_value(revision, "output")

    @staticmethod
    def _proposal_mapping_from_output(output: Any) -> dict[str, Any]:
        structured = _object_value(output, "structured_content", "structuredContent")
        positive = _object_value(output, "positive")
        if isinstance(structured, str):
            structured = _parse_storyboard_proposal_json(structured)
        elif isinstance(structured, Mapping) and "scenes" not in structured:
            nested_positive = structured.get("positive")
            if isinstance(nested_positive, str):
                positive = nested_positive
            structured = None
        if structured is None and isinstance(positive, str):
            structured = _parse_storyboard_proposal_json(positive)
        if isinstance(structured, BaseModel):
            structured = structured.model_dump(mode="json")
        return dict(structured) if isinstance(structured, Mapping) else {}

    async def _create_prompt_job(self, llm_request: Any) -> Any:
        create_job = getattr(self.prompt_store, "create_job", None)
        if not callable(create_job):
            raise self._prompt_store_unavailable("PromptStore is unavailable")
        try:
            job = create_job(self.scope, llm_request)
            return await job if inspect.isawaitable(job) else job
        except StoryboardPlannerError:
            raise
        except Exception as exc:
            raise self._prompt_store_unavailable("PromptStore Storyboard job could not be queued", exc) from exc

    async def _wait(self, job: Any) -> Any:
        getter = getattr(self.prompt_store, "get_job", None)
        if not callable(getter) or self.scope is None:
            raise self._prompt_store_unavailable("PromptStore Storyboard scope/queue is unavailable")
        current = job
        deadline = asyncio.get_running_loop().time() + self.wait_seconds
        while _object_value(current, "status") in {"queued", "running", "recovering"}:
            if self.overall_deadline is not None and datetime.now(timezone.utc) >= self.overall_deadline:
                cancel = getattr(self.prompt_store, "cancel_job", None)
                if callable(cancel):
                    result = cancel(self.scope, _object_value(current, "job_id"))
                    if inspect.isawaitable(result):
                        await result
                raise StoryboardPlannerError("Storyboard planning deadline exceeded")
            if self.on_job_created is not None and self.overall_deadline is not None:
                raise StoryboardPlanningPending(str(_object_value(current, "job_id")))
            if asyncio.get_running_loop().time() >= deadline:
                raise StoryboardPlanningPending(str(_object_value(current, "job_id")))
            await asyncio.sleep(self.poll_seconds)
            try:
                result = getter(self.scope, _object_value(current, "job_id"))
                current = await result if inspect.isawaitable(result) else result
            except StoryboardPlannerError:
                raise
            except Exception as exc:
                raise self._prompt_store_unavailable("PromptStore Storyboard job status is unavailable", exc) from exc
        if _object_value(current, "status") != "succeeded":
            raise StoryboardPlannerError("Storyboard Assistant provider did not produce a typed plan")
        return current

    async def plan_scenes(self, request: StoryboardPlannerRequest) -> Any:
        if self.scope is None:
            raise self._prompt_store_unavailable("Storyboard Assistant scope is unavailable")
        try:
            from .llm import PromptRequest
        except ImportError as exc:  # pragma: no cover
            raise StoryboardPlannerError("Assistant LLM abstraction is unavailable") from exc
        provider_id, model_id = self._select_provider(request)
        digest_payload: dict[str, Any] = {
            "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
            "storyboard_id": request.storyboard_id,
            "base_revision": request.base_revision,
            "direction": request.direction,
            "requested_scene_count": request.scene_count,
            "context": request.context.model_dump(mode="json"),
            "image_model_selection_id": request.image_model_selection_id,
            "provider_id": provider_id,
            "model_id": model_id,
        }
        if request.character_query:
            digest_payload["character_query"] = request.character_query
        if request.character_candidates:
            digest_payload["character_candidates"] = [
                candidate.model_dump(mode="json")
                for candidate in request.character_candidates
            ]
        if request.explicit_character_id:
            digest_payload["explicit_character_id"] = request.explicit_character_id
        if request.operation_idempotency_key is not None:
            digest_payload["operation_idempotency_key"] = request.operation_idempotency_key
        if request.external_egress_approved:
            digest_payload["external_egress_approved"] = True
        request_id = _planning_request_id(digest_payload)
        llm_request = PromptRequest(
            media="image",
            purpose="image_prompt",
            request=self._prompt(request),
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=request.external_egress_approved,
            max_cost_micros=None,
            timeout_ms=300_000 if provider_id == "grok_build_cli" else 120_000,
            idempotency_key=request_id,
        )
        recovered_base_revision = None
        planning_request_id = request_id
        if self.recovery_job_id is not None:
            getter = getattr(self.prompt_store, "get_job", None)
            if not callable(getter):
                raise self._prompt_store_unavailable("PromptStore Storyboard job status is unavailable")
            job = getter(self.scope, self.recovery_job_id)
            job = await job if inspect.isawaitable(job) else job
            stored_request = _object_value(job, "request")
            try:
                stored_key = str(_object_value(stored_request, "idempotency_key") or "")
                stored_text = str(_object_value(stored_request, "request") or "")
                if stored_key.endswith(_SCENE_REPAIR_SUFFIX):
                    marker = _parse_scene_repair_marker(stored_text)
                    if marker is None:
                        raise ValueError("recovery job does not match")
                    marker_storyboard_id, marker_revision, marker_digest = marker
                    expected_id = _planning_request_id({**digest_payload, "base_revision": marker_revision})
                    expected_digest = _material_selection_digest(request.material_selection)
                    if (
                        stored_key != expected_id + _SCENE_REPAIR_SUFFIX
                        or marker_storyboard_id != request.storyboard_id
                        or marker_digest != expected_digest
                    ):
                        raise ValueError("recovery job does not match")
                    recovered_base_revision = marker_revision
                    planning_request_id = expected_id
                else:
                    stored_payload = json.loads(stored_text.split("\n", 1)[1])
                    recovered_base_revision = int(stored_payload["base_revision"])
                    expected_id = _planning_request_id({**digest_payload, "base_revision": recovered_base_revision})
                    expected_materials = (
                        request.material_selection.model_dump(mode="json")
                        if request.material_selection is not None
                        else None
                    )
                    if (
                        stored_key != expected_id
                        or stored_payload.get("storyboard_id") != request.storyboard_id
                        or stored_payload.get("material_selection") != expected_materials
                    ):
                        raise ValueError("recovery job does not match")
                    planning_request_id = expected_id
            except (TypeError, ValueError, KeyError, IndexError, json.JSONDecodeError) as exc:
                raise StoryboardPlannerValidationError("Storyboard planning recovery job does not match") from exc
        else:
            job = await self._create_prompt_job(llm_request)
        await self._enforce_planning_deadline(job, recovering=self.recovery_job_id is not None)
        await self._notify_job_created(job)
        completed = await self._complete_prompt_job(job)
        draft, revision, output = await self._load_completed_revision(completed)
        try:
            result = self._proposal_mapping_from_output(output)
        except StoryboardPlannerValidationError:
            # 壊れたJSONも件数不一致と同じく、修復jobを1回だけ出す（2回目の崩れは fail-closed）。
            result = {}
        if not _scenes_match_requested_count(result, request.scene_count):
            repair_key = planning_request_id + _SCENE_REPAIR_SUFFIX
            current_key = str(
                _object_value(_object_value(job, "request"), "idempotency_key")
                or _object_value(_object_value(completed, "request"), "idempotency_key")
                or planning_request_id
            )
            if current_key == repair_key:
                raise StoryboardPlannerValidationError("Storyboard scene repair did not produce the requested scenes")
            frozen_revision = recovered_base_revision if recovered_base_revision is not None else request.base_revision
            material_digest = _material_selection_digest(request.material_selection)
            repair_request = PromptRequest(
                media="image",
                purpose="image_prompt",
                request=self._scene_repair_prompt(
                    request,
                    frozen_base_revision=frozen_revision,
                    material_digest=material_digest,
                ),
                provider_id=provider_id,
                model_id=model_id,
                external_egress_approved=request.external_egress_approved,
                max_cost_micros=None,
                timeout_ms=300_000 if provider_id == "grok_build_cli" else 120_000,
                idempotency_key=repair_key,
            )
            job = await self._create_prompt_job(repair_request)
            await self._enforce_planning_deadline(job, recovering=False)
            await self._notify_job_created(job)
            repair_wait = self.on_job_created is not None and self.overall_deadline is not None
            completed = await self._complete_prompt_job(job, force_wait=repair_wait)
            draft, revision, output = await self._load_completed_revision(completed)
            result = self._proposal_mapping_from_output(output)
            if not _scenes_match_requested_count(result, request.scene_count):
                raise StoryboardPlannerValidationError("Storyboard scene repair did not produce the requested scenes")
        # Providers sometimes echo request-owned selections alongside the
        # proposal. Accept only the exact pins already authorized by the
        # requester; their durable copy remains in the PromptStore revision.
        for field, expected in (
            ("image_model_selection_id", request.image_model_selection_id),
            ("material_selection", request.material_selection.model_dump(mode="json") if request.material_selection is not None else None),
        ):
            if field in result:
                if result[field] != expected:
                    raise StoryboardPlannerValidationError(f"Assistant echoed a different {field}")
                result.pop(field)
        # 修復プロンプトが埋めるmaterial_digestは提案フィールドではない。
        # モデルがJSONへ写した場合だけ捨て、シーン本文は残す。
        result.pop("material_digest", None)
        result.pop("materialDigest", None)
        if recovered_base_revision is not None:
            if result.get("base_revision", result.get("baseRevision")) != recovered_base_revision:
                raise StoryboardPlannerValidationError("Storyboard recovery revision does not match")
            result.pop("baseRevision", None)
            result["base_revision"] = request.base_revision
        if not (request.character_query or request.character_candidates or request.explicit_character_id) and request.material_selection is not None:
            # No catalog resolution was requested; the selected material pin
            # is authoritative, so an unsolicited "missing" proposal must
            # not create a second Character or a human-choice stage.
            result.pop("character_resolution", None)
            result.pop("character_proposal", None)
        if "character_context" in result and "context" not in result:
            raw_context = result.pop("character_context")
            if not isinstance(raw_context, Mapping):
                raise StoryboardPlannerValidationError("Assistant character context is invalid")
            normalized_context = dict(raw_context)
            for source_name, target_name in (("label", "character_name"), ("positive_prompt", "base_positive"),
                                             ("baseline_emotion_label", "baseline_emotion"),
                                             ("invariant_outfit_label", "invariant_outfit")):
                if source_name in normalized_context and target_name not in normalized_context:
                    normalized_context[target_name] = normalized_context[source_name]
                normalized_context.pop(source_name, None)
            refs = normalized_context.pop("identity_component_refs", ())
            if not isinstance(refs, (list, tuple)):
                raise StoryboardPlannerValidationError("Assistant material references are invalid")
            selected = request.material_selection
            if any(key in normalized_context for key in ("candidate_id", "component_revision_id", "revision")):
                character = selected.character if selected is not None else None
                if character is None or str(normalized_context.get("candidate_id") or "") != str(character.candidate_id or "") or str(normalized_context.get("component_revision_id") or "") != str(character.component_revision_id or "") or (normalized_context.get("revision") is not None and str(normalized_context["revision"]) != str(character.revision)):
                    raise StoryboardPlannerValidationError("Assistant character reference is not selected")
                for key in ("candidate_id", "component_revision_id", "revision"):
                    normalized_context.pop(key, None)
            if "location_label" in normalized_context:
                if selected is None or str(normalized_context["location_label"]) != str(selected.location.label or ""):
                    raise StoryboardPlannerValidationError("Assistant location is not selected")
                normalized_context.pop("location_label")
            for raw_ref in refs:
                if not isinstance(raw_ref, Mapping) or selected is None:
                    raise StoryboardPlannerValidationError("Assistant material reference is not selected")
                role = {"background": "location", "expression": "emotion"}.get(str(raw_ref.get("role") or ""), str(raw_ref.get("role") or ""))
                material = getattr(selected, role, None) if role in {"location", "character", "outfit", "emotion", "pose"} else None
                if material is None or str(raw_ref.get("candidate_id") or raw_ref.get("component_id") or "") != str(material.candidate_id or "") or str(raw_ref.get("component_revision_id") or "") != str(material.component_revision_id or ""):
                    raise StoryboardPlannerValidationError("Assistant material reference is not selected")
            # Identity pins are server-owned; the four selected materials are
            # already stored in the request and must not be invented by an LLM.
            normalized_context["identity_component_refs"] = [ref.model_dump(mode="json") for ref in request.context.identity_component_refs]
            result["context"] = normalized_context
        # Ensure context preserves explicit request invariants and carries server-owned identity pins
        raw_res_context = result.get("context")
        if isinstance(raw_res_context, Mapping):
            normalized_res = dict(raw_res_context)
            req_ctx = request.context
            for field in (
                "character_id",
                "character_name",
                "character_alias",
                "aliases",
                "base_positive",
                "invariant_outfit",
                "base_negative",
                "global_style",
                "baseline_emotion",
                "quality_constraints",
            ):
                req_val = getattr(req_ctx, field, None)
                if req_val:
                    normalized_res[field] = req_val
            normalized_res["identity_component_refs"] = [
                ref.model_dump(mode="json") for ref in req_ctx.identity_component_refs
            ]
            if req_ctx.identity_component_refs and not req_ctx.base_positive:
                normalized_res.pop("base_positive", None)
            result["context"] = normalized_res
        elif request.context is not None:
            result.setdefault("context", request.context.model_dump(mode="json"))
        # Queue identity and requested scene count are server-owned.  Provider
        # output need not invent them; mismatching explicit values still fail
        # the strict proposal validation below.
        result.setdefault("proposal_id", "sbp_" + hashlib.sha256(str(_object_value(completed, "job_id")).encode()).hexdigest()[:32])
        for count_field in ("scene_count", "requestedSceneCount", "requested_scene_count"):
            if count_field in result and result[count_field] != request.scene_count:
                raise StoryboardPlannerValidationError("Assistant scene count does not match the request")
        if "scene_count" not in result and "requestedSceneCount" not in result:
            result.setdefault("requested_scene_count", request.scene_count)
        # JSON null を任意文字列 field の空文字へ限定修復する（上限超過時は
        # 未修復のまま残し、後段の厳密検証で従来どおり fail-closed にする）。
        _repair_proposal_null_scene_texts(result)
        if isinstance(result.get("scenes"), list):
            normalized_scenes = []
            dropped_item_ids = 0
            for raw_scene in result["scenes"]:
                if not isinstance(raw_scene, Mapping):
                    normalized_scenes.append(raw_scene)
                    continue
                scene = dict(raw_scene)
                # camelCase等の別名を先に正規キーへ寄せる。正規キーを先に
                # 空配列で埋めると、モデル側の alias 解決が別名値を捨てる。
                for target, sources in _SCENE_COLLECTION_ALIASES:
                    if target not in scene:
                        for source in sources:
                            if source in scene:
                                scene[target] = scene[source]
                                break
                    for source in sources:
                        scene.pop(source, None)
                scene["negative_delta"] = _string_array(scene.get("negative_delta"))
                scene["constraints"] = _string_array(scene.get("constraints"))
                scene["clothing_reinforcement"] = _clothing_array(scene.get("clothing_reinforcement"))
                # run 7: LLMが sqi_ 形式でない item_id（Scene番号など）を作り検証ごと失敗した。
                # 実在しない形式のIDだけを外し、既存Itemへの対応は ordinal 側に任せる。
                for id_key in ("item_id", "itemId"):
                    raw_item_id = scene.get(id_key)
                    if isinstance(raw_item_id, str) and raw_item_id.strip() and not _SEQUENCE_ITEM_ID_RE.fullmatch(raw_item_id.strip()):
                        scene.pop(id_key)
                        dropped_item_ids += 1
                normalized_scenes.append(_strip_reserved_scene_fields(scene))
            if dropped_item_ids:
                logging.getLogger(__name__).warning(
                    "storyboard planner dropped malformed scene item ids: count=%s", dropped_item_ids
                )
            result["scenes"] = normalized_scenes
        if self.legacy_fake_fallback:
            # Older in-memory fixtures returned only ``scenes``.  Preserve
            # that explicitly opted-in seam, but never synthesize the contract
            # version: a missing version must fail closed at validation.
            result.setdefault("storyboard_id", request.storyboard_id)
            result.setdefault("base_revision", request.base_revision)
            result.setdefault("requested_scene_count", request.scene_count)
        existing_source = dict(_mapping(result.get("source")))
        existing_source.update({
            "provider_id": provider_id,
            "model_id": model_id,
            "prompt_generation_job_id": _object_value(completed, "job_id", "prompt_generation_job_id", "prompt_job_id"),
            "prompt_draft_id": _object_value(draft, "draft_id") or _object_value(revision, "draft_id"),
            "prompt_revision_id": _object_value(revision, "revision_id", "prompt_revision_id"),
            "prompt_input_checksum": (
                _object_value(completed, "request_digest", "input_checksum")
                or _object_value(draft, "input_checksum")
                or _object_value(revision, "input_checksum")
            ),
            "prompt_revision_checksum": (
                _object_value(revision, "canonical_checksum", "prompt_revision_checksum", "output_checksum")
            ),
            "prompt_revision_number": _object_value(revision, "revision"),
            "operation_idempotency_key": request.operation_idempotency_key,
            "assistant_artifact_id": _object_value(draft, "draft_id") or _object_value(revision, "draft_id"),
            "assistant_revision_id": _object_value(revision, "revision_id", "prompt_revision_id"),
            "assistant_revision_checksum": _object_value(revision, "canonical_checksum", "output_checksum"),
        })
        revision_checksum = existing_source.get("prompt_revision_checksum") or existing_source.get("assistant_revision_checksum")
        if not revision_checksum:
            output_payload = output.model_dump(mode="json") if isinstance(output, BaseModel) else output
            revision_checksum = hashlib.sha256(_canonical_json(output_payload).encode("utf-8")).hexdigest()
        existing_source["prompt_revision_checksum"] = revision_checksum
        existing_source["assistant_revision_checksum"] = revision_checksum
        result["source"] = existing_source
        _repair_empty_input_only_context_fields(result, request)
        return _drop_unknown_top_level_fields(result)


_SAFE_FIELD_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,40}$")


def _is_empty_input_only_echo(value: Any) -> bool:
    """True only for an echo that carries no information."""

    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, dict, set, frozenset)):
        return len(value) == 0
    return False


def _repair_empty_input_only_context_fields(
    result: dict[str, Any], request: StoryboardPlannerRequest
) -> int:
    """Drop empty input-only catalog echoes from the output context, bounded.

    A provider sometimes echoes ``character_candidates`` (and friends) into
    the output ``context`` because the request prompt mentions the catalog.
    An echo is repaired only when it carries no information at all:

    * the echoed value is empty (None, empty text, or an empty collection),
    * the request did not supply that input in the first place, and
    * the key is one of the three input-only fields (snake_case or camelCase).

    Anything else is a contract violation, not a repair: a non-empty echo
    (a fabricated or copied catalog), an echo of a field the request
    actually supplied (a pin change), or an unknown field is left untouched
    or rejected, so the strict validation still fails closed.  At most
    ``_INPUT_ONLY_CONTEXT_REPAIR_MAX`` fields are repaired; a proposal
    that echoes more is left untouched.  Returns the repaired field count
    (0 when nothing was repaired or the repair was refused).
    """

    raw_context = result.get("context")
    if not isinstance(raw_context, Mapping):
        return 0
    echoed = {key: value for key, value in raw_context.items() if key in _INPUT_ONLY_CONTEXT_FIELDS}
    if not echoed:
        return 0
    for key, value in echoed.items():
        canonical = _INPUT_ONLY_CONTEXT_FIELDS[key]
        if getattr(request, canonical, None):
            raise StoryboardPlannerValidationError(
                f"Assistant echoed input-only {canonical} into the output context"
            )
        if not _is_empty_input_only_echo(value):
            raise StoryboardPlannerValidationError(
                f"Assistant echoed non-empty input-only {canonical} into the output context"
            )
    if len(echoed) > _INPUT_ONLY_CONTEXT_REPAIR_MAX:
        return 0
    result["context"] = {key: value for key, value in raw_context.items() if key not in echoed}
    logging.getLogger(__name__).warning(
        "storyboard planner dropped empty input-only context fields: count=%s names=%s",
        len(echoed),
        ",".join(sorted({_INPUT_ONLY_CONTEXT_FIELDS[key] for key in echoed})),
    )
    return len(echoed)


def _drop_unknown_top_level_fields(result: dict[str, Any]) -> dict[str, Any]:
    """LLMが提案の最上位に足した未知フィールドだけを外す（run 6 は extra_forbidden で失敗した）。

    既知フィールドの値・Scene以下の未知フィールド・その他の検証失敗はそのまま残し、
    後段の validate_storyboard_planner_proposal で従来どおり fail-closed にする。
    """

    try:
        StoryboardPlannerProposal.model_validate(result)
        return result
    except ValidationError as exc:
        extras = {
            error["loc"][0]
            for error in exc.errors()
            if error.get("type") == "extra_forbidden"
            and len(error.get("loc") or ()) == 1
            and isinstance(error["loc"][0], str)
        }
    except Exception:
        return result
    if not extras:
        return result
    names = sorted(name if _SAFE_FIELD_NAME.match(name) else "[redacted]" for name in extras)
    logging.getLogger(__name__).warning(
        "storyboard planner dropped unknown top-level proposal fields: count=%s names=%s", len(extras), ",".join(names)
    )
    return {key: value for key, value in result.items() if key not in extras}


def _validation_issues(exc: Exception) -> tuple[dict[str, Any], ...]:
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return ()
    result: list[dict[str, Any]] = []
    for error in errors():
        if isinstance(error, Mapping):
            result.append({
                "loc": [str(part) for part in error.get("loc", ())],
                "type": str(error.get("type", "validation_error")),
                "message": str(error.get("msg", "invalid value")),
            })
    return tuple(result)


def _material_selection_has_pose(material_selection: StoryboardMaterialSelection | Mapping[str, Any] | None) -> bool:
    if material_selection is None:
        return False
    if isinstance(material_selection, StoryboardMaterialSelection):
        return material_selection.pose is not None
    if isinstance(material_selection, Mapping):
        return material_selection.get("pose") not in (None, "")
    return False


def validate_drawn_pose_flags(
    proposal: StoryboardPlannerProposal,
    material_selection: StoryboardMaterialSelection | Mapping[str, Any] | None,
) -> None:
    """抽選Poseが無いときだけ uses_drawn_pose true を拒否する。"""

    has_pose = _material_selection_has_pose(material_selection)
    flags = tuple(scene.uses_drawn_pose is True for scene in proposal.scenes)
    if not has_pose:
        if any(flags):
            raise StoryboardPlannerValidationError("drawn pose flag requires a selected pose material")
        return


def validate_storyboard_planner_proposal(
    value: Any,
    *,
    storyboard_id: str | None = None,
    scene_count: int | None = None,
    base_revision: int | None = None,
    material_selection: StoryboardMaterialSelection | Mapping[str, Any] | None = None,
) -> StoryboardPlannerProposal:
    """Validate untrusted provider/review JSON at the server boundary."""

    raw = value
    if isinstance(value, Mapping) and "proposal" in value:
        if not isinstance(value.get("proposal"), Mapping):
            raise StoryboardPlannerValidationError("Assistant plan envelope is invalid")
        envelope_keys = set(value) - {"proposal"}
        if envelope_keys:
            raise StoryboardPlannerValidationError("Assistant plan envelope contains unsupported fields")
        raw = value["proposal"]
    try:
        # Re-dump typed instances too.  ``model_construct`` and unvalidated
        # ``model_copy(update=...)`` are possible inside Python callers; the
        # server boundary must enforce the same fail-closed contract for them.
        if isinstance(raw, StoryboardPlannerProposal):
            raw = raw.model_dump(mode="python")
        if isinstance(raw, Mapping):
            # JSON null を任意文字列 field の空文字へ限定修復する（上限超過時
            # は未修復のまま残し、厳密検証で従来どおり fail-closed にする）。
            raw = dict(raw)
            _repair_proposal_null_scene_texts(raw)
        proposal = StoryboardPlannerProposal.model_validate(raw)
    except Exception as exc:
        raise StoryboardPlannerValidationError(
            "Assistant plan is invalid and cannot be applied",
            issues=_validation_issues(exc),
        ) from exc
    if storyboard_id is not None and proposal.storyboard_id != str(storyboard_id):
        raise StoryboardPlannerValidationError("Assistant plan belongs to another Storyboard")
    if scene_count is not None and proposal.requested_scene_count != int(scene_count):
        raise StoryboardPlannerValidationError("Assistant plan scene count does not match the request")
    if base_revision is not None and proposal.base_revision != int(base_revision):
        raise StoryboardPlannerValidationError("Assistant plan revision does not match the requested base revision")
    if material_selection is not None:
        validate_drawn_pose_flags(proposal, material_selection)
    return proposal


def planner_context_from_character(character: Mapping[str, Any] | None) -> StoryboardReusableCharacterContext:
    """Project reusable Character material without expanding component text."""

    source = dict(character or {})

    def optional(*keys: str) -> str | None:
        for key in keys:
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    raw_refs = source.get("prompt_component_refs") or source.get("promptComponentRefs") or source.get("prompt_component_ref") or source.get("promptComponentRef") or ()
    if isinstance(raw_refs, Mapping):
        raw_refs = (raw_refs,)
    refs: list[StoryboardPromptComponentRef] = []
    if isinstance(raw_refs, (list, tuple)):
        for raw_ref in raw_refs[:MAX_CONTEXT_REFS]:
            if not isinstance(raw_ref, Mapping):
                continue
            component_id = _alias(raw_ref, "component_id", "componentId", default="")
            revision_id = _alias(raw_ref, "component_revision_id", "componentRevisionId", "revision_id", "revisionId", default="")
            if not isinstance(component_id, str) or not isinstance(revision_id, str) or not component_id.strip() or not revision_id.strip():
                continue
            try:
                refs.append(StoryboardPromptComponentRef.model_validate(raw_ref))
            except Exception:
                # Context projection is best effort for old Character records;
                # the strict proposal model still rejects malformed refs from
                # an Assistant response.
                continue
    raw_aliases = source.get("aliases") or source.get("characterAliases") or ()
    if isinstance(raw_aliases, str):
        raw_aliases = (raw_aliases,)
    return StoryboardReusableCharacterContext(
        character_name=optional("name", "character_name", "characterName"),
        character_id=optional("character_id", "characterId"),
        character_alias=optional("character_alias", "characterAlias", "alias"),
        aliases=tuple(str(item).strip() for item in raw_aliases if isinstance(item, str) and item.strip())[:32],
        base_positive=optional("positive_prompt", "base_positive", "basePositive"),
        base_negative=optional("negative_prompt", "base_negative", "baseNegative"),
        global_style=optional("global_style", "globalStyle"),
        invariant_outfit=optional("outfit", "invariant_outfit", "invariantOutfit"),
        quality_constraints=optional("quality_constraints", "qualityConstraints"),
        identity_component_refs=tuple(refs),
    )


def planner_context_from_sequence(sequence: SequenceSnapshot | Mapping[str, Any]) -> StoryboardReusableCharacterContext:
    source = sequence if isinstance(sequence, SequenceSnapshot) else SequenceSnapshot.model_validate(sequence)
    character = dict(source.character or {})
    if source.character_id and not any(
        key in character for key in ("character_id", "characterId")
    ):
        character["character_id"] = source.character_id
    provenance_context = (
        source.provenance.get("storyboard_planner", {}).get("context")
        if isinstance(source.provenance, Mapping)
        and isinstance(source.provenance.get("storyboard_planner"), Mapping)
        else None
    )
    if isinstance(provenance_context, Mapping):
        for key, value in provenance_context.items():
            if value and not character.get(key):
                character[key] = value
    return planner_context_from_character(character)


def planner_context_from_material_selection(
    material_selection: StoryboardMaterialSelection | Mapping[str, Any] | None,
) -> StoryboardReusableCharacterContext | None:
    """Project identity-only component references from a material selection.

    Only the character's component id, revision, and label are included; prompt
    text is deliberately excluded so external LLM planners receive no private
    character body text.
    """
    if material_selection is None:
        return None
    source = (
        material_selection
        if isinstance(material_selection, StoryboardMaterialSelection)
        else None
    )
    if source is None:
        try:
            source = StoryboardMaterialSelection.model_validate(material_selection)
        except Exception:
            return None
    char = getattr(source, "character", None)
    if char is None:
        return None
    char_id = getattr(char, "candidate_id", None)
    rev_id = getattr(char, "component_revision_id", None)
    label = getattr(char, "label", None)
    if not char_id and not rev_id and not label:
        return None
    refs: list[StoryboardPromptComponentRef] = []
    if char_id and rev_id:
        refs.append(
            StoryboardPromptComponentRef(
                component_id=char_id,
                component_revision_id=rev_id,
                label=label or char_id,
                role="character",
            )
        )
    return StoryboardReusableCharacterContext(
        character_id=None,
        character_name=label or None,
        identity_component_refs=tuple(refs),
    )


def _unique_parts(parts: Sequence[str]) -> tuple[str, ...]:
    result: list[str] = []
    for part in parts:
        normalized = str(part or "").strip()
        if normalized and normalized not in result:
            result.append(normalized)
    return tuple(result)


# constraints の極性は「宣言」でのみ決まる（互換方針をここに明記する）:
# - 新規出力はフィールド配置で宣言する。constraints=肯定要件、
#   negative_delta=除外。1エントリだけ極性を持たせたい場合は
#   {"text": ..., "polarity": "positive"|"negative"} の構造化エントリで
#   明示し、モデル境界（StoryboardSceneDelta.aliases）で振り分ける。
# - 旧来のプレーン文字列 constraints は、否定語の有無から極性を推定しない。
#   本文を改変せず肯定要件としてそのまま保持する。混合文
#   （「赤い紙飛行機、人物なし」）や主役維持の否定形
#   （「赤い紙飛行機を省略しない」、"no change to the red paper airplane"）は
#   全文が要件として positive に残り、主役が負側へ送られることはない。
# - 旧提案で constraints に入った純粋な除外を negative へ移したい場合は、
#   構造化エントリで polarity を明示して再投入する。自動の再分類はしない。
# 保存形式は従来どおり両フィールドとも文字列配列のままで、schema は変えない。


# LLM が人物なし題材で衣装欄を埋めるために出すプレースホルダー。
# 生成プロンプトへは出さない（保存された提案自体は変えない）。
_NOT_APPLICABLE_CLOTHING_TAGS = frozenset({"該当なし", "n/a", "none", "not applicable"})


def _is_not_applicable_clothing_tag(value: str) -> bool:
    text = str(value or "").strip().lower()
    return text in _NOT_APPLICABLE_CLOTHING_TAGS or text.startswith(("該当なし（", "該当なし("))


def compile_storyboard_scene(scene: StoryboardSceneDelta | Mapping[str, Any]) -> dict[str, Any]:
    """Compile typed dynamic content into the existing Sequence item shape.

    ``constraints`` are affirmative scene requirements and join the
    positive prompt verbatim; ``negative_delta`` exclusions join the
    negative prompt.  Entries that declared ``polarity: "negative"`` in
    object form were already routed into ``negative_delta`` at the model
    boundary; an entry's wording never changes its polarity here.
    """

    typed_scene = scene if isinstance(scene, StoryboardSceneDelta) else StoryboardSceneProposal.model_validate(scene)
    clothing = tuple(
        f"{entry.region.replace('_', ' ')}: {tag}"
        for entry in typed_scene.clothing_reinforcement
        for tag in entry.tags
        if not _is_not_applicable_clothing_tag(tag)
    )
    positive = _unique_parts(
        (
            *typed_scene.dynamic_tags,
            typed_scene.pose_action,
            typed_scene.expression,
            typed_scene.composition_camera,
            typed_scene.environment_background,
            *clothing,
            *typed_scene.constraints,
        )
    )
    return {
        "item_id": typed_scene.item_id,
        "title": typed_scene.title,
        "description": typed_scene.description,
        "visual_prompt": ", ".join(positive) or typed_scene.description,
        "negative_prompt": ", ".join(_unique_parts(typed_scene.negative_delta)),
        "speaker": typed_scene.speaker,
        "dialogue": typed_scene.dialogue,
        "placement": typed_scene.placement,
    }


def _scene_delta_from_item(item: SequenceItem) -> StoryboardSceneProposal | None:
    """Read a previously applied typed scene delta, if one is present."""

    overrides = _mapping(item.overrides)
    raw = overrides.get(STORYBOARD_SCENE_ENVELOPE_KEY)
    if not isinstance(raw, Mapping):
        return None
    candidate = raw.get("delta")
    if not isinstance(candidate, Mapping):
        return None
    if set(candidate) - set(StoryboardSceneProposal.model_fields):
        return None
    try:
        return StoryboardSceneProposal.model_validate(candidate)
    except (TypeError, ValueError):
        return None


def _scene_envelope_human_fields(item: SequenceItem) -> set[str]:
    overrides = _mapping(item.overrides)
    raw = overrides.get(STORYBOARD_SCENE_ENVELOPE_KEY)
    if not isinstance(raw, Mapping):
        return set()
    human = raw.get("human_edits", {})
    if not isinstance(human, Mapping):
        return set()
    fields = human.get("fields", ())
    return {str(field) for field in fields if isinstance(field, str)} if isinstance(fields, (list, tuple)) else set()


def _reviewed_scene_fields(
    canonical: StoryboardPlannerProposal | Mapping[str, Any] | None,
    reviewed: StoryboardPlannerProposal,
    *,
    storyboard_id: str,
    explicit: Mapping[Any, Sequence[str]] | None = None,
) -> dict[int, set[str]]:
    """Return typed fields explicitly changed during a review.

    The route keeps the canonical proposal in its scoped cache and passes the
    reviewed echo to Apply.  This helper accepts that canonical value through
    an internal-only argument so a review edit is distinguishable from the
    Assistant's original suggestion on the next replan.
    """

    result: dict[int, set[str]] = {}
    canonical_model: StoryboardPlannerProposal | None = None
    if canonical is not None:
        canonical_model = validate_storyboard_planner_proposal(canonical, storyboard_id=storyboard_id)
    canonical_by_id = {
        scene.item_id: scene
        for scene in (canonical_model.scenes if canonical_model is not None else ())
        if scene.item_id
    }
    canonical_by_ordinal = {
        scene.ordinal: scene
        for scene in (canonical_model.scenes if canonical_model is not None else ())
    }
    for index, scene in enumerate(reviewed.scenes):
        fields: set[str] = set()
        baseline = canonical_by_id.get(scene.item_id) if scene.item_id else None
        if baseline is None:
            baseline = canonical_by_ordinal.get(scene.ordinal)
        if baseline is not None:
            for field in StoryboardSceneDelta.model_fields:
                if field in {"ordinal", "item_id"}:
                    continue
                if getattr(baseline, field) != getattr(scene, field):
                    fields.add(field)
        if explicit:
            candidates = (scene.item_id, str(scene.item_id or ""), scene.ordinal, str(scene.ordinal), index, str(index))
            for candidate in candidates:
                values = explicit.get(candidate)
                if values is not None:
                    fields.update(str(value) for value in values if isinstance(value, str))
                    break
        fields.intersection_update(set(StoryboardSceneDelta.model_fields) | {"visual_prompt", "negative_prompt"})
        if fields:
            result[index] = fields
    return result


def _storyboard_scene_envelope(
    proposal: StoryboardPlannerProposal,
    scene: StoryboardSceneProposal,
    *,
    item_id: str,
    item_ordinal: int,
    proposal_checksum: str,
    human_fields: Sequence[str] = (),
    preserved_fields: Sequence[str] = (),
) -> dict[str, Any]:
    """Build the compact typed/versioned override stored on one item."""

    source = proposal.source.model_dump(mode="json", exclude_none=True) if proposal.source is not None else {}
    delta = scene.model_dump(mode="json")
    # The allocated Sequence identity is server-owned.  Keep it in the typed
    # delta so a later recompile can verify that the scene and item agree.
    delta["item_id"] = item_id
    delta["ordinal"] = scene.ordinal
    fields = sorted(set(str(field) for field in human_fields if isinstance(field, str)))
    preserved = sorted(set(str(field) for field in preserved_fields if isinstance(field, str)))
    return {
        "schema_version": STORYBOARD_SCENE_ENVELOPE_VERSION,
        "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "proposal": {
            "proposal_id": proposal.proposal_id,
            "contract_version": proposal.contract_version,
            "storyboard_id": proposal.storyboard_id,
            "base_revision": proposal.base_revision,
            "requested_scene_count": proposal.requested_scene_count,
            "proposal_checksum": proposal_checksum,
        },
        "source": source,
        "context": proposal.context.model_dump(mode="json"),
        "identity": {
            "storyboard_id": proposal.storyboard_id,
            "item_id": item_id,
            "proposal_item_id": scene.item_id,
        },
        "order": {
            "ordinal": item_ordinal,
            "proposal_ordinal": scene.ordinal,
        },
        "delta": delta,
        "human_edits": {
            "item_id": item_id,
            "fields": fields,
            "preserved_fields": preserved,
            "explicit": bool(fields),
            "preserved": bool(preserved),
        },
    }


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def storyboard_proposal_checksum(proposal: StoryboardPlannerProposal | Mapping[str, Any]) -> str:
    value = proposal if isinstance(proposal, StoryboardPlannerProposal) else validate_storyboard_planner_proposal(proposal)
    payload = value.model_dump(mode="json", exclude={"created_at"})
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class StoryboardPlannerApplyOptions:
    """Explicit policy for a reviewed Apply operation."""

    preserve_unplanned_items: bool = True
    allow_destructive_removal: bool = False
    force: bool = False


@dataclass(frozen=True)
class StoryboardPlannerApplyProjection:
    snapshot: SequenceSnapshot
    changed_item_ids: tuple[str, ...] = ()
    preserved_human_item_ids: tuple[str, ...] = ()
    removed_item_ids: tuple[str, ...] = ()
    replayed: bool = False

    def model_dump(self, *, mode: str = "python") -> dict[str, Any]:
        del mode
        return {
            "snapshot": self.snapshot.model_dump(mode="json"),
            "changed_item_ids": list(self.changed_item_ids),
            "preserved_human_item_ids": list(self.preserved_human_item_ids),
            "removed_item_ids": list(self.removed_item_ids),
            "replayed": self.replayed,
        }


def _planner_envelope(provenance: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = (provenance or {}).get("storyboard_planner")
    return _copy(dict(raw)) if isinstance(raw, Mapping) else {}


def _human_edit_entries(provenance: Mapping[str, Any] | None) -> tuple[set[str], dict[str, set[str]]]:
    human_ids: set[str] = set()
    field_map: dict[str, set[str]] = {}
    raw = (provenance or {}).get("human_edits")
    if isinstance(raw, Mapping):
        for item_id, entry in raw.items():
            item_id = str(item_id)
            if item_id == "__global__":
                continue
            human_ids.add(item_id)
            if isinstance(entry, Mapping):
                fields = {str(field) for field in entry.get("fields", ()) if isinstance(field, str)}
                if fields:
                    field_map[item_id] = fields
    envelope = _planner_envelope(provenance)
    for key in ("humanEditedItemIds", "human_edited_item_ids"):
        values = envelope.get(key)
        if isinstance(values, (list, tuple)):
            human_ids.update(str(value) for value in values if isinstance(value, str) and value)
    return human_ids, field_map


def _item_has_history(item: SequenceItem) -> bool:
    return bool(item.runs or item.outputs)


def _stable_plan_item_id(proposal_id: str, ordinal: int) -> str:
    digest = hashlib.sha256(f"storyboard-plan:{proposal_id}:{ordinal}".encode("utf-8")).hexdigest()[:40]
    return f"sqi_plan_{digest}"


def _operation_receipt(envelope: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    operations = envelope.get("applied_operations")
    if not isinstance(operations, (list, tuple)):
        return None
    for entry in operations:
        if isinstance(entry, Mapping) and str(entry.get("operation_idempotency_key") or "") == key:
            return entry
    return None


def _apply_projection(
    snapshot: SequenceSnapshot,
    proposal: StoryboardPlannerProposal,
    *,
    options: StoryboardPlannerApplyOptions,
    operation_idempotency_key: str | None = None,
    canonical_proposal: StoryboardPlannerProposal | Mapping[str, Any] | None = None,
    reviewed_scene_fields: Mapping[Any, Sequence[str]] | None = None,
) -> StoryboardPlannerApplyProjection:
    if snapshot.id != proposal.storyboard_id:
        raise StoryboardPlannerValidationError("Assistant plan belongs to another Storyboard")
    proposal_digest = storyboard_proposal_checksum(proposal)
    envelope = _planner_envelope(snapshot.provenance)
    if operation_idempotency_key:
        receipt = _operation_receipt(envelope, operation_idempotency_key)
        if receipt is not None:
            if str(receipt.get("proposal_checksum") or "") != proposal_digest:
                error = SequenceConflict("storyboard Apply idempotency key was reused with different content")
                setattr(error, "code", "idempotency_conflict")
                raise error
            return StoryboardPlannerApplyProjection(snapshot=snapshot, replayed=True)
    if snapshot.revision != proposal.base_revision:
        error = SequenceConflict("sequence changed while the plan was under review; reload and plan again")
        setattr(error, "code", "sequence_revision_conflict")
        raise error
    if proposal.requested_scene_count != len(proposal.scenes):
        raise StoryboardPlannerValidationError("Assistant plan scene count is invalid")

    existing = list(snapshot.items)
    existing_by_id = {item.item_id: item for item in existing}
    existing_ids = {item.item_id for item in existing}

    # Resolve the whole proposal-to-existing mapping before compiling any
    # scene.  Explicit item IDs reserve their existing targets first; only
    # scenes without an item ID may consume an unreserved legacy ordinal slot.
    # This prevents a later explicit ID from being stolen by an earlier
    # unkeyed scene and makes the removal set an identity calculation rather
    # than a positional ``existing[requested_count:]`` guess.
    explicit_existing_ids = {
        scene.item_id
        for scene in proposal.scenes
        if scene.item_id is not None and scene.item_id in existing_by_id
    }
    fallback_candidates = [item for item in existing if item.item_id not in explicit_existing_ids]
    fallback_index = 0
    mapped_existing: list[SequenceItem | None] = []
    mapped_existing_ids: set[str] = set()
    for scene in proposal.scenes:
        current: SequenceItem | None = None
        if scene.item_id is not None and scene.item_id in existing_by_id:
            current = existing_by_id[scene.item_id]
        elif scene.item_id is None:
            while fallback_index < len(fallback_candidates) and fallback_candidates[fallback_index].item_id in mapped_existing_ids:
                fallback_index += 1
            if fallback_index < len(fallback_candidates):
                current = fallback_candidates[fallback_index]
                fallback_index += 1
        mapped_existing.append(current)
        if current is not None:
            mapped_existing_ids.add(current.item_id)

    used_ids: set[str] = set(mapped_existing_ids)
    actual_removed_ids = existing_ids - used_ids
    if not options.preserve_unplanned_items and actual_removed_ids:
        if not options.allow_destructive_removal:
            error = StoryboardHistoryConflict("scene-count replacement requires explicit destructive removal approval")
            setattr(error, "code", "storyboard_destructive_removal_required")
            raise error
        removed = [item for item in existing if item.item_id in actual_removed_ids]
        if any(_item_has_history(item) for item in removed):
            raise StoryboardHistoryConflict()

    human_ids, human_fields = _human_edit_entries(snapshot.provenance)
    for item in existing:
        envelope_fields = _scene_envelope_human_fields(item)
        if envelope_fields:
            human_fields.setdefault(item.item_id, set()).update(envelope_fields)
            human_ids.add(item.item_id)
    reviewed_fields_by_index = _reviewed_scene_fields(
        canonical_proposal,
        proposal,
        storyboard_id=snapshot.id,
        explicit=reviewed_scene_fields,
    )
    reviewed_fields_by_item: dict[str, set[str]] = {}
    for index, fields in reviewed_fields_by_index.items():
        current = mapped_existing[index]
        if current is not None:
            reviewed_fields_by_item.setdefault(current.item_id, set()).update(fields)
    allocated_ids: set[str] = set(existing_ids)
    next_items: list[SequenceItem] = []
    changed_ids: list[str] = []
    preserved_ids: list[str] = []
    scene_envelopes: dict[str, dict[str, Any]] = {}

    for index, scene in enumerate(proposal.scenes):
        current = mapped_existing[index]
        if current is not None:
            used_ids.add(current.item_id)

        item_id = current.item_id if current is not None else scene.item_id or _stable_plan_item_id(proposal.proposal_id, scene.ordinal)
        if current is None and item_id in allocated_ids:
            salt = 0
            while item_id in allocated_ids:
                suffix = f":{index}" if salt == 0 else f":{index}:{salt}"
                item_id = _stable_plan_item_id(f"{proposal.proposal_id}{suffix}", scene.ordinal)
                salt += 1
        allocated_ids.add(item_id)
        used_ids.add(item_id)
        prior_fields = set(human_fields.get(current.item_id, ())) if current is not None else set()
        review_fields = (
            set(reviewed_fields_by_item.get(current.item_id, ()))
            if current is not None
            else set(reviewed_fields_by_index.get(index, ()))
        )
        if current is None and review_fields:
            # New/added scenes have no existing item to key the diff against
            # until the stable server item ID is allocated above. Carry the
            # review fields forward under that final ID so both the item
            # envelope and the Sequence-level ledger preserve the edit.
            reviewed_fields_by_item.setdefault(item_id, set()).update(review_fields)
            human_ids.add(item_id)
        all_human_fields = prior_fields | review_fields
        preserved_fields = (prior_fields - review_fields) if not options.force else set()
        current_delta = _scene_delta_from_item(current) if current is not None else None
        effective_scene = scene
        if current_delta is not None:
            if current is not None and current.item_id in human_ids and not all_human_fields and not options.force:
                effective_scene = current_delta
            elif preserved_fields:
                effective_payload = scene.model_dump(mode="python")
                prior_payload = current_delta.model_dump(mode="python")
                for field in preserved_fields & set(StoryboardSceneDelta.model_fields):
                    if field in prior_payload:
                        effective_payload[field] = _copy(prior_payload[field])
                effective_scene = StoryboardSceneProposal.model_validate(effective_payload)
        compiled = compile_storyboard_scene(effective_scene)
        compiled["item_id"] = item_id
        scene_envelope = _storyboard_scene_envelope(
            proposal,
            effective_scene,
            item_id=item_id,
            item_ordinal=index + 1,
            proposal_checksum=proposal_digest,
            human_fields=all_human_fields,
            preserved_fields=preserved_fields,
        )
        if current is None:
            item_payload: dict[str, Any] = {
                "item_id": item_id,
                "ordinal": index + 1,
                "title": compiled["title"],
                "description": compiled["description"],
                "visual_prompt": compiled["visual_prompt"],
                "negative_prompt": compiled["negative_prompt"],
                "speaker": compiled["speaker"],
                "dialogue": compiled["dialogue"],
                "placement": compiled["placement"],
                "presets": {},
                "overrides": {STORYBOARD_SCENE_ENVELOPE_KEY: scene_envelope},
                "variable_bindings": {},
                "bindings": {},
                "runs": (),
            }
            changed_ids.append(item_id)
        else:
            item_payload = current.model_dump(mode="python")
            fields = all_human_fields
            preserve_entire = current.item_id in human_ids and not fields and not review_fields
            if preserve_entire and not options.force:
                preserved_ids.append(current.item_id)
            else:
                for field in ("title", "description", "visual_prompt", "negative_prompt", "speaker", "dialogue", "placement"):
                    if not (field in preserved_fields and not options.force):
                        item_payload[field] = _copy(compiled[field])
                if current.item_id in human_ids and not options.force:
                    preserved_ids.append(current.item_id)
                changed_ids.append(current.item_id)
            item_payload["item_id"] = current.item_id
            item_payload["ordinal"] = index + 1
            # Keep the existing Assistant identity triple on each compiled
            # scene as an additive pin.  Provider/workflow settings stay out
            # of this envelope and Sequence's semantic-controls validator
            # keeps it out of generation settings.
            if proposal.source is not None and proposal.source.assistant_artifact_id is not None:
                item_overrides = dict(item_payload.get("overrides") or {})
                item_overrides.update(
                    {
                        "assistant_artifact_id": proposal.source.assistant_artifact_id,
                        "assistant_revision_id": proposal.source.assistant_revision_id,
                        "assistant_revision_checksum": proposal.source.assistant_revision_checksum,
                    }
                )
                item_payload["overrides"] = item_overrides
            # SequenceService.update owns this field and rehydrates immutable
            # history from the current aggregate; keeping it here is useful for
            # a pure projection and makes the intent explicit.
            item_payload["runs"] = current.runs
            item_payload["overrides"] = {
                **dict(item_payload.get("overrides") or {}),
                STORYBOARD_SCENE_ENVELOPE_KEY: scene_envelope,
            }
        if proposal.source is not None and proposal.source.assistant_artifact_id is not None:
            item_overrides = dict(item_payload.get("overrides") or {})
            item_overrides.update(
                {
                    "assistant_artifact_id": proposal.source.assistant_artifact_id,
                    "assistant_revision_id": proposal.source.assistant_revision_id,
                    "assistant_revision_checksum": proposal.source.assistant_revision_checksum,
                }
            )
            item_payload["overrides"] = item_overrides
        scene_envelopes[item_id] = _copy(scene_envelope)
        next_items.append(SequenceItem.model_validate(item_payload))

    removed_ids: list[str] = []
    if options.preserve_unplanned_items:
        for item in existing:
            if item.item_id in mapped_existing_ids:
                continue
            next_items.append(item.model_copy(update={"ordinal": len(next_items) + 1}, deep=True))
            used_ids.add(item.item_id)
    else:
        removed_ids.extend(item.item_id for item in existing if item.item_id in actual_removed_ids)

    provenance = _copy(snapshot.provenance)
    if reviewed_fields_by_item:
        human_edits = _copy(dict(_mapping(provenance.get("human_edits"))))
        for item_id, fields in reviewed_fields_by_item.items():
            if not fields:
                continue
            entry = _copy(dict(_mapping(human_edits.get(item_id))))
            prior = {str(value) for value in entry.get("fields", ()) if isinstance(value, str)}
            entry["fields"] = sorted(prior | fields)
            human_edits[item_id] = entry
            human_ids.add(item_id)
            human_fields.setdefault(item_id, set()).update(fields)
        if human_edits:
            provenance["human_edits"] = human_edits

    planner_envelope = {
        **envelope,
        "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "contractVersion": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "proposal_id": proposal.proposal_id,
        "proposalId": proposal.proposal_id,
        "base_revision": proposal.base_revision,
        "baseRevision": proposal.base_revision,
        "planned_item_ids": list(changed_ids),
        "plannedItemIds": list(changed_ids),
        "removed_item_ids": list(removed_ids),
        "removedItemIds": list(removed_ids),
        "human_edited_item_ids": sorted(human_ids),
        "humanEditedItemIds": sorted(human_ids),
        "proposal_checksum": proposal_digest,
        "checksum": proposal_digest,
        "applied_at": datetime.now(timezone.utc).isoformat(),
        "proposal": {
            "proposal_id": proposal.proposal_id,
            "contract_version": proposal.contract_version,
            "storyboard_id": proposal.storyboard_id,
            "base_revision": proposal.base_revision,
            "requested_scene_count": proposal.requested_scene_count,
            "story_text": proposal.story_text,
            "checksum": proposal_digest,
        },
        "story_text": proposal.story_text,
        "storyText": proposal.story_text,
        "source": proposal.source.model_dump(mode="json", exclude_none=True) if proposal.source is not None else {},
        "context": proposal.context.model_dump(mode="json"),
        "character_resolution": proposal.character_resolution.model_dump(mode="json") if proposal.character_resolution is not None else None,
        "character_proposal": proposal.character_proposal.model_dump(mode="json") if proposal.character_proposal is not None else None,
        "order": [
            {
                "item_id": item_id,
                "ordinal": index + 1,
                "proposal_ordinal": proposal.scenes[index].ordinal,
            }
            for index, (item_id, _scene) in enumerate(zip(scene_envelopes, proposal.scenes, strict=False))
        ],
        "scene_overrides": {
            item_id: {
                "proposal_id": entry.get("proposal_id"),
                "proposal_checksum": entry.get("proposal_checksum"),
                "checksum": entry.get("checksum"),
                "identity": _copy(entry.get("identity", {})),
                "order": _copy(entry.get("order", {})),
                "human_edits": _copy(entry.get("human_edits", {})),
            }
            for item_id, entry in scene_envelopes.items()
        },
    }
    if proposal.source is not None and proposal.source.assistant_artifact_id is not None:
        planner_envelope.update(
            {
                "assistant_artifact_id": proposal.source.assistant_artifact_id,
                "assistant_revision_id": proposal.source.assistant_revision_id,
                "assistant_revision_checksum": proposal.source.assistant_revision_checksum,
            }
        )
    if proposal.source is not None:
        source_payload = proposal.source.model_dump(mode="json", exclude_none=True)
        if source_payload:
            planner_envelope["prompt_source"] = source_payload
    if operation_idempotency_key:
        operations = [entry for entry in envelope.get("applied_operations", ()) if isinstance(entry, Mapping)]
        operations.append(
            {
                "operation_idempotency_key": operation_idempotency_key,
                "proposal_checksum": proposal_digest,
                "proposal_id": proposal.proposal_id,
            }
        )
        planner_envelope["applied_operations"] = operations[-MAX_APPLIED_OPERATIONS:]

    provenance["storyboard_planner"] = planner_envelope
    projected = snapshot.model_copy(
        update={"items": tuple(next_items), "provenance": provenance},
        deep=True,
    )
    return StoryboardPlannerApplyProjection(
        snapshot=projected,
        changed_item_ids=tuple(dict.fromkeys(changed_ids)),
        preserved_human_item_ids=tuple(dict.fromkeys(preserved_ids)),
        removed_item_ids=tuple(removed_ids),
    )


def apply_storyboard_planner_proposal(
    snapshot: SequenceSnapshot | Mapping[str, Any],
    proposal: StoryboardPlannerProposal | Mapping[str, Any],
    *,
    preserve_unplanned_items: bool = True,
    allow_destructive_removal: bool = False,
    force: bool = False,
    operation_idempotency_key: str | None = None,
    canonical_proposal: StoryboardPlannerProposal | Mapping[str, Any] | None = None,
    reviewed_scene_fields: Mapping[Any, Sequence[str]] | None = None,
) -> StoryboardPlannerApplyProjection:
    """Pure, side-effect-free Apply projection used by tests and adapters."""

    current = snapshot if isinstance(snapshot, SequenceSnapshot) else SequenceSnapshot.model_validate(snapshot)
    # Keep base_revision available for the CAS projection itself.  Validation
    # must not reject a replay solely because the aggregate has advanced after
    # the original idempotent Apply was committed.
    validated = validate_storyboard_planner_proposal(proposal, storyboard_id=current.id)
    if operation_idempotency_key is not None:
        operation_idempotency_key = _validate_operation_idempotency_key(operation_idempotency_key)
    return _apply_projection(
        current,
        validated,
        options=StoryboardPlannerApplyOptions(
            preserve_unplanned_items=preserve_unplanned_items,
            allow_destructive_removal=allow_destructive_removal,
            force=force,
        ),
        operation_idempotency_key=operation_idempotency_key,
        canonical_proposal=canonical_proposal,
        reviewed_scene_fields=reviewed_scene_fields,
    )


def mark_storyboard_item_human_edited(
    provenance: Mapping[str, Any] | None,
    item_id: str,
    *,
    fields: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Add an explicit human authority marker without replacing namespaces."""

    if not _SEQUENCE_ITEM_ID_RE.fullmatch(str(item_id)):
        raise StoryboardPlannerValidationError("human edit item_id is invalid")
    result = _copy(dict(provenance or {}))
    entries = result.setdefault("human_edits", {})
    if not isinstance(entries, dict):
        entries = {}
        result["human_edits"] = entries
    entry = entries.get(item_id)
    if not isinstance(entry, dict):
        entry = {}
    field_values = {str(value) for value in (fields or ()) if isinstance(value, str) and value}
    if field_values:
        prior = {str(value) for value in entry.get("fields", ()) if isinstance(value, str)}
        entry["fields"] = sorted(prior | field_values)
    entries[item_id] = entry
    envelope = _planner_envelope(result)
    values = {str(value) for value in envelope.get("humanEditedItemIds", ()) if isinstance(value, str)}
    values.add(item_id)
    envelope["humanEditedItemIds"] = sorted(values)
    envelope["human_edited_item_ids"] = sorted(values)
    result["storyboard_planner"] = envelope
    return result


class StoryboardPlanner:
    """Provider-agnostic planner facade with a strict output boundary."""

    def __init__(self, provider: StoryboardPlannerProvider | Callable[[StoryboardPlannerRequest], Any] | None = None) -> None:
        self.provider = provider

    def request_for_sequence(
        self,
        sequence: SequenceSnapshot,
        *,
        direction: str,
        scene_count: int,
        context: StoryboardReusableCharacterContext | Mapping[str, Any] | None = None,
        material_selection: StoryboardMaterialSelection | Mapping[str, Any] | None = None,
        image_model_selection_id: str | None = None,
        provider_id: str | None = None,
        model_id: str | None = None,
        external_egress_approved: bool = False,
        operation_idempotency_key: str | None = None,
        character_query: str | None = None,
        character_candidates: Sequence[StoryboardCharacterCandidate | Mapping[str, Any]] = (),
        explicit_character_id: str | None = None,
    ) -> StoryboardPlannerRequest:
        try:
            parsed_material_selection = (
                material_selection
                if isinstance(material_selection, StoryboardMaterialSelection)
                else StoryboardMaterialSelection.model_validate(material_selection)
                if material_selection is not None
                else None
            )
            resolved_context = (
                context
                if isinstance(context, StoryboardReusableCharacterContext)
                else StoryboardReusableCharacterContext.model_validate(context or {})
            )
            return StoryboardPlannerRequest(
                storyboard_id=sequence.id,
                base_revision=sequence.revision,
                direction=direction,
                scene_count=scene_count,
                context=resolved_context if context is not None else planner_context_from_sequence(sequence),
                material_selection=parsed_material_selection,
                character_query=character_query,
                character_candidates=tuple(
                    item if isinstance(item, StoryboardCharacterCandidate) else StoryboardCharacterCandidate.model_validate(item)
                    for item in character_candidates
                ),
                explicit_character_id=explicit_character_id,
                image_model_selection_id=image_model_selection_id or sequence.image_model_selection_id or None,
                provider_id=provider_id,
                model_id=model_id,
                external_egress_approved=external_egress_approved,
                operation_idempotency_key=operation_idempotency_key,
            )
        except StoryboardPlannerValidationError:
            raise
        except Exception as exc:
            raise StoryboardPlannerValidationError(
                "Storyboard planner request is invalid",
                issues=_validation_issues(exc),
            ) from exc

    def _invoke_provider(self, request: StoryboardPlannerRequest) -> Any:
        if self.provider is None:
            error = StoryboardPlannerError("Storyboard Assistant planning is not configured")
            setattr(error, "code", "storyboard_planner_unavailable")
            setattr(error, "retryable", True)
            raise error
        method = getattr(self.provider, "plan_scenes", None) or getattr(self.provider, "planScenes", None)
        if not callable(method) and callable(self.provider):
            method = self.provider
        if callable(method):
            return method(request)

        # The production Assistant store already owns the provider registry,
        # versioned prompt assets, egress policy, and typed output transport.
        # Adapt that existing seam here instead of inventing a Storyboard-only
        # credential/model integration.
        registry = getattr(self.provider, "providers", None)
        assets_loader = getattr(self.provider, "assets", None)
        if registry is None or assets_loader is None:
            raise StoryboardPlannerError("Storyboard planner provider does not expose plan_scenes")
        try:
            from .llm import PromptRequest

            capabilities = registry.capabilities()
            capability = None
            if request.provider_id or request.model_id:
                if not request.provider_id or not request.model_id:
                    raise ValueError("Storyboard Assistant provider and model must be selected together")
                capability = registry.capability_for(request.provider_id, request.model_id)
            else:
                candidates = [
                    row for row in capabilities
                    if getattr(row, "enabled", True)
                    and "image" in tuple(getattr(row, "media", ()) or ())
                    and str(getattr(row, "status", "available")) in {"available", "ready", "configured"}
                ]
                capability = sorted(
                    candidates,
                    key=lambda row: (
                        0 if getattr(row, "provider_kind", "") == "local_openai" else 1,
                        0 if getattr(row, "default", False) else 1,
                        str(getattr(row, "provider_id", "")),
                        str(getattr(row, "model_id", "")),
                    ),
                )[0] if candidates else None
            if capability is None:
                raise ValueError("Storyboard Assistant provider/model is unavailable")
            request_payload = {
                "schema_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
                "storyboard_id": request.storyboard_id,
                "base_revision": request.base_revision,
                "direction": request.direction,
                "scene_count": request.scene_count,
                "reusable_context": request.context.model_dump(mode="json"),
                "material_selection": (
                    request.material_selection.model_dump(mode="json")
                    if request.material_selection is not None
                    else None
                ),
                "scene_fields": [
                    "ordinal", "title", "description", "dynamic_tags", "pose_action",
                    *(["uses_drawn_pose"] if request.material_selection is not None and request.material_selection.pose is not None else []),
                    "expression", "composition_camera", "environment_background",
                    "clothing_reinforcement", "negative_delta", "speaker", "dialogue", "placement",
                ],
                "constraints": {
                    "exact_scene_count": True,
                    "scene_delta_only": True,
                    "do_not_copy_reusable_context": True,
                    "appearance_continuity_in_context": True,
                    "story_text_field": "story_text",
                },
            }
            if request.character_query:
                request_payload["character_query"] = request.character_query
            if request.character_candidates:
                request_payload["character_candidates"] = [
                    candidate.model_dump(mode="json")
                    for candidate in request.character_candidates
                ]
            if request.explicit_character_id:
                request_payload["explicit_character_id"] = request.explicit_character_id
            if request.character_query or request.character_candidates or request.explicit_character_id:
                request_payload["character_resolution_contract"] = {
                    "explicit_selection_wins": True,
                    "same_scope_only": True,
                    "ambiguous_requires_choice": True,
                    "missing_requires_proposal": True,
                }
            encoded = json.dumps(request_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            idempotency = "storyboard-plan-" + hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:40]
            prompt_request = PromptRequest(
                media="image",
                purpose="image_prompt",
                request=(
                    "Return only a JSON object with an exact scenes array and story-wide character/outfit "
                    "appearance continuity in context (base_positive, invariant_outfit). "
                    "Each scene must contain only the requested dynamic scene delta; "
                    "keep reusable Character/global material outside the scenes.\n" + encoded
                ),
                provider_id=str(capability.provider_id),
                model_id=str(capability.model_id),
                idempotency_key=idempotency,
            )
            registry.validate_request(prompt_request)
            provider = registry.resolve(capability.provider_id, capability.model_id)
            assets = assets_loader.load("image", purpose="image_prompt")
        except StoryboardPlannerError:
            raise
        except Exception as exc:
            error = StoryboardPlannerError("Storyboard Assistant provider/model is unavailable")
            setattr(error, "code", "storyboard_planner_unavailable")
            setattr(error, "retryable", True)
            raise error from exc

        async def invoke() -> Any:
            try:
                result = provider.generate(prompt_request, assets)
                if inspect.isawaitable(result):
                    result = await result
                if isinstance(result, BaseModel):
                    result = result.model_dump(mode="json")
                if isinstance(result, Mapping):
                    structured = result.get("structured_content")
                    if isinstance(structured, Mapping):
                        result = structured
                    if isinstance(result.get("scenes"), (list, tuple)):
                        return result
                    positive = result.get("positive")
                else:
                    positive = None
                if isinstance(positive, str):
                    parsed = _parse_storyboard_proposal_json(positive)
                    if isinstance(parsed, Mapping):
                        return parsed
                raise ValueError("provider returned no typed storyboard scenes")
            except StoryboardPlannerError:
                raise
            except Exception as exc:
                error = StoryboardPlannerError("Storyboard Assistant provider returned an invalid typed proposal")
                setattr(error, "code", "invalid_storyboard_proposal")
                raise error from exc

        return invoke()

    @staticmethod
    def _attach_provider_source(
        proposal: StoryboardPlannerProposal,
        request: StoryboardPlannerRequest,
    ) -> StoryboardPlannerProposal:
        """Persist the server-selected Assistant/model lineage additively."""

        if proposal.source is not None or not (request.provider_id or request.model_id):
            return proposal
        return proposal.model_copy(
            update={
                "source": StoryboardPlannerSource(
                    provider_id=request.provider_id,
                    model_id=request.model_id,
                )
            }
        )

    def plan(
        self,
        sequence: SequenceSnapshot,
        *,
        direction: str,
        scene_count: int,
        context: StoryboardReusableCharacterContext | Mapping[str, Any] | None = None,
        material_selection: StoryboardMaterialSelection | Mapping[str, Any] | None = None,
        image_model_selection_id: str | None = None,
        provider_id: str | None = None,
        model_id: str | None = None,
        external_egress_approved: bool = False,
        operation_idempotency_key: str | None = None,
        character_query: str | None = None,
        character_candidates: Sequence[StoryboardCharacterCandidate | Mapping[str, Any]] = (),
        explicit_character_id: str | None = None,
    ) -> StoryboardPlannerProposal:
        request = self.request_for_sequence(
            sequence,
            direction=direction,
            scene_count=scene_count,
            context=context,
            material_selection=material_selection,
            image_model_selection_id=image_model_selection_id,
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=external_egress_approved,
            operation_idempotency_key=operation_idempotency_key,
            character_query=character_query,
            character_candidates=character_candidates,
            explicit_character_id=explicit_character_id,
        )
        result = self._invoke_provider(request)
        if inspect.isawaitable(result):
            raise StoryboardPlannerError("async planner provider requires plan_async")
        proposal = validate_storyboard_planner_proposal(
            result,
            storyboard_id=sequence.id,
            scene_count=scene_count,
            base_revision=sequence.revision,
            material_selection=request.material_selection,
        )
        return self._attach_provider_source(proposal, request)

    async def plan_async(
        self,
        sequence: SequenceSnapshot,
        *,
        direction: str,
        scene_count: int,
        context: StoryboardReusableCharacterContext | Mapping[str, Any] | None = None,
        material_selection: StoryboardMaterialSelection | Mapping[str, Any] | None = None,
        image_model_selection_id: str | None = None,
        provider_id: str | None = None,
        model_id: str | None = None,
        external_egress_approved: bool = False,
        operation_idempotency_key: str | None = None,
        character_query: str | None = None,
        character_candidates: Sequence[StoryboardCharacterCandidate | Mapping[str, Any]] = (),
        explicit_character_id: str | None = None,
    ) -> StoryboardPlannerProposal:
        request = self.request_for_sequence(
            sequence,
            direction=direction,
            scene_count=scene_count,
            context=context,
            material_selection=material_selection,
            image_model_selection_id=image_model_selection_id,
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=external_egress_approved,
            operation_idempotency_key=operation_idempotency_key,
            character_query=character_query,
            character_candidates=character_candidates,
            explicit_character_id=explicit_character_id,
        )
        result = self._invoke_provider(request)
        if inspect.isawaitable(result):
            result = await result
        proposal = validate_storyboard_planner_proposal(
            result,
            storyboard_id=sequence.id,
            scene_count=scene_count,
            base_revision=sequence.revision,
            material_selection=request.material_selection,
        )
        return self._attach_provider_source(proposal, request)


def apply_storyboard_proposal_to_service(
    service: SequenceService,
    sequence_id: str,
    proposal: StoryboardPlannerProposal | Mapping[str, Any],
    *,
    revision: int | None = None,
    operation_idempotency_key: str | None = None,
    preserve_unplanned_items: bool = True,
    allow_destructive_removal: bool = False,
    force: bool = False,
    canonical_proposal: StoryboardPlannerProposal | Mapping[str, Any] | None = None,
    reviewed_scene_fields: Mapping[Any, Sequence[str]] | None = None,
    character_update: Mapping[str, Any] | None = None,
) -> SequenceSnapshot:
    """Apply through SequenceService's existing CAS/update boundary."""

    current = service.get(sequence_id)
    if current is None:
        raise StoryboardPlannerError("Sequence not found")
    validated = validate_storyboard_planner_proposal(proposal, storyboard_id=sequence_id)
    if revision is not None and int(revision) != current.revision:
        if operation_idempotency_key:
            receipt = _operation_receipt(_planner_envelope(current.provenance), operation_idempotency_key)
            if receipt is not None and str(receipt.get("proposal_checksum") or "") == storyboard_proposal_checksum(validated):
                return current
        error = SequenceConflict("sequence changed; reload before saving")
        setattr(error, "code", "sequence_revision_conflict")
        raise error
    if operation_idempotency_key is not None:
        operation_idempotency_key = _validate_operation_idempotency_key(operation_idempotency_key)
    projection = _apply_projection(
        current,
        validated,
        options=StoryboardPlannerApplyOptions(
            preserve_unplanned_items=preserve_unplanned_items,
            allow_destructive_removal=allow_destructive_removal,
            force=force,
        ),
        operation_idempotency_key=operation_idempotency_key,
        canonical_proposal=canonical_proposal,
        reviewed_scene_fields=reviewed_scene_fields,
    )
    if projection.replayed:
        return current
    update_payload: dict[str, Any] = {
        "revision": current.revision,
        "items": [item.model_dump(mode="python") for item in projection.snapshot.items],
        "provenance": projection.snapshot.provenance,
        "_storyboard_update_origin": "planner",
    }
    if isinstance(character_update, Mapping):
        if "character" in character_update:
            update_payload["character"] = _copy(character_update["character"])
        if "character_id" in character_update:
            update_payload["character_id"] = (
                str(character_update["character_id"])
                if character_update["character_id"] is not None
                else None
            )
    return service.update(sequence_id, update_payload)


async def apply_storyboard_proposal_to_service_async(service: Any, sequence_id: str, proposal: Any, **kwargs: Any) -> Any:
    """Async counterpart used by scope-bound persistence adapters."""

    current = service.get(sequence_id)
    if inspect.isawaitable(current):
        current = await current
    if current is None:
        raise StoryboardPlannerError("Sequence not found")
    revision = kwargs.get("revision")
    validated = validate_storyboard_planner_proposal(proposal, storyboard_id=sequence_id)
    if revision is not None and int(revision) != current.revision:
        key_value = kwargs.get("operation_idempotency_key")
        if key_value:
            receipt = _operation_receipt(_planner_envelope(current.provenance), str(key_value))
            if receipt is not None and str(receipt.get("proposal_checksum") or "") == storyboard_proposal_checksum(validated):
                return current
        error = SequenceConflict("sequence changed; reload before saving")
        setattr(error, "code", "sequence_revision_conflict")
        raise error
    key = kwargs.get("operation_idempotency_key")
    if key is not None:
        key = _validate_operation_idempotency_key(key)
    projection = _apply_projection(
        current,
        validated,
        options=StoryboardPlannerApplyOptions(
            preserve_unplanned_items=bool(kwargs.get("preserve_unplanned_items", True)),
            allow_destructive_removal=bool(kwargs.get("allow_destructive_removal", False)),
            force=bool(kwargs.get("force", False)),
        ),
        operation_idempotency_key=key,
        canonical_proposal=kwargs.get("canonical_proposal", kwargs.get("_canonical_proposal")),
        reviewed_scene_fields=kwargs.get("reviewed_scene_fields", kwargs.get("_reviewed_scene_fields")),
    )
    if projection.replayed:
        return current
    update_payload: dict[str, Any] = {
        "revision": current.revision,
        "items": [item.model_dump(mode="python") for item in projection.snapshot.items],
        "provenance": projection.snapshot.provenance,
        "_storyboard_update_origin": "planner",
    }
    character_update = kwargs.get("character_update")
    if isinstance(character_update, Mapping):
        if "character" in character_update:
            update_payload["character"] = _copy(character_update["character"])
        if "character_id" in character_update:
            update_payload["character_id"] = (
                str(character_update["character_id"])
                if character_update["character_id"] is not None
                else None
            )
    update = service.update(sequence_id, update_payload)
    return await update if inspect.isawaitable(update) else update


def _value(value: Any, *names: str, default: Any = None) -> Any:
    source = _mapping(value)
    for name in names:
        if name in source:
            return source[name]
        try:
            found = getattr(value, name)
        except AttributeError:
            continue
        if found is not None:
            return found
    return default


def _atom_text(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    source = _mapping(value)
    return str(
        _value(
            source,
            "text",
            "rendered_text",
            "renderedText",
            "prompt",
            "tag",
            "tag_id",
            "tagId",
            default="",
        )
        or ""
    ).strip()


def _frame_parts(frame: Any, *, frame_index: int) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Extract only frame-local atoms from a saved compiled frame.

    A flat combination prompt is intentionally not used as a fallback: it may
    contain shared Character/Outfit identity and cannot be safely separated.
    """

    source = _mapping(frame)
    positives: list[str] = []
    negatives: list[str] = []

    def add(target: list[str], raw: Any) -> None:
        values = raw if isinstance(raw, (list, tuple)) else (raw,)
        for item in values:
            text = _atom_text(item)
            if text and text not in target:
                target.append(text)

    add(positives, _value(source, "common_positive_atoms", default=()))
    add(positives, _value(source, "common_positive_prompt", default=""))
    add(negatives, _value(source, "common_negative_atoms", default=()))
    add(negatives, _value(source, "common_negative_prompt", default=""))
    slot_overrides = _value(source, "slot_overrides", "slotOverrides", "slots", default=())
    if isinstance(slot_overrides, Mapping):
        slot_overrides = tuple(slot_overrides.values())
    if isinstance(slot_overrides, (list, tuple)):
        for override in slot_overrides:
            override_source = _mapping(override)
            add(positives, _value(override_source, "positive_atoms", "positive_prompt", default=()))
            add(negatives, _value(override_source, "negative_atoms", "negative_prompt", default=()))

    # A valid CompiledPromptFrame may carry the canonical typed sections while
    # leaving the legacy alias fields empty.  Keep the flat Sequence display
    # projection available without making it an execution authority.
    structured = _value(source, "structured", default=None)
    if structured is not None:
        sections: list[Any] = []
        common = _value(structured, "common", default=None)
        if common is not None:
            sections.append(common)
        raw_slots = _value(structured, "slots", default=())
        if isinstance(raw_slots, (list, tuple)):
            sections.extend(raw_slots)
        for section in sections:
            section_source = _mapping(section)
            add(positives, _value(section_source, "positive_atoms", "positiveAtoms", default=()))
            add(negatives, _value(section_source, "negative_atoms", "negativeAtoms", default=()))

    # Some persisted frame provenance stores a structured compiled plan under
    # ``compiled_plan``.  Its atoms carry frame_index, so shared Character and
    # Outfit atoms (frame_index=None) remain outside this Sequence scene.
    compiled = _value(source, "compiled_plan", "compiledPlan", default=None)
    if compiled is not None:
        structured = _value(compiled, "structured", default=None)
        sections = []
        common = _value(structured, "common", default=None)
        if common is not None:
            sections.append(common)
        raw_slots = _value(structured, "slots", default=())
        if isinstance(raw_slots, (list, tuple)):
            sections.extend(raw_slots)
        for section in sections:
            section_source = _mapping(section)
            for atom in _value(section_source, "positive_atoms", "positiveAtoms", default=()) or ():
                atom_source = _mapping(atom)
                if _value(atom_source, "frame_index", "frameIndex", default=None) == frame_index:
                    add(positives, atom)
            for atom in _value(section_source, "negative_atoms", "negativeAtoms", default=()) or ():
                atom_source = _mapping(atom)
                if _value(atom_source, "frame_index", "frameIndex", default=None) == frame_index:
                    add(negatives, atom)
    return tuple(positives), tuple(negatives)


_PROJECTION_FRAME_KEYS = ("frames", "pose_frames", "poseFrames", "frame_provenance", "frameProvenance")
_PROJECTION_PIN_FIELDS = (
    "stage_id",
    "role_id",
    "slot_index",
    "component_id",
    "component_revision_id",
    "component_checksum",
    "namespace_path",
    "label",
    "selection_mode",
    "locked",
    "score",
)


def _projection_frames(value: Any) -> tuple[Any, ...] | None:
    if isinstance(value, Mapping):
        return tuple(value.values())
    if isinstance(value, (list, tuple)):
        return tuple(value)
    return None


def _projection_pin_records(value: Any) -> list[dict[str, Any]]:
    if value in (None, "", (), [], {}):
        return []
    if isinstance(value, Mapping):
        if any(key in value for key in ("component_id", "componentId", "component_revision_id", "componentRevisionId")):
            raw_values = (value,)
        else:
            raw_values = tuple(value.values())
    elif isinstance(value, (list, tuple)):
        raw_values = tuple(value)
    else:
        raise StoryboardPlannerError("saved multi-frame provenance has invalid shared revision pins")
    result: list[dict[str, Any]] = []
    for raw in raw_values:
        source = raw.model_dump(mode="json") if isinstance(raw, BaseModel) else _mapping(raw)
        if not source:
            raise StoryboardPlannerError("saved multi-frame provenance has invalid shared revision pins")
        try:
            canonical = canonical_prompt_program_member_projection(source)
        except (TypeError, ValueError) as exc:
            raise StoryboardPlannerError("saved multi-frame provenance has invalid shared revision pins") from exc
        result.append({key: _copy(canonical[key]) for key in _PROJECTION_PIN_FIELDS if key in canonical})
    return result


def _validated_projection_frames(
    frames: Sequence[Any],
    *,
    require_typed: bool = False,
) -> tuple[CompiledPromptFrame, ...] | None:
    has_typed_shape = require_typed or any(
        isinstance(frame, CompiledPromptFrame)
        or any(key in _mapping(frame) for key in ("compiled_frame", "compiledFrame", "structured"))
        for frame in frames
    )
    if not has_typed_shape:
        return None
    result: list[CompiledPromptFrame] = []
    for raw in frames:
        source = _mapping(raw)
        candidate = next(
            (source[key] for key in ("compiled_frame", "compiledFrame") if key in source),
            raw,
        )
        if not isinstance(candidate, CompiledPromptFrame):
            candidate_source = _mapping(candidate)
            if any(
                key in candidate_source
                for key in ("common_nodes", "common_negative_nodes", "shared_component_pins", "frame_checksum")
            ):
                raise StoryboardPlannerError("saved multi-frame provenance has a non-canonical compiled frame")
            raw_slots = candidate_source.get("slot_overrides", ())
            if isinstance(raw_slots, (list, tuple)) and any(
                any(key in _mapping(slot) for key in ("nodes", "negative_nodes"))
                for slot in raw_slots
            ):
                raise StoryboardPlannerError("saved multi-frame provenance has a non-canonical compiled frame")
            raw_pins = candidate_source.get("shared_revision_pins", ())
            if isinstance(raw_pins, (list, tuple)) and any(
                any(key in _mapping(pin) for key in ("checksum", "componentChecksum"))
                for pin in raw_pins
            ):
                raise StoryboardPlannerError("saved multi-frame provenance has non-canonical component pins")
        try:
            frame = candidate if isinstance(candidate, CompiledPromptFrame) else CompiledPromptFrame.model_validate(candidate)
        except (TypeError, ValueError) as exc:
            raise StoryboardPlannerError("saved multi-frame provenance has an invalid compiled frame") from exc
        result.append(frame)
    if len({frame.frame_id for frame in result}) != len(result):
        raise StoryboardPlannerError("saved multi-frame provenance has duplicate frame IDs")
    if len({frame.frame_index for frame in result}) != len(result):
        raise StoryboardPlannerError("saved multi-frame provenance has duplicate frame indexes")
    if len({frame.source_order for frame in result}) != len(result):
        raise StoryboardPlannerError("saved multi-frame provenance has duplicate source orders")
    return tuple(sorted(result, key=lambda frame: (frame.source_order, frame.frame_index)))


def project_variation_frames_to_sequence_payload(
    saved_plan: Mapping[str, Any] | BaseModel,
    *,
    title: str | None = None,
) -> dict[str, Any]:
    """Project server-saved multi-frame Variation provenance into Sequence.

    The input is expected to be a server-owned compiled plan or frame
    provenance projection.  It must include frame-local structured nodes; a
    flat positive prompt alone is rejected because it could flatten shared
    Character/Outfit identity into every scene.
    """

    source = _mapping(saved_plan)
    compiled_plan_value = _value(source, "compiled_plan_json", "compiledPlanJson", default={})
    if isinstance(compiled_plan_value, str):
        try:
            compiled_plan_value = json.loads(compiled_plan_value)
        except (TypeError, ValueError, json.JSONDecodeError):
            compiled_plan_value = {}
    compiled_plan = dict(_mapping(compiled_plan_value))

    frames: Any = ()
    frames_from_compiled_plan = False
    frames_found = False
    for owner, force_typed in ((compiled_plan, True), (source, False)):
        for key in _PROJECTION_FRAME_KEYS:
            if key in owner:
                frames = owner[key]
                frames_from_compiled_plan = force_typed
                frames_found = True
                break
        if frames_found:
            break
    if not frames_found:
        for owner, force_typed in (
            (_mapping(_value(compiled_plan, "shared_revisions", "sharedRevisions", default={})), True),
            (_mapping(_value(source, "shared_revisions", "sharedRevisions", default={})), False),
        ):
            for key in _PROJECTION_FRAME_KEYS:
                if key in owner:
                    frames = owner[key]
                    frames_from_compiled_plan = force_typed
                    frames_found = True
                    break
            if frames_found:
                break
    frames = _projection_frames(frames)
    if frames is None or len(frames) < 2:
        raise StoryboardPlannerError("a saved multi-frame Pose provenance is required")
    if len(frames) > MAX_SEQUENCE_ITEMS:
        raise StoryboardPlannerError(f"a multi-frame Variation projection may contain at most {MAX_SEQUENCE_ITEMS} frames")
    typed_frames = _validated_projection_frames(frames, require_typed=frames_from_compiled_plan)
    if typed_frames is not None:
        frames = typed_frames

    def source_or_compiled(*names: str, default: Any = None) -> Any:
        value = _value(source, *names, default=None)
        if value not in (None, "", {}, ()):
            return value
        return _value(compiled_plan, *names, default=default)

    shared = _value(source, "shared_context", "sharedContext", "context", "character_context", "characterContext", default=None)
    if not _mapping(shared):
        shared = _value(compiled_plan, "shared_context", "sharedContext", "context", "character_context", "characterContext", default={})
    shared = dict(_mapping(shared))
    character = _value(shared, "character", default=None)
    if not isinstance(character, Mapping):
        character = _value(source, "character", default={})
    character = _copy(dict(_mapping(character)))
    character_id = _value(
        shared,
        "character_id",
        "characterId",
        default=source_or_compiled("character_id", "characterId", default=None),
    )
    image_selection = _value(
        shared,
        "image_model_selection_id",
        "imageModelSelectionId",
        default=source_or_compiled("image_model_selection_id", "imageModelSelectionId", default=None),
    )
    common_presets = _copy(dict(_mapping(_value(shared, "common_presets", "commonPresets", "presets", default={}))))
    common_overrides = _copy(dict(_mapping(_value(shared, "common_overrides", "commonOverrides", "overrides", default={}))))
    variables = _copy(dict(_mapping(_value(shared, "variables", default={}))))
    variable_bindings = _copy(dict(_mapping(_value(shared, "variable_bindings", "variableBindings", "bindings", default={}))))

    variation_provenance: dict[str, Any] = {
        "schema_version": "variation-sequence.v1",
        "preview_id": source_or_compiled("preview_id", "previewId", default=""),
        "combination_id": source_or_compiled("combination_id", "combinationId", default=""),
        "program_id": source_or_compiled("program_id", "programId", default=""),
        "program_revision_id": source_or_compiled("program_revision_id", "programRevisionId", default=""),
        "program_checksum": source_or_compiled("program_checksum", "programChecksum", default=""),
        "prompt_schema_revision_id": source_or_compiled("prompt_schema_revision_id", "promptSchemaRevisionId", default=""),
        "prompt_schema_checksum": source_or_compiled("prompt_schema_checksum", "promptSchemaChecksum", default=""),
        "compiled_plan_checksum": source_or_compiled("compiled_plan_checksum", "compiledPlanChecksum", "plan_checksum", "planChecksum", default=""),
        "renderer_target": source_or_compiled("renderer_target", "rendererTarget", default="plain"),
        "renderer_version": source_or_compiled("renderer_version", "rendererVersion", default="typed-prompt-v1"),
        "shared_revisions": _copy(
            _mapping(
                _value(
                    source,
                    "shared_revisions",
                    "sharedRevisions",
                    default=_value(
                        compiled_plan,
                        "shared_revisions",
                        "sharedRevisions",
                        default=_value(shared, "shared_revisions", "sharedRevisions", default={}),
                    ),
                )
            )
        ),
    }

    common_execution = source_or_compiled(
        "common_execution",
        "commonExecution",
        "common_execution_envelope",
        "commonExecutionEnvelope",
        default=None,
    )
    if isinstance(common_execution, Mapping) and common_execution:
        # Keep the server-compiled base/fragment contribution beside the
        # source-order frames.  Sequence rehydrates this envelope for Run
        # compilation; the flat combination prompt remains display-only.
        variation_provenance["common_execution"] = _copy(dict(common_execution))

    profile_source = _mapping(common_execution)
    if profile_source.get("prompt_profile_rules_enabled") is not True:
        profile_source = _mapping(source) if source_or_compiled("prompt_profile_rules_enabled") is True else {}
        if not profile_source.get("prompt_profile_rules_enabled"):
            profile_source = _mapping(compiled_plan)
    if profile_source.get("prompt_profile_rules_enabled") is True:
        for key in ("prompt_profile_rules_enabled", "prompt_profile_id", "prompt_profile_version"):
            if key in profile_source:
                variation_provenance[key] = _copy(profile_source[key])

    shared_pin_source: Any = None
    for owner in (source, compiled_plan, _mapping(variation_provenance.get("shared_revisions"))):
        candidate = _value(owner, "shared_revision_pins", default=None)
        if candidate not in (None, "", {}, (), []):
            shared_pin_source = candidate
            break
    shared_pin_records = _projection_pin_records(shared_pin_source)
    if not shared_pin_records and typed_frames is not None:
        for typed_frame in typed_frames:
            shared_pin_records = _projection_pin_records(typed_frame.shared_revision_pins)
            if shared_pin_records:
                break
    if shared_pin_records:
        variation_provenance["shared_revision_pins"] = shared_pin_records
    variation_provenance = {key: value for key, value in variation_provenance.items() if value not in (None, "", {}, ())}

    items: list[dict[str, Any]] = []
    frame_receipts: list[dict[str, Any]] = []
    combination_id = str(variation_provenance.get("combination_id") or "variation")
    for index, frame in enumerate(frames):
        typed_frame = typed_frames[index] if typed_frames is not None else None
        frame_source = _mapping(frame)
        frame_index = typed_frame.frame_index if typed_frame is not None else int(_value(frame_source, "frame_index", "frameIndex", default=index) or index)
        frame_id = typed_frame.frame_id if typed_frame is not None else str(_value(frame_source, "frame_id", "frameId", "pose_frame_id", "poseFrameId", default=f"frame-{frame_index + 1}") or f"frame-{frame_index + 1}")
        positive, negative = _frame_parts(frame_source, frame_index=frame_index)
        if not positive:
            raise StoryboardPlannerError("saved multi-frame provenance does not contain frame-local structured content")
        visual_prompt = ", ".join(positive)
        item_id = "sqi_variation_" + hashlib.sha256(f"{combination_id}:{frame_id}".encode("utf-8")).hexdigest()[:32]
        frame_metadata = {
            "frame_id": frame_id,
            "frame_index": frame_index,
            "source_ordinal": index + 1,
            "pose_frame_checksum": (
                typed_frame.pose_frame_checksum
                if typed_frame is not None and typed_frame.pose_frame_checksum
                else _value(frame_source, "pose_frame_checksum", "poseFrameChecksum", default=None)
            ),
            "compiled_plan_checksum": _value(frame_source, "compiled_plan_checksum", "compiledPlanChecksum", default=variation_provenance.get("compiled_plan_checksum")),
            "program_checksum": variation_provenance.get("program_checksum"),
            "prompt_schema_checksum": variation_provenance.get("prompt_schema_checksum"),
        }
        if typed_frame is not None:
            frame_metadata.update(
                {
                    "source_order": typed_frame.source_order,
                    "renderer_target": typed_frame.structured.renderer_target,
                    "renderer_version": typed_frame.structured.renderer_version,
                    "compiled_frame": canonical_compiled_prompt_frame_projection(typed_frame),
                    "shared_revision_pins": _projection_pin_records(typed_frame.shared_revision_pins) or shared_pin_records,
                }
            )
        if variation_provenance.get("prompt_profile_rules_enabled") is True:
            for key in ("prompt_profile_rules_enabled", "prompt_profile_id", "prompt_profile_version"):
                if key in variation_provenance:
                    frame_metadata[key] = _copy(variation_provenance[key])
        frame_metadata = {key: value for key, value in frame_metadata.items() if value not in (None, "")}
        frame_receipts.append(frame_metadata)
        items.append(
            {
                "item_id": item_id,
                "title": str(_value(frame_source, "title", default=f"Frame {index + 1}"))[:120],
                "description": str(_value(frame_source, "description", default=f"Variation frame {index + 1}"))[:1_200],
                "visual_prompt": visual_prompt[:100_000],
                "negative_prompt": ", ".join(negative)[:100_000],
                "dialogue": str(_value(frame_source, "dialogue", default=""))[:2_000],
                "placement": str(_value(frame_source, "placement", default="bottom"))[:32],
                "presets": {},
                "overrides": {"variation_frame_provenance": frame_metadata},
                "variable_bindings": {},
                "bindings": {},
                "runs": (),
            }
        )
    variation_provenance["frames"] = frame_receipts
    return {
        "title": _text(title or f"Variation · {len(items)} frames", "title", 120),
        "summary": "Sequence projected from saved multi-frame Variation provenance",
        "scenario_id": None,
        "character_id": character_id,
        "character": character,
        "image_model_selection_id": image_selection or "",
        "common_presets": common_presets,
        "common_overrides": common_overrides,
        "variables": variables,
        "variable_bindings": variable_bindings,
        "provenance": {"variation": variation_provenance},
        "items": items,
    }


# Compatibility names used by the HTTP facade.  The canonical public models
# remain the ``storyboard-planner.v1`` contract above.
MAX_STORYBOARD_PLAN_SCENES = STORYBOARD_PLANNER_MAX_SCENES
StoryboardPlanProposal = StoryboardPlannerProposal
StoryboardPlanValidationError = StoryboardPlannerValidationError
StoryboardPlanConflict = StoryboardHistoryConflict


class StoryboardPlanNotFound(StoryboardPlannerError):
    """A proposal is unavailable in the current planner scope."""


class StoryboardPlannerUnavailable(StoryboardPlannerError):
    """The server-owned Assistant provider is unavailable."""


class StoryboardPlanCancelled(StoryboardPlannerError):
    """Planning was cancelled before a proposal was committed."""


__all__ = [
    "MAX_CLOTHING_REGIONS",
    "MAX_CONTEXT_REFS",
    "MAX_SCENE_TAGS",
    "STORYBOARD_PLANNER_CONTRACT_VERSION",
    "STORYBOARD_PLANNER_MAX_SCENES",
    "MAX_STORYBOARD_PLAN_SCENES",
    "MAX_STORY_TEXT_LENGTH",
    "StoryboardClothingReinforcement",
    "StoryboardHistoryConflict",
    "StoryboardPlanner",
    "StoryboardPlannerApplyOptions",
    "StoryboardPlannerApplyProjection",
    "StoryboardPlannerError",
    "StoryboardPlannerProposal",
    "StoryboardPlannerRequest",
    "PromptStoreStoryboardProvider",
    "StoryboardPlannerSource",
    "StoryboardPlannerValidationError",
    "StoryboardPlanValidationError",
    "StoryboardPlanConflict",
    "StoryboardPlanNotFound",
    "StoryboardPlannerUnavailable",
    "StoryboardPlanCancelled",
    "StoryboardCharacterCandidate",
    "StoryboardCharacterProposal",
    "StoryboardCharacterResolution",
    "StoryboardMaterialSelection",
    "StoryboardMaterialSelectionValue",
    "StoryboardPoseMaterialSelectionValue",
    "validate_drawn_pose_flags",
    "StoryboardPromptComponentRef",
    "StoryboardProposal",
    "StoryboardReusableCharacterContext",
    "StoryboardSceneDelta",
    "StoryboardScenePlan",
    "StoryboardSceneProposal",
    "apply_storyboard_planner_proposal",
    "apply_storyboard_proposal_to_service",
    "apply_storyboard_proposal_to_service_async",
    "compile_storyboard_scene",
    "mark_storyboard_item_human_edited",
    "planner_context_from_character",
    "planner_context_from_material_selection",
    "planner_context_from_sequence",
    "project_variation_frames_to_sequence_payload",
    "storyboard_proposal_checksum",
    "validate_storyboard_planner_proposal",
]
