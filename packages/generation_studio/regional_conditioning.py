"""Server-owned regional conditioning for the local SDXL image graph.

The normal image prompt remains the full-canvas conditioning.  Character
prompts are added once each as bounded regional conditionings.  This module keeps
the geometry and strength policy separate from the workflow binder so the
worker can reuse the same policy without changing Run, seed, model, LoRA, or
prompt ownership contracts.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Literal

from .image_semantics import (
    ImageCharacterPrompt,
    ImageGenerationSemantics,
    default_character_region,
)

LOCAL_REGIONAL_MAX_CHARACTERS = 3
"""Maximum number of local character slots supported by this graph policy."""

DEFAULT_REGIONAL_STRENGTH = 0.7
"""Existing server default strength; this is not a model-author recommendation."""

DEFAULT_HORIZONTAL_OVERLAP = 0.04
"""Existing server default overlap policy."""

MASK_REGIONAL_STRENGTH = 1.25
"""Provisional mask tuning candidate; this is not a model-author recommendation."""

MASK_HORIZONTAL_OVERLAP = 0.0
"""Provisional mask tuning candidate with disjoint slot masks."""

REGIONAL_CONDITIONING_MODES = ("mask", "area")
"""Supported graph strategies, ordered with the full-canvas strategy first."""

REGIONAL_MASK_NODE_CLASSES = frozenset({"ConditioningSetMask", "SolidMask", "MaskComposite"})
"""Bundled ComfyUI node classes required by the full-canvas mask strategy."""

REGIONAL_AREA_NODE_CLASSES = frozenset({"ConditioningSetAreaPercentage", "ConditioningCombine"})
"""Legacy node classes required by the area strategy."""

RegionalConditioningMode = Literal["mask", "area"]


class RegionalConditioningError(ValueError):
    """Raised when a regional graph cannot be built safely."""


@dataclass(frozen=True, slots=True)
class RegionalConditioningSlot:
    """One server-owned regional prompt and its effective canvas box."""

    slot_index: int
    prompt: str
    negative_prompt: str
    x: float
    y: float
    width: float
    height: float
    strength: float

    @property
    def box(self) -> tuple[float, float, float, float]:
        """Return the normalized ``x, y, width, height`` box."""

        return self.x, self.y, self.width, self.height


@dataclass(frozen=True, slots=True)
class RegionalConditioningPlan:
    """Deterministic regional conditioning plan for one image request."""

    slots: tuple[RegionalConditioningSlot, ...]
    strength: float
    horizontal_overlap: float


def _finite_number(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RegionalConditioningError(f"{name} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise RegionalConditioningError(f"{name} must be a finite number")
    return result


def _pixel_dimension(value: Any, *, name: str) -> int:
    number = _finite_number(value, name=name)
    if number < 1 or number > 16_384 or not number.is_integer():
        raise RegionalConditioningError(f"{name} must be a positive integer within the canvas limit")
    return int(number)


def _validate_options(*, strength: float, horizontal_overlap: float) -> tuple[float, float]:
    normalized_strength = _finite_number(strength, name="regional strength")
    if not 0.0 < normalized_strength <= 2.0:
        raise RegionalConditioningError("regional strength must be greater than 0 and at most 2")
    normalized_overlap = _finite_number(horizontal_overlap, name="regional overlap")
    if not 0.0 <= normalized_overlap <= 0.15:
        raise RegionalConditioningError("regional overlap must be between 0 and 0.15")
    return normalized_strength, normalized_overlap


def _coerce_semantics(value: ImageGenerationSemantics | Mapping[str, Any]) -> ImageGenerationSemantics:
    if isinstance(value, ImageGenerationSemantics):
        return value
    if isinstance(value, Mapping):
        try:
            return ImageGenerationSemantics.model_validate(value)
        except (TypeError, ValueError) as exc:
            raise RegionalConditioningError("image semantics is invalid") from exc
    raise RegionalConditioningError("image semantics is invalid")


def _effective_horizontal_box(
    character: ImageCharacterPrompt,
    *,
    slot_index: int,
    party_size: int,
    previous_center: float | None,
    next_center: float | None,
    horizontal_overlap: float,
) -> tuple[float, float]:
    """Project a possibly overlapping semantic box to one slot's area.

    The semantic region remains the outer support boundary.  Neighbor
    midpoints provide ownership boundaries, with only a small overlap retained
    for continuity.  This prevents a full-width character prompt from being
    applied to another character's canvas area.
    """

    region = character.region or default_character_region(slot_index, party_size)
    raw_left = _finite_number(region.x, name="regional x")
    raw_right = raw_left + _finite_number(region.width, name="regional width")
    center = raw_left + (raw_right - raw_left) / 2.0

    left_boundary = 0.0 if previous_center is None else (previous_center + center) / 2.0
    right_boundary = 1.0 if next_center is None else (center + next_center) / 2.0

    nearest_distance = min(
        (center - previous_center) if previous_center is not None else math.inf,
        (next_center - center) if next_center is not None else math.inf,
    )
    local_overlap = (
        min(horizontal_overlap, nearest_distance * 0.25)
        if math.isfinite(nearest_distance)
        else 0.0
    )

    left = max(raw_left, left_boundary - local_overlap)
    right = min(raw_right, right_boundary + local_overlap)
    if right <= left:
        raise RegionalConditioningError("regional boxes do not leave a positive slot area")
    return round(left, 6), round(right, 6)


def build_regional_conditioning_plan(
    semantics: ImageGenerationSemantics | Mapping[str, Any],
    *,
    strength: float = DEFAULT_REGIONAL_STRENGTH,
    horizontal_overlap: float = DEFAULT_HORIZONTAL_OVERLAP,
) -> RegionalConditioningPlan:
    """Build the bounded local regional conditioning plan.

    The global positive and negative prompt are intentionally not copied into
    slot prompts.  They remain the caller's base conditioning references and
    are combined once with the slot areas by
    :func:`apply_local_regional_conditioning`.
    """

    normalized_strength, normalized_overlap = _validate_options(
        strength=strength,
        horizontal_overlap=horizontal_overlap,
    )
    image_semantics = _coerce_semantics(semantics)
    characters = tuple(image_semantics.characters)
    if len(characters) > LOCAL_REGIONAL_MAX_CHARACTERS:
        raise RegionalConditioningError(
            f"local regional conditioning supports up to {LOCAL_REGIONAL_MAX_CHARACTERS} characters"
        )
    if not characters:
        return RegionalConditioningPlan((), normalized_strength, normalized_overlap)

    # Local SDXL consumes the explicit normalized region when present.  The
    # provider-neutral point is retained for providers such as NovelAI and is
    # not allowed to silently override the local region geometry.
    centers: list[float] = []
    for slot_index, character in enumerate(characters):
        region = character.region or default_character_region(slot_index, len(characters))
        left = _finite_number(region.x, name="regional x")
        width = _finite_number(region.width, name="regional width")
        centers.append(left + width / 2.0)
    if any(current <= previous for previous, current in pairwise(centers)):
        raise RegionalConditioningError("regional character boxes must be ordered from left to right")

    slots: list[RegionalConditioningSlot] = []
    for slot_index, character in enumerate(characters):
        region = character.region or default_character_region(slot_index, len(characters))
        x_left, x_right = _effective_horizontal_box(
            character,
            slot_index=slot_index,
            party_size=len(characters),
            previous_center=centers[slot_index - 1] if slot_index else None,
            next_center=centers[slot_index + 1] if slot_index + 1 < len(characters) else None,
            horizontal_overlap=normalized_overlap,
        )
        y = _finite_number(region.y, name="regional y")
        height = _finite_number(region.height, name="regional height")
        negative_prompt = character.negative_prompt
        if not isinstance(negative_prompt, str):
            raise RegionalConditioningError("regional negative prompt is invalid")
        slots.append(
            RegionalConditioningSlot(
                slot_index=slot_index,
                prompt=character.prompt,
                negative_prompt=negative_prompt if negative_prompt.strip() else "",
                x=x_left,
                y=round(y, 6),
                width=round(x_right - x_left, 6),
                height=round(height, 6),
                strength=normalized_strength,
            )
        )
    return RegionalConditioningPlan(tuple(slots), normalized_strength, normalized_overlap)


def _node_ref(value: Sequence[Any], *, name: str, graph: Mapping[str, Any]) -> list[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
        raise RegionalConditioningError(f"{name} reference is invalid")
    node_id = str(value[0])
    if node_id not in graph:
        raise RegionalConditioningError(f"{name} reference points to a missing node")
    return [value[0], value[1]]


def apply_local_regional_conditioning(
    graph: Mapping[str, Any],
    semantics: ImageGenerationSemantics | Mapping[str, Any],
    *,
    base_positive_ref: Sequence[Any] = ("2", 0),
    base_negative_ref: Sequence[Any] = ("3", 0),
    sampler_node_id: str = "5",
    next_node_id: int = 8,
    mode: RegionalConditioningMode = "mask",
    strength: float = DEFAULT_REGIONAL_STRENGTH,
    horizontal_overlap: float = DEFAULT_HORIZONTAL_OVERLAP,
) -> dict[str, Any]:
    """Add server-owned regional nodes to a standard Comfy graph.

    ``mode="mask"`` keeps each slot conditioning on the full latent canvas
    and applies a bounded rectangle mask.  This preserves global composition
    context while avoiding the crop-local behavior of
    ``ConditioningSetAreaPercentage``.  ``mode="area"`` is an explicit
    compatibility fallback for runtimes that expose only the legacy area
    nodes.  The input graph is copied; the caller remains responsible for its
    normal graph/template validation and live capability check.
    """

    if not isinstance(graph, Mapping):
        raise RegionalConditioningError("regional graph must be an object")
    result = copy.deepcopy(dict(graph))
    if mode not in REGIONAL_CONDITIONING_MODES:
        raise RegionalConditioningError(f"unsupported regional conditioning mode: {mode}")
    plan = build_regional_conditioning_plan(
        semantics,
        strength=strength,
        horizontal_overlap=horizontal_overlap,
    )
    if not plan.slots:
        return result

    sampler = result.get(str(sampler_node_id))
    if not isinstance(sampler, Mapping) or not isinstance(sampler.get("inputs"), Mapping):
        raise RegionalConditioningError("regional sampler node is invalid")
    positive_base = _node_ref(base_positive_ref, name="positive", graph=result)
    negative_base = _node_ref(base_negative_ref, name="negative", graph=result)
    if isinstance(next_node_id, bool) or not isinstance(next_node_id, int) or next_node_id < 0:
        raise RegionalConditioningError("regional node start is invalid")

    cursor = next_node_id

    def add_node(class_type: str, inputs: dict[str, Any]) -> str:
        nonlocal cursor
        while str(cursor) in result:
            cursor += 1
        node_id = str(cursor)
        cursor += 1
        result[node_id] = {"class_type": class_type, "inputs": inputs}
        return node_id

    canvas_width: int | None = None
    canvas_height: int | None = None
    blank_mask_id: str | None = None
    if mode == "mask":
        latent_node = result.get("4")
        latent_inputs = latent_node.get("inputs") if isinstance(latent_node, Mapping) else None
        if not isinstance(latent_inputs, Mapping):
            raise RegionalConditioningError("regional mask mode requires the latent size node")
        canvas_width = _pixel_dimension(latent_inputs.get("width"), name="regional canvas width")
        canvas_height = _pixel_dimension(latent_inputs.get("height"), name="regional canvas height")
        blank_mask_id = add_node(
            "SolidMask",
            {"value": 0.0, "width": canvas_width, "height": canvas_height},
        )

    def slot_mask_id(slot: RegionalConditioningSlot) -> str:
        if mode != "mask" or canvas_width is None or canvas_height is None or blank_mask_id is None:
            raise RegionalConditioningError("regional mask state is incomplete")
        x = min(canvas_width - 1, max(0, round(slot.x * canvas_width)))
        y = min(canvas_height - 1, max(0, round(slot.y * canvas_height)))
        width = max(1, round(slot.width * canvas_width))
        height = max(1, round(slot.height * canvas_height))
        width = min(width, canvas_width - x)
        height = min(height, canvas_height - y)
        source_id = add_node(
            "SolidMask",
            {"value": 1.0, "width": width, "height": height},
        )
        return add_node(
            "MaskComposite",
            {
                "destination": [blank_mask_id, 0],
                "source": [source_id, 0],
                "x": x,
                "y": y,
                "operation": "add",
            },
        )

    positive_conditionings: list[str] = []
    negative_conditionings: list[str] = []
    for slot in plan.slots:
        encoder_id = add_node(
            "CLIPTextEncode",
            {"text": slot.prompt, "clip": ["1", 1]},
        )
        if mode == "mask":
            mask_id = slot_mask_id(slot)
            positive_conditioning = add_node(
                "ConditioningSetMask",
                {
                    "conditioning": [encoder_id, 0],
                    "mask": [mask_id, 0],
                    "strength": slot.strength,
                    "set_cond_area": "default",
                },
            )
        else:
            positive_conditioning = add_node(
                "ConditioningSetAreaPercentage",
                {
                    "conditioning": [encoder_id, 0],
                    "width": slot.width,
                    "height": slot.height,
                    "x": slot.x,
                    "y": slot.y,
                    "strength": slot.strength,
                },
            )
        positive_conditionings.append(positive_conditioning)
        if slot.negative_prompt:
            negative_encoder_id = add_node(
                "CLIPTextEncode",
                {"text": slot.negative_prompt, "clip": ["1", 1]},
            )
            if mode == "mask":
                negative_conditioning = add_node(
                    "ConditioningSetMask",
                    {
                        "conditioning": [negative_encoder_id, 0],
                        "mask": [mask_id, 0],
                        "strength": slot.strength,
                        "set_cond_area": "default",
                    },
                )
            else:
                negative_conditioning = add_node(
                    "ConditioningSetAreaPercentage",
                    {
                        "conditioning": [negative_encoder_id, 0],
                        "width": slot.width,
                        "height": slot.height,
                        "x": slot.x,
                        "y": slot.y,
                        "strength": slot.strength,
                    },
                )
            negative_conditionings.append(negative_conditioning)

    positive_current = positive_base
    for area_id in positive_conditionings:
        combine_id = add_node(
            "ConditioningCombine",
            {
                "conditioning_1": positive_current,
                "conditioning_2": [area_id, 0],
            },
        )
        positive_current = [combine_id, 0]

    negative_current = negative_base
    for area_id in negative_conditionings:
        combine_id = add_node(
            "ConditioningCombine",
            {
                "conditioning_1": negative_current,
                "conditioning_2": [area_id, 0],
            },
        )
        negative_current = [combine_id, 0]

    sampler_inputs = result[str(sampler_node_id)]["inputs"]
    sampler_inputs["positive"] = positive_current
    sampler_inputs["negative"] = negative_current
    return result


__all__ = [
    "DEFAULT_HORIZONTAL_OVERLAP",
    "DEFAULT_REGIONAL_STRENGTH",
    "LOCAL_REGIONAL_MAX_CHARACTERS",
    "MASK_HORIZONTAL_OVERLAP",
    "MASK_REGIONAL_STRENGTH",
    "REGIONAL_AREA_NODE_CLASSES",
    "REGIONAL_CONDITIONING_MODES",
    "REGIONAL_MASK_NODE_CLASSES",
    "RegionalConditioningError",
    "RegionalConditioningMode",
    "RegionalConditioningPlan",
    "RegionalConditioningSlot",
    "apply_local_regional_conditioning",
    "build_regional_conditioning_plan",
]
