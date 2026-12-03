"""Explicit opt-in Impact Pack regional sampler refinement.

This module is deliberately separate from the default ConditioningSetMask
route.  The opt-in path samples the common latent first, then applies the
same model/conditioning/ControlNet contract through Impact's typed regional
sampler before the ordinary Hires/detailer passes.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .comfy import ComfyCapabilities
from .image_semantics import ImageGenerationSemantics
from .regional_conditioning import (
    DEFAULT_REGIONAL_STRENGTH,
    build_regional_conditioning_plan,
)

REGIONAL_REFINE_NODE_CLASSES = frozenset(
    {
        "ToBasicPipe",
        "KSamplerAdvancedProvider",
        "RegionalPrompt",
        "CombineRegionalPrompts",
        "RegionalSamplerAdvanced",
        "SolidMask",
        "MaskComposite",
    }
)

REGIONAL_REFINE_INPUTS: Mapping[str, frozenset[str]] = {
    "ToBasicPipe": frozenset({"model", "clip", "vae", "positive", "negative"}),
    "KSamplerAdvancedProvider": frozenset({"cfg", "sampler_name", "scheduler", "sigma_factor", "basic_pipe"}),
    "RegionalPrompt": frozenset({"mask", "advanced_sampler"}),
    "CombineRegionalPrompts": frozenset({"regional_prompts1"}),
    "RegionalSamplerAdvanced": frozenset(
        {
            "add_noise",
            "noise_seed",
            "steps",
            "start_at_step",
            "end_at_step",
            "overlap_factor",
            "restore_latent",
            "return_with_leftover_noise",
            "latent_image",
            "base_sampler",
            "regional_prompts",
            "additional_mode",
            "additional_sampler",
            "additional_sigma_ratio",
        }
    ),
    "SolidMask": frozenset({"value", "width", "height"}),
    "MaskComposite": frozenset({"destination", "source", "x", "y", "operation"}),
}


class RegionalRefineError(ValueError):
    """Raised when the explicit Impact regional route is unavailable/invalid."""

    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code


def _node_inputs(capabilities: ComfyCapabilities, class_name: str) -> set[str]:
    raw = capabilities.node_inputs.get(class_name, ())
    return {str(value) for value in raw} if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else set()


def _enum_values(capabilities: ComfyCapabilities, class_name: str, input_name: str) -> tuple[str, ...]:
    fields = capabilities.node_input_enums.get(class_name, {})
    raw = fields.get(input_name, ()) if isinstance(fields, Mapping) else ()
    return tuple(str(value) for value in raw) if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) else ()


def _input_metadata(
    capabilities: ComfyCapabilities,
    class_name: str,
    input_name: str,
) -> tuple[Any, bool]:
    """Read optional numeric metadata preserved by a live capability adapter.

    Older capability snapshots expose only node names and combo values.  Keep
    that envelope compatible while honoring min/max/default/enum metadata when
    the adapter provides it.  The latter is intentionally duck-typed here so
    this bounded route does not widen the public capability payload.
    """

    for attribute in ("node_input_specs", "node_input_metadata", "node_input_ranges"):
        raw = getattr(capabilities, attribute, None)
        if not isinstance(raw, Mapping):
            continue
        fields = raw.get(class_name)
        if isinstance(fields, Mapping) and input_name in fields:
            return fields[input_name], True
    return None, False


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if not isinstance(value, (int, float, str)):
        return None
    try:
        candidate = float(value)
    except (TypeError, ValueError):
        return None
    return candidate if math.isfinite(candidate) else None


def _numeric_contract_value(
    capabilities: ComfyCapabilities,
    *,
    class_name: str,
    input_name: str,
    fallback: float,
) -> tuple[float | None, str]:
    """Resolve a fixed numeric input against optional live bounds/choices."""

    raw, present = _input_metadata(capabilities, class_name, input_name)
    if not present:
        # The current public ComfyCapabilities intentionally keeps only the
        # safe node/input contract.  Impact's DISABLE mode ignores this value,
        # and its documented legacy default is zero until richer metadata is
        # supplied by a capability adapter.
        return fallback, ""

    minimum: float | None = None
    maximum: float | None = None
    default: float | None = None
    choices: list[float] = []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)) and len(raw) > 1 and isinstance(raw[1], Mapping):
        raw = raw[1]
    if isinstance(raw, Mapping):
        for key in ("minimum", "min"):
            minimum = _number(raw.get(key))
            if minimum is not None:
                break
        for key in ("maximum", "max"):
            maximum = _number(raw.get(key))
            if maximum is not None:
                break
        for key in ("default", "default_value", "defaultValue"):
            default = _number(raw.get(key))
            if default is not None:
                break
        raw_choices = next(
            (raw.get(key) for key in ("values", "enum", "options", "choices") if key in raw),
            (),
        )
        raw_range = raw.get("range")
        if (minimum is None or maximum is None) and isinstance(raw_range, Sequence) and not isinstance(raw_range, (str, bytes)) and len(raw_range) == 2:
            minimum = minimum if minimum is not None else _number(raw_range[0])
            maximum = maximum if maximum is not None else _number(raw_range[1])
    else:
        raw_choices = raw
    if isinstance(raw_choices, Sequence) and not isinstance(raw_choices, (str, bytes)):
        choices = [candidate for value in raw_choices if (candidate := _number(value)) is not None]

    def valid(candidate: float) -> bool:
        if minimum is not None and candidate < minimum:
            return False
        if maximum is not None and candidate > maximum:
            return False
        return not choices or any(math.isclose(candidate, value, rel_tol=0.0, abs_tol=1e-9) for value in choices)

    candidates = [value for value in (default, _number(fallback), minimum, *choices) if value is not None]
    for candidate in candidates:
        if valid(candidate):
            return candidate, ""
    return None, f"regional_input_invalid:{class_name}.{input_name}"


def _regional_runtime_values(
    capabilities: ComfyCapabilities,
    *,
    sampler_name: str,
    scheduler: str,
) -> tuple[dict[str, Any] | None, str]:
    """Resolve the exact values used by the DISABLE regional branch."""

    if sampler_name not in _enum_values(capabilities, "KSamplerAdvancedProvider", "sampler_name"):
        return None, "sampler_missing"
    if scheduler not in _enum_values(capabilities, "KSamplerAdvancedProvider", "scheduler"):
        return None, "scheduler_missing"
    if "DISABLE" not in _enum_values(capabilities, "RegionalSamplerAdvanced", "additional_mode"):
        return None, "regional_additional_mode_missing"
    if "AUTO" not in _enum_values(capabilities, "RegionalSamplerAdvanced", "additional_sampler"):
        return None, "regional_additional_sampler_missing"
    overlap_factor, reason = _numeric_contract_value(
        capabilities,
        class_name="RegionalSamplerAdvanced",
        input_name="overlap_factor",
        fallback=0.0,
    )
    if overlap_factor is None:
        return None, reason
    additional_sigma_ratio, reason = _numeric_contract_value(
        capabilities,
        class_name="RegionalSamplerAdvanced",
        input_name="additional_sigma_ratio",
        fallback=0.0,
    )
    if additional_sigma_ratio is None:
        return None, reason
    return {
        "overlap_factor": overlap_factor,
        "additional_mode": "DISABLE",
        "additional_sampler": "AUTO",
        "additional_sigma_ratio": additional_sigma_ratio,
    }, ""


def regional_refine_availability(
    capabilities: ComfyCapabilities | None,
    *,
    sampler_name: str,
    scheduler: str,
) -> tuple[bool, str]:
    """Check the exact live Impact contract without installing/guessing nodes."""

    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        return False, "comfy_unavailable"
    classes = set(capabilities.node_classes)
    missing = sorted(REGIONAL_REFINE_NODE_CLASSES - classes)
    if missing:
        return False, f"required_node_missing:{missing[0]}"
    for class_name, required in REGIONAL_REFINE_INPUTS.items():
        if not required.issubset(_node_inputs(capabilities, class_name)):
            return False, f"required_input_missing:{class_name}"
    _values, reason = _regional_runtime_values(
        capabilities,
        sampler_name=sampler_name,
        scheduler=scheduler,
    )
    if _values is None:
        return False, reason
    return True, ""


def _link(value: Any, *, graph: Mapping[str, Any], name: str) -> list[Any]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or not isinstance(value[0], str)
        or not isinstance(value[1], int)
        or value[0] not in graph
    ):
        raise RegionalRefineError(f"regional refine {name} link is invalid", code="workflow_unavailable")
    return [value[0], value[1]]


def _conditioning_text(graph: Mapping[str, Any], reference: list[Any], *, name: str) -> str:
    """Recover text from a server-owned base CLIP conditioning edge."""

    node = graph.get(reference[0])
    inputs = node.get("inputs") if isinstance(node, Mapping) else None
    if isinstance(node, Mapping) and node.get("class_type") == "CLIPTextEncode" and isinstance(inputs, Mapping):
        text = inputs.get("text", "")
        if isinstance(text, str):
            return text
    raise RegionalRefineError(
        f"regional refine {name} must originate at CLIPTextEncode",
        code="workflow_unavailable",
    )


def _join_prompt_text(*parts: str) -> str:
    return ", ".join(part.strip() for part in parts if isinstance(part, str) and part.strip())


def _allocate(graph: dict[str, Any]) -> str:
    numeric = [int(str(key)) for key in graph if str(key).isdigit()]
    node_id = str(max(numeric, default=0) + 1)
    while node_id in graph:
        node_id = str(int(node_id) + 1)
    return node_id


def _add(graph: dict[str, Any], class_name: str, inputs: dict[str, Any]) -> str:
    node_id = _allocate(graph)
    graph[node_id] = {"class_type": class_name, "inputs": inputs}
    return node_id


def _canvas_size(graph: Mapping[str, Any]) -> tuple[int, int]:
    latent = graph.get("4")
    inputs = latent.get("inputs") if isinstance(latent, Mapping) else None
    width = inputs.get("width") if isinstance(inputs, Mapping) else None
    height = inputs.get("height") if isinstance(inputs, Mapping) else None
    if (
        isinstance(width, bool)
        or not isinstance(width, int)
        or isinstance(height, bool)
        or not isinstance(height, int)
        or width < 1
        or height < 1
    ):
        raise RegionalRefineError("regional refine canvas dimensions are unavailable")
    return width, height


def _slot_masks(graph: dict[str, Any], plan: Any) -> list[list[Any]]:
    width, height = _canvas_size(graph)
    blank = _add(graph, "SolidMask", {"value": 0.0, "width": width, "height": height})
    refs: list[list[Any]] = []
    for slot in plan.slots:
        x = min(width - 1, max(0, round(slot.x * width)))
        y = min(height - 1, max(0, round(slot.y * height)))
        slot_width = min(max(1, round(slot.width * width)), width - x)
        slot_height = min(max(1, round(slot.height * height)), height - y)
        source = _add(graph, "SolidMask", {"value": 1.0, "width": slot_width, "height": slot_height})
        composite = _add(
            graph,
            "MaskComposite",
            {
                "destination": [blank, 0],
                "source": [source, 0],
                "x": x,
                "y": y,
                "operation": "add",
            },
        )
        refs.append([composite, 0])
    return refs


def _controlnet_apply(
    graph: dict[str, Any],
    *,
    positive: list[Any],
    negative: list[Any],
    controlnet: Mapping[str, Any],
) -> tuple[list[Any], list[Any]]:
    apply_inputs: dict[str, Any] = {
        "positive": positive,
        "negative": negative,
        "control_net": controlnet["control_net"],
        "image": controlnet["image"],
        "strength": controlnet["strength"],
        "start_percent": controlnet["start_percent"],
        "end_percent": controlnet["end_percent"],
    }
    if "vae" in controlnet:
        apply_inputs["vae"] = controlnet["vae"]
    node_id = _add(graph, "ControlNetApplyAdvanced", apply_inputs)
    return [node_id, 0], [node_id, 1]


def apply_regional_refine(
    graph: Mapping[str, Any],
    semantics: ImageGenerationSemantics,
    *,
    capabilities: ComfyCapabilities,
    model_ref: list[Any],
    clip_ref: list[Any],
    vae_ref: list[Any],
    positive_ref: list[Any],
    negative_ref: list[Any],
    default_negative_ref: list[Any],
    sampler_node_id: str,
    decode_node_id: str,
    sampler_name: str,
    scheduler: str,
    cfg: float,
    steps: int,
    seed: int,
    denoise: float,
    controlnet: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], list[Any]]:
    """Build the explicit Impact regional sampler branch before Hires."""

    if not 2 <= len(semantics.characters) <= 3:
        raise RegionalRefineError("regional refine requires two or three character slots", code="unsupported_feature_combination")
    available, reason = regional_refine_availability(
        capabilities,
        sampler_name=sampler_name,
        scheduler=scheduler,
    )
    if not available:
        raise RegionalRefineError(f"regional refine contract unavailable: {reason}", code="required_node_missing")
    runtime_values, reason = _regional_runtime_values(
        capabilities,
        sampler_name=sampler_name,
        scheduler=scheduler,
    )
    if runtime_values is None:
        raise RegionalRefineError(f"regional refine contract unavailable: {reason}", code="required_node_missing")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise RegionalRefineError("regional refine steps are invalid")
    if isinstance(denoise, bool) or not isinstance(denoise, (int, float)) or not 0.0 < float(denoise) <= 1.0:
        raise RegionalRefineError("regional refine denoise is invalid", code="unsupported_feature_combination")

    result = copy.deepcopy({str(key): value for key, value in graph.items()})
    plan = build_regional_conditioning_plan(semantics, strength=DEFAULT_REGIONAL_STRENGTH, horizontal_overlap=0.0)
    mask_refs = _slot_masks(result, plan)
    global_positive = _link(positive_ref, graph=result, name="global positive")
    global_negative = _link(negative_ref, graph=result, name="global negative")
    common_positive_text = _conditioning_text(result, global_positive, name="global positive")
    common_negative_text = _conditioning_text(result, global_negative, name="global negative")
    flattened_positive_text = _join_prompt_text(
        common_positive_text,
        *(slot.prompt for slot in plan.slots),
    )
    flattened_negative_text = _join_prompt_text(
        common_negative_text,
        *(slot.negative_prompt for slot in plan.slots),
    )

    def encode_or_fallback(text: str, fallback: list[Any]) -> list[Any]:
        if not text:
            return list(fallback)
        encoder_id = _add(result, "CLIPTextEncode", {"text": text, "clip": clip_ref})
        return [encoder_id, 0]

    global_positive_base = encode_or_fallback(flattened_positive_text, global_positive)
    global_negative_base = encode_or_fallback(
        flattened_negative_text,
        global_negative if not default_negative_ref else list(default_negative_ref),
    )

    def basic_pipe(positive: list[Any], negative: list[Any]) -> list[Any]:
        pipe_id = _add(
            result,
            "ToBasicPipe",
            {"model": model_ref, "clip": clip_ref, "vae": vae_ref, "positive": positive, "negative": negative},
        )
        return [pipe_id, 0]

    def advanced_sampler(pipe_ref: list[Any]) -> list[Any]:
        sampler_id = _add(
            result,
            "KSamplerAdvancedProvider",
            {
                "cfg": cfg,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "sigma_factor": 1.0,
                "basic_pipe": pipe_ref,
            },
        )
        return [sampler_id, 0]

    global_positive_ref = global_positive_base
    global_negative_ref = global_negative_base
    if controlnet is not None:
        global_positive_ref, global_negative_ref = _controlnet_apply(
            result,
            positive=global_positive_base,
            negative=global_negative_base,
            controlnet=controlnet,
        )
    result[sampler_node_id]["inputs"]["positive"] = global_positive_ref
    result[sampler_node_id]["inputs"]["negative"] = global_negative_ref
    base_sampler = advanced_sampler(basic_pipe(global_positive_ref, global_negative_ref))

    regional_refs: list[list[Any]] = []
    for slot, mask_ref in zip(plan.slots, mask_refs, strict=True):
        positive_encoder = _add(result, "CLIPTextEncode", {"text": slot.prompt, "clip": clip_ref})
        slot_positive: list[Any] = [positive_encoder, 0]
        slot_negative: list[Any] = (
            [
                _add(
                    result,
                    "CLIPTextEncode",
                    {
                        "text": _join_prompt_text(common_negative_text, slot.negative_prompt),
                        "clip": clip_ref,
                    },
                ),
                0,
            ]
            if slot.negative_prompt
            else list(default_negative_ref)
        )
        if controlnet is not None:
            slot_positive, slot_negative = _controlnet_apply(
                result,
                positive=slot_positive,
                negative=slot_negative,
                controlnet=controlnet,
            )
        slot_sampler = advanced_sampler(basic_pipe(slot_positive, slot_negative))
        prompt_id = _add(result, "RegionalPrompt", {"mask": mask_ref, "advanced_sampler": slot_sampler})
        regional_refs.append([prompt_id, 0])

    regional_prompts = regional_refs[0]
    if len(regional_refs) > 1:
        combine_inputs = {f"regional_prompts{index + 1}": ref for index, ref in enumerate(regional_refs)}
        combine_id = _add(result, "CombineRegionalPrompts", combine_inputs)
        regional_prompts = [combine_id, 0]

    refine_steps = max(1, math.ceil(steps * float(denoise)))
    start_at_step = max(0, steps - refine_steps)
    regional_id = _add(
        result,
        "RegionalSamplerAdvanced",
        {
            "add_noise": True,
            "noise_seed": seed,
            "steps": steps,
            "start_at_step": start_at_step,
            "end_at_step": steps,
            "overlap_factor": runtime_values["overlap_factor"],
            "restore_latent": True,
            "return_with_leftover_noise": False,
            "latent_image": [sampler_node_id, 0],
            "base_sampler": base_sampler,
            "regional_prompts": regional_prompts,
            "additional_mode": runtime_values["additional_mode"],
            "additional_sampler": runtime_values["additional_sampler"],
            "additional_sigma_ratio": runtime_values["additional_sigma_ratio"],
        },
    )
    result[decode_node_id]["inputs"]["samples"] = [regional_id, 0]
    return result, [regional_id, 0]


__all__ = [
    "REGIONAL_REFINE_INPUTS",
    "REGIONAL_REFINE_NODE_CLASSES",
    "RegionalRefineError",
    "apply_regional_refine",
    "regional_refine_availability",
]
