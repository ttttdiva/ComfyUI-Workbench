"""Server-owned native ComfyUI graph for Qwen-Image-2.1 text-to-image/edit.

This is the pure part only: build and bind the fixed native graph for one
of the four profiles in ``qwen_image21_comfy_profiles``.  It never falls
through to another model or an arbitrary graph, never touches the API,
runner, UI, registry, model downloads, ComfyUI restarts, or generation.
Existing Diffusers/AnyAngle modules are not changed here.

Fixed nodes: 1 UNETLoader, 2 CLIPLoader, 3 VAELoader,
4 TextEncodeQwenImage21, 5 EmptyLatentImage (t2i only), 6 KSampler,
7 VAEDecode, 8 SaveImage.  The LoRA profile adds 9 LoraLoaderModelOnly.
Image-edit adds LoadImage nodes 100, 101, ... in reference order.
"""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Mapping, Sequence
from typing import Any

from .comfy import ComfyCapabilities
from .qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_CLIP_DEVICE,
    QWEN_IMAGE21_COMFY_CLIP_TYPE,
    QWEN_IMAGE21_COMFY_EDIT_OPERATION,
    QWEN_IMAGE21_COMFY_EDIT_RESOLUTION,
    QWEN_IMAGE21_COMFY_MAX_REFERENCES,
    QWEN_IMAGE21_COMFY_SAMPLER,
    QWEN_IMAGE21_COMFY_SCHEDULER,
    QWEN_IMAGE21_COMFY_T2I_OPERATION,
    QwenImage21ComfyProfile,
    qwen_image21_comfy_expected_edit_dimensions,
    qwen_image21_comfy_live_model_name,
    qwen_image21_comfy_missing_components,
    qwen_image21_comfy_required_nodes,
    qwen_image21_comfy_workflow_key,
    resolve_qwen_image21_comfy_profile,
)
from .workflow import WorkflowDefinitionInput, WorkflowRegistry, WorkflowVersionRecord

__all__ = [
    "QWEN_IMAGE21_COMFY_RUNTIME_BINDINGS",
    "QwenImage21ComfyWorkflowError",
    "bind_qwen_image21_comfy_graph",
    "build_qwen_image21_comfy_graph",
    "ensure_builtin_qwen_image21_comfy_workflow",
    "normalize_qwen_image21_comfy_settings",
    "qwen_image21_comfy_missing_components",
    "qwen_image21_comfy_registry_graph",
    "qwen_image21_comfy_runtime_bindings",
    "qwen_image21_comfy_workflow_definition",
    "validate_qwen_image21_comfy_graph",
    "validate_qwen_image21_comfy_semantics",
]

QWEN_IMAGE21_COMFY_FILENAME_PREFIX = "codex_validation/generation_studio_qwen_image21"

QWEN_IMAGE21_COMFY_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    "unet_name": {"node_id": "1", "input": "unet_name"},
    "clip_name": {"node_id": "2", "input": "clip_name"},
    "vae_name": {"node_id": "3", "input": "vae_name"},
    "positive_prompt": {"node_id": "4", "input": "prompt"},
    "negative_prompt": {"node_id": "4", "input": "negative_prompt"},
    "width": {"node_id": "5", "input": "width"},
    "height": {"node_id": "5", "input": "height"},
    "seed": {"node_id": "6", "input": "seed"},
    "steps": {"node_id": "6", "input": "steps"},
    "cfg": {"node_id": "6", "input": "cfg"},
    "sampler_name": {"node_id": "6", "input": "sampler_name"},
    "scheduler": {"node_id": "6", "input": "scheduler"},
    "denoise": {"node_id": "6", "input": "denoise"},
    "lora_name": {"node_id": "9", "input": "lora_name"},
    "lora_strength": {"node_id": "9", "input": "strength_model"},
}

_MODEL_PLACEHOLDERS = {
    "unet_name": "__studio_qwen_image21_unet__",
    "clip_name": "__studio_qwen_image21_clip__",
    "vae_name": "__studio_qwen_image21_vae__",
    "lora_name": "__studio_qwen_image21_lora__",
}

_BASE_SETTINGS_KEYS = frozenset(
    {
        "prompt",
        "positive_prompt",
        "negative_prompt",
        "width",
        "height",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
    }
)
_UNSUPPORTED_SEMANTIC_KEYS = frozenset(
    {
        "inpaint",
        "region",
        "regions",
        "characters",
        "character",
        "vibes",
        "image_to_image",
        "mask",
    }
)
_QWEN_IMAGE21_COMFY_REQUIRED_NODE_INPUTS: Mapping[str, frozenset[str]] = {
    "UNETLoader": frozenset({"unet_name", "weight_dtype"}),
    "CLIPLoader": frozenset({"clip_name", "type", "device"}),
    "VAELoader": frozenset({"vae_name"}),
    "TextEncodeQwenImage21": frozenset({"clip", "prompt", "negative_prompt", "resolution"}),
    "EmptyLatentImage": frozenset({"width", "height", "batch_size"}),
    "KSampler": frozenset(
        {
            "model",
            "positive",
            "negative",
            "latent_image",
            "seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise",
        }
    ),
    "VAEDecode": frozenset({"samples", "vae"}),
    "SaveImage": frozenset({"filename_prefix", "images"}),
    "LoraLoaderModelOnly": frozenset({"model", "lora_name", "strength_model"}),
    "LoadImage": frozenset({"image"}),
}
_QWEN_IMAGE21_COMFY_EDIT_NODE_INPUTS: Mapping[str, frozenset[str]] = {
    "TextEncodeQwenImage21": frozenset({"clip", "prompt", "negative_prompt", "resolution", "vae"}),
}


class QwenImage21ComfyWorkflowError(ValueError):
    """Typed fail-closed error raised before a Qwen Comfy queue submission."""

    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def _selection_value(selection: Any, name: str) -> Any:
    if isinstance(selection, Mapping):
        return selection.get(name)
    return getattr(selection, name, None)


def _live_enum(
    capabilities: ComfyCapabilities, class_name: str, input_name: str
) -> tuple[str, ...]:
    values = (capabilities.node_input_enums or {}).get(class_name, {}).get(input_name, ())
    return tuple(str(item) for item in values)


def _safe_comfy_input_name(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 200
        or ":" in value
        or "\\" in value
        or value.startswith(("/", "\\"))
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(ord(char) < 0x20 or ord(char) == 0x7F for char in value)
    ):
        raise QwenImage21ComfyWorkflowError(
            "Qwen staged reference image name is invalid",
            code="unsupported_reference_mode",
        )
    return value


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def build_qwen_image21_comfy_graph(
    profile: QwenImage21ComfyProfile | str | None = None,
    *,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
    reference_image_names: Sequence[str] = (),
) -> dict[str, Any]:
    """Return one native Qwen-Image-2.1 ComfyUI API graph.

    The template keeps placeholder model names; the binder resolves the live
    enum values.  Text-to-image uses EmptyLatentImage (node 5); image-edit
    uses LoadImage nodes 100, 101, ... and the TextEncode latent output
    (node 4 slot 2) instead.
    """

    if profile is None:
        from .qwen_image21_comfy_profiles import QWEN_IMAGE21_COMFY_NORMAL_PROFILE

        selected = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    elif isinstance(profile, QwenImage21ComfyProfile):
        selected = profile
    else:
        from .qwen_image21_comfy_profiles import QWEN_IMAGE21_COMFY_PROFILES

        resolved = QWEN_IMAGE21_COMFY_PROFILES.get(profile)
        if resolved is None:
            raise QwenImage21ComfyWorkflowError("Qwen-Image-2.1 Comfy profile is invalid")
        selected = resolved
    if operation not in (QWEN_IMAGE21_COMFY_T2I_OPERATION, QWEN_IMAGE21_COMFY_EDIT_OPERATION):
        raise QwenImage21ComfyWorkflowError("Qwen-Image-2.1 Comfy operation is invalid")
    references = tuple(reference_image_names or ())
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION and not references:
        raise QwenImage21ComfyWorkflowError(
            "Qwen image-edit requires at least one reference image",
            code="unsupported_reference_mode",
        )
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION and references:
        raise QwenImage21ComfyWorkflowError(
            "Qwen text-to-image does not accept reference images",
            code="unsupported_reference_mode",
        )
    if len(references) > QWEN_IMAGE21_COMFY_MAX_REFERENCES:
        raise QwenImage21ComfyWorkflowError(
            "Qwen image-edit accepts at most 10 reference images",
            code="qwen_image21_reference_limit",
        )
    graph: dict[str, Any] = {
        "1": _node(
            "UNETLoader",
            unet_name=_MODEL_PLACEHOLDERS["unet_name"],
            weight_dtype="default",
        ),
        "2": _node(
            "CLIPLoader",
            clip_name=_MODEL_PLACEHOLDERS["clip_name"],
            type=QWEN_IMAGE21_COMFY_CLIP_TYPE,
            device=QWEN_IMAGE21_COMFY_CLIP_DEVICE,
        ),
        "3": _node("VAELoader", vae_name=_MODEL_PLACEHOLDERS["vae_name"]),
        "4": _node(
            "TextEncodeQwenImage21",
            clip=["2", 0],
            prompt="",
            negative_prompt="",
            resolution=QWEN_IMAGE21_COMFY_EDIT_RESOLUTION,
        ),
        "6": _node(
            "KSampler",
            seed=0,
            steps=selected.default_steps,
            cfg=selected.default_cfg,
            sampler_name=selected.sampler_name,
            scheduler=selected.scheduler,
            denoise=selected.denoise,
            model=["9", 0] if selected.has_lora else ["1", 0],
            positive=["4", 0],
            negative=["4", 1],
            latent_image=["4", 2] if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION else ["5", 0],
        ),
        "7": _node("VAEDecode", samples=["6", 0], vae=["3", 0]),
        "8": _node(
            "SaveImage",
            filename_prefix=f"{QWEN_IMAGE21_COMFY_FILENAME_PREFIX}/{selected.key}",
            images=["7", 0],
        ),
    }
    if selected.has_lora:
        graph["9"] = _node(
            "LoraLoaderModelOnly",
            model=["1", 0],
            lora_name=_MODEL_PLACEHOLDERS["lora_name"],
            strength_model=selected.lora_strength_default,
        )
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION:
        graph["5"] = _node(
            "EmptyLatentImage",
            width=selected.default_width,
            height=selected.default_height,
            batch_size=1,
        )
        return _ordered(graph, ("1", "2", "3", "4", "5", "6", "7", "8", "9"))
    graph["4"]["inputs"]["vae"] = ["3", 0]
    for index, name in enumerate(references):
        node_id = str(100 + index)
        graph[node_id] = _node("LoadImage", image=name)
        graph["4"]["inputs"][f"images.image_{index + 1}"] = [node_id, 0]
    keys = ("1", "2", "3", "4", "6", "7", "8", "9") + tuple(
        str(100 + index) for index in range(len(references))
    )
    return _ordered(graph, keys)


def _ordered(graph: dict[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    return {key: graph[key] for key in keys if key in graph}


def _expected_node_ids(
    profile: QwenImage21ComfyProfile,
    operation: str,
    reference_count: int,
) -> tuple[str, ...]:
    ids = ["1", "2", "3", "4", "6", "7", "8"]
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION:
        ids.insert(4, "5")
    if profile.has_lora:
        ids.append("9")
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        ids.extend(str(100 + index) for index in range(reference_count))
    return tuple(ids)


def _expected_classes(
    profile: QwenImage21ComfyProfile,
    operation: str,
    reference_count: int,
) -> dict[str, str]:
    classes = {
        "1": "UNETLoader",
        "2": "CLIPLoader",
        "3": "VAELoader",
        "4": "TextEncodeQwenImage21",
        "6": "KSampler",
        "7": "VAEDecode",
        "8": "SaveImage",
    }
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION:
        classes["5"] = "EmptyLatentImage"
    if profile.has_lora:
        classes["9"] = "LoraLoaderModelOnly"
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        for index in range(reference_count):
            classes[str(100 + index)] = "LoadImage"
    return classes


def validate_qwen_image21_comfy_graph(
    graph: Any,
    *,
    profile: QwenImage21ComfyProfile | str | None = None,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
    reference_image_names: Sequence[str] = (),
) -> None:
    """Validate that a graph is exactly the server-owned Qwen template."""

    expected = build_qwen_image21_comfy_graph(
        profile, operation=operation, reference_image_names=reference_image_names
    )
    if not _strict_equal(graph, expected):
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy graph differs from the canonical template"
        )


def _strict_equal(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _strict_equal(left[k], v) for k, v in right.items()
        )
    if isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_strict_equal(a, b) for a, b in zip(left, right))
    return left == right


def qwen_image21_comfy_runtime_bindings(
    profile: QwenImage21ComfyProfile | str, operation: str
) -> dict[str, dict[str, str]]:
    selected = _resolve_canonical_qwen_image21_comfy_profile(profile)
    if operation not in (QWEN_IMAGE21_COMFY_T2I_OPERATION, QWEN_IMAGE21_COMFY_EDIT_OPERATION):
        raise QwenImage21ComfyWorkflowError("invalid operation")
    bindings = copy.deepcopy(QWEN_IMAGE21_COMFY_RUNTIME_BINDINGS)
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        bindings.pop("width")
        bindings.pop("height")
        bindings["reference_image_1"] = {"node_id": "100", "input": "image"}
    if not selected.has_lora:
        bindings.pop("lora_name")
        bindings.pop("lora_strength")
    return bindings


def qwen_image21_comfy_registry_graph(
    profile: QwenImage21ComfyProfile | str, operation: str
) -> dict[str, Any]:
    selected = _resolve_canonical_qwen_image21_comfy_profile(profile)
    refs = (
        ("*studio_qwen_image21_reference_1*.png",)
        if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION
        else ()
    )
    return build_qwen_image21_comfy_graph(selected, operation=operation, reference_image_names=refs)


def _validate_bindings(
    runtime_bindings: Mapping[str, Any] | None, profile: QwenImage21ComfyProfile, operation: str
) -> dict[str, dict[str, str]]:
    expected = qwen_image21_comfy_runtime_bindings(profile, operation)
    if runtime_bindings is not None and not _strict_equal(runtime_bindings, expected):
        raise QwenImage21ComfyWorkflowError("runtime bindings differ from the canonical template")
    return expected


def _reject_unsupported_semantics(semantics: Any) -> None:
    if semantics is None:
        return
    if not isinstance(semantics, Mapping):
        dump = getattr(semantics, "model_dump", None)
        if not callable(dump):
            raise QwenImage21ComfyWorkflowError(
                "invalid semantics", code="unsupported_feature_combination"
            )
        semantics = dump(mode="json")
    if not isinstance(semantics, Mapping) or any(
        bool(value) for key, value in semantics.items() if key != "preserve_character_order"
    ):
        raise QwenImage21ComfyWorkflowError(
            "unsupported semantics", code="unsupported_feature_combination"
        )


def _first_reference_dimensions(reference_dimensions: Any) -> tuple[int, int] | None:
    if reference_dimensions is None:
        return None
    if isinstance(reference_dimensions, Mapping):
        width = reference_dimensions.get("width")
        height = reference_dimensions.get("height")
    elif isinstance(reference_dimensions, Sequence) and not isinstance(
        reference_dimensions, (str, bytes, bytearray)
    ):
        if not reference_dimensions:
            return None
        first = reference_dimensions[0]
        if not isinstance(first, Mapping):
            return None
        width = first.get("width")
        height = first.get("height")
    else:
        return None
    if not _is_int(width) or not _is_int(height) or width <= 0 or height <= 0:
        return None
    return width, height


def _validate_settings(
    settings: Mapping[str, Any] | None,
    profile: QwenImage21ComfyProfile,
    operation: str,
    reference_count: int,
    reference_dimensions: Any,
) -> dict[str, Any]:
    if settings is None:
        settings = {}
    if not isinstance(settings, Mapping):
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy settings are invalid", code="invalid_settings"
        )
    if not profile.has_lora and settings.get("lora_strength", object()) is None:
        settings = {key: value for key, value in settings.items() if key != "lora_strength"}
    allowed = set(_BASE_SETTINGS_KEYS)
    if profile.has_lora:
        allowed.add("lora_strength")
    unknown = set(settings) - allowed
    if unknown:
        if unknown & _UNSUPPORTED_SEMANTIC_KEYS:
            raise QwenImage21ComfyWorkflowError(
                "Qwen-Image-2.1 Comfy graph does not implement the requested semantics",
                code="unsupported_feature_combination",
            )
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy settings contain an unknown key",
            code="unsupported_setting",
        )
    prompt = settings.get("prompt")
    positive_prompt = settings.get("positive_prompt")
    if prompt is not None and not isinstance(prompt, str):
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy prompt is invalid", code="invalid_settings"
        )
    if positive_prompt is not None and not isinstance(positive_prompt, str):
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy positive prompt is invalid", code="invalid_settings"
        )
    if prompt is not None and positive_prompt is not None and prompt != positive_prompt:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy prompt aliases conflict", code="invalid_settings"
        )
    positive = positive_prompt if positive_prompt is not None else (prompt or "")
    negative = settings.get("negative_prompt", "")
    if not isinstance(negative, str):
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy negative prompt is invalid", code="invalid_settings"
        )
    expected_dims: tuple[int, int] | None = None
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        first = _first_reference_dimensions(reference_dimensions)
        if first is None:
            raise QwenImage21ComfyWorkflowError(
                "Qwen image-edit requires the first reference dimensions",
                code="unsupported_reference_mode",
            )
        expected_dims = qwen_image21_comfy_expected_edit_dimensions(*first)
    width = settings.get("width", expected_dims[0] if expected_dims else profile.default_width)
    height = settings.get("height", expected_dims[1] if expected_dims else profile.default_height)
    for value in (width, height):
        if not _is_int(value) or not 256 <= value <= 2048 or value % 32:
            raise QwenImage21ComfyWorkflowError(
                "Qwen-Image-2.1 Comfy dimensions are invalid", code="invalid_settings"
            )
    if expected_dims is not None and (width, height) != expected_dims:
        raise QwenImage21ComfyWorkflowError(
            "Qwen image-edit dimensions do not match the first reference aspect",
            code="edit_dimensions_mismatch",
        )
    seed = settings.get("seed", 0)
    if not _is_int(seed) or not 0 <= seed < 2**64:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy seed is invalid", code="invalid_settings"
        )
    steps = settings.get("steps", profile.default_steps)
    if not _is_int(steps) or not 1 <= steps <= 80:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy steps are invalid", code="invalid_settings"
        )
    cfg = settings.get("cfg", profile.edit_default_cfg if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION else profile.default_cfg)
    if not _is_number(cfg) or not 1 <= cfg <= 10:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy cfg is invalid", code="invalid_settings"
        )
    if negative and cfg <= 1:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 negative prompt requires cfg greater than 1",
            code="qwen_image21_negative_requires_guidance",
        )
    sampler_name = settings.get("sampler_name", profile.sampler_name)
    if sampler_name != QWEN_IMAGE21_COMFY_SAMPLER:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy sampler must be euler", code="invalid_settings"
        )
    scheduler = settings.get("scheduler", profile.scheduler)
    if scheduler != QWEN_IMAGE21_COMFY_SCHEDULER:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy scheduler must be simple", code="invalid_settings"
        )
    denoise = settings.get("denoise", profile.denoise)
    if not _is_number(denoise) or float(denoise) != 1.0:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy denoise must be 1", code="invalid_settings"
        )
    lora_strength = None
    if profile.has_lora:
        lora_strength = settings.get("lora_strength", profile.lora_strength_default)
        if not _is_number(lora_strength) or not 0 <= float(lora_strength) <= 2:
            raise QwenImage21ComfyWorkflowError(
                "Qwen-Image-2.1 Comfy LoRA strength is invalid", code="invalid_settings"
            )
    return {
        "positive_prompt": positive,
        "negative_prompt": negative,
        "width": width,
        "height": height,
        "seed": seed,
        "steps": steps,
        "cfg": cfg,
        "sampler_name": sampler_name,
        "scheduler": scheduler,
        "denoise": denoise,
        "lora_strength": lora_strength,
    }


def _resolve_canonical_qwen_image21_comfy_profile(
    profile: QwenImage21ComfyProfile | str,
) -> QwenImage21ComfyProfile:
    """Return the canonical profile for a key or profile, else fail closed.

    Only one of the four pinned profiles is accepted.  A hand-built profile
    with a canonical key but different fields is not canonical.
    """

    resolved = resolve_qwen_image21_comfy_profile(profile)
    if resolved is None:
        raise QwenImage21ComfyWorkflowError("Qwen-Image-2.1 Comfy profile is invalid")
    return resolved


def normalize_qwen_image21_comfy_settings(
    settings: Mapping[str, Any] | None,
    *,
    profile: QwenImage21ComfyProfile | str,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
    reference_count: int = 0,
    reference_dimensions: Any = None,
) -> dict[str, Any]:
    """Return canonical settings for one profile and operation.

    Public connection point for the API/worker: the same contract
    ``bind_qwen_image21_comfy_graph`` applies, so callers never duplicate
    the settings validator.  Only the four canonical profiles are accepted.
    A ``lora_strength`` of ``None`` is dropped for non-LoRA profiles, so the
    returned settings can be fed back in unchanged (idempotent).
    """

    canonical = _resolve_canonical_qwen_image21_comfy_profile(profile)
    if operation not in (
        QWEN_IMAGE21_COMFY_T2I_OPERATION,
        QWEN_IMAGE21_COMFY_EDIT_OPERATION,
    ):
        raise QwenImage21ComfyWorkflowError("Qwen-Image-2.1 Comfy operation is invalid")
    resolved = _validate_settings(
        settings, canonical, operation, reference_count, reference_dimensions
    )
    if resolved.get("lora_strength") is None:
        resolved.pop("lora_strength", None)
    return resolved


def validate_qwen_image21_comfy_semantics(semantics: Any) -> None:
    """Reject semantics the Qwen Comfy graph does not implement.

    Thin public wrapper over ``_reject_unsupported_semantics``; empty
    (all-falsy) mappings, typed empty semantics, and ``None`` are accepted.
    """

    _reject_unsupported_semantics(semantics)


def bind_qwen_image21_comfy_graph(
    graph: Mapping[str, Any],
    *,
    selection: Any,
    settings: Mapping[str, Any] | None = None,
    capabilities: ComfyCapabilities,
    runtime_bindings: Mapping[str, Any] | None = None,
    reference_image_names: Sequence[str] | None = None,
    reference_dimensions: Any = None,
    semantics: Any = None,
) -> dict[str, Any]:
    """Bind the exact Qwen Comfy selection onto the immutable native graph.

    The input graph and settings are never mutated; a deep copy is bound and
    returned.  The binder never falls through to another model or an
    arbitrary graph.
    """

    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        raise QwenImage21ComfyWorkflowError(
            "ComfyUI capability inventory is unavailable", code="comfy_unavailable"
        )
    profile = resolve_qwen_image21_comfy_profile(selection)
    if profile is None:
        raise QwenImage21ComfyWorkflowError(
            "selected image workflow is not an exact Qwen-Image-2.1 Comfy selection",
            code="workflow_unavailable",
        )
    raw_operation = _selection_value(selection, "operation")
    references = tuple(reference_image_names or ())
    if raw_operation is None:
        operation = (
            QWEN_IMAGE21_COMFY_EDIT_OPERATION if references else QWEN_IMAGE21_COMFY_T2I_OPERATION
        )
    elif raw_operation in (
        QWEN_IMAGE21_COMFY_T2I_OPERATION,
        QWEN_IMAGE21_COMFY_EDIT_OPERATION,
    ):
        operation = raw_operation
    else:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy operation is invalid", code="workflow_unavailable"
        )
    expected_workflow = qwen_image21_comfy_workflow_key(profile, operation)
    workflow = _selection_value(selection, "workflow")
    if workflow is None:
        binding = _selection_value(selection, "workflow_binding")
        if isinstance(binding, Mapping):
            workflow = binding.get("workflow")
    if workflow is not None and workflow != expected_workflow:
        raise QwenImage21ComfyWorkflowError(
            "server-selected profile and workflow key do not match",
            code="workflow_unavailable",
        )
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        if not references:
            raise QwenImage21ComfyWorkflowError(
                "Qwen image-edit requires at least one reference image",
                code="unsupported_reference_mode",
            )
        if len(references) > QWEN_IMAGE21_COMFY_MAX_REFERENCES:
            raise QwenImage21ComfyWorkflowError(
                "Qwen image-edit accepts at most 10 reference images",
                code="qwen_image21_reference_limit",
            )
    elif references:
        raise QwenImage21ComfyWorkflowError(
            "Qwen text-to-image does not accept reference images",
            code="unsupported_reference_mode",
        )
    staged_references = tuple(_safe_comfy_input_name(name) for name in references)
    _reject_unsupported_semantics(semantics)
    if not isinstance(graph, Mapping):
        raise QwenImage21ComfyWorkflowError("Qwen-Image-2.1 Comfy graph is invalid")
    validate_qwen_image21_comfy_graph(
        graph,
        profile=profile,
        operation=operation,
        reference_image_names=(
            ("*studio_qwen_image21_reference_1*.png",)
            if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION
            else ()
        ),
    )
    _validate_bindings(runtime_bindings, profile, operation)
    required_nodes = set(qwen_image21_comfy_required_nodes(profile, operation=operation))
    required_nodes.update({"TextEncodeQwenImage21"})
    missing_nodes = sorted(required_nodes - set(capabilities.node_classes))
    if missing_nodes:
        raise QwenImage21ComfyWorkflowError(
            f"ComfyUI is missing required Qwen-Image-2.1 Comfy node: {missing_nodes[0]}",
            code="required_node_missing",
        )
    profile_missing = qwen_image21_comfy_missing_components(
        capabilities, profile, operation=operation
    )
    if profile_missing:
        missing = profile_missing[0]
        code = "model_missing" if "=" in missing and "." in missing else "required_node_missing"
        if missing == "comfy_unavailable":
            code = "comfy_unavailable"
        if missing.startswith("ambiguous:"):
            code = "workflow_unavailable"
        if missing.startswith("lora="):
            code = "lora_missing"
        if missing.startswith("CLIPLoader.type="):
            code = "required_node_missing"
        raise QwenImage21ComfyWorkflowError(
            f"Qwen-Image-2.1 Comfy profile capability is unavailable: {missing}",
            code=code,
        )
    required_inputs: dict[str, frozenset[str]] = {
        node: inputs for node, inputs in _QWEN_IMAGE21_COMFY_REQUIRED_NODE_INPUTS.items()
    }
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        required_inputs.pop("EmptyLatentImage", None)
        required_inputs["TextEncodeQwenImage21"] = _QWEN_IMAGE21_COMFY_EDIT_NODE_INPUTS[
            "TextEncodeQwenImage21"
        ]
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION:
        required_inputs.pop("LoadImage", None)
    if not profile.has_lora:
        required_inputs.pop("LoraLoaderModelOnly", None)
    schema_missing: list[str] = []
    for node, required in sorted(required_inputs.items()):
        actual = capabilities.node_inputs.get(node, ())
        actual_values = set(actual) if isinstance(actual, (tuple, list, set, frozenset)) else set()
        for field in sorted(required - actual_values):
            schema_missing.append(f"node_input:{node}.{field}")
    if schema_missing:
        raise QwenImage21ComfyWorkflowError(
            f"Qwen-Image-2.1 Comfy native node contract is unavailable: {schema_missing[0]}",
            code="workflow_unavailable",
        )
    clip_types = _live_enum(capabilities, "CLIPLoader", "type")
    if clip_types and QWEN_IMAGE21_COMFY_CLIP_TYPE not in clip_types:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy CLIPLoader type enum does not contain qwen_image",
            code="required_node_missing",
        )
    resolved = _validate_settings(
        settings, profile, operation, len(staged_references), reference_dimensions
    )
    unet_name = qwen_image21_comfy_live_model_name(
        capabilities, profile, node="UNETLoader", field="unet_name"
    )
    clip_name = qwen_image21_comfy_live_model_name(
        capabilities, profile, node="CLIPLoader", field="clip_name"
    )
    vae_name = qwen_image21_comfy_live_model_name(
        capabilities, profile, node="VAELoader", field="vae_name"
    )
    lora_name = None
    if profile.has_lora:
        lora_name = qwen_image21_comfy_live_model_name(
            capabilities, profile, node="LoraLoaderModelOnly", field="lora_name"
        )
    if unet_name is None or clip_name is None or vae_name is None:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy profile model is missing or ambiguous in the live inventory",
            code="model_missing",
        )
    if profile.has_lora and lora_name is None:
        raise QwenImage21ComfyWorkflowError(
            "Qwen-Image-2.1 Comfy LoRA is missing or ambiguous in the live inventory",
            code="lora_missing",
        )
    bound = build_qwen_image21_comfy_graph(
        profile, operation=operation, reference_image_names=staged_references
    )
    bound["1"]["inputs"]["unet_name"] = unet_name
    bound["2"]["inputs"]["clip_name"] = clip_name
    bound["2"]["inputs"]["type"] = QWEN_IMAGE21_COMFY_CLIP_TYPE
    bound["2"]["inputs"]["device"] = QWEN_IMAGE21_COMFY_CLIP_DEVICE
    bound["3"]["inputs"]["vae_name"] = vae_name
    bound["4"]["inputs"]["prompt"] = resolved["positive_prompt"]
    bound["4"]["inputs"]["negative_prompt"] = resolved["negative_prompt"]
    bound["4"]["inputs"]["resolution"] = QWEN_IMAGE21_COMFY_EDIT_RESOLUTION
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION:
        bound["5"]["inputs"]["width"] = resolved["width"]
        bound["5"]["inputs"]["height"] = resolved["height"]
        bound["5"]["inputs"]["batch_size"] = 1
    else:
        for index, name in enumerate(staged_references):
            bound[str(100 + index)]["inputs"]["image"] = name
    bound["6"]["inputs"]["seed"] = resolved["seed"]
    bound["6"]["inputs"]["steps"] = resolved["steps"]
    bound["6"]["inputs"]["cfg"] = resolved["cfg"]
    bound["6"]["inputs"]["sampler_name"] = resolved["sampler_name"]
    bound["6"]["inputs"]["scheduler"] = resolved["scheduler"]
    bound["6"]["inputs"]["denoise"] = resolved["denoise"]
    if profile.has_lora:
        bound["9"]["inputs"]["lora_name"] = lora_name
        bound["9"]["inputs"]["strength_model"] = resolved["lora_strength"]
    bound["8"]["inputs"]["filename_prefix"] = f"{QWEN_IMAGE21_COMFY_FILENAME_PREFIX}/{profile.key}"
    return bound


def qwen_image21_comfy_workflow_definition(
    profile: QwenImage21ComfyProfile | str, operation: str
) -> WorkflowDefinitionInput:
    from .qwen_image21_comfy_profiles import (
        QWEN_IMAGE21_COMFY_CLIP_SHA256,
        QWEN_IMAGE21_COMFY_CLIP_SIZE,
        QWEN_IMAGE21_COMFY_LORA_LICENSE_NOTE,
        QWEN_IMAGE21_COMFY_SOURCE_REPO,
        QWEN_IMAGE21_COMFY_SOURCE_REVISION,
        QWEN_IMAGE21_COMFY_VAE_SHA256,
        QWEN_IMAGE21_COMFY_VAE_SIZE,
    )

    selected = _resolve_canonical_qwen_image21_comfy_profile(profile)
    bindings = qwen_image21_comfy_runtime_bindings(selected, operation)
    description = f"Qwen Image 2.1 {selected.key} {operation}; UNET {selected.unet_repository}@{selected.unet_revision} sha256={selected.unet_sha256} size={selected.unet_size}; CLIP sha256={QWEN_IMAGE21_COMFY_CLIP_SHA256} size={QWEN_IMAGE21_COMFY_CLIP_SIZE}; VAE sha256={QWEN_IMAGE21_COMFY_VAE_SHA256} size={QWEN_IMAGE21_COMFY_VAE_SIZE}; CLIP/VAE source {QWEN_IMAGE21_COMFY_SOURCE_REPO}@{QWEN_IMAGE21_COMFY_SOURCE_REVISION}; license {selected.license}."
    if selected.has_lora:
        description += f" LoRA {selected.lora_repository}@{selected.lora_revision} sha256={selected.lora_sha256} size={selected.lora_size}; {QWEN_IMAGE21_COMFY_LORA_LICENSE_NOTE}"
    return WorkflowDefinitionInput(
        name=f"Generation Studio {selected.key} {operation}",
        description=description,
        input_slots=tuple(bindings),
        output_slots=("image",),
        required_capabilities=tuple(
            sorted(qwen_image21_comfy_required_nodes(selected, operation=operation))
        ),
        runtime_bindings=bindings,
        graph_template=qwen_image21_comfy_registry_graph(selected, operation),
    )


async def ensure_builtin_qwen_image21_comfy_workflow(
    registry: Any = None,
    *,
    profile: QwenImage21ComfyProfile | str,
    operation: str,
    scope: Any = None,
    idempotency_key: str = "builtin-image-qwen-image21-comfy-v1",
) -> WorkflowDefinitionInput | WorkflowVersionRecord | Mapping[str, Any]:
    from .domain import ScopeViolation

    selected = _resolve_canonical_qwen_image21_comfy_profile(profile)
    definition = qwen_image21_comfy_workflow_definition(selected, operation)
    key = f"{idempotency_key}-{selected.key}-{operation}"
    if registry is None:
        return definition
    if isinstance(registry, WorkflowRegistry):
        definition_id = f"wfd_{selected.key}_{operation}"
        versions = registry._definitions.get(definition_id, ())
        return next(
            (item for item in versions if item.definition == definition), None
        ) or registry.register(definition, definition_id=definition_id)
    reader, getter = (
        getattr(registry, "list_definitions", None),
        getattr(registry, "get_version", None),
    )
    if scope is None:
        raise ValueError("scope is required for a durable workflow registry")
    if callable(reader) and callable(getter):
        from .image_workflows import _read_registered_builtin

        try:
            return await _read_registered_builtin(registry, scope, definition)
        except ScopeViolation:
            pass
    if not scope.can_admin():
        raise ScopeViolation("registered Qwen workflow is unavailable")
    create = getattr(registry, "create_definition", None)
    if not callable(create):
        raise TypeError("unsupported workflow registry")
    result = create(scope, definition.model_dump(mode="json"), idempotency_key=key)
    return await result if inspect.isawaitable(result) else result
