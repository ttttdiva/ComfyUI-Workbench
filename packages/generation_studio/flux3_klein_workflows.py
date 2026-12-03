"""Server-owned native ComfyUI graphs for FLUX.3 Image Klein 5.6B.

The official Klein templates are UI workflows.  The registry stores an
API-format graph made from the native nodes inside those templates, including
the official TextGenerate prompt upsampler.  Studio keeps the upsampler
instruction server-owned and binds only the prompt, switch, settings and
staged reference edges at runtime.
"""

from __future__ import annotations

import copy
import inspect
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .comfy import ComfyCapabilities
from .domain import ScopeViolation
from .flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_MODEL_KEY,
    FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT,
    FLUX3_KLEIN_MAX_REFERENCES,
    FLUX3_KLEIN_SD_MODEL_KEY,
    FLUX3_KLEIN_T2I_SYSTEM_PROMPT,
    FLUX3_KLEIN_WORKFLOW,
    Flux3KleinProfile,
    flux3_klein_live_model_name,
    flux3_klein_live_upsampler_name,
    flux3_klein_missing_components,
    flux3_klein_profile_for_model_key,
    flux3_klein_required_nodes,
    is_flux3_klein_selection,
    resolve_flux3_klein_profile,
)
from .image_catalog import ImageSelectionRequest, ResolvedImageSelection
from .image_region_prompt import build_flux3_klein_region_prompt
from .workflow import WorkflowDefinitionInput, WorkflowRegistry

BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_flux3_klein"
BUILTIN_FLUX3_KLEIN_WORKFLOW_NAME = "Generation Studio FLUX.3 Image Klein 5.6B"
BUILTIN_FLUX3_KLEIN_FILENAME_PREFIX = "codex_validation/generation_studio_flux3_klein"
FLUX3_KLEIN_REFERENCE_INPUT_PREFIX = "images.image"

_DISTILLED = "distilled"
_BASE = "base"
_T2I = "t2i"
_IMAGE_EDIT = "image_edit"
_VARIANTS = frozenset({_DISTILLED, _BASE})
_MODES = frozenset({_T2I, _IMAGE_EDIT})
FLUX3_KLEIN_WORKFLOW_KEYS: dict[str, tuple[str, str]] = {
    FLUX3_KLEIN_WORKFLOW: (_BASE, _T2I),
    "builtin_flux3_klein_distilled_t2i": (_DISTILLED, _T2I),
    "builtin_flux3_klein_distilled_image_edit": (_DISTILLED, _IMAGE_EDIT),
    "builtin_flux3_klein_base_t2i": (_BASE, _T2I),
    "builtin_flux3_klein_base_image_edit": (_BASE, _IMAGE_EDIT),
}

_MODEL_PLACEHOLDERS = {
    "unet_name": "__studio_flux3_klein_unet__",
    "clip_name": "__studio_flux3_klein_clip__",
    "vae_name": "__studio_flux3_klein_vae__",
    "upsampler_name": "__studio_flux3_klein_upsampler__",
}

FLUX3_KLEIN_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    "unet_name": {"node_id": "1", "input": "unet_name"},
    "clip_name": {"node_id": "2", "input": "clip_name"},
    "upsampler_name": {"node_id": "10", "input": "clip_name"},
    "vae_name": {"node_id": "3", "input": "vae_name"},
    "positive_prompt": {"node_id": "13", "input": "value"},
    "negative_prompt": {"node_id": "5", "input": "text"},
    "width": {"node_id": "6", "input": "width"},
    "height": {"node_id": "6", "input": "height"},
    "seed": {"node_id": "7", "input": "seed"},
    "steps": {"node_id": "7", "input": "steps"},
    "cfg": {"node_id": "7", "input": "cfg"},
    "sampler_name": {"node_id": "7", "input": "sampler_name"},
    "scheduler": {"node_id": "7", "input": "scheduler"},
    "denoise": {"node_id": "7", "input": "denoise"},
    "prompt_upsampling_enabled": {"node_id": "14", "input": "switch"},
}

FLUX3_KLEIN_T2I_RUNTIME_BINDINGS = copy.deepcopy(FLUX3_KLEIN_RUNTIME_BINDINGS)
FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS = copy.deepcopy(FLUX3_KLEIN_RUNTIME_BINDINGS)

_FLUX3_KLEIN_ALLOWED_SETTINGS = frozenset(
    {
        "positive_prompt",
        "prompt",
        "positive",
        "negative_prompt",
        "negative",
        "width",
        "height",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
        "prompt_upsampling_enabled",
    }
)
_DYNAMIC_REF_KEY = re.compile(r"^images\.image([0-9]+)$")
_SAFE_INPUT_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_./ -]{0,199}$")


class Flux3KleinWorkflowError(ValueError):
    """Typed fail-closed error raised before a Klein queue submission."""

    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def _profile_for_variant(variant: str) -> Flux3KleinProfile:
    _validate_variant(variant)
    model_key = FLUX3_KLEIN_SD_MODEL_KEY if variant == _DISTILLED else FLUX3_KLEIN_BASE_MODEL_KEY
    profile = flux3_klein_profile_for_model_key(model_key)
    if not isinstance(profile, Flux3KleinProfile):
        raise Flux3KleinWorkflowError("FLUX3 Klein profile is unavailable", code="workflow_unavailable")
    return profile


def _model_graph(*, variant: str, image_edit: bool) -> dict[str, Any]:
    """Build the native API graph shape used by one Klein registry version."""

    profile = _profile_for_variant(variant)
    default_steps = profile.default_steps
    default_cfg = profile.default_cfg
    system_prompt = (
        FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT
        if image_edit
        else FLUX3_KLEIN_T2I_SYSTEM_PROMPT
    )
    repetition_penalty = 1.05 if image_edit or variant == _DISTILLED else 1.0
    graph: dict[str, Any] = {
        "1": _node("UNETLoader", unet_name=_MODEL_PLACEHOLDERS["unet_name"], weight_dtype="default"),
        "2": _node("CLIPLoader", clip_name=_MODEL_PLACEHOLDERS["clip_name"], type="flux3", device="default"),
        "3": _node("VAELoader", vae_name=_MODEL_PLACEHOLDERS["vae_name"]),
        "4": _node("CLIPTextEncode", text=["16", 0], clip=["2", 0]),
        "10": _node(
            "CLIPLoader",
            clip_name=_MODEL_PLACEHOLDERS["upsampler_name"],
            type="flux3",
            device="default",
        ),
        "11": _node("PrimitiveStringMultiline", value=system_prompt),
        "12": _node(
            "TextGenerate",
            clip=["10", 0],
            system_prompt=["11", 0],
            prompt="",
            max_length=3584,
            sampling_mode="on",
            **{
                "sampling_mode.temperature": 1.0,
                "sampling_mode.top_k": 1,
                "sampling_mode.top_p": 0.95,
                "sampling_mode.min_p": 0.0,
                "sampling_mode.repetition_penalty": repetition_penalty,
                "sampling_mode.seed": 0,
                "sampling_mode.presence_penalty": 0.0 if image_edit else 1.5,
            },
            thinking=False,
            use_default_template=True,
            mtp="off",
        ),
        "13": _node("PrimitiveStringMultiline", value=""),
        "14": _node(
            "ComfySwitchNode",
            on_false=["13", 0],
            on_true=["12", 0],
            switch=True,
        ),
        "16": _node(
            "StringConcatenate",
            string_a=["14", 0],
            string_b="",
            delimiter="",
        ),
        # PreviewAny exposes the selected prompt to Comfy history so the
        # worker can record the expanded prompt without storing a raw graph.
        "80": _node("PreviewAny", source=["16", 0]),
        "6": _node("EmptyFlux2LatentImage", width=1024, height=1024, batch_size=1),
        "7": _node(
            "KSampler",
            seed=0,
            steps=default_steps,
            cfg=default_cfg,
            sampler_name="euler",
            scheduler="simple",
            denoise=1.0,
            model=["1", 0],
            positive=["4", 0],
            negative=["5", 0],
            latent_image=["6", 0],
        ),
        "8": _node("VAEDecode", samples=["7", 0], vae=["3", 0]),
        "9": _node("SaveImage", filename_prefix=BUILTIN_FLUX3_KLEIN_FILENAME_PREFIX, images=["8", 0]),
    }
    if not image_edit or variant == _BASE:
        graph["5"] = _node("CLIPTextEncode", text="", clip=["2", 0])
    if image_edit:
        graph["15"] = _node("BatchImagesNode")
        # ReferenceMultiLatent is the native Klein edit bridge.  It appends
        # the same encoded references to positive and negative conditioning.
        # The sampler consumes the explicit EmptyFlux2LatentImage canvas
        # latent so the requested width/height remain authoritative even
        # when the first reference has another aspect ratio.
        negative_ref: list[Any]
        if variant == _DISTILLED:
            graph["32"] = _node("ConditioningZeroOut", conditioning=["4", 0])
            negative_ref = ["32", 0]
        else:
            negative_ref = ["5", 0]
        graph["17"] = _node(
            "ReferenceMultiLatent",
            positive=["4", 0],
            negative=negative_ref,
            vae=["3", 0],
            resolution="resize",
            **{"resolution.megapixels": 1.0},
        )
        graph["7"]["inputs"].update(
            positive=["17", 0],
            negative=["17", 1],
            latent_image=["6", 0],
        )
    return graph


def build_flux3_klein_t2i_graph(*, variant: str = _BASE) -> dict[str, Any]:
    """Return a native direct-prompt Klein text-to-image API graph."""

    _validate_variant(variant)
    graph = _model_graph(variant=variant, image_edit=False)
    # The distilled and base model pins differ, while the node topology is
    # intentionally shared and selected by the server profile.
    return graph


def build_flux3_klein_image_edit_graph(*, variant: str = _BASE) -> dict[str, Any]:
    """Return a native Klein edit graph with ReferenceMultiLatent."""

    _validate_variant(variant)
    return _model_graph(variant=variant, image_edit=True)


def build_flux3_klein_graph(*, variant: str = _BASE, mode: str = _T2I) -> dict[str, Any]:
    """Return one of the two native Klein graph shapes."""

    _validate_variant(variant)
    if mode not in _MODES:
        raise Flux3KleinWorkflowError("FLUX3 Klein workflow mode is invalid")
    if mode == _IMAGE_EDIT:
        return build_flux3_klein_image_edit_graph(variant=variant)
    return build_flux3_klein_t2i_graph(variant=variant)


def _validate_variant(value: Any) -> str:
    if not isinstance(value, str) or value not in _VARIANTS:
        raise Flux3KleinWorkflowError("FLUX3 Klein variant is invalid")
    return value


def _definition_name(variant: str, mode: str) -> str:
    label = "distilled" if variant == _DISTILLED else "base"
    operation = "image edit" if mode == _IMAGE_EDIT else "text-to-image"
    return f"{BUILTIN_FLUX3_KLEIN_WORKFLOW_NAME} / {label} {operation}"


def builtin_flux3_klein_workflow_definition(
    *, variant: str = _BASE, mode: str = _T2I
) -> WorkflowDefinitionInput:
    """Build an immutable Registry definition for one Klein profile."""

    _validate_variant(variant)
    if mode not in _MODES:
        raise Flux3KleinWorkflowError("FLUX3 Klein workflow mode is invalid")
    graph = build_flux3_klein_graph(variant=variant, mode=mode)
    required = {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "PrimitiveStringMultiline",
        "TextGenerate",
        "ComfySwitchNode",
        "StringConcatenate",
        "PreviewAny",
        "EmptyFlux2LatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }
    required.update(flux3_klein_required_nodes(_profile_for_variant(variant)))
    if mode == _IMAGE_EDIT:
        required.update({"ReferenceMultiLatent", "LoadImage", "BatchImagesNode"})
        if variant == _DISTILLED:
            required.add("ConditioningZeroOut")
    input_slots = (
        "positive_prompt",
        *(("negative_prompt",) if not (mode == _IMAGE_EDIT and variant == _DISTILLED) else ()),
        "width",
        "height",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
        "unet_name",
        "clip_name",
        "vae_name",
        "upsampler_name",
        "reference_images",
        "prompt_upsampling_enabled",
    )
    runtime_bindings = copy.deepcopy(
        FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS
        if mode == _IMAGE_EDIT
        else FLUX3_KLEIN_T2I_RUNTIME_BINDINGS
    )
    if mode == _IMAGE_EDIT and variant == _DISTILLED:
        runtime_bindings.pop("negative_prompt", None)
    return WorkflowDefinitionInput(
        name=_definition_name(variant, mode),
        description=(
            "Native FLUX.3 Image Klein 5.6B graph from the official ComfyUI "
            f"{variant} {mode} template; model values are server-bound."
        ),
        input_slots=input_slots,
        output_slots=("image",),
        required_capabilities=tuple(sorted(required)),
        runtime_bindings=runtime_bindings,
        graph_template=graph,
    )


# Concise aliases follow the existing image_workflows naming style.
build_builtin_flux3_klein_graph = build_flux3_klein_graph
build_flux3_klein_t2i = build_flux3_klein_t2i_graph
build_flux3_klein_image_edit = build_flux3_klein_image_edit_graph


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _selection_payload(selection: Any) -> Mapping[str, Any]:
    if isinstance(selection, Mapping):
        return selection
    if isinstance(selection, (ResolvedImageSelection, ImageSelectionRequest)):
        return selection.model_dump(mode="json")
    if hasattr(selection, "model_dump"):
        result = selection.model_dump(mode="json")
        if isinstance(result, Mapping):
            return result
    raise Flux3KleinWorkflowError("typed image selection is required")


def _profile_object(selection: Mapping[str, Any], *, variant: str) -> Any:
    """Resolve the exact catalog-owned server profile or fail closed."""

    profile = resolve_flux3_klein_profile(selection)
    if profile is None:
        raise Flux3KleinWorkflowError("FLUX3 Klein selection/profile identity is invalid", code="model_missing")
    if not isinstance(profile, Flux3KleinProfile) or profile.variant != variant:
        raise Flux3KleinWorkflowError("FLUX3 Klein selection/profile identity is invalid", code="model_missing")
    return profile


def _profile_value(profile: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        value = _field(profile, name, None)
        if value is not None:
            return value
    defaults = _field(profile, "defaults", None)
    if isinstance(defaults, Mapping):
        for name in names:
            if name in defaults:
                return defaults[name]
    return default


def _profile_variant(selection: Mapping[str, Any], graph: Mapping[str, Any], explicit: str | None) -> str:
    profile = resolve_flux3_klein_profile(selection)
    if profile is None:
        raise Flux3KleinWorkflowError("FLUX3 Klein selection/profile identity is invalid", code="model_missing")
    selected = profile.variant
    if explicit is not None and explicit != selected:
        raise Flux3KleinWorkflowError("FLUX3 Klein variant does not match the selected model", code="model_missing")
    binding = selection.get("workflow_binding")
    if isinstance(binding, Mapping):
        for key in ("variant", "profile_variant", "model_variant"):
            value = binding.get(key)
            if isinstance(value, str) and value != selected:
                raise Flux3KleinWorkflowError("FLUX3 Klein binding variant conflicts with selection", code="model_missing")
    del graph
    return selected


def _profile_mode(selection: Mapping[str, Any], graph: Mapping[str, Any], explicit: str | None) -> str:
    binding = selection.get("workflow_binding")
    values = [
        binding.get("mode") if isinstance(binding, Mapping) else None,
        binding.get("operation") if isinstance(binding, Mapping) else None,
        selection.get("mode"),
        selection.get("operation"),
        explicit,
    ]
    for value in values:
        if not isinstance(value, str):
            continue
        normalized = value.casefold().replace("-", "_")
        if normalized in {_IMAGE_EDIT, "edit", "imageedit", "image_edit"}:
            return _IMAGE_EDIT
        if normalized in {_T2I, "text_to_image", "texttoimage", "generate"}:
            return _T2I
    if any(str(node.get("class_type")) == "ReferenceMultiLatent" for node in graph.values() if isinstance(node, Mapping)):
        return _IMAGE_EDIT
    return _T2I


def _workflow_binding_is_klein(selection: Mapping[str, Any]) -> bool:
    binding = selection.get("workflow_binding")
    if not isinstance(binding, Mapping):
        # Direct focused callers may omit the envelope; a Klein model/profile
        # still needs an explicit marker when a normal catalog selection is
        # present, so only the absence of all workflow identity is tolerated.
        return not any(selection.get(key) for key in ("workflow", "workflow_id"))
    workflow = binding.get("workflow")
    return workflow in (None, FLUX3_KLEIN_WORKFLOW)


def _binding_target(raw: Any) -> tuple[str, str]:
    if isinstance(raw, Mapping):
        node_id = raw.get("node_id")
        input_name = raw.get("input", raw.get("input_name", raw.get("field")))
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        node_id, input_name = raw
    else:
        raise Flux3KleinWorkflowError("FLUX3 Klein runtime binding is invalid")
    if not isinstance(node_id, str) or not isinstance(input_name, str) or not node_id or not input_name:
        raise Flux3KleinWorkflowError("FLUX3 Klein runtime binding target is invalid")
    return node_id, input_name


def _validate_template(graph: Mapping[str, Any], *, image_edit: bool, variant: str) -> None:
    expected = set(_model_graph(variant=variant, image_edit=image_edit))
    if not isinstance(graph, Mapping) or {str(key) for key in graph} != expected:
        raise Flux3KleinWorkflowError("FLUX3 Klein graph shape is invalid")
    for node_id, node in graph.items():
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            raise Flux3KleinWorkflowError("FLUX3 Klein graph contains an invalid node")
        if not isinstance(node.get("class_type"), str):
            raise Flux3KleinWorkflowError("FLUX3 Klein graph class is invalid")
    required_classes = {
        "1": "UNETLoader",
        "2": "CLIPLoader",
        "3": "VAELoader",
        "4": "CLIPTextEncode",
        "10": "CLIPLoader",
        "11": "PrimitiveStringMultiline",
        "12": "TextGenerate",
        "13": "PrimitiveStringMultiline",
        "14": "ComfySwitchNode",
        "16": "StringConcatenate",
        "80": "PreviewAny",
        "6": "EmptyFlux2LatentImage",
        "7": "KSampler",
        "8": "VAEDecode",
        "9": "SaveImage",
    }
    if image_edit:
        required_classes.update({"17": "ReferenceMultiLatent"})
        required_classes["15"] = "BatchImagesNode"
        if "5" in graph:
            required_classes["5"] = "CLIPTextEncode"
        else:
            required_classes["32"] = "ConditioningZeroOut"
    else:
        required_classes["5"] = "CLIPTextEncode"
    for node_id, expected_class in required_classes.items():
        if graph[node_id].get("class_type") != expected_class:
            raise Flux3KleinWorkflowError("FLUX3 Klein graph class topology is invalid")
    expected_inputs = {
        "1": {"unet_name", "weight_dtype"},
        "2": {"clip_name", "type", "device"},
        "3": {"vae_name"},
        "4": {"text", "clip"},
        "5": {"text", "clip"},
        "10": {"clip_name", "type", "device"},
        "11": {"value"},
        "12": {
            "clip",
            "system_prompt",
            "prompt",
            "max_length",
            "sampling_mode",
            "sampling_mode.temperature",
            "sampling_mode.top_k",
            "sampling_mode.top_p",
            "sampling_mode.min_p",
            "sampling_mode.repetition_penalty",
            "sampling_mode.seed",
            "sampling_mode.presence_penalty",
            "thinking",
            "use_default_template",
            "mtp",
        },
        "13": {"value"},
        "14": {"on_false", "on_true", "switch"},
        "16": {"string_a", "string_b", "delimiter"},
        "80": {"source"},
        "15": set(),
        "6": {"width", "height", "batch_size"},
        "7": {"seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "model", "positive", "negative", "latent_image"},
        "8": {"samples", "vae"},
        "9": {"filename_prefix", "images"},
        "17": {"positive", "negative", "vae", "resolution", "resolution.megapixels"},
        "32": {"conditioning"},
    }
    for node_id, input_names in expected_inputs.items():
        if node_id in graph and set(graph[node_id]["inputs"]) != input_names:
            raise Flux3KleinWorkflowError("FLUX3 Klein graph input topology is invalid")
    # Server-owned links and output namespace are immutable.  Runtime binding
    # can only replace scalar widget values and add staged LoadImage edges.
    expected_links = {
        "4": {"clip": ["2", 0], "text": ["16", 0]},
        "12": {"clip": ["10", 0], "system_prompt": ["11", 0]},
        "14": {"on_false": ["13", 0], "on_true": ["12", 0]},
        "16": {"string_a": ["14", 0]},
        "80": {"source": ["16", 0]},
        "8": {"samples": ["7", 0], "vae": ["3", 0]},
        "9": {"images": ["8", 0]},
    }
    for node_id, links in expected_links.items():
        inputs = graph[node_id]["inputs"]
        for input_name, expected_link in links.items():
            if inputs.get(input_name) != expected_link:
                raise Flux3KleinWorkflowError("FLUX3 Klein graph link is not server-owned")
    sampler = graph["7"]["inputs"]
    expected_steps = 16 if variant == _DISTILLED else 50
    expected_cfg = 1.0 if variant == _DISTILLED else 3.5
    if sampler.get("steps") != expected_steps or sampler.get("cfg") != expected_cfg:
        raise Flux3KleinWorkflowError("FLUX3 Klein profile defaults are not server-owned")
    expected_sampler = {
        "model": ["1", 0],
        "positive": ["17", 0] if image_edit else ["4", 0],
        "negative": ["17", 1] if image_edit else ["5", 0],
        "latent_image": ["6", 0],
    }
    for key, expected_link in expected_sampler.items():
        if sampler.get(key) != expected_link:
            raise Flux3KleinWorkflowError("FLUX3 Klein sampler link is not server-owned")
    if graph["2"]["inputs"].get("type") != "flux3":
        raise Flux3KleinWorkflowError("FLUX3 Klein CLIPLoader type is not flux3")
    if graph["10"]["inputs"].get("type") != "flux3":
        raise Flux3KleinWorkflowError("FLUX3 Klein prompt upsampler CLIPLoader type is not flux3")
    if graph["14"]["inputs"].get("switch") is not True:
        raise Flux3KleinWorkflowError("FLUX3 Klein prompt upsampler must default ON")
    expected_system_prompt = (
        FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT
        if image_edit
        else FLUX3_KLEIN_T2I_SYSTEM_PROMPT
    )
    if graph["11"]["inputs"].get("value") != expected_system_prompt:
        raise Flux3KleinWorkflowError("FLUX3 Klein TextGenerate system prompt is not official")
    if graph["9"]["inputs"].get("filename_prefix") != BUILTIN_FLUX3_KLEIN_FILENAME_PREFIX:
        raise Flux3KleinWorkflowError("FLUX3 Klein output namespace is not server-owned")
    if image_edit:
        reference = graph["17"]["inputs"]
        if reference.get("positive") != ["4", 0] or reference.get("vae") != ["3", 0]:
            raise Flux3KleinWorkflowError("FLUX3 Klein reference topology is invalid")
        if "negative" not in reference:
            raise Flux3KleinWorkflowError("FLUX3 Klein reference negative conditioning is missing")
        expected_negative = ["5", 0] if "5" in graph else ["32", 0]
        if reference.get("negative") != expected_negative:
            raise Flux3KleinWorkflowError("FLUX3 Klein reference negative topology is invalid")
        if "32" in graph and graph["32"]["inputs"].get("conditioning") != ["4", 0]:
            raise Flux3KleinWorkflowError("FLUX3 Klein zero-conditioning topology is invalid")


def validate_flux3_klein_graph(
    graph: Mapping[str, Any], *, variant: str, mode: str
) -> None:
    """Validate a canonical Klein graph without live capability lookup.

    Execution paths can use this pure check before comparing or binding a
    registry graph.  It verifies only the immutable topology and profile
    variant; model enum availability remains the binder/catalog concern.
    """

    _validate_variant(variant)
    if mode not in _MODES:
        raise Flux3KleinWorkflowError("FLUX3 Klein workflow mode is invalid")
    _validate_template(graph, image_edit=mode == _IMAGE_EDIT, variant=variant)


def _validate_bindings(graph: Mapping[str, Any], image_edit: bool, runtime_bindings: Mapping[str, Any] | None) -> dict[str, tuple[str, str]]:
    expected_names = set(FLUX3_KLEIN_RUNTIME_BINDINGS)
    if not isinstance(runtime_bindings, Mapping):
        runtime_bindings = FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS if image_edit else FLUX3_KLEIN_T2I_RUNTIME_BINDINGS
    # Distilled edit uses native ConditioningZeroOut in place of a textual
    # negative CLIP node; a negative prompt binding is therefore not part of
    # that immutable version's contract.
    if image_edit and "5" not in graph:
        expected_names.discard("negative_prompt")
        runtime_bindings = {key: value for key, value in runtime_bindings.items() if key != "negative_prompt"}
    if set(runtime_bindings) != expected_names:
        raise Flux3KleinWorkflowError("FLUX3 Klein runtime bindings are incomplete or unknown")
    result: dict[str, tuple[str, str]] = {}
    for name, raw in runtime_bindings.items():
        node_id, input_name = _binding_target(raw)
        if node_id not in graph or input_name not in graph[node_id].get("inputs", {}):
            # Keep a compatibility remap for old immutable definitions that
            # used node 6 as a missing edit-size target.
            if image_edit and name in {"width", "height"} and node_id == "6":
                node_id = "44"
            else:
                raise Flux3KleinWorkflowError(f"FLUX3 Klein runtime binding target is not present: {name}")
        result[name] = (node_id, input_name)
    return result


def _number(value: Any, name: str, *, integer: bool = False, minimum: float | None = None, maximum: float | None = None) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise Flux3KleinWorkflowError(f"FLUX3 Klein setting {name} is invalid")
    if integer and not isinstance(value, int):
        raise Flux3KleinWorkflowError(f"FLUX3 Klein setting {name} must be an integer")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise Flux3KleinWorkflowError(f"FLUX3 Klein setting {name} is outside the supported range")
    return value


def _safe_input_name(value: Any) -> str:
    if not isinstance(value, str) or not value or not _SAFE_INPUT_NAME.fullmatch(value):
        raise Flux3KleinWorkflowError("FLUX3 Klein staged image name is invalid", code="unsupported_reference_mode")
    if ".." in value or value.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", value) or any(ord(char) < 0x20 for char in value):
        raise Flux3KleinWorkflowError("FLUX3 Klein staged image name is unsafe", code="unsupported_reference_mode")
    return value


def _normalize_references(reference_image_names: Any, reference_asset_ids: Any = None) -> tuple[list[str], list[str | None]]:
    """Normalize ordered staged names while rejecting dynamic-key ambiguity."""

    if reference_image_names is None:
        return [], []
    names: list[str] = []
    assets: list[str | None] = []
    if isinstance(reference_image_names, Mapping):
        indexed: list[tuple[int, Any]] = []
        for raw_key, value in reference_image_names.items():
            match = _DYNAMIC_REF_KEY.fullmatch(str(raw_key))
            if not match:
                raise Flux3KleinWorkflowError("unknown FLUX3 Klein reference input", code="unsupported_reference_mode")
            indexed.append((int(match.group(1)), value))
        indexed.sort(key=lambda item: item[0])
        expected = list(range(len(indexed)))
        if [item[0] for item in indexed] != expected:
            raise Flux3KleinWorkflowError("FLUX3 Klein reference input order is invalid", code="unsupported_reference_mode")
        names = [item[1] for item in indexed]
    elif isinstance(reference_image_names, Sequence) and not isinstance(reference_image_names, (str, bytes, bytearray)):
        for value in reference_image_names:
            if isinstance(value, Mapping):
                name = value.get("image_name", value.get("name"))
                assets.append(value.get("asset_id"))
            else:
                name = value
            names.append(name)
    else:
        raise Flux3KleinWorkflowError("FLUX3 Klein references must be an ordered array", code="unsupported_reference_mode")
    if len(names) > FLUX3_KLEIN_MAX_REFERENCES:
        raise Flux3KleinWorkflowError("FLUX3 Klein supports at most 10 reference images", code="unsupported_reference_mode")
    if reference_asset_ids is not None:
        if isinstance(reference_asset_ids, (str, bytes, bytearray)) or not isinstance(reference_asset_ids, Sequence):
            raise Flux3KleinWorkflowError("FLUX3 Klein reference asset order is invalid", code="unsupported_reference_mode")
        raw_assets = list(reference_asset_ids)
        if len(raw_assets) != len(names):
            raise Flux3KleinWorkflowError("FLUX3 Klein reference asset/name counts differ", code="unsupported_reference_mode")
        assets = [item if isinstance(item, str) and item else None for item in raw_assets]
    if len(assets) < len(names):
        assets.extend([None] * (len(names) - len(assets)))
    if len(assets) != len(names) or any(item is not None and not isinstance(item, str) for item in assets):
        raise Flux3KleinWorkflowError("FLUX3 Klein reference asset order is invalid", code="unsupported_reference_mode")
    safe_names = [_safe_input_name(value) for value in names]
    if len(set(safe_names)) != len(safe_names):
        raise Flux3KleinWorkflowError("FLUX3 Klein reference images must be unique", code="unsupported_reference_mode")
    present_assets = [item for item in assets if item is not None]
    if len(set(present_assets)) != len(present_assets):
        raise Flux3KleinWorkflowError("FLUX3 Klein reference assets must be unique", code="unsupported_reference_mode")
    if any(item is not None and not item for item in assets):
        raise Flux3KleinWorkflowError("FLUX3 Klein reference asset ID is invalid", code="unsupported_reference_mode")
    return safe_names, assets


def _coerce_semantics(semantics: Any) -> Any:
    if semantics is None:
        return None
    try:
        from .image_semantics import ImageGenerationSemantics

        return semantics if isinstance(semantics, ImageGenerationSemantics) else ImageGenerationSemantics.model_validate(semantics)
    except (ImportError, TypeError, ValueError) as exc:
        raise Flux3KleinWorkflowError("FLUX3 Klein image semantics are invalid", code="unsupported_reference_mode") from exc


def _region_prompt_suffix(plan: Any, assets: Sequence[str | None]) -> str:
    """Return neutral ordered bbox rows for prompt conditioning."""

    try:
        return build_flux3_klein_region_prompt(plan, assets)
    except (TypeError, KeyError, LookupError, ValueError) as exc:
        raise Flux3KleinWorkflowError(
            "FLUX3 Klein region prompt is invalid",
            code="unsupported_reference_mode",
        ) from exc


def _live_enum(capabilities: ComfyCapabilities, class_name: str, input_name: str) -> tuple[str, ...]:
    values = (capabilities.node_input_enums or {}).get(class_name, {}).get(input_name, ())
    return tuple(str(item) for item in values)


def _resolve_profile_names(profile: Any, capabilities: ComfyCapabilities) -> tuple[str, str, str, str]:
    resolved: list[str] = []
    for node, field in (
        ("UNETLoader", "unet_name"),
        ("CLIPLoader", "clip_name"),
        ("VAELoader", "vae_name"),
    ):
        value = flux3_klein_live_model_name(
            capabilities,
            profile,
            node=node,
            field=field,
        )
        if value is None:
            raise Flux3KleinWorkflowError(
                f"FLUX3 Klein profile {field} is missing or ambiguous in the live inventory",
                code="model_missing",
            )
        resolved.append(value)
    upsampler_name = flux3_klein_live_upsampler_name(capabilities)
    if upsampler_name is None:
        raise Flux3KleinWorkflowError(
            "FLUX3 Klein prompt upsampler is missing or ambiguous in the live inventory",
            code="model_missing",
        )
    return resolved[0], resolved[1], resolved[2], upsampler_name


def bind_flux3_klein_image_graph(
    graph: Mapping[str, Any],
    *,
    selection: ResolvedImageSelection | ImageSelectionRequest | Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
    capabilities: ComfyCapabilities,
    runtime_bindings: Mapping[str, Any] | None = None,
    semantics: Any | None = None,
    variant: str | None = None,
    mode: str | None = None,
    reference_image_names: Sequence[str] | Mapping[str, str] | None = None,
    reference_image_name: str | None = None,
    reference_asset_ids: Sequence[str] | None = None,
    region_plan: Any | None = None,
) -> dict[str, Any]:
    """Bind a typed Klein selection to an immutable native graph.

    ``reference_image_names`` is ordered and maps to native
    ``ReferenceMultiLatent.images.image0`` through ``image9``.  The binder
    stages only safe Comfy input-relative names and never accepts a path or a
    caller-owned graph mutation.
    """

    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        raise Flux3KleinWorkflowError("ComfyUI capability inventory is unavailable", code="comfy_unavailable")
    payload = _selection_payload(selection)
    # The four opaque catalog identity fields are the only profile selector.
    # The public workflow binding is an attestation; it cannot turn a Base
    # selection into the distilled topology (or vice versa).
    if not is_flux3_klein_selection(payload) or resolve_flux3_klein_profile(payload) is None:
        raise Flux3KleinWorkflowError(
            "selected image workflow is not an exact FLUX3 Klein catalog selection",
            code="workflow_unavailable",
        )
    if not _workflow_binding_is_klein(payload):
        raise Flux3KleinWorkflowError("selected image workflow is not FLUX3 Klein")
    if not isinstance(graph, Mapping):
        raise Flux3KleinWorkflowError("FLUX3 Klein graph is invalid")
    image_edit = any(
        isinstance(node, Mapping) and node.get("class_type") == "ReferenceMultiLatent"
        for node in graph.values()
    )
    actual_mode = _profile_mode(payload, graph, mode)
    if (actual_mode == _IMAGE_EDIT) != image_edit:
        raise Flux3KleinWorkflowError("FLUX3 Klein mode does not match the immutable graph")
    selected_variant = _profile_variant(payload, graph, variant)
    _validate_variant(selected_variant)
    _validate_template(graph, image_edit=image_edit, variant=selected_variant)
    bindings = _validate_bindings(graph, image_edit, runtime_bindings)
    required_nodes = {node["class_type"] for node in graph.values() if isinstance(node, Mapping)}
    if image_edit:
        required_nodes.add("LoadImage")
    missing_nodes = sorted(required_nodes - set(capabilities.node_classes))
    if missing_nodes:
        raise Flux3KleinWorkflowError(f"ComfyUI is missing required FLUX3 Klein node: {missing_nodes[0]}", code="required_node_missing")

    profile = _profile_object(payload, variant=selected_variant)
    profile_missing = flux3_klein_missing_components(capabilities, profile)
    if profile_missing:
        missing = profile_missing[0]
        code = "model_missing" if "=" in missing and "." in missing else "required_node_missing"
        if missing == "comfy_unavailable":
            code = "comfy_unavailable"
        raise Flux3KleinWorkflowError(
            f"FLUX3 Klein profile capability is unavailable: {missing}",
            code=code,
        )
    unet_name, clip_name, vae_name, upsampler_name = _resolve_profile_names(profile, capabilities)
    values: dict[str, Any] = {}
    selected_settings = payload.get("settings", payload.get("generation_settings", {}))
    if isinstance(selected_settings, Mapping):
        values.update(selected_settings)
    elif selected_settings:
        raise Flux3KleinWorkflowError("FLUX3 Klein image settings must be an object")
    if settings is not None:
        if not isinstance(settings, Mapping):
            raise Flux3KleinWorkflowError("FLUX3 Klein image settings must be an object")
        values.update(settings)
    unknown = set(values) - _FLUX3_KLEIN_ALLOWED_SETTINGS
    if unknown:
        raise Flux3KleinWorkflowError(f"unknown FLUX3 Klein image control: {min(unknown)}")

    defaults = {
        "steps": _profile_value(profile, "steps"),
        "cfg": _profile_value(profile, "cfg"),
        "sampler_name": _profile_value(profile, "sampler_name"),
        "scheduler": _profile_value(profile, "scheduler"),
        "denoise": _profile_value(profile, "denoise"),
        "prompt_upsampling_enabled": _profile_value(
            profile, "prompt_upsampling_enabled", default=True
        ),
    }
    prompt = values.get("positive_prompt", values.get("prompt", values.get("positive", "")))
    negative = values.get("negative_prompt", values.get("negative", ""))
    if not isinstance(prompt, str) or not isinstance(negative, str) or "\x00" in prompt or "\x00" in negative or len(prompt) > 16000 or len(negative) > 16000:
        raise Flux3KleinWorkflowError("FLUX3 Klein prompt is invalid")
    if image_edit and not isinstance(graph.get("5"), Mapping):
        if negative:
            raise Flux3KleinWorkflowError("this FLUX3 Klein edit graph has no negative prompt input", code="unsupported_feature_combination")
        negative = ""
    width = _number(values.get("width", 1024), "width", integer=True, minimum=64, maximum=4096)
    height = _number(values.get("height", 1024), "height", integer=True, minimum=64, maximum=4096)
    if width % 16 or height % 16:
        raise Flux3KleinWorkflowError("FLUX3 Klein width and height must be divisible by 16")
    seed = _number(values.get("seed", 0), "seed", integer=True, minimum=0, maximum=9223372036854775807)
    steps = _number(values.get("steps", defaults["steps"]), "steps", integer=True, minimum=1, maximum=150)
    cfg = _number(values.get("cfg", defaults["cfg"]), "cfg", minimum=0, maximum=30)
    denoise = _number(values.get("denoise", defaults["denoise"]), "denoise", minimum=0, maximum=1)
    prompt_upsampling_enabled = values.get(
        "prompt_upsampling_enabled", defaults["prompt_upsampling_enabled"]
    )
    if not isinstance(prompt_upsampling_enabled, bool):
        raise Flux3KleinWorkflowError("FLUX3 Klein prompt upsampling switch is invalid")
    sampler = values.get("sampler_name", defaults["sampler_name"])
    scheduler = values.get("scheduler", defaults["scheduler"])
    if not isinstance(sampler, str) or not isinstance(scheduler, str) or not sampler or not scheduler:
        raise Flux3KleinWorkflowError("FLUX3 Klein sampler or scheduler is invalid")
    if sampler != "euler" or scheduler != "simple":
        raise Flux3KleinWorkflowError("FLUX3 Klein supports only the native euler/simple sampler")
    if denoise != 1.0:
        raise Flux3KleinWorkflowError("FLUX3 Klein denoise is fixed at the native value 1.0")
    sampler_values = _live_enum(capabilities, "KSampler", "sampler_name")
    scheduler_values = _live_enum(capabilities, "KSampler", "scheduler")
    if sampler_values and sampler not in sampler_values:
        raise Flux3KleinWorkflowError("FLUX3 Klein sampler is not in the live ComfyUI enum")
    if scheduler_values and scheduler not in scheduler_values:
        raise Flux3KleinWorkflowError("FLUX3 Klein scheduler is not in the live ComfyUI enum")

    if reference_image_name is not None:
        if reference_image_names is not None:
            raise Flux3KleinWorkflowError("FLUX3 Klein reference image arguments conflict", code="unsupported_reference_mode")
        reference_image_names = [reference_image_name]
    if reference_asset_ids is None:
        candidate_assets = payload.get("reference_asset_ids", payload.get("input_asset_ids"))
        if isinstance(candidate_assets, Sequence) and not isinstance(candidate_assets, (str, bytes, bytearray)):
            reference_asset_ids = tuple(str(value) for value in candidate_assets)
    ref_names, ref_assets = _normalize_references(reference_image_names, reference_asset_ids)
    if not image_edit and ref_names:
        raise Flux3KleinWorkflowError("FLUX3 Klein text-to-image does not accept reference images", code="unsupported_reference_mode")

    typed_semantics = _coerce_semantics(semantics)
    semantic_region = getattr(typed_semantics, "region_plan", None) if typed_semantics is not None else None
    if semantic_region is not None and region_plan is not None:
        raise Flux3KleinWorkflowError("FLUX3 Klein region plan was supplied twice", code="unsupported_reference_mode")
    region_plan = region_plan if region_plan is not None else semantic_region
    if typed_semantics is not None and any(
        bool(getattr(typed_semantics, name, ())) for name in ("characters", "vibes")
    ):
        raise Flux3KleinWorkflowError("FLUX3 Klein does not support character or vibe semantics", code="unsupported_feature_combination")
    if typed_semantics is not None and getattr(typed_semantics, "image_to_image", None) is not None:
        raise Flux3KleinWorkflowError("FLUX3 Klein does not declare latent image-to-image support", code="unsupported_reference_mode")
    if typed_semantics is not None and getattr(typed_semantics, "inpaint", None) is not None:
        raise Flux3KleinWorkflowError("FLUX3 Klein does not support inpaint semantics", code="unsupported_reference_mode")
    if region_plan is not None and not image_edit and ref_names:
        raise Flux3KleinWorkflowError("FLUX3 Klein t2i region plan cannot use references", code="unsupported_reference_mode")
    region_suffix = ""
    if region_plan is not None:
        region_suffix = "\n\n" + _region_prompt_suffix(region_plan, ref_assets)
        if len(prompt) + len(region_suffix) > 16000:
            raise Flux3KleinWorkflowError("FLUX3 Klein region prompt is too long")

    result = copy.deepcopy(dict(graph))
    for key, value in (
        ("unet_name", unet_name),
        ("clip_name", clip_name),
        ("vae_name", vae_name),
        ("upsampler_name", upsampler_name),
        ("positive_prompt", prompt),
        ("negative_prompt", negative),
        ("width", width),
        ("height", height),
        ("seed", seed),
        ("steps", steps),
        ("cfg", cfg),
        ("sampler_name", sampler),
        ("scheduler", scheduler),
        ("denoise", denoise),
        ("prompt_upsampling_enabled", prompt_upsampling_enabled),
    ):
        if key not in bindings:
            # Distilled edit intentionally has no textual negative input;
            # ReferenceMultiLatent receives ConditioningZeroOut instead.
            continue
        node_id, input_name = bindings[key]
        result[node_id]["inputs"][input_name] = value
    result["12"]["inputs"]["prompt"] = prompt
    # Keep the LLM expansion deterministic from the same server-owned seed as
    # the image sampler; no hidden second seed is left in the receipt.
    result["12"]["inputs"]["sampling_mode.seed"] = seed
    result["16"]["inputs"]["string_b"] = region_suffix
    if image_edit:
        # ReferenceMultiLatent's resize area applies only to encoded
        # conditioning images.  It cannot establish the output aspect ratio;
        # the explicit EmptyFlux2LatentImage node 6 owns that contract.
        result["17"]["inputs"]["resolution"] = "resize"
        result["17"]["inputs"]["resolution.megapixels"] = 1.0
        result["15"]["inputs"].clear()
        result["12"]["inputs"].pop("image", None)
        for key in list(result["17"]["inputs"]):
            if _DYNAMIC_REF_KEY.fullmatch(str(key)):
                del result["17"]["inputs"][key]
        for index, name in enumerate(ref_names):
            node_id = str(18 + index)
            result[node_id] = _node("LoadImage", image=name)
            result["17"]["inputs"][f"{FLUX3_KLEIN_REFERENCE_INPUT_PREFIX}{index}"] = [node_id, 0]
            result["15"]["inputs"][f"{FLUX3_KLEIN_REFERENCE_INPUT_PREFIX}{index}"] = [node_id, 0]
        if ref_names:
            result["12"]["inputs"]["image"] = ["15", 0]
        # Both outputs must be consumed by KSampler.  This check protects
        # against accidentally binding only positive conditioning.
        if result["7"]["inputs"].get("positive") != ["17", 0] or result["7"]["inputs"].get("negative") != ["17", 1]:
            raise Flux3KleinWorkflowError("FLUX3 Klein reference conditioning topology is invalid")
    return result


def _workflow_variant_mode_from_key(workflow_key: str) -> tuple[str, str]:
    normalized = str(workflow_key or "").casefold()
    try:
        return FLUX3_KLEIN_WORKFLOW_KEYS[normalized]
    except KeyError as exc:
        raise Flux3KleinWorkflowError(
            "unknown FLUX3 Klein workflow key",
            code="workflow_unavailable",
        ) from exc


async def ensure_builtin_flux3_klein_workflow(
    registry: Any | None = None,
    *,
    workflow_registry: Any | None = None,
    family_id: str | None = None,
    scope: Any | None = None,
    adapter: Any | None = None,
    idempotency_key: str = "builtin-image-flux3-klein-v2",
) -> Any:
    """Ensure one immutable Klein profile exists without mutating old families."""

    del adapter
    registry = registry or workflow_registry
    variant, mode = _workflow_variant_mode_from_key(
        str(family_id or FLUX3_KLEIN_WORKFLOW)
    )
    definition = builtin_flux3_klein_workflow_definition(variant=variant, mode=mode)
    if registry is None:
        return definition
    if isinstance(registry, WorkflowRegistry):
        versions = getattr(registry, "_definitions", {}).get(BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID, ())
        for record in versions:
            if record.definition == definition:
                return record
        return registry.register(definition, definition_id=BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID)
    if scope is not None and not scope.can_admin():
        reader = getattr(registry, "list_definitions", None)
        getter = getattr(registry, "get_version", None)
        if not callable(reader) or not callable(getter):
            raise ScopeViolation("registered FLUX3 Klein workflow is unavailable")
        # Reuse the existing image-workflow reader only after import to avoid a
        # module cycle during package initialization.
        from .image_workflows import _read_registered_builtin

        return await _read_registered_builtin(registry, scope, definition)
    create_definition = getattr(registry, "create_definition", None)
    if callable(create_definition):
        if scope is None:
            raise ValueError("scope is required for a durable workflow registry")
        payload = definition.model_dump(mode="json")
        durable_key = f"{idempotency_key}:{variant}:{mode}"
        result = create_definition(scope, payload, idempotency_key=durable_key)
        return await result if inspect.isawaitable(result) else result
    register = getattr(registry, "register", None)
    if callable(register):
        result = register(definition, definition_id=BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID)
        return await result if inspect.isawaitable(result) else result
    raise TypeError("unsupported workflow registry")


__all__ = [
    "BUILTIN_FLUX3_KLEIN_FILENAME_PREFIX",
    "BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID",
    "BUILTIN_FLUX3_KLEIN_WORKFLOW_NAME",
    "FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS",
    "FLUX3_KLEIN_MAX_REFERENCES",
    "FLUX3_KLEIN_RUNTIME_BINDINGS",
    "FLUX3_KLEIN_T2I_RUNTIME_BINDINGS",
    "FLUX3_KLEIN_WORKFLOW",
    "FLUX3_KLEIN_WORKFLOW_KEYS",
    "Flux3KleinWorkflowError",
    "bind_flux3_klein_image_graph",
    "build_builtin_flux3_klein_graph",
    "build_flux3_klein_graph",
    "build_flux3_klein_image_edit",
    "build_flux3_klein_image_edit_graph",
    "build_flux3_klein_t2i",
    "build_flux3_klein_t2i_graph",
    "builtin_flux3_klein_workflow_definition",
    "ensure_builtin_flux3_klein_workflow",
    "validate_flux3_klein_graph",
]
