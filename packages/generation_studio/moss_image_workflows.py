"""Server-owned native ComfyUI graphs and runtime bindings for MOSS-Image."""

from __future__ import annotations

import copy
import inspect
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .comfy import ComfyCapabilities, comfy_lora_adapter_id
from .domain import ScopeViolation
from .image_catalog import ImageSelectionRequest, ResolvedImageSelection
from .moss_image_profiles import (
    MOSS_IMAGE_CLIP_TYPE,
    MOSS_IMAGE_DMD_PROFILE,
    MOSS_IMAGE_MAX_REFERENCES,
    MOSS_IMAGE_PROFILE,
    MOSS_IMAGE_SKIP_DOUBLE_LAYERS,
    MOSS_IMAGE_SKIP_SINGLE_LAYERS,
    MOSS_IMAGE_WEIGHT_DTYPE,
    MOSS_IMAGE_WORKFLOW,
    MOSS_KALOSCOPE_ADAPTER_STRENGTH,
    MOSS_KALOSCOPE_ARTIST_PROFILE,
    MOSS_KALOSCOPE_ARTIST_WORKFLOW,
    MOSS_KALOSCOPE_ARTIST_WORKFLOW_DEFINITION_ID,
    MOSS_KALOSCOPE_MIX_PROFILE,
    MOSS_KALOSCOPE_MIX_WORKFLOW,
    MOSS_KALOSCOPE_MIX_WORKFLOW_DEFINITION_ID,
    MOSS_KALOSCOPE_REFERENCE_PROFILE,
    MOSS_KALOSCOPE_REFERENCE_WORKFLOW,
    MOSS_KALOSCOPE_REFERENCE_WORKFLOW_DEFINITION_ID,
    MOSS_KALOSCOPE_SHIFT,
    MOSS_KALOSCOPE_STYLE_CFG,
    MOSS_RAEL_CANDIDATE,
    MOSS_SERENITY_PROFILE,
    MOSS_SERENITY_TURBO_PROFILE,
    MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID,
    MOSS_SERENITY_WORKFLOW,
    MOSS_SERENITY_WORKFLOW_DEFINITION_ID,
    MOSS_SNAPREF_CONTROL_RANGES,
    MOSS_SNAPREF_NODE,
    MOSS_SNAPREF_PROFILE,
    MossImageProfile,
    is_moss_image_selection,
    moss_image_dmd_lora_for_adapter,
    moss_image_dmd_lora_live_candidates,
    moss_image_live_model_name,
    moss_image_missing_components,
    moss_image_required_nodes,
    moss_image_serenity_missing_capabilities,
    moss_kaloscope_missing_capabilities,
    normalize_moss_snapref_controls,
    resolve_moss_image_profile,
)
from .workflow import WorkflowDefinitionInput, WorkflowRegistry

BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_moss_image"
BUILTIN_MOSS_IMAGE_WORKFLOW_NAME = "Generation Studio MOSS-Image SFT BF16"
BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_moss_image_dmd_8"
BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_NAME = "Generation Studio MOSS-Image SFT BF16 DMD 8-step"
BUILTIN_MOSS_SERENITY_WORKFLOW_DEFINITION_ID = MOSS_SERENITY_WORKFLOW_DEFINITION_ID
BUILTIN_MOSS_SERENITY_WORKFLOW_NAME = "Generation Studio MOSS Serenity INT8 ConvRot"
BUILTIN_MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID = MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID
BUILTIN_MOSS_SERENITY_TURBO_WORKFLOW_NAME = "Generation Studio MOSS Serenity INT8 ConvRot Turbo 8-step"
BUILTIN_MOSS_IMAGE_FILENAME_PREFIX = "codex_validation/generation_studio_moss_image"
BUILTIN_MOSS_SERENITY_FILENAME_PREFIX = "codex_validation/generation_studio_moss_serenity"
BUILTIN_MOSS_KALOSCOPE_FILENAME_PREFIX = "codex_validation/generation_studio_moss_kaloscope"

_MODEL_PLACEHOLDERS = {
    "unet_name": "__studio_moss_image_unet__",
    "clip_name": "__studio_moss_image_clip__",
    "vae_name": "__studio_moss_image_vae__",
}

MOSS_IMAGE_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    "unet_name": {"node_id": "1", "input": "unet_name"},
    "clip_name": {"node_id": "2", "input": "clip_name"},
    "vae_name": {"node_id": "3", "input": "vae_name"},
    "positive_prompt": {"node_id": "4", "input": "text"},
    "negative_prompt": {"node_id": "5", "input": "text"},
    "width": {"node_id": "6", "input": "width"},
    "height": {"node_id": "6", "input": "height"},
    "seed": {"node_id": "8", "input": "seed"},
    "steps": {"node_id": "8", "input": "steps"},
    "cfg": {"node_id": "8", "input": "cfg"},
    "sampler_name": {"node_id": "8", "input": "sampler_name"},
    "scheduler": {"node_id": "8", "input": "scheduler"},
    "denoise": {"node_id": "8", "input": "denoise"},
}
MOSS_SNAPREF_RUNTIME_BINDINGS = {
    **MOSS_IMAGE_RUNTIME_BINDINGS,
    "reference_image": {"node_id": "11", "input": "image"},
    **{
        name: {"node_id": "12", "input": name.removeprefix("moss_ref_")}
        for name in MOSS_SNAPREF_CONTROL_RANGES
    },
}

_MOSS_KALOSCOPE_RUNTIME_BINDINGS_COMMON: dict[str, dict[str, str]] = {
    "unet_name": {"node_id": "1", "input": "unet_name"},
    "clip_name": {"node_id": "2", "input": "clip_name"},
    "vae_name": {"node_id": "3", "input": "vae_name"},
    "positive_prompt": {"node_id": "7", "input": "text"},
    "negative_prompt": {"node_id": "8", "input": "text"},
    "width": {"node_id": "9", "input": "width"},
    "height": {"node_id": "9", "input": "height"},
    "seed": {"node_id": "12", "input": "noise_seed"},
    "steps": {"node_id": "10", "input": "steps"},
    "cfg": {"node_id": "12", "input": "cfg"},
    "sampler_name": {"node_id": "11", "input": "sampler_name"},
}
MOSS_KALOSCOPE_ARTIST_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    **_MOSS_KALOSCOPE_RUNTIME_BINDINGS_COMMON,
    "artist_name": {"node_id": "5", "input": "artist_name"},
}
MOSS_KALOSCOPE_MIX_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    **_MOSS_KALOSCOPE_RUNTIME_BINDINGS_COMMON,
    "artist_tags": {"node_id": "5", "input": "artist_tags"},
}
MOSS_KALOSCOPE_REFERENCE_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    "unet_name": {"node_id": "1", "input": "unet_name"},
    "clip_name": {"node_id": "2", "input": "clip_name"},
    "vae_name": {"node_id": "3", "input": "vae_name"},
    "positive_prompt": {"node_id": "9", "input": "text"},
    "negative_prompt": {"node_id": "10", "input": "text"},
    "width": {"node_id": "11", "input": "width"},
    "height": {"node_id": "11", "input": "height"},
    "seed": {"node_id": "14", "input": "noise_seed"},
    "steps": {"node_id": "12", "input": "steps"},
    "cfg": {"node_id": "14", "input": "cfg"},
    "sampler_name": {"node_id": "13", "input": "sampler_name"},
    "style_strength": {"node_id": "8", "input": "adapter_strength"},
    "reference_image": {"node_id": "6", "input": "image"},
}

_MOSS_IMAGE_ALLOWED_SETTINGS = frozenset(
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
    }
)
_MOSS_IMAGE_DMD_LORA_SETTINGS = frozenset(
    {
        "lora_1_id",
        "lora_1_strength",
        "lora_1_enabled",
    }
)


class MossImageWorkflowError(ValueError):
    """Typed fail-closed error raised before a MOSS-Image queue submission."""

    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def build_moss_image_graph(
    profile: MossImageProfile | None = None,
) -> dict[str, Any]:
    """Return one native MOSS-Image text-to-image API graph.

    The base SFT graph keeps the historical SLG node.  The DMD profile omits
    that node entirely because ``SkipLayerGuidanceDiTSimple`` performs an
    additional model evaluation even when its layer list is empty.
    """

    selected = profile or MOSS_IMAGE_PROFILE
    if not isinstance(selected, MossImageProfile):
        raise MossImageWorkflowError("MOSS-Image profile is invalid")
    if selected.is_kaloscope:
        return build_moss_kaloscope_graph(selected)
    use_slg = selected.use_skip_layer_guidance
    output_prefix = (
        BUILTIN_MOSS_SERENITY_FILENAME_PREFIX
        if selected.is_serenity
        else BUILTIN_MOSS_IMAGE_FILENAME_PREFIX
    )
    graph: dict[str, Any] = {
        "1": _node(
            "UNETLoader",
            unet_name=_MODEL_PLACEHOLDERS["unet_name"],
            weight_dtype=MOSS_IMAGE_WEIGHT_DTYPE,
        ),
        "2": _node(
            "CLIPLoader",
            clip_name=_MODEL_PLACEHOLDERS["clip_name"],
            type=MOSS_IMAGE_CLIP_TYPE,
            device="default",
        ),
        "3": _node("VAELoader", vae_name=_MODEL_PLACEHOLDERS["vae_name"]),
        "4": _node("CLIPTextEncode", text="", clip=["2", 0]),
        "5": _node("CLIPTextEncode", text=selected.negative_prompt, clip=["2", 0]),
        "6": _node(
            "EmptyFlux2LatentImage",
            width=selected.default_width,
            height=selected.default_height,
            batch_size=1,
        ),
        "8": _node(
            "KSampler",
            seed=0,
            steps=selected.default_steps,
            cfg=selected.default_cfg,
            sampler_name=selected.sampler_name,
            scheduler=selected.scheduler,
            denoise=1.0,
            model=["7", 0] if use_slg or selected.sampling_shift is not None else ["1", 0],
            positive=["4", 0],
            negative=["5", 0],
            latent_image=["6", 0],
        ),
        "9": _node("VAEDecode", samples=["8", 0], vae=["3", 0]),
        "10": _node(
            "SaveImage",
            filename_prefix=output_prefix,
            images=["9", 0],
        ),
    }
    if selected.sampling_shift is not None:
        graph["7"] = _node("ModelSamplingAuraFlow", model=["1", 0], shift=selected.sampling_shift, sampling="flow")
        return {key: graph[key] for key in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10")}
    if use_slg:
        # Native MOSSImage already owns shift 5 and multiplier 1.
        # ModelSamplingSD3 forces multiplier 1000, and the flux timestep
        # embedding multiplies by 1000 again, so that node turns the sample
        # into noise.  The custom HF loader still uses it; this UNET graph does
        # not.
        graph["7"] = _node(
            "SkipLayerGuidanceDiTSimple",
            model=["1", 0],
            double_layers=MOSS_IMAGE_SKIP_DOUBLE_LAYERS,
            single_layers=MOSS_IMAGE_SKIP_SINGLE_LAYERS,
            start_percent=0.0 if selected.is_snapref else 0,
            end_percent=selected.slg_end_percent if selected.is_serenity or selected.is_snapref else 1,
        )
        if selected.is_snapref:
            graph["4"]["inputs"]["text"] = "rating:general, 1girl, solo, standing, looking at viewer, full body, park"
            graph["10"]["inputs"]["filename_prefix"] = "codex_validation/generation_studio_snapref_moss"
            graph["7"]["inputs"]["model"] = ["12", 0]
            graph["11"] = _node("LoadImage", image="__studio_moss_snapref_image__")
            graph["12"] = _node(
                MOSS_SNAPREF_NODE,
                model=["1", 0], vae=["3", 0], adapter=selected.adapter_filename,
                image_1=["11", 0], mask_1=["11", 1], background="auto",
                **{name.removeprefix("moss_ref_"): value for name, value in normalize_moss_snapref_controls({}).items()},
            )
            return graph
        return {key: graph[key] for key in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10")}
    return {key: graph[key] for key in ("1", "2", "3", "4", "5", "6", "8", "9", "10")}


def build_moss_kaloscope_graph(
    profile: MossImageProfile | None = None,
) -> dict[str, Any]:
    """Build a server-owned MOSS Base graph using upstream Kaloscope v3 nodes."""

    selected = profile or MOSS_KALOSCOPE_ARTIST_PROFILE
    if not isinstance(selected, MossImageProfile) or not selected.is_kaloscope:
        raise MossImageWorkflowError("Kaloscope MOSS profile is invalid")
    if selected.is_kaloscope_reference:
        return {
            "1": _node("UNETLoader", unet_name="__studio_moss_kaloscope_unet__", weight_dtype=MOSS_IMAGE_WEIGHT_DTYPE),
            "2": _node("CLIPLoader", clip_name="__studio_moss_kaloscope_clip__", type=MOSS_IMAGE_CLIP_TYPE, device="default"),
            "3": _node("VAELoader", vae_name="__studio_moss_kaloscope_vae__"),
            "4": _node("KaloscopeStyleAdapterLoader", checkpoint="__studio_kaloscope_moss_adapter__"),
            "5": _node("KaloscopeStyleEncoderLoader", model_folder=profile.encoder_folder, device="auto"),
            "6": _node("LoadImage", image="__studio_kaloscope_reference_image__"),
            "7": _node(
                "KaloscopeStyleEncodeReference",
                reference_images=["6", 0],
                model=["5", 0],
                resize_mode="center_crop",
            ),
            "8": _node(
                "KaloscopeStyleApply",
                model=["1", 0],
                adapter=["4", 0],
                style_features=["7", 0],
                style_guidance=MOSS_KALOSCOPE_STYLE_CFG,
                adapter_strength=MOSS_KALOSCOPE_ADAPTER_STRENGTH,
            ),
            "9": _node("CLIPTextEncode", text="", clip=["2", 0]),
            "10": _node("CLIPTextEncode", text="", clip=["2", 0]),
            "11": _node("EmptyFlux2LatentImage", width=512, height=512, batch_size=1),
            "12": _node("KaloscopeMOSSSigmas", steps=50, shift=MOSS_KALOSCOPE_SHIFT),
            "13": _node("KSamplerSelect", sampler_name="euler"),
            "14": _node(
                "SamplerCustom",
                model=["8", 0],
                positive=["9", 0],
                negative=["10", 0],
                sampler=["13", 0],
                sigmas=["12", 0],
                latent_image=["11", 0],
                add_noise=True,
                noise_seed=0,
                cfg=profile.default_cfg,
            ),
            "15": _node("VAEDecode", samples=["14", 0], vae=["3", 0]),
            "16": _node("SaveImage", filename_prefix=BUILTIN_MOSS_KALOSCOPE_FILENAME_PREFIX, images=["15", 0]),
        }
    if selected.is_kaloscope_mix:
        style_node = _node(
            "KaloscopeStyleArtistMix",
            bank="__studio_kaloscope_artist_bank__",
            artist_tags=selected.artist_tags or "",
        )
    else:
        style_node = _node(
            "KaloscopeStyleArtist",
            bank="__studio_kaloscope_artist_bank__",
            artist_name=selected.artist_name or "",
        )
    return {
        "1": _node(
            "UNETLoader",
            unet_name="__studio_moss_kaloscope_unet__",
            weight_dtype=MOSS_IMAGE_WEIGHT_DTYPE,
        ),
        "2": _node(
            "CLIPLoader",
            clip_name="__studio_moss_kaloscope_clip__",
            type=MOSS_IMAGE_CLIP_TYPE,
            device="default",
        ),
        "3": _node("VAELoader", vae_name="__studio_moss_kaloscope_vae__"),
        "4": _node(
            "KaloscopeStyleAdapterLoader",
            checkpoint="__studio_kaloscope_moss_adapter__",
        ),
        "5": style_node,
        "6": _node(
            "KaloscopeStyleApply",
            model=["1", 0],
            adapter=["4", 0],
            style_features=["5", 0],
            style_guidance=MOSS_KALOSCOPE_STYLE_CFG,
            adapter_strength=MOSS_KALOSCOPE_ADAPTER_STRENGTH,
        ),
        "7": _node("CLIPTextEncode", text="", clip=["2", 0]),
        "8": _node("CLIPTextEncode", text="", clip=["2", 0]),
        "9": _node(
            "EmptyFlux2LatentImage",
            width=selected.default_width,
            height=selected.default_height,
            batch_size=1,
        ),
        "10": _node(
            "KaloscopeMOSSSigmas",
            steps=selected.default_steps,
            shift=MOSS_KALOSCOPE_SHIFT,
        ),
        "11": _node("KSamplerSelect", sampler_name="euler"),
        "12": _node(
            "SamplerCustom",
            model=["6", 0],
            positive=["7", 0],
            negative=["8", 0],
            sampler=["11", 0],
            sigmas=["10", 0],
            latent_image=["9", 0],
            add_noise=True,
            noise_seed=0,
            cfg=selected.default_cfg,
        ),
        "13": _node("VAEDecode", samples=["12", 0], vae=["3", 0]),
        "14": _node(
            "SaveImage",
            filename_prefix=BUILTIN_MOSS_KALOSCOPE_FILENAME_PREFIX,
            images=["13", 0],
        ),
    }


build_moss_image_t2i_graph = build_moss_image_graph
build_builtin_moss_image_graph = build_moss_image_graph


def build_moss_image_dmd_graph() -> dict[str, Any]:
    """Return the no-SLG, eight-step DMD graph."""

    return build_moss_image_graph(MOSS_IMAGE_DMD_PROFILE)


def build_moss_serenity_graph() -> dict[str, Any]:
    """Return Serenity Full's native 50-step graph."""

    return build_moss_image_graph(MOSS_SERENITY_PROFILE)


def build_moss_serenity_turbo_graph() -> dict[str, Any]:
    """Return Serenity Turbo's native 8-step graph before LoRA binding."""

    return build_moss_image_graph(MOSS_SERENITY_TURBO_PROFILE)


def builtin_moss_image_workflow_definition(
    profile: MossImageProfile | None = None,
) -> WorkflowDefinitionInput:
    """Build the immutable Registry definition for one MOSS profile."""

    selected = profile or MOSS_IMAGE_PROFILE
    if not isinstance(selected, MossImageProfile):
        raise MossImageWorkflowError("MOSS-Image profile is invalid")
    graph = build_moss_image_graph(selected)
    required = set(moss_image_required_nodes(selected))
    if selected.is_kaloscope:
        if selected.is_kaloscope_reference:
            name = "Generation Studio Kaloscope MOSS Reference Style"
            description = (
                "Native MOSS-Image Base BF16 reference lane. The pinned image enters only "
                "KaloscopeStyleEncodeReference style features and never the subject latent."
            )
            runtime_bindings = MOSS_KALOSCOPE_REFERENCE_RUNTIME_BINDINGS
            artist_slot = "reference_image"
        elif selected.is_kaloscope_mix:
            name = "Generation Studio Kaloscope MOSS Artist Mix"
            description = (
                "Native MOSS-Image Base BF16 with the upstream Kaloscope MOSS adapter and "
                "artist-v1 weighted style bank. Artist names are resolved by the pinned upstream node."
            )
            runtime_bindings = MOSS_KALOSCOPE_MIX_RUNTIME_BINDINGS
            artist_slot = "artist_tags"
        else:
            name = "Generation Studio Kaloscope MOSS Artist-v1"
            description = (
                "Native MOSS-Image Base BF16 with the upstream Kaloscope MOSS adapter and "
                "artist-v1 named style bank. Aliases are resolved by the pinned upstream node."
            )
            runtime_bindings = MOSS_KALOSCOPE_ARTIST_RUNTIME_BINDINGS
            artist_slot = "artist_name"
        input_slots = (
            "positive_prompt", "negative_prompt", "width", "height", "seed", "steps", "cfg",
            "sampler_name", "unet_name", "clip_name", "vae_name", artist_slot,
        )
    elif selected.is_snapref:
        name = "Generation Studio SnapRef Moss PRE1"
        description = "MOSS-Image Base BF16 with ordered character appearance references."
    elif selected.variant == "moss_rael":
        name = "Generation Studio MossRAEL preview INT8 ConvRot"
        description = "MossRAEL graph with author AuraFlow shift 8; Studio acceptance remains pending."
    elif selected is MOSS_SERENITY_TURBO_PROFILE:
        name = BUILTIN_MOSS_SERENITY_TURBO_WORKFLOW_NAME
        description = (
            "Native MOSS Serenity INT8 ConvRot Turbo 8-step graph with the "
            "allowlisted MOSS-Image Base DMD LoRA bound at run time."
        )
    elif selected.is_serenity:
        name = BUILTIN_MOSS_SERENITY_WORKFLOW_NAME
        description = "Native MOSS Serenity INT8 ConvRot 50-step text-to-image graph; model values are server-bound."
    elif selected.is_dmd:
        name = BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_NAME
        description = (
            "Native MOSS-Image SFT BF16 DMD 8-step graph; model values are "
            "server-bound and the optional model-only LoRA is bound at run time."
        )
    else:
        name = BUILTIN_MOSS_IMAGE_WORKFLOW_NAME
        description = "Native MOSS-Image SFT BF16 text-to-image graph; model values are server-bound."
    if not selected.is_kaloscope:
        input_slots = (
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
            "unet_name",
            "clip_name",
            "vae_name",
        )
        runtime_bindings = MOSS_IMAGE_RUNTIME_BINDINGS
    if selected.is_snapref:
        runtime_bindings = MOSS_SNAPREF_RUNTIME_BINDINGS
        input_slots = tuple(runtime_bindings)
    return WorkflowDefinitionInput(
        name=name,
        description=description,
        input_slots=input_slots,
        output_slots=("image",),
        required_capabilities=tuple(sorted(required)),
        runtime_bindings=copy.deepcopy(runtime_bindings),
        graph_template=graph,
    )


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
    raise MossImageWorkflowError("typed image selection is required")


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


def _workflow_binding_is_moss(
    selection: Mapping[str, Any],
    profile: MossImageProfile | None = None,
) -> bool:
    binding = selection.get("workflow_binding")
    if not isinstance(binding, Mapping):
        return not any(selection.get(key) for key in ("workflow", "workflow_id"))
    workflow = binding.get("workflow")
    if profile is not None:
        return workflow in (None, profile.workflow)
    return workflow in (None, MOSS_IMAGE_WORKFLOW)


def _binding_target(raw: Any) -> tuple[str, str]:
    if isinstance(raw, Mapping):
        node_id = raw.get("node_id")
        input_name = raw.get("input", raw.get("input_name", raw.get("field")))
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        node_id, input_name = raw
    else:
        raise MossImageWorkflowError("MOSS-Image runtime binding is invalid")
    if not isinstance(node_id, str) or not isinstance(input_name, str) or not node_id or not input_name:
        raise MossImageWorkflowError("MOSS-Image runtime binding target is invalid")
    return node_id, input_name


def _validate_kaloscope_template(
    graph: Mapping[str, Any],
    profile: MossImageProfile,
) -> None:
    if graph != build_moss_kaloscope_graph(profile):
        raise MossImageWorkflowError("Kaloscope MOSS graph differs from its immutable server template")
    if profile.is_kaloscope_reference:
        expected_classes = {
            "1": "UNETLoader", "2": "CLIPLoader", "3": "VAELoader",
            "4": "KaloscopeStyleAdapterLoader", "5": "KaloscopeStyleEncoderLoader",
            "6": "LoadImage", "7": "KaloscopeStyleEncodeReference",
            "8": "KaloscopeStyleApply", "9": "CLIPTextEncode", "10": "CLIPTextEncode",
            "11": "EmptyFlux2LatentImage", "12": "KaloscopeMOSSSigmas",
            "13": "KSamplerSelect", "14": "SamplerCustom", "15": "VAEDecode", "16": "SaveImage",
        }
        if {str(key) for key in graph} != set(expected_classes):
            raise MossImageWorkflowError("Kaloscope reference graph shape is invalid")
        for node_id, class_type in expected_classes.items():
            node = graph.get(node_id)
            if not isinstance(node, Mapping) or node.get("class_type") != class_type or not isinstance(node.get("inputs"), Mapping):
                raise MossImageWorkflowError("Kaloscope reference graph class topology is invalid")
        expected_links = {
            "7": {"reference_images": ["6", 0], "model": ["5", 0]},
            "8": {"model": ["1", 0], "adapter": ["4", 0], "style_features": ["7", 0]},
            "9": {"clip": ["2", 0]},
            "10": {"clip": ["2", 0]},
            "14": {
                "model": ["8", 0], "positive": ["9", 0], "negative": ["10", 0],
                "sampler": ["13", 0], "sigmas": ["12", 0], "latent_image": ["11", 0],
            },
            "15": {"samples": ["14", 0], "vae": ["3", 0]},
            "16": {"images": ["15", 0]},
        }
        for node_id, links in expected_links.items():
            for input_name, link in links.items():
                if graph[node_id]["inputs"].get(input_name) != link:
                    raise MossImageWorkflowError("Kaloscope reference graph link is not server-owned")
        if any(
            isinstance(node, Mapping)
            and node.get("class_type") in {"KaloscopeStyleArtist", "KaloscopeStyleArtistMix"}
            for node in graph.values()
        ):
            raise MossImageWorkflowError("Kaloscope reference lane cannot mix artist styles")
        if graph["6"]["inputs"].get("image") != "__studio_kaloscope_reference_image__":
            raise MossImageWorkflowError("Kaloscope reference image must remain a server-bound placeholder")
        if graph["14"]["inputs"].get("latent_image") != ["11", 0]:
            raise MossImageWorkflowError("Kaloscope reference must not feed the subject latent")
        if graph["5"]["inputs"].get("model_folder") != profile.encoder_folder or graph["5"]["inputs"].get("device") != "auto":
            raise MossImageWorkflowError("Kaloscope reference encoder is not server-owned")
        if graph["7"]["inputs"].get("resize_mode") != "center_crop":
            raise MossImageWorkflowError("Kaloscope reference resize mode is not server-owned")
        if graph["8"]["inputs"].get("style_guidance") != MOSS_KALOSCOPE_STYLE_CFG:
            raise MossImageWorkflowError("Kaloscope reference style CFG is not server-owned")
        if graph["8"]["inputs"].get("adapter_strength") != MOSS_KALOSCOPE_ADAPTER_STRENGTH:
            raise MossImageWorkflowError("Kaloscope reference strength is not server-owned")
        if graph["12"]["inputs"].get("steps") != profile.default_steps or graph["12"]["inputs"].get("shift") != MOSS_KALOSCOPE_SHIFT:
            raise MossImageWorkflowError("Kaloscope reference sampling schedule is not server-owned")
        if graph["13"]["inputs"].get("sampler_name") != "euler" or graph["14"]["inputs"].get("cfg") != profile.default_cfg:
            raise MossImageWorkflowError("Kaloscope reference sampler controls are not server-owned")
        if graph["16"]["inputs"].get("filename_prefix") != BUILTIN_MOSS_KALOSCOPE_FILENAME_PREFIX:
            raise MossImageWorkflowError("Kaloscope reference output namespace is not server-owned")
        forbidden = {"ModelSamplingSD3", "SkipLayerGuidanceDiTSimple", "SkipLayerGuidanceDiT"}
        if any(isinstance(node, Mapping) and node.get("class_type") in forbidden for node in graph.values()):
            raise MossImageWorkflowError("Kaloscope reference must use the native MOSS sampling contract")
        return
    expected_style_node = "KaloscopeStyleArtistMix" if profile.is_kaloscope_mix else "KaloscopeStyleArtist"
    expected_style_input = "artist_tags" if profile.is_kaloscope_mix else "artist_name"
    expected_ids = {str(value) for value in range(1, 15)}
    if not isinstance(graph, Mapping) or {str(key) for key in graph} != expected_ids:
        raise MossImageWorkflowError("Kaloscope MOSS graph shape is invalid")
    expected_classes = {
        "1": "UNETLoader",
        "2": "CLIPLoader",
        "3": "VAELoader",
        "4": "KaloscopeStyleAdapterLoader",
        "5": expected_style_node,
        "6": "KaloscopeStyleApply",
        "7": "CLIPTextEncode",
        "8": "CLIPTextEncode",
        "9": "EmptyFlux2LatentImage",
        "10": "KaloscopeMOSSSigmas",
        "11": "KSamplerSelect",
        "12": "SamplerCustom",
        "13": "VAEDecode",
        "14": "SaveImage",
    }
    expected_inputs = {
        "1": {"unet_name", "weight_dtype"},
        "2": {"clip_name", "type", "device"},
        "3": {"vae_name"},
        "4": {"checkpoint"},
        "5": {"bank", expected_style_input},
        "6": {"model", "adapter", "style_features", "style_guidance", "adapter_strength"},
        "7": {"text", "clip"},
        "8": {"text", "clip"},
        "9": {"width", "height", "batch_size"},
        "10": {"steps", "shift"},
        "11": {"sampler_name"},
        "12": {
            "model", "positive", "negative", "sampler", "sigmas", "latent_image",
            "add_noise", "noise_seed", "cfg",
        },
        "13": {"samples", "vae"},
        "14": {"filename_prefix", "images"},
    }
    for node_id, expected_class in expected_classes.items():
        node = graph.get(node_id)
        if not isinstance(node, Mapping) or node.get("class_type") != expected_class:
            raise MossImageWorkflowError("Kaloscope MOSS graph class topology is invalid")
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping) or set(inputs) != expected_inputs[node_id]:
            raise MossImageWorkflowError("Kaloscope MOSS graph input topology is invalid")
    expected_links = {
        "6": {"model": ["1", 0], "adapter": ["4", 0], "style_features": ["5", 0]},
        "7": {"clip": ["2", 0]},
        "8": {"clip": ["2", 0]},
        "12": {
            "model": ["6", 0], "positive": ["7", 0], "negative": ["8", 0],
            "sampler": ["11", 0], "sigmas": ["10", 0], "latent_image": ["9", 0],
        },
        "13": {"samples": ["12", 0], "vae": ["3", 0]},
        "14": {"images": ["13", 0]},
    }
    for node_id, links in expected_links.items():
        for input_name, expected_link in links.items():
            if graph[node_id]["inputs"].get(input_name) != expected_link:
                raise MossImageWorkflowError("Kaloscope MOSS graph link is not server-owned")
    if graph["1"]["inputs"].get("weight_dtype") != MOSS_IMAGE_WEIGHT_DTYPE:
        raise MossImageWorkflowError("Kaloscope MOSS UNETLoader weight_dtype must stay default")
    if graph["2"]["inputs"].get("type") != MOSS_IMAGE_CLIP_TYPE:
        raise MossImageWorkflowError("Kaloscope MOSS CLIPLoader type must stay moss_image")
    if graph["6"]["inputs"].get("style_guidance") != MOSS_KALOSCOPE_STYLE_CFG:
        raise MossImageWorkflowError("Kaloscope MOSS style CFG is not server-owned")
    if graph["6"]["inputs"].get("adapter_strength") != MOSS_KALOSCOPE_ADAPTER_STRENGTH:
        raise MossImageWorkflowError("Kaloscope MOSS adapter strength is not server-owned")
    if graph["9"]["inputs"].get("batch_size") != 1:
        raise MossImageWorkflowError("Kaloscope MOSS batch size is not server-owned")
    if graph["10"]["inputs"].get("steps") != profile.default_steps or graph["10"]["inputs"].get("shift") != MOSS_KALOSCOPE_SHIFT:
        raise MossImageWorkflowError("Kaloscope MOSS sampling schedule is not server-owned")
    if graph["11"]["inputs"].get("sampler_name") != "euler":
        raise MossImageWorkflowError("Kaloscope MOSS sampler must stay Euler")
    if graph["12"]["inputs"].get("cfg") != profile.default_cfg:
        raise MossImageWorkflowError("Kaloscope MOSS text CFG is not server-owned")
    if graph["14"]["inputs"].get("filename_prefix") != BUILTIN_MOSS_KALOSCOPE_FILENAME_PREFIX:
        raise MossImageWorkflowError("Kaloscope MOSS output namespace is not server-owned")
    forbidden = {"ModelSamplingSD3", "SkipLayerGuidanceDiTSimple", "SkipLayerGuidanceDiT"}
    if any(isinstance(node, Mapping) and node.get("class_type") in forbidden for node in graph.values()):
        raise MossImageWorkflowError("Kaloscope MOSS must use only its native schedule and style CFG")


def _validate_template(
    graph: Mapping[str, Any],
    profile: MossImageProfile | None = None,
) -> None:
    if profile is not None:
        selected = profile
    elif isinstance(graph, Mapping) and any(
        isinstance(node, Mapping)
        and node.get("class_type") in {"KaloscopeStyleArtist", "KaloscopeStyleArtistMix", "KaloscopeStyleEncodeReference"}
        for node in graph.values()
    ):
        selected = (
            MOSS_KALOSCOPE_REFERENCE_PROFILE
            if any(
                isinstance(node, Mapping) and node.get("class_type") == "KaloscopeStyleEncodeReference"
                for node in graph.values()
            )
            else
            MOSS_KALOSCOPE_MIX_PROFILE
            if any(
                isinstance(node, Mapping) and node.get("class_type") == "KaloscopeStyleArtistMix"
                for node in graph.values()
            )
            else MOSS_KALOSCOPE_ARTIST_PROFILE
        )
    elif isinstance(graph, Mapping) and "7" not in {str(key) for key in graph}:
        selected = MOSS_IMAGE_DMD_PROFILE
    else:
        sampler_inputs = graph.get("8", {}).get("inputs", {}) if isinstance(graph, Mapping) else {}
        selected = (
            MOSS_SERENITY_TURBO_PROFILE
            if isinstance(sampler_inputs, Mapping)
            and sampler_inputs.get("steps") == MOSS_SERENITY_TURBO_PROFILE.default_steps
            and sampler_inputs.get("cfg") == MOSS_SERENITY_TURBO_PROFILE.default_cfg
            and sampler_inputs.get("scheduler") == MOSS_SERENITY_TURBO_PROFILE.scheduler
            else MOSS_SERENITY_PROFILE
            if isinstance(sampler_inputs, Mapping)
            and sampler_inputs.get("steps") == MOSS_SERENITY_PROFILE.default_steps
            and sampler_inputs.get("cfg") == MOSS_SERENITY_PROFILE.default_cfg
            and sampler_inputs.get("scheduler") == MOSS_SERENITY_PROFILE.scheduler
            else MOSS_IMAGE_PROFILE
        )
    if selected.is_kaloscope:
        _validate_kaloscope_template(graph, selected)
        return
    expected_graph = build_moss_image_graph(selected)
    if selected.is_snapref:
        if graph != expected_graph:
            raise MossImageWorkflowError("SnapRef Moss graph differs from the server-owned template")
        return
    expected = set(expected_graph)
    if not isinstance(graph, Mapping) or {str(key) for key in graph} != expected:
        raise MossImageWorkflowError("MOSS-Image graph shape is invalid")
    required_classes = {
        "1": "UNETLoader",
        "2": "CLIPLoader",
        "3": "VAELoader",
        "4": "CLIPTextEncode",
        "5": "CLIPTextEncode",
        "6": "EmptyFlux2LatentImage",
        "8": "KSampler",
        "9": "VAEDecode",
        "10": "SaveImage",
    }
    if selected.sampling_shift is not None:
        required_classes["7"] = "ModelSamplingAuraFlow"
    elif selected.use_skip_layer_guidance:
        required_classes["7"] = "SkipLayerGuidanceDiTSimple"
    for node_id, expected_class in required_classes.items():
        node = graph.get(node_id)
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            raise MossImageWorkflowError("MOSS-Image graph contains an invalid node")
        if node.get("class_type") != expected_class:
            raise MossImageWorkflowError("MOSS-Image graph class topology is invalid")
    expected_inputs = {
        "1": {"unet_name", "weight_dtype"},
        "2": {"clip_name", "type", "device"},
        "3": {"vae_name"},
        "4": {"text", "clip"},
        "5": {"text", "clip"},
        "6": {"width", "height", "batch_size"},
        "8": {
            "seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise",
            "model",
            "positive",
            "negative",
            "latent_image",
        },
        "9": {"samples", "vae"},
        "10": {"filename_prefix", "images"},
    }
    if selected.sampling_shift is not None:
        expected_inputs["7"] = {"model", "shift", "sampling"}
    elif selected.use_skip_layer_guidance:
        expected_inputs["7"] = {"model", "double_layers", "single_layers", "start_percent", "end_percent"}
    for node_id, input_names in expected_inputs.items():
        if set(graph[node_id]["inputs"]) != input_names:
            raise MossImageWorkflowError("MOSS-Image graph input topology is invalid")
    expected_links = {
        "4": {"clip": ["2", 0]},
        "5": {"clip": ["2", 0]},
        "8": {
            "model": ["7", 0] if selected.use_skip_layer_guidance or selected.sampling_shift is not None else ["1", 0],
            "positive": ["4", 0],
            "negative": ["5", 0],
            "latent_image": ["6", 0],
        },
        "9": {"samples": ["8", 0], "vae": ["3", 0]},
        "10": {"images": ["9", 0]},
    }
    if selected.use_skip_layer_guidance or selected.sampling_shift is not None:
        expected_links["7"] = {"model": ["1", 0]}
    for node_id, links in expected_links.items():
        inputs = graph[node_id]["inputs"]
        for input_name, expected_link in links.items():
            if inputs.get(input_name) != expected_link:
                raise MossImageWorkflowError("MOSS-Image graph link is not server-owned")
    sampler = graph["8"]["inputs"]
    if sampler.get("steps") != selected.default_steps or sampler.get("cfg") != selected.default_cfg:
        raise MossImageWorkflowError("MOSS-Image profile defaults are not server-owned")
    if sampler.get("sampler_name") != selected.sampler_name or sampler.get("scheduler") != selected.scheduler:
        raise MossImageWorkflowError("MOSS-Image sampler is not server-owned")
    if sampler.get("denoise") != 1.0:
        raise MossImageWorkflowError("MOSS-Image denoise is not server-owned")
    if graph["1"]["inputs"].get("weight_dtype") != MOSS_IMAGE_WEIGHT_DTYPE:
        raise MossImageWorkflowError("MOSS-Image UNETLoader weight_dtype must stay default")
    if graph["2"]["inputs"].get("type") != MOSS_IMAGE_CLIP_TYPE:
        raise MossImageWorkflowError("MOSS-Image CLIPLoader type is not moss_image")
    if graph["6"]["inputs"].get("batch_size") != 1:
        raise MossImageWorkflowError("MOSS-Image batch_size is not server-owned")
    if selected.sampling_shift is not None:
        sampling = graph["7"]["inputs"]
        if sampling.get("shift") != selected.sampling_shift or sampling.get("sampling") != "flow":
            raise MossImageWorkflowError("MOSS-Image sampling shift is not server-owned")
    if any(
        isinstance(node, Mapping) and node.get("class_type") == "ModelSamplingSD3"
        for node in graph.values()
    ):
        raise MossImageWorkflowError("MOSS-Image native graph must not apply ModelSamplingSD3")
    if selected.use_skip_layer_guidance:
        skip = graph["7"]["inputs"]
        if (
            skip.get("single_layers") != MOSS_IMAGE_SKIP_SINGLE_LAYERS
            or skip.get("double_layers") != MOSS_IMAGE_SKIP_DOUBLE_LAYERS
            or skip.get("start_percent") != 0
            or skip.get("end_percent") != selected.slg_end_percent
        ):
            raise MossImageWorkflowError("MOSS-Image skip-layer guidance is not server-owned")
    expected_prefix = (
        BUILTIN_MOSS_SERENITY_FILENAME_PREFIX
        if selected.is_serenity
        else BUILTIN_MOSS_IMAGE_FILENAME_PREFIX
    )
    if graph["10"]["inputs"].get("filename_prefix") != expected_prefix:
        raise MossImageWorkflowError("MOSS-Image output namespace is not server-owned")
    if graph["5"]["inputs"].get("text") != selected.negative_prompt:
        raise MossImageWorkflowError("MOSS-Image negative prompt is not server-owned")


def validate_moss_image_graph(
    graph: Mapping[str, Any],
    profile: MossImageProfile | None = None,
) -> None:
    """Validate the canonical MOSS-Image graph without live capability lookup."""

    _validate_template(graph, profile)


def validate_moss_image_dmd_graph(graph: Mapping[str, Any]) -> None:
    """Validate the DMD graph and its one-evaluation model edge."""

    _validate_template(graph, MOSS_IMAGE_DMD_PROFILE)


def validate_moss_serenity_graph(graph: Mapping[str, Any]) -> None:
    """Validate Serenity Full's immutable graph."""

    _validate_template(graph, MOSS_SERENITY_PROFILE)


def validate_moss_serenity_turbo_graph(graph: Mapping[str, Any]) -> None:
    """Validate Serenity Turbo's immutable pre-LoRA graph."""

    _validate_template(graph, MOSS_SERENITY_TURBO_PROFILE)


def _validate_bindings(
    graph: Mapping[str, Any],
    runtime_bindings: Mapping[str, Any] | None,
    profile: MossImageProfile | None = None,
) -> dict[str, tuple[str, str]]:
    expected_bindings = (
        MOSS_SNAPREF_RUNTIME_BINDINGS
        if profile is not None and profile.is_snapref
        else
        MOSS_KALOSCOPE_REFERENCE_RUNTIME_BINDINGS
        if profile is not None and profile.is_kaloscope_reference
        else
        MOSS_KALOSCOPE_MIX_RUNTIME_BINDINGS
        if profile is not None and profile.is_kaloscope_mix
        else MOSS_KALOSCOPE_ARTIST_RUNTIME_BINDINGS
        if profile is not None and profile.is_kaloscope
        else MOSS_IMAGE_RUNTIME_BINDINGS
    )
    expected_names = set(expected_bindings)
    if not isinstance(runtime_bindings, Mapping):
        runtime_bindings = expected_bindings
    if set(runtime_bindings) != expected_names:
        raise MossImageWorkflowError("MOSS-Image runtime bindings are incomplete or unknown")
    result: dict[str, tuple[str, str]] = {}
    for name, raw in runtime_bindings.items():
        node_id, input_name = _binding_target(raw)
        expected = expected_bindings[name]
        if node_id != expected["node_id"] or input_name != expected["input"]:
            raise MossImageWorkflowError(
                f"MOSS-Image runtime binding target is not server-owned: {name}"
            )
        if node_id not in graph or input_name not in graph[node_id].get("inputs", {}):
            raise MossImageWorkflowError(f"MOSS-Image runtime binding target is not present: {name}")
        result[name] = (node_id, input_name)
    return result


def _number(
    value: Any,
    name: str,
    *,
    integer: bool = False,
    minimum: float | None = None,
    maximum: float | None = None,
) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise MossImageWorkflowError(f"MOSS-Image setting {name} is invalid")
    if integer and not isinstance(value, int):
        raise MossImageWorkflowError(f"MOSS-Image setting {name} must be an integer")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise MossImageWorkflowError(f"MOSS-Image setting {name} is outside the supported range")
    return value


def _live_enum(capabilities: ComfyCapabilities, class_name: str, input_name: str) -> tuple[str, ...]:
    values = (capabilities.node_input_enums or {}).get(class_name, {}).get(input_name, ())
    return tuple(str(item) for item in values)


def _resolve_profile_names(profile: MossImageProfile, capabilities: ComfyCapabilities) -> tuple[str, str, str]:
    resolved: list[str] = []
    for node, field in (
        ("UNETLoader", "unet_name"),
        ("CLIPLoader", "clip_name"),
        ("VAELoader", "vae_name"),
    ):
        value = moss_image_live_model_name(
            capabilities,
            profile,
            node=node,
            field=field,
        )
        if value is None:
            raise MossImageWorkflowError(
                f"MOSS-Image profile {field} is missing or ambiguous in the live inventory",
                code="model_missing",
            )
        resolved.append(value)
    return resolved[0], resolved[1], resolved[2]


def _safe_comfy_input_name(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 200
        or "\\" in value
        or value.startswith(("/", "\\"))
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or any(ord(char) < 0x20 for char in value)
    ):
        raise MossImageWorkflowError("Kaloscope staged reference image name is invalid", code="unsupported_reference_mode")
    return value


def _reject_references(**kwargs: Any) -> None:
    for value in kwargs.values():
        if value is None:
            continue
        if isinstance(value, (str, bytes, bytearray)):
            raise MossImageWorkflowError(
                "MOSS-Image does not accept reference images",
                code="unsupported_reference_mode",
            )
        if isinstance(value, Sequence) and len(value) == 0:
            continue
        if isinstance(value, Mapping) and len(value) == 0:
            continue
        raise MossImageWorkflowError(
            "MOSS-Image does not accept reference images",
            code="unsupported_reference_mode",
        )


def _moss_dmd_live_lora_name(
    adapter_id: str,
    capabilities: ComfyCapabilities,
    profile: MossImageProfile,
) -> str | None:
    values = (capabilities.node_input_enums or {}).get("LoraLoaderModelOnly", {}).get("lora_name", ())
    candidates = moss_image_dmd_lora_live_candidates(profile, values)
    profile_option = moss_image_dmd_lora_for_adapter(profile, adapter_id)
    if profile_option is not None:
        names = candidates.get(profile_option.adapter_id, ())
        return names[0] if len(names) == 1 else None
    allowed_names = {
        raw
        for names in candidates.values()
        for raw in names
    }
    for raw in values:
        if not isinstance(raw, str):
            continue
        if raw not in allowed_names:
            continue
        canonical = raw.replace("\\", "/")
        try:
            if comfy_lora_adapter_id(canonical) == adapter_id:
                return raw
        except ValueError:
            continue
    return None


def _moss_dmd_option_for_live_adapter(
    adapter_id: str,
    capabilities: ComfyCapabilities,
    profile: MossImageProfile,
) -> Any | None:
    """Resolve a selected live adapter back to its profile allowlist item."""

    option = moss_image_dmd_lora_for_adapter(profile, adapter_id)
    if option is not None:
        return option
    values = (capabilities.node_input_enums or {}).get("LoraLoaderModelOnly", {}).get("lora_name", ())
    candidates = moss_image_dmd_lora_live_candidates(profile, values)
    for item in profile.dmd_loras:
        for raw in candidates.get(item.adapter_id, ()):
            try:
                if comfy_lora_adapter_id(raw.replace("\\", "/")) == adapter_id:
                    return item
            except ValueError:
                continue
    return None


def _apply_moss_image_dmd_lora(
    graph: Mapping[str, Any],
    values: Mapping[str, Any],
    capabilities: ComfyCapabilities,
    *,
    profile: MossImageProfile,
) -> dict[str, Any]:
    """Bind at most one allowlisted DMD adapter to the direct model edge."""

    raw_id = values.get("lora_1_id")
    enabled = values.get("lora_1_enabled", True)
    if enabled is None:
        enabled = True
    if not isinstance(enabled, bool):
        raise MossImageWorkflowError("MOSS-Image DMD LoRA enabled flag is invalid")
    if raw_id in (None, ""):
        # An explicitly empty stack is a supported LoRA-off comparison.  A
        # missing legacy setting is also kept executable for compatibility.
        if profile.requires_dmd_lora:
            raise MossImageWorkflowError(
                "MOSS Serenity Turbo requires the lodestones MOSS-Image Base DMD LoRA",
                code="lora_missing",
            )
        return copy.deepcopy(dict(graph))
    if not isinstance(raw_id, str):
        raise MossImageWorkflowError("MOSS-Image DMD LoRA selection ID is invalid", code="lora_invalid")
    option = _moss_dmd_option_for_live_adapter(raw_id, capabilities, profile)
    if option is None:
        raise MossImageWorkflowError(
            "selected MOSS-Image DMD LoRA is not allowlisted",
            code="lora_invalid",
        )
    raw_strength = values.get("lora_1_strength", option.default_strength)
    if (
        isinstance(raw_strength, bool)
        or not isinstance(raw_strength, (int, float))
        or not math.isfinite(float(raw_strength))
        or not -2.0 <= float(raw_strength) <= 2.0
    ):
        raise MossImageWorkflowError("MOSS-Image DMD LoRA strength is invalid", code="lora_invalid")
    if profile.requires_dmd_lora and float(raw_strength) != 1.0:
        raise MossImageWorkflowError(
            "MOSS Serenity Turbo requires the Base DMD LoRA strength to stay at 1.0",
            code="lora_invalid",
        )
    if profile.requires_dmd_lora and not enabled:
        raise MossImageWorkflowError(
            "MOSS Serenity Turbo requires the Base DMD LoRA to stay enabled",
            code="lora_invalid",
        )
    if not enabled:
        return copy.deepcopy(dict(graph))
    if "LoraLoaderModelOnly" not in set(capabilities.node_classes):
        raise MossImageWorkflowError(
            "ComfyUI does not expose LoraLoaderModelOnly for MOSS-Image DMD",
            code="required_node_missing",
        )
    live_name = _moss_dmd_live_lora_name(raw_id, capabilities, profile)
    if live_name is None:
        raise MossImageWorkflowError(
            "selected MOSS-Image DMD LoRA is missing from the live inventory",
            code="lora_missing",
        )
    sampler = graph.get("8")
    if not isinstance(sampler, Mapping) or not isinstance(sampler.get("inputs"), Mapping):
        raise MossImageWorkflowError("MOSS-Image DMD sampler node is unavailable")
    expected_model_edge = ["7", 0] if profile.use_skip_layer_guidance else ["1", 0]
    if sampler["inputs"].get("model") != expected_model_edge:
        raise MossImageWorkflowError("MOSS-Image DMD sampler model edge is not server-owned")
    result = copy.deepcopy(dict(graph))
    result["__studio_moss_dmd_lora"] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {
            "model": ["1", 0],
            "lora_name": live_name,
            "strength_model": float(raw_strength),
        },
    }
    if profile.use_skip_layer_guidance:
        result["7"]["inputs"]["model"] = ["__studio_moss_dmd_lora", 0]
    else:
        result["8"]["inputs"]["model"] = ["__studio_moss_dmd_lora", 0]
    return result


def bind_moss_image_graph(
    graph: Mapping[str, Any],
    *,
    selection: ResolvedImageSelection | ImageSelectionRequest | Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
    capabilities: ComfyCapabilities,
    runtime_bindings: Mapping[str, Any] | None = None,
    reference_image_names: Sequence[str] | Mapping[str, str] | None = None,
    reference_image_name: str | None = None,
    reference_asset_ids: Sequence[str] | None = None,
    region_plan: Any | None = None,
    semantics: Any | None = None,
) -> dict[str, Any]:
    """Bind the exact MOSS-Image selection onto the immutable native graph."""

    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        raise MossImageWorkflowError("ComfyUI capability inventory is unavailable", code="comfy_unavailable")
    payload = _selection_payload(selection)
    profile = resolve_moss_image_profile(payload)
    if not is_moss_image_selection(payload) or profile is None:
        raise MossImageWorkflowError(
            "selected image workflow is not an exact MOSS-Image catalog selection",
            code="workflow_unavailable",
        )
    if not _workflow_binding_is_moss(payload, profile):
        raise MossImageWorkflowError("selected image workflow is not MOSS-Image")
    if not isinstance(graph, Mapping):
        raise MossImageWorkflowError("MOSS-Image graph is invalid")
    if not isinstance(profile, MossImageProfile):
        raise MossImageWorkflowError("MOSS-Image selection/profile identity is invalid", code="model_missing")
    _validate_template(graph, profile)
    bindings = _validate_bindings(graph, runtime_bindings, profile)
    required_nodes = {node["class_type"] for node in graph.values() if isinstance(node, Mapping)}
    required_nodes.update(moss_image_required_nodes(profile))
    missing_nodes = sorted(required_nodes - set(capabilities.node_classes))
    if missing_nodes:
        raise MossImageWorkflowError(
            f"ComfyUI is missing required MOSS-Image node: {missing_nodes[0]}",
            code="required_node_missing",
        )

    profile_missing = moss_image_missing_components(capabilities, profile)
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
        raise MossImageWorkflowError(
            f"MOSS-Image profile capability is unavailable: {missing}",
            code=code,
        )
    schema_missing = (
        moss_kaloscope_missing_capabilities(capabilities, profile)
        if profile.is_kaloscope
        else moss_image_serenity_missing_capabilities(capabilities, profile)
    )
    if schema_missing:
        missing = schema_missing[0]
        raise MossImageWorkflowError(
            f"{'Kaloscope MOSS' if profile.is_kaloscope else 'MOSS Serenity'} native node contract is unavailable: {missing}",
            code="workflow_unavailable",
        )
    clip_types = _live_enum(capabilities, "CLIPLoader", "type")
    if clip_types and MOSS_IMAGE_CLIP_TYPE not in clip_types:
        raise MossImageWorkflowError(
            "MOSS-Image CLIPLoader type enum does not contain moss_image",
            code="required_node_missing",
        )

    staged_snapref_names: tuple[str, ...] = ()
    staged_reference_name = None
    if profile.is_snapref:
        names = reference_image_names if isinstance(reference_image_names, (tuple, list)) else ()
        asset_ids = tuple(reference_asset_ids or ())
        if (
            not 1 <= len(names) == len(asset_ids) <= profile.max_reference_assets
            or any(not isinstance(asset_id, str) or re.fullmatch(r"ast_[A-Za-z0-9_-]{8,160}", asset_id) is None for asset_id in asset_ids)
            or len(set(asset_ids)) != len(asset_ids)
            or reference_image_name is not None
            or region_plan is not None
            or (semantics is not None and not semantics.empty)
        ):
            raise MossImageWorkflowError(
                "SnapRef Moss requires one to four staged character reference assets",
                code="unsupported_reference_mode",
            )
        staged_snapref_names = tuple(_safe_comfy_input_name(name) for name in names)
    elif profile.is_kaloscope_reference:
        if isinstance(reference_image_names, Mapping) or isinstance(reference_image_names, (str, bytes, bytearray)):
            raw_names = ()
            invalid_reference_names = reference_image_names is not None
        else:
            raw_names = tuple(reference_image_names or ())
            invalid_reference_names = False
        selected_reference_name = reference_image_name
        if selected_reference_name is None and len(raw_names) == 1:
            selected_reference_name = raw_names[0]
        asset_ids = tuple(reference_asset_ids or ())
        if (
            invalid_reference_names
            or
            not isinstance(selected_reference_name, str)
            or len(raw_names) > 1
            or (raw_names and raw_names != (selected_reference_name,))
            or len(asset_ids) != 1
            or not isinstance(asset_ids[0], str)
            or re.fullmatch(r"ast_[A-Za-z0-9_-]{8,160}", asset_ids[0]) is None
            or region_plan is not None
        ):
            raise MossImageWorkflowError(
                "Kaloscope reference style requires exactly one scoped reference asset",
                code="unsupported_reference_mode",
            )
        staged_reference_name = _safe_comfy_input_name(selected_reference_name)
        if semantics is not None:
            from .image_semantics import ImageGenerationSemantics

            empty_semantics = ImageGenerationSemantics().model_dump(mode="json")
            if semantics.model_dump(mode="json") != empty_semantics:
                raise MossImageWorkflowError(
                    "Kaloscope reference style does not accept subject, inpaint, vibe, or region semantics",
                    code="unsupported_feature_combination",
                )
    else:
        _reject_references(
            reference_image_names=reference_image_names,
            reference_image_name=reference_image_name,
            reference_asset_ids=reference_asset_ids,
            region_plan=region_plan,
        )
        staged_reference_name = None
        if semantics is not None:
            raise MossImageWorkflowError(
                "MOSS-Image does not support image semantics",
                code="unsupported_feature_combination",
            )
    payload_refs = payload.get("reference_asset_ids", payload.get("input_asset_ids"))
    if isinstance(payload_refs, Sequence) and not isinstance(payload_refs, (str, bytes, bytearray)) and payload_refs and not profile.max_reference_assets:
        raise MossImageWorkflowError(
            "MOSS-Image does not accept reference images",
            code="unsupported_reference_mode",
        )
    if MOSS_IMAGE_MAX_REFERENCES != 0:
        raise MossImageWorkflowError("MOSS-Image max reference contract is invalid")

    unet_name, clip_name, vae_name = _resolve_profile_names(profile, capabilities)
    values: dict[str, Any] = {}
    selected_settings = payload.get("settings", payload.get("generation_settings", {}))
    if isinstance(selected_settings, Mapping):
        values.update(selected_settings)
    elif selected_settings:
        raise MossImageWorkflowError("MOSS-Image settings must be an object")
    if settings is not None:
        if not isinstance(settings, Mapping):
            raise MossImageWorkflowError("MOSS-Image settings must be an object")
        values.update(settings)
    if profile.is_kaloscope:
        kaloscope_controls = {"style_strength"} if profile.is_kaloscope_reference else {"artist_tags"} if profile.is_kaloscope_mix else {"artist_name"}
        allowed_settings = frozenset(
            {
                "positive_prompt", "prompt", "positive", "negative_prompt", "negative",
                "width", "height", "seed", "steps", "cfg", "sampler_name",
                *kaloscope_controls,
            }
        )
    else:
        allowed_settings = _MOSS_IMAGE_ALLOWED_SETTINGS | (
            _MOSS_IMAGE_DMD_LORA_SETTINGS if profile.uses_dmd_lora else frozenset()
        )
        if profile.is_snapref:
            allowed_settings |= MOSS_SNAPREF_CONTROL_RANGES.keys()
    unknown = set(values) - allowed_settings
    if unknown:
        raise MossImageWorkflowError(f"unknown MOSS-Image image control: {min(unknown)}")
    if not profile.uses_dmd_lora and set(values) & _MOSS_IMAGE_DMD_LORA_SETTINGS:
        raise MossImageWorkflowError("MOSS-Image SFT does not accept DMD LoRA controls", code="lora_invalid")

    prompt = values.get("positive_prompt", values.get("prompt", values.get("positive", "")))
    negative = values.get(
        "negative_prompt",
        values.get("negative", _profile_value(profile, "negative_prompt", default="")),
    )
    if (
        not isinstance(prompt, str)
        or not isinstance(negative, str)
        or "\x00" in prompt
        or "\x00" in negative
        or len(prompt) > 16000
        or len(negative) > 16000
    ):
        raise MossImageWorkflowError("MOSS-Image prompt is invalid")
    if profile.is_kaloscope and not profile.is_kaloscope_reference:
        style_value = values.get("artist_tags" if profile.is_kaloscope_mix else "artist_name")
        max_style_length = 4096 if profile.is_kaloscope_mix else 256
        if (
            not isinstance(style_value, str)
            or not style_value.strip()
            or "\x00" in style_value
            or len(style_value) > max_style_length
        ):
            raise MossImageWorkflowError("Kaloscope MOSS artist selection is invalid")
    width = _number(
        values.get("width", _profile_value(profile, "default_width", default=1024)),
        "width",
        integer=True,
        minimum=64,
        maximum=4096,
    )
    height = _number(
        values.get("height", _profile_value(profile, "default_height", default=1024)),
        "height",
        integer=True,
        minimum=64,
        maximum=4096,
    )
    if width % 16 or height % 16:
        raise MossImageWorkflowError("MOSS-Image width and height must be divisible by 16")
    seed = _number(values.get("seed", 0), "seed", integer=True, minimum=0, maximum=9223372036854775807)
    steps = _number(values.get("steps", _profile_value(profile, "steps")), "steps", integer=True, minimum=1, maximum=150)
    cfg = _number(values.get("cfg", _profile_value(profile, "cfg")), "cfg", minimum=0, maximum=30)
    if profile.is_serenity and (steps != profile.default_steps or cfg != profile.default_cfg):
        preset = "Turbo" if profile.requires_dmd_lora else "Full"
        raise MossImageWorkflowError(
            f"MOSS Serenity {preset} requires fixed {profile.default_steps}-step CFG {profile.default_cfg} sampling"
        )
    if profile.is_dmd and (steps != 8 or cfg != 1.0):
        raise MossImageWorkflowError("MOSS-Image DMD requires fixed 8-step CFG 1.0 sampling")
    sampler = values.get("sampler_name", _profile_value(profile, "sampler_name"))
    if not isinstance(sampler, str) or not sampler:
        raise MossImageWorkflowError("MOSS-Image sampler is invalid")
    style_strength = MOSS_KALOSCOPE_ADAPTER_STRENGTH
    if profile.is_kaloscope_reference:
        style_strength = _number(values.get("style_strength", MOSS_KALOSCOPE_ADAPTER_STRENGTH), "style_strength", minimum=0, maximum=1)
    if profile.is_kaloscope:
        if sampler != "euler":
            raise MossImageWorkflowError("Kaloscope MOSS supports only the upstream Euler sampler")
        sampler_values = _live_enum(capabilities, "KSamplerSelect", "sampler_name")
        scheduler_values = ()
    else:
        scheduler = values.get("scheduler", _profile_value(profile, "scheduler"))
        if not isinstance(scheduler, str) or not scheduler:
            raise MossImageWorkflowError("MOSS-Image scheduler is invalid")
        if sampler != profile.sampler_name or scheduler != profile.scheduler:
            raise MossImageWorkflowError("MOSS-Image sampler does not match the selected profile")
        denoise = _number(values.get("denoise", _profile_value(profile, "denoise")), "denoise", minimum=0, maximum=1)
        if denoise != 1.0:
            raise MossImageWorkflowError("MOSS-Image denoise is fixed at the native value 1.0")
        sampler_values = _live_enum(capabilities, "KSampler", "sampler_name")
        scheduler_values = _live_enum(capabilities, "KSampler", "scheduler")
    if sampler_values and sampler not in sampler_values:
        raise MossImageWorkflowError("MOSS-Image sampler is not in the live ComfyUI enum")
    if scheduler_values and scheduler not in scheduler_values:
        raise MossImageWorkflowError("MOSS-Image scheduler is not in the live ComfyUI enum")

    result = copy.deepcopy(dict(graph))
    pairs = [
        ("unet_name", unet_name),
        ("clip_name", clip_name),
        ("vae_name", vae_name),
        ("positive_prompt", prompt),
        ("negative_prompt", negative),
        ("width", width),
        ("height", height),
        ("seed", seed),
        ("steps", steps),
        ("cfg", cfg),
        ("sampler_name", sampler),
    ]
    if profile.is_kaloscope_reference:
        pairs.append(("style_strength", style_strength))
    elif profile.is_kaloscope:
        pairs.append(("artist_tags" if profile.is_kaloscope_mix else "artist_name", style_value))
    else:
        pairs.extend((("scheduler", scheduler), ("denoise", denoise)))
    if profile.is_snapref:
        try:
            pairs.extend(normalize_moss_snapref_controls(values).items())
        except ValueError as exc:
            raise MossImageWorkflowError(str(exc)) from exc
        pairs.append(("reference_image", staged_snapref_names[0]))
        for index, name in enumerate(staged_snapref_names[1:], start=2):
            node_id = str(11 + index)
            result[node_id] = _node("LoadImage", image=name)
            result["12"]["inputs"][f"image_{index}"] = [node_id, 0]
            result["12"]["inputs"][f"mask_{index}"] = [node_id, 1]
    for key, value in pairs:
        node_id, input_name = bindings[key]
        result[node_id]["inputs"][input_name] = value
    if profile.is_kaloscope:
        result["4"]["inputs"]["checkpoint"] = profile.adapter_filename
        if not profile.is_kaloscope_reference:
            result["5"]["inputs"]["bank"] = profile.artist_bank_filename
    if staged_reference_name is not None:
        result["6"]["inputs"]["image"] = staged_reference_name
    if profile.uses_dmd_lora:
        result = _apply_moss_image_dmd_lora(
            result,
            values,
            capabilities,
            profile=profile,
        )
    return result


def _require_exact_workflow_key(family_id: str | None) -> str:
    key = str(family_id or MOSS_IMAGE_WORKFLOW)
    if key not in {
        MOSS_IMAGE_WORKFLOW,
        MOSS_SERENITY_WORKFLOW,
        MOSS_KALOSCOPE_ARTIST_WORKFLOW,
        MOSS_KALOSCOPE_MIX_WORKFLOW,
        MOSS_KALOSCOPE_REFERENCE_WORKFLOW,
    }:
        raise MossImageWorkflowError(
            "unknown MOSS-Image workflow key",
            code="workflow_unavailable",
        )
    return key


async def ensure_builtin_moss_image_workflow(
    registry: Any | None = None,
    *,
    workflow_registry: Any | None = None,
    family_id: str | None = None,
    scope: Any | None = None,
    adapter: Any | None = None,
    idempotency_key: str = "builtin-image-moss-image-v1",
) -> Any:
    """Ensure the immutable base and DMD definitions exist independently."""

    del adapter
    _require_exact_workflow_key(family_id)
    registry = registry or workflow_registry
    selected_workflow = str(family_id or MOSS_IMAGE_WORKFLOW)
    if selected_workflow == MOSS_SERENITY_WORKFLOW:
        variants = (
            (MOSS_SERENITY_PROFILE, BUILTIN_MOSS_SERENITY_WORKFLOW_DEFINITION_ID, idempotency_key),
            (
                MOSS_SERENITY_TURBO_PROFILE,
                BUILTIN_MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID,
                f"{idempotency_key}-turbo-8",
            ),
        )
    elif selected_workflow == MOSS_KALOSCOPE_ARTIST_WORKFLOW:
        variants = (
            (
                MOSS_KALOSCOPE_ARTIST_PROFILE,
                MOSS_KALOSCOPE_ARTIST_WORKFLOW_DEFINITION_ID,
                idempotency_key,
            ),
        )
    elif selected_workflow == MOSS_KALOSCOPE_MIX_WORKFLOW:
        variants = (
            (
                MOSS_KALOSCOPE_MIX_PROFILE,
                MOSS_KALOSCOPE_MIX_WORKFLOW_DEFINITION_ID,
                idempotency_key,
            ),
        )
    elif selected_workflow == MOSS_KALOSCOPE_REFERENCE_WORKFLOW:
        variants = (
            (
                MOSS_KALOSCOPE_REFERENCE_PROFILE,
                MOSS_KALOSCOPE_REFERENCE_WORKFLOW_DEFINITION_ID,
                idempotency_key,
            ),
        )
    else:
        variants = (
            (MOSS_IMAGE_PROFILE, BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID, idempotency_key),
            (
                MOSS_IMAGE_DMD_PROFILE,
                BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID,
                f"{idempotency_key}-dmd-8",
            ),
            (
                MOSS_RAEL_CANDIDATE,
                MOSS_RAEL_CANDIDATE.workflow_definition_id,
                f"{idempotency_key}-moss-rael",
            ),
            (
                MOSS_SNAPREF_PROFILE,
                MOSS_SNAPREF_PROFILE.workflow_definition_id,
                f"{idempotency_key}-snapref-moss-pre1",
            ),
        )
    definitions = tuple(
        (profile, definition_id, key, builtin_moss_image_workflow_definition(profile))
        for profile, definition_id, key in variants
    )
    if registry is None:
        return definitions[0][3]
    if isinstance(registry, WorkflowRegistry):
        records: list[Any] = []
        for _profile, definition_id, _key, definition in definitions:
            versions = getattr(registry, "_definitions", {}).get(definition_id, ())
            record = next((item for item in versions if item.definition == definition), None)
            records.append(record or registry.register(definition, definition_id=definition_id))
        return records[0]
    reader = getattr(registry, "list_definitions", None)
    getter = getattr(registry, "get_version", None)
    if scope is not None and not scope.can_admin():
        if not callable(reader) or not callable(getter):
            raise ScopeViolation("registered MOSS-Image workflow is unavailable")
        from .image_workflows import _read_registered_builtin

        for _profile, _definition_id, _key, definition in definitions:
            try:
                return await _read_registered_builtin(registry, scope, definition)
            except ScopeViolation:
                continue
        raise ScopeViolation("registered MOSS-Image workflow is unavailable")
    create_definition = getattr(registry, "create_definition", None)
    if callable(create_definition):
        if scope is None:
            raise ValueError("scope is required for a durable workflow registry")
        results: list[Any] = []
        for _profile, _definition_id, key, definition in definitions:
            if callable(reader) and callable(getter):
                from .image_workflows import _read_registered_builtin

                try:
                    results.append(await _read_registered_builtin(registry, scope, definition))
                    continue
                except ScopeViolation:
                    pass
            payload = definition.model_dump(mode="json")
            result = create_definition(scope, payload, idempotency_key=key)
            results.append(await result if inspect.isawaitable(result) else result)
        return results[0]
    register = getattr(registry, "register", None)
    if callable(register):
        records = []
        for _profile, definition_id, _key, definition in definitions:
            result = register(definition, definition_id=definition_id)
            records.append(await result if inspect.isawaitable(result) else result)
        return records[0]
    raise TypeError("unsupported workflow registry")


__all__ = [
    "BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID",
    "BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_NAME",
    "BUILTIN_MOSS_IMAGE_FILENAME_PREFIX",
    "BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID",
    "BUILTIN_MOSS_IMAGE_WORKFLOW_NAME",
    "BUILTIN_MOSS_KALOSCOPE_FILENAME_PREFIX",
    "BUILTIN_MOSS_SERENITY_FILENAME_PREFIX",
    "BUILTIN_MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID",
    "BUILTIN_MOSS_SERENITY_TURBO_WORKFLOW_NAME",
    "BUILTIN_MOSS_SERENITY_WORKFLOW_DEFINITION_ID",
    "BUILTIN_MOSS_SERENITY_WORKFLOW_NAME",
    "MOSS_IMAGE_MAX_REFERENCES",
    "MOSS_IMAGE_RUNTIME_BINDINGS",
    "MOSS_KALOSCOPE_ARTIST_RUNTIME_BINDINGS",
    "MOSS_KALOSCOPE_MIX_RUNTIME_BINDINGS",
    "MOSS_KALOSCOPE_REFERENCE_RUNTIME_BINDINGS",
    "MOSS_IMAGE_WORKFLOW",
    "MOSS_KALOSCOPE_ARTIST_WORKFLOW",
    "MOSS_KALOSCOPE_MIX_WORKFLOW",
    "MOSS_KALOSCOPE_REFERENCE_WORKFLOW",
    "MossImageWorkflowError",
    "bind_moss_image_graph",
    "build_builtin_moss_image_graph",
    "build_moss_image_dmd_graph",
    "build_moss_image_graph",
    "build_moss_kaloscope_graph",
    "build_moss_image_t2i_graph",
    "build_moss_serenity_graph",
    "build_moss_serenity_turbo_graph",
    "builtin_moss_image_workflow_definition",
    "ensure_builtin_moss_image_workflow",
    "validate_moss_image_dmd_graph",
    "validate_moss_image_graph",
    "validate_moss_serenity_graph",
    "validate_moss_serenity_turbo_graph",
]
