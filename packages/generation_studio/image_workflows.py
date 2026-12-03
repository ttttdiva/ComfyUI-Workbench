"""Code-owned standard ComfyUI workflows for Generation Studio images."""

from __future__ import annotations

import copy
import hashlib
import inspect
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .anima_reference import (
    INPAINT_FILENAME as ANIMA_INPAINT_PATCH_FILENAME,
)
from .anima_reference import (
    INPAINT_ID as ANIMA_INPAINT_PATCH_ID,
)
from .anima_reference import (
    INPAINT_SHA256 as ANIMA_INPAINT_PATCH_SHA256,
)
from .anima_reference import (
    PATCHES as ANIMA_REFERENCE_PATCHES,
)
from .anima_reference import (
    AnimaReferenceError,
    add_inpaint_reference_mask,
    attest_inpaint_reference,
    reject_retired_inpaint_request,
)
from .comfy import (
    ComfyCapabilities,
    ComfyModelPatchAttestation,
    comfy_checkpoint_name_for_model,
    comfy_lora_adapter_id,
    comfy_lora_name_for_adapter,
    comfy_model_patch_attestation,
    comfy_sampler_name_for_option,
    comfy_sampler_options,
    comfy_scheduler_name_for_option,
    comfy_scheduler_options,
)
from .domain import IdempotencyConflict, ScopeViolation
from .ph3_image_workflows import ensure_builtin_ph3_image_workflow
from .ph3_image_profiles import PH3_IMAGE_WORKFLOW
from .flux3_klein_workflows import (
    BUILTIN_FLUX3_KLEIN_FILENAME_PREFIX,
    BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID,
    BUILTIN_FLUX3_KLEIN_WORKFLOW_NAME,
    FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS,
    FLUX3_KLEIN_MAX_REFERENCES,
    FLUX3_KLEIN_RUNTIME_BINDINGS,
    FLUX3_KLEIN_T2I_RUNTIME_BINDINGS,
    FLUX3_KLEIN_WORKFLOW,
    FLUX3_KLEIN_WORKFLOW_KEYS,
    Flux3KleinWorkflowError,
    build_builtin_flux3_klein_graph,
    build_flux3_klein_graph,
    build_flux3_klein_image_edit_graph,
    build_flux3_klein_t2i_graph,
    builtin_flux3_klein_workflow_definition,
    ensure_builtin_flux3_klein_workflow,
    validate_flux3_klein_graph,
)
from .flux3_klein_workflows import (
    bind_flux3_klein_image_graph as _bind_flux3_klein_image_graph,
)
from .qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_OPERATIONS,
    QWEN_IMAGE21_COMFY_PROFILES,
    QwenImage21ComfyProfile,
    qwen_image21_comfy_workflow_key,
)
from .qwen_image21_comfy_workflows import (
    QwenImage21ComfyWorkflowError,
    ensure_builtin_qwen_image21_comfy_workflow,
)
from .image_catalog import ImageAvailabilityIssue, ImageSelectionRequest, ResolvedImageSelection
from .image_profile_rules import (
    ANIMA_LAVENDER_EXTRA_NODES,
    ANIMA_LAVENDER_NODE_INPUTS,
    ANIMA_LAVENDER_V1_EXTRA_NODES,
    ANIMA_LAVENDER_V1_NODE_INPUTS,
    ANIMA_LAVENDER_WORKFLOW,
    anima_inventory_matches,
    anima_profile_for_checkpoint,
)
from .image_quality import (
    IMAGE_QUALITY_ALLOWED_SETTINGS,
    ImageQualityBindingError,
    apply_image_quality_passes,
)
from .image_semantics import (
    ImageGenerationSemantics,
)
from .lavender_caption import LAVENDER_CAPTION_FORMAT, format_lavender_caption
from .anima_reference import V2_MODE, V2_FILENAME, inspect_reference_v2
from .anima_role_ref_kv import ROLE_REF_KV_MODES, ROLE_REF_KV_V2, ROLE_REF_KV_SDPOSE, inspect_role_ref_kv, add_sdpose_chain
from .snapref import ADAPTERS as SNAPREF_ADAPTERS, SNAPREF_ADAPTER_ID, SNAPREF_MODE, V2S_MODE as SNAPREF_V2S_MODE, V2S_MODES as SNAPREF_V2S_MODES, V2S_SETTING_KEYS, inspect_snapref, inspect_snapref_v2s
from .moss_image_workflows import (
    BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID,
    BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_NAME,
    BUILTIN_MOSS_IMAGE_FILENAME_PREFIX,
    BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID,
    BUILTIN_MOSS_IMAGE_WORKFLOW_NAME,
    MOSS_IMAGE_RUNTIME_BINDINGS,
    MOSS_IMAGE_WORKFLOW,
    MOSS_KALOSCOPE_ARTIST_WORKFLOW,
    MOSS_KALOSCOPE_MIX_WORKFLOW,
    MOSS_KALOSCOPE_REFERENCE_WORKFLOW,
    MOSS_SERENITY_WORKFLOW,
    MossImageWorkflowError,
    build_moss_image_dmd_graph,
    builtin_moss_image_workflow_definition,
    ensure_builtin_moss_image_workflow,
)
from .moss_image_workflows import (
    bind_moss_image_graph as _bind_moss_image_graph,
)
from .regional_conditioning import (
    DEFAULT_HORIZONTAL_OVERLAP,
    DEFAULT_REGIONAL_STRENGTH,
    MASK_HORIZONTAL_OVERLAP,
    MASK_REGIONAL_STRENGTH,
    REGIONAL_AREA_NODE_CLASSES,
    REGIONAL_MASK_NODE_CLASSES,
    RegionalConditioningError,
    RegionalConditioningMode,
    apply_local_regional_conditioning,
    build_regional_conditioning_plan,
)
from .regional_conditioning import (
    LOCAL_REGIONAL_MAX_CHARACTERS as REGIONAL_MAX_CHARACTERS,
)
from .workflow import (
    WorkflowDefinitionInput,
    WorkflowRegistry,
    canonical_json,
    definition_semantic_payload,
)

BUILTIN_IMAGE_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_sdxl"
BUILTIN_IMAGE_WORKFLOW_NAME = "Generation Studio SDXL / Illustrious"
BUILTIN_CHECKPOINT_PLACEHOLDER = "__studio_checkpoint__"
BUILTIN_FILENAME_PREFIX = "codex_validation/generation_studio"
BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_anima"
BUILTIN_ANIMA_WORKFLOW_NAME = "Generation Studio Anima / Cat Tower"
BUILTIN_ANIMA_CHECKPOINT_PLACEHOLDER = "__studio_anima_checkpoint__"
BUILTIN_ANIMA_FILENAME_PREFIX = "codex_validation/generation_studio_anima"
ANIMA_REFERENCE_MODE_NONE = "none"
ANIMA_REFERENCE_MODE_LLLITE = "anima_lllite"
ANIMA_REFERENCE_PATCH_ID = "anima_lllite_v1"
ANIMA_REFERENCE_PATCH_FILENAME = "anima-lllite-any-test-like-v2.safetensors"

# Node IDs are part of the code-owned definition. Worker code consumes this
# declaration instead of scattering node IDs throughout execution branches.
SDXL_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    "checkpoint": {"node_id": "1", "input": "ckpt_name"},
    "positive_prompt": {"node_id": "2", "input": "text"},
    "negative_prompt": {"node_id": "3", "input": "text"},
    "width": {"node_id": "4", "input": "width"},
    "height": {"node_id": "4", "input": "height"},
    "seed": {"node_id": "5", "input": "seed"},
    "steps": {"node_id": "5", "input": "steps"},
    "cfg": {"node_id": "5", "input": "cfg"},
    "sampler_name": {"node_id": "5", "input": "sampler_name"},
    "scheduler": {"node_id": "5", "input": "scheduler"},
    "denoise": {"node_id": "5", "input": "denoise"},
}
BUILTIN_IMAGE_RUNTIME_BINDINGS = SDXL_RUNTIME_BINDINGS
IMAGE_RUNTIME_BINDINGS = SDXL_RUNTIME_BINDINGS
ANIMA_RUNTIME_BINDINGS: dict[str, dict[str, str]] = {
    "checkpoint": {"node_id": "1", "input": "unet_name"},
    "positive_prompt": {"node_id": "4", "input": "text"},
    "negative_prompt": {"node_id": "5", "input": "text"},
    "width": {"node_id": "6", "input": "width"},
    "height": {"node_id": "6", "input": "height"},
    "seed": {"node_id": "7", "input": "seed"},
    "steps": {"node_id": "7", "input": "steps"},
    "cfg": {"node_id": "7", "input": "cfg"},
    "sampler_name": {"node_id": "7", "input": "sampler_name"},
    "scheduler": {"node_id": "7", "input": "scheduler"},
    "denoise": {"node_id": "7", "input": "denoise"},
}
BUILTIN_ANIMA_RUNTIME_BINDINGS = ANIMA_RUNTIME_BINDINGS
BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_anima_lavender"
BUILTIN_LAVENDER_WORKFLOW_NAME = "Generation Studio Anima / Lavender official"
LAVENDER_RUNTIME_BINDINGS = {
    **ANIMA_RUNTIME_BINDINGS,
    "positive_prompt": {"node_id": "11", "input": "image_description"},
}
_STANDARD_NODE_CLASSES = {
    "CheckpointLoaderSimple",
    "CLIPTextEncode",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
}
# Legacy area conditioning classes remain the compatibility fallback for
# runtimes that do not expose the server-owned full-canvas mask nodes.  The
# immutable registry graph remains the ordinary seven nodes; either set is
# required only when structured Character semantics are present at bind time.
LOCAL_REGIONAL_NODE_CLASSES = REGIONAL_AREA_NODE_CLASSES
LOCAL_REGIONAL_MAX_CHARACTERS = REGIONAL_MAX_CHARACTERS
UNSUPPORTED_FEATURE_COMBINATION_CODE = "unsupported_feature_combination"
LOCAL_REGIONAL_INPAINT_ERROR = (
    "regional character conditioning cannot be combined with local inpainting"
)
_EXPECTED_NODE_CLASSES = {
    "1": "CheckpointLoaderSimple",
    "2": "CLIPTextEncode",
    "3": "CLIPTextEncode",
    "4": "EmptyLatentImage",
    "5": "KSampler",
    "6": "VAEDecode",
    "7": "SaveImage",
}
_EXPECTED_INPUT_KEYS = {
    "1": {"ckpt_name"},
    "2": {"text", "clip"},
    "3": {"text", "clip"},
    "4": {"width", "height", "batch_size"},
    "5": {"seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "model", "positive", "negative", "latent_image"},
    "6": {"samples", "vae"},
    "7": {"filename_prefix", "images"},
}
# The local Canvas inpaint path extends the immutable seven-node SDXL graph
# at worker bind time.  These IDs are deliberately outside the scalar runtime
# binding map: the browser can select a model/settings envelope, but it cannot
# supply or redirect the source/mask graph.
_INPAINT_NODE_CLASSES = {
    "8": "LoadImage",
    "9": "LoadImage",
    "10": "ImageToMask",
    "11": "VAEEncode",
    "12": "SetLatentNoiseMask",
    "13": "ImageCompositeMasked",
}
_INPAINT_INPUT_KEYS = {
    "8": {"image"},
    "9": {"image"},
    "10": {"image", "channel"},
    "11": {"pixels", "vae"},
    "12": {"samples", "mask"},
    "13": {"destination", "source", "x", "y", "resize_source", "mask"},
}
# ``size_preset_id`` is a provider-neutral UI control.  It is validated by
# the API/catalog layer and deliberately does not bind a Comfy node input, but
# it remains in the immutable request settings envelope.
IMAGE_LORA_MAX_COUNT = 4
_IMAGE_LORA_SETTINGS = frozenset(
    key
    for slot in range(1, IMAGE_LORA_MAX_COUNT + 1)
    for key in (f"lora_{slot}_id", f"lora_{slot}_strength", f"lora_{slot}_enabled")
)
_ALLOWED_SETTINGS = frozenset(SDXL_RUNTIME_BINDINGS) | _IMAGE_LORA_SETTINGS | IMAGE_QUALITY_ALLOWED_SETTINGS | frozenset({"prompt", "negative", "positive", "negative_prompt", "checkpoint", "size_preset_id", "accept_metered_generation", "metered", "variation_frame_provenance"})
_ANIMA_ALLOWED_SETTINGS = frozenset(ANIMA_RUNTIME_BINDINGS) | _IMAGE_LORA_SETTINGS | IMAGE_QUALITY_ALLOWED_SETTINGS | frozenset(
    {
        "prompt",
        "negative",
        "positive",
        "negative_prompt",
        "checkpoint",
        "size_preset_id",
        "accept_metered_generation",
        "metered",
        # Reference controls are semantic IDs/values only.  The concrete
        # patch filename never crosses the API/domain boundary.
        "reference_mode",
        "reference_role_ref_kv_strength",
        "reference_v2_strength", "reference_v2_guidance", "reference_v2_end", "reference_v2_correction",
        "reference_patch_id",
        "reference_strength",
        "reference_start_percent",
        "reference_end_percent",
        "variation_frame_provenance",
    }
) | V2S_SETTING_KEYS


QWEN_IMAGE21_COMFY_WORKFLOW_KEYS: frozenset[str] = frozenset(
    qwen_image21_comfy_workflow_key(profile, operation)
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values()
    for operation in QWEN_IMAGE21_COMFY_OPERATIONS
)
_QWEN_IMAGE21_COMFY_KEY_TARGETS: dict[str, tuple[QwenImage21ComfyProfile, str]] = {
    qwen_image21_comfy_workflow_key(profile, operation): (profile, operation)
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values()
    for operation in QWEN_IMAGE21_COMFY_OPERATIONS
}


class ImageWorkflowBindingError(ValueError):
    """Typed fail-closed error raised before a Comfy queue submission."""

    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code
        self.issue = ImageAvailabilityIssue(
            code=code,
            message=message,
            action=("Refresh the catalog and choose an available checkpoint." if code == "model_missing" else "Check the local ComfyUI workflow capabilities."),
        )


def build_sdxl_image_graph() -> dict[str, Any]:
    """Return the minimal standard-node SDXL graph template.

    The placeholder checkpoint is replaced only by the server binder after an
    exact live enum lookup.  No Impact Pack, FaceDetailer, or custom node is a
    dependency of ordinary image generation.
    """

    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": BUILTIN_CHECKPOINT_PLACEHOLDER}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 28, "cfg": 7.0, "sampler_name": "euler", "scheduler": "normal", "denoise": 1.0, "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": BUILTIN_FILENAME_PREFIX, "images": ["6", 0]}},
    }


def build_sdxl_inpaint_graph() -> dict[str, Any]:
    """Return the server-owned SDXL inpaint graph shape.

    The registry stores :func:`build_sdxl_image_graph` as the immutable
    workflow template.  The worker adds these nodes only after resolving and
    verifying the source and mask assets.  Keeping this helper available makes
    the complete graph shape inspectable in contract tests without making the
    staged input names part of the registry or HTTP payload.

    Source and mask dimensions are required to match and are not resized.
    ``ImageCompositeMasked.resize_source`` is therefore always ``False``;
    the decoded result is composited over the untouched source so pixels
    outside the mask remain exactly the source image.
    """

    graph = build_sdxl_image_graph()
    graph.update(
        {
            "8": {"class_type": "LoadImage", "inputs": {"image": "__studio_inpaint_source__"}},
            "9": {"class_type": "LoadImage", "inputs": {"image": "__studio_inpaint_mask__"}},
            "10": {"class_type": "ImageToMask", "inputs": {"image": ["9", 0], "channel": "red"}},
            "11": {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}},
            "12": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["11", 0], "mask": ["10", 0]}},
            "13": {
                "class_type": "ImageCompositeMasked",
                "inputs": {
                    "destination": ["8", 0],
                    "source": ["6", 0],
                    "x": 0,
                    "y": 0,
                    "resize_source": False,
                    "mask": ["10", 0],
                },
            },
        }
    )
    graph["5"]["inputs"]["latent_image"] = ["12", 0]
    graph["7"]["inputs"]["images"] = ["13", 0]
    return graph


# Concise aliases used by existing graph-oriented tests/callers.
build_sdxl_graph = build_sdxl_image_graph
build_builtin_sdxl_graph = build_sdxl_image_graph


def builtin_sdxl_workflow_definition() -> WorkflowDefinitionInput:
    """Build the immutable server-owned Workflow Registry definition."""

    return WorkflowDefinitionInput(
        name=BUILTIN_IMAGE_WORKFLOW_NAME,
        description="Standard SDXL image generation without optional custom nodes.",
        input_slots=("positive_prompt", "negative_prompt", "width", "height", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "checkpoint"),
        output_slots=("image",),
        required_capabilities=tuple(sorted(_STANDARD_NODE_CLASSES)),
        runtime_bindings=copy.deepcopy(SDXL_RUNTIME_BINDINGS),
        graph_template=build_sdxl_image_graph(),
    )


build_builtin_image_workflow_definition = builtin_sdxl_workflow_definition


def build_anima_image_graph() -> dict[str, Any]:
    """Return the code-owned Anima CatTower text-to-image graph.

    The local Anima bundle consists of a diffusion UNET, Qwen text encoder,
    and Qwen VAE.  The optional Anima LLLite patch is reserved for reference
    image conditioning; ordinary text-to-image deliberately uses the same
    seven standard execution stages plus the Anima-specific loaders.
    """

    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": BUILTIN_ANIMA_CHECKPOINT_PLACEHOLDER, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": 1536, "height": 1280, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"seed": 0, "steps": 30, "cfg": 4.0, "sampler_name": "er_sde", "scheduler": "simple", "denoise": 1.0, "model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]}},
        "8": {"class_type": "VAEDecode", "inputs": {"samples": ["7", 0], "vae": ["3", 0]}},
        "9": {"class_type": "SaveImage", "inputs": {"filename_prefix": BUILTIN_ANIMA_FILENAME_PREFIX, "images": ["8", 0]}},
    }


SNAPREF_REFERENCE_IMAGE_PLACEHOLDER = "__SERVER_OWNED_SNAPREF_REFERENCE_IMAGE__"
SNAPREF_ADAPTER_PLACEHOLDER = "__SERVER_OWNED_SNAPREF_ADAPTER__"


def build_anima_snapref_image_graph() -> dict[str, Any]:
    """固定char参照の未bind graph。参照画像は新規latentへ接続しない。"""
    graph = build_anima_image_graph()
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": SNAPREF_REFERENCE_IMAGE_PLACEHOLDER}}
    graph["11"] = {
        "class_type": "SnapRef",
        "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "vae": ["3", 0],
            "image": ["10", 0], "adapter": SNAPREF_ADAPTER_PLACEHOLDER,
            "mode": "char", "ref_in_uncond": False, "ref_megapixels": 1.0,
            "strength": 0.0, "ref_caption": "", "ref_guidance_on": False,
            "ref_guidance": 4.5, "ref_end": 1.0,
        },
    }
    graph["7"]["inputs"]["model"] = ["11", 0]
    return graph


def build_lavender_image_graph() -> dict[str, Any]:
    """作者基本workflowのCFGZeroStar/caption経路を別の不変定義にする。

    出典: Johnny-Z/Anima-Light-Lavender / anima.json,
    commit 28bffb64500395361020adc25d056a55ed1f48cc。
    PreviewAnyは文字列pass-throughなので省略。外部LLM拡張とサンプル文は含めない。
    寸法はカード推奨1280²、batchはWorkbenchの1 Run = 1画像契約を保持する。
    """
    graph = build_anima_image_graph()
    graph["6"]["inputs"].update(width=1280, height=1280)
    graph["7"]["inputs"].update(steps=25, sampler_name="euler", model=["10", 0])
    graph["10"] = {"class_type": "CFGZeroStar", "inputs": {"model": ["1", 0]}}
    graph["11"] = {
        "class_type": "DanbooruCaptionJSON",
        "inputs": {
            "year": 2025, "preference_level": "best", "artist": "", "copyright": "",
            "character": "", "image_description": "", "extra_tags": "",
        },
    }
    graph["4"]["inputs"]["text"] = ["11", 0]
    return graph


def builtin_lavender_workflow_definition() -> WorkflowDefinitionInput:
    """保存済みv1の不変定義。新規実行はcore caption版を登録する。"""
    base = builtin_anima_workflow_definition()
    return base.model_copy(update={
        "name": BUILTIN_LAVENDER_WORKFLOW_NAME,
        "description": "Lavender作者基本workflowのCFGZeroStarとDanbooruCaptionJSONを使用。実runtime検証は別途必要。",
        "required_capabilities": base.required_capabilities + ANIMA_LAVENDER_V1_EXTRA_NODES,
        "runtime_bindings": copy.deepcopy(LAVENDER_RUNTIME_BINDINGS),
        "graph_template": build_lavender_image_graph(),
    })


def build_lavender_core_image_graph() -> dict[str, Any]:
    """captionを73で確定して渡すv2。既存Comfy core nodeだけを使う。"""
    graph = build_lavender_image_graph()
    del graph["11"]
    graph["4"]["inputs"]["text"] = ""
    return graph


def builtin_lavender_core_workflow_definition() -> WorkflowDefinitionInput:
    base = builtin_lavender_workflow_definition()
    return base.model_copy(update={
        "description": f"Lavender v2: 作者captionの文字列契約{LAVENDER_CAPTION_FORMAT}を73で独立変換し、既存core CLIPTextEncodeとCFGZeroStarへ渡す。実runtime検証は別途必要。",
        "required_capabilities": builtin_anima_workflow_definition().required_capabilities + ANIMA_LAVENDER_EXTRA_NODES,
        "runtime_bindings": copy.deepcopy(ANIMA_RUNTIME_BINDINGS),
        "graph_template": build_lavender_core_image_graph(),
    })


async def _read_registered_builtin(
    registry: Any, scope: Any, definition: WorkflowDefinitionInput
) -> Any:
    """限定実行は同一scopeのコード由来immutable版を読むだけにする。"""
    lister = getattr(registry, "list_definitions", None)
    getter = getattr(registry, "get_version", None)
    if not callable(lister) or not callable(getter):
        raise ScopeViolation("registered builtin workflow is unavailable")
    semantic_hash = hashlib.sha256(
        canonical_json(definition_semantic_payload(definition)).encode()
    ).hexdigest()
    graph_hash = hashlib.sha256(
        canonical_json(WorkflowRegistry._compile(definition, server_values={})).encode()
    ).hexdigest()
    rows = lister(scope)
    rows = await rows if inspect.isawaitable(rows) else rows
    for row in rows:
        if not isinstance(row, Mapping) or any(
            row.get(key) != getattr(scope, key) for key in ("workspace_id", "project_id")
        ):
            continue
        for version in reversed(row.get("versions", ())):
            if (
                not isinstance(version, Mapping)
                or version.get("immutable") is not True
                or version.get("definition_hash") != semantic_hash
            ):
                continue
            result = getter(scope, version["workflow_version_id"])
            result = await result if inspect.isawaitable(result) else result
            if not isinstance(result, Mapping) or any(
                result.get(key) != getattr(scope, key) for key in ("workspace_id", "project_id")
            ):
                continue
            if (
                result.get("immutable") is not True
                or result.get("definition_hash") != semantic_hash
                or result.get("compiled_graph_hash") != graph_hash
                or result.get("compiler_version") != getattr(registry, "compiler_version", None)
            ):
                continue
            try:
                stored = WorkflowDefinitionInput.model_validate(result.get("studio_definition"))
            except ValueError:
                continue
            if (
                hashlib.sha256(
                    canonical_json(definition_semantic_payload(stored)).encode()
                ).hexdigest()
                != semantic_hash
            ):
                continue
            if (
                hashlib.sha256(canonical_json(result.get("compiled_graph")).encode()).hexdigest()
                != graph_hash
            ):
                continue
            return result
    # 欠落や古い版を一般worker/editorが登録・修復する権限は付けない。
    raise ScopeViolation("registered builtin workflow is unavailable")


async def _ensure_lavender_core_version(registry: Any, *, scope: Any, adapter: Any) -> Any:
    """旧v1の内容を保ったまま、通常registryで独立したimmutable v2を追加する。"""
    desired = builtin_lavender_core_workflow_definition()
    if registry is None:
        return desired
    if isinstance(registry, WorkflowRegistry):
        versions = registry._definitions.get(BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID, ())
        for version in versions:
            if version.definition == desired:
                return version
        if not versions:
            registry.register(builtin_lavender_workflow_definition(), definition_id=BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID)
        return registry.register(desired, definition_id=BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID)
    if scope is not None and not scope.can_admin():
        return await _read_registered_builtin(registry, scope, desired)
    create_definition = getattr(registry, "create_definition", None)
    create_version = getattr(registry, "create_version", None)
    if callable(create_definition) and callable(create_version):
        if scope is None:
            raise RuntimeError("Lavender v2 requires a scoped immutable version registry")
        original = builtin_lavender_workflow_definition().model_dump(mode="json")
        # 新scopeのv1 IDはregistryに発行させる。旧版が固定IDを含む
        # receiptを持つscopeだけ、後段のdigest fallbackで旧payloadをreplayする。
        try:
            result = create_definition(scope, original, idempotency_key="builtin-image-anima-lavender-v1", adapter=adapter)
            v1 = await result if inspect.isawaitable(result) else result
        except (TypeError, KeyError, ValueError) as exc:
            # APIの旧signature互換retryへ流して別familyのgraphを作らない。
            raise RuntimeError("Lavender immutable workflow registration failed") from exc
        except IdempotencyConflict:
            legacy_payload = {**original, "definition_id": BUILTIN_LAVENDER_WORKFLOW_DEFINITION_ID}
            try:
                result = create_definition(scope, legacy_payload, idempotency_key="builtin-image-anima-lavender-v1", adapter=adapter)
                v1 = await result if inspect.isawaitable(result) else result
            except (TypeError, KeyError, ValueError) as exc:
                raise RuntimeError("Lavender immutable workflow registration failed") from exc
        if isinstance(v1, Mapping):
            definition_id = v1.get("workflow_definition_id") or v1.get("definition_id")
        else:
            definition_id = getattr(v1, "workflow_definition_id", None) or getattr(v1, "definition_id", None)
        if not isinstance(definition_id, str) or not definition_id:
            raise RuntimeError("Lavender immutable workflow registration returned no definition ID")
        try:
            result = create_version(scope, definition_id, desired.model_dump(mode="json"), idempotency_key="builtin-image-anima-lavender-v2-caption1", adapter=adapter)
            return await result if inspect.isawaitable(result) else result
        except (TypeError, KeyError, ValueError) as exc:
            raise RuntimeError("Lavender immutable workflow registration failed") from exc
    raise RuntimeError("Lavender v2 requires an immutable version registry")


def _anima_reference_error(message: str) -> ImageWorkflowBindingError:
    """Construct the stable fail-closed error used for LLLite references."""

    return ImageWorkflowBindingError(message, code="unsupported_reference_mode")


def _safe_staged_image_name(value: Any, *, context: str = "Anima reference image staging") -> str:
    """Validate the adapter-returned Comfy input name before graph binding.

    ``LoadImage.image`` accepts a Comfy input-relative name, never a local
    path.  The adapter already rejects unsafe upload names; repeating the
    bounded check here keeps the graph binder safe for direct/unit callers.
    """

    def invalid(message: str) -> None:
        if context == "Anima reference image staging":
            raise _anima_reference_error(message)
        raise ImageWorkflowBindingError(message, code="unsupported_reference_mode")

    if not isinstance(value, str) or not value or len(value) > 200:
        invalid(f"{context} returned an invalid input name")
    if "\\" in value or value.startswith(("/", "\\")) or any(part in {"", ".", ".."} for part in value.split("/")):
        invalid(f"{context} returned an unsafe input name")
    if any(ord(char) < 0x20 for char in value):
        invalid(f"{context} returned an unsafe input name")
    if context.startswith("inpaint") and (
        re.match(r"^[A-Za-z]:", value)
        or value.startswith(("ast_", "outv_"))
    ):
        invalid(f"{context} returned an unsafe input name")
    return value


def builtin_anima_workflow_definition() -> WorkflowDefinitionInput:
    """Build the immutable server-owned Anima CatTower definition."""

    return WorkflowDefinitionInput(
        name=BUILTIN_ANIMA_WORKFLOW_NAME,
        description="Anima CatTower text-to-image using the local Qwen encoder and VAE.",
        input_slots=("positive_prompt", "negative_prompt", "width", "height", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "checkpoint"),
        output_slots=("image",),
        required_capabilities=("UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"),
        runtime_bindings=copy.deepcopy(ANIMA_RUNTIME_BINDINGS),
        graph_template=build_anima_image_graph(),
    )


async def ensure_builtin_image_workflows(
    registry: Any | None = None,
    *,
    workflow_registry: Any | None = None,
    capabilities: ComfyCapabilities | None = None,
    family_id: str | None = None,
    scope: Any | None = None,
    adapter: Any | None = None,
    idempotency_key: str = "builtin-image-sdxl-v1",
) -> Any:
    """Ensure the code-owned SDXL definition/version exists and is durable.

    ``WorkflowRegistry`` (the deterministic in-process fixture) is supported
    directly.  Production Postgres registries expose ``create_definition``;
    that route receives the same semantic payload and idempotency key.  No
    caller-provided graph is accepted by this helper.
    """

    del capabilities
    registry = registry or workflow_registry
    workflow_key = str(family_id or "").lower()
    if workflow_key == PH3_IMAGE_WORKFLOW:
        return await ensure_builtin_ph3_image_workflow(registry, scope=scope)
    if "ph3" in re.sub(r"[^a-z0-9]", "", workflow_key):
        raise ValueError("unknown P-H3-Image workflow key")
    is_flux3_klein = workflow_key in FLUX3_KLEIN_WORKFLOW_KEYS
    if is_flux3_klein:
        return await ensure_builtin_flux3_klein_workflow(
            registry,
            workflow_registry=workflow_registry,
            family_id=family_id,
            scope=scope,
            adapter=adapter,
            idempotency_key=idempotency_key,
        )
    workflow_compact = re.sub(r"[^a-z0-9]", "", workflow_key)
    if "flux3klein" in workflow_compact or "flux3imageklein" in workflow_compact:
        raise Flux3KleinWorkflowError(
            "unknown FLUX3 Klein workflow key",
            code="workflow_unavailable",
        )
    if workflow_key in {
        MOSS_IMAGE_WORKFLOW,
        MOSS_SERENITY_WORKFLOW,
        MOSS_KALOSCOPE_ARTIST_WORKFLOW,
        MOSS_KALOSCOPE_MIX_WORKFLOW,
        MOSS_KALOSCOPE_REFERENCE_WORKFLOW,
    }:
        return await ensure_builtin_moss_image_workflow(
            registry,
            workflow_registry=workflow_registry,
            family_id=family_id,
            scope=scope,
            adapter=adapter,
            idempotency_key=idempotency_key,
        )
    if "moss" in workflow_compact:
        raise MossImageWorkflowError(
            "unknown MOSS-Image workflow key",
            code="workflow_unavailable",
        )
    if workflow_key in QWEN_IMAGE21_COMFY_WORKFLOW_KEYS:
        qwen_profile, qwen_operation = _QWEN_IMAGE21_COMFY_KEY_TARGETS[workflow_key]
        return await ensure_builtin_qwen_image21_comfy_workflow(
            registry,
            profile=qwen_profile,
            operation=qwen_operation,
            scope=scope,
            idempotency_key=idempotency_key,
        )
    if "qwenimage21comfy" in workflow_compact:
        raise QwenImage21ComfyWorkflowError(
            "unknown Qwen-Image-2.1 Comfy workflow key",
            code="workflow_unavailable",
        )
    is_anima = workflow_key in {"builtin_anima", "anima", "anima-cat-tower"} or "anima" in workflow_key
    is_lavender = workflow_key == ANIMA_LAVENDER_WORKFLOW
    if is_lavender:
        return await _ensure_lavender_core_version(registry, scope=scope, adapter=adapter)
    definition = builtin_anima_workflow_definition() if is_anima else builtin_sdxl_workflow_definition()
    definition_id = BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID if is_anima else BUILTIN_IMAGE_WORKFLOW_DEFINITION_ID
    durable_idempotency_key = "builtin-image-anima-v1" if is_anima else idempotency_key
    if registry is None:
        return definition
    if isinstance(registry, WorkflowRegistry):
        versions = getattr(registry, "_definitions", {}).get(definition_id, ())
        if versions:
            return versions[-1]
        return registry.register(definition, definition_id=definition_id)
    if scope is not None and not scope.can_admin():
        return await _read_registered_builtin(registry, scope, definition)
    create_definition = getattr(registry, "create_definition", None)
    if callable(create_definition):
        if scope is None:
            raise ValueError("scope is required for a durable workflow registry")
        payload = definition.model_dump(mode="json")
        # durable registryのdefinition IDはDB全体で一意である。in-process
        # fixtureの固定ID契約は上の分岐で維持し、PostgreSQLでは新scopeの
        # 登録をserver-owned opaque IDに委譲する。歴史的Anima IDを送ると、
        # 別scopeの既存行とprimary keyが衝突する。
        try:
            result = create_definition(scope, payload, idempotency_key=durable_idempotency_key, adapter=adapter)
            return await result if inspect.isawaitable(result) else result
        except IdempotencyConflict:
            if not is_anima:
                raise
            # 固定IDを保存した旧版は、そのIDをidempotency digestへ含めて
            # いた。serverがdigest不一致を返した場合だけ旧payloadを再送し、
            # 既存scopeのreceipt replayを維持する。新scopeは上のopaque ID
            # 経路のままである。
            legacy_payload = {**payload, "definition_id": definition_id}
            result = create_definition(scope, legacy_payload, idempotency_key=durable_idempotency_key, adapter=adapter)
            return await result if inspect.isawaitable(result) else result
    register = getattr(registry, "register", None)
    if callable(register):
        result = register(definition, definition_id=definition_id)
        return await result if inspect.isawaitable(result) else result
    raise TypeError("unsupported workflow registry")


async def provision_builtin_moss_image_workflow(
    registry: Any | None = None,
    *,
    workflow_registry: Any | None = None,
    scope: Any,
    idempotency_key: str = "builtin-image-moss-image-v1",
) -> Any:
    """通常startup/project setupから、project scopeへMOSS定義をseedする。

    通常のimage workflow解決と同じdispatchを使い、registry callはimmutableな
    unverified definition/versionの作成までに限定する。runtime検証と昇格は
    後続の明示操作が担当する。
    """

    return await ensure_builtin_image_workflows(
        registry or workflow_registry,
        workflow_registry=workflow_registry,
        family_id=MOSS_IMAGE_WORKFLOW,
        scope=scope,
        idempotency_key=idempotency_key,
    )


async def provision_builtin_moss_serenity_workflow(
    registry: Any | None = None,
    *,
    workflow_registry: Any | None = None,
    scope: Any,
    idempotency_key: str = "builtin-image-moss-serenity-v1",
) -> Any:
    """Seed Serenity's Full and Turbo definitions into one project scope."""

    return await ensure_builtin_image_workflows(
        registry or workflow_registry,
        workflow_registry=workflow_registry,
        family_id=MOSS_SERENITY_WORKFLOW,
        scope=scope,
        idempotency_key=idempotency_key,
    )


async def provision_builtin_moss_kaloscope_workflow(
    registry: Any | None = None,
    *,
    workflow_registry: Any | None = None,
    scope: Any,
    idempotency_key: str = "builtin-image-moss-kaloscope-v1",
) -> Any:
    """Seed named-artist and weighted-mix Kaloscope MOSS definitions."""

    target = registry or workflow_registry
    artist = await ensure_builtin_image_workflows(
        target,
        workflow_registry=workflow_registry,
        family_id=MOSS_KALOSCOPE_ARTIST_WORKFLOW,
        scope=scope,
        idempotency_key=f"{idempotency_key}-artist",
    )
    mix = await ensure_builtin_image_workflows(
        target,
        workflow_registry=workflow_registry,
        family_id=MOSS_KALOSCOPE_MIX_WORKFLOW,
        scope=scope,
        idempotency_key=f"{idempotency_key}-mix",
    )
    reference = await ensure_builtin_image_workflows(
        target,
        workflow_registry=workflow_registry,
        family_id=MOSS_KALOSCOPE_REFERENCE_WORKFLOW,
        scope=scope,
        idempotency_key=f"{idempotency_key}-reference",
    )
    return artist, mix, reference


def _binding_target(binding: Any) -> tuple[str, str]:
    if isinstance(binding, Mapping):
        node_id = binding.get("node_id")
        input_name = binding.get("input", binding.get("input_name", binding.get("field")))
    elif isinstance(binding, (tuple, list)) and len(binding) == 2:
        node_id, input_name = binding
    else:
        raise ImageWorkflowBindingError("runtime binding must declare node_id and input")
    if not isinstance(node_id, str) or not isinstance(input_name, str) or not node_id or not input_name:
        raise ImageWorkflowBindingError("runtime binding target is invalid")
    return node_id, input_name


def _validate_template(graph: Mapping[str, Any]) -> None:
    if not isinstance(graph, Mapping) or set(str(key) for key in graph) != set(_EXPECTED_NODE_CLASSES):
        raise ImageWorkflowBindingError("builtin image graph shape is invalid")
    for raw_node_id, expected_class in _EXPECTED_NODE_CLASSES.items():
        node = graph.get(raw_node_id)
        if not isinstance(node, Mapping) or node.get("class_type") != expected_class or not isinstance(node.get("inputs"), Mapping):
            raise ImageWorkflowBindingError("builtin image graph contains an invalid standard node")
        inputs = node["inputs"]
        if set(inputs) != _EXPECTED_INPUT_KEYS[raw_node_id]:
            raise ImageWorkflowBindingError("builtin image graph contains unknown node inputs")
        # Server-owned graph links may not be redirected by a caller-supplied
        # graph.  Runtime bindings change scalar values only.
        expected_links = {
            "2": {"clip": ["1", 1]},
            "3": {"clip": ["1", 1]},
            "5": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0]},
            "6": {"samples": ["5", 0], "vae": ["1", 2]},
            "7": {"images": ["6", 0]},
        }.get(raw_node_id, {})
        for input_name, expected in expected_links.items():
            if inputs.get(input_name) != expected:
                raise ImageWorkflowBindingError("builtin image graph link is not server-owned")
        if raw_node_id == "7" and inputs.get("filename_prefix") != BUILTIN_FILENAME_PREFIX:
            raise ImageWorkflowBindingError("builtin image output namespace is not server-owned")
        if raw_node_id == "1" and inputs.get("ckpt_name") != BUILTIN_CHECKPOINT_PLACEHOLDER:
            raise ImageWorkflowBindingError("builtin image checkpoint placeholder is not server-owned")
        if expected_class not in _STANDARD_NODE_CLASSES:
            raise ImageWorkflowBindingError("non-standard image node is not allowed")


def _validate_inpaint_template(graph: Mapping[str, Any]) -> None:
    """Validate the complete SDXL inpaint graph after server-side expansion."""

    if not isinstance(graph, Mapping) or not set(_EXPECTED_NODE_CLASSES).issubset(set(graph)):
        raise ImageWorkflowBindingError("builtin image inpaint graph shape is invalid")
    base = copy.deepcopy(
        {
            raw_id: graph[raw_id]
            for raw_id in _EXPECTED_NODE_CLASSES
        }
    )
    # The base validator checks the text-to-image template links.  Inpaint
    # redirects only the sampler latent and final SaveImage input; validate
    # those two redirected links below as part of the inpaint-owned topology.
    base["5"]["inputs"]["latent_image"] = ["4", 0]
    base["7"]["inputs"]["images"] = ["6", 0]
    _validate_template(base)
    if set(str(key) for key in graph) != set(_EXPECTED_NODE_CLASSES) | set(_INPAINT_NODE_CLASSES):
        raise ImageWorkflowBindingError("builtin image inpaint graph shape is invalid")
    for node_id, expected_class in _INPAINT_NODE_CLASSES.items():
        node = graph.get(node_id)
        if (
            not isinstance(node, Mapping)
            or node.get("class_type") != expected_class
            or not isinstance(node.get("inputs"), Mapping)
            or set(node["inputs"]) != _INPAINT_INPUT_KEYS[node_id]
        ):
            raise ImageWorkflowBindingError("builtin image inpaint graph contains an invalid node")

    expected_links = {
        "5": {"latent_image": ["12", 0]},
        "7": {"images": ["13", 0]},
        "10": {"image": ["9", 0]},
        "11": {"pixels": ["8", 0], "vae": ["1", 2]},
        "12": {"samples": ["11", 0], "mask": ["10", 0]},
        "13": {
            "destination": ["8", 0],
            "source": ["6", 0],
            "mask": ["10", 0],
        },
    }
    for node_id, links in expected_links.items():
        inputs = graph[node_id]["inputs"]
        for input_name, expected in links.items():
            if inputs.get(input_name) != expected:
                raise ImageWorkflowBindingError("builtin image inpaint graph link is not server-owned")
    if graph["10"]["inputs"].get("channel") != "red":
        raise ImageWorkflowBindingError("builtin image inpaint mask channel is not server-owned")
    if graph["13"]["inputs"].get("x") != 0 or graph["13"]["inputs"].get("y") != 0:
        raise ImageWorkflowBindingError("builtin image inpaint composite position is not server-owned")
    if graph["13"]["inputs"].get("resize_source") is not False:
        raise ImageWorkflowBindingError("builtin image inpaint composite resize policy is not server-owned")


def _regional_error(message: str) -> ImageWorkflowBindingError:
    return ImageWorkflowBindingError(
        message,
        code=UNSUPPORTED_FEATURE_COMBINATION_CODE,
    )


def _coerce_image_semantics(value: Any) -> ImageGenerationSemantics:
    if value is None:
        return ImageGenerationSemantics()
    if isinstance(value, ImageGenerationSemantics):
        return value
    if isinstance(value, Mapping):
        # Keep the regional+inpaint boundary stable even if the shared
        # semantics model later adds its own cross-field validator.
        if value.get("characters") and value.get("inpaint") is not None:
            raise _regional_error(LOCAL_REGIONAL_INPAINT_ERROR)
        try:
            return ImageGenerationSemantics.model_validate(value)
        except (TypeError, ValueError) as exc:
            raise _regional_error("image semantics is invalid") from exc
    raise _regional_error("image semantics is invalid")


def _regional_mode_for_capabilities(capabilities: ComfyCapabilities) -> RegionalConditioningMode:
    live_classes = set(capabilities.node_classes)
    mask_missing = REGIONAL_MASK_NODE_CLASSES - live_classes
    if not mask_missing:
        return "mask"
    area_missing = REGIONAL_AREA_NODE_CLASSES - live_classes
    if not area_missing:
        return "area"
    missing = sorted(mask_missing if len(mask_missing) < len(area_missing) else area_missing)
    raise ImageWorkflowBindingError(
        f"ComfyUI is missing required regional node: {missing[0]}",
        code="required_node_missing",
    )


def _regional_link(value: Any, *, graph: Mapping[str, Any], name: str) -> list[Any]:
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, (list, tuple))
        or len(value) != 2
        or value[1] != 0
        or str(value[0]) not in graph
    ):
        raise ImageWorkflowBindingError(f"builtin image regional {name} link is not server-owned")
    return [str(value[0]), 0]


def _walk_regional_chain(
    graph: Mapping[str, Any],
    final_ref: Any,
    *,
    base_ref: list[Any],
    expected_length: int,
    name: str,
) -> tuple[list[str], list[list[Any]]]:
    current = _regional_link(final_ref, graph=graph, name=name)
    combine_ids: list[str] = []
    effect_refs: list[list[Any]] = []
    visited: set[str] = set()
    while current != base_ref:
        node_id = current[0]
        if node_id in visited:
            raise ImageWorkflowBindingError(f"builtin image regional {name} chain contains a cycle")
        visited.add(node_id)
        node = graph.get(node_id)
        if not isinstance(node, Mapping) or node.get("class_type") != "ConditioningCombine":
            raise ImageWorkflowBindingError(f"builtin image regional {name} chain is not server-owned")
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping) or set(inputs) != {"conditioning_1", "conditioning_2"}:
            raise ImageWorkflowBindingError(f"builtin image regional {name} combine inputs are invalid")
        first = _regional_link(inputs.get("conditioning_1"), graph=graph, name=name)
        second = _regional_link(inputs.get("conditioning_2"), graph=graph, name=name)
        combine_ids.append(node_id)
        effect_refs.append(second)
        current = first
        if len(combine_ids) > expected_length:
            raise ImageWorkflowBindingError(f"builtin image regional {name} chain is too long")
    if len(combine_ids) != expected_length:
        raise ImageWorkflowBindingError(f"builtin image regional {name} chain length is invalid")
    combine_ids.reverse()
    effect_refs.reverse()
    return combine_ids, effect_refs


def _validate_regional_graph(
    graph: Mapping[str, Any],
    *,
    semantics: ImageGenerationSemantics,
    capabilities: ComfyCapabilities,
    mode: RegionalConditioningMode,
    strength: float,
    horizontal_overlap: float,
) -> None:
    """Verify the module-produced topology against live node capabilities."""

    required = REGIONAL_MASK_NODE_CLASSES if mode == "mask" else REGIONAL_AREA_NODE_CLASSES
    if mode not in {"mask", "area"} or not required.issubset(set(capabilities.node_classes)):
        raise ImageWorkflowBindingError("builtin image regional capability contract is invalid")
    base_ids = set(_EXPECTED_NODE_CLASSES)
    if any(not isinstance(key, str) for key in graph):
        raise ImageWorkflowBindingError("builtin image regional graph node IDs are invalid")
    dynamic_ids = [key for key in graph if key not in base_ids]
    allowed_classes = (
        {"CLIPTextEncode", "ConditioningSetMask", "SolidMask", "MaskComposite", "ConditioningCombine"}
        if mode == "mask"
        else {"CLIPTextEncode", "ConditioningSetAreaPercentage", "ConditioningCombine"}
    )
    if len(dynamic_ids) != len(set(dynamic_ids)) or set(dynamic_ids) & base_ids:
        raise ImageWorkflowBindingError("builtin image regional graph node IDs are invalid")
    if any(graph[node_id].get("class_type") not in allowed_classes for node_id in dynamic_ids if isinstance(graph[node_id], Mapping)):
        raise ImageWorkflowBindingError("builtin image regional graph contains an unsupported dynamic node")
    if any(not isinstance(graph[node_id], Mapping) for node_id in dynamic_ids):
        raise ImageWorkflowBindingError("builtin image regional graph contains an invalid dynamic node")

    base = copy.deepcopy({node_id: graph[node_id] for node_id in _EXPECTED_NODE_CLASSES})
    base["1"]["inputs"]["ckpt_name"] = BUILTIN_CHECKPOINT_PLACEHOLDER
    base["7"]["inputs"]["filename_prefix"] = BUILTIN_FILENAME_PREFIX
    base["5"]["inputs"]["positive"] = ["2", 0]
    base["5"]["inputs"]["negative"] = ["3", 0]
    _validate_template(base)

    try:
        plan = build_regional_conditioning_plan(
            semantics,
            strength=strength,
            horizontal_overlap=horizontal_overlap,
        )
    except RegionalConditioningError as exc:
        raise _regional_error(str(exc)) from exc
    if not plan.slots:
        raise ImageWorkflowBindingError("builtin image regional graph has no applied slots")

    encoders = [
        node_id
        for node_id in dynamic_ids
        if graph[node_id].get("class_type") == "CLIPTextEncode"
    ]
    expected_texts: list[str] = []
    effect_expectations: list[tuple[int, str]] = []
    for slot_index, slot in enumerate(plan.slots):
        expected_texts.append(slot.prompt)
        effect_expectations.append((slot_index, slot.prompt))
        if slot.negative_prompt:
            expected_texts.append(slot.negative_prompt)
            effect_expectations.append((slot_index, slot.negative_prompt))
    encoder_inputs: list[Mapping[str, Any]] = []
    for node_id in encoders:
        node = graph[node_id]
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping) or set(inputs) != {"text", "clip"} or inputs.get("clip") != ["1", 1]:
            raise ImageWorkflowBindingError("builtin image regional text encoder link is not server-owned")
        encoder_inputs.append(inputs)
    if [inputs.get("text") for inputs in encoder_inputs] != expected_texts:
        raise ImageWorkflowBindingError("builtin image regional text encoder order is not server-owned")

    transform_class = "ConditioningSetMask" if mode == "mask" else "ConditioningSetAreaPercentage"
    transforms = [
        node_id
        for node_id in dynamic_ids
        if graph[node_id].get("class_type") == transform_class
    ]
    if len(transforms) != len(effect_expectations):
        raise ImageWorkflowBindingError("builtin image regional conditioning slot count is invalid")
    encoder_by_id = set(encoders)
    transform_masks: list[str] = []
    for transform_id, (slot_index, expected_text) in zip(transforms, effect_expectations, strict=True):
        inputs = graph[transform_id].get("inputs")
        if mode == "mask":
            expected_keys = {"conditioning", "mask", "strength", "set_cond_area"}
        else:
            expected_keys = {"conditioning", "width", "height", "x", "y", "strength"}
        if not isinstance(inputs, Mapping) or set(inputs) != expected_keys:
            raise ImageWorkflowBindingError("builtin image regional conditioning inputs are invalid")
        conditioning = _regional_link(inputs.get("conditioning"), graph=graph, name="conditioning")
        if conditioning[0] not in encoder_by_id or graph[conditioning[0]]["inputs"].get("text") != expected_text:
            raise ImageWorkflowBindingError("builtin image regional conditioning text link is not server-owned")
        if inputs.get("strength") != strength:
            raise ImageWorkflowBindingError("builtin image regional conditioning strength is not server-owned")
        if mode == "mask":
            if inputs.get("set_cond_area") != "default":
                raise ImageWorkflowBindingError("builtin image regional mask area mode is not server-owned")
            transform_masks.append(_regional_link(inputs.get("mask"), graph=graph, name="mask")[0])
        else:
            slot = plan.slots[slot_index]
            for field, expected in zip(("x", "y", "width", "height"), slot.box, strict=True):
                if inputs.get(field) != expected:
                    raise ImageWorkflowBindingError("builtin image regional area geometry is not server-owned")

    if mode == "mask":
        latent_inputs = graph["4"].get("inputs")
        if not isinstance(latent_inputs, Mapping):
            raise ImageWorkflowBindingError("builtin image regional mask canvas is invalid")
        canvas_width = latent_inputs.get("width")
        canvas_height = latent_inputs.get("height")
        if (
            isinstance(canvas_width, bool)
            or not isinstance(canvas_width, int)
            or isinstance(canvas_height, bool)
            or not isinstance(canvas_height, int)
            or canvas_width < 1
            or canvas_height < 1
        ):
            raise ImageWorkflowBindingError("builtin image regional mask canvas is invalid")
        solid_ids = [node_id for node_id in dynamic_ids if graph[node_id].get("class_type") == "SolidMask"]
        composite_ids = [node_id for node_id in dynamic_ids if graph[node_id].get("class_type") == "MaskComposite"]
        if len(solid_ids) != len(plan.slots) + 1 or len(composite_ids) != len(plan.slots):
            raise ImageWorkflowBindingError("builtin image regional mask topology is invalid")
        blank_id = solid_ids[0]
        blank_inputs = graph[blank_id].get("inputs")
        if not isinstance(blank_inputs, Mapping) or set(blank_inputs) != {"value", "width", "height"} or blank_inputs != {"value": 0.0, "width": canvas_width, "height": canvas_height}:
            raise ImageWorkflowBindingError("builtin image regional blank mask is not server-owned")
        source_ids = solid_ids[1:]
        for source_id in source_ids:
            inputs = graph[source_id].get("inputs")
            if not isinstance(inputs, Mapping) or set(inputs) != {"value", "width", "height"} or inputs.get("value") != 1.0:
                raise ImageWorkflowBindingError("builtin image regional slot mask is invalid")
        for slot_index, (composite_id, source_id, slot) in enumerate(zip(composite_ids, source_ids, plan.slots, strict=True)):
            inputs = graph[composite_id].get("inputs")
            if not isinstance(inputs, Mapping) or set(inputs) != {"destination", "source", "x", "y", "operation"}:
                raise ImageWorkflowBindingError("builtin image regional mask composite inputs are invalid")
            if inputs.get("destination") != [blank_id, 0] or inputs.get("source") != [source_id, 0] or inputs.get("operation") != "add":
                raise ImageWorkflowBindingError("builtin image regional mask composite link is not server-owned")
            x = min(canvas_width - 1, max(0, round(slot.x * canvas_width)))
            y = min(canvas_height - 1, max(0, round(slot.y * canvas_height)))
            width = min(max(1, round(slot.width * canvas_width)), canvas_width - x)
            height = min(max(1, round(slot.height * canvas_height)), canvas_height - y)
            if inputs.get("x") != x or inputs.get("y") != y:
                raise ImageWorkflowBindingError("builtin image regional mask position is not server-owned")
            source_inputs = graph[source_id]["inputs"]
            if source_inputs.get("width") != width or source_inputs.get("height") != height:
                raise ImageWorkflowBindingError("builtin image regional mask dimensions are not server-owned")
        expected_masks: list[str] = []
        for slot_index, slot in enumerate(plan.slots):
            expected_masks.extend([composite_ids[slot_index]] * (2 if slot.negative_prompt else 1))
        if transform_masks != expected_masks:
            raise ImageWorkflowBindingError("builtin image regional mask assignment is not server-owned")
    positive_count = len(plan.slots)
    negative_count = sum(1 for slot in plan.slots if slot.negative_prompt)
    positive_combine_ids, positive_refs = _walk_regional_chain(
        graph,
        graph["5"]["inputs"].get("positive"),
        base_ref=["2", 0],
        expected_length=positive_count,
        name="positive",
    )
    negative_combine_ids, negative_refs = _walk_regional_chain(
        graph,
        graph["5"]["inputs"].get("negative"),
        base_ref=["3", 0],
        expected_length=negative_count,
        name="negative",
    )
    if mode == "area":
        positive_effect_ids = []
        negative_effect_ids = []
        cursor = 0
        for slot in plan.slots:
            positive_effect_ids.append(transforms[cursor])
            cursor += 1
            if slot.negative_prompt:
                negative_effect_ids.append(transforms[cursor])
                cursor += 1
    else:
        # Mask transforms follow the same positive/negative slot order.
        positive_effect_ids = []
        negative_effect_ids = []
        cursor = 0
        for slot in plan.slots:
            positive_effect_ids.append(transforms[cursor])
            cursor += 1
            if slot.negative_prompt:
                negative_effect_ids.append(transforms[cursor])
                cursor += 1
    if positive_refs != [[node_id, 0] for node_id in positive_effect_ids] or negative_refs != [[node_id, 0] for node_id in negative_effect_ids]:
        raise ImageWorkflowBindingError("builtin image regional combine links are not server-owned")
    if set(positive_combine_ids) | set(negative_combine_ids) != {
        node_id for node_id in dynamic_ids if graph[node_id].get("class_type") == "ConditioningCombine"
    }:
        raise ImageWorkflowBindingError("builtin image regional combine topology is invalid")


def _apply_local_regional_conditioning(
    graph: Mapping[str, Any],
    semantics: ImageGenerationSemantics,
    *,
    capabilities: ComfyCapabilities,
    mode: RegionalConditioningMode,
) -> dict[str, Any]:
    strength = MASK_REGIONAL_STRENGTH if mode == "mask" else DEFAULT_REGIONAL_STRENGTH
    horizontal_overlap = MASK_HORIZONTAL_OVERLAP if mode == "mask" else DEFAULT_HORIZONTAL_OVERLAP
    try:
        result = apply_local_regional_conditioning(
            graph,
            semantics,
            sampler_node_id="5",
            next_node_id=8,
            mode=mode,
            strength=strength,
            horizontal_overlap=horizontal_overlap,
        )
        _validate_regional_graph(
            result,
            semantics=semantics,
            capabilities=capabilities,
            mode=mode,
            strength=strength,
            horizontal_overlap=horizontal_overlap,
        )
        return result
    except RegionalConditioningError as exc:
        raise _regional_error(str(exc)) from exc


def _validate_bindings(graph: Mapping[str, Any], runtime_bindings: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
    if not isinstance(runtime_bindings, Mapping) or set(runtime_bindings) != set(SDXL_RUNTIME_BINDINGS):
        raise ImageWorkflowBindingError("image workflow runtime bindings are incomplete or unknown")
    result: dict[str, tuple[str, str]] = {}
    for name, raw_binding in runtime_bindings.items():
        node_id, input_name = _binding_target(raw_binding)
        if node_id not in _EXPECTED_NODE_CLASSES or input_name not in graph[node_id]["inputs"]:
            raise ImageWorkflowBindingError(f"runtime binding target is not present: {name}")
        result[name] = (node_id, input_name)
    return result


def _selection_values(selection: Any) -> tuple[str, str, str, str, Mapping[str, Any]]:
    if isinstance(selection, ResolvedImageSelection):
        return selection.executor_kind, selection.image_model_selection_id, selection.model_id, selection.provider_model_id or "", selection.settings
    if isinstance(selection, ImageSelectionRequest):
        return "comfy", selection.image_model_selection_id or "", selection.model_id or "", "", selection.generation_settings
    if isinstance(selection, Mapping):
        executor = str(selection.get("executor_kind", "comfy"))
        selection_id = str(selection.get("image_model_selection_id", ""))
        model_id = str(selection.get("model_id", ""))
        provider_model_id = str(selection.get("provider_model_id", ""))
        settings = selection.get("settings", selection.get("generation_settings", {}))
        return executor, selection_id, model_id, provider_model_id, settings if isinstance(settings, Mapping) else {}
    raise ImageWorkflowBindingError("typed image selection is required")


def _number(value: Any, name: str, *, integer: bool = False, minimum: float | int | None = None, maximum: float | int | None = None) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ImageWorkflowBindingError(f"image setting {name} is invalid")
    if integer and not isinstance(value, int):
        raise ImageWorkflowBindingError(f"image setting {name} must be an integer")
    if minimum is not None and value < minimum or maximum is not None and value > maximum:
        raise ImageWorkflowBindingError(f"image setting {name} is outside the supported range")
    return value


def _comfy_lora_name_for_graph(adapter_id: str, capabilities: ComfyCapabilities) -> str | None:
    """Resolve an opaque LoRA ID to the exact enum spelling accepted by ComfyUI.

    ComfyUI on Windows can advertise a relative model enum with backslashes,
    while the catalog deliberately canonicalizes that value to POSIX slashes
    for the opaque ID.  Keep the canonical value at the catalog boundary but
    put the live provider spelling back into the server-owned graph.
    """

    values = capabilities.node_input_enums.get("LoraLoaderModelOnly", {}).get("lora_name", ())
    for raw_value in values:
        if not isinstance(raw_value, str):
            continue
        canonical = raw_value.replace("\\", "/")
        try:
            matches_adapter = comfy_lora_adapter_id(canonical) == adapter_id
        except ValueError:
            continue
        if not matches_adapter:
            continue
        if canonical.rsplit("/", 1)[-1] in {"MM-H3 - Age Slider v4.safetensors", *(item[0] for item in SNAPREF_ADAPTERS.values())}:
            return None
        return raw_value
    return comfy_lora_name_for_adapter(adapter_id, capabilities)


def _apply_image_lora_stack(
    graph: dict[str, Any],
    values: Mapping[str, Any],
    capabilities: ComfyCapabilities,
    *,
    sampler_node_id: str,
) -> dict[str, Any]:
    """Insert the selected opaque LoRA stack immediately before the sampler."""

    selected: list[tuple[str, str, float]] = []
    for slot in range(1, IMAGE_LORA_MAX_COUNT + 1):
        adapter_id = values.get(f"lora_{slot}_id")
        strength_value = values.get(f"lora_{slot}_strength")
        enabled_key = f"lora_{slot}_enabled"
        enabled_present = enabled_key in values
        enabled = values.get(enabled_key, True)
        if enabled_present and not isinstance(enabled, bool):
            raise ImageWorkflowBindingError(
                f"LoRA slot {slot} enabled flag is invalid",
                code="lora_invalid",
            )
        if adapter_id in (None, ""):
            if strength_value not in (None, "") or enabled_present:
                raise ImageWorkflowBindingError(
                    f"LoRA slot {slot} has settings without an adapter",
                    code="lora_invalid",
                )
            continue
        if not isinstance(adapter_id, str) or not re.fullmatch(r"^wad_[A-Za-z0-9_-]{8,160}$", adapter_id):
            raise ImageWorkflowBindingError("LoRA selection ID is invalid", code="lora_invalid")
        strength = _number(
            1.0 if strength_value in (None, "") else strength_value,
            f"lora_{slot}_strength",
            minimum=-2.0,
            maximum=2.0,
        )
        if enabled is False:
            # Keep the row in the immutable settings/snapshot while omitting
            # its model node from execution.  A disabled stale adapter is not
            # a live execution dependency.
            continue
        lora_name = _comfy_lora_name_for_graph(adapter_id, capabilities)
        if lora_name is None:
            raise ImageWorkflowBindingError(
                "selected LoRA is missing from the live ComfyUI inventory",
                code="lora_missing",
            )
        selected.append((adapter_id, lora_name, float(strength)))

    if not selected:
        return graph
    if "LoraLoaderModelOnly" not in set(capabilities.node_classes):
        raise ImageWorkflowBindingError(
            "ComfyUI does not expose LoraLoaderModelOnly",
            code="required_node_missing",
        )
    sampler = graph.get(sampler_node_id)
    if not isinstance(sampler, Mapping) or not isinstance(sampler.get("inputs"), Mapping):
        raise ImageWorkflowBindingError("image sampler node is unavailable")
    model_edge = sampler["inputs"].get("model")
    if not (
        isinstance(model_edge, (list, tuple))
        and len(model_edge) == 2
        and isinstance(model_edge[0], str)
        and isinstance(model_edge[1], int)
    ):
        raise ImageWorkflowBindingError("image sampler model edge is invalid")

    result = copy.deepcopy(graph)
    previous: list[Any] = [model_edge[0], model_edge[1]]
    for index, (_adapter_id, lora_name, strength) in enumerate(selected, start=1):
        node_id = f"__studio_image_lora_{index}"
        while node_id in result:
            node_id = f"_{node_id}"
        result[node_id] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": previous,
                "lora_name": lora_name,
                "strength_model": strength,
            },
        }
        previous = [node_id, 0]
    result[sampler_node_id]["inputs"]["model"] = previous
    return result


def validate_local_inpaint_dimensions(
    source_dimensions: tuple[int, int] | None,
    mask_dimensions: tuple[int, int] | None,
    output_dimensions: tuple[int, int] | None = None,
) -> None:
    """Preflightと実binderが同じimmutable source/mask/output寸法契約を使う。"""
    if (source_dimensions is None) != (mask_dimensions is None):
        raise ImageWorkflowBindingError(
            "inpaint source and mask dimensions must be supplied together",
            code="unsupported_reference_mode",
        )
    if source_dimensions is not None and mask_dimensions is not None:
        if not isinstance(source_dimensions, tuple) or len(source_dimensions) != 2:
            raise ImageWorkflowBindingError(
                "inpaint source dimensions are invalid", code="unsupported_reference_mode"
            )
        if not isinstance(mask_dimensions, tuple) or len(mask_dimensions) != 2:
            raise ImageWorkflowBindingError(
                "inpaint mask dimensions are invalid", code="unsupported_reference_mode"
            )
        if source_dimensions != mask_dimensions:
            raise ImageWorkflowBindingError(
                "inpaint source and mask dimensions must match",
                code="unsupported_reference_mode",
            )
        for dimension in source_dimensions:
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
                raise ImageWorkflowBindingError(
                    "inpaint dimensions are invalid", code="unsupported_reference_mode"
                )
            # VAEEncode/VAEDecode operate on 8-pixel latent blocks.  Refusing
            # non-aligned images is safer than resizing the canonical source
            # or silently producing a composite with shifted dimensions.
            if dimension % 8:
                raise ImageWorkflowBindingError(
                    "inpaint source dimensions must be divisible by 8",
                    code="unsupported_reference_mode",
                )
    if (
        source_dimensions is not None
        and output_dimensions is not None
        and output_dimensions != source_dimensions
    ):
        raise ImageWorkflowBindingError(
            "local inpaint settings dimensions must match the source image",
            code="unsupported_reference_mode",
        )

def bind_image_execution_graph(
    graph: Mapping[str, Any],
    *,
    selection: ResolvedImageSelection | ImageSelectionRequest | Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
    capabilities: ComfyCapabilities,
    runtime_bindings: Mapping[str, Any] | None = None,
    semantics: ImageGenerationSemantics | Mapping[str, Any] | None = None,
    source_image_name: str | None = None,
    mask_image_name: str | None = None,
    reference_image_name: str | None = None,
    source_dimensions: tuple[int, int] | None = None,
    mask_dimensions: tuple[int, int] | None = None,
    # Explicit aliases keep the worker/catalog boundary readable while
    # allowing early callers to use the more specific names.
    inpaint_source_image_name: str | None = None,
    inpaint_mask_image_name: str | None = None,
    inpaint_dimensions: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Bind one immutable semantic image selection to the standard graph.

    Every mutation is constrained to the declared binding map.  The live
    checkpoint/sampler/scheduler enums are authoritative and missing entries
    fail closed rather than falling back to another model.
    """

    if inpaint_source_image_name is not None:
        if source_image_name is not None and source_image_name != inpaint_source_image_name:
            raise ImageWorkflowBindingError("inpaint source staging names conflict", code="unsupported_reference_mode")
        source_image_name = inpaint_source_image_name
    if inpaint_mask_image_name is not None:
        if mask_image_name is not None and mask_image_name != inpaint_mask_image_name:
            raise ImageWorkflowBindingError("inpaint mask staging names conflict", code="unsupported_reference_mode")
        mask_image_name = inpaint_mask_image_name
    if inpaint_dimensions is not None:
        if source_dimensions is not None and source_dimensions != inpaint_dimensions:
            raise ImageWorkflowBindingError("inpaint source dimensions conflict", code="unsupported_reference_mode")
        if mask_dimensions is not None and mask_dimensions != inpaint_dimensions:
            raise ImageWorkflowBindingError("inpaint mask dimensions conflict", code="unsupported_reference_mode")
        source_dimensions = mask_dimensions = inpaint_dimensions

    image_semantics = _coerce_image_semantics(semantics)
    regional_requested = bool(image_semantics.characters)
    semantic_inpaint_requested = image_semantics.inpaint is not None
    if regional_requested and semantic_inpaint_requested:
        raise ImageWorkflowBindingError(
            LOCAL_REGIONAL_INPAINT_ERROR,
            code=UNSUPPORTED_FEATURE_COMBINATION_CODE,
        )
    if image_semantics.image_to_image is not None or image_semantics.vibes:
        raise ImageWorkflowBindingError(
            "local image workflow does not support these image semantics",
            code="unsupported_reference_mode",
        )

    has_source = source_image_name is not None
    has_mask = mask_image_name is not None
    if has_source != has_mask:
        raise ImageWorkflowBindingError(
            "inpaint source and mask must be staged together",
            code="unsupported_reference_mode",
        )
    inpaint_requested = has_source and has_mask
    if semantic_inpaint_requested and not inpaint_requested:
        raise ImageWorkflowBindingError(
            "inpaint semantics and staged inputs must agree",
            code="unsupported_reference_mode",
        )
    graph_has_inpaint = any(str(key) in _INPAINT_NODE_CLASSES for key in graph)
    if regional_requested and (inpaint_requested or graph_has_inpaint):
        raise ImageWorkflowBindingError(
            LOCAL_REGIONAL_INPAINT_ERROR,
            code=UNSUPPORTED_FEATURE_COMBINATION_CODE,
        )
    if graph_has_inpaint:
        _validate_inpaint_template(graph)
    else:
        _validate_template(graph)
    if graph_has_inpaint and not inpaint_requested:
        raise ImageWorkflowBindingError(
            "inpaint graph and staged inputs must agree",
            code="unsupported_reference_mode",
        )
    bindings = _validate_bindings(graph, runtime_bindings or SDXL_RUNTIME_BINDINGS)
    executor_kind, _selection_id, model_id, provider_model_id, selection_settings = _selection_values(selection)
    if executor_kind != "comfy":
        raise ImageWorkflowBindingError("standard image binder requires a ComfyUI selection")
    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        raise ImageWorkflowBindingError("ComfyUI capability inventory is unavailable", code="comfy_unavailable")
    regional_mode = _regional_mode_for_capabilities(capabilities) if regional_requested else None
    required_nodes = set(_STANDARD_NODE_CLASSES)
    if regional_requested:
        required_nodes.update(
            REGIONAL_MASK_NODE_CLASSES if regional_mode == "mask" else REGIONAL_AREA_NODE_CLASSES
        )
    if inpaint_requested:
        required_nodes.update(_INPAINT_NODE_CLASSES.values())
    missing_nodes = sorted(required_nodes - set(capabilities.node_classes))
    if missing_nodes:
        missing_label = (
            "inpaint"
            if missing_nodes[0] in _INPAINT_NODE_CLASSES.values()
            else "regional"
            if regional_requested and missing_nodes[0] in (
                REGIONAL_MASK_NODE_CLASSES if regional_mode == "mask" else REGIONAL_AREA_NODE_CLASSES
            )
            else "standard"
        )
        raise ImageWorkflowBindingError(
            f"ComfyUI is missing required {missing_label} node: {missing_nodes[0]}",
            code="required_node_missing",
        )
    if inpaint_requested:
        if not isinstance(source_image_name, str) or not source_image_name:
            raise ImageWorkflowBindingError("inpaint source staging name is invalid", code="unsupported_reference_mode")
        if not isinstance(mask_image_name, str) or not mask_image_name:
            raise ImageWorkflowBindingError("inpaint mask staging name is invalid", code="unsupported_reference_mode")
        validate_local_inpaint_dimensions(source_dimensions, mask_dimensions)
        source_image_name = _safe_staged_image_name(source_image_name, context="inpaint source")
        mask_image_name = _safe_staged_image_name(mask_image_name, context="inpaint mask")
    checkpoint_id = model_id
    if not checkpoint_id:
        raise ImageWorkflowBindingError("a checkpoint selection is required", code="model_missing")
    checkpoint_name = comfy_checkpoint_name_for_model(checkpoint_id, capabilities)
    if checkpoint_name is None:
        raise ImageWorkflowBindingError("selected checkpoint is missing from the live inventory", code="model_missing")
    values: dict[str, Any] = dict(selection_settings) if isinstance(selection_settings, Mapping) else {}
    if settings is not None:
        if not isinstance(settings, Mapping):
            raise ImageWorkflowBindingError("image settings must be an object")
        values.update(settings)
    unknown = set(values) - _ALLOWED_SETTINGS
    if unknown:
        raise ImageWorkflowBindingError(f"unknown image control: {sorted(unknown)[0]}")
    if "checkpoint" in values and values["checkpoint"] not in {checkpoint_id, checkpoint_name}:
        raise ImageWorkflowBindingError("checkpoint setting does not match the selected model")
    regional_refine_requested = values.get("regional_local_refine_enabled") is True
    if regional_refine_requested and not regional_requested:
        raise ImageWorkflowBindingError(
            "regional local refine requires regional character semantics",
            code=UNSUPPORTED_FEATURE_COMBINATION_CODE,
        )
    if regional_refine_requested and regional_mode != "mask":
        raise ImageWorkflowBindingError(
            "regional local refine requires the live mask regional route",
            code="required_node_missing",
        )

    sampler_values = comfy_sampler_options(capabilities)
    scheduler_values = comfy_scheduler_options(capabilities)
    sampler = values.get("sampler_name", "euler")
    scheduler = values.get("scheduler", "normal")
    if isinstance(sampler, str):
        sampler = comfy_sampler_name_for_option(sampler, capabilities) or sampler
    if isinstance(scheduler, str):
        scheduler = comfy_scheduler_name_for_option(scheduler, capabilities) or scheduler
    if sampler_values and sampler not in {item.label for item in sampler_values}:
        raise ImageWorkflowBindingError("sampler is not in the live ComfyUI enum")
    if scheduler_values and scheduler not in {item.label for item in scheduler_values}:
        raise ImageWorkflowBindingError("scheduler is not in the live ComfyUI enum")

    prompt = values.get("positive_prompt", values.get("prompt", values.get("positive", "")))
    negative = values.get("negative_prompt", values.get("negative", ""))
    if not isinstance(prompt, str) or not isinstance(negative, str) or "\x00" in prompt or "\x00" in negative or len(prompt) > 16000 or len(negative) > 16000:
        raise ImageWorkflowBindingError("prompt is invalid")
    bound: dict[str, Any] = {
        "checkpoint": checkpoint_name,
        "positive_prompt": prompt,
        "negative_prompt": negative,
        "width": _number(values.get("width", 1024), "width", integer=True, minimum=64, maximum=4096),
        "height": _number(values.get("height", 1024), "height", integer=True, minimum=64, maximum=4096),
        "seed": _number(values.get("seed", 0), "seed", integer=True, minimum=0, maximum=9223372036854775807),
        "steps": _number(values.get("steps", 28), "steps", integer=True, minimum=1, maximum=150),
        "cfg": _number(values.get("cfg", 7.0), "cfg", minimum=0, maximum=30),
        "sampler_name": sampler,
        "scheduler": scheduler,
        "denoise": _number(values.get("denoise", 1.0), "denoise", minimum=0, maximum=1),
    }
    if inpaint_requested:
        if image_semantics.inpaint is not None and image_semantics.inpaint.strength is not None:
            bound["denoise"] = image_semantics.inpaint.strength
        validate_local_inpaint_dimensions(source_dimensions, mask_dimensions, (bound["width"], bound["height"]))
    result = copy.deepcopy(dict(graph))
    for name, value in bound.items():
        node_id, input_name = bindings[name]
        result[node_id]["inputs"][input_name] = value
    # SaveImage output namespace is code-owned; clients cannot redirect it.
    if regional_requested and not regional_refine_requested:
        assert regional_mode is not None
        result = _apply_local_regional_conditioning(
            result,
            image_semantics,
            capabilities=capabilities,
            mode=regional_mode,
        )
    elif inpaint_requested:
        # Expand the already-validated base registry graph with a server-owned
        # inpaint branch.  All source/mask names come from the worker's safe
        # staging step; there is no client graph or filesystem path input.
        result.update(
            {
                "8": {"class_type": "LoadImage", "inputs": {"image": source_image_name}},
                "9": {"class_type": "LoadImage", "inputs": {"image": mask_image_name}},
                "10": {"class_type": "ImageToMask", "inputs": {"image": ["9", 0], "channel": "red"}},
                "11": {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}},
                "12": {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["11", 0], "mask": ["10", 0]}},
                "13": {
                    "class_type": "ImageCompositeMasked",
                    "inputs": {
                        "destination": ["8", 0],
                        "source": ["6", 0],
                        "x": 0,
                        "y": 0,
                        "resize_source": False,
                        "mask": ["10", 0],
                    },
                },
            }
        )
        result["5"]["inputs"]["latent_image"] = ["12", 0]
        result["7"]["inputs"]["images"] = ["13", 0]
    result["7"]["inputs"]["filename_prefix"] = BUILTIN_FILENAME_PREFIX
    # LoRA model-only nodes are inserted before optional quality passes so a
    # Hires sampler and Impact detailer consume the same server-owned model
    # edge.  With no selected LoRA this leaves the ordinary graph unchanged.
    result = _apply_image_lora_stack(result, values, capabilities, sampler_node_id="5")
    try:
        return apply_image_quality_passes(
            result,
            settings=values,
            capabilities=capabilities,
            sampler_node_id="5",
            decode_node_id="6",
            save_node_id="7",
            clip_ref=["1", 1],
            vae_ref=["1", 2],
            workflow_kind="sdxl",
            reference_image_name=reference_image_name,
            allow_controlnet=not inpaint_requested,
            allow_detailers=not inpaint_requested,
            regional_semantics=image_semantics,
        )
    except ImageQualityBindingError as exc:
        raise ImageWorkflowBindingError(str(exc), code=exc.code) from exc


def _anima_enum_values(capabilities: ComfyCapabilities, class_name: str, input_name: str) -> set[str]:
    return set((capabilities.node_input_enums or {}).get(class_name, {}).get(input_name, ()))


def _validate_anima_template(graph: Mapping[str, Any]) -> None:
    expected_classes = {
        "1": "UNETLoader",
        "2": "CLIPLoader",
        "3": "VAELoader",
        "4": "CLIPTextEncode",
        "5": "CLIPTextEncode",
        "6": "EmptyLatentImage",
        "7": "KSampler",
        "8": "VAEDecode",
        "9": "SaveImage",
    }
    expected_inputs = {
        "1": {"unet_name", "weight_dtype"},
        "2": {"clip_name", "type", "device"},
        "3": {"vae_name"},
        "4": {"text", "clip"},
        "5": {"text", "clip"},
        "6": {"width", "height", "batch_size"},
        "7": {"seed", "steps", "cfg", "sampler_name", "scheduler", "denoise", "model", "positive", "negative", "latent_image"},
        "8": {"samples", "vae"},
        "9": {"filename_prefix", "images"},
    }
    if set(str(key) for key in graph) != set(expected_classes):
        raise ImageWorkflowBindingError("builtin Anima graph shape is invalid")
    for node_id, expected_class in expected_classes.items():
        node = graph.get(node_id)
        if not isinstance(node, Mapping) or node.get("class_type") != expected_class or not isinstance(node.get("inputs"), Mapping):
            raise ImageWorkflowBindingError("builtin Anima graph contains an invalid node")
        if set(node["inputs"]) != expected_inputs[node_id]:
            raise ImageWorkflowBindingError("builtin Anima graph contains unknown node inputs")
    expected_links = {
        "4": {"clip": ["2", 0]},
        "5": {"clip": ["2", 0]},
        "7": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "latent_image": ["6", 0]},
        "8": {"samples": ["7", 0], "vae": ["3", 0]},
        "9": {"images": ["8", 0]},
    }
    for node_id, links in expected_links.items():
        for input_name, expected in links.items():
            if graph[node_id]["inputs"].get(input_name) != expected:
                raise ImageWorkflowBindingError("builtin Anima graph link is not server-owned")
    if graph["1"]["inputs"].get("unet_name") != BUILTIN_ANIMA_CHECKPOINT_PLACEHOLDER:
        raise ImageWorkflowBindingError("builtin Anima checkpoint placeholder is not server-owned")
    if graph["2"]["inputs"].get("clip_name") != "qwen_3_06b_base.safetensors" or graph["3"]["inputs"].get("vae_name") != "qwen_image_vae.safetensors":
        raise ImageWorkflowBindingError("builtin Anima model parts are not server-owned")
    if graph["9"]["inputs"].get("filename_prefix") != BUILTIN_ANIMA_FILENAME_PREFIX:
        raise ImageWorkflowBindingError("builtin Anima output namespace is not server-owned")


def bind_anima_image_graph(
    graph: Mapping[str, Any],
    *,
    selection: ResolvedImageSelection | ImageSelectionRequest | Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
    capabilities: ComfyCapabilities,
    runtime_bindings: Mapping[str, Any] | None = None,
    reference_image_name: str | None = None,
    reference_image_names: Sequence[str] | None = None,
    pose_image_name: str | None = None,
) -> dict[str, Any]:
    """明示Anima profileをexact live componentsと専用graphへ結びつける。"""
    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        raise ImageWorkflowBindingError("ComfyUI capability inventory is unavailable", code="comfy_unavailable")
    required_nodes = {"UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"}
    missing_nodes = sorted(required_nodes - set(capabilities.node_classes))
    if missing_nodes:
        raise ImageWorkflowBindingError(f"ComfyUI is missing an Anima node: {missing_nodes[0]}", code="required_node_missing")
    executor_kind, _selection_id, model_id, provider_model_id, selection_settings = _selection_values(selection)
    if executor_kind != "comfy":
        raise ImageWorkflowBindingError("Anima image binder requires a ComfyUI selection")
    checkpoint_name = str(provider_model_id or "")
    if not checkpoint_name:
        # Server-side callers may retain only the opaque model ID; resolve it
        # against the live UNET enum rather than guessing another checkpoint.
        checkpoint_name = model_id
    unet_values = _anima_enum_values(capabilities, "UNETLoader", "unet_name")
    if checkpoint_name not in unet_values:
        raise ImageWorkflowBindingError("selected Anima checkpoint is missing from the live inventory", code="model_missing")
    profile = anima_profile_for_checkpoint(checkpoint_name)
    if profile is None:
        raise ImageWorkflowBindingError("Anima model profile is not registered", code="workflow_unavailable")
    if len(anima_inventory_matches(profile, tuple(unet_values))) != 1:
        raise ImageWorkflowBindingError("Anima model inventory paths are ambiguous", code="workflow_unavailable")
    is_lavender = profile.workflow == ANIMA_LAVENDER_WORKFLOW
    is_lavender_core = is_lavender and graph == build_lavender_core_image_graph()
    expected_bindings = LAVENDER_RUNTIME_BINDINGS if is_lavender and not is_lavender_core else ANIMA_RUNTIME_BINDINGS
    if is_lavender:
        if not is_lavender_core and graph != build_lavender_image_graph():
            raise ImageWorkflowBindingError("Lavender requires its exact server-owned workflow revision", code="workflow_unavailable")
        lavender_required_nodes = ANIMA_LAVENDER_EXTRA_NODES if is_lavender_core else ANIMA_LAVENDER_V1_EXTRA_NODES
        required_inputs_by_node = ANIMA_LAVENDER_NODE_INPUTS if is_lavender_core else ANIMA_LAVENDER_V1_NODE_INPUTS
        missing = sorted(set(lavender_required_nodes) - set(capabilities.node_classes))
        if missing:
            raise ImageWorkflowBindingError(f"Lavender workflow node is missing: {missing[0]}", code="required_node_missing")
        # 存在していても異なるnode契約を使わない。入力schemaを取得できない旧runtimeは保留。
        for node_class, required_inputs in required_inputs_by_node.items():
            live_inputs = set((capabilities.node_inputs or {}).get(node_class, ()))
            if not required_inputs.issubset(live_inputs):
                raise ImageWorkflowBindingError("Lavender node input contract is unavailable", code="workflow_unavailable")
        levels = _anima_enum_values(capabilities, "DanbooruCaptionJSON", "preference_level")
        if not is_lavender_core and "best" not in levels:
            raise ImageWorkflowBindingError("Lavender caption preference is unavailable", code="workflow_unavailable")
    else:
        _validate_anima_template(graph)
    if runtime_bindings and {
        key: _binding_target(value) for key, value in runtime_bindings.items()
    } != {key: _binding_target(value) for key, value in expected_bindings.items()}:
        raise ImageWorkflowBindingError("Anima runtime bindings do not match the selected workflow")
    if "qwen_3_06b_base.safetensors" not in _anima_enum_values(capabilities, "CLIPLoader", "clip_name"):
        raise ImageWorkflowBindingError("Anima Qwen text encoder is missing from the live inventory", code="model_missing")
    if "qwen_image_vae.safetensors" not in _anima_enum_values(capabilities, "VAELoader", "vae_name"):
        raise ImageWorkflowBindingError("Anima Qwen VAE is missing from the live inventory", code="model_missing")
    values: dict[str, Any] = dict(profile.defaults)
    if isinstance(selection_settings, Mapping):
        values.update(selection_settings)
        if "negative" in selection_settings and "negative_prompt" not in selection_settings:
            values["negative_prompt"] = selection_settings["negative"]
    if settings is not None:
        if not isinstance(settings, Mapping):
            raise ImageWorkflowBindingError("image settings must be an object")
        values.update(settings)
        # 明示aliasを空のprofile既定値で隠さない。canonical値は同一source内で優先。
        if "negative" in settings and "negative_prompt" not in settings:
            values["negative_prompt"] = settings["negative"]
    reject_retired_inpaint_request(values)
    unknown = set(values) - _ANIMA_ALLOWED_SETTINGS
    if unknown:
        raise ImageWorkflowBindingError(f"unknown Anima image control: {sorted(unknown)[0]}")
    if "checkpoint" in values and values["checkpoint"] not in {checkpoint_name, model_id}:
        raise ImageWorkflowBindingError("Anima checkpoint setting does not match the selected model")
    sampler_values = comfy_sampler_options(capabilities)
    scheduler_values = comfy_scheduler_options(capabilities)
    sampler = values.get("sampler_name", "er_sde")
    scheduler = values.get("scheduler", "simple")
    if isinstance(sampler, str):
        sampler = comfy_sampler_name_for_option(sampler, capabilities) or sampler
    if isinstance(scheduler, str):
        scheduler = comfy_scheduler_name_for_option(scheduler, capabilities) or scheduler
    if sampler_values and sampler not in {item.label for item in sampler_values}:
        raise ImageWorkflowBindingError("Anima sampler is not in the live ComfyUI enum")
    if scheduler_values and scheduler not in {item.label for item in scheduler_values}:
        raise ImageWorkflowBindingError("Anima scheduler is not in the live ComfyUI enum")
    prompt = values.get("positive_prompt", values.get("prompt", values.get("positive", "")))
    negative = values.get("negative_prompt", values.get("negative", ""))
    if not isinstance(prompt, str) or not isinstance(negative, str) or "\x00" in prompt or "\x00" in negative or len(prompt) > 16000 or len(negative) > 16000:
        raise ImageWorkflowBindingError("Anima prompt is invalid")
    if not profile.lora_supported and any(values.get(f"lora_{slot}_id") not in (None, "") for slot in range(1, IMAGE_LORA_MAX_COUNT + 1)):
        raise ImageWorkflowBindingError("This Anima profile requires a verified compatible LoRA remapping workflow", code="unsupported_feature_combination")
    reference_mode = values.get("reference_mode", ANIMA_REFERENCE_MODE_NONE)
    if not isinstance(reference_mode, str) or reference_mode not in {ANIMA_REFERENCE_MODE_NONE, ANIMA_REFERENCE_MODE_LLLITE, SNAPREF_MODE, SNAPREF_V2S_MODE, V2_MODE} | ROLE_REF_KV_MODES:
        raise _anima_reference_error("Anima reference mode is unsupported")
    if reference_image_name is not None and reference_mode == ANIMA_REFERENCE_MODE_NONE:
        # A staged asset is an explicit server-side intent.  Do not silently
        # drop it when an old caller omitted the semantic mode control.
        reference_mode = ANIMA_REFERENCE_MODE_LLLITE
    if reference_mode != SNAPREF_V2S_MODE and reference_image_names and len(reference_image_names) > 1:
        raise _anima_reference_error("Only SnapRef v2s supports multiple Anima reference images")
    if reference_mode == SNAPREF_V2S_MODE:
        names = tuple(reference_image_names or ((reference_image_name,) if reference_image_name else ()))
        if not 1 <= len(names) <= 8:
            raise _anima_reference_error("SnapRef v2s requires 1 to 8 staged images")
        names = tuple(_safe_staged_image_name(name) for name in names)
        if any("/" in name or not name.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp", ".avif")) for name in names):
            raise _anima_reference_error("SnapRef v2s requires staged image basenames in a supported format")
        readiness = inspect_snapref_v2s(capabilities)
        if not readiness.ready:
            raise _anima_reference_error(f"[{readiness.reason}] {readiness.message}")
        mode = values.get("snapref_mode", "Style")
        if mode not in SNAPREF_V2S_MODES:
            raise _anima_reference_error("Invalid SnapRef v2s mode")
        fidelity = _number(values.get("snapref_fidelity", 1.0), "snapref_fidelity", minimum=0, maximum=1)
        strengths = [_number(values.get(f"snapref_strength_{i}", 1.0), f"snapref_strength_{i}", minimum=0, maximum=2) for i in range(1, len(names) + 1)]
    if pose_image_name is not None and reference_mode not in ROLE_REF_KV_MODES:
        raise _anima_reference_error("Pose image is unsupported for this reference mode")
    if reference_mode in ROLE_REF_KV_MODES:
        if reference_image_name is None:
            raise _anima_reference_error("Role Ref KV requires one staged identity image")
        if reference_mode == ROLE_REF_KV_V2 and pose_image_name is not None:
            raise _anima_reference_error("Role Ref KV v2 does not support a pose image")
        if reference_mode == ROLE_REF_KV_SDPOSE and pose_image_name is None:
            raise _anima_reference_error("Role Ref KV SDPose requires a pose image")
        reference_image_name = _safe_staged_image_name(reference_image_name)
        if pose_image_name is not None:
            pose_image_name = _safe_staged_image_name(pose_image_name)
        role_ref = inspect_role_ref_kv(capabilities, reference_mode, checkpoint_name)
        if not role_ref.ready:
            raise _anima_reference_error(f"[{role_ref.reason}] {role_ref.message}")
        role_strength = _number(values.get("reference_role_ref_kv_strength", 1.0), "reference_role_ref_kv_strength", minimum=0, maximum=2)
    if reference_mode == SNAPREF_MODE:
        if reference_image_name is None:
            raise _anima_reference_error("SnapRef char requires one staged image asset")
        reference_image_name = _safe_staged_image_name(reference_image_name)
        snapref = inspect_snapref(capabilities, SNAPREF_ADAPTER_ID)
        if not snapref.ready:
            raise _anima_reference_error(f"[{snapref.reason}] {snapref.message}")
    if reference_mode == V2_MODE:
        if reference_image_name is None:
            raise _anima_reference_error("Anima Ref Adapter v2 requires one staged image asset")
        reference_image_name = _safe_staged_image_name(reference_image_name)
        readiness = inspect_reference_v2(capabilities)
        if not readiness.ready:
            raise _anima_reference_error(f"[{readiness.reason}] {readiness.message}")
        v2_strength = _number(values.get("reference_v2_strength", 1.0), "reference_v2_strength", minimum=0, maximum=2)
        v2_guidance = _number(values.get("reference_v2_guidance", 4.5), "reference_v2_guidance", minimum=0, maximum=20)
        v2_end = _number(values.get("reference_v2_end", 1.0), "reference_v2_end", minimum=0, maximum=1)
        v2_correction = values.get("reference_v2_correction", "apg")
        if v2_correction not in ("apg", "rescale", "none"):
            raise _anima_reference_error("Anima Ref Adapter v2 correction is unsupported")
    if reference_mode == ANIMA_REFERENCE_MODE_LLLITE:
        if not (profile.reference_supported or profile.kawai_inpaint_supported):
            raise _anima_reference_error("This Anima model is registered for text-to-image only")
        if reference_image_name is None:
            raise _anima_reference_error("Anima LLLite reference requires one staged image asset")
        reference_image_name = _safe_staged_image_name(reference_image_name)
        optional_nodes = {"LoadImage", "ModelPatchLoader", "AnimaLLLiteApply"}
        missing_reference_nodes = sorted(optional_nodes - set(capabilities.node_classes))
        if missing_reference_nodes:
            raise _anima_reference_error(f"Anima LLLite reference node is unavailable: {missing_reference_nodes[0]}")
        patch_id = values.get("reference_patch_id", ANIMA_REFERENCE_PATCH_ID)
        if not isinstance(patch_id, str) or patch_id not in ANIMA_REFERENCE_PATCHES:
            raise _anima_reference_error("Anima LLLite reference patch selection is unsupported")
        if patch_id == ANIMA_INPAINT_PATCH_ID:
            if not profile.kawai_inpaint_supported:
                raise _anima_reference_error("Kawai Inpaint is not supported for this Anima profile")
            try:
                patch_name = attest_inpaint_reference(
                    capabilities,
                    lambda name: comfy_model_patch_attestation(capabilities, name),
                )
            except AnimaReferenceError as exc:
                raise _anima_reference_error(str(exc)) from exc
        else:
            if not profile.reference_supported:
                raise _anima_reference_error("Any-test reference is not supported for this Anima profile")
            patch_name = ANIMA_REFERENCE_PATCHES[patch_id]
            patch_values = _anima_enum_values(capabilities, "ModelPatchLoader", "name")
            if patch_name not in patch_values:
                raise _anima_reference_error("Anima LLLite reference patch is missing from the live inventory")
        strength = _number(values.get("reference_strength", 0.8), "reference_strength", minimum=-10, maximum=10)
        start_percent = _number(values.get("reference_start_percent", 0.0), "reference_start_percent", minimum=0, maximum=1)
        end_percent = _number(values.get("reference_end_percent", 1.0), "reference_end_percent", minimum=0, maximum=1)
        if start_percent > end_percent:
            raise _anima_reference_error("Anima reference start percent must not exceed end percent")
    bound = {
        "checkpoint": checkpoint_name,
        "positive_prompt": prompt,
        "negative_prompt": negative,
        "width": _number(values.get("width", 1536), "width", integer=True, minimum=64, maximum=4096),
        "height": _number(values.get("height", 1280), "height", integer=True, minimum=64, maximum=4096),
        "seed": _number(values.get("seed", 0), "seed", integer=True, minimum=0, maximum=9223372036854775807),
        "steps": _number(values.get("steps", 30), "steps", integer=True, minimum=1, maximum=150),
        "cfg": _number(values.get("cfg", 4.0), "cfg", minimum=0, maximum=30),
        "sampler_name": sampler,
        "scheduler": scheduler,
        "denoise": _number(values.get("denoise", 1.0), "denoise", minimum=0, maximum=1),
    }
    result = copy.deepcopy(dict(graph))
    if is_lavender_core:
        bound["positive_prompt"] = format_lavender_caption(prompt)
    for name, value in bound.items():
        node_id, input_name = _binding_target((runtime_bindings or expected_bindings).get(name))
        result[node_id]["inputs"][input_name] = value

    if reference_mode == SNAPREF_V2S_MODE:
        apply_id = next(str(i) for i in range(10, 1000) if str(i) not in result)
        inputs = {
            "model": result["7"]["inputs"]["model"], "clip": ["2", 0], "vae": ["3", 0],
            "adapter": readiness.adapter_name, "mode": mode, "fidelity": fidelity,
        }
        for i, (name, strength) in enumerate(zip(names, strengths), 1):
            suffix = "" if i == 1 else f"_{i}"
            inputs[f"reference{suffix}"] = name
            inputs[f"strength{suffix}"] = strength
        result[apply_id] = {"class_type": "SnapRefSimple", "inputs": inputs}
        result["7"]["inputs"]["model"] = [apply_id, 0]
    # 通常 LoRA を Role Ref KV より先に適用する。
    if reference_mode in ROLE_REF_KV_MODES:
        result["6"]["class_type"] = "EmptySD3LatentImage"
        sampling_id = next(str(i) for i in range(10, 1000) if str(i) not in result)
        result[sampling_id] = {"class_type": "ModelSamplingSD3", "inputs": {"model": result["7"]["inputs"]["model"], "shift": 3.0}}
        result["7"]["inputs"]["model"] = [sampling_id, 0]
        result = _apply_image_lora_stack(result, values, capabilities, sampler_node_id="7")
        available_ids = (str(i) for i in range(10, 1000) if str(i) not in result)
        image_id = next(available_ids)
        result[image_id] = {"class_type": "LoadImage", "inputs": {"image": reference_image_name}}
        pose_ref = None
        if pose_image_name is not None:
            pose_id = next(available_ids)
            result[pose_id] = {"class_type": "LoadImage", "inputs": {"image": pose_image_name}}
            pose_ref = [pose_id, 0]
            if reference_mode == ROLE_REF_KV_SDPOSE:
                pose_ref = add_sdpose_chain(result, image_ref=pose_ref, checkpoint_name=role_ref.pose_checkpoint_name)
        apply_id = next(str(i) for i in range(10, 1000) if str(i) not in result)
        inputs = {"model": result["7"]["inputs"]["model"], "vae": ["3", 0],
                  "adapter": role_ref.adapter_name, "inject": "cond only", "ref_megapixels": 0.5625,
                  "sigma": "auto", "image": [image_id, 0], "strength": role_strength}
        if pose_ref is not None:
            inputs["pose_image"] = pose_ref
        result[apply_id] = {"class_type": "AnimaRoleRefKVApply", "inputs": inputs}
        result["7"]["inputs"]["model"] = [apply_id, 0]
    if reference_mode == SNAPREF_MODE:
        snap_graph = build_anima_snapref_image_graph()
        available_ids = (str(i) for i in range(10, 1000) if str(i) not in result)
        image_id, apply_id = (next(available_ids) for _ in range(2))
        result[image_id] = snap_graph["10"]
        result[apply_id] = snap_graph["11"]
        result[image_id]["inputs"]["image"] = reference_image_name
        result[apply_id]["inputs"].update({"adapter": snapref.adapter_name, "image": [image_id, 0], "model": result["7"]["inputs"]["model"]})
        result["7"]["inputs"]["model"] = [apply_id, 0]
    if reference_mode == V2_MODE:
        available_ids = (str(i) for i in range(10, 1000) if str(i) not in result)
        image_id, apply_id = (next(available_ids) for _ in range(2))
        result[image_id] = {"class_type": "LoadImage", "inputs": {"image": reference_image_name}}
        result[apply_id] = {"class_type": "AnimaRefAdapter", "inputs": {
            "model": result["7"]["inputs"]["model"], "vae": ["3", 0], "image": [image_id, 0],
            "lora_name": V2_FILENAME, "strength": v2_strength, "ref_guidance": v2_guidance,
            "correction": v2_correction, "ref_end": v2_end, "ref_megapixels": 1.0,
        }}
        result["7"]["inputs"]["model"] = [apply_id, 0]
    if reference_mode == ANIMA_REFERENCE_MODE_LLLITE:
        # Optional reference conditioning is injected only when a staged
        # image is present.  The basic nine-node text-to-image graph remains
        # byte-for-byte unchanged when no input assets are supplied.
        available_ids = (str(i) for i in range(10, 1000) if str(i) not in result)
        image_id, patch_node_id, apply_id, mask_id = (next(available_ids) for _ in range(4))
        result[image_id] = {"class_type": "LoadImage", "inputs": {"image": reference_image_name}}
        result[patch_node_id] = {"class_type": "ModelPatchLoader", "inputs": {"name": patch_name}}
        result[apply_id] = {
            "class_type": "AnimaLLLiteApply",
            "inputs": {
                "model": result["7"]["inputs"]["model"],
                "model_patch": [patch_node_id, 0],
                "image": [image_id, 0],
                "strength": strength,
                "start_percent": start_percent,
                "end_percent": end_percent,
            },
        }
        result["7"]["inputs"]["model"] = [apply_id, 0]
        if patch_id == ANIMA_INPAINT_PATCH_ID:
            try:
                add_inpaint_reference_mask(result, image_node_id=image_id, patch_node_id=patch_node_id, apply_node_id=apply_id, mask_node_id=mask_id)
            except AnimaReferenceError as exc:
                raise _anima_reference_error(str(exc)) from exc
    result["9"]["inputs"]["filename_prefix"] = BUILTIN_ANIMA_FILENAME_PREFIX
    if reference_mode not in ROLE_REF_KV_MODES:
        result = _apply_image_lora_stack(result, values, capabilities, sampler_node_id="7")
    try:
        return apply_image_quality_passes(
            result,
            settings=values,
            capabilities=capabilities,
            sampler_node_id="7",
            decode_node_id="8",
            save_node_id="9",
            clip_ref=["2", 0],
            vae_ref=["3", 0],
            workflow_kind="anima",
            allow_controlnet=False,
            allow_detailers=False,
        )
    except ImageQualityBindingError as exc:
        raise ImageWorkflowBindingError(str(exc), code=exc.code) from exc



def bind_anima_body_repair_graph(
    graph: Mapping[str, Any],
    *,
    selection: ResolvedImageSelection | ImageSelectionRequest | Mapping[str, Any],
    settings: Mapping[str, Any] | None = None,
    capabilities: ComfyCapabilities,
    runtime_bindings: Mapping[str, Any] | None = None,
    source_image_name: str,
    binary_mask_image_name: str,
    soft_mask_image_name: str,
    inpaint_patch_attestation: ComfyModelPatchAttestation | None,
    repair_strength: float,
    denoise: float,
    structure_guide_enabled: bool,
    structure_image_name: str | None = None,
    structure_strength: float = 0.55,
) -> dict[str, Any]:
    """Bind the dedicated server-owned Anima Body Repair graph.

    Generic Anima reference conditioning intentionally remains in
    :func:`bind_anima_image_graph`; this binder owns the inpaint graph's
    source/mask staging, exact four-channel patch attestation, and optional
    Anytest structure guide.
    """

    if not isinstance(capabilities, ComfyCapabilities) or not capabilities.available:
        raise ImageWorkflowBindingError(
            "ComfyUI capability inventory is unavailable",
            code="comfy_unavailable",
        )

    # Bind the immutable Anima text/UNET controls through the normal binder
    # first.  Body Repair never passes generic reference controls, so this
    # leaves the existing Anima path byte-for-byte unchanged for ordinary runs.
    try:
        result = bind_anima_image_graph(
            graph,
            selection=selection,
            settings=settings,
            capabilities=capabilities,
            runtime_bindings=runtime_bindings,
            reference_image_name=None,
        )
    except ImageWorkflowBindingError:
        raise

    profile = anima_profile_for_checkpoint(result["1"]["inputs"]["unet_name"])
    if profile is None or not profile.kawai_inpaint_supported:
        raise _anima_reference_error("Body Repair requires a Kawai-supported Anima profile")

    if not all(
        isinstance(value, str) and value
        for value in (
            source_image_name,
            binary_mask_image_name,
            soft_mask_image_name,
        )
    ):
        raise ImageWorkflowBindingError(
            "Body Repair requires source, binary mask, and soft mask",
            code="unsupported_reference_mode",
        )
    source_name = _safe_staged_image_name(source_image_name)
    mask_name = _safe_staged_image_name(binary_mask_image_name)
    soft_mask_name = _safe_staged_image_name(soft_mask_image_name)

    required_nodes = {
        "LoadImage",
        "ImageToMask",
        "VAEEncode",
        "SetLatentNoiseMask",
        "ImageCompositeMasked",
        "ModelPatchLoader",
        "AnimaLLLiteApply",
    }
    missing_nodes = sorted(required_nodes - set(capabilities.node_classes))
    if missing_nodes:
        raise ImageWorkflowBindingError(
            f"Anima Body Repair node is unavailable: {missing_nodes[0]}",
            code="unsupported_reference_mode",
        )

    patch_values = _anima_enum_values(capabilities, "ModelPatchLoader", "name")
    if ANIMA_INPAINT_PATCH_FILENAME not in patch_values:
        raise ImageWorkflowBindingError(
            "Anima Body Repair inpainting patch is missing from the live inventory",
            code="unsupported_reference_mode",
        )

    # A live enum is necessary but not sufficient: attest the exact file
    # winner and metadata so Anytest/reference cannot be used for masked
    # inpainting by filename substitution.
    if not isinstance(inpaint_patch_attestation, ComfyModelPatchAttestation) or not (
        getattr(inpaint_patch_attestation, "model_patch_name", None)
        == ANIMA_INPAINT_PATCH_FILENAME
        and getattr(inpaint_patch_attestation, "sha256", None)
        == ANIMA_INPAINT_PATCH_SHA256
        and getattr(inpaint_patch_attestation, "cond_in_channels", None)
        == 4
        and getattr(inpaint_patch_attestation, "inpaint_masked_input", None)
        is True
    ):
        raise ImageWorkflowBindingError(
            "Anima Body Repair inpainting patch is not attested",
            code="unsupported_reference_mode",
        )

    def _bounded_number(value: Any, name: str, minimum: float, maximum: float) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ImageWorkflowBindingError(
                f"Body Repair {name} is invalid",
                code="unsupported_reference_mode",
            ) from None
        if not math.isfinite(number) or not minimum <= number <= maximum:
            raise ImageWorkflowBindingError(
                f"Body Repair {name} is outside supported bounds",
                code="unsupported_reference_mode",
            )
        return number

    repair_strength = _bounded_number(repair_strength, "strength", -10.0, 10.0)
    denoise = _bounded_number(denoise, "denoise", 0.05, 1.0)
    structure_strength = _bounded_number(
        structure_strength,
        "structure strength",
        -10.0,
        10.0,
    )
    if not isinstance(structure_guide_enabled, bool):
        raise ImageWorkflowBindingError(
            "Body Repair structure guide flag is invalid",
            code="unsupported_reference_mode",
        )
    if structure_guide_enabled:
        if not isinstance(structure_image_name, str) or not structure_image_name:
            raise ImageWorkflowBindingError(
                "Body Repair structure guide is missing",
                code="unsupported_reference_mode",
            )
        structure_name = _safe_staged_image_name(structure_image_name)
        if ANIMA_REFERENCE_PATCH_FILENAME not in patch_values:
            raise ImageWorkflowBindingError(
                "Anima structure guide patch is missing from the live inventory",
                code="unsupported_reference_mode",
            )
    else:
        structure_name = None

    result["20"] = {
        "class_type": "LoadImage",
        "inputs": {"image": source_name},
    }
    result["21"] = {
        "class_type": "LoadImage",
        "inputs": {"image": mask_name},
    }
    result["22"] = {
        "class_type": "ImageToMask",
        "inputs": {"image": ["21", 0], "channel": "red"},
    }
    result["23"] = {
        "class_type": "LoadImage",
        "inputs": {"image": soft_mask_name},
    }
    result["24"] = {
        "class_type": "ImageToMask",
        "inputs": {"image": ["23", 0], "channel": "red"},
    }
    result["25"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": ["20", 0], "vae": ["3", 0]},
    }
    result["26"] = {
        "class_type": "SetLatentNoiseMask",
        "inputs": {"samples": ["25", 0], "mask": ["22", 0]},
    }
    result["27"] = {
        "class_type": "ModelPatchLoader",
        "inputs": {"name": ANIMA_INPAINT_PATCH_FILENAME},
    }
    result["28"] = {
        "class_type": "AnimaLLLiteApply",
        "inputs": {
            "model": result["7"]["inputs"]["model"],
            "model_patch": ["27", 0],
            "image": ["20", 0],
            "mask": ["22", 0],
            "strength": repair_strength,
            "start_percent": 0.0,
            "end_percent": 1.0,
        },
    }
    final_model_ref: list[Any] = ["28", 0]

    if structure_guide_enabled:
        result["29"] = {
            "class_type": "LoadImage",
            "inputs": {"image": structure_name},
        }
        result["30"] = {
            "class_type": "ModelPatchLoader",
            "inputs": {"name": ANIMA_REFERENCE_PATCH_FILENAME},
        }
        result["31"] = {
            "class_type": "AnimaLLLiteApply",
            "inputs": {
                "model": ["28", 0],
                "model_patch": ["30", 0],
                "image": ["29", 0],
                "strength": structure_strength,
                "start_percent": 0.0,
                "end_percent": 1.0,
            },
        }
        final_model_ref = ["31", 0]

    result["32"] = {
        "class_type": "ImageCompositeMasked",
        "inputs": {
            "destination": ["20", 0],
            "source": ["8", 0],
            "x": 0,
            "y": 0,
            "resize_source": False,
            "mask": ["24", 0],
        },
    }

    sampler = dict(result["7"])
    sampler_inputs = dict(sampler["inputs"])
    sampler_inputs["model"] = final_model_ref
    sampler_inputs["latent_image"] = ["26", 0]
    sampler_inputs["denoise"] = denoise
    sampler["inputs"] = sampler_inputs
    result["7"] = sampler
    result["9"]["inputs"]["filename_prefix"] = BUILTIN_ANIMA_FILENAME_PREFIX
    result["9"]["inputs"]["images"] = ["32", 0]
    return result


bind_sdxl_execution_graph = bind_image_execution_graph
bind_image_graph = bind_image_execution_graph
bind_sdxl_graph = bind_image_execution_graph
bind_sdxl_inpaint_graph = bind_image_execution_graph
bind_anima_graph = bind_anima_image_graph


def bind_flux3_klein_image_graph(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Expose the Klein binder through the common image binding error type."""

    try:
        return _bind_flux3_klein_image_graph(*args, **kwargs)
    except Flux3KleinWorkflowError as exc:
        raise ImageWorkflowBindingError(str(exc), code=exc.code) from exc


def bind_moss_image_graph(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Expose the MOSS-Image binder through the common image binding error type."""

    try:
        return _bind_moss_image_graph(*args, **kwargs)
    except MossImageWorkflowError as exc:
        raise ImageWorkflowBindingError(str(exc), code=exc.code) from exc


__all__ = [
    "BUILTIN_CHECKPOINT_PLACEHOLDER",
    "BUILTIN_FILENAME_PREFIX",
    "BUILTIN_IMAGE_WORKFLOW_DEFINITION_ID",
    "BUILTIN_IMAGE_WORKFLOW_NAME",
    "BUILTIN_ANIMA_CHECKPOINT_PLACEHOLDER",
    "BUILTIN_ANIMA_FILENAME_PREFIX",
    "BUILTIN_ANIMA_WORKFLOW_DEFINITION_ID",
    "BUILTIN_ANIMA_WORKFLOW_NAME",
    "ANIMA_REFERENCE_MODE_NONE",
    "ANIMA_REFERENCE_MODE_LLLITE",
    "ANIMA_REFERENCE_PATCH_ID",
    "ANIMA_REFERENCE_PATCH_FILENAME",
    "ANIMA_REFERENCE_PATCHES",
    "ANIMA_INPAINT_PATCH_ID",
    "ANIMA_INPAINT_PATCH_FILENAME",
    "ANIMA_INPAINT_PATCH_SHA256",
    "LOCAL_REGIONAL_NODE_CLASSES",
    "LOCAL_REGIONAL_MAX_CHARACTERS",
    "UNSUPPORTED_FEATURE_COMBINATION_CODE",
    "LOCAL_REGIONAL_INPAINT_ERROR",
    "BUILTIN_IMAGE_RUNTIME_BINDINGS",
    "IMAGE_RUNTIME_BINDINGS",
    "ANIMA_RUNTIME_BINDINGS",
    "BUILTIN_ANIMA_RUNTIME_BINDINGS",
    "FLUX3_KLEIN_WORKFLOW",
    "BUILTIN_FLUX3_KLEIN_WORKFLOW_DEFINITION_ID",
    "BUILTIN_FLUX3_KLEIN_WORKFLOW_NAME",
    "BUILTIN_FLUX3_KLEIN_FILENAME_PREFIX",
    "FLUX3_KLEIN_MAX_REFERENCES",
    "FLUX3_KLEIN_RUNTIME_BINDINGS",
    "FLUX3_KLEIN_T2I_RUNTIME_BINDINGS",
    "FLUX3_KLEIN_IMAGE_EDIT_RUNTIME_BINDINGS",
    "Flux3KleinWorkflowError",
    "ImageWorkflowBindingError",
    "IMAGE_QUALITY_ALLOWED_SETTINGS",
    "ImageQualityBindingError",
    "SDXL_RUNTIME_BINDINGS",
    "bind_image_execution_graph",
    "bind_image_graph",
    "bind_sdxl_graph",
    "bind_sdxl_execution_graph",
    "bind_sdxl_inpaint_graph",
    "bind_anima_image_graph",
    "bind_anima_body_repair_graph",
    "bind_anima_graph",
    "bind_flux3_klein_image_graph",
    "bind_moss_image_graph",
    "build_builtin_image_workflow_definition",
    "build_builtin_sdxl_graph",
    "build_sdxl_graph",
    "build_sdxl_image_graph",
    "build_sdxl_inpaint_graph",
    "builtin_sdxl_workflow_definition",
    "build_anima_image_graph",
    "builtin_anima_workflow_definition",
    "build_flux3_klein_graph",
    "build_builtin_flux3_klein_graph",
    "build_flux3_klein_t2i_graph",
    "build_flux3_klein_image_edit_graph",
    "builtin_flux3_klein_workflow_definition",
    "ensure_builtin_image_workflows",
    "provision_builtin_moss_image_workflow",
    "provision_builtin_moss_serenity_workflow",
    "provision_builtin_moss_kaloscope_workflow",
    "ensure_builtin_flux3_klein_workflow",
    "ensure_builtin_moss_image_workflow",
    "validate_flux3_klein_graph",
    "MOSS_IMAGE_WORKFLOW",
    "MOSS_SERENITY_WORKFLOW",
    "MOSS_KALOSCOPE_ARTIST_WORKFLOW",
    "MOSS_KALOSCOPE_MIX_WORKFLOW",
    "MOSS_KALOSCOPE_REFERENCE_WORKFLOW",
    "BUILTIN_MOSS_IMAGE_WORKFLOW_DEFINITION_ID",
    "BUILTIN_MOSS_IMAGE_WORKFLOW_NAME",
    "BUILTIN_MOSS_IMAGE_FILENAME_PREFIX",
    "BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_DEFINITION_ID",
    "BUILTIN_MOSS_IMAGE_DMD_WORKFLOW_NAME",
    "MOSS_IMAGE_RUNTIME_BINDINGS",
    "MossImageWorkflowError",
    "builtin_moss_image_workflow_definition",
    "build_moss_image_dmd_graph",
]

