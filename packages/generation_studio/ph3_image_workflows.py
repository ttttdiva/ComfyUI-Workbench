"""P-H3-Image のサーバー所有 graph と順序付き画像編集 binder。"""
from __future__ import annotations

import copy
import inspect
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .domain import ScopeViolation
from .ph3_image_profiles import (
    PH3_IMAGE_REQUIRED_NODES, PH3_IMAGE_SIGMAS, PH3_IMAGE_WORKFLOW,
    PH3_IMAGE_MAX_INPUTS, PH3_IMAGE_DEFAULTS, PH3_IMAGE_ASSETS,
    is_ph3_image_selection, live_ph3_image_asset, normalize_ph3_image_settings,
    ph3_image_missing_components,
)
from .workflow import WorkflowDefinitionInput, WorkflowRegistry

# PrunaAI の固定 revision に含まれる公式 upsampler instruction。
PH3_T2I_UPSAMPLER_FORMAT = 'Aspect ratio: 1:1\nRequest: {a}'
PH3_EDIT_UPSAMPLER_FORMAT = '<|im_start|>user\n<Picture 1>: <|vision_start|><|image_pad|><|vision_end|><Picture 2>: <|vision_start|><|image_pad|><|vision_end|>Edit <Picture 1>. {a}<|im_end|>\n<|im_start|>assistant\n<think>\n'

PH3_IMAGE_DEFINITION_ID = "wfd_builtin_image_ph3"
PH3_IMAGE_BINDINGS = {
    "unet_name": {"node_id": "1", "input": "unet_name"},
    "clip_name": {"node_id": "2", "input": "clip_name"},
    "vae_name": {"node_id": "3", "input": "vae_name"},
    "positive_prompt": {"node_id": "13", "input": "value"},
    "width": {"node_id": "4", "input": "width"},
    "height": {"node_id": "4", "input": "height"},
    "seed": {"node_id": "6", "input": "noise_seed"},
    "prompt_upsampling_enabled": {"node_id": "14", "input": "switch"},
}


class Ph3ImageWorkflowError(ValueError):
    def __init__(self, message: str, *, code: str = "workflow_unavailable") -> None:
        super().__init__(message)
        self.code = code


def _node(kind: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": kind, "inputs": inputs}


def build_ph3_image_graph() -> dict[str, Any]:
    """公式固定 revision のネイティブ経路。参照 edge は binder だけが追加する。"""
    return {
        "1": _node("UNETLoader", unet_name="__studio_ph3_unet__", weight_dtype="default"),
        "2": _node("CLIPLoader", clip_name="__studio_ph3_encoder__", type="minimax", device="default"),
        "3": _node("VAELoader", vae_name="__studio_ph3_vae__"),
        "4": _node("PH3ImageConditioning", clip=["2", 0], vae=["3", 0], prompt=["14", 0], width=2048, height=2048),
        "5": _node("MiniMaxH3SigmaShift", model=["1", 0], shift_video=1.0, shift_audio=1.0),
        "6": _node("RandomNoise", noise_seed=0),
        "7": _node("BasicGuider", model=["5", 0], conditioning=["4", 0]),
        "8": _node("KSamplerSelect", sampler_name="euler"),
        "9": _node("ManualSigmas", sigmas=PH3_IMAGE_SIGMAS),
        "10": _node("SamplerCustomAdvanced", noise=["6", 0], guider=["7", 0], sampler=["8", 0], sigmas=["9", 0], latent_image=["4", 1]),
        "11": _node("VAEDecode", samples=["10", 0], vae=["3", 0]),
        "12": _node("SaveImage", images=["11", 0], filename_prefix="codex_validation/generation_studio_ph3_image"),
        "13": _node("PrimitiveStringMultiline", value=""),
        "14": _node("ComfySwitchNode", on_false=["13", 0], on_true=["16", 0], switch=True),
        "15": _node("CLIPLoader", clip_name="__studio_ph3_upsampler__", type="minimax", device="default"),
        "16": _node("TextGenerate", clip=["15", 0], system_prompt="", prompt=["17", 0], max_length=3072, sampling_mode="off", thinking=True, use_default_template=True, mtp="auto"),
        "17": _node("StringFormat", f_string=PH3_T2I_UPSAMPLER_FORMAT, **{"values.a": ["13", 0]}),
        "80": _node("PreviewAny", source=["14", 0]),
    }


def ph3_image_workflow_definition() -> WorkflowDefinitionInput:
    return WorkflowDefinitionInput(
        name="Generation Studio P-H3-Image W4A8 v1",
        description="MiniMax-H3 / PrunaAI P-H3-Image。先頭画像を編集元、後続を順序付き参照として扱う。固定8step Euler。",
        input_slots=tuple(PH3_IMAGE_BINDINGS) + ("reference_images",), output_slots=("image",),
        required_capabilities=tuple(sorted(PH3_IMAGE_REQUIRED_NODES)),
        runtime_bindings=copy.deepcopy(PH3_IMAGE_BINDINGS), graph_template=build_ph3_image_graph(),
    )


def _safe_input(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_./ -]{0,199}", value)) and all(p not in {"", ".", ".."} for p in value.split("/"))


def bind_ph3_image_graph(
    graph: Mapping[str, Any], *, selection: Any, settings: Mapping[str, Any], capabilities: Any,
    runtime_bindings: Mapping[str, Any] | None = None, reference_image_names: Sequence[str] = (),
    reference_asset_ids: Sequence[str] = (), semantics: Any = None,
) -> dict[str, Any]:
    if not is_ph3_image_selection(selection):
        raise Ph3ImageWorkflowError("P-H3-Image selection identity mismatch")
    if json.dumps(graph, sort_keys=True, separators=(",", ":")) != json.dumps(build_ph3_image_graph(), sort_keys=True, separators=(",", ":")) or (runtime_bindings is not None and runtime_bindings != PH3_IMAGE_BINDINGS):
        raise Ph3ImageWorkflowError("P-H3-Image graph is not the immutable server template")
    missing = ph3_image_missing_components(capabilities)
    if missing:
        raise Ph3ImageWorkflowError("P-H3-Image dependency missing: " + missing[0])
    try:
        normalized = normalize_ph3_image_settings(settings)
    except (TypeError, ValueError) as exc:
        raise Ph3ImageWorkflowError(str(exc), code="unsupported_control") from exc
    if isinstance(reference_image_names, (str, bytes)) or isinstance(reference_asset_ids, (str, bytes)):
        raise Ph3ImageWorkflowError("P-H3-Image references must be ordered sequences", code="unsupported_reference_mode")
    names, assets = tuple(reference_image_names), tuple(reference_asset_ids)
    if len(names) > PH3_IMAGE_MAX_INPUTS or len(names) != len(assets) or len(set(assets)) != len(assets) or any(not _safe_input(n) for n in names):
        raise Ph3ImageWorkflowError("P-H3-Image staged image order is invalid", code="unsupported_reference_mode")
    if any(not isinstance(a, str) or not re.fullmatch(r"ast_[A-Za-z0-9_-]{8,160}", a) for a in assets):
        raise Ph3ImageWorkflowError("P-H3-Image needs opaque Asset IDs", code="unsupported_reference_mode")
    if semantics is not None and any(getattr(semantics, k, None) for k in ("image_to_image", "inpaint", "vibes", "characters", "region_plan")):
        raise Ph3ImageWorkflowError("P-H3-Image accepts ordered references, not inpaint, strength or region semantics", code="unsupported_reference_mode")
    bound = copy.deepcopy(dict(graph))
    for component, node_id, field in (("unet", "1", "unet_name"), ("encoder", "2", "clip_name"), ("vae", "3", "vae_name"), ("upsampler", "15", "clip_name")):
        bound[node_id]["inputs"][field] = live_ph3_image_asset(capabilities, component)
    provided_model = selection.get("provider_model_id") if isinstance(selection, Mapping) else getattr(selection, "provider_model_id", None)
    if provided_model is not None and provided_model != bound["1"]["inputs"]["unet_name"]:
        raise Ph3ImageWorkflowError("P-H3-Image concrete model does not match the live inventory")
    prompt = normalized.get("positive_prompt", normalized.get("prompt", normalized.get("positive", "")))
    ratio_gcd = math.gcd(normalized["width"], normalized["height"])
    ratio = f"{normalized['width'] // ratio_gcd}:{normalized['height'] // ratio_gcd}"
    bound["17"]["inputs"]["f_string"] = PH3_T2I_UPSAMPLER_FORMAT.replace("1:1", ratio)
    bound["13"]["inputs"]["value"] = prompt
    bound["4"]["inputs"].update(width=normalized["width"], height=normalized["height"])
    bound["6"]["inputs"]["noise_seed"] = normalized["seed"]
    bound["14"]["inputs"]["switch"] = normalized["prompt_upsampling_enabled"]
    if names:
        picture_blocks = "".join(f"<Picture {index + 1}>: <|vision_start|><|image_pad|><|vision_end|>" for index in range(len(names)))
        bound["17"]["inputs"]["f_string"] = re.sub(
            r"(?:<Picture \d+>: <\|vision_start\|><\|image_pad\|><\|vision_end\|>)+",
            lambda _match: picture_blocks, PH3_EDIT_UPSAMPLER_FORMAT, count=1,
        )
        bound["30"] = _node("BatchImagesNode")
        bound["16"]["inputs"]["image"] = ["30", 0]
        for i, name in enumerate(names):
            load_id, scale_id = str(100 + i * 3), str(101 + i * 3)
            bound[load_id] = _node("LoadImage", image=name)
            # 編集元は公式の4MP。追加参照は元画像のまま保持する。
            if i == 0:
                bound["31"] = _node("ImageScaleToTotalPixels", image=[load_id, 0], upscale_method="lanczos", megapixels=4.0, resolution_steps=32)
                bound["4"]["inputs"]["images.image_1"] = ["31", 0]
                bound[scale_id] = _node("ImageScaleToTotalPixels", image=[load_id, 0], upscale_method="lanczos", megapixels=1.0, resolution_steps=1)
                bound["32"] = _node("GetImageSize", image=[scale_id, 0])
            else:
                bound["4"]["inputs"][f"images.image_{i + 1}"] = [load_id, 0]
                bound[scale_id] = _node("ResizeAndPadImage", image=[load_id, 0], target_width=["32", 0], target_height=["32", 1], padding_color="white", interpolation="lanczos")
            bound["30"]["inputs"][f"images.image{i}"] = [scale_id, 0]
    return bound


async def ensure_builtin_ph3_image_workflow(registry: Any = None, *, scope: Any = None, **_: Any) -> Any:
    definition = ph3_image_workflow_definition()
    if registry is None:
        return definition
    if isinstance(registry, WorkflowRegistry) and not callable(getattr(registry, "create_definition", None)):
        for record in getattr(registry, "_definitions", {}).get(PH3_IMAGE_DEFINITION_ID, ()):
            if record.definition == definition:
                return record
        return registry.register(definition, definition_id=PH3_IMAGE_DEFINITION_ID)
    if scope is None:
        raise ScopeViolation("P-H3-Image workflow needs a scoped registry")
    if not scope.can_admin():
        from .image_workflows import _read_registered_builtin
        return await _read_registered_builtin(registry, scope, definition)
    create = getattr(registry, "create_definition", None)
    if not callable(create):
        raise TypeError("P-H3-Image registry is unavailable")
    result = create(scope, definition.model_dump(mode="json"), idempotency_key="builtin-image-ph3-w4a8-v1")
    return await result if inspect.isawaitable(result) else result
