"""P-H3-Image の固定モデル・選択・公式 8-step 契約。"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

PH3_IMAGE_WORKFLOW = "builtin_ph3_image"
PH3_IMAGE_FAMILY_KEY = "p-h3-image"
PH3_IMAGE_MODEL_KEY = "p_h3_image_w4a8"
PH3_IMAGE_REPOSITORY = "PrunaAI/P-H3-Image-Comfy"
PH3_IMAGE_REVISION = "44a0fb73f299da1bb715bdb5ff59ce3fd3c6f543"
PH3_IMAGE_CORE_COMMIT = "576b642e77b4c42f84afe583c8e8f0eef7637618"
PH3_IMAGE_MAX_INPUTS = 8
PH3_IMAGE_SIGMAS = "1.0,0.984753,0.967905,0.951688,0.925372,0.881923,0.810083,0.528718,0.0"
PH3_IMAGE_ASSETS = {
    "unet": ("UNETLoader", "unet_name", "diffusion_models/p-h3-image_w4a8.safetensors", 13362068864, "12ea30d6fde736dd69ef16658ce9438823a06e351ac3fa335cc4a3ce6bb17a43"),
    "encoder": ("CLIPLoader", "clip_name", "text_encoders/p-h3-image_text_encoder_w4a8.safetensors", 3575536021, "d4ae62d48e1de846dd55fc975623434e9326df3449601c4e15bea8b3ccd67293"),
    "upsampler": ("CLIPLoader", "clip_name", "text_encoders/p-h3-image_prompt_upsampler_w4a8.safetensors", 6724096116, "74b206c0e3133aa0d1983fd8658c1526a53863cdcca5184538388e927f4e989b"),
    "vae": ("VAELoader", "vae_name", "vae/p-h3-image_vae_int8_convrot.safetensors", 3146996440, "583e0d43354b6b833aa9a0815a5fac831b1ef6d0c19a7eaa0616980a3dab5ffe"),
}
PH3_IMAGE_REQUIRED_NODES = frozenset({
    "UNETLoader", "CLIPLoader", "VAELoader", "PH3ImageConditioning", "MiniMaxH3SigmaShift",
    "RandomNoise", "BasicGuider", "KSamplerSelect", "ManualSigmas", "SamplerCustomAdvanced",
    "VAEDecode", "SaveImage", "LoadImage", "PrimitiveStringMultiline", "StringFormat",
    "TextGenerate", "ComfySwitchNode", "ImageScaleToTotalPixels", "GetImageSize",
    "ResizeAndPadImage", "BatchImagesNode", "PreviewAny",
})
PH3_IMAGE_REQUIRED_INPUTS = {
    "PH3ImageConditioning": frozenset({"clip", "prompt", "width", "height", "vae", *(f"images.image_{i}" for i in range(1, 9))}),
    "TextGenerate": frozenset({"clip", "prompt", "system_prompt", "max_length", "sampling_mode", "thinking", "use_default_template", "mtp", "image"}),
    "ComfySwitchNode": frozenset({"switch", "on_false", "on_true"}),
    "MiniMaxH3SigmaShift": frozenset({"model", "shift_video", "shift_audio"}),
    "UNETLoader": frozenset({"unet_name", "weight_dtype"}),
    "CLIPLoader": frozenset({"clip_name", "type", "device"}),
    "VAELoader": frozenset({"vae_name"}),
    "RandomNoise": frozenset({"noise_seed"}),
    "BasicGuider": frozenset({"model", "conditioning"}),
    "KSamplerSelect": frozenset({"sampler_name"}),
    "ManualSigmas": frozenset({"sigmas"}),
    "SamplerCustomAdvanced": frozenset({"noise", "guider", "sampler", "sigmas", "latent_image"}),
    "VAEDecode": frozenset({"samples", "vae"}),
    "SaveImage": frozenset({"images", "filename_prefix"}),
    "LoadImage": frozenset({"image"}),
    "PrimitiveStringMultiline": frozenset({"value"}),
    "StringFormat": frozenset({"f_string", "values.a"}),
    "ImageScaleToTotalPixels": frozenset({"image", "upscale_method", "megapixels", "resolution_steps"}),
    "GetImageSize": frozenset({"image"}),
    "ResizeAndPadImage": frozenset({"image", "target_width", "target_height", "padding_color", "interpolation"}),
    "BatchImagesNode": frozenset(f"images.image{i}" for i in range(8)),
    "PreviewAny": frozenset({"source"}),
}
PH3_IMAGE_DEFAULTS = {"width": 2048, "height": 2048, "seed": 0, "prompt_upsampling_enabled": True}


def _id(prefix: str, key: str) -> str:
    return f"{prefix}_" + hashlib.sha256(f"generation-studio:{prefix}:{key}".encode()).hexdigest()[:32]


PH3_IMAGE_ENGINE_ID = _id("ien", "comfyui-local")
PH3_IMAGE_FAMILY_ID = _id("ifm", f"comfyui-local:{PH3_IMAGE_FAMILY_KEY}")
PH3_IMAGE_MODEL_ID = _id("imd", f"comfyui-local:{PH3_IMAGE_FAMILY_KEY}:{PH3_IMAGE_MODEL_KEY}")
PH3_IMAGE_SELECTION_ID = _id("ims", f"comfyui-local:{PH3_IMAGE_FAMILY_KEY}:{PH3_IMAGE_MODEL_KEY}")


def is_ph3_image_selection(selection: Any) -> bool:
    def value(name: str) -> Any:
        return selection.get(name) if isinstance(selection, Mapping) else getattr(selection, name, None)
    return (
        value("engine_id") == PH3_IMAGE_ENGINE_ID and value("family_id") == PH3_IMAGE_FAMILY_ID
        and value("model_id") == PH3_IMAGE_MODEL_ID
        and (value("image_model_selection_id") or value("selection_id")) == PH3_IMAGE_SELECTION_ID
    )


def live_ph3_image_asset(capabilities: Any, component: str) -> str | None:
    node, field, path, _, _ = PH3_IMAGE_ASSETS[component]
    enums = capabilities.get("node_input_enums", {}) if isinstance(capabilities, Mapping) else getattr(capabilities, "node_input_enums", {})
    values = enums.get(node, {}).get(field, ()) if isinstance(enums, Mapping) else ()
    expected = path.rsplit("/", 1)[-1]
    if not isinstance(values, (list, tuple, set, frozenset)):
        return None
    matches = [v for v in values if isinstance(v, str) and v.replace("\\", "/").rsplit("/", 1)[-1] == expected]
    # 同名別ファイルを暗黙に選ばない。
    return matches[0] if len(matches) == 1 else None


def ph3_image_missing_components(capabilities: Any) -> tuple[str, ...]:
    def value(name: str, default: Any = None) -> Any:
        return capabilities.get(name, default) if isinstance(capabilities, Mapping) else getattr(capabilities, name, default)
    if not value("available", False):
        return ("comfy_unavailable",)
    missing = sorted(PH3_IMAGE_REQUIRED_NODES - set(value("node_classes", ())))
    for component, (node, field, path, _, _) in PH3_IMAGE_ASSETS.items():
        if live_ph3_image_asset(capabilities, component) is None:
            missing.append(f"{node}.{field}={path.rsplit('/', 1)[-1]}")
    node_inputs = value("node_inputs", {})
    for node, required in PH3_IMAGE_REQUIRED_INPUTS.items():
        observed = node_inputs.get(node, ()) if isinstance(node_inputs, Mapping) else ()
        if not required <= set(observed):
            missing.append(f"{node}.input_contract")
    enums = value("node_input_enums", {})
    if "minimax" not in enums.get("CLIPLoader", {}).get("type", ()):
        missing.append("CLIPLoader.type=minimax")
    return tuple(missing)


def normalize_ph3_image_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """固定 recipe を変更する値・無視される値は enqueue 前に拒否する。"""
    allowed = {*PH3_IMAGE_DEFAULTS, "positive_prompt", "prompt", "positive", "negative_prompt", "negative"}
    if set(settings) - allowed:
        raise ValueError("P-H3-Image supports fixed eight-step Euler sampling only")
    if any(settings.get(k) not in (None, "") for k in ("negative_prompt", "negative")):
        raise ValueError("P-H3-Image does not support negative prompts")
    result = {**PH3_IMAGE_DEFAULTS, **settings}
    for key in ("width", "height"):
        v = result[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < 64 or v > 8192 or v % 32:
            raise ValueError("P-H3-Image dimensions must be multiples of 32 within 64..8192")
    if result["width"] * result["height"] > 8_500_000:
        raise ValueError("P-H3-Image supports up to 8 megapixels")
    if isinstance(result["seed"], bool) or not isinstance(result["seed"], int) or not 0 <= result["seed"] <= 9223372036854775807:
        raise ValueError("P-H3-Image seed is invalid")
    if not isinstance(result["prompt_upsampling_enabled"], bool):
        raise ValueError("P-H3-Image prompt upsampling must be a boolean")
    for key in ("positive_prompt", "prompt", "positive"):
        if key in result and not isinstance(result[key], str):
            raise ValueError("P-H3-Image prompt must be a string")
    result.pop("negative_prompt", None)
    result.pop("negative", None)
    return result


def preserves_ph3_prompt_on_retry(request: Mapping[str, Any]) -> bool:
    """PH3の予約済みprovider IDは再試行でも破棄しない。再生成は新規Run。"""
    return request.get("workflow_key") == PH3_IMAGE_WORKFLOW and is_ph3_image_selection(request.get("image_selection") or {})
