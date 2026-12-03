"""FeiHou Easy H3 v8 二段階 graph。実行前の schema 確認を必須とする。"""
from __future__ import annotations

import math
import re
from typing import Any

from .h3_production import ProductionError
from .h3_production_graphs import node_from_schema


def build_feihou_graph(object_info: dict, *, model_name: str, text_encoder_name: str,
                       video_vae_name: str, audio_vae_name: str, latent_upscaler_name: str,
                       prompt: str, seed: int, width: int, height: int, seconds: float = 12,
                       fps: float = 24, steps: int = 8, split_step: int = 4,
                       sampler: str = "euler", scheduler: str = "beta", upscale_by: float = 2.0,
                       images: tuple[str, ...] = (), videos: tuple[str, ...] = (),
                       audios: tuple[str, ...] = (), refmods: tuple[tuple[str, float], ...] = (),
                       first_frame: str | None = None, last_frame: str | None = None,
                       inline_refmod: bool = False,
                       output_prefix: str = "studio_feihou") -> dict[str, dict[str, Any]]:
    """staged filename のみを受け取り、役割ごとに実 socket に接続する。"""
    def invalid(message: str) -> None:
        raise ProductionError("feihou_settings_invalid", message, 422)

    model_basename = model_name.replace("\\", "/").rsplit("/", 1)[-1]
    encoder_basename = text_encoder_name.replace("\\", "/").rsplit("/", 1)[-1]
    if model_basename not in {"FeiHou_MiniMax-H3_Remix_v0.6.safetensors",
                              "FeiHou_MiniMax-H3_Remix_v0.6_int8_convrot_v2.safetensors"}:
        invalid("FeiHou v0.6 の指定モデルが必要です。")
    if encoder_basename != "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors":
        invalid("Qwen3-VL 32B NVFP4 AWQ が必要です。")
    if not (width >= 32 and height >= 32 and width % 32 == 0 and height % 32 == 0
            and math.isfinite(seconds) and 0.2 <= seconds <= 30
            and math.isfinite(fps) and 1 <= fps <= 120 and 1 <= split_step < steps <= 200
            and math.isfinite(upscale_by) and 1 <= upscale_by <= 4):
        invalid("解像度、長さ、fps、分割stepまたは拡大率が不正です。")
    if not isinstance(inline_refmod, bool):
        invalid("inline RefModはbooleanで指定してください。")
    if inline_refmod and (model_basename != "FeiHou_MiniMax-H3_Remix_v0.6_int8_convrot_v2.safetensors"
                          or len(images) != 1 or videos or audios or refmods or first_frame or last_frame):
        invalid("inline RefModはINT8モデルと画像1枚のみで指定してください。")
    if len(images) > 9 or len(videos) > 3 or len(audios) > 3 or len(refmods) > 8:
        invalid("参照の上限は画像9、動画3、音声3、RefMod 8です。")
    if (first_frame or last_frame) and (images or videos or audios or refmods):
        invalid("First/Last frameと参照モードは同時に指定できません。")
    if (audios or refmods) and not (images or videos or refmods):
        invalid("参照音声には画像または動画参照が必要です。")
    for value in (*images, *videos, *audios, *([first_frame] if first_frame else []), *([last_frame] if last_frame else [])):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,239}", value) or ".." in value:
            invalid("staged media filenameが不正です。")
    if not re.fullmatch(r"(?:codex_validation/)?[A-Za-z0-9_-]+", output_prefix):
        invalid("出力名が不正です。")
    n = lambda kind, **kw: node_from_schema(object_info, kind, **kw)
    graph = {
        "loader": n("FeiHouEasyH3RemixLoader", remix_model=model_name, text_encoder=text_encoder_name,
                    video_vae=video_vae_name, audio_vae=audio_vae_name, second_sampling_model="none"),
        "media": n("FeiHouEasyH3MediaBridge"),
    }
    refs = images if not (first_frame or last_frame) else tuple(x for x in (first_frame, last_frame) if x)
    for index, name in enumerate(refs, 1):
        key = f"image_{index}"
        graph[key] = n("LoadImage", image=name)
        if not inline_refmod:
            graph["media"]["inputs"][key] = [key, 0]
    for index, name in enumerate(videos, 1):
        key = f"video_{index}"
        graph[key] = n("LoadVideo", file=name)
        graph["media"]["inputs"][key] = [key, 0]
    for index, name in enumerate(audios, 1):
        key = f"audio_{index}"
        graph[key] = n("LoadAudio", audio=name)
        graph["media"]["inputs"][key] = [key, 0]
    if refmods:
        mods: dict[str, Any] = {"show_info": False}
        for i, (name, strength) in enumerate(refmods, 1):
            if not isinstance(name, str) or not name or not math.isfinite(strength):
                invalid("RefMod指定が不正です。")
            mods[f"mod_{i}"] = name
            mods[f"strength_{i}"] = strength
        graph["refmods"] = n("MiniMaxH3RefModsLoader", **mods)
    if inline_refmod:
        graph["refmod_vae"] = n("VAELoader", vae_name=video_vae_name)
        graph["refmod_extract"] = n("MiniMaxH3RefModExtract", name="feihou_synthetic_inline",
            mode="Full Reference", concept_type="generic", background_retention=0.0, ref_resolution=320,
            pool_h=8, pool_w=8, latent_frames=1, identity=10, merge=False, motion_only=False,
            multiplier=1, max_tokens=5120, description="", save=False, subfolder="",
            extraction_preset="manual", budget_policy="error",
            vae=["refmod_vae", 0], **{"refs_image.ref_image_0": ["image_1", 0]})
    reference_mode = bool(images or videos or audios or refmods)
    graph["setup"] = n("FeiHouEasyH3Setup", h3_media=["media", 0], h3_bundle=["loader", 0],
        mode="reference" if reference_mode else "image", prompt=prompt, resolution="custom", aspect_ratio="16:9",
        width=width, height=height, audio_duration_auto="off", seconds=seconds, advanced=True, fps=fps,
        keyframe_role="last" if last_frame and not first_frame else "first", ref_image_size="match",
        reference_mention_mode="index", prompt_optimizer_enabled=False,
        force_offload=True, low_vram_streamed_attention=False, reference_text_only=False,
        **({"refmods": ["refmod_extract", 0]} if inline_refmod else
           {"refmods": ["refmods", 0]} if refmods else {}))
    graph["first"] = n("FeiHouEasyH3SampleEnhancer1st", model=["setup", 0], h3_context=["setup", 2],
        sampler_name=sampler, scheduler=scheduler, total_steps=steps, first_steps=split_step,
        cfg=1.0, negative_prompt="", semantic_bridge_on=False, bridge_strength=0.0, default_trigger_words=False)
    graph["noise"] = n("RandomNoise", noise_seed=seed)
    graph["sample_first"] = n("SamplerCustomAdvanced", noise=["noise", 0], guider=["first", 0],
        sampler=["first", 1], sigmas=["first", 2], latent_image=["first", 3])
    graph["second"] = n("FeiHouEasyH3SampleEnhancer2nd", h3_context=["first", 4],
        **{"1st_latent": ["sample_first", 1]}, latent_upscaler=latent_upscaler_name,
        upscale_by=upscale_by, second_steps=steps-split_step, default_trigger_words=False)
    graph["sample_second"] = n("SamplerCustomAdvanced", noise=["noise", 0], guider=["second", 0],
        sampler=["second", 1], sigmas=["second", 2], latent_image=["second", 3])
    graph["output_context"] = n("FeiHouEasyH3Output", h3_context=["second", 4])
    graph["decode"] = n("VAEDecode", samples=["sample_second", 0], vae=["output_context", 2])
    graph["decode_audio"] = n("VAEDecodeAudio", samples=["sample_second", 0], vae=["output_context", 3])
    graph["video"] = n("CreateVideo", images=["decode", 0], audio=["decode_audio", 0], fps=["output_context", 4])
    graph["output"] = n("SaveVideo", video=["video", 0], filename_prefix=output_prefix, format="mp4", codec="h264")
    # 追加した media socket と全 edge も実 schema に照合する。
    for node in graph.values():
        cls = node["class_type"]
        node_from_schema(object_info, cls, **node["inputs"])
        for value in node["inputs"].values():
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int):
                source = graph.get(value[0])
                if source is None or not 0 <= value[1] < len(object_info[source["class_type"]].get("output", [])):
                    invalid("graphのoutput edgeが実schemaと一致しません。")
    return graph
