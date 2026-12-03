"""Pika H3 Flexの未受入candidate graphを識別する固定契約。"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from collections.abc import Mapping
from typing import Any

from .h3_video_vae import OFFICIAL, SEAMLESS_ANIME, bind_video_vae, normalize_video_vae_for_validation, video_vae_filename, video_vae_recognized

GRAPH_HASHES = {
    "FL2VA": "7f7f6aac20d5f4f4e39123a35a4ed54d701a571103d7dad1b5d2e573db6c6f79",
    "RF2VA": "816b3199890ede9679f711dbea709b95ff80d369a4ffc182cc72d1ab56e16f01",
}
LORAS = {
    "FL2VA": "pika_h3_flex_fl2va_v1_bf16.safetensors",
    "RF2VA": "pika_h3_flex_ref2va_v1_bf16.safetensors",
}
LORA_SHA256 = {"FL2VA": "cc5453aeecd6189468409003fe4cf1b57e52ff3a830a0a154b87decbe07358b7", "RF2VA": "de3745ceb7d8d5c20898dd8fa3a05f1c0b00089ccd55297b2a8bab95c766b0e0"}
SEAMLESS_VAE_SHA256 = "1830b4fca53fb1b0ef8cee5cdf9c95795d6536880c24a006ab4d43e04ad77818"
MODE_ROLES = {"T2VA": (), "I2VA": ("first_frame",), "L2VA": ("last_frame",), "FL2VA": ("first_frame", "last_frame"), "RF2VA": ("reference_picture", "reference_video")}


def validate_pika_reference_video(frame_rate: float, duration_ms: int) -> None:
    import math
    if isinstance(frame_rate, bool) or not isinstance(frame_rate, (float, int)) or not math.isfinite(frame_rate) or abs(frame_rate - 24.0) > 0.01:
        raise ValueError("Pika reference video requires 24 fps")
    if isinstance(duration_ms, bool) or not isinstance(duration_ms, int) or not 2000 <= duration_ms <= 15000:
        raise ValueError("Pika reference video requires 2–15 seconds")


def pika_roles_valid(mode: str, roles: Any, *, profile: bool = False) -> bool:
    if mode not in MODE_ROLES or not isinstance(roles, (list, tuple)) or any(not isinstance(role, str) for role in roles) or len(set(roles)) != len(roles):
        return False
    if mode == "RF2VA":
        return (1 <= len(roles) <= (2 if profile else 1)) and set(roles).issubset(MODE_ROLES[mode])
    return set(roles) == set(MODE_ROLES[mode])


def validate_pika_profile(graph: Mapping[str, Any], mode: str, roles: Any, model_id: str, *, profile: bool = True, video_vae_id: str = OFFICIAL) -> dict[str, Any]:
    """Resolve a server-owned profile only when graph, mode and model agree."""
    from .comfy import comfy_unet_model_id
    family = "RF2VA" if mode == "RF2VA" else "FL2VA"
    if not pika_roles_valid(mode, roles, profile=profile):
        raise ValueError("Pika profile mode and roles do not match")
    validate_pika_candidate(graph, family, video_vae_id=video_vae_id)
    if model_id != comfy_unet_model_id(graph["1"]["inputs"]["unet_name"]):
        raise ValueError("Pika profile model does not match its graph")
    return {"family": family, "mode": mode, "graph_hash": pika_variant_graph_hash(graph, family, video_vae_id=video_vae_id), "model_id": model_id, "lora": LORAS[family], "lora_sha256": LORA_SHA256[family], "lora_strength": 1.0, "sampler": "lcm", "guidance": 1.0, "sigmas": graph["9"]["inputs"]["sigmas"], "shift_video": 12.0, "shift_audio": 3.0}


def pika_candidate_mode(graph: Mapping[str, Any]) -> str | None:
    """Recognize a Pika candidate by its immutable LoRA, not client input."""
    for node in graph.values():
        if not isinstance(node, Mapping) or node.get("class_type") != "LoraLoaderModelOnly":
            continue
        inputs = node.get("inputs")
        if isinstance(inputs, Mapping):
            for mode, filename in LORAS.items():
                if inputs.get("lora_name") == filename:
                    return mode
    return None


def validate_pika_candidate(graph: Mapping[str, Any], mode: str, *, video_vae_id: str = OFFICIAL) -> None:
    """Fail closed on any graph mutation, including model, wiring or schedule."""
    expected = GRAPH_HASHES.get(mode)
    try:
        canonical = normalize_video_vae_for_validation(graph, "pika", video_vae_id)
        payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Pika candidate graph is invalid") from exc
    if expected is None or hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Pika candidate graph does not match its fixed mode contract")


def build_pika_vae_variant(graph: Mapping[str, Any], mode: str, *, video_vae_id: str = OFFICIAL) -> dict[str, Any]:
    """公式固定 graph から動画 VAE だけを変えた登録用 graph を作る。"""
    validate_pika_candidate(graph, mode)
    return bind_video_vae(graph, "pika", video_vae_id)


def pika_variant_graph_hash(graph: Mapping[str, Any], mode: str, *, video_vae_id: str = OFFICIAL) -> str:
    """選択済み graph を検証してから、その実際の immutable hash を返す。"""
    validate_pika_candidate(graph, mode, video_vae_id=video_vae_id)
    payload = json.dumps(graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def validate_bound_pika_candidate(graph: Mapping[str, Any], mode: str, *, video_vae_id: str = OFFICIAL) -> None:
    """Recheck fixed nodes after the worker's model/LoRA transforms."""
    canonical = copy.deepcopy(dict(graph))
    for node_id in set(canonical) - {str(i) for i in range(1, 17)}:
        node = canonical[node_id]
        if not node_id.startswith("__studio_h3_load_") or not isinstance(node, Mapping) or node.get("class_type") not in {"LoadImage", "LoadVideo", "GetVideoComponents", "LoadAudio"}:
            raise ValueError("Pika candidate has an unexpected injected node")
        del canonical[node_id]
    try:
        conditioning = canonical["6"]["inputs"]
        for key in list(conditioning):
            if key in {"first_frame", "last_frame"} or key.startswith(("ref_images.", "ref_videos.", "ref_video_audios.", "ref_audios.")):
                del conditioning[key]
        conditioning.update(prompt="", width=1344, height=768, length=124)
        canonical["7"]["inputs"]["noise_seed"] = 0
        canonical["14"]["inputs"]["audio"] = ["13", 0]
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("Pika bound candidate is malformed") from exc
    validate_pika_candidate(canonical, mode, video_vae_id=video_vae_id)


def validate_pika_bound_mode(graph: Mapping[str, Any], mode: str, *, video_vae_id: str = OFFICIAL) -> list[str]:
    """Allow only fixed Pika nodes plus the documented runtime input bindings."""
    if mode not in MODE_ROLES:
        raise ValueError("Pika runtime mode is invalid")
    family = "RF2VA" if mode == "RF2VA" else "FL2VA"
    validate_bound_pika_candidate(graph, family, video_vae_id=video_vae_id)
    from .h3_execution import normalize_h3_video_canvas
    inputs = graph["6"]["inputs"]
    width, height, frames = (inputs.get(key) for key in ("width", "height", "length"))
    if (any(type(value) is not int for value in (width, height, frames))
            or not 124 <= frames <= 362 or frames % 17 != 5 or min(width, height) < 768
            or normalize_h3_video_canvas(width, height) != (width, height)):
        raise ValueError("Pika runtime canvas or frame count is invalid")
    ref_roles = {"reference_picture" if k.startswith("ref_images.") else "reference_video"
        for k in inputs if k.startswith(("ref_images.", "ref_videos."))}
    frame_roles = {role for role in ("first_frame", "last_frame") if role in inputs}
    if (mode == "RF2VA" and frame_roles) or (mode != "RF2VA" and ref_roles):
        raise ValueError("Pika runtime has cross-family reference inputs")
    roles = sorted(ref_roles if mode == "RF2VA" else frame_roles)
    if not pika_roles_valid(mode, roles):
        raise ValueError("Pika runtime reference roles do not match mode")
    return roles


async def verify_pika_runtime_proof(*, mode: str, smoke: Mapping[str, Any], adapter: Any, probe_output: Any, lora_file: Any, video_vae_id: str = OFFICIAL, source_graph: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """既存Registryの検証結果を実history・実出力・実weightと再照合する。"""
    from pathlib import Path

    from .comfy import OutputReference, _history_provider_graph_hash, reconstruct_lora_search_roots, reconstruct_vae_search_roots, resolve_comfy_vae_enum_file

    family = "RF2VA" if mode == "RF2VA" else "FL2VA"
    video_vae_filename(video_vae_id)
    expected_hash = GRAPH_HASHES[family]
    if video_vae_id != OFFICIAL:
        if source_graph is None:
            raise ValueError("Pika VAE proof requires the exact immutable source graph")
        expected_hash = pika_variant_graph_hash(source_graph, family, video_vae_id=video_vae_id)
        vae_path = resolve_comfy_vae_enum_file(video_vae_filename(video_vae_id), reconstruct_vae_search_roots())
        if vae_path is None:
            raise ValueError("Pika video VAE does not match the Comfy loader search winner")
        def hash_vae() -> str:
            digest = hashlib.sha256()
            with vae_path.open("rb") as stream:
                for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(block)
            return digest.hexdigest()
        if video_vae_id != SEAMLESS_ANIME or await asyncio.to_thread(hash_vae) != SEAMLESS_VAE_SHA256:
            raise ValueError("Pika video VAE checksum mismatch")
        fresh = getattr(adapter, "fresh_capabilities", None)
        if not callable(fresh) or not video_vae_recognized(await fresh(), video_vae_id):
            raise ValueError("Pika video VAE is not available in the live Comfy loader")
    if mode not in MODE_ROLES or smoke.get("status") != "verified" or smoke.get("compiled_graph_hash") != expected_hash or smoke.get("source_hash") != expected_hash:
        raise ValueError("Pika requires verified Registry evidence for its exact graph")
    filename = Path(lora_file)
    if filename.name != LORAS[family] or not filename.is_file():
        raise ValueError("Pika LoRA file is missing or mismatched")
    roots = reconstruct_lora_search_roots()
    winner = next((root / LORAS[family] for root in roots if (root / LORAS[family]).is_file()), None)
    if winner is None or winner.resolve() != filename.resolve():
        raise ValueError("Pika LoRA does not match the Comfy loader search winner")
    def hash_file() -> str:
        digest = hashlib.sha256()
        with filename.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    lora_hash = await asyncio.to_thread(hash_file)
    if lora_hash != LORA_SHA256[family]:
        raise ValueError("Pika LoRA checksum mismatch")
    prompt_id = smoke.get("prompt_id")
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ValueError("Pika verified prompt ID is missing")
    history = await adapter.history(prompt_id)
    status = history.get("status") or {}
    if status.get("completed") is not True or str(status.get("status_str") or "").lower() != "success":
        raise ValueError("Pika history is not successful")
    prompt = history.get("prompt")
    bound = prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else prompt
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping):
        raise TypeError("Pika history graph is missing")
    history_hash = _history_provider_graph_hash(history)
    if history_hash != smoke.get("provider_graph_hash"):
        raise ValueError("Pika history graph differs from verified Registry evidence")
    validate_bound_pika_candidate(bound, family, video_vae_id=video_vae_id)
    inputs = bound["6"]["inputs"]
    from .h3_execution import normalize_h3_video_canvas

    width, height, frames = (inputs.get(key) for key in ("width", "height", "length"))
    if (any(type(value) is not int for value in (width, height, frames))
            or not 124 <= frames <= 362 or frames % 17 != 5
            or min(width, height) < 768
            or normalize_h3_video_canvas(width, height) != (width, height)):
        raise ValueError("Pika history canvas or frame count is outside its fixed contract")
    ref_roles = {"reference_picture" if k.startswith("ref_images.") else "reference_video" for k in inputs if k.startswith(("ref_images.", "ref_videos."))}
    frame_roles = {role for role in ("first_frame", "last_frame") if role in inputs}
    if not pika_roles_valid(mode, list(ref_roles if mode == "RF2VA" else frame_roles)):
        raise ValueError("Pika history inputs do not match mode")
    ref = smoke.get("output_reference")
    subfolder = str(ref.get("subfolder") or "") if isinstance(ref, Mapping) else ""
    if not isinstance(ref, Mapping) or str(ref.get("node_id")) != "16" or ref.get("type") != "output" or not (subfolder == "codex_validation" or subfolder.startswith("codex_validation/")):
        raise ValueError("Pika verified output is outside the owned output")
    outputs = history.get("outputs") or {}
    node_output = outputs.get("16") if isinstance(outputs, Mapping) else None
    matches = []
    if isinstance(node_output, Mapping):
        for key in ("images", "gifs", "videos", "video"):
            entries = node_output.get(key)
            matches.extend([entries] if isinstance(entries, Mapping) else entries if isinstance(entries, list) else [])
    if not any(isinstance(entry, Mapping) and entry.get("filename") == ref.get("filename")
               and str(entry.get("subfolder") or "") == subfolder
               and str(entry.get("type") or "output") == "output" for entry in matches):
        raise ValueError("Pika output is not present in its history")
    reference = OutputReference(prompt_id, "16", str(ref.get("filename") or ""), str(ref.get("subfolder") or ""), "output")
    payload = await adapter.fetch_output(reference)
    if not payload or hashlib.sha256(payload).hexdigest() != smoke.get("output_sha256"):
        raise ValueError("Pika output checksum mismatch")
    metadata = await probe_output(payload)
    audio = metadata.audio
    if metadata.width != inputs["width"] or metadata.height != inputs["height"] or abs(metadata.frame_rate - 24) > 0.01 or abs(metadata.duration_ms - round(frames * 1000 / 24)) > 100 or not metadata.has_audio or audio is None or audio.channels != 2 or audio.sample_rate_hz != 32000 or str(audio.codec).lower() != "aac":
        raise ValueError("Pika output geometry, duration or stereo audio mismatch")
    return {**({"video_vae_id": video_vae_id, "video_vae_sha256": SEAMLESS_VAE_SHA256} if video_vae_id != OFFICIAL else {}), "mode": mode, "roles": sorted(ref_roles if mode == "RF2VA" else frame_roles), "graph_hash": expected_hash, "provider_graph_hash": history_hash, "output_sha256": smoke["output_sha256"], "prompt_id": prompt_id, "lora_sha256": lora_hash, "width": metadata.width, "height": metadata.height, "duration_ms": metadata.duration_ms, "frame_rate": metadata.frame_rate, "audio_channels": audio.channels, "audio_sample_rate_hz": audio.sample_rate_hz}
