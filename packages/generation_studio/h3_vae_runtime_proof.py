"""H3 variant promotion: Registry evidence と実 loader を再検証する。"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any

from .h3_video_vae import SEAMLESS_ANIME, video_vae_filename, video_vae_recognized
from .pika_h3_flex import SEAMLESS_VAE_SHA256

_SHA = re.compile(r"^[0-9a-f]{64}$")
_MODES = frozenset(("T2VA", "I2VA", "FL2VA", "L2VA", "RF2VA"))
_KEYS = frozenset(("mode", "video_vae_id", "video_vae_sha256", "video_vae_winner_path_sha256", "graph_hash",
                   "provider_graph_hash", "output_sha256", "prompt_id",
                   "workflow_version_id", "render_profile_id"))


def validate_h3_vae_proof(proof: Any, *, smoke: Mapping[str, Any], mode: str,
                          video_vae_id: str, workflow_version_id: str,
                          render_profile_id: str, source_hash: str) -> bool:
    """永続化済み server 証拠を対象 profile と Registry receipt に結び付ける。"""
    if not isinstance(proof, Mapping) or set(proof) != _KEYS:
        return False
    if (mode not in _MODES or video_vae_id != SEAMLESS_ANIME
            or not all(isinstance(v, str) and v for v in (workflow_version_id, render_profile_id))
            or not isinstance(source_hash, str) or not _SHA.fullmatch(source_hash)
            or smoke.get("status") != "verified"):
        return False
    expected = {"mode": mode, "video_vae_id": video_vae_id,
                "video_vae_sha256": SEAMLESS_VAE_SHA256, "graph_hash": source_hash,
                "video_vae_winner_path_sha256": proof.get("video_vae_winner_path_sha256"),
                "provider_graph_hash": smoke.get("provider_graph_hash"),
                "output_sha256": smoke.get("output_sha256"), "prompt_id": smoke.get("prompt_id"),
                "workflow_version_id": workflow_version_id, "render_profile_id": render_profile_id}
    return (dict(proof) == expected and smoke.get("source_hash") == source_hash
            and smoke.get("compiled_graph_hash") == source_hash
            and proof["video_vae_winner_path_sha256"] != "0" * 64
            and all(isinstance(proof[k], str) and _SHA.fullmatch(proof[k])
                    for k in ("provider_graph_hash", "output_sha256", "video_vae_winner_path_sha256"))
            and isinstance(proof["prompt_id"], str) and bool(proof["prompt_id"]))


async def verify_h3_vae_runtime_proof(*, mode: str, video_vae_id: str,
        workflow_version_id: str, render_profile_id: str, source_graph: Mapping[str, Any],
        smoke: Mapping[str, Any], adapter: Any, final_output_node: str,
        validate_source: Callable[[Mapping[str, Any]], None],
        validate_bound: Callable[[Mapping[str, Any]], None], probe_output: Any) -> dict[str, str]:
    """trusted family validator と Registry receipt を用い実履歴・出力・weight を確認する。"""
    from .comfy import (OutputReference, _history_provider_graph_hash,
                        reconstruct_vae_search_roots, resolve_comfy_vae_enum_file)

    if mode not in _MODES or video_vae_id != SEAMLESS_ANIME:
        raise ValueError("unsupported H3 VAE proof choice")
    if not callable(validate_source) or not callable(validate_bound) or not isinstance(source_graph, Mapping):
        raise ValueError("strict source and bound graph validators are required")
    validate_source(source_graph)
    source_hash = hashlib.sha256(json.dumps(source_graph, ensure_ascii=False, sort_keys=True,
                                            separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    proof = {"mode": mode, "video_vae_id": video_vae_id, "video_vae_sha256": SEAMLESS_VAE_SHA256,
             "video_vae_winner_path_sha256": "",
             "graph_hash": source_hash, "provider_graph_hash": smoke.get("provider_graph_hash"),
             "output_sha256": smoke.get("output_sha256"), "prompt_id": smoke.get("prompt_id"),
             "workflow_version_id": workflow_version_id, "render_profile_id": render_profile_id}
    winner = resolve_comfy_vae_enum_file(video_vae_filename(video_vae_id), reconstruct_vae_search_roots())
    if winner is None:
        raise ValueError("H3 VAE loader search winner is missing")
    proof["video_vae_winner_path_sha256"] = hashlib.sha256(str(winner.resolve()).casefold().encode("utf-8")).hexdigest()
    if not validate_h3_vae_proof(proof, smoke=smoke, mode=mode, video_vae_id=video_vae_id,
            workflow_version_id=workflow_version_id, render_profile_id=render_profile_id, source_hash=source_hash):
        raise ValueError("H3 VAE proof requires matching verified Registry evidence")
    def digest_file() -> str:
        digest = hashlib.sha256()
        with winner.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    if await asyncio.to_thread(digest_file) != SEAMLESS_VAE_SHA256:
        raise ValueError("H3 VAE loader search winner checksum mismatch")
    fresh = getattr(adapter, "fresh_capabilities", None)
    if not callable(fresh) or not video_vae_recognized(await fresh(), video_vae_id):
        raise ValueError("H3 VAE is not available in the live loader")
    history = await adapter.history(proof["prompt_id"])
    if not isinstance(history, Mapping):
        raise ValueError("H3 VAE history missing")
    status = history.get("status") or {}
    if not isinstance(status, Mapping) or status.get("completed") is not True or str(status.get("status_str") or "").lower() != "success":
        raise ValueError("H3 VAE history is not successful")
    prompt = history.get("prompt")
    bound = prompt[2] if isinstance(prompt, (tuple, list)) and len(prompt) >= 3 else prompt
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping) or _history_provider_graph_hash(history) != proof["provider_graph_hash"] or history.get("provider_graph_hash") != proof["provider_graph_hash"]:
        raise ValueError("H3 VAE history graph hash mismatch")
    validate_bound(bound)
    ref = smoke.get("output_reference")
    if not isinstance(ref, Mapping) or str(ref.get("node_id")) != final_output_node or ref.get("type") != "output":
        raise ValueError("H3 VAE final output reference mismatch")
    subfolder = str(ref.get("subfolder") or "")
    if (not (subfolder == "codex_validation" or subfolder.startswith("codex_validation/"))
            or "\\" in subfolder or any(part in ("", ".", "..") for part in subfolder.split("/"))
            or not isinstance(ref.get("filename"), str) or not ref["filename"]
            or ref["filename"] in (".", "..") or "/" in ref["filename"] or "\\" in ref["filename"]):
        raise ValueError("H3 VAE output is outside validation folder")
    outputs = history.get("outputs") or {}
    node = outputs.get(final_output_node) if isinstance(outputs, Mapping) else None
    entries: list[Any] = []
    if isinstance(node, Mapping):
        for key in ("images", "gifs", "videos", "video"):
            value = node.get(key)
            entries.extend([value] if isinstance(value, Mapping) else value if isinstance(value, list) else [])
    if not any(isinstance(entry, Mapping) and entry.get("filename") == ref.get("filename") and
               str(entry.get("subfolder") or "") == subfolder and str(entry.get("type") or "output") == "output" for entry in entries):
        raise ValueError("H3 VAE output is absent from history")
    payload = await adapter.fetch_output(OutputReference(proof["prompt_id"], final_output_node,
                        str(ref.get("filename") or ""), subfolder, "output"))
    if not payload or hashlib.sha256(payload).hexdigest() != proof["output_sha256"]:
        raise ValueError("H3 VAE output checksum mismatch")
    from .video_media import VideoMetadata, VideoProbePolicy
    if not callable(probe_output):
        raise ValueError("H3 VAE output probe is required")
    metadata = await probe_output(payload)
    if not isinstance(metadata, VideoMetadata) or metadata.probe_source != "ffprobe":
        raise ValueError("H3 VAE output requires trusted ffprobe metadata")
    metadata.validate(payload, policy=VideoProbePolicy(require_video_codec=True))
    conditioning = [node.get("inputs") for node in bound.values() if isinstance(node, Mapping)
                    and node.get("class_type") in ("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo")]
    if len(conditioning) != 1 or not isinstance(conditioning[0], Mapping):
        raise ValueError("H3 VAE output conditioning is invalid")
    canvas = conditioning[0]
    relay_nodes = [node for node in bound.values() if isinstance(node, Mapping) and node.get("class_type") == "H3RelayHires"]
    if len(relay_nodes) > 1:
        raise ValueError("H3 VAE output Relay canvas is ambiguous")
    if relay_nodes:
        canvas = relay_nodes[0].get("inputs")
    if not isinstance(canvas, Mapping):
        raise ValueError("H3 VAE output canvas is invalid")
    width, height, frames = canvas.get("width"), canvas.get("height"), conditioning[0].get("length")
    if (any(type(value) is not int or value <= 0 for value in (width, height, frames))
            or metadata.width != width or metadata.height != height
            or type(metadata.frame_rate) not in (int, float) or not math.isfinite(metadata.frame_rate)
            or abs(metadata.frame_rate - 24) > 0.01
            or type(metadata.duration_ms) is not int
            or abs(metadata.duration_ms - frames * 1000 / 24) > 20):
        raise ValueError("H3 VAE output geometry, duration or frame rate mismatch")
    return proof


async def verify_relay_vae_runtime_proof(*, recipe_id: str, method: str, video_vae_id: str,
        workflow_version_id: str, render_profile_id: str, source_graph: Mapping[str, Any],
        runtime_bindings: Mapping[str, Any], smoke: Mapping[str, Any], adapter: Any,
        probe_output: Any) -> dict[str, str]:
    """固定 Relay/base recipe の metadata と source/bound を検証して昇格する。"""
    from .h3_relay import (BASE_RECIPE_ID, RELAY_RECIPE_IDS, validate_candidate_metadata,
                           validate_relay_candidate, validate_bound_relay_candidate)

    if recipe_id not in RELAY_RECIPE_IDS and recipe_id != BASE_RECIPE_ID:
        raise ValueError("unknown H3 Relay recipe")
    validate_candidate_metadata(runtime_bindings, recipe_id=recipe_id, method=method, video_vae_id=video_vae_id)
    def source_validator(graph: Mapping[str, Any]) -> None:
        validate_relay_candidate(graph, recipe_id=recipe_id, method=method, video_vae_id=video_vae_id)
    def bound_validator(graph: Mapping[str, Any]) -> None:
        nodes = ("14", "21") if recipe_id in RELAY_RECIPE_IDS else ("14",)
        try:
            prefixes = {node: graph[node]["inputs"]["filename_prefix"] for node in nodes}
        except (KeyError, TypeError) as exc:
            raise ValueError("H3 Relay output binding missing") from exc
        if any(not isinstance(value, str) or not value.startswith("codex_validation/") for value in prefixes.values()):
            raise ValueError("H3 Relay proof output prefix is outside validation folder")
        validate_bound_relay_candidate(graph, recipe_id=recipe_id, method=method,
                                       video_vae_id=video_vae_id, output_prefixes=prefixes)
    return await verify_h3_vae_runtime_proof(mode="T2VA", video_vae_id=video_vae_id,
        workflow_version_id=workflow_version_id, render_profile_id=render_profile_id,
        source_graph=source_graph, smoke=smoke, adapter=adapter,
        final_output_node="21" if recipe_id in RELAY_RECIPE_IDS else "14",
        validate_source=source_validator, validate_bound=bound_validator, probe_output=probe_output)
