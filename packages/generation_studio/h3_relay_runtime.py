"""H3 Relay proof readback. This module never creates or promotes a profile."""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import re
from collections.abc import Mapping
from datetime import UTC
from pathlib import Path
from typing import Any

from .comfy import OutputReference, _history_provider_graph_hash
from .h3_relay import (
    RECIPE_ID,
    candidate_workflow_definition,
    validate_bound_relay_candidate,
    validate_candidate_metadata,
    validate_relay_candidate,
)
from .workflow import WorkflowRegistry

PROOFS = {
    "h3": {"prompt_id": "e56e08d7-81bb-4d90-9eb4-d973b091983e", "graph_hash": "864da946acf2ef7d0e03fee130ed20a95726da1996a272932ffeef9fbb092ee9", "14": "fba843aa4914facc3f9fc900166b9571050044fdb36d0950910b06af1d74d9b8", "21": "ca100623c942cbf9dfbbd44040b42706a0e1f4972e140e21564b1fa459fe5138"},
    "h3_fast_tail": {"prompt_id": "dec9c163-59e3-42ad-869a-adf78c9c06d2", "graph_hash": "e69051c3712fdbbf4922c665d02c41800f27c750554ff765f9d1a3ede4c133d0", "14": "62196d3ef68409c770271cb4ec3eeffb42975a452e8ec8545c989da11475ea17", "21": "b0fe35fd2f7aec9276a9ece3a0c9ce25fd0504945e70bb6892b8053b2a8ef501"},
}


class RelayProofError(ValueError):
    """A required trusted proof is missing or mismatched."""


def validate_version(version: Mapping[str, Any], *, method: str, hires: bool) -> dict[str, Any]:
    if type(hires) is not bool or hires is not True or method not in PROOFS:
        raise RelayProofError("base requires its own fresh proof; unsupported recipe")
    definition = candidate_workflow_definition(recipe_id=RECIPE_ID, method=method)
    record = WorkflowRegistry().register(definition)
    if (version.get("immutable") is not True or version.get("compiled_graph_hash") != record.compiled_graph_hash
            or version.get("definition_hash") != record.definition_hash):
        raise RelayProofError("immutable version/hash mismatch")
    semantic = version.get("studio_definition")
    if not isinstance(semantic, Mapping) or json.dumps(dict(semantic), sort_keys=True, allow_nan=False) != json.dumps(definition.model_dump(mode="json"), sort_keys=True, allow_nan=False):
        raise RelayProofError("immutable definition mismatch")
    validate_candidate_metadata(semantic.get("runtime_bindings"), recipe_id=RECIPE_ID, method=method)
    validate_relay_candidate(version.get("compiled_graph"), recipe_id=RECIPE_ID, method=method)
    return PROOFS[method].copy()


def validate_history(history: Mapping[str, Any], *, method: str, prompt_id: str) -> dict[str, OutputReference]:
    proof = PROOFS.get(method)
    if not proof or prompt_id != proof["prompt_id"]:
        raise RelayProofError("proof does not belong to this method")
    status = history.get("status")
    if not isinstance(status, Mapping) or status.get("completed") is not True or status.get("status_str") != "success":
        raise RelayProofError("history is not terminal success")
    if _history_provider_graph_hash(history) != proof["graph_hash"]:
        raise RelayProofError("history graph hash mismatch")
    prompt = history.get("prompt")
    graph = prompt if isinstance(prompt, Mapping) else prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else history.get("prompt_graph")
    if not isinstance(graph, dict):
        raise RelayProofError("history graph unavailable")
    try:
        prefixes = {node: graph[node]["inputs"]["filename_prefix"] for node in ("14", "21")}
    except (KeyError, TypeError) as exc:
        raise RelayProofError("output bindings missing") from exc
    if any(not isinstance(prefix, str) or not prefix.startswith("codex_validation/h3_relay_A_20261103/") for prefix in prefixes.values()):
        raise RelayProofError("proof output prefix outside owned scope")
    validate_bound_relay_candidate(graph, recipe_id=RECIPE_ID, method=method, output_prefixes=prefixes)
    outputs = history.get("outputs")
    if not isinstance(outputs, Mapping):
        raise RelayProofError("history outputs missing")
    refs = {}
    for node in ("14", "21"):
        data = outputs.get(node)
        if not isinstance(data, Mapping):
            raise RelayProofError("required output node missing")
        unique = set()
        for key in ("images", "gifs", "videos", "video"):
            entries = data.get(key, [])
            if isinstance(entries, Mapping): entries = [entries]
            if not isinstance(entries, list): continue
            for item in entries:
                if isinstance(item, Mapping) and str(item.get("filename", "")).lower().endswith(".mp4"):
                    name, folder, kind = item.get("filename"), item.get("subfolder", ""), item.get("type", "output")
                    if not all(isinstance(value, str) for value in (name, folder, kind)):
                        raise RelayProofError("invalid history output")
                    unique.add((name, folder, kind))
        if len(unique) != 1:
            raise RelayProofError("output is absent or ambiguous")
        name, folder, kind = next(iter(unique))
        if not isinstance(name, str) or not isinstance(folder, str) or kind != "output" or folder.replace("\\", "/") != "codex_validation/h3_relay_A_20261103" or "/" in name or "\\" in name or "%" in name or ".." in name or ":" in name:
            raise RelayProofError("output reference is unsafe")
        ref = OutputReference(prompt_id, node, name, folder.replace("\\", "/"), kind)
        ref.relative_query()
        refs[node] = ref
    if refs["14"].query_params() == refs["21"].query_params():
        raise RelayProofError("preview and final are not distinct")
    return refs


def decode_video(payload: bytes) -> dict[str, Any]:
    """Decode all video and audio with the installed PyAV; no media is persisted."""
    import av

    with av.open(io.BytesIO(payload)) as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) != 1:
            raise RelayProofError("exactly one video and audio stream required")
        video = container.streams.video[0]
        width, height, fps, codec = video.codec_context.width, video.codec_context.height, video.average_rate, video.codec_context.name
        frames = sum(1 for _ in container.decode(video=0))
    with av.open(io.BytesIO(payload)) as container:
        audio = container.streams.audio[0]
        rate, channels, audio_codec = audio.codec_context.sample_rate, audio.codec_context.channels, audio.codec_context.name
        resampler = av.AudioResampler(format="s16", layout="stereo", rate=48000)
        digest, samples, nonzero = hashlib.sha256(), 0, False
        for frame in container.decode(audio=0):
            for output in resampler.resample(frame):
                raw = output.to_ndarray().tobytes(); digest.update(raw); samples += output.samples; nonzero |= any(raw)
        for output in resampler.resample(None):
            raw = output.to_ndarray().tobytes(); digest.update(raw); samples += output.samples; nonzero |= any(raw)
    return {"width": width, "height": height, "fps": float(fps) if fps else 0, "frames": frames, "codec": codec,
            "audio_rate": rate, "audio_channels": channels, "audio_codec": audio_codec, "pcm_sha256": digest.hexdigest(), "samples": samples, "nonzero": nonzero}


def validate_media_facts(preview: Mapping[str, Any], final: Mapping[str, Any]) -> None:
    for data, shape in ((preview, (960, 544)), (final, (1920, 1088))):
        if (type(data.get("width")) is not int or type(data.get("height")) is not int
                or (data["width"], data["height"]) != shape or type(data.get("frames")) is not int or data["frames"] != 124
                or type(data.get("fps")) not in (int, float) or data["fps"] != 24
                or data.get("codec") != "h264" or data.get("audio_codec") != "aac"
                or type(data.get("audio_rate")) is not int or data.get("audio_rate") != 32000
                or type(data.get("audio_channels")) is not int or data.get("audio_channels") != 2
                or data.get("nonzero") is not True or type(data.get("samples")) is not int or data["samples"] != 248400):
            raise RelayProofError("decoded media does not match the certified profile")
    if (not isinstance(preview.get("pcm_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", preview["pcm_sha256"])
            or preview["pcm_sha256"] != final.get("pcm_sha256")):
        raise RelayProofError("preview and final audio differ")


_FILE_HASH_CACHE: dict[tuple[Any, ...], str] = {}


def sha256_file(path: Path, *, expected: str | None = None) -> str:
    """Reuse only this process's full hash of an unchanged file identity."""
    real = path.resolve(strict=True)
    before = real.stat()
    key = (str(real).casefold(), before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    cached = _FILE_HASH_CACHE.get(key)
    after_cache = real.stat()
    if (cached is not None and cached == expected and path.resolve(strict=True) == real
            and (after_cache.st_dev, after_cache.st_ino, after_cache.st_size, after_cache.st_mtime_ns, after_cache.st_ctime_ns) == key[1:]):
        return cached
    digest = hashlib.sha256()
    with real.open("rb") as stream:
        opened = __import__("os").fstat(stream.fileno())
        if (opened.st_dev, opened.st_ino, opened.st_size, opened.st_mtime_ns) != key[1:5]:
            raise RelayProofError("dependency identity changed before hashing")
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
        after = __import__("os").fstat(stream.fileno())
    current = real.stat()
    identity = key[1:]
    if ((after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != identity[:4]
            or (current.st_dev, current.st_ino, current.st_size, current.st_mtime_ns, current.st_ctime_ns) != identity
            or path.resolve(strict=True) != real):
        raise RelayProofError("dependency identity changed during hashing")
    result = digest.hexdigest()
    if expected is not None and result == expected:
        _FILE_HASH_CACHE[key] = result
    return result


def fixed_dependency_paths() -> dict[str, tuple[Path, str]]:
    portable = Path(r"D:\tool\ComfyUI_windows_portable\ComfyUI")
    hot = Path(r"D:\AI\models\Hot\video\minimax_h3")
    node = portable / "custom_nodes" / "ComfyUI-H3-RelayHires"
    paths = {
        "unet": (hot / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors", "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
        "clip": (hot / "text_encoders" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
        "video_vae": (hot / "vae" / "minimax_h3_video_vae_fp16.safetensors", "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
        "audio_vae": (hot / "vae" / "minimax_h3_audio_vae_fp32.safetensors", "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
        "taeh3": (Path(r"F:\AI\models\Cold_F\shared\ComfyUI\vae_approx\taeh3.safetensors"), "4fd022bfcab08772fe0536b17ea1a3bbb5625be11e397868d1c5d891863d4c13"),
        "dmad": (Path(r"F:\AI\models\Cold_F\video\minimax_h3\lora\minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors"), "ddfdd94f4c9a0f32bf3649bb8e98ca20db572e4db6bcd9cca546a5b33ea32d11"),
        "animesr": (node / "models" / "animesr_v1.safetensors", "5dda022c7ec430ecab9c76c35d170fb05a8ae1ce0dfa3e9ee2a2273be9c7aed7"),
    }
    for name, digest in {"__init__.py":"4c0f96b0f0006df5a559d09d44b8d521a32d7992383223310b5ba2a3f88e3e42", "nodes.py":"1cfdf316144557bd632895925b14aa551c46608eeaf10fc6fdc695305db7db74", "animesr.py":"2beaab204d06ab6ef777a77deaa0ebed9cc025662af8d50501aab711d4599f07", "fast_tail.py":"ded8243dbaddadf3eaefa0d7542180c7290aa38c80fb9086ca2e2aea5c996b81", "relay_finish.py":"4a913fc78489c007e76751070630ac86f2461bbbe7c34270577218277098a1f6"}.items():
        paths["node_" + name] = (node / name, digest)
    paths["node_pyproject.toml"] = (node / "pyproject.toml", "9061dcd89653d35ceec8b0bdd81e93e7026bafdcdecf1586cb1a63d5bf12888a")
    paths["node_LICENSE"] = (node / "LICENSE", "e1cd18665ec82f51a15534f6d76b6ebca0167300e9d7e52ff345f1959623638f")
    return paths


async def collect_known_relay_proof(version: Mapping[str, Any], *, method: str, hires: bool, adapter: Any, resolve_loader_winner: Any = None) -> dict[str, Any]:
    """Re-read the exact owned proof and all pinned files; fail closed on absence."""
    proof = validate_version(version, method=method, hires=hires)
    caps = await adapter.capabilities()
    if not caps.available:
        raise RelayProofError("Comfy capabilities unavailable")
    required = candidate_workflow_definition(recipe_id=RECIPE_ID, method=method)
    graph = required.graph_template
    classes = {node["class_type"] for node in graph.values()}
    if any(name not in caps.node_classes for name in classes) or any(name not in caps.models for name in required.required_models):
        raise RelayProofError("required nodes or model enums unavailable")
    for node in graph.values():
        if not set(node["inputs"]).issubset(set(caps.node_inputs.get(node["class_type"], ()))):
            raise RelayProofError("required node inputs unavailable")
    for node_id, field in (("1", "unet_name"), ("3", "clip_name"), ("4", "vae_name"), ("5", "vae_name"), ("15", "lora_name"), ("17", "vae_name"), ("18", "upscaler")):
        node = graph[node_id]
        if node["inputs"][field] not in caps.node_input_enums.get(node["class_type"], {}).get(field, ()):
            raise RelayProofError("required loader enum unavailable")
    history = await adapter.history(proof["prompt_id"])
    refs = validate_history(history, method=method, prompt_id=proof["prompt_id"])
    results = {}
    for node, ref in refs.items():
        payload = await adapter.fetch_output(ref)
        if not payload or hashlib.sha256(payload).hexdigest() != proof[node]:
            raise RelayProofError("live output checksum mismatch")
        results[node] = await asyncio.to_thread(decode_video, payload)
    validate_media_facts(results["14"], results["21"])
    if not callable(resolve_loader_winner):
        raise RelayProofError("authoritative loader-winner resolver is unavailable")
    paths = fixed_dependency_paths()
    for name in ("unet", "clip", "video_vae", "audio_vae", "taeh3", "dmad"):
        winner = await resolve_loader_winner(name)
        if not isinstance(winner, Path) or not winner.is_file() or not winner.samefile(paths[name][0]):
            raise RelayProofError("loader winner mismatch: " + name)
    hashes = {}
    for name, (path, expected) in paths.items():
        if not path.is_file() or await asyncio.to_thread(sha256_file, path, expected=expected) != expected:
            raise RelayProofError("dependency checksum mismatch: " + name)
        hashes[name] = expected
    return {"prompt_id": proof["prompt_id"], "provider_graph_hash": proof["graph_hash"], "preview_sha256": proof["14"], "final_sha256": proof["21"], "dependency_sha256": hashes, "decoded": results}


def validate_fresh_version(version: Mapping[str, Any], *, version_id: str, method: str, hires: bool, video_vae_id: str = "official") -> str:
    """Check an immutable official-VAE version before accepting fresh proof evidence."""
    from .h3_relay import BASE_RECIPE_ID

    if method not in ("h3", "h3_fast_tail") or type(hires) is not bool or video_vae_id not in ("official", "seamless_anime"):
        raise RelayProofError("unsupported candidate")
    if not isinstance(version_id, str) or version.get("workflow_version_id") != version_id:
        raise RelayProofError("version identity mismatch")
    recipe = RECIPE_ID if hires else BASE_RECIPE_ID
    definition = candidate_workflow_definition(recipe_id=recipe, method=method, video_vae_id=video_vae_id)
    record = WorkflowRegistry().register(definition)
    semantic = version.get("studio_definition")
    if (version.get("immutable") is not True or version.get("definition_hash") != record.definition_hash
            or version.get("compiled_graph_hash") != record.compiled_graph_hash
            or not isinstance(semantic, Mapping)
            or json.dumps(dict(semantic), sort_keys=True, allow_nan=False) != json.dumps(definition.model_dump(mode="json"), sort_keys=True, allow_nan=False)):
        raise RelayProofError("immutable definition mismatch")
    validate_candidate_metadata(semantic.get("runtime_bindings"), recipe_id=recipe, method=method, video_vae_id=video_vae_id)
    validate_relay_candidate(version.get("compiled_graph"), recipe_id=recipe, method=method, video_vae_id=video_vae_id)
    return recipe


def validate_fresh_history(history: Mapping[str, Any], reservation: Mapping[str, Any], *, version_id: str,
                           method: str, hires: bool) -> dict[str, OutputReference]:
    """Validate live history against a registry-read reservation, never a caller assertion."""
    if method not in ("h3", "h3_fast_tail") or type(hires) is not bool:
        raise RelayProofError("unsupported candidate")
    prompt_id, graph_hash = reservation.get("prompt_id"), reservation.get("graph_hash")
    if (reservation.get("workflow_version_id") != version_id or reservation.get("state") != "submitted"
            or not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", prompt_id)
            or not isinstance(graph_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", graph_hash)):
        raise RelayProofError("reservation mismatch")
    return validate_technical_history(history, prompt_id=prompt_id, graph_hash=graph_hash, method=method, hires=hires)


def validate_technical_history(history: Mapping[str, Any], *, prompt_id: str, graph_hash: str,
                               method: str, hires: bool, video_vae_id: str = "official") -> dict[str, OutputReference]:
    """Validate a technical intent against live history without a Run reservation."""
    from .h3_relay import BASE_RECIPE_ID

    if (method not in ("h3", "h3_fast_tail") or type(hires) is not bool or video_vae_id not in ("official", "seamless_anime")
            or not isinstance(prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", prompt_id)
            or not isinstance(graph_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", graph_hash)):
        raise RelayProofError("technical history identity invalid")
    status = history.get("status")
    if not isinstance(status, Mapping) or status.get("completed") is not True or status.get("status_str") != "success":
        raise RelayProofError("history is not terminal success")
    prompt = history.get("prompt")
    if not isinstance(prompt, (list, tuple)) or len(prompt) < 3 or prompt[1] != prompt_id or not isinstance(prompt[2], dict):
        raise RelayProofError("history prompt identity mismatch")
    if _history_provider_graph_hash(history) != graph_hash:
        raise RelayProofError("history graph hash mismatch")
    graph = prompt[2]
    nodes = ("14", "21") if hires else ("14",)
    try:
        prefixes = {node: graph[node]["inputs"]["filename_prefix"] for node in nodes}
    except (KeyError, TypeError) as exc:
        raise RelayProofError("output bindings missing") from exc
    scope = "codex_validation/h3_relay_A_20261103/"
    if any(not isinstance(value, str) or not value.startswith(scope) for value in prefixes.values()):
        raise RelayProofError("output prefix outside owned scope")
    validate_bound_relay_candidate(graph, recipe_id=RECIPE_ID if hires else BASE_RECIPE_ID, method=method, output_prefixes=prefixes, video_vae_id=video_vae_id)
    outputs = history.get("outputs")
    if not isinstance(outputs, Mapping) or set(outputs) != set(nodes):
        raise RelayProofError("history outputs missing or unexpected")
    refs = {}
    for node in nodes:
        data = outputs.get(node)
        if not isinstance(data, Mapping):
            raise RelayProofError("required output missing")
        found = set()
        for key in ("images", "gifs", "videos", "video"):
            entries = data.get(key, [])
            if isinstance(entries, Mapping):
                entries = [entries]
            if not isinstance(entries, list):
                continue
            for item in entries:
                if isinstance(item, Mapping) and isinstance(item.get("filename"), str) and item["filename"].lower().endswith(".mp4"):
                    folder, kind = item.get("subfolder", ""), item.get("type", "output")
                    if not isinstance(folder, str) or not isinstance(kind, str):
                        raise RelayProofError("invalid output reference")
                    found.add((item["filename"], folder, kind))
        if len(found) != 1:
            raise RelayProofError("output absent or ambiguous")
        name, folder, kind = next(iter(found))
        prefix = prefixes[node].rsplit("/", 1)[-1]
        if (not isinstance(folder, str) or folder.replace("\\", "/") != scope.rstrip("/") or kind != "output"
                or not re.fullmatch(r"[A-Za-z0-9_-]+\.mp4", name) or not name.startswith(prefix + "_")):
            raise RelayProofError("unsafe output reference")
        refs[node] = OutputReference(prompt_id, node, name, folder, kind)
        refs[node].relative_query()
    if hires and refs["14"].query_params() == refs["21"].query_params():
        raise RelayProofError("preview and final are not distinct")
    return refs

# A technical proof is tied to a server-owned local intent, not a production Run reservation.
TECHNICAL_PROMPT = ("A lively hand-drawn anime action scene: two friendly robot couriers race across a sunny rooftop, "
    "leap between buildings, and land together. Smooth camera tracking, expressive motion, crisp ink lines. "
    "Bright upbeat instrumental music with footsteps and wind sounds.")


def technical_graph(*, method: str, hires: bool, proof_key: str, video_vae_id: str = "official") -> dict[str, Any]:
    from .h3_relay import BASE_RECIPE_ID, build_relay_candidate
    if not isinstance(proof_key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", proof_key) or type(hires) is not bool or video_vae_id not in ("official", "seamless_anime"):
        raise RelayProofError("invalid proof key or candidate")
    graph = build_relay_candidate(recipe_id=RECIPE_ID if hires else BASE_RECIPE_ID, method=method, seed=101, video_vae_id=video_vae_id).graph
    graph["6"]["inputs"]["prompt"] = TECHNICAL_PROMPT
    nodes = ("14", "21") if hires else ("14",)
    prefixes = {node: f"codex_validation/h3_relay_A_20261103/{proof_key}_{node}" for node in nodes}
    for node, prefix in prefixes.items():
        graph[node]["inputs"]["filename_prefix"] = prefix
    validate_bound_relay_candidate(graph, recipe_id=RECIPE_ID if hires else BASE_RECIPE_ID, method=method, output_prefixes=prefixes, video_vae_id=video_vae_id)
    return graph


def technical_intent(*, version_id: str, source_hash: str, method: str, hires: bool, proof_key: str, video_vae_id: str = "official") -> dict[str, Any]:
    graph = technical_graph(method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    bound_hash = _history_provider_graph_hash({"prompt": graph})
    if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise RelayProofError("invalid source hash")
    from copy import deepcopy
    prompt_hash = hashlib.sha256(TECHNICAL_PROMPT.encode()).hexdigest()
    sanitized_graph = deepcopy(graph)
    sanitized_graph["6"]["inputs"]["prompt"] = "sha256:" + prompt_hash
    return {"version": 1, "workflow_version_id": version_id, "method": method, "hires": hires,
            "proof_key": proof_key, "source_hash": source_hash, "graph_hash": bound_hash,
            "prompt_sha256": prompt_hash, "bound_graph_redacted": sanitized_graph, "state": "submitting",
            **({"video_vae_id": video_vae_id} if video_vae_id != "official" else {})}


def write_new_intent(path: Path, intent: Mapping[str, Any]) -> None:
    """Durably reserve a unique attempt before any network POST."""
    import os
    import uuid
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("x", encoding="utf8") as stream:
            json.dump(dict(intent), stream, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def update_intent(path: Path, intent: Mapping[str, Any]) -> None:
    import os
    import uuid
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x", encoding="utf8") as stream:
        json.dump(dict(intent), stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def validate_technical_intent(intent: Mapping[str, Any], *, version_id: str, source_hash: str,
                              method: str, hires: bool, proof_key: str, video_vae_id: str = "official") -> None:
    expected = technical_intent(version_id=version_id, source_hash=source_hash, method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    if any(intent.get(k) != v for k, v in expected.items() if k != "state"):
        raise RelayProofError("technical intent identity mismatch")
    if intent.get("state") not in ("submitting", "submitted", "completed"):
        raise RelayProofError("unknown intent state")


async def submit_technical_proof(*, adapter: Any, path: Path, version_id: str, source_hash: str,
                                 method: str, hires: bool, proof_key: str, video_vae_id: str = "official") -> dict[str, Any]:
    """At-most-once POST: an interrupted submit remains uncertain and is never replayed."""
    intent = technical_intent(version_id=version_id, source_hash=source_hash, method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf8"))
        validate_technical_intent(existing, version_id=version_id, source_hash=source_hash, method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
        if existing["state"] in ("submitted", "completed") and isinstance(existing.get("prompt_id"), str):
            return existing
        raise RelayProofError("submit outcome uncertain; reconcile before retry")
    from datetime import datetime
    intent["created_at_utc"] = datetime.now(UTC).isoformat()
    write_new_intent(path, intent)
    graph = technical_graph(method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    submitted = await adapter.submit_utility(graph, client_id="prn_" + hashlib.sha256(proof_key.encode()).hexdigest()[:24])
    if not isinstance(submitted.prompt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", submitted.prompt_id):
        raise RelayProofError("submit outcome uncertain; invalid prompt ID")
    intent.update(state="submitted", prompt_id=submitted.prompt_id, submitted_at_utc=datetime.now(UTC).isoformat())
    update_intent(path, intent)
    return intent


def validate_base_media_facts(final: Mapping[str, Any]) -> None:
    expected = {"width": 960, "height": 544, "frames": 124, "fps": 24, "codec": "h264",
                "audio_codec": "aac", "audio_rate": 32000, "audio_channels": 2, "samples": 248400, "nonzero": True}
    if any((type(final.get(k)) not in (int, float) if k == "fps" else type(final.get(k)) is not type(v)) or final.get(k) != v for k, v in expected.items()):
        raise RelayProofError("decoded base media does not match certified profile")
    if not isinstance(final.get("pcm_sha256"), str) or not re.fullmatch(r"[a-f0-9]{64}", final["pcm_sha256"]):
        raise RelayProofError("decoded base audio is invalid")


async def collect_technical_proof(*, adapter: Any, intent: Mapping[str, Any], version_id: str,
                                  source_hash: str, method: str, hires: bool, proof_key: str,
                                  details: dict[str, Any] | None = None, video_vae_id: str = "official") -> dict[str, Any]:
    validate_technical_intent(intent, version_id=version_id, source_hash=source_hash, method=method, hires=hires, proof_key=proof_key, video_vae_id=video_vae_id)
    if intent.get("state") not in ("submitted", "completed"):
        raise RelayProofError("proof is not submitted")
    history = await adapter.history(intent.get("prompt_id"))
    refs = validate_technical_history(history, prompt_id=intent.get("prompt_id"), graph_hash=intent["graph_hash"], method=method, hires=hires, video_vae_id=video_vae_id)
    results, hashes = {}, {}
    for node, ref in refs.items():
        data = await adapter.fetch_output(ref)
        if not isinstance(data, bytes) or not data or len(data) > 64 * 1024 * 1024:
            raise RelayProofError("output is unavailable or too large")
        hashes[node] = hashlib.sha256(data).hexdigest()
        results[node] = await asyncio.to_thread(decode_video, data)
    if hires:
        validate_media_facts(results["14"], results["21"])
    else:
        validate_base_media_facts(results["14"])
    if details is not None:
        details.update(output_sha256=hashes, decoded=results)
    primary = "21" if hires else "14"
    ref = refs[primary]
    return {"prompt_id": intent["prompt_id"], "source_hash": source_hash, "compiled_graph_hash": source_hash,
            "output_reference": {"node_id": primary, **ref.query_params()}, "output_sha256": hashes[primary]}


def check_technical_capabilities(caps: Any, *, method: str, hires: bool, video_vae_id: str = "official") -> None:
    from .h3_relay import BASE_RECIPE_ID
    definition = candidate_workflow_definition(recipe_id=RECIPE_ID if hires else BASE_RECIPE_ID, method=method, video_vae_id=video_vae_id)
    if not caps.available:
        raise RelayProofError("Comfy capabilities unavailable")
    for node in definition.graph_template.values():
        name = node["class_type"]
        if name not in caps.node_classes or not set(node["inputs"]).issubset(set(caps.node_inputs.get(name, ()))):
            raise RelayProofError("node capability unavailable: " + name)
    if any(name not in caps.models for name in definition.required_models):
        raise RelayProofError("required model enum unavailable")
    fields = [("1", "unet_name"), ("3", "clip_name"), ("4", "vae_name"), ("5", "vae_name")]
    if hires:
        fields += [("15", "lora_name"), ("17", "vae_name"), ("18", "upscaler")]
    for node_id, field in fields:
        node = definition.graph_template[node_id]
        if node["inputs"][field] not in caps.node_input_enums.get(node["class_type"], {}).get(field, ()):
            raise RelayProofError("node input enum unavailable: " + node_id + "." + field)


def resolve_portable_winners(config: Mapping[str, Any], *, video_vae_id: str = "official") -> dict[str, Path]:
    """Reconstruct the known local Comfy process folder_paths order, fail closed on drift."""
    import os
    import subprocess

    from .h3_video_vae import video_vae_filename

    if video_vae_id not in ("official", "seamless_anime"):
        raise RelayProofError("unknown VAE")
    vae_name = video_vae_filename(video_vae_id)
    root = Path(r"D:\tool\ComfyUI_windows_portable\ComfyUI")
    portable_python = root.parent / "python_embeded" / "python.exe"
    extra = Path(r"D:\Dev\73_ComfyUI-Workbench\runtime\generation-studio\comfy-extra-model-paths.yaml")
    host, port = config.get("comfy_host") or "127.0.0.1", int(config.get("comfy_port") or 8188)
    configured_root = config.get("comfy_root")
    if (host not in ("127.0.0.1", "localhost") or port != 8188 or not isinstance(configured_root, str)
            or Path(configured_root).resolve() not in (root.resolve(), root.parent.resolve())):
        raise RelayProofError("only the known local Comfy resolver is supported")
    command = ("$p=(Get-NetTCPConnection -State Listen -LocalPort 8188 -ErrorAction Stop).OwningProcess | "
               "Select-Object -Unique; if (@($p).Count -ne 1) { exit 3 }; "
               "$v=Get-CimInstance Win32_Process -Filter ('ProcessId = '+$p); "
               "@{ command=$v.CommandLine; started=([DateTimeOffset]$v.CreationDate).ToUnixTimeMilliseconds(); pid=$v.ProcessId } | ConvertTo-Json -Compress")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    result = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                            check=True, capture_output=True, text=True, creationflags=flags, timeout=20)
    process = json.loads(result.stdout)
    process_command = process["command"].strip().replace('"', '').replace('/', '\\').lower()
    expected_tail = (r"-s comfyui\main.py --windows-standalone-build --enable-manager --extra-model-paths-config " + str(extra)).lower()
    models_directory = str(config.get("comfy_models_directory") or "")
    if config.get("comfy_disable_compiler") is True:
        expected_tail += " --disable-comfy-compiler"
    if models_directory:
        expected_tail += " --models-directory " + models_directory.replace("/", "\\").lower()
    if not process_command.endswith(expected_tail) or not process_command.startswith(str(portable_python).lower() + " "):
        raise RelayProofError("active Comfy process arguments differ from the known resolver")
    if not extra.is_file() or not portable_python.is_file():
        raise RelayProofError("Comfy resolver files unavailable")
    tracked = [extra, root / "folder_paths.py", root / "utils" / "extra_config.py"]
    initial = root / "extra_model_paths.yaml"
    if initial.exists():
        tracked.append(initial)
    snapshots = [(path, path.stat().st_mtime_ns, path.stat().st_size) for path in tracked]
    if any(mtime // 1_000_000 > process["started"] for _, mtime, _ in snapshots):
        raise RelayProofError("Comfy resolver configuration changed after process startup")
    source = r'''
import json, pathlib, sys
root=pathlib.Path(sys.argv[1]); extra=pathlib.Path(sys.argv[2]); sys.path.insert(0,str(root))
from comfy.cli_args import args
if sys.argv[4]: args.models_directory = sys.argv[4]
import folder_paths
from utils.extra_config import load_extra_path_config
initial=root/'extra_model_paths.yaml'
if initial.is_file(): load_extra_path_config(str(initial))
load_extra_path_config(str(extra))
for key in ('checkpoints','clip','vae','diffusion_models','loras'):
    folder_paths.add_model_folder_path(key,str(root/'output'/key))
items={'unet':('diffusion_models','minimax_h3_fl2va_pruned_int8_convrot.safetensors'),
       'clip':('text_encoders','qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors'),
       'video_vae':('vae',sys.argv[3]),
       'audio_vae':('vae','minimax_h3_audio_vae_fp32.safetensors'),
       'taeh3':('vae_approx','taeh3.safetensors'),
       'dmad':('loras','minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors')}
print(json.dumps({key:folder_paths.get_full_path(*value) for key,value in items.items()}))
'''
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run([str(portable_python), "-s", "-c", source, str(root), str(extra), vae_name, models_directory], cwd=str(root),
                            env=env, check=True, capture_output=True, text=True, creationflags=flags, timeout=30)
    if any(path.stat().st_mtime_ns != mtime or path.stat().st_size != size for path, mtime, size in snapshots):
        raise RelayProofError("Comfy resolver configuration changed during lookup")
    current = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                             check=True, capture_output=True, text=True, creationflags=flags, timeout=20)
    if json.loads(current.stdout) != process:
        raise RelayProofError("Comfy process changed during lookup")
    winners = json.loads(result.stdout.strip().splitlines()[-1])
    if not isinstance(winners, dict) or any(not isinstance(value, str) for value in winners.values()):
        raise RelayProofError("Comfy resolver returned incomplete winners")
    return {key: Path(value) for key, value in winners.items()}


async def check_technical_dependencies(config: Mapping[str, Any], *, hires: bool, method: str, video_vae_id: str = "official") -> dict[str, str]:
    from .h3_video_vae import SEAMLESS_ANIME, video_vae_filename
    paths = fixed_dependency_paths()
    # Keep the original call shape for existing official integrations.
    winners = await asyncio.to_thread(resolve_portable_winners, config) if video_vae_id == "official" else await asyncio.to_thread(resolve_portable_winners, config, video_vae_id=video_vae_id)
    if video_vae_id == SEAMLESS_ANIME:
        from .comfy import reconstruct_vae_search_roots, resolve_comfy_vae_enum_file
        from .pika_h3_flex import SEAMLESS_VAE_SHA256
        winner = winners.get("video_vae")
        helper_winner = resolve_comfy_vae_enum_file(video_vae_filename(video_vae_id), reconstruct_vae_search_roots())
        if winner is None or helper_winner is None or not winner.samefile(helper_winner):
            raise RelayProofError("VAE resolver winners differ")
        paths["video_vae"] = (winner, SEAMLESS_VAE_SHA256)
    elif video_vae_id != "official":
        raise RelayProofError("unknown VAE")
    names = ["unet", "clip", "video_vae", "audio_vae"] + (["taeh3", "dmad", "animesr"] if hires else [])
    if hires or method == "h3_fast_tail":
        names += [name for name in paths if name.startswith("node_")]
    for name in ("unet", "clip", "video_vae", "audio_vae") + (("taeh3", "dmad") if hires else ()):
        if name not in winners or not winners[name].is_file() or not winners[name].samefile(paths[name][0]):
            raise RelayProofError("Comfy loader winner mismatch: " + name)
    result = {}
    for name in names:
        path, expected = paths[name]
        if not path.is_file() or await asyncio.to_thread(sha256_file, path, expected=expected) != expected:
            raise RelayProofError("dependency checksum mismatch: " + name)
        result[name] = expected
    return result
