"""C T2VA の固定技術proof。送信前intentとlive readbackを分離する。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .comfy import OutputReference, _history_provider_graph_hash
from .h3_pika_relay import (
    MODEL_FAMILY_SHA256,
    PIKA_LORA_SHA256,
    build_pika_relay_candidate,
    candidate_workflow_definition,
    validate_t2va_runtime_graph,
)
from .h3_relay_runtime import decode_video, update_intent, validate_media_facts, write_new_intent

PROMPT = "Two animated robots race across a sunny rooftop, with music and footsteps."
SCOPE = "codex_validation/h3_pika_relay_C"


def technical_graph(proof_key: str) -> dict[str, Any]:
    if not isinstance(proof_key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}", proof_key):
        raise ValueError("invalid proof key")
    graph = build_pika_relay_candidate()
    graph["6"]["inputs"]["prompt"] = PROMPT
    graph["7"]["inputs"]["noise_seed"] = graph["18"]["inputs"]["seed"] = 101
    for node in ("14", "21"):
        graph[node]["inputs"]["filename_prefix"] = f"{SCOPE}/{proof_key}_{node}"
    validate_t2va_runtime_graph(graph)
    return graph


def technical_intent(*, version_id: str, source_hash: str, proof_key: str) -> dict[str, Any]:
    if not isinstance(version_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,160}", version_id):
        raise ValueError("invalid version")
    if not isinstance(source_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise ValueError("invalid source hash")
    graph = technical_graph(proof_key)
    return {
        "version": 1,
        "workflow_version_id": version_id,
        "source_hash": source_hash,
        "proof_key": proof_key,
        "graph_hash": _history_provider_graph_hash({"prompt": graph}),
        "state": "submitting",
    }


def validate_intent(
    intent: Mapping[str, Any], *, version_id: str, source_hash: str, proof_key: str
) -> None:
    expected = technical_intent(version_id=version_id, source_hash=source_hash, proof_key=proof_key)
    if any(intent.get(k) != v for k, v in expected.items() if k != "state"):
        raise ValueError("proof intent mismatch")
    if intent.get("state") not in ("submitting", "submitted", "completed"):
        raise ValueError("invalid intent state")


async def submit_technical_proof(
    *, adapter: Any, path: Path, version_id: str, source_hash: str, proof_key: str
) -> dict[str, Any]:
    intent = technical_intent(version_id=version_id, source_hash=source_hash, proof_key=proof_key)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        validate_intent(
            existing, version_id=version_id, source_hash=source_hash, proof_key=proof_key
        )
        if existing["state"] in ("submitted", "completed") and re.fullmatch(
            r"[A-Za-z0-9_-]{1,128}", str(existing.get("prompt_id") or "")
        ):
            return existing
        raise ValueError("submit outcome uncertain; reconcile before retry")
    write_new_intent(path, intent)
    submitted = await adapter.submit_utility(
        technical_graph(proof_key),
        client_id="prn_" + hashlib.sha256(proof_key.encode()).hexdigest()[:24],
    )
    if not isinstance(submitted.prompt_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]{1,128}", submitted.prompt_id
    ):
        raise ValueError("submit outcome uncertain; invalid prompt ID")
    intent.update(state="submitted", prompt_id=submitted.prompt_id)
    update_intent(path, intent)
    return intent


async def collect_technical_proof(
    *,
    adapter: Any,
    intent: Mapping[str, Any],
    version_id: str,
    source_hash: str,
    proof_key: str,
    details: dict | None = None,
) -> dict:
    validate_intent(intent, version_id=version_id, source_hash=source_hash, proof_key=proof_key)
    prompt_id = intent.get("prompt_id")
    if (
        intent.get("state") not in ("submitted", "completed")
        or not isinstance(prompt_id, str)
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", prompt_id)
    ):
        raise ValueError("proof is not submitted")
    history = await adapter.history(prompt_id)
    if not isinstance(history, Mapping) or history.get("status") != {
        "completed": True,
        "status_str": "success",
    }:
        # Providers may include extra status keys.
        status = history.get("status") if isinstance(history, Mapping) else None
        if (
            not isinstance(status, Mapping)
            or status.get("completed") is not True
            or status.get("status_str") != "success"
        ):
            raise ValueError("history not successful")
    prompt = history.get("prompt")
    if (
        not isinstance(prompt, (tuple, list))
        or len(prompt) < 3
        or prompt[1] != prompt_id
        or _history_provider_graph_hash(history) != intent["graph_hash"]
    ):
        raise ValueError("history identity mismatch")
    graph = prompt[2]
    validate_t2va_runtime_graph(graph)
    if graph != technical_graph(proof_key):
        raise ValueError("history differs from submitted proof")
    outputs = history.get("outputs")
    if not isinstance(outputs, Mapping) or set(outputs) != {"14", "21"}:
        raise ValueError("proof outputs missing or unexpected")
    refs, hashes, facts = {}, {}, {}
    for node in ("14", "21"):
        value = outputs[node]
        entries = []
        if isinstance(value, Mapping):
            for key in ("images", "gifs", "videos", "video"):
                data = value.get(key, [])
                entries.extend(
                    [data] if isinstance(data, Mapping) else data if isinstance(data, list) else []
                )
        matches = {
            (x.get("filename"), x.get("subfolder", ""), x.get("type", "output"))
            for x in entries
            if isinstance(x, Mapping)
            and isinstance(x.get("filename"), str)
            and x["filename"].endswith(".mp4")
        }
        if len(matches) != 1:
            raise ValueError("proof output absent or ambiguous")
        filename, folder, kind = next(iter(matches))
        if (
            folder != SCOPE
            or kind != "output"
            or not re.fullmatch(
                re.escape(proof_key + "_" + node) + r"_[A-Za-z0-9_-]+\.mp4", filename
            )
        ):
            raise ValueError("proof output reference invalid")
        ref = OutputReference(prompt_id, node, filename, folder, kind)
        ref.relative_query()
        refs[node] = ref
        data = await adapter.fetch_output(ref)
        if not isinstance(data, bytes) or not data or len(data) > 64 * 1024 * 1024:
            raise ValueError("proof output unavailable")
        hashes[node] = hashlib.sha256(data).hexdigest()
        facts[node] = await asyncio.to_thread(decode_video, data)
    validate_media_facts(facts["14"], facts["21"])
    if details is not None:
        details.update(output_sha256=hashes, decoded=facts)
    return {
        "prompt_id": prompt_id,
        "source_hash": source_hash,
        "compiled_graph_hash": source_hash,
        "output_reference": {"node_id": "21", **refs["21"].query_params()},
        "output_sha256": hashes["21"],
    }


def resolve_actual_c_winners(config: Mapping[str, Any]) -> dict[str, Path]:
    """稼働中 portable と同じ folder_paths で C の二つの enum を解決する。"""
    import os
    import subprocess

    from .h3_relay_runtime import resolve_portable_winners

    # A の resolver は endpoint、process 引数、起動後の設定変更を検査する。
    before = resolve_portable_winners(config)
    root = Path(r"D:\tool\ComfyUI_windows_portable\ComfyUI")
    portable_python = root.parent / "python_embeded" / "python.exe"
    extra = Path(
        r"D:\Dev\73_ComfyUI-Workbench\runtime\generation-studio\comfy-extra-model-paths.yaml"
    )
    source = r"""
import json, pathlib, sys
root=pathlib.Path(sys.argv[1]); extra=pathlib.Path(sys.argv[2]); sys.path.insert(0,str(root))
import folder_paths
from utils.extra_config import load_extra_path_config
initial=root/'extra_model_paths.yaml'
if initial.is_file(): load_extra_path_config(str(initial))
load_extra_path_config(str(extra))
for key in ('checkpoints','clip','vae','diffusion_models','loras'):
    folder_paths.add_model_folder_path(key,str(root/'output'/key))
items={'pika_unet':('diffusion_models',sys.argv[3]),'pika_lora':('loras',sys.argv[4])}
print(json.dumps({key:folder_paths.get_full_path(*value) for key,value in items.items()}))
"""
    graph = build_pika_relay_candidate()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    process = subprocess.run(
        [
            str(portable_python),
            "-s",
            "-c",
            source,
            str(root),
            str(extra),
            graph["1"]["inputs"]["unet_name"],
            graph["22"]["inputs"]["lora_name"],
        ],
        cwd=str(root),
        env=env,
        check=True,
        capture_output=True,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=30,
    )
    if resolve_portable_winners(config) != before:
        raise ValueError("Comfy resolver changed during C lookup")
    result = json.loads(process.stdout.strip().splitlines()[-1])
    if (
        not isinstance(result, dict)
        or set(result) != {"pika_unet", "pika_lora"}
        or any(not isinstance(v, str) for v in result.values())
    ):
        raise ValueError("C loader winners unavailable")
    return {key: Path(value) for key, value in result.items()}


async def check_dependencies(config: Mapping[str, Any]) -> dict[str, str]:
    from .h3_relay_runtime import check_technical_dependencies, sha256_file

    hashes = await check_technical_dependencies(config, hires=True, method="h3")
    winners = await asyncio.to_thread(resolve_actual_c_winners, config)
    for key, expected in (("pika_unet", MODEL_FAMILY_SHA256), ("pika_lora", PIKA_LORA_SHA256)):
        winner = winners[key]
        if not winner.is_file() or await asyncio.to_thread(sha256_file, winner) != expected:
            raise ValueError("loader winner checksum mismatch: " + key)
        hashes[key] = expected
    return hashes


def check_capabilities(caps: Any) -> None:
    definition = candidate_workflow_definition()
    if not caps.available:
        raise ValueError("Comfy capabilities unavailable")
    for node in definition.graph_template.values():
        name = node["class_type"]
        if name not in caps.node_classes or not set(node["inputs"]).issubset(
            set(caps.node_inputs.get(name, ()))
        ):
            raise ValueError("node capability unavailable: " + name)
    if any(name not in caps.models for name in definition.required_models):
        raise ValueError("required model enum unavailable")
    for node_id, field in (
        ("1", "unet_name"),
        ("3", "clip_name"),
        ("4", "vae_name"),
        ("5", "vae_name"),
        ("15", "lora_name"),
        ("17", "vae_name"),
        ("18", "upscaler"),
        ("22", "lora_name"),
    ):
        node = definition.graph_template[node_id]
        if node["inputs"][field] not in caps.node_input_enums.get(node["class_type"], {}).get(
            field, ()
        ):
            raise ValueError("node enum unavailable: " + node_id)
