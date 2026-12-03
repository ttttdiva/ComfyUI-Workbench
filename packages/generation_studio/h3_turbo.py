"""Pure, fail-closed adapter for the official MiniMax H3 Turbo recipe.

This module does not authorize a workflow, check installed files, or submit jobs.
Call only with a server-owned native graph after H3 media binding; the caller
must independently enforce Registry, dependency, hash and runtime gates.
"""
from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from .h3_execution import validate_native_h3_graph_contract

NODE_REPOSITORY = "https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo"
NODE_COMMIT = "4274783a23afcfdbea3b4876cb79effd6c510785"
MODEL_REPOSITORY = "https://huggingface.co/larryvrh/MiniMax-H3-Turbo-Lora"
MODEL_REVISION = "43a74557ac3f6539db8e0f2a959d03feb7a81480"
MODEL_FILENAME = "minimax_h3_turbo_v4_step600_ema.safetensors"
MODEL_SHA256 = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
BASE_MODEL_FILENAME = "minimax_h3_fl2va_pruned_int8_convrot.official-comfyorg-e889202c.safetensors"
GENERATION_METHOD = "h3_turbo"
ALLOWED_STEPS = (4, 6, 8)
DEFAULT_STEPS = 6


class H3TurboContractError(ValueError):
    """Unsupported selection or unsafe source graph."""


def _edge(graph: Mapping[str, Any], value: Any, label: str) -> str:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not isinstance(value[0], str) or value[0] not in graph
            or type(value[1]) is not int or value[1] != 0):
        raise H3TurboContractError(f"invalid {label} edge")
    return value[0]


def _one(graph: Mapping[str, Any], cls: str) -> str:
    ids = [key for key, node in graph.items() if node["class_type"] == cls]
    if len(ids) != 1:
        raise H3TurboContractError(f"expected exactly one {cls}")
    return ids[0]


def _source_contract(graph: Mapping[str, Any], *, h3_mode: str,
                     generation_method: str, relay_hires: bool,
                     runtime_bindings: Mapping[str, Any]) -> tuple[str, str, str]:
    if generation_method != GENERATION_METHOD or type(relay_hires) is not bool or relay_hires:
        raise H3TurboContractError("Turbo must be the exclusive pipeline method")
    if not isinstance(runtime_bindings, Mapping):
        raise H3TurboContractError("server-owned runtime bindings required")
    if any(str(k).startswith(("candidate_", "pika_")) for k in runtime_bindings):
        raise H3TurboContractError("Pika and candidate/Relay bindings are incompatible with Turbo")
    if h3_mode not in ("T2VA", "I2VA"):
        raise H3TurboContractError("Turbo supports T2VA and I2VA only")
    errors = validate_native_h3_graph_contract(graph)
    if errors:
        raise H3TurboContractError("invalid native source graph: " + errors[0])
    for node in graph.values():
        cls = node["class_type"].lower()
        if any(term in cls for term in ("pika", "relay", "fasttail", "fast_tail", "h3turbo", "h3_turbo")):
            raise H3TurboContractError("incompatible pipeline node")
        for key in ("lora_name", "unet_name", "sampler_name"):
            value = node["inputs"].get(key)
            if isinstance(value, str) and any(term in value.lower() for term in ("pika_h3", "h3_turbo", "h3turbo", "fast_tail", "fasttail")):
                raise H3TurboContractError("incompatible pipeline asset")
    conditioning = graph[_one(graph, "MiniMaxH3ImageToVideo")]["inputs"]
    if conditioning.get("last_frame") is not None or any(str(k).startswith("ref_") for k in conditioning):
        raise H3TurboContractError("unsupported H3 conditioning")
    first = conditioning.get("first_frame")
    if h3_mode == "T2VA" and first is not None:
        raise H3TurboContractError("T2VA cannot contain a first frame")
    if h3_mode == "I2VA":
        image_id = _edge(graph, first, "first frame")
        if graph[image_id]["class_type"] != "LoadImage":
            raise H3TurboContractError("I2VA requires a bound first-frame image")
    unet = _one(graph, "UNETLoader")
    if graph[unet]["inputs"].get("unet_name") != BASE_MODEL_FILENAME:
        raise H3TurboContractError("unsupported base model")
    sampler = _one(graph, "SamplerCustomAdvanced")
    sampler_inputs = graph[sampler]["inputs"]
    sampler_select = _edge(graph, sampler_inputs.get("sampler"), "sampler")
    if graph[sampler_select]["class_type"] != "KSamplerSelect" or len([n for n in graph.values() if n["class_type"] == "KSamplerSelect"]) != 1:
        raise H3TurboContractError("expected one standard sampler")
    scheduler = _edge(graph, sampler_inputs.get("sigmas"), "sigmas")
    if graph[scheduler]["class_type"] != "BasicScheduler" or len([n for n in graph.values() if n["class_type"] == "BasicScheduler"]) != 1:
        raise H3TurboContractError("expected one BasicScheduler")
    sched_inputs = graph[scheduler]["inputs"]
    if (sched_inputs.get("scheduler") != "simple" or type(sched_inputs.get("denoise")) not in (int, float)
            or sched_inputs.get("denoise") != 1.0):
        raise H3TurboContractError("source scheduler must use simple and full denoise")
    guider = _one(graph, "BasicGuider")
    model = graph[guider]["inputs"].get("model")
    if model != sched_inputs.get("model"):
        raise H3TurboContractError("guider and scheduler model paths differ")
    # Do not guess through arbitrary model patchers. Preserve permitted identity
    # LoRAs and native model sampling/cache nodes in their existing order.
    cursor = _edge(graph, model, "model")
    seen: set[str] = set()
    while cursor != unet:
        if cursor in seen:
            raise H3TurboContractError("cyclic model path")
        seen.add(cursor)
        node = graph[cursor]
        if node["class_type"] not in {"MiniMaxH3SigmaShift", "EasyCache", "LoraLoaderModelOnly"}:
            raise H3TurboContractError("unsupported model patcher")
        cursor = _edge(graph, node["inputs"].get("model"), "model path")
    return guider, scheduler, sampler_select


def build_h3_turbo_graph(graph: Mapping[str, Any], *, h3_mode: str,
                         generation_method: str, relay_hires: bool,
                         runtime_bindings: Mapping[str, Any], steps: int = DEFAULT_STEPS) -> dict[str, Any]:
    """Transform a bound native graph without mutating it; raise on ambiguity."""
    if type(steps) is not int or steps not in ALLOWED_STEPS:
        raise H3TurboContractError("Turbo steps must be 4, 6 or 8")
    guider, scheduler, sampler = _source_contract(
        graph, h3_mode=h3_mode, generation_method=generation_method,
        relay_hires=relay_hires, runtime_bindings=runtime_bindings)
    result = copy.deepcopy(dict(graph))
    node_id = "__studio_h3_turbo_lora"
    if node_id in result:
        raise H3TurboContractError("reserved Turbo node id already exists")
    model = result[guider]["inputs"]["model"]
    result[node_id] = {"class_type": "MiniMaxH3TurboLoRA", "inputs": {
        "model": model, "lora_name": MODEL_FILENAME, "strength": 1.0, "low_vram": False}}
    result[guider]["inputs"]["model"] = [node_id, 0]
    result[scheduler]["inputs"].update({"model": [node_id, 0], "scheduler": "simple", "steps": steps})
    result[sampler] = {**result[sampler], "class_type": "MiniMaxH3TurboSampler", "inputs": {}}
    return result


def validate_h3_turbo_graph(graph: Mapping[str, Any], source_graph: Mapping[str, Any], *,
                            h3_mode: str, generation_method: str, relay_hires: bool,
                            runtime_bindings: Mapping[str, Any], steps: int = DEFAULT_STEPS) -> None:
    """Require the exact transform of the trusted source, including AV outputs."""
    expected = build_h3_turbo_graph(source_graph, h3_mode=h3_mode,
        generation_method=generation_method, relay_hires=relay_hires,
        runtime_bindings=runtime_bindings, steps=steps)
    try:
        actual_json = json.dumps(graph, sort_keys=True, separators=(",", ":"), allow_nan=False)
        expected_json = json.dumps(expected, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise H3TurboContractError("Turbo graph is not valid JSON") from exc
    if actual_json != expected_json:
        raise H3TurboContractError("Turbo graph differs from the source-preserving transform")
