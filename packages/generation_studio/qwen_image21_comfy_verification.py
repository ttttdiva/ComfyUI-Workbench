"""Qwen の immutable definition と合成可能な provider graph の照合。

参照画像の寸法や内容・CAS はこの検証の対象ではない。
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from .comfy import _history_provider_graph_hash
from .qwen_image21_comfy_profiles import QWEN_IMAGE21_COMFY_PROFILES
from .qwen_image21_comfy_runtime import verify_qwen_image21_comfy_adapter_runtime
from .qwen_image21_comfy_workflows import (
    bind_qwen_image21_comfy_graph,
    qwen_image21_comfy_workflow_definition,
)
from .workflow import WorkflowRegistry, canonical_json, definition_semantic_payload


def _same(a: Any, b: Any) -> bool:
    return canonical_json(a) == canonical_json(b)


def _digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def is_qwen_image21_comfy_verification_related(item: Mapping[str, Any]) -> bool:
    """Qwen の識別子を残した改変を汎用 gate に流さない。"""
    semantic = item.get("studio_definition")
    if not isinstance(semantic, Mapping):
        semantic = {}
    for graph in (semantic.get("graph_template"), item.get("compiled_graph")):
        if isinstance(graph, Mapping):
            for node in graph.values():
                if isinstance(node, Mapping) and node.get("class_type") == "TextEncodeQwenImage21":
                    return True
    name = semantic.get("name")
    if isinstance(name, str) and name.startswith("Generation Studio qwen21-comfy-"):
        return True
    # placeholder は他 family と共有しない。
    try:
        return "__studio_qwen_image21_" in canonical_json(semantic)
    except (TypeError, ValueError):
        return False


def _identity(item: Mapping[str, Any]) -> tuple[Any, str]:
    if item.get("immutable") is not True:
        raise ValueError("Qwen definition must be immutable")
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        for operation in ("t2i", "image_edit"):
            definition = qwen_image21_comfy_workflow_definition(profile, operation)
            semantic = definition_semantic_payload(definition)
            graph = WorkflowRegistry._compile(definition, server_values={})
            if (
                _same(item.get("studio_definition"), semantic)
                and _same(item.get("compiled_graph"), graph)
                and item.get("definition_hash") == _digest(semantic)
                and item.get("compiled_graph_hash") == _digest(graph)
            ):
                return profile, operation
    raise ValueError("invalid Qwen definition")


async def verify_qwen_image21_comfy_history(
    item: Mapping[str, Any], history: Mapping[str, Any], adapter: Any, capabilities: Any
) -> None:
    """正式 binder と runtime attestation で履歴を検証する。receipt は返さない。"""
    profile, operation = _identity(item)
    status = history.get("status")
    if (
        not isinstance(status, Mapping)
        or status.get("completed") is not True
        or status.get("status_str") != "success"
    ):
        raise ValueError("invalid Qwen history status")
    prompt = history.get("prompt")
    if isinstance(prompt, (list, tuple)) and len(prompt) >= 3:
        prompt = prompt[2]
    graph = history.get("prompt_graph", prompt)
    if not isinstance(graph, Mapping) or _history_provider_graph_hash(history) != history.get(
        "provider_graph_hash"
    ):
        raise ValueError("invalid Qwen history graph")
    if isinstance(prompt, Mapping) and not _same(prompt, graph):
        raise ValueError("conflicting Qwen history graphs")
    receipt = await verify_qwen_image21_comfy_adapter_runtime(
        adapter, capabilities, profile=profile
    )
    if (
        not isinstance(receipt, Mapping)
        or receipt.get("ready") is not True
        or receipt.get("runtime_roots_attested") is not True
    ):
        raise ValueError("Qwen runtime attestation failed")
    bindings = item["studio_definition"]["runtime_bindings"]
    keys = (
        "positive_prompt",
        "negative_prompt",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
    )
    if operation == "t2i":
        keys += ("width", "height")
    if profile.has_lora:
        keys += ("lora_strength",)
    settings = {
        key: graph[bindings[key]["node_id"]]["inputs"][bindings[key]["input"]] for key in keys
    }
    names = []
    for index in range(10):
        node = graph.get(str(100 + index))
        if node is None:
            continue
        if (
            index != len(names)
            or not isinstance(node, Mapping)
            or node.get("class_type") != "LoadImage"
        ):
            raise ValueError("invalid Qwen references")
        names.append(node["inputs"]["image"])
    selection = {
        "engine_id": profile.engine_id,
        "family_id": profile.family_id,
        "model_id": profile.model_id,
        "selection_id": profile.image_model_selection_id,
        "operation": operation,
    }
    # 寸法は graph に存在しない。1024 の仮値は binder の graph 等価性確認専用。
    rebuilt = bind_qwen_image21_comfy_graph(
        item["compiled_graph"],
        selection=selection,
        settings=settings,
        capabilities=capabilities,
        runtime_bindings=bindings,
        reference_image_names=names,
        reference_dimensions={"width": 1024, "height": 1024} if operation == "image_edit" else None,
    )
    if not _same(graph, rebuilt):
        raise ValueError("invalid Qwen bound graph")
