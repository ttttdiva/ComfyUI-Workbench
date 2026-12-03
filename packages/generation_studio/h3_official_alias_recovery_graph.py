"""Quarantined official alias history の限定的な FPS 差検証。"""

from __future__ import annotations

import copy
import math
import re
from collections.abc import Mapping
from typing import Any
from uuid import UUID

from .comfy import _history_provider_graph_hash
from .h3_video_vae import native_graph_hash


def validate_alias_recovery_history(
    history: Mapping[str, Any], *, prompt_id: str, fenced_graph_hash: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """検証済み graph と差分証拠を返す。入力 history は変更しない。"""
    try:
        valid_id = isinstance(prompt_id, str) and str(UUID(prompt_id)) == prompt_id
    except (ValueError, AttributeError):
        valid_id = False
    if not valid_id or not isinstance(fenced_graph_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", fenced_graph_hash):
        raise ValueError("invalid recovery prompt UUID or fenced hash")
    if not isinstance(history, Mapping):
        raise ValueError("invalid recovery history")  # noqa: TRY004
    status = history.get("status")
    prompt = history.get("prompt")
    if (not isinstance(status, Mapping) or status.get("completed") is not True
            or status.get("status_str") != "success" or not isinstance(prompt, (list, tuple))
            or len(prompt) < 3 or prompt[1] != prompt_id or not isinstance(prompt[2], Mapping)):
        raise ValueError("recovery history status, prompt UUID or graph mismatch")
    provider_hash = _history_provider_graph_hash(history)
    if not provider_hash or history.get("provider_graph_hash") != provider_hash:
        raise ValueError("recovery provider graph hash mismatch")
    graph = copy.deepcopy(dict(prompt[2]))
    outputs = [(key, node) for key, node in graph.items()
               if isinstance(node, Mapping) and node.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
    if len(outputs) != 1:
        raise ValueError("recovery requires exactly one video combine node")
    node_id, node = outputs[0]
    inputs = node.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("invalid recovery video inputs")  # noqa: TRY004
    fps = inputs.get("frame_rate")
    if type(fps) is not float or not math.isfinite(fps) or fps != 24.0:
        raise ValueError("invalid recovery float FPS")
    inputs["frame_rate"] = int(fps)
    if native_graph_hash(graph) != fenced_graph_hash or provider_hash == fenced_graph_hash:
        raise ValueError("recovery reconstructed graph does not match fenced hash")
    return graph, {
        "kind": "official_alias_integer_fps_history_recovery_v1",
        "prompt_id": prompt_id,
        "node_id": node_id,
        "field": "inputs.frame_rate",
        "fps": int(fps),
        "fenced_graph_hash": fenced_graph_hash,
        "provider_graph_hash": provider_hash,
    }
