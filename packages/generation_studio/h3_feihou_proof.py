"""FeiHou の固定 smoke graph と実 Comfy history の結合。"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import json
from typing import Any

from .comfy import _history_provider_graph_hash


def feihou_normalized_graph_hash(graph: Mapping[str, Any]) -> str:
    """Comfy が FLOAT socket に行う整数から浮動小数への変換のみを再現する。"""
    normalized = copy.deepcopy(graph)
    setup = normalized.get("setup")
    if not isinstance(setup, Mapping) or setup.get("class_type") != "FeiHouEasyH3Setup":
        raise ValueError("FeiHou setup missing")
    inputs = setup.get("inputs")
    if not isinstance(inputs, dict):
        raise ValueError("FeiHou setup inputs missing")
    for key in ("fps", "seconds"):
        value = inputs.get(key)
        if type(value) is int:
            inputs[key] = float(value)
        elif type(value) is not float:
            raise ValueError("FeiHou FLOAT input invalid")
    return hashlib.sha256(json.dumps(normalized, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_feihou_history(item: Mapping[str, Any], history: Mapping[str, Any], schema_hash: str) -> None:
    """固定候補だけを受け付け、provider が返した graph 自体を再検証する。"""
    semantic = item.get("studio_definition")
    if not isinstance(semantic, Mapping):
        raise ValueError("FeiHou definition missing")  # noqa: TRY004 - Invalid Registry evidence.
    bindings = semantic.get("runtime_bindings")
    if not isinstance(bindings, Mapping) or set(bindings) != {"feihou"}:
        raise ValueError("FeiHou bindings invalid")
    pin = bindings["feihou"]
    keys = {"model_name", "text_encoder_name", "video_vae_name", "audio_vae_name", "latent_upscaler_name", "object_info_hash"}
    if not isinstance(pin, Mapping) or set(pin) != keys or pin["object_info_hash"] != schema_hash:
        raise ValueError("FeiHou schema differs from immutable definition")
    graph = item.get("compiled_graph")
    status = history.get("status")
    if (not isinstance(graph, Mapping) or graph != semantic.get("graph_template")
            or not isinstance(status, Mapping) or status.get("completed") is not True
            or status.get("status_str") != "success"):
        raise ValueError("FeiHou history is not a successful fixed graph")
    expected = item.get("compiled_graph_hash")
    actual = history.get("provider_graph_hash")
    if (actual not in {expected, feihou_normalized_graph_hash(graph)}
            or _history_provider_graph_hash(history) != actual):
        raise ValueError("FeiHou history graph differs from immutable graph")
    output = graph.get("output")
    if not isinstance(output, Mapping) or output.get("class_type") != "SaveVideo":
        raise ValueError("FeiHou final video output missing")
