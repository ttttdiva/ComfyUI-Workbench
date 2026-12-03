"""公式Klein 4定義に限定したRegistry用の合成可能な履歴再構築検証。"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any


def verify_flux3_klein_history(
    item: Mapping[str, Any], history: Mapping[str, Any], capabilities: Any,
) -> bool:
    """公式定義だけを正規binderで全再構築する。非候補は汎用検証へ戻す。

    初回proofはregion suffixなしを要求する。Assetの存在・出所の証明や
    通常実行の許可をここで代替せず、外側の成功履歴・出力bytes検証も維持する。
    """
    from .comfy import _history_provider_graph_hash
    from .flux3_klein_profiles import (
        FLUX3_KLEIN_ENGINE_ID,
        FLUX3_KLEIN_FAMILY_ID,
        FLUX3_KLEIN_PROFILES,
    )
    from .flux3_klein_workflows import (
        bind_flux3_klein_image_graph,
        builtin_flux3_klein_workflow_definition,
    )
    from .workflow import canonical_json, definition_semantic_payload

    def same(left: Any, right: Any) -> bool:
        return canonical_json(left) == canonical_json(right)

    def digest(value: Any) -> str:
        return hashlib.sha256(canonical_json(value).encode()).hexdigest()

    semantic = item.get("studio_definition")
    selected = None
    for profile in FLUX3_KLEIN_PROFILES:
        for mode in ("t2i", "image_edit"):
            definition = builtin_flux3_klein_workflow_definition(variant=profile.variant, mode=mode)
            expected = definition_semantic_payload(definition)
            if same(semantic, expected):
                selected = profile, mode, definition
                break
        if selected:
            break
    if selected is None:
        return False
    profile, mode, definition = selected
    if (not same(item.get("compiled_graph"), definition.graph_template)
            or item.get("definition_hash") != digest(definition_semantic_payload(definition))
            or item.get("compiled_graph_hash") != digest(definition.graph_template)):
        raise ValueError("Klein immutable source or hashes differ")
    status = history.get("status")
    if (not isinstance(status, Mapping) or status.get("completed") is not True
            or status.get("status_str") != "success"
            or not _history_provider_graph_hash(history)
            or _history_provider_graph_hash(history) != history.get("provider_graph_hash")):
        raise ValueError("Klein successful provider history is required")
    prompt = history.get("prompt")
    bound = prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else prompt
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping):
        raise TypeError("Klein provider graph is missing")
    settings = {}
    for key, location in definition.runtime_bindings.items():
        if key in {"unet_name", "clip_name", "vae_name", "upsampler_name"}:
            continue
        settings[key] = bound[location["node_id"]]["inputs"][location["input"]]
    # モデル値はhistoryから選ばず、公式profileとlive enumから再解決する。
    selection = {
        "engine_id": FLUX3_KLEIN_ENGINE_ID, "family_id": FLUX3_KLEIN_FAMILY_ID,
        "model_id": profile.model_id, "image_model_selection_id": profile.selection_id,
        "workflow_binding": {"workflow": "builtin_flux3_klein", "variant": profile.variant,
                             "mode": mode},
    }
    names = []
    if mode == "image_edit":
        for index in range(10):
            node = bound.get(str(18 + index))
            if node is None:
                break
            if not isinstance(node, Mapping) or node.get("class_type") != "LoadImage":
                raise ValueError("Klein reference node is invalid")
            names.append(node["inputs"]["image"])
    reconstructed = bind_flux3_klein_image_graph(
        definition.graph_template, selection=selection, settings=settings,
        capabilities=capabilities, runtime_bindings=definition.runtime_bindings,
        variant=profile.variant, mode=mode, reference_image_names=names,
    )
    # 二重prompt/seed、固定命令、switchの型、参照edge、出力先も全て照合する。
    if not same(reconstructed, bound):
        raise ValueError("Klein provider graph differs from the complete binder graph")
    return True
