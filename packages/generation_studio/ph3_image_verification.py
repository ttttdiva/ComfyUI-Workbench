"""P-H3 Image の Registry 用、履歴 graph の限定的な再構築検証。

このモジュールは Asset の存在や出所を証明しない。binder に渡す ID は
純粋な graph 再構築のための検証用トークンであり、保存・返却しない。
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any


def _json(value: Any) -> str:
    from .workflow import canonical_json
    return canonical_json(value)


def _digest(value: Any) -> str:
    return hashlib.sha256(_json(value).encode("utf-8")).hexdigest()


def _same(a: Any, b: Any) -> bool:
    # Python の True == 1 や 1 == 1.0 を graph 同一視に使わない。
    return _json(a) == _json(b)


def is_ph3_image_verification_related(item: Mapping[str, Any]) -> bool:
    """片側だけを改変した候補を汎用検証へ流さず、専用検証で拒否する。"""
    from .ph3_image_workflows import PH3_IMAGE_BINDINGS, build_ph3_image_graph

    try:
        semantic = item.get("studio_definition")
        if not isinstance(semantic, Mapping):
            return False
        graph = build_ph3_image_graph()
        return (_same(semantic.get("graph_template"), graph)
                or _same(item.get("compiled_graph"), graph)
                or _same(semantic.get("runtime_bindings"), PH3_IMAGE_BINDINGS))
    except (TypeError, ValueError, KeyError, AttributeError):
        return False


def is_ph3_image_verification_candidate(item: Mapping[str, Any]) -> bool:
    """サーバー定義の全 semantic identity と両ハッシュが一致する場合だけ選ぶ。"""
    from .ph3_image_workflows import build_ph3_image_graph, ph3_image_workflow_definition
    from .workflow import definition_semantic_payload

    try:
        definition = ph3_image_workflow_definition()
        expected = definition_semantic_payload(definition)
        semantic = item.get("studio_definition")
        graph = build_ph3_image_graph()
        return (
            isinstance(semantic, Mapping)
            and _same(semantic, expected)
            and _same(semantic.get("graph_template"), graph)
            and _same(item.get("compiled_graph"), graph)
            and item.get("definition_hash") == _digest(expected)
            and item.get("compiled_graph_hash") == _digest(graph)
        )
    except (TypeError, ValueError, KeyError, AttributeError):
        return False


def verify_ph3_image_history(item: Mapping[str, Any], history: Mapping[str, Any], capabilities: Any) -> None:
    """成功した履歴・live input 契約・完全 binder graph を照合する。

    例外は Registry 境界で DomainError に変換する。証拠は外へ返さない。
    """
    from .comfy import _history_provider_graph_hash
    from .ph3_image_profiles import (
        PH3_IMAGE_ASSETS, PH3_IMAGE_DEFAULTS, PH3_IMAGE_ENGINE_ID,
        PH3_IMAGE_FAMILY_ID, PH3_IMAGE_MAX_INPUTS, PH3_IMAGE_MODEL_ID,
        PH3_IMAGE_SELECTION_ID, live_ph3_image_asset, ph3_image_missing_components,
    )
    from .ph3_image_workflows import PH3_IMAGE_BINDINGS, bind_ph3_image_graph, build_ph3_image_graph
    from .workflow import _is_safe_relative_model_enum

    if not is_ph3_image_verification_candidate(item):
        raise ValueError("P-H3 source definition or hashes differ")
    if not isinstance(history, Mapping):
        raise ValueError("P-H3 history is invalid")
    status = history.get("status")
    if (not isinstance(status, Mapping) or status.get("completed") is not True
            or status.get("status_str") != "success"):
        raise ValueError("P-H3 history is not successful")
    actual_hash = _history_provider_graph_hash(history)
    if not actual_hash or actual_hash != history.get("provider_graph_hash"):
        raise ValueError("P-H3 provider graph hash differs")
    prompt = history.get("prompt")
    bound = prompt[2] if isinstance(prompt, (list, tuple)) and len(prompt) >= 3 else prompt
    if not isinstance(bound, Mapping):
        bound = history.get("prompt_graph")
    if not isinstance(bound, Mapping):
        raise ValueError("P-H3 provider graph is missing")
    if ph3_image_missing_components(capabilities):
        raise ValueError("P-H3 live node input contract is incomplete")
    # 全 loader は曖昧さのない live enum に一致し、相対パスとして安全であること。
    for component in PH3_IMAGE_ASSETS:
        name = live_ph3_image_asset(capabilities, component)
        if not _is_safe_relative_model_enum(name):
            raise ValueError("P-H3 live model enum is invalid")

    # 値を採取する位置自体はサーバー所有 bindings から取得する。
    settings = {}
    for key in (*PH3_IMAGE_DEFAULTS, "positive_prompt"):
        location = PH3_IMAGE_BINDINGS[key]
        settings[key] = bound[location["node_id"]]["inputs"][location["input"]]

    names = []
    missing = False
    for i in range(PH3_IMAGE_MAX_INPUTS):
        node = bound.get(str(100 + 3 * i))
        if node is None:
            missing = True
            continue
        if missing or not isinstance(node, Mapping) or node.get("class_type") != "LoadImage":
            raise ValueError("P-H3 references are not contiguous ordered LoadImage nodes")
        names.append(node["inputs"]["image"])

    selection = {"engine_id": PH3_IMAGE_ENGINE_ID, "family_id": PH3_IMAGE_FAMILY_ID,
                 "model_id": PH3_IMAGE_MODEL_ID, "image_model_selection_id": PH3_IMAGE_SELECTION_ID,
                 "provider_model_id": live_ph3_image_asset(capabilities, "unet")}
    # 構文だけを満たす一時トークン。実 Asset ID として扱わない。
    synthetic_ids = [f"ast_verification_{i:08d}" for i in range(len(names))]
    reconstructed = bind_ph3_image_graph(
        build_ph3_image_graph(), selection=selection, settings=settings,
        capabilities=capabilities, runtime_bindings=PH3_IMAGE_BINDINGS,
        reference_image_names=names, reference_asset_ids=synthetic_ids,
    )
    if not _same(reconstructed, bound):
        raise ValueError("P-H3 provider graph differs from the complete binder graph")
    # template 外に binder が追加したノードも含め object_info の入力を確認する。
    def cap_value(name: str) -> Any:
        return capabilities.get(name, {}) if isinstance(capabilities, Mapping) else getattr(capabilities, name, {})
    schemas, enums = cap_value("node_inputs"), cap_value("node_input_enums")
    if not isinstance(schemas, Mapping) or not isinstance(enums, Mapping):
        raise ValueError("P-H3 live input schema is invalid")
    for node in reconstructed.values():
        kind, inputs = node["class_type"], node["inputs"]
        allowed = schemas.get(kind)
        if not isinstance(allowed, (list, tuple, set, frozenset)) or not set(inputs) <= set(allowed):
            raise ValueError("P-H3 live node input schema differs")
        node_enums = enums.get(kind, {})
        if not isinstance(node_enums, Mapping):
            raise ValueError("P-H3 live input enums are invalid")
        for field, value in inputs.items():
            options = node_enums.get(field)
            if not options or (kind == "LoadImage" and field == "image"):
                continue
            if isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in reconstructed and type(value[1]) is int:
                continue
            if not isinstance(options, (list, tuple, set, frozenset)) or not isinstance(value, str) or value not in options:
                raise ValueError("P-H3 live input enum differs")

