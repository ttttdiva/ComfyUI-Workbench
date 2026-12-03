"""未接続の H3 動画 VAE 選択契約。graph 全体の検証は呼出側が行う。"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import re
from typing import Any

OFFICIAL = "official"
SEAMLESS_ANIME = "seamless_anime"
VIDEO_VAE_FILES = {
    OFFICIAL: "minimax_h3_video_vae_fp16.safetensors",
    SEAMLESS_ANIME: "minimax_h3_video_vae_dully_seamless_v1_int8convrot.safetensors",
}
_AUDIO_FILE = "minimax_h3_audio_vae_fp32.safetensors"


def video_vae_filename(selection: object = None) -> str:
    """省略時は公式。任意のファイル名や未知 ID を受け付けない。"""
    if selection is None:
        selection = OFFICIAL
    if not isinstance(selection, str) or selection not in VIDEO_VAE_FILES:
        raise ValueError("unknown H3 video VAE selection")
    return VIDEO_VAE_FILES[selection]


def video_vae_recognized(capabilities: Any, selection: object = None) -> bool:
    """サーバーが取得した enum の完全一致のみ確認。ロード可否は意味しない。"""
    filename = video_vae_filename(selection)
    enums = getattr(capabilities, "node_input_enums", None)
    if not getattr(capabilities, "available", False) or not isinstance(enums, Mapping):
        return False
    loader = enums.get("VAELoader")
    values = loader.get("vae_name") if isinstance(loader, Mapping) else None
    return isinstance(values, (tuple, list)) and filename in values


def _video_node(graph: Mapping[str, Any], family: str, expected: str) -> str:
    if family not in ("native", "pika", "relay") or not isinstance(graph, Mapping):
        raise ValueError("unknown H3 graph family")
    nodes = [(key, node) for key, node in graph.items() if isinstance(key, str) and isinstance(node, Mapping)]
    def of_type(*classes: str) -> list[tuple[str, Any]]:
        return [(key, node) for key, node in nodes if node.get("class_type") in classes]
    conditioning = of_type("MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo")
    decodes = of_type("VAEDecode")
    audio = of_type("VAEDecodeAudio")
    if len(conditioning) != 1 or not decodes or len(audio) != 1:
        raise ValueError("invalid H3 VAE topology")
    def edge(node: Any) -> list[Any]:
        inputs = node.get("inputs")
        value = inputs.get("vae") if isinstance(inputs, Mapping) else None
        if not isinstance(value, list) or len(value) != 2 or not isinstance(value[0], str) or type(value[1]) is not int or value[1] != 0:
            raise ValueError("invalid H3 VAE edge")
        return value
    video_edge = edge(conditioning[0][1])
    if any(edge(node) != video_edge for _, node in decodes):
        raise ValueError("inconsistent video VAE edges")
    audio_edge = edge(audio[0][1])
    conditioning_inputs = conditioning[0][1]["inputs"]
    if "audio_vae" in conditioning_inputs:
        if edge({"inputs": {"vae": conditioning_inputs["audio_vae"]}}) != audio_edge:
            raise ValueError("inconsistent audio VAE edges")
    if audio_edge == video_edge or (family in ("pika", "relay") and (video_edge[0] != "4" or audio_edge[0] != "5")):
        raise ValueError("invalid video or audio VAE target")
    for node_id, filename in ((video_edge[0], expected), (audio_edge[0], _AUDIO_FILE)):
        node = graph.get(node_id)
        inputs = node.get("inputs") if isinstance(node, Mapping) else None
        if not isinstance(node, Mapping) or node.get("class_type") != "VAELoader" or not isinstance(inputs, Mapping) or inputs.get("vae_name") != filename:
            raise ValueError("invalid H3 VAE loader")
    return video_edge[0]


def bind_video_vae(graph: Mapping[str, Any], family: str, selection: object = None) -> dict[str, Any]:
    """検証済み公式 graph のコピーを変更。呼出側で固定 graph 検証が必須。"""
    filename = video_vae_filename(selection)
    node_id = _video_node(graph, family, VIDEO_VAE_FILES[OFFICIAL])
    result = deepcopy(dict(graph))
    result[node_id]["inputs"]["vae_name"] = filename
    return result


def normalize_video_vae_for_validation(graph: Mapping[str, Any], family: str, selection: object = None) -> dict[str, Any]:
    """選択に一致する動画 loader だけ公式へ戻し、既存固定検証へ渡す。"""
    filename = video_vae_filename(selection)
    node_id = _video_node(graph, family, filename)
    result = deepcopy(dict(graph))
    result[node_id]["inputs"]["vae_name"] = VIDEO_VAE_FILES[OFFICIAL]
    return result


def native_graph_hash(graph: Mapping[str, Any]) -> str:
    """Registry と同じ canonical JSON hash。"""
    return hashlib.sha256(json.dumps(graph, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_native_vae_variant(graph: Mapping[str, Any], official_graph: Mapping[str, Any], *,
                                official_graph_hash: str, mode: str, video_vae_id: str) -> None:
    """信頼済み公式 Registry row に対して動画 VAE 以外の変更を拒否する。

    呼出側は公式 row を同一 scope から取得し immutable・verified と hash を
    検証しなければならない。引数の hash 単独では信頼の根拠にならない。
    """
    from .h3_execution import validate_h3_native_graph, validate_native_h3_graph_contract

    video_vae_filename(video_vae_id)
    if not isinstance(official_graph_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", official_graph_hash):
        raise ValueError("invalid official native graph hash")
    if native_graph_hash(official_graph) != official_graph_hash:
        raise ValueError("official native graph hash mismatch")
    if validate_native_h3_graph_contract(official_graph) or validate_h3_native_graph(official_graph, mode=mode):
        raise ValueError("invalid official native graph or mode")
    normalized = normalize_video_vae_for_validation(graph, "native", video_vae_id)
    if normalized != official_graph:
        raise ValueError("native VAE variant differs from official graph")


def build_native_vae_variant(official_graph: Mapping[str, Any], *, official_graph_hash: str,
                             mode: str, video_vae_id: str = OFFICIAL) -> dict[str, Any]:
    """公式 immutable graph から動画 loader のみを置換する。"""
    result = bind_video_vae(official_graph, "native", video_vae_id)
    validate_native_vae_variant(result, official_graph, official_graph_hash=official_graph_hash,
                                mode=mode, video_vae_id=video_vae_id)
    return result


def validate_native_reference_image_history(bound: Mapping[str, Any], source: Mapping[str, Any]) -> None:
    """通常のComfy APIで投入した画像参照を既存native binder契約に照合する。"""
    candidate = deepcopy(dict(bound))
    targets = [key for key, node in source.items() if isinstance(node, Mapping)
               and node.get("class_type") == "MiniMaxH3ReferenceToVideo"]
    if len(targets) != 1:
        raise ValueError("ambiguous native reference conditioning")
    inputs = candidate.get(targets[0], {}).get("inputs", {})
    edge = inputs.get("ref_images.ref_image_0")
    if not isinstance(edge, list) or len(edge) != 2 or edge[1] != 0 or not isinstance(edge[0], str):
        raise ValueError("invalid reference image edge")
    old_id, canonical_id = edge[0], "__studio_h3_load_ref_image_0"
    if old_id in source or (canonical_id in candidate and old_id != canonical_id):
        raise ValueError("reference image loader collision")
    loader = candidate.pop(old_id, None)
    if loader is None:
        raise ValueError("reference image loader is missing")
    candidate[canonical_id] = loader
    inputs["ref_images.ref_image_0"] = [canonical_id, 0]
    validate_bound_native_vae_variant(candidate, source, mode="RF2VA", video_vae_id=OFFICIAL,
                                      proven_roles=["reference_picture"])


def validate_bound_native_vae_variant(bound: Mapping[str, Any], source: Mapping[str, Any], *,
                                      mode: str, video_vae_id: str, proven_roles: Any,
                                      expected_unet_name: str | None = None) -> None:
    """native binder の限定された変更を検証後に戻し、他の全 node/edge を比較する。

    source は別途、検証済み公式 Registry row と比較すること。upscale や
    LoRA による graph 変換はこの proof の対象外として拒否する。
    """
    from .h3_execution import normalize_h3_canvas, validate_h3_native_graph, validate_native_h3_graph_contract

    if mode not in {"T2VA", "I2VA", "L2VA", "FL2VA", "RF2VA"}:
        raise ValueError("unsupported native proof mode")
    if (not isinstance(proven_roles, (list, tuple, set)) or any(not isinstance(role, str) for role in proven_roles)
            or len(set(proven_roles)) != len(proven_roles)):
        raise ValueError("invalid native proven roles")
    actual_roles: set[str] = set()
    if validate_native_h3_graph_contract(source) or validate_h3_native_graph(source, mode=mode):
        raise ValueError("invalid native source graph")
    _video_node(source, "native", video_vae_filename(video_vae_id))
    candidate = deepcopy(dict(bound))
    _video_node(candidate, "native", video_vae_filename(video_vae_id))
    if expected_unet_name is not None:
        if not isinstance(expected_unet_name, str) or not expected_unet_name:
            raise ValueError("invalid trusted native model")
        unets = [key for key, node in source.items() if isinstance(node, Mapping) and node.get("class_type") == "UNETLoader"]
        if len(unets) != 1:
            raise ValueError("ambiguous native model loader")
        node = candidate.get(unets[0])
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), dict) or node.get("class_type") != "UNETLoader" or node["inputs"].get("unet_name") != expected_unet_name:
            raise ValueError("native model differs from trusted selection")
        node["inputs"]["unet_name"] = source[unets[0]]["inputs"]["unet_name"]
    conditioning_class = "MiniMaxH3ReferenceToVideo" if mode == "RF2VA" else "MiniMaxH3ImageToVideo"
    target_id = next(k for k, v in source.items() if v.get("class_type") == conditioning_class)
    source_inputs = source[target_id]["inputs"]
    target = candidate.get(target_id)
    if not isinstance(target, Mapping) or not isinstance(target.get("inputs"), dict):
        raise ValueError("missing native conditioning")
    inputs = target["inputs"]
    width, height, length = (inputs.get(k) for k in ("width", "height", "length"))
    if (not isinstance(inputs.get("prompt"), str) or not inputs["prompt"].strip()
            or any(type(x) is not int for x in (width, height, length))
            or width <= 0 or height <= 0 or normalize_h3_canvas(width, height) != (width, height)
            or length < 5 or length % 17 != 5):
        raise ValueError("invalid native runtime dimensions or prompt")
    for key in ("prompt", "width", "height", "length"):
        inputs[key] = source_inputs[key]

    def consume_loader(edge: Any, prefix: str, cls: str, input_name: str) -> None:
        node_id = "__studio_h3_load_" + prefix
        if node_id in source or edge != [node_id, 0]:
            raise ValueError("invalid native media edge")
        node = candidate.pop(node_id, None)
        if not isinstance(node, Mapping) or set(node) != {"class_type", "inputs"} or node.get("class_type") != cls:
            raise ValueError("invalid native media loader")
        values = node.get("inputs")
        name = values.get(input_name) if isinstance(values, Mapping) else None
        if (not isinstance(values, Mapping) or set(values) != {input_name}
                or not isinstance(name, str) or not name or ".." in name or "\\" in name or name.startswith("/")):
            raise ValueError("invalid staged media name")

    if mode != "RF2VA":
        roles = {"T2VA": (), "I2VA": ("first_frame",), "L2VA": ("last_frame",), "FL2VA": ("first_frame", "last_frame")}[mode]
        for role in ("first_frame", "last_frame"):
            if role not in source_inputs:
                continue
            edge = source_inputs[role]
            if role not in roles:
                # An unselected but pre-wired role would silently condition the run.
                raise ValueError("native frame source has an unselected pre-bound input")
            if (not isinstance(edge, list) or len(edge) != 2 or edge[1] != 0
                    or not isinstance(edge[0], str) or edge[0] not in source
                    or source[edge[0]].get("class_type") != "LoadImage"):
                raise ValueError("invalid native source frame edge")
        for role in roles:
            consume_loader(inputs.pop(role, None), role, "LoadImage", "image")
            if role in source_inputs:
                inputs[role] = deepcopy(source_inputs[role])
            actual_roles.add(role)
    else:
        groups = ("ref_images.", "ref_videos.", "ref_video_audios.", "ref_audios.")
        reference_keys = set(inputs)
        # Restrict proof to explicit picture/audio/video edges created by binder.
        for key in list(inputs):
            if not key.startswith(groups):
                continue
            match = re.fullmatch(r"(ref_images\.ref_image_|ref_audios\.ref_audio_|ref_videos\.ref_video_|ref_video_audios\.ref_video_audio_)([0-9]+)", key)
            if not match:
                raise ValueError("invalid native reference slot")
            group, index = match.groups()
            edge = inputs.pop(key)
            if group == "ref_images.ref_image_":
                consume_loader(edge, "ref_image_" + index, "LoadImage", "image")
                actual_roles.add("reference_picture")
            elif group == "ref_audios.ref_audio_":
                consume_loader(edge, "ref_audio_" + index, "LoadAudio", "audio")
                actual_roles.add("reference_audio")
            elif group == "ref_videos.ref_video_":
                actual_roles.add("reference_video")
                components = "__studio_h3_load_ref_video_" + index + "_components"
                if components in source or edge != [components, 0]:
                    raise ValueError("invalid native reference video edge")
                node = candidate.pop(components, None)
                loader = "__studio_h3_load_ref_video_" + index + "_video"
                if node != {"class_type": "GetVideoComponents", "inputs": {"video": [loader, 0]}}:
                    raise ValueError("invalid native video components")
                consume_loader([loader, 0], "ref_video_" + index + "_video", "LoadVideo", "file")
            elif edge != ["__studio_h3_load_ref_video_" + index + "_components", 1] or "ref_videos.ref_video_" + index not in reference_keys:
                raise ValueError("invalid native reference audio edge")
        for key, value in source_inputs.items():
            if key.startswith(groups):
                inputs[key] = value
    if set(proven_roles) != actual_roles or (mode == "RF2VA" and not actual_roles):
        raise ValueError("native runtime roles differ from proven roles")

    noise = [k for k, v in source.items() if v.get("class_type") == "RandomNoise"]
    if len(noise) != 1:
        raise ValueError("ambiguous native seed")
    seed = candidate[noise[0]]["inputs"].get("noise_seed")
    if type(seed) is not int or not 0 <= seed <= 0xffffffffffffffff:
        raise ValueError("invalid native seed")
    candidate[noise[0]]["inputs"]["noise_seed"] = source[noise[0]]["inputs"]["noise_seed"]
    schedulers = [k for k, v in source.items() if v.get("class_type") == "BasicScheduler"]
    if len(schedulers) != 1:
        raise ValueError("ambiguous native scheduler")
    scheduler = candidate[schedulers[0]]["inputs"]
    denoise = scheduler.get("denoise")
    if isinstance(denoise, bool) or not isinstance(denoise, (int, float)) or denoise != 1.0:
        raise ValueError("invalid native denoise")
    scheduler["denoise"] = source[schedulers[0]]["inputs"]["denoise"]
    outputs = [k for k, v in source.items() if v.get("class_type") == "DaSiWa_EnhancedVideoCombine"]
    if len(outputs) != 1:
        raise ValueError("ambiguous native output")
    output = candidate[outputs[0]]["inputs"]
    original_output = source[outputs[0]]["inputs"]
    for key, allowed in (("frame_rate", (24, original_output.get("frame_rate"))), ("codec", ("H.264", original_output.get("codec"))), ("audio_codec", ("AAC", original_output.get("audio_codec")))):
        if output.get(key) not in allowed:
            raise ValueError("invalid native output setting")
        if key in original_output:
            output[key] = original_output[key]
        else:
            output.pop(key, None)
    if "audio" in output and output["audio"] != original_output.get("audio"):
        raise ValueError("invalid native audio output edge")
    if "audio" in original_output:
        output["audio"] = original_output["audio"]
    if candidate != source:
        raise ValueError("bound native graph differs outside permitted bindings")


async def resolve_official_native_source(session: Any, scope: Any, *, workflow_version_id: str,
                                         render_profile_id: str, expected_hash: str) -> Any:
    """同一 scope の検証済み公式 Registry row を再解決する。"""
    from sqlalchemy import select
    from .models import RenderProfileRecord, WorkflowCapability, WorkflowVersion
    from .workflow import _assert_immutable_hashes

    workflow = await session.scalar(select(WorkflowVersion).where(
        WorkflowVersion.id == workflow_version_id,
        WorkflowVersion.workspace_id == scope.workspace_id,
        WorkflowVersion.project_id == scope.project_id))
    render = await session.scalar(select(RenderProfileRecord).where(
        RenderProfileRecord.id == render_profile_id,
        RenderProfileRecord.workspace_id == scope.workspace_id,
        RenderProfileRecord.project_id == scope.project_id))
    smoke = await session.scalar(select(WorkflowCapability).where(
        WorkflowCapability.workflow_version_id == workflow_version_id,
        WorkflowCapability.capability == "runtime_smoke"))
    if (workflow is None or workflow.immutable is not True or render is None
            or render.workflow_version_id != workflow_version_id
            or render.enabled is not True or render.verification != "verified"
            or smoke is None or smoke.available is not True
            or not isinstance(smoke.evidence_json, Mapping)
            or smoke.evidence_json.get("status") != "verified"
            or workflow.compiled_graph_hash != expected_hash):
        raise ValueError("native official source is not a verified immutable Registry profile")
    _assert_immutable_hashes(workflow)
    evidence = smoke.evidence_json
    if not (evidence.get("source_hash") == expected_hash and evidence.get("compiled_graph_hash") == expected_hash):
        if any(key in evidence and evidence[key] != expected_hash for key in ("source_hash", "compiled_graph_hash")):
            raise ValueError("native official source evidence hash mismatch")
        # 既存 FL2VA operator は source_hash ではなく厳格 DTO を両 row に保存する。
        from .core import _workflow_selector_id
        from .video_mode_evidence import verify_fl2va_registry_evidence

        strict = evidence.get("video_mode_evidence")
        render_evidence = getattr(render, "evidence_json", None)
        selector_id = _workflow_selector_id(workflow_version_id, render_profile_id)
        if (evidence.get("source") != "fl2va_operator_runtime" or evidence.get("verified_video_modes") != ["FL2VA"]
                or not isinstance(strict, Mapping) or not isinstance(render_evidence, Mapping)
                or render_evidence.get("source") != "fl2va_operator_runtime"
                or render_evidence.get("video_mode_evidence") != strict
                or render_evidence.get("compiled_graph_hash") != expected_hash
                or render_evidence.get("selector_id") != selector_id):
            raise ValueError("native FL2VA Registry evidence does not match profile")
        graph = workflow.compiled_graph_json
        classes = {"UNETLoader", "MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"}
        pins = [f"{key}|{node['class_type']}|{native_graph_hash({key: node})}"
                for key, node in sorted(graph.items(), key=lambda item: (len(str(item[0])), str(item[0])))
                if isinstance(node, Mapping) and node.get("class_type") in classes]
        unets = [node for node in graph.values() if isinstance(node, Mapping) and node.get("class_type") == "UNETLoader"]
        if len(pins) != 3 or len(unets) != 1:
            raise ValueError("invalid native FL2VA graph pins")
        model = unets[0].get("inputs", {}).get("unet_name")
        if model != strict.get("model_filename") or render_evidence.get("model_id") != strict.get("model_id"):
            raise ValueError("native FL2VA model pin mismatch")
        try:
            verify_fl2va_registry_evidence(selector={**strict, "selector_id": selector_id,
                "workflow_version_id": workflow_version_id, "compiled_graph_hash": expected_hash,
                "node_pins": pins, "verified": True},
                workflow_version={"id": workflow_version_id, "immutable": True, "compiled_graph_hash": expected_hash}, evidence=strict)
        except (ValueError, TypeError) as exc:
            raise ValueError("invalid native FL2VA Registry evidence") from exc
    bindings = workflow.studio_definition_json.get("runtime_bindings") or {}
    if (not isinstance(bindings, Mapping) or bindings.get("video_vae_id", OFFICIAL) != OFFICIAL
            or "pika_h3_mode" in bindings or "candidate_recipe_id" in bindings
            or "native_h3_official_workflow_version_id" in bindings):
        raise ValueError("native source is not the official VAE variant")
    return workflow
