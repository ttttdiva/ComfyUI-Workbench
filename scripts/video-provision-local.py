"""ローカルVideo adapterのread-only preflightと明示受入後のprovision。

既定動作はdry-runである。source graph、live ComfyUIのobject_info/system_stats、
scoped assets probe、GPU受入receiptの全てが揃わない限り、DBには接続せず
``BLOCKED`` を返す。``--apply`` は明示的なreceiptを受けた時だけ、
WorkflowDefinitionInput/PostgresWorkflowRegistryでimmutable workflowを登録し、
Video profile/capabilityは同一scopeの既存selectorを保全して加法的に反映する。

このscriptはportable ComfyUIの本体・custom_nodes・modelsを変更しない。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_FILES = {
    "wad_local_truevision_i2v": REPO_ROOT / "workflows" / "wan_truevision_i2v_studio_api.json",
    "wad_local_ltx23_i2v": REPO_ROOT / "workflows" / "ltx23_i2v_studio_api.json",
    "wad_local_wan_s2v_lipsync": REPO_ROOT / "workflows" / "wan_s2v_lipsync_studio_api.json",
}
DEFAULT_CONFIG = REPO_ROOT / "runtime" / "generation-studio" / "config.json"
DEFAULT_RECEIPT = REPO_ROOT / "artifacts" / "runtime" / "video-local-provision.json"
_MODEL_INPUT = re.compile(r"(?:^|_)(?:model|ckpt|checkpoint|lora|vae|embedding|clip|unet|upscale|audio_encoder|text_encoder)(?:$|_)", re.IGNORECASE)
_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_LORA_STAGES = frozenset({"high", "low", "model"})


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _http_json(
    base_url: str,
    path: str,
    *,
    timeout: float = 10.0,
    bearer_token: str | None = None,
) -> tuple[int, Any]:
    url = urljoin(base_url.rstrip("/") + "/", path.lstrip("/"))
    headers = {"Accept": "application/json"}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            return int(response.status), json.loads(response.read().decode("utf-8"))
    except (OSError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"runtime HTTP probe failed: {type(exc).__name__}") from exc


def _scope_from_bootstrap_session(config: Mapping[str, Any], session: Mapping[str, Any], *, require_write: bool = False) -> Any:
    """Validate the server-issued scope before any database connection."""

    from generation_studio.domain import MembershipRole, ScopeContext

    required = ("principal_id", "session_id", "workspace_id", "project_id", "role")
    if any(not isinstance(session.get(key), str) or not str(session.get(key)).strip() for key in required):
        raise RuntimeError("bootstrap session scope is incomplete")
    expected_workspace = str(config.get("workspace_id") or "")
    expected_project = str(config.get("project_id") or "")
    if not expected_workspace or not expected_project:
        raise RuntimeError("runtime config target scope is incomplete")
    if str(session["workspace_id"]) != expected_workspace or str(session["project_id"]) != expected_project:
        raise RuntimeError("bootstrap session scope does not match the configured target workspace/project")
    try:
        role = MembershipRole(str(session["role"]))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("bootstrap session role is invalid") from exc
    if require_write and role not in {MembershipRole.OWNER, MembershipRole.ADMIN}:
        raise RuntimeError("bootstrap session role must be owner or admin for provision apply")
    try:
        return ScopeContext(
            principal_id=str(session["principal_id"]),
            session_id=str(session["session_id"]),
            workspace_id=expected_workspace,
            project_id=expected_project,
            role=role,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError("bootstrap session scope identifiers are invalid") from exc


def _bootstrap_session(base_url: str, config_path: Path, *, require_write: bool = False) -> tuple[str, Any]:
    """Issue a process-local token and return its server-owned scope."""

    config = _load_json(config_path)
    bootstrap_token = config.get("bootstrap_token") if isinstance(config, Mapping) else None
    if not isinstance(bootstrap_token, str) or not bootstrap_token:
        raise RuntimeError("bootstrap authentication is unavailable")
    url = urljoin(base_url.rstrip("/") + "/", "api/v1/auth/session")
    body = json.dumps(
        {
            "schema_version": "1.0",
            "grant_type": "bootstrap_token",
            "bootstrap_token": bootstrap_token,
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
            response_status = int(response.status)
    except (HTTPError, OSError, URLError, TimeoutError, UnicodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"bootstrap authentication failed: {type(exc).__name__}") from exc
    token = payload.get("access_token") if isinstance(payload, Mapping) else None
    if response_status != 201 or not isinstance(token, str) or not token:
        raise RuntimeError("bootstrap authentication did not issue a session")
    session = payload.get("session") if isinstance(payload, Mapping) else None
    if not isinstance(session, Mapping):
        raise RuntimeError("bootstrap authentication response has no session scope")  # noqa: TRY004 - operator boundary failure
    return token, _scope_from_bootstrap_session(config, session, require_write=require_write)


def _bootstrap_session_token(base_url: str, config_path: Path) -> str:
    """Backward-compatible token-only wrapper for authenticated asset probes."""

    token, _scope = _bootstrap_session(base_url, config_path)
    return token


def _safe_enum_filename(value: Any, *, field: str) -> str:
    """Validate one exact relative Comfy enum without accepting a path/secret."""

    if not isinstance(value, str) or not value.strip() or len(value) > 256 or "\x00" in value:
        raise ValueError(f"{field} must be a non-empty exact enum filename")
    value = value.strip()
    if value.startswith(("/", "\\")) or re.fullmatch(r"[A-Za-z]:.*", value):
        raise ValueError(f"{field} must be a safe relative enum filename")
    canonical = value.replace("\\", "/")
    if any(part in {"", ".", ".."} for part in canonical.split("/")):
        raise ValueError(f"{field} must be a safe relative enum filename")
    return value


def _mapping_filename(raw: Any, *, field: str) -> str:
    if isinstance(raw, Mapping):
        raw = raw.get("filename", raw.get("value", raw.get("enum")))
    return _safe_enum_filename(raw, field=field)


def _resolve_graph_model_selectors(graph: Mapping[str, Any], model_mapping: Mapping[str, str] | None) -> dict[str, Any]:
    if model_mapping is None:
        return json.loads(json.dumps(graph, ensure_ascii=False))
    resolved = json.loads(json.dumps(graph, ensure_ascii=False))
    for node_id, node in resolved.items():
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            continue
        for input_name, value in list(node["inputs"].items()):
            if (
                not isinstance(value, str)
                or not value.startswith("__studio_")
                or not value.endswith("__")
                or not _MODEL_INPUT.search(str(input_name))
            ):
                continue
            slot = value[len("__studio_") : -2]
            replacement = model_mapping.get(slot, model_mapping.get(value))
            try:
                replacement = _safe_enum_filename(replacement, field=f"model mapping for {node_id}.{input_name}")
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
            node["inputs"][input_name] = replacement
    return resolved


def _load_provision_mapping(path: Path | None) -> tuple[dict[str, str] | None, dict[str, dict[str, Any]], tuple[dict[str, Any], ...]]:
    """Load exact model enums and optional, explicitly classified Wan LoRAs.

    The legacy flat ``{"slot": "filename"}`` form remains accepted for model
    slots.  The structured form is preferred:

    ``{"models": {"slot": {"filename": "...", "family": "wan"}},
    "loras": [{"filename": "...", "stage": "high", "family": "wan"}]}``.

    LoRA candidates deliberately require a declared family and stage.  A
    filename containing ``wan`` is never enough to classify an arbitrary
    global LoRA as Wan-compatible.
    """

    if path is None:
        return None, {}, ()
    payload = _load_json(path)
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        raw_models: Mapping[str, Any] = {}
        raw_loras: Any = payload
    elif isinstance(payload, Mapping):
        raw_models = payload.get("models") if isinstance(payload.get("models"), Mapping) else payload
        raw_loras = payload.get("loras", payload.get("lora_candidates", payload.get("wan_lora_candidates", ())))
    else:
        raise TypeError("model mapping must be an object or LoRA mapping array")
    result: dict[str, str] = {}
    model_metadata: dict[str, dict[str, Any]] = {}
    for key, raw_value in raw_models.items():
        if str(key) in {"models", "loras", "lora_candidates", "wan_lora_candidates"}:
            continue
        slot = str(key)
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,160}", slot):
            raise ValueError("model mapping contains an invalid slot")
        result[slot] = _mapping_filename(raw_value, field=f"model mapping {slot}")
        if isinstance(raw_value, Mapping):
            metadata = raw_value.get("metadata") if isinstance(raw_value.get("metadata"), Mapping) else {}
            metadata = {str(name): value for name, value in metadata.items()}
            for name in ("family", "kind", "stage", "label"):
                if name in raw_value and raw_value[name] is not None:
                    metadata[name] = raw_value[name]
            if metadata:
                model_metadata[slot] = metadata
    if isinstance(raw_loras, Mapping):
        flattened: list[Any] = []
        for stage, values in raw_loras.items():
            values = values if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)) else (values,)
            flattened.extend({"stage": stage, "value": item} for item in values)
        raw_loras = flattened
    if raw_loras is None:
        raw_loras = ()
    if not isinstance(raw_loras, Sequence) or isinstance(raw_loras, (str, bytes, bytearray)):
        raise TypeError("LoRA mapping must be an array or stage mapping")
    lora_candidates: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_loras):
        if not isinstance(raw, Mapping):
            raise TypeError(f"LoRA mapping item {index} must be an object")
        # A stage mapping has the filename nested under ``value``.
        stage = raw.get("stage")
        nested = raw.get("value")
        if isinstance(nested, Mapping):
            merged = {**dict(nested), **dict(raw)}
            raw = merged
        filename = _mapping_filename(raw, field=f"LoRA mapping item {index}")
        family = raw.get("family")
        metadata = raw.get("metadata") if isinstance(raw.get("metadata"), Mapping) else {}
        family = family if family is not None else metadata.get("family")
        if not isinstance(family, str) or family.casefold() != "wan":
            raise ValueError("Wan LoRA mapping requires explicit family=wan metadata")
        stage = raw.get("stage", metadata.get("stage"))
        if not isinstance(stage, str) or stage not in _LORA_STAGES:
            raise ValueError("Wan LoRA mapping requires stage=high, low, or model")
        try:
            from generation_studio.comfy import comfy_lora_adapter_id

            adapter_id = comfy_lora_adapter_id(filename)
        except (ImportError, TypeError, ValueError) as exc:
            raise ValueError("Wan LoRA mapping filename is not a safe Comfy enum") from exc
        declared_id = raw.get("adapter_id", raw.get("opaque_adapter_id"))
        if declared_id is not None and str(declared_id) != adapter_id:
            raise ValueError("Wan LoRA adapter_id does not match the exact filename")
        entry_metadata = {str(name): value for name, value in metadata.items()}
        entry_metadata.update({"family": "wan", "stage": stage, "opaque_adapter_id": adapter_id})
        candidate = {
            "filename": filename,
            "value": filename,
            "label": str(raw.get("label") or filename),
            "stage": stage,
            "stages": [stage],
            "family": "wan",
            "adapter_id": adapter_id,
            "opaque_adapter_id": adapter_id,
            "metadata": entry_metadata,
        }
        if any(existing["adapter_id"] == adapter_id and existing["stage"] == stage for existing in lora_candidates):
            continue
        lora_candidates.append(candidate)
    if not result:
        result = None
    return result, model_metadata, tuple(lora_candidates)


def _load_model_mapping(path: Path | None) -> dict[str, str] | None:
    result, _metadata, _loras = _load_provision_mapping(path)
    if path is not None and result is None:
        raise ValueError("model mapping must contain at least one model slot")
    return result


def _load_lora_mapping(path: Path | None) -> tuple[dict[str, Any], ...]:
    """Load only the structured LoRA portion from an explicit JSON file."""

    _models, _metadata, candidates = _load_provision_mapping(path)
    if not candidates:
        raise ValueError("LoRA mapping must contain at least one explicit Wan candidate")
    return candidates


def _merge_provision_mappings(
    model_path: Path | None,
    lora_path: Path | None,
) -> tuple[dict[str, str] | None, dict[str, dict[str, Any]], tuple[dict[str, Any], ...]]:
    models, metadata, embedded_loras = _load_provision_mapping(model_path)
    explicit_loras = _load_lora_mapping(lora_path) if lora_path is not None else ()
    all_loras = (*embedded_loras, *explicit_loras)
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for candidate in all_loras:
        deduped[(str(candidate["adapter_id"]), str(candidate["stage"]))] = candidate
    return models, metadata, tuple(deduped.values())


def _local_spec(adapter_id: str) -> Any:
    from generation_studio.local_video_adapters import get_local_video_adapter_spec

    return get_local_video_adapter_spec(adapter_id)


def _model_slot(adapter_id: str, node_id: str, input_name: str, value: Any) -> str | None:
    if isinstance(value, str) and value.startswith("__studio_") and value.endswith("__"):
        return value[len("__studio_") : -2]
    by_node: dict[str, dict[tuple[str, str], str]] = {
        "wad_local_truevision_i2v": {
            ("tv_clip", "clip_name"): "wan_clip",
            ("tv_vae", "vae_name"): "wan_vae",
            ("tv_high_unet", "unet_name"): "truevision_high_model",
            ("tv_low_unet", "unet_name"): "truevision_low_model",
        },
        "wad_local_ltx23_i2v": {
            ("ltx_checkpoint", "ckpt_name"): "ltx23_checkpoint",
            ("ltx_text_encoder", "text_encoder"): "ltx23_text_encoder",
            ("ltx_text_encoder", "ckpt_name"): "ltx23_checkpoint",
            ("ltx_audio_vae", "ckpt_name"): "ltx23_checkpoint",
            ("ltx_upscale_model", "model_name"): "ltx23_spatial_upscaler",
        },
        "wad_local_wan_s2v_lipsync": {
            ("s2v_clip", "clip_name"): "wan_clip",
            ("s2v_unet", "unet_name"): "wan_s2v_unet",
            ("s2v_vae", "vae_name"): "wan_vae",
            ("s2v_audio_encoder", "audio_encoder_name"): "wan_audio_encoder",
        },
    }
    return by_node.get(adapter_id, {}).get((node_id, input_name))


def _model_metadata(adapter_id: str, slot: str, node: Mapping[str, Any], input_name: str) -> dict[str, Any]:
    class_type = str(node.get("class_type") or "")
    if adapter_id in {"wad_local_truevision_i2v", "wad_local_wan_s2v_lipsync"}:
        family = "wan"
    elif adapter_id == "wad_local_ltx23_i2v":
        family = "ltx"
    else:
        family = "local_video"
    stage = "model"
    if slot.endswith("_high_model"):
        stage = "high"
    elif slot.endswith("_low_model"):
        stage = "low"
    kind = {
        "UNETLoader": "unet",
        "CheckpointLoaderSimple": "checkpoint",
        "CLIPLoader": "clip",
        "VAELoader": "vae",
        "LTXAVTextEncoderLoader": "text_encoder",
        "LTXVAudioVAELoader": "audio_vae",
        "LatentUpscaleModelLoader": "upscaler",
        "AudioEncoderLoader": "audio_encoder",
    }.get(class_type, input_name)
    return {"slot": slot, "family": family, "stage": stage, "kind": kind, "class_type": class_type}


def _opaque_model_id(class_type: str, value: str) -> str | None:
    try:
        from generation_studio.comfy import comfy_checkpoint_model_id, comfy_unet_model_id

        if class_type == "UNETLoader":
            return comfy_unet_model_id(value)
        if class_type == "CheckpointLoaderSimple":
            return comfy_checkpoint_model_id(value)
    except (ImportError, TypeError, ValueError):
        return None
    return None


def _lora_anchor_shape(adapter_id: str, graph: Mapping[str, Any], candidates: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Describe the graph consumers that the shared local binder may wrap."""

    anchors: dict[str, list[dict[str, Any]]] = {}
    def add(stage: str, node_id: str, input_name: str, loader_id: str) -> None:
        node = graph.get(node_id)
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping) or input_name not in node["inputs"]:
            return
        anchors.setdefault(stage, []).append(
            {
                "node_id": node_id,
                "input_name": input_name,
                "loader_node_id": loader_id,
                "family": "wan",
                "adapter_ids": sorted({str(item.get("adapter_id")) for item in candidates if item.get("adapter_id")}),
            }
        )

    if adapter_id == "wad_local_truevision_i2v":
        add("high", "tv_high_sampling", "model", "tv_high_lora")
        add("low", "tv_low_sampling", "model", "tv_low_lora")
        high = graph.get("tv_high_sampling")
        low = graph.get("tv_low_sampling")
        if isinstance(high, Mapping) and isinstance(high.get("inputs"), Mapping) and "model" in high["inputs"]:
            add("model", "tv_high_sampling", "model", "tv_model_high_lora")
        if isinstance(low, Mapping) and isinstance(low.get("inputs"), Mapping) and "model" in low["inputs"]:
            add("model", "tv_low_sampling", "model", "tv_model_low_lora")
    elif adapter_id == "wad_local_wan_s2v_lipsync":
        add("model", "s2v_sampler", "model", "s2v_model_lora")

    # A future/source graph that already contains explicit LoRA loaders wins
    # over the dynamic insertion anchor for that stage.
    for node_id, node in graph.items():
        if not isinstance(node, Mapping) or node.get("class_type") != "LoraLoaderModelOnly":
            continue
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping) or "lora_name" not in inputs:
            continue
        lowered = str(node_id).casefold()
        stage = "model" if "model" in lowered else ("high" if "high" in lowered else ("low" if "low" in lowered else "model"))
        anchors[stage] = [
            {
                "node_id": str(node_id),
                "input_name": "lora_name",
                "strength_input_name": "strength_model",
                "family": "wan",
                "adapter_ids": sorted({str(item.get("adapter_id")) for item in candidates if item.get("adapter_id")}),
            }
        ]
    return anchors


def _runtime_binding_shape(
    adapter_id: str,
    graph: Mapping[str, Any],
    contract: Mapping[str, Any],
    *,
    lora_candidates: Sequence[Mapping[str, Any]] = (),
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the immutable execution binding shape stored with a registry graph.

    The shape is intentionally the same shape consumed by
    ``local_video_adapters`` and the worker.  It carries exact enum values for
    model/LoRA inputs, while all browser-facing LoRA IDs remain opaque.
    """

    spec = _local_spec(adapter_id)
    model_inputs: list[dict[str, Any]] = []
    lora_inputs: list[dict[str, Any]] = []
    model_candidates: list[dict[str, Any]] = []
    for node_id, node in graph.items():
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
            continue
        for input_name, value in node["inputs"].items():
            name = str(input_name)
            if "lora" in name.casefold() and name in {"lora_name", "lora", "adapter"}:
                lora_inputs.append({"node_id": str(node_id), "input_name": name, "allowed_values": [value]})
                continue
            slot = _model_slot(adapter_id, str(node_id), name, value)
            if slot is None or slot not in set(spec.model_slots):
                continue
            metadata = _model_metadata(adapter_id, slot, node, name)
            if model_metadata and isinstance(model_metadata.get(slot), Mapping):
                metadata.update(dict(model_metadata[slot]))
            item = {
                "node_id": str(node_id),
                "input_name": name,
                "slot": slot,
                "allowed_values": [value],
                "selected_value": value,
                "metadata": metadata,
            }
            opaque_id = _opaque_model_id(str(node.get("class_type") or ""), value) if isinstance(value, str) and not value.startswith("__studio_") else None
            if opaque_id:
                item["opaque_model_id"] = opaque_id
                metadata["opaque_model_id"] = opaque_id
            model_inputs.append(item)
            model_candidates.append({"slot": slot, "value": value, "node_id": str(node_id), "input_name": name, "metadata": metadata, **({"opaque_model_id": opaque_id} if opaque_id else {})})

    media_candidates = {
        "wad_local_truevision_i2v": (("first_frame", "tv_first", "image", "image", True), ("last_frame", "tv_last", "image", "image", False), ("reference_video", "tv_reference_video", "file", "video", False), ("reference_audio", "tv_reference_audio", "audio", "audio", False)),
        "wad_local_ltx23_i2v": (("first_frame", "ltx_first", "image", "image", True), ("last_frame", "ltx_last", "image", "image", False), ("reference_video", "ltx_reference_video", "file", "video", False), ("reference_audio", "ltx_reference_audio", "audio", "audio", False)),
        "wad_local_wan_s2v_lipsync": (("reference_video", "s2v_video", "file", "video", True), ("reference_audio", "s2v_audio", "audio", "audio", True), ("first_frame", "s2v_first", "image", "image", False)),
    }
    media_slots = {
        role: {"node_id": node_id, "input_name": input_name, "media_type": media_type, "required": required}
        for role, node_id, input_name, media_type, required in media_candidates[adapter_id]
        if node_id in graph and isinstance(graph[node_id], Mapping) and input_name in graph[node_id].get("inputs", {})
    }
    scalar_candidates_by_adapter: dict[str, dict[str, tuple[tuple[str, str], ...]]] = {
        "wad_local_truevision_i2v": {"prompt": (("tv_positive", "text"),), "negative_prompt": (("tv_negative", "text"),), "seed": (("tv_high_sampler", "noise_seed"), ("tv_low_sampler", "noise_seed")), "width": (("tv_start", "width"),), "height": (("tv_start", "height"),), "length": (("tv_start", "length"),), "fps": (("tv_create", "fps"),), "cfg": (("tv_high_sampler", "cfg"), ("tv_low_sampler", "cfg"))},
        "wad_local_ltx23_i2v": {"prompt": (("ltx_positive", "text"),), "negative_prompt": (("ltx_negative", "text"),), "seed": (("ltx_noise", "noise_seed"),), "width": (("ltx_image", "width"),), "height": (("ltx_image", "height"),), "length": (("ltx_image", "length"),), "fps": (("ltx_create", "fps"),)},
        "wad_local_wan_s2v_lipsync": {"prompt": (("s2v_positive_text", "text"),), "negative_prompt": (("s2v_negative_text", "text"),), "seed": (("s2v_sampler", "seed"),), "width": (("s2v_condition", "width"),), "height": (("s2v_condition", "height"),), "length": (("s2v_condition", "length"),), "fps": (("s2v_create", "fps"),)},
    }
    scalar_inputs = {
        name: [{"node_id": node_id, "input_name": input_name} for node_id, input_name in targets if node_id in graph and isinstance(graph[node_id], Mapping) and input_name in graph[node_id].get("inputs", {})]
        for name, targets in scalar_candidates_by_adapter[adapter_id].items()
    }
    normalized_loras = [dict(item) for item in lora_candidates if isinstance(item, Mapping)]
    if adapter_id == "wad_local_wan_s2v_lipsync":
        for item in normalized_loras:
            if str(item.get("stage")) != "model":
                raise ValueError("Wan S2V LoRA candidates require stage=model")
        normalized_loras = [item for item in normalized_loras if str(item.get("stage")) == "model"]
    elif adapter_id != "wad_local_truevision_i2v":
        normalized_loras = []
    wan_lora_enum: list[dict[str, Any]] = []
    wan_lora_candidates: list[dict[str, Any]] = []
    wan_lora_by_filename: dict[str, dict[str, Any]] = {}
    for item in normalized_loras:
        filename = _mapping_filename(item, field="Wan LoRA candidate")
        stage = str(item.get("stage"))
        family = str(item.get("family") or ((item.get("metadata") or {}).get("family") if isinstance(item.get("metadata"), Mapping) else ""))
        if family.casefold() != "wan" or stage not in _LORA_STAGES:
            raise ValueError("Wan LoRA candidates require explicit family=wan and a valid stage")
        try:
            from generation_studio.comfy import comfy_lora_adapter_id

            opaque_id = comfy_lora_adapter_id(filename)
        except (ImportError, TypeError, ValueError):
            continue
        metadata = dict(item.get("metadata") or {}) if isinstance(item.get("metadata"), Mapping) else {}
        metadata.update({"family": "wan", "stage": stage, "opaque_adapter_id": opaque_id})
        entry = wan_lora_by_filename.get(filename)
        if entry is None:
            entry = {
                "value": filename,
                "filename": filename,
                "label": str(item.get("label") or filename),
                "stage": stage,
                "stages": [stage],
                "family": "wan",
                "opaque_adapter_id": opaque_id,
                "metadata": metadata,
            }
            wan_lora_by_filename[filename] = entry
            wan_lora_enum.append(entry)
            wan_lora_candidates.append({"adapter_id": opaque_id, "filename": filename, "value": filename, "stage": stage, "stages": [stage], "family": "wan", "metadata": metadata})
        elif stage not in entry["stages"]:
            entry["stages"].append(stage)
            entry_metadata = entry.get("metadata") if isinstance(entry.get("metadata"), Mapping) else {}
            entry_metadata = dict(entry_metadata)
            entry_metadata["stages"] = list(entry["stages"])
            entry["metadata"] = entry_metadata
            for candidate in wan_lora_candidates:
                if candidate.get("filename") == filename:
                    candidate.setdefault("stages", []).append(stage)
                    candidate["metadata"] = entry_metadata
                    break
    runtime_lora_anchor = _lora_anchor_shape(adapter_id, graph, wan_lora_candidates)
    shape_proof: dict[str, Any] = {}
    for field in ("width", "height", "length", "fps"):
        targets = scalar_inputs.get(field) or ()
        if targets:
            value = graph[targets[0]["node_id"]]["inputs"].get(targets[0]["input_name"])
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                shape_proof[field] = value
    shape_proof["frame_count"] = shape_proof.get("length")
    sampling_controls: dict[str, Any] = {}
    if adapter_id == "wad_local_truevision_i2v":
        cfg_targets = scalar_inputs.get("cfg") or ()
        cfg_defaults = [
            graph[item["node_id"]]["inputs"].get(item["input_name"])
            for item in cfg_targets
            if item["node_id"] in graph and isinstance(graph[item["node_id"]], Mapping)
            and isinstance(graph[item["node_id"]].get("inputs"), Mapping)
        ]
        if len(cfg_targets) != 2 or cfg_defaults != [8.0, 8.0]:
            raise ValueError("Truevision CFG binding requires both samplers to retain baseline CFG8")
        sampling_controls = {"cfg": {"default": 8, "values": [1, 8]}}
    return {
        "video_adapter_id": adapter_id,
        "compiled_graph_hash": contract.get("resolved_graph_hash") or contract.get("compiled_graph_hash") or contract.get("graph_hash"),
        "source_template_hash": contract["template_graph_hash"],
        "media_slots": media_slots,
        "supported_binding_roles": list(media_slots),
        "required_binding_roles": [role for role, slot in media_slots.items() if bool(slot.get("required"))],
        "model_inputs": model_inputs,
        "model_candidates": model_candidates,
        "lora_inputs": lora_inputs,
        "wan_lora_enum": wan_lora_enum,
        "wan_lora_candidates": wan_lora_candidates,
        "runtime_lora_anchor": runtime_lora_anchor,
        "lora_family": "wan" if adapter_id in {"wad_local_truevision_i2v", "wad_local_wan_s2v_lipsync"} else None,
        "wan_lora_root_verified": bool(wan_lora_enum),
        "scalar_inputs": scalar_inputs,
        "named_inputs": scalar_inputs,
        "sampling_controls": sampling_controls,
        "shape_proof": shape_proof,
    }


def _graph_contracts(
    adapter_ids: Sequence[str] | None = None,
    *,
    model_mapping: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    from generation_studio.local_video_adapters import validate_local_video_graph

    result: dict[str, dict[str, Any]] = {}
    selected = set(adapter_ids) if adapter_ids is not None else set(WORKFLOW_FILES)
    unknown = selected - set(WORKFLOW_FILES)
    if unknown:
        raise ValueError("unknown local video adapter: " + ",".join(sorted(unknown)))
    for adapter_id, path in WORKFLOW_FILES.items():
        if adapter_id not in selected:
            continue
        if not path.is_file():
            raise RuntimeError(f"workflow source is missing: {path.name}")
        graph = _load_json(path)
        if not isinstance(graph, dict):
            raise TypeError(f"workflow source is not an API graph: {path.name}")
        validate_local_video_graph(adapter_id, graph)
        resolved_graph = _resolve_graph_model_selectors(graph, model_mapping)
        validate_local_video_graph(adapter_id, resolved_graph)
        template_hash = _sha256(graph)
        resolved_hash = _sha256(resolved_graph) if model_mapping is not None else None
        result[adapter_id] = {
            "file": path.name,
            "template_graph_hash": template_hash,
            "resolved_graph_hash": resolved_hash,
            "graph_hash": resolved_hash or template_hash,
            "model_mapping_resolved": model_mapping is not None,
            "node_count": len(graph),
            "node_classes": sorted({str(item.get("class_type")) for item in graph.values()}),
        }
    return result


def _object_info_classes(payload: Any) -> set[str]:
    if not isinstance(payload, Mapping):
        return set()
    return {str(key) for key in payload}


def _object_info_input_enums(payload: Any) -> dict[str, dict[str, list[str]]]:
    """Extract only bounded exact enum values from live Comfy object_info."""

    if not isinstance(payload, Mapping):
        return {}
    result: dict[str, dict[str, list[str]]] = {}
    for class_name, raw_node in payload.items():
        if not isinstance(raw_node, Mapping) or not isinstance(raw_node.get("input"), Mapping):
            continue
        fields: dict[str, list[str]] = {}
        for section in ("required", "optional"):
            section_values = raw_node["input"].get(section)
            if not isinstance(section_values, Mapping):
                continue
            for input_name, spec in section_values.items():
                values: Any = None
                if isinstance(spec, (list, tuple)) and spec:
                    candidate = spec[0]
                    if isinstance(candidate, (list, tuple, set, frozenset)):
                        values = candidate
                    elif isinstance(candidate, str) and candidate.upper() == "COMBO" and len(spec) > 1 and isinstance(spec[1], Mapping):
                        values = spec[1].get("options")
                    elif all(isinstance(item, str) for item in spec):
                        values = spec
                if not isinstance(values, (list, tuple, set, frozenset)):
                    continue
                safe = []
                for value in values:
                    try:
                        safe.append(_safe_enum_filename(value, field="live Comfy enum"))
                    except ValueError:
                        continue
                if safe:
                    fields[str(input_name)] = sorted(set(safe))
        if fields:
            result[str(class_name)] = fields
    return result


def _object_info_schema_missing(object_info: Any, graphs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    if not isinstance(object_info, Mapping):
        return ["object_info"]
    missing: list[str] = []
    for graph in graphs.values():
        for node in graph.values():
            class_type = str(node.get("class_type"))
            entry = object_info.get(class_type)
            if not isinstance(entry, Mapping):
                continue
            input_schema = entry.get("input")
            if not isinstance(input_schema, Mapping):
                continue
            declared: set[str] = set()
            for section in ("required", "optional", "hidden"):
                values = input_schema.get(section)
                if isinstance(values, Mapping):
                    declared.update(str(key) for key in values)
            if not declared:
                continue
            for input_name in node.get("inputs", {}):
                if str(input_name) not in declared:
                    missing.append(f"{class_type}.{input_name}")
    return sorted(set(missing))


def _runtime_enum_mismatches(
    object_info_enums: Mapping[str, Mapping[str, Sequence[str]]],
    graphs: Mapping[str, Mapping[str, Any]],
) -> list[str]:
    """Return graph model/LoRA enum values absent from the live inventory."""

    missing: list[str] = []
    for graph in graphs.values():
        for node in graph.values():
            if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
                continue
            class_type = str(node.get("class_type"))
            enums = object_info_enums.get(class_type, {})
            for input_name, value in node["inputs"].items():
                name = str(input_name)
                if (not _MODEL_INPUT.search(name) and name not in {"text_encoder"}) or not isinstance(value, str) or value.startswith("__studio_"):
                    continue
                allowed = enums.get(name)
                if not isinstance(allowed, Sequence) or value not in {str(item) for item in allowed}:
                    missing.append(f"{class_type}.{name}={value}")
    return sorted(set(missing))


def probe_runtime(
    base_url: str,
    *,
    assets_url: str | None = None,
    assets_token: str | None = None,
    graphs: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read live runtime evidence without creating jobs or changing state."""

    system_status, system = _http_json(base_url, "/system_stats")
    object_status, object_info = _http_json(base_url, "/object_info")
    asset_status: int | None = None
    assets: Any = None
    if assets_url:
        asset_status, assets = _http_json(assets_url, "/api/v1/assets?limit=1", bearer_token=assets_token)
    devices = system.get("devices") if isinstance(system, Mapping) else None
    device_names = [
        str(item.get("name"))
        for item in (devices or ())
        if isinstance(item, Mapping) and item.get("name")
    ]
    return {
        "base_url": base_url,
        "system_stats_http": system_status,
        "object_info_http": object_status,
        "assets_http": asset_status,
        "object_info_hash": _sha256(object_info),
        "object_info_classes": sorted(_object_info_classes(object_info)),
        "object_info_input_enums": _object_info_input_enums(object_info),
        "object_info_missing_inputs": _object_info_schema_missing(object_info, graphs or {}),
        "object_info_missing_enums": _runtime_enum_mismatches(_object_info_input_enums(object_info), graphs or {}),
        "asset_inventory_shape": type(assets).__name__,
        "device_names": device_names,
        "comfyui_version": (system.get("system") or {}).get("comfyui_version") if isinstance(system, Mapping) else None,
    }


def _load_acceptance(path: Path | None) -> dict[str, Any] | None:
    if path is None:
        return None
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise TypeError("acceptance receipt must be an object")
    return payload


def _runtime_binding_receipt_matches(
    receipt: Mapping[str, Any] | None,
    adapter_id: str,
    runtime_bindings: Mapping[str, Any],
) -> bool:
    """Require a per-adapter binding hash when CFG controls are published."""

    if not runtime_bindings.get("sampling_controls"):
        return True
    if not isinstance(receipt, Mapping):
        return False
    hashes = receipt.get("runtime_binding_hashes")
    if not isinstance(hashes, Mapping):
        return False
    return hashes.get(adapter_id) == _sha256(runtime_bindings)


def _truevision_promotion_evidence(
    receipt: Mapping[str, Any] | None,
    *,
    adapter_id: str,
    source_graph_hash: str,
    runtime_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    """Validate a real Truevision receipt and build Registry.verify evidence."""

    if adapter_id != "wad_local_truevision_i2v" or not isinstance(receipt, Mapping) or str(receipt.get("status") or "").upper() != "PASS":
        raise RuntimeError("Truevision promotion requires a PASS receipt")
    if not _receipt_gpu_evidence(receipt, adapter_id):
        raise RuntimeError("Truevision promotion requires prompt/output/GPU evidence")
    if not _runtime_binding_receipt_matches(receipt, adapter_id, runtime_bindings):
        raise RuntimeError("Truevision receipt runtime binding hash does not match the candidate")
    nested = (receipt.get("adapters") or {}).get(adapter_id) if isinstance(receipt.get("adapters"), Mapping) else None
    nested = nested if isinstance(nested, Mapping) else {}
    source_hash = str(receipt.get("source_graph_hash") or nested.get("source_graph_hash") or "")
    applied_hash = str(receipt.get("applied_graph_hash") or nested.get("applied_graph_hash") or "")
    if source_hash != source_graph_hash or not _SHA256.fullmatch(applied_hash):
        raise RuntimeError("Truevision receipt graph proof does not match the candidate")
    request = receipt.get("request")
    named_inputs = request.get("named_inputs") if isinstance(request, Mapping) else None
    try:
        cfg = float(named_inputs.get("cfg")) if isinstance(named_inputs, Mapping) else None
    except (TypeError, ValueError):
        cfg = None
    if cfg != 1.0:
        raise RuntimeError("Truevision promotion requires a recorded cfg=1 named input")
    prompt_id = str(receipt.get("prompt_id") or nested.get("prompt_id") or "")
    output_checksum = str(receipt.get("output_checksum") or nested.get("output_checksum") or "")
    output = receipt.get("output")
    if isinstance(output, Mapping):
        output_checksum = str(output.get("checksum") or output_checksum)
    history = receipt.get("history")
    if not isinstance(history, Mapping):
        history = nested.get("history") if isinstance(nested.get("history"), Mapping) else None
    history_status = history.get("status") if isinstance(history, Mapping) else None
    if not isinstance(history_status, Mapping) or (
        history_status.get("completed") is not True
        and str(history_status.get("status_str") or history_status.get("status") or "").casefold() not in {"success", "succeeded", "completed"}
    ):
        raise RuntimeError("Truevision receipt history is not terminal success")
    output_reference = history.get("output_reference") if isinstance(history, Mapping) else None
    if not isinstance(output_reference, Mapping):
        output_reference = receipt.get("output_reference")
    if not isinstance(output_reference, Mapping) or not prompt_id or not _SHA256.fullmatch(output_checksum):
        raise RuntimeError("Truevision receipt history/output proof is incomplete")
    return {
        "prompt_id": prompt_id,
        "source_hash": source_graph_hash,
        "compiled_graph_hash": source_graph_hash,
        "output_reference": dict(output_reference),
        "output_sha256": output_checksum,
    }


def _valid_dimensions(value: Any, required_roles: Sequence[Any]) -> bool:
    if not isinstance(value, Mapping) or not value:
        return False
    for role in required_roles:
        role_name = role.value if hasattr(role, "value") else str(role)
        dimensions = value.get(role_name)
        if not isinstance(dimensions, Mapping):
            return False
        if role_name == "reference_audio":
            duration = dimensions.get("duration_ms")
            if type(duration) is not int or duration <= 0:
                return False
            continue
        width = dimensions.get("width")
        height = dimensions.get("height")
        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            return False
    return True


def _receipt_gpu_evidence(
    receipt: Mapping[str, Any] | None,
    adapter_id: str,
    *,
    allow_scalar: bool = True,
) -> bool:
    """Require a real execution/output/GPU marker for promotion.

    ``status`` plus a copied graph hash is insufficient evidence and is easy to
    manufacture in a unit fixture.  Accept the receipt layouts used by the
    local runtime probes, but require a per-adapter prompt, output checksum,
    and GPU/device marker in all layouts.
    """

    if not isinstance(receipt, Mapping):
        return False

    def valid(prompt_id: Any, output_checksum: Any, gpu_marker: Any) -> bool:
        if not isinstance(prompt_id, str) or not prompt_id.strip():
            return False
        if not isinstance(output_checksum, str) or not _SHA256.fullmatch(output_checksum.casefold()):
            return False
        if isinstance(gpu_marker, Sequence) and not isinstance(gpu_marker, (str, bytes, bytearray)):
            return bool(gpu_marker)
        return isinstance(gpu_marker, str) and bool(gpu_marker.strip())

    prompt_names = ("prompt_id", "receipt_id")
    output_names = ("output_sha256", "output_checksum")
    gpu_names = ("gpu_device", "gpu_profile", "device_names", "device")

    # A nested per-adapter receipt is the strongest form and is required when
    # one invocation provisions more than one adapter.
    for container_name in ("adapters", "runs", "results", "evidence"):
        container = receipt.get(container_name)
        if not isinstance(container, Mapping):
            continue
        item = container.get(adapter_id)
        if not isinstance(item, Mapping):
            continue
        prompt_id = next((item[name] for name in prompt_names if item.get(name) is not None), None)
        output_checksum = next((item[name] for name in output_names if item.get(name) is not None), None)
        gpu_marker = next((item[name] for name in gpu_names if item.get(name) is not None), None)
        if valid(prompt_id, output_checksum, gpu_marker):
            return True

    # Adapter-keyed maps are also accepted, but all three pieces must be keyed
    # by the same adapter.  A scalar GPU marker alone is not enough to bind a
    # shared device to each independent run.
    def keyed_value(names: Sequence[str]) -> tuple[bool, Any]:
        for name in names:
            value = receipt.get(name)
            if isinstance(value, Mapping) and adapter_id in value:
                return True, value[adapter_id]
        return False, None

    prompt_keyed, prompt_id = keyed_value(("prompt_ids", "receipt_ids"))
    output_keyed, output_checksum = keyed_value(("output_checksums",))
    if not output_keyed:
        output_keyed, output_checksum = keyed_value(output_names)
    gpu_keyed, gpu_marker = keyed_value(("gpu_devices",))
    if not gpu_keyed:
        gpu_keyed, gpu_marker = keyed_value(gpu_names)
    if prompt_keyed and output_keyed and gpu_keyed and valid(prompt_id, output_checksum, gpu_marker):
        return True

    if not allow_scalar:
        return False

    # Legacy single-adapter receipts may use scalar fields at the root.
    if prompt_keyed and output_keyed:
        gpu_scalar = next(
            (receipt[name] for name in gpu_names if not isinstance(receipt.get(name), Mapping) and receipt.get(name) is not None),
            None,
        )
        if valid(prompt_id, output_checksum, gpu_scalar):
            return True
    prompt_id = next((receipt[name] for name in prompt_names if not isinstance(receipt.get(name), Mapping) and receipt.get(name) is not None), None)
    output_checksum = next((receipt[name] for name in output_names if not isinstance(receipt.get(name), Mapping) and receipt.get(name) is not None), None)
    gpu_marker = next((receipt[name] for name in gpu_names if not isinstance(receipt.get(name), Mapping) and receipt.get(name) is not None), None)
    return valid(prompt_id, output_checksum, gpu_marker)


def preflight(
    *,
    comfy_url: str | None,
    assets_url: str | None = None,
    config_path: Path = DEFAULT_CONFIG,
    acceptance_receipt: Path | None = None,
    adapter_id: str | None = None,
    model_mapping: Mapping[str, str] | None = None,
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    lora_candidates: Sequence[Mapping[str, Any]] = (),
    _include_internal: bool = False,
) -> dict[str, Any]:
    """Validate source graphs and optional live/receipt evidence.

    The returned report contains hashes and node names only; it never copies a
    raw graph, credential, database URL, or model path into the receipt.
    """

    from generation_studio.local_video_adapters import (
        get_local_video_adapter_spec,
        local_video_readiness,
    )

    selected_adapters = (adapter_id,) if adapter_id else None
    contracts = _graph_contracts(selected_adapters, model_mapping=model_mapping)
    reasons: list[str] = []
    runtime: dict[str, Any] | None = None
    assets_token: str | None = None
    resolved_graphs = {
        adapter: _resolve_graph_model_selectors(_load_json(WORKFLOW_FILES[adapter]), model_mapping)
        for adapter in contracts
    }
    if not assets_url:
        reasons.append("scoped assets URL was not supplied")
    else:
        try:
            assets_token = _bootstrap_session_token(assets_url, config_path)
        except RuntimeError as exc:
            reasons.append(str(exc))
    if comfy_url:
        try:
            source_graphs = resolved_graphs
            runtime = probe_runtime(comfy_url, assets_url=assets_url, assets_token=assets_token, graphs=source_graphs)
        except RuntimeError as exc:
            reasons.append(str(exc))
    else:
        reasons.append("live ComfyUI URL was not supplied")
    if model_mapping is None:
        reasons.append("server model mapping was not supplied; placeholder graph cannot be verified")
    receipt = _load_acceptance(acceptance_receipt)
    if receipt is None:
        reasons.append("GPU acceptance receipt was not supplied")
    elif str(receipt.get("status", "")).upper() != "PASS":
        reasons.append("GPU acceptance receipt status is not PASS")

    adapter_reports: dict[str, Any] = {}
    runtime_bindings: dict[str, dict[str, Any]] = {}
    for current_adapter_id, contract in contracts.items():
        spec = get_local_video_adapter_spec(current_adapter_id)
        shape = _runtime_binding_shape(
            current_adapter_id,
            resolved_graphs[current_adapter_id],
            contract,
            lora_candidates=lora_candidates,
            model_metadata=model_metadata,
        )
        runtime_bindings[current_adapter_id] = shape
        required_classes = set(spec.required_nodes)
        live_classes = set(runtime.get("object_info_classes", ())) if runtime else set()
        missing_live = sorted(required_classes - live_classes) if runtime else sorted(required_classes)
        expected_hash = contract["resolved_graph_hash"]
        receipt_hash = ((receipt or {}).get("graph_hashes") or {}).get(current_adapter_id)
        expected_runtime_binding_hash = _sha256(shape) if shape.get("sampling_controls") else None
        runtime_binding_receipt_ok = _runtime_binding_receipt_matches(receipt, current_adapter_id, shape)
        dimensions = ((receipt or {}).get("media_dimensions") or {}).get(current_adapter_id)
        receipt_ok = (
            expected_hash is not None
            and receipt is not None
            and receipt_hash == expected_hash
            and _valid_dimensions(dimensions, spec.required_roles)
            and _receipt_gpu_evidence(receipt, current_adapter_id, allow_scalar=len(contracts) == 1)
            and runtime_binding_receipt_ok
        )
        live_enum_missing: list[str] = []
        if runtime is not None:
            live_enums = runtime.get("object_info_input_enums")
            if not isinstance(live_enums, Mapping):
                live_enums = {}
            for candidate in shape.get("wan_lora_enum", ()):
                filename = candidate.get("value") if isinstance(candidate, Mapping) else None
                live_loras = ((live_enums.get("LoraLoaderModelOnly") or {}).get("lora_name") if isinstance(live_enums.get("LoraLoaderModelOnly"), Mapping) else ())
                if isinstance(filename, str) and filename not in {str(value) for value in (live_loras or ())}:
                    live_enum_missing.append(f"LoraLoaderModelOnly.lora_name={filename}")
        if runtime is None:
            runtime_gate = False
        else:
            runtime_gate = (
                runtime.get("object_info_http") == 200
                and runtime.get("system_stats_http") == 200
                and runtime.get("assets_http") in {200, 204}
                and not runtime.get("object_info_missing_inputs")
                and not runtime.get("object_info_missing_enums")
                and not live_enum_missing
                and not missing_live
                and bool(runtime.get("device_names"))
            )
        if not receipt_ok:
            reasons.append(f"{current_adapter_id}: GPU success receipt, exact graph hash/media dimensions, or output proof is incomplete")
        if not runtime_binding_receipt_ok:
            reasons.append(f"{current_adapter_id}: exact runtime binding proof is incomplete")
        if runtime is not None and missing_live:
            reasons.append(f"{current_adapter_id}: live object_info is missing required nodes")
        if runtime is not None and runtime.get("object_info_missing_inputs"):
            reasons.append(f"{current_adapter_id}: live object_info schema is missing graph inputs")
        if runtime is not None and runtime.get("object_info_missing_enums"):
            reasons.append(f"{current_adapter_id}: live model enum is missing a resolved graph value")
        if live_enum_missing:
            reasons.append(f"{current_adapter_id}: live Wan LoRA enum is missing a mapped candidate")
        readiness = local_video_readiness(
            current_adapter_id,
            graph=resolved_graphs[current_adapter_id],
            media_roles=[role.value for role in spec.required_roles],
            runtime_evidence={"status": "PASS", "compiled_graph_hash": expected_hash} if runtime_gate and receipt_ok and expected_hash else None,
        )
        adapter_reports[current_adapter_id] = {
            "workflow": contract,
            "required_nodes": sorted(required_classes),
            "missing_live_nodes": missing_live,
            "missing_live_lora_enums": live_enum_missing,
            "receipt_exact": receipt_ok,
            "runtime_binding_hash": expected_runtime_binding_hash,
            "runtime_binding_receipt_exact": runtime_binding_receipt_ok,
            "runtime_gate": runtime_gate,
            "readiness": readiness.as_dict(),
        }
    public_runtime = None
    if runtime is not None:
        public_runtime = {key: value for key, value in runtime.items() if key != "object_info_input_enums"}
    status = "PASS" if runtime is not None and not reasons and all(item["readiness"]["verification"] == "verified" for item in adapter_reports.values()) else "BLOCKED"
    report = {
        "schema_version": "1.0",
        "kind": "generation-studio-local-video-provision",
        "observed_at": datetime.now(UTC).isoformat(),
        "status": status,
        "reasons": reasons,
        "runtime": public_runtime,
        "adapters": adapter_reports,
        "sanitization": {"credentials_database_url_raw_graph": "not recorded"},
    }
    if _include_internal:
        report["_resolved_graphs"] = resolved_graphs
        report["_runtime_bindings"] = runtime_bindings
        report["_lora_candidates"] = [dict(item) for item in lora_candidates]
        report["_model_metadata"] = {str(key): dict(value) for key, value in (model_metadata or {}).items()}
    return report


def _load_config(path: Path) -> dict[str, Any]:
    payload = _load_json(path)
    if not isinstance(payload, dict):
        raise TypeError("runtime config is not an object")
    database = payload.get("database")
    if not isinstance(database, Mapping):
        raise TypeError("runtime config has no database block")
    required = ("user", "password", "host", "port", "name")
    if any(not database.get(key) for key in required):
        raise RuntimeError("runtime config is incomplete")
    return payload


def _database_url(config: Mapping[str, Any]) -> str:
    from urllib.parse import quote

    database = config["database"]
    return (
        f"postgresql+asyncpg://{database['user']}:{quote(str(database['password']), safe='')}@"
        f"{database['host']}:{database['port']}/{database['name']}"
    )


def _ordered_union(*values: Iterable[Any]) -> list[Any]:
    result: list[Any] = []
    seen: set[str] = set()
    for current in values:
        if current is None:
            continue
        if isinstance(current, (str, bytes, bytearray)):
            current = (current,)
        for item in current:
            marker = _canonical(item)
            if marker in seen:
                continue
            seen.add(marker)
            result.append(item)
    return result


def _runtime_roles(runtime_bindings: Mapping[str, Any]) -> tuple[str, ...]:
    media_slots = runtime_bindings.get("media_slots")
    if not isinstance(media_slots, Mapping):
        return ()
    return tuple(str(role) for role in media_slots)


def _runtime_required_roles(runtime_bindings: Mapping[str, Any]) -> tuple[str, ...]:
    raw = runtime_bindings.get("required_binding_roles")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        return tuple(str(role) for role in raw if str(role) in set(_runtime_roles(runtime_bindings)))
    media_slots = runtime_bindings.get("media_slots")
    if isinstance(media_slots, Mapping):
        return tuple(str(role) for role, value in media_slots.items() if isinstance(value, Mapping) and bool(value.get("required")))
    return ()


def _capability_names_for_roles(roles: Sequence[str]) -> tuple[str, ...]:
    role_set = set(roles)
    names: list[str] = []
    if "first_frame" in role_set:
        names.append("image_to_video")
    if {"first_frame", "last_frame"}.issubset(role_set):
        names.append("first_last_frame")
    if "reference_video" in role_set:
        names.append("reference_video")
    if "reference_audio" in role_set:
        names.append("reference_audio")
    return tuple(names)


def _graph_supports_audio(graph: Mapping[str, Any]) -> bool:
    return any(
        isinstance(node, Mapping)
        and str(node.get("class_type")) == "CreateVideo"
        and isinstance(node.get("inputs"), Mapping)
        and "audio" in node["inputs"]
        for node in graph.values()
    )


async def _resolve_or_create_workflow_version(
    workflow_registry: Any,
    scope: Any,
    *,
    adapter_id: str,
    definition_id: str,
    workflow_payload: Mapping[str, Any],
    definition: Any,
    graph: Mapping[str, Any],
) -> tuple[dict[str, Any], bool]:
    """Replay a matching version or append one under an existing definition.

    The original definition idempotency key is intentionally reserved for the
    first source graph.  Runtime-binding changes (for example the optional
    Truevision CFG declaration) must use ``create_version`` with a digest-keyed
    idempotency key so the old immutable version cannot be rewritten.
    """

    from generation_studio.domain import ScopeViolation
    from generation_studio.workflow import canonical_json, definition_semantic_payload

    definition_hash = hashlib.sha256(canonical_json(definition_semantic_payload(definition)).encode("utf-8")).hexdigest()
    compiled_graph_hash = _sha256(graph)
    try:
        versions = await workflow_registry.list_versions(scope, definition_id)
    except ScopeViolation:
        workflow = await workflow_registry.create_definition(
            scope,
            workflow_payload,
            idempotency_key=f"local-video-workflow-{adapter_id}",
        )
        return workflow, False
    for version in versions:
        if not isinstance(version, Mapping):
            continue
        if str(version.get("definition_hash") or "") != definition_hash:
            continue
        if str(version.get("compiled_graph_hash") or "") != compiled_graph_hash:
            continue
        # A previously appended version must carry its own runtime proof.  A
        # source-definition replay is allowed to continue through the legacy
        # verified profile path; a candidate remains pending until proof.
        return dict(version), str(version.get("verification") or "unverified") != "verified"
    workflow = await workflow_registry.create_version(
        scope,
        definition_id,
        workflow_payload,
        idempotency_key=f"local-video-workflow-{adapter_id}-version-{definition_hash}",
    )
    return workflow, True


async def _prepare_truevision_promotion(
    workflow_registry: Any,
    scope: Any,
    *,
    data: Mapping[str, Any],
    acceptance_receipt: Mapping[str, Any],
    comfy_url: str,
) -> dict[str, Any]:
    """Re-read live history/output before the atomic registry transaction."""

    from generation_studio.comfy import HttpComfyAdapter, OutputReference
    from generation_studio.workflow import (
        WorkflowDefinitionInput,
        _assert_output_signature,
        _missing_capabilities,
    )

    version_id = str(data.get("version_id") or "")
    version = await workflow_registry.get_version(scope, version_id)
    evidence = _truevision_promotion_evidence(
        acceptance_receipt,
        adapter_id=str(data.get("adapter_id") or ""),
        source_graph_hash=str(version.get("compiled_graph_hash") or ""),
        runtime_bindings=data["runtime_bindings"],
    )
    adapter = HttpComfyAdapter(comfy_url)
    live = await adapter.capabilities()
    semantic = WorkflowDefinitionInput.model_validate(dict(version.get("studio_definition") or {}))
    missing = _missing_capabilities(semantic, live)
    if missing:
        raise RuntimeError("Truevision promotion capability preflight failed:" + ",".join(missing))
    history = await adapter.history(evidence["prompt_id"])
    status = history.get("status") if isinstance(history.get("status"), Mapping) else {}
    if not bool(status.get("completed")) and str(status.get("status_str") or status.get("status") or "").casefold() not in {"success", "succeeded", "completed"}:
        raise RuntimeError("Truevision promotion history did not complete successfully")
    provider_hash = str(history.get("provider_graph_hash") or "")
    if provider_hash != str(acceptance_receipt.get("applied_graph_hash") or ""):
        raise RuntimeError("Truevision promotion provider graph hash does not match applied graph proof")
    output_reference = evidence["output_reference"]
    outputs = history.get("outputs") if isinstance(history.get("outputs"), Mapping) else {}
    history_ref_present = False
    node_output = outputs.get(str(output_reference["node_id"])) if isinstance(outputs, Mapping) else None
    if isinstance(node_output, Mapping):
        for key in ("videos", "video", "gifs", "animated", "images"):
            entries = node_output.get(key)
            entries = [entries] if isinstance(entries, Mapping) else entries
            if not isinstance(entries, list):
                continue
            if any(
                isinstance(item, Mapping)
                and str(item.get("filename") or "") == str(output_reference["filename"])
                and str(item.get("subfolder") or "") == str(output_reference.get("subfolder") or "")
                and str(item.get("type") or "output") == str(output_reference.get("type") or "output")
                for item in entries
            ):
                history_ref_present = True
                break
    if not history_ref_present:
        raise RuntimeError("Truevision promotion output reference is absent from live history")
    reference = OutputReference(
        evidence["prompt_id"],
        str(output_reference["node_id"]),
        str(output_reference["filename"]),
        str(output_reference.get("subfolder") or ""),
        str(output_reference.get("type") or "output"),
    )
    output_bytes = await adapter.fetch_output(reference)
    if not isinstance(output_bytes, (bytes, bytearray)) or not output_bytes:
        raise RuntimeError("Truevision promotion output recheck returned no bytes")
    output_hash = hashlib.sha256(bytes(output_bytes)).hexdigest()
    if output_hash != evidence["output_sha256"]:
        raise RuntimeError("Truevision promotion output checksum changed")
    _assert_output_signature(reference.filename, bytes(output_bytes))
    return {
        "version": version,
        "semantic": semantic,
        "live": live,
        "evidence": evidence,
        "history_status": str(status.get("status_str") or status.get("status") or "completed"),
        "provider_graph_hash": provider_hash,
    }


async def _promote_truevision_rows(session: Any, scope: Any, *, data: dict[str, Any], prepared: Mapping[str, Any]) -> None:
    """Attach verified runtime evidence and active/profile state in one TX."""

    from generation_studio.domain import opaque_id
    from generation_studio.models import WorkflowCapability, WorkflowDefinition, WorkflowVersion
    from generation_studio.workflow import _capability_names
    from sqlalchemy import select

    version_id = str(data["version_id"])
    definition_id = f"wfd_local_{str(data['selector_id']).removeprefix('wsl_local_')}"
    version = await session.scalar(
        select(WorkflowVersion).where(
            WorkflowVersion.id == version_id,
            WorkflowVersion.workspace_id == scope.workspace_id,
            WorkflowVersion.project_id == scope.project_id,
        ).with_for_update()
    )
    definition = await session.scalar(
        select(WorkflowDefinition).where(
            WorkflowDefinition.id == definition_id,
            WorkflowDefinition.workspace_id == scope.workspace_id,
            WorkflowDefinition.project_id == scope.project_id,
        ).with_for_update()
    )
    if version is None or definition is None or not bool(version.immutable):
        raise RuntimeError("Truevision promotion immutable workflow row is unavailable")
    if str(version.compiled_graph_hash) != str(prepared["version"].get("compiled_graph_hash") or ""):
        raise RuntimeError("Truevision promotion workflow hash changed")
    semantic = prepared["semantic"]
    rows = list(
        (
            await session.scalars(
                select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == version_id).with_for_update()
            )
        ).all()
    )
    by_name = {str(row.capability): row for row in rows}
    live = prepared["live"]
    for name in _capability_names(semantic):
        row = by_name.get(name)
        if row is None:
            row = WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=version_id, capability=name)
            session.add(row)
        row.available = True
        row.evidence_json = {"source": "comfy.object_info", "server_version": live.server_version, "object_info_hash": live.object_info_hash}
    runtime = by_name.get("runtime_smoke")
    if runtime is None:
        runtime = WorkflowCapability(id=opaque_id("wfc"), workflow_version_id=version_id, capability="runtime_smoke")
        session.add(runtime)
    runtime.available = True
    runtime.evidence_json = {
        "status": "verified",
        "source": "local_video_runtime_proof",
        "source_graph_hash": prepared["evidence"]["source_hash"],
        "applied_graph_hash": prepared["evidence"].get("applied_graph_hash"),
        "runtime_binding_hash": _sha256(data["runtime_bindings"]),
        "prompt_id": prepared["evidence"]["prompt_id"],
        "output_sha256": prepared["evidence"]["output_sha256"],
        "provider_graph_hash": prepared["provider_graph_hash"],
        "history_status": prepared["history_status"],
    }
    definition.active_version_id = version_id
    data["workflow"] = {**dict(data["workflow"]), "verification": "verified", "active": True}


async def _apply_registry(
    config: Mapping[str, Any],
    report: Mapping[str, Any],
    resolved_graphs: Mapping[str, Mapping[str, Any]],
    *,
    scope: Any | None = None,
    lora_candidates: Sequence[Mapping[str, Any]] = (),
    model_metadata: Mapping[str, Mapping[str, Any]] | None = None,
    runtime_binding_shapes: Mapping[str, Mapping[str, Any]] | None = None,
    acceptance_receipt: Mapping[str, Any] | None = None,
    comfy_url: str | None = None,
    promote: bool = False,
) -> dict[str, Any]:
    """Commit verified local rows atomically while preserving existing rows."""

    if report.get("status") != "PASS":
        raise RuntimeError("provision apply requires a PASS preflight")
    configured_allowlist = {
        item.strip()
        for item in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",")
        if item.strip()
    }
    expected_selectors = {
        f"wsl_local_{adapter_id.removeprefix('wad_local_')}"
        for adapter_id in report.get("adapters", {})
    }
    if configured_allowlist and not expected_selectors.issubset(configured_allowlist):
        raise RuntimeError("production video selector allowlist does not include the local selector")
    from generation_studio.domain import MembershipRole, ScopeContext
    from generation_studio.models import (
        RenderProfileRecord,
        VideoCapabilityRecord,
        VideoProfileRecord,
        WorkflowCapability,
    )
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from generation_studio.workflow import PostgresWorkflowRegistry, WorkflowDefinitionInput
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

    if scope is None:
        principal_id = str(config.get("principal_id") or "")
        session_id = str(config.get("session_id") or "")
        workspace_id = str(config.get("workspace_id") or "")
        project_id = str(config.get("project_id") or "")
        role = MembershipRole(str(config.get("role") or "owner"))
        scope = ScopeContext(
            principal_id=principal_id,
            session_id=session_id,
            workspace_id=workspace_id,
            project_id=project_id,
            role=role,
        )
    workspace_id = scope.workspace_id
    project_id = scope.project_id
    engine = create_async_engine(_database_url(config), pool_pre_ping=True)
    factory: async_sessionmaker[AsyncSession] = async_sessionmaker(engine, expire_on_commit=False)
    workflow_registry = PostgresWorkflowRegistry(factory)
    workflow_results: dict[str, dict[str, Any]] = {}
    created: list[dict[str, Any]] = []
    try:
        # WorkflowRegistry owns immutable workflow/idempotency semantics.  The
        # Video profile/capability rows below are committed together after all
        # immutable versions have replayed or been created.
        for adapter_id, contract in report["adapters"].items():
            from generation_studio.local_video_adapters import get_local_video_adapter_spec

            spec = get_local_video_adapter_spec(adapter_id)
            graph = resolved_graphs.get(adapter_id)
            if not isinstance(graph, Mapping):
                raise TypeError("resolved execution graph is missing for provision")
            selector_id = f"wsl_local_{adapter_id.removeprefix('wad_local_')}"
            definition_id = f"wfd_local_{adapter_id.removeprefix('wad_local_')}"
            runtime_bindings = dict((runtime_binding_shapes or {}).get(adapter_id) or _runtime_binding_shape(
                adapter_id,
                graph,
                contract["workflow"],
                lora_candidates=lora_candidates,
                model_metadata=model_metadata,
            ))
            definition = WorkflowDefinitionInput(
                name=f"Local Video / {spec.label}",
                description="Source-checked server-owned local Video graph.",
                input_slots=_runtime_roles(runtime_bindings),
                output_slots=("video",),
                required_capabilities=tuple(spec.required_nodes),
                required_custom_nodes=(),
                runtime_bindings={**runtime_bindings, "model_slots": list(spec.model_slots)},
                graph_template=graph,
            )
            workflow_payload = {
                "definition_id": definition_id,
                **definition.model_dump(mode="json"),
                "api_graph": graph,
            }
            workflow, pending_runtime_proof = await _resolve_or_create_workflow_version(
                workflow_registry,
                scope,
                adapter_id=adapter_id,
                definition_id=definition_id,
                workflow_payload=workflow_payload,
                definition=definition,
                graph=graph,
            )
            version_id = str(workflow["workflow_version_id"])
            workflow_results[adapter_id] = {
                "adapter_id": adapter_id,
                "workflow": workflow,
                "graph": graph,
                "spec": spec,
                "selector_id": selector_id,
                "version_id": version_id,
                "runtime_bindings": runtime_bindings,
                "pending_runtime_proof": pending_runtime_proof,
            }

        pending = [
            {
                "adapter_id": adapter_id,
                "workflow_version_id": data["version_id"],
                "verification": "unverified",
                "reason": "new or unverified immutable workflow version requires an exact runtime proof",
            }
            for adapter_id, data in workflow_results.items()
            if data.get("pending_runtime_proof")
        ]
        if pending:
            if not promote:
                return {"status": "PENDING_RUNTIME_PROOF", "created": pending}
            if not isinstance(acceptance_receipt, Mapping):
                raise RuntimeError("promotion requires an acceptance receipt")
            effective_comfy_url = str(comfy_url or config.get("comfy_url") or "").strip()
            if not effective_comfy_url:
                raise RuntimeError("promotion requires a ComfyUI URL for runtime recheck")
            for adapter_id, data in workflow_results.items():
                if not data.get("pending_runtime_proof"):
                    continue
                if adapter_id != "wad_local_truevision_i2v":
                    raise RuntimeError("only the Truevision local proof promotion is supported")
                data["promotion"] = await _prepare_truevision_promotion(
                    workflow_registry,
                    scope,
                    data=data,
                    acceptance_receipt=acceptance_receipt,
                    comfy_url=effective_comfy_url,
                )
                data["pending_runtime_proof"] = False

        async with factory() as session:
            render_rows: dict[str, Any] = {}
            profile_rows: dict[str, Any] = {}
            capability_rows_by_adapter: dict[str, list[Any]] = {}
            try:
                for adapter_id, data in workflow_results.items():
                    spec = data["spec"]
                    selector_id = data["selector_id"]
                    version_id = data["version_id"]
                    runtime_bindings = data["runtime_bindings"]
                    graph = data["graph"]
                    render_profile_id = f"rpf_local_{adapter_id.removeprefix('wad_local_')}"
                    video_profile_id = f"vpf_local_{adapter_id.removeprefix('wad_local_')}"
                    generation_model_id = f"gmd_local_{adapter_id.removeprefix('wad_local_')}"
                    roles = _runtime_roles(runtime_bindings)
                    capability_names = _capability_names_for_roles(roles)
                    if isinstance(data.get("promotion"), Mapping):
                        await _promote_truevision_rows(
                            session,
                            scope,
                            data=data,
                            prepared=data["promotion"],
                        )
                    runtime_capability = await session.scalar(
                        select(WorkflowCapability).where(
                            WorkflowCapability.workflow_version_id == version_id,
                            WorkflowCapability.capability == "runtime_smoke",
                        ).with_for_update()
                    )
                    if runtime_capability is None:
                        runtime_capability = WorkflowCapability(
                            id=f"wfc_local_runtime_{adapter_id.removeprefix('wad_local_')}",
                            workflow_version_id=version_id,
                            capability="runtime_smoke",
                            available=True,
                            evidence_json={
                                "status": "verified",
                                "source": "local_video_gpu_acceptance",
                                "compiled_graph_hash": data["workflow"]["compiled_graph_hash"],
                            },
                        )
                        session.add(runtime_capability)
                    elif not bool(runtime_capability.available):
                        runtime_capability.available = True
                        runtime_capability.evidence_json = {
                            "status": "verified",
                            "source": "local_video_gpu_acceptance",
                            "compiled_graph_hash": data["workflow"]["compiled_graph_hash"],
                        }
                    existing_render = await session.scalar(
                        select(RenderProfileRecord).where(
                            RenderProfileRecord.id == render_profile_id,
                            RenderProfileRecord.workspace_id == workspace_id,
                            RenderProfileRecord.project_id == project_id,
                        ).with_for_update()
                    )
                    if existing_render is None:
                        collision = await session.scalar(
                            select(RenderProfileRecord).where(RenderProfileRecord.id == render_profile_id).with_for_update()
                        )
                        if collision is not None:
                            raise RuntimeError("render profile ID belongs to another scope")
                        existing_render = RenderProfileRecord(
                            id=render_profile_id,
                            workspace_id=workspace_id,
                            project_id=project_id,
                            label=spec.label,
                            workflow_version_id=version_id,
                            required_models_json=[],
                            required_custom_nodes_json=list(spec.required_nodes),
                            capability_ids_json=[],
                            enabled=True,
                            verification="verified",
                            evidence_json={
                                "source": "local_video_gpu_acceptance",
                                "compiled_graph_hash": data["workflow"]["compiled_graph_hash"],
                                "source_template_hash": data["workflow"]["studio_definition"].get("runtime_bindings", {}).get("source_template_hash"),
                            },
                        )
                        session.add(existing_render)
                        await session.flush()
                    elif str(existing_render.workflow_version_id) != version_id:
                        if adapter_id != "wad_local_truevision_i2v":
                            raise RuntimeError("verified render profile is bound to another immutable workflow version")
                        existing_render.workflow_version_id = version_id
                        existing_render.evidence_json = {
                            **dict(existing_render.evidence_json or {}),
                            "compiled_graph_hash": data["workflow"]["compiled_graph_hash"],
                            "source_template_hash": data["workflow"]["studio_definition"].get("runtime_bindings", {}).get("source_template_hash"),
                        }
                    render_rows[adapter_id] = existing_render
                    existing_profile = await session.scalar(
                        select(VideoProfileRecord).where(
                            VideoProfileRecord.id == video_profile_id,
                            VideoProfileRecord.workspace_id == workspace_id,
                            VideoProfileRecord.project_id == project_id,
                        ).with_for_update()
                    )
                    if existing_profile is None:
                        collision = await session.scalar(
                            select(VideoProfileRecord).where(VideoProfileRecord.id == video_profile_id).with_for_update()
                        )
                        if collision is not None:
                            raise RuntimeError("video profile ID belongs to another scope")
                        existing_profile = VideoProfileRecord(
                            id=video_profile_id,
                            workspace_id=workspace_id,
                            project_id=project_id,
                            label=spec.label,
                            purpose="video_prompt",
                            workflow_selector_id=selector_id,
                            workflow_version_id=version_id,
                            render_profile_id=render_profile_id,
                            generation_model_ids_json=[generation_model_id],
                            adapter_ids_json=[adapter_id],
                            pipeline_preset_ids_json=[],
                            supported_binding_roles_json=list(roles),
                            supported_codecs_json=["h264"],
                            supports_audio=_graph_supports_audio(graph),
                            supports_poster=True,
                            verification="verified",
                            enabled=True,
                        )
                        session.add(existing_profile)
                    else:
                        # Existing profile identity and verification state are
                        # authoritative; only additive list evidence is merged.
                        if str(existing_profile.workflow_version_id) != version_id:
                            if adapter_id != "wad_local_truevision_i2v":
                                raise RuntimeError("verified video profile is bound to another immutable workflow version")
                            existing_profile.workflow_version_id = version_id
                            existing_profile.render_profile_id = render_profile_id
                        existing_profile.generation_model_ids_json = _ordered_union(existing_profile.generation_model_ids_json, [generation_model_id])
                        existing_profile.adapter_ids_json = _ordered_union(existing_profile.adapter_ids_json, [adapter_id])
                        existing_profile.supported_binding_roles_json = _ordered_union(existing_profile.supported_binding_roles_json, roles)
                    profile_rows[adapter_id] = existing_profile
                    capability_rows: list[Any] = []
                    for name in capability_names:
                        capability_id = f"vcap_local_{adapter_id.removeprefix('wad_local_')}_{name}"
                        existing_capability = await session.scalar(
                            select(VideoCapabilityRecord).where(
                                VideoCapabilityRecord.workspace_id == workspace_id,
                                VideoCapabilityRecord.project_id == project_id,
                                VideoCapabilityRecord.name == name,
                            ).with_for_update()
                        )
                        if existing_capability is None:
                            collision = await session.scalar(
                                select(VideoCapabilityRecord).where(VideoCapabilityRecord.id == capability_id).with_for_update()
                            )
                            if collision is not None:
                                raise RuntimeError("video capability ID belongs to another scope")
                            existing_capability = VideoCapabilityRecord(
                                id=capability_id,
                                workspace_id=workspace_id,
                                project_id=project_id,
                                name=name,
                                label=name.replace("_", " ").title(),
                                kind="feature",
                                enabled=True,
                                verification="verified",
                                workflow_selector_ids_json=[selector_id],
                                workflow_version_ids_json=[version_id],
                                render_profile_ids_json=[render_profile_id],
                                generation_model_ids_json=[generation_model_id],
                                adapter_ids_json=[adapter_id],
                                pipeline_preset_ids_json=[],
                                supported_binding_roles_json=list(roles),
                                observed_at=datetime.now(UTC),
                            )
                            session.add(existing_capability)
                        else:
                            # Unique(scope,name) rows may belong to the normal
                            # registry.  Keep their enabled/verification state
                            # and selectors intact while adding this evidence.
                            existing_capability.workflow_selector_ids_json = _ordered_union(existing_capability.workflow_selector_ids_json, [selector_id])
                            existing_capability.workflow_version_ids_json = _ordered_union(existing_capability.workflow_version_ids_json, [version_id])
                            existing_capability.render_profile_ids_json = _ordered_union(existing_capability.render_profile_ids_json, [render_profile_id])
                            existing_capability.generation_model_ids_json = _ordered_union(existing_capability.generation_model_ids_json, [generation_model_id])
                            existing_capability.adapter_ids_json = _ordered_union(existing_capability.adapter_ids_json, [adapter_id])
                            existing_capability.supported_binding_roles_json = _ordered_union(existing_capability.supported_binding_roles_json, roles)
                            existing_capability.pipeline_preset_ids_json = _ordered_union(existing_capability.pipeline_preset_ids_json, [])
                        capability_rows.append(existing_capability)
                    capability_rows_by_adapter[adapter_id] = capability_rows

                await session.flush()
                for adapter_id, render in render_rows.items():
                    current_ids = [str(item.id) for item in capability_rows_by_adapter.get(adapter_id, ())]
                    render.capability_ids_json = _ordered_union(render.capability_ids_json, current_ids)
                for adapter_id, data in workflow_results.items():
                    version_id = data["version_id"]
                    render = render_rows[adapter_id]
                    profile = profile_rows[adapter_id]
                    runtime = await session.scalar(
                        select(WorkflowCapability).where(
                            WorkflowCapability.workflow_version_id == version_id,
                            WorkflowCapability.capability == "runtime_smoke",
                        ).with_for_update()
                    )
                    if (
                        runtime is None
                        or not bool(runtime.available)
                        or str((runtime.evidence_json or {}).get("status") or "") != "verified"
                        or str(render.workflow_version_id) != version_id
                        or not bool(render.enabled)
                        or str(render.verification) != "verified"
                        or str(profile.workflow_version_id) != version_id
                        or not bool(profile.enabled)
                        or str(profile.verification) != "verified"
                    ):
                        raise RuntimeError("same-session local video profile readback failed before commit")
                await session.commit()
            except Exception:
                await session.rollback()
                raise

        # Hydrate through the production read-only registry after the one
        # profile/capability transaction has committed.
        for adapter_id, data in workflow_results.items():
            selector_id = data["selector_id"]
            read_registry = PostgresVideoWorkflowRegistry(
                factory,
                allowed_selector_ids=configured_allowlist,
            )
            profiles, _ = await read_registry.list_profiles(scope)
            if not any(str(item.get("workflow_selector_id")) == selector_id for item in profiles):
                raise RuntimeError("provisioned local profile is not visible through the production selector allowlist")
            created.append({"adapter_id": adapter_id, "workflow_version_id": data["version_id"], "profile_count": len(profiles), "supported_binding_roles": list(_runtime_roles(data["runtime_bindings"]))})
    finally:
        await engine.dispose()
    return {"status": "PASS", "created": created}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-url", default=None, help="live ComfyUI URL; omitted in read-only source preflight")
    parser.add_argument("--assets-url", default=None, help="Studio API URL used for scoped assets preflight")
    parser.add_argument("--adapter-id", default=None, choices=sorted(WORKFLOW_FILES), help="preflight one adapter only")
    parser.add_argument("--model-mapping", type=Path, default=None, help="server-owned exact model enum mapping JSON (structured form may include Wan LoRA candidates)")
    parser.add_argument("--lora-mapping", type=Path, default=None, help="optional JSON with explicit Wan LoRA filename/family/stage mapping")
    parser.add_argument("--acceptance-receipt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--receipt", type=Path, default=DEFAULT_RECEIPT)
    parser.add_argument("--apply", action="store_true", help="write additive verified rows after every gate passes")
    parser.add_argument("--promote", action="store_true", help="promote an existing unverified local workflow version after an exact runtime receipt recheck")
    args = parser.parse_args()
    try:
        if args.promote and not args.apply:
            raise RuntimeError("--promote requires --apply")
        model_mapping, model_metadata, lora_candidates = _merge_provision_mappings(args.model_mapping, args.lora_mapping)
        report = preflight(
            comfy_url=args.comfy_url,
            assets_url=args.assets_url,
            config_path=args.config,
            acceptance_receipt=args.acceptance_receipt,
            adapter_id=args.adapter_id,
            model_mapping=model_mapping,
            model_metadata=model_metadata,
            lora_candidates=lora_candidates,
            _include_internal=bool(args.apply),
        )
        if args.apply:
            config = _load_config(args.config.resolve())
            if not args.assets_url:
                raise RuntimeError("--apply requires --assets-url for bootstrap scope authentication")
            if args.promote and not args.comfy_url:
                raise RuntimeError("--promote requires --comfy-url for runtime history/output recheck")
            _session_token, apply_scope = _bootstrap_session(args.assets_url, args.config.resolve(), require_write=True)
            resolved_graphs = report.pop("_resolved_graphs", {})
            runtime_binding_shapes = report.pop("_runtime_bindings", {})
            report.pop("_lora_candidates", None)
            report.pop("_model_metadata", None)
            acceptance_receipt = _load_acceptance(args.acceptance_receipt)
            apply_result = asyncio.run(
                _apply_registry(
                    config,
                    report,
                    resolved_graphs,
                    scope=apply_scope,
                    lora_candidates=lora_candidates,
                    model_metadata=model_metadata,
                    runtime_binding_shapes=runtime_binding_shapes,
                    acceptance_receipt=acceptance_receipt,
                    comfy_url=args.comfy_url,
                    promote=bool(args.promote),
                )
            )
            report["apply"] = apply_result
            if isinstance(apply_result, Mapping) and apply_result.get("status") != "PASS":
                report["status"] = apply_result.get("status")
        args.receipt.resolve().parent.mkdir(parents=True, exist_ok=True)
        temporary = args.receipt.resolve().with_suffix(args.receipt.resolve().suffix + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.receipt.resolve())
    except Exception as exc:  # noqa: BLE001 - CLI must redact and report every preflight failure
        print(json.dumps({"status": "BLOCKED", "reason": type(exc).__name__, "message": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": report["status"], "receipt": str(args.receipt.resolve()), "apply": bool(args.apply)}, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
