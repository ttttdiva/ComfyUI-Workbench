"""Prepare a canonical, additive FL2VA candidate promotion plan.

The default operation is local and read-only.  It reuses the existing FL2VA
operator binder, checks that rebinding the same uploaded image names is hash
stable, and emits the exact immutable WorkflowVersion payload plus the future
render/video profile identities.  The explicit ``--stage`` and ``--promote``
operations are separate guarded paths for the later operator-approved run.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import importlib.util
import json
import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / ".runtime" / "video-provision-fl2va" / "fl2va-canonical-candidate-plan.json"
DEFAULT_RENDER_PROFILE_ID = "rpf_h3_fl2va_recovery_20261015"
DEFAULT_VIDEO_PROFILE_ID = "vpf_h3_fl2va_recovery_20261015"
DEFAULT_ADAPTER_ID = "wad_h3_native_20260906"
DEFAULT_SEED = 7310401
DEFAULT_CONFIG = REPO_ROOT / "runtime" / "generation-studio" / "config.json"
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_MODEL_FILENAME = "minimax_h3_fl2va_pruned_int8_convrot.official-comfyorg-e889202c.safetensors"
_ID = re.compile(r"^[A-Za-z0-9_-]{1,160}$")
_IMAGE_NAME = re.compile(r"^[A-Za-z0-9._-]{1,200}$")
_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical(value)).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"JSON入力を読めません（{type(exc).__name__}）") from exc
    if not isinstance(value, dict):
        raise TypeError("JSON入力はobjectである必要があります")
    return value


def _load_runtime_config(path: Path) -> dict[str, Any]:
    """Read operator config internally; never project credentials to output."""

    value = _load_json(path)
    database = value.get("database")
    if not isinstance(database, Mapping):
        raise TypeError("runtime config databaseがありません")
    for key in ("host", "port", "name", "user", "password"):
        if not database.get(key):
            raise ValueError("runtime config databaseが不完全です")
    return value


def _database_url(config: Mapping[str, Any]) -> str:
    from urllib.parse import quote

    database = config["database"]
    return (
        f"postgresql+asyncpg://{database['user']}:{quote(str(database['password']), safe='')}@"
        f"{database['host']}:{database['port']}/{database['name']}"
    )


def _load_local_provision_module() -> Any:
    source = REPO_ROOT / "scripts" / "video-provision-local.py"
    spec = importlib.util.spec_from_file_location("video_provision_local_shared", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("shared video provision helperを読み込めません")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _server_issued_scope(config_path: Path, *, require_write: bool) -> tuple[dict[str, Any], Any]:
    """Authenticate through the shared bootstrap contract and return its scope."""

    config = _load_runtime_config(config_path)
    helper = _load_local_provision_module()
    base_url = f"http://{config.get('api_host') or '127.0.0.1'}:{int(config.get('api_port') or 8000)}"
    _token, scope = helper._bootstrap_session(base_url, config_path, require_write=require_write)
    return config, scope


def _load_operator_module() -> Any:
    source = REPO_ROOT / "scripts" / "video-verify-fl2va.py"
    spec = importlib.util.spec_from_file_location("video_verify_fl2va_for_plan", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("既存FL2VA verifierを読み込めません")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _safe_id(value: str, *, prefix: str) -> str:
    if not isinstance(value, str) or len(value) > 64 or not value.startswith(prefix) or not _ID.fullmatch(value[len(prefix) :]):
        raise ValueError(f"{prefix} IDが不正です")
    return value


def _safe_image_name(value: str, *, role: str) -> str:
    if not isinstance(value, str) or not _IMAGE_NAME.fullmatch(value) or value.startswith("."):
        raise ValueError(f"{role} image nameが不正です")
    return value


def _assert_selector_allowlist(selector_id: str) -> None:
    configured = {item.strip() for item in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if item.strip()}
    if configured and selector_id not in configured:
        raise ValueError("selector is not in the configured production allowlist")


def workflow_selector_id(workflow_version_id: str, render_profile_id: str) -> str:
    """Use the existing server selector identity formula exactly."""

    _safe_id(workflow_version_id, prefix="wfv_")
    _safe_id(render_profile_id, prefix="rpf_")
    digest = hashlib.sha256(f"{workflow_version_id}:{render_profile_id}".encode()).digest()[:18]
    return "wsl_" + base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


def _node_pins(graph: Mapping[str, Any]) -> list[str]:
    target_classes = {"UNETLoader", "MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"}
    pins: list[str] = []
    for node_id, node in sorted(graph.items(), key=lambda item: (len(str(item[0])), str(item[0]))):
        if isinstance(node, Mapping) and node.get("class_type") in target_classes:
            pins.append(f"{node_id}|{node['class_type']}|{_sha256({str(node_id): node})}")
    if len(pins) != 3:
        raise ValueError("canonical graphのrequired FL2VA node pinsが3件ではありません")
    return pins


def _settings(plan: Mapping[str, Any], *, seed: int) -> dict[str, Any]:
    proof = plan.get("planned_runtime_proof") if isinstance(plan.get("planned_runtime_proof"), Mapping) else {}
    return {
        "width": 1344,
        "height": 768,
        "length": 39,
        "fps": 24,
        "duration_ms": 1625,
        "codec": "h264",
        "prompt": str(proof.get("neutral_prompt") or "[Shot 1] A neutral studio test scene with soft light and gentle camera motion."),
        "seed": int(seed),
    }


def build_canonical_plan(
    *,
    candidate_plan_path: Path,
    source_graph_path: Path,
    first_image_name: str,
    last_image_name: str,
    render_profile_id: str = DEFAULT_RENDER_PROFILE_ID,
    video_profile_id: str = DEFAULT_VIDEO_PROFILE_ID,
    adapter_id: str = DEFAULT_ADAPTER_ID,
    registered_workflow_version_id: str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Build a secret-free plan without contacting Comfy, API, or PostgreSQL."""

    plan = _load_json(candidate_plan_path)
    graph = _load_json(source_graph_path)
    candidate = plan.get("candidate") if isinstance(plan.get("candidate"), Mapping) else {}
    source = plan.get("source") if isinstance(plan.get("source"), Mapping) else {}
    plan_scope = plan.get("scope") if isinstance(plan.get("scope"), Mapping) else {}
    created = plan.get("created") if isinstance(plan.get("created"), Mapping) else {}
    definition_id = _safe_id(str(candidate.get("definition_id") or created.get("workflow_definition_id") or ""), prefix="wfd_")
    source_workflow_id = _safe_id(str(source.get("workflow_version_id") or ""), prefix="wfv_")
    base_candidate_workflow_id = _safe_id(str(created.get("workflow_version_id") or ""), prefix="wfv_")
    model_id = _safe_id(str(candidate.get("model_id") or ""), prefix="gmd_")
    model_filename = str(candidate.get("model_filename") or "")
    model_checksum = str(candidate.get("model_sha256") or "")
    if not model_filename or not re.fullmatch(r"[A-Za-z0-9._-]{1,256}", model_filename) or not re.fullmatch(r"[a-f0-9]{64}", model_checksum):
        raise ValueError("candidate model pinが不正です")
    _safe_id(render_profile_id, prefix="rpf_")
    _safe_id(video_profile_id, prefix="vpf_")
    _safe_id(adapter_id, prefix="wad_")
    first_image_name = _safe_image_name(first_image_name, role="first_frame")
    last_image_name = _safe_image_name(last_image_name, role="last_frame")
    if seed < 0:
        raise ValueError("seed must be non-negative")

    verifier = _load_operator_module()
    source_graph_hash = verifier._graph_hash(graph)
    expected_candidate_hash = str(candidate.get("compiled_graph_hash") or created.get("compiled_graph_hash") or "")
    if source_graph_hash != expected_candidate_hash:
        raise ValueError("candidate graph hashがcandidate planと一致しません")
    settings = _settings(plan, seed=seed)
    bound_graph = verifier._bind_graph(
        graph,
        first_name=first_image_name,
        last_name=last_image_name,
        seed=seed,
        settings=settings,
    )
    rebound_graph = verifier._bind_graph(
        bound_graph,
        first_name=first_image_name,
        last_name=last_image_name,
        seed=seed,
        settings=settings,
    )
    canonical_graph_hash = verifier._graph_hash(bound_graph)
    rebound_graph_hash = verifier._graph_hash(rebound_graph)
    if canonical_graph_hash != rebound_graph_hash:
        raise ValueError("同じinput name/settingsのrebindでgraph hashが変化しました")
    if canonical_graph_hash == source_graph_hash:
        raise ValueError("canonical applied graphがsource graphから変化していません")

    registered_id = None
    selector_id = None
    if registered_workflow_version_id is not None:
        registered_id = _safe_id(registered_workflow_version_id, prefix="wfv_")
        if registered_id == base_candidate_workflow_id:
            raise ValueError("registered WorkflowVersionはcanonical applied graph用の新規IDが必要です")
        selector_id = workflow_selector_id(registered_id, render_profile_id)

    node_pins = _node_pins(bound_graph)
    registration_key = f"fl2va-recovery-version-{canonical_graph_hash[:32]}"
    registration_payload = {
        "workspace_id": str(plan_scope.get("workspace_id") or ""),
        "project_id": str(plan_scope.get("project_id") or ""),
        "name": "MiniMax H3 FL2VA / canonical bound candidate",
        "label": "MiniMax H3 FL2VA / canonical bound candidate",
        "description": "Immutable applied graph candidate; first/last image names are fixed by this plan.",
        "input_slots": ["first_frame", "last_frame", "prompt"],
        "output_slots": ["video"],
        "required_capabilities": ["MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"],
        "required_models": [model_filename],
        "required_custom_nodes": [],
        "graph_template": bound_graph,
        "api_graph": bound_graph,
        "ui_source_ref": f"recovery-source:{base_candidate_workflow_id}",
        "compiler_version": "studio-compiler/1",
    }
    runtime_evidence_projection = {
        "status": "candidate",
        "receipt_status": "pending",
        "mode": "FL2VA",
        "selector_id": selector_id,
        "workflow_version_id": registered_id,
        "compiled_graph_hash": canonical_graph_hash,
        "model_id": model_id,
        "model_filename": model_filename,
        "model_checksum": model_checksum,
        "node_pins": node_pins,
        "gpu_device": "cuda:0",
        "gpu_profile": "rtx5090-h3-fl2va-short",
    }
    render_profile_row = {
        "id": render_profile_id,
        "label": "MiniMax H3 FL2VA / canonical bound candidate",
        "workflow_version_id": registered_id,
        "required_models_json": [model_filename],
        "required_custom_nodes_json": ["MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"],
        "capability_ids_json": [],
        "enabled": False,
        "verification": "unverified",
        "evidence_json": {
            "source": "fl2va_operator_candidate",
            "compiled_graph_hash": canonical_graph_hash,
            "model_id": model_id,
            "model_checksum": model_checksum,
            "selector_id": selector_id,
        },
    }
    video_profile_row = {
        "id": video_profile_id,
        "label": "MiniMax H3 FL2VA / canonical bound candidate",
        "purpose": "video_prompt",
        "workflow_selector_id": selector_id,
        "workflow_version_id": registered_id,
        "render_profile_id": render_profile_id,
        "generation_model_ids_json": [model_id],
        "adapter_ids_json": [adapter_id],
        "pipeline_preset_ids_json": [],
        "supported_binding_roles_json": ["first_frame", "last_frame"],
        "supported_codecs_json": ["h264"],
        "supports_audio": True,
        "supports_poster": True,
        "verification": "unverified",
        "enabled": False,
    }
    return {
        "schema_version": "fl2va-canonical-candidate-plan.v1",
        "status": "READY_FOR_REGISTERED_WFV" if registered_id is None else "READY_FOR_OPERATOR_GPU_PROOF",
        "source": {
            "definition_id": definition_id,
            "workflow_version_id": source_workflow_id,
            "compiled_graph_hash": str(source.get("compiled_graph_hash") or ""),
            "candidate_workflow_version_id": base_candidate_workflow_id,
            "candidate_graph_hash": source_graph_hash,
            "model_filename": model_filename,
            "model_id": model_id,
            "model_checksum": model_checksum,
        },
        "canonical": {
            "first_frame_name": first_image_name,
            "last_frame_name": last_image_name,
            "settings": settings,
            "compiled_graph_hash": canonical_graph_hash,
            "rebound_graph_hash": rebound_graph_hash,
            "rebind_hash_stable": True,
            "node_pins": node_pins,
            "graph": bound_graph,
        },
        "registered_workflow": {
            "workflow_definition_id": definition_id,
            "workflow_version_id": registered_id,
            "compiled_graph_hash": canonical_graph_hash,
            "registration_endpoint": f"/api/v1/workflow-definitions/{definition_id}/versions",
            "idempotency_key": registration_key,
            "payload": registration_payload,
        },
        "selector": {
            "render_profile_id": render_profile_id,
            "video_profile_id": video_profile_id,
            "workflow_version_id": registered_id,
            "selector_id": selector_id,
            "formula": "wsl_ + base64url(sha256(workflow_version_id + ':' + render_profile_id)[:18])",
        },
        "staging_rows": {
            "render_profile": render_profile_row,
            "video_profile": video_profile_row,
            "capability_names": ["image_to_video", "poster_generation", "cancel", "retry"],
            "runtime_smoke": {
                "workflow_version_id": registered_id,
                "capability": "runtime_smoke",
                "available": False,
                "evidence": runtime_evidence_projection,
            },
        },
        "strict_reinspection": {
            "model_filename": model_filename,
            "model_checksum": model_checksum,
            "compiled_graph_hash": canonical_graph_hash,
            "input_sha256": {"first_frame": "<operator-receipt>", "last_frame": "<operator-receipt>"},
            "output_sha256": "<operator-receipt>",
            "output_metadata": "<operator-receipt>",
            "gpu_device": "cuda:0",
            "gpu_profile": "rtx5090-h3-fl2va-short",
        },
        "workflow_verify_request_template": {
            "prompt_id": "<operator-receipt.receipt_id>",
            "source_hash": canonical_graph_hash,
            "compiled_graph_hash": canonical_graph_hash,
            "output_reference": "<history-re-read.output_reference>",
            "output_sha256": "<operator-receipt.output_sha256>",
            "history": "<history-re-read>",
        },
        "promotion_order": [
            "upload exactly first/last images and retain returned names",
            "register the canonical applied graph as a new immutable WorkflowVersion",
            "recompute selector from the returned WorkflowVersion ID and the fixed RenderProfile ID",
            "stage disabled/unverified RenderProfile and VideoProfile rows without enabling them",
            "run operator GPU proof against the canonical graph and real selector bundle",
            "call strict WorkflowVersion verify with the same prompt history/output bytes",
            "attach strict FL2VA DTO to runtime_smoke evidence and promote existing rows atomically",
        ],
        "write_performed": False,
        "upload_performed": False,
        "promotion_performed": False,
        "secret_free": True,
    }


def build_operator_bundle(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Project a registered canonical plan into the existing operator bundle shape."""

    selector = plan.get("selector") if isinstance(plan.get("selector"), Mapping) else {}
    source = plan.get("source") if isinstance(plan.get("source"), Mapping) else {}
    canonical = plan.get("canonical") if isinstance(plan.get("canonical"), Mapping) else {}
    workflow = plan.get("registered_workflow") if isinstance(plan.get("registered_workflow"), Mapping) else {}
    workflow_id = str(selector.get("workflow_version_id") or "")
    selector_id = str(selector.get("selector_id") or "")
    graph_hash = str(canonical.get("compiled_graph_hash") or "")
    if not workflow_id or not selector_id or not _SHA256.fullmatch(graph_hash):
        raise ValueError("operator bundleにはregistered WorkflowVersionとselectorが必要です")
    evidence = {
        "status": "candidate",
        "receipt_status": "pending",
        "mode": "FL2VA",
        "selector_id": selector_id,
        "workflow_version_id": workflow_id,
        "compiled_graph_hash": graph_hash,
        "model_id": source.get("model_id"),
        "model_filename": source.get("model_filename"),
        "model_checksum": source.get("model_checksum"),
        "node_pins": list(canonical.get("node_pins") or ()),
        "gpu_device": str((plan.get("strict_reinspection") or {}).get("gpu_device") or "cuda:0"),
        "gpu_profile": str((plan.get("strict_reinspection") or {}).get("gpu_profile") or "rtx5090-h3-fl2va-short"),
    }
    return {
        "schema_version": "fl2va-operator-candidate.v1",
        "bundle_kind": "operator_validation_candidate",
        "selector": {
            "selector_id": selector_id,
            "workflow_version_id": workflow_id,
            "model_id": source.get("model_id"),
            "verified": False,
            "evidence": evidence,
        },
        "workflow_version": {
            "id": workflow_id,
            "workflow_version_id": workflow_id,
            "compiled_graph_hash": graph_hash,
            "immutable": True,
            "verification": "unverified",
        },
        "evidence": evidence,
        "source": {
            "api": f"/api/v1/workflow-definitions/{workflow.get('workflow_definition_id')}/versions",
            "candidate_definition_id": workflow.get("workflow_definition_id"),
            "source_candidate_workflow_version_id": source.get("candidate_workflow_version_id"),
        },
        "secret_free": True,
    }


def _require_sha(value: Any, field: str) -> str:
    text = str(value or "")
    if not _SHA256.fullmatch(text):
        raise ValueError(f"{field} checksumが不正です")
    return text


def _history_item(history: Mapping[str, Any], prompt_id: str) -> Mapping[str, Any]:
    item = history.get(prompt_id, history)
    if not isinstance(item, Mapping):
        raise TypeError("history itemが不正です")
    return item


def _provider_graph_hash(history_item: Mapping[str, Any]) -> str:
    supplied = str(history_item.get("provider_graph_hash") or "")
    if supplied:
        return supplied
    prompt = history_item.get("prompt")
    graph: Mapping[str, Any] | None = None
    if isinstance(prompt, Mapping):
        graph = prompt
    elif isinstance(prompt, (list, tuple)) and len(prompt) >= 3 and isinstance(prompt[2], Mapping):
        graph = prompt[2]
    elif isinstance(history_item.get("prompt_graph"), Mapping):
        graph = history_item["prompt_graph"]
    if graph is None:
        return ""
    return _sha256(graph)


def validate_promotion_inputs(
    *,
    plan: Mapping[str, Any],
    runtime_receipt: Mapping[str, Any],
    history: Mapping[str, Any],
    output_bytes: bytes,
    ffprobe_metadata: Mapping[str, Any],
    model_sha256: str,
    expected_input_sha256: Mapping[str, str] | None = None,
    expected_gpu_device: str = "cuda:0",
) -> dict[str, Any]:
    """Validate every immutable pin before any promotion transaction."""

    selector = plan.get("selector") if isinstance(plan.get("selector"), Mapping) else {}
    canonical = plan.get("canonical") if isinstance(plan.get("canonical"), Mapping) else {}
    registered = plan.get("registered_workflow") if isinstance(plan.get("registered_workflow"), Mapping) else {}
    workflow_id = str(selector.get("workflow_version_id") or registered.get("workflow_version_id") or "")
    selector_id = str(selector.get("selector_id") or "")
    canonical_hash = _require_sha(canonical.get("compiled_graph_hash"), "canonical graph")
    if not workflow_id or not selector_id:
        raise ValueError("registered WorkflowVersion/selectorが未確定です")
    render_profile_id = str(selector.get("render_profile_id") or "")
    if workflow_selector_id(workflow_id, render_profile_id) != selector_id:
        raise ValueError("runtime receipt selectorがcore selector formulaと不一致です")
    _assert_selector_allowlist(selector_id)
    if str(registered.get("compiled_graph_hash") or "") != canonical_hash:
        raise ValueError("registered WorkflowVersion graph hashがcanonical graphと不一致です")

    if runtime_receipt.get("status") != "verified" or runtime_receipt.get("result") != "PASS":
        raise ValueError("GPU runtime receiptが成功状態ではありません")
    if str(runtime_receipt.get("workflow_version_id") or "") != workflow_id:
        raise ValueError("runtime receipt WorkflowVersionが不一致です")
    if str(runtime_receipt.get("selector_id") or "") != selector_id:
        raise ValueError("runtime receipt selectorが不一致です")
    if str(runtime_receipt.get("compiled_graph_hash") or "") != canonical_hash:
        raise ValueError("runtime receipt graph hashが不一致です")
    if str(runtime_receipt.get("source_graph_hash") or "") != canonical_hash:
        raise ValueError("runtime receipt source graph hashが不一致です")
    if str(runtime_receipt.get("applied_graph_hash") or "") != canonical_hash:
        raise ValueError("runtime receipt applied graph hashが不一致です")

    source = plan.get("source") if isinstance(plan.get("source"), Mapping) else {}
    expected_model_id = str(source.get("model_id") or "")
    expected_model_filename = str(source.get("model_filename") or "")
    expected_model_sha = _require_sha(source.get("model_checksum"), "candidate model")
    if str(runtime_receipt.get("model_id") or "") != expected_model_id:
        raise ValueError("runtime receipt model IDが不一致です")
    if str(runtime_receipt.get("model_filename") or "") != expected_model_filename:
        raise ValueError("runtime receipt model filenameが不一致です")
    if str(runtime_receipt.get("model_checksum") or "") != expected_model_sha or model_sha256 != expected_model_sha:
        raise ValueError("model SHA-256が不一致です")
    if str(runtime_receipt.get("gpu_device") or "") != expected_gpu_device:
        raise ValueError("GPU deviceが不一致です")
    expected_gpu_profile = str((plan.get("strict_reinspection") or {}).get("gpu_profile") or "rtx5090-h3-fl2va-short")
    if str(runtime_receipt.get("gpu_profile") or "") != expected_gpu_profile:
        raise ValueError("GPU profileが不一致です")
    if str(runtime_receipt.get("mode") or "").upper() != "FL2VA":
        raise ValueError("runtime receipt modeがFL2VAではありません")
    expected_pins = list(canonical.get("node_pins") or ())
    if list(runtime_receipt.get("node_pins") or ()) != expected_pins:
        raise ValueError("runtime receipt node pinsがcanonical graphと不一致です")

    input_sha = runtime_receipt.get("input_sha256")
    if not isinstance(input_sha, Mapping):
        raise TypeError("first/last input checksumがありません")
    first_sha = _require_sha(input_sha.get("first_frame"), "first_frame")
    last_sha = _require_sha(input_sha.get("last_frame"), "last_frame")
    if expected_input_sha256 is not None and (
        first_sha != _require_sha(expected_input_sha256.get("first_frame"), "expected first_frame")
        or last_sha != _require_sha(expected_input_sha256.get("last_frame"), "expected last_frame")
    ):
        raise ValueError("stage input bytes SHA-256がruntime receiptと不一致です")
    output_sha = _require_sha(runtime_receipt.get("output_sha256"), "output")
    actual_output_sha = hashlib.sha256(output_bytes).hexdigest()
    if output_sha != actual_output_sha:
        raise ValueError("output bytes SHA-256がruntime receiptと不一致です")

    metadata = runtime_receipt.get("output_metadata")
    if not isinstance(metadata, Mapping):
        raise TypeError("runtime receipt output metadataがありません")
    if metadata.get("codec") != "h264" or ffprobe_metadata.get("codec") != "h264":
        raise ValueError("output codec must match the candidate H.264 contract")
    for key, expected in (("width", 1344), ("height", 768), ("frame_count", 39), ("fps", 24), ("duration_ms", 1625)):
        if metadata.get(key) != expected or ffprobe_metadata.get(key) != expected:
            raise ValueError(f"output metadata {key}が予定値と不一致です")
    if ffprobe_metadata.get("codec") != metadata.get("codec"):
        raise ValueError("ffprobe codecがruntime receiptと不一致です")

    receipt_id = str(runtime_receipt.get("receipt_id") or "")
    if not receipt_id:
        raise ValueError("runtime receipt IDがありません")
    item = _history_item(history, receipt_id)
    status = item.get("status") if isinstance(item.get("status"), Mapping) else {}
    status_name = str(status.get("status_str") or status.get("status") or "").lower()
    if status_name not in {"success", "succeeded", "completed"} and status.get("completed") is not True:
        raise ValueError("historyが成功terminalではありません")
    if _provider_graph_hash(item) != canonical_hash:
        raise ValueError("history provider graph hashがcanonical graphと不一致です")
    verifier = _load_operator_module()
    output_reference = verifier._history_output(item)
    return {
        "prompt_id": receipt_id,
        "source_hash": canonical_hash,
        "compiled_graph_hash": canonical_hash,
        "output_reference": output_reference,
        "output_sha256": output_sha,
        "history": dict(item),
        "input_sha256": {"first_frame": first_sha, "last_frame": last_sha},
        "model_checksum": expected_model_sha,
        "gpu_device": expected_gpu_device,
    }


def build_strict_runtime_evidence(
    *,
    plan: Mapping[str, Any],
    runtime_receipt: Mapping[str, Any],
    verify_request: Mapping[str, Any],
    input_sha256: Mapping[str, str],
    output_metadata: Mapping[str, Any],
) -> dict[str, Any]:
    """Build authority from plan/canonical graph and independently checked bytes."""

    source = plan.get("source") if isinstance(plan.get("source"), Mapping) else {}
    canonical = plan.get("canonical") if isinstance(plan.get("canonical"), Mapping) else {}
    selector = plan.get("selector") if isinstance(plan.get("selector"), Mapping) else {}
    workflow_id = str(selector.get("workflow_version_id") or "")
    selector_id = str(selector.get("selector_id") or "")
    canonical_hash = _require_sha(canonical.get("compiled_graph_hash"), "canonical graph")
    first_sha = _require_sha(input_sha256.get("first_frame"), "first_frame")
    last_sha = _require_sha(input_sha256.get("last_frame"), "last_frame")
    output_sha = _require_sha(verify_request.get("output_sha256"), "output")
    gpu_profile = str((plan.get("strict_reinspection") or {}).get("gpu_profile") or "rtx5090-h3-fl2va-short")
    return {
        "schema_version": "fl2va-runtime-evidence.v1",
        "status": "verified",
        "receipt_status": "succeeded",
        "receipt_id": str(runtime_receipt.get("receipt_id") or ""),
        "selector_id": selector_id,
        "workflow_version_id": workflow_id,
        "compiled_graph_hash": canonical_hash,
        "model_id": str(source.get("model_id") or ""),
        "model_filename": str(source.get("model_filename") or ""),
        "model_checksum": _require_sha(source.get("model_checksum"), "candidate model"),
        "node_pins": list(canonical.get("node_pins") or ()),
        "first_frame_sha256": first_sha,
        "last_frame_sha256": last_sha,
        "output_sha256": output_sha,
        "output_metadata": dict(output_metadata),
        "gpu_device": "cuda:0",
        "gpu_profile": gpu_profile,
        "mode": "FL2VA",
    }


def _assert_candidate_row_payload(
    *,
    render: Any,
    video: Any,
    workflow_id: str,
    selector_id: str,
    render_id: str,
    model_id: str,
    model_filename: str,
    adapter_id: str,
    expected_capability_ids: list[str] | None = None,
    expected_pipeline_preset_ids: list[str] | None = None,
) -> None:
    if (
        render.workflow_version_id != workflow_id
        or list(render.required_models_json or ()) != [model_filename]
        or list(render.required_custom_nodes_json or ()) != ["MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"]
        or list(render.capability_ids_json or ()) != list(expected_capability_ids or ())
        or video.workflow_selector_id != selector_id
        or video.workflow_version_id != workflow_id
        or video.render_profile_id != render_id
        or list(video.generation_model_ids_json or ()) != [model_id]
        or list(video.adapter_ids_json or ()) != [adapter_id]
        or list(video.pipeline_preset_ids_json or ()) != list(expected_pipeline_preset_ids or ())
        or list(video.supported_binding_roles_json or ()) != ["first_frame", "last_frame"]
        or list(video.supported_codecs_json or ()) != ["h264"]
        or bool(video.supports_audio) is not True
        or bool(video.supports_poster) is not True
    ):
        raise ValueError("existing candidate row payload does not match the canonical plan")


async def stage_candidate_rows(session: Any, *, plan: Mapping[str, Any], scope: Any) -> dict[str, Any]:
    """Add disabled/unverified candidate rows without touching existing rows."""

    from generation_studio.models import (
        RenderProfileRecord,
        VideoProfileRecord,
        WorkflowCapability,
        WorkflowVersion,
    )
    from sqlalchemy import select

    selector = plan.get("selector") if isinstance(plan.get("selector"), Mapping) else {}
    canonical = plan.get("canonical") if isinstance(plan.get("canonical"), Mapping) else {}
    registered = plan.get("registered_workflow") if isinstance(plan.get("registered_workflow"), Mapping) else {}
    workflow_id = str(selector.get("workflow_version_id") or registered.get("workflow_version_id") or "")
    selector_id = str(selector.get("selector_id") or "")
    render_id = str(selector.get("render_profile_id") or "")
    video_id = str(selector.get("video_profile_id") or "")
    if not workflow_id or not selector_id or not render_id or not video_id:
        raise ValueError("stageにはregistered WorkflowVersionとselector IDsが必要です")
    if workflow_selector_id(workflow_id, render_id) != selector_id:
        raise ValueError("selector IDが既存core formulaと不一致です")
    _assert_selector_allowlist(selector_id)
    canonical_hash = _require_sha(canonical.get("compiled_graph_hash"), "canonical graph")
    source = plan.get("source") if isinstance(plan.get("source"), Mapping) else {}
    model_filename = str(source.get("model_filename") or "")
    model_id = _safe_id(str(source.get("model_id") or ""), prefix="gmd_")
    adapter_id = str((plan.get("staging_rows") or {}).get("video_profile", {}).get("adapter_ids_json", [DEFAULT_ADAPTER_ID])[0])
    staging_rows = plan.get("staging_rows") if isinstance(plan.get("staging_rows"), Mapping) else {}
    staging_render = staging_rows.get("render_profile") if isinstance(staging_rows.get("render_profile"), Mapping) else {}
    staging_video = staging_rows.get("video_profile") if isinstance(staging_rows.get("video_profile"), Mapping) else {}
    workflow = await session.scalar(
        select(WorkflowVersion).where(
            WorkflowVersion.id == workflow_id,
            WorkflowVersion.workspace_id == scope.workspace_id,
            WorkflowVersion.project_id == scope.project_id,
        )
    )
    if workflow is None or not bool(workflow.immutable) or str(workflow.compiled_graph_hash) != canonical_hash:
        raise ValueError("registered WorkflowVersionがcanonical immutable graphと一致しません")

    render = await session.scalar(
        select(RenderProfileRecord).where(
            RenderProfileRecord.id == render_id,
            RenderProfileRecord.workspace_id == scope.workspace_id,
            RenderProfileRecord.project_id == scope.project_id,
        ).with_for_update()
    )
    if render is None:
        render = RenderProfileRecord(
            id=render_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            label="MiniMax H3 FL2VA / canonical bound candidate",
            workflow_version_id=workflow_id,
            required_models_json=[model_filename],
            required_custom_nodes_json=["MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"],
            capability_ids_json=[],
            enabled=False,
            verification="unverified",
            evidence_json={"source": "fl2va_operator_candidate", "compiled_graph_hash": canonical_hash, "model_id": model_id},
        )
        session.add(render)
    elif bool(render.enabled) or str(render.verification) != "unverified" or str((render.evidence_json or {}).get("compiled_graph_hash") or "") not in {"", canonical_hash}:
        raise ValueError("existing RenderProfile ID is not an untouched disabled candidate")

    video = await session.scalar(
        select(VideoProfileRecord).where(
            VideoProfileRecord.id == video_id,
            VideoProfileRecord.workspace_id == scope.workspace_id,
            VideoProfileRecord.project_id == scope.project_id,
        ).with_for_update()
    )
    if video is None:
        video = VideoProfileRecord(
            id=video_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            label="MiniMax H3 FL2VA / canonical bound candidate",
            purpose="video_prompt",
            workflow_selector_id=selector_id,
            workflow_version_id=workflow_id,
            render_profile_id=render_id,
            generation_model_ids_json=[model_id],
            adapter_ids_json=[adapter_id],
            pipeline_preset_ids_json=[],
            supported_binding_roles_json=["first_frame", "last_frame"],
            supported_codecs_json=["h264"],
            supports_audio=True,
            supports_poster=True,
            verification="unverified",
            enabled=False,
        )
        session.add(video)
    elif bool(video.enabled) or str(video.verification) != "unverified":
        raise ValueError("existing VideoProfile ID is not an untouched disabled candidate")
    if video is not None and render is not None and render.id == render_id and video.id == video_id:
        _assert_candidate_row_payload(
            render=render,
            video=video,
            workflow_id=workflow_id,
            selector_id=selector_id,
            render_id=render_id,
            model_id=model_id,
            model_filename=model_filename,
            adapter_id=adapter_id,
            expected_capability_ids=list(staging_render.get("capability_ids_json") or ()),
            expected_pipeline_preset_ids=list(staging_video.get("pipeline_preset_ids_json") or ()),
        )

    runtime = await session.scalar(
        select(WorkflowCapability).where(
            WorkflowCapability.workflow_version_id == workflow_id,
            WorkflowCapability.capability == "runtime_smoke",
        ).with_for_update()
    )
    if runtime is None:
        runtime = WorkflowCapability(
            id=f"wfc_fl2va_runtime_{workflow_id.removeprefix('wfv_')}",
            workflow_version_id=workflow_id,
            capability="runtime_smoke",
            available=False,
            evidence_json={"status": "candidate", "compiled_graph_hash": canonical_hash, "selector_id": selector_id},
        )
        session.add(runtime)
    elif bool(runtime.available) or str((runtime.evidence_json or {}).get("status") or "") == "verified":
        raise ValueError("runtime_smoke already contains verified evidence; use promote path")
    return {"render_profile_id": render_id, "video_profile_id": video_id, "selector_id": selector_id, "workflow_version_id": workflow_id, "status": "STAGED_DISABLED_UNVERIFIED"}


def _ordered_union(values: Any, additions: list[str]) -> list[str]:
    result: list[str] = []
    for value in [*(values or ()), *additions]:
        text = str(value)
        if text and text not in result:
            result.append(text)
    return result


async def promote_candidate_rows(
    session: Any,
    *,
    plan: Mapping[str, Any],
    scope: Any,
    runtime_receipt: Mapping[str, Any],
    verify_request: Mapping[str, Any],
    strict_evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically attach strict FL2VA proof and enable only candidate rows."""

    from generation_studio.models import (
        RenderProfileRecord,
        VideoCapabilityRecord,
        VideoProfileRecord,
        WorkflowCapability,
        WorkflowDefinition,
        WorkflowVersion,
    )
    from generation_studio.video_mode_evidence import verify_fl2va_registry_evidence
    from sqlalchemy import select

    selector = plan.get("selector") if isinstance(plan.get("selector"), Mapping) else {}
    canonical = plan.get("canonical") if isinstance(plan.get("canonical"), Mapping) else {}
    workflow_id = str(selector.get("workflow_version_id") or "")
    selector_id = str(selector.get("selector_id") or "")
    render_id = str(selector.get("render_profile_id") or "")
    video_id = str(selector.get("video_profile_id") or "")
    canonical_hash = _require_sha(canonical.get("compiled_graph_hash"), "canonical graph")
    if not workflow_id or not selector_id or not render_id or not video_id:
        raise ValueError("promotion IDsが未確定です")
    if workflow_selector_id(workflow_id, render_id) != selector_id:
        raise ValueError("selector IDが既存core formulaと不一致です")
    _assert_selector_allowlist(selector_id)
    if str(verify_request.get("workflow_version_id") or workflow_id) != workflow_id:
        raise ValueError("generic verify request WorkflowVersionが不一致です")
    if verify_request.get("source_hash") != canonical_hash or verify_request.get("compiled_graph_hash") != canonical_hash:
        raise ValueError("generic verify request graph hashが不一致です")
    source = plan.get("source") if isinstance(plan.get("source"), Mapping) else {}
    if (
        str(runtime_receipt.get("model_id") or "") != str(source.get("model_id") or "")
        or str(runtime_receipt.get("model_filename") or "") != str(source.get("model_filename") or "")
        or str(runtime_receipt.get("model_checksum") or "") != str(source.get("model_checksum") or "")
        or str(runtime_receipt.get("source_graph_hash") or "") != canonical_hash
        or str(runtime_receipt.get("applied_graph_hash") or "") != canonical_hash
        or str(runtime_receipt.get("gpu_device") or "") != "cuda:0"
    ):
        raise ValueError("strict FL2VA receipt does not match candidate pins")

    workflow = await session.scalar(
        select(WorkflowVersion).where(
            WorkflowVersion.id == workflow_id,
            WorkflowVersion.workspace_id == scope.workspace_id,
            WorkflowVersion.project_id == scope.project_id,
        ).with_for_update()
    )
    if workflow is None or not bool(workflow.immutable) or str(workflow.compiled_graph_hash) != canonical_hash:
        raise ValueError("WorkflowVersion immutable graph gate failed")
    definition = await session.scalar(
        select(WorkflowDefinition).where(
            WorkflowDefinition.id == workflow.definition_id,
            WorkflowDefinition.workspace_id == scope.workspace_id,
            WorkflowDefinition.project_id == scope.project_id,
        ).with_for_update()
    )
    if definition is None:
        raise ValueError("WorkflowDefinitionが見つかりません")
    render = await session.scalar(
        select(RenderProfileRecord).where(
            RenderProfileRecord.id == render_id,
            RenderProfileRecord.workspace_id == scope.workspace_id,
            RenderProfileRecord.project_id == scope.project_id,
        ).with_for_update()
    )
    video = await session.scalar(
        select(VideoProfileRecord).where(
            VideoProfileRecord.id == video_id,
            VideoProfileRecord.workspace_id == scope.workspace_id,
            VideoProfileRecord.project_id == scope.project_id,
        ).with_for_update()
    )
    runtime = await session.scalar(
        select(WorkflowCapability).where(
            WorkflowCapability.workflow_version_id == workflow_id,
            WorkflowCapability.capability == "runtime_smoke",
        ).with_for_update()
    )
    if render is None or video is None or runtime is None:
        raise ValueError("candidate rows are not staged")
    if render.enabled or render.verification != "unverified" or video.enabled or video.verification != "unverified":
        raise ValueError("candidate rows are already promoted or were modified")
    source = plan.get("source") if isinstance(plan.get("source"), Mapping) else {}
    expected_model_id = str(source.get("model_id") or "")
    expected_model_filename = str(source.get("model_filename") or "")
    expected_model_sha = str(source.get("model_checksum") or "")
    staging_rows = plan.get("staging_rows") if isinstance(plan.get("staging_rows"), Mapping) else {}
    staging_render = staging_rows.get("render_profile") if isinstance(staging_rows.get("render_profile"), Mapping) else {}
    staging_video = staging_rows.get("video_profile") if isinstance(staging_rows.get("video_profile"), Mapping) else {}
    expected_adapter = str((staging_video.get("adapter_ids_json") or [DEFAULT_ADAPTER_ID])[0])
    _assert_candidate_row_payload(
        render=render,
        video=video,
        workflow_id=workflow_id,
        selector_id=selector_id,
        render_id=render_id,
        model_id=expected_model_id,
        model_filename=expected_model_filename,
        adapter_id=expected_adapter,
        expected_capability_ids=list(staging_render.get("capability_ids_json") or ()),
        expected_pipeline_preset_ids=list(staging_video.get("pipeline_preset_ids_json") or ()),
    )

    strict_source = dict(strict_evidence or runtime_receipt)
    authority_selector = {
        **strict_source,
        "selector_id": selector_id,
        "workflow_version_id": workflow_id,
        "model_id": expected_model_id,
        "model_filename": expected_model_filename,
        "model_checksum": expected_model_sha,
        "node_pins": list(canonical.get("node_pins") or ()),
        "verified": True,
    }
    authority_workflow = {"id": workflow_id, "immutable": True, "compiled_graph_hash": canonical_hash}
    dto = verify_fl2va_registry_evidence(
        selector=authority_selector,
        workflow_version=authority_workflow,
        evidence=strict_source,
    )
    strict = dto.model_dump(mode="json")
    runtime.available = True
    runtime.evidence_json = {
        "status": "verified",
        "source": "fl2va_operator_runtime",
        "video_mode_evidence": strict,
        "verified_video_modes": ["FL2VA"],
    }
    definition.active_version_id = workflow_id
    render.enabled = True
    render.verification = "verified"
    render.evidence_json = {
        **dict(render.evidence_json or {}),
        "source": "fl2va_operator_runtime",
        "compiled_graph_hash": canonical_hash,
        "selector_id": selector_id,
        "video_mode_evidence": strict,
    }
    video.enabled = True
    video.verification = "verified"

    capability_names = ["image_to_video", "poster_generation", "cancel", "retry"]
    capabilities = list(
        await session.scalars(
            select(VideoCapabilityRecord).where(
                VideoCapabilityRecord.workspace_id == scope.workspace_id,
                VideoCapabilityRecord.project_id == scope.project_id,
                VideoCapabilityRecord.name.in_(capability_names),
            ).with_for_update()
        )
    )
    if len({str(row.name) for row in capabilities}) != len(capability_names):
        raise ValueError("existing standard video capabilities are incomplete")
    capability_ids: list[str] = []
    for capability in capabilities:
        capability.workflow_selector_ids_json = _ordered_union(capability.workflow_selector_ids_json, [selector_id])
        capability.workflow_version_ids_json = _ordered_union(capability.workflow_version_ids_json, [workflow_id])
        capability.render_profile_ids_json = _ordered_union(capability.render_profile_ids_json, [render_id])
        capability.generation_model_ids_json = _ordered_union(capability.generation_model_ids_json, [expected_model_id])
        capability.adapter_ids_json = _ordered_union(capability.adapter_ids_json, [expected_adapter])
        capability_ids.append(str(capability.id))
    render.capability_ids_json = _ordered_union(render.capability_ids_json, capability_ids)
    await session.flush()
    return {"status": "PROMOTED", "workflow_version_id": workflow_id, "selector_id": selector_id, "render_profile_id": render_id, "video_profile_id": video_id, "verified_video_modes": ["FL2VA"]}


def _http_json(base_url: str, path: str) -> Any:
    request = Request(f"{base_url.rstrip('/')}{path}", headers={"Accept": "application/json"}, method="GET")
    with urlopen(request, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def _http_bytes(base_url: str, path: str) -> bytes:
    request = Request(f"{base_url.rstrip('/')}{path}", headers={"Accept": "video/*,application/octet-stream"}, method="GET")
    with urlopen(request, timeout=120) as response:
        return response.read()


def _model_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def _stage_database(*, config_path: Path, plan: Mapping[str, Any]) -> dict[str, Any]:
    from generation_studio.database import create_engine, create_session_factory

    config, scope = _server_issued_scope(config_path, require_write=True)
    engine = create_engine(_database_url(config))
    factory = create_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            result = await stage_candidate_rows(session, plan=plan, scope=scope)
        return result
    finally:
        await engine.dispose()


async def _promote_database(
    *,
    config_path: Path,
    plan: Mapping[str, Any],
    runtime_receipt: Mapping[str, Any],
    verify_request: Mapping[str, Any],
    strict_evidence: Mapping[str, Any],
    comfy_url: str,
    idempotency_key: str,
) -> dict[str, Any]:
    """Run Registry preflight and the generic verify's pure gate atomically."""

    from generation_studio.comfy import HttpComfyAdapter
    from generation_studio.database import create_engine, create_session_factory
    from generation_studio.models import WorkflowVersion
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from generation_studio.video_mode_evidence import verified_video_modes_from_registry
    from generation_studio.workflow import PostgresWorkflowRegistry, _verify_runtime_evidence
    from sqlalchemy import select

    config, scope = _server_issued_scope(config_path, require_write=True)
    engine = create_engine(_database_url(config))
    factory = create_session_factory(engine)
    workflow_id = str((plan.get("selector") or {}).get("workflow_version_id") or "")
    if not workflow_id:
        raise ValueError("promotion WorkflowVersionが未確定です")
    try:
        registry = PostgresWorkflowRegistry(factory)
        adapter = HttpComfyAdapter(comfy_url)
        # ``validate`` is the existing Registry preflight.  The runtime
        # history/bytes verifier below is the same pure gate used by the
        # generic ``verify`` implementation; its result and candidate row
        # promotion share one SQLAlchemy transaction.
        del idempotency_key
        await registry.validate(scope, workflow_id, adapter=adapter)
        async with factory() as session, session.begin():
            version = await session.scalar(
                select(WorkflowVersion).where(
                    WorkflowVersion.id == workflow_id,
                    WorkflowVersion.workspace_id == scope.workspace_id,
                    WorkflowVersion.project_id == scope.project_id,
                ).with_for_update()
            )
            if version is None:
                raise ValueError("promotion WorkflowVersionが見つかりません")
            generic_checked = await _verify_runtime_evidence(
                {
                    "workflow_version_id": version.id,
                    "compiled_graph_hash": version.compiled_graph_hash,
                    "definition_hash": version.definition_hash,
                    "studio_definition": dict(version.studio_definition_json or {}),
                },
                dict(verify_request),
                adapter,
                scope=scope,
            )
            if str(generic_checked.get("output_sha256") or "") != str(strict_evidence.get("output_sha256") or ""):
                raise ValueError("generic runtime verifier output SHA differs from strict FL2VA proof")
            result = await promote_candidate_rows(
                session,
                plan=plan,
                scope=scope,
                runtime_receipt=runtime_receipt,
                verify_request=verify_request,
                strict_evidence=strict_evidence,
            )
            selector_id = str((plan.get("selector") or {}).get("selector_id") or "")
            model_id = str((plan.get("source") or {}).get("model_id") or "")
            adapter_id = str(((plan.get("staging_rows") or {}).get("video_profile") or {}).get("adapter_ids_json", [DEFAULT_ADAPTER_ID])[0])
            allowlist = {item.strip() for item in os.environ.get("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "").split(",") if item.strip()}

            from contextlib import asynccontextmanager

            @asynccontextmanager
            async def same_session_factory() -> Any:
                yield session

            video_registry = PostgresVideoWorkflowRegistry(same_session_factory, allowed_selector_ids=allowlist)
            resolved = await video_registry.resolve_video_selector(scope, selector_id, workflow_version_id=workflow_id, model_id=model_id, adapter_id=adapter_id)
            modes = verified_video_modes_from_registry(
                selector=resolved,
                workflow_version={"id": workflow_id, "immutable": True, "compiled_graph_hash": strict_evidence["compiled_graph_hash"]},
            )
            if modes != ("FL2VA",):
                raise ValueError("post-promotion Registry DTO did not read back verified FL2VA")
            result["registry_readback"] = {"selector_id": resolved.selector_id, "workflow_version_id": resolved.workflow_version_id, "verified_video_modes": list(modes)}
            return result
    finally:
        await engine.dispose()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-plan", type=Path, required=True)
    parser.add_argument("--source-graph", type=Path, required=True)
    parser.add_argument("--first-image-name", required=True)
    parser.add_argument("--last-image-name", required=True)
    parser.add_argument("--render-profile-id", default=DEFAULT_RENDER_PROFILE_ID)
    parser.add_argument("--video-profile-id", default=DEFAULT_VIDEO_PROFILE_ID)
    parser.add_argument("--adapter-id", default=DEFAULT_ADAPTER_ID)
    parser.add_argument("--registered-workflow-version-id", default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--canonical-graph-output", type=Path, default=None)
    parser.add_argument("--operator-bundle-output", type=Path, default=None)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stage", action="store_true", help="add disabled/unverified candidate rows")
    modes.add_argument("--promote", action="store_true", help="verify and atomically promote after strict runtime recheck")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--runtime-receipt", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--first-input-path", type=Path, default=None)
    parser.add_argument("--last-input-path", type=Path, default=None)
    parser.add_argument("--output-media", type=Path, default=None)
    parser.add_argument("--comfy-url", default=DEFAULT_COMFY_URL)
    parser.add_argument("--idempotency-key", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if (args.stage or args.promote) and not args.registered_workflow_version_id:
            raise ValueError("--stage/--promoteには新規registered WorkflowVersion IDが必要です")
        payload = build_canonical_plan(
            candidate_plan_path=args.candidate_plan,
            source_graph_path=args.source_graph,
            first_image_name=args.first_image_name,
            last_image_name=args.last_image_name,
            render_profile_id=args.render_profile_id,
            video_profile_id=args.video_profile_id,
            adapter_id=args.adapter_id,
            registered_workflow_version_id=args.registered_workflow_version_id,
            seed=args.seed,
        )
        output = args.output.resolve()
        local_root = (REPO_ROOT / ".runtime").resolve()
        if not output.is_relative_to(local_root):
            raise ValueError("plan outputはrepo内.localに限定されます")
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
        if args.canonical_graph_output is not None:
            graph_output = args.canonical_graph_output.resolve()
            if not graph_output.is_relative_to(local_root):
                raise ValueError("canonical graph outputはrepo内.localに限定されます")
            graph_output.parent.mkdir(parents=True, exist_ok=True)
            graph_temp = graph_output.with_suffix(graph_output.suffix + ".tmp")
            graph_temp.write_text(json.dumps(payload["canonical"]["graph"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            graph_temp.replace(graph_output)
        if args.operator_bundle_output is not None:
            bundle_output = args.operator_bundle_output.resolve()
            if not bundle_output.is_relative_to(local_root):
                raise ValueError("operator bundle outputはrepo内.localに限定されます")
            bundle_output.parent.mkdir(parents=True, exist_ok=True)
            bundle_temp = bundle_output.with_suffix(bundle_output.suffix + ".tmp")
            bundle_temp.write_text(json.dumps(build_operator_bundle(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            bundle_temp.replace(bundle_output)
        operation: dict[str, Any] | None = None
        if args.stage:
            operation = asyncio.run(
                _stage_database(
                    config_path=args.config,
                    plan=payload,
                )
            )
        elif args.promote:
            if args.runtime_receipt is None or args.model_path is None or args.first_input_path is None or args.last_input_path is None:
                raise ValueError("--promoteにはruntime receipt/model/first input/last inputが必要です")
            receipt = _load_json(args.runtime_receipt)
            if not args.model_path.is_file():
                raise ValueError("model pathがありません")
            if not args.first_input_path.is_file() or not args.last_input_path.is_file():
                raise ValueError("stage済みfirst/last input bytesがありません")
            prompt_id = str(receipt.get("receipt_id") or "")
            if not prompt_id:
                raise ValueError("runtime receipt IDがありません")
            history_payload = _http_json(args.comfy_url, f"/history/{prompt_id}")
            history_item = _history_item(history_payload, prompt_id)
            verifier = _load_operator_module()
            output_reference = verifier._history_output(history_item)
            output_bytes = _http_bytes(args.comfy_url, f"/view?{urlencode(output_reference)}")
            output_media = (args.output_media or (REPO_ROOT / ".runtime" / "video-provision-fl2va" / f"fl2va-{prompt_id}.mp4")).resolve()
            if not output_media.is_relative_to((REPO_ROOT / ".runtime").resolve()):
                raise ValueError("promote outputはrepo内.localに限定されます")
            output_media.parent.mkdir(parents=True, exist_ok=True)
            output_media.write_bytes(output_bytes)
            ffprobe_metadata = verifier._probe_video(output_media)
            input_sha256 = {"first_frame": _model_sha256(args.first_input_path), "last_frame": _model_sha256(args.last_input_path)}
            verify_request = validate_promotion_inputs(
                plan=payload,
                runtime_receipt=receipt,
                history=history_payload,
                output_bytes=output_bytes,
                ffprobe_metadata=ffprobe_metadata,
                model_sha256=_model_sha256(args.model_path),
                expected_input_sha256=input_sha256,
            )
            strict_evidence = build_strict_runtime_evidence(
                plan=payload,
                runtime_receipt=receipt,
                verify_request=verify_request,
                input_sha256=input_sha256,
                output_metadata=ffprobe_metadata,
            )
            operation = asyncio.run(
                _promote_database(
                    config_path=args.config,
                    plan=payload,
                    runtime_receipt=receipt,
                    verify_request=verify_request,
                    strict_evidence=strict_evidence,
                    comfy_url=args.comfy_url,
                    idempotency_key=args.idempotency_key or f"fl2va-promote-{payload['canonical']['compiled_graph_hash'][:32]}",
                )
            )
    except Exception as exc:  # noqa: BLE001 - operator output remains bounded
        print(json.dumps({"status": "BLOCKED", "reason": type(exc).__name__, "secret_free": True}, ensure_ascii=False))
        return 2
    print(json.dumps({"status": payload["status"], "output": str(output), "compiled_graph_hash": payload["canonical"]["compiled_graph_hash"], "selector_id": payload["selector"]["selector_id"], "operation": operation, "write_performed": bool(args.stage or args.promote), "upload_performed": False, "promotion_performed": bool(args.promote)}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
