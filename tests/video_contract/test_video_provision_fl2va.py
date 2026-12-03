from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "video-provision-fl2va.py"
spec = importlib.util.spec_from_file_location("video_provision_fl2va_test_module", SCRIPT)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
LOCAL_SCRIPT = ROOT / "scripts" / "video-provision-local.py"
local_spec = importlib.util.spec_from_file_location("video_provision_local_shared_test_module", LOCAL_SCRIPT)
assert local_spec is not None and local_spec.loader is not None
local_module = importlib.util.module_from_spec(local_spec)
local_spec.loader.exec_module(local_module)


@pytest.fixture
def repo_local_fixture_root() -> Path:
    root = ROOT / ".runtime" / "video-provision-fl2va" / "test-fixtures" / f"case-{uuid4().hex}"
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _build(repo_local_fixture_root: Path, **overrides: object) -> dict[str, object]:
    model_filename = "minimax_h3_fl2va_pruned_int8_convrot.official-comfyorg-e889202c.safetensors"
    graph: dict[str, object] = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": model_filename, "weight_dtype": "default"}},
        "6": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {"width": 768, "height": 768, "length": 39, "prompt": "neutral"}},
        "14": {"class_type": "DaSiWa_EnhancedVideoCombine", "inputs": {"codec": "H.264", "images": ["6", 0], "frame_rate": 24.0}},
    }
    graph_hash = module._sha256(graph)
    plan = {
        "schema_version": "fl2va-recovery-candidate.v1",
        "source": {"workflow_version_id": "wfv_source_20261015", "compiled_graph_hash": "0" * 64},
        "candidate": {
            "definition_id": "wfd_candidate_20261015",
            "model_id": "gmd_48510cf1ad606e87285671aeb7a52e77",
            "model_filename": model_filename,
            "model_sha256": "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a",
            "compiled_graph_hash": graph_hash,
        },
        "created": {"workflow_version_id": "wfv_candidate_20261015", "workflow_definition_id": "wfd_candidate_20261015", "compiled_graph_hash": graph_hash},
        "planned_runtime_proof": {"neutral_prompt": "neutral"},
    }
    plan_path = repo_local_fixture_root / "candidate-plan.json"
    graph_path = repo_local_fixture_root / "candidate-graph.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    graph_path.write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")
    values: dict[str, object] = {
        "candidate_plan_path": plan_path,
        "source_graph_path": graph_path,
        "first_image_name": "first_frame.png",
        "last_image_name": "last_frame.png",
    }
    values.update(overrides)
    return module.build_canonical_plan(**values)


def test_canonical_rebind_is_hash_stable_and_does_not_write_or_upload(repo_local_fixture_root: Path) -> None:
    plan = _build(repo_local_fixture_root)

    assert plan["status"] == "READY_FOR_REGISTERED_WFV"
    assert plan["canonical"]["rebind_hash_stable"] is True
    assert plan["canonical"]["compiled_graph_hash"] == plan["canonical"]["rebound_graph_hash"]
    assert plan["canonical"]["compiled_graph_hash"] != plan["source"]["candidate_graph_hash"]
    assert plan["selector"]["selector_id"] is None
    assert plan["write_performed"] is False
    assert plan["upload_performed"] is False
    assert plan["promotion_performed"] is False


def test_selector_and_staging_rows_bind_to_the_returned_workflow_version(repo_local_fixture_root: Path) -> None:
    workflow_id = "wfv_canonical_bound_20261015"
    plan = _build(repo_local_fixture_root, registered_workflow_version_id=workflow_id)
    from generation_studio.core import _workflow_selector_id

    expected_selector = module.workflow_selector_id(workflow_id, "rpf_h3_fl2va_recovery_20261015")
    assert expected_selector == _workflow_selector_id(workflow_id, "rpf_h3_fl2va_recovery_20261015")
    assert plan["status"] == "READY_FOR_OPERATOR_GPU_PROOF"
    assert plan["selector"]["selector_id"] == expected_selector
    assert plan["selector"]["workflow_version_id"] == workflow_id
    assert plan["registered_workflow"]["workflow_version_id"] == workflow_id
    assert plan["registered_workflow"]["payload"]["api_graph"] == plan["canonical"]["graph"]
    assert plan["staging_rows"]["render_profile"]["enabled"] is False
    assert plan["staging_rows"]["render_profile"]["verification"] == "unverified"
    assert plan["staging_rows"]["video_profile"]["enabled"] is False
    assert plan["staging_rows"]["video_profile"]["verification"] == "unverified"
    assert plan["staging_rows"]["video_profile"]["workflow_selector_id"] == expected_selector


def _promotion_inputs(plan: dict[str, object]) -> tuple[dict[str, object], dict[str, object], bytes, dict[str, object]]:
    output_bytes = b"synthetic-h264-output"
    output_sha = hashlib.sha256(output_bytes).hexdigest()
    canonical_hash = plan["canonical"]["compiled_graph_hash"]
    source = plan["source"]
    selector = plan["selector"]
    receipt = {
        "status": "verified",
        "result": "PASS",
        "receipt_id": "p_fl2va_test_01",
        "selector_id": selector["selector_id"],
        "workflow_version_id": selector["workflow_version_id"],
        "compiled_graph_hash": canonical_hash,
        "source_graph_hash": canonical_hash,
        "applied_graph_hash": canonical_hash,
        "model_id": source["model_id"],
        "model_filename": source["model_filename"],
        "model_checksum": source["model_checksum"],
        "input_sha256": {"first_frame": "1" * 64, "last_frame": "2" * 64},
        "output_sha256": output_sha,
        "output_metadata": {"codec": "h264", "width": 1344, "height": 768, "frame_count": 39, "fps": 24, "duration_ms": 1625},
        "gpu_device": "cuda:0",
        "gpu_profile": "rtx5090-h3-fl2va-short",
        "mode": "FL2VA",
        "node_pins": plan["canonical"]["node_pins"],
    }
    history = {
        receipt["receipt_id"]: {
            "status": {"status_str": "success", "completed": True},
            "provider_graph_hash": canonical_hash,
            "outputs": {"14": {"videos": [{"filename": "fl2va.mp4", "subfolder": "", "type": "output"}]}},
        }
    }
    metadata = {"codec": "h264", "width": 1344, "height": 768, "frame_count": 39, "fps": 24, "duration_ms": 1625}
    return receipt, history, output_bytes, metadata


def test_promotion_gate_requires_strict_receipt_history_and_bytes(repo_local_fixture_root: Path) -> None:
    plan = _build(repo_local_fixture_root, registered_workflow_version_id="wfv_canonical_bound_20261015")
    receipt, history, output_bytes, metadata = _promotion_inputs(plan)

    verify_request = module.validate_promotion_inputs(
        plan=plan,
        runtime_receipt=receipt,
        history=history,
        output_bytes=output_bytes,
        ffprobe_metadata=metadata,
        model_sha256=receipt["model_checksum"],
    )

    assert verify_request["compiled_graph_hash"] == plan["canonical"]["compiled_graph_hash"]
    assert verify_request["output_reference"]["filename"] == "fl2va.mp4"


@pytest.mark.parametrize("mutation", ["graph", "history", "input", "model", "device", "gpu_profile", "node_pins", "ffprobe", "codec", "output"])
def test_promotion_gate_rejects_missing_or_mismatched_evidence(repo_local_fixture_root: Path, mutation: str) -> None:
    plan = _build(repo_local_fixture_root, registered_workflow_version_id="wfv_canonical_bound_20261015")
    receipt, history, output_bytes, metadata = _promotion_inputs(plan)
    if mutation == "graph":
        receipt["applied_graph_hash"] = "f" * 64
    elif mutation == "history":
        history[receipt["receipt_id"]]["status"] = {"status_str": "failed", "completed": False}
    elif mutation == "input":
        receipt["input_sha256"] = {"first_frame": "0" * 64}
    elif mutation == "model":
        receipt["model_checksum"] = "f" * 64
    elif mutation == "device":
        receipt["gpu_device"] = "cuda:1"
    elif mutation == "gpu_profile":
        receipt["gpu_profile"] = "other-gpu-profile"
    elif mutation == "node_pins":
        receipt["node_pins"] = ["tampered"]
    elif mutation == "ffprobe":
        metadata["width"] = 768
    elif mutation == "codec":
        receipt["output_metadata"]["codec"] = "h265"
        metadata["codec"] = "h265"
    else:
        output_bytes = b"different-output"

    with pytest.raises(ValueError):
        module.validate_promotion_inputs(
            plan=plan,
            runtime_receipt=receipt,
            history=history,
            output_bytes=output_bytes,
            ffprobe_metadata=metadata,
            model_sha256=("f" * 64 if mutation == "model" else _promotion_inputs(plan)[0]["model_checksum"]),
        )


def test_promotion_gate_rejects_selector_formula_and_nonempty_allowlist(repo_local_fixture_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    plan = _build(repo_local_fixture_root, registered_workflow_version_id="wfv_canonical_bound_20261015")
    receipt, history, output_bytes, metadata = _promotion_inputs(plan)
    plan["selector"]["selector_id"] = "wsl_tampered_selector"
    receipt["selector_id"] = "wsl_tampered_selector"
    with pytest.raises(ValueError):
        module.validate_promotion_inputs(
            plan=plan,
            runtime_receipt=receipt,
            history=history,
            output_bytes=output_bytes,
            ffprobe_metadata=metadata,
            model_sha256=receipt["model_checksum"],
        )

    plan = _build(repo_local_fixture_root, registered_workflow_version_id="wfv_canonical_bound_20261015")
    receipt, history, output_bytes, metadata = _promotion_inputs(plan)
    monkeypatch.setenv("GENERATION_STUDIO_VERIFIED_VIDEO_SELECTOR_IDS", "wsl_other_selector")
    with pytest.raises(ValueError):
        module.validate_promotion_inputs(
            plan=plan,
            runtime_receipt=receipt,
            history=history,
            output_bytes=output_bytes,
            ffprobe_metadata=metadata,
            model_sha256=receipt["model_checksum"],
        )


def test_existing_candidate_row_payload_mismatch_is_rejected() -> None:
    render = SimpleNamespace(
        workflow_version_id="wfv_expected",
        required_models_json=["expected.safetensors"],
        required_custom_nodes_json=["MiniMaxH3ImageToVideo", "DaSiWa_EnhancedVideoCombine"],
        capability_ids_json=[],
    )
    video = SimpleNamespace(
        workflow_selector_id="wsl_expected",
        workflow_version_id="wfv_expected",
        render_profile_id="rpf_expected",
        generation_model_ids_json=["gmd_expected"],
        adapter_ids_json=["wad_expected"],
        pipeline_preset_ids_json=[],
        supported_binding_roles_json=["first_frame", "last_frame"],
        supported_codecs_json=["h264"],
        supports_audio=True,
        supports_poster=True,
    )
    module._assert_candidate_row_payload(
        render=render,
        video=video,
        workflow_id="wfv_expected",
        selector_id="wsl_expected",
        render_id="rpf_expected",
        model_id="gmd_expected",
        model_filename="expected.safetensors",
        adapter_id="wad_expected",
    )
    video.adapter_ids_json = ["wad_other"]
    with pytest.raises(ValueError):
        module._assert_candidate_row_payload(
            render=render,
            video=video,
            workflow_id="wfv_expected",
            selector_id="wsl_expected",
            render_id="rpf_expected",
            model_id="gmd_expected",
            model_filename="expected.safetensors",
            adapter_id="wad_expected",
        )


def test_shared_bootstrap_scope_uses_server_issued_owner_scope() -> None:
    config = {"workspace_id": "wsp_target_scope", "project_id": "prj_target_scope"}
    session = {
        "principal_id": "prn_server_owner",
        "session_id": "ses_server_owner",
        "workspace_id": "wsp_target_scope",
        "project_id": "prj_target_scope",
        "role": "owner",
    }
    scope = local_module._scope_from_bootstrap_session(config, session, require_write=True)

    assert scope.principal_id == "prn_server_owner"
    assert scope.session_id == "ses_server_owner"
    assert scope.role.value == "owner"


def test_shared_bootstrap_scope_rejects_wrong_target_or_write_role() -> None:
    config = {"workspace_id": "wsp_target_scope", "project_id": "prj_target_scope"}
    wrong_target = {
        "principal_id": "prn_server_owner",
        "session_id": "ses_server_owner",
        "workspace_id": "wsp_other_scope",
        "project_id": "prj_target_scope",
        "role": "owner",
    }
    with pytest.raises(RuntimeError):
        local_module._scope_from_bootstrap_session(config, wrong_target, require_write=True)

    viewer = {**wrong_target, "workspace_id": "wsp_target_scope", "role": "viewer"}
    with pytest.raises(RuntimeError):
        local_module._scope_from_bootstrap_session(config, viewer, require_write=True)


def test_db_identifier_length_is_capped_at_64() -> None:
    assert module._safe_id("rpf_" + "a" * 60, prefix="rpf_")
    with pytest.raises(ValueError):
        module._safe_id("rpf_" + "a" * 61, prefix="rpf_")
