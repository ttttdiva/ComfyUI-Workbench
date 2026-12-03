"""Standalone FL2VA mode promotion and binder gate contracts."""

from __future__ import annotations

import copy

import pytest
from generation_studio.h3_execution import H3ExecutionError, bind_h3_execution_graph
from generation_studio.video_mode_evidence import (
    VideoModeEvidenceError,
    verified_video_modes_from_registry,
    verify_fl2va_evidence,
    verify_fl2va_operator_evidence,
    verify_fl2va_registry_evidence,
)

from tests.backend.test_video_h3_lora import fixture
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph

SHA_FIRST = "a" * 64
SHA_LAST = "b" * 64
SHA_OUTPUT = "c" * 64
GRAPH_SHA = "d" * 64


def _settings() -> dict[str, object]:
    return {
        "width": 1344,
        "height": 768,
        "fps": 24,
        "duration_ms": 1625,
        "codec": "h264",
        "audio": {"enabled": False, "codec": "none"},
    }


def _fl2va_request(*bindings: list[dict[str, object]]) -> dict[str, object]:
    return {
        "purpose": "video_prompt",
        "h3_mode": "FL2VA",
        "prompt": "A neutral locked camera test",
        "media_settings": _settings(),
        "named_inputs": {},
        "asset_bindings": list(bindings),
    }


def _binding(role: str, source_id: str) -> dict[str, object]:
    return {
        "role": role,
        "source_type": "asset",
        "source_id": source_id,
        "source_checksum": SHA_FIRST if role == "first_frame" else SHA_LAST,
    }


def _evidence() -> dict[str, object]:
    return {
        "status": "verified",
        "receipt_status": "succeeded",
        "receipt_id": "prompt_fl2va_contract",
        "selector_id": "wsl_fl2va_contract",
        "workflow_version_id": "wfv_fl2va_contract",
        "compiled_graph_hash": GRAPH_SHA,
        "model_id": "gmd_fl2va_contract",
        "model_filename": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        "model_checksum": "f" * 64,
        "node_pins": ["6|MiniMaxH3ImageToVideo|native-v1"],
        "input_sha256": {"first_frame": SHA_FIRST, "last_frame": SHA_LAST},
        "output_sha256": SHA_OUTPUT,
        "output_metadata": {
            "mime_type": "video/mp4",
            "codec": "h264",
            "width": 1344,
            "height": 768,
            "frame_count": 39,
            "fps": 24,
            "duration_ms": 1625,
        },
        "gpu_device": "cuda:0",
        "gpu_profile": "rtx5090-30gb",
        "mode": "FL2VA",
    }


@pytest.mark.asyncio
async def test_untrusted_client_mode_and_boolean_never_authorize_fl2va() -> None:
    fixture_state = fixture()
    called = False

    async def resolver(*args: object, **kwargs: object) -> tuple[bytes, str]:
        nonlocal called
        called = True
        raise AssertionError("unverified FL2VA must fail before media staging")

    request = _fl2va_request(_binding("first_frame", "ast_first"), _binding("last_frame", "ast_last"))
    request["verified"] = True
    with pytest.raises(H3ExecutionError, match="FL2VA is not verified"):
        await bind_h3_execution_graph(
            h3_native_t2va_graph(),
            request,
            scope=fixture_state.scope,
            adapter=fixture_state.adapter,
            resolve_asset_bytes=resolver,
        )
    assert called is False


@pytest.mark.asyncio
async def test_verified_fl2va_stages_both_frames_only_with_server_allowlist() -> None:
    fixture_state = fixture()
    graph = h3_native_t2va_graph()

    async def resolver(scope: object, *, source_type: str, source_id: str, expected_checksum: str | None = None) -> tuple[bytes, str]:
        return (source_id.encode("ascii"), "image/png")

    bound = await bind_h3_execution_graph(
        graph,
        _fl2va_request(_binding("first_frame", "ast_first"), _binding("last_frame", "ast_last")),
        scope=fixture_state.scope,
        adapter=fixture_state.adapter,
        resolve_asset_bytes=resolver,
        verified_video_modes=("FL2VA",),
    )
    assert bound["6"]["inputs"]["first_frame"][0].startswith("__studio_h3_load_first_frame")
    assert bound["6"]["inputs"]["last_frame"][0].startswith("__studio_h3_load_last_frame")
    assert set(fixture_state.adapter.staged_inputs.values()) == {b"ast_first", b"ast_last"}


@pytest.mark.asyncio
async def test_authorized_fl2va_still_requires_both_frame_roles() -> None:
    fixture_state = fixture()

    async def no_assets(*args: object, **kwargs: object) -> tuple[bytes, str]:
        raise AssertionError("missing frames must fail before staging")

    with pytest.raises(H3ExecutionError, match="first_frame and last_frame"):
        await bind_h3_execution_graph(
            h3_native_t2va_graph(),
            _fl2va_request(_binding("first_frame", "ast_first")),
            scope=fixture_state.scope,
            adapter=fixture_state.adapter,
            resolve_asset_bytes=no_assets,
            verified_video_modes=("FL2VA",),
        )


@pytest.mark.asyncio
async def test_existing_i2va_path_remains_unchanged_when_fl2va_is_allowlisted() -> None:
    fixture_state = fixture()
    graph = h3_native_t2va_graph()

    async def resolver(*args: object, **kwargs: object) -> tuple[bytes, str]:
        return b"first", "image/png"

    original = copy.deepcopy(graph)
    request = dict(_fl2va_request(_binding("first_frame", "ast_first")))
    request["h3_mode"] = "I2VA"
    bound = await bind_h3_execution_graph(
        graph,
        request,
        scope=fixture_state.scope,
        adapter=fixture_state.adapter,
        resolve_asset_bytes=resolver,
        verified_video_modes=("FL2VA",),
    )
    assert bound["6"]["inputs"]["first_frame"][0].startswith("__studio_h3_load_first_frame")
    assert "last_frame" not in bound["6"]["inputs"]
    assert graph == original


def test_fl2va_evidence_requires_receipt_fields_and_authority_match() -> None:
    evidence = _evidence()
    selector = {
        "selector_id": "wsl_fl2va_contract",
        "workflow_version_id": "wfv_fl2va_contract",
        "model_id": "gmd_fl2va_contract",
        "verified": True,
        "evidence": {
            "mode": "FL2VA",
            "compiled_graph_hash": GRAPH_SHA,
            "node_pins": ["6|MiniMaxH3ImageToVideo|native-v1"],
            "model_filename": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "model_checksum": "f" * 64,
            "input_sha256": {"first_frame": SHA_FIRST, "last_frame": SHA_LAST},
            "output_sha256": SHA_OUTPUT,
            "output_metadata": {"mime_type": "video/mp4", "codec": "h264", "width": 1344, "height": 768, "frame_count": 39, "fps": 24, "duration_ms": 1625},
            "gpu_device": "cuda:0",
            "gpu_profile": "rtx5090-30gb",
        },
    }
    workflow = {
        "id": "wfv_fl2va_contract",
        "compiled_graph_hash": GRAPH_SHA,
        "immutable": True,
    }
    dto = verify_fl2va_registry_evidence(selector=selector, workflow_version=workflow, evidence=evidence)
    assert dto.input_sha256 == {"first_frame": SHA_FIRST, "last_frame": SHA_LAST}
    assert verified_video_modes_from_registry(selector=selector, workflow_version=workflow, evidence=evidence) == ("FL2VA",)

    candidate_selector = {**selector, "verified": False}
    candidate = verify_fl2va_operator_evidence(evidence, selector=candidate_selector, workflow_version=workflow)
    assert candidate.model_filename == "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    with pytest.raises(VideoModeEvidenceError, match="selector must be server-verified"):
        verify_fl2va_registry_evidence(selector=candidate_selector, workflow_version=workflow, evidence=evidence)

    mismatch = dict(evidence)
    mismatch["mode"] = "I2VA"
    with pytest.raises(VideoModeEvidenceError, match="mode"):
        verify_fl2va_evidence(mismatch)

    client_only = {"verified": True, "mode": "FL2VA"}
    with pytest.raises(VideoModeEvidenceError):
        verify_fl2va_evidence(client_only)

    bad_workflow = dict(workflow)
    bad_workflow["compiled_graph_hash"] = "e" * 64
    assert verified_video_modes_from_registry(selector=selector, workflow_version=bad_workflow, evidence=evidence) == ()


def test_render_profile_id_cannot_satisfy_missing_gpu_profile_evidence() -> None:
    evidence = _evidence()
    selector = {
        "selector_id": "wsl_fl2va_contract",
        "workflow_version_id": "wfv_fl2va_contract",
        "model_id": "gmd_fl2va_contract",
        "profile_id": "vpf_render_profile_only",
        "verified": True,
        "evidence": {
            "mode": "FL2VA",
            "compiled_graph_hash": GRAPH_SHA,
            "node_pins": ["6|MiniMaxH3ImageToVideo|native-v1"],
            "model_filename": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            "model_checksum": "f" * 64,
            "input_sha256": {"first_frame": SHA_FIRST, "last_frame": SHA_LAST},
            "output_sha256": SHA_OUTPUT,
            "output_metadata": evidence["output_metadata"],
        },
    }
    workflow = {"id": "wfv_fl2va_contract", "compiled_graph_hash": GRAPH_SHA, "immutable": True}
    with pytest.raises(VideoModeEvidenceError, match="GPU evidence is missing"):
        verify_fl2va_registry_evidence(selector=selector, workflow_version=workflow, evidence=evidence)


@pytest.mark.parametrize(
    "metadata",
    [
        {"dummy": 1},
        {"mime_type": "video/mp4", "codec": "h264", "width": 1344, "height": 768, "frame_count": 40, "fps": 24, "duration_ms": 1667},
        {"mime_type": "video/mp4", "codec": "h264", "width": 1344, "height": 768, "frame_count": 39, "fps": 30, "duration_ms": 1300},
    ],
)
def test_fl2va_output_probe_metadata_is_typed_and_temporally_pinned(metadata: dict[str, object]) -> None:
    payload = _evidence()
    payload["output_metadata"] = metadata
    with pytest.raises(VideoModeEvidenceError):
        verify_fl2va_evidence(payload)


def test_fl2va_model_filename_is_a_required_pin() -> None:
    payload = _evidence()
    payload.pop("model_filename")
    with pytest.raises(VideoModeEvidenceError, match="model_filename"):
        verify_fl2va_evidence(payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("selector_id", "wsl_other_contract"),
        ("workflow_version_id", "wfv_other_contract"),
        ("model_id", "gmd_other_contract"),
        ("verified", False),
    ],
)
def test_nested_receipt_cannot_override_registry_identity(field, value) -> None:
    evidence = _evidence()
    selector = {
        "selector_id": evidence["selector_id"],
        "workflow_version_id": evidence["workflow_version_id"],
        "model_id": evidence["model_id"],
        "verified": True,
        "evidence": {**evidence, "verified": True, "fl2va_verification": evidence},
    }
    selector[field] = value
    workflow = {
        "id": evidence["workflow_version_id"], "immutable": True,
        "compiled_graph_hash": evidence["compiled_graph_hash"],
    }
    with pytest.raises(VideoModeEvidenceError):
        verify_fl2va_registry_evidence(selector=selector, workflow_version=workflow, evidence=evidence)


@pytest.mark.asyncio
async def test_h3_staging_keeps_different_runs_source_bytes_separate() -> None:
    state = fixture()

    async def resolver(_scope, *, source_type, source_id, expected_checksum=None):
        return source_id.encode(), "image/png"

    names = []
    for asset_id in ("ast_first_source_one", "ast_first_source_two", "ast_first_source_one"):
        request = _fl2va_request(_binding("first_frame", asset_id))
        request["h3_mode"] = "I2VA"
        bound = await bind_h3_execution_graph(
            h3_native_t2va_graph(), request, scope=state.scope, adapter=state.adapter,
            resolve_asset_bytes=resolver,
        )
        loader = bound["6"]["inputs"]["first_frame"][0]
        names.append(bound[loader]["inputs"]["image"])
    assert names[0] != names[1]
    assert names[0] == names[2]
    assert set(state.adapter.staged_inputs.values()) == {
        b"ast_first_source_one", b"ast_first_source_two",
    }
