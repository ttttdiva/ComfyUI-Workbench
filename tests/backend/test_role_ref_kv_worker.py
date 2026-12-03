import hashlib
from types import SimpleNamespace

import pytest
from generation_studio.comfy import ComfyAdapterError, FakeComfyAdapter
from generation_studio.domain import AssetMetadata, MembershipRole, ScopeContext, opaque_id
from generation_studio.storage import CasStorage

from apps.worker.runner import StudioWorker, WorkerConfig


def setup_worker(tmp_path, mode, roles):
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.WORKER,
    )
    storage = CasStorage(tmp_path)
    assets = {}
    role_map = {}
    pins = {}
    for index, role in enumerate(roles):
        cas = storage.ingest(f"image-{index}".encode(), mime_type="image/png")
        assets[cas.asset_id] = AssetMetadata(
            asset_id=cas.asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            checksum=cas.checksum,
            mime_type="image/png",
            byte_size=cas.byte_size,
            storage_key=cas.storage_key,
        )
        role_map[cas.asset_id] = role
        pins[cas.asset_id] = cas.checksum

    class Store:
        async def resolve_asset_metadata(self, requested_scope, asset_id):
            return assets[asset_id]

    worker = StudioWorker(Store(), FakeComfyAdapter(), storage, scope, WorkerConfig("wrk_role_ref"))
    ids = tuple(assets)
    run = SimpleNamespace(
        run_id="run_test",
        input_asset_ids=ids,
        request_json={
            "image_selection": {"settings": {"reference_mode": mode}},
            "attachment_roles": role_map,
            "input_asset_checksums": pins,
        },
    )
    manifest = SimpleNamespace(
        run_id=run.run_id, input_asset_ids=ids, input_asset_checksums=dict(pins)
    )
    return worker, run, manifest


@pytest.mark.asyncio
async def test_role_ref_stages_distinct_pinned_identity_and_pose(tmp_path):
    worker, run, manifest = setup_worker(
        tmp_path, "anima_role_ref_kv_v3", ("pose_structure", "reference")
    )
    identity, pose = await worker._stage_role_ref_kv_inputs(run, manifest)
    assert worker.adapter.staged_inputs[identity] == b"image-1"
    assert worker.adapter.staged_inputs[pose] == b"image-0"
    assert "/" not in identity and "/" not in pose


@pytest.mark.parametrize(
    "mode,roles",
    [
        ("anima_role_ref_kv_v2", ("reference", "pose_structure")),
        ("anima_role_ref_kv_sdpose", ("reference",)),
        ("anima_role_ref_kv_v3", ("pose_structure",)),
        ("anima_role_ref_kv_v3", ("reference", "reference")),
    ],
)
def test_role_ref_rejects_invalid_role_combinations(tmp_path, mode, roles):
    worker, run, manifest = setup_worker(tmp_path, mode, roles)
    with pytest.raises(ComfyAdapterError):
        worker._role_ref_kv_inputs(run, manifest)


@pytest.mark.asyncio
async def test_role_ref_rejects_changed_cas_checksum(tmp_path):
    worker, run, manifest = setup_worker(tmp_path, "anima_role_ref_kv_v2", ("reference",))
    asset_id = run.input_asset_ids[0]
    run.request_json["input_asset_checksums"][asset_id] = hashlib.sha256(b"different").hexdigest()
    manifest.input_asset_checksums = dict(run.request_json["input_asset_checksums"])
    with pytest.raises(ComfyAdapterError) as error:
        await worker._stage_role_ref_kv_inputs(run, manifest)
    assert error.value.code == "image_input_checksum_mismatch"


def test_role_ref_provenance_records_release_and_input_roles(tmp_path):
    from generation_studio.anima_role_ref_kv import (
        SDPOSE_CHECKPOINT_REVISION,
        SDPOSE_CHECKPOINT_SHA256,
    )

    worker, run, manifest = setup_worker(
        tmp_path, "anima_role_ref_kv_sdpose", ("pose_structure", "reference")
    )
    facts = worker._role_ref_kv_manifest_provenance(run, manifest)
    assert facts["identity"]["asset_id"] == run.input_asset_ids[1]
    assert facts["pose_structure"]["asset_id"] == run.input_asset_ids[0]
    assert facts["pose_preprocessor"]["revision"] == SDPOSE_CHECKPOINT_REVISION
    assert facts["pose_preprocessor"]["expected_sha256"] == SDPOSE_CHECKPOINT_SHA256
    assert facts["adapter"]["expected_sha256"]


def test_pinned_manifest_rejects_missing_role_ref_provenance(tmp_path):
    worker, run, manifest = setup_worker(tmp_path, "anima_role_ref_kv_v2", ("reference",))
    run.manifest_id = "man_pinned"
    run.purpose = "other"
    manifest.executor_kind = "comfy"
    manifest.workflow_definition_id = "definition"
    manifest.workflow_version_id = "version"
    manifest.workflow_hash = "definition_hash"
    manifest.compiled_graph_hash = "compiled_hash"
    manifest.compiler_version = "compiler"
    manifest.provenance = {}
    record = {
        "definition_id": "definition",
        "version_id": "version",
        "definition_hash": "definition_hash",
        "compiled_graph_hash": "compiled_hash",
        "compiler_version": "compiler",
    }
    with pytest.raises(ComfyAdapterError, match="Role Ref KV provenance"):
        worker._manifest_for_workflow(run, record, manifest)
    manifest.provenance = {
        "anima_role_ref_kv": worker._role_ref_kv_manifest_provenance(run, manifest)
    }
    assert worker._manifest_for_workflow(run, record, manifest) is manifest
