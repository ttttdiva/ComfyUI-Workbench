"""固定済み動画 manifest と成果物確定の回帰。"""

import pytest

from apps.worker.runner import _video_execution_provenance
from generation_studio.domain import ExecutionManifest, IdempotencyConflict, MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def _metadata(scope, cas):
    return {
        "asset_id": cas.asset_id, "workspace_id": scope.workspace_id,
        "project_id": scope.project_id, "checksum": cas.checksum,
        "mime_type": cas.mime_type, "byte_size": cas.byte_size,
        "storage_key": cas.storage_key, "source": "comfy", "provenance": {},
    }


@pytest.mark.asyncio
async def test_pinned_video_manifest_completion_and_replay(tmp_path):
    scope = ScopeContext(workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), principal_id=opaque_id("prn"), session_id=opaque_id("ses"), role=MembershipRole.OWNER)
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "public technical fixture"}, idempotency_key="pinned-video-test")
    replay_request = await queue.create_run(scope, {"prompt": "public technical fixture"}, idempotency_key="pinned-video-test")
    assert replay_request.run.run_id == created.run.run_id
    with pytest.raises(IdempotencyConflict):
        await queue.create_run(scope, {"prompt": "different request"}, idempotency_key="pinned-video-test")
    lease = await queue.claim_next(worker_scope, "worker-video-test")
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    manifest = ExecutionManifest(run_id=created.run.run_id, scope=scope,
        workflow_definition_id="wfd_video_test", workflow_version_id="wfv_video_test",
        workflow_hash="a" * 64, compiled_graph_hash="b" * 64, compiler_version="test",
        provenance={"source": "confirmed plan"})
    # Simulate the manifest persisted when the confirmed plan was applied.
    queue._manifests[lease.run_id] = manifest
    queue._runs[lease.run_id].manifest_id = manifest.manifest_id
    run = await queue.get_run(scope, lease.run_id)
    updates = {"pika_h3": {"mode": "reference_picture"}, "h3_video_vae": "seamless_anime"}
    ingested_manifest, facts = _video_execution_provenance(manifest, run, updates)
    assert ingested_manifest.model_dump(mode="json") == manifest.model_dump(mode="json")
    assert facts == updates

    storage = CasStorage(tmp_path)
    primary = storage.ingest(b"final video", mime_type="video/mp4")
    preview = storage.ingest(b"preview video", mime_type="video/mp4")
    metadata = _metadata(scope, primary)
    metadata["related_assets"] = [{**_metadata(scope, preview), "role": "video_preview"}]
    validation = {"graph_source": "worker_bound", "facts": facts}
    metadata["output_provenance"] = {"generation_result": {"runtime_validation": validation}}
    completed = await queue.ingest_output(worker_scope, lease, ingested_manifest, metadata)
    replay = await queue.ingest_output(worker_scope, lease, ingested_manifest, metadata)
    assert completed.status.value == "succeeded"
    assert replay.output_version_id == completed.output_version_id
    ids = completed.request_json["output_version_ids"]
    assert len(ids) == 2 and ids[0] == completed.output_version_id
    final, secondary = (queue._output_versions[item] for item in ids)
    assert final.checksum == primary.checksum
    assert final.provenance_json["generation_result"]["runtime_validation"] == validation
    assert secondary.checksum == preview.checksum
    assert secondary.provenance_json["role"] == "video_preview"
    assert len(queue._assets) == len(queue._output_versions) == 2
    assert len(queue._manifests) == 1
    changed = manifest.model_copy(update={"provenance": {**manifest.provenance, "h3_video_vae": "other"}})
    with pytest.raises(IdempotencyConflict):
        await queue.ingest_output(worker_scope, lease, changed, metadata)
    assert len(queue._assets) == len(queue._output_versions) == 2


def test_unpinned_video_manifest_records_execution_facts():
    from types import SimpleNamespace
    scope = ScopeContext(workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), principal_id=opaque_id("prn"), session_id=opaque_id("ses"), role=MembershipRole.OWNER)
    manifest = ExecutionManifest(run_id=opaque_id("run"), scope=scope,
        workflow_definition_id="wfd_video_test", workflow_version_id="wfv_video_test",
        workflow_hash="a" * 64, compiled_graph_hash="b" * 64, compiler_version="test",
        provenance={"existing": "kept"})
    updated, facts = _video_execution_provenance(manifest, SimpleNamespace(manifest_id=None), {"h3_video_vae": "seamless_anime"})
    assert updated.provenance == {"existing": "kept", "h3_video_vae": "seamless_anime"}
    assert manifest.provenance == {"existing": "kept"}
    assert facts == {"h3_video_vae": "seamless_anime"}
