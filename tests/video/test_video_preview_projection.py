"""Same-Run preview projection from durable output versions."""
from copy import deepcopy

import pytest
from sqlalchemy import select

from generation_studio.domain import ExecutionManifest, MembershipRole, RunStatus
from generation_studio.models import Asset, ExecutionManifest as ManifestRow, OutputVersion, Run, VideoJobRecord, Workspace, Project, Principal, WorkflowDefinition, WorkflowVersion
from generation_studio.video import VideoNotFound
from tests.h3_contract.test_h3_native_vae_postgres import pg_native  # noqa: F401
from tests.video.test_video_postgres_restart import (
    _manual_body, _scope, _stores, video_db_double, WORKFLOW_DEFINITION_ID, WORKFLOW_VERSION_ID,  # noqa: F401
)


async def _complete(factory):
    scope = _scope()
    worker = scope.model_copy(update={"role": MembershipRole.WORKER})
    store, runs = _stores(factory)
    plan = await store.create_plan(scope, _manual_body("preview-projection"), idempotency_key="preview-plan")
    preview = await store.preview_plan(scope, plan.video_plan_id, idempotency_key="preview-preview")
    app = await store.apply_preview(scope, preview.video_preview_id, idempotency_key="preview-apply", expected_preview_checksum=preview.preview_checksum)
    job = await store.run_application(scope, app.video_application_id, proposal_checksum=app.proposal_checksum, idempotency_key="preview-run")
    run_id, owner, fence, _ = await runs.claim_next(worker, "wrk_preview_test")
    await runs.transition(worker, run_id, RunStatus.RUNNING, worker_id=owner, fencing_token=fence)
    await runs.mark_output_pending(worker, run_id, owner, fence)
    snapshot = await runs.get_run(scope, run_id)
    async with factory() as session:
        manifest_row = await session.get(ManifestRow, snapshot.manifest_id)
        manifest = ExecutionManifest.model_validate(manifest_row.manifest_json)
        before = deepcopy(manifest_row.manifest_json)
    def asset(identifier, checksum):
        return {"asset_id": identifier, "workspace_id": scope.workspace_id, "project_id": scope.project_id,
            "checksum": checksum * 64, "mime_type": "video/mp4", "byte_size": 1024,
            "storage_key": "cas/" + identifier, "metadata": {"video_probe": {"duration_ms": 1000,
            "frame_rate": 24, "video_codec": "h264", "has_audio": False}}}
    primary = asset("ast_preview_final01", "a")
    primary["related_assets"] = [{**asset("ast_preview_small01", "b"), "role": "video_preview"}]
    completed = await runs.ingest_output(worker, run_id, owner, fence, manifest, primary)
    await store.record_output(worker, completed)
    return scope, store, runs, job, completed, before


async def _check(factory):
    scope, store, runs, job, run, before = await _complete(factory)
    first = await store.get_job(scope, job.video_job_id)
    assert len(first.outputs) == 2
    final, preview = first.outputs
    assert final.output_version_id == run.output_version_id and final.role is None
    assert preview.role == "video_preview" and preview.asset_id == "ast_preview_small01"
    assert preview.content_url == "/api/v1/assets/ast_preview_small01/content" and not preview.poster.enabled
    restarted, _ = _stores(factory)
    assert (await restarted.get_job(scope, job.video_job_id)).outputs == first.outputs
    assert (await restarted.list_history(scope)).items[0].outputs == first.outputs
    with pytest.raises(VideoNotFound):
        await restarted.get_job(scope.model_copy(update={"principal_id": "prn_other_test"}), job.video_job_id)
    async with factory() as session:
        row = await session.get(Run, run.run_id)
        ids = list(row.request_json["output_version_ids"])
        versions = list((await session.scalars(select(OutputVersion).where(OutputVersion.run_id == run.run_id))).all())
        assert len(versions) == 2
        assert len((await session.scalars(select(VideoJobRecord).where(VideoJobRecord.run_id == run.run_id))).all()) == 1
        assert (await session.get(ManifestRow, run.manifest_id)).manifest_json == before
    return scope, store, job, run, ids


@pytest.mark.asyncio
async def test_preview_projection_and_invalid_links(video_db_double):
    scope, store, job, run, ids = await _check(video_db_double)
    async def output_count():
        return len((await store.get_job(scope, job.video_job_id)).outputs)
    async with video_db_double() as session:
        row = await session.get(Run, run.run_id)
        original = deepcopy(row.request_json)
        row.request_json = {**original, "output_version_ids": [ids[0], ids[1], ids[1]]}
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        row = await session.get(Run, run.run_id); row.request_json = {**original, "output_version_ids": [ids[0], "outv_unknown_test"]}
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        row = await session.get(Run, run.run_id); row.request_json = original
        version = await session.get(OutputVersion, ids[1]); version.provenance_json = {"role": "other"}
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        version = await session.get(OutputVersion, ids[1]); version.provenance_json = {"role": "video_preview"}; version.run_id = "run_foreign_test"
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        version = await session.get(OutputVersion, ids[1]); version.run_id = run.run_id; version.workspace_id = "wsp_foreign_test"
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        version = await session.get(OutputVersion, ids[1]); version.workspace_id = scope.workspace_id
        session.add(OutputVersion(id="outv_duplicate_test", workspace_id=scope.workspace_id, project_id=scope.project_id,
            output_id=version.output_id, version=2, asset_id=version.asset_id, run_id=run.run_id,
            manifest_id=run.manifest_id, checksum=version.checksum, provenance_json={"role": "video_preview"}, immutable=True))
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        duplicate = await session.get(OutputVersion, "outv_duplicate_test"); duplicate.provenance_json = {"role": "other"}
        version = await session.get(OutputVersion, ids[1]); version.immutable = False
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        version = await session.get(OutputVersion, ids[1]); version.immutable = True
        asset = await session.get(Asset, "ast_preview_small01"); asset.state = "quarantined"
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        asset = await session.get(Asset, "ast_preview_small01"); asset.state = "ready"; asset.mime_type = "image/png"
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        asset = await session.get(Asset, "ast_preview_small01"); asset.mime_type = "video/mp4"; asset.checksum = "c" * 64
        await session.commit()
    assert await output_count() == 1
    async with video_db_double() as session:
        row = await session.get(Run, run.run_id); row.request_json = {**original, "output_version_ids": [ids[0]]}
        await session.commit()
    assert await output_count() == 1


@pytest.mark.asyncio
async def test_FL2VA_preview_projection_isolated_postgres(pg_native):
    factory, _ = pg_native
    scope = _scope()
    async with factory() as session:
        session.add_all([Workspace(id=scope.workspace_id, name="Preview test"), Principal(id=scope.principal_id, display_name="Preview test")])
        await session.flush()
        session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name="Preview test"))
        await session.flush()
        session.add(WorkflowDefinition(id=WORKFLOW_DEFINITION_ID, workspace_id=scope.workspace_id, project_id=scope.project_id,
            name="Preview test", description="", capability_json={}))
        await session.flush()
        session.add(WorkflowVersion(id=WORKFLOW_VERSION_ID, workspace_id=scope.workspace_id, project_id=scope.project_id,
            definition_id=WORKFLOW_DEFINITION_ID, version=1, definition_hash="a" * 64,
            studio_definition_json={"name": "Preview test", "description": "", "input_slots": [], "output_slots": [],
                "required_capabilities": [], "required_models": [], "required_custom_nodes": [], "graph_template": {}},
            compiled_graph_json={}, compiled_graph_hash="b" * 64, compiler_version="test/1", immutable=True))
        await session.flush()
        definition = await session.get(WorkflowDefinition, WORKFLOW_DEFINITION_ID)
        definition.active_version_id = WORKFLOW_VERSION_ID
        await session.commit()
    scope, store, job, run, ids = await _check(factory)
    async with factory() as session:
        row = await session.get(Run, run.run_id)
        original = deepcopy(row.request_json)
        row.request_json = {**original, "output_version_ids": [ids[0], ids[1], ids[1]]}
        await session.commit()
    assert len((await store.get_job(scope, job.video_job_id)).outputs) == 1
    async with factory() as session:
        row = await session.get(Run, run.run_id); row.request_json = original
        asset = await session.get(Asset, "ast_preview_small01"); asset.state = "quarantined"
        await session.commit()
    assert len((await store.get_job(scope, job.video_job_id)).outputs) == 1
