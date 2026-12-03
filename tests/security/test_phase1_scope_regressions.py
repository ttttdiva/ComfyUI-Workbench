from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, RunSnapshot, RunStatus, ScopeContext, ScopeViolation, opaque_id
from generation_studio.h3 import H3Store, PostgresH3Store
from generation_studio.llm import InMemoryPromptStore
from generation_studio.pipeline import InMemoryPipelineStore, PipelineNotFound, PostgresPipelineStore
from generation_studio.video import (
    InMemoryVideoStore,
    PostgresVideoStore,
    VideoJob,
    VideoMediaSettings,
    VideoNotFound,
    VideoPlan,
    VideoPosterSettings,
    VideoWorkflowSelection,
)


def _scope(principal: str | None = None, *, role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=principal or opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id="wsp_phase1_scope01",
        project_id="prj_phase1_scope01",
        role=role,
    )


@pytest.mark.asyncio
async def test_h3_principal_scope_and_viewer_mutations_are_denied() -> None:
    owner = _scope("prn_phase1_owner01")
    viewer = _scope("prn_phase1_viewer01", role=MembershipRole.VIEWER)
    store = H3Store(InMemoryPromptStore())
    job = await store.create_job(
        owner,
        natural_request="a safe H3 request",
        purpose="h3_base",
        provider_id="fake",
        model_id="fake-v1",
        mode="T2VA",
        idempotency_key="phase1-h3-job-01",
    )
    with pytest.raises(ScopeViolation):
        await store.get_job(viewer, job.job_id)
    with pytest.raises(ScopeViolation):
        await store.cancel_job(viewer, job.job_id)
    with pytest.raises(ScopeViolation):
        await store.create_job(
            viewer,
            natural_request="viewer mutation",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="phase1-h3-job-02",
        )


@pytest.mark.asyncio
async def test_pipeline_principal_scope_and_viewer_mutations_are_denied() -> None:
    owner = _scope("prn_phase1_owner02")
    viewer = _scope("prn_phase1_viewer02", role=MembershipRole.VIEWER)
    store = InMemoryPipelineStore()
    pattern_id = "ptv_phase1_pattern01"
    await store.register_source(owner, "pattern", pattern_id)
    plan = await store.create_pipeline(owner, {"pattern_version_id": pattern_id}, idempotency_key="phase1-pipeline-01")
    with pytest.raises(PipelineNotFound):
        await store.get_pipeline(viewer, plan.pipeline_id)
    with pytest.raises(ScopeViolation):
        await store.create_pipeline(viewer, {"pattern_version_id": pattern_id}, idempotency_key="phase1-pipeline-02")


@pytest.mark.asyncio
async def test_pipeline_scope_key_survives_principal_session_rotation() -> None:
    owner = _scope("prn_phase1_rotate01")
    rotated = owner.model_copy(update={"session_id": opaque_id("ses")})
    store = InMemoryPipelineStore()
    pattern_id = "ptv_phase1_pattern02"
    await store.register_source(owner, "pattern", pattern_id)
    plan = await store.create_pipeline(owner, {"pattern_version_id": pattern_id}, idempotency_key="phase1-pipeline-03")

    reloaded = await store.get_pipeline(rotated, plan.pipeline_id)
    assert reloaded.pipeline_id == plan.pipeline_id


@pytest.mark.asyncio
async def test_postgres_trusted_worker_boundaries_reject_editor_scope() -> None:
    editor = _scope("prn_phase1_editor01", role=MembershipRole.EDITOR)
    h3 = PostgresH3Store(None, InMemoryPromptStore())
    pipeline = PostgresPipelineStore(None)
    video = PostgresVideoStore(None, None)
    run = RunSnapshot(
        principal_id=editor.principal_id,
        workspace_id=editor.workspace_id,
        project_id=editor.project_id or "",
        idempotency_key="phase1-worker-boundary-01",
        request_digest="a" * 64,
        purpose="video_prompt",
        output_kind="video",
        video_plan_id=opaque_id("vpl"),
        video_application_id=opaque_id("vapp"),
        video_job_id=opaque_id("vjob"),
    )

    with pytest.raises(ScopeViolation):
        await h3.process_next(editor)
    with pytest.raises(ScopeViolation):
        await pipeline.process_next(editor)
    with pytest.raises(ScopeViolation):
        await video.record_output(editor, run)


class _VideoRunQueue:
    def __init__(self, runs: dict[str, RunSnapshot]) -> None:
        self.runs = runs

    async def get_run(self, scope: ScopeContext, run_id: str) -> RunSnapshot:
        run = self.runs[run_id]
        if run.principal_id != scope.principal_id:
            raise ScopeViolation("run outside principal scope")
        return run


def _video_job(scope: ScopeContext, *, created_at: datetime, sequence: int, queue: _VideoRunQueue) -> VideoJob:
    job_id = f"vjob_phase1_{sequence:08d}"
    plan_id = f"vpl_phase1_{sequence:08d}"
    application_id = f"vapp_phase1_{sequence:08d}"
    run_id = f"run_phase1_{sequence:08d}"
    queue.runs[run_id] = RunSnapshot(
        run_id=run_id,
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        idempotency_key=f"phase1-video-run-{sequence:02d}",
        request_digest="a" * 64,
        status=RunStatus.QUEUED,
        purpose="video_prompt",
        output_kind="video",
        video_plan_id=plan_id,
        video_application_id=application_id,
        video_job_id=job_id,
        created_at=created_at,
        updated_at=created_at,
    )
    return VideoJob(
        video_job_id=job_id,
        video_plan_id=plan_id,
        video_application_id=application_id,
        run_id=run_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        created_at=created_at,
        updated_at=created_at,
    )


@pytest.mark.asyncio
async def test_video_principal_scope_and_keyset_history_are_enforced() -> None:
    owner = _scope("prn_phase1_video_owner01")
    viewer = _scope("prn_phase1_video_viewer01", role=MembershipRole.VIEWER)
    queue = _VideoRunQueue({})
    store = InMemoryVideoStore(queue)
    created_at = datetime(2026, 8, 9, 12, 0, tzinfo=timezone.utc)
    jobs = [_video_job(owner, created_at=created_at, sequence=index, queue=queue) for index in range(1, 4)]
    for job in jobs:
        store.jobs[(_scope_key(owner), job.video_job_id)] = job

    rotated_worker = owner.model_copy(update={"session_id": opaque_id("ses"), "role": MembershipRole.WORKER})
    reloaded = await store.get_job(rotated_worker, jobs[0].video_job_id)
    assert reloaded.video_job_id == jobs[0].video_job_id

    with pytest.raises(VideoNotFound):
        await store.get_job(viewer, jobs[0].video_job_id)
    with pytest.raises(ScopeViolation):
        await store.cancel_job(viewer, jobs[0].video_job_id)
    hidden = await store.list_history(viewer, limit=10)
    assert hidden.items == ()
    assert hidden.next_cursor is None

    first = await store.list_history(owner, limit=2)
    assert [item.video_job_id for item in first.items] == [jobs[2].video_job_id, jobs[1].video_job_id]
    assert first.next_cursor is not None
    second = await store.list_history(owner, limit=2, cursor=first.next_cursor)
    assert [item.video_job_id for item in second.items] == [jobs[0].video_job_id]
    assert second.next_cursor is None


@pytest.mark.asyncio
async def test_video_read_does_not_reconcile_poster_missing_until_worker_scope() -> None:
    owner = _scope("prn_phase1_video_read01")
    viewer = owner.model_copy(update={"role": MembershipRole.VIEWER})
    worker = owner.model_copy(update={"role": MembershipRole.WORKER})
    from generation_studio.queue import InMemoryRunQueue

    queue = InMemoryRunQueue()
    store = InMemoryVideoStore(queue)
    plan = VideoPlan(
        video_plan_id="vpl_phase1_00000010",
        workspace_id=owner.workspace_id,
        project_id=owner.project_id or "",
        mode="manual",
        prompt="poster contract read",
        workflow_selection=VideoWorkflowSelection(
            workflow_selector_id="wsl_phase1_poster01",
            workflow_version_id="wfv_phase1_poster01",
            render_profile_id="rpf_phase1_poster01",
            generation_model_id="gmd_phase1_poster01",
            adapter_id="wad_phase1_poster01",
            verified=True,
        ),
        media_settings=VideoMediaSettings(
            duration_ms=1000,
            fps=24,
            width=640,
            height=360,
            poster=VideoPosterSettings(enabled=True, mode="first_frame"),
        ),
        plan_checksum="a" * 64,
        idempotency_key="phase1-poster-plan01",
    )
    job = _video_job(owner, created_at=datetime(2026, 8, 9, 13, 0, tzinfo=timezone.utc), sequence=10, queue=_VideoRunQueue({}))
    # Rebind the fixture's shared Run into the real queue and mark provider
    # success without publishing the required poster derivative.
    run = RunSnapshot(
        run_id=job.run_id,
        principal_id=owner.principal_id,
        workspace_id=owner.workspace_id,
        project_id=owner.project_id or "",
        idempotency_key="phase1-poster-run01",
        request_digest="b" * 64,
        status=RunStatus.SUCCEEDED,
        purpose="video_prompt",
        output_kind="video",
        video_plan_id=plan.video_plan_id,
        video_application_id=job.video_application_id,
        video_job_id=job.video_job_id,
        manifest_id="man_phase1_poster01",
        output_version_id="outv_phase1_poster01",
        created_at=job.created_at,
        updated_at=job.updated_at,
    )
    queue._runs[run.run_id] = run
    store.plans[(_scope_key(owner), plan.video_plan_id)] = plan
    store.jobs[(_scope_key(owner), job.video_job_id)] = job
    events_before = await queue.events(owner, run.run_id)

    owner_projection = await store.get_job(owner, job.video_job_id)
    viewer_projection = await store.get_job(viewer, job.video_job_id)
    history_projection = await store.list_history(viewer)
    assert owner_projection.status == RunStatus.SUCCEEDED.value
    assert viewer_projection.status == RunStatus.SUCCEEDED.value
    assert history_projection.items[0].status == RunStatus.SUCCEEDED.value
    assert (await queue.get_run(owner, run.run_id)).status == RunStatus.SUCCEEDED
    assert await queue.events(owner, run.run_id) == events_before

    reconciled = await store.get_job(worker, job.video_job_id)
    assert reconciled.status == RunStatus.QUARANTINED.value
    assert (await queue.get_run(worker, run.run_id)).status == RunStatus.QUARANTINED
    assert len(await queue.events(worker, run.run_id)) == len(events_before) + 1
    worker_history = await store.list_history(worker)
    assert worker_history.items[0].status == RunStatus.QUARANTINED.value


def _scope_key(scope: ScopeContext) -> tuple[str, str, str]:
    return (scope.principal_id, scope.workspace_id, scope.project_id or "")


class _ProbeConnection:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    async def __aenter__(self) -> "_ProbeConnection":
        if self.fail:
            raise ConnectionError("database probe failed")
        return self

    async def __aexit__(self, *_: object) -> bool:
        return False

    async def execute(self, _statement: object) -> None:
        if self.fail:
            raise ConnectionError("database probe failed")


class _ProbeEngine:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def connect(self) -> _ProbeConnection:
        return _ProbeConnection(self.fail)


def test_health_database_probe_reports_live_result_without_secrets() -> None:
    app = create_app(scope=_scope("prn_phase1_health01"))
    app.state.studio.database_engine = _ProbeEngine()
    with TestClient(app) as client:
        response = client.get("/api/v1/health")
    payload = response.json()
    assert payload["dependencies"]["database"] == "ok"
    assert payload["status"] == "degraded"  # worker heartbeat is absent
    assert "database_url" not in response.text.lower()

    app = create_app(scope=_scope("prn_phase1_health02"))
    app.state.studio.database_engine = _ProbeEngine(fail=True)
    with TestClient(app) as client:
        payload = client.get("/api/v1/health").json()
    assert payload["dependencies"]["database"] == "degraded"
