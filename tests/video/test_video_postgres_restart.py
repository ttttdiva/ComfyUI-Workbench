from __future__ import annotations

import itertools
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, event, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session
from sqlalchemy.schema import DefaultClause

from generation_studio.domain import (
    ExecutionManifest,
    FencingError,
    IdempotencyConflict,
    MembershipRole,
    RunStatus,
    ScopeContext,
)
from generation_studio.models import (
    Base,
    ExecutionManifest as ExecutionManifestRow,
    OutboxEvent,
    Principal,
    Project,
    Run,
    RunEvent,
    VideoJobRecord,
    VideoOutputRecord,
    VideoCapabilityRecord,
    VideoProfileRecord,
    WorkflowDefinition,
    WorkflowVersion,
    Workspace,
)
from generation_studio.repository import PostgresRunStore
from generation_studio.video import (
    InMemoryVideoWorkflowRegistry,
    PostgresVideoStore,
    VideoNotFound,
    VideoValidationError,
    VideoWorkflowSelector,
)


# The production schema is PostgreSQL-only.  This DB-double compiles JSONB
# into SQLite JSON and removes PostgreSQL-only CHECK expressions while keeping
# the ORM tables, transactions, row hydration and idempotency paths intact.
@compiles(JSONB, "sqlite")
def _compile_jsonb_for_restart_double(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


_run_event_sequences = itertools.count(1)
_outbox_sequences = itertools.count(1)


@event.listens_for(Session, "before_flush")
def _fill_postgres_identity_sequences(session: Session, _flush_context: Any, _instances: Any) -> None:
    """SQLite has no PostgreSQL Identity support for these non-PK columns."""

    for item in session.new:
        if isinstance(item, RunEvent) and item.sequence is None:
            item.sequence = next(_run_event_sequences)
        elif isinstance(item, OutboxEvent) and item.sequence is None:
            item.sequence = next(_outbox_sequences)
    # SQLite cannot refresh PostgreSQL's ``onupdate=func.now()`` expression
    # through async RETURNING; pin the same server-owned timestamp in the
    # double so post-commit snapshot hydration remains deterministic.
    for item in session.dirty:
        if isinstance(item, Run):
            item.updated_at = datetime.now(timezone.utc)


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for table in Base.metadata.tables.values():
        table.to_metadata(metadata)
    for table in metadata.tables.values():
        # ORM server defaults are written for PostgreSQL's JSONB type (for
        # example ``'[]'::jsonb``).  The double compiles JSONB as SQLite JSON,
        # so retain the literal default while removing only PostgreSQL's cast.
        for column in table.columns:
            server_default = column.server_default
            default_arg = getattr(server_default, "arg", None)
            if default_arg is not None and "::jsonb" in str(default_arg).lower():
                column.server_default = DefaultClause(
                    text(str(default_arg).replace("::jsonb", "", 1)),
                    for_update=bool(getattr(server_default, "for_update", False)),
                )
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


WORKSPACE_ID = "wsp_video_db01"
PROJECT_ID = "prj_video_db01"
PRINCIPAL_ID = "prn_video_db01"
SESSION_ID = "ses_video_db01"
SELECTOR_ID = "wsl_video_db01"
WORKFLOW_VERSION_ID = "wfv_video_db01"
WORKFLOW_DEFINITION_ID = "wfd_video_db01"
MODEL_ID = "gmd_video_db01"
ADAPTER_ID = "wad_video_db01"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id=SESSION_ID,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.OWNER,
    )


def _selector(*, evidence: dict[str, Any] | None = None) -> VideoWorkflowSelector:
    return VideoWorkflowSelector(
        selector_id=SELECTOR_ID,
        workflow_version_id=WORKFLOW_VERSION_ID,
        model_id=MODEL_ID,
        adapter_id=ADAPTER_ID,
        render_profile_id="rpf_video_db01",
        verified=True,
        evidence=evidence or {"source": "db-double"},
    )


def _registry() -> InMemoryVideoWorkflowRegistry:
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(_selector(), workspace_id=WORKSPACE_ID, project_id=PROJECT_ID)
    return registry


def _manual_body(key: str, *, bindings: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    selection = _selector().as_selection().model_dump(mode="json")
    return {
        "mode": "manual",
        "purpose": "video_prompt",
        "prompt": "a stable camera move through a quiet forest",
        "workflow_selection": selection,
        "asset_bindings": bindings or [],
        "media_settings": {
            "duration_ms": 1000,
            "fps": 24,
            "width": 640,
            "height": 360,
            "codec": "h264",
            "audio": {"enabled": False, "codec": "none"},
            "poster": {"enabled": False, "mode": "first_frame"},
        },
        "idempotency_key": key,
    }


async def _seed_database(factory: async_sessionmaker[Any]) -> None:
    definition = {
        "name": "DB-double Video",
        "description": "",
        "input_slots": [],
        "output_slots": [],
        "required_capabilities": [],
        "required_models": [],
        "required_custom_nodes": [],
        "graph_template": {},
    }
    async with factory() as session:
        session.add_all(
            [
                Workspace(id=WORKSPACE_ID, name="Video DB-double"),
                Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="Video DB-double"),
                Principal(id=PRINCIPAL_ID, display_name="Video DB-double"),
                WorkflowDefinition(
                    id=WORKFLOW_DEFINITION_ID,
                    workspace_id=WORKSPACE_ID,
                    project_id=PROJECT_ID,
                    name="DB-double Video",
                    description="",
                    capability_json={},
                    active_version_id=WORKFLOW_VERSION_ID,
                ),
                WorkflowVersion(
                    id=WORKFLOW_VERSION_ID,
                    workspace_id=WORKSPACE_ID,
                    project_id=PROJECT_ID,
                    definition_id=WORKFLOW_DEFINITION_ID,
                    version=1,
                    definition_hash="a" * 64,
                    studio_definition_json=definition,
                    compiled_graph_json={},
                    compiled_graph_hash="b" * 64,
                    compiler_version="db-double/1",
                    immutable=True,
                ),
            ]
        )
        await session.commit()


@pytest.fixture
async def video_db_double(tmp_path: Path) -> Any:
    database_path = tmp_path / "video-restart.db"
    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{database_path}")
    metadata = _sqlite_metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    await _seed_database(factory)
    try:
        yield factory
    finally:
        await engine.dispose()


def _stores(factory: async_sessionmaker[Any]) -> tuple[PostgresVideoStore, PostgresRunStore]:
    run_store = PostgresRunStore(factory)
    return PostgresVideoStore(factory, run_store, workflow_registry=_registry()), run_store


@pytest.mark.asyncio
async def test_postgres_video_two_store_restart_lifecycle_and_leases(video_db_double: Any) -> None:
    scope = _scope()
    first, first_runs = _stores(video_db_double)
    second, second_runs = _stores(video_db_double)

    plan = await first.create_plan(scope, _manual_body("video-db-plan-01"), idempotency_key="video-db-plan-01")
    assert (await second.create_plan(scope, _manual_body("video-db-plan-01"), idempotency_key="video-db-plan-01")).video_plan_id == plan.video_plan_id

    preview = await first.preview_plan(scope, plan.video_plan_id, idempotency_key="video-db-preview-01")
    assert (await second.preview_plan(scope, plan.video_plan_id, idempotency_key="video-db-preview-01")).video_preview_id == preview.video_preview_id
    other_plan = await first.create_plan(scope, _manual_body("video-db-plan-02"), idempotency_key="video-db-plan-02")
    with pytest.raises(IdempotencyConflict):
        await second.preview_plan(scope, other_plan.video_plan_id, idempotency_key="video-db-preview-01")

    application = await second.apply_preview(scope, preview.video_preview_id, idempotency_key="video-db-apply-01", expected_preview_checksum=preview.preview_checksum)
    assert (await first.apply_preview(scope, preview.video_preview_id, idempotency_key="video-db-apply-01", expected_preview_checksum=preview.preview_checksum)).video_application_id == application.video_application_id

    job = await first.run_application(scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="video-db-run-01")
    replayed = await second.run_application(scope, application.video_application_id, proposal_checksum=application.proposal_checksum, idempotency_key="video-db-run-01")
    assert replayed.video_job_id == job.video_job_id

    restarted, _ = _stores(video_db_double)
    assert (await restarted.get_plan(scope, plan.video_plan_id)).video_plan_id == plan.video_plan_id
    assert (await restarted.get_preview(scope, preview.video_preview_id)).video_preview_id == preview.video_preview_id
    assert (await restarted.get_application(scope, application.video_application_id)).video_application_id == application.video_application_id
    assert (await restarted.get_job(scope, job.video_job_id)).video_job_id == job.video_job_id
    assert len((await restarted.list_history(scope)).items) == 1
    with pytest.raises(VideoNotFound):
        await restarted.get_plan(scope.model_copy(update={"project_id": "prj_video_other"}), plan.video_plan_id)

    cancelled = await restarted.cancel_job(scope, job.video_job_id, idempotency_key="video-db-cancel-01")
    assert cancelled.status == RunStatus.CANCELLED.value
    cancelled_replay = await first.cancel_job(scope, job.video_job_id, idempotency_key="video-db-cancel-01")
    assert cancelled_replay.status == cancelled.status
    # The public hydration also reconciles the denormalized VideoJob row, so a
    # fresh history query cannot keep advertising a terminal Run as queued.
    history_after_cancel = await restarted.list_history(scope)
    assert history_after_cancel.items[0].status == RunStatus.CANCELLED.value
    async with video_db_double() as session:
        cancelled_row = await session.get(VideoJobRecord, job.video_job_id)
    assert cancelled_row is not None and cancelled_row.status == RunStatus.CANCELLED.value

    retry = await second.retry_job(scope, job.video_job_id, idempotency_key="video-db-retry-01")
    assert retry.retry_of_video_job_id == job.video_job_id
    assert (await first.retry_job(scope, job.video_job_id, idempotency_key="video-db-retry-01")).video_job_id == retry.video_job_id

    lease = await second_runs.claim_next(scope, "video-db-worker")
    assert lease is not None
    run_id, worker_id, fencing_token, expires_at = lease
    heartbeat = await first_runs.heartbeat(scope, run_id, worker_id, fencing_token)
    assert heartbeat > expires_at
    with pytest.raises(FencingError):
        await first_runs.transition(scope, run_id, RunStatus.RUNNING, worker_id=worker_id, fencing_token=fencing_token + 1)
    running = await first_runs.transition(scope, run_id, RunStatus.RUNNING, worker_id=worker_id, fencing_token=fencing_token)
    assert running.status == RunStatus.RUNNING.value


@pytest.mark.asyncio
async def test_postgres_manual_prompt_is_part_of_plan_idempotency_digest(video_db_double: Any) -> None:
    """Manual intent changes must not replay an older plan receipt."""

    scope = _scope()
    store, _run_store = _stores(video_db_double)
    key = "video-db-manual-prompt-digest"
    original = _manual_body(key)
    created = await store.create_plan(scope, original, idempotency_key=key)
    replayed = await store.create_plan(scope, dict(original), idempotency_key=key)
    assert replayed.video_plan_id == created.video_plan_id

    changed = dict(original)
    changed["prompt"] = "a different camera move through the same quiet forest"
    with pytest.raises(IdempotencyConflict):
        await store.create_plan(scope, changed, idempotency_key=key)


@pytest.mark.asyncio
async def test_video_hydration_sees_receipt_committed_during_run_lookup(video_db_double: Any, monkeypatch: Any) -> None:
    """A worker receipt committed after the first job read must not be quarantined."""
    from generation_studio.video import VideoOutput, VideoOutputLineage, VideoAudioSettings, VideoPosterSettings

    scope = _scope()
    store, runs = _stores(video_db_double)
    body = _manual_body('poster-read-race')
    body['media_settings']['poster'] = {'enabled': True, 'mode': 'first_frame'}
    plan = await store.create_plan(scope, body, idempotency_key='poster-read-race-plan')
    preview = await store.preview_plan(scope, plan.video_plan_id, idempotency_key='poster-read-race-preview')
    app = await store.apply_preview(scope, preview.video_preview_id, idempotency_key='poster-read-race-apply', expected_preview_checksum=preview.preview_checksum)
    job = await store.run_application(scope, app.video_application_id, proposal_checksum=app.proposal_checksum, idempotency_key='poster-read-race-run')
    original_get = runs.get_run

    async def complete_between_reads(current_scope: Any, run_id: str) -> Any:
        snapshot = await original_get(current_scope, run_id)
        output = VideoOutput(workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, asset_id='ast_video_race01',
            output_version_id='outv_video_race01', run_id=run_id, manifest_id=snapshot.manifest_id,
            checksum='c' * 64, mime_type='video/mp4', content_url='/api/v1/assets/ast_video_race01/content',
            duration_ms=1000, fps=24, codec='h264', audio=VideoAudioSettings(),
            poster=VideoPosterSettings(enabled=True, asset_id='ast_poster_race01'),
            lineage=VideoOutputLineage(video_plan_id=plan.video_plan_id, video_application_id=app.video_application_id))
        async with video_db_double() as session:
            row = await session.get(VideoJobRecord, job.video_job_id)
            row.output_json = [output.model_dump(mode='json')]
            row.status = 'succeeded'
            row.progress = 1
            await session.commit()
        return snapshot.model_copy(update={'status': RunStatus.SUCCEEDED, 'output_version_id': output.output_version_id, 'output_asset_ids': (output.asset_id,)})

    monkeypatch.setattr(runs, 'get_run', complete_between_reads)
    result = await store.get_job(scope, job.video_job_id)
    assert result.status == 'succeeded'
    assert result.outputs[0].poster.enabled
    async with video_db_double() as session:
        row = await session.get(VideoJobRecord, job.video_job_id)
        assert row.status == 'succeeded'


@pytest.mark.asyncio
@pytest.mark.parametrize('has_poster', [True, False])
async def test_video_completed_run_before_receipt_is_reconciled(video_db_double: Any, has_poster: bool) -> None:
    """CAS and Run commit before the worker's separate receipt transaction."""
    scope = _scope()
    worker = scope.model_copy(update={'role': MembershipRole.WORKER})
    store, runs = _stores(video_db_double)
    body = _manual_body('poster-window')
    body['media_settings']['poster'] = {'enabled': True, 'mode': 'first_frame'}
    plan = await store.create_plan(scope, body, idempotency_key='poster-window-plan')
    preview = await store.preview_plan(scope, plan.video_plan_id, idempotency_key='poster-window-preview')
    app = await store.apply_preview(scope, preview.video_preview_id, idempotency_key='poster-window-apply', expected_preview_checksum=preview.preview_checksum)
    job = await store.run_application(scope, app.video_application_id, proposal_checksum=app.proposal_checksum, idempotency_key='poster-window-run')
    lease = await runs.claim_next(worker, 'wrk_poster_window')
    run_id, worker_id, fence, _ = lease
    await runs.transition(worker, run_id, RunStatus.RUNNING, worker_id=worker_id, fencing_token=fence)
    await runs.mark_output_pending(worker, run_id, worker_id, fence)
    snapshot = await runs.get_run(scope, run_id)
    async with video_db_double() as session:
        manifest_row = await session.get(ExecutionManifestRow, snapshot.manifest_id)
    manifest = ExecutionManifest.model_validate(manifest_row.manifest_json)
    metadata = {'asset_id': 'ast_video_window01', 'workspace_id': WORKSPACE_ID, 'project_id': PROJECT_ID,
        'checksum': 'd' * 64, 'mime_type': 'video/mp4', 'byte_size': 1024, 'storage_key': 'cas/video-window',
        'metadata': {'video_probe': {'duration_ms': 1000, 'frame_rate': 24, 'video_codec': 'h264', 'has_audio': False}}}
    if has_poster:
        metadata['poster_asset'] = {'asset_id': 'ast_poster_window01', 'workspace_id': WORKSPACE_ID,
            'project_id': PROJECT_ID, 'checksum': 'e' * 64, 'mime_type': 'image/png', 'byte_size': 20,
            'storage_key': 'cas/poster-window'}
    completed = await runs.ingest_output(worker, run_id, worker_id, fence, manifest, metadata)
    assert completed.status == 'succeeded'
    async with video_db_double() as session:
        assert not (await session.get(VideoJobRecord, job.video_job_id)).output_json
    viewer = scope.model_copy(update={'role': MembershipRole.VIEWER})
    hydrated = await store.get_job(viewer, job.video_job_id)
    fresh = await runs.get_run(scope, run_id)
    if has_poster:
        assert hydrated.status == 'succeeded' and hydrated.outputs[0].poster.enabled
        assert hydrated.outputs[0].poster.asset_id == 'ast_poster_window01'
        assert fresh.status == 'succeeded'
        assert (await store.record_output(worker, completed)).output_version_id == hydrated.outputs[0].output_version_id
        # Existing receipts must not make a no-longer-ready poster valid for
        # reader repair, and a viewer cannot quarantine the shared Run.
        from generation_studio.models import Asset
        async with video_db_double() as session:
            row = await session.get(VideoJobRecord, job.video_job_id)
            poster = await session.get(Asset, 'ast_poster_window01')
            row.output_json = []
            poster.state = 'quarantined'
            await session.commit()
        stale = await store.get_job(viewer, job.video_job_id)
        assert stale.status == 'quarantined' and not stale.outputs
        assert (await runs.get_run(scope, run_id)).status == 'succeeded'
    else:
        assert hydrated.status == 'quarantined' and hydrated.error_code == 'poster_missing'
        assert fresh.status == 'succeeded'  # readers cannot quarantine the shared Run
        assert await store.record_output(worker, fresh) is None
        quarantined = await runs.get_run(scope, run_id)
        assert quarantined.status == 'quarantined' and quarantined.quarantine_reason == 'poster_missing'


@pytest.mark.asyncio
async def test_postgres_video_binding_scope_checksum_and_mime_recheck(video_db_double: Any) -> None:
    scope = _scope()
    state = {"checksum": "a" * 64, "mime_type": "image/png"}

    async def resolve(current_scope: ScopeContext, bindings: list[dict[str, Any]]) -> dict[str, Any]:
        assert current_scope.workspace_id == WORKSPACE_ID
        assert current_scope.project_id == PROJECT_ID
        return {item["source_id"]: dict(state) for item in bindings}

    binding = {
        "source_type": "asset",
        "source_id": "ast_video_db01",
        "source_checksum": "a" * 64,
        "media_type": "image",
        "role": "reference_picture",
        "label": "<Picture 1>",
    }
    run_store = PostgresRunStore(video_db_double)
    store = PostgresVideoStore(video_db_double, run_store, workflow_registry=_registry(), asset_metadata_resolver=resolve)
    plan = await store.create_plan(scope, _manual_body("video-db-binding-01", bindings=[binding]), idempotency_key="video-db-binding-01")
    preview = await store.preview_plan(scope, plan.video_plan_id, idempotency_key="video-db-binding-preview")

    state["checksum"] = "b" * 64
    with pytest.raises(IdempotencyConflict):
        await store.apply_preview(scope, preview.video_preview_id, idempotency_key="video-db-binding-apply", expected_preview_checksum=preview.preview_checksum)

    state["checksum"] = "a" * 64
    state["mime_type"] = "video/mp4"
    with pytest.raises(VideoValidationError):
        await store.create_plan(scope, _manual_body("video-db-binding-mime", bindings=[binding]), idempotency_key="video-db-binding-mime")


@pytest.mark.asyncio
async def test_postgres_video_poster_quarantine_rolls_back_with_output_transaction(video_db_double: Any) -> None:
    """Run quarantine and VideoJob receipt share one rollback boundary."""

    scope = _scope()
    run_store = PostgresRunStore(video_db_double)
    store = PostgresVideoStore(video_db_double, run_store, workflow_registry=_registry())
    body = _manual_body("video-db-atomic-plan")
    body["media_settings"]["poster"] = {"enabled": True, "mode": "first_frame"}
    plan = await store.create_plan(scope, body, idempotency_key="video-db-atomic-plan")
    preview = await store.preview_plan(scope, plan.video_plan_id, idempotency_key="video-db-atomic-preview")
    application = await store.apply_preview(
        scope,
        preview.video_preview_id,
        idempotency_key="video-db-atomic-apply",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await store.run_application(
        scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key="video-db-atomic-run",
    )

    lease = await run_store.claim_next(scope, "wrk_video_atomic_01")
    assert lease is not None
    run_id, worker_id, fencing_token, _expires_at = lease
    await run_store.transition(scope, run_id, RunStatus.RUNNING, worker_id=worker_id, fencing_token=fencing_token)
    await run_store.mark_output_pending(scope, run_id, worker_id, fencing_token)
    async with video_db_double() as session:
        manifest_row = await session.get(ExecutionManifestRow, (await run_store.get_run(scope, run_id)).manifest_id)
    assert manifest_row is not None
    manifest = ExecutionManifest.model_validate(manifest_row.manifest_json)
    completed = await run_store.ingest_output(
        scope,
        run_id,
        worker_id,
        fencing_token,
        manifest,
        {
            "asset_id": "ast_video_atomic01",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": "c" * 64,
            "mime_type": "video/mp4",
            "byte_size": 1024,
            "storage_key": "cas/video-atomic-01",
            "metadata": {
                "video_probe": {
                    "duration_ms": 1000,
                    "frame_rate": 24,
                    "video_codec": "h264",
                    "has_audio": False,
                }
            },
        },
    )
    assert completed.status == RunStatus.SUCCEEDED.value

    class _FailCommitContext:
        def __init__(self, wrapped: Any) -> None:
            self.wrapped = wrapped

        async def __aenter__(self) -> "_FailCommitContext":
            await self.wrapped.__aenter__()
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
            if exc_type is not None:
                await self.wrapped.rollback()
            return await self.wrapped.__aexit__(exc_type, exc, tb)

        async def commit(self) -> None:
            raise RuntimeError("video output transaction failure")

        def __getattr__(self, name: str) -> Any:
            return getattr(self.wrapped, name)

    class _FailCommitFactory:
        def __init__(self, wrapped: Any) -> None:
            self.wrapped = wrapped

        def __call__(self) -> _FailCommitContext:
            return _FailCommitContext(self.wrapped())

    failing_store = PostgresVideoStore(_FailCommitFactory(video_db_double), run_store, workflow_registry=_registry())
    with pytest.raises(RuntimeError, match="video output transaction failure"):
        await failing_store.record_output(scope.model_copy(update={"role": MembershipRole.WORKER}), completed)

    async with video_db_double() as session:
        job_row = await session.get(VideoJobRecord, job.video_job_id)
        output_rows = list((await session.scalars(select(VideoOutputRecord).where(VideoOutputRecord.job_id == job.video_job_id))).all())
    assert job_row is not None and job_row.status == "queued"
    assert output_rows == []
    assert (await run_store.get_run(scope, run_id)).status == RunStatus.SUCCEEDED.value

    normal_store = PostgresVideoStore(video_db_double, run_store, workflow_registry=_registry())
    assert await normal_store.record_output(scope.model_copy(update={"role": MembershipRole.WORKER}), completed) is None
    async with video_db_double() as session:
        job_row = await session.get(VideoJobRecord, job.video_job_id)
        output_rows = list((await session.scalars(select(VideoOutputRecord).where(VideoOutputRecord.job_id == job.video_job_id))).all())
    assert job_row is not None and job_row.status == "quarantined" and job_row.error_code == "poster_missing"
    assert output_rows == []
    quarantined = await run_store.get_run(scope, run_id)
    assert quarantined.status == RunStatus.QUARANTINED.value
    events = await run_store.list_events(scope)
    assert any(event["run_id"] == run_id and event["event_type"] == "run.quarantined" for event in events)


@pytest.mark.asyncio
async def test_postgres_video_output_checksum_dedup_keeps_each_run_successful(video_db_double: Any) -> None:
    """A deterministic workflow may reuse bytes without violating output uniqueness."""

    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    run_store = PostgresRunStore(video_db_double)
    store = PostgresVideoStore(video_db_double, run_store, workflow_registry=_registry())

    async def execute(plan_key: str, job_key: str, asset_id: str) -> tuple[Any, Any]:
        plan = await store.create_plan(scope, _manual_body(plan_key), idempotency_key=plan_key)
        preview = await store.preview_plan(scope, plan.video_plan_id, idempotency_key=f"{plan_key}-preview")
        application = await store.apply_preview(
            scope,
            preview.video_preview_id,
            idempotency_key=f"{plan_key}-apply",
            expected_preview_checksum=preview.preview_checksum,
        )
        job = await store.run_application(
            scope,
            application.video_application_id,
            proposal_checksum=application.proposal_checksum,
            idempotency_key=job_key,
        )
        lease = await run_store.claim_next(worker_scope, f"wrk_video_dedup_{job_key[-4:]}")
        assert lease is not None
        run_id, worker_id, fencing_token, _expires_at = lease
        await run_store.transition(worker_scope, run_id, RunStatus.RUNNING, worker_id=worker_id, fencing_token=fencing_token)
        await run_store.mark_output_pending(worker_scope, run_id, worker_id, fencing_token)
        async with video_db_double() as session:
            manifest_row = await session.get(ExecutionManifestRow, (await run_store.get_run(scope, run_id)).manifest_id)
        assert manifest_row is not None
        manifest = ExecutionManifest.model_validate(manifest_row.manifest_json)
        completed = await run_store.ingest_output(
            worker_scope,
            run_id,
            worker_id,
            fencing_token,
            manifest,
            {
                "asset_id": asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": "c" * 64,
                "mime_type": "video/mp4",
                "byte_size": 1024,
                "storage_key": f"cas/{asset_id}",
                "metadata": {
                    "media_kind": "video",
                    "video_probe": {
                        "duration_ms": 1000,
                        "frame_rate": 24,
                        "video_codec": "h264",
                        "has_audio": False,
                    },
                },
                "provenance": {"source": "dedup-test"},
            },
        )
        output = await store.record_output(worker_scope, completed)
        assert output is not None
        return job, output

    first_job, first_output = await execute("video-dedup-plan-01", "video-dedup-job-01", "ast_video_dedup01")
    second_job, second_output = await execute("video-dedup-plan-02", "video-dedup-job-02", "ast_video_dedup02")
    assert first_output.checksum == second_output.checksum == "c" * 64
    assert first_output.run_id != second_output.run_id

    async with video_db_double() as session:
        rows = list((await session.scalars(select(VideoOutputRecord).where(VideoOutputRecord.workspace_id == scope.workspace_id, VideoOutputRecord.project_id == scope.project_id, VideoOutputRecord.checksum == "c" * 64))).all())
        second_row = await session.get(VideoJobRecord, second_job.video_job_id)
    assert len(rows) == 1
    assert second_row is not None and second_row.status == "succeeded"
    assert second_row.output_json and second_row.output_json[0]["run_id"] == second_output.run_id
