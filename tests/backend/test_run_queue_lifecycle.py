from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from itertools import count

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import CheckConstraint, MetaData, event, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session

from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import FencingError, MembershipRole, RunStatus, ScopeContext, opaque_id
from generation_studio.models import (
    Base, OutboxEvent, Principal, Project, RunEvent, RunLease, WorkflowDefinition, WorkflowVersion, Workspace,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunStore
from generation_studio.storage import CasStorage


@compiles(JSONB, "sqlite")
def _compile_jsonb(_type, _compiler, **_kwargs):
    return "JSON"


@pytest.fixture
def scope():
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


@pytest.fixture(params=["memory", "repository"])
async def store(request, scope, tmp_path):
    if request.param == "memory":
        yield InMemoryRunQueue()
        return

    # SQL リポジトリを別セッションで読み直す合成 fixture。
    # PostgreSQL 固有の CHECK と IDENTITY だけをテスト用に置き換える。
    metadata = MetaData()
    for name in (
        "principals", "workspaces", "projects", "idempotency_keys", "runs",
        "run_leases", "run_attempts", "run_events", "outbox_events", "assets",
        "execution_manifests", "workflow_definitions", "workflow_versions", "outputs", "output_versions",
    ):
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)

    class FixtureSession(Session):
        pass

    sequences = {model: count(1) for model in (RunEvent, OutboxEvent)}

    @event.listens_for(FixtureSession, "before_flush")
    def _assign_sequence(session, _context, _instances):
        for row in session.new:
            if type(row) in sequences:
                row.sequence = next(sequences[type(row)])

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'queue.db'}")
    sessions = async_sessionmaker(
        engine, sync_session_class=FixtureSession, expire_on_commit=False, autoflush=False
    )
    try:
        async with engine.begin() as connection:
            await connection.run_sync(metadata.create_all)
        async with sessions.begin() as session:
            session.add_all([
                Principal(id=scope.principal_id, display_name="Fixture"),
                Workspace(id=scope.workspace_id, name="Fixture"),
                Project(id=scope.project_id, workspace_id=scope.workspace_id, name="Fixture"),
            ])
        yield PostgresRunStore(sessions)
    finally:
        await engine.dispose()


def _client(store, scope, adapter, storage):
    app = create_app(run_store=store, scope=scope, adapter=adapter, storage=storage)
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://studio.test")


async def _expire(store, run_id):
    deadline = datetime.now(UTC) - timedelta(seconds=1)
    if isinstance(store, InMemoryRunQueue):
        store._runs[run_id].lease_expires_at = deadline
    else:
        async with store.session_factory.begin() as session:
            await session.execute(
                update(RunLease).where(RunLease.run_id == run_id).values(lease_expires_at=deadline)
            )


@pytest.mark.asyncio
async def test_output_pending_cancel_survives_worker_loss_and_api_reconnect(store, scope, tmp_path):
    adapter = FakeComfyAdapter()
    storage = CasStorage(tmp_path / "cas")
    worker = StudioWorker(store, adapter, storage, scope, WorkerConfig("fixture-worker"))
    async with _client(store, scope, adapter, storage) as client:
        created = await client.post(
            "/api/v1/jobs", json={"prompt": "Synthetic frame", "idempotency_key": "cancel-recovery"}
        )
        assert created.status_code == 202, created.text
        run_id = created.json()["job_id"]
        path = f"/api/v1/jobs/{run_id}"
        lease = await worker._claim()
        assert lease is not None
        await worker._start(lease)
        await worker._set_prompt(lease, "fixture-comfy-prompt")
        await worker._mark_output_pending(lease)
        pending = (await client.get(path)).json()
        accepted = await client.post(f"{path}/cancel")
        assert accepted.status_code == 200
        assert accepted.json()["status"] == "output_pending"
        assert accepted.json()["cancel_requested"] is True
        accepted_body = accepted.json()
        duplicate = (await client.post(f"{path}/cancel")).json()
        accepted_at = datetime.fromisoformat(accepted_body.pop("updated_at")).replace(tzinfo=UTC)
        pending_at = datetime.fromisoformat(pending["updated_at"]).replace(tzinfo=UTC)
        assert accepted_at > pending_at
        assert datetime.fromisoformat(duplicate.pop("updated_at")).replace(tzinfo=UTC) == accepted_at
        assert duplicate == accepted_body

    await _expire(store, run_id)
    assert await store.recover_expired() == [run_id]
    assert await store.recover_expired() == []

    async with _client(store, scope, adapter, storage) as reconnected:
        run = (await reconnected.get(path)).json()
        assert run["status"] == "cancelled"
        assert run["cancel_requested"] is True
        assert run["output_version_ids"] == []
        assert (await reconnected.get("/api/v1/jobs")).json()["items"][0]["status"] == "cancelled"
    replacement = StudioWorker(store, adapter, storage, scope, WorkerConfig("fixture-replacement"))
    assert await replacement._claim() is None
    with pytest.raises(FencingError):
        await worker._set_progress(lease, 0.99)


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["comfy_poll_attempt_limit", "comfy_progress_timeout"])
async def test_http_retry_after_poll_limit_reuses_the_bound_prompt(store, scope, tmp_path, reason):
    class PendingAdapter(FakeComfyAdapter):
        async def progress(self, prompt_id):
            if reason == "comfy_progress_timeout" and self.prompts[prompt_id].status != "succeeded":
                await asyncio.sleep(1)
            return await super().progress(prompt_id)

    adapter = PendingAdapter(auto_complete=False)
    storage = CasStorage(tmp_path / "cas")
    worker = StudioWorker(
        store, adapter, storage, scope,
        WorkerConfig(
            "fixture-timeout", poll_seconds=0, max_poll_attempts=1,
            max_poll_seconds=0.15 if reason == "comfy_progress_timeout" else 15,
        ),
    )
    request = {
        "prompt": "Synthetic timeout",
        "seed": 42,
        "parameters": {"width": 512, "height": 768, "steps": 14},
    }
    async with _client(store, scope, adapter, storage) as client:
        created = await client.post(
            "/api/v1/jobs", json={**request, "idempotency_key": "poll-limit-retry"}
        )
        assert created.status_code == 202, created.text
        run_id = created.json()["job_id"]
        path = f"/api/v1/jobs/{run_id}"
        original = await store.get_run(scope, run_id)
        assert {key: original.request_json[key] for key in request} == request
        if isinstance(store, PostgresRunStore):
            # 合成 workflow の登録を再現する。Run の ingest は実装の登録照合を通す。
            manifest = worker._manifest(original)
            workflow_scope = {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
            async with store.session_factory.begin() as session:
                session.add(WorkflowDefinition(id=manifest.workflow_definition_id, name="Fixture", **workflow_scope))
                await session.flush()
                session.add(WorkflowVersion(
                    id=manifest.workflow_version_id, definition_id=manifest.workflow_definition_id,
                    version=1, definition_hash=manifest.workflow_hash, studio_definition_json={},
                    compiled_graph_hash=manifest.compiled_graph_hash, compiler_version=manifest.compiler_version,
                    **workflow_scope,
                ))
        assert await worker.run_once() == run_id
        failed = await store.get_run(scope, run_id)
        assert failed.status == RunStatus.FAILED
        assert failed.quarantine_reason == reason
        assert failed.request_json == original.request_json
        assert failed.prompt_id is not None
        assert adapter.submit_count == 1
        assert (await client.get(path)).json()["status"] == "failed"

        # キュー受付の重複クリックは 1 回だけ状態を進める。
        if isinstance(store, InMemoryRunQueue):
            retries = await asyncio.gather(*(client.post(f"{path}/retry") for _ in range(2)))
        else:
            # SQLite fixture は PostgreSQL の row lock をエミュレートしない。
            retries = [await client.post(f"{path}/retry") for _ in range(2)]
        assert sorted(response.status_code for response in retries) == [202, 409]
        queued = next(response.json() for response in retries if response.status_code == 202)
        assert queued["job_id"] == run_id
        assert queued["status"] == "queued"
        assert queued["progress"] == 0
        assert queued["cancel_requested"] is False
        assert queued["attempt"] == failed.attempt
        retrying = await store.get_run(scope, run_id)
        assert retrying.request_json == original.request_json
        assert retrying.prompt_id == failed.prompt_id

    # 元の prompt がまだ処理中なら再読込して再び上限に達する。
    assert await worker.run_once() == run_id
    assert adapter.submit_count == 1
    assert (await store.get_run(scope, run_id)).prompt_id == failed.prompt_id

    # 遅れて完了した同じ実行を再照会し、成果物を一度だけ保存する。
    adapter.prompts[failed.prompt_id].status = "succeeded"
    async with _client(store, scope, adapter, storage) as reconnected:
        assert (await reconnected.post(f"{path}/retry")).status_code == 202
        finisher = StudioWorker(store, adapter, storage, scope, WorkerConfig("fixture-finisher"))
        assert await finisher.run_once() == run_id
        completed = (await reconnected.get(path)).json()
        assert completed["status"] == "succeeded"
        assert len(completed["output_version_ids"]) == 1
        assert adapter.submit_count == 1
        assert await finisher.run_once() is None
