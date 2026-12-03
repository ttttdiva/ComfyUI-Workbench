"""画像ツールの復旧・lease・取消契約（外部 provider/GPU は使用しない）。

実 PostgresRunStore を SQLite transaction と任意の専用 PostgreSQL で検証する。
PostgreSQL は各テスト専用 schema で制約・FOR UPDATE・取消競合も検証する。
GENERATION_STUDIO_TEST_POSTGRES_URL がなければ PostgreSQL ケースだけ skip する。
"""
from __future__ import annotations

import asyncio
import gc
import io
import os
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from generation_studio.domain import (
    ExecutionManifest,
    FencingError,
    ImageExecutionSelection,
    MembershipRole,
    RunStatus,
    ScopeContext,
    opaque_id,
)
from generation_studio.image_tools import ImageToolSnapshot
from generation_studio.models import (
    Asset,
    Base,
    OutboxEvent,
    OutputVersion,
    Principal,
    Project,
    Run,
    RunEvent,
    RunLease,
    Workspace,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunRepository, PostgresRunStore
from generation_studio.storage import CasStorage
from PIL import Image
from sqlalchemy import CheckConstraint, MetaData, event, func, select, text, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from apps.worker.runner import StudioWorker, WorkerConfig


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(_type, _compiler, **_kw):
    return "JSON"


@pytest.fixture(params=["memory", "sqlalchemy_sqlite", "postgres"])
async def backend(request, tmp_path):
    scope = ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    factory = engine = admin_engine = None
    schema = None
    listeners = []
    # schema/setupや通常の取消・rollback検証に短leaseの実時間制約を混ぜない。
    # 1秒leaseを測る試験だけ、claim/start完了後に明示的に切り替える。
    if request.param == "memory":
        store = InMemoryRunQueue(lease_seconds=30)
    else:
        if request.param == "postgres":
            url = os.environ.get("GENERATION_STUDIO_TEST_POSTGRES_URL")
            if not url:
                pytest.skip("isolated PostgreSQL test URL is not configured")
            schema = "image_lifecycle_" + uuid.uuid4().hex
            admin_engine = create_async_engine(url)
            async with admin_engine.begin() as connection:
                await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
            engine = create_async_engine(
                url, connect_args={"server_settings": {"search_path": schema}},
            )
        else:
            engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'lifecycle.db'}")
        names = {
            "workspaces", "projects", "principals", "assets", "idempotency_keys",
            "runs", "run_leases", "run_attempts", "run_events", "outbox_events",
            "execution_manifests", "outputs", "output_versions",
            "workflow_definitions", "workflow_versions",
        }
        metadata = MetaData()
        for table in Base.metadata.tables.values():
            if table.name in names:
                table.to_metadata(metadata)
        for table in metadata.tables.values():
            for constraint in list(table.constraints):
                if request.param != "postgres" and isinstance(constraint, CheckConstraint):
                    table.constraints.remove(constraint)
        async with engine.begin() as connection:
            await connection.run_sync(metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
        # SQLite に Identity がない部分だけを補う。repository の実装は置換しない。
        sequence = [0]
        def assign_sequence(_mapper, _connection, row):
            sequence[0] += 1
            row.sequence = sequence[0]
        if request.param != "postgres":
            for model in (RunEvent, OutboxEvent):
                event.listen(model, "before_insert", assign_sequence)
                listeners.append((model, assign_sequence))
        async with factory() as session:
            session.add_all([
                Workspace(id=scope.workspace_id, name="回帰試験"),
                Principal(id=scope.principal_id, display_name="回帰試験"),
            ])
            await session.flush()
            session.add(Project(
                id=scope.project_id, workspace_id=scope.workspace_id, name="回帰試験",
            ))
            await session.commit()
        store = PostgresRunStore(factory, lease_seconds=30)
    result = SimpleNamespace(store=store, scope=scope, factory=factory, kind=request.param)
    try:
        yield result
    finally:
        for model, listener in listeners:
            event.remove(model, "before_insert", listener)
        if engine is not None:
            await engine.dispose()
        if admin_engine is not None:
            async with admin_engine.begin() as connection:
                await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
            await admin_engine.dispose()


async def _count_outputs(backend):
    if backend.factory is None:
        return len(backend.store._output_versions)
    async with backend.factory() as session:
        return await session.scalar(select(func.count()).select_from(OutputVersion))


async def _patch_run(backend, run_id, **values):
    if backend.factory is None:
        for key, value in values.items():
            setattr(backend.store._runs[run_id], key, value)
    else:
        async with backend.factory() as session:
            await session.execute(update(Run).where(Run.id == run_id).values(**values))
            await session.commit()


async def _expire(backend, run_id):
    expiry = datetime.now(UTC) - timedelta(seconds=1)
    if backend.factory is None:
        backend.store._runs[run_id].lease_expires_at = expiry
    else:
        async with backend.factory() as session:
            await session.execute(update(RunLease).where(RunLease.run_id == run_id).values(lease_expires_at=expiry))
            await session.commit()


async def _setup(backend, tmp_path, executor="local_image_tool"):
    store, scope = backend.store, backend.scope
    storage = CasStorage(tmp_path / "cas")
    payload = io.BytesIO()
    Image.new("RGB", (16, 12), "red").save(payload, format="PNG")
    source = storage.ingest(payload.getvalue(), mime_type="image/png", width=16, height=12)
    metadata = {
        "asset_id": source.asset_id, "workspace_id": scope.workspace_id,
        "project_id": scope.project_id, "checksum": source.checksum,
        "mime_type": source.mime_type, "byte_size": source.byte_size,
        "width": 16, "height": 12, "storage_key": source.storage_key,
        "state": "ready", "source": "upload", "metadata": {}, "provenance": {},
    }
    await store.create_asset(scope, metadata)
    snapshot = ImageToolSnapshot(
        operation="resize", source_type="asset", source_id=source.asset_id,
        source_asset_id=source.asset_id, source_checksum=source.checksum,
        parameters={"width": 8, "height": 6},
    )
    request = {
        "purpose": "image_tool", "output_kind": "image", "executor_kind": executor,
        "image_tool": snapshot.model_dump(mode="json"), "input_asset_ids": [source.asset_id],
    }
    if executor == "remote_image":
        request.update(purpose="image_generation", provider_id="novelai", model_id="nai-v5")
        request.pop("image_tool")
    created = await store.create_run(scope, request, idempotency_key=opaque_id("test"))
    created = getattr(created, "run", created)
    worker = StudioWorker(store, object(), storage, scope, WorkerConfig("wrk_image_lifecycle"))
    lease = await worker._claim()
    assert lease is not None
    run = await worker._start(lease)
    manifest = None if executor == "remote_image" else ExecutionManifest(
        run_id=created.run_id, scope=scope, executor_kind=executor,
        purpose=request["purpose"], input_asset_ids=(source.asset_id,),
        provider_id=request.get("provider_id"), model_id=request.get("model_id"),
    )
    return worker, lease, run, manifest, metadata


async def _setup_normal_image(backend, tmp_path):
    """Create one ordinary remote image Run for repository ingest races."""

    store, scope = backend.store, backend.scope
    storage = CasStorage(tmp_path / "normal-image-cas")
    payload = io.BytesIO()
    Image.new("RGB", (16, 12), "red").save(payload, format="PNG")
    source = storage.ingest(payload.getvalue(), mime_type="image/png", width=16, height=12)
    await store.create_asset(
        scope,
        {
            "asset_id": source.asset_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": source.checksum,
            "mime_type": source.mime_type,
            "byte_size": source.byte_size,
            "width": 16,
            "height": 12,
            "storage_key": source.storage_key,
            "state": "ready",
            "source": "upload",
            "metadata": {},
            "provenance": {},
        },
    )
    selection = ImageExecutionSelection(
        image_model_selection_id="ims_normal_cancel01",
        engine_id="ien_normal_cancel01",
        family_id="ifm_normal_cancel01",
        model_id="imd_normal_cancel01",
    )
    request = {
        "purpose": "image_generation",
        "output_kind": "image",
        "executor_kind": "remote_image",
        "provider_id": "bfl",
        "model_id": "flux-3-image",
        "prompt": "normal image cancellation race",
        "input_asset_ids": [source.asset_id],
        "image_selection": selection.model_dump(mode="json"),
    }
    created = await store.create_run(scope, request, idempotency_key=opaque_id("test"))
    created = getattr(created, "run", created)
    worker = StudioWorker(store, object(), storage, scope, WorkerConfig("wrk_normal_image"))
    lease = await worker._claim()
    assert lease is not None
    run = await worker._start(lease)
    manifest = ExecutionManifest(
        run_id=created.run_id,
        scope=scope,
        executor_kind="remote_image",
        provider_id="bfl",
        model_id="flux-3-image",
        purpose="image_generation",
        input_asset_ids=(source.asset_id,),
        image_selection=selection,
    )
    metadata = {
        "asset_id": source.asset_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": source.checksum,
        "mime_type": source.mime_type,
        "byte_size": source.byte_size,
        "width": 16,
        "height": 12,
        "storage_key": source.storage_key,
        "state": "ready",
        "source": "comfy",
        "metadata": {},
        "provenance": {"source": "normal-image-cancel-test"},
    }
    return worker, lease, run, manifest, metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_id", [None, "stale-comfy-handle"])
async def test_remote_output_pending_is_quarantined_without_resubmission(backend, tmp_path, prompt_id):
    worker, lease, run, _, _ = await _setup(backend, tmp_path, "remote_image")
    await worker._mark_output_pending(lease)
    await _patch_run(backend, run.run_id, prompt_id=prompt_id)
    await _expire(backend, run.run_id)
    assert await backend.store.recover_expired() == [run.run_id]
    recovered = await worker._get(run.run_id)
    assert recovered.status == RunStatus.QUARANTINED
    assert recovered.quarantine_reason == "remote_generation_uncertain"
    assert not recovered.output_pending
    assert await worker._claim() is None
    assert await backend.store.recover_expired() == []
    with pytest.raises(FencingError):
        await worker._heartbeat(lease)
    assert await _count_outputs(backend) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_local_pending_recovery_recomputes_with_new_fence_or_cancels(backend, tmp_path, cancel):
    worker, lease, run, manifest, _ = await _setup(backend, tmp_path)
    await worker._mark_output_pending(lease)
    if cancel:
        await backend.store.cancel(backend.scope, run.run_id)
    await _expire(backend, run.run_id)
    assert await backend.store.recover_expired() == [run.run_id]
    recovered = await worker._get(run.run_id)
    assert recovered.status == (RunStatus.CANCELLED if cancel else RunStatus.QUEUED)
    assert not recovered.output_pending
    assert await backend.store.recover_expired() == []
    with pytest.raises(FencingError):
        await worker._heartbeat(lease)
    fresh = await worker._claim()
    if cancel:
        assert fresh is None
    else:
        assert fresh is not None and fresh.fencing_token > lease.fencing_token
        current = await worker._start(fresh)
        await worker._run_local_image_tool_once(fresh, current, manifest)
        assert (await worker._get(run.run_id)).status == RunStatus.SUCCEEDED
        assert await _count_outputs(backend) == 1


@pytest.mark.asyncio
async def test_cancel_before_processing_never_calls_image_tool(backend, tmp_path, monkeypatch):
    worker, lease, run, manifest, _ = await _setup(backend, tmp_path)
    calls = []
    monkeypatch.setattr("generation_studio.image_tools.apply_image_tool", lambda *a, **kw: calls.append(1))
    await backend.store.cancel(backend.scope, run.run_id)
    await worker._run_local_image_tool_once(lease, run, manifest)
    assert (await worker._get(run.run_id)).status == RunStatus.CANCELLED
    assert calls == []
    assert await _count_outputs(backend) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["read", "apply", "publish", "ingest"])
async def test_heartbeat_spans_slow_io_processing_and_publication(backend, tmp_path, monkeypatch, phase):
    from generation_studio import image_tools
    # 前試験のAPI fixture循環参照の回収は短leaseの測定区間へ持ち込まない。
    # suiteで秒単位のgen2 GCを観測したため、claimとtask待機より前に回収する。
    # 1秒lease・2.3秒I/O待機・heartbeat停止検出は変更しない。
    gc.collect()
    worker, lease, run, manifest, _ = await _setup(backend, tmp_path)
    backend.store.lease_seconds = 1
    assert worker._remote_heartbeat_interval() == pytest.approx(1 / 3)
    heartbeat_calls = []
    original_heartbeat = worker._heartbeat
    async def heartbeat(value):
        heartbeat_calls.append(time.monotonic())
        renewed = await original_heartbeat(value)
        assert renewed.expires_at <= datetime.now(UTC) + timedelta(seconds=1)
        return renewed
    monkeypatch.setattr(worker, "_heartbeat", heartbeat)
    entered = asyncio.Event()
    loop = asyncio.get_running_loop()
    if phase == "ingest":
        original = worker._ingest_output
        async def delayed(*args, **kwargs):
            entered.set()
            await asyncio.sleep(2.3)
            return await original(*args, **kwargs)
        monkeypatch.setattr(worker, "_ingest_output", delayed)
    else:
        owner, name = (image_tools, "apply_image_tool") if phase == "apply" else (worker.storage, "open" if phase == "read" else "ingest")
        original = getattr(owner, name)
        def delayed(*args, **kwargs):
            loop.call_soon_threadsafe(entered.set)
            time.sleep(2.3)
            return original(*args, **kwargs)
        monkeypatch.setattr(owner, name, delayed)
    task = asyncio.create_task(worker._run_local_image_tool_once(lease, run, manifest))
    await asyncio.wait_for(entered.wait(), 2)
    while not task.done():
        await asyncio.sleep(0.05)
        assert await backend.store.recover_expired() == []
        assert await worker._claim() is None
    assert await task == run.run_id
    assert (await worker._get(run.run_id)).status == RunStatus.SUCCEEDED
    assert await _count_outputs(backend) == 1
    assert len(heartbeat_calls) >= 6
    stopped_count = len(heartbeat_calls)
    await asyncio.sleep(0.4)
    assert len(heartbeat_calls) == stopped_count


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["cancel", "fence", "heartbeat_error", "shutdown"])
async def test_running_sync_tool_cannot_publish_after_cancel_or_lost_lease(backend, tmp_path, monkeypatch, outcome):
    from generation_studio import image_tools
    worker, lease, run, manifest, _ = await _setup(backend, tmp_path)
    backend.store.lease_seconds = 1
    assert worker._remote_heartbeat_interval() == pytest.approx(1 / 3)
    entered = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    loop = asyncio.get_running_loop()
    original = image_tools.apply_image_tool
    def blocking(*args, **kwargs):
        loop.call_soon_threadsafe(entered.set)
        try:
            assert release.wait(4)
            return original(*args, **kwargs)
        finally:
            finished.set()
    monkeypatch.setattr(image_tools, "apply_image_tool", blocking)
    task = asyncio.create_task(worker._run_local_image_tool_once(lease, run, manifest))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        if outcome == "cancel":
            await backend.store.cancel(backend.scope, run.run_id)
        elif outcome == "fence":
            await _expire(backend, run.run_id)
            await backend.store.recover_expired()
        elif outcome == "heartbeat_error":
            async def fail_heartbeat(_lease):
                raise RuntimeError("synthetic heartbeat failure")
            monkeypatch.setattr(worker, "_heartbeat", fail_heartbeat)
        else:
            task.cancel()
        if outcome == "shutdown":
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            await asyncio.wait_for(task, 2)
        assert not finished.is_set()  # 同期スレッドを停止できたとは扱わない。
        assert await _count_outputs(backend) == 0
        if outcome == "cancel":
            assert (await worker._get(run.run_id)).status == RunStatus.CANCELLED
    finally:
        release.set()
        await asyncio.to_thread(finished.wait, 2)
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    await asyncio.sleep(0.4)
    assert await _count_outputs(backend) == 0
    assert (await worker._get(run.run_id)).status != RunStatus.SUCCEEDED


@pytest.mark.asyncio
async def test_cancel_between_last_check_and_atomic_ingest(backend, tmp_path, monkeypatch):
    worker, lease, run, manifest, _ = await _setup(backend, tmp_path)
    original = worker._ingest_output
    async def cancel_then_ingest(*args, **kwargs):
        await backend.store.cancel(backend.scope, run.run_id)
        return await original(*args, **kwargs)
    monkeypatch.setattr(worker, "_ingest_output", cancel_then_ingest)
    gallery_calls = []
    async def record(*args):
        gallery_calls.append(args)
    monkeypatch.setattr(worker, "_record_gallery_item_for_output", record)
    await worker._run_local_image_tool_once(lease, run, manifest)
    assert (await worker._get(run.run_id)).status == RunStatus.CANCELLED
    assert await _count_outputs(backend) == 0
    assert gallery_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_ingest_fault_rolls_back_output_and_cancel_acknowledgement(backend, tmp_path, monkeypatch, cancel):
    worker, lease, run, manifest, metadata = await _setup(backend, tmp_path)
    await worker._mark_output_pending(lease)
    if cancel:
        await backend.store.cancel(backend.scope, run.run_id)
    before = await worker._get(run.run_id)
    if backend.factory is None:
        original = backend.store._record
        def fail(row, name, **kwargs):
            original(row, name, **kwargs)
            raise RuntimeError("synthetic publication fault")
        monkeypatch.setattr(backend.store, "_record", fail)
        events_before = list(backend.store._events)
        sequence_before = backend.store._event_sequence
    else:
        original = PostgresRunRepository._emit
        def fail(self, row, name, payload=None):
            original(self, row, name, payload)
            raise RuntimeError("synthetic publication fault")
        monkeypatch.setattr(PostgresRunRepository, "_emit", fail)
    with pytest.raises(RuntimeError, match="publication fault"):
        await worker._ingest_output(lease, manifest, metadata)
    after = await worker._get(run.run_id)
    assert after.model_dump() == before.model_dump()
    assert await _count_outputs(backend) == 0
    if backend.factory is None:
        assert backend.store._events == events_before
        assert backend.store._event_sequence == sequence_before


@pytest.mark.asyncio
async def test_committed_output_survives_late_heartbeat_and_records_gallery(backend, tmp_path, monkeypatch):
    # この試験はcommit後の応答待機を検証する。短leaseの更新/失効は別試験で
    # 扱い、DB transaction中の1秒超過が目的の境界より先に失敗しないようにする。
    worker, lease, run, manifest, _ = await _setup(backend, tmp_path)
    committed = asyncio.Event()
    late_heartbeat = asyncio.Event()
    terminal_observed = asyncio.Event()
    release_response = asyncio.Event()
    failed_heartbeat_tasks = []
    original = worker._ingest_output
    async def committed_but_delayed(*args, **kwargs):
        result = await original(*args, **kwargs)
        committed.set()
        await release_response.wait()
        return result
    monkeypatch.setattr(worker, "_ingest_output", committed_but_delayed)
    original_heartbeat = worker._heartbeat
    async def fail_after_commit(current_lease):
        if committed.is_set():
            failed_heartbeat_tasks.append(asyncio.current_task())
            late_heartbeat.set()
            raise FencingError("synthetic post-commit heartbeat failure")
        return await original_heartbeat(current_lease)
    monkeypatch.setattr(worker, "_heartbeat", fail_after_commit)
    monkeypatch.setattr(worker, "_remote_heartbeat_interval", lambda: 0.01)
    original_get = worker._get
    async def observe_terminal(run_id):
        current = await original_get(run_id)
        if late_heartbeat.is_set() and current.status == RunStatus.SUCCEEDED:
            terminal_observed.set()
        return current
    monkeypatch.setattr(worker, "_get", observe_terminal)
    gallery_calls = []
    async def record(*args):
        gallery_calls.append(args)
    monkeypatch.setattr(worker, "_record_gallery_item_for_output", record)
    task = asyncio.create_task(worker._run_local_image_tool_once(lease, run, manifest))
    try:
        await asyncio.wait_for(committed.wait(), 10)
        await asyncio.wait_for(late_heartbeat.wait(), 10)
        await asyncio.wait_for(terminal_observed.wait(), 10)
        # 失敗heartbeatが確定済み成功を観測しても、公開応答の待機は取り消さない。
        assert not task.done()
        assert len(failed_heartbeat_tasks) == 1
        assert failed_heartbeat_tasks[0] is not task
        assert not failed_heartbeat_tasks[0].done()
        assert await _count_outputs(backend) == 1
        assert not gallery_calls
        release_response.set()
        await asyncio.wait_for(task, 10)
    finally:
        release_response.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert (await worker._get(run.run_id)).status == RunStatus.SUCCEEDED
    assert await _count_outputs(backend) == 1
    assert len(gallery_calls) == 1


@pytest.mark.asyncio
async def test_unqueryable_pending_is_terminal_instead_of_stranded(backend, tmp_path):
    created = await backend.store.create_run(
        backend.scope, {"prompt": "synthetic"}, idempotency_key=opaque_id("test"),
    )
    run = getattr(created, "run", created)
    worker = StudioWorker(
        backend.store, object(), CasStorage(tmp_path / "cas"),
        backend.scope, WorkerConfig("wrk_unqueryable"),
    )
    lease = await worker._claim()
    await worker._start(lease)
    await worker._mark_output_pending(lease)
    await _expire(backend, run.run_id)
    assert await backend.store.recover_expired() == [run.run_id]
    current = await worker._get(run.run_id)
    assert current.status == RunStatus.QUARANTINED
    assert current.quarantine_reason == "output_recovery_uncertain"
    assert not current.output_pending
    assert await worker._claim() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", [True, False])
async def test_postgres_row_lock_serializes_cancel_and_ingest(backend, tmp_path, monkeypatch, cancel_first):
    if backend.kind != "postgres":
        pytest.skip("requires native PostgreSQL row locks")
    worker, lease, run, manifest, metadata = await _setup(backend, tmp_path)
    await worker._mark_output_pending(lease)
    if cancel_first:
        async with backend.factory() as session:
            row = await session.scalar(select(Run).where(Run.id == run.run_id).with_for_update())
            row.cancel_requested = True
            await session.flush()
            ingest_task = asyncio.create_task(worker._ingest_output(lease, manifest, metadata))
            await asyncio.sleep(0.1)
            assert not ingest_task.done()
            await session.commit()
        completed = await asyncio.wait_for(ingest_task, 2)
        assert completed.status == RunStatus.CANCELLED
        assert await _count_outputs(backend) == 0
    else:
        locked = asyncio.Event()
        release = asyncio.Event()
        original = PostgresRunRepository._fenced_run
        async def hold_run_lock(self, *args, **kwargs):
            result = await original(self, *args, **kwargs)
            locked.set()
            await release.wait()
            return result
        monkeypatch.setattr(PostgresRunRepository, "_fenced_run", hold_run_lock)
        ingest_task = asyncio.create_task(worker._ingest_output(lease, manifest, metadata))
        await asyncio.wait_for(locked.wait(), 2)
        cancel_task = asyncio.create_task(backend.store.cancel(backend.scope, run.run_id))
        try:
            await asyncio.sleep(0.1)
            assert not cancel_task.done()
        finally:
            release.set()
        completed, cancelled = await asyncio.wait_for(asyncio.gather(ingest_task, cancel_task), 2)
        assert completed.status == cancelled.status == RunStatus.SUCCEEDED
        assert not cancelled.cancel_requested
        assert await _count_outputs(backend) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", [True, False])
async def test_postgres_row_lock_serializes_normal_image_cancel_and_ingest(backend, tmp_path, monkeypatch, cancel_first):
    if backend.kind != "postgres":
        pytest.skip("requires native PostgreSQL row locks")
    worker, lease, run, manifest, metadata = await _setup_normal_image(backend, tmp_path)
    await worker._mark_output_pending(lease)
    if cancel_first:
        async with backend.factory() as session:
            row = await session.scalar(select(Run).where(Run.id == run.run_id).with_for_update())
            row.cancel_requested = True
            await session.flush()
            ingest_task = asyncio.create_task(worker._ingest_output(lease, manifest, metadata))
            await asyncio.sleep(0.1)
            assert not ingest_task.done()
            await session.commit()
        cancelled = await asyncio.wait_for(ingest_task, 2)
        assert cancelled.status == RunStatus.CANCELLED
        assert await _count_outputs(backend) == 0
    else:
        locked = asyncio.Event()
        release = asyncio.Event()
        original = PostgresRunRepository._fenced_run

        async def hold_run_lock(self, *args, **kwargs):
            result = await original(self, *args, **kwargs)
            locked.set()
            await release.wait()
            return result

        monkeypatch.setattr(PostgresRunRepository, "_fenced_run", hold_run_lock)
        ingest_task = asyncio.create_task(worker._ingest_output(lease, manifest, metadata))
        await asyncio.wait_for(locked.wait(), 2)
        cancel_task = asyncio.create_task(backend.store.cancel(backend.scope, run.run_id))
        try:
            await asyncio.sleep(0.1)
            assert not cancel_task.done()
        finally:
            release.set()
        completed, cancelled = await asyncio.wait_for(
            asyncio.gather(ingest_task, cancel_task),
            2,
        )
        assert completed.status == cancelled.status == RunStatus.SUCCEEDED
        assert not cancelled.cancel_requested
        assert await _count_outputs(backend) == 1


@pytest.mark.asyncio
async def test_output_version_provenance_is_run_bound_when_asset_checksum_is_deduplicated(backend, tmp_path):
    """Distinct Runs sharing CAS bytes keep independent postprocess facts."""

    first_worker, first_lease, _first_run, first_manifest, first_metadata = await _setup_normal_image(
        backend, tmp_path / "shared-a"
    )
    legacy_asset_provenance = {
        "source": "legacy-asset",
        "image_postprocess": {"status": "applied"},
        "image_postprocess_status": "applied",
        "video_postprocess": {"status": "applied"},
        "video_postprocess_status": "applied",
        "generation_result": {"actual_seed": 123},
        "actual_seed": 123,
        "requested_seed": 42,
        "provider_generation_id": "provider_legacy",
    }
    if backend.factory is None:
        asset_key = (backend.scope.workspace_id, backend.scope.project_id, first_metadata["checksum"])
        asset = backend.store._assets[asset_key]
        backend.store._assets[asset_key] = asset.model_copy(update={"provenance": legacy_asset_provenance})
    else:
        async with backend.factory() as session:
            await session.execute(
                update(Asset)
                .where(
                    Asset.workspace_id == backend.scope.workspace_id,
                    Asset.project_id == backend.scope.project_id,
                    Asset.checksum == first_metadata["checksum"],
                )
                .values(provenance_json=legacy_asset_provenance)
            )
            await session.commit()
    await first_worker._mark_output_pending(first_lease)
    first_metadata = {
        **first_metadata,
        "output_provenance": {
            "image_postprocess": {
                "operation": "auto_mosaic",
                "status": "applied",
                "source_checksum": "a" * 64,
                "output_checksum": "b" * 64,
            }
        },
    }
    completed_a = await first_worker._ingest_output(first_lease, first_manifest, first_metadata)

    second_worker, second_lease, _second_run, second_manifest, second_metadata = await _setup_normal_image(
        backend, tmp_path / "shared-b"
    )
    await second_worker._mark_output_pending(second_lease)
    completed_b = await second_worker._ingest_output(second_lease, second_manifest, second_metadata)

    assert completed_a.output_asset_ids == completed_b.output_asset_ids
    assert completed_a.output_version_id != completed_b.output_version_id

    async def read_provenance(completed):
        reference = await backend.store.resolve_output_version_reference(
            backend.scope,
            completed.output_version_id,
            expected_media="image",
        )
        return await backend.store.resolve_output_version_provenance(
            backend.scope,
            completed.output_version_id,
            expected_run_id=completed.run_id,
            expected_manifest_id=completed.manifest_id,
            expected_asset_id=reference["asset_id"],
            expected_checksum=reference["checksum"],
        )

    provenance_a = await read_provenance(completed_a)
    provenance_b = await read_provenance(completed_b)
    assert provenance_a["provenance"]["image_postprocess"]["status"] == "applied"
    assert provenance_b["provenance"]["source"] == "legacy-asset"
    assert "image_postprocess" not in provenance_b["provenance"]
    assert "video_postprocess" not in provenance_b["provenance"]
    assert "generation_result" not in provenance_b["provenance"]
    assert "actual_seed" not in provenance_b["provenance"]
    assert "requested_seed" not in provenance_b["provenance"]
    assert "provider_generation_id" not in provenance_b["provenance"]


@pytest.mark.asyncio
async def test_repository_normal_image_cancel_before_ingest_has_no_output(backend, tmp_path):
    if backend.kind == "memory":
        pytest.skip("requires the repository ingest transaction")
    worker, lease, run, manifest, metadata = await _setup_normal_image(backend, tmp_path)
    await worker._mark_output_pending(lease)
    await backend.store.cancel(backend.scope, run.run_id)

    cancelled = await worker._ingest_output(lease, manifest, metadata)
    assert cancelled.status == RunStatus.CANCELLED
    assert await _count_outputs(backend) == 0
