"""Turbo の送信不確定窓と永続 prompt の復旧契約。"""
from __future__ import annotations

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.domain import FencingError, InvalidTransition, RunStatus, body_digest, opaque_id
from generation_studio.storage import CasStorage
from tests.recovery.test_image_tool_lifecycle import backend, _expire, _patch_run  # noqa: F401


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_requested", [False, True])
async def test_running_without_durable_prompt_is_quarantined(backend, tmp_path, cancel_requested):
    store, scope = backend.store, backend.scope
    created = await store.create_run(scope, {"generation_method": "h3_turbo"}, idempotency_key=opaque_id("test"))
    run = getattr(created, "run", created)
    worker = StudioWorker(store, object(), CasStorage(tmp_path / "cas"), scope, WorkerConfig("old-worker"))
    lease = await worker._claim()
    await worker._start(lease)
    if cancel_requested:
        await store.cancel(scope, run.run_id)
    await _expire(backend, run.run_id)
    assert await store.recover_expired() == [run.run_id]
    recovered = await store.get_run(scope, run.run_id)
    assert recovered.status == RunStatus.QUARANTINED
    assert recovered.quarantine_reason == "h3_turbo_submission_uncertain"
    assert await worker._claim() is None
    with pytest.raises(FencingError):
        await worker._heartbeat(lease)
    with pytest.raises(InvalidTransition, match="H3 Turbo retry"):
        await store.retry(scope, run.run_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("output_pending", [False, True])
async def test_durable_prompt_is_retained_for_query_only_recovery(backend, tmp_path, output_pending):
    store, scope = backend.store, backend.scope
    created = await store.create_run(scope, {"generation_method": "h3_turbo"}, idempotency_key=opaque_id("test"))
    run = getattr(created, "run", created)
    worker = StudioWorker(store, object(), CasStorage(tmp_path / "cas"), scope, WorkerConfig("old-worker"))
    lease = await worker._claim()
    await worker._start(lease)
    if backend.factory is None:
        await store.set_prompt_id(scope, lease, "durable-prompt")
    else:
        await store.set_prompt_id(scope, lease.run_id, lease.worker_id, lease.fencing_token, "durable-prompt")
    if output_pending:
        await worker._mark_output_pending(lease)
    await _expire(backend, run.run_id)
    assert await store.recover_expired() == [run.run_id]
    recovered = await store.get_run(scope, run.run_id)
    assert recovered.status == RunStatus.QUEUED
    assert recovered.prompt_id == "durable-prompt"
    assert not recovered.output_pending


@pytest.mark.asyncio
async def test_output_pending_without_prompt_blocks_generic_retry(backend, tmp_path):
    store, scope = backend.store, backend.scope
    created = await store.create_run(scope, {"generation_method": "h3_turbo"}, idempotency_key=opaque_id("test"))
    run = getattr(created, "run", created)
    worker = StudioWorker(store, object(), CasStorage(tmp_path / "cas"), scope, WorkerConfig("old-worker"))
    lease = await worker._claim()
    await worker._start(lease)
    await worker._mark_output_pending(lease)
    await _expire(backend, run.run_id)
    assert await store.recover_expired() == [run.run_id]
    recovered = await store.get_run(scope, run.run_id)
    assert recovered.status == RunStatus.QUARANTINED
    assert recovered.quarantine_reason == "output_recovery_uncertain"
    with pytest.raises(InvalidTransition, match="H3 Turbo retry"):
        await store.retry(scope, run.run_id)


@pytest.mark.asyncio
async def test_claimed_turbo_before_start_can_requeue(backend, tmp_path):
    store, scope = backend.store, backend.scope
    created = await store.create_run(scope, {"generation_method": "h3_turbo"}, idempotency_key=opaque_id("test"))
    run = getattr(created, "run", created)
    worker = StudioWorker(store, object(), CasStorage(tmp_path / "cas"), scope, WorkerConfig("old-worker"))
    assert await worker._claim()
    await _expire(backend, run.run_id)
    assert await store.recover_expired() == [run.run_id]
    assert (await store.get_run(scope, run.run_id)).status == RunStatus.QUEUED


@pytest.mark.asyncio
async def test_execution_receipt_is_bound_fenced_immutable_and_recoverable(backend, tmp_path):
    store, scope = backend.store, backend.scope
    request = {"generation_method": "h3_turbo", "compiled_graph_hash": "a" * 64}
    created = await store.create_run(scope, request, idempotency_key=opaque_id("test"))
    run = getattr(created, "run", created)
    worker = StudioWorker(store, object(), CasStorage(tmp_path / "cas"), scope, WorkerConfig("old-worker"))
    lease = await worker._claim()
    await worker._start(lease)
    async def write(payload):
        if backend.factory is None:
            return await store.record_h3_turbo_execution_receipt(scope, lease, payload)
        return await store.record_h3_turbo_execution_receipt(scope, lease.run_id, lease.worker_id, lease.fencing_token, payload)
    receipt = {"runtime_receipt": {"request_digest": body_digest(run.request_json),
        "source_graph_hash": "a" * 64, "evidence": {"receipt_id": "synthetic"}},
        "compiled_graph_hash": "b" * 64}
    assert await store.get_h3_turbo_execution_receipt(scope, run.run_id) is None
    with pytest.raises(ValueError):
        await write({**receipt, "runtime_receipt": {**receipt["runtime_receipt"], "request_digest": "0" * 64}})
    with pytest.raises(ValueError):
        await write({**receipt, "runtime_receipt": {**receipt["runtime_receipt"], "evidence": {"receipt_id": "C:/secret"}}})
    await write(receipt)
    await write(receipt)
    with pytest.raises(InvalidTransition):
        await write({**receipt, "compiled_graph_hash": "c" * 64})
    await _expire(backend, run.run_id)
    assert await store.recover_expired() == [run.run_id]
    assert await store.get_h3_turbo_execution_receipt(scope, run.run_id) == receipt
    with pytest.raises(FencingError):
        await write(receipt)
