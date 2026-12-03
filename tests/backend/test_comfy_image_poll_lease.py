"""CPU-only lease coverage for the normal Comfy image polling path."""

from __future__ import annotations

import asyncio
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage

from apps.worker.runner import StudioWorker, WorkerConfig


class SlowNormalComfyAdapter(FakeComfyAdapter):
    """Small fake that keeps the normal (non-Klein) poll branch observable."""

    def __init__(
        self,
        *,
        slow_progress: float = 0.0,
        crash_progress_once: bool = False,
    ) -> None:
        super().__init__(auto_complete=False)
        self.slow_progress = slow_progress
        self.crash_progress_once = crash_progress_once
        self.progress_started = asyncio.Event()

    async def progress(self, prompt_id: str):
        self.progress_started.set()
        if self.crash_progress_once:
            self.crash_progress_once = False
            raise asyncio.CancelledError()
        if self.slow_progress:
            await asyncio.sleep(self.slow_progress)
        prompt = self.prompts[prompt_id]
        if not prompt.canceled:
            prompt.status = "succeeded"
        return await super().progress(prompt_id)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


async def _run(
    tmp_path: Path,
    adapter: SlowNormalComfyAdapter,
    *,
    lease_seconds: int = 1,
    max_poll_seconds: float = 2.0,
    worker_id: str = "wrk_normal_comfy",
) -> tuple[InMemoryRunQueue, ScopeContext, StudioWorker, str]:
    scope = _scope()
    queue = InMemoryRunQueue(lease_seconds=lease_seconds)
    created = await queue.create_run(
        scope,
        {"prompt": "normal Comfy lease regression"},
        idempotency_key=f"normal-comfy-{opaque_id('key')}",
    )
    worker = _worker(
        queue,
        scope,
        adapter,
        CasStorage(tmp_path),
        worker_id=worker_id,
        max_poll_seconds=max_poll_seconds,
    )
    return queue, scope, worker, created.run.run_id


def _worker(
    queue: InMemoryRunQueue,
    scope: ScopeContext,
    adapter: SlowNormalComfyAdapter,
    storage: CasStorage,
    *,
    worker_id: str,
    max_poll_seconds: float,
) -> StudioWorker:
    return StudioWorker(
        queue,
        adapter,
        storage,
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig(
            worker_id,
            poll_seconds=0.01,
            max_poll_seconds=max_poll_seconds,
        ),
    )


@pytest.mark.asyncio
async def test_normal_comfy_slow_progress_renews_lease_without_reclaim(tmp_path: Path) -> None:
    adapter = SlowNormalComfyAdapter(slow_progress=1.2)
    queue, scope, worker, run_id = await _run(tmp_path, adapter, lease_seconds=1)
    worker._remote_heartbeat_interval = lambda: 0.05  # type: ignore[method-assign]

    task = asyncio.create_task(worker.run_once())
    try:
        await asyncio.wait_for(adapter.progress_started.wait(), 1.0)
        while not task.done():
            await asyncio.sleep(0.05)
            assert await queue.recover_expired() == []
        assert await task == run_id
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    completed = await queue.get_run(scope, run_id)
    assert completed.status.value == "succeeded"
    assert adapter.submit_count == 1
    assert sum(event["event_type"] == "run.heartbeat" for event in queue._events) >= 2


@pytest.mark.asyncio
async def test_normal_comfy_progress_timeout_is_bounded_and_fails_with_live_lease(tmp_path: Path) -> None:
    adapter = SlowNormalComfyAdapter(slow_progress=1.0)
    queue, scope, worker, run_id = await _run(
        tmp_path,
        adapter,
        lease_seconds=1,
        max_poll_seconds=0.05,
        worker_id="wrk_normal_comfy_timeout",
    )
    worker._remote_heartbeat_interval = lambda: 0.01  # type: ignore[method-assign]

    started = time.monotonic()
    assert await worker.run_once() == run_id
    assert time.monotonic() - started < 0.5

    failed = await queue.get_run(scope, run_id)
    assert failed.status.value == "failed"
    assert any(
        event["event_type"] == "run.failed"
        and event["run_id"] == run_id
        and event["payload"].get("reason") == "comfy_progress_timeout"
        for event in queue._events
    )
    assert adapter.submit_count == 1


@pytest.mark.asyncio
async def test_normal_comfy_cancel_during_progress_targets_same_prompt(tmp_path: Path) -> None:
    adapter = SlowNormalComfyAdapter(slow_progress=1.0)
    queue, scope, worker, run_id = await _run(
        tmp_path,
        adapter,
        lease_seconds=1,
        worker_id="wrk_normal_comfy_cancel",
    )
    worker._remote_heartbeat_interval = lambda: 0.02  # type: ignore[method-assign]

    task = asyncio.create_task(worker.run_once())
    try:
        await asyncio.wait_for(adapter.progress_started.wait(), 1.0)
        running = await queue.get_run(scope, run_id)
        assert running.prompt_id is not None
        prompt_id = running.prompt_id
        await queue.cancel(scope, run_id)
        assert await asyncio.wait_for(task, timeout=1.0) == run_id
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    cancelled = await queue.get_run(scope, run_id)
    assert cancelled.status.value == "cancelled"
    assert cancelled.prompt_id == prompt_id
    assert adapter.cancel_count == 1
    assert adapter.prompts[prompt_id].canceled is True
    assert adapter.submit_count == 1


@pytest.mark.asyncio
async def test_normal_comfy_existing_prompt_resume_does_not_resubmit(tmp_path: Path) -> None:
    adapter = SlowNormalComfyAdapter(crash_progress_once=True)
    queue, scope, first_worker, run_id = await _run(
        tmp_path,
        adapter,
        lease_seconds=1,
        worker_id="wrk_normal_comfy_first",
    )

    with pytest.raises(asyncio.CancelledError):
        await first_worker.run_once()
    crashed = await queue.get_run(scope, run_id)
    assert crashed.prompt_id is not None
    prompt_id = crashed.prompt_id
    queue._runs[run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    assert await queue.recover_expired() == [run_id]

    second_worker = _worker(
        queue,
        scope,
        adapter,
        first_worker.storage,
        worker_id="wrk_normal_comfy_second",
        max_poll_seconds=2.0,
    )
    assert await second_worker.run_once() == run_id

    completed = await queue.get_run(scope, run_id)
    assert completed.status.value == "succeeded"
    assert completed.prompt_id == prompt_id
    assert adapter.submit_count == 1
