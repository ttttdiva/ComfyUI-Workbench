import asyncio
from types import SimpleNamespace

import pytest

from apps.worker import runner


class Store:
    def __init__(self, size):
        self.rows = [SimpleNamespace(run_id=f"run_{i:08d}", status="succeeded", output_version_id=f"outv_{i:08d}") for i in range(size)]
        self.pages = []

    async def list_runs(self, scope, *, limit, cursor):
        offset = int(cursor[4:]) if cursor else 0
        self.pages.append((offset, limit))
        end = min(offset + limit, len(self.rows))
        return self.rows[offset:end], f"cur_{end}" if end < len(self.rows) else None


def make_worker(size):
    worker = runner.StudioWorker.__new__(runner.StudioWorker)
    worker.scope = object()
    worker.store = Store(size)
    worker.canvas_store = object()
    worker.config = SimpleNamespace(storage_reconcile_seconds=3600, worker_id="wrk_synthetic", worker_heartbeat_seconds=60, poll_seconds=0.001, max_poll_seconds=1)
    worker._last_canvas_reconcile = 0.0
    worker._canvas_reconcile_cursor = None
    worker._canvas_reconcile_pending = []
    worker._canvas_reconcile_next_cursor = None
    worker._canvas_reconcile_retry = {}
    worker._stop = asyncio.Event()
    return worker


@pytest.mark.asyncio
async def test_bounded_pages_yield_to_prompt_and_visit_all():
    worker = make_worker(318)
    calls, prompt_counts = [], []
    async def project(run, completed):
        calls.append(run.run_id)
        return True
    worker._reconcile_canvas_completed = project
    async def noop(): return None
    async def prompt():
        prompt_counts.append(len(calls))
        if len(calls) == 318:
            await worker.stop()
    for name in runner._WORKER_LOOP_PHASES:
        setattr(worker, name, noop)
    worker.recover = worker.reconcile_canvas_completed_runs
    worker.run_prompt_once = prompt
    worker.heartbeat_once = noop
    await asyncio.wait_for(worker.run_forever(), 5)
    assert prompt_counts[0] == 4
    assert len(calls) == len(set(calls)) == 318
    assert calls == [r.run_id for r in worker.store.rows]
    assert all(limit <= 4 for _, limit in worker.store.pages)
    assert len(prompt_counts) >= 80


@pytest.mark.asyncio
async def test_failed_projection_retries_without_starving_following_pages():
    worker = make_worker(11)
    attempts = []
    async def project(run, completed):
        attempts.append(run.run_id)
        return not (run.run_id == "run_00000000" and attempts.count(run.run_id) == 1)
    worker._reconcile_canvas_completed = project
    for _ in range(5):
        await worker.reconcile_canvas_completed_runs()
    assert attempts.count("run_00000000") == 2
    assert all(attempts.count(row.run_id) == 1 for row in worker.store.rows[1:])
    assert not worker._canvas_reconcile_retry
    assert worker._canvas_reconcile_cursor is None


@pytest.mark.asyncio
async def test_persistent_failure_does_not_starve_later_pages():
    worker = make_worker(13)
    attempts = []
    async def project(run, completed):
        attempts.append(run.run_id)
        return run.run_id != "run_00000000"
    worker._reconcile_canvas_completed = project
    for _ in range(5):
        await worker.reconcile_canvas_completed_runs()
    assert set(attempts) == {row.run_id for row in worker.store.rows}
    assert all(attempts.count(row.run_id) == 1 for row in worker.store.rows[1:])
    assert list(worker._canvas_reconcile_retry) == ["run_00000000"]


@pytest.mark.asyncio
async def test_cancelled_projection_is_retained_for_next_tick():
    worker = make_worker(5)
    entered = asyncio.Event()
    async def blocked(run, completed):
        entered.set()
        await asyncio.Event().wait()
    worker._reconcile_canvas_completed = blocked
    task = asyncio.create_task(worker.reconcile_canvas_completed_runs())
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert worker._canvas_reconcile_pending[0].run_id == "run_00000000"
    seen = []
    async def success(run, completed):
        seen.append(run.run_id)
        return True
    worker._reconcile_canvas_completed = success
    await worker.reconcile_canvas_completed_runs()
    await worker.reconcile_canvas_completed_runs()
    assert seen == [row.run_id for row in worker.store.rows]
