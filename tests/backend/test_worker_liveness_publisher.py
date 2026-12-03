import asyncio
from datetime import timezone
from types import SimpleNamespace

import pytest

from apps.worker.runner import StudioWorker


def test_liveness_during_hook_and_publisher_cleanup(caplog):
    async def scenario(exit_mode):
        started = asyncio.Event()
        release = asyncio.Event()
        enough = asyncio.Event()
        calls = []
        records = []
        baseline = set(asyncio.all_tasks())

        class Heartbeats:
            async def record_heartbeat(self, worker_id, observed_at):
                calls.append((worker_id, observed_at))
                if len(calls) == 1:
                    raise RuntimeError("synthetic secret")
                # Model the store's per-worker insert generation=0 / update +1.
                records.append((worker_id, observed_at, len(records)))
                if len(records) >= 2:
                    enough.set()

        worker = StudioWorker.__new__(StudioWorker)
        worker._stop = asyncio.Event()
        worker._last_worker_heartbeat = 0.0
        worker.worker_heartbeat_failures = 0
        worker.heartbeat_store = Heartbeats()
        worker.scope = object()
        worker.config = SimpleNamespace(worker_id="wrk_synthetic", worker_heartbeat_seconds=0.01,
                                        poll_seconds=0.01, max_poll_seconds=0.1)
        hook_calls = []

        async def hook():
            hook_calls.append("hook")
            started.set()
            await release.wait()

        async def other():
            hook_calls.append("other")

        for name in ("reconcile_storage", "recover", "run_storyboard_automation_due_once",
                     "run_prompt_once", "run_moss_caption_once", "run_h3_once", "run_pipeline_once",
                     "run_body_repair_once", "run_once"):
            setattr(worker, name, other)
        worker.run_h3_once = hook
        task = asyncio.create_task(worker.run_forever())
        await asyncio.wait_for(started.wait(), 1)
        before = list(hook_calls)
        await asyncio.wait_for(enough.wait(), 1)
        assert hook_calls == before
        assert calls[0][0] == "wrk_synthetic"
        assert [record[2] for record in records] == list(range(len(records)))
        assert all(record[0] == "wrk_synthetic" and record[1].tzinfo == timezone.utc for record in records)
        assert worker.worker_heartbeat_failures == 1
        if exit_mode == "stop":
            await worker.stop()
            release.set()
            await asyncio.wait_for(task, 1)
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await asyncio.sleep(0)
        assert not (set(asyncio.all_tasks()) - baseline)
        count = len(calls)
        await asyncio.sleep(0.03)
        assert len(calls) == count

    asyncio.run(scenario("stop"))
    asyncio.run(scenario("cancel"))
    assert "synthetic secret" not in caplog.text
