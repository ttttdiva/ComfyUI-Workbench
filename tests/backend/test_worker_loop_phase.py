import asyncio
import json
import os
from datetime import datetime
from types import SimpleNamespace

import pytest

from apps.worker import runner


NAMES = (
    "reconcile_storage", "recover", "run_storyboard_automation_due_once",
    "run_prompt_once", "run_moss_caption_once", "run_h3_once",
    "run_pipeline_once", "run_body_repair_once", "run_once",
)


def make_worker():
    worker = runner.StudioWorker.__new__(runner.StudioWorker)
    worker._stop = asyncio.Event()
    worker.config = SimpleNamespace(worker_id="wrk_synthetic", worker_heartbeat_seconds=60,
                                    poll_seconds=60, max_poll_seconds=60)
    async def heartbeat():
        pass
    worker.heartbeat_once = heartbeat
    return worker


def test_phase_observes_hooks_and_stop(tmp_path, monkeypatch):
    path = tmp_path / "phase.json"
    monkeypatch.setattr(runner, "_WORKER_LOOP_PHASE_PATH", path)

    async def scenario():
        worker = make_worker()
        entered, release = asyncio.Event(), asyncio.Event()
        observed = []
        records = []
        write = runner._write_worker_loop_phase
        def capture(*args):
            write(*args)
            records.append(json.loads(path.read_text()))
        monkeypatch.setattr(runner, "_write_worker_loop_phase", capture)
        for index, name in enumerate(NAMES):
            async def hook(index=index, name=name):
                record = json.loads(path.read_text(encoding="utf-8"))
                assert record["phase"] == name and record["state"] == "start"
                assert record["pid"] == os.getpid() and record["worker_id"] == "wrk_synthetic"
                assert record["completed_at"] is None
                assert datetime.fromisoformat(record["started_at"]).utcoffset().total_seconds() == 0
                observed.append(name)
                if index == 0:
                    entered.set()
                    await release.wait()
                if index == 2:
                    raise ValueError("secret https://example.invalid/private")
                if index == 8:
                    await worker.stop()
            setattr(worker, name, hook)
        task = asyncio.create_task(worker.run_forever())
        await asyncio.wait_for(entered.wait(), 1)
        await asyncio.sleep(0.02)
        assert json.loads(path.read_text())["state"] == "start"
        release.set()
        await asyncio.wait_for(task, 1)
        record = json.loads(path.read_text())
        assert observed == list(NAMES)
        assert [(item["phase"], item["state"]) for item in records] == [
            (name, state) for index, name in enumerate(NAMES)
            for state in ("start", "failed" if index == 2 else "done")
        ]
        assert records[1]["elapsed_ms"] >= 10
        assert record["phase"] == NAMES[-1] and record["state"] == "done"
        assert record["completed_at"] and record["elapsed_ms"] >= 0
        assert set(record) == {"phase", "state", "started_at", "completed_at", "elapsed_ms", "pid", "worker_id"}
        assert len(list(tmp_path.iterdir())) == 1 and path.stat().st_size < 1024
    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["done", "failed", "cancelled"])
def test_recovery_inner_marker_survives_outer_loop(tmp_path, monkeypatch, outcome):
    path = tmp_path / "phase.json"
    monkeypatch.setattr(runner, "_WORKER_LOOP_PHASE_PATH", path)

    async def scenario():
        worker = make_worker()
        worker.scope = object()
        worker.config.max_poll_attempts = 3
        worker.pipeline_store = None
        entered, release = asyncio.Event(), asyncio.Event()
        records = []
        write = runner._write_worker_loop_phase

        def capture(*args):
            write(*args)
            records.append(json.loads(path.read_text()))

        monkeypatch.setattr(runner, "_write_worker_loop_phase", capture)

        async def empty(*args, **kwargs):
            return []

        async def prompt():
            entered.set()
            await release.wait()
            if outcome == "failed":
                raise ValueError("private synthetic value")
            return []

        async def stop_next():
            await worker.stop()

        for name in NAMES:
            setattr(worker, name, stop_next)
        worker.reconcile_storage = empty
        worker.recover = runner.StudioWorker.recover.__get__(worker)
        worker._recover_prompt_jobs = prompt
        worker.store = SimpleNamespace(recover_expired=empty)
        worker.reconcile_canvas_completed_runs = empty
        task = asyncio.create_task(worker.run_forever())
        await asyncio.wait_for(entered.wait(), 1)
        if outcome == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            await asyncio.wait_for(task, 1)
        markers = [(r["phase"], r["state"]) for r in records]
        if outcome == "done":
            assert ("recover", "done") in markers
            assert markers.index(("reconcile_canvas_completed_runs", "done")) < markers.index(("recover", "done"))
        else:
            assert ("recover_prompt_jobs", outcome) in markers
            assert ("recover", outcome) not in markers
        assert "private synthetic value" not in json.dumps(records)

    asyncio.run(scenario())


def test_failure_cancellation_and_write_error(tmp_path, monkeypatch):
    path = tmp_path / "phase.json"
    monkeypatch.setattr(runner, "_WORKER_LOOP_PHASE_PATH", path)

    async def scenario():
        worker = make_worker()
        entered = asyncio.Event()
        records = []
        write = runner._write_worker_loop_phase
        def capture(*args):
            write(*args)
            records.append(json.loads(path.read_text()))
        monkeypatch.setattr(runner, "_write_worker_loop_phase", capture)
        async def failing():
            raise RuntimeError("secret https://example.invalid/private")
        async def blocked():
            assert records[-2]["state"] == "failed"
            assert "secret" not in json.dumps(records) and "https" not in json.dumps(records)
            entered.set()
            await asyncio.Event().wait()
        for name in NAMES:
            setattr(worker, name, blocked)
        worker.reconcile_storage = failing
        task = asyncio.create_task(worker.run_forever())
        await asyncio.wait_for(entered.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        record = json.loads(path.read_text())
        assert record["phase"] == "recover" and record["state"] == "cancelled"
        assert record["completed_at"] and record["elapsed_ms"] >= 0
        assert len(list(tmp_path.iterdir())) == 1

        monkeypatch.setattr(runner, "_write_worker_loop_phase", write)
        worker = make_worker()
        calls = []
        async def hook():
            calls.append(1)
            await worker.stop()
        for name in NAMES:
            setattr(worker, name, hook)
        def broken(*args, **kwargs):
            raise OSError("secret")
        monkeypatch.setattr(runner.os, "replace", broken)
        await asyncio.wait_for(worker.run_forever(), 1)
        assert calls == [1] and len(list(tmp_path.iterdir())) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("outcome", ["done", "failed", "cancelled"])
def test_recovery_inner_phase_preserves_order_and_outcome(tmp_path, monkeypatch, outcome):
    path = tmp_path / "phase.json"
    monkeypatch.setattr(runner, "_WORKER_LOOP_PHASE_PATH", path)

    async def scenario():
        worker = make_worker()
        worker.scope = object()
        worker.config.max_poll_attempts = 3
        entered, release = asyncio.Event(), asyncio.Event()
        calls, records = [], []
        write = runner._write_worker_loop_phase

        def capture(*args):
            write(*args)
            records.append(json.loads(path.read_text()))

        monkeypatch.setattr(runner, "_write_worker_loop_phase", capture)

        async def step(name):
            calls.append(name)
            assert records[-1]["phase"] == name and records[-1]["state"] == "start"
            if name == "recover_runs":
                entered.set()
                await release.wait()
                if outcome == "failed":
                    raise ValueError("private synthetic value")
            return [name]

        async def prompt():
            return await step("recover_prompt_jobs")

        async def runs(scope):
            assert scope is worker.scope
            return await step("recover_runs")

        async def pipeline(scope, *, max_attempts):
            assert scope is worker.scope and max_attempts == 3
            return await step("recover_pipeline_leases")

        async def canvas():
            return await step("reconcile_canvas_completed_runs")

        worker._recover_prompt_jobs = prompt
        worker.store = SimpleNamespace(recover_expired=runs)
        worker.pipeline_store = SimpleNamespace(recover_expired_leases=pipeline)
        worker.reconcile_canvas_completed_runs = canvas
        task = asyncio.create_task(worker.recover())
        await asyncio.wait_for(entered.wait(), 1)
        assert json.loads(path.read_text())["phase"] == "recover_runs"
        assert json.loads(path.read_text())["state"] == "start"
        if outcome == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            if outcome == "failed":
                with pytest.raises(ValueError):
                    await task
            else:
                assert await task == list(runner._WORKER_RECOVERY_PHASES)
        expected = list(runner._WORKER_RECOVERY_PHASES if outcome == "done" else runner._WORKER_RECOVERY_PHASES[:2])
        assert calls == expected
        assert [(r["phase"], r["state"]) for r in records] == [
            (name, state) for name in expected
            for state in ("start", outcome if name == "recover_runs" else "done")
        ]
        assert "private synthetic value" not in json.dumps(records)

    asyncio.run(scenario())
