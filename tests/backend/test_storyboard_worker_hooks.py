from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.queue import Lease
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_storyboard_worker",
        session_id="ses_storyboard_worker",
        workspace_id="wsp_storyboard_worker",
        project_id="prj_storyboard_worker",
        role=MembershipRole.WORKER,
    )


def _worker(tmp_path, store, **kwargs) -> StudioWorker:
    return StudioWorker(
        store,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        _scope(),
        WorkerConfig(worker_id="wrk_storyboard_worker"),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_completion_hook_runs_after_durable_ingest(tmp_path):
    events: list[str] = []

    class Store:
        async def ingest_output(self, scope, run_id, worker_id, fencing_token, manifest, asset_metadata):
            del scope, worker_id, fencing_token, manifest, asset_metadata
            events.append("store.ingest_output")
            return SimpleNamespace(run_id=run_id, output_version_id="outv_storyboard_worker")

    async def completion(*, event_type, scope, run, output_version_id):
        assert event_type == "run.completed"
        assert scope.project_id == "prj_storyboard_worker"
        assert run.run_id == "run_storyboard_worker"
        assert output_version_id == "outv_storyboard_worker"
        events.append("automation.completion")

    worker = _worker(tmp_path, Store(), storyboard_automation_completion_hook=completion)
    completed = await worker._ingest_output(
        Lease(
            run_id="run_storyboard_worker",
            worker_id="wrk_storyboard_worker",
            fencing_token=1,
            expires_at=datetime.now().astimezone(),
        ),
        SimpleNamespace(image_selection=None),
        {},
    )

    assert completed.output_version_id == "outv_storyboard_worker"
    assert events == ["store.ingest_output", "automation.completion"]


@pytest.mark.asyncio
async def test_completion_hook_failure_does_not_change_canonical_result(tmp_path):
    class Store:
        async def ingest_output(self, *args):
            return SimpleNamespace(run_id="run_storyboard_worker", output_version_id="outv_storyboard_worker")

    async def failing(**_kwargs):
        raise RuntimeError("hook failure")

    worker = _worker(tmp_path, Store(), storyboard_automation_completion_hook=failing)
    completed = await worker._ingest_output(
        Lease("run_storyboard_worker", "wrk_storyboard_worker", 1, datetime.now().astimezone()),
        SimpleNamespace(image_selection=None),
        {},
    )

    assert completed.output_version_id == "outv_storyboard_worker"


@pytest.mark.asyncio
async def test_due_hook_uses_existing_worker_tick_contract(tmp_path):
    calls: list[dict[str, object]] = []

    class DueDispatcher:
        async def dispatch_due(self, *, event_type, scope, now):
            calls.append({"event_type": event_type, "scope": scope, "now": now})

    worker = _worker(tmp_path, object(), storyboard_automation_due_hook=DueDispatcher())
    await worker.run_storyboard_automation_due_once()

    assert len(calls) == 1
    assert calls[0]["event_type"] == "schedule.due"
    assert calls[0]["scope"].project_id == "prj_storyboard_worker"
    assert isinstance(calls[0]["now"], datetime)


@pytest.mark.asyncio
async def test_due_hook_failure_is_isolated_from_existing_worker_tick(tmp_path):
    class DueDispatcher:
        async def dispatch_due(self, **_kwargs):
            raise RuntimeError("due failure")

    worker = _worker(tmp_path, object(), storyboard_automation_due_hook=DueDispatcher())
    await worker.run_storyboard_automation_due_once()
