"""Canvas PromptJob end-to-end deadline and fencing contract tests."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone

import pytest

import apps.worker.runner as worker_runner
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import InMemoryPromptStore, PromptOutput, PromptRequest
from generation_studio.queue import (
    CANVAS_PROMPT_DEADLINE_SECONDS,
    canvas_prompt_deadline,
    terminalize_canvas_prompt_timeout,
)
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _canvas_request(key: str) -> PromptRequest:
    return PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="Make the selected Canvas instruction semantic",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key=key,
    )


def _worker(store: InMemoryPromptStore, scope: ScopeContext, tmp_path, *, deadline: float) -> StudioWorker:
    return StudioWorker(
        object(),
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig(
            opaque_id("wrk"),
            canvas_prompt_deadline_seconds=deadline,
        ),
        llm_store=store,
    )


@pytest.mark.asyncio
async def test_canvas_prompt_timeout_commits_failed_before_provider_teardown(tmp_path) -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    provider = store.providers.resolve("fake", "fake-v1")
    started = asyncio.Event()
    release = asyncio.Event()
    cancel_status: list[str] = []

    async def slow_generate(_request, _assets, _cancel):
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            # Simulate a runtime/provider that ignores cancellation long
            # enough to return a late result.  The fencing token must reject
            # that result after the timeout row commits.
            await release.wait()
        return PromptOutput(
            positive="late summary",
            structured_content={
                "kind": "canvas_agent_provider_output",
                "summary": "late summary",
                "updates": [],
            },
        )

    provider.generate = slow_generate  # type: ignore[method-assign]

    async def observe_cancel(_generation_id: str) -> None:
        cancel_status.append((await store.get_job(scope, job.job_id)).status)

    # The provider hook is deliberately observed through the server-owned
    # cancel seam; it must run only after the durable timeout commit.
    provider.cancel = observe_cancel  # type: ignore[method-assign]
    job = await store.create_job(scope, _canvas_request("canvas-deadline-slow-01"))
    # Anchor the short test budget immediately before claiming so setup time
    # does not exercise the queued-expiry branch below.
    store.jobs[job.job_id] = job.model_copy(update={"created_at": datetime.now(timezone.utc)})
    worker = _worker(store, scope, tmp_path, deadline=1.0)

    task = asyncio.create_task(worker.run_prompt_once())
    await asyncio.wait_for(started.wait(), timeout=2.0)
    result = await asyncio.wait_for(task, timeout=2.0)
    assert result == job.job_id

    failed = await store.get_job(scope, job.job_id)
    assert failed.status == "failed"
    assert failed.error_code == "provider_timeout"
    assert failed.cancel_requested is True
    assert failed.lease_owner is None
    assert failed.lease_expires_at is None
    # A timeout increments the fence so a provider response from the old
    # worker lease cannot resurrect a draft/plan.
    assert failed.fencing_token == 2
    assert failed.draft_id is None
    assert cancel_status == ["failed"]

    release.set()
    await asyncio.sleep(0.05)
    late = await store.get_job(scope, job.job_id)
    assert late.status == "failed"
    assert late.error_code == "provider_timeout"
    assert late.draft_id is None


@pytest.mark.asyncio
async def test_canvas_worker_cancellation_commits_interruption_before_provider_cancel(tmp_path) -> None:
    """Cancelling the worker fences the Canvas row before provider teardown."""

    scope = _scope()
    store = InMemoryPromptStore()
    provider = store.providers.resolve("fake", "fake-v1")
    started = asyncio.Event()
    release = asyncio.Event()
    observed: list[tuple[str, str | None]] = []

    async def slow_generate(_request, _assets, _cancel):
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            # Keep the provider task alive long enough to prove that the
            # worker's durable CAS happened before the provider cancel hook.
            await release.wait()
        return PromptOutput(
            positive="late summary",
            structured_content={
                "kind": "canvas_agent_provider_output",
                "summary": "late summary",
                "updates": [],
            },
        )

    provider.generate = slow_generate  # type: ignore[method-assign]
    job = await store.create_job(scope, _canvas_request("canvas-worker-interrupted-01"))
    store.jobs[job.job_id] = job.model_copy(update={"created_at": datetime.now(timezone.utc)})

    async def observe_cancel(_generation_id: str) -> None:
        current = await store.get_job(scope, job.job_id)
        observed.append((current.status, current.error_code))

    provider.cancel = observe_cancel  # type: ignore[method-assign]
    worker = _worker(store, scope, tmp_path, deadline=5.0)
    task = asyncio.create_task(worker.run_prompt_once())
    await asyncio.wait_for(started.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)

    interrupted = await store.get_job(scope, job.job_id)
    assert interrupted.status == "failed"
    assert interrupted.error_code == "worker_interrupted"
    assert interrupted.cancel_requested is True
    assert interrupted.fencing_token == 2
    assert interrupted.lease_owner is None
    assert interrupted.lease_expires_at is None
    assert observed == [("failed", "worker_interrupted")]

    # A late provider result cannot resurrect the terminal row.
    release.set()
    await asyncio.sleep(0.05)
    late = await store.get_job(scope, job.job_id)
    assert late.status == "failed"
    assert late.error_code == "worker_interrupted"
    assert late.draft_id is None


@pytest.mark.asyncio
async def test_canvas_unexpected_runtime_error_is_terminalized(tmp_path) -> None:
    """An unclassified provider RuntimeError cannot leave a running row."""

    scope = _scope()
    store = InMemoryPromptStore()
    provider = store.providers.resolve("fake", "fake-v1")

    async def explode(_request, _assets, _cancel):
        raise RuntimeError("provider internals must stay out of lifecycle state")

    provider.generate = explode  # type: ignore[method-assign]
    job = await store.create_job(scope, _canvas_request("canvas-runtime-error-01"))
    worker = _worker(store, scope, tmp_path, deadline=5.0)

    assert await worker.run_prompt_once() == job.job_id
    failed = await store.get_job(scope, job.job_id)
    assert failed.status == "failed"
    assert failed.error_code == "generation_failed"
    assert failed.fencing_token == 2
    assert failed.lease_owner is None
    assert failed.lease_expires_at is None


@pytest.mark.asyncio
async def test_expired_queued_canvas_prompt_is_terminalized_without_provider_call(tmp_path) -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    provider = store.providers.resolve("fake", "fake-v1")
    calls = 0

    async def should_not_run(_request, _assets, _cancel):
        nonlocal calls
        calls += 1
        raise AssertionError("expired queued Canvas PromptJob reached provider")

    provider.generate = should_not_run  # type: ignore[method-assign]
    job = await store.create_job(scope, _canvas_request("canvas-deadline-queued-01"))
    store.jobs[job.job_id] = job.model_copy(
        update={"created_at": datetime.now(timezone.utc) - timedelta(seconds=10)}
    )
    worker = _worker(store, scope, tmp_path, deadline=0.1)

    assert await worker.run_prompt_once() == job.job_id
    final = await store.get_job(scope, job.job_id)
    assert final.status == "failed"
    assert final.error_code == "provider_timeout"
    assert final.cancel_requested is True
    assert calls == 0


@pytest.mark.asyncio
async def test_canvas_done_boundary_rechecks_deadline_before_accepting_result(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A task completed at the wait boundary still cannot bypass the deadline CAS."""

    scope = _scope()
    store = InMemoryPromptStore()
    job = await store.create_job(scope, _canvas_request("canvas-deadline-done-boundary-01"))

    class LateSnapshotStore(InMemoryPromptStore):
        async def process_job(self, scope, job_id: str, *, worker_id: str = "wrk_inmemory"):
            # The inherited claim in run_prompt_once owns the durable row;
            # return a successful-looking snapshot without mutating it so the
            # worker's timeout CAS is the only terminal transition.
            await asyncio.sleep(0)
            current = await self.get_job(scope, job_id)
            return current.model_copy(update={"status": "succeeded"})

    late_store = LateSnapshotStore()
    late_store.jobs[job.job_id] = job
    late_store._idempotency[(job.principal_id, job.workspace_id, job.project_id, job.request.idempotency_key)] = (job.job_id, job.request_digest)

    original_wait = worker_runner.asyncio.wait

    async def wait_then_cross_deadline(*args, **kwargs):
        done, pending = await original_wait(*args, **kwargs)
        # Force the event-loop resume after the persisted creation deadline,
        # even though the provider task was already done when wait returned.
        await asyncio.sleep(0.03)
        return done, pending

    monkeypatch.setattr(worker_runner.asyncio, "wait", wait_then_cross_deadline)
    worker = _worker(late_store, scope, tmp_path, deadline=0.01)
    result = await asyncio.wait_for(worker.run_prompt_once(), timeout=1.0)

    assert result == job.job_id
    final = await late_store.get_job(scope, job.job_id)
    assert final.status == "failed"
    assert final.error_code == "provider_timeout"
    assert final.cancel_requested is True
    assert final.fencing_token == 2


@pytest.mark.asyncio
async def test_timeout_cas_rejects_stale_worker_fence() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    job = await store.create_job(scope, _canvas_request("canvas-deadline-fence-01"))
    claimed = await store.claim_job(scope, worker_id="wrk_canvas_owner")
    assert claimed is not None and claimed.job_id == job.job_id

    stale = await terminalize_canvas_prompt_timeout(
        store,
        scope,
        claimed,
        worker_id="wrk_canvas_owner",
        fencing_token=claimed.fencing_token - 1,
    )
    assert stale.status == "running"
    assert stale.error_code is None

    terminal = await terminalize_canvas_prompt_timeout(
        store,
        scope,
        claimed,
        worker_id="wrk_canvas_owner",
        fencing_token=claimed.fencing_token,
    )
    assert terminal.status == "failed"
    assert terminal.error_code == "provider_timeout"
    assert terminal.cancel_requested is True
    assert terminal.fencing_token == claimed.fencing_token + 1


@pytest.mark.asyncio
async def test_postgres_timeout_post_cas_getter_is_bounded() -> None:
    """A committed timeout does not wait forever for a stale DB projection read."""

    scope = _scope()
    release = asyncio.Event()

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def execute(self, _statement):
            return type("Result", (), {"rowcount": 1})()

        async def commit(self):
            return None

    class PostgresLikeStore(InMemoryPromptStore):
        def session_factory(self):
            return Session()

        async def get_job(self, _scope, _job_id):
            try:
                await release.wait()
            except asyncio.CancelledError:
                # Simulate a driver/read task that resists cancellation.  The
                # timeout helper must detach it after its one-second bound.
                await release.wait()
            raise AssertionError("detached getter should not become authoritative")

    store = PostgresLikeStore()
    job = await store.create_job(scope, _canvas_request("canvas-deadline-getter-bound-01"))
    terminal = await asyncio.wait_for(
        terminalize_canvas_prompt_timeout(store, scope, job),
        timeout=1.5,
    )
    assert terminal.status == "failed"
    assert terminal.error_code == "provider_timeout"
    assert terminal.fencing_token == 1
    release.set()
    await asyncio.sleep(0)


def test_canvas_deadline_default_is_server_owned_and_creation_anchored() -> None:
    assert CANVAS_PROMPT_DEADLINE_SECONDS == 105.0
    created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    fake = type("Job", (), {"created_at": created_at})()
    assert canvas_prompt_deadline(fake) == created_at + timedelta(seconds=105)


def test_local_canvas_deadline_adds_the_managed_runtime_startup_budget() -> None:
    created_at = datetime(2026, 1, 1, tzinfo=UTC)
    request = _canvas_request("canvas-deadline-local-startup-01").model_copy(
        update={"provider_id": "local_openai"}
    )
    fake = type("Job", (), {"created_at": created_at, "request": request})()

    assert canvas_prompt_deadline(
        fake,
        local_runtime_startup_seconds=120.0,
    ) == created_at + timedelta(seconds=600)


def test_remote_canvas_deadline_does_not_add_local_runtime_startup_budget() -> None:
    created_at = datetime(2026, 1, 1, tzinfo=UTC)
    request = _canvas_request("canvas-deadline-remote-01")
    fake = type("Job", (), {"created_at": created_at, "request": request})()

    assert canvas_prompt_deadline(
        fake,
        local_runtime_startup_seconds=120.0,
    ) == created_at + timedelta(seconds=105)


@pytest.mark.asyncio
async def test_worker_shared_canvas_deadline_is_creation_anchored_and_bounded(tmp_path, monkeypatch) -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    worker = _worker(store, scope, tmp_path, deadline=105.0)
    shared = _canvas_request("canvas-shared-deadline-01").model_copy(
        update={"provider_id": "local_openai", "model_id": "shared:example"}
    )
    # Allocate through the fake registry, then represent the already-validated
    # shared route which a production store would return to the worker.
    job = await store.create_job(scope, _canvas_request("canvas-shared-deadline-01"))
    now = datetime.now(timezone.utc)
    class FakeClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.current

    FakeClock.current = now
    monkeypatch.setattr(worker_runner, "datetime", FakeClock)
    created = now - timedelta(seconds=650)
    store.jobs[job.job_id] = job.model_copy(update={"request": shared, "created_at": created})
    assert canvas_prompt_deadline(store.jobs[job.job_id]) == created + timedelta(seconds=1080)
    calls = []

    async def process(_scope, job_id, *, worker_id):
        calls.append(job_id)
        return await store.get_job(_scope, job_id)

    store.process_job = process  # type: ignore[method-assign]
    assert await worker.run_prompt_once() == job.job_id
    assert calls == [job.job_id]

    # A later claim of the same persisted job never gets a fresh 600 seconds.
    FakeClock.current = now + timedelta(seconds=431)
    store.jobs[job.job_id] = store.jobs[job.job_id].model_copy(update={
        "status": "queued", "lease_owner": None, "attempt": 0,
    })
    assert await worker.run_prompt_once() == job.job_id
    failed = await store.get_job(scope, job.job_id)
    assert failed.status == "failed" and failed.error_code == "provider_timeout"
    assert calls == [job.job_id]


def test_shared_canvas_budget_is_not_granted_to_other_routes() -> None:
    created = datetime(2026, 1, 1, tzinfo=UTC)
    request = _canvas_request("canvas-other-route-01")
    for provider, model, seconds in (
        ("local_openai", "default", 600),
        ("local_openai", "shared:", 600),
        ("fake", "shared:example", 105),
    ):
        job = type("Job", (), {"created_at": created, "request": request.model_copy(
            update={"provider_id": provider, "model_id": model}
        )})()
        assert canvas_prompt_deadline(job) == created + timedelta(seconds=seconds)


@pytest.mark.asyncio
async def test_non_canvas_prompt_keeps_existing_processing_without_canvas_deadline(tmp_path) -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    provider = store.providers.resolve("fake", "fake-v1")
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_image_generate(_request, _assets, _cancel):
        started.set()
        await release.wait()
        return PromptOutput(positive="image prompt")

    provider.generate = slow_image_generate  # type: ignore[method-assign]
    image_job = await store.create_job(
        scope,
        PromptRequest(
            media="image",
            purpose="image_prompt",
            request="Keep the ordinary image path unbounded by Canvas deadline",
            provider_id="fake",
            model_id="fake-v1",
            idempotency_key="canvas-deadline-noncanvas-01",
        ),
    )
    worker = _worker(store, scope, tmp_path, deadline=0.01)
    task = asyncio.create_task(worker.run_prompt_once())
    await asyncio.wait_for(started.wait(), timeout=1.0)
    await asyncio.sleep(0.03)
    assert not task.done()
    release.set()
    assert await asyncio.wait_for(task, timeout=1.0) == image_job.job_id
    assert (await store.get_job(scope, image_job.job_id)).status == "succeeded"
