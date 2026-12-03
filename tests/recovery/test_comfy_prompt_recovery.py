from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import (
    ExecutionManifest,
    MembershipRole,
    RunStatus,
    ScopeContext,
    opaque_id,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    token = "comfy-recovery-0001"
    return ScopeContext(
        principal_id=f"prn_{token}",
        session_id=f"ses_{token}",
        workspace_id=f"wsp_{token}",
        project_id=f"prj_{token}",
        role=MembershipRole.OWNER,
    )


async def _submit_prompt(
    queue: InMemoryRunQueue,
    adapter: FakeComfyAdapter,
    scope: ScopeContext,
    *,
    key: str,
) -> tuple[str, str]:
    created = await queue.create_run(scope, {"prompt": "resume existing Comfy execution"}, idempotency_key=key)
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    lease = await queue.claim_next(worker_scope, "wrk_comfy_recovery_01")
    assert lease is not None
    await queue.start(worker_scope, lease)
    manifest = ExecutionManifest(
        run_id=created.run.run_id,
        scope=scope,
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_hash="a" * 64,
        compiled_graph_hash="b" * 64,
        compiler_version="recovery-test",
    )
    submitted = await adapter.submit({"resume": True}, manifest)
    await queue.set_prompt_id(worker_scope, lease, submitted.prompt_id)
    # Simulate a hard process stop after Comfy accepted the graph.  The
    # durable lease is the only state that becomes stale; the provider prompt
    # remains queryable in the shared adapter.
    queue._runs[created.run.run_id].lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)
    return created.run.run_id, submitted.prompt_id


@pytest.mark.asyncio
async def test_expired_comfy_running_lease_preserves_prompt_and_no_duplicate_submit(tmp_path) -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    adapter = FakeComfyAdapter(auto_complete=True)
    run_id, prompt_id = await _submit_prompt(queue, adapter, scope, key="comfy-running-recovery-01")

    recovered = await queue.recover_expired()
    assert recovered == [run_id]
    recovered_run = await queue.get_run(scope, run_id)
    assert recovered_run.status.value == "queued"
    assert recovered_run.prompt_id == prompt_id

    worker = StudioWorker(
        queue,
        adapter,
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("wrk_comfy_recovery_02"),
    )
    assert await worker.run_once() == run_id
    completed = await queue.get_run(scope, run_id)
    assert completed.status.value == "succeeded"
    assert completed.prompt_id == prompt_id
    # The fresh worker polled/ingested the existing provider prompt; it did
    # not issue a second Comfy submission.
    assert adapter.submit_count == 1
    assert len(queue._output_versions) == 1


@pytest.mark.asyncio
async def test_expired_comfy_output_pending_lease_requeues_query_only(tmp_path) -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    adapter = FakeComfyAdapter(auto_complete=True)
    run_id, prompt_id = await _submit_prompt(queue, adapter, scope, key="comfy-output-pending-recovery-01")

    # Model the worker crash window after terminal provider observation and
    # before CAS/manifest ingest.  The persisted prompt is still the only safe
    # recovery handle.
    lease = await queue.claim_next(worker_scope, "wrk_unexpected")
    # No queued row should exist while the original stale lease is active.
    assert lease is None
    stale = queue._runs[run_id]
    stale.status = RunStatus.OUTPUT_PENDING
    stale.output_pending = True
    stale.lease_expires_at = datetime.now(UTC) - timedelta(seconds=1)

    recovered = await queue.recover_expired()
    assert recovered == [run_id]
    pending = await queue.get_run(scope, run_id)
    assert pending.status.value == "queued"
    assert pending.prompt_id == prompt_id
    assert pending.output_pending is False

    worker = StudioWorker(
        queue,
        adapter,
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("wrk_comfy_recovery_03"),
    )
    assert await worker.run_once() == run_id
    completed = await queue.get_run(scope, run_id)
    assert completed.status.value == "succeeded"
    assert completed.prompt_id == prompt_id
    assert adapter.submit_count == 1
    assert len(queue._assets) == 1
    assert len(queue._manifests) == 1
    assert len(queue._output_versions) == 1
