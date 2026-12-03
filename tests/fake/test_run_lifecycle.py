from __future__ import annotations

from datetime import timedelta

import pytest

from generation_studio.domain import FencingError, MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue


def _scope(role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=role,
    )


@pytest.mark.asyncio
async def test_cancel_retry_and_lease_recovery_fence_stale_worker() -> None:
    owner = _scope()
    worker_scope = owner.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(owner, {"prompt": "lifecycle"}, idempotency_key="lifecycle-1")
    lease = await queue.claim_next(worker_scope, "worker-a")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.cancel(owner, created.run.run_id)
    cancelled = await queue.cancel_with_lease(worker_scope, lease)
    assert cancelled.status.value == "cancelled"
    retried = await queue.retry(owner, created.run.run_id)
    assert retried.status.value == "queued"

    recovered_lease = await queue.claim_next(worker_scope, "worker-a")
    assert recovered_lease is not None
    await queue.start(worker_scope, recovered_lease)
    # Use the queue's recovery clock rather than waiting or mutating a copied
    # snapshot, so this remains a deterministic fake of a worker restart.
    await queue.recover_expired(now=recovered_lease.expires_at + timedelta(seconds=1))
    replacement = await queue.claim_next(worker_scope, "worker-b")
    assert replacement is not None
    with pytest.raises(FencingError):
        await queue.heartbeat(worker_scope, recovered_lease)
