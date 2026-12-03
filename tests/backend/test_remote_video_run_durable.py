"""Focused fake-queue evidence for the PC-B remote-video Run receipt."""

from __future__ import annotations

from datetime import timedelta

import pytest

from generation_studio.domain import FencingError, MembershipRole, RunStatus, ScopeContext
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunRepository


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_pc_b_durable_0001",
        session_id="ses_pc_b_durable_0001",
        workspace_id="wsp_pc_b_durable_0001",
        project_id="prj_pc_b_durable_0001",
        role=MembershipRole.OWNER,
    )


def test_remote_video_provider_state_matrix_matches_postgres_repository() -> None:
    """The fake and PostgreSQL queues must enforce one lifecycle contract."""

    states: tuple[str | None, ...] = (
        None,
        "submitting",
        "submit_uncertain",
        "submitted",
        "queued",
        "processing",
        "succeeded",
        "failed",
        "cancelled",
        # ``running`` is a wire alias and must never be persisted.
        "running",
    )
    terminal = {"succeeded", "failed", "cancelled"}
    allowed = {
        None: {"submitting", "submitted", "queued", "processing", *terminal},
        "submitting": {"submitting", "submitted"},
        "submit_uncertain": {"submit_uncertain"},
        "submitted": {"submitted", "queued", "processing", *terminal},
        "queued": {"queued", "processing", *terminal},
        "processing": {"processing", *terminal},
        "succeeded": {"succeeded"},
        "failed": {"failed"},
        "cancelled": {"cancelled"},
        "running": set(),
    }
    for current in states:
        for target in states[1:]:
            expected = target in allowed.get(current, set())
            assert InMemoryRunQueue._provider_state_can_advance(current, target) is expected
            assert PostgresRunRepository._provider_state_can_advance(current, target) is expected


def test_remote_video_provider_state_matrix_allows_official_sequence_only() -> None:
    """The first query may be queued, but lifecycle edges cannot move back."""

    advance = InMemoryRunQueue._provider_state_can_advance
    assert advance("submitting", "submitted")
    assert advance("submitted", "queued")
    assert advance("queued", "processing")
    assert advance("processing", "succeeded")
    assert advance("processing", "failed")
    assert advance("processing", "cancelled")
    assert advance("submitted", "processing")
    assert advance("submitted", "succeeded")
    assert advance("queued", "succeeded")
    assert advance("succeeded", "succeeded")
    assert advance("failed", "failed")
    assert advance("cancelled", "cancelled")

    for current, target in (
        ("submitting", "queued"),
        ("submitting", "processing"),
        ("submitting", "succeeded"),
        ("queued", "submitted"),
        ("processing", "queued"),
        ("processing", "submitted"),
        ("succeeded", "failed"),
        ("failed", "succeeded"),
        ("cancelled", "processing"),
        ("submit_uncertain", "submitted"),
        ("submit_uncertain", "queued"),
        ("submit_uncertain", "processing"),
        ("submit_uncertain", "succeeded"),
        (None, "submit_uncertain"),
        (None, "running"),
        ("running", "processing"),
    ):
        assert not advance(current, target)


@pytest.mark.asyncio
async def test_remote_video_task_binding_is_fenced_and_idempotent() -> None:
    scope = _scope()
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        scope,
        {
            "purpose": "video_prompt",
            "output_kind": "video",
            "executor_kind": "remote_video",
            "provider_id": "minimax",
            "model_id": "minimax_api_v2",
            "video_plan_id": "vpl_pc_b_durable_0001",
            "video_application_id": "vapp_pc_b_durable_0001",
            "video_job_id": "vjob_pc_b_durable_0001",
        },
        idempotency_key="pc-b-durable-bind-0001",
    )
    assert created.created
    lease = await queue.claim_next(scope, "wrk_pc_b_durable_0001")
    assert lease is not None
    await queue.start(scope, lease)
    submitting = await queue.mark_provider_submitting(scope, lease)
    assert submitting.provider_generation_state == "submitting"

    bound = await queue.bind_provider_generation(
        scope,
        lease,
        "mm_task_pc_b_durable_0001",
        provider_generation_state="submitted",
    )
    replay = await queue.bind_provider_generation(
        scope,
        lease,
        "mm_task_pc_b_durable_0001",
        provider_generation_state="submitted",
    )
    assert bound.provider_generation_id == replay.provider_generation_id
    assert replay.provider_generation_state == "submitted"

    queued = await queue.record_provider_observation(
        scope,
        lease,
        "queued",
        provider_generation_id="mm_task_pc_b_durable_0001",
    )
    assert queued.provider_generation_state == "queued"

    observed = await queue.record_provider_observation(
        scope,
        lease,
        "processing",
        provider_generation_id="mm_task_pc_b_durable_0001",
    )
    assert observed.provider_generation_state == "processing"
    assert observed.provider_next_reconcile_at is not None

    # A late worker with the old lease cannot overwrite the observation.
    await queue.recover_expired(now=lease.expires_at + timedelta(seconds=1))
    with pytest.raises(FencingError):
        await queue.record_provider_observation(
            scope,
            lease,
            "succeeded",
            provider_generation_id="mm_task_pc_b_durable_0001",
        )

    reconcile_lease = await queue.claim_provider_reconcile_next(
        scope,
        "wrk_pc_b_durable_0002",
        now=lease.expires_at + timedelta(seconds=1),
    )
    assert reconcile_lease is not None
    assert reconcile_lease.fencing_token > lease.fencing_token
    final = await queue.record_provider_observation(
        scope,
        reconcile_lease,
        "succeeded",
        provider_generation_id="mm_task_pc_b_durable_0001",
    )
    assert final.status == RunStatus.RUNNING
    assert final.provider_next_reconcile_at is None


@pytest.mark.asyncio
async def test_remote_video_submit_crash_window_quarantines_without_task_id() -> None:
    scope = _scope()
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        scope,
        {
            "purpose": "h3_base",
            "output_kind": "video",
            "executor_kind": "remote_video",
            "provider_id": "minimax",
            "model_id": "minimax_api_v2",
            "h3_application_id": "h3a_pc_b_durable_0001",
            "h3_revision_id": "h3r_pc_b_durable_0001",
            "h3_plan_id": "h3p_pc_b_durable_0001",
        },
        idempotency_key="pc-b-durable-uncertain-0001",
    )
    lease = await queue.claim_next(scope, "wrk_pc_b_durable_0003")
    assert lease is not None
    await queue.start(scope, lease)
    await queue.mark_provider_submitting(scope, lease)

    recovered = await queue.recover_expired(now=lease.expires_at + timedelta(seconds=1))
    assert recovered == [created.run.run_id]
    snapshot = await queue.get_run(scope, created.run.run_id)
    assert snapshot.status == RunStatus.QUARANTINED
    assert snapshot.provider_generation_state == "submit_uncertain"
    assert snapshot.provider_generation_id is None
    assert snapshot.quarantine_reason == "remote_generation_uncertain"


@pytest.mark.asyncio
async def test_remote_video_output_pending_recovery_keeps_bound_task_query_only() -> None:
    scope = _scope()
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        scope,
        {
            "purpose": "h3_reference",
            "output_kind": "video",
            "executor_kind": "remote_video",
            "provider_id": "minimax",
            "model_id": "minimax_api_v2",
            "h3_application_id": "h3a_pc_b_durable_0002",
            "h3_revision_id": "h3r_pc_b_durable_0002",
            "h3_plan_id": "h3p_pc_b_durable_0002",
        },
        idempotency_key="pc-b-durable-pending-0001",
    )
    lease = await queue.claim_next(scope, "wrk_pc_b_durable_0004")
    assert lease is not None
    await queue.start(scope, lease)
    await queue.mark_provider_submitting(scope, lease)
    await queue.bind_provider_generation(scope, lease, "mm_task_pc_b_durable_0002")
    await queue.record_provider_observation(scope, lease, "succeeded")
    await queue.mark_output_pending(scope, lease)

    recovered = await queue.recover_expired(now=lease.expires_at + timedelta(seconds=1))
    assert recovered == [created.run.run_id]
    reconcile_lease = await queue.claim_provider_reconcile_next(
        scope,
        "wrk_pc_b_durable_0005",
        now=lease.expires_at + timedelta(seconds=1),
    )
    assert reconcile_lease is not None
    pending = await queue.get_run(scope, created.run.run_id)
    assert pending.status == RunStatus.OUTPUT_PENDING
    assert pending.provider_generation_state == "succeeded"
    # Reconcile remains idempotent; CAS/manifest ingest can now be retried by
    # the worker without another provider POST or an illegal status transition.
    replay = await queue.record_provider_observation(
        scope,
        reconcile_lease,
        "succeeded",
        provider_generation_id="mm_task_pc_b_durable_0002",
    )
    assert replay.status == RunStatus.OUTPUT_PENDING


@pytest.mark.asyncio
async def test_remote_video_output_pending_lease_can_heartbeat_during_download() -> None:
    """The output CAS/download window must retain its durable fence."""

    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        scope,
        {
            "purpose": "h3_base",
            "output_kind": "video",
            "executor_kind": "remote_video",
            "provider_id": "minimax_api_v2",
            "model_id": "minimax_h3_v2",
            "h3_application_id": "h3a_pc_b_durable_0003",
            "h3_revision_id": "h3r_pc_b_durable_0003",
            "h3_plan_id": "h3p_pc_b_durable_0003",
        },
        idempotency_key="pc-b-durable-heartbeat-0001",
    )
    lease = await queue.claim_next(worker_scope, "wrk_pc_b_durable_0006")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_provider_submitting(worker_scope, lease)
    await queue.bind_provider_generation(worker_scope, lease, "mm_task_pc_b_durable_0003")
    await queue.record_provider_observation(
        worker_scope,
        lease,
        "succeeded",
        provider_generation_id="mm_task_pc_b_durable_0003",
    )
    await queue.mark_output_pending(worker_scope, lease)

    renewed = await queue.heartbeat(worker_scope, lease)
    assert renewed.fencing_token == lease.fencing_token
    assert renewed.expires_at > lease.expires_at
    assert (await queue.get_run(scope, created.run.run_id)).status == RunStatus.OUTPUT_PENDING
