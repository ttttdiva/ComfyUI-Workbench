"""既存 H3 出力の回復: ID と lease を保護し、重複要求を再実行しない。"""
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from generation_studio.domain import FencingError, InvalidTransition, MembershipRole, RunSnapshot, RunStatus, ScopeContext, ScopeViolation
from generation_studio.queue import InMemoryRunQueue, Lease
from generation_studio.repository import PostgresRunRepository


def scope():
    return ScopeContext(principal_id="prn_recovery_owner01", session_id="ses_recovery_owner01", workspace_id="wsp_recovery_scope01", project_id="prj_recovery_scope01", role=MembershipRole.OWNER)


def make_run():
    return RunSnapshot(principal_id=scope().principal_id, workspace_id=scope().workspace_id, project_id=scope().project_id, idempotency_key="original-request", request_digest="a" * 64, request_json={"purpose": "h3_production", "executor_kind": "comfy", "output_kind": "video", "h3_production": {"production_id": "h3prod_" + "a" * 32, "revision": 1, "profile": {"workspace_id": scope().workspace_id, "project_id": scope().project_id}}}, purpose="h3_production", executor_kind="comfy", output_kind="video", status=RunStatus.QUARANTINED, prompt_id="comfy-existing-1", quarantine_reason="ingest_failed", fencing_token=3, lease_owner="wrk_recovery_old0001", lease_expires_at=datetime.now(UTC) + timedelta(minutes=2))


@pytest.mark.asyncio
async def test_memory_resume_fences_and_replays_even_after_requarantine():
    queue = InMemoryRunQueue()
    run = make_run()
    queue._runs[run.run_id] = run
    old = Lease(run.run_id, "wrk_recovery_old0001", 3, run.lease_expires_at)
    assert not await queue.is_comfy_output_recovery(scope(), run.run_id, run.prompt_id)
    request_before = run.request_json.copy()
    result = await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)
    assert await queue.is_comfy_output_recovery(scope(), run.run_id, run.prompt_id)
    assert await queue.get_comfy_output_recovery_sha256(scope(), run.run_id, run.prompt_id) == "b" * 64
    with pytest.raises(InvalidTransition):
        await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "c" * 64)
    assert not await queue.is_comfy_output_recovery(scope(), run.run_id, "different")
    assert result.request_json == request_before
    assert result.status == RunStatus.QUEUED and result.prompt_id == "comfy-existing-1"
    with pytest.raises(FencingError):
        await queue.heartbeat(scope(), old)
    new = await queue.claim_next(scope(), "wrk_recovery_new0001")
    assert new and new.fencing_token > 3
    await queue.start(scope(), new)
    await queue.fail(scope(), new, "again", quarantine=True)
    replay = await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)
    assert replay.status == RunStatus.QUARANTINED
    assert len([e for e in queue._events if e["event_type"] == "run.comfy_output_resumed"]) == 1
    assert (await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-2", "b" * 64)).status == RunStatus.QUEUED


@pytest.mark.asyncio
@pytest.mark.parametrize("field,value", [("status", RunStatus.FAILED), ("purpose", "video_prompt"), ("executor_kind", "remote_video"), ("cancel_requested", True), ("output_version_id", "outv_existing")])
async def test_memory_rejects_ineligible_run(field, value):
    queue = InMemoryRunQueue()
    run = make_run()
    setattr(run, field, value)
    queue._runs[run.run_id] = run
    with pytest.raises(InvalidTransition):
        await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)
    assert not queue._events


@pytest.mark.asyncio
async def test_failed_adapter_error_can_recover_only_matching_terminal_reason():
    queue = InMemoryRunQueue()
    run = make_run()
    run.status = RunStatus.RUNNING
    queue._runs[run.run_id] = run
    lease = Lease(run.run_id, "wrk_recovery_old0001", 3, run.lease_expires_at)
    await queue.fail(scope(), lease, "ComfyAdapterError")
    result = await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-failed-1", "b" * 64)
    assert result.status == RunStatus.QUEUED and result.prompt_id == "comfy-existing-1"
    assert queue._events[-1]["payload"]["reason"] == "ComfyAdapterError"

    other = make_run()
    other.status = RunStatus.FAILED
    queue._runs[other.run_id] = other
    queue._record(other, "run.failed", reason="ComfyAdapterError")
    queue._record(other, "run.failed", reason="h3_runtime_failed")
    with pytest.raises(InvalidTransition):
        await queue.resume_comfy_output(scope(), other.run_id, other.prompt_id, "recover-failed-2", "b" * 64)


@pytest.mark.asyncio
async def test_identity_scope_and_existing_output_are_checked():
    queue = InMemoryRunQueue()
    run = make_run()
    queue._runs[run.run_id] = run
    with pytest.raises(InvalidTransition):
        await queue.resume_comfy_output(scope(), run.run_id, "wrong", "recover-intent-1", "b" * 64)
    with pytest.raises(ScopeViolation):
        await queue.resume_comfy_output(scope().model_copy(update={"project_id": "prj_other_scope0001"}), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)
    queue._output_versions["existing"] = SimpleNamespace(run_id=run.run_id)
    with pytest.raises(InvalidTransition):
        await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)


class Session:
    def __init__(self, row, lease, events=(), existing=None):
        self.rows = [row, existing, lease]
        self.row = row
        self.events = events
        self.added = []
    async def get(self, model, key):
        return self.row
    async def scalar(self, stmt):
        return self.rows.pop(0)
    async def scalars(self, stmt):
        return SimpleNamespace(all=lambda: self.events)
    def add(self, row):
        self.added.append(row)
    async def flush(self):
        pass


@pytest.mark.asyncio
async def test_postgres_resume_audits_and_fences():
    run = make_run()
    row = SimpleNamespace(**run.__dict__, id=run.run_id)
    lease = SimpleNamespace(fencing_token=3, lease_expires_at=run.lease_expires_at, heartbeat_at=None)
    session = Session(row, lease)
    resumed = await PostgresRunRepository(session).resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)
    assert resumed.status == RunStatus.QUEUED and resumed.prompt_id == run.prompt_id
    assert lease.fencing_token == 4 and lease.lease_expires_at <= datetime.now(UTC)
    assert len(session.added) == 2
    event = session.added[0]
    assert event.event_type == "run.comfy_output_resumed" and event.payload_json["idempotency_key"] == "recover-intent-1"
    assert event.payload_json["expected_sha256"] == "b" * 64
    session2 = Session(row, lease, [event])
    assert await PostgresRunRepository(session2).is_comfy_output_recovery(scope(), run.run_id, run.prompt_id)
    assert await PostgresRunRepository(session2).get_comfy_output_recovery_sha256(scope(), run.run_id, run.prompt_id) == "b" * 64
    with pytest.raises(InvalidTransition):
        await PostgresRunRepository(Session(row, lease, [event])).resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "c" * 64)
    assert not await PostgresRunRepository(session2).is_comfy_output_recovery(scope(), run.run_id, "different")
    assert (await PostgresRunRepository(session2).resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)).status == RunStatus.QUEUED
    assert not session2.added


@pytest.mark.asyncio
@pytest.mark.parametrize("reason,allowed", [("ComfyAdapterError", True), ("h3_runtime_failed", False), (None, False)])
async def test_postgres_failed_recovery_is_limited_to_adapter_error(reason, allowed):
    run = make_run()
    run.status = RunStatus.FAILED
    run.quarantine_reason = reason
    row = SimpleNamespace(**run.__dict__, id=run.run_id)
    lease = SimpleNamespace(fencing_token=3, lease_expires_at=run.lease_expires_at, heartbeat_at=None)
    repo = PostgresRunRepository(Session(row, lease))
    if allowed:
        result = await repo.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-failed-1", "b" * 64)
        assert result.status == RunStatus.QUEUED and result.prompt_id == run.prompt_id
    else:
        with pytest.raises(InvalidTransition):
            await repo.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-failed-1", "b" * 64)


@pytest.mark.asyncio
async def test_checksum_must_be_valid_and_event_history_consistent():
    queue = InMemoryRunQueue()
    run = make_run()
    queue._runs[run.run_id] = run
    assert await queue.get_comfy_output_recovery_sha256(scope(), run.run_id, run.prompt_id) is None
    for invalid in ("B" * 64, "a" * 63, "x" * 64):
        with pytest.raises(InvalidTransition):
            await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", invalid)
    await queue.resume_comfy_output(scope(), run.run_id, run.prompt_id, "recover-intent-1", "b" * 64)
    queue._events[-1]["payload"]["expected_sha256"] = "broken"
    with pytest.raises(InvalidTransition):
        await queue.get_comfy_output_recovery_sha256(scope(), run.run_id, run.prompt_id)
