from __future__ import annotations

from datetime import timedelta

import pytest
from generation_studio.body_repair import (
    BodyRepairCleanupPolicy,
    BodyRepairConflict,
    BodyRepairNotFound,
    BodyRepairPerson,
    BodyRepairStage,
    BodyRepairStatus,
    InMemoryBodyRepairStore,
    body_repair_cleanup_payload,
)
from generation_studio.domain import MembershipRole, ScopeContext, utc_now


def editor_scope(project_id: str = "prj_12345678") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_editor123",
        session_id="ses_editor123",
        workspace_id="wsp_12345678",
        project_id=project_id,
        role=MembershipRole.OWNER,
    )


def worker_scope(project_id: str = "prj_12345678") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_worker123",
        session_id="ses_worker123",
        workspace_id="wsp_12345678",
        project_id=project_id,
        role=MembershipRole.WORKER,
    )


def source() -> dict[str, object]:
    return {
        "output_version_id": "outv_12345678",
        "output_id": "out_12345678",
        "asset_id": "ast_source123",
        "checksum": "a" * 64,
        "width": 512,
        "height": 512,
    }


def person() -> BodyRepairPerson:
    return BodyRepairPerson(
        person_index=0,
        mask_asset_id="ast_person123",
        mask_checksum="b" * 64,
        mask_content_url="/api/v1/assets/ast_person123/content",
        bbox_xyxy=(10, 10, 300, 500),
        area_ratio=0.20,
    )


def continuation_pin() -> dict[str, str]:
    return {
        "artifact_id": "pdr_legacy_pin12345",
        "revision_id": "prv_legacy_pin12345",
        "revision_checksum": "c" * 64,
        "media": "image",
    }


def test_cleanup_payload_omits_only_new_nullable_pin() -> None:
    payload = body_repair_cleanup_payload(
        {
            "continuation_mask_asset_id": None,
            "continuation_creation_artifact_pin": None,
        }
    )
    assert "continuation_creation_artifact_pin" not in payload
    assert payload["continuation_mask_asset_id"] is None


@pytest.mark.asyncio
async def test_old_idempotency_digest_replays_without_updating_legacy_plan() -> None:
    store = InMemoryBodyRepairStore()
    editor = editor_scope()
    key = "body-repair-legacy-pin-001"
    old = await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key=key,
    )

    replay = await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(
            continuation_creation_artifact_pin=continuation_pin(),
        ),
        idempotency_key=key,
    )

    assert replay.plan_id == old.plan_id
    assert replay.cleanup.continuation_creation_artifact_pin is None


@pytest.mark.asyncio
async def test_new_pin_replay_is_strict_and_source_change_conflicts() -> None:
    store = InMemoryBodyRepairStore()
    editor = editor_scope()
    pin_a = continuation_pin()
    pin_b = {**pin_a, "revision_checksum": "d" * 64}
    key = "body-repair-pin-strict-001"
    await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(
            continuation_creation_artifact_pin=pin_a,
        ),
        idempotency_key=key,
    )

    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await store.create_plan(
            editor,
            source=source(),
            cleanup=BodyRepairCleanupPolicy(
                continuation_creation_artifact_pin=pin_b,
            ),
            idempotency_key=key,
        )

    old_key = "body-repair-legacy-source-001"
    await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key=old_key,
    )
    changed_source = {**source(), "checksum": "e" * 64}
    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await store.create_plan(
            editor,
            source=changed_source,
            cleanup=BodyRepairCleanupPolicy(
                continuation_creation_artifact_pin=pin_a,
            ),
            idempotency_key=old_key,
        )

    policy_key = "body-repair-legacy-policy-001"
    await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key=policy_key,
    )
    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await store.create_plan(
            editor,
            source=source(),
            cleanup=BodyRepairCleanupPolicy(
                observed_guard_px=5,
                continuation_creation_artifact_pin=pin_a,
            ),
            idempotency_key=policy_key,
        )

    policy_without_pin_key = "body-repair-legacy-policy-002"
    await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key=policy_without_pin_key,
    )
    with pytest.raises(BodyRepairConflict, match="idempotency conflict"):
        await store.create_plan(
            editor,
            source=source(),
            cleanup=BodyRepairCleanupPolicy(observed_guard_px=5),
            idempotency_key=policy_without_pin_key,
        )


@pytest.mark.asyncio
async def test_body_repair_fake_store_full_lifecycle() -> None:
    store = InMemoryBodyRepairStore()
    editor = editor_scope()
    worker = worker_scope()

    plan = await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key="body-repair-test-001",
    )
    assert plan.status == BodyRepairStatus.DETECT_QUEUED

    detect = await store.claim_next(worker, worker_id="wrk_12345678", lease_seconds=60)
    assert detect is not None
    assert detect.stage == BodyRepairStage.DETECT
    await store.heartbeat(worker, detect, lease_seconds=60)

    detected = await store.complete_detect(
        worker,
        detect,
        persons=(person(),),
        detect_model={"checkpoint": "sam3.1"},
    )
    assert detected.status == BodyRepairStatus.AWAITING_TARGET
    assert len(detected.persons) == 1

    selected = await store.select_target(
        editor,
        plan_id=detected.plan_id,
        person_index=0,
        expected_revision=detected.revision,
    )
    assert selected.status == BodyRepairStatus.ANALYZE_QUEUED

    analyze = await store.claim_next(worker, worker_id="wrk_12345678", lease_seconds=60)
    assert analyze is not None
    assert analyze.stage == BodyRepairStage.ANALYZE

    analyzed = await store.complete_analysis(
        worker,
        analyze,
        inferred_mask_asset_id="ast_infer1234",
        auto_mask_asset_id="ast_auto12345",
        final_mask_asset_id="ast_auto12345",
        overlay_asset_id="ast_overlay12",
        analyze_model={"sam3d": "test"},
        warnings=(),
    )
    assert analyzed.status == BodyRepairStatus.READY

    masked = await store.set_final_mask(
        editor,
        plan_id=analyzed.plan_id,
        mask_asset_id="ast_manual123",
        expected_revision=analyzed.revision,
    )
    generating = await store.link_generation(
        editor,
        plan_id=masked.plan_id,
        run_id="run_12345678",
        expected_revision=masked.revision,
        generation={"denoise": 0.65},
    )
    assert generating.status == BodyRepairStatus.GENERATING

    await store.mark_completed(
        worker,
        plan_id=generating.plan_id,
        run_id="run_12345678",
        output_version_id="outv_result123",
    )
    completed = await store.get_plan(editor, generating.plan_id)
    assert completed.status == BodyRepairStatus.COMPLETED
    assert completed.result_output_version_id == "outv_result123"


@pytest.mark.asyncio
async def test_expired_fake_lease_is_fenced() -> None:
    store = InMemoryBodyRepairStore()
    editor = editor_scope()
    worker = worker_scope()
    plan = await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key="body-repair-test-002",
    )

    stale = await store.claim_next(worker, worker_id="wrk_stale123", lease_seconds=60)
    assert stale is not None

    # White-box fake lease expiry is intentional: this store is itself the
    # concurrency test double.
    record = store._records[plan.plan_id]
    record.lease_expires_at = utc_now() - timedelta(seconds=1)

    fresh = await store.claim_next(worker, worker_id="wrk_fresh123", lease_seconds=60)
    assert fresh is not None
    assert fresh.fencing_token > stale.fencing_token

    with pytest.raises(BodyRepairConflict):
        await store.complete_detect(
            worker,
            stale,
            persons=(person(),),
            detect_model={},
        )

    await store.complete_detect(worker, fresh, persons=(person(),), detect_model={})


@pytest.mark.asyncio
async def test_cross_project_target_selection_is_hidden() -> None:
    store = InMemoryBodyRepairStore()
    plan = await store.create_plan(
        editor_scope(),
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key="body-repair-test-003",
    )

    worker = worker_scope()
    lease = await store.claim_next(worker, worker_id="wrk_12345678")
    assert lease is not None
    detected = await store.complete_detect(worker, lease, persons=(person(),), detect_model={})

    with pytest.raises(BodyRepairNotFound):
        await store.select_target(
            editor_scope("prj_other123"),
            plan_id=plan.plan_id,
            person_index=0,
            expected_revision=detected.revision,
        )


@pytest.mark.asyncio
async def test_cancel_plan_is_durable_and_idempotent_before_child_run() -> None:
    store = InMemoryBodyRepairStore()
    editor = editor_scope()
    plan = await store.create_plan(
        editor,
        source=source(),
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key="body-repair-cancel-001",
    )

    cancelled = await store.cancel_plan(
        editor,
        plan_id=plan.plan_id,
        expected_revision=plan.revision,
    )
    assert cancelled.status == BodyRepairStatus.FAILED
    assert cancelled.error_code == "cancelled"
    assert await store.get_plan_by_idempotency(
        editor,
        "body-repair-cancel-001",
    ) == cancelled
    replay = await store.cancel_plan(editor, plan_id=plan.plan_id)
    assert replay == cancelled


def test_public_snapshot_has_no_auth_or_tenant_fields() -> None:
    from generation_studio.body_repair import BodyRepairPlanSnapshot

    fields = set(BodyRepairPlanSnapshot.model_fields)
    assert fields.isdisjoint(
        {
            "scope",
            "session_id",
            "principal_id",
            "workspace_id",
            "project_id",
            "role",
            "policy_version",
        }
    )
