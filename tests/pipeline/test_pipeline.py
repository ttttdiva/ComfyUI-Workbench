"""Executable fake evidence for the standalone three-stage pipeline.

The tests use only the public typed service boundary.  They intentionally do
not import ComfyUI internals or AoiTalk modules.
"""

from __future__ import annotations

import asyncio
import hashlib

import pytest
from pydantic import ValidationError

from generation_studio.domain import FencingError, IdempotencyConflict, MembershipRole, ScopeContext
from generation_studio.pipeline import (
    InMemoryPipelineStore,
    PipelineOutputRef,
    PipelineRef,
    StageRunStatus,
    StaleInputError,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_fake_00000001",
        session_id="ses_fake_00000001",
        workspace_id="wsp_fake_00000001",
        project_id="prj_fake_00000001",
        role=MembershipRole.OWNER,
    )


async def _fixture() -> tuple[InMemoryPipelineStore, ScopeContext, object, PipelineRef, PipelineRef, PipelineRef]:
    scope = _scope()
    store = InMemoryPipelineStore()
    pattern = await store.register_source(scope, "pattern", "ptv_fake_00000001")
    identity_a = await store.register_source(scope, "identity", "idv_fake_00000001")
    identity_b = await store.register_source(scope, "identity", "idv_fake_00000002")
    plan = await store.create_pipeline(scope, {"pattern_ref": pattern}, idempotency_key="plan-fake-0001")
    return store, scope, plan, pattern, identity_a, identity_b


@pytest.mark.asyncio
async def test_e2e_pipe_01_to_03_pattern_composition_crop() -> None:
    """E2E-PIPE-01..03: select a pattern and obtain identity-neutral draft."""
    store, scope, plan, pattern, identity, _ = await _fixture()
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0001")
    stage1 = run.stage_runs[0]
    assert stage1.input_refs == (pattern,)
    assert stage1.status == StageRunStatus.SUCCEEDED.value
    assert stage1.output_refs[0].cas_ref.kind == "intermediate"
    assert stage1.output_refs[0].cas_ref.metadata["identity_neutral"] is True


@pytest.mark.asyncio
async def test_e2e_pipe_04_to_08_identity_preserve_polish_final() -> None:
    """E2E-PIPE-04..08: bind identity, preserve composition, and polish."""
    store, scope, plan, _, identity, _ = await _fixture()
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0002")
    stage2, stage3 = run.stage_runs[1:]
    assert stage2.input_refs[1] == identity
    assert stage2.output_refs[0].cas_ref.metadata["composition_preserved"] is True
    assert stage3.output_refs[0].kind == "final"
    assert run.final_output_ref == stage3.output_refs[0]


@pytest.mark.asyncio
async def test_e2e_pipe_09_lineage_and_manifest_receipts() -> None:
    """E2E-PIPE-09 + FAKE-52-17: lineage is final -> stage 1 with receipts."""
    store, scope, plan, _, identity, _ = await _fixture()
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0003")
    lineage = await store.get_lineage(scope, run.pipeline_run_id)
    assert [entry["stage_index"] for entry in lineage["stages"]] == [3, 2, 1]
    for entry in lineage["stages"]:
        stage = entry["stage_run_id"]
        assert entry["manifest"] is not None
        for output in entry["outputs"]:
            assert output.checksum == output.cas_ref.checksum
            assert output.stage_run_id == stage
            assert output.manifest_id == entry["manifest"].manifest_id


@pytest.mark.asyncio
async def test_e2e_pipe_10_11_partial_rerun_preserves_upstream() -> None:
    """E2E-PIPE-10..11: rerun stage 2 while retaining stage 1 exactly."""
    store, scope, plan, _, identity_a, identity_b = await _fixture()
    original = await store.create_run(scope, plan.pipeline_id, identity_ref=identity_a, idempotency_key="run-fake-0004")
    rerun = await store.rerun_from_stage(
        scope,
        original.pipeline_run_id,
        stage_index=2,
        identity_ref=identity_b,
        idempotency_key="rerun-fake-0001",
    )
    assert rerun.parent_run_id == original.run_id
    assert rerun.stage_runs[0].stage_run_id == original.stage_runs[0].stage_run_id
    assert rerun.stage_runs[0].output_refs[0].checksum == original.stage_runs[0].output_refs[0].checksum
    assert rerun.stage_runs[1].output_refs[0].checksum != original.stage_runs[1].output_refs[0].checksum
    assert rerun.stage_runs[2].output_refs[0].checksum != original.stage_runs[2].output_refs[0].checksum


@pytest.mark.asyncio
async def test_e2e_pipe_12_same_composition_different_identity_reuses_cache() -> None:
    """E2E-PIPE-12: identity changes do not regenerate the composition draft."""
    store, scope, plan, _, identity_a, identity_b = await _fixture()
    first = await store.create_run(scope, plan.pipeline_id, identity_ref=identity_a, idempotency_key="run-fake-0005")
    second = await store.create_run(scope, plan.pipeline_id, identity_ref=identity_b, idempotency_key="run-fake-0006")
    assert second.stage_runs[0].reused_from_stage_run_id == first.stage_runs[0].stage_run_id
    assert second.stage_runs[0].output_refs == first.stage_runs[0].output_refs


@pytest.mark.asyncio
async def test_fake_52_12_optional_skip_and_pin() -> None:
    """FAKE-52-12: optional repair can be skipped and intermediate pinned."""
    store, scope, plan, _, identity, _ = await _fixture()
    run = await store.create_run(
        scope,
        plan.pipeline_id,
        identity_ref=identity,
        idempotency_key="run-fake-0007",
        skip_optional_stages=(3,),
        pin_intermediate=(2,),
    )
    assert run.status == "succeeded"
    assert run.stage_runs[2].skipped is True
    assert run.stage_runs[1].output_refs[0].pinned is True
    assert run.final_output_ref is None


@pytest.mark.asyncio
async def test_fake_52_13_downstream_invalidation() -> None:
    """FAKE-52-13: changing identity invalidates only stage 2 onward."""
    store, scope, plan, _, identity, _ = await _fixture()
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0008")
    result = await store.invalidate_for_change(scope, run.pipeline_run_id, change_type="identity")
    assert result["from_stage"] == 2
    assert run.stage_runs[0].status == "succeeded"
    assert run.stage_runs[1].status == "queued"
    assert run.stage_runs[2].status == "queued"


@pytest.mark.asyncio
async def test_fake_52_14_workflow_contract_rejects_raw_graph_and_paths() -> None:
    """FAKE-52-14: the service accepts named operation contracts only."""
    store, scope, _, _, identity, _ = await _fixture()
    with pytest.raises((ValidationError, ValueError)):
        await store.create_pipeline(
            scope,
            {
                "pattern_version_id": "ptv_fake_00000001",
                "stage_contracts": [
                    {
                        "stage_id": "stg_bad_00000001",
                        "stage_index": 1,
                        "stage_type": "composition",
                        "adapter": "fake",
                        "workflow_definition_version": "wfv_bad_00000001",
                        "bindings": {"graph": {"nodes": []}},
                    },
                ],
            },
            idempotency_key="plan-bad-0001",
        )
    with pytest.raises((ValidationError, ValueError)):
        PipelineRef(ref_type="asset", ref_id="ast_fake_00000001", checksum="0" * 64, role="C:\\secret")


@pytest.mark.asyncio
async def test_fake_52_15_workflow_change_invalidation() -> None:
    """FAKE-52-15: polish/workflow changes leave earlier receipts intact."""
    store, scope, plan, _, identity, _ = await _fixture()
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0009")
    stage1_checksum = run.stage_runs[0].output_refs[0].checksum
    await store.invalidate_for_change(scope, run.pipeline_run_id, change_type="workflow")
    assert run.stage_runs[0].output_refs[0].checksum == stage1_checksum
    assert run.stage_runs[0].status == "succeeded"
    assert run.stage_runs[2].status == "queued"


@pytest.mark.asyncio
async def test_fake_52_16_stale_checksum_rejected() -> None:
    """FAKE-52-16: source mutation is quarantined at the worker boundary."""
    store, scope, plan, _, identity, _ = await _fixture()
    run = await store.create_run(
        scope,
        plan.pipeline_id,
        identity_ref=identity,
        idempotency_key="run-fake-0010",
        execute=False,
    )
    await store.update_source_checksum(scope, "pattern", "ptv_fake_00000001", "f" * 64)
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    with pytest.raises(StaleInputError):
        await store.execute_run(worker_scope, run.pipeline_run_id)
    assert run.status == "quarantined"


@pytest.mark.asyncio
async def test_fake_52_17_idempotency_and_fencing_cancel_retry() -> None:
    """FAKE-52-17: create/run idempotency plus worker fencing and retry."""
    store, scope, plan, _, identity, _ = await _fixture()
    first = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0011")
    same = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0011")
    assert same.pipeline_run_id == first.pipeline_run_id
    with pytest.raises(IdempotencyConflict):
        await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0011", seed=9)

    manual = await store.create_run(
        scope,
        plan.pipeline_id,
        identity_ref=identity,
        idempotency_key="run-fake-0012",
        execute=False,
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    stage = await store.claim_stage(worker_scope, manual.stage_runs[0].stage_run_id, "wrk_fake_a_0001")
    with pytest.raises(FencingError):
        await store.start_stage(worker_scope, stage.stage_run_id, "wrk_fake_b_0001", stage.fencing_token)
    await store.start_stage(worker_scope, stage.stage_run_id, "wrk_fake_a_0001", stage.fencing_token)
    await store.fail_stage(worker_scope, stage.stage_run_id, "wrk_fake_a_0001", stage.fencing_token)
    await store.retry_stage(scope, stage.stage_run_id)
    await store.execute_run(worker_scope, manual.pipeline_run_id)
    assert manual.status == "succeeded"


@pytest.mark.asyncio
async def test_manual_operation_without_llm_and_cancel() -> None:
    """Manual execution remains available and cancellation is terminal."""
    store, scope, plan, _, identity, _ = await _fixture()
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-fake-0013", execute=False)
    await store.cancel_run(scope, run.pipeline_run_id)
    assert run.status == "cancelled"
    assert all(stage.status in {"cancelled", "succeeded", "skipped"} for stage in run.stage_runs)
