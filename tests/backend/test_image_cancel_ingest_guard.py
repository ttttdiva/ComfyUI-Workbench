"""画像成果物の取消・取り込み境界と Body Repair 投影の回帰試験。

外部 provider、GPU、PostgreSQL は使わず、明示 fake の queue と Body Repair
store だけで、取消が成果物公開に勝つ境界を検証する。
"""

from __future__ import annotations

from typing import Any

import pytest
from generation_studio.body_repair import (
    ANIMA_INPAINT_PATCH_ID,
    ANIMA_INPAINT_PATCH_SHA256,
    SAM3D_INT8_MODEL,
    BodyRepairCleanupPolicy,
    BodyRepairGenerateSettings,
    BodyRepairPerson,
    BodyRepairRunLineage,
    InMemoryBodyRepairStore,
)
from generation_studio.domain import (
    ExecutionManifest,
    ImageExecutionSelection,
    MembershipRole,
    RunStatus,
    ScopeContext,
    opaque_id,
)
from generation_studio.image_semantics import ImageGenerationSemantics, ImageInpaintSpec
from generation_studio.image_tools import ImageToolSnapshot
from generation_studio.queue import InMemoryRunQueue

from apps.worker.runner import StudioWorker, WorkerConfig


def _scope(role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_image_cancel_01",
        session_id="ses_image_cancel_01",
        workspace_id="wsp_image_cancel_01",
        project_id="prj_image_cancel_01",
        role=role,
    )


def _selection(*, max_input_assets: int = 0) -> ImageExecutionSelection:
    return ImageExecutionSelection(
        image_model_selection_id="ims_image_cancel_01",
        engine_id="comfy",
        family_id="cancel_test",
        model_id="imd_image_cancel_01",
        max_input_assets=max_input_assets,
        max_reference_assets=0,
    )


def _body_semantics() -> ImageGenerationSemantics:
    return ImageGenerationSemantics(
        inpaint=ImageInpaintSpec(
            asset_id="ast_body_source_01",
            mask_asset_id="ast_body_mask_01",
            add_original_image=True,
        )
    )


def _body_lineage(plan_id: str, plan_revision: int = 1) -> BodyRepairRunLineage:
    return BodyRepairRunLineage(
        plan_id=plan_id,
        plan_revision=plan_revision,
        source_output_version_id="outv_body_source_01",
        source_output_id="out_body_source_01",
        source_asset_id="ast_body_source_01",
        source_checksum="a" * 64,
        selected_person_index=0,
        observed_mask_asset_id="ast_body_observed_01",
        inferred_mask_asset_id="ast_body_inferred_01",
        final_mask_asset_id="ast_body_mask_01",
        overlay_asset_id="ast_body_overlay_01",
        sam3d_model_id=SAM3D_INT8_MODEL,
        inpaint_patch_id=ANIMA_INPAINT_PATCH_ID,
        inpaint_patch_sha256=ANIMA_INPAINT_PATCH_SHA256,
        cleanup=BodyRepairCleanupPolicy(),
        generation=BodyRepairGenerateSettings(),
    )


def _image_request_and_manifest(
    scope: ScopeContext,
    *,
    purpose: str,
    executor_kind: str,
    body_plan_id: str | None = None,
) -> tuple[dict[str, Any], ExecutionManifest]:
    is_body_repair = purpose == "body_repair"
    input_asset_ids = ("ast_body_source_01", "ast_body_mask_01") if is_body_repair else ()
    selection = _selection(max_input_assets=2 if is_body_repair else 0)
    semantics = _body_semantics() if is_body_repair else ImageGenerationSemantics()
    request: dict[str, Any] = {
        "purpose": purpose,
        "output_kind": "image",
        "executor_kind": executor_kind,
        "input_asset_ids": list(input_asset_ids),
        "image_selection": selection.model_dump(mode="json"),
        "image_semantics": semantics.model_dump(mode="json"),
        "prompt": "cancel boundary regression",
    }
    if is_body_repair:
        assert body_plan_id is not None
        request["body_repair_lineage"] = _body_lineage(body_plan_id).model_dump(mode="json")
    if executor_kind == "remote_image":
        request.update(provider_id="fixture", model_id="fixture")

    manifest_values: dict[str, Any] = {
        "run_id": opaque_id("run"),
        "scope": scope,
        "purpose": purpose,
        "executor_kind": executor_kind,
        "input_asset_ids": input_asset_ids,
        "image_selection": selection,
        "image_semantics": semantics,
        "provider_id": "fixture" if executor_kind == "remote_image" else None,
        "model_id": "fixture" if executor_kind == "remote_image" else None,
    }
    if executor_kind == "comfy":
        manifest_values.update(
            workflow_definition_id="wfd_image_cancel_01",
            workflow_version_id="wfv_image_cancel_01",
            workflow_hash="b" * 64,
            compiled_graph_hash="c" * 64,
            compiler_version="image-cancel-test",
        )
    else:
        manifest_values.update(image_width=1024, image_height=1024)
    return request, ExecutionManifest(**manifest_values)


def _image_metadata(scope: ScopeContext, *, video: bool = False) -> dict[str, Any]:
    return {
        "asset_id": "ast_cancel_output_01",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "checksum": "d" * 64,
        "mime_type": "video/mp4" if video else "image/png",
        "byte_size": 32,
        "width": 16,
        "height": 12,
        "duration_ms": 1000 if video else None,
        "storage_key": "outputs/cancel-boundary.mp4" if video else "outputs/cancel-boundary.png",
        "source": "cancel-boundary-test",
        "metadata": {},
        "provenance": {},
    }


async def _pending_image_run(
    *,
    purpose: str,
    executor_kind: str,
    body_plan_id: str | None = None,
) -> tuple[InMemoryRunQueue, ScopeContext, ScopeContext, Any, ExecutionManifest, dict[str, Any]]:
    scope = _scope()
    worker_scope = _scope(MembershipRole.WORKER)
    queue = InMemoryRunQueue()
    request, manifest_template = _image_request_and_manifest(
        scope,
        purpose=purpose,
        executor_kind=executor_kind,
        body_plan_id=body_plan_id,
    )
    created = await queue.create_run(
        scope,
        request,
        idempotency_key=f"cancel-{purpose}-{executor_kind}-{opaque_id('key')}",
    )
    lease = await queue.claim_next(worker_scope, "wrk_image_cancel_01")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    manifest = manifest_template.model_copy(update={"run_id": created.run.run_id, "scope": scope})
    return queue, scope, worker_scope, lease, manifest, _image_metadata(scope)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("purpose", "executor_kind"),
    [
        ("image_generation", "comfy"),
        ("image_generation", "remote_image"),
        ("body_repair", "comfy"),
    ],
)
@pytest.mark.parametrize("cancel_first", [True, False])
async def test_image_cancel_ingest_boundary_is_atomic(
    purpose: str,
    executor_kind: str,
    cancel_first: bool,
) -> None:
    """画像生成・Body Repairで、Runと成果物行の勝者を一致させる。"""

    body_plan_id = "brp_image_cancel_01" if purpose == "body_repair" else None
    queue, _scope_value, worker_scope, lease, manifest, metadata = await _pending_image_run(
        purpose=purpose,
        executor_kind=executor_kind,
        body_plan_id=body_plan_id,
    )

    if cancel_first:
        requested = await queue.cancel(worker_scope, lease.run_id)
        assert requested.cancel_requested is True
        completed = await queue.ingest_output(worker_scope, lease, manifest, metadata)
        assert completed.status == RunStatus.CANCELLED
        assert completed.output_version_id is None
        assert completed.output_asset_ids == ()
        assert not queue._output_versions
        assert not queue._assets
    else:
        completed = await queue.ingest_output(worker_scope, lease, manifest, metadata)
        assert completed.status == RunStatus.SUCCEEDED
        assert completed.output_version_id is not None
        assert completed.output_asset_ids == (metadata["asset_id"],)
        assert len(queue._output_versions) == 1
        assert len(queue._assets) == 1
        output = queue._output_versions[completed.output_version_id]
        assert output.run_id == lease.run_id
        assert output.asset_id == metadata["asset_id"]
        requested = await queue.cancel(worker_scope, lease.run_id)
        assert requested.status == RunStatus.SUCCEEDED
        assert requested.cancel_requested is False

    stored = await queue.get_run(worker_scope, lease.run_id)
    assert stored.status == completed.status
    assert stored.output_version_id == completed.output_version_id
    assert stored.output_asset_ids == completed.output_asset_ids


def _local_image_tool_request(scope: ScopeContext) -> tuple[dict[str, Any], ExecutionManifest]:
    request = {
        "purpose": "image_tool",
        "output_kind": "image",
        "executor_kind": "local_image_tool",
        "input_asset_ids": ["ast_image_tool_input_01"],
        "image_tool": ImageToolSnapshot(
            operation="resize",
            source_type="asset",
            source_id="ast_image_tool_input_01",
            source_asset_id="ast_image_tool_input_01",
            source_checksum="e" * 64,
            parameters={"width": 8, "height": 6},
        ).model_dump(mode="json"),
        "prompt": "",
    }
    manifest = ExecutionManifest(
        run_id=opaque_id("run"),
        scope=scope,
        purpose="image_tool",
        executor_kind="local_image_tool",
        input_asset_ids=("ast_image_tool_input_01",),
    )
    return request, manifest


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", [True, False])
async def test_existing_local_image_tool_cancel_gate_is_unchanged(cancel_first: bool) -> None:
    scope = _scope()
    worker_scope = _scope(MembershipRole.WORKER)
    queue = InMemoryRunQueue()
    request, template = _local_image_tool_request(scope)
    created = await queue.create_run(scope, request, idempotency_key=f"local-tool-{cancel_first}")
    lease = await queue.claim_next(worker_scope, "wrk_local_cancel_01")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    manifest = template.model_copy(update={"run_id": created.run.run_id, "scope": scope})
    metadata = _image_metadata(scope)

    if cancel_first:
        await queue.cancel(worker_scope, lease.run_id)
        completed = await queue.ingest_output(worker_scope, lease, manifest, metadata)
        assert completed.status == RunStatus.CANCELLED
        assert not queue._output_versions and not queue._assets
    else:
        completed = await queue.ingest_output(worker_scope, lease, manifest, metadata)
        assert completed.status == RunStatus.SUCCEEDED
        assert len(queue._output_versions) == 1
        assert len(queue._assets) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_first", [True, False])
async def test_existing_video_previs_cancel_gate_is_unchanged(cancel_first: bool) -> None:
    # Reuse the repository's strict prepared-stage fixture; no provider call is
    # made, and the fake queue still validates the complete previs envelope.
    from tests.backend.test_previs_run_contract import request as previs_request
    from tests.backend.test_previs_run_contract import scope as previs_scope

    scope = previs_scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    request = previs_request()
    created = await queue.create_run(
        scope, request, idempotency_key=f"previs-cancel-{cancel_first}"
    )
    lease = await queue.claim_next(worker_scope, "wrk_previs_cancel_01")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    manifest = ExecutionManifest(
        run_id=created.run.run_id,
        scope=scope,
        purpose="video_previs",
        executor_kind=request["executor_kind"],
        provider_id=request.get("provider_id"),
        model_id=request.get("model_id"),
        input_asset_ids=tuple(request["input_asset_ids"]),
        prompt=request["prompt"],
        provenance={"previs_video": request["previs_video"]},
    )
    metadata = _image_metadata(scope, video=True)

    if cancel_first:
        await queue.cancel(worker_scope, lease.run_id)
        completed = await queue.ingest_output(worker_scope, lease, manifest, metadata)
        assert completed.status == RunStatus.CANCELLED
        assert not queue._output_versions and not queue._assets
    else:
        completed = await queue.ingest_output(worker_scope, lease, manifest, metadata)
        assert completed.status == RunStatus.SUCCEEDED
        assert len(queue._output_versions) == 1
        assert len(queue._assets) == 1


async def _body_repair_worker_fixture() -> tuple[
    InMemoryRunQueue,
    InMemoryBodyRepairStore,
    StudioWorker,
    ScopeContext,
    str,
    Any,
    ExecutionManifest,
    dict[str, Any],
]:
    scope = _scope()
    worker_scope = _scope(MembershipRole.WORKER)
    queue = InMemoryRunQueue()
    body_store = InMemoryBodyRepairStore()
    source = {
        "output_version_id": "outv_body_source_01",
        "output_id": "out_body_source_01",
        "asset_id": "ast_body_source_01",
        "checksum": "a" * 64,
        "width": 512,
        "height": 512,
    }
    plan = await body_store.create_plan(
        scope,
        source=source,
        cleanup=BodyRepairCleanupPolicy(),
        idempotency_key="body-cancel-plan-01",
    )
    detect_lease = await body_store.claim_next(
        worker_scope,
        worker_id="wrk_body_cancel_01",
    )
    assert detect_lease is not None
    person = BodyRepairPerson(
        person_index=0,
        mask_asset_id="ast_body_observed_01",
        mask_checksum="b" * 64,
        mask_content_url="/api/v1/assets/ast_body_observed_01/content",
        bbox_xyxy=(10, 10, 300, 500),
        area_ratio=0.2,
    )
    detected = await body_store.complete_detect(
        worker_scope,
        detect_lease,
        persons=(person,),
        detect_model={"model": "test"},
    )
    await body_store.select_target(
        scope,
        plan_id=plan.plan_id,
        person_index=0,
        expected_revision=detected.revision,
    )
    analyze_lease = await body_store.claim_next(
        worker_scope,
        worker_id="wrk_body_cancel_01",
    )
    assert analyze_lease is not None
    analyzed = await body_store.complete_analysis(
        worker_scope,
        analyze_lease,
        inferred_mask_asset_id="ast_body_inferred_01",
        auto_mask_asset_id="ast_body_auto_mask_01",
        final_mask_asset_id=None,
        overlay_asset_id="ast_body_overlay_01",
        analyze_model={"model": "test"},
        warnings=(),
    )
    masked = await body_store.set_final_mask(
        scope,
        plan_id=plan.plan_id,
        mask_asset_id="ast_body_mask_01",
        expected_revision=analyzed.revision,
    )
    lineage = _body_lineage(plan.plan_id, masked.revision)
    request = {
        "purpose": "body_repair",
        "output_kind": "image",
        "executor_kind": "comfy",
        "input_asset_ids": ["ast_body_source_01", "ast_body_mask_01"],
        "image_selection": _selection(max_input_assets=2).model_dump(mode="json"),
        "image_semantics": _body_semantics().model_dump(mode="json"),
        "body_repair_lineage": lineage.model_dump(mode="json"),
        "prompt": "repair cancellation",
    }
    created = await queue.create_run(
        scope,
        request,
        idempotency_key="body-cancel-run-01",
    )
    linked = await body_store.link_generation(
        scope,
        plan_id=plan.plan_id,
        run_id=created.run.run_id,
        expected_revision=masked.revision,
        generation={"denoise": 0.65},
    )
    assert linked.status.value == "generating"
    worker = StudioWorker(
        queue,
        object(),
        object(),
        worker_scope,
        WorkerConfig("wrk_body_cancel_worker"),
        body_repair_store=body_store,
    )
    lease = await worker._claim()
    assert lease is not None
    await worker._start(lease)
    manifest = ExecutionManifest(
        run_id=created.run.run_id,
        scope=scope,
        purpose="body_repair",
        executor_kind="comfy",
        input_asset_ids=("ast_body_source_01", "ast_body_mask_01"),
        image_selection=_selection(max_input_assets=2),
        image_semantics=_body_semantics(),
        workflow_definition_id="wfd_body_cancel_01",
        workflow_version_id="wfv_body_cancel_01",
        workflow_hash="b" * 64,
        compiled_graph_hash="c" * 64,
        compiler_version="body-cancel-test",
    )
    return (
        queue,
        body_store,
        worker,
        worker_scope,
        plan.plan_id,
        lease,
        manifest,
        _image_metadata(scope),
    )


@pytest.mark.asyncio
async def test_worker_cancel_projects_body_repair_failure_message() -> None:
    (
        queue,
        body_store,
        worker,
        worker_scope,
        plan_id,
        lease,
        _manifest,
        _metadata,
    ) = await _body_repair_worker_fixture()

    cancelled = await worker._cancel(lease)
    assert cancelled.status == RunStatus.CANCELLED
    plan = await body_store.get_plan(worker_scope, plan_id)
    assert plan.status.value == "failed"
    assert plan.error_code == "cancelled"
    assert plan.error_message == "Body Repair cancelled by user."
    assert not queue._output_versions
    assert not queue._assets


@pytest.mark.asyncio
async def test_cancelled_body_repair_ingest_projects_failure_in_completed_sync() -> None:
    (
        queue,
        body_store,
        worker,
        worker_scope,
        plan_id,
        lease,
        manifest,
        metadata,
    ) = await _body_repair_worker_fixture()
    await worker._mark_output_pending(lease)
    await queue.cancel(worker_scope, lease.run_id)

    completed = await worker._ingest_output(lease, manifest, metadata)
    assert completed.status == RunStatus.CANCELLED
    assert completed.output_version_id is None
    assert not queue._output_versions
    assert not queue._assets

    # This is the same worker projection called after a normal generation
    # path receives the cancelled ingest result.  It must not mark completion.
    run = await worker._get(lease.run_id)
    await worker._sync_body_repair_completed(run, completed)
    plan = await body_store.get_plan(worker_scope, plan_id)
    assert plan.status.value == "failed"
    assert plan.error_code == "cancelled"
    assert plan.error_message == "Body Repair cancelled by user."
