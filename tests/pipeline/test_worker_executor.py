from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from generation_studio.comfy import ComfyCapabilities, Progress, SubmittedPrompt
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.pipeline import (
    InMemoryPipelineStore,
    PipelineExecutionReceipt,
    PipelineIdentityAssetBinding,
    PipelineIdentityBinding,
    PipelineIdentitySource,
    PipelineOutputRef,
    StageRunStatus,
)
from generation_studio.pipeline_executor import (
    PipelineExecutionCancelled,
    PipelineExecutionConfig,
    PipelineExecutor,
    WorkflowVerificationError,
)
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowDefinitionInput, WorkflowRegistry
from tests.fake_comfy import FakeComfyServer


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_exec_00000001",
        session_id="ses_exec_00000001",
        workspace_id="wsp_exec_00000001",
        project_id="prj_exec_00000001",
        role=MembershipRole.OWNER,
    )


def _register_workflows(registry: WorkflowRegistry) -> tuple[str, str, str]:
    versions = []
    for index in range(1, 4):
        versions.append(
            registry.register(
                WorkflowDefinitionInput(
                    name=f"Executor stage {index}",
                    input_slots=("source",),
                    output_slots=("output",),
                    graph_template={"stage_label": f"stage-{index}"},
                )
            ).version_id
        )
    return tuple(versions)  # type: ignore[return-value]


async def _pipeline_fixture() -> tuple[InMemoryPipelineStore, ScopeContext, object, WorkflowRegistry]:
    scope = _scope()
    registry = WorkflowRegistry()
    versions = _register_workflows(registry)
    store = InMemoryPipelineStore()
    pattern = await store.register_source(scope, "pattern", "ptv_exec_00000001")
    identity = await store.register_source(scope, "identity", "idv_exec_00000001")
    plan = await store.create_pipeline(
        scope,
        {
            "pattern_ref": pattern,
            "stage_contracts": [
                {
                    "stage_id": "stg_exec_comp_0001",
                    "stage_index": 1,
                    "stage_type": "composition",
                    "adapter": "comfy.composition.v1",
                    "workflow_definition_version": versions[0],
                    "inputs": ("pattern",),
                    "outputs": ("composition_draft",),
                    "bindings": {"named_inputs": {"operation": "composition"}},
                    "optional": False,
                    "required": True,
                },
                {
                    "stage_id": "stg_exec_identity_0001",
                    "stage_index": 2,
                    "stage_type": "identity_replace",
                    "adapter": "comfy.identity.v1",
                    "workflow_definition_version": versions[1],
                    "inputs": ("composition_draft", "identity"),
                    "outputs": ("character_replaced",),
                    "bindings": {"named_inputs": {"operation": "identity_replace"}},
                    "optional": False,
                    "required": True,
                },
                {
                    "stage_id": "stg_exec_repair_0001",
                    "stage_index": 3,
                    "stage_type": "repair",
                    "adapter": "comfy.repair.v1",
                    "workflow_definition_version": versions[2],
                    "inputs": ("character_replaced",),
                    "outputs": ("final_output",),
                    "bindings": {"named_inputs": {"operation": "repair"}},
                    "optional": False,
                    "required": True,
                },
            ],
        },
        idempotency_key="plan-executor-0001",
    )
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-executor-0001", execute=False)
    return store, scope, run, registry


@pytest.mark.asyncio
async def test_production_executor_three_stages_are_typed_and_lineage_bound(tmp_path: Path) -> None:
    store, scope, run, registry = await _pipeline_fixture()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        from generation_studio.comfy import HttpComfyAdapter

        executor = PipelineExecutor(
            HttpComfyAdapter(fake.url),
            CasStorage(tmp_path),
            registry,
            pipeline_store=store,
            config=PipelineExecutionConfig(poll_seconds=0.0),
        )
        for stage in run.stage_runs:
            claimed = await store.claim_stage(worker_scope, stage.stage_run_id, "wrk_exec_00000001")
            await store.start_stage(worker_scope, stage.stage_run_id, "wrk_exec_00000001", claimed.fencing_token)
            completion = await executor.execute_stage(scope=worker_scope, run=run, stage=claimed)
            assert isinstance(completion, PipelineExecutionReceipt)
            output = completion.output
            assert isinstance(output, PipelineOutputRef)
            assert output.checksum == output.cas_ref.checksum
            await store.complete_stage(
                worker_scope,
                stage.stage_run_id,
                "wrk_exec_00000001",
                claimed.fencing_token,
                output=output,
            )
        assert run.status == "running"  # aggregate completion is finalized by the store worker
        assert all(item.status == StageRunStatus.SUCCEEDED.value for item in run.stage_runs)
        assert run.stage_runs[1].output_refs[0].source_output_id == run.stage_runs[0].output_refs[0].output_id
        assert run.stage_runs[2].output_refs[0].source_output_id == run.stage_runs[1].output_refs[0].output_id
        assert run.stage_runs[2].output_refs[0].kind == "final"
        assert run.stage_runs[2].output_refs[0].cas_ref.metadata["lineage"]["run_id"] == run.run_id


class _CancelledAdapter:
    def __init__(self) -> None:
        self.cancelled: list[str] = []

    async def capabilities(self) -> ComfyCapabilities:
        return ComfyCapabilities("fake", "cancel", available=True)

    async def submit(self, graph, manifest) -> SubmittedPrompt:
        del graph, manifest
        return SubmittedPrompt("cancel-prompt-00000001", "now")

    async def progress(self, prompt_id: str) -> Progress:
        return Progress(prompt_id, "cancelled", 0.0)

    async def cancel(self, prompt_id: str) -> None:
        self.cancelled.append(prompt_id)

    async def history(self, prompt_id: str):
        del prompt_id
        return {}


class _CapturingAdapter:
    """Delegate to Comfy while retaining the manifest sent at submission."""

    def __init__(self, inner: object):
        self.inner = inner
        self.submitted_manifest = None

    async def submit(self, graph, manifest):
        self.submitted_manifest = manifest
        return await self.inner.submit(graph, manifest)

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


@pytest.mark.asyncio
async def test_executor_submission_and_output_share_manifest_identity(tmp_path: Path) -> None:
    """The submitted registry manifest ID must survive CAS/output lineage."""

    store, scope, run, registry = await _pipeline_fixture()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        from generation_studio.comfy import HttpComfyAdapter

        adapter = _CapturingAdapter(HttpComfyAdapter(fake.url))
        executor = PipelineExecutor(
            adapter,
            CasStorage(tmp_path),
            registry,
            config=PipelineExecutionConfig(poll_seconds=0.0),
        )
        claimed = await store.claim_stage(worker_scope, run.stage_runs[0].stage_run_id, "wrk_exec_manifest_0001")
        await store.start_stage(worker_scope, claimed.stage_run_id, "wrk_exec_manifest_0001", claimed.fencing_token)
        completion = await executor.execute_stage(scope=worker_scope, run=run, stage=claimed)
        assert isinstance(completion, PipelineExecutionReceipt)
        output = completion.output

        assert adapter.submitted_manifest is not None
        manifest_id = adapter.submitted_manifest.manifest_id
        assert output.manifest_id == manifest_id
        assert output.cas_ref.metadata["manifest_id"] == manifest_id
        assert output.cas_ref.metadata["lineage"]["manifest_id"] == manifest_id
        completed = await store.complete_stage(
            worker_scope,
            claimed.stage_run_id,
            "wrk_exec_manifest_0001",
            claimed.fencing_token,
            output=output,
            execution_manifest=completion.execution_manifest,
        )
        assert completed.manifest is not None
        assert completed.manifest.manifest_id == manifest_id
        assert completed.manifest.execution_manifest.manifest_id == manifest_id


@pytest.mark.asyncio
async def test_reuse03_registry_executor_returns_identity_bound_receipt(tmp_path: Path) -> None:
    """Production executor receipts carry the exact Stage-2 identity pin."""

    _store, scope, source_run, registry = await _pipeline_fixture()
    assert source_run.identity_ref is not None
    binding = PipelineIdentityBinding(
        identity_version_id=source_run.identity_ref.ref_id,
        identity_version_checksum=source_run.identity_ref.checksum,
        backing_assets=(
            PipelineIdentityAssetBinding(asset_id="ast_exec_identity_00000001", checksum="a" * 64),
        ),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
    )
    run = source_run.model_copy(
        update={
            "identity_source": PipelineIdentitySource(source_id=binding.identity_version_id),
            "identity_binding": binding,
        }
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        from generation_studio.comfy import HttpComfyAdapter

        executor = PipelineExecutor(
            HttpComfyAdapter(fake.url),
            CasStorage(tmp_path),
            registry,
            config=PipelineExecutionConfig(poll_seconds=0.0),
        )
        stage_one = run.stage_runs[0].model_copy(update={"status": StageRunStatus.CLAIMED.value})
        stage_one_receipt = await executor.execute_stage(scope=worker_scope, run=run, stage=stage_one)
        assert isinstance(stage_one_receipt, PipelineExecutionReceipt)
        assert "identity_binding" not in stage_one_receipt.execution_manifest.provenance

        stage_two = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value})
        stage_two_receipt = await executor.execute_stage(scope=worker_scope, run=run, stage=stage_two)
        assert isinstance(stage_two_receipt, PipelineExecutionReceipt)
        assert stage_two_receipt.execution_manifest.provenance["identity_binding"] == binding.model_dump(mode="json")
        assert stage_two_receipt.execution_manifest.manifest_id == stage_two_receipt.output.manifest_id


@pytest.mark.asyncio
async def test_reuse03_registry_executor_crop_preserves_identity_provenance(tmp_path: Path) -> None:
    """Crop provenance merges with, rather than replacing, identity pinning."""

    _store, scope, source_run, registry = await _pipeline_fixture()
    assert source_run.identity_ref is not None
    binding = PipelineIdentityBinding(
        identity_version_id=source_run.identity_ref.ref_id,
        identity_version_checksum=source_run.identity_ref.checksum,
        backing_assets=(
            PipelineIdentityAssetBinding(asset_id="ast_exec_identity_00000002", checksum="b" * 64),
        ),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
    )
    run = source_run.model_copy(
        update={
            "identity_source": PipelineIdentitySource(source_id=binding.identity_version_id),
            "identity_binding": binding,
        }
    )
    crop_record = registry.register(
        WorkflowDefinitionInput(
            name="Executor crop stage",
            input_slots=("source", "crop_x", "crop_y", "crop_width", "crop_height", "crop_aspect", "crop_coordinate_provenance"),
            output_slots=("output",),
            graph_template={"stage_label": "crop"},
        )
    )
    stage = run.stage_runs[2].model_copy(
        update={
            "status": StageRunStatus.CLAIMED.value,
            "contract": run.stage_runs[2].contract.model_copy(
                update={
                    "workflow_definition_version": crop_record.version_id,
                    "bindings": {
                        "named_inputs": {
                            "operation": "repair",
                            "crop_x": "server",
                            "crop_y": "server",
                            "crop_width": "server",
                            "crop_height": "server",
                            "crop_aspect": "server",
                            "crop_coordinate_provenance": "server",
                        }
                    },
                }
            ),
        }
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        from generation_studio.comfy import HttpComfyAdapter

        executor = PipelineExecutor(
            HttpComfyAdapter(fake.url),
            CasStorage(tmp_path),
            registry,
            config=PipelineExecutionConfig(poll_seconds=0.0),
        )
        receipt = await executor.execute_stage(
            scope=worker_scope,
            run=run,
            stage=stage,
            crop={"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.4},
        )
    assert isinstance(receipt, PipelineExecutionReceipt)
    assert receipt.execution_manifest.provenance["identity_binding"] == binding.model_dump(mode="json")
    assert receipt.execution_manifest.provenance["pipeline"]["crop"] == {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.4}


@pytest.mark.asyncio
async def test_executor_cancel_then_retry_uses_new_fenced_attempt(tmp_path: Path) -> None:
    store, scope, run, registry = await _pipeline_fixture()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    adapter = _CancelledAdapter()
    executor = PipelineExecutor(adapter, CasStorage(tmp_path), registry, pipeline_store=store, config=PipelineExecutionConfig(poll_seconds=0.0))
    stage = await store.claim_stage(worker_scope, run.stage_runs[0].stage_run_id, "wrk_exec_00000002")
    await store.start_stage(worker_scope, stage.stage_run_id, "wrk_exec_00000002", stage.fencing_token)
    with pytest.raises(PipelineExecutionCancelled):
        await executor.execute_stage(scope=worker_scope, run=run, stage=stage)
    assert adapter.cancelled == ["cancel-prompt-00000001"]
    assert (await store.get_stage(scope, stage.stage_run_id)).status == StageRunStatus.CANCELLED.value
    retried = await store.retry_stage(scope, stage.stage_run_id)
    assert retried.status == StageRunStatus.QUEUED.value
    assert retried.fencing_token == stage.fencing_token


@pytest.mark.asyncio
async def test_executor_maps_typed_crop_only_to_verified_named_inputs(tmp_path: Path) -> None:
    """A crop reaches Comfy only through immutable workflow input slots."""

    _store, scope, run, registry = await _pipeline_fixture()
    stage = run.stage_runs[0]
    record = registry.get(stage.contract.workflow_definition_version)
    crop_slots = ("source", "crop_x", "crop_y", "crop_width", "crop_height", "crop_aspect", "crop_coordinate_provenance")
    record = replace(record, definition=record.definition.model_copy(update={"input_slots": crop_slots}))
    stage = stage.model_copy(
        update={
            "contract": stage.contract.model_copy(
                update={
                    "bindings": {
                        "named_inputs": {
                            "operation": "composition",
                            "crop_x": "server",
                            "crop_y": "server",
                            "crop_width": "server",
                            "crop_height": "server",
                            "crop_aspect": "server",
                            "crop_coordinate_provenance": "server",
                        }
                    }
                }
            )
        }
    )
    adapter = _CancelledAdapter()
    executor = PipelineExecutor(adapter, CasStorage(tmp_path), registry)
    graph = await executor._compile(
        stage,
        run,
        record,
        scope=scope,
        parameters={"crop": {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.4}},
        output_kind="image",
        crop={"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.4},
    )
    named = graph["__studio_named_inputs"]
    assert named["crop_x"] == 0.1
    assert named["crop_y"] == 0.2
    assert named["crop_width"] == 0.5
    assert named["crop_height"] == 0.4
    assert named["crop_aspect"] == 1.25
    assert named["crop_coordinate_provenance"] == "normalized_unit_square_top_left"
    assert graph["__studio_crop"] == {"x": 0.1, "y": 0.2, "width": 0.5, "height": 0.4}
    assert graph["__studio_crop_inputs"] == {
        "crop_x": 0.1,
        "crop_y": 0.2,
        "crop_width": 0.5,
        "crop_height": 0.4,
        "crop_aspect": 1.25,
        "crop_coordinate_provenance": "normalized_unit_square_top_left",
    }


@pytest.mark.asyncio
async def test_executor_rejects_crop_when_workflow_does_not_declare_slots(tmp_path: Path) -> None:
    _store, scope, run, registry = await _pipeline_fixture()
    stage = run.stage_runs[0]
    record = registry.get(stage.contract.workflow_definition_version)
    executor = PipelineExecutor(_CancelledAdapter(), CasStorage(tmp_path), registry)
    with pytest.raises(WorkflowVerificationError):
        await executor._compile(
            stage,
            run,
            record,
            scope=scope,
            parameters={},
            output_kind="image",
            crop={"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        )
