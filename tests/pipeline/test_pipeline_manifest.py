from __future__ import annotations

import inspect

import pytest

from generation_studio.domain import ExecutionManifest, MembershipRole, ScopeContext, ScopeViolation
from generation_studio.pipeline import (
    CasAssetRef,
    InMemoryPipelineStore,
    PipelineExecutionReceipt,
    PipelineOutputRef,
    PostgresPipelineStore,
    _executor_completion_parts,
)
from generation_studio.pipeline_executor import PostgresWorkflowRegistry as ExecutorPostgresWorkflowRegistry
from generation_studio.workflow import WorkflowDefinitionInput, WorkflowRegistry, WorkflowVersionRecord


def _scope(role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_manifest_00000001",
        session_id="ses_manifest_00000001",
        workspace_id="wsp_manifest_00000001",
        project_id="prj_manifest_00000001",
        role=role,
    )


class _ReceiptExecutor:
    def __init__(self, receipt: PipelineExecutionReceipt):
        self.receipt = receipt

    async def execute_stage(self, **_: object) -> PipelineExecutionReceipt:
        return self.receipt


class _TrustedWorkerRegistry(ExecutorPostgresWorkflowRegistry):
    """Minimal verified registry double retaining the production class type."""

    def __init__(self, record: WorkflowVersionRecord):
        self.record = record

    async def get(self, version_id: str, *, scope: ScopeContext | None = None) -> WorkflowVersionRecord:
        del scope
        if version_id != self.record.version_id:
            raise KeyError(version_id)
        return self.record


class _OutputOnlyExecutor:
    def __init__(self, output: object, registry: object):
        self.output = output
        self.workflow_registry = registry

    async def execute_stage(self, **_: object) -> object:
        return self.output


@pytest.mark.asyncio
async def test_postgres_executor_completion_preserves_registry_manifest() -> None:
    """A real receipt must not be replaced by the fake ``wfd_fake`` manifest."""

    owner = _scope()
    worker = _scope(MembershipRole.WORKER)
    source = InMemoryPipelineStore()
    pattern = await source.register_source(owner, "pattern", "ptv_manifest_00000001")
    identity = await source.register_source(owner, "identity", "idv_manifest_00000001")
    plan = await source.create_pipeline(owner, {"pattern_ref": pattern}, idempotency_key="plan-manifest-0001")
    run = await source.create_run(owner, plan.pipeline_id, identity_ref=identity, idempotency_key="run-manifest-0001", execute=False)

    # Reuse the hydrated aggregate in a Postgres store without opening a
    # database; this exercises the production executor/completion boundary.
    store = object.__new__(PostgresPipelineStore)
    store.__dict__.update(source.__dict__)
    store.session_factory = None
    stage = await InMemoryPipelineStore.claim_stage(store, worker, run.stage_runs[0].stage_run_id, "wrk_manifest_00000001")
    stage = await InMemoryPipelineStore.start_stage(store, worker, stage.stage_run_id, "wrk_manifest_00000001", stage.fencing_token)
    execution = ExecutionManifest(
        manifest_id="man_registry_manifest_0001",
        run_id=run.run_id,
        scope=worker,
        workflow_definition_id="wfd_registry_manifest_0001",
        workflow_version_id=stage.contract.workflow_definition_version,
        workflow_hash="1" * 64,
        compiled_graph_hash="2" * 64,
        compiler_version="studio-compiler/9",
        seed=1234,
        input_asset_ids=(),
        purpose="pipeline",
        provenance={"backend": "comfy", "sampler": "euler", "input_hash": "3" * 64},
    )
    output, _ = store._make_output(worker, run, stage, execution_manifest=execution)
    store.executor = _ReceiptExecutor(PipelineExecutionReceipt(output=output, execution_manifest=execution))

    completed = await store._complete_stage_with_executor(
        worker,
        stage.stage_run_id,
        "wrk_manifest_00000001",
        stage.fencing_token,
    )

    assert completed.manifest is not None
    assert completed.manifest.execution_manifest == execution
    assert completed.manifest.execution_manifest.workflow_definition_id == "wfd_registry_manifest_0001"
    assert completed.manifest.execution_manifest.provenance == execution.provenance
    assert completed.output_refs[0].manifest_id == execution.manifest_id


@pytest.mark.asyncio
async def test_postgres_output_only_legacy_executor_uses_trusted_worker_registry() -> None:
    """Legacy output-only workers may reconstruct only from PostgreSQL registry authority."""

    owner = _scope()
    worker = _scope(MembershipRole.WORKER)
    source = InMemoryPipelineStore()
    pattern = await source.register_source(owner, "pattern", "ptv_manifest_00000003")
    identity = await source.register_source(owner, "identity", "idv_manifest_00000003")
    plan = await source.create_pipeline(owner, {"pattern_ref": pattern}, idempotency_key="plan-manifest-0003")
    run = await source.create_run(owner, plan.pipeline_id, identity_ref=identity, idempotency_key="run-manifest-0003", execute=False)
    store = object.__new__(PostgresPipelineStore)
    store.__dict__.update(source.__dict__)
    store.session_factory = None
    stage = await InMemoryPipelineStore.claim_stage(store, worker, run.stage_runs[0].stage_run_id, "wrk_manifest_00000003")
    stage = await InMemoryPipelineStore.start_stage(store, worker, stage.stage_run_id, "wrk_manifest_00000003", stage.fencing_token)
    fake_output, _ = store._make_output(worker, run, stage)
    output = fake_output.model_copy(
        update={
            "manifest_id": "man_registry_legacy_0001",
            "cas_ref": fake_output.cas_ref.model_copy(
                update={"metadata": {**fake_output.cas_ref.metadata, "manifest_id": "man_registry_legacy_0001"}}
            ),
        }
    )
    record = WorkflowVersionRecord(
        definition_id="wfd_registry_legacy_0001",
        version_id=stage.contract.workflow_definition_version,
        version=1,
        definition_hash="4" * 64,
        compiled_graph_hash="5" * 64,
        compiler_version="studio-compiler/9",
        definition=WorkflowDefinitionInput(name="verified pipeline stage"),
        compiled_graph={},
    )
    store.executor = _OutputOnlyExecutor(output, _TrustedWorkerRegistry(record))

    missing_scope = output.model_copy(
        update={
            "cas_ref": output.cas_ref.model_copy(
                update={"metadata": {key: value for key, value in output.cas_ref.metadata.items() if key != "workspace_id"}}
            )
        }
    )
    store.executor = _OutputOnlyExecutor(missing_scope, _TrustedWorkerRegistry(record))
    with pytest.raises(ScopeViolation, match="scope binding is required"):
        await store._complete_stage_with_executor(
            worker,
            stage.stage_run_id,
            "wrk_manifest_00000003",
            stage.fencing_token,
        )
    store.executor = _OutputOnlyExecutor(output, _TrustedWorkerRegistry(record))

    completed = await store._complete_stage_with_executor(
        worker,
        stage.stage_run_id,
        "wrk_manifest_00000003",
        stage.fencing_token,
    )

    assert completed.manifest is not None
    assert completed.manifest.execution_manifest.workflow_definition_id == record.definition_id
    assert completed.manifest.execution_manifest.workflow_hash == record.definition_hash
    assert completed.manifest.execution_manifest.compiled_graph_hash == record.compiled_graph_hash
    assert completed.manifest.execution_manifest.compiler_version == record.compiler_version
    assert completed.manifest.execution_manifest.manifest_id == output.manifest_id
    assert not completed.manifest.execution_manifest.workflow_definition_id.startswith("wfd_fake_")


@pytest.mark.asyncio
async def test_inmemory_pipeline_still_synthesizes_fake_manifest() -> None:
    """The explicit fake store keeps its deterministic manifest contract."""

    scope = _scope()
    store = InMemoryPipelineStore()
    pattern = await store.register_source(scope, "pattern", "ptv_manifest_00000002")
    identity = await store.register_source(scope, "identity", "idv_manifest_00000002")
    plan = await store.create_pipeline(scope, {"pattern_ref": pattern}, idempotency_key="plan-manifest-0002")
    run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="run-manifest-0002")

    manifest = run.stage_runs[0].manifest
    assert manifest is not None
    assert manifest.execution_manifest.workflow_definition_id.startswith("wfd_fake_")
    assert manifest.execution_manifest.compiler_version == "pipeline.fake.v1"


def test_postgres_retry_and_execute_surfaces_are_worker_owned() -> None:
    """PG retry only queues work; direct fake execution is fail-closed."""

    retry_source = inspect.getsource(PostgresPipelineStore.retry_run)
    assert "execute=False" in retry_source
    assert "_mutate" in retry_source
    assert '"execute": False' in inspect.getsource(PostgresPipelineStore.create_run)
    assert '"execute": False' in inspect.getsource(PostgresPipelineStore.rerun_from_stage)
    execute_source = inspect.getsource(PostgresPipelineStore.execute_run)
    assert "worker-owned" in execute_source
    assert "_execute_run_for_user" not in execute_source


def test_executor_completion_rejects_conflicting_aliases() -> None:
    """A duplicate output/manifest alias cannot silently win by order."""

    cas = CasAssetRef(
        asset_id="ast_alias_00000001",
        checksum="1" * 64,
        storage_key="cas/alias",
        stage_run_id="sgr_alias_00000001",
    )
    output = PipelineOutputRef(
        output_id="out_alias_00000001",
        asset_id=cas.asset_id,
        checksum=cas.checksum,
        stage_run_id=cas.stage_run_id,
        manifest_id="man_alias_00000001",
        cas_ref=cas,
    )
    with pytest.raises(ValueError, match="conflicting output aliases"):
        _executor_completion_parts({"output": output, "output_ref": output.model_copy(update={"output_id": "out_alias_00000002"})})
