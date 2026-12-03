"""Contract tests for the API compatibility bridge to the real pipeline worker."""

from __future__ import annotations

from pathlib import Path

import pytest

from generation_studio.comfy import (
    ComfyCapabilities,
    HttpComfyAdapter,
    Progress,
    SubmittedPrompt,
    comfy_checkpoint_model_id,
)
from generation_studio.domain import (
    ImageExecutionBinding,
    ImageExecutionSelection,
    MembershipRole,
    ScopeContext,
)
from generation_studio.image_workflows import (
    build_sdxl_image_graph,
    builtin_sdxl_workflow_definition,
)
from generation_studio.pipeline import (
    CasAssetRef,
    ComfyPipelineExecutor,
    InMemoryPipelineStore,
    PipelineIdentityAssetBinding,
    PipelineIdentityBinding,
    PipelineError,
    PipelineExecutionReceipt,
    PipelineOutputRef,
    PostgresPipelineStore,
    StageRunStatus,
    InvalidPipelineInput,
)
from generation_studio.pipeline_executor import (
    PipelineExecutionConfig,
    PipelineExecutionError,
    PipelineExecutor,
    WorkflowVerificationError,
    _canonical_graph_hash,
)
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowRegistry
from tests.fake_comfy import FakeComfyServer
from tests.pipeline.test_worker_executor import _pipeline_fixture


class _CountingAdapter:
    """Adapter stub proving fail-closed construction contacts no provider."""

    def __init__(self) -> None:
        self.submit_calls = 0

    async def submit(self, *_args, **_kwargs):
        self.submit_calls += 1
        raise AssertionError("the compatibility bridge must not submit without a production executor")


def _api_graph_fixture(
    graph: dict[str, object] | None = None,
    runtime_bindings_override: dict[str, object] | None = None,
    *,
    image_output_sinks: list[str] | None = None,
) -> tuple[WorkflowRegistry, object, ComfyCapabilities, ImageExecutionBinding]:
    """Build one registry-bound SDXL graph and its server-owned selection."""

    definition = builtin_sdxl_workflow_definition()
    if graph is not None:
        # A non-standard graph must explicitly declare its semantic upstream
        # media slot; production code must never infer LoadImage order.
        bindings = dict(definition.runtime_bindings)
        if "8" in graph:
            bindings["upstream_image"] = {"node_id": "8", "input": "image"}
        if "10" in graph:
            bindings["identity_reference"] = {"node_id": "10", "input": "image"}
        if "8" in graph or "10" in graph:
            bindings["image_output_sinks"] = list(image_output_sinks or ["7"])
        definition = definition.model_copy(update={"graph_template": graph, "runtime_bindings": bindings})
    if runtime_bindings_override is not None:
        definition = definition.model_copy(update={"runtime_bindings": runtime_bindings_override})
    registry = WorkflowRegistry()
    record = registry.register(
        definition,
        definition_id="wfd_bridge_sdxl_0001",
    )
    checkpoint = "bridge_checkpoint.safetensors"
    descriptor_id = comfy_checkpoint_model_id(checkpoint)
    capabilities = ComfyCapabilities(
        server_version="bridge",
        object_info_hash="b" * 64,
        node_classes=tuple(sorted(set(definition.required_capabilities) | {"LoadImage", "VAEEncode"})),
        models=(checkpoint,),
        node_input_enums={
            "CheckpointLoaderSimple": {"ckpt_name": (checkpoint,)},
            "KSampler": {
                "sampler_name": ("euler",),
                "scheduler": ("normal",),
            },
        },
    )
    selection = ImageExecutionSelection(
        image_model_selection_id="ims_bridge_sdxl_0001",
        engine_id="ien_bridge_sdxl_0001",
        family_id="ifm_bridge_sdxl_0001",
        model_id=descriptor_id,
        settings={"checkpoint": descriptor_id},
    )
    binding = ImageExecutionBinding(
        image_selection=selection,
        image_model_descriptor_id=descriptor_id,
        provider_model_id=checkpoint,
        workflow_definition_id=record.definition_id,
        workflow_version_id=record.version_id,
        workflow_definition_hash=record.definition_hash,
        compiled_graph_hash=record.compiled_graph_hash,
        compiler_version=record.compiler_version,
        required_capability_ids=tuple(sorted(builtin_sdxl_workflow_definition().required_capabilities)),
    )
    return registry, record, capabilities, binding


class _GraphAdapter:
    """Small provider seam used to inspect a bound graph without GPU I/O."""

    def __init__(self, capabilities: ComfyCapabilities) -> None:
        self._capabilities = capabilities
        self.submitted_graph: dict[str, object] | None = None
        self.staged_inputs: dict[str, bytes] = {}

    async def capabilities(self) -> ComfyCapabilities:
        return self._capabilities

    async def submit(self, graph, manifest) -> SubmittedPrompt:
        del manifest
        self.submitted_graph = graph
        return SubmittedPrompt("bridge-prompt-00000001", "now")

    async def stage_image_input(self, filename: str, data: bytes, mime: str) -> str:
        del mime
        self.staged_inputs[filename] = bytes(data)
        return filename

    async def progress(self, prompt_id: str) -> Progress:
        return Progress(prompt_id, "succeeded", 1.0)

    async def history(self, prompt_id: str):
        return {
            "status": {"status_str": "success", "completed": True},
            "outputs": {
                "7": {
                    "images": [
                        {
                            "filename": "bridge.png",
                            "subfolder": "",
                            "type": "output",
                            "mime_type": "image/png",
                        }
                    ]
                }
            },
        }

    async def fetch_output(self, reference) -> bytes:
        del reference
        return b"\x89PNG\r\n\x1a\nbridge-output"


class _MismatchedGraphAdapter(_GraphAdapter):
    async def history(self, prompt_id: str):
        result = await super().history(prompt_id)
        result["provider_graph_hash"] = "0" * 64
        return result


class _UnknownFirstOutputAdapter(_GraphAdapter):
    """History may contain a debug/custom image before the declared sink."""

    def __init__(self, capabilities: ComfyCapabilities) -> None:
        super().__init__(capabilities)
        self.fetched_node_id: str | None = None

    async def history(self, prompt_id: str):
        result = await super().history(prompt_id)
        declared = result["outputs"]["7"]
        result["outputs"] = {
            "99": {
                "images": [
                    {
                        "filename": "debug-preview.png",
                        "subfolder": "",
                        "type": "output",
                        "mime_type": "image/png",
                    }
                ]
            },
            "7": declared,
        }
        return result

    async def fetch_output(self, reference) -> bytes:
        self.fetched_node_id = reference.node_id
        return await super().fetch_output(reference)


async def _api_pipeline_run(record, binding=None):
    """Create a three-stage in-memory run bound to an API workflow record."""

    scope = ScopeContext(
        principal_id="prn_bridge_00000001",
        session_id="ses_bridge_00000001",
        workspace_id="wsp_bridge_00000001",
        project_id="prj_bridge_00000001",
        role=MembershipRole.OWNER,
    )
    store = InMemoryPipelineStore()
    pattern = await store.register_source(scope, "pattern", "ptv_bridge_00000001")
    identity = await store.register_source(scope, "identity", "idv_bridge_00000001")
    contracts = [
        {
            "stage_id": f"stg_bridge_api_{index:04d}",
            "stage_index": index,
            "stage_type": stage_type,
            "adapter": "comfy.bridge.api.v1",
            "workflow_definition_version": record.version_id,
            "inputs": ("pattern",) if index == 1 else (("composition_draft", "identity") if index == 2 else ("character_replaced",)),
            "outputs": (output,),
            "bindings": {"named_inputs": {"operation": stage_type}},
            "optional": False,
            "required": True,
        }
        for index, (stage_type, output) in enumerate(
            (
                ("composition", "composition_draft"),
                ("identity_replace", "character_replaced"),
                ("repair", "final_output"),
            ),
            start=1,
        )
    ]
    plan = await store.create_pipeline(
        scope,
        {"pattern_ref": pattern.model_dump(mode="json"), "stage_contracts": contracts},
        idempotency_key="bridge-api-plan-00000001",
    )
    run = await store.create_run(
        scope,
        plan.pipeline_id,
        identity_ref=identity,
        idempotency_key="bridge-api-run-00000001",
        execute=False,
    )
    if binding is not None:
        run = run.model_copy(
            update={
                "settings": {
                    **run.settings,
                    "image_execution_binding": binding.model_dump(mode="json"),
                }
            }
        )
    return store, scope, run


@pytest.mark.asyncio
async def test_comfy_bridge_fails_closed_before_submit_without_registry_cas_executor() -> None:
    _store, scope, run, _registry = await _pipeline_fixture()
    adapter = _CountingAdapter()
    bridge = ComfyPipelineExecutor(adapter)

    with pytest.raises(PipelineError, match="production pipeline executor is not configured"):
        await bridge.execute_stage(scope=scope, run=run, stage=run.stage_runs[0])
    assert adapter.submit_calls == 0


@pytest.mark.asyncio
async def test_pipeline_rerun_copies_upstream_stage_snapshot() -> None:
    """A child rerun cannot mutate the parent's published Stage 1 DTO."""

    store, scope, plan_run, _registry = await _pipeline_fixture()
    parent = await store.create_run(
        scope,
        plan_run.pipeline_id,
        identity_ref=plan_run.identity_ref,
        idempotency_key="bridge-rerun-parent-0001",
    )
    child = await store.rerun_from_stage(
        scope,
        parent.pipeline_run_id,
        stage_index=2,
        identity_ref=parent.identity_ref,
        idempotency_key="bridge-rerun-child-0001",
        execute=False,
    )
    assert child.stage_runs[0].stage_run_id == parent.stage_runs[0].stage_run_id
    assert child.stage_runs[0] is not parent.stage_runs[0]
    parent_snapshot = parent.stage_runs[0].model_dump(mode="json")
    child.stage_runs[0].status = StageRunStatus.QUEUED.value
    assert parent.stage_runs[0].model_dump(mode="json") == parent_snapshot


@pytest.mark.asyncio
async def test_postgres_process_next_does_not_claim_downstream_before_upstream_output() -> None:
    """A queued Stage 2 is ineligible while Stage 1 has no receipt."""

    source_store, scope, run, _registry = await _pipeline_fixture()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    pg_store = object.__new__(PostgresPipelineStore)
    # Seed only the process-local projection; the fake session below models
    # the single queued Stage-2 row returned by SELECT ... SKIP LOCKED.
    pg_store.__dict__.update(source_store.__dict__)
    pg_store._hydrated_scopes = set()

    class _Row:
        def __init__(self, stage_id: str) -> None:
            self.id = stage_id

    class _Session:
        calls = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args) -> None:
            return None

        async def scalar(self, _statement):
            type(self).calls += 1
            if type(self).calls == 1:
                return _Row(run.stage_runs[1].stage_run_id)
            return None

    pg_store.session_factory = _Session

    async def _load_scope(_scope) -> None:
        return None

    pg_store.load_scope = _load_scope
    claimed: list[str] = []

    async def _claim(_scope, stage_id: str, _worker_id: str):
        claimed.append(stage_id)
        raise AssertionError("downstream stage must not be claimed before Stage 1 output")

    pg_store.claim_stage = _claim
    result = await pg_store.process_next(worker_scope, worker_id="wrk_dependency_gate_0001")
    assert result is None
    assert claimed == []


@pytest.mark.asyncio
async def test_pipeline_executor_binds_server_image_selection_before_submit(tmp_path: Path) -> None:
    registry, record, capabilities, binding = _api_graph_fixture()
    store, scope, run = await _api_pipeline_run(record, binding)
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(
        adapter,
        CasStorage(tmp_path),
        registry,
        pipeline_store=store,
        capabilities=capabilities,
        config=PipelineExecutionConfig(poll_seconds=0.0),
    )
    stage = run.stage_runs[0].model_copy(update={"status": StageRunStatus.CLAIMED.value})
    receipt = await executor.execute_stage(
        scope=scope,
        run=run,
        stage=stage,
        parameters={"prompt": "bridge semantic prompt", "seed": 123},
    )
    assert adapter.submitted_graph is not None
    graph = adapter.submitted_graph
    assert graph["1"]["inputs"]["ckpt_name"] == "bridge_checkpoint.safetensors"
    assert graph["2"]["inputs"]["text"] == "bridge semantic prompt"
    assert graph["5"]["inputs"]["seed"] == 123
    assert graph["7"]["inputs"]["filename_prefix"] == "codex_validation/generation_studio"
    assert receipt.execution_manifest.provenance["image_execution_binding"] == binding.model_dump(mode="json")
    assert receipt.execution_manifest.provenance["bound_graph_hash"] == _canonical_graph_hash(graph)


@pytest.mark.asyncio
async def test_pipeline_executor_rejects_provider_graph_hash_mismatch(tmp_path: Path) -> None:
    registry, record, capabilities, binding = _api_graph_fixture()
    _store, scope, run = await _api_pipeline_run(record, binding)
    adapter = _MismatchedGraphAdapter(capabilities)
    executor = PipelineExecutor(
        adapter,
        CasStorage(tmp_path),
        registry,
        capabilities=capabilities,
        config=PipelineExecutionConfig(poll_seconds=0.0),
    )
    stage = run.stage_runs[0].model_copy(update={"status": StageRunStatus.CLAIMED.value})
    with pytest.raises(PipelineExecutionError, match="provider history graph hash"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)


@pytest.mark.asyncio
async def test_pipeline_completion_fence_requires_graph_proof(tmp_path: Path) -> None:
    registry, record, capabilities, binding = _api_graph_fixture()
    store, scope, run = await _api_pipeline_run(record, binding)
    store.runs[((scope.principal_id, scope.workspace_id, scope.project_id or ""), run.pipeline_run_id)] = run
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(
        adapter,
        CasStorage(tmp_path),
        registry,
        pipeline_store=store,
        capabilities=capabilities,
        config=PipelineExecutionConfig(poll_seconds=0.0),
    )
    stage = await store.claim_stage(worker_scope, run.stage_runs[0].stage_run_id, "wrk_graph_fence_0001")
    stage = await store.start_stage(worker_scope, stage.stage_run_id, "wrk_graph_fence_0001", stage.fencing_token)
    receipt = await executor.execute_stage(scope=worker_scope, run=run, stage=stage)
    provenance = dict(receipt.execution_manifest.provenance)
    provenance.pop("pipeline_graph_binding", None)
    bad_manifest = receipt.execution_manifest.model_copy(update={"provenance": provenance})
    with pytest.raises(InvalidPipelineInput, match="graph binding proof"):
        await store.complete_stage(
            worker_scope,
            stage.stage_run_id,
            "wrk_graph_fence_0001",
            stage.fencing_token,
            output=receipt.output,
            execution_manifest=bad_manifest,
        )


@pytest.mark.asyncio
async def test_pipeline_executor_stages_upstream_cas_into_load_image(tmp_path: Path) -> None:
    """Stage-2 LoadImage receives only a verified, staged CAS basename."""

    graph = build_sdxl_image_graph()
    graph["8"] = {
        "class_type": "LoadImage",
        "inputs": {"image": "__studio_pipeline_input__"},
    }
    graph["9"] = {
        "class_type": "VAEEncode",
        "inputs": {"pixels": ["8", 0], "vae": ["1", 2]},
    }
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    registry, record, capabilities, binding = _api_graph_fixture(graph)
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    payload = b"\x89PNG\r\n\x1a\nbound-upstream"
    cas = storage.ingest(
        payload,
        mime_type="image/png",
        metadata={"mime_type": "image/png"},
        provenance={"source": "pipeline_contract"},
    )
    upstream = PipelineOutputRef(
        output_id="out_bridge_upstream_0001",
        asset_id=cas.asset_id,
        checksum=cas.checksum,
        stage_run_id="sgr_bridge_upstream_0001",
        manifest_id="man_bridge_upstream_0001",
        kind="intermediate",
        cas_ref=CasAssetRef(
            asset_id=cas.asset_id,
            checksum=cas.checksum,
            storage_key=cas.storage_key,
            stage_run_id="sgr_bridge_upstream_0001",
            metadata={
                "mime_type": "image/png",
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
            },
        ),
    )
    stage = run.stage_runs[1].model_copy(
        update={
            "status": StageRunStatus.CLAIMED.value,
            "input_refs": (upstream, run.identity_ref),
        }
    )
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(
        adapter,
        storage,
        registry,
        capabilities=capabilities,
        config=PipelineExecutionConfig(poll_seconds=0.0),
    )
    receipt = await executor.execute_stage(
        scope=scope,
        run=run,
        stage=stage,
        parameters={"prompt": "stage two", "seed": 456},
    )
    assert adapter.submitted_graph is not None
    submitted = adapter.submitted_graph
    staged_name = submitted["8"]["inputs"]["image"]
    assert isinstance(staged_name, str)
    assert staged_name.startswith("generation_studio_pipeline_input_")
    assert staged_name in adapter.staged_inputs
    assert adapter.staged_inputs[staged_name] == payload
    assert receipt.execution_manifest.provenance["pipeline_image_inputs"] == [
        {"asset_id": cas.asset_id, "checksum": cas.checksum}
    ]


@pytest.mark.asyncio
async def test_pipeline_executor_extends_standard_sdxl_graph_for_stage_two(tmp_path: Path) -> None:
    """The code-owned seven-node txt2img template gets a server extension."""

    registry, record, capabilities, binding = _api_graph_fixture()
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    payload = b"\x89PNG\r\n\x1a\nstandard-stage-two"
    cas = storage.ingest(
        payload,
        mime_type="image/png",
        metadata={"mime_type": "image/png"},
        provenance={"source": "pipeline_contract"},
    )
    upstream = PipelineOutputRef(
        output_id="out_bridge_upstream_0002",
        asset_id=cas.asset_id,
        checksum=cas.checksum,
        stage_run_id="sgr_bridge_upstream_0002",
        manifest_id="man_bridge_upstream_0002",
        kind="intermediate",
        cas_ref=CasAssetRef(
            asset_id=cas.asset_id,
            checksum=cas.checksum,
            storage_key=cas.storage_key,
            stage_run_id="sgr_bridge_upstream_0002",
            metadata={"mime_type": "image/png"},
        ),
    )
    stage = run.stage_runs[1].model_copy(
        update={
            "status": StageRunStatus.CLAIMED.value,
            "input_refs": (upstream, run.identity_ref),
        }
    )
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(
        adapter,
        storage,
        registry,
        capabilities=capabilities,
        config=PipelineExecutionConfig(poll_seconds=0.0),
    )
    receipt = await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is not None
    submitted = adapter.submitted_graph
    load_nodes = [
        node_id
        for node_id, node in submitted.items()
        if isinstance(node, dict) and node.get("class_type") == "LoadImage"
    ]
    encode_nodes = [
        node_id
        for node_id, node in submitted.items()
        if isinstance(node, dict) and node.get("class_type") == "VAEEncode"
    ]
    assert len(load_nodes) == 1 and len(encode_nodes) == 1
    assert submitted["5"]["inputs"]["latent_image"] == [encode_nodes[0], 0]
    staged_name = submitted[load_nodes[0]]["inputs"]["image"]
    assert staged_name in adapter.staged_inputs
    assert adapter.staged_inputs[staged_name] == payload
    assert receipt.execution_manifest.provenance["pipeline_image_inputs"] == [
        {"asset_id": cas.asset_id, "checksum": cas.checksum}
    ]


def _identity_binding_for_assets(scope: ScopeContext, assets: list[tuple[object, str]]) -> PipelineIdentityBinding:
    return PipelineIdentityBinding(
        identity_version_id="idv_bridge_00000001",
        identity_version_checksum="c" * 64,
        backing_assets=tuple(
            PipelineIdentityAssetBinding(
                asset_id=str(getattr(cas, "asset_id")),
                checksum=str(getattr(cas, "checksum")),
                role=role,
                source_role="face" if role == "reference" else role,
            )
            for cas, role in assets
        ),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
    )


def _pipeline_upstream_ref(storage: CasStorage, scope: ScopeContext, payload: bytes, suffix: str) -> PipelineOutputRef:
    cas = storage.ingest(payload, mime_type="image/png", metadata={"mime_type": "image/png"}, provenance={"source": "pipeline_contract"})
    return PipelineOutputRef(
        output_id=f"out_bridge_upstream_{suffix}",
        asset_id=cas.asset_id,
        checksum=cas.checksum,
        stage_run_id=f"sgr_bridge_upstream_{suffix}",
        manifest_id=f"man_bridge_upstream_{suffix}",
        kind="intermediate",
        cas_ref=CasAssetRef(
            asset_id=cas.asset_id,
            checksum=cas.checksum,
            storage_key=cas.storage_key,
            stage_run_id=f"sgr_bridge_upstream_{suffix}",
            metadata={"mime_type": "image/png"},
        ),
    )


@pytest.mark.asyncio
async def test_pipeline_executor_rejects_unsupported_identity_mask_on_standard_graph(tmp_path: Path) -> None:
    registry, record, capabilities, binding = _api_graph_fixture()
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\nstandard-mask-upstream", "mask")
    mask = storage.ingest(b"\x89PNG\r\n\x1a\nmask", mime_type="image/png", metadata={"mime_type": "image/png"}, provenance={"source": "pipeline_contract"})
    identity_binding = _identity_binding_for_assets(scope, [(mask, "mask")])
    run = run.model_copy(update={"identity_binding": identity_binding, "identity_ref": identity_binding.identity_ref})
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))
    with pytest.raises(WorkflowVerificationError, match="mask or LoRA"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is None and adapter.staged_inputs == {}


@pytest.mark.asyncio
async def test_pipeline_executor_custom_identity_requires_declared_slot(tmp_path: Path) -> None:
    graph = build_sdxl_image_graph()
    graph["8"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_pipeline_input__"}}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    registry, record, capabilities, binding = _api_graph_fixture(graph)
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\ncustom-identity-upstream", "custom")
    identity = storage.ingest(b"\x89PNG\r\n\x1a\nidentity", mime_type="image/png", metadata={"mime_type": "image/png"}, provenance={"source": "pipeline_contract"})
    identity_binding = _identity_binding_for_assets(scope, [(identity, "reference")])
    run = run.model_copy(update={"identity_binding": identity_binding, "identity_ref": identity_binding.identity_ref})
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))
    with pytest.raises(WorkflowVerificationError, match="declared identity_reference"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is None


@pytest.mark.asyncio
async def test_pipeline_executor_custom_identity_uses_declared_reference_slot(tmp_path: Path) -> None:
    graph = build_sdxl_image_graph()
    graph["8"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_pipeline_input__"}}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_identity_reference__"}}
    graph["11"] = {
        "class_type": "IPAdapter",
        "inputs": {
            "model": ["1", 0],
            "ipadapter": ["1", 0],
            "image": ["10", 0],
            "weight": 0.8,
            "start_at": 0.0,
            "end_at": 1.0,
            "weight_type": "standard",
        },
    }
    graph["5"]["inputs"]["model"] = ["11", 0]
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    registry, record, capabilities, binding = _api_graph_fixture(graph)
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\ncustom-identity-success", "custom-ok")
    identity = storage.ingest(b"\x89PNG\r\n\x1a\nidentity-success", mime_type="image/png", metadata={"mime_type": "image/png"}, provenance={"source": "pipeline_contract"})
    identity_binding = _identity_binding_for_assets(scope, [(identity, "reference")])
    run = run.model_copy(update={"identity_binding": identity_binding, "identity_ref": identity_binding.identity_ref})
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))
    receipt = await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is not None
    identity_name = adapter.submitted_graph["10"]["inputs"]["image"]
    assert identity_name in adapter.staged_inputs
    assert adapter.staged_inputs[identity_name].startswith(b"\x89PNG")
    assert len(receipt.execution_manifest.provenance["pipeline_image_inputs"]) == 2
    assert adapter.submitted_graph["5"]["inputs"]["denoise"] == receipt.execution_manifest.provenance["pipeline"]["denoise"]


@pytest.mark.asyncio
async def test_pipeline_executor_identity_history_ignores_unknown_image_before_declared_sink(tmp_path: Path) -> None:
    """A debug/custom history image cannot shadow the Registry sink."""

    graph = build_sdxl_image_graph()
    graph["8"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_pipeline_input__"}}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_identity_reference__"}}
    graph["11"] = {
        "class_type": "IPAdapter",
        "inputs": {
            "model": ["1", 0],
            "ipadapter": ["1", 0],
            "image": ["10", 0],
            "weight": 0.8,
            "start_at": 0.0,
            "end_at": 1.0,
            "weight_type": "standard",
        },
    }
    graph["5"]["inputs"]["model"] = ["11", 0]
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    registry, record, capabilities, binding = _api_graph_fixture(graph)
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\nunknown-first-upstream", "unknown-first")
    identity = storage.ingest(
        b"\x89PNG\r\n\x1a\nunknown-first-identity",
        mime_type="image/png",
        metadata={"mime_type": "image/png"},
        provenance={"source": "pipeline_contract"},
    )
    identity_binding = _identity_binding_for_assets(scope, [(identity, "reference")])
    run = run.model_copy(update={"identity_binding": identity_binding, "identity_ref": identity_binding.identity_ref})
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _UnknownFirstOutputAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))

    await executor.execute_stage(scope=scope, run=run, stage=stage)

    assert adapter.fetched_node_id == "7"


@pytest.mark.asyncio
async def test_pipeline_executor_rejects_unconditioned_sampler_with_multiple_declared_sinks(tmp_path: Path) -> None:
    """Every declared image sink must be fed by the identity-conditioned sampler."""

    graph = build_sdxl_image_graph()
    graph["8"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_pipeline_input__"}}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_identity_reference__"}}
    graph["11"] = {
        "class_type": "IPAdapter",
        "inputs": {
            "model": ["1", 0],
            "ipadapter": ["1", 0],
            "image": ["10", 0],
            "weight": 0.8,
            "start_at": 0.0,
            "end_at": 1.0,
            "weight_type": "standard",
        },
    }
    graph["5"]["inputs"]["model"] = ["11", 0]
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    graph["13"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": 2,
            "steps": 4,
            "cfg": 4.5,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["1", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["9", 0],
        },
    }
    graph["14"] = {"class_type": "VAEDecode", "inputs": {"samples": ["13", 0], "vae": ["1", 2]}}
    graph["15"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": "unconditioned", "images": ["14", 0]}}
    registry, record, capabilities, binding = _api_graph_fixture(graph, image_output_sinks=["7", "15"])
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\nmultiple-sampler-upstream", "multiple-sampler")
    identity = storage.ingest(
        b"\x89PNG\r\n\x1a\nmultiple-sampler-identity",
        mime_type="image/png",
        metadata={"mime_type": "image/png"},
        provenance={"source": "pipeline_contract"},
    )
    identity_binding = _identity_binding_for_assets(scope, [(identity, "reference")])
    run = run.model_copy(update={"identity_binding": identity_binding, "identity_ref": identity_binding.identity_ref})
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))

    with pytest.raises(WorkflowVerificationError, match="every image output sink"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)

    assert adapter.submitted_graph is None and adapter.staged_inputs == {}


@pytest.mark.asyncio
async def test_pipeline_executor_rejects_identity_conditioner_dead_branch(tmp_path: Path) -> None:
    graph = build_sdxl_image_graph()
    graph["8"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_pipeline_input__"}}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_identity_reference__"}}
    graph["11"] = {
        "class_type": "IPAdapter",
        "inputs": {
            "model": ["1", 0],
            "ipadapter": ["1", 0],
            "image": ["10", 0],
            "weight": 0.8,
            "start_at": 0.0,
            "end_at": 1.0,
            "weight_type": "standard",
        },
    }
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    registry, record, capabilities, binding = _api_graph_fixture(graph)
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\ndead-branch", "dead-branch")
    identity = storage.ingest(b"\x89PNG\r\n\x1a\nidentity-dead", mime_type="image/png", metadata={"mime_type": "image/png"}, provenance={"source": "pipeline_contract"})
    identity_binding = _identity_binding_for_assets(scope, [(identity, "reference")])
    run = run.model_copy(update={"identity_binding": identity_binding, "identity_ref": identity_binding.identity_ref})
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))
    with pytest.raises(WorkflowVerificationError, match="does not reach"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is None


@pytest.mark.asyncio
async def test_pipeline_executor_rejects_identity_sampler_not_used_for_output(tmp_path: Path) -> None:
    """A conditioned dummy sampler cannot coexist with an unconditioned final sink."""

    graph = build_sdxl_image_graph()
    graph["8"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_pipeline_input__"}}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    graph["10"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_identity_reference__"}}
    graph["11"] = {
        "class_type": "IPAdapter",
        "inputs": {
            "model": ["1", 0],
            "ipadapter": ["1", 0],
            "image": ["10", 0],
            "weight": 0.8,
            "start_at": 0.0,
            "end_at": 1.0,
            "weight_type": "standard",
        },
    }
    # Node 5 is the only output-producing sampler; node 13 is conditioned by
    # identity but has no decoder/output edge and must therefore be rejected.
    graph["13"] = {
        "class_type": "KSampler",
        "inputs": {
            "seed": 1,
            "steps": 4,
            "cfg": 4.5,
            "sampler_name": "euler",
            "scheduler": "normal",
            "denoise": 1.0,
            "model": ["11", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["9", 0],
        },
    }
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    registry, record, capabilities, binding = _api_graph_fixture(graph)
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\nidentity-dummy-sampler", "dummy-sampler")
    identity = storage.ingest(b"\x89PNG\r\n\x1a\nidentity-dummy", mime_type="image/png", metadata={"mime_type": "image/png"}, provenance={"source": "pipeline_contract"})
    identity_binding = _identity_binding_for_assets(scope, [(identity, "reference")])
    run = run.model_copy(update={"identity_binding": identity_binding, "identity_ref": identity_binding.identity_ref})
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))
    with pytest.raises(WorkflowVerificationError, match="generation output"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is None and adapter.staged_inputs == {}


@pytest.mark.asyncio
async def test_pipeline_executor_custom_stage_requires_declared_denoise_slot(tmp_path: Path) -> None:
    graph = build_sdxl_image_graph()
    graph["8"] = {"class_type": "LoadImage", "inputs": {"image": "__studio_pipeline_input__"}}
    graph["9"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["8", 0], "vae": ["1", 2]}}
    graph["5"]["inputs"]["latent_image"] = ["9", 0]
    definition = builtin_sdxl_workflow_definition()
    bindings = dict(definition.runtime_bindings)
    bindings["upstream_image"] = {"node_id": "8", "input": "image"}
    bindings.pop("denoise", None)
    definition = definition.model_copy(update={"graph_template": graph, "runtime_bindings": bindings})
    registry = WorkflowRegistry()
    record = registry.register(definition, definition_id="wfd_bridge_custom_no_denoise")
    capabilities = ComfyCapabilities(
        server_version="bridge",
        object_info_hash="b" * 64,
        node_classes=tuple(sorted(set(definition.required_capabilities) | {"LoadImage", "VAEEncode"})),
        models=("bridge_checkpoint.safetensors",),
        node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": ("bridge_checkpoint.safetensors",)}, "KSampler": {"sampler_name": ("euler",), "scheduler": ("normal",)}},
    )
    selection = ImageExecutionSelection(
        image_model_selection_id="ims_bridge_custom_no_denoise",
        engine_id="ien_bridge_custom_no_denoise",
        family_id="ifm_bridge_custom_no_denoise",
        model_id=comfy_checkpoint_model_id("bridge_checkpoint.safetensors"),
        settings={"checkpoint": comfy_checkpoint_model_id("bridge_checkpoint.safetensors")},
    )
    binding = ImageExecutionBinding(
        image_selection=selection,
        image_model_descriptor_id=comfy_checkpoint_model_id("bridge_checkpoint.safetensors"),
        provider_model_id="bridge_checkpoint.safetensors",
        workflow_definition_id=record.definition_id,
        workflow_version_id=record.version_id,
        workflow_definition_hash=record.definition_hash,
        compiled_graph_hash=record.compiled_graph_hash,
        compiler_version=record.compiler_version,
        required_capability_ids=tuple(sorted(definition.required_capabilities)),
    )
    _store, scope, run = await _api_pipeline_run(record, binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(storage, scope, b"\x89PNG\r\n\x1a\ncustom-no-denoise", "no-denoise")
    stage = run.stage_runs[1].model_copy(update={"status": StageRunStatus.CLAIMED.value, "input_refs": (upstream,)})
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(adapter, storage, registry, capabilities=capabilities, config=PipelineExecutionConfig(poll_seconds=0.0))
    with pytest.raises(WorkflowVerificationError, match="declared denoise"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is None and adapter.staged_inputs == {}


@pytest.mark.asyncio
async def test_pipeline_executor_rejects_api_graph_without_image_binding(tmp_path: Path) -> None:
    registry, record, capabilities, _binding = _api_graph_fixture()
    _store, scope, run = await _api_pipeline_run(record)
    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(
        adapter,
        CasStorage(tmp_path),
        registry,
        capabilities=capabilities,
        config=PipelineExecutionConfig(poll_seconds=0.0),
    )
    stage = run.stage_runs[0].model_copy(update={"status": StageRunStatus.CLAIMED.value})
    with pytest.raises(WorkflowVerificationError, match="binding is missing"):
        await executor.execute_stage(scope=scope, run=run, stage=stage)
    assert adapter.submitted_graph is None


@pytest.mark.asyncio
async def test_comfy_bridge_delegates_typed_registry_cas_receipt(tmp_path: Path) -> None:
    """The bridge must use the existing worker executor, not a placeholder.

    This exercises the same Workflow Registry → Comfy → CAS path used by the
    production worker.  The bridge only forwards the receipt, so the exact
    manifest ID and CAS/output lineage survive completion unchanged.
    """

    store, scope, run, registry = await _pipeline_fixture()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        adapter = HttpComfyAdapter(fake.url)
        production = PipelineExecutor(
            adapter,
            CasStorage(tmp_path),
            registry,
            pipeline_store=store,
            config=PipelineExecutionConfig(poll_seconds=0.0),
        )
        bridge = ComfyPipelineExecutor(adapter, executor=production)
        receipts: list[PipelineExecutionReceipt] = []
        for stage_index in (1, 2, 3):
            current = store._get_run(worker_scope, run.pipeline_run_id)
            stage = next(item for item in current.stage_runs if item.stage_index == stage_index)
            claimed = await store.claim_stage(worker_scope, stage.stage_run_id, "wrk_bridge_00000001")
            started = await store.start_stage(
                worker_scope,
                claimed.stage_run_id,
                "wrk_bridge_00000001",
                claimed.fencing_token,
            )
            receipt = await bridge.execute_stage(scope=worker_scope, run=current, stage=started)
            assert isinstance(receipt, PipelineExecutionReceipt)
            assert receipt.output.manifest_id == receipt.execution_manifest.manifest_id
            assert receipt.output.cas_ref.checksum == receipt.output.checksum
            receipts.append(receipt)

            completed = await store.complete_stage(
                worker_scope,
                started.stage_run_id,
                "wrk_bridge_00000001",
                started.fencing_token,
                output=receipt.output,
                execution_manifest=receipt.execution_manifest,
            )
            assert completed.status == StageRunStatus.SUCCEEDED.value
            assert completed.manifest is not None
            assert completed.manifest.execution_manifest.manifest_id == receipt.execution_manifest.manifest_id

        final = await store.get_run(scope, run.pipeline_run_id)
        assert final.status == "running"
        assert len(receipts) == 3
        assert final.stage_runs[1].output_refs[0].source_output_id == final.stage_runs[0].output_refs[0].output_id
        assert final.stage_runs[2].output_refs[0].source_output_id == final.stage_runs[1].output_refs[0].output_id
        assert final.stage_runs[2].output_refs[0].kind == "final"
