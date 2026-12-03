from copy import deepcopy
from dataclasses import replace
import pytest
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio import h3_turbo_runtime as runtime, h3_turbo_attestation as hook
from generation_studio.h3_turbo import BASE_MODEL_FILENAME
from generation_studio.h3_turbo_receipt import H3TurboExecutionVerifier
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.video import VideoWorkflowSelection, VideoWorkflowSelector
from tests.h3_contract.test_h3_turbo_attestation import live, direct_provider
from tests.h3_contract.test_h3_turbo_worker_execution import Registry, request
from tests.video.test_video_worker_h3_routing import _scope, _VideoMarkerAdapter

@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['none', 'cache'])
async def test_real_hook_provider_worker_two_admissions(tmp_path, live, direct_provider, mutation, monkeypatch):
    provider, _ = direct_provider
    (live.base / BASE_MODEL_FILENAME).write_bytes(b'base')
    live.pins = replace(live.pins, base_name=BASE_MODEL_FILENAME)
    monkeypatch.setattr(runtime, "BASE_MODEL_FILENAME", BASE_MODEL_FILENAME)
    def original(): return hook.inspect_runtime(live.nodes, live.folders, pins=live.pins, grid_loader=lambda _: live.expected.clone())
    calls = []
    def inspect():
        calls.append('hook')
        if mutation == 'cache' and len(calls) == 2:
            live.module._EGRID = live.expected.clone()
            live.module._EGRID[0] = 7
        return original()
    live.inspect = inspect
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    payload = request(registry)
    pin = {'mode':'T2VA','source_workflow_version_id':'wfv_source0001','source_render_profile_id':'rpf_source0001',
           'source_video_profile_id':'vpf_source0001','source_graph_hash':registry.hash,
           'workflow_version_id':payload['workflow_version_id'],'compiled_graph_hash':registry.hash,
           'selector_id':'wsl_turbotest01','render_profile_id':'rpf_turbotest01','profile_id':'vpf_turbotest01',
           'model_id':payload['model_id'],'roles':[]}
    selector = VideoWorkflowSelector(selector_id=pin['selector_id'],workflow_version_id=pin['workflow_version_id'],
        render_profile_id=pin['render_profile_id'],model_id=pin['model_id'],adapter_id='wad_turbotest01',
        verified=True,capabilities=('text_to_video',),evidence={'native_h3':True,'h3_turbo':True,'h3_mode':'T2VA',
        'supported_binding_roles':[],'turbo_registry':pin})
    selection=VideoWorkflowSelection.model_validate({'workflow_selector_id':selector.selector_id,
        'workflow_version_id':selector.workflow_version_id,'render_profile_id':selector.render_profile_id,
        'generation_model_id':selector.model_id,'adapter_id':selector.adapter_id,'verified':True,
        'generation_method':'h3_turbo','relay_hires':False})
    payload.update(video_selector_id=selector.selector_id,adapter_id=selector.adapter_id,
        workflow_selection=selection.model_dump(mode='json'),h3_turbo_registry=deepcopy(pin))
    async def resolve(actual_scope, selector_id, **kwargs):
        assert actual_scope == scope and selector_id == selector.selector_id
        return selector
    registry.resolve_video_selector=resolve
    adapter=_VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    adapter.base_url = provider._adapter.base_url
    provider._adapter=adapter
    verifier=H3TurboExecutionVerifier(registry=registry,runtime_provider=provider)
    created=await queue.create_run(scope,payload,idempotency_key='independent-connected-'+mutation)
    saved_receipts = []
    writer = queue.record_h3_turbo_execution_receipt
    async def record_and_read(scope_arg, lease, receipt):
        await writer(scope_arg, lease, receipt)
        saved_receipts.append(await queue.get_h3_turbo_execution_receipt(scope_arg, lease.run_id))
    queue.record_h3_turbo_execution_receipt = record_and_read
    worker=StudioWorker(queue,adapter,CasStorage(tmp_path/'cas'),scope,
        WorkerConfig('connected-worker',output_kind='video'),workflow_registry=registry,h3_turbo_verifier=verifier)
    await worker.run_once()
    result=await queue.get_run(scope,created.run.run_id)
    assert calls == ['hook','hook']
    assert len(saved_receipts) == 1
    assert saved_receipts[0]["runtime_receipt"]["request_digest"] == created.run.request_digest
    if mutation == 'none':
        assert result.status.value == 'succeeded'
        assert adapter.submitted_graph['8']['class_type'] == 'MiniMaxH3TurboSampler'
        from generation_studio.domain import body_digest
        assert {"output_asset_ids", "output_version_ids"} <= result.request_json.keys()
        assert body_digest(result.request_json) != created.run.request_digest
        assert await queue.get_h3_turbo_execution_receipt(scope,created.run.run_id) == saved_receipts[0]
    else:
        assert result.status.value in {'failed','quarantined'}
        assert adapter.submitted_graph is None





from tests.recovery.test_image_tool_lifecycle import backend  # noqa: F401

@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['none', 'cache', 'related'])
async def test_real_hook_provider_repository_two_admissions(tmp_path, live, direct_provider, mutation, monkeypatch, backend):
    provider, _ = direct_provider
    (live.base / BASE_MODEL_FILENAME).write_bytes(b'base')
    live.pins = replace(live.pins, base_name=BASE_MODEL_FILENAME)
    monkeypatch.setattr(runtime, "BASE_MODEL_FILENAME", BASE_MODEL_FILENAME)
    def original(): return hook.inspect_runtime(live.nodes, live.folders, pins=live.pins, grid_loader=lambda _: live.expected.clone())
    calls = []
    def inspect():
        calls.append('hook')
        if mutation == 'cache' and len(calls) == 2:
            live.module._EGRID = live.expected.clone()
            live.module._EGRID[0] = 7
        return original()
    live.inspect = inspect
    scope, queue, registry = backend.scope, backend.store, Registry()
    payload = request(registry)
    pin = {'mode':'T2VA','source_workflow_version_id':'wfv_source0001','source_render_profile_id':'rpf_source0001',
           'source_video_profile_id':'vpf_source0001','source_graph_hash':registry.hash,
           'workflow_version_id':payload['workflow_version_id'],'compiled_graph_hash':registry.hash,
           'selector_id':'wsl_turbotest01','render_profile_id':'rpf_turbotest01','profile_id':'vpf_turbotest01',
           'model_id':payload['model_id'],'roles':[]}
    selector = VideoWorkflowSelector(selector_id=pin['selector_id'],workflow_version_id=pin['workflow_version_id'],
        render_profile_id=pin['render_profile_id'],model_id=pin['model_id'],adapter_id='wad_turbotest01',
        verified=True,capabilities=('text_to_video',),evidence={'native_h3':True,'h3_turbo':True,'h3_mode':'T2VA',
        'supported_binding_roles':[],'turbo_registry':pin})
    selection=VideoWorkflowSelection.model_validate({'workflow_selector_id':selector.selector_id,
        'workflow_version_id':selector.workflow_version_id,'render_profile_id':selector.render_profile_id,
        'generation_model_id':selector.model_id,'adapter_id':selector.adapter_id,'verified':True,
        'generation_method':'h3_turbo','relay_hires':False})
    payload.update(video_selector_id=selector.selector_id,adapter_id=selector.adapter_id,
        workflow_selection=selection.model_dump(mode='json'),h3_turbo_registry=deepcopy(pin))
    async def resolve(actual_scope, selector_id, **kwargs):
        assert actual_scope == scope and selector_id == selector.selector_id
        return selector
    registry.resolve_video_selector=resolve
    adapter=_VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    adapter.base_url = provider._adapter.base_url
    provider._adapter=adapter
    verifier=H3TurboExecutionVerifier(registry=registry,runtime_provider=provider)
    created=await queue.create_run(scope,payload,idempotency_key='independent-connected-'+mutation)
    created_run = getattr(created, 'run', created)
    saved_receipts = []
    writer = queue.record_h3_turbo_execution_receipt
    async def record_and_read(*args):
        await writer(*args)
        run_id = args[1].run_id if backend.factory is None else args[1]
        saved_receipts.append(await queue.get_h3_turbo_execution_receipt(args[0], run_id))
    queue.record_h3_turbo_execution_receipt = record_and_read
    worker=StudioWorker(queue,adapter,CasStorage(tmp_path/'cas'),scope,
        WorkerConfig('connected-worker',output_kind='video'),workflow_registry=registry,h3_turbo_verifier=verifier)
    ingest = worker._ingest_output
    async def with_registered_fixture(lease, manifest, metadata):
        if backend.factory is not None:
            from generation_studio.models import WorkflowDefinition, WorkflowVersion
            async with backend.factory() as session:
                session.add(WorkflowDefinition(id=manifest.workflow_definition_id, workspace_id=scope.workspace_id,
                    project_id=scope.project_id, name="synthetic", description="", capability_json={}))
                await session.flush()
                session.add(WorkflowVersion(id=manifest.workflow_version_id, definition_id=manifest.workflow_definition_id,
                    workspace_id=scope.workspace_id, project_id=scope.project_id, version=1, definition_hash="a" * 64,
                    studio_definition_json={}, compiled_graph_json=registry.graph, compiled_graph_hash=registry.hash,
                    compiler_version="fixture", immutable=True))
                await session.commit()
        if mutation == 'related':
            from generation_studio.domain import opaque_id
            from generation_studio.domain import AssetMetadata
            preview = {key: value for key, value in metadata.items() if key in AssetMetadata.model_fields}
            preview.update(asset_id=opaque_id('ast'), checksum='c' * 64)
            AssetMetadata.model_validate(preview)
            metadata = {**metadata, 'related_assets': [{**preview, 'role': 'video_preview'}]}
        return await ingest(lease, manifest, metadata)
    worker._ingest_output = with_registered_fixture
    await worker.run_once()
    result=await queue.get_run(scope,created_run.run_id)
    assert calls == ['hook','hook']
    assert len(saved_receipts) == 1
    assert saved_receipts[0]["runtime_receipt"]["request_digest"] == created_run.request_digest
    if mutation in ('none', 'related'):
        assert result.status.value == 'succeeded'
        if mutation == 'related':
            assert len(result.request_json['output_version_ids']) == 2
            assert len(result.request_json['related_asset_ids']) == 1
        assert adapter.submitted_graph['8']['class_type'] == 'MiniMaxH3TurboSampler'
        from generation_studio.domain import body_digest
        assert {"output_asset_ids", "output_version_ids"} <= result.request_json.keys()
        assert body_digest(result.request_json) != created_run.request_digest
        assert await queue.get_h3_turbo_execution_receipt(scope,created_run.run_id) == saved_receipts[0]
        # Reopen through the real store for each mutation; output and input
        # changes must never be hidden by stripping the server-owned fields.
        from tests.recovery.test_image_tool_lifecycle import _patch_run
        canonical = deepcopy(result.request_json)
        for key, value in (("prompt", "altered"), ("named_inputs", {"seed": 99}),
                           ("model_id", "tampered"), ("asset_bindings", [{"role": "first_frame"}]),
                           ("compiled_graph_hash", "0" * 64), ("output_asset_ids", ["forged"]),
                           ("output_version_ids", ["forged"]), ("related_asset_ids", ["forged"])):
            changed = deepcopy(canonical)
            changed[key] = value
            await _patch_run(backend, created_run.run_id, request_json=changed)
            with pytest.raises(ValueError):
                await queue.get_h3_turbo_execution_receipt(scope, created_run.run_id)
        await _patch_run(backend, created_run.run_id, request_json=canonical)
        assert await queue.get_h3_turbo_execution_receipt(scope, created_run.run_id) == saved_receipts[0]
    else:
        assert result.status.value in {'failed','quarantined'}
        assert adapter.submitted_graph is None



