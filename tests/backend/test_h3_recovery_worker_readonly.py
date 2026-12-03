from types import SimpleNamespace as NS
from unittest.mock import AsyncMock
import hashlib
import pytest

from apps.worker.runner import StudioWorker
from generation_studio.h3_production import canonical
from generation_studio.comfy import ComfyAdapterError
from generation_studio.domain import FencingError, RunStatus
from generation_studio.h3_production_submission import initial_proof_recovery_graph_hash
import generation_studio.h3_production_runtime as runtime
import generation_studio.h3_production_execution as execution


@pytest.mark.parametrize('change', [
    {'state': 'reserved'}, {'state': 'uncertain'}, {'run_id': 'other-run'},
    {'prompt_id': 'other-prompt'}, {'graph_hash': 'bad'}, {'graph_hash': None},
])
def test_proof_recovery_requires_exact_submitted_transport(change):
    receipt = {'state': 'submitted', 'run_id': 'run', 'prompt_id': 'prompt', 'graph_hash': 'a' * 64}
    receipt.update(change)
    with pytest.raises(ComfyAdapterError):
        initial_proof_recovery_graph_hash({'initial_runtime_proof': receipt}, NS(run_id='run', prompt_id='prompt'))


@pytest.mark.asyncio
@pytest.mark.parametrize('cancelled', [True, False])
async def test_recovery_history_is_not_read_after_cancel_or_lost_fence(cancelled):
    worker = object.__new__(StudioWorker)
    worker._get = AsyncMock(return_value=NS(cancel_requested=cancelled, status=RunStatus.RUNNING))
    worker._cancel = AsyncMock()
    worker._heartbeat = AsyncMock(side_effect=None if cancelled else FencingError('stale'))
    history = AsyncMock(return_value={})
    lease = NS(run_id='run')
    if cancelled:
        result, _ = await worker._comfy_call_with_lease('run', lease, history)
        assert result is None
        worker._cancel.assert_awaited_once_with(lease)
    else:
        with pytest.raises(FencingError):
            await worker._comfy_call_with_lease('run', lease, history)
    history.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize('status,expected,bad_pin', [({'status_str':'success','completed':True}, True, False), ({'status_str':'running','completed':False}, False, False), ({}, False, False), ({'status_str':'success','completed':True}, False, True)])
async def test_initial_proof_output_recovery_reads_history_without_submit_or_cancel(monkeypatch, status, expected, bad_pin):
    graph={'out': {'class_type':'Test', 'inputs':{}}}
    digest=hashlib.sha256(canonical(graph).encode()).hexdigest()
    scope=NS(workspace_id='workspace',project_id='project')
    pin=NS(version_id='version',compiled_graph_hash=digest,output_node='out')
    monkeypatch.setattr(runtime.Profile, 'model_validate', lambda value: NS(generation=pin,assembly=None))
    snapshot={'profile':{},'action':'generate','production_id':'prod','revision':1,'scene_id':'scene','references':[],
              'initial_workflow_proof':{'proof_id':'proof','version_id':'version','compiled_graph_hash':digest}}
    run=NS(run_id='run',idempotency_key='key',purpose='h3_production',executor_kind='comfy',output_kind='video',prompt_id='prompt',request_json={'h3_production':snapshot,'workflow_version_id':'version'},cancel_requested=False)
    record={'verification':'unverified','workspace_id':'workspace','project_id':'project','version_id':'version','compiler_version':'v1','compiled_graph':graph,'compiled_graph_hash':digest,
            'initial_runtime_proof':{'state':'submitted','run_id':'run','prompt_id':'prompt','graph_hash':digest}}
    if bad_pin:
        record['compiled_graph_hash'] = '0' * 64
    if bad_pin:
        registry=NS(get_initial_runtime_proof_for_recovery=AsyncMock(side_effect=ValueError('pin mismatch')))
    else:
        registry=NS(get_initial_runtime_proof_for_recovery=AsyncMock(return_value=record))
    adapter=NS(history=AsyncMock(return_value={'status':status,'prompt_graph':graph,'outputs':{'out':{}}}),submit=AsyncMock(),cancel=AsyncMock())
    worker=object.__new__(StudioWorker)
    worker.scope=scope; worker.workflow_registry=registry; worker.adapter=adapter
    worker.store=NS(get_comfy_output_recovery_sha256=AsyncMock(return_value="a" * 64))
    worker.config=NS(output_kind='video')
    lease=NS(run_id='run')
    worker._claim=AsyncMock(return_value=lease); worker._start=AsyncMock(return_value=run)
    manifest=NS(image_semantics=NS(region_plan=None),provider_id=None,model_id=None)
    worker._manifest_for_run=AsyncMock(return_value=manifest)
    worker._prepare_h3_production_with_lease=AsyncMock(return_value=((graph,manifest),lease))
    worker._comfy_call_with_lease=AsyncMock(side_effect=_read)
    worker._fail=AsyncMock(); worker._sync_body_repair_failed=AsyncMock()
    seen=[]
    def output_selected(history,snapshot):
        seen.append(history)
        raise ValueError('stop after successful history')
    monkeypatch.setattr(execution,'select_output_history',output_selected)
    await worker.run_once()
    assert bool(seen) == expected
    registry.get_initial_runtime_proof_for_recovery.assert_awaited_once()
    call = registry.get_initial_runtime_proof_for_recovery.await_args
    assert call.args == (scope, 'version', 'proof')
    assert call.kwargs['run_id'] == 'run' and call.kwargs['run_key'] == 'key'
    assert call.kwargs['expected_compiled_graph_hash'] == digest
    assert call.kwargs['snapshot_sha256'] == hashlib.sha256(canonical({k:v for k,v in snapshot.items() if k != 'initial_workflow_proof'}).encode()).hexdigest()
    if bad_pin:
        adapter.history.assert_not_awaited()
    else:
        adapter.history.assert_awaited_once_with('prompt')
    adapter.submit.assert_not_awaited(); adapter.cancel.assert_not_awaited()
    if not expected and not bad_pin:
        worker._fail.assert_awaited_once_with(lease,'comfy_output_recovery_not_succeeded',quarantine=True)

async def _read(run_id,lease,op):
    return await op(),lease



@pytest.mark.asyncio
async def test_recovery_checksum_mismatch_quarantines_before_any_video_ingest(monkeypatch):
    import generation_studio.video_execution_facts as facts
    graph = {'out': {'class_type': 'Test', 'inputs': {}}}
    graph_hash = hashlib.sha256(canonical(graph).encode()).hexdigest()
    scope = NS(workspace_id='workspace', project_id='project')
    pin = NS(version_id='version', compiled_graph_hash=graph_hash, output_node='out')
    monkeypatch.setattr(runtime.Profile, 'model_validate', lambda value: NS(generation=pin, assembly=None))
    snapshot = {'profile': {}, 'action': 'generate', 'production_id': 'prod', 'revision': 1,
                'scene_id': 'scene', 'references': [], 'initial_workflow_proof': {
                    'proof_id': 'proof', 'version_id': 'version', 'compiled_graph_hash': graph_hash}}
    run = NS(run_id='run', idempotency_key='key', purpose='h3_production', executor_kind='comfy',
             output_kind='video', prompt_id='prompt', request_json={'h3_production': snapshot,
             'workflow_version_id': 'version'}, cancel_requested=False, status='running')
    record = {'verification': 'unverified', 'workspace_id': 'workspace', 'project_id': 'project',
              'version_id': 'version', 'compiler_version': 'v1', 'compiled_graph': graph,
              'compiled_graph_hash': graph_hash, 'initial_runtime_proof': {
                  'state': 'submitted', 'run_id': 'run', 'prompt_id': 'prompt', 'graph_hash': graph_hash}}
    history = {'status': {'status_str': 'success', 'completed': True}, 'prompt_graph': graph, 'outputs': {'out': {}}}
    adapter = NS(history=AsyncMock(return_value=history), submit=AsyncMock(), cancel=AsyncMock())
    worker = object.__new__(StudioWorker)
    worker.scope = scope
    worker.workflow_registry = NS(get_initial_runtime_proof_for_recovery=AsyncMock(return_value=record))
    worker.adapter = adapter
    worker.store = NS(get_comfy_output_recovery_sha256=AsyncMock(return_value='a' * 64))
    worker.config = NS(output_kind='video')
    lease = NS(run_id='run')
    worker._claim = AsyncMock(return_value=lease)
    worker._start = AsyncMock(return_value=run)
    manifest = NS(image_semantics=NS(region_plan=None), provider_id=None, model_id=None)
    worker._manifest_for_run = AsyncMock(return_value=manifest)
    worker._prepare_h3_production_with_lease = AsyncMock(return_value=((graph, manifest), lease))
    worker._comfy_call_with_lease = AsyncMock(side_effect=_read)
    worker._get = AsyncMock(return_value=run)
    worker._mark_output_pending = AsyncMock()
    worker._video_output_slots = lambda *_: (NS(), None)
    worker._fetch_video_payload = AsyncMock(return_value=b'wrong output bytes')
    worker._fetch_video_poster = AsyncMock()
    worker._ingest_output = AsyncMock()
    worker._fail = AsyncMock()
    monkeypatch.setattr(execution, 'select_output_history', lambda history, snapshot: history)
    monkeypatch.setattr(facts, 'build_video_execution_facts', lambda *args: {})
    await worker.run_once()
    worker._fetch_video_payload.assert_awaited_once()
    worker._fail.assert_awaited_once_with(lease, 'comfy_output_recovery_checksum_mismatch', quarantine=True)
    worker._fetch_video_poster.assert_not_awaited()
    worker._ingest_output.assert_not_awaited()
    adapter.submit.assert_not_awaited()
    adapter.cancel.assert_not_awaited()


@pytest.mark.asyncio
async def test_proof_recovery_rejects_different_history_graph_before_ingest(monkeypatch):
    graph = {'out': {'class_type': 'Test', 'inputs': {}}}
    graph_hash = hashlib.sha256(canonical(graph).encode()).hexdigest()
    pin = NS(version_id='version', compiled_graph_hash=graph_hash, output_node='out')
    monkeypatch.setattr(runtime.Profile, 'model_validate', lambda value: NS(generation=pin, assembly=None))
    snapshot = {'profile': {}, 'action': 'generate', 'production_id': 'prod', 'revision': 1,
                'scene_id': 'scene', 'references': [], 'initial_workflow_proof': {
                    'proof_id': 'proof', 'version_id': 'version', 'compiled_graph_hash': graph_hash}}
    run = NS(run_id='run', idempotency_key='key', purpose='h3_production', executor_kind='comfy',
             output_kind='video', prompt_id='prompt', request_json={'h3_production': snapshot,
             'workflow_version_id': 'version'}, cancel_requested=False)
    record = {'compiled_graph': graph, 'compiled_graph_hash': graph_hash, 'initial_runtime_proof': {
        'state': 'submitted', 'run_id': 'run', 'prompt_id': 'prompt', 'graph_hash': graph_hash}}
    adapter = NS(history=AsyncMock(return_value={'status': {'status_str':'success', 'completed':True},
                                                 'prompt_graph': {'other': graph['out']}}),
                 submit=AsyncMock(), cancel=AsyncMock())
    worker = object.__new__(StudioWorker)
    worker.scope = NS(workspace_id='workspace', project_id='project')
    worker.workflow_registry = NS(get_initial_runtime_proof_for_recovery=AsyncMock(return_value=record))
    worker.adapter = adapter
    worker.store = NS(get_comfy_output_recovery_sha256=AsyncMock(return_value='a' * 64))
    worker.config = NS(output_kind='video')
    lease = NS(run_id='run')
    worker._claim = AsyncMock(return_value=lease); worker._start = AsyncMock(return_value=run)
    manifest = NS(image_semantics=NS(region_plan=None), provider_id=None, model_id=None)
    worker._manifest_for_run = AsyncMock(return_value=manifest)
    worker._prepare_h3_production_with_lease = AsyncMock(return_value=((graph, manifest), lease))
    worker._comfy_call_with_lease = AsyncMock(side_effect=_read)
    worker._fail = AsyncMock(); worker._ingest_output = AsyncMock()
    await worker.run_once()
    worker._fail.assert_awaited_once_with(lease, 'h3_initial_proof_recovery_graph_mismatch', quarantine=True)
    worker._ingest_output.assert_not_awaited()
    adapter.submit.assert_not_awaited(); adapter.cancel.assert_not_awaited()
