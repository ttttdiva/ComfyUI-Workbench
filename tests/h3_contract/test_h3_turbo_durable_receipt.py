from copy import deepcopy

import pytest
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.domain import RunStatus, body_digest, opaque_id
from generation_studio.storage import CasStorage
from tests.recovery.test_image_tool_lifecycle import backend, _patch_run  # noqa: F401


@pytest.mark.asyncio
@pytest.mark.parametrize('field', ['output_asset_ids', 'output_version_ids', 'related_asset_ids'])
@pytest.mark.parametrize('value', [None, [], ['forged']])
async def test_creation_rejects_server_owned_turbo_fields(backend, field, value):
    with pytest.raises(ValueError, match='server-owned'):
        await backend.store.create_run(backend.scope, {'generation_method': 'h3_turbo', field: value}, idempotency_key=opaque_id('test'))


@pytest.mark.asyncio
@pytest.mark.parametrize('status', ['running', 'cancelled', 'failed'])
async def test_receipt_before_completion_rejects_tampering_and_fake_outputs(backend, tmp_path, status):
    store, scope = backend.store, backend.scope
    request = {'generation_method': 'h3_turbo', 'compiled_graph_hash': 'a' * 64,
               'prompt': 'synthetic', 'named_inputs': {'seed': 1}, 'model_id': 'fixture', 'asset_bindings': []}
    created = await store.create_run(scope, request, idempotency_key=opaque_id('test'))
    run = getattr(created, 'run', created)
    worker = StudioWorker(store, object(), CasStorage(tmp_path / 'cas'), scope, WorkerConfig('worker-proof'))
    lease = await worker._claim()
    await worker._start(lease)
    receipt = {'runtime_receipt': {'request_digest': body_digest(request), 'source_graph_hash': 'a' * 64,
                                   'evidence': {'receipt_id': 'synthetic'}}, 'compiled_graph_hash': 'b' * 64}
    async def write(value):
        if backend.factory is None:
            await store.record_h3_turbo_execution_receipt(scope, lease, value)
        else:
            await store.record_h3_turbo_execution_receipt(scope, lease.run_id, lease.worker_id, lease.fencing_token, value)
    with pytest.raises(ValueError):
        await write({**receipt, 'runtime_receipt': {**receipt['runtime_receipt'], 'request_digest': '0' * 64}})
    await write(receipt)
    if status != 'running':
        await _patch_run(backend, run.run_id, status=RunStatus(status) if backend.factory is None else status)
    assert await store.get_h3_turbo_execution_receipt(scope, run.run_id) == receipt
    for key, value in [('prompt', 'changed'), ('named_inputs', {'seed': 2}), ('model_id', 'changed'),
                       ('asset_bindings', ['changed']), ('compiled_graph_hash', 'f' * 64),
                       ('output_asset_ids', []), ('output_version_ids', []), ('related_asset_ids', [])]:
        altered = deepcopy(request)
        altered[key] = value
        await _patch_run(backend, run.run_id, request_json=altered)
        with pytest.raises(ValueError):
            await store.get_h3_turbo_execution_receipt(scope, run.run_id)
    await _patch_run(backend, run.run_id, request_json=request)
    assert await store.get_h3_turbo_execution_receipt(scope, run.run_id) == receipt
    # Tamper with the durable event itself, not just its input to the writer.
    if backend.factory is None:
        event = next(e for e in store._events if e['run_id'] == run.run_id and e['event_type'] == 'run.h3_turbo_execution_receipt')
        event['payload']['runtime_receipt']['request_digest'] = '0' * 64
    else:
        from generation_studio.models import RunEvent
        from sqlalchemy import select
        async with backend.factory() as session:
            event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run.run_id,
                RunEvent.event_type == 'run.h3_turbo_execution_receipt'))
            payload = deepcopy(event.payload_json)
            payload['runtime_receipt']['request_digest'] = '0' * 64
            event.payload_json = payload
            await session.commit()
    with pytest.raises(ValueError):
        await store.get_h3_turbo_execution_receipt(scope, run.run_id)

def test_succeeded_projection_checks_primary_preview_and_related_against_immutable_records():
    from types import SimpleNamespace
    from generation_studio.queue import _validate_turbo_execution_receipt
    request = {'generation_method': 'h3_turbo', 'compiled_graph_hash': 'a' * 64, 'prompt': 'fixture'}
    receipt = {'runtime_receipt': {'request_digest': body_digest(request), 'source_graph_hash': 'a' * 64,
        'evidence': {'receipt_id': 'synthetic'}}, 'compiled_graph_hash': 'b' * 64}
    common = dict(run_id='run_fixture', manifest_id='man_fixture', workspace_id='wsp_fixture', project_id='prj_fixture', immutable=True)
    related = [{'role': 'video_preview', 'asset_id': 'ast_preview', 'checksum': 'c' * 64},
               {'role': 'audio', 'asset_id': 'ast_audio', 'checksum': 'd' * 64}]
    primary = SimpleNamespace(**common, output_version_id='outv_main', asset_id='ast_main', checksum='e' * 64,
                              provenance_json={'related_assets': related})
    preview = SimpleNamespace(**common, output_version_id='outv_preview', asset_id='ast_preview', checksum='c' * 64,
                              provenance_json={'role': 'video_preview'})
    output = {'output_asset_ids': ['ast_main', 'ast_preview'], 'output_version_ids': ['outv_main', 'outv_preview'],
              'related_asset_ids': ['ast_preview', 'ast_audio']}
    run = SimpleNamespace(**{k: common[k] for k in ('run_id', 'manifest_id', 'workspace_id', 'project_id')},
        output_version_id='outv_main', status=RunStatus.SUCCEEDED, request_digest=body_digest(request), request_json={**request, **output})
    assert _validate_turbo_execution_receipt(run, receipt, output_versions=[primary, preview]) == receipt
    for rows in ([primary], [primary, preview, preview], [primary, SimpleNamespace(**{**vars(preview), 'asset_id': 'ast_other'})],
                 [SimpleNamespace(**{**vars(primary), 'immutable': False}), preview]):
        with pytest.raises(ValueError):
            _validate_turbo_execution_receipt(run, receipt, output_versions=rows)
    for key in output:
        forged = deepcopy(run.request_json)
        forged[key] = []
        run.request_json = forged
        with pytest.raises(ValueError):
            _validate_turbo_execution_receipt(run, receipt, output_versions=[primary, preview])
        run.request_json = {**request, **output}
