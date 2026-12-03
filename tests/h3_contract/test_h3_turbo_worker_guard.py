from __future__ import annotations

import pytest
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from tests.h3_contract.test_h3_worker_upscale import _scope


@pytest.mark.asyncio
@pytest.mark.parametrize('envelope', [
    {'generation_method': 'h3_turbo'},
    {'workflow_controls': {'generation_method': 'h3_turbo'}},
    {'workflow_selection': {'h3_turbo_settings': {'steps': 6}}},
])
async def test_preexisting_turbo_run_never_submits_standard_graph(tmp_path, envelope):
    scope = _scope()
    queue = InMemoryRunQueue()
    adapter = FakeComfyAdapter()
    request = {'purpose': 'h3_base', 'workflow_version_id': 'wfv_upscale_fixture',
               'h3_mode': 'T2VA', 'h3_application_id': opaque_id('h3a'),
               'h3_revision_id': opaque_id('h3r'), 'h3_plan_id': opaque_id('h3p'),
               'named_inputs': {'prompt': 'synthetic test'}, 'asset_bindings': [],
               'reference_bindings': {}, **envelope}
    created = await queue.create_run(scope, request, idempotency_key='turbo-fail-closed-001')
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope, WorkerConfig('worker-turbo-guard'))
    assert await worker.run_once() == created.run.run_id
    run = await queue.get_run(scope, created.run.run_id)
    assert run.status.value in {'failed', 'quarantined'}
    assert run.prompt_id is None
