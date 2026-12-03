from copy import deepcopy
import time
import pytest
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import ComfyAdapterError
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from tests.h3_contract.test_h3_turbo_worker_execution import Registry, request
from tests.video.test_video_worker_h3_routing import _scope, _VideoMarkerAdapter
from generation_studio.h3_turbo import BASE_MODEL_FILENAME

class LocalVerifier:
    def __init__(self, mutation):
        self.calls = 0
        self.mutation = mutation
        self._runtime = self
    async def verify_h3_turbo_execution(self, scope, *, run, workflow_record, adapter):
        self.calls += 1
        value = {"runtime_receipt_sha256": "a" * 64, "runtime_issuer": "local-comfy-observer-v1",
                 "runtime_issued_at": int(time.time()), "runtime_expires_at": int(time.time()) + 10,
                 "dependency_hashes": {"process_instance_sha256": "b" * 64}, "registry": {}}
        if self.calls == 2:
            if self.mutation == 'restart':
                value['dependency_hashes']['process_instance_sha256'] = 'c' * 64
            elif self.mutation == 'dependency':
                value['dependency_hashes']['base_name'] = 'changed.safetensors'
            elif self.mutation == 'registry':
                value['registry']['model_id'] = 'changed'

        return deepcopy(value)
    async def confirm_submission(self, evidence):
        if self.mutation == 'expired':
            raise ComfyAdapterError('expired local proof')

@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['none', 'restart', 'expired', 'dependency', 'registry'])
async def test_final_admission(tmp_path, mutation):
    scope, queue, registry = _scope(), InMemoryRunQueue(), Registry()
    created = await queue.create_run(scope, request(registry), idempotency_key='local-admission-' + mutation)
    adapter = _VideoMarkerAdapter(h3_model=BASE_MODEL_FILENAME)
    verifier = LocalVerifier(mutation)
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope,
        WorkerConfig('worker-local-admission', output_kind='video'), workflow_registry=registry,
        h3_turbo_verifier=verifier)
    await worker.run_once()
    state = await queue.get_run(scope, created.run.run_id)
    assert verifier.calls == 2
    if mutation == 'none':
        assert adapter.submitted_graph is not None and state.status.value == 'succeeded'
    else:
        assert adapter.submitted_graph is None and state.status.value in {'failed', 'quarantined'}
