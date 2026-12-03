"""Age Sliderの表示/明示選択/既存H3再確認契約。mockのみ。"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import ComfyAdapterError, FakeComfyAdapter, comfy_lora_adapter_id
from generation_studio.domain import MembershipRole, opaque_id
from generation_studio.h3 import H3Application, H3Store, H3WorkflowControls
from generation_studio.llm import InMemoryPromptStore
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig
from tests.backend.test_anima_model_profiles import scope

AGE = 'MM-H3 - Age Slider v4.safetensors'


@pytest.mark.parametrize('installed', (False, True))
def test_age_candidate_http_metadata_never_claims_verified_or_publisher_defaults(installed):
    current_scope = scope()
    adapter = FakeComfyAdapter(checkpoint_names=('fixture.safetensors',), lora_names=(AGE,) if installed else (), h3_lora_folder_names=(AGE,) if installed else ())
    prompt_store = InMemoryPromptStore()
    h3_store = H3Store(prompt_store, verified_selectors={'wsl_fixture123': ('wfv_fixture123', 'rpf_fixture123')})
    with TestClient(create_app(scope=current_scope, adapter=adapter, llm_store=prompt_store, h3_store=h3_store)) as client:
        response = client.get('/api/v1/h3/capabilities')
    assert response.status_code == 200
    payload = response.json()
    # schema は UTF-8。Windows の既定 cp932 で読まない。
    documents = [json.loads(path.read_text(encoding='utf-8')) for path in Path('packages/contracts/json-schema').glob('*.schema.json')]
    registry = Registry().with_resources((doc['$id'], Resource.from_contents(doc)) for doc in documents)
    schema = json.loads(Path('packages/contracts/json-schema/h3-capabilities.schema.json').read_text(encoding='utf-8'))
    assert not list(Draft202012Validator(schema, registry=registry).iter_errors(payload))
    control_registry = payload['verified_selectors'][0]['control_registry']
    candidate = control_registry['adapter_candidates'][0]
    assert candidate['availability'] == ('available' if installed else 'model_missing')
    assert candidate['compatibility_status'] == 'unverified' and candidate['publisher_strength'] is None
    assert candidate['default_strength'] == 1 and candidate['default_strength_source'] == 'application_default'
    assert (candidate['adapter_id'] in control_registry['adapter_ids']) == installed


@pytest.mark.asyncio
async def test_age_slider_requires_explicit_selection_and_uses_existing_worker_lora_path(tmp_path):
    adapter = FakeComfyAdapter(lora_names=(AGE,), h3_lora_folder_names=(AGE,))
    worker = StudioWorker(InMemoryRunQueue(), adapter, CasStorage(tmp_path), scope().model_copy(update={'role': MembershipRole.WORKER}), WorkerConfig('age-existing-path'))
    graph = {'1': {'class_type': 'UNETLoader', 'inputs': {'unet_name': 'fixture_base.safetensors'}}, '2': {'class_type': 'KSampler', 'inputs': {'model': ['1', 0]}}}
    assert await worker._apply_h3_lora(graph, {}) == graph
    selected = await worker._apply_h3_lora(graph, {'adapter_id': comfy_lora_adapter_id(AGE)})
    assert selected['__studio_h3_lora']['inputs']['strength_model'] == 1
    assert selected['__studio_h3_lora']['inputs']['lora_name'] == AGE
    adapter.lora_names = ()
    with pytest.raises(ComfyAdapterError):
        await worker._apply_h3_lora(graph, {'adapter_id': comfy_lora_adapter_id(AGE)})


def test_confirmed_h3_replay_does_not_require_current_adapter_inventory():
    current_scope = scope()
    prompt_store = InMemoryPromptStore()
    h3_store = H3Store(prompt_store)
    application = H3Application(
        application_id=opaque_id('h3a'), principal_id=current_scope.principal_id,
        revision_id=opaque_id('h3r'), workspace_id=current_scope.workspace_id,
        project_id=current_scope.project_id, workflow_selector_id=opaque_id('wsl'),
        status='confirmed', run_id=opaque_id('run'), idempotency_key='original-apply',
        confirm_idempotency_key='original-confirm', proposal_checksum='a' * 64,
        workflow_controls=H3WorkflowControls(adapter_id=comfy_lora_adapter_id('ordinary-h3-lora.safetensors')),
    )
    h3_store.applications[application.application_id] = application
    with TestClient(create_app(scope=current_scope, adapter=FakeComfyAdapter(), llm_store=prompt_store, h3_store=h3_store)) as client:
        path = f'/api/v1/h3/applications/{application.application_id}/confirm'
        payload = {'idempotency_key': 'original-confirm', 'proposal_checksum': 'a' * 64}
        response = client.post(path, json=payload)
        assert response.status_code == 202, response.text
        assert response.json()['run_id'] == application.run_id
        assert client.post(path, json={**payload, 'idempotency_key': 'different-confirm'}).status_code == 409
        assert client.post(path, json={**payload, 'proposal_checksum': 'b' * 64}).status_code == 409
