"""動画 plan と Run に素材の展開結果と固定情報を引き継ぐ。"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from generation_studio.llm import FakeLLMProvider, InMemoryPromptStore, OpenAICompatibleProvider, PromptCompiler, ProviderRegistry
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from generation_studio.video import PostgresVideoStore, VideoPromptGenerator

from apps.api.main import create_app
from tests.backend.test_video_h3_lora import fixture
from tests.backend.test_video_h3_settings import body_with_controls
from tests.video_contract.test_video_contract import _natural_plan


@pytest.fixture
def video_material():
    f = fixture()
    app = create_app(scope=f.scope, adapter=f.adapter, queue=f.queue, video_store=f.store,
                     variation_program_store=InMemoryPromptProgramStore())
    with TestClient(app) as client:
        response = client.post('/api/v1/variation-components', json={
            'component_kind': 'fragment', 'namespace_path': 'materials/mina', 'label': 'ミナ',
            'material_category': 'character', 'handle': 'ミナ', 'template_source': 'silver hair, maid',
            'default_category': 'subject', 'negative_template_source': 'bad hands',
            'idempotency_key': 'video-material-component-001',
        })
        assert response.status_code == 201, response.text
        row = response.json()
        binding = {'handle': 'ミナ', 'component_id': row['component_id'],
                   'component_revision_id': row['latest_revision_id'], 'checksum': row['latest_revision']['checksum']}
        yield f, client, binding


@pytest.mark.parametrize('mode', ['manual', 'natural'])
def test_video_material_expands_and_is_recorded_through_run(video_material, mode):
    f, client, binding = video_material
    generated = _natural_plan()
    captured = []

    async def generate_video_prompt(scope, payload):
        captured.append(payload)
        return {**{key: generated[key] for key in ('provider_id', 'model_id', 'version_refs', 'prompt_provenance')},
                'prompt': '@ミナ dances with @artist and @ミナ'}

    f.store.prompt_generator = SimpleNamespace(generate_video_prompt=generate_video_prompt)
    body = body_with_controls(f)
    body.update(mode=mode, material_bindings=[binding], idempotency_key=f'video-material-plan-{mode}')
    if mode == 'manual':
        body['prompt'] = '@ミナ dances with @artist and @ミナ'
    else:
        body.pop('prompt')
        body.update(natural_request='@ミナ dances', version_refs=generated['version_refs'])
    response = client.post(f'/api/v1/video/plans/{mode}', json=body)
    assert response.status_code == (201 if mode == 'manual' else 202), response.text
    if mode == 'natural':
        assert captured[0]['material_bindings'] == [binding]
        response = client.get(f"/api/v1/video/plans/{response.json()['video_plan_id']}")
        assert response.status_code == 200, response.text
    plan = response.json()
    assert plan['prompt'].count('silver hair, maid') == 1
    assert '@ミナ' not in plan['prompt'] and '@artist' in plan['prompt']
    assert plan['material_bindings'] == [binding]
    assert plan['material_expansion']
    assert PostgresVideoStore._plan_from_row(SimpleNamespace(plan_json=plan)).material_expansion
    preview = client.post(f"/api/v1/video/plans/{plan['video_plan_id']}/preview", json={
        'idempotency_key': f'video-material-preview-{mode}', 'expected_plan_checksum': plan['plan_checksum']})
    assert preview.status_code == 200, preview.text
    preview = preview.json()
    applied = client.post(f"/api/v1/video/previews/{preview['video_preview_id']}/apply", json={
        'confirmed': True, 'expected_preview_checksum': preview['preview_checksum'],
        'idempotency_key': f'video-material-apply-{mode}'})
    assert applied.status_code in (200, 201, 202), applied.text
    application = applied.json()
    run = client.post(f"/api/v1/video/applications/{application['video_application_id']}/run", json={
        'proposal_checksum': application['proposal_checksum'], 'idempotency_key': f'video-material-run-{mode}'})
    assert run.status_code in (200, 201, 202), run.text
    request = next(iter(f.queue._runs.values())).request_json
    assert request['material_bindings'] == [binding]
    assert request['material_expansion'] == plan['material_expansion']
    assert 'silver hair, maid' in request['prompt']
    assert 'bad hands' in request['prompt']


@pytest.mark.parametrize('mode', ['manual', 'natural'])
@pytest.mark.parametrize('field,value', [('checksum', '0' * 64), ('handle', '別名'),
                                         ('component_revision_id', 'vpcr_other_revision_001')])
def test_video_material_conflict_is_rejected_before_plan(video_material, mode, field, value):
    f, client, binding = video_material
    body = body_with_controls(f)
    body.update(mode=mode, material_bindings=[{**binding, field: value}],
                idempotency_key=f'video-material-conflict-{mode}-{field}')
    if mode == 'natural':
        body.pop('prompt')
        body.update(natural_request='@ミナ dances', version_refs=_natural_plan()['version_refs'])
    response = client.post(f'/api/v1/video/plans/{mode}', json=body)
    assert response.status_code == 409, response.text
    assert 'material_binding_conflict' in response.text
    assert not f.store.plans and not f.queue._runs


@pytest.mark.asyncio
async def test_natural_video_passes_binding_and_material_block_to_provider():
    f = fixture()
    material_store = InMemoryPromptProgramStore()
    row = await material_store.create_component(f.scope, {
        'component_kind': 'fragment', 'namespace_path': 'materials/mina', 'label': 'ミナ',
        'material_category': 'character', 'handle': 'ミナ', 'natural_text': 'silver hair',
    }, idempotency_key='video-material-provider-component')
    binding = {'handle': 'ミナ', 'component_id': row['component_id'],
               'component_revision_id': row['latest_revision_id'], 'checksum': row['latest_revision']['checksum']}

    class Provider(FakeLLMProvider):
        async def generate(self, request, assets, cancel=None):
            self.request = request
            compiled = PromptCompiler.compile(request, assets, supports_image_input=False)
            self.messages = OpenAICompatibleProvider._messages(compiled)
            return await super().generate(request, assets, cancel)

    provider = Provider()
    registry = ProviderRegistry(include_fake=True)
    registry._providers[('fake', 'fake-v1')] = provider
    prompts = InMemoryPromptStore(providers=registry)
    prompts.material_store = material_store
    generator = VideoPromptGenerator(prompts, allow_fake=True, default_provider_id='llp_fake_local',
                                     default_model_id='lmd_fake_local')
    body = body_with_controls(f)
    body.update(mode='natural', natural_request='@ミナ dances', material_bindings=[binding],
                version_refs=generator._version_refs(prompts.assets.load('video', purpose='video_prompt')),
                idempotency_key='video-material-provider-plan')
    body.pop('prompt')
    await generator.generate_video_prompt(f.scope, body)
    assert provider.request.purpose == 'video_prompt'
    assert provider.request.material_bindings[0].model_dump(mode='json', exclude_none=True) == binding
    assert 'ミナ' in provider.messages[0]['content']
    assert 'silver hair' in provider.messages[0]['content']
