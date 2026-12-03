"""runtime metadataの合成fixtureによる応答境界。"""
import json

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from test_production import h  # noqa: F401
from apps.api.h3_production_routes import BASE, create_h3_production_router
from generation_studio.domain import MembershipRole, opaque_id
from generation_studio.h3_production import ProductionError, RuntimeMetadataResponse
from generation_studio.h3_production_runtime import public_review


@pytest.mark.asyncio
async def test_metadata_projection_and_existing_runtime(h):
    async with h.store.locked(h.scope, h.doc['id']) as tx:
        tx.document['published'] = True
    name = h.service.native_name(h.scope, h.doc)
    native = {'run_name': name, 'token': 'SYNTHETIC_SECRET_TOKEN', 'clip_index': 1,
              'shot_id': h.doc['scenes'][0]['scene_id'], 'scene_prompt': 'SYNTHETIC_SECRET_PROMPT',
              'seed': 'SYNTHETIC_SECRET_SEED', 'video': {'filename': 'SYNTHETIC_SECRET_PATH'},
              'durable': True, 'candidate_batch_active': False,
              'unknown': {'payload': 'SYNTHETIC_SECRET_NESTED'}}
    h.adapter.reviews = [native]
    h.adapter.checkpoints = [{'scene': 1, 'ready': True, 'filepath': 'SYNTHETIC_SECRET_CHECKPOINT'}]
    before = await h.service.runtime_state(h.scope, h.doc['id'])
    result = await h.service.runtime_metadata(h.scope, h.doc['id'])
    after = await h.service.runtime_state(h.scope, h.doc['id'])
    assert before == after and before['reviews'][0]['prompt'] == native['scene_prompt']
    assert result['reviews'] == [{k: public_review(native, name)[k] for k in
        ('review_id','scene_index','scene_id','actionable','candidate_batch','has_preview','durable')}]
    assert result['checkpoint_count'] == 1 and 'SYNTHETIC_SECRET' not in json.dumps(result)
    assert RuntimeMetadataResponse.model_validate(result).model_dump() == result
    with pytest.raises(ValidationError):
        RuntimeMetadataResponse.model_validate(result | {'prompt': 'SYNTHETIC_SECRET'})


@pytest.mark.asyncio
async def test_unpublished_is_empty_without_runtime(h):
    h.adapter.reviews = [{'run_name': h.service.native_name(h.scope, h.doc), 'token': 'x'}]
    assert await h.service.runtime_metadata(h.scope, h.doc['id']) == {
        'authority': 'context_loop', 'reviews': [], 'checkpoint_count': 0}


@pytest.mark.asyncio
@pytest.mark.parametrize('attribute', ['principal_id', 'project_id'])
async def test_same_owner_and_project_guard(h, attribute):
    replacement = opaque_id('prn' if attribute == 'principal_id' else 'prj')
    other = h.scope.model_copy(update={attribute: replacement, 'role': MembershipRole.OWNER})
    with pytest.raises(ProductionError) as exc:
        await h.service.runtime_metadata(other, h.doc['id'])
    assert exc.value.code == 'not_found'


@pytest.mark.asyncio
async def test_route_and_openapi_schema(h):
    app = FastAPI()
    async def scope():
        return h.scope
    app.include_router(create_h3_production_router(state=None, scope_dependency=scope, service=h.service))
    schema = app.openapi()
    path = BASE + '/{production_id}/runtime-metadata'
    ref = schema['paths'][path]['get']['responses']['200']['content']['application/json']['schema']['$ref']
    assert ref.endswith('/RuntimeMetadataResponse')
    fields = schema['components']['schemas']['RuntimeMetadataReview']
    assert fields['additionalProperties'] is False
    assert set(fields['properties']) == {'review_id','scene_index','scene_id','actionable','candidate_batch','has_preview','durable'}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
        response = await client.get(BASE + '/' + h.doc['id'] + '/runtime-metadata')
        assert response.status_code == 200
        assert response.json() == {'authority':'context_loop','reviews':[],'checkpoint_count':0}
        async with h.store.locked(h.scope, h.doc['id']) as tx:
            tx.document['published'] = True
        native = {'run_name': h.service.native_name(h.scope, h.doc), 'token': 'SECRET_TOKEN',
                  'shot_id': h.doc['scenes'][0]['scene_id'], 'clip_index': 1,
                  'scene_prompt': 'SECRET_PROMPT', 'seed': 'SECRET_SEED',
                  'candidate_batch_active': True, 'video': {'filename': 'SECRET_FILE'}}
        h.adapter.reviews = [native]
        response = await client.get(BASE + '/' + h.doc['id'] + '/runtime-metadata')
        assert response.status_code == 200 and 'SECRET' not in response.text
        item = response.json()['reviews'][0]
        assert item['review_id'] == public_review(native, native['run_name'])['review_id']
        assert item['candidate_batch'] is True and item['actionable'] is False and item['has_preview'] is True
