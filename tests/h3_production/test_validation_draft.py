from copy import deepcopy
import json

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from test_production import h  # noqa: F401
from apps.api.h3_production_routes import BASE, create_h3_production_router
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3_production import Command, ProductionError, ValidationDraftRequest


@pytest.fixture
def prepared_profile(h):
    config = deepcopy(h.profiles._provided['profiles'][0])
    config.update(profile_id='validation-profile', purpose='validation', frame_lengths=[39, 56, 124])
    h.profiles._provided['profiles'].append(config)
    h.records[config['generation']['version_id']].update(immutable=True, verification='unverified', active=False)
    return config


def payload(h, **changes):
    return {'source_production_id': h.doc['id'], 'scene_id': h.doc['scenes'][0]['scene_id'],
            'profile_id': 'validation-profile', 'frame_count': 39, 'idempotency_key': 'validation-00001'} | changes


@pytest.mark.asyncio
async def test_copy_replay_snapshot_and_no_private_response(h, prepared_profile):
    source = await h.store.get(h.scope, h.doc['id'])
    source['brief'] = 'SYNTHETIC_SECRET_BRIEF'
    source['scenes'][0]['prompt'] = 'SYNTHETIC_SECRET_SCENE'
    h.store.rows[(*__import__('generation_studio.h3_production', fromlist=['scope_key']).scope_key(h.scope), h.doc['id'])] = deepcopy(source)
    before = await h.store.get(h.scope, h.doc['id'])
    request = ValidationDraftRequest(**payload(h))
    first = await h.service.prepare_validation_draft(h.scope, request)
    assert first == await h.service.prepare_validation_draft(h.scope, request)
    assert set(first) == {'source_ref','production_id','revision','scene_id','profile_id','frame_count'}
    assert 'SYNTHETIC_SECRET' not in json.dumps(first)
    result = await h.store.get(h.scope, first['production_id'])
    assert result['brief'] == source['brief'] and result['scenes'][0]['prompt'] == source['scenes'][0]['prompt']
    assert len(result['scenes']) == 1 and result['published'] is False
    assert await h.store.get(h.scope, h.doc['id']) == before
    command = Command(action='generate', scene_id=request.scene_id, expected_revision=1, idempotency_key='snapshot-00001')
    snap = await h.service._snapshot(h.scope, result, command, h.profiles.get(h.scope, request.profile_id))
    assert snap['scenes'][0]['frame_count'] == 39 and snap['profile']['fps'] == 24
    assert not h.adapter.posts
    with pytest.raises(ProductionError) as exc:
        await h.service.prepare_validation_draft(h.scope, ValidationDraftRequest(**payload(h, frame_count=56)))
    assert exc.value.code == 'idempotency_conflict'


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['owner', 'project', 'frames', 'profile', 'source'])
async def test_rejections(h, prepared_profile, case):
    data = payload(h, idempotency_key='reject-00001')
    scope = h.scope
    if case == 'owner':
        scope = scope.model_copy(update={'principal_id': opaque_id('prn'), 'role': MembershipRole.OWNER})
    elif case == 'project':
        scope = scope.model_copy(update={'project_id': opaque_id('prj')})
    elif case == 'frames':
        data['frame_count'] = 243
    elif case == 'profile':
        data['profile_id'] = h.profile.profile_id
    else:
        source = h.store.rows[(*__import__('generation_studio.h3_production', fromlist=['scope_key']).scope_key(h.scope), h.doc['id'])]
        source['kind'] = 'reference'
    with pytest.raises(ProductionError) as exc:
        await h.service.prepare_validation_draft(scope, ValidationDraftRequest(**data))
    assert exc.value.code in {'not_found', 'duration_unsupported', 'validation_profile_required', 'unsupported_source'}


@pytest.mark.asyncio
async def test_route_private_fields_rejected_without_echo(h, prepared_profile):
    app = FastAPI()
    async def current_scope():
        return h.scope
    app.include_router(create_h3_production_router(state=None, scope_dependency=current_scope, service=h.service))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
        response = await client.post(BASE + '/validation-drafts', json=payload(h, brief='SYNTHETIC_SECRET_INPUT'))
        assert response.status_code == 422 and 'SYNTHETIC_SECRET_INPUT' not in response.text
        response = await client.post(BASE + '/validation-drafts', json=payload(h))
        assert response.status_code == 201 and 'brief' not in response.json()


def test_request_rejects_legacy_run_and_invalid_frame():
    with pytest.raises(ValidationError):
        ValidationDraftRequest(source_run_id='run_test', scene_id='shot_test0001', profile_id='v', frame_count=39, idempotency_key='key-00001')
    with pytest.raises(ValidationError):
        ValidationDraftRequest(source_production_id='h3prod_'+'a'*32, scene_id='shot_test0001', profile_id='v', frame_count=40, idempotency_key='key-00001')

@pytest.mark.asyncio
async def test_named_target_binding_and_reduced_slots(h, prepared_profile):
    from test_production import graph_hash
    from generation_studio.h3_production import scope_key
    first = await h.reference(key='reference-first-0001')
    second = await h.reference(key='reference-second-0001')
    graph = deepcopy(h.graph)
    graph.update({'3': {'class_type': 'LoadImage', 'inputs': {'image': 'first.png'}},
                  '4': {'class_type': 'LoadImage', 'inputs': {'image': 'second.png'}}})
    source_config = h.profiles._provided['profiles'][0]
    source_config['generation']['references'] = [
        {'media': 'image', 'source': {'node': '3', 'input': 'image'}},
        {'media': 'image', 'source': {'node': '4', 'input': 'image'}}]
    source_config['generation']['compiled_graph_hash'] = graph_hash(graph)
    h.records[source_config['generation']['version_id']].update(compiled_graph=graph, compiled_graph_hash=graph_hash(graph))
    target_config = h.profiles._provided['profiles'][1]
    target_config['generation']['references'] = [source_config['generation']['references'][1]]
    target_config['generation']['compiled_graph_hash'] = graph_hash(graph)
    row = h.store.rows[(*scope_key(h.scope), h.doc['id'])]
    row['scenes'][0]['references'] = [
        {'reference_id': first['id'], 'revision': 1, 'strength': 1},
        {'reference_id': second['id'], 'revision': 1, 'strength': 1}]
    request = ValidationDraftRequest(**payload(h, idempotency_key='mapped-00001'))
    result = await h.service.prepare_validation_draft(h.scope, request)
    copy = await h.store.get(h.scope, result['production_id'])
    assert [ref['reference_id'] for ref in copy['scenes'][0]['references']] == [second['id']]
    target_config['generation']['references'][0]['source']['node'] = '3-missing'
    with pytest.raises(ProductionError) as exc:
        await h.service.prepare_validation_draft(h.scope, ValidationDraftRequest(**payload(h, idempotency_key='unmapped-00001')))
    assert exc.value.code == 'unsupported_source'
