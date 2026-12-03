from types import SimpleNamespace

import pytest
from generation_studio.drawing_plan_planner import (
    DrawingPlanPlannerValidationError,
    PromptStoreDrawingPlanProvider,
    _planning_request_id,
)
from generation_studio.llm import PromptAssetLoader, ProviderUnavailable
from pydantic import ValidationError

from apps.api.drawing_plan_planning_routes import DrawingPlanPlanRequest
from tests.backend.test_drawing_plan_planner import (
    _document,
    _expected_request_id,
    _FakeDrawingPlanPromptStore,
    _MalformedFirstStore,
    _plan,
    _request,
    _route_body,
    _route_client,
    _route_service,
    _scope,
)
from tests.llm.test_deepinfra_offline_acceptance import (
    OfflineTransport,
    make_provider,
    make_request,
)


def document():
    doc = _document()
    doc["snapshot_sha256"] = "a" * 64
    return doc


@pytest.mark.parametrize("name", ["reasoning_effort", "reasoningEffort"])
def test_http_alias_and_shape(name):
    body = _route_body(document(), **{name: "none"})
    assert DrawingPlanPlanRequest.model_validate(body).reasoning_effort == "none"
    service, seq = _route_service()
    store = _FakeDrawingPlanPromptStore(_plan(document()))
    client = _route_client(service, store)
    body["sequence_revision"] = seq.revision
    response = client.post('/api/v1/sequences/seq_drawing_plan/drawing-plan/plan', json=body)
    assert response.status_code == 201
    assert store.requests[0].reasoning_effort == "none"


@pytest.mark.parametrize("value", ["NoNe", "no", "toolonggg", "x1x", "none\n", 123, True])
def test_http_and_planner_reject_malformed(value):
    with pytest.raises(ValidationError):
        DrawingPlanPlanRequest.model_validate(_route_body(document(), reasoning_effort=value))
    with pytest.raises(ValidationError):
        _request(document(), reasoning_effort=value)


def test_planner_alias_and_extra_forbid():
    assert _request(document(), reasoningEffort="none").reasoning_effort == "none"
    with pytest.raises(ValidationError):
        DrawingPlanPlanRequest.model_validate(_route_body(document(), unrecognized="none"))


@pytest.mark.asyncio
async def test_initial_repair_identity_and_recovery():
    doc = document()
    store = _MalformedFirstStore(_plan(doc)); store.repair_plan = _plan(doc)
    req = _request(doc, reasoning_effort="none", max_cost_micros=10000)
    provider = PromptStoreDrawingPlanProvider(store, scope=_scope('reasoning'))
    result = await provider.plan_drawing_plan(req)
    assert result['validation']['valid'] and result['repair_attempted']
    assert [r.reasoning_effort for r in store.requests] == ['none', 'none']
    assert [r.max_cost_micros for r in store.requests] == [10000, 10000]
    for job in list(store.jobs.values()):
        resumed = await PromptStoreDrawingPlanProvider(store, scope=_scope('reasoning'), recovery_job_id=job.job_id).plan_drawing_plan(req)
        assert resumed['validation']['valid']
        for changed in (None, 'low'):
            with pytest.raises(DrawingPlanPlannerValidationError):
                await PromptStoreDrawingPlanProvider(store, scope=_scope('reasoning'), recovery_job_id=job.job_id).plan_drawing_plan(req.model_copy(update={'reasoning_effort': changed}))
    assert len(store.requests) == 2
    base = provider._digest_payload(req.model_copy(update={'reasoning_effort': None}), provider_id='llp_drawing_selected', model_id='model_drawing_selected')
    assert 'reasoning_effort' not in base
    assert base['max_cost_micros'] == 10000
    legacy = req.model_copy(update={'reasoning_effort': None, 'max_cost_micros': None})
    legacy_payload = provider._digest_payload(legacy, provider_id='llp_drawing_selected', model_id='model_drawing_selected')
    assert _planning_request_id(legacy_payload) == _expected_request_id(legacy, 'llp_drawing_selected', 'model_drawing_selected')
    none = provider._digest_payload(req, provider_id='llp_drawing_selected', model_id='model_drawing_selected')
    low = provider._digest_payload(req.model_copy(update={'reasoning_effort': 'low'}), provider_id='llp_drawing_selected', model_id='model_drawing_selected')
    assert len({_planning_request_id(base), _planning_request_id(none), _planning_request_id(low)}) == 3


@pytest.mark.asyncio
async def test_legacy_missing_reasoning_recovery():
    doc = document(); store = _FakeDrawingPlanPromptStore(_plan(doc)); req = _request(doc)
    result = await PromptStoreDrawingPlanProvider(store, scope=_scope('legacy-effort')).plan_drawing_plan(req)
    assert result['validation']['valid']
    job = next(iter(store.jobs.values()))
    old = job.request.model_dump(); old.pop('reasoning_effort')
    job.request = SimpleNamespace(**old)
    resumed = await PromptStoreDrawingPlanProvider(store, scope=_scope('legacy-effort'), recovery_job_id=job.job_id).plan_drawing_plan(req)
    assert resumed['validation']['valid'] and len(store.requests) == 1
    with pytest.raises(DrawingPlanPlannerValidationError):
        await PromptStoreDrawingPlanProvider(store, scope=_scope('legacy-effort'), recovery_job_id=job.job_id).plan_drawing_plan(req.model_copy(update={'reasoning_effort': 'none'}))


@pytest.mark.asyncio
@pytest.mark.parametrize('has_reasoning', [True, False])
async def test_catalog_reasoning_and_limit(has_reasoning):
    class Transport(OfflineTransport):
        async def get_json(self, url, **kwargs):
            data = await super().get_json(url, **kwargs)
            rows = data if isinstance(data, list) else data['data']
            for row in rows:
                row['tags'] = ['structured-output', 'json'] + (['reasoning'] if has_reasoning else [])
            return data
    transport = Transport(); provider = make_provider(transport); await provider.refresh_catalog()
    request = make_request().model_copy(update={'reasoning_effort': 'none'})
    await provider.generate(request, PromptAssetLoader().load('image', purpose='image_prompt'))
    assert transport.payloads[-1]['max_tokens'] == 4096
    if has_reasoning:
        assert transport.payloads[-1]['reasoning_effort'] == 'none'
    else:
        assert 'reasoning_effort' not in transport.payloads[-1]


@pytest.mark.asyncio
async def test_unsupported_provider_effort_no_post():
    transport = OfflineTransport(); provider = make_provider(transport); await provider.refresh_catalog()
    request = make_request().model_copy(update={'reasoning_effort': 'maximum'})
    with pytest.raises(ProviderUnavailable):
        await provider.generate(request, PromptAssetLoader().load('image', purpose='image_prompt'))
    assert not transport.payloads
