import pytest
from generation_studio.drawing_plan_planner import (
    DrawingPlanPlannerValidationError,
    PromptStoreDrawingPlanProvider,
)
from generation_studio.llm import (
    DeepInfraProvider,
    ProviderUnavailable,
    _validate_request_cloud_policy,
)

from tests.backend.test_drawing_plan_planner import (
    _document,
    _FakeDrawingPlanPromptStore,
    _MalformedFirstStore,
    _plan,
    _request,
    _route_body,
    _route_client,
    _route_service,
    _scope,
)


class PolicyStore(_MalformedFirstStore):
    def __init__(self, plan, cap):
        super().__init__(plan)
        self.policy_capability = cap
    async def create_job(self, scope, request):
        _validate_request_cloud_policy(request, self.policy_capability)
        return await super().create_job(scope, request)

@pytest.mark.asyncio
async def test_cost_cap_initial_repair_and_recovery_identity():
    doc = _document()
    doc['snapshot_sha256'] = 'a' * 64
    store = PolicyStore(_plan(doc), DeepInfraProvider().capability)
    store.repair_plan = _plan(doc)
    req = _request(doc, external_egress_approved=True, max_cost_micros=10000)
    result = await PromptStoreDrawingPlanProvider(store, scope=_scope('cost')).plan_drawing_plan(req)
    assert result['validation']['valid'] and result['repair_attempted']
    assert len(store.requests) == 2
    assert [r.max_cost_micros for r in store.requests] == [10000,10000]
    for r in store.requests:
        assert r.external_egress_approved and r.provider_id == 'llp_drawing_selected' and r.model_id == 'model_drawing_selected' and r.timeout_ms == 120000
    for job in list(store.jobs.values()):
        resumed = await PromptStoreDrawingPlanProvider(store, scope=_scope('cost'), recovery_job_id=job.job_id).plan_drawing_plan(req)
        assert resumed['validation']['valid']
        for changed in (None, 9999, 10001):
            with pytest.raises(DrawingPlanPlannerValidationError):
                await PromptStoreDrawingPlanProvider(store, scope=_scope('cost'), recovery_job_id=job.job_id).plan_drawing_plan(req.model_copy(update={'max_cost_micros':changed}))
    assert len(store.requests) == 2

@pytest.mark.asyncio
async def test_absent_and_unsupported_cap_keep_provider_policy():
    doc = _document()
    store = PolicyStore(_plan(doc), DeepInfraProvider().capability)
    with pytest.raises(Exception) as e:
        await PromptStoreDrawingPlanProvider(store, scope=_scope('absent')).plan_drawing_plan(_request(doc, external_egress_approved=True))
    assert isinstance(e.value.__cause__, ProviderUnavailable) and 'budget' in str(e.value.__cause__)
    assert not store.requests
    no_budget = DeepInfraProvider().capability.model_copy(update={'supports_cost_budget': False})
    store = PolicyStore(_plan(doc), no_budget)
    with pytest.raises(Exception) as e:
        await PromptStoreDrawingPlanProvider(store, scope=_scope('unsupported')).plan_drawing_plan(_request(doc, external_egress_approved=True, max_cost_micros=1))
    assert isinstance(e.value.__cause__, ProviderUnavailable) and 'not supported' in str(e.value.__cause__)
    assert not store.requests
    store = PolicyStore(_plan(doc), DeepInfraProvider().capability)
    with pytest.raises(Exception) as e:
        await PromptStoreDrawingPlanProvider(store, scope=_scope('egress')).plan_drawing_plan(_request(doc, max_cost_micros=1))
    assert isinstance(e.value.__cause__, ProviderUnavailable) and 'egress' in str(e.value.__cause__)
    assert not store.requests

@pytest.mark.asyncio
async def test_absent_cap_preserves_legacy_request_and_key():
    doc = _document(); store = _FakeDrawingPlanPromptStore(_plan(doc))
    req = _request(doc)
    await PromptStoreDrawingPlanProvider(store, scope=_scope('legacy')).plan_drawing_plan(req)
    from tests.backend.test_drawing_plan_planner import _expected_request_id
    assert store.requests[0].max_cost_micros is None
    assert store.requests[0].idempotency_key == _expected_request_id(req, 'llp_drawing_selected', 'model_drawing_selected')

def test_http_propagates_and_rejects_bad_bounds():
    doc = _document(); service, seq = _route_service(); store = _FakeDrawingPlanPromptStore(_plan(doc)); client = _route_client(service, store)
    body = _route_body(doc, sequence_revision=seq.revision, external_egress_approved=True, max_cost_micros=10000)
    response = client.post('/api/v1/sequences/seq_drawing_plan/drawing-plan/plan', json=body)
    assert response.status_code == 201, response.text
    assert store.requests[0].max_cost_micros == 10000
    for value in (0,-1,1_000_000_001):
        bad = dict(body, max_cost_micros=value)
        assert client.post('/api/v1/sequences/seq_drawing_plan/drawing-plan/plan',json=bad).status_code == 422
