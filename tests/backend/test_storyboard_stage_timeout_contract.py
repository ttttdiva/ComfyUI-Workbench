"""Offline request construction checks; no provider/DB/GPU calls."""
from types import SimpleNamespace
import pytest
from generation_studio.storyboard_scenario_runtime import PromptStoreScenarioWriter, scenario_stage_key
from generation_studio.storyboard_planner import PromptStoreStoryboardProvider
from tests.backend.test_storyboard_planner import _proposal, _storyboard_scope
from tests.backend.test_storyboard_planner_json_repair import _MalformedFirstStore, _request


class CaptureProvider:
    def __init__(self, provider_id):
        self.provider_id = provider_id
        self.requests = []
        self.on_job_created = None
        self.overall_deadline = None
        self.recovery_job_id = None
        self.scope = None
        self.prompt_store = SimpleNamespace(get_job=self.get_job)
        self.saved = None

    def _select_provider(self, request):
        return self.provider_id, 'synthetic-model'

    async def _create_prompt_job(self, request):
        self.requests.append(request)
        return SimpleNamespace(request=request, status='succeeded')

    async def _complete_prompt_job(self, job):
        return job

    async def _load_completed_revision(self, job):
        return None, None, SimpleNamespace(positive='synthetic output')

    async def get_job(self, scope, job_id):
        return self.saved


async def no_candidates():
    return {}


@pytest.mark.asyncio
@pytest.mark.parametrize('stage', ['scenario_planning', 'scene_selecting'])
@pytest.mark.parametrize('provider_id,expected', [('grok_build_cli',300000),('synthetic-other',120000)])
async def test_scenario_stage_budget_is_provider_scoped(stage, provider_id, expected):
    provider=CaptureProvider(provider_id)
    writer=PromptStoreScenarioWriter(provider,candidates_loader=no_candidates)
    request=SimpleNamespace(planner_direction='synthetic',planner_provider_id=provider_id,
        planner_model_id='synthetic-model',planner_external_egress_approved=False)
    result=await writer.complete(stage=stage,prompt='synthetic',idempotency_key='synthetic-stage',
        request=request,sequence_id='seq_synthetic',scene_count=2)
    assert result=='synthetic output'
    assert len(provider.requests)==1
    sent=provider.requests[0]
    assert sent.timeout_ms==expected
    assert sent.external_egress_approved is False
    assert sent.idempotency_key=='synthetic-stage'


@pytest.mark.asyncio
async def test_resume_reuses_old_request_without_rewriting_its_timeout():
    provider=CaptureProvider('grok_build_cli')
    key=scenario_stage_key('synthetic-op','scene_selecting','original synthetic')
    provider.saved=SimpleNamespace(status='succeeded',request=SimpleNamespace(idempotency_key=key,timeout_ms=120000))
    writer=PromptStoreScenarioWriter(provider,candidates_loader=no_candidates)
    request=SimpleNamespace(planner_direction='synthetic')
    await writer.complete(stage='scene_selecting',prompt='',idempotency_key='unused',request=request,
        sequence_id='seq_synthetic',scene_count=2,job_id='existing',operation_idempotency_key='synthetic-op')
    assert provider.requests==[]
    assert provider.saved.request.timeout_ms==120000


@pytest.mark.asyncio
@pytest.mark.parametrize('grok', [True,False])
async def test_one_scene_repair_uses_same_provider_budget_as_initial_plan(grok):
    proposal=_proposal('seq_stage_timeout',1,count=3,proposal_id='sbp_stage_timeout')
    store=_MalformedFirstStore(proposal)
    store.repair_scene_count=3
    request=_request(proposal)
    if grok:
        store.providers=SimpleNamespace(capabilities=lambda:(SimpleNamespace(
            provider_id='grok_build_cli',model_id='grok_build_cli_default',
            public_provider_id='llp_grok_build_cli',public_model_id='lmd_grok_build_cli_default',
            provider_kind='cli',enabled=True),))
        request=request.model_copy(update={'provider_id':'llp_grok_build_cli',
            'model_id':'lmd_grok_build_cli_default','external_egress_approved':True})
    await PromptStoreStoryboardProvider(store,scope=_storyboard_scope('stage-timeout')).plan_scenes(request)
    assert len(store.requests)==2
    assert [r.timeout_ms for r in store.requests]==[300000 if grok else 120000]*2
    assert store.requests[1].idempotency_key==store.requests[0].idempotency_key+'-scene-repair'
