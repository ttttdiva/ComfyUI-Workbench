"""定期素材待ちを可視化し、同operationだけを安全に再開する。"""
from datetime import UTC, datetime, timedelta

import pytest
from generation_studio.storyboard_automation import StoryboardAutomationService
from tests.backend.test_storyboard_automation import _service


async def _due(service, sid, automation):
    state = await automation.configure_schedule(sid, operation_idempotency_key='scheduled-material-wait-test', enabled=True, interval_seconds=60)
    state['schedule']['next_due_at'] = (datetime.now(UTC)-timedelta(minutes=1)).isoformat()
    await automation._persist(sid, state)
    return await automation.claim_schedule_due(sid)


def _age(service, sid):
    snap=service.get(sid)
    provenance=dict(snap.provenance)
    state=dict(provenance['storyboard_automation'])
    state['updated_at']=(datetime.now(UTC)-timedelta(seconds=91)).isoformat()
    provenance['storyboard_automation']=state
    service.update(sid, {'revision':snap.revision,'provenance':provenance})


@pytest.mark.asyncio
async def test_missing_selector_exposes_wait_and_does_not_generate():
    service,sid=_service()
    automation=StoryboardAutomationService(service,postprocessor=None)
    claimed=await _due(service,sid,automation)
    state=await automation.start_scheduled(claimed)
    assert state['stage']=='waiting_dependency'
    assert state['dependency']=='material_selector'
    assert state['schedule']['run_number']==1
    assert not state['schedule'].get('child_sequence_id')
    assert len(service.get(sid).items[0].runs)==0
    assert await automation.claim_schedule_due(sid) is None


@pytest.mark.asyncio
@pytest.mark.parametrize('result',[None,{}, {'material_selection':None}])
async def test_invalid_selector_result_waits_without_stale_material_reuse(result):
    service,sid=_service()
    async def select(**kw): return result
    automation=StoryboardAutomationService(service,postprocessor=None,material_selector=select)
    claimed=await _due(service,sid,automation)
    state=await automation.start_scheduled(claimed)
    assert state['stage']=='waiting_dependency' and state['dependency']=='material_selector'
    assert not state['schedule'].get('child_sequence_id')
    assert len(service.get(sid).items[0].runs)==0


@pytest.mark.asyncio
async def test_recovered_selector_resumes_same_dispatch_and_clears_wait():
    service,sid=_service()
    async def compile(*,sequence,**kw):
        return {'items':[{'item_id':i.item_id,'visual_prompt':i.visual_prompt,'negative_prompt':i.negative_prompt} for i in sequence.items]}
    automation=StoryboardAutomationService(service,postprocessor=None,prompt_compiler=compile)
    claimed=await _due(service,sid,automation)
    old_key=claimed['schedule']['next_operation_idempotency_key']
    await automation.start_scheduled(claimed)
    calls=[]
    async def select(**kw):
        calls.append(kw['operation_idempotency_key'])
        return {'material_selection':{r:{'candidate_id':'cmp_'+r,'label':r,'revision':1} for r in ['location','character','outfit','emotion']},'material_selection_seed':55,'material_selection_provenance':{'selection_seed':55}}
    automation.material_selector=select
    assert (await automation.resume(sid))['stage']=='waiting_dependency'
    assert not calls
    _age(service,sid)
    state=await automation.resume(sid)
    assert state['stage']=='scheduled'
    assert state['schedule']['run_number']==1
    assert state['schedule']['next_operation_idempotency_key']==old_key
    assert calls==[old_key]
    assert 'dependency' not in state and 'last_error' not in state
    child=await automation.get(state['schedule']['child_sequence_id'])
    assert child['stage']=='completed'
    assert (await automation.resume(sid))['schedule']['child_sequence_id']==child['sequence_id']
    assert calls==[old_key]


@pytest.mark.asyncio
async def test_other_dependency_and_live_dispatch_remain_fenced():
    service,sid=_service()
    automation=StoryboardAutomationService(service,postprocessor=None)
    claimed=await _due(service,sid,automation)
    assert await automation.claim_schedule_due(sid) is None
    claimed['stage']='waiting_dependency';claimed['dependency']='prompt_compiler'
    await automation._persist(sid,claimed,expected_claim=claimed['claim_id'])
    _age(service,sid)
    assert await automation.claim_schedule_due(sid) is None
