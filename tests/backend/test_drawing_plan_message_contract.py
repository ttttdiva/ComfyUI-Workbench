import asyncio
import hashlib
import json

import pytest
from generation_studio import drawing_plan_planner as dp
from generation_studio import storyboard_prompt_contract as contract
from generation_studio.llm import (
    OpenAICompatibleProvider,
    PromptAssetLoader,
    PromptCompiler,
    PromptRequest,
)

from tests.backend.test_drawing_plan_planner import (
    _document,
    _expected_request_id,
    _MalformedFirstStore,
    _plan,
    _request,
    _scope,
)

PHRASE='Create a drawing plan as a JSON object'
EXPECTED={'image':'c7e6f093840c7a951d33a8c173ebb862097ce53530276f0787f0ea590be9bc23','storyboard_plan':'c490aa76257d120e1f8355068a52abb06f918a29fe2baaf2f17e24e0b0b3a9d1','storyboard_stage':'170d111b6cd89cb69776c5b01921b767f1f47d7e718cad073fcb63a670fc1125','canvas':'a109016ccd9a86635bd09fc21420f9e44152a32182b545217e94f512d4aa03a2'}

def compile_text(text,purpose='image_prompt'):
    req=PromptRequest(media='image',purpose='image_prompt',request=text,provider_id='fake',model_id='fake-v1',idempotency_key='drawing-contract-baseline-01')
    compiled=PromptCompiler.compile(req,PromptAssetLoader().load('image',purpose='image_prompt'))
    return compiled.model_copy(update={'purpose':purpose}) if purpose!='image_prompt' else compiled

def digest(compiled):
    data=json.dumps(OpenAICompatibleProvider._messages(compiled),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
    return hashlib.sha256(data).hexdigest()

@pytest.fixture(scope='module')
def actual_requests():
    async def capture():
        doc=_document();doc['snapshot_sha256']='a'*64
        req=_request(doc);store=_MalformedFirstStore(_plan(doc));store.repair_plan=_plan(doc)
        result=await dp.PromptStoreDrawingPlanProvider(store,scope=_scope('contract-candidate')).plan_drawing_plan(req)
        assert result['validation']['valid'] and result['repair_attempted'] and len(store.requests)==2
        assert store.requests[0].idempotency_key==_expected_request_id(req,'llp_drawing_selected','model_drawing_selected')
        return store.requests
    return asyncio.run(capture())

@pytest.mark.parametrize('index',[0,1])
def test_real_planner_initial_repair_contract(actual_requests,index):
    request=actual_requests[index]
    assert request.request.startswith(PHRASE+'.') and request.media=='image' and request.purpose=='image_prompt'
    compiled=PromptCompiler.compile(request,PromptAssetLoader().load('image',purpose='image_prompt'))
    messages=OpenAICompatibleProvider._messages(compiled)
    roles=[m['role'] for m in messages]
    assert roles==['system','user']
    system_contract_present='positive value must be a drawing_plan.v1 JSON object' in messages[0]['content']
    no_image_tags='not an image-tag prompt' in messages[0]['content']
    no_notes_diversion='Do not put the plan in notes or suggestions' in messages[0]['content']
    assert system_contract_present and no_image_tags and no_notes_diversion
    assert {'positive','negative','notes','suggestions'}.issubset(set(compiled.output_format.get('required',[])))

@pytest.mark.parametrize('marker',[contract.STORYBOARD_PLAN_REQUEST_PHRASE,contract.STORYBOARD_STAGE_REQUEST_MARKER])
def test_drawing_plan_embedded_storyboard_marker_never_selects_storyboard(actual_requests,marker):
    request=actual_requests[0].model_copy(update={'request':actual_requests[0].request+'\n'+marker})
    compiled=PromptCompiler.compile(request,PromptAssetLoader().load('image',purpose='image_prompt'))
    messages=OpenAICompatibleProvider._messages(compiled)
    assert [m['role'] for m in messages]==['system','user']
    syscontent=messages[0]['content']
    drawing='positive value must be a drawing_plan.v1 JSON object' in syscontent
    no_scenes='Do not leave scenes empty' not in syscontent
    no_story_stage='requested stage JSON object itself' not in syscontent
    assert drawing and no_scenes and no_story_stage

@pytest.mark.parametrize('text',['prefix '+PHRASE+'. synthetic','quoted "'+PHRASE+'." synthetic'])
def test_phrase_not_at_start_is_ordinary(text):
    messages=OpenAICompatibleProvider._messages(compile_text(text))
    assert any(m['role']=='assistant' for m in messages)
    special='positive value must be a drawing_plan.v1 JSON object' in messages[0]['content']
    assert not special

def test_purpose_mismatch_does_not_trigger():
    messages=OpenAICompatibleProvider._messages(compile_text(PHRASE+'. synthetic',purpose='improve_prompt'))
    assert any(m['role']=='assistant' for m in messages)
    special='positive value must be a drawing_plan.v1 JSON object' in messages[0]['content']
    assert not special

def test_phrase_middle_with_storyboard_marker_remains_storyboard():
    text='synthetic '+PHRASE+'. '+contract.STORYBOARD_STAGE_REQUEST_MARKER
    messages=OpenAICompatibleProvider._messages(compile_text(text))
    stage_contract='requested stage JSON object itself' in messages[0]['content']
    drawing_contract='positive value must be a drawing_plan.v1 JSON object' in messages[0]['content']
    assert stage_contract and not drawing_contract


def test_explicit_purpose_override_does_not_trigger():
    messages=OpenAICompatibleProvider._messages(compile_text(PHRASE+'. synthetic'),purpose='improve_prompt')
    assert any(m['role']=='assistant' for m in messages)
    special='positive value must be a drawing_plan.v1 JSON object' in messages[0]['content']
    assert not special


def test_shared_constant_and_public_export():
    assert getattr(contract,'DRAWING_PLAN_REQUEST_PHRASE',None)==PHRASE
    assert dp.DRAWING_PLAN_REQUEST_PHRASE==PHRASE and 'DRAWING_PLAN_REQUEST_PHRASE' in dp.__all__

@pytest.mark.parametrize(('name','text','purpose'),[('image','synthetic ordinary image','image_prompt'),('storyboard_plan',contract.STORYBOARD_PLAN_REQUEST_PHRASE+'. synthetic','image_prompt'),('storyboard_stage',contract.STORYBOARD_STAGE_REQUEST_MARKER+' (scenario). synthetic','image_prompt'),('canvas','synthetic canvas','canvas_plan')])
def test_unrelated_messages_byte_identical(name,text,purpose):
    assert digest(compile_text(text,purpose))==EXPECTED[name]
