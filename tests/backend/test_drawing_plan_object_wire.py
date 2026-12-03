import asyncio
import copy
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.llm import (
 OpenAICompatibleProvider,
 PromptAssetLoader,
 PromptCompiler,
)

from apps.api.drawing_plan_planning_routes import create_drawing_plan_planning_router
from apps.api.drawing_plan_routes import create_drawing_plan_router
from tests.backend.test_drawing_plan_planner import (
 _auth_scope,
 _document,
 _FakeDrawingPlanPromptStore,
 _plan,
 _request,
 _route_body,
 _route_service,
 _scope,
)


@pytest.fixture(scope='module')
def specimen():
 async def capture():
  doc=_document();store=_FakeDrawingPlanPromptStore(_plan(doc));req=_request(doc)
  result=await __import__('generation_studio.drawing_plan_planner',fromlist=['PromptStoreDrawingPlanProvider']).PromptStoreDrawingPlanProvider(store,scope=_scope('wire')).plan_drawing_plan(req)
  assert result['validation']['valid'] and len(store.requests)==1
  return doc,store.requests[0]
 return asyncio.run(capture())

def wire_plan(doc):
 value=copy.deepcopy(_plan(doc));value.pop('source_document',None)
 return value

def envelope(value):return {'positive':value,'negative':'synthetic','notes':['synthetic'],'suggestions':['synthetic']}

def typed(req,value):return OpenAICompatibleProvider._typed_output(req,envelope(value))

def compiled(req):return PromptCompiler.compile(req,PromptAssetLoader().load('image',purpose='image_prompt'))

def test_drawing_wire_schema_and_messages(specimen):
 _doc,req=specimen;c=compiled(req);payload=OpenAICompatibleProvider._payload(req,c)
 schema=payload['response_format']['json_schema']['schema'];assert schema['properties']['positive']['type']=='object'
 assert schema['properties']['positive']['additionalProperties'] is False
 assert 'source_document' not in schema['properties']['positive']['properties']
 messages=OpenAICompatibleProvider._messages(c)
 contract=messages[0]['content'];user=messages[-1]['content']
 assert 'positive value must be a drawing_plan.v1 JSON object' in contract
 assert "output's positive string;" not in user
 assert [m['role'] for m in messages]==['system','user']

def test_object_serialized_to_legacy_positive(specimen):
 doc,req=specimen;plan=wire_plan(doc);out=typed(req,plan)
 assert type(out.positive) is str and json.loads(out.positive)==plan and out.structured_content is None

def test_legacy_string_unchanged(specimen):
 doc,req=specimen;value=json.dumps(wire_plan(doc),ensure_ascii=False)
 assert typed(req,value).positive==value

def test_unicode_quotes_backslash_newline_roundtrip(specimen):
 doc,req=specimen;plan=wire_plan(doc);special='語 “内” \\ slash\n改行'
 plan['pages'][0]['panels'][0]['dialogues'][0]['text']=special
 out=typed(req,plan);assert json.loads(out.positive)['pages'][0]['panels'][0]['dialogues'][0]['text']==special

@pytest.mark.parametrize('field', ['source_document','revision','sha256','updated_at','saved_at'])
def test_wire_rejects_unknown_and_server_fields(specimen,field):
 doc,req=specimen;plan=wire_plan(doc);plan[field]={}
 with pytest.raises(ValueError):typed(req,plan)

def test_nonmatching_prefix_purpose_no_object_conversion(specimen):
 doc,req=specimen;plan=wire_plan(doc)
 for other in (req.model_copy(update={'request':'prefix '+req.request}),req.model_copy(update={'purpose':'improve_prompt'})):
  with pytest.raises(ValueError):typed(other,plan)

def test_valid_object_route_save_and_invalid_domain_rejected(specimen):
 doc,_req=specimen
 class ObjectStore(_FakeDrawingPlanPromptStore):
  def __init__(self,value):super().__init__(_plan(doc));self.value=value
  def succeed(self,job):
   result=super().succeed(job);draft=self.drafts[job.draft_id]
   draft.revisions[0].output=typed(job.request,self.value)
   return result
 service,seq=_route_service();store=ObjectStore(wire_plan(doc));app=FastAPI()
 app.include_router(create_drawing_plan_planning_router(service,auth_dependency=_auth_scope,prompt_store=store));app.include_router(create_drawing_plan_router(service,auth_dependency=_auth_scope))
 base='/api/v1/sequences/seq_drawing_plan/drawing-plan';body=_route_body(doc,sequence_revision=seq.revision)
 with TestClient(app) as client:
  response=client.post(base+'/plan',json=body);assert response.status_code==201
  proposal=response.json();validated=client.post(base+'/validate',json={'plan':proposal['plan']});assert validated.status_code==200 and validated.json()['valid']
  saved=client.put(base,json={'sequence_revision':proposal['sequence_revision'],'plan':proposal['plan']});assert saved.status_code==200
  read=client.get(base);assert read.status_code==200 and read.json()['plan_sha256']==saved.json()['plan_sha256']
 bad=wire_plan(doc);bad['pages'][0]['panels'][0]['dialogues'][0]['text']='synthetic mismatch'
 from generation_studio.drawing_plan_planner import (
  DrawingPlanPlannerValidationError,
  PromptStoreDrawingPlanProvider,
 )
 store=ObjectStore(bad)
 with pytest.raises(DrawingPlanPlannerValidationError):asyncio.run(PromptStoreDrawingPlanProvider(store,scope=_scope('wire-invalid')).plan_drawing_plan(_request(doc)))

def test_embedded_marker_and_other_purpose_keep_old_schema(specimen):
 _,req=specimen;c=compiled(req)
 ordinary=req.model_copy(update={'request':'prefix '+req.request});schema=OpenAICompatibleProvider._payload(ordinary,c)['response_format']['json_schema']['schema']
 assert schema['properties']['positive']['type']=='string'

def test_source_dialogue_unicode_and_escapes_formally_preserved(specimen):
 from unittest.mock import patch

 from generation_studio.drawing_plan import validate_drawing_plan
 from generation_studio.drawing_plan_planner import PromptStoreDrawingPlanProvider

 import tests.backend.test_drawing_plan_planner as fixture
 original=fixture.U1_TEXT
 special=''.join(map(chr,(0x96EA,0x201C,0x8A9E,0x201D,0x5C,0x0A,0x7532,0x4E59,0x4E19,0x4E01,0x620A,0x5DF1,0x5E9A)))
 codepoints=tuple(map(ord,special))
 assert any(c>127 for c in codepoints) and 0x201C in codepoints and 0x201D in codepoints and 0x5C in codepoints and 0x0A in codepoints
 assert len(special)==len(original)==13
 assert fixture.TEXT_A.count(original)==1
 new_text=fixture.TEXT_A.replace(original,special,1)
 with patch.object(fixture,'TEXT_A',new_text),patch.object(fixture,'U1_TEXT',special):
  doc=fixture._document();request=fixture._request(doc);plan=fixture._plan(doc)
  plan['pages'][0]['panels'][0]['dialogues'][0]['text']=special[:5]
  plan['pages'][0]['panels'][0]['dialogues'][1]['text']=special[5:]
  wire=copy.deepcopy(plan);wire.pop('source_document',None)
  typed_request=specimen[1];out=typed(typed_request,wire);restored=json.loads(out.positive)
  dialogs=restored['pages'][0]['panels'][0]['dialogues']
  assert dialogs[0]['text']+dialogs[1]['text']==special
  service=PromptStoreDrawingPlanProvider(fixture._FakeDrawingPlanPromptStore(plan),scope=fixture._scope('wire-unicode'))
  normalized,issues,_,_=service._normalize_plan(request,restored,plan_id='dp_fixture',document=doc)
  assert not issues and validate_drawing_plan(normalized)['valid']


@pytest.mark.asyncio
async def test_deepinfra_projection_preserves_wire_schema_and_limit(specimen):
 from tests.llm.test_deepinfra_offline_acceptance import (
  OfflineTransport,
  make_provider,
  make_request,
 )
 _,planner_request=specimen;transport=OfflineTransport();provider=make_provider(transport);await provider.refresh_catalog()
 request=make_request().model_copy(update={'request':planner_request.request,'reasoning_effort':'none'})
 payload=provider._payload(request,compiled(request));payload=provider._server_owned_payload(request,payload)
 assert payload['response_format']['json_schema']['schema']['properties']['positive']['type']=='object'
 assert payload['max_tokens']==4096 and payload['reasoning_effort']=='none' and not transport.payloads


@pytest.mark.asyncio
async def test_deepinfra_fake_generate_object_wire(specimen):
 from tests.llm.test_deepinfra_offline_acceptance import (
  OfflineTransport,
  make_provider,
  make_request,
 )
 doc,planner_request=specimen;plan=wire_plan(doc)
 content=json.dumps(envelope(plan),ensure_ascii=False)
 transport=OfflineTransport(post_result=(200,{'choices':[{'message':{'content':content},'finish_reason':'stop'}]}))
 provider=make_provider(transport);await provider.refresh_catalog()
 request=make_request().model_copy(update={'request':planner_request.request,'reasoning_effort':'none'})
 output=await provider.generate(request,PromptAssetLoader().load('image',purpose='image_prompt'))
 assert json.loads(output.positive)==plan and len(transport.payloads)==1
 sent=transport.payloads[0]
 assert sent['response_format']['json_schema']['schema']['properties']['positive']['type']=='object'
 assert sent['reasoning_effort']=='none' and sent['max_tokens']==4096


def test_bounded_object_fail_closed(specimen):
 doc,req=specimen
 for case in ('wrong_type','extra_nested','oversize','bool_integer','invalid_unicode','many_keys','aggregate_text'):
  plan=wire_plan(doc)
  if case=='wrong_type':plan['pages']='bad'
  elif case=='extra_nested':plan['pages'][0]['unknown']='bad'
  elif case=='oversize':plan['title']='x'*16001
  elif case=='invalid_unicode':plan['title']=chr(0xd800)
  elif case=='many_keys':plan.update({str(i):i for i in range(1000)})
  elif case=='aggregate_text':plan['title']='x'*10000;plan['pages'][0]['layout']='y'*10000
  else:plan['pages'][0]['ordinal']=True
  with pytest.raises(ValueError):typed(req,plan)


@pytest.mark.parametrize('field', ['structured_content','material_receipts','reference_plan'])
def test_outer_object_rejects_extra_fields(specimen,field):
 doc,req=specimen;body=envelope(wire_plan(doc));body[field]=[]
 with pytest.raises(ValueError):OpenAICompatibleProvider._typed_output(req,body)


def test_message_projection_preserves_request_digest(specimen):
 from generation_studio.llm import prompt_request_digest
 _,req=specimen;before=req.request;digest_before=prompt_request_digest(req);c=compiled(req)
 OpenAICompatibleProvider._messages(c)
 assert req.request==before and c.user_request==before and prompt_request_digest(req)==digest_before


def test_only_instruction_header_is_rewritten(specimen):
 _,req=specimen
 sentinel="output's positive string;"
 request=req.model_copy(update={'request':req.request+'\n'+sentinel})
 c=compiled(request);messages=OpenAICompatibleProvider._messages(c)
 assert sentinel in messages[-1]['content'] and c.user_request.endswith(sentinel)
