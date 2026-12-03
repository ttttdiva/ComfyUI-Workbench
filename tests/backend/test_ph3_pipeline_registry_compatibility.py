"""実InMemory Registryのscoped境界と既存fake/dev Pipelineを照合。"""
from types import SimpleNamespace as NS
import pytest
from generation_studio.domain import ScopeContext, MembershipRole, ScopeViolation
from generation_studio.workflow import InMemoryWorkflowRegistry, WorkflowRegistry
from generation_studio.ph3_image_workflows import ph3_image_workflow_definition
from generation_studio.pipeline import ensure_pipeline_workflow_versions_supported, UnsupportedPipelineImageModel, default_stage_contracts

scope=ScopeContext(principal_id='prn_pipeline123',session_id='ses_pipeline123',workspace_id='wsp_pipeline123',project_id='prj_pipeline123',role=MembershipRole.OWNER)

async def registered(registry,ph3=True):
 definition=ph3_image_workflow_definition().model_dump(mode='json')
 if not ph3:
  from generation_studio.workflow import WorkflowDefinitionInput
  definition=WorkflowDefinitionInput(name='合成非PH3',graph_template={'1':{'class_type':'SaveImage','inputs':{'images':['2',0],'filename_prefix':'codex_validation/synthetic'}},'2':{'class_type':'EmptyImage','inputs':{'width':8,'height':8,'batch_size':1}}}).model_dump(mode='json')
 return await registry.create_definition(scope,{'studio_definition':definition},idempotency_key='registry-compat-001')

@pytest.mark.asyncio
async def test_real_scoped_registry_rejects_ph3():
 registry=InMemoryWorkflowRegistry(); row=await registered(registry)
 with pytest.raises(UnsupportedPipelineImageModel):
  await ensure_pipeline_workflow_versions_supported(registry,scope,[row['workflow_version_id']])

@pytest.mark.asyncio
async def test_real_scoped_registry_keeps_non_ph3():
 registry=InMemoryWorkflowRegistry();row=await registered(registry,False)
 await ensure_pipeline_workflow_versions_supported(registry,scope,[row['workflow_version_id']])

@pytest.mark.asyncio
async def test_real_scoped_registry_denial_cannot_use_legacy_record():
 registry=InMemoryWorkflowRegistry(); row=await registered(registry)
 other=scope.model_copy(update={'project_id':'prj_foreign123'})
 registry.get=lambda *a,**kw: (_ for _ in ()).throw(AssertionError('legacy bypass'))
 with pytest.raises(ScopeViolation):
  await ensure_pipeline_workflow_versions_supported(registry,other,[row['workflow_version_id']])

@pytest.mark.asyncio
async def test_explicit_fake_default_versions_remain_available():
 registry=InMemoryWorkflowRegistry()
 await ensure_pipeline_workflow_versions_supported(registry,scope,[s.workflow_definition_version for s in default_stage_contracts()],allow_fake_builtins=True)

@pytest.mark.asyncio
async def test_production_default_versions_do_not_bypass_registry():
 with pytest.raises(ScopeViolation):
  await ensure_pipeline_workflow_versions_supported(InMemoryWorkflowRegistry(),scope,['wfv_fake_comp_0001'])

@pytest.mark.asyncio
async def test_fake_mode_cannot_bypass_arbitrary_missing_version():
 with pytest.raises(ScopeViolation):
  await ensure_pipeline_workflow_versions_supported(InMemoryWorkflowRegistry(),scope,['wfv_other123'],allow_fake_builtins=True)

@pytest.mark.asyncio
@pytest.mark.parametrize('fake_adapter',[True,False])
async def test_http_default_pipeline_exception_requires_server_fake_adapter(tmp_path,monkeypatch,fake_adapter):
 import httpx
 from apps.api import main as api
 from generation_studio.pipeline import InMemoryPipelineStore
 from generation_studio.comfy import FakeComfyAdapter,UnavailableComfyAdapter
 from generation_studio.queue import InMemoryRunQueue
 from generation_studio.storage import CasStorage
 store=InMemoryPipelineStore()
 plan=await store.create_pipeline(scope,{'pattern_version_id':'ptv_synthetic123'},idempotency_key='plan-compatibility-01')
 calls=[]
 async def create_run(*args,**kwargs):calls.append((args,kwargs));return {'accepted':True}
 monkeypatch.setattr(store,'create_run',create_run)
 monkeypatch.setattr(api,'_pipeline_run_payload',lambda row:row)
 app=api.create_app(queue=InMemoryRunQueue(),adapter=FakeComfyAdapter() if fake_adapter else UnavailableComfyAdapter(),scope=scope,storage=CasStorage(tmp_path/'cas'),pipeline_store=store,workflow_registry=InMemoryWorkflowRegistry())
 async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
  response=await client.post(f'/api/v1/pipelines/{plan.pipeline_id}/runs',json={'workspace_id':scope.workspace_id,'project_id':scope.project_id,'identity_source':{'source_type':'identity_version','source_id':'idv_synthetic123','mode':'keep'},'settings':{},'idempotency_key':'http-compatibility-01'})
 assert bool(calls) is fake_adapter,response.text
 if fake_adapter:
  assert response.status_code==202,response.text
  assert response.json()=={'accepted':True}
 else:assert response.status_code>=400,response.text
