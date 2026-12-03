"""P-H3旧三段Pipelineを永続変更・provider操作前に明示拒否する。"""
from types import SimpleNamespace as NS
import pytest
import httpx
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from apps.api import main as api
from generation_studio.pipeline import ensure_pipeline_image_binding_supported,ensure_pipeline_image_settings_supported,UnsupportedPipelineImageModel
from generation_studio.pipeline_executor import PipelineExecutor
from generation_studio.domain import ScopeContext,MembershipRole
from generation_studio.ph3_image_profiles import PH3_IMAGE_SELECTION_ID,PH3_IMAGE_MODEL_ID

scope=ScopeContext(principal_id='prn_pipeline123',session_id='ses_pipeline123',workspace_id='wsp_pipeline123',project_id='prj_pipeline123',role=MembershipRole.OWNER)

def binding():
    return {'workflow_definition_id':'wfd_opaque123','image_selection':{'image_model_selection_id':PH3_IMAGE_SELECTION_ID,'model_id':PH3_IMAGE_MODEL_ID}}

@pytest.mark.parametrize('identity',['selection','model'])
def test_opaque_definition_is_rejected_by_server_model_identity(identity):
    value=binding()
    value['image_selection'].pop('model_id' if identity=='selection' else 'image_model_selection_id')
    with pytest.raises(UnsupportedPipelineImageModel):ensure_pipeline_image_binding_supported(value)

@pytest.mark.parametrize('key',['image_execution_binding','execution_binding','render_profile_image_binding'])
def test_all_restored_aliases_reject(key):
    with pytest.raises(UnsupportedPipelineImageModel):ensure_pipeline_image_settings_supported({key:binding()})

def test_other_models_are_unchanged():
    ensure_pipeline_image_binding_supported({'workflow_definition_id':'wfd_other123','image_selection':{'model_id':'imd_other123'}})
    ensure_pipeline_image_settings_supported({'prompt':'synthetic geometry','seed':3})

class Store:
    def __init__(self,settings=None):self.mutations=[];self.settings=settings if settings is not None else {'image_execution_binding':binding()}
    async def get_run(self,current_scope,rid):
        assert current_scope == scope
        return NS(settings=self.settings,stage_runs=(),seed=1)
    async def create_run(self,*args,**kwargs):self.mutations.append('create');return {'created':True}
    async def rerun_from_stage(self,*args,**kwargs):self.mutations.append('rerun');return {'rerun':True}
    async def retry_run(self,*args,**kwargs):self.mutations.append('retry');return {'retried':True}

def make_app(tmp_path, store):
    app = api.create_app(queue=InMemoryRunQueue(), adapter=FakeComfyAdapter(),
        storage=CasStorage(tmp_path/'cas'), scope=scope, pipeline_store=store)
    class Core:
        async def list_render_profiles(self,current_scope):
            assert current_scope == scope
            return [NS(profile_id='rpf_pipeline123',image_execution_binding=binding(),enabled=True,verification='verified')]
    app.state.studio.core_store = Core()
    return app


@pytest.mark.asyncio
@pytest.mark.parametrize('operation',['create','rerun','retry'])
async def test_api_rejects_before_enqueue_or_revision_mutation(operation,tmp_path):
    store=Store()
    app=make_app(tmp_path,store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
        if operation=='create':
            response=await client.post('/api/v1/pipelines/pip_pipeline123/runs',json={
                'workspace_id':scope.workspace_id,'project_id':scope.project_id,
                'identity_source':{'source_type':'identity_version','source_id':'idv_pipeline123','mode':'keep'},
                'render_profile_id':'rpf_pipeline123','idempotency_key':'synthetic-create01'})
        elif operation=='rerun':
            response=await client.post('/api/v1/pipeline-runs/pir_pipeline123/rerun',json={
                'from_stage':1,'expected_stage_checksums':{'1':'a'*64},'idempotency_key':'synthetic-rerun01'})
        else:response=await client.post('/api/v1/pipeline-runs/pir_pipeline123/retry')
    assert response.status_code==422,response.text
    assert response.json()['error']['code']=='unsupported_pipeline_model'
    assert 'P-H3-Image' in response.json()['error']['message']
    assert response.json()['error']['details']['action']=='use_image_generation'
    assert store.mutations==[]


@pytest.mark.asyncio
async def test_non_ph3_retry_proceeds_without_behavior_change(monkeypatch,tmp_path):
    store=Store({'seed':3})
    monkeypatch.setattr(api,'_pipeline_run_payload',lambda value:value)
    app=make_app(tmp_path,store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
        response=await client.post('/api/v1/pipeline-runs/pir_pipeline123/retry')
    assert response.status_code==202,response.text
    assert response.json()=={'retried':True}
    assert store.mutations==['retry']


@pytest.mark.asyncio
@pytest.mark.parametrize('location',['settings','manifest'])
async def test_restored_worker_rejects_before_compile_upload_submit(location):
    from generation_studio.domain import ImageExecutionBinding, ImageExecutionSelection
    from generation_studio.ph3_image_profiles import PH3_IMAGE_ENGINE_ID, PH3_IMAGE_FAMILY_ID
    selected = ImageExecutionSelection(image_model_selection_id=PH3_IMAGE_SELECTION_ID,
        engine_id=PH3_IMAGE_ENGINE_ID, family_id=PH3_IMAGE_FAMILY_ID, model_id=PH3_IMAGE_MODEL_ID)
    value = ImageExecutionBinding(image_selection=selected, image_model_descriptor_id=PH3_IMAGE_MODEL_ID,
        provider_model_id='p-h3-image/model.safetensors', workflow_definition_id='wfd_opaque123',
        workflow_version_id='wfv_opaque123', workflow_definition_hash='a'*64,
        compiled_graph_hash='b'*64, compiler_version='studio-compiler/1')
    calls=[]
    class Worker:
        _image_execution_binding=staticmethod(PipelineExecutor._image_execution_binding)
        def _output_kind(self,*args):calls.append('compile');raise AssertionError('must reject before compile')
    run=NS(workspace_id=scope.workspace_id,project_id=scope.project_id,pipeline_run_id='pir_pipeline123',
        settings={'image_execution_binding':value.model_dump(mode='json')} if location=='settings' else {})
    stage=NS(pipeline_run_id=run.pipeline_run_id,status='claimed',
        manifest=NS(execution_manifest=NS(provenance={'image_execution_binding':value.model_dump(mode='json')})) if location=='manifest' else None)
    with pytest.raises(UnsupportedPipelineImageModel):
        await PipelineExecutor.execute_stage(Worker(),scope,run,stage)
    assert calls==[]


@pytest.mark.asyncio
@pytest.mark.parametrize('path,code',[('/api/v1/pipeline-runs/pir_pipeline123/cancel','unsupported_pipeline_model'),('/api/v1/pipelines/pip_other123/runs','untrusted_code')])
async def test_pipeline_error_allowlist_does_not_expose_other_routes_or_codes(tmp_path,path,code):
    from fastapi import HTTPException
    app=make_app(tmp_path,Store())
    @app.get(path)
    async def error_fixture():
        raise HTTPException(422,detail={'code':code,'message':'private value must not escape','action':'private action'})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
        response=await client.get(path)
    assert response.status_code==422
    assert response.json()['error']['code']=='invalid_request'
    assert 'private' not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize('operation',['rerun','retry'])
@pytest.mark.parametrize('alias',['image_execution_binding','execution_binding','render_profile_image_binding'])
async def test_manifest_only_legacy_run_rejects_before_mutation(tmp_path,operation,alias):
    class LegacyStore(Store):
        async def get_run(self,current_scope,rid):
            assert current_scope==scope
            return NS(settings={},stage_runs=(NS(manifest=NS(execution_manifest=NS(provenance={alias:binding()}))),),seed=1)
    store=LegacyStore({})
    app=make_app(tmp_path,store)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
        if operation=='rerun':
            response=await client.post('/api/v1/pipeline-runs/pir_pipeline123/rerun',json={'from_stage':1,'expected_stage_checksums':{'1':'a'*64},'idempotency_key':'manifest-rerun01'})
        else:response=await client.post('/api/v1/pipeline-runs/pir_pipeline123/retry')
    assert response.status_code==422,response.text
    assert response.json()['error']['code']=='unsupported_pipeline_model'
    assert store.mutations==[]


def ph3_registry():
    from generation_studio.workflow import WorkflowRegistry
    from generation_studio.ph3_image_workflows import ph3_image_workflow_definition
    registry=WorkflowRegistry()
    record=registry.register(ph3_image_workflow_definition())
    return registry,record


@pytest.mark.asyncio
@pytest.mark.parametrize('operation',['create','rerun','retry'])
async def test_workflow_only_legacy_ph3_rejected_before_mutation(tmp_path,operation):
    registry,record=ph3_registry()
    contract=NS(workflow_definition_version=record.version_id)
    class WorkflowOnlyStore(Store):
        async def get_pipeline(self,current_scope,pid):
            assert current_scope==scope
            return NS(stage_contracts=(contract,)*3)
        async def get_run(self,current_scope,rid):
            assert current_scope==scope
            return NS(settings={},stage_runs=(NS(contract=contract,manifest=None),),seed=1)
    store=WorkflowOnlyStore({})
    app=make_app(tmp_path,store);app.state.studio.workflow_registry=registry
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
        if operation=='create':
            response=await client.post('/api/v1/pipelines/pip_pipeline123/runs',json={'workspace_id':scope.workspace_id,'project_id':scope.project_id,'identity_source':{'source_type':'identity_version','source_id':'idv_pipeline123','mode':'keep'},'idempotency_key':'workflow-create01'})
        elif operation=='rerun':
            response=await client.post('/api/v1/pipeline-runs/pir_pipeline123/rerun',json={'from_stage':1,'expected_stage_checksums':{'1':'a'*64},'idempotency_key':'workflow-rerun01'})
        else:response=await client.post('/api/v1/pipeline-runs/pir_pipeline123/retry')
    assert response.status_code==422,response.text
    assert response.json()['error']['code']=='unsupported_pipeline_model'
    assert store.mutations==[]


@pytest.mark.asyncio
async def test_workflow_only_worker_never_reaches_compile():
    _,record=ph3_registry()
    class Worker:
        def _image_execution_binding(self,*args):return None
        def _output_kind(self,*args):return 'image'
        async def _workflow(self,version,*,scope):return record
        async def _compile(self,*args,**kwargs):raise AssertionError('must reject before compile')
    run=NS(workspace_id=scope.workspace_id,project_id=scope.project_id,pipeline_run_id='prun_pipeline123')
    stage=NS(pipeline_run_id=run.pipeline_run_id,status='claimed',contract=NS(workflow_definition_version=record.version_id))
    with pytest.raises(UnsupportedPipelineImageModel):await PipelineExecutor.execute_stage(Worker(),scope,run,stage)


@pytest.mark.asyncio
async def test_scoped_workflow_denial_never_falls_back_to_unscoped_get():
    from generation_studio.pipeline import ensure_pipeline_workflow_versions_supported
    from generation_studio.domain import ScopeViolation
    class Registry:
        async def get_version(self,current_scope,version):raise ScopeViolation('unavailable')
        def get(self,*args):raise AssertionError('unscoped fallback prohibited')
    with pytest.raises(ScopeViolation):await ensure_pipeline_workflow_versions_supported(Registry(),scope,['wfv_scoped123'])


@pytest.mark.asyncio
async def test_non_ph3_scoped_workflow_remains_supported():
    from generation_studio.pipeline import ensure_pipeline_workflow_versions_supported
    class Registry:
        async def get_version(self,current_scope,version):
            assert current_scope==scope
            return {'definition_hash':'a'*64,'compiled_graph_hash':'b'*64,'compiled_graph':{'1':{'class_type':'SaveImage','inputs':{}}}}
    await ensure_pipeline_workflow_versions_supported(Registry(),scope,['wfv_scoped123'])


@pytest.mark.asyncio
@pytest.mark.parametrize('operation',['create','rerun'])
@pytest.mark.parametrize('key',['image_execution_binding','execution_binding','render_profile_image_binding','provider_model_id'])
async def test_client_cannot_inject_any_binding_alias_before_store_access(tmp_path,operation,key):
    class GuardStore(Store):
        async def get_pipeline(self,*args):raise AssertionError('validation must reject before store read')
        async def get_run(self,*args):raise AssertionError('validation must reject before store read')
    store=GuardStore({})
    app=make_app(tmp_path,store)
    injected='p-h3-image/model.safetensors' if key=='provider_model_id' else binding()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://testserver') as client:
        if operation=='create':
            response=await client.post('/api/v1/pipelines/pip_pipeline123/runs',json={'workspace_id':scope.workspace_id,'project_id':scope.project_id,'identity_source':{'source_type':'identity_version','source_id':'idv_pipeline123','mode':'keep'},'settings':{key:injected},'idempotency_key':'inject-create01'})
        else:
            response=await client.post('/api/v1/pipeline-runs/prun_pipeline123/rerun',json={'from_stage':1,'mode':'settings_only','settings':{key:injected},'expected_stage_checksums':{'1':'a'*64},'idempotency_key':'inject-rerun01'})
    assert response.status_code==422,response.text
    assert response.json()['error']['code']=='invalid_request'
    assert response.json()['error']['message']=='request validation failed'
    assert store.mutations==[]
