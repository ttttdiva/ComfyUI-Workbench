from __future__ import annotations
import asyncio
import copy
import io
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from generation_studio.comfy import ComfyCapabilities, FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.ph3_image_profiles import *
from generation_studio.ph3_image_workflows import *
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig

@pytest.fixture(autouse=True)
def verified_runtime_model_files(monkeypatch):
    # Synthetic integration proof only. Physical file checks have a separate real-file suite.
    monkeypatch.setattr("generation_studio.ph3_image_runtime.verify_ph3_image_runtime", lambda *args, **kwargs: {"ready": True, "components": {}})


class Adapter(FakeComfyAdapter):
    ph3_image_root_resolver=staticmethod(lambda category: ())
    async def capabilities(self):
        enums = {}
        for node, field, path, size, sha in PH3_IMAGE_ASSETS.values():
            enums.setdefault(node, {}).setdefault(field, []).append('p-h3-image/'+path.rsplit('/',1)[-1])
        enums['CLIPLoader']['type'] = ('minimax',)
        return ComfyCapabilities(server_version='0.43.0', object_info_hash='p'*64,
            node_classes=tuple(PH3_IMAGE_REQUIRED_NODES), node_input_enums=enums, node_inputs={k:tuple(v) for k,v in PH3_IMAGE_REQUIRED_INPUTS.items()}, available=True)
    async def history(self, prompt_id):
        h = await super().history(prompt_id)
        graph=self.prompts[prompt_id].graph
        actual = 'expanded synthetic test prompt' if graph['14']['inputs']['switch'] else graph['13']['inputs']['value']
        h.setdefault('outputs', {})['80'] = {'text':[actual]}
        return h

def runtime(tmp_path, registered=True):
    scope = ScopeContext(principal_id=opaque_id('prn'), session_id=opaque_id('ses'), workspace_id=opaque_id('wsp'), project_id=opaque_id('prj'), role=MembershipRole.OWNER)
    a=Adapter(); q=InMemoryRunQueue(); storage=CasStorage(tmp_path/'cas')
    catalog=ImageCatalogRegistry(capabilities=asyncio.run(a.capabilities()))
    from generation_studio.workflow import WorkflowRegistry
    app=create_app(queue=q, adapter=a, storage=storage, scope=scope, image_catalog=catalog,workflow_registry=WorkflowRegistry())
    if registered:
        asyncio.run(ensure_builtin_ph3_image_workflow(app.state.studio.workflow_registry, scope=scope))
    return scope,a,q,storage,catalog,app

def upload(c, i):
    b=io.BytesIO(); Image.new('RGB',(32,32),(i,2*i,3*i)).save(b, format='PNG')
    r=c.post('/api/v1/assets',content=b.getvalue(),headers={'content-type':'image/png'})
    assert r.status_code==201,r.text
    return r.json()['asset_id']

def submit(c, ids=(), **extra):
    return c.post('/api/v1/image-generations',json={'prompt':'synthetic test image', 'image_model_selection_id':PH3_IMAGE_SELECTION_ID,'input_asset_ids':list(ids), 'generation_settings':{'width':2048,'height':2048,'prompt_upsampling_enabled':True,'auto_mosaic_enabled':False},'idempotency_key':'ph3-unit-test-01',**extra})

def test_catalog_identity_and_fixed_recipe(tmp_path):
    scope,a,q,s,catalog,app=runtime(tmp_path)
    selection=catalog.resolve({'image_model_selection_id':PH3_IMAGE_SELECTION_ID,'generation_settings':{'auto_mosaic_enabled':False}})
    assert is_ph3_image_selection(selection)
    assert selection.max_input_assets==8
    assert selection.settings['width']==2048
    assert selection.workflow_binding['workflow']==PH3_IMAGE_WORKFLOW
    assert ph3_image_missing_components(asyncio.run(a.capabilities()))==()

@pytest.mark.parametrize('settings',[{'steps':4},{'cfg':1.0},{'negative_prompt':'bad'},{'width':2000},{'seed':True},{'prompt_upsampling_enabled':'false'},{'width':4096,'height':4096}])
def test_reject_unusable_settings(settings):
    with pytest.raises(ValueError): normalize_ph3_image_settings(settings)

def test_missing_verified_workflow_blocks_enqueue(tmp_path):
    _,a,q,_,_,app=runtime(tmp_path,False)
    with TestClient(app) as c:
        r=submit(c)
    assert r.status_code==503,r.text
    assert not q._runs and a.submit_count==0

@pytest.mark.parametrize('count',[0,1,2,8])
def test_end_to_end_cpu_preserves_order_and_asset_outputs(tmp_path,count):
    scope,a,q,storage,catalog,app=runtime(tmp_path)
    with TestClient(app) as c:
        ids=[upload(c,i+1) for i in range(count)]
        r=submit(c,ids)
        assert r.status_code==202,r.text
        run_id=r.json()['image_generation_id']
        worker=StudioWorker(q,a,storage,scope.model_copy(update={'role':MembershipRole.WORKER}),WorkerConfig('wrk_ph3_test',poll_seconds=.001,max_poll_seconds=2),core_store=app.state.studio.core_store,workflow_registry=app.state.studio.workflow_registry)
        assert asyncio.run(worker.run_once())==run_id
        run=asyncio.run(q.get_run(scope,run_id))
        assert run.status.value=='succeeded',run.model_dump()
        assert run.input_asset_ids==tuple(ids)
        assert len(run.output_asset_ids)==1
        graph=a.prompts[run.prompt_id].graph
        assert graph['9']['inputs']['sigmas']==PH3_IMAGE_SIGMAS
        assert graph['8']['inputs']['sampler_name']=='euler'
        assert graph['10']['inputs']['latent_image']==['4',1]
        assert len(a.staged_inputs)==count
        if count:
            assert graph['4']['inputs']['images.image_1']==['31',0]
            assert [graph[str(100+i*3)]['inputs']['image'] for i in range(count)]==list(a.staged_inputs)
            assert graph['16']['inputs']['image']==['30',0]
        else:
            assert 'images.image_1' not in graph['4']['inputs']

@pytest.mark.parametrize('count',[9])
def test_too_many_images_rejected(tmp_path,count):
    _,a,q,_,_,app=runtime(tmp_path)
    with TestClient(app) as c:
        ids=[upload(c,i+1) for i in range(count)]
        r=submit(c,ids)
    assert r.status_code==422,r.text
    assert not q._runs and a.submit_count==0

def test_binder_rejects_mutated_graph(tmp_path):
    _,a,_,_,catalog,_=runtime(tmp_path)
    selection=catalog.resolve(PH3_IMAGE_SELECTION_ID)
    g=build_ph3_image_graph(); g['8']['inputs']['sampler_name']='euler_ancestral'
    with pytest.raises(Ph3ImageWorkflowError):
        bind_ph3_image_graph(g,selection=selection,settings={},capabilities=asyncio.run(a.capabilities()))


def test_missing_node_contract_fails_closed(tmp_path):
    from dataclasses import replace
    _,a,_,_,_,_=runtime(tmp_path)
    caps=replace(asyncio.run(a.capabilities()),node_inputs={})
    assert 'PH3ImageConditioning.input_contract' in ph3_image_missing_components(caps)


def test_runtime_basename_ambiguity_is_not_silently_selected(tmp_path):
    from dataclasses import replace
    _,a,_,_,_,_=runtime(tmp_path)
    caps=asyncio.run(a.capabilities())
    enums=copy.deepcopy(caps.node_input_enums)
    enums['UNETLoader']['unet_name'].append('other/'+PH3_IMAGE_ASSETS['unet'][2].rsplit('/',1)[-1])
    assert live_ph3_image_asset(replace(caps,node_input_enums=enums),'unet') is None


@pytest.mark.parametrize('name',['../secret.png','/absolute.png','D:/secret.png','dir\\file.png',''])
def test_binder_rejects_unsafe_staged_filenames(tmp_path,name):
    _,a,_,_,catalog,_=runtime(tmp_path)
    with pytest.raises(Ph3ImageWorkflowError):
        bind_ph3_image_graph(build_ph3_image_graph(),selection=catalog.resolve(PH3_IMAGE_SELECTION_ID),settings={},capabilities=asyncio.run(a.capabilities()),reference_asset_ids=['ast_example123'],reference_image_names=[name])


def test_provenance_requires_real_capture_and_preserves_order():
    from generation_studio.ph3_image_provenance import capture_ph3_image_provenance, Ph3ImageCaptureError
    req={'prompt':'original','settings':{'prompt_upsampling_enabled':True},'input_asset_ids':['ast_first111','ast_second11']}
    with pytest.raises(Ph3ImageCaptureError): capture_ph3_image_provenance({},req,prompt_id='prompt-1')
    proof=capture_ph3_image_provenance({'outputs':{'80':{'text':['actual expanded']}}},req,prompt_id='prompt-1')
    assert proof['actual_prompt']=='Edit <Picture 1>. actual expanded'
    assert proof['upsampler_output']=='actual expanded'
    assert [r['role'] for r in proof['input_roles']]==['edit_source','reference']
    assert proof['reference_asset_ids']==req['input_asset_ids']
    req['settings']['prompt_upsampling_enabled']=False
    with pytest.raises(Ph3ImageCaptureError): capture_ph3_image_provenance({'outputs':{'80':{'text':['wrong']}}},req,prompt_id='prompt-1')


def test_disabled_upsampling_and_idempotent_submit(tmp_path):
    scope,a,q,storage,catalog,app=runtime(tmp_path)
    with TestClient(app) as c:
        kwargs={'generation_settings':{'prompt_upsampling_enabled':False}}
        first=submit(c,**kwargs); again=submit(c,**kwargs)
        assert first.status_code==202 and again.status_code in (200,202)
        run_id=first.json()['image_generation_id']
        assert again.json()['image_generation_id']==run_id
        worker=StudioWorker(q,a,storage,scope.model_copy(update={'role':MembershipRole.WORKER}),WorkerConfig('wrk_ph3_test',poll_seconds=.001,max_poll_seconds=2),core_store=app.state.studio.core_store,workflow_registry=app.state.studio.workflow_registry)
        assert asyncio.run(worker.run_once())==run_id
        assert asyncio.run(worker.run_once()) is None
        run=asyncio.run(q.get_run(scope,run_id))
        assert run.status.value=='succeeded',run.model_dump()
        assert a.submit_count==1
        output=next(v for v in q._assets.values() if v.asset_id==run.output_asset_ids[0])
        proof=output.metadata['ph3_image']
        assert proof['prompt_upsampling_enabled'] is False
        assert proof['actual_prompt']=='synthetic test image'
        assert len(q._manifests)==len(q._output_versions)==1


def test_missing_actual_prompt_receipt_does_not_publish_success(tmp_path):
    scope,a,q,storage,catalog,app=runtime(tmp_path)
    original=a.history
    async def missing(prompt_id):
        h=await original(prompt_id); h['outputs'].pop('80'); return h
    a.history=missing
    with TestClient(app) as c:
        r=submit(c); assert r.status_code==202,r.text
    run_id=r.json()['image_generation_id']
    worker=StudioWorker(q,a,storage,scope.model_copy(update={'role':MembershipRole.WORKER}),WorkerConfig('wrk_ph3_test',poll_seconds=.001,max_poll_seconds=2),core_store=app.state.studio.core_store,workflow_registry=app.state.studio.workflow_registry)
    assert asyncio.run(worker.run_once())==run_id
    run=asyncio.run(q.get_run(scope,run_id))
    assert run.status.value!='succeeded'
    assert run.output_version_id is None
    assert a.submit_count==1


def test_query_only_lease_recovery_never_restages_or_resubmits(tmp_path):
    from datetime import datetime, timedelta, timezone
    from generation_studio.domain import FencingError
    scope,a,q,storage,catalog,app=runtime(tmp_path)
    worker=StudioWorker(q,a,storage,scope.model_copy(update={'role':MembershipRole.WORKER}),WorkerConfig('wrk_ph3_test',poll_seconds=.001,max_poll_seconds=2),core_store=app.state.studio.core_store,workflow_registry=app.state.studio.workflow_registry)
    original=worker._set_prompt
    calls=0
    async def lost_after_durable_prompt(lease,prompt_id):
        nonlocal calls
        calls+=1
        await original(lease,prompt_id)
        if calls==2:
            raise FencingError('synthetic lost lease after accepted prompt')
    worker._set_prompt=lost_after_durable_prompt
    with TestClient(app) as c:
        ids=[upload(c,1)]
        r=submit(c,ids); assert r.status_code==202,r.text
        run_id=r.json()['image_generation_id']
        asyncio.run(worker.run_once())
        interrupted=asyncio.run(q.get_run(scope,run_id))
        assert interrupted.prompt_id and interrupted.status.value=='running'
        worker._set_prompt=original
        async def forbidden_stage(*args,**kwargs):
            raise AssertionError('recovery must not stage inputs')
        a.stage_image_input=forbidden_stage
        recovered=asyncio.run(q.recover_expired(datetime.now(timezone.utc)+timedelta(seconds=60)))
        assert run_id in recovered
        assert asyncio.run(worker.run_once())==run_id
        completed=asyncio.run(q.get_run(scope,run_id))
        assert completed.status.value=='succeeded',completed.model_dump()
        assert completed.prompt_id==interrupted.prompt_id
        assert a.submit_count==1
        assert len(a.staged_inputs)==1
        assert len(q._output_versions)==1


@pytest.mark.parametrize('count',[1,2,3,8])
def test_upsampler_picture_blocks_match_ordered_images(tmp_path,count):
    _,a,_,_,catalog,_=runtime(tmp_path)
    graph=bind_ph3_image_graph(build_ph3_image_graph(),selection=catalog.resolve(PH3_IMAGE_SELECTION_ID),settings={},capabilities=asyncio.run(a.capabilities()),reference_asset_ids=[f'ast_input{i:08d}' for i in range(count)],reference_image_names=[f'input{i}.png' for i in range(count)])
    assert graph['17']['inputs']['f_string'].count('<|image_pad|>')==count
    assert len(graph['30']['inputs'])==count
    assert graph['16']['inputs']['thinking'] is True


def test_widescreen_upsampler_has_matching_aspect(tmp_path):
    _,a,_,_,catalog,_=runtime(tmp_path)
    graph=bind_ph3_image_graph(build_ph3_image_graph(),selection=catalog.resolve(PH3_IMAGE_SELECTION_ID),settings={'width':2560,'height':1440},capabilities=asyncio.run(a.capabilities()))
    assert '16:9' in graph['17']['inputs']['f_string']
    assert '1:1' not in graph['17']['inputs']['f_string']


def test_accepted_post_failure_retry_keeps_reserved_id(tmp_path):
    from generation_studio.comfy import ComfyAdapterError
    scope,a,q,storage,catalog,app=runtime(tmp_path)
    submitter=a.submit_reserved
    async def accept_then_disconnect(graph,manifest,*,prompt_id):
        await submitter(graph,manifest,prompt_id=prompt_id)
        raise ComfyAdapterError('synthetic disconnect after provider acceptance')
    a.submit_reserved=accept_then_disconnect
    worker=StudioWorker(q,a,storage,scope.model_copy(update={'role':MembershipRole.WORKER}),WorkerConfig('wrk_ph3_test',poll_seconds=.001,max_poll_seconds=2),core_store=app.state.studio.core_store,workflow_registry=app.state.studio.workflow_registry)
    with TestClient(app) as c:
        r=submit(c); run_id=r.json()['image_generation_id']
        asyncio.run(worker.run_once())
        failed=asyncio.run(q.get_run(scope,run_id))
        assert failed.prompt_id and a.submit_count==1
        a.submit_reserved=submitter
        retried=c.post(f'/api/v1/jobs/{run_id}/retry')
        assert retried.status_code==202,retried.text
        asyncio.run(worker.run_once())
        result=asyncio.run(q.get_run(scope,run_id))
        assert result.status.value=='succeeded',result.model_dump()
        assert result.prompt_id==failed.prompt_id
        assert a.submit_count==1


def test_unverified_physical_model_blocks_enqueue(tmp_path, monkeypatch):
    _,a,q,_,_,app=runtime(tmp_path)
    monkeypatch.setattr("generation_studio.ph3_image_runtime.verify_ph3_image_runtime", lambda *args, **kwargs: {"ready": False, "components": {"unet": {"status": "unverified", "reason": "ambiguous"}}})
    with TestClient(app) as c:
        result=submit(c)
    assert result.status_code==503
    assert "unet:ambiguous" in result.text
    assert not q._runs and a.submit_count==0


def test_model_changed_after_enqueue_blocks_submit(tmp_path, monkeypatch):
    scope,a,q,storage,catalog,app=runtime(tmp_path)
    with TestClient(app) as c:
        result=submit(c)
        assert result.status_code==202,result.text
    monkeypatch.setattr("generation_studio.ph3_image_runtime.verify_ph3_image_runtime", lambda *args, **kwargs: {"ready": False, "components": {}})
    worker=StudioWorker(q,a,storage,scope.model_copy(update={"role":MembershipRole.WORKER}),WorkerConfig("wrk_ph3_test",poll_seconds=.001,max_poll_seconds=2),core_store=app.state.studio.core_store,workflow_registry=app.state.studio.workflow_registry)
    asyncio.run(worker.run_once())
    run=asyncio.run(q.get_run(scope,result.json()["image_generation_id"]))
    assert run.status.value=="failed" and a.submit_count==0
