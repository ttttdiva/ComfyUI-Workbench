from __future__ import annotations
import asyncio
import copy
from fastapi.testclient import TestClient
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import ScopeContext,MembershipRole
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.workflow import InMemoryWorkflowRegistry
from generation_studio.ph3_image_profiles import PH3_IMAGE_SELECTION_ID,PH3_IMAGE_ASSETS
from generation_studio.ph3_image_readiness import read_ph3_image_refs
from apps.api.main import create_app
from tests.backend.test_ph3_image_verification import make_case


def test_core_http_create_bind_uses_verified_physical_hash(tmp_path,monkeypatch):
    item,evidence,history,bound,cap,proof_adapter=make_case()
    scope=ScopeContext(principal_id='prn_ph3http01',session_id='ses_ph3http01',workspace_id='wsp_ph3http01',project_id='prj_ph3http01',role=MembershipRole.OWNER)
    registry=InMemoryWorkflowRegistry()
    async def setup():
        record=await registry.create_definition(scope,item['studio_definition'],idempotency_key='ph3-http-create')
        await registry.verify(scope,record['workflow_version_id'],evidence,adapter=proof_adapter,idempotency_key='ph3-http-verify')
        assert await read_ph3_image_refs(registry,scope)
        return record
    record=asyncio.run(setup())
    class Adapter(FakeComfyAdapter):
        ph3_image_root_resolver=staticmethod(lambda category: ())
        async def capabilities(self):return cap
    adapter=Adapter()
    app=create_app(adapter=adapter,scope=scope,workflow_registry=registry,image_catalog=ImageCatalogRegistry(capabilities=cap))
    proof={'ready':True,'components':{'unet':{'status':'verified','sha256':PH3_IMAGE_ASSETS['unet'][4]}}}
    monkeypatch.setattr('generation_studio.ph3_image_runtime.verify_ph3_image_runtime',lambda *a,**kw:copy.deepcopy(proof))
    with TestClient(app) as client:
        payload={'workspace_id':scope.workspace_id,'project_id':scope.project_id,'label':'P-H3 HTTP test','workflow_version_id':record['workflow_version_id'],'image_model_selection_id':PH3_IMAGE_SELECTION_ID}
        result=client.post('/api/v1/render-profiles',json=payload)
        assert result.status_code==201,result.text
        pid=result.json()['render_profile_id']
        result=client.post(f'/api/v1/render-profiles/{pid}/image-execution-binding',json={'image_model_selection_id':PH3_IMAGE_SELECTION_ID,'idempotency_key':'ph3-http-bind01'})
        assert result.status_code==200,result.text
        proof['ready']=False
        assert client.post('/api/v1/render-profiles',json={**payload,'label':'Rejected'}).status_code==503
        assert client.post(f'/api/v1/render-profiles/{pid}/image-execution-binding',json={'image_model_selection_id':PH3_IMAGE_SELECTION_ID,'idempotency_key':'ph3-http-bind02'}).status_code==503
        rows=asyncio.run(app.state.studio.core_store.list_render_profiles(scope))
        assert len(rows)==1
        assert rows[0].image_execution_binding.model_checksum==PH3_IMAGE_ASSETS['unet'][4]
