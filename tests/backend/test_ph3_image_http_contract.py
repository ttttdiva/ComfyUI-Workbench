from __future__ import annotations

import json
from uuid import uuid4

import httpx
import pytest

from generation_studio.comfy import HttpComfyAdapter, ComfyAdapterError
from generation_studio.domain import ExecutionManifest, MembershipRole, ScopeContext


def manifest():
    return ExecutionManifest(run_id='run_ph3test01', workflow_definition_id='wfd_ph3test01', workflow_version_id='wfv_ph3test01', workflow_hash='a'*64, compiled_graph_hash='a'*64, compiler_version='studio-compiler/1', scope=ScopeContext(
        principal_id='prn_ph3test01', session_id='ses_ph3test01', workspace_id='wsp_ph3test01',
        project_id='prj_ph3test01', role=MembershipRole.WORKER))


@pytest.mark.asyncio
async def test_native_named_and_prefix_autogrow_are_flattened():
    payload = {
        'PH3ImageConditioning': {'input': {'optional': {'images': ['COMFY_AUTOGROW_V3', {'template': {'names': [f'image_{i}' for i in range(1, 10)]}}]}}},
        'BatchImagesNode': {'input': {'required': {'images': ['COMFY_AUTOGROW_V3', {'template': {'prefix': 'image', 'max': 10}}]}}},
        'BadNames': {'input': {'optional': {'images': ['COMFY_AUTOGROW_V3', {'template': {'names': ['../unsafe']}}]}}},
    }
    def respond(request):
        return httpx.Response(200, json=payload if request.url.path=='/object_info' else {})
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8188',transport=httpx.MockTransport(respond)) as client:
        cap=await HttpComfyAdapter('http://127.0.0.1:8188',client=client).fresh_capabilities()
    assert {f'images.image_{i}' for i in range(1,10)} <= set(cap.node_inputs['PH3ImageConditioning'])
    assert {f'images.image{i}' for i in range(10)} <= set(cap.node_inputs['BatchImagesNode'])
    assert cap.node_inputs['BadNames']==('images',)


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome',['success','different_id','accepted_disconnect'])
async def test_reserved_post_carries_durable_uuid_once(outcome):
    reserved=str(uuid4()); calls=[]
    def respond(request):
        calls.append(json.loads(request.content))
        if outcome=='accepted_disconnect':
            raise httpx.ReadError('transport disconnected',request=request)
        return httpx.Response(200,json={'prompt_id':reserved if outcome=='success' else str(uuid4())})
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8188',transport=httpx.MockTransport(respond)) as client:
        adapter=HttpComfyAdapter('http://127.0.0.1:8188',client=client)
        operation=lambda: adapter.submit_reserved({'1':{'class_type':'PreviewAny','inputs':{'source':'synthetic'}}},manifest(),prompt_id=reserved)
        if outcome=='success':
            assert (await operation()).prompt_id==reserved
        else:
            with pytest.raises(ComfyAdapterError):await operation()
    assert len(calls)==1 and calls[0]['prompt_id']==reserved


@pytest.mark.asyncio
async def test_invalid_reserved_uuid_never_posts():
    calls=[]
    def respond(request):
        calls.append(request)
        return httpx.Response(200,json={})
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8188',transport=httpx.MockTransport(respond)) as client:
        adapter=HttpComfyAdapter('http://127.0.0.1:8188',client=client)
        with pytest.raises(ComfyAdapterError):
            await adapter.submit_reserved({},manifest(),prompt_id='unsafe')
    assert not calls
