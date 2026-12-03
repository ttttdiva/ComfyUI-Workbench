"""独立受入: 製品Appの作画計画route登録・認証。合成のみ。"""
from __future__ import annotations
import asyncio
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.security import FakeScopeResolver
from apps.api.main import create_app
from tests.backend.test_drawing_plan_execution_review import setup

def _scope(role=MembershipRole.OWNER):
    return ScopeContext(principal_id="prn_dp_main_review", session_id="ses_dp_main_review", workspace_id="wsp_dp_main_review", project_id="prj_dp_main_review", role=role)

def _fixture(role=MembershipRole.OWNER):
    requests=[]
    sequence_id, _revision, execution = asyncio.run(setup(lambda request: requests.append(request) or {"run_id":request.run_id,"status":"queued"}))
    sequence=execution.plan_service.sequence_service
    sequence.run_queue_hook=execution.run_queue_hook
    app=create_app(auth_resolver=FakeScopeResolver(_scope(role)), sequence_store=sequence)
    return TestClient(app), sequence_id, sequence, execution, requests

def test_product_app_mounts_drawing_plan_routes_without_replacing_storyboard():
    client, sequence_id, _, _, _ = _fixture()
    paths=set(client.get("/openapi.json").json()["paths"])
    for suffix in ["", "/plan", "/prepare", "/execute", "/jobs/{job_id}"]:
        assert "/api/v1/sequences/{sequence_id}/drawing-plan"+suffix in paths
    assert "/api/v1/sequences/{sequence_id}/storyboard/plan" in paths
    response=client.get(f"/api/v1/sequences/{sequence_id}/drawing-plan")
    assert response.status_code==200,response.text

def test_product_app_prepares_and_queues_only_explicit_saved_plan():
    client, sequence_id, _, execution, requests = _fixture()
    saved=asyncio.run(execution.plan_service.get_drawing_plan(sequence_id))
    payload={"sequence_revision":saved["sequence_revision"],"page_ids":["pg1"],"confirm":True}
    prepared=client.post(f"/api/v1/sequences/{sequence_id}/drawing-plan/prepare",json=payload)
    assert prepared.status_code==200,prepared.text
    assert requests==[]
    result=client.post(f"/api/v1/sequences/{sequence_id}/drawing-plan/execute",json={**payload,"operation_idempotency_key":"main-review-once"})
    assert result.status_code==200,result.text
    assert result.json()["pages"][0]["item_id"]=="sqi_pg1"
    assert len(requests)==1

def test_product_app_viewer_cannot_save_plan_start_llm_or_execute():
    client, sequence_id, _, execution, requests = _fixture(MembershipRole.VIEWER)
    saved=asyncio.run(execution.plan_service.get_drawing_plan(sequence_id))
    base=f"/api/v1/sequences/{sequence_id}/drawing-plan"
    for method,suffix,payload in [
        ("put","",{"sequence_revision":saved["sequence_revision"],"plan":saved["plan"]}),
        ("post","/plan",{"sequence_revision":saved["sequence_revision"],"source_ranges":[{"episode_id":"ep1","start":0,"end":1}]}),
        ("post","/execute",{"sequence_revision":saved["sequence_revision"],"confirm":True}),
    ]:
        response=getattr(client,method)(base+suffix,json=payload)
        # 本番の共通ScopeViolation handlerは存在を隠す404に投影する。
        assert response.status_code==404,(suffix,response.text)
        assert response.json()["error"]["code"]=="not_found"
    assert requests==[]
