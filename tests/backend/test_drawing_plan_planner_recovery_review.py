"""C独立HTTP受入: pending handle・旧版復旧・Sequence/job対応。合成のみ。"""
import asyncio
import pytest
from functools import partial
from apps.api import drawing_plan_planning_routes as routes

@pytest.fixture(autouse=True)
def short_poll_only(monkeypatch):
    # 合成pendingを330秒待たず同じ公開待機設定で再現する。
    monkeypatch.setattr(routes, "PromptStoreDrawingPlanProvider", partial(routes.PromptStoreDrawingPlanProvider, wait_seconds=0.01, poll_seconds=0.001))

from generation_studio.drawing_plan import DrawingPlanService
from tests.backend.test_drawing_plan_planner import (
    _FakeDrawingPlanPromptStore, _document, _plan, _route_service,
    _route_client, _route_body, _latest_document,
)

def _pending():
    document=_document()
    service,sequence=_route_service()
    store=_FakeDrawingPlanPromptStore(_plan(document))
    store.session_factory=object()
    client=_route_client(service,store)
    body=_route_body(document,sequence_revision=sequence.revision)
    first=client.post(f"/api/v1/sequences/{sequence.id}/drawing-plan/plan",json=body)
    assert first.status_code==202,first.text
    assert len(store.requests)==1
    return client,service,sequence,store,body,first

def test_pending_http_returns_persisted_revision_and_snapshot_handle():
    client,service,sequence,store,body,first=_pending()
    handle=first.json()["detail"]
    assert handle.get("sequence_revision")==service.get(sequence.id).revision,handle
    assert handle.get("source_snapshot_sha256")==body["source_document"]["snapshot_sha256"],handle
    assert handle["job_id"]==next(iter(store.jobs))

def test_completed_old_job_recovers_after_new_snapshot_without_resend():
    client,service,sequence,store,body,first=_pending()
    job_id=first.json()["detail"]["job_id"]
    store.succeed(store.jobs[job_id])
    latest=asyncio.run(DrawingPlanService(service).save_source_snapshot(
        sequence.id,_latest_document(),sequence_revision=service.get(sequence.id).revision))
    recovery={**body,"sequence_revision":latest["sequence_revision"],"recovery_job_id":job_id}
    recovery.pop("source_document")
    resumed=client.post(f"/api/v1/sequences/{sequence.id}/drawing-plan/plan",json=recovery)
    assert resumed.status_code==201,resumed.text
    assert resumed.json()["source_snapshot_sha256"]==body["source_document"]["snapshot_sha256"]
    assert len(store.requests)==1
    assert asyncio.run(DrawingPlanService(service).get_drawing_plan(sequence.id)) is None

def test_job_status_is_bound_to_requested_sequence():
    client,service,sequence,store,body,first=_pending()
    job_id=first.json()["detail"]["job_id"]
    other=service.create({"id":"seq_other_review","image_model_selection_id":"ims_drawing_plan","items":[{"item_id":"sqi_other","title":"Other","description":"Synthetic","visual_prompt":"other"}]})
    result=client.get(f"/api/v1/sequences/{other.id}/drawing-plan/jobs/{job_id}")
    assert result.status_code==404,result.text

def test_product_app_pending_response_keeps_recovery_job_handle():
    from fastapi.testclient import TestClient
    from apps.api.main import create_app
    from generation_studio.security import FakeScopeResolver
    from tests.backend.test_drawing_plan_planner import _scope
    document=_document()
    service,sequence=_route_service()
    store=_FakeDrawingPlanPromptStore(_plan(document))
    store.session_factory=object()
    client=TestClient(create_app(auth_resolver=FakeScopeResolver(_scope("a")),sequence_store=service,llm_store=store))
    result=client.post(f"/api/v1/sequences/{sequence.id}/drawing-plan/plan",json=_route_body(document,sequence_revision=sequence.revision))
    assert result.status_code==202,result.text
    assert result.json().get("detail",{}).get("job_id")==next(iter(store.jobs)),result.text
