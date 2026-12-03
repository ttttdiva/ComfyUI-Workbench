from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, RefResolver

from generation_studio.retrieval import CursorError, RetrievalError, RetrievalProjection, RetrievalQuery

ROOT=Path(__file__).resolve().parents[2]; ZERO="0"*64; NOW=datetime(2026,8,8,tzinfo=timezone.utc)
SCOPE={"workspace_id":"wsp_aaaaaaaaaaaa","project_id":"prj_aaaaaaaaaaaa"}

def validator(name):
    directory=ROOT/"packages/contracts/json-schema"; doc=json.loads((directory/name).read_text()); store={}
    for path in directory.glob("*.schema.json"):
        item=json.loads(path.read_text()); store[path.name]=item; store[item.get("$id",path.name)]=item
    return Draft202012Validator(doc,resolver=RefResolver.from_schema(doc,store=store))

def service():
    outputs=[]; evaluations=[]; manifests=[]
    for index,(status,decision,score) in enumerate((("succeeded","Good",.9),("failed","Reject",.1),("cancelled","Maybe",.4),("quarantined","Reject",.2))):
        suffix=chr(97+index)*12; outv=f"outv_{suffix}"; run=f"run_{suffix}"; man=f"man_{suffix}"
        outputs.append({**SCOPE,"output_version_id":outv,"output_id":f"out_{suffix}","asset_id":f"ast_{suffix}","run_id":run,"manifest_id":man,"created_at":NOW+timedelta(seconds=index),"status":status})
        evaluations.append({**SCOPE,"evaluation_id":f"eva_{suffix}","source_type":"output_version","source_id":outv,"decision":decision,"score":score,"reason":"portrait result","dimensions":{"identity":score},"tags":["portrait"],"created_at":NOW+timedelta(seconds=index)})
        manifests.append({**SCOPE,"manifest_id":man,"run_id":run,"workflow_key":"portrait","workflow_version_id":"v1","model_checksums":[ZERO],"seed":index,"pattern_id":"pat_aaaaaaaaaaaa","identity_id":"idp_aaaaaaaaaaaa"})
    return RetrievalProjection(evaluations=evaluations,outputs=outputs,manifests=manifests)


def test_retrieval_page_has_stable_query_digest_cursor_and_as_of():
    projection=service(); first=projection.search(SCOPE,{"text":"portrait","limit":1,"include_quarantined":True})
    validator("retrieval-search-page.schema.json").validate(first.to_public_dict())
    assert first.next_cursor
    second=projection.search(SCOPE,{"text":"portrait","limit":1,"include_quarantined":True,"cursor":first.next_cursor})
    assert first.query_digest==second.query_digest and first.items[0].case_id!=second.items[0].case_id
    with pytest.raises(CursorError): projection.search(SCOPE,{"text":"different","limit":1,"cursor":first.next_cursor})


def test_retrieval_filters_are_scope_bound_and_prefix_safe():
    projection=service(); page=projection.search(SCOPE,{"decision":["Good"],"score_min":.5,"tags":["portrait"],"model_checksums":[ZERO]})
    assert len(page.items)==1
    validator("retrieval-case-summary.schema.json").validate(page.items[0].to_public_dict())
    assert projection.search({"workspace_id":"wsp_bbbbbbbbbbbb","project_id":"prj_bbbbbbbbbbbb"}).items==()
    bad=page.items[0].to_public_dict()|{"asset_id":"C:/private/a.png"}
    assert not validator("retrieval-case-summary.schema.json").is_valid(bad)


def test_retrieval_cursor_cannot_cross_scope_or_change_filters():
    projection = service()
    first = projection.search(SCOPE, {"limit": 1, "include_quarantined": True})
    assert first.next_cursor
    with pytest.raises(CursorError):
        projection.search(
            {"workspace_id": "wsp_bbbbbbbbbbbb", "project_id": "prj_bbbbbbbbbbbb"},
            {"limit": 1, "include_quarantined": True, "cursor": first.next_cursor},
        )
    with pytest.raises(CursorError):
        projection.search(SCOPE, {"limit": 1, "decision": ["Good"], "cursor": first.next_cursor})


def test_retrieval_cursor_is_pinned_to_projection_hash_and_query_limits_are_safe():
    projection = service()
    first = projection.search(SCOPE, {"limit": 1, "include_quarantined": True})
    assert first.next_cursor
    projection.rebuild(evaluations=(), outputs=(), manifests=())
    with pytest.raises(CursorError):
        projection.search(SCOPE, {"limit": 1, "include_quarantined": True, "cursor": first.next_cursor})
    with pytest.raises(RetrievalError):
        RetrievalQuery.from_value({"limit": 201})
    for unsafe in ({"api_token": "x"}, {"C:/private/key": "x"}):
        with pytest.raises(RetrievalError):
            RetrievalQuery.from_value({"parameters": unsafe})


def test_analytics_report_is_versioned_as_of_and_has_explicit_sample_status_buckets():
    report=service().analytics(SCOPE)
    document=report.to_public_dict()
    validator("analytics-report.schema.json").validate(document)
    assert document["definition_version"]=="analytics.v1"
    assert document["sample_size"]==4
    assert document["status_buckets"]=={"succeeded":1,"failed":1,"cancelled":1,"quarantined":1}
    overall=next(row for row in document["rollups"] if row["group_by"]=="overall")
    assert overall["average_score"]==pytest.approx(.4)


def test_analytics_supports_stage_and_decision_grouping_with_canonical_values():
    report = service().analytics(SCOPE, group_by=("overall", "stage", "decision"))
    document = report.to_public_dict()
    validator("analytics-report.schema.json").validate(document)
    groups = {(row["group_by"], row["key"]) for row in document["rollups"]}
    assert ("stage", "unknown") in groups
    assert ("decision", "Good") in groups
    assert ("decision", "Reject") in groups


def test_retrieval_and_analytics_canonical_routes_use_real_testclient_transport():
    from apps.api.main import create_app
    projection = service()
    from generation_studio.domain import MembershipRole, ScopeContext

    current = ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id=SCOPE["workspace_id"],
        project_id=SCOPE["project_id"],
        role=MembershipRole.OWNER,
    )
    app = create_app(scope=current, retrieval_service=projection)
    request = {
        **SCOPE,
        "filters": {"text": "portrait", "include_quarantined": True, "limit": 2},
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/retrieval/search", json=request)
        assert response.status_code == 200, response.text
        page = response.json()
        validator("retrieval-search-page.schema.json").validate(page)

        report_response = client.post(
            "/api/v1/retrieval/analytics",
            json={**request, "group_by": ["workflow"]},
        )
        assert report_response.status_code == 200, report_response.text
        validator("analytics-report.schema.json").validate(report_response.json())

        foreign = client.post(
            "/api/v1/retrieval/search",
            json={**request, "workspace_id": "wsp_bbbbbbbbbbbb"},
        )
        assert foreign.status_code == 403


def test_retrieval_rebuild_requires_owner_or_admin_scope():
    from apps.api.main import create_app
    from generation_studio.domain import MembershipRole, ScopeContext

    viewer = ScopeContext(
        principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa",
        workspace_id=SCOPE["workspace_id"], project_id=SCOPE["project_id"],
        role=MembershipRole.VIEWER,
    )
    with TestClient(create_app(scope=viewer, retrieval_service=service())) as client:
        response = client.post("/api/v1/retrieval/rebuild")
        assert response.status_code == 403, response.text
