import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.novel_graph_storyboard import NovelGraphStoryboardClient

from apps.api.novel_graph_storyboard_routes import create_novel_graph_storyboard_router


def setup():
    source = {
        "/api/works/w": {"id": "w", "title": "旅"},
        "/api/works/w/graph": {"episodes": [{"id": "e"}], "links": []},
        "/api/works/w/characters": [],
        "/api/episodes/e": {"id": "e", "work_id": "w", "body": "成人の旅人が歩く。"},
    }
    def respond(request):
        return httpx.Response(200, json=source[request.url.path]) if request.url.path in source else httpx.Response(404)
    state = {"client": NovelGraphStoryboardClient("http://novel.local", transport=httpx.MockTransport(respond)), "authenticated": True, "saved": []}
    scope = ScopeContext(principal_id="prn_cataloguser", session_id="ses_cataloguser", workspace_id="wsp_catalogtest", project_id="prj_catalogtest", role=MembershipRole.OWNER)
    state["scope"] = scope
    def auth():
        if not state["authenticated"]:
            raise HTTPException(401)
        return state["scope"]
    async def save(scope, result, model, key):
        state["saved"].append((scope, result, model, key))
        return {"id": "seq_saved"}
    app = FastAPI()
    app.include_router(create_novel_graph_storyboard_router(lambda: state["client"], auth, save))
    return TestClient(app), state, source


def test_authenticated_preview_import_and_persistence_contract():
    client, state, source = setup()
    selection = {"work_id": "w", "episode_ids": ["e"]}
    state["authenticated"] = False
    assert client.post("/api/v1/novel-graph/storyboard/preview", json=selection).status_code == 401
    state["authenticated"] = True
    assert client.post("/api/v1/novel-graph/storyboard/preview", json={**selection, "base_url": "http://other"}).status_code == 422
    result = client.post("/api/v1/novel-graph/storyboard/preview", json=selection)
    assert result.status_code == 200
    preview = result.json()
    assert "成人の旅人" in preview["planner_input"]["intent"]
    assert preview["manuscript_source"]["schema"] == "manuscript_source.v1"
    assert preview["manuscript_source"]["passages"][0]["text"] == "成人の旅人が歩く。"
    assert preview["manuscript_source"]["snapshot_sha256"] == preview["provenance"]["novel_graph"]["sha256"]
    request = {**selection, "expected_sha256": preview["provenance"]["novel_graph"]["sha256"], "image_model_selection_id": "model_one", "operation_idempotency_key": "request-123"}
    source["/api/episodes/e"]["body"] = "別の本文"
    assert client.post("/api/v1/novel-graph/storyboard/import", json=request).status_code == 409
    assert not state["saved"]
    source["/api/episodes/e"]["body"] = "成人の旅人が歩く。"
    assert client.post("/api/v1/novel-graph/storyboard/import", json=request).status_code == 201
    scope, stored, model, key = state["saved"][0]
    assert scope.project_id == "prj_catalogtest" and model == "model_one" and key == "request-123"
    assert stored["provenance"]["novel_graph"]["snapshot"]["episodes"][0]["body"] == "成人の旅人が歩く。"


def test_optional_connection_and_scope():
    client, state, _ = setup()
    selection = {"work_id": "w", "episode_ids": ["e"]}
    state["client"] = None
    response = client.post("/api/v1/novel-graph/storyboard/preview", json=selection)
    assert response.status_code == 503 and response.json()["detail"]["code"] == "novel_graph_not_configured"
    state["scope"] = state["scope"].model_copy(update={"role": MembershipRole.VIEWER})
    response = client.post("/api/v1/novel-graph/storyboard/import", json={**selection, "expected_sha256": "a" * 64, "image_model_selection_id": "model_one", "operation_idempotency_key": "request-123"})
    assert response.status_code == 403 and not state["saved"]
