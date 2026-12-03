from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from apps.api.sequence_routes import create_sequence_router
from generation_studio.sequence import InMemorySequenceStore, SequenceService


class SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "fake",
            "provider_model_id": "fake-model",
            "settings": {},
        }


def _client(*, viewer: bool = False) -> tuple[TestClient, SequenceService]:
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: {
            "run_id": "run_storyboard_route",
            "status": "succeeded",
            "output_version_ids": ["outv_storyboard01"],
        },
    )
    app = FastAPI()

    def guard(_service):
        if viewer:
            raise HTTPException(status_code=403, detail="viewer")

    app.include_router(create_sequence_router(service, write_guard=guard))
    return TestClient(app), service


def _create(client: TestClient) -> dict:
    response = client.post(
        "/api/v1/sequences",
        json={
            "id": "seq_storyboard_routes",
            "title": "Routes",
            "image_model_selection_id": "ims_fake",
            "items": [{"item_id": "sqi_storyboard_route", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
        },
    )
    assert response.status_code == 201
    return response.json()


def test_storyboard_routes_duplicate_archive_restore_and_list_policy():
    client, _service = _client()
    source = _create(client)
    duplicate = client.post(
        f"/api/v1/sequences/{source['id']}/duplicate",
        json={"revision": source["revision"], "operation_idempotency_key": "duplicate-route-01"},
    )
    assert duplicate.status_code == 201
    replay = client.post(
        f"/api/v1/sequences/{source['id']}/duplicate",
        json={"revision": source["revision"], "operation_idempotency_key": "duplicate-route-01"},
    )
    assert replay.json()["id"] == duplicate.json()["id"]

    archived = client.post(f"/api/v1/sequences/{source['id']}/archive", json={"revision": source["revision"]})
    assert archived.status_code == 200
    assert archived.json()["status"] == "archived"
    active_ids = {item["id"] for item in client.get("/api/v1/sequences").json()}
    all_ids = {item["id"] for item in client.get("/api/v1/sequences?include_archived=true").json()}
    assert source["id"] not in active_ids
    assert source["id"] in all_ids
    restored = client.post(f"/api/v1/sequences/{source['id']}/restore", json={"revision": archived.json()["revision"]})
    assert restored.status_code == 200
    assert restored.json()["status"] == "draft"


def test_storyboard_history_and_adopt_routes_preserve_old_output():
    client, _service = _client()
    source = _create(client)
    generated = client.post(
        f"/api/v1/sequences/{source['id']}/items/{source['items'][0]['item_id']}/generate",
        json={"revision": source["revision"], "operation_idempotency_key": "generate-route-01"},
    )
    assert generated.status_code == 202
    adopted = client.post(
        f"/api/v1/sequences/{source['id']}/items/{source['items'][0]['item_id']}/adopt-output",
        json={"revision": generated.json()["revision"], "output_version_id": "outv_storyboard01"},
    )
    assert adopted.status_code == 200
    history = client.get(f"/api/v1/sequences/{source['id']}/items/{source['items'][0]['item_id']}/history")
    assert history.status_code == 200
    assert history.json()["adopted_output_version_id"] == "outv_storyboard01"
    assert [item["output_version_id"] for item in history.json()["outputs"]] == ["outv_storyboard01"]


def test_storyboard_viewer_write_guard_applies_to_new_mutations():
    owner_client, service = _client()
    source = _create(owner_client)
    viewer_app = FastAPI()

    def deny(_service):
        raise HTTPException(status_code=403, detail="viewer")

    viewer_app.include_router(create_sequence_router(service, write_guard=deny))
    viewer = TestClient(viewer_app)
    assert viewer.get("/api/v1/sequences").status_code == 200
    assert viewer.post(f"/api/v1/sequences/{source['id']}/archive", json={"revision": source["revision"]}).status_code == 403
    assert viewer.post(
        f"/api/v1/sequences/{source['id']}/duplicate",
        json={"revision": source["revision"], "operation_idempotency_key": "viewer-duplicate-01"},
    ).status_code == 403


def test_storyboard_create_idempotency_replays_and_conflicts_on_changed_body():
    client, _service = _client()
    body = {
        "title": "Idempotent",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_route_idempotent", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
        "operation_idempotency_key": "create-route-01",
    }
    first = client.post("/api/v1/sequences", json=body)
    assert first.status_code == 201
    replay = client.post("/api/v1/sequences", json=body)
    assert replay.status_code == 201
    assert replay.json()["id"] == first.json()["id"]
    assert replay.json()["items"][0]["item_id"] == first.json()["items"][0]["item_id"]

    changed = {**body, "title": "Changed"}
    conflict = client.post("/api/v1/sequences", json=changed)
    assert conflict.status_code == 409
    assert conflict.json()["detail"]["code"] == "idempotency_conflict"
