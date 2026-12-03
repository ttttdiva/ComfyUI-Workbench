"""製品 App で初回作画計画が未保存のときの境界回帰。合成のみ。"""
from fastapi.testclient import TestClient
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from generation_studio.security import FakeScopeResolver
from apps.api.main import create_app
from tests.backend.test_drawing_plan_main_wiring_review import _scope


def test_product_app_preserves_explicit_empty_plan_without_hiding_missing_sequence():
    service = SequenceService(store=InMemorySequenceStore())
    app = create_app(auth_resolver=FakeScopeResolver(_scope()), sequence_store=service)
    with TestClient(app) as client:
        created = client.post("/api/v1/sequences", json={
            "id": "seq_empty_drawing_product_review", "title": "合成の初回計画",
            "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_empty_review", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
        })
        assert created.status_code == 201, created.text
        base = "/api/v1/sequences/seq_empty_drawing_product_review/drawing-plan"
        response = client.get(base)
        assert response.status_code == 404
        assert response.json() == {"detail": "Drawing plan is not saved for this sequence"}
        missing = client.get("/api/v1/sequences/seq_missing_review/drawing-plan")
        assert missing.status_code == 404
        assert missing.json().get("detail") != "Drawing plan is not saved for this sequence"
        assert missing.json()["error"]["code"] == "not_found"
        assert client.get(base + "/plan").status_code == 405
