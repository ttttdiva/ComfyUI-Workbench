"""素材タイトルの制約とエラー envelope の契約。"""
import importlib

from fastapi import HTTPException
from fastapi.testclient import TestClient


def test_material_title_constraints(monkeypatch):
    migration = importlib.import_module("db.migrations.versions.0073_material_title_purpose")
    statements = []
    monkeypatch.setattr(migration.op, "execute", statements.append)
    migration.upgrade()
    assert migration.down_revision == "0072_material_reference_assets"
    assert len(statements) == 6
    assert all(name in " ".join(statements) for name in ("ck_llm_job_purpose", "ck_llm_job_media", "ck_llm_job_media_purpose"))
    assert "'material_title'" in statements[3] and "'material_title'" in statements[5]
    statements.clear()
    migration.downgrade()
    assert "'material_title'" not in " ".join(statements[1:])
    assert "'manga_plan'" in statements[-1]


def test_material_typed_error_envelope():
    from apps.api.main import create_app
    app = create_app()

    @app.get("/api/v1/materials/test-envelope")
    def error():
        raise HTTPException(status_code=422, detail={"code": "assistant_external_egress_not_allowed", "message": "この provider は外部 egress を受け付けません"})

    with TestClient(app) as client:
        response = client.get("/api/v1/materials/test-envelope")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "assistant_external_egress_not_allowed"
    assert response.json()["error"]["message"] == "この provider は外部 egress を受け付けません"
