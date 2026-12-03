from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.preset_routes import create_preset_router
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.preset import InMemoryPresetStore


def test_preset_router_supports_sparse_patch_and_fail_closed_conflict() -> None:
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    app = FastAPI()
    app.include_router(create_preset_router(InMemoryPresetStore(), lambda: scope))
    client = TestClient(app)
    created = client.post("/api/v1/presets", json={"name": "Base", "image_settings": {"steps": 20}})
    assert created.status_code == 201
    preset_id = created.json()["preset_id"]
    updated = client.patch(f"/api/v1/presets/{preset_id}?expected_revision=1", json={"image_settings": {"cfg": 6}})
    assert updated.status_code == 200
    assert updated.json()["image_settings"] == {"steps": 20, "cfg": 6}
    stale = client.patch(f"/api/v1/presets/{preset_id}?expected_revision=1", json={"name": "stale"})
    assert stale.status_code == 409


def test_preset_router_resolve_static_route_is_not_treated_as_id() -> None:
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    store = InMemoryPresetStore()
    app = FastAPI()
    app.include_router(create_preset_router(store, lambda: scope))
    client = TestClient(app)
    created = client.post("/api/v1/presets", json={"name": "Base", "prompt": {"positive": "a"}}).json()
    response = client.post("/api/v1/presets/resolve", json={"preset_ids": [created["preset_id"]], "local_override": {"prompt": {"positive": "local"}}})
    assert response.status_code == 200
    assert response.json()["prompt"] == {"positive": "local"}
