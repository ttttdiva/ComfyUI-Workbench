from fastapi import FastAPI
from fastapi.testclient import TestClient
from types import SimpleNamespace

from apps.api.variation_program_routes import create_variation_program_router
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.variation_program import PromptComponentRevisionInput, _sha, compute_prompt_component_revision_checksum
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore


def _client(core_store=None):
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
                         workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    app = FastAPI()
    app.state.studio = SimpleNamespace(core_store=core_store)
    app.include_router(create_variation_program_router(InMemoryPromptProgramStore(core_store=core_store), lambda: scope))
    return TestClient(app)


def _material(name, handle, **extra):
    return {"component_kind": "fragment", "namespace_path": f"materials/{name}",
            "label": name, "material_category": "character", "handle": handle,
            "natural_text": "A person stands.", "idempotency_key": f"material-{name}-001", **extra}


def test_variation_material_checksum_keeps_old_empty_payload():
    base = PromptComponentRevisionInput(label="sample", template_source="tag", default_category="subject")
    old_payload = base.model_dump(mode="json", exclude={"natural_text", "reference_assets", "provenance"})
    assert compute_prompt_component_revision_checksum(base) == _sha(old_payload)
    asset = {"asset_id": "ast_example01", "checksum": "a" * 64, "role": "primary"}
    assert compute_prompt_component_revision_checksum(PromptComponentRevisionInput.model_validate({**base.model_dump(), "reference_assets": [asset]})) != _sha(old_payload)
    assert compute_prompt_component_revision_checksum(base.model_copy(update={"provenance": {"title": {"model_id": "test"}}})) != _sha(old_payload)


def test_variation_material_mentions_patch_and_collision():
    client = _client()
    created = client.post("/api/v1/variation-components", json=_material("Alice", "Ａｌｉｃｅ", aliases=["少女"]))
    assert created.status_code == 201, created.text
    body = created.json()
    component_id = body["component_id"]
    revision_id = body["latest_revision_id"]
    assert body["handle"] == "Alice"
    assert body["material_category"] == "character"
    assert body["aliases"] == ["少女"]
    assert body["latest_revision"]["natural_text"] == "A person stands."

    duplicate = client.post("/api/v1/variation-components", json=_material("Bob", "alice"))
    assert duplicate.status_code == 409
    found = client.get("/api/v1/variation-components/mentions", params={"q": "少女", "category": "character"})
    assert found.status_code == 200, found.text
    assert found.json()[0]["component_id"] == component_id
    assert found.json()[0]["primary_asset_id"] is None
    assert client.get("/api/v1/variation-components/mentions", params={"q": "alice", "category": "style"}).json() == []
    changed = client.patch(f"/api/v1/variation-components/{component_id}", json={"handle": "人物", "aliases": ["新名"]})
    assert changed.status_code == 200, changed.text
    assert changed.json()["latest_revision_id"] == revision_id
    resolved = client.post("/api/v1/variation-components/resolve-mentions", json={"handles": ["人物", "missing"]})
    assert resolved.status_code == 200, resolved.text
    assert resolved.json()["unresolved"] == ["missing"]
    assert resolved.json()["items"][0]["component_id"] == component_id


def test_mentions_exclude_components_without_handles():
    client = _client()
    legacy = client.post("/api/v1/variation-components", json={"component_kind": "fragment", "namespace_path": "legacy/example", "label": "Legacy Example", "template_source": "tag", "default_category": "subject", "idempotency_key": "legacy-example-001"})
    assert legacy.status_code == 201, legacy.text
    material = client.post("/api/v1/variation-components", json=_material("Alice", "alice"))
    assert material.status_code == 201, material.text
    assert [row["handle"] for row in client.get("/api/v1/variation-components/mentions").json()] == ["alice"]
    assert client.get("/api/v1/variation-components/mentions", params={"q": "Legacy"}).json() == []


def test_variation_material_handle_validation_and_legacy_content_rules():
    client = _client()
    for index, handle in enumerate(("bad handle", "bad@handle", "bad/handle", "bad\nhandle")):
        response = client.post("/api/v1/variation-components", json=_material(f"invalid{index}", handle))
        assert response.status_code == 422
    legacy = _material("Legacy", "legacy", material_category=None)
    assert client.post("/api/v1/variation-components", json=legacy).status_code == 422
    empty_material = _material("Empty", "empty", natural_text="")
    assert client.post("/api/v1/variation-components", json=empty_material).status_code == 422


def test_variation_reference_assets_are_scoped_checked_and_immutable():
    class Assets:
        async def get_asset(self, scope, asset_id):
            if asset_id == "ast_allowed":
                return {"checksum": "a" * 64}
            return None

    client = _client(Assets())
    asset = {"asset_id": "ast_allowed", "checksum": "a" * 64, "role": "primary", "label": "portrait"}
    payload = _material("Portrait", "portrait", natural_text="", reference_assets=[asset], provenance={"title": {"model_id": "example"}})
    created = client.post("/api/v1/variation-components", json=payload)
    assert created.status_code == 201, created.text
    row = created.json()
    assert row["latest_revision"]["reference_assets"][0]["asset_id"] == "ast_allowed"
    assert row["latest_revision"]["provenance"] == {"title": {"model_id": "example"}}
    mention = client.get("/api/v1/variation-components/mentions", params={"q": "portrait"}).json()
    assert mention[0]["primary_asset_id"] == "ast_allowed"

    for name, references in (
        ("missing", [{**asset, "asset_id": "ast_other_project"}]),
        ("checksum", [{**asset, "checksum": "b" * 64}]),
        ("duplicate", [asset, asset]),
        ("too_many", [{**asset, "asset_id": f"ast_{i}"} for i in range(17)]),
    ):
        rejected = client.post("/api/v1/variation-components", json=_material(name, name, reference_assets=references))
        assert rejected.status_code in (400, 422), rejected.text


def test_variation_material_revision_validation_and_casefold():
    client = _client()
    created = client.post("/api/v1/variation-components", json=_material("Sharp", "Straße"))
    assert created.status_code == 201, created.text
    assert client.post("/api/v1/variation-components", json=_material("Other", "STRASSE")).status_code == 409
    component_id = created.json()["component_id"]
    revision = client.post(f"/api/v1/variation-components/{component_id}/revisions", json={
        "expected_latest_revision_id": created.json()["latest_revision_id"], "label": "Updated", "natural_text": "新しい説明", "idempotency_key": "revision-material-001",
        "provenance": {"caption": {"source": "local"}},
    })
    assert revision.status_code == 201, revision.text
    assert revision.json()["latest_revision"]["provenance"] == {"caption": {"source": "local"}}
    assert revision.json()["latest_revision"]["natural_text"] == "新しい説明"

def test_outfit_material_has_independent_role_and_category():
    client = _client()
    created = client.post("/api/v1/variation-components", json={
        "component_kind": "selectable", "role_id": "outfit",
        "namespace_path": "materials/wardrobe/raincoat", "label": "Raincoat",
        "material_category": "outfit", "handle": "raincoat",
        "template_source": "yellow raincoat", "default_category": "positive",
        "natural_text": "yellow raincoat", "idempotency_key": "wardrobe-fixture-001",
    })
    assert created.status_code == 201, created.text
    item = created.json()
    assert item["role_id"] == "outfit"
    assert item["material_category"] == "outfit"
    assert client.get("/api/v1/variation-components/mentions", params={"q": "raincoat", "category": "outfit"}).json()[0]["component_id"] == item["component_id"]
    assert client.get("/api/v1/variation-components/mentions", params={"q": "raincoat", "category": "character"}).json() == []
