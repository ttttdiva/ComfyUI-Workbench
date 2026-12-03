"""通常画像の素材選択に繋がるAPI・不変revision・scope境界。"""

import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.character_catalog import InMemoryCharacterCatalogStore
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore

from apps.api.character_catalog_routes import create_character_catalog_router


def _scope(**changes):
    return ScopeContext(
        principal_id="prn_cataloguser",
        session_id="ses_cataloguser",
        workspace_id="wsp_catalogtest",
        project_id="prj_catalogtest",
        role=MembershipRole.OWNER,
    ).model_copy(update=changes)


def _client():
    store, components = InMemoryCharacterCatalogStore(), InMemoryPromptProgramStore()
    state = {"scope": _scope()}
    app = FastAPI()
    app.include_router(create_character_catalog_router(store, components, lambda: state["scope"]))
    return TestClient(app), state, store, components


def _import(client):
    content = json.dumps(
        {
            "source": "danbooru",
            "work": {"danbooru_tag": "fate/stay_night"},
            "characters": [
                {"danbooru_tag": "saber_(fate/stay_night)", "post_count": 55, "overlap": 0.7}
            ],
        }
    )
    preview = client.post(
        "/api/v1/character-catalog/imports/preview",
        json={"format": "candidate_json", "content": content},
    )
    assert preview.status_code == 200, preview.text
    preview = preview.json()
    assert preview["errors"] == []
    payload = {
        "checksum": preview["checksum"],
        "selected_candidate_ids": [preview["candidates"][0]["candidate_id"]],
        "idempotency_key": "catalog-import-01",
    }
    response = client.post(
        f"/api/v1/character-catalog/imports/{preview['preview_id']}/commit", json=payload
    )
    assert response.status_code == 200, response.text
    return preview, payload


def test_import_select_reselect_preserves_component_revision_and_canonical_tags():
    client, state, _store, components = _client()
    _preview, _commit = _import(client)
    character = client.get("/api/v1/character-catalog/characters").json()["items"][0]
    assert character["canonical_tag"] == "saber_(fate/stay_night)"
    payload = {
        "work_id": character["works"][0]["work_id"],
        "expected_project_id": state["scope"].project_id,
        "idempotency_key": "component-selection-01",
    }
    url = f"/api/v1/character-catalog/characters/{character['character_id']}/componentize"
    first = client.post(url, json=payload)
    assert first.status_code == 200, first.text
    value = first.json()
    revision = value["latest_revision"]
    assert revision["template_source"] == ""
    assert [item["template_source"] for item in revision["positive_segments"]] == [
        "saber_(fate/stay_night)",
        "fate/stay_night",
    ]
    assert all(item["literal_tag"] is True for item in revision["positive_segments"])
    payload["idempotency_key"] = "component-selection-02"
    again = client.post(url, json=payload).json()
    assert again["latest_revision_id"] == value["latest_revision_id"]
    assert again["latest_revision"]["checksum"] == revision["checksum"]
    state["scope"] = _scope(project_id="prj_catalogother")
    rejected = client.post(url, json=payload)
    assert rejected.status_code == 409
    assert rejected.json()["detail"]["code"] == "catalog_project_changed"
    assert len(components._components) == 1
    payload["expected_project_id"] = "prj_catalogother"
    assert client.post(url, json=payload).json()["component_id"] != value["component_id"]


def test_scope_permissions_and_strict_favorite():
    client, state, _, _ = _client()
    preview, commit = _import(client)
    character = client.get("/api/v1/character-catalog/characters").json()["items"][0]
    url = f"/api/v1/character-catalog/characters/{character['character_id']}/favorite"
    assert client.post(url, json={"favorite": "true"}).status_code == 422
    state["scope"] = _scope(role=MembershipRole.VIEWER)
    assert client.post(url, json={"favorite": True}).status_code == 403
    state["scope"] = _scope(workspace_id="wsp_catalogother")
    assert client.get("/api/v1/character-catalog/characters").json()["items"] == []
    assert client.post(url, json={"favorite": True}).status_code == 404
    assert (
        client.post(
            f"/api/v1/character-catalog/imports/{preview['preview_id']}/commit", json=commit
        ).status_code
        == 404
    )


def test_preview_has_no_effect_and_commit_is_idempotent():
    client, _, store, _ = _client()
    preview, commit = _import(client)
    url = f"/api/v1/character-catalog/imports/{preview['preview_id']}/commit"
    assert client.post(url, json=commit).json()["replayed"] is True
    changed = {**commit, "selected_candidate_ids": ["unknown"]}
    assert client.post(url, json=changed).status_code == 409
    invalid = client.post(
        "/api/v1/character-catalog/imports/preview",
        json={"format": "candidate_json", "content": "[]"},
    ).json()
    assert invalid["errors"]
    assert len(store.characters) == 1


def test_unavailable_store_fails_closed():
    app = FastAPI()
    app.include_router(create_character_catalog_router(object(), object(), lambda: _scope()))
    client = TestClient(app)
    assert client.get("/api/v1/character-catalog/works").status_code == 503


def test_full_app_wires_catalog_and_dictionary_with_authenticated_scope():
    from apps.api.main import create_app

    with TestClient(create_app(scope=_scope())) as client:
        assert client.get("/api/v1/character-catalog/works").json() == {"items": []}
        _import(client)
        characters = client.get("/api/v1/character-catalog/characters").json()["items"]
        assert len(characters) == 1
        suggestions = client.get("/api/v1/tag-dictionary/suggest", params={"q": "saber"})
        assert suggestions.status_code == 200
        assert suggestions.json()["items"][0]["name"] == "saber_(fate/stay_night)"
