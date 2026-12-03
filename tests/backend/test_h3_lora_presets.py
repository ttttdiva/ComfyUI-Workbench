from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3_lora_presets import H3LoraInventory
from generation_studio.image_recommendations import recommendation_definitions_from_metadata
from generation_studio.preset import InMemoryPresetStore

from apps.api.h3_lora_preset_routes import create_h3_lora_preset_router


def _scope(*, workspace: str = "wsp_h3_lora01", project: str = "prj_h3_lora01", principal: str = "prn_h3_lora01", role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=principal,
        session_id=opaque_id("ses"),
        workspace_id=workspace,
        project_id=project,
        role=role,
    )


def _app(scope: ScopeContext, store: InMemoryPresetStore, inventory: dict[str, Any], catalog_source: dict[str, Any] | None = None) -> FastAPI:
    app = FastAPI()
    state = SimpleNamespace(preset_store=store)

    async def scope_dependency() -> ScopeContext:
        return scope

    async def inventory_provider() -> H3LoraInventory:
        return H3LoraInventory(
            frozenset(inventory["ids"]),
            available=inventory["available"],
            labels=inventory.get("labels", {}),
        )

    app.include_router(create_h3_lora_preset_router(
        state=state,
        scope_dependency=scope_dependency,
        inventory_provider=inventory_provider,
        catalog_source_loader=(lambda: catalog_source) if catalog_source is not None else None,
    ))
    return app


def test_h3_lora_combo_http_save_reload_and_apply_keeps_revision_shape() -> None:
    scope = _scope()
    live = {"ids": {"wad_h3_lora0001", "wad_h3_lora0002"}, "available": True}
    store = InMemoryPresetStore()
    with TestClient(_app(scope, store, live)) as client:
        response = client.post("/api/v1/h3/lora-presets", json={
            "name": "Soft motion",
            "description": "User-selected mix",
            "loras": [
                {"adapter_id": "wad_h3_lora0001", "strength": 0.35},
                {"adapter_id": "wad_h3_lora0002", "strength": 1},
            ],
        })
        assert response.status_code == 201, response.text
        saved = response.json()
        assert saved["revision"] == 1
        assert saved["loras"] == [
            {"adapter_id": "wad_h3_lora0001", "strength": 0.35},
            {"adapter_id": "wad_h3_lora0002", "strength": 1.0},
        ]
        assert saved["recipe_kind"] == "user_h3_lora_combo"
        assert "recommendation" not in saved["loras"][0]

        listed = client.get("/api/v1/h3/lora-presets")
        assert listed.status_code == 200, listed.text
        assert listed.json()["total"] == 1
        preset_id = listed.json()["items"][0]["preset_id"]
        reloaded = client.get(f"/api/v1/h3/lora-presets/{preset_id}")
        assert reloaded.status_code == 200, reloaded.text
        applied = client.post(f"/api/v1/h3/lora-presets/{preset_id}/apply")
        assert applied.status_code == 200, applied.text
        assert applied.json()["loras"] == saved["loras"]

        row = store.get(scope, preset_id)
        assert row.revision == 1
        assert row.generation_settings == {"loras": [
            {"adapter_id": "wad_h3_lora0001", "strength": 0.35},
            {"adapter_id": "wad_h3_lora0002", "strength": 1.0},
        ]}
        assert row.prompt == ""
        assert row.image_settings == {}
        assert row.metadata["kind"] == "h3_lora_combo"
        assert row.metadata["recipe_origin"] == "user"
        assert row.metadata["recommendation"] is False


def test_h3_lora_combo_scoping_and_read_only_save_boundary() -> None:
    owner = _scope()
    live = {"ids": {"wad_h3_lora0001"}, "available": True}
    store = InMemoryPresetStore()
    with TestClient(_app(owner, store, live)) as client:
        created = client.post("/api/v1/h3/lora-presets", json={"name": "Owner", "loras": [{"adapter_id": "wad_h3_lora0001", "strength": 1}]})
        assert created.status_code == 201, created.text
        preset_id = created.json()["preset_id"]

    viewer = owner.model_copy(update={"role": MembershipRole.VIEWER})
    with TestClient(_app(viewer, store, live)) as client:
        assert client.get("/api/v1/h3/lora-presets").status_code == 200
        denied = client.post("/api/v1/h3/lora-presets", json={"name": "Denied", "loras": [{"adapter_id": "wad_h3_lora0001", "strength": 1}]})
        assert denied.status_code == 403, denied.text

    other = _scope(workspace="wsp_other_h3", project="prj_other_h3", principal="prn_other_h3")
    with TestClient(_app(other, store, live)) as client:
        assert client.get("/api/v1/h3/lora-presets").json()["items"] == []
        assert client.get(f"/api/v1/h3/lora-presets/{preset_id}").status_code == 404


def test_h3_lora_combo_rejects_duplicate_invalid_and_missing_live_lora_without_dropping_saved_row() -> None:
    scope = _scope()
    live = {"ids": {"wad_h3_lora0001", "wad_h3_lora0002"}, "available": True}
    store = InMemoryPresetStore()
    with TestClient(_app(scope, store, live)) as client:
        duplicate = client.post("/api/v1/h3/lora-presets", json={"name": "Duplicate", "loras": [
            {"adapter_id": "wad_h3_lora0001", "strength": 1},
            {"adapter_id": "wad_h3_lora0001", "strength": 0.5},
        ]})
        assert duplicate.status_code == 422

        bad_strength = client.post("/api/v1/h3/lora-presets", json={"name": "Bad", "loras": [{"adapter_id": "wad_h3_lora0001", "strength": 2.1}]})
        assert bad_strength.status_code == 422

        huge_strength = 10 ** 4000
        huge = client.post("/api/v1/h3/lora-presets", json={"name": "Huge", "loras": [{"adapter_id": "wad_h3_lora0001", "strength": huge_strength}]})
        assert huge.status_code == 422, huge.text
        assert str(huge_strength) not in huge.text

        saved = client.post("/api/v1/h3/lora-presets", json={"name": "Will become stale", "loras": [{"adapter_id": "wad_h3_lora0002", "strength": 0.75}]})
        assert saved.status_code == 201, saved.text
        preset_id = saved.json()["preset_id"]

        live["ids"].remove("wad_h3_lora0002")
        listed = client.get("/api/v1/h3/lora-presets")
        assert listed.status_code == 200, listed.text
        item = listed.json()["items"][0]
        assert item["stale"] is True
        assert item["missing_adapter_ids"] == ["wad_h3_lora0002"]
        assert listed.json()["total"] == 1

        applied = client.post(f"/api/v1/h3/lora-presets/{preset_id}/apply")
        assert applied.status_code == 409, applied.text
        assert applied.json()["detail"]["code"] == "h3_lora_inventory_stale"
        assert applied.json()["detail"]["missing_adapter_ids"] == ["wad_h3_lora0002"]


def test_h3_lora_combo_deleted_preset_is_not_resurrected() -> None:
    scope = _scope()
    live = {"ids": {"wad_h3_lora0001"}, "available": True}
    store = InMemoryPresetStore()
    with TestClient(_app(scope, store, live)) as client:
        created = client.post("/api/v1/h3/lora-presets", json={"name": "Delete me", "loras": [{"adapter_id": "wad_h3_lora0001", "strength": 1}]})
        assert created.status_code == 201, created.text
        preset_id = created.json()["preset_id"]
        assert store.delete(scope, preset_id)["deleted"] is True
        assert client.get(f"/api/v1/h3/lora-presets/{preset_id}").status_code == 404
        assert client.get("/api/v1/h3/lora-presets").json()["items"] == []


def test_h3_lora_combo_keeps_empty_inventory_state_explicit() -> None:
    scope = _scope()
    live = {"ids": set(), "available": False}
    with TestClient(_app(scope, InMemoryPresetStore(), live)) as client:
        listed = client.get("/api/v1/h3/lora-presets")
        assert listed.status_code == 200, listed.text
        assert listed.json()["inventory_available"] is False
        saved = client.post("/api/v1/h3/lora-presets", json={"name": "Unavailable", "loras": []})
        assert saved.status_code == 503, saved.text
        assert saved.json()["detail"]["code"] == "h3_lora_inventory_unavailable"


def test_h3_lora_catalog_resolves_exact_names_and_imports_common_recommendation_and_combo() -> None:
    scope = _scope()
    source = {
        "schema": "h3-nsfw-lora-notes/v1",
        "loras": [
            {"filename_hint": "Alpha", "label": "Alpha", "trigger": "neutral trigger", "strength": 0.7, "notes": "neutral note"},
            {"filename_hint": "Shared", "label": "Shared A", "trigger": "shared a", "strength": 0.5, "notes": ""},
            {"filename_hint": "Shared", "label": "Shared B", "trigger": "shared b", "strength": 0.6, "notes": ""},
            {"filename_hint": "Missing", "label": "Missing", "trigger": "missing", "strength": 0.4, "notes": ""},
        ],
        "combinations": [
            {"id": "alpha-combo", "members": ["Alpha"], "use": "neutral use"},
            {"id": "shared-combo", "members": ["Shared"], "use": "ambiguous use"},
            {"id": "missing-combo", "members": ["Missing"], "use": "missing use"},
        ],
        "templates": [{"id": "neutral-template", "label": "Neutral", "prompt": "neutral prompt"}],
    }
    alpha_id = "wad_h3_alpha0001"
    shared_a = "wad_h3_shared0001"
    shared_b = "wad_h3_shared0002"
    inventory = {
        "ids": {alpha_id, shared_a, shared_b},
        "available": True,
        "labels": {
            alpha_id: ("folder/Alpha.safetensors",),
            shared_a: ("Shared.safetensors",),
            shared_b: ("Shared.safetensors",),
        },
    }
    store = InMemoryPresetStore()
    with TestClient(_app(scope, store, inventory, source)) as client:
        catalog_response = client.get("/api/v1/h3/lora-presets/catalog")
        assert catalog_response.status_code == 200, catalog_response.text
        catalog = catalog_response.json()
        assert catalog["available"] is True
        assert catalog["origin"] == "配置済み設定・未検証"
        assert len(catalog["revision"]) == 64
        alpha = next(item for item in catalog["loras"] if item["label"] == "Alpha")
        assert alpha["status"] == "available"
        assert alpha["adapter_id"] == alpha_id
        assert all("filename_hint" not in item for item in catalog["loras"])
        assert sum(item["status"] == "candidate_unavailable" for item in catalog["loras"]) == 3
        assert {item["reason"] for item in catalog["combinations"] if item["status"] == "candidate_unavailable"} == {"member_ambiguous", "filename_not_found"}

        alpha_import = client.post("/api/v1/h3/lora-presets/catalog/import-recommendation", json={"candidate_id": alpha["candidate_id"]})
        assert alpha_import.status_code == 201, alpha_import.text
        imported_row = store.get(scope, alpha_import.json()["preset_id"])
        assert alpha_import.json()["checksum"] == imported_row.checksum
        definitions = recommendation_definitions_from_metadata(imported_row.metadata)
        assert len(definitions) == 1
        assert definitions[0].resource_kind == "lora"
        assert definitions[0].resource_id == alpha_id
        assert definitions[0].source_ref is None
        assert definitions[0].revision == catalog["revision"]
        assert definitions[0].settings == {"strength": 0.7}
        assert definitions[0].positive_prompt == "neutral trigger"
        assert imported_row.prompt == ""
        assert imported_row.image_settings == {}
        assert imported_row.generation_settings == {}
        assert imported_row.metadata["origin"] == "配置済み設定・未検証"

        alpha_combo = next(item for item in catalog["combinations"] if item["label"] == "alpha-combo")
        combo_import = client.post("/api/v1/h3/lora-presets/catalog/import-combination", json={"candidate_id": alpha_combo["candidate_id"]})
        assert combo_import.status_code == 201, combo_import.text
        combo_row = store.get(scope, combo_import.json()["preset_id"])
        assert combo_row.generation_settings == {"loras": [{"adapter_id": alpha_id, "strength": 0.7}]}
        assert combo_row.metadata["recipe_origin"] == "configured_unverified_import"
        assert combo_row.metadata["catalog_recommendation_origin"] == "配置済み設定・未検証"
        assert client.post("/api/v1/h3/lora-presets/catalog/import-combination", json={"candidate_id": next(item for item in catalog["combinations"] if item["label"] == "missing-combo")["candidate_id"]}).status_code == 409


def test_h3_lora_catalog_empty_or_invalid_source_is_visible_without_count_only_import() -> None:
    scope = _scope()
    inventory = {"ids": {"wad_h3_alpha0001"}, "available": True, "labels": {"wad_h3_alpha0001": ("Alpha.safetensors",)}}
    store = InMemoryPresetStore()
    for source in (
        {"schema": "h3-nsfw-lora-notes/v1", "loras": [], "combinations": [], "templates": []},
        {"schema": "unexpected/v1", "loras": [], "combinations": [], "templates": []},
    ):
        with TestClient(_app(scope, store, inventory, source)) as client:
            response = client.get("/api/v1/h3/lora-presets/catalog")
            assert response.status_code == 200, response.text
            body = response.json()
            assert body["available"] is False
            assert body["loras"] == []
            assert body["combinations"] == []
            assert body["templates"] == []


def test_h3_lora_catalog_invalid_entry_remains_visible_and_cannot_import() -> None:
    scope = _scope()
    source = {
        "schema": "h3-nsfw-lora-notes/v1",
        "loras": [{"filename_hint": "Broken", "label": "Broken"}],
        "combinations": [],
        "templates": [],
    }
    inventory = {"ids": set(), "available": True, "labels": {}}
    with TestClient(_app(scope, InMemoryPresetStore(), inventory, source)) as client:
        catalog = client.get("/api/v1/h3/lora-presets/catalog").json()
        assert catalog["available"] is True
        assert catalog["loras"][0]["status"] == "candidate_unavailable"
        assert catalog["loras"][0]["reason"] == "invalid_source_entry"
        response = client.post("/api/v1/h3/lora-presets/catalog/import-recommendation", json={"candidate_id": catalog["loras"][0]["candidate_id"]})
        assert response.status_code == 409
