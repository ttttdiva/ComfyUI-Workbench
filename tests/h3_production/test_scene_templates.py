"""H3 Scene Template HTTP contract using the existing Preset store."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from generation_studio import h3_scene_templates
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.preset import InMemoryPresetStore

from apps.api.h3_production_routes import BASE, create_h3_production_router


class ProfilePins:
    def __init__(self, frame_lengths: list[int] | None = None):
        self.frame_lengths = frame_lengths or [56, 124]

    def get(self, scope, profile_id):
        if profile_id != "profile":
            raise ValueError("unknown profile")
        return SimpleNamespace(frame_lengths=self.frame_lengths)


@pytest.fixture
def scene_template_app():
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    scope_holder = SimpleNamespace(value=scope)
    store = InMemoryPresetStore()
    service = SimpleNamespace(profiles=ProfilePins())
    app = FastAPI()
    app.include_router(
        create_h3_production_router(
            state=SimpleNamespace(preset_store=store),
            scope_dependency=lambda: scope_holder.value,
            service=service,
        )
    )
    return app, scope_holder, store, service


def current_draft(*, frame_count: int = 124) -> dict:
    return {
        "title": "現在の制作",
        "brief": "continuity",
        "profile_id": "profile",
        "scenes": [
            {
                "scene_id": "shot_current01",
                "title": "Current",
                "prompt": "existing prompt",
                "frame_count": frame_count,
                "seed": "19",
                "references": [
                    {
                        "reference_id": "h3ref_" + "a" * 32,
                        "revision": 1,
                        "strength": 1,
                    }
                ],
            }
        ],
    }


@pytest.mark.asyncio
async def test_scene_template_save_reload_apply_uses_preset_and_new_scene_ids(scene_template_app):
    app, _scope_holder, _store, _service = scene_template_app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        saved = await client.post(
            BASE + "/scene-templates",
            json={"name": "Opening", "draft": current_draft(), "idempotency_key": "template-save-01"},
        )
        assert saved.status_code == 201, saved.text
        template = saved.json()
        assert template["schema_version"] == 1
        assert template["scenes"] == [{"title": "Current", "prompt": "existing prompt", "frame_count": 124, "seed": "19"}]
        assert "profile_id" not in template and "references" not in saved.text

        rows = await client.get(BASE + "/scene-templates")
        assert rows.status_code == 200
        assert [row["preset_id"] for row in rows.json()] == [template["preset_id"]]
        detail = await client.get(BASE + f"/scene-templates/{template['preset_id']}")
        assert detail.status_code == 200
        assert detail.json()["revision_id"] == template["revision_id"]

        applied = await client.post(
            BASE + f"/scene-templates/{template['preset_id']}/apply",
            json={"draft": current_draft()},
        )
        assert applied.status_code == 200, applied.text
        result = applied.json()
        assert result["draft"]["profile_id"] == "profile"
        assert result["draft"]["scenes"][0]["scene_id"] != "shot_current01"
        assert result["draft"]["scenes"][0]["references"] == []
        assert result["draft"]["scenes"][0]["frame_count"] == 124


@pytest.mark.asyncio
async def test_scene_template_empty_state_and_stale_read_only_guards(scene_template_app):
    app, scope_holder, _store, _service = scene_template_app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        empty = await client.get(BASE + "/scene-templates")
        assert empty.status_code == 200 and empty.json() == []
        created = await client.post(
            BASE + "/scene-templates",
            json={"name": "Opening", "draft": current_draft(), "idempotency_key": "template-save-02"},
        )
        template = created.json()
        stale = await client.post(
            BASE + "/scene-templates",
            json={
                "name": "Stale",
                "preset_id": template["preset_id"],
                "expected_revision": template["revision"] + 1,
                "draft": current_draft(),
                "idempotency_key": "template-save-03",
            },
        )
        assert stale.status_code == 409
        assert stale.json()["detail"]["code"] == "scene_template_revision_conflict"

        scope_holder.value = scope_holder.value.model_copy(update={"role": MembershipRole.VIEWER})
        read_only_save = await client.post(
            BASE + "/scene-templates",
            json={"name": "Viewer", "draft": current_draft(), "idempotency_key": "template-save-04"},
        )
        assert read_only_save.status_code == 403
        assert (await client.get(BASE + "/scene-templates")).status_code == 200
        assert (await client.get(BASE + f"/scene-templates/{template['preset_id']}")).status_code == 200


@pytest.mark.asyncio
async def test_scene_template_apply_rejects_current_profile_frame_contract(scene_template_app):
    app, _scope, _store, service = scene_template_app
    service.profiles = ProfilePins([56])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        created = await client.post(
            BASE + "/scene-templates",
            json={"name": "Long", "draft": current_draft(frame_count=124), "idempotency_key": "template-save-05"},
        )
        template = created.json()
        response = await client.post(
            BASE + f"/scene-templates/{template['preset_id']}/apply",
            json={"draft": current_draft(frame_count=56)},
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "duration_unsupported"


@pytest.mark.asyncio
async def test_scene_template_retains_generic_preset_path_validation(scene_template_app):
    app, _scope_holder, _store, _service = scene_template_app
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.post(
            BASE + "/scene-templates",
            json={
                "name": "Unsafe",
                "scenes": [{"title": "Scene", "prompt": "C:\\private\\graph.json", "frame_count": 124, "seed": "0"}],
                "idempotency_key": "template-save-06",
            },
        )
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "scene_template_invalid"


@pytest.mark.asyncio
async def test_bundled_candidates_require_explicit_read_and_import_into_existing_preset_store(scene_template_app, monkeypatch, tmp_path):
    app, _scope_holder, _store, _service = scene_template_app
    source = tmp_path / "scene_templates.json"
    source.write_text(json.dumps({
        "schema_version": 1,
        "templates": [{"name": "Bundled Opening", "description": "trusted candidate", "scenes": [{
            "title": "Candidate Scene", "prompt": "snow", "frame_count": 124, "seed": "7"
        }]}],
    }), encoding="utf-8")
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_BUNDLED_TEMPLATE_PATH", source)
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_LORA_NOTES_PATH", tmp_path / "missing-notes.json")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        candidates = await client.get(BASE + "/scene-template-candidates")
        assert candidates.status_code == 200
        candidate = candidates.json()[0]
        assert candidate["name"] == "Bundled Opening"
        assert "scene_templates.json" not in candidates.text
        imported = await client.post(BASE + f"/scene-template-candidates/{candidate['candidate_id']}/import", json={"idempotency_key": "candidate-import-01"})
        assert imported.status_code == 201, imported.text
        assert imported.json()["name"] == "Bundled Opening"
        assert (await client.get(BASE + "/scene-templates")).json()[0]["scenes"][0]["title"] == "Candidate Scene"


@pytest.mark.asyncio
async def test_bundled_candidates_missing_source_is_empty(scene_template_app, monkeypatch, tmp_path):
    app, _scope_holder, _store, _service = scene_template_app
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_BUNDLED_TEMPLATE_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_LORA_NOTES_PATH", tmp_path / "missing-notes.json")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.get(BASE + "/scene-template-candidates")
        assert response.status_code == 200
        assert response.json() == []


@pytest.mark.asyncio
async def test_handoff_prompt_candidate_imports_one_scene_with_current_frame_seed_and_profile(scene_template_app, monkeypatch, tmp_path):
    app, _scope_holder, _store, _service = scene_template_app
    structured = tmp_path / "missing-structured.json"
    notes = tmp_path / "h3_nsfw_lora_notes.json"
    notes.write_text(json.dumps({
        "schema": "h3-nsfw-lora-notes/v1",
        "description": "neutral injected source",
        "loras": [],
        "combinations": [],
        "templates": [{"id": "neutral", "label": "Neutral prompt", "prompt": "neutral source prompt"}],
    }), encoding="utf-8")
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_BUNDLED_TEMPLATE_PATH", structured)
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_LORA_NOTES_PATH", notes)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        candidates = await client.get(BASE + "/scene-template-candidates")
        assert candidates.status_code == 200
        candidate = next(item for item in candidates.json() if item["origin"] == "h3_nsfw_lora_notes")
        assert candidate["candidate_type"] == "prompt_only"
        assert candidate["composition_status"] == "interval_unspecified"
        assert candidate["scenes"] == []
        imported = await client.post(BASE + f"/scene-template-candidates/{candidate['candidate_id']}/import", json={
            "frame_count": 56, "seed": "31", "idempotency_key": "candidate-import-neutral-01",
        })
        assert imported.status_code == 201, imported.text
        template = imported.json()
        assert len(template["scenes"]) == 1
        assert template["scenes"][0]["frame_count"] == 56
        assert template["scenes"][0]["seed"] == "31"
        applied = await client.post(BASE + f"/scene-templates/{template['preset_id']}/apply", json={"draft": current_draft(frame_count=56)})
        assert applied.status_code == 200, applied.text
        assert applied.json()["draft"]["profile_id"] == "profile"
        assert applied.json()["draft"]["scenes"][0]["frame_count"] == 56
        assert applied.json()["draft"]["scenes"][0]["seed"] == "31"


@pytest.mark.asyncio
async def test_malformed_bundled_candidates_are_visible_without_source_details(scene_template_app, monkeypatch, tmp_path):
    app, _scope_holder, _store, _service = scene_template_app
    source = tmp_path / "scene_templates.json"
    source.write_text("{not-json", encoding="utf-8")
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_BUNDLED_TEMPLATE_PATH", source)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.get(BASE + "/scene-template-candidates")
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "scene_template_source_invalid"
        assert "scene_templates.json" not in response.text
        assert "not-json" not in response.text
        source.write_text(json.dumps({
            "schema_version": 1,
            "templates": [{"name": "Unsafe", "scenes": [{"title": "Scene", "prompt": "C:\\private\\graph.json", "frame_count": 124, "seed": "0"}]}],
        }), encoding="utf-8")
        unsafe = await client.get(BASE + "/scene-template-candidates")
        assert unsafe.status_code == 422
        assert unsafe.json()["detail"]["code"] == "scene_template_source_invalid"
        assert "C:\\private" not in unsafe.text


@pytest.mark.asyncio
async def test_empty_bundled_candidate_is_rejected_as_visible_source_error(scene_template_app, monkeypatch, tmp_path):
    app, _scope_holder, _store, _service = scene_template_app
    source = tmp_path / "scene_templates.json"
    source.write_text(json.dumps({
        "schema_version": 1,
        "templates": [{"name": "Empty", "scenes": []}],
    }), encoding="utf-8")
    monkeypatch.setattr(h3_scene_templates, "DEFAULT_BUNDLED_TEMPLATE_PATH", source)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.get(BASE + "/scene-template-candidates")
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "scene_template_source_invalid"
        assert "scene_templates.json" not in response.text


@pytest.mark.asyncio
async def test_empty_draft_scenes_are_rejected_before_preset_save(scene_template_app):
    app, _scope_holder, _store, _service = scene_template_app
    empty = current_draft()
    empty["scenes"] = []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.post(BASE + "/scene-templates", json={
            "name": "Empty draft", "draft": empty, "idempotency_key": "template-empty-01",
        })
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "scene_required"
