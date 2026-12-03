"""画像Creationの推薦設定保存・再読込回帰。"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from generation_studio.assistant_editing import _safe_json
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import InMemoryPromptStore

from apps.api.main import create_app


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_image_recommendation_save",
        session_id="ses_image_recommendation_save",
        workspace_id="wsp_image_recommendation_save",
        project_id="prj_image_recommendation_save",
        role=MembershipRole.OWNER,
    )


def _recommendation_settings() -> dict[str, object]:
    return {
        "recommendation_switches": {
            "model": {"settingsEnabled": True, "promptEnabled": True},
            "loras": {},
        },
        "recommendation_edits": {
            "model:ims_image_recommendation": {
                "positivePrompt": "synthetic recommendation overlay",
                "negativePrompt": "synthetic recommendation negative",
                "settings": {"cfg": 6.0},
            },
            "lora:wad_image_recommendation": {
                "settings": {"strength": 0.8},
            },
        },
        "recommendation_preset_ref_resources": {
            "pst_image_recommendation": [
                "model:ims_image_recommendation",
                "lora:wad_image_recommendation",
            ],
        },
        "image_model_selection_id": "ims_image_recommendation",
    }


def test_image_creation_recommendations_save_and_reload_through_http() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    settings = _recommendation_settings()
    with TestClient(create_app(scope=scope, llm_store=store)) as client:
        created = client.post(
            "/api/v1/assistant/artifacts",
            json={
                "media": "image",
                "prompt": "synthetic image draft",
                "idempotency_key": "image-recommendation-create-01",
            },
        )
        assert created.status_code == 201, created.text
        artifact = created.json()

        saved = client.post(
            f"/api/v1/assistant/artifacts/{artifact['artifact_id']}/save",
            json={
                "prompt": "synthetic image draft revised",
                "settings": settings,
                "expected_revision_id": artifact["current_revision_id"],
                "expected_revision_checksum": artifact["current_revision_checksum"],
                "idempotency_key": "image-recommendation-save-01",
            },
        )
        assert saved.status_code == 200, saved.text
        saved_settings = saved.json()["settings"]
        assert all(saved_settings[key] == value for key, value in settings.items())

        detail = client.get(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}")
        assert detail.status_code == 200, detail.text
        detail_settings = detail.json()["settings"]
        assert all(detail_settings[key] == value for key, value in settings.items())

        listed = client.get("/api/v1/assistant/artifacts")
        assert listed.status_code == 200, listed.text
        row = next(item for item in listed.json()["items"] if item["artifact_id"] == artifact["artifact_id"])
        assert all(row["settings"][key] == value for key, value in settings.items())


@pytest.mark.parametrize(
    "key",
    [
        "foo:bar",
        "model:wad_wrong_kind",
        "lora:ims_wrong_kind",
        "model:ims_short",
    ],
)
def test_image_recommendation_edit_resource_keys_remain_strict(key: str) -> None:
    with pytest.raises(ValueError):
        _safe_json(
            {"recommendation_edits": {key: {"settings": {"cfg": 6.0}}}},
            field="revision.settings",
        )


def test_image_recommendation_colon_key_is_not_allowed_outside_edit_map() -> None:
    with pytest.raises(ValueError):
        _safe_json(
            {"other_settings": {"model:ims_image_recommendation": {"cfg": 6.0}}},
            field="revision.settings",
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"recommendation_edits": {"foo:bar": {"settings": {"cfg": 6.0}}}},
        {
            "recommendation_edits": {
                "model:ims_image_recommendation": {
                    "sourceRef": "https://example.invalid/recommendation",
                },
            },
        },
    ],
)
def test_image_creation_invalid_settings_are_rejected_before_create_persistence(settings: dict[str, object]) -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    with TestClient(create_app(scope=scope, llm_store=store)) as client:
        rejected = client.post(
            "/api/v1/assistant/artifacts",
            json={
                "media": "image",
                "prompt": "synthetic invalid settings",
                "settings": settings,
                "idempotency_key": "image-recommendation-invalid-create",
            },
        )
        assert rejected.status_code == 422, rejected.text
    assert store.drafts == {}


@pytest.mark.parametrize(
    "settings",
    [
        {"recommendation_edits": {"foo:bar": {"settings": {"cfg": 6.0}}}},
        {
            "recommendation_edits": {
                "model:ims_image_recommendation": {
                    "sourceRef": "https://example.invalid/recommendation",
                },
            },
        },
    ],
)
def test_image_creation_invalid_settings_are_rejected_before_save_revision(settings: dict[str, object]) -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    with TestClient(create_app(scope=scope, llm_store=store)) as client:
        created = client.post(
            "/api/v1/assistant/artifacts",
            json={
                "media": "image",
                "prompt": "synthetic valid settings",
                "idempotency_key": "image-recommendation-valid-create",
            },
        )
        assert created.status_code == 201, created.text
        artifact = created.json()
        rejected = client.post(
            f"/api/v1/assistant/artifacts/{artifact['artifact_id']}/save",
            json={
                "prompt": "synthetic invalid settings revision",
                "settings": settings,
                "expected_revision_id": artifact["current_revision_id"],
                "expected_revision_checksum": artifact["current_revision_checksum"],
                "idempotency_key": "image-recommendation-invalid-save",
            },
        )
        assert rejected.status_code == 422, rejected.text
        reloaded = client.get(f"/api/v1/assistant/artifacts/{artifact['artifact_id']}")
        assert reloaded.status_code == 200, reloaded.text
        assert reloaded.json()["revision"] == 1
        assert reloaded.json()["prompt"] == "synthetic valid settings"
    assert len(store.drafts[artifact["artifact_id"]].revisions) == 1


@pytest.mark.parametrize(
    "source_ref",
    [
        "https://example.invalid/model-page",
        "https://example.invalid/?token=legacy_fixture",
    ],
)
def test_legacy_source_ref_is_dropped_from_read_projection_without_rewriting_row(source_ref: str) -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    legacy = asyncio.run(
        store.create_manual_draft(
            scope,
            "image",
            "legacy recommendation draft",
            settings={
                "recommendation_edits": {
                    "model:ims_image_recommendation": {
                        "sourceRef": source_ref,
                        "settings": {"cfg": 6.0},
                    },
                },
            },
            idempotency_key="image-recommendation-legacy-row",
        )
    )
    raw_revision = store.drafts[legacy.draft_id].revisions[0]
    raw_checksum = raw_revision.canonical_checksum
    assert raw_revision.canonical_json["settings"]["recommendation_edits"]["model:ims_image_recommendation"]["sourceRef"] == source_ref

    with TestClient(create_app(scope=scope, llm_store=store)) as client:
        detail = client.get(f"/api/v1/assistant/artifacts/{legacy.draft_id}")
        assert detail.status_code == 200, detail.text
        projected_edit = detail.json()["settings"]["recommendation_edits"]["model:ims_image_recommendation"]
        assert "sourceRef" not in projected_edit
        assert projected_edit["settings"] == {"cfg": 6.0}

        listed = client.get("/api/v1/assistant/artifacts")
        assert listed.status_code == 200, listed.text
        listed_row = next(item for item in listed.json()["items"] if item["artifact_id"] == legacy.draft_id)
        assert "sourceRef" not in listed_row["settings"]["recommendation_edits"]["model:ims_image_recommendation"]

    current_revision = store.drafts[legacy.draft_id].revisions[0]
    assert current_revision.canonical_checksum == raw_checksum
    assert current_revision.canonical_json["settings"]["recommendation_edits"]["model:ims_image_recommendation"]["sourceRef"] == source_ref
