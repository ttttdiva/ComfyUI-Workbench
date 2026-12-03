from __future__ import annotations

from fastapi.testclient import TestClient
from generation_studio.deepinfra_catalog import (
    DEEPINFRA_LEGACY_MODEL_ID,
    DEEPINFRA_TARGET_MODEL_ID,
    DeepInfraCatalogError,
    DeepInfraModelRecord,
    deepinfra_public_model_id,
)
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import DEEPINFRA_CURRENT_MODEL_ID, PromptExecution

from apps.api.main import _assistant_execution_payload, create_app

SCOPE = ScopeContext(
    principal_id=opaque_id("prn"),
    session_id=opaque_id("ses"),
    workspace_id=opaque_id("wsp"),
    project_id=opaque_id("prj"),
    role=MembershipRole.OWNER,
)


def _target_rows() -> list[dict]:
    return [
        {
            "model_name": DEEPINFRA_TARGET_MODEL_ID,
            "type": "text-generation",
            "tags": ["reasoning", "structured-output", "json"],
            "max_tokens": 1_048_576,
            "deprecated": None,
            "replaced_by": None,
        }
    ]


def test_assistant_capabilities_refresh_is_explicit_and_projects_dynamic_metadata(monkeypatch) -> None:
    calls = 0

    async def fetch(_client):
        nonlocal calls
        calls += 1
        return (
            DeepInfraModelRecord(
                model_id=DEEPINFRA_TARGET_MODEL_ID,
                label="DeepSeek V4.1 Flash 1017",
                model_type="text-generation",
                tags=("reasoning", "structured-output", "json"),
                max_tokens=1_048_576,
                context_length=1_048_576,
                pricing={"input_tokens": 0.2, "output_tokens": 0.6},
                source="merged",
            ),
        )

    monkeypatch.setattr("generation_studio.deepinfra_catalog.DeepInfraCatalogClient.fetch", fetch)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-catalog-key")
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        initial = client.get("/api/v1/assistant/capabilities")
        assert initial.status_code == 200
        assert calls == 0

        refreshed = client.get("/api/v1/assistant/capabilities", params={"refresh": "true"})
        assert refreshed.status_code == 200
        assert calls == 1
        deepinfra = next(row for row in refreshed.json()["providers"] if row["provider_id"] == "llp_deepinfra_cloud")
        assert deepinfra["catalog"]["status"] == "fresh"
        assert deepinfra["enabled"] is True
        target = next(row for row in deepinfra["models"] if row["model_id"] == "lmd_deepinfra_deepseek_v41_flash_1017")
        assert target["max_context_tokens"] == 1_048_576
        assert target["max_output_tokens"] == 4_096
        assert target["pricing"]["input_tokens"] == 0.2


def test_production_style_normal_capability_get_uses_catalog_ttl(monkeypatch) -> None:
    calls = 0

    async def fetch(_client):
        nonlocal calls
        calls += 1
        return (
            DeepInfraModelRecord(
                model_id=DEEPINFRA_TARGET_MODEL_ID,
                label="DeepSeek V4.1 Flash 1017",
                model_type="text-generation",
                tags=("structured-output",),
                max_tokens=1_048_576,
                context_length=1_048_576,
                pricing={"input_tokens": 0.2, "output_tokens": 0.6},
                source="merged",
            ),
        )

    monkeypatch.setattr("generation_studio.deepinfra_catalog.DeepInfraCatalogClient.fetch", fetch)
    app = create_app(scope=SCOPE)
    app.state.studio.llm_store.providers.deepinfra_catalog_auto_fetch = True
    with TestClient(app) as client:
        assert client.get("/api/v1/assistant/capabilities").status_code == 200
        assert calls == 1
        assert client.get("/api/v1/assistant/capabilities").status_code == 200
        assert calls == 1
        cache = app.state.studio.llm_store.providers.deepinfra_catalog
        cache._monotonic_fetched = cache._monotonic() - cache.ttl_seconds - 1
        assert client.get("/api/v1/assistant/capabilities").status_code == 200
        assert calls == 2


def test_dynamic_public_selection_is_enqueued_with_exact_internal_model(monkeypatch) -> None:
    from generation_studio.deepinfra_catalog import DeepInfraModelRecord

    async def fetch(_client):
        return (
            DeepInfraModelRecord(
                model_id=DEEPINFRA_TARGET_MODEL_ID,
                label="DeepSeek V4.1 Flash 1017",
                model_type="text-generation",
                tags=("reasoning", "structured-output", "json"),
                max_tokens=1_048_576,
                context_length=1_048_576,
                pricing={"input_tokens": 0.2, "output_tokens": 0.6},
                source="merged",
            ),
        )

    monkeypatch.setattr("generation_studio.deepinfra_catalog.DeepInfraCatalogClient.fetch", fetch)
    monkeypatch.setenv("DEEPINFRA_API_KEY", "test-catalog-key")
    app = create_app(scope=SCOPE)
    payload = {
        "provider_id": "llp_deepinfra_cloud",
        "model_id": "lmd_deepinfra_deepseek_v41_flash_1017",
        "media": "image",
        "purpose": "image_prompt",
        "intent": "a safe studio portrait",
        "consent": {"approved": True, "external_egress": True, "max_cost_micros": 1_000_000},
        "required_capabilities": ["structured_output", "image_prompt"],
        "idempotency_key": "deepinfra-api-enqueue-001",
    }
    with TestClient(app) as client:
        assert client.get("/api/v1/assistant/capabilities", params={"refresh": "true"}).status_code == 200
        response = client.post("/api/v1/prompt-generation-jobs", json=payload)
    assert response.status_code == 202
    job = next(iter(app.state.studio.llm_store.jobs.values()))
    assert job.request.provider_id == "deepinfra"
    assert job.request.model_id == DEEPINFRA_TARGET_MODEL_ID


def test_refresh_failure_returns_stale_catalog_with_safe_error_code(monkeypatch) -> None:
    from generation_studio.deepinfra_catalog import DeepInfraModelRecord

    async def good_fetch(_client):
        return (
            DeepInfraModelRecord(
                model_id=DEEPINFRA_TARGET_MODEL_ID,
                label="DeepSeek V4.1 Flash 1017",
                model_type="text-generation",
                tags=("structured-output",),
                context_length=1_048_576,
                max_tokens=1_048_576,
                pricing={"input_tokens": 0.2, "output_tokens": 0.6},
                source="merged",
            ),
        )

    monkeypatch.setattr("generation_studio.deepinfra_catalog.DeepInfraCatalogClient.fetch", good_fetch)
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        assert client.get("/api/v1/assistant/capabilities", params={"refresh": "true"}).status_code == 200

        async def failed_fetch(_client):
            raise DeepInfraCatalogError("catalog_timeout")

        monkeypatch.setattr("generation_studio.deepinfra_catalog.DeepInfraCatalogClient.fetch", failed_fetch)
        response = client.get("/api/v1/assistant/capabilities", params={"refresh": "true"})
    assert response.status_code == 200
    deepinfra = next(row for row in response.json()["providers"] if row["provider_id"] == "llp_deepinfra_cloud")
    assert deepinfra["catalog"]["status"] == "stale"
    assert deepinfra["catalog"]["error_code"] == "catalog_timeout"
    assert "DEEPINFRA_API_KEY" not in response.text


def test_history_execution_projection_keeps_deepinfra_ids_without_live_catalog() -> None:
    for model_id in (DEEPINFRA_LEGACY_MODEL_ID, DEEPINFRA_CURRENT_MODEL_ID, "org/future-text-model"):
        projected = _assistant_execution_payload(
            PromptExecution(actual_provider="deepinfra", actual_model=model_id),
            registry=None,
        )
        assert projected == {
            "actual_provider": "llp_deepinfra_cloud",
            "actual_model": deepinfra_public_model_id(model_id),
            "effective_settings": {},
        }
