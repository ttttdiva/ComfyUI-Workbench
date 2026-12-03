from __future__ import annotations

from fastapi.testclient import TestClient
import pytest

from apps.api.main import AssistantPromptGenerationRequest, create_app
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    DEEPINFRA_MODEL_ID,
    DEEPINFRA_PROVIDER_ID,
    GROK_MODEL_ID,
    GROK_PROVIDER_ID,
    LOCAL_OPENAI_MODEL_ID,
    LOCAL_OPENAI_PROVIDER_ID,
    OPENAI_MODEL_IDS,
    OPENAI_PROVIDER_ID,
    CODEX_CLI_PROVIDER_ID,
    DEEPINFRA_DEFAULT_MAX_COST_MICROS,
    LOCAL_OPENAI_PUBLIC_MODEL_ID,
    ProviderRegistry,
)


SCOPE = ScopeContext(
    principal_id="prn_catalog_0001",
    session_id="ses_catalog_0001",
    workspace_id="wsp_catalog_0001",
    project_id="prj_catalog_0001",
    role=MembershipRole.EDITOR,
)


def test_registry_catalog_is_canonical_and_ollama_is_not_default() -> None:
    registry = ProviderRegistry()
    rows = {(row.provider_id, row.model_id) for row in registry.capabilities()}
    assert (DEEPINFRA_PROVIDER_ID, DEEPINFRA_MODEL_ID) in rows
    assert (LOCAL_OPENAI_PROVIDER_ID, LOCAL_OPENAI_MODEL_ID) in rows
    assert all((OPENAI_PROVIDER_ID, model_id) in rows for model_id in OPENAI_MODEL_IDS)
    assert (CODEX_CLI_PROVIDER_ID, "default") in rows
    assert (GROK_PROVIDER_ID, GROK_MODEL_ID) in rows
    assert not any("qwen" not in model.lower() and provider == LOCAL_OPENAI_PROVIDER_ID for provider, model in rows)
    assert not any(provider == "ollama" for provider, _ in rows)


def test_registry_policy_metadata_is_provider_driven() -> None:
    by_provider = {row.provider_id: row for row in ProviderRegistry().capabilities() if row.model_id in {LOCAL_OPENAI_MODEL_ID, "default", DEEPINFRA_MODEL_ID, "gpt-5.6-sol"}}
    assert by_provider[LOCAL_OPENAI_PROVIDER_ID].requires_external_egress is False
    assert by_provider[DEEPINFRA_PROVIDER_ID].requires_external_egress is True
    assert by_provider[DEEPINFRA_PROVIDER_ID].supports_cost_budget is True
    assert by_provider[OPENAI_PROVIDER_ID].requires_external_egress is True
    assert by_provider[CODEX_CLI_PROVIDER_ID].requires_external_egress is True


def test_api_capabilities_use_opaque_labels_and_secret_free_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_DEEPINFRA_KEY_CONFIGURED", "1")
    monkeypatch.setenv("DEEPINFRA_API_KEY", "do-not-read-by-api")
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        response = client.get("/api/v1/assistant/capabilities")
    assert response.status_code == 200
    providers = response.json()["providers"]
    assert providers[0]["provider_id"] == "llp_deepinfra_cloud"
    assert providers[0]["default"] is True
    assert providers[0]["models"][0]["model_id"] == "lmd_deepseek_v4_flash_0731"
    assert "do-not-read-by-api" not in response.text
    assert all("do-not-read-by-api" not in str(item) for item in providers)
    assert providers[0]["status"] == "configured"
    assert providers[0]["evidence"]["verification"] == "configured"
    assert providers[0]["available"] is True
    assert providers[0]["default_max_cost_micros"] == DEEPINFRA_DEFAULT_MAX_COST_MICROS
    assert "video_prompt" in providers[0]["models"][0]["capabilities"]
    # The normal API constructs metadata-only adapters and overrides their
    # capability rows. Keep Canvas planning enabled through that path too.
    registry = app.state.studio.llm_store.providers
    capability = registry.capability_for(DEEPINFRA_PROVIDER_ID, DEEPINFRA_MODEL_ID)
    assert "canvas" in capability.media


def test_consent_external_egress_is_provider_specific() -> None:
    base = {
        "intent": "A calm studio portrait",
        "media": "image",
        "purpose": "image_prompt",
        "idempotency_key": "catalog-consent-01",
    }
    with pytest.raises(ValueError, match="external.?egress"):
        AssistantPromptGenerationRequest(**base, provider_id="llp_deepinfra_cloud", model_id="lmd_deepseek_v4_flash_0731", consent={"approved": True, "external_egress": False})
    cloud = AssistantPromptGenerationRequest(**base, provider_id="llp_deepinfra_cloud", model_id="lmd_deepseek_v4_flash_0731", consent={"approved": True, "external_egress": True, "max_cost_micros": DEEPINFRA_DEFAULT_MAX_COST_MICROS})
    assert cloud.provider_id == "llp_deepinfra_cloud"
    local = AssistantPromptGenerationRequest(**base, provider_id="llp_local_openai", model_id=LOCAL_OPENAI_PUBLIC_MODEL_ID, consent={"approved": True, "external_egress": False})
    assert local.provider_id == "llp_local_openai"
    with pytest.raises(ValueError, match="external.?egress"):
        AssistantPromptGenerationRequest(**base, provider_id="llp_local_openai", model_id=LOCAL_OPENAI_PUBLIC_MODEL_ID, consent={"approved": True, "external_egress": True})


def test_assistant_prompt_purpose_is_required_and_matches_media() -> None:
    values = {
        "provider_id": "llp_deepinfra_cloud",
        "model_id": "lmd_deepseek_v4_flash_0731",
        "media": "image",
        "intent": "A calm studio portrait",
        "consent": {"approved": True, "external_egress": True, "max_cost_micros": DEEPINFRA_DEFAULT_MAX_COST_MICROS},
        "idempotency_key": "assistant-purpose-required-01",
    }
    with pytest.raises(ValueError, match="purpose"):
        AssistantPromptGenerationRequest(**values)
    with pytest.raises(ValueError, match="purpose does not match media"):
        AssistantPromptGenerationRequest(**values, purpose="video_prompt")


def test_deepinfra_catalog_uses_environment_and_rejects_missing_key(monkeypatch) -> None:
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    owner_scope = SCOPE.model_copy(update={"role": MembershipRole.OWNER})
    payload = {
        "workspace_id": owner_scope.workspace_id, "project_id": owner_scope.project_id,
        "provider_id": "llp_deepinfra_cloud", "model_id": "lmd_deepseek_v4_flash_0731",
        "media": "image", "purpose": "image_prompt", "intent": "A studio portrait",
        "consent": {"approved": True, "external_egress": True, "max_cost_micros": DEEPINFRA_DEFAULT_MAX_COST_MICROS},
        "required_capabilities": ["structured_output", "image_prompt"],
        "idempotency_key": "deepinfra-env-catalog-01",
    }
    with TestClient(create_app(scope=owner_scope)) as client:
        assert client.post("/api/v1/prompt-generation-jobs", json=payload).status_code == 503
    monkeypatch.setenv("DEEPINFRA_API_KEY", "deepinfra-test-key-123")
    app = create_app(scope=owner_scope)
    with TestClient(app) as client:
        response = client.get("/api/v1/assistant/capabilities")
        provider = next(p for p in response.json()["providers"] if p["provider_id"] == "llp_deepinfra_cloud")
        assert provider["configured"] is True
        assert "deepinfra-test-key-123" not in response.text
        assert client.post("/api/v1/prompt-generation-jobs", json=payload).status_code == 202



def test_deepinfra_catalog_allows_video_prompt_planning_with_explicit_cloud_policy(monkeypatch) -> None:
    monkeypatch.setenv("DEEPINFRA_API_KEY", "deepinfra-test-key-123")
    app = create_app(scope=SCOPE)
    payload = {
        "workspace_id": SCOPE.workspace_id,
        "project_id": SCOPE.project_id,
        "provider_id": "llp_deepinfra_cloud",
        "model_id": "lmd_deepseek_v4_flash_0731",
        "media": "video",
        "purpose": "video_prompt",
        "intent": "A safe video brief",
        "consent": {"approved": True, "external_egress": True, "max_cost_micros": DEEPINFRA_DEFAULT_MAX_COST_MICROS},
        "required_capabilities": ["structured_output", "video_prompt"],
        "idempotency_key": "deepinfra-video-supported-01",
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/prompt-generation-jobs", json=payload)
    assert response.status_code == 202
    assert len(app.state.studio.llm_store.jobs) == 1
    job = next(iter(app.state.studio.llm_store.jobs.values()))
    assert job.request.media == "video"
    assert job.request.purpose == "video_prompt"
    assert job.request.provider_id == DEEPINFRA_PROVIDER_ID
    assert job.request.model_id == DEEPINFRA_MODEL_ID
    assert job.request.external_egress_approved is True
    assert job.request.max_cost_micros == DEEPINFRA_DEFAULT_MAX_COST_MICROS


def test_prompt_draft_http_facade_is_removed() -> None:
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        assert client.post("/api/v1/prompt-drafts/preview", json={}).status_code == 404
        assert client.get("/api/v1/prompt-history", params={"prompt_draft_id": "pdr_removed_0001"}).status_code == 404
        assert client.get("/api/v1/prompt-drafts/pdr_removed_0001").status_code == 404
        assert client.get("/api/v1/prompt-drafts/pdr_removed_0001/revisions").status_code == 404
        assert client.post("/api/v1/prompt-revisions/prv_removed_0001/reuse", json={}).status_code == 404


def test_canonical_image_prompt_rejects_the_removed_typed_image_envelope() -> None:
    from generation_studio.creative_prompt import ImageCreativePrompt

    canonical = {
        "media": "image",
        "positive": "canonical positive",
        "negative": "canonical negative",
        "subject": "canonical subject",
        "composition": "centered",
        "lighting": "soft",
        "constraints": ["preserve identity"],
    }
    prompt = ImageCreativePrompt.model_validate(canonical)
    assert prompt.canonical_dict() == canonical
    with pytest.raises(ValueError):
        ImageCreativePrompt.model_validate({
            "kind": "image",
            "subject": "legacy subject",
            "scene": "legacy scene",
            "style": "legacy style",
            "composition": "legacy composition",
            "lighting": "legacy lighting",
            "negative_constraints": [],
            "reference_bindings": [],
        })
