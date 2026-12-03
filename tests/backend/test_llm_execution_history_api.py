"""X01 public PromptJob execution projection through the ASGI app."""

from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import FakeLLMProvider, InMemoryPromptStore, ProviderRegistry

from apps.api.main import create_app

SCOPE = ScopeContext(
    principal_id="prn_llm_execution_api",
    session_id="ses_llm_execution_api",
    workspace_id="wsp_llm_execution_api",
    project_id="prj_llm_execution_api",
    role=MembershipRole.OWNER,
)


class _ProjectedFake(FakeLLMProvider):
    @classmethod
    def _payload(cls, _request, _compiled):
        return {
            "reasoning_effort": "low",
            "temperature": 0.0,
            "top_p": 0.95,
            "api_key": "must-not-persist",
            "endpoint": "https://provider.invalid/private",
        }


def test_create_app_prompt_job_get_projects_public_execution_facts() -> None:
    providers = ProviderRegistry(include_fake=True)
    providers._providers[("fake", "fake-v1")] = _ProjectedFake()
    store = InMemoryPromptStore(providers=providers)
    app = create_app(scope=SCOPE, llm_store=store)
    body = {
        "workspace_id": SCOPE.workspace_id,
        "project_id": SCOPE.project_id,
        "provider_id": "llp_fake_local",
        "model_id": "lmd_fake_local",
        "media": "image",
        "purpose": "image_prompt",
        "intent": "A safe studio portrait",
        "context_refs": [],
        "consent": {"approved": True, "external_egress": False},
        "required_capabilities": ["structured_output", "image_prompt"],
        "idempotency_key": "llm-execution-api-01",
    }
    with TestClient(app) as client:
        queued = client.post("/api/v1/prompt-generation-jobs", json=body)
        assert queued.status_code == 202, queued.text
        job_id = queued.json()["prompt_generation_job_id"]
        asyncio.run(store.process_job(SCOPE, job_id))
        response = client.get(f"/api/v1/prompt-generation-jobs/{job_id}")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["execution"] == {
        "actual_provider": "llp_fake_local",
        "actual_model": "lmd_fake_local",
        "effective_settings": {
            "reasoning_effort": "low",
            "temperature": 0.0,
            "top_p": 0.95,
        },
    }
    assert "api_key" not in str(payload)
    assert "provider.invalid" not in str(payload)
