from __future__ import annotations

import asyncio
import copy

from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import InMemoryPromptStore, _fake_manga_manifest
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_manga_capability_is_provider_pending_and_compile_is_deterministic() -> None:
    scope = _scope()
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            llm_store=InMemoryPromptStore(),
        )
    )
    capability = client.get("/api/v1/manga/capabilities")
    assert capability.status_code == 200
    assert capability.json()["verification"] == "blocked"
    assert capability.json()["positioning_api"] == "pending"
    assert capability.json()["preferred_variant"] == "full"
    assert capability.json()["preferred_api_model_id"] == "nai-diffusion-5-full"
    assert capability.json()["external_api_verified"] is True
    assert capability.json()["panel_strategy"] == "individual_panels_then_rtl_2x2"

    manifest = _fake_manga_manifest("港町の朝、少女が灯台の秘密を見つける。\n").model_dump(mode="json")
    response = client.post(
        "/api/v1/manga/compile",
        json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "manifest": manifest},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["verification"] == "provider_payload_pending"
    assert payload["compiled"]["provider_payload_status"] == "pending"
    assert payload["compiled"]["positioning_api"] == "pending"
    assert payload["compiled"]["manifest_hash"]
    assert payload["panel_strategy"] == "individual_panels_then_rtl_2x2"
    assert [item["reading_order"] for item in payload["panel_prompts"]] == [1, 2]

    repeated = client.post(
        "/api/v1/manga/compile",
        json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "manifest": manifest},
    )
    assert repeated.json()["compiled"] == payload["compiled"]

    over_limit = copy.deepcopy(manifest)
    over_limit["characters"].extend(
        [
            {**copy.deepcopy(over_limit["characters"][0]), "id": "char_b", "name": "Extra B"},
            {**copy.deepcopy(over_limit["characters"][0]), "id": "char_c", "name": "Extra C"},
        ]
    )
    rejected = client.post(
        "/api/v1/manga/compile",
        json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "manifest": over_limit},
    )
    assert rejected.status_code == 422


def test_manga_plan_purpose_uses_existing_typed_prompt_job_lifecycle() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    client = TestClient(create_app(scope=scope, llm_store=store))
    capabilities = client.get("/api/v1/assistant/capabilities").json()["providers"]
    fake = next(item for item in capabilities if item["provider_id"] == "llp_fake_local")
    model = next(item for item in fake["models"] if item["enabled"])
    refs = next(item for item in fake["version_refs"] if item["purpose"] == "manga_plan")
    version_refs = {name: {key: value for key, value in refs[name].items() if key != "label"} for name in ("system_instruction", "few_shot_set", "output_format")}
    request = {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "provider_id": fake["provider_id"],
        "model_id": model["model_id"],
        "media": "image",
        "purpose": "manga_plan",
        "intent": "二人が雨の駅で再会する一ページ漫画。",
        "context_refs": [],
        "consent": {"approved": True, "external_egress": False},
        "required_capabilities": ["structured_output", "manga_plan"],
        "version_refs": version_refs,
        "idempotency_key": "manga-api-job-01",
    }
    created = client.post("/api/v1/prompt-generation-jobs", json=request)
    assert created.status_code == 202, created.text
    asyncio.run(store.process_job(scope, created.json()["prompt_generation_job_id"]))
    job = client.get(f"/api/v1/prompt-generation-jobs/{created.json()['prompt_generation_job_id']}")
    assert job.status_code == 200
    draft_id = job.json()["prompt_draft_id"]
    artifact = client.get(f"/api/v1/assistant/artifacts/{draft_id}")
    assert artifact.status_code == 200, artifact.text
    assert artifact.json()["media"] == "image"
    assert artifact.json()["current_revision"]["canonical_prompt"]["media"] == "image"
    assert "kind" not in artifact.json()["current_revision"]["canonical_prompt"]
    assert client.get(f"/api/v1/prompt-drafts/{draft_id}").status_code == 404
