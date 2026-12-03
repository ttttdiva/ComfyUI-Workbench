from __future__ import annotations

import asyncio
import copy
import json

import pytest

from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import (
    ANTIGRAVITY_CLI_MODEL_ID, ANTIGRAVITY_CLI_PROVIDER_ID,
    InMemoryPromptStore, LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID,
    LOCAL_OPENAI_DARK_SCARLETT_PUBLIC_MODEL_ID, ProviderUnavailable,
)
from jsonschema import Draft202012Validator

from apps.api.main import _assistant_internal_provider, _assistant_job_payload, _assistant_model_id, _assistant_stable_id, create_app
from packages.contracts.validate import (
    validate_assistant_capability_semantics,
    validate_prompt_generation_job_semantics,
    validate_workflow_proposal_semantics,
)
from tests.llm_contract.test_llm_e2e import assert_valid, schema


def test_backend_routes_emit_canonical_llm_contracts() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"), role=MembershipRole.OWNER,
    )
    workflow_id, profile_id = "wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa"
    async def confirm_to_existing_compose(_scope, _proposal, _draft):
        return {"compose_id": "cmp_aaaaaaaaaaaa", "batch_id": "bat_aaaaaaaaaaaa", "run_id": "run_aaaaaaaaaaaa"}

    store = InMemoryPromptStore(
        verified_workflow_ids={workflow_id}, verified_profile_ids={profile_id}, confirm_callback=confirm_to_existing_compose,
    )
    app = create_app(scope=scope, llm_store=store)
    with TestClient(app) as client:
        capability_response = client.get("/api/v1/assistant/capabilities")
        assert capability_response.status_code == 200, capability_response.text
        capability_envelope = capability_response.json()
        assert_valid("assistant-capabilities.schema.json", capability_envelope)
        assert capability_envelope["workspace_id"] == scope.workspace_id
        assert capability_envelope["project_id"] == scope.project_id
        capabilities = capability_envelope["providers"]
        for capability in capabilities:
            assert_valid("assistant-capability.schema.json", capability)
            assert validate_assistant_capability_semantics(capability) == []
        fake = next(value for value in capabilities if value["kind"] == "fake")
        model = next(value for value in fake["models"] if value["enabled"])
        capability_refs = next(value for value in fake["version_refs"] if value["purpose"] == "image_prompt")
        assert capability_refs["output_format"]["purpose"] == capability_refs["purpose"]
        assert all(capability_refs[name]["label"] for name in ("system_instruction", "few_shot_set", "output_format"))
        version_refs = {
            name: {key: value for key, value in capability_refs[name].items() if key != "label"}
            for name in ("system_instruction", "few_shot_set", "output_format")
        }
        request = {
            "workspace_id": scope.workspace_id, "project_id": scope.project_id,
            "provider_id": fake["provider_id"], "model_id": model["model_id"], "media": "image", "purpose": "image_prompt", "intent": "A safe portrait",
            "context_refs": [], "consent": {"approved": True, "external_egress": False, "max_cost_micros": 0},
            "required_capabilities": ["structured_output", "image_prompt"], "version_refs": version_refs,
            "idempotency_key": "backend-llm-contract-01", "timeout_ms": 30000,
        }
        created_response = client.post("/api/v1/prompt-generation-jobs", json=request)
        assert created_response.status_code == 202, created_response.text
        created = created_response.json()
        assert_valid("prompt-generation-job.schema.json", created)
        assert validate_prompt_generation_job_semantics(created) == []
        assert created["status"] == "queued" and created["prompt_draft_id"] is None
        synthetic_job = asyncio.run(store.get_job(scope, created["prompt_generation_job_id"])).model_copy(
            update={"provider_id": ANTIGRAVITY_CLI_PROVIDER_ID, "model_id": ANTIGRAVITY_CLI_MODEL_ID}
        )
        antigravity_job = jsonable_encoder(_assistant_job_payload(synthetic_job, store))
        assert antigravity_job["provider_id"] == "prv_antigravity_cli"
        assert_valid("prompt-generation-job.schema.json", antigravity_job)
        assert validate_prompt_generation_job_semantics(antigravity_job) == []
        antigravity_job["provider_id"] += "_extra"
        assert not Draft202012Validator(schema("prompt-generation-job.schema.json")).is_valid(antigravity_job)

        processed = asyncio.run(store.process_job(scope, created["prompt_generation_job_id"]))
        assert processed.status == "succeeded"
        job_response = client.get(f"/api/v1/prompt-generation-jobs/{created['prompt_generation_job_id']}")
        assert job_response.status_code == 200, job_response.text
        job = job_response.json()
        assert_valid("prompt-generation-job.schema.json", job)
        assert validate_prompt_generation_job_semantics(job) == []
        draft_id = job["prompt_draft_id"]

        artifact_response = client.get(f"/api/v1/assistant/artifacts/{draft_id}")
        assert artifact_response.status_code == 200, artifact_response.text
        artifact = artifact_response.json()
        assert artifact["artifact_id"] == draft_id
        assert artifact["current_revision_id"] == artifact["current_revision"]["revision_id"]
        assert_valid("image-creative-prompt.schema.json", artifact["current_revision"]["canonical_prompt"])
        assert "kind" not in artifact["current_revision"]["canonical_prompt"]
        revision_id = artifact["current_revision_id"]
        assert client.get(f"/api/v1/prompt-drafts/{draft_id}").status_code == 404
        assert client.get(f"/api/v1/prompt-drafts/{draft_id}/revisions").status_code == 404
        assert client.get("/api/v1/prompt-history", params={"prompt_draft_id": draft_id}).status_code == 404
        assert client.post("/api/v1/prompt-drafts/preview", json={}).status_code == 404
        assert client.post(f"/api/v1/prompt-revisions/{revision_id}/reuse", json={}).status_code == 404

        selector_id = _assistant_stable_id("wsl", f"{workflow_id}:{profile_id}")
        proposal_response = client.post("/api/v1/workflow-proposals", json={
            "workspace_id": scope.workspace_id, "project_id": scope.project_id, "prompt_draft_id": draft_id,
            "prompt_revision_id": revision_id, "context_refs": [],
            "workflow_selector_id": selector_id, "operation": "generate",
            "semantic_diff": [{"field": "seed", "name": "seed", "before": 101, "after": 202}],
            "idempotency_key": "backend-llm-proposal-01",
        })
        assert proposal_response.status_code == 201, proposal_response.text
        proposal = proposal_response.json()
        assert_valid("workflow-proposal.schema.json", proposal)
        assert validate_workflow_proposal_semantics(proposal) == []
        apply_before = client.post(f"/api/v1/workflow-proposals/{proposal['workflow_proposal_id']}/apply", json={
            "proposal_checksum": proposal["proposal_checksum"], "idempotency_key": "backend-llm-early-apply",
        })
        assert apply_before.status_code >= 400
        assert not proposal["run_ids"]

        confirm_body = {"proposal_checksum": proposal["proposal_checksum"], "idempotency_key": "backend-llm-confirm-01"}
        confirmed_response = client.post(f"/api/v1/workflow-proposals/{proposal['workflow_proposal_id']}/confirm", json=confirm_body)
        confirmed_again = client.post(f"/api/v1/workflow-proposals/{proposal['workflow_proposal_id']}/confirm", json=confirm_body)
        assert confirmed_response.status_code == 200 and confirmed_again.status_code == 200
        assert confirmed_response.json() == confirmed_again.json()
        assert_valid("workflow-proposal.schema.json", confirmed_response.json())
        applied_response = client.post(f"/api/v1/workflow-proposals/{proposal['workflow_proposal_id']}/apply", json={
            "proposal_checksum": confirmed_response.json()["proposal_checksum"], "idempotency_key": "backend-llm-apply-01",
        })
        assert applied_response.status_code == 202, applied_response.text
        applied = applied_response.json()
        assert_valid("workflow-proposal.schema.json", applied)
        assert validate_workflow_proposal_semantics(applied) == []

        event_response = client.get("/api/v1/assistant/events")
        assert event_response.status_code == 200
        event_rows = [json.loads(line[6:]) for line in event_response.text.splitlines() if line.startswith("data: ")]
        assert event_rows
        allowed_types = {
            "assistant.job.status", "prompt.draft.ready", "prompt.revision.created", "workflow.proposal.created",
            "workflow.proposal.confirmed", "workflow.proposal.rejected", "workflow.proposal.applied",
        }
        allowed_data = {
            "run_id", "asset_id", "batch_id", "prompt_generation_job_id", "prompt_draft_id", "prompt_revision_id",
            "workflow_proposal_id", "status", "progress", "message",
        }
        assert all(row["type"] in allowed_types and set(row["data"]) <= allowed_data for row in event_rows)

    other_scope = ScopeContext(
        principal_id=scope.principal_id, session_id=scope.session_id, workspace_id=scope.workspace_id,
        project_id="prj_bbbbbbbbbbbb", role=MembershipRole.OWNER,
    )
    with TestClient(create_app(scope=other_scope, llm_store=store)) as other_client:
        cross_scope = other_client.get(f"/api/v1/assistant/artifacts/{draft_id}")
    assert cross_scope.status_code in {403, 404}


def test_default_catalog_capabilities_round_trip_and_reject_nearby_ids() -> None:
    scope = ScopeContext(
        principal_id="prn_catalog_0001", session_id="ses_catalog_0001",
        workspace_id="wsp_catalog_0001", project_id="prj_catalog_0001", role=MembershipRole.OWNER,
    )
    with TestClient(create_app(scope=scope)) as client:
        response = client.get("/api/v1/assistant/capabilities")
    assert response.status_code == 200
    providers = response.json()["providers"]
    assert providers
    validator = Draft202012Validator(schema("assistant-capability.schema.json"))
    for provider in providers:
        assert validator.is_valid(provider), provider["provider_id"]
        assert validate_assistant_capability_semantics(provider) == []
    local = next(p for p in providers if p["provider_id"] == "llp_local_openai")
    advertised = next(m["model_id"] for m in local["models"] if m["model_id"] == LOCAL_OPENAI_DARK_SCARLETT_PUBLIC_MODEL_ID)
    for model_id in (advertised, LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID):
        provider, model = _assistant_internal_provider(local["provider_id"], model_id)
        assert (provider, model) == ("local_openai", LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID)
        assert _assistant_model_id(model, provider) == advertised
    for model_id in (LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID + "x", advertised + "x"):
        with pytest.raises(ProviderUnavailable):
            _assistant_internal_provider(local["provider_id"], model_id)
    antigravity = next(p for p in providers if p["provider_id"] == "prv_antigravity_cli")
    invalid_provider = copy.deepcopy(antigravity)
    invalid_provider["provider_id"] = "prv_antigravity_cli_extra"
    assert not validator.is_valid(invalid_provider)
    invalid_model = copy.deepcopy(local)
    next(m for m in invalid_model["models"] if m["model_id"] == advertised)["model_id"] = LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID
    assert not validator.is_valid(invalid_model)
    invalid_issued = copy.deepcopy(local)
    invalid_issued["models"][0]["server_issued"] = False
    assert not validator.is_valid(invalid_issued)
    invalid_extra = copy.deepcopy(antigravity)
    invalid_extra["unexpected"] = True
    assert not validator.is_valid(invalid_extra)
