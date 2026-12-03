from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator

from apps.api.main import _assistant_stable_id, create_app
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import InMemoryPromptStore, OllamaProvider


SCOPE = ScopeContext(
    principal_id="prn_aaaaaaaaaaaa",
    session_id="ses_aaaaaaaaaaaa",
    workspace_id="wsp_aaaaaaaaaaaa",
    project_id="prj_aaaaaaaaaaaa",
    role=MembershipRole.EDITOR,
)
ROOT = Path(__file__).resolve().parents[2]


def _request(**overrides: object) -> dict[str, object]:
    value: dict[str, object] = {
        "workspace_id": SCOPE.workspace_id,
        "project_id": SCOPE.project_id,
        "provider_id": "llp_fake_local",
        "model_id": "lmd_fake_local",
        "media": "image",
        "purpose": "image_prompt",
        "intent": "A calm studio portrait",
        "context_refs": [],
        "consent": {"approved": True, "external_egress": False},
        "required_capabilities": [
            "structured_output",
            "system_instruction",
            "few_shot",
            "output_format",
            "target_cancel",
            "image_prompt",
        ],
        "idempotency_key": "api-llm-request-01",
    }
    value.update(overrides)
    return value


def _assert_schema(name: str, value: object) -> None:
    schema = json.loads((ROOT / "packages/contracts/json-schema" / name).read_text(encoding="utf-8"))
    errors = list(Draft202012Validator(schema).iter_errors(value))
    assert not errors, [error.message for error in errors]


def test_api_job_and_assistant_artifact_are_typed_and_scoped() -> None:
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        queued = client.post("/api/v1/prompt-generation-jobs", json=_request())
        assert queued.status_code == 202, queued.text
        job = queued.json()
        _assert_schema("prompt-generation-job.schema.json", job)
        assert job["prompt_draft_id"] is None

        store = app.state.studio.llm_store
        asyncio.run(store.process_job(SCOPE, job["prompt_generation_job_id"]))
        succeeded = client.get(f"/api/v1/prompt-generation-jobs/{job['prompt_generation_job_id']}").json()
        _assert_schema("prompt-generation-job.schema.json", succeeded)
        artifact = client.get(f"/api/v1/assistant/artifacts/{succeeded['prompt_draft_id']}")
        assert artifact.status_code == 200, artifact.text
        artifact_payload = artifact.json()
        assert artifact_payload["artifact_id"] == succeeded["prompt_draft_id"]
        assert artifact_payload["current_revision_id"] == artifact_payload["current_revision"]["revision_id"]
        assert artifact_payload["current_revision"]["canonical_prompt"]["media"] == "image"
        assert "kind" not in artifact_payload["current_revision"]["canonical_prompt"]

        # The removed PromptDraft HTTP facade fails closed; durable rows remain
        # readable through the canonical Assistant artifact projection.
        assert client.get(f"/api/v1/prompt-drafts/{succeeded['prompt_draft_id']}").status_code == 404
        assert client.get(f"/api/v1/prompt-drafts/{succeeded['prompt_draft_id']}/revisions").status_code == 404
        assert client.post(f"/api/v1/prompt-revisions/{artifact_payload['current_revision_id']}/reuse", json={}).status_code == 404
        assert client.get("/api/v1/prompt-history", params={"prompt_draft_id": succeeded["prompt_draft_id"]}).status_code == 404
        assert client.post("/api/v1/prompt-drafts/preview", json={}).status_code == 404


def test_api_auth_scope_provider_swap_and_unknown_selector_fail_closed() -> None:
    # Importing the production app without DB/auth configuration remains
    # fail-closed; arbitrary scope headers never become identity.
    from apps.api.main import app as production_app

    with TestClient(production_app) as client:
        assert client.get("/api/v1/assistant/capabilities").status_code == 401
        assert client.get("/api/v1/session", headers={"X-Workspace-Id": SCOPE.workspace_id}).status_code == 401

    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        bad_provider = client.post("/api/v1/prompt-generation-jobs", json=_request(provider_id="llp_unknown1"))
        assert bad_provider.status_code == 503
        bad_scope = client.post("/api/v1/prompt-generation-jobs", json=_request(project_id="prj_bbbbbbbbbbbb"))
        assert bad_scope.status_code in {404, 422}

    assert OllamaProvider(base_url="http://127.0.0.1:11434").base_url == "http://127.0.0.1:11434"
    with pytest.raises(ValueError):
        OllamaProvider(base_url="http://ollama.local:11434")
    with pytest.raises(ValueError):
        OllamaProvider(base_url="http://127.0.0.1:11434/redirect")


def test_api_workflow_proposal_confirm_apply_is_idempotent_and_lineaged() -> None:
    store = InMemoryPromptStore(verified_workflow_ids={"wfv_aaaaaaaaaaaa"}, verified_profile_ids={"rpf_aaaaaaaaaaaa"})
    app = create_app(scope=SCOPE, llm_store=store)
    selector = _assistant_stable_id("wsl", "wfv_aaaaaaaaaaaa:rpf_aaaaaaaaaaaa")
    with TestClient(app) as client:
        queued = client.post("/api/v1/prompt-generation-jobs", json=_request(idempotency_key="api-llm-proposal-01")).json()
        asyncio.run(store.process_job(SCOPE, queued["prompt_generation_job_id"]))
        completed = client.get(f"/api/v1/prompt-generation-jobs/{queued['prompt_generation_job_id']}").json()
        artifact = client.get(f"/api/v1/assistant/artifacts/{completed['prompt_draft_id']}").json()
        body = {
            "workspace_id": SCOPE.workspace_id,
            "project_id": SCOPE.project_id,
            "prompt_revision_id": artifact["current_revision_id"],
            "workflow_selector_id": selector,
            "operation": "generate",
            "semantic_diff": [{"field": "seed", "name": "seed", "before": 1, "after": 2}],
            "idempotency_key": "api-llm-proposal-02",
        }
        proposal = client.post("/api/v1/workflow-proposals", json=body)
        assert proposal.status_code == 201, proposal.text
        _assert_schema("workflow-proposal.schema.json", proposal.json())
        proposal_id = proposal.json()["workflow_proposal_id"]
        checksum = proposal.json()["proposal_checksum"]
        assert client.post(f"/api/v1/workflow-proposals/{proposal_id}/apply", json={"proposal_checksum": checksum, "idempotency_key": "api-llm-apply-before"}).status_code == 409
        confirmed = client.post(f"/api/v1/workflow-proposals/{proposal_id}/confirm", json={"proposal_checksum": checksum, "idempotency_key": "api-llm-confirm-01"})
        assert confirmed.status_code == 200
        assert confirmed.json()["confirmed_by"] == SCOPE.principal_id
        assert confirmed.json()["confirmed_at"]
        assert confirmed.json()["compose_plan_id"] and confirmed.json()["batch_id"] and confirmed.json()["run_ids"]
        repeated = client.post(f"/api/v1/workflow-proposals/{proposal_id}/confirm", json={"proposal_checksum": checksum, "idempotency_key": "api-llm-confirm-01"}).json()
        assert repeated["compose_plan_id"] == confirmed.json()["compose_plan_id"]
        applied = client.post(f"/api/v1/workflow-proposals/{proposal_id}/apply", json={"proposal_checksum": checksum, "idempotency_key": "api-llm-apply-01"})
        assert applied.status_code == 202
        _assert_schema("workflow-proposal.schema.json", applied.json())
        assert applied.json()["confirmed_by"] == SCOPE.principal_id
