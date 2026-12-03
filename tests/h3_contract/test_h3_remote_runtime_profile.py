from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from apps.api.main import _assistant_model_id, _assistant_provider_id, create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import H3Application, H3Store, H3WorkflowControls, MINIMAX_H3_V2_RUNTIME_KIND
from generation_studio.llm import InMemoryPromptStore


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _remote_job_request(scope: ScopeContext, guide_id: str) -> dict[str, object]:
    controls = {
        "variation": None,
        "strength": None,
        "denoise": None,
        "seed": None,
        "reference_strength": None,
        "pipeline_preset_id": None,
        "generation_model_id": None,
        "adapter_id": None,
        "duration_seconds": None,
        "adapter_strength": None,
        "stage_settings": [],
        "runtime_kind": MINIMAX_H3_V2_RUNTIME_KIND,
    }
    return {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "kind": "h3_base",
        "mode": "T2VA",
        "natural_request": "Create a safe remote H3 scene.",
        "asset_bindings": [],
        "workflow_controls": controls,
        "runtime_kind": MINIMAX_H3_V2_RUNTIME_KIND,
        "provider_id": _assistant_provider_id("fake"),
        "model_id": _assistant_model_id("fake-v1", "fake"),
        "h3_guide_revision_id": guide_id,
        "idempotency_key": "h3-remote-plan-unavailable",
    }


def test_remote_h3_plan_is_persisted_when_execution_capability_is_unavailable() -> None:
    """Planning stays available; confirmation/Core remains the fail-closed gate."""

    scope = _scope()
    prompt_store = InMemoryPromptStore()
    h3_store = H3Store(prompt_store)
    app = create_app(scope=scope, llm_store=prompt_store, h3_store=h3_store)
    with TestClient(app) as client:
        guide = next(item for item in client.get("/api/v1/h3/guides").json() if item["guide_type"] == "base")
        response = client.post(
            "/api/v1/h3/jobs",
            json=_remote_job_request(scope, guide["h3_guide_revision_id"]),
        )
        assert response.status_code == 202, response.text
        body = response.json()
        assert body["workflow_controls"]["runtime_kind"] == MINIMAX_H3_V2_RUNTIME_KIND
        assert body["provider_id"] == _assistant_provider_id("fake")

        # Ensure the persisted plan can still be processed by the planning
        # provider while the remote execution capability remains unavailable.
        asyncio.run(h3_store.process_job(scope.model_copy(update={"role": MembershipRole.WORKER}), body["h3_job_id"]))
        plan = client.get(f"/api/v1/h3/plans/{body['h3_plan_id']}")
        assert plan.status_code == 200, plan.text
        assert plan.json()["workflow_controls"]["runtime_kind"] == MINIMAX_H3_V2_RUNTIME_KIND

        revision_id = h3_store.plans[body["h3_plan_id"]].current_revision_id
        assert revision_id is not None
        apply_response = client.post(
            f"/api/v1/h3/revisions/{revision_id}/apply",
            json={
                "workflow_selector_id": "wsl_aaaaaaaaaaaa",
                "idempotency_key": "h3-remote-apply-unavailable",
            },
        )
        assert apply_response.status_code == 503, apply_response.text


class _RemoteApplicationStore:
    """Small route seam proving confirmation checks readiness before callbacks."""

    is_fake = True

    def __init__(self, scope: ScopeContext) -> None:
        self.application = H3Application(
            application_id=opaque_id("h3a"),
            principal_id=scope.principal_id,
            revision_id=opaque_id("h3r"),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            workflow_selector_id=opaque_id("wsl"),
            workflow_proposal_id=opaque_id("wfp"),
            proposal_checksum="a" * 64,
            idempotency_key="remote-application-01",
            workflow_controls=H3WorkflowControls(runtime_kind=MINIMAX_H3_V2_RUNTIME_KIND),
        )
        self.confirm_called = False

    async def get_application(self, _scope: ScopeContext, _application_id: str) -> H3Application:
        return self.application

    async def confirm_application(self, *_args: object, **_kwargs: object) -> H3Application:
        self.confirm_called = True
        raise AssertionError("unavailable remote runtime must not invoke Core confirmation")


def test_remote_h3_confirmation_fails_closed_before_synthetic_callback() -> None:
    scope = _scope()
    repository = _RemoteApplicationStore(scope)
    app = create_app(scope=scope, llm_store=InMemoryPromptStore(), h3_store=repository)
    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/h3/applications/{repository.application.application_id}/confirm",
            json={
                "proposal_checksum": repository.application.proposal_checksum,
                "idempotency_key": "remote-confirm-01",
            },
        )
    assert response.status_code == 503, response.text
    assert repository.confirm_called is False
