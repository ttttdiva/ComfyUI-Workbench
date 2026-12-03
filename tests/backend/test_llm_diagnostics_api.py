from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

from fastapi.testclient import TestClient

from apps.api.main import _assistant_job_payload, create_app
from generation_studio.assistant_editing import AssistantProviderUnavailable
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import PromptDiagnostic


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_llm_diag_api",
        session_id="ses_llm_diag_api",
        workspace_id="wsp_llm_diag_api",
        project_id="prj_llm_diag_api",
        role=MembershipRole.OWNER,
    )


def test_create_app_projects_bounded_provider_diagnostic_through_http() -> None:
    class DiagnosticService:
        async def create_artifact(self) -> None:
            raise AssertionError("route availability probe only")

        async def propose_edit(self, *_args, **_kwargs) -> None:
            raise AssistantProviderUnavailable(
                "assistant provider/model is unavailable",
                diagnostic={"kind": "content_filter", "http_status": 400},
            )

    app = create_app(scope=_scope(), assistant_editing_service=DiagnosticService())
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/assistant/proposals",
            json={
                "session_id": "ses_llm_diag_api",
                "instruction": "Warm the light",
                "base_revision_id": "prv_llm_diag_api",
                "base_revision_checksum": "a" * 64,
                "idempotency_key": "llm-diagnostic-api-01",
            },
        )

    assert response.status_code == 503
    body = response.json()["error"]
    assert body["code"] == "provider_unavailable"
    assert body["retryable"] is False
    assert body["details"]["diagnostic"] == {"kind": "content_filter", "http_status": 400}
    assert "provider/model" not in body["message"]


def test_job_history_retryability_matches_http_projection_for_http_400() -> None:
    now = datetime.now(timezone.utc)
    request = SimpleNamespace(
        media="image",
        purpose="image_prompt",
        system_instruction_version=1,
        few_shot_version=1,
        output_format_version=1,
        idempotency_key="llm-diagnostic-history-01",
    )
    job = SimpleNamespace(
        job_id="pgj_llm_diag_history",
        workspace_id="wsp_llm_diag_api",
        project_id="prj_llm_diag_api",
        request=request,
        provider_id="openai",
        model_id="gpt-5.6-sol",
        purpose="image_prompt",
        status="failed",
        request_digest="a" * 64,
        draft_id=None,
        error_code="provider_unavailable",
        diagnostic=PromptDiagnostic(kind="http_error", http_status=400),
        attempt=1,
        max_attempts=3,
        recovery_count=0,
        cancel_requested=False,
        claimed_by=None,
        lease_expires_at=None,
        cancellation_requested_at=None,
        last_recovered_at=None,
        created_at=now,
        updated_at=now,
    )
    bundle = SimpleNamespace(
        system_instruction_id="siv_llm_diag",
        system_instruction_version=1,
        checksums={"system": "a" * 64, "few_shot": "b" * 64, "output_format": "c" * 64},
        few_shot_set_id="fsv_llm_diag",
        few_shot_version=1,
        output_format_id="ofv_llm_diag",
        output_format_version=1,
    )

    class Assets:
        def load(self, *_args, **_kwargs):
            return bundle

    history = _assistant_job_payload(job, SimpleNamespace(assets=Assets()))
    assert history["error"]["diagnostic"] == {"kind": "http_error", "http_status": 400}
    assert history["error"]["retryable"] is False
