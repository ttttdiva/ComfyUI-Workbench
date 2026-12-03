from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import (
    ImageExecutionSelection,
    MembershipRole,
    RunSnapshot,
    RunStatus,
    ScopeContext,
)
from generation_studio.image_postprocess import ImagePostprocessError
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage

from apps.api.main import _job_response, create_app
from apps.worker.runner import StudioWorker, WorkerConfig


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_job_error_code",
        session_id="ses_job_error_code",
        workspace_id="wsp_job_error_code",
        project_id="prj_job_error_code",
        role=MembershipRole.OWNER,
    )


def _run() -> RunSnapshot:
    selection = ImageExecutionSelection(
        image_model_selection_id="ims_job_error_code",
        engine_id="ien_job_error_code",
        family_id="ifm_job_error_code",
        model_id="imd_job_error_code",
    )
    return RunSnapshot(
        run_id="run_job_error_code",
        principal_id="prn_job_error_code",
        workspace_id="wsp_job_error_code",
        project_id="prj_job_error_code",
        idempotency_key="job-error-code-001",
        request_digest="a" * 64,
        purpose="image_generation",
        output_kind="image",
        executor_kind="comfy",
        request_json={"image_selection": selection.model_dump(mode="json")},
    )


@pytest.mark.asyncio
async def test_image_postprocess_failure_is_projected_by_job_get_without_output(tmp_path) -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    selection = ImageExecutionSelection(
        image_model_selection_id="ims_job_error_code",
        engine_id="ien_job_error_code",
        family_id="ifm_job_error_code",
        model_id="imd_job_error_code",
    )
    created = await queue.create_run(
        scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "prompt": "synthetic",
            "image_selection": selection.model_dump(mode="json"),
        },
        idempotency_key="job-error-code-postprocess-001",
    )
    lease = await queue.claim_next(worker_scope, "wrk_job_error_code")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    worker = StudioWorker(queue, object(), CasStorage(tmp_path / "cas"), worker_scope, WorkerConfig("job-error-code-worker"))
    failure = ImagePostprocessError("auto_mosaic_detection_failed", "opaque synthetic failure")
    await worker._fail(lease, failure.code, quarantine=True)

    app = create_app(scope=scope, queue=queue)
    with TestClient(app) as client:
        response = client.get(f"/api/v1/jobs/{created.run.run_id}")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "quarantined"
    assert body["error_code"] == "auto_mosaic_detection_failed"
    assert body["output_asset_ids"] == []
    assert body["output_version_ids"] == []


def test_job_error_projection_is_terminal_image_only_and_redacts_unknown_reason() -> None:
    raw_reason = r"C:\private\graph.json?token=secret"
    unsafe = _job_response(
        _run().model_copy(update={"status": RunStatus.FAILED, "quarantine_reason": raw_reason})
    )
    assert unsafe.error_code == "generation_failed"
    assert raw_reason not in json.dumps(unsafe.model_dump(mode="json"))

    nonterminal = _job_response(
        _run().model_copy(update={"status": RunStatus.RUNNING, "quarantine_reason": "auto_mosaic_detection_failed"})
    )
    assert nonterminal.error_code is None

    legacy = _job_response(
        _run().model_copy(update={"status": RunStatus.FAILED, "purpose": None, "output_kind": None, "quarantine_reason": "auto_mosaic_apply_failed"})
    )
    assert legacy.error_code is None


def _h3_run(
    *,
    purpose: str = "h3_production",
    status: RunStatus = RunStatus.FAILED,
    quarantine_reason: str | None = "comfy_failed",
) -> RunSnapshot:
    scope = _scope()
    return RunSnapshot(
        run_id="run_Wzu1NGPoe3ltmvFhivsbX8bp",
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        idempotency_key="job-h3-error-001",
        request_digest="b" * 64,
        purpose=purpose,
        output_kind="video",
        executor_kind="comfy",
        status=status,
        quarantine_reason=quarantine_reason,
        request_json={
            "purpose": purpose,
            "output_kind": "video",
            "executor_kind": "comfy",
            "prompt": "synthetic video scene",
            "seed": 42,
            "h3_production": {
                "production_id": "h3prod_" + "a" * 32,
                "revision": 1,
                "profile": {
                    "workspace_id": scope.workspace_id,
                    "project_id": scope.project_id,
                },
            },
        },
    )


@pytest.mark.asyncio
async def test_h3_production_failure_is_projected_by_job_get() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()

    for safe_code in (
        "comfy_failed",
        "h3_runtime_failed",
        "comfy_progress_timeout",
        "comfy_poll_attempt_limit",
        "h3_initial_proof_recovery_graph_mismatch",
        "h3_review_timeout",
        "h3_generation_timeout",
    ):
        run = _h3_run(quarantine_reason=safe_code)
        queue._runs[run.run_id] = run

        app = create_app(scope=scope, queue=queue)
        with TestClient(app) as client:
            response = client.get(f"/api/v1/jobs/{run.run_id}")

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["status"] == "failed"
        assert body["error_code"] == safe_code
        assert body["output_asset_ids"] == []


def test_h3_production_error_normalization_and_redaction() -> None:
    normalized = _job_response(
        _h3_run(quarantine_reason="ComfyAdapterError")
    )
    assert normalized.error_code == "comfy_adapter_error"

    raw_secret_reason = r"C:\secrets\graph.json?access_token=super_secret_key&host=127.0.0.1"
    unsafe = _job_response(
        _h3_run().model_copy(update={"status": RunStatus.FAILED, "quarantine_reason": raw_secret_reason})
    )
    assert unsafe.error_code == "generation_failed"
    dumped = json.dumps(unsafe.model_dump(mode="json"))
    assert raw_secret_reason not in dumped
    assert "super_secret_key" not in dumped

    succeeded = _job_response(
        _h3_run(status=RunStatus.SUCCEEDED, quarantine_reason=None)
    )
    assert succeeded.error_code is None
    assert "error_code" not in succeeded.model_dump(mode="json")


@pytest.mark.asyncio
async def test_job_scope_isolation_prevents_unauthorized_access() -> None:
    owner_scope = _scope()
    other_scope = ScopeContext(
        principal_id="prn_other_user",
        session_id="ses_other_user",
        workspace_id="wsp_other_workspace",
        project_id="prj_other_project",
        role=MembershipRole.OWNER,
    )
    queue = InMemoryRunQueue()
    run = _h3_run(quarantine_reason="comfy_failed")
    queue._runs[run.run_id] = run

    app = create_app(scope=other_scope, queue=queue)
    with TestClient(app) as client:
        response = client.get(f"/api/v1/jobs/{run.run_id}")

    assert response.status_code in {403, 404}
