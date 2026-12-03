from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import ImageExecutionSelection, MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue

import apps.api.main as api_main
from apps.api.main import create_app


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_job_catalog_gate",
        session_id="ses_job_catalog_gate",
        workspace_id="wsp_job_catalog_gate",
        project_id="prj_job_catalog_gate",
        role=MembershipRole.OWNER,
    )


@pytest.mark.asyncio
async def test_polling_an_unfinished_job_does_not_build_the_image_catalog(monkeypatch) -> None:
    """GET /jobs/{id} is polled about once a second while a Run is active.

    The image catalog is only consumed by the History-restore snapshot of a
    succeeded image Run, so an unfinished Run must not pay for building it.
    """

    scope = _scope()
    queue = InMemoryRunQueue()
    selection = ImageExecutionSelection(
        image_model_selection_id="ims_job_catalog_gate",
        engine_id="ien_job_catalog_gate",
        family_id="ifm_job_catalog_gate",
        model_id="imd_job_catalog_gate",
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
        idempotency_key="job-catalog-gate-001",
    )
    builds: list[object] = []

    async def counting_catalog(app_state, **kwargs):
        builds.append(kwargs)
        return {"selections": (), "families": (), "engines": ()}

    monkeypatch.setattr(api_main, "_build_image_catalog", counting_catalog)
    app = create_app(scope=scope, queue=queue)
    with TestClient(app) as client:
        first = client.get(f"/api/v1/jobs/{created.run.run_id}")
        second = client.get(f"/api/v1/jobs/{created.run.run_id}")

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert first.json()["status"] == "queued"
    assert first.json().get("generation_snapshot") is None
    assert builds == []
