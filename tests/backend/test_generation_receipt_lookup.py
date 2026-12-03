"""Scoped, read-only Generation Studio receipt lookup contract tests."""

from __future__ import annotations

import asyncio
import json

from fastapi.testclient import TestClient
from generation_studio.domain import (
    ExecutionManifest,
    ImageExecutionSelection,
    MembershipRole,
    OutputVersion,
    RunStatus,
    ScopeContext,
)
from generation_studio.queue import InMemoryRunQueue

from apps.api.main import create_app


def _scope(
    *,
    principal: str = "prn_aaaaaaaaaaaa",
    workspace: str = "wsp_bbbbbbbbbbbb",
    project: str = "prj_cccccccccccc",
    role: MembershipRole = MembershipRole.OWNER,
) -> ScopeContext:
    return ScopeContext(
        principal_id=principal,
        session_id="ses_dddddddddddd",
        workspace_id=workspace,
        project_id=project,
        role=role,
    )


def _seed_successful_run(scope: ScopeContext, key: str) -> tuple[InMemoryRunQueue, str, str, str]:
    queue = InMemoryRunQueue()
    asset_id = "ast_eeeeeeeeeeee"
    output_version_id = "outv_ffffffffffff"
    manifest_id = "man_gggggggggggg"
    request = {
        "purpose": "image_generation",
        "output_kind": "image",
        "executor_kind": "remote_image",
        "provider_id": "secret-provider-must-not-escape",
        "model_id": "secret-model-must-not-escape",
        "image_model_selection_id": "ims_hhhhhhhhhhhh",
        "image_selection": {
            "image_model_selection_id": "ims_hhhhhhhhhhhh",
            "engine_id": "remote",
            "family_id": "image",
            "model_id": "mdl_iiiiiiiiiiii",
        },
        "prompt": "secret prompt must not escape the receipt",
        "external_provenance": {
            "origin_system": "aoi_talk",
            "automation_run_id": "auto_jjjjjjjjjjjj",
            "candidate_id": "candidate_kkkkkkkk",
            "correlation_id": "corr_llllllllllll",
        },
        "output_asset_ids": [asset_id],
        "output_version_ids": [output_version_id],
    }
    result = asyncio.run(queue.create_run(scope, request, idempotency_key=key))
    internal = queue._runs[result.run.run_id]
    internal.status = RunStatus.SUCCEEDED
    internal.progress = 1.0
    internal.output_asset_ids = (asset_id,)
    internal.output_version_id = output_version_id
    internal.manifest_id = manifest_id
    internal.request_json = {**internal.request_json, "output_asset_ids": [asset_id], "output_version_ids": [output_version_id]}
    asyncio.run(
        queue.create_asset(
            scope,
            {
                "asset_id": asset_id,
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "checksum": "0" * 64,
                "mime_type": "image/png",
                "byte_size": 1_396_799,
                "width": 1024,
                "height": 1472,
                "storage_key": "objects/sha256/00/" + "0" * 64,
                "state": "ready",
            },
        )
    )
    queue._output_versions[output_version_id] = OutputVersion(
        output_version_id=output_version_id,
        output_id="out_mmmmmmmmmmmm",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        asset_id=asset_id,
        run_id=result.run.run_id,
        manifest_id=manifest_id,
        checksum="0" * 64,
        version=1,
        immutable=True,
    )
    return queue, result.run.run_id, asset_id, manifest_id


def _register_output_metadata(app, scope: ScopeContext, run_id: str, asset_id: str, manifest_id: str) -> None:
    core = app.state.studio.core_store
    core.register_asset(
        {
            "asset_id": asset_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": "0" * 64,
            "mime_type": "image/png",
            "byte_size": 1_396_799,
            "width": 1024,
            "height": 1472,
            "state": "ready",
        }
    )
    manifest = ExecutionManifest(
        manifest_id=manifest_id,
        run_id=run_id,
        scope=scope,
        executor_kind="remote_image",
        provider_id="internal-provider",
        model_id="internal-model",
        image_selection=ImageExecutionSelection(
            image_model_selection_id="ims_hhhhhhhhhhhh",
            engine_id="remote",
            family_id="image",
            model_id="mdl_iiiiiiiiiiii",
        ),
        purpose="image_generation",
        input_asset_ids=(),
    )
    core.register_manifest(manifest_id, manifest.model_dump(mode="json"), scope)


def test_lookup_returns_scoped_safe_receipt_and_existing_output_metadata() -> None:
    scope = _scope()
    key = "1" * 64
    queue, run_id, asset_id, manifest_id = _seed_successful_run(scope, key)
    app = create_app(scope=scope, queue=queue)
    _register_output_metadata(app, scope, run_id, asset_id, manifest_id)
    event_count = len(queue._events)

    with TestClient(app) as client:
        response = client.get(f"/api/v1/jobs/by-idempotency/{key}")

    assert response.status_code == 200
    body = response.json()
    assert body["run_id"] == run_id
    assert body["status"] == "succeeded"
    assert body["idempotency_key"] == key
    assert body["external_idempotency_key"] == key
    assert body["correlation_id"] == "corr_llllllllllll"
    assert body["image_model_selection_id"] == "ims_hhhhhhhhhhhh"
    assert body["manifest_id"] == manifest_id
    assert body["manifest"]["manifest_id"] == manifest_id
    assert body["output_asset_ids"] == [asset_id]
    assert body["output_version_ids"] == ["outv_ffffffffffff"]
    assert body["outputs"][0]["sha256"] == "0" * 64
    assert body["outputs"][0]["width"] == 1024
    assert body["outputs"][0]["height"] == 1472
    assert "secret prompt must not escape" not in json.dumps(body)
    assert "secret-provider" not in json.dumps(body)
    assert "request_json" not in body
    assert len(queue._events) == event_count


def test_lookup_hides_missing_cross_scope_and_private_receipts() -> None:
    owner = _scope()
    key = "2" * 64
    queue, _run_id, _asset_id, _manifest_id = _seed_successful_run(owner, key)

    other_workspace = _scope(workspace="wsp_mmmmmmmmmmmm")
    other_project = _scope(project="prj_mmmmmmmmmmmm")
    other_owner = _scope(principal="prn_mmmmmmmmmmmm")
    private_principal = _scope(principal="prn_nnnnnnnnnnnn", role=MembershipRole.VIEWER)
    missing_key = "3" * 64

    with TestClient(create_app(scope=other_workspace, queue=queue)) as client:
        assert client.get(f"/api/v1/jobs/by-idempotency/{key}").status_code == 404
        assert client.get(f"/api/v1/jobs/by-idempotency/{missing_key}").status_code == 404

    with TestClient(create_app(scope=other_project, queue=queue)) as client:
        assert client.get(f"/api/v1/jobs/by-idempotency/{key}").status_code == 404

    with TestClient(create_app(scope=other_owner, queue=queue)) as client:
        assert client.get(f"/api/v1/jobs/by-idempotency/{key}").status_code == 200

    with TestClient(create_app(scope=private_principal, queue=queue)) as client:
        assert client.get(f"/api/v1/jobs/by-idempotency/{key}").status_code == 404


def test_lookup_is_get_only() -> None:
    scope = _scope()
    key = "4" * 64
    queue, _run_id, _asset_id, _manifest_id = _seed_successful_run(scope, key)
    event_count = len(queue._events)
    with TestClient(create_app(scope=scope, queue=queue)) as client:
        assert client.post(f"/api/v1/jobs/by-idempotency/{key}").status_code == 405
    assert len(queue._events) == event_count


def test_lookup_fails_closed_when_output_version_is_missing_or_not_run_bound() -> None:
    scope = _scope()
    key = "5" * 64
    queue, run_id, asset_id, manifest_id = _seed_successful_run(scope, key)
    app = create_app(scope=scope, queue=queue)
    _register_output_metadata(app, scope, run_id, asset_id, manifest_id)

    queue._output_versions.pop("outv_ffffffffffff")
    with TestClient(app) as client:
        missing = client.get(f"/api/v1/jobs/by-idempotency/{key}")
    assert missing.status_code == 200
    assert missing.json()["output_asset_ids"] == []
    assert missing.json()["output_version_ids"] == []
    assert missing.json()["outputs"] == []

    queue, run_id, asset_id, manifest_id = _seed_successful_run(scope, "6" * 64)
    app = create_app(scope=scope, queue=queue)
    _register_output_metadata(app, scope, run_id, asset_id, manifest_id)
    queue._output_versions["outv_ffffffffffff"] = queue._output_versions["outv_ffffffffffff"].model_copy(
        update={"run_id": "run_mismatched1"}
    )
    with TestClient(app) as client:
        mismatched = client.get("/api/v1/jobs/by-idempotency/" + "6" * 64)
    assert mismatched.status_code == 200
    assert mismatched.json()["output_asset_ids"] == []
    assert mismatched.json()["output_version_ids"] == []
    assert mismatched.json()["outputs"] == []


def test_lookup_preserves_video_selector_as_video_proof() -> None:
    scope = _scope()
    key = "7" * 64
    queue, run_id, _asset_id, _manifest_id = _seed_successful_run(scope, key)
    internal = queue._runs[run_id]
    internal.purpose = "video_prompt"
    internal.output_kind = "video"
    internal.executor_kind = "remote_video"
    internal.output_asset_ids = ()
    internal.output_version_id = None
    internal.manifest_id = None
    internal.request_json = {
        **internal.request_json,
        "purpose": "video_prompt",
        "output_kind": "video",
        "executor_kind": "remote_video",
        "workflow_selector_id": "wsl_videoselector1",
        "image_model_selection_id": None,
    }
    with TestClient(create_app(scope=scope, queue=queue)) as client:
        response = client.get(f"/api/v1/jobs/by-idempotency/{key}")
    assert response.status_code == 200
    body = response.json()
    assert body["output_kind"] == "video"
    assert body["image_model_selection_id"] is None
    assert body["video_model_selection_id"] == "wsl_videoselector1"
    assert body["model_selection_id"] == "wsl_videoselector1"


def test_lookup_marks_partial_two_output_receipt_pending() -> None:
    scope = _scope()
    key = "8" * 64
    queue, run_id, first_asset_id, manifest_id = _seed_successful_run(scope, key)
    second_asset_id = "ast_qqqqqqqqqqqq"
    second_version_id = "outv_rrrrrrrrrrrr"
    internal = queue._runs[run_id]
    internal.output_asset_ids = (first_asset_id, second_asset_id)
    internal.request_json = {
        **internal.request_json,
        "output_asset_ids": [first_asset_id, second_asset_id],
        "output_version_ids": ["outv_ffffffffffff", second_version_id],
    }
    app = create_app(scope=scope, queue=queue)
    _register_output_metadata(app, scope, run_id, first_asset_id, manifest_id)
    app.state.studio.core_store.register_asset(
        {
            "asset_id": second_asset_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": "1" * 64,
            "mime_type": "image/png",
            "byte_size": 10,
            "width": 64,
            "height": 64,
            "state": "ready",
        }
    )
    with TestClient(app) as client:
        response = client.get(f"/api/v1/jobs/by-idempotency/{key}")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "output_pending"
    assert body["outputs"] and len(body["outputs"]) == 1
    assert body["output_asset_ids"] == [first_asset_id]
    assert body["output_version_ids"] == ["outv_ffffffffffff"]
