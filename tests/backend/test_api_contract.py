from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import FakeComfyAdapter, HttpComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.repository import PostgresRunStore
from generation_studio.security import (
    FailClosedScopeResolver,
    FakeScopeResolver,
    PostgresScopeResolver,
)
from pydantic import ValidationError

from apps.api.image_generation_contracts import ImageGenerationRequest, PromptFragmentReference
from apps.api.main import _startup_builtin_provisioning_enabled, create_app


def fake_auth() -> FakeScopeResolver:
    return FakeScopeResolver(
        ScopeContext(
            principal_id=opaque_id("prn"),
            session_id=opaque_id("ses"),
            workspace_id=opaque_id("wsp"),
            project_id=opaque_id("prj"),
            role=MembershipRole.OWNER,
        )
    )


def test_image_generation_request_accepts_server_owned_positive_prompt_sources() -> None:
    preset_only = ImageGenerationRequest(
        prompt="",
        preset_ids=("pst_aaaaaaaaaaaa",),
        idempotency_key="preset-only-001",
    )
    assert preset_only.prompt == ""
    assert preset_only.preset_ids == ("pst_aaaaaaaaaaaa",)

    omitted_prompt_preset_only = ImageGenerationRequest(
        preset_ids=("pst_aaaaaaaaaaaa",),
        idempotency_key="preset-only-002",
    )
    assert omitted_prompt_preset_only.prompt == ""

    fragment_only = ImageGenerationRequest(
        prompt_fragments=(
            PromptFragmentReference(
                component_id="vpc_aaaaaaaaaaaa",
                component_revision_id="vpcr_aaaaaaaaaaaa",
            ),
        ),
        idempotency_key="fragment-only-001",
    )
    assert fragment_only.prompt == ""
    assert len(fragment_only.prompt_fragments) == 1


def test_image_generation_request_rejects_missing_positive_prompt_source() -> None:
    with pytest.raises(
        ValidationError,
        match="image generation requires prompt text, a generation preset, or a Prompt Library fragment",
    ):
        ImageGenerationRequest(prompt="", idempotency_key="empty-prompt-001")

    with pytest.raises(
        ValidationError,
        match="image generation requires prompt text, a generation preset, or a Prompt Library fragment",
    ):
        ImageGenerationRequest(idempotency_key="empty-prompt-002")


# Structural upload fixture: the public asset endpoint performs a bounded
# container probe instead of trusting the Content-Type header.
PNG_FIXTURE = (
    b"\x89PNG\r\n\x1a\n"
    + (13).to_bytes(4, "big")
    + b"IHDR"
    + (1).to_bytes(4, "big")
    + (1).to_bytes(4, "big")
    + bytes([8, 2, 0, 0, 0])
    + b"\x00\x00\x00\x00"
)


def test_api_publishes_only_canonical_routes_and_statuses() -> None:
    client = TestClient(create_app(auth_resolver=fake_auth()))
    assert client.get("/health").status_code == 404
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/capabilities").status_code == 200
    assert client.get("/api/v1/session").status_code == 200
    assert client.get("/api/v1/workspaces").status_code == 200
    assert client.get("/api/v1/jobs/not-a-run-id").status_code == 422

    created = client.post("/api/v1/jobs", json={"prompt": "a room", "idempotency_key": "api-contract-1"})
    assert created.status_code == 202
    payload = created.json()
    assert payload["job_id"].startswith("run_")
    assert "prompt_id" not in payload
    assert "id" not in payload

    cancelled = client.post(f"/api/v1/jobs/{payload['job_id']}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "cancelled"
    assert "canceled" not in cancelled.text

    scope = client.get("/api/v1/session").json()["scope"]
    assert client.get("/api/v1/projects").status_code == 200
    assert client.get(f"/api/v1/projects?workspace_id={scope['workspace_id']}").status_code == 200
    assert client.post("/api/v1/workspaces", json={"label": "Test workspace"}).status_code == 201
    project_body = {"label": "Test project", "idempotency_key": "api-project-create-1"}
    created_project = client.post("/api/v1/projects", json=project_body)
    assert created_project.status_code == 201
    rejected_workspace_input = client.post(
        "/api/v1/projects",
        json={"label": "Unexpected workspace", "workspace_id": scope["workspace_id"], "idempotency_key": "api-project-create-2"},
    )
    assert rejected_workspace_input.status_code == 422
    replayed_project = client.post("/api/v1/projects", json=project_body)
    assert replayed_project.status_code == 201
    assert replayed_project.json()["project_id"] == created_project.json()["project_id"]
    assert client.post("/api/v1/projects", json=project_body | {"label": "Different"}).status_code == 409
    assert client.get("/api/v1/projects").json()[-1]["project_id"] == created_project.json()["project_id"]
    events = client.get("/api/v1/events")
    assert events.status_code == 200
    assert events.headers["content-type"].startswith("text/event-stream")
    assert '"type": "run.status"' in events.text
    assert '"event_id"' not in events.text
    cursors = re.findall(r'"cursor": "(cur_[0-9]{20})"', events.text)
    assert cursors == sorted(cursors)
    if cursors:
        replay = client.get(f"/api/v1/events?cursor={cursors[0]}")
        assert replay.status_code == 200
        assert cursors[0] not in re.findall(r'"cursor": "(cur_[0-9]{20})"', replay.text)
    assert client.get("/api/v1/events?cursor=evt_not-monotonic").status_code == 422


def test_runtime_openapi_uses_canonical_bearer_security_contract() -> None:
    client = TestClient(create_app(auth_resolver=fake_auth()))
    response = client.get("/openapi.json")
    assert response.status_code == 200
    document = response.json()
    assert document["security"] == [{"BearerAuth": []}]
    assert document["components"]["securitySchemes"]["BearerAuth"] == {
        "type": "http",
        "scheme": "bearer",
        "bearerFormat": "opaque-access-token",
    }
    assert document["paths"]["/api/v1/health"]["get"]["security"] == []
    assert "/api/v1/capabilities" in document["paths"]
    yaml = pytest.importorskip("yaml")
    contract_path = Path(__file__).resolve().parents[2] / "packages/contracts/openapi.yaml"
    static = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    for path, operations in static["paths"].items():
        for method, operation in operations.items():
            if method not in {"get", "post", "put", "patch", "delete", "options", "head"}:
                continue
            expected = operation.get("security", static.get("security"))
            actual_operation = document["paths"][path][method]
            assert actual_operation.get("security", document.get("security")) == expected


def test_static_canvas_agent_openapi_matches_durable_prompt_job_boundary() -> None:
    yaml = pytest.importorskip("yaml")
    contract_path = Path(__file__).resolve().parents[2] / "packages/contracts/openapi.yaml"
    static = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    paths = static["paths"]

    create = paths["/api/v1/canvases/{canvas_id}/agent/jobs"]["post"]
    create_schema = create["requestBody"]["content"]["application/json"]["schema"]
    assert create_schema == {"$ref": "#/components/schemas/CanvasAgentJobCreateRequest"}
    assert create["responses"]["202"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/CanvasAgentJob"
    }

    get_job = paths["/api/v1/canvases/{canvas_id}/agent/jobs/{job_id}"]["get"]
    job_parameter = paths["/api/v1/canvases/{canvas_id}/agent/jobs/{job_id}"]["parameters"][1]
    assert job_parameter["schema"] == {"$ref": "#/components/schemas/PromptGenerationJobId"}
    assert get_job["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/CanvasAgentJob"
    }

    plan_apply = paths["/api/v1/canvases/{canvas_id}/agent/plans/{plan_id}/apply"]["post"]
    assert plan_apply["responses"]["202"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/CanvasAgentPlanApplyResponse"
    }
    assert "/api/v1/canvases/{canvas_id}/agent/plans/{plan_id}/discard" in paths
    discard = paths["/api/v1/canvases/{canvas_id}/agent/plans/{plan_id}/discard"]["post"]
    assert discard["operationId"] == "discardCanvasAgentPlan"
    assert discard["responses"]["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/CanvasAgentProposal"
    }

    request_properties = static["components"]["schemas"]["CanvasAgentJobCreateRequest"]["properties"]
    assert request_properties["expected_revision_id"]["pattern"] == r"^cvr_[A-Za-z0-9_-]{8,160}$"


def test_asset_metadata_is_relative_and_secret_free() -> None:
    client = TestClient(create_app(auth_resolver=fake_auth()))
    response = client.post("/api/v1/assets", content=PNG_FIXTURE, headers={"content-type": "image/png"})
    assert response.status_code == 201
    payload = response.json()
    assert payload["schema_version"] == "1.0"
    assert payload["storage_key"].startswith("objects/sha256/")
    assert all("/" not in str(value) for key, value in payload.items() if key in {"workspace_id", "project_id", "asset_id"})
    assert "token" not in response.text.lower()


def test_job_parameters_reject_paths_and_secret_fields() -> None:
    client = TestClient(create_app(auth_resolver=fake_auth()))
    for parameters in ({"model_path": "C:/models/checkpoint.safetensors"}, {"api_token": "never-store"}):
        response = client.post("/api/v1/jobs", json={"parameters": parameters, "idempotency_key": "unsafe-params-1"})
        assert response.status_code == 422


def test_app_factory_reads_production_environment(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:5432/studio")
    monkeypatch.setenv("GENERATION_STUDIO_TOKEN_PEPPER", "stable-test-pepper")
    monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(tmp_path))
    monkeypatch.setenv("GENERATION_STUDIO_COMFY_URL", "http://127.0.0.1:8188")
    app = create_app()
    state = app.state.studio
    assert isinstance(state.run_store, PostgresRunStore)
    assert isinstance(state.auth_resolver, PostgresScopeResolver)
    assert isinstance(state.adapter, HttpComfyAdapter)
    monkeypatch.delenv("GENERATION_STUDIO_TOKEN_PEPPER")
    fail_closed = create_app()
    assert isinstance(fail_closed.state.studio.run_store, PostgresRunStore)
    assert isinstance(fail_closed.state.studio.auth_resolver, FailClosedScopeResolver)


def test_startup_builtin_provisioning_flag_is_strict(monkeypatch) -> None:
    monkeypatch.delenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", raising=False)
    assert _startup_builtin_provisioning_enabled() is True
    for raw in ("1", "true", "yes", "on", " TRUE "):
        monkeypatch.setenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", raw)
        assert _startup_builtin_provisioning_enabled() is True
    for raw in ("0", "false", "no", "off", " FALSE "):
        monkeypatch.setenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", raw)
        assert _startup_builtin_provisioning_enabled() is False
    monkeypatch.setenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", "sometimes")
    with pytest.raises(ValueError, match="must be a boolean"):
        _startup_builtin_provisioning_enabled()


def test_startup_builtin_provisioning_hook_is_disabled_only_by_explicit_flag(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:5432/studio")
    monkeypatch.setenv("GENERATION_STUDIO_TOKEN_PEPPER", "stable-test-pepper")
    monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(tmp_path))
    monkeypatch.setenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", "false")
    disabled = create_app()
    assert not any(
        getattr(handler, "__name__", "") == "_provision_prompt_program_builtins"
        for handler in disabled.router.on_startup
    )

    monkeypatch.setenv("GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP", "true")
    enabled = create_app()
    assert any(
        getattr(handler, "__name__", "") == "_provision_prompt_program_builtins"
        for handler in enabled.router.on_startup
    )


def test_production_without_comfy_endpoint_is_fail_closed(monkeypatch, tmp_path) -> None:
    """A DB-configured app must not silently select the deterministic fake."""

    from generation_studio.comfy import UnavailableComfyAdapter

    monkeypatch.setenv("GENERATION_STUDIO_DATABASE_URL", "postgresql+asyncpg://127.0.0.1:5432/studio")
    monkeypatch.setenv("GENERATION_STUDIO_TOKEN_PEPPER", "stable-test-pepper")
    monkeypatch.setenv("GENERATION_STUDIO_CAS_ROOT", str(tmp_path))
    monkeypatch.delenv("GENERATION_STUDIO_COMFY_URL", raising=False)
    app = create_app()
    assert isinstance(app.state.studio.adapter, UnavailableComfyAdapter)
    assert not isinstance(app.state.studio.adapter, FakeComfyAdapter)


def test_static_tag_dictionary_contract_covers_import_and_sources() -> None:
    yaml = pytest.importorskip("yaml")
    contract_path = Path(__file__).resolve().parents[2] / "packages/contracts/openapi.yaml"
    static = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    paths = static["paths"]
    for path, method in (
        ("/api/v1/tag-dictionary/suggest", "get"),
        ("/api/v1/tag-dictionary/related", "get"),
        ("/api/v1/tag-dictionary/entries", "get"),
        ("/api/v1/tag-dictionary/entries/{name}", "put"),
        ("/api/v1/tag-dictionary/entries/{name}", "delete"),
        ("/api/v1/tag-dictionary/entries/{name}/favorite", "post"),
        ("/api/v1/tag-dictionary/import", "post"),
    ):
        assert method in paths[path]
    schemas = static["components"]["schemas"]
    assert schemas["TagSources"]["propertyNames"]["pattern"] == r"^[a-z][a-z0-9_]{1,31}$"
    for schema in ("TagEntry", "TagEntryInput"):
        assert schemas[schema]["properties"]["sources"] == {"$ref": "#/components/schemas/TagSources"}
    assert set(schemas["TagImportResult"]["required"]) == {
        "imported", "merged", "alias_merged", "updated", "skipped", "errors"
    }
    operation = paths["/api/v1/tag-dictionary/import"]["post"]
    assert operation["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/TagImportRequest"
    }
