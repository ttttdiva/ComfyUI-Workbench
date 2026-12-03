from __future__ import annotations

import asyncio

import httpx
from fastapi.testclient import TestClient
import pytest

from apps.api.main import create_app
from generation_studio.comfy import ComfyAdapterError, FakeComfyAdapter, HttpComfyAdapter, UnavailableComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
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


class FailingComfyAdapter(FakeComfyAdapter):
    def __init__(self, error: str) -> None:
        super().__init__()
        self.error = error

    async def capabilities(self):
        raise ComfyAdapterError(self.error)


@pytest.mark.parametrize(
    ("error", "expected_status", "expected_reason"),
    [
        ("ComfyUI request failed: ConnectError", "unreachable", "unreachable"),
        ("ComfyUI request failed: ConnectTimeout", "starting", "starting"),
        ("invalid /object_info response", "unavailable", "invalid_response"),
    ],
)
def test_comfy_capability_failure_is_typed_and_secret_free(error: str, expected_status: str, expected_reason: str) -> None:
    scope = _scope()
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            adapter=FailingComfyAdapter(error),
        )
    )

    response = client.get("/api/v1/capabilities")
    assert response.status_code == 200
    feature = next(item for item in response.json()["capabilities"] if item["kind"] == "feature")
    assert feature["dependency"] == "comfyui"
    assert feature["enabled"] is False
    assert feature["status"] == expected_status
    assert feature["reason_code"] == expected_reason
    assert feature["retryable"] is True
    assert feature["action"] == "retry"
    assert error not in response.text
    assert "ConnectError" not in response.text
    assert "traceback" not in response.text.lower()


def test_unconfigured_comfy_capability_is_actionable_without_offlining_studio() -> None:
    scope = _scope()
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            adapter=UnavailableComfyAdapter(),
        )
    )

    response = client.get("/api/v1/capabilities")
    assert response.status_code == 200
    feature = next(item for item in response.json()["capabilities"] if item["kind"] == "feature")
    assert feature["dependency"] == "comfyui"
    assert feature["status"] == "unavailable"
    assert feature["reason_code"] == "not_configured"
    assert feature["retryable"] is False
    assert feature["action"] == "open_launcher"
    # Studio's own control plane stays available while the optional GPU
    # dependency is absent.
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/session").status_code == 200


def test_ready_comfy_capability_keeps_legacy_fields_and_adds_status() -> None:
    scope = _scope()
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            adapter=FakeComfyAdapter(lora_names=("test.safetensors",)),
        )
    )

    response = client.get("/api/v1/capabilities")
    assert response.status_code == 200
    feature = next(item for item in response.json()["capabilities"] if item["kind"] == "feature")
    assert feature["enabled"] is True
    assert feature["dependency"] == "comfyui"
    assert feature["status"] == "available"
    assert feature["reason_code"] == "ready"
    assert feature["retryable"] is False
    assert feature["action"] is None


def test_comfy_adapter_action_errors_use_safe_typed_error_envelope() -> None:
    scope = _scope()
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
            adapter=FailingComfyAdapter("ComfyUI request failed: ConnectError https://127.0.0.1:8188/secret"),
        )
    )

    # Render-profile creation is one of the API paths that directly probes
    # Comfy.  The typed exception handler keeps its status/fields stable and
    # never echoes the adapter URL or exception text.
    response = client.post(
        "/api/v1/render-profiles",
        json={
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "label": "Comfy test profile",
            "workflow_version_id": "wfv_test_00000001",
            "required_models": [],
            "required_custom_nodes": [],
            "capability_ids": [],
        },
        headers={"Idempotency-Key": "comfy-error-envelope-1"},
    )
    assert response.status_code == 503
    body = response.json()["error"]
    assert body["code"] == "comfy_unavailable"
    assert body["retryable"] is True
    assert body["details"] == {
        "dependency": "comfyui",
        "status": "unreachable",
        "reason_code": "unreachable",
        "action": "retry",
    }
    assert "127.0.0.1" not in response.text
    assert "secret" not in response.text.lower()
    assert "ConnectError" not in response.text


def test_http_comfy_malformed_json_reaches_global_typed_error_handler() -> None:
    scope = _scope()

    async def malformed(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b'{"secret":"provider-secret"')

    injected = httpx.AsyncClient(
        base_url="http://127.0.0.1:8188",
        transport=httpx.MockTransport(malformed),
    )
    try:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=injected)
        client = TestClient(
            create_app(
                queue=InMemoryRunQueue(),
                scope=scope,
                auth_resolver=FakeScopeResolver(scope),
                adapter=adapter,
            )
        )
        response = client.post(
            "/api/v1/render-profiles",
            json={
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "label": "Malformed Comfy profile",
                "workflow_version_id": "wfv_test_00000001",
                "required_models": [],
                "required_custom_nodes": [],
                "capability_ids": [],
            },
            headers={"Idempotency-Key": "comfy-malformed-json-1"},
        )
        assert response.status_code == 503
        body = response.json()["error"]
        assert body["code"] == "comfy_unavailable"
        assert body["retryable"] is True
        assert body["details"] == {
            "dependency": "comfyui",
            "status": "unavailable",
            "reason_code": "invalid_response",
            "action": "retry",
        }
        assert "provider-secret" not in response.text
        assert "JSONDecodeError" not in response.text
        assert "traceback" not in response.text.lower()
    finally:
        asyncio.run(injected.aclose())
