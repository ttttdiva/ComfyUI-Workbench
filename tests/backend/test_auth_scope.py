from __future__ import annotations

from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.security import FakeScopeResolver
from generation_studio.queue import InMemoryRunQueue


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_default_api_fails_closed_and_forged_scope_headers_are_rejected() -> None:
    client = TestClient(create_app())
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/capabilities").status_code == 401
    response = client.post("/api/v1/jobs", json={"prompt": "x", "idempotency_key": "auth-test-1"})
    assert response.status_code == 401
    assert client.post(
        "/api/v1/jobs",
        json={"prompt": "x", "idempotency_key": "auth-test-2"},
        headers={"X-Principal-Id": opaque_id("prn"), "X-Role": "owner"},
    ).status_code == 401
    assert client.post(
        "/api/v1/jobs",
        json={"prompt": "x", "idempotency_key": "auth-test-2b"},
        headers={"Authorization": "Bearer short"},
    ).status_code == 401


def test_explicit_fake_resolver_is_the_only_test_scope_source() -> None:
    resolver = FakeScopeResolver(_scope(), token="test-token-12345678901234567890")
    client = TestClient(create_app(auth_resolver=resolver))
    assert client.post("/api/v1/jobs", json={"prompt": "x", "idempotency_key": "auth-test-3"}).status_code == 202
    assert client.post(
        "/api/v1/jobs",
        json={"prompt": "x", "idempotency_key": "auth-test-4"},
        headers={"Authorization": "Bearer wrong-token"},
    ).status_code == 401


def test_cross_scope_object_is_hidden_as_not_found() -> None:
    first = _scope()
    second = _scope()
    queue = InMemoryRunQueue()
    first_client = TestClient(create_app(auth_resolver=FakeScopeResolver(first), queue=queue))
    created = first_client.post("/api/v1/jobs", json={"prompt": "x", "idempotency_key": "scope-test-1"})
    assert created.status_code == 202
    second_client = TestClient(create_app(auth_resolver=FakeScopeResolver(second), queue=queue))
    assert second_client.get(f"/api/v1/jobs/{created.json()['job_id']}").status_code == 404
