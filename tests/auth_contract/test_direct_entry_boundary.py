"""Entry-boundary contract: direct entry needs no credential, public entry does.

The entry is decided by the accepting listener socket.  These synthetic ASGI
checks pin that a fresh client without cookie/session/token can use the
direct entry, that headers never promote a request to direct, and that the
authenticated public entry still rejects unauthenticated requests.
"""

from __future__ import annotations

from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from apps.api.direct_entry import DirectEntryConfig, DirectEntryConfigurationError
from apps.api.direct_main import build_direct_app
from apps.api.main import create_app
from generation_studio.auth_lifecycle import InMemoryAuthLifecycle, ScopeMembership
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.security import AuthenticationError, FakeScopeResolver, TokenService

PRINCIPAL = "prn_direct_entry01"
WORKSPACE = "wsp_direct_entry01"
PROJECT = "prj_direct_entry01"
OTHER_PROJECT = "prj_direct_entry02"
FOREIGN_PROJECT = "prj_foreign_entry01"
DIRECT_BASE = "http://127.0.0.1:8001"
PUBLIC_BASE = "http://127.0.0.1:8000"
LAN_CLIENT = ("192.168.0.23", 51_000)


def _lifecycle() -> InMemoryAuthLifecycle:
    memberships = {
        PROJECT: ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.OWNER, policy_version=2),
        OTHER_PROJECT: ScopeMembership(PRINCIPAL, WORKSPACE, OTHER_PROJECT, MembershipRole.EDITOR, policy_version=2),
    }
    return InMemoryAuthLifecycle(
        TokenService(pepper="direct-entry-synthetic", access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=1)),
        membership_resolver=lambda principal, workspace, project: memberships.get(project)
        if principal == PRINCIPAL and workspace == WORKSPACE
        else None,
    )


def _direct_config() -> DirectEntryConfig:
    return DirectEntryConfig(principal_id=PRINCIPAL, workspace_id=WORKSPACE, project_id=PROJECT)


def _direct_client(*, base_url: str = DIRECT_BASE, client=LAN_CLIENT, lifecycle=None) -> TestClient:
    app = create_app(
        app_entrypoint="direct",
        direct_entry_config=_direct_config(),
        auth_lifecycle=lifecycle or _lifecycle(),
        database_url="",
    )
    return TestClient(app, base_url=base_url, client=client)


class _BearerOnlyResolver(FakeScopeResolver):
    """Synthetic public resolver that requires the bearer, like production."""

    async def resolve(self, authorization: str | None):
        if authorization != f"Bearer {self.token}":
            raise AuthenticationError("authentication required")
        return await super().resolve(authorization)


def _public_client(*, client=("127.0.0.1", 52_000)) -> TestClient:
    scope = ScopeContext(
        principal_id=PRINCIPAL,
        session_id="ses_public_entry01",
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        role=MembershipRole.OWNER,
    )
    app = create_app(app_entrypoint="public", auth_resolver=_BearerOnlyResolver(scope, token="public-entry-token"))
    return TestClient(app, base_url=PUBLIC_BASE, client=client)


def test_fresh_direct_client_uses_the_app_without_any_credential() -> None:
    client = _direct_client()
    assert not client.cookies

    entry = client.get("/api/v1/entry")
    assert entry.status_code == 200
    assert entry.json() == {"schema_version": "1.0", "entry": "direct", "auth_required": False}

    context = client.get("/api/v1/entry/context")
    assert context.status_code == 200
    body = context.json()
    assert body["entry"] == "direct" and body["auth_required"] is False
    assert body["session"]["principal_id"] == PRINCIPAL
    assert body["session"]["workspace_id"] == WORKSPACE
    assert body["session"]["project_id"] == PROJECT
    assert body["session"]["role"] == "owner"
    flat = str(body).lower()
    assert "token" not in flat and "cookie" not in flat

    session = client.get("/api/v1/session")
    assert session.status_code == 200
    assert session.json()["scope"] == {"workspace_id": WORKSPACE, "project_id": PROJECT}
    # Nothing was issued to the browser on the way.
    assert "set-cookie" not in {key.lower() for key in session.headers}
    assert not client.cookies


def test_direct_project_switch_rechecks_membership_without_a_session_row() -> None:
    client = _direct_client()
    switched = client.post("/api/v1/session/project", json={"project_id": OTHER_PROJECT})
    assert switched.status_code == 200
    assert switched.json()["scope"]["project_id"] == OTHER_PROJECT
    assert client.get("/api/v1/session").json()["scope"]["project_id"] == OTHER_PROJECT

    denied = client.post("/api/v1/session/project", json={"project_id": FOREIGN_PROJECT})
    assert denied.status_code == 403
    assert client.get("/api/v1/session").json()["scope"]["project_id"] == OTHER_PROJECT


def test_direct_ignores_public_credentials_a_browser_may_still_hold() -> None:
    client = _direct_client()
    client.cookies.set("__Host-studio_access", "stale-public-cookie")
    response = client.get("/api/v1/session", headers={"Authorization": "Bearer stale-public-token"})
    assert response.status_code == 200


def test_direct_rejects_scope_assertion_headers() -> None:
    response = _direct_client().get("/api/v1/session", headers={"X-Project-Id": FOREIGN_PROJECT})
    assert response.status_code == 400


def test_direct_process_does_not_mount_credential_issuing_routes() -> None:
    client = _direct_client()
    assert client.post("/api/v1/auth/session", json={}).status_code == 404
    assert client.get("/api/v1/auth/aoitalk/current").status_code == 404
    assert client.post("/api/v1/auth/signout", json={}).status_code == 404


def test_direct_process_answers_nothing_on_another_socket_even_with_spoofed_headers() -> None:
    spoofed = {
        "Host": "127.0.0.1:8001",
        "X-Forwarded-Port": "8001",
        "X-Forwarded-For": "192.168.0.23",
        "Forwarded": "for=192.168.0.23;host=127.0.0.1:8001",
        "X-Studio-Entry": "direct",
    }
    client = _direct_client(base_url="http://127.0.0.1:8000")
    for path in ("/api/v1/entry", "/api/v1/entry/context", "/api/v1/session", "/api/v1/health"):
        assert client.get(path, headers=spoofed).status_code == 404


def test_direct_membership_failure_is_not_a_sign_in_prompt() -> None:
    lifecycle = InMemoryAuthLifecycle(
        TokenService(pepper="direct-entry-missing", access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=1)),
        membership_resolver=lambda *_args: None,
    )
    response = _direct_client(lifecycle=lifecycle).get("/api/v1/session")
    assert response.status_code == 503
    assert response.headers.get("www-authenticate") is None


def test_public_entry_rejects_unauthenticated_requests_and_headers_cannot_claim_direct() -> None:
    client = _public_client(client=LAN_CLIENT)
    entry = client.get("/api/v1/entry")
    assert entry.json() == {"schema_version": "1.0", "entry": "public", "auth_required": True}
    assert client.get("/api/v1/entry/context").status_code == 404

    spoofed = {
        "Host": "127.0.0.1:8001",
        "X-Forwarded-Port": "8001",
        "X-Forwarded-For": "127.0.0.1",
        "Forwarded": "for=127.0.0.1;host=127.0.0.1:8001",
        "X-Studio-Entry": "direct",
        "Origin": "https://127.0.0.1:6013",
    }
    assert client.get("/api/v1/session").status_code == 401
    assert client.get("/api/v1/session", headers=spoofed).status_code == 401


def test_public_entry_succeeds_after_authentication() -> None:
    client = _public_client()
    response = client.get("/api/v1/session", headers={"Authorization": "Bearer public-entry-token"})
    assert response.status_code == 200
    assert response.json()["scope"]["project_id"] == PROJECT


def test_direct_factory_requires_trusted_marker_and_complete_context() -> None:
    with pytest.raises(DirectEntryConfigurationError):
        build_direct_app(environ={})
    with pytest.raises(DirectEntryConfigurationError):
        build_direct_app(environ={"GENERATION_STUDIO_PROCESS_ENTRYPOINT": "direct"})
    with pytest.raises(DirectEntryConfigurationError):
        DirectEntryConfig(principal_id=PRINCIPAL, workspace_id=WORKSPACE, project_id=PROJECT, host="0.0.0.0")
    config = DirectEntryConfig.from_env(
        {
            "GENERATION_STUDIO_DIRECT_PRINCIPAL_ID": PRINCIPAL,
            "GENERATION_STUDIO_DIRECT_WORKSPACE_ID": WORKSPACE,
            "GENERATION_STUDIO_DIRECT_PROJECT_ID": PROJECT,
        }
    )
    assert (config.host, config.port) == ("127.0.0.1", 8001)
    assert config.session_id.startswith("ses_direct_")
