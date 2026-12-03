from __future__ import annotations

import inspect
import json
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from generation_studio.auth_lifecycle import InMemoryAuthLifecycle, ScopeMembership
from generation_studio.domain import MembershipRole
from generation_studio.security import TokenService
from jsonschema import Draft202012Validator

from packages.contracts.validate import _collect_effective_route_methods

PRINCIPAL = "prn_aaaaaaaaaaaa"
WORKSPACE = "wsp_aaaaaaaaaaaa"
PROJECT = "prj_aaaaaaaaaaaa"
SECOND_PROJECT = "prj_bbbbbbbbbbbb"
BOOTSTRAP = "bst_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
SCHEMA_DIR = Path(__file__).resolve().parents[2] / "packages" / "contracts" / "json-schema"


def _assert_schema(filename: str, payload: dict[str, object]) -> None:
    schema = json.loads((SCHEMA_DIR / filename).read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(payload), key=lambda error: list(error.path))
    assert not errors, "; ".join(error.message for error in errors)


def _lifecycle() -> InMemoryAuthLifecycle:
    membership = ScopeMembership(
        PRINCIPAL,
        WORKSPACE,
        PROJECT,
        MembershipRole.EDITOR,
        policy_version=7,
    )
    return InMemoryAuthLifecycle(
        TokenService(
            pepper="auth-contract-pepper",
            access_ttl=timedelta(minutes=15),
            refresh_ttl=timedelta(days=30),
        ),
        membership_resolver=lambda *_args: membership,
        default_scope_resolver=lambda _principal: membership,
    )


def _app(lifecycle: InMemoryAuthLifecycle):
    from apps.api.main import create_app

    parameters = inspect.signature(create_app).parameters
    assert "auth_lifecycle" in parameters
    assert "bootstrap_authenticator" in parameters
    return create_app(
        auth_lifecycle=lifecycle,
        bootstrap_authenticator=lambda credential: PRINCIPAL if credential == BOOTSTRAP else None,
    )


def _issue(client: TestClient, *, bootstrap: str = BOOTSTRAP):
    return client.post(
        "/api/v1/auth/session",
        json={
            "schema_version": "1.0",
            "grant_type": "bootstrap_token",
            "bootstrap_token": bootstrap,
        },
    )


def test_auth_routes_are_mounted_with_legacy_session_compatibility() -> None:
    app = _app(_lifecycle())
    expected = {
        "/api/v1/auth/session": {"GET", "POST"},
        "/api/v1/auth/refresh": {"POST"},
        "/api/v1/auth/signout": {"POST"},
        "/api/v1/auth/revoke": {"POST"},
        "/api/v1/auth/revoke-family": {"POST"},
        "/api/v1/session": {"GET"},
        "/api/v1/session/project": {"POST"},
    }
    for path, methods in expected.items():
        mounted = _collect_effective_route_methods(app.routes).get(path, set())
        assert methods <= mounted, f"{path} missing {sorted(methods - mounted)}"


def test_auth_issue_current_refresh_reuse_and_legacy_session_http_flow() -> None:
    lifecycle = _lifecycle()
    with TestClient(_app(lifecycle)) as client:
        invalid = _issue(client, bootstrap="bst_bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb")
        assert invalid.status_code == 401
        issued_response = _issue(client)
        assert issued_response.status_code == 201, issued_response.text
        issued = issued_response.json()
        assert set(issued) == {"schema_version", "token_type", "access_token", "refresh_token", "session"}
        assert issued["access_token"].startswith("sta_")
        assert issued["refresh_token"].startswith("str_")
        session = issued["session"]
        assert session["role"] == "editor" and session["policy_version"] == 7
        assert session["workspace_id"] == WORKSPACE and session["project_id"] == PROJECT

        bearer = {"Authorization": f"Bearer {issued['access_token']}"}
        current = client.get("/api/v1/auth/session", headers=bearer)
        assert current.status_code == 200, current.text
        assert "access_token" not in current.text and "refresh_token" not in current.text
        assert current.json() == session

        legacy = client.get("/api/v1/session", headers=bearer)
        assert legacy.status_code == 200, legacy.text
        assert legacy.json()["session_id"] == session["session_id"]
        assert legacy.json()["principal_id"] == session["principal_id"]

        rotated_response = client.post(
            "/api/v1/auth/refresh",
            json={
                "schema_version": "1.0",
                "refresh_token": issued["refresh_token"],
            },
        )
        assert rotated_response.status_code == 200, rotated_response.text
        rotated = rotated_response.json()
        assert rotated["session"]["generation"] == 1
        assert rotated["access_token"] != issued["access_token"]
        assert rotated["refresh_token"] != issued["refresh_token"]
        assert client.get("/api/v1/auth/session", headers=bearer).status_code == 401

        replay = client.post(
            "/api/v1/auth/refresh",
            json={
                "schema_version": "1.0",
                "refresh_token": issued["refresh_token"],
            },
        )
        assert replay.status_code in {401, 409}
        rotated_bearer = {"Authorization": f"Bearer {rotated['access_token']}"}
        assert client.get("/api/v1/auth/session", headers=rotated_bearer).status_code == 401


def test_auth_signout_revokes_family_from_consumed_refresh_without_bearer() -> None:
    lifecycle = _lifecycle()
    with TestClient(_app(lifecycle)) as client:
        issued = _issue(client).json()
        rotated = client.post(
            "/api/v1/auth/refresh",
            json={"schema_version": "1.0", "refresh_token": issued["refresh_token"]},
        ).json()
        signout = client.post(
            "/api/v1/auth/signout",
            json={
                "schema_version": "1.0",
                # The old value was consumed by rotation; its retained history
                # row must still be sufficient to identify the family.
                "refresh_token": issued["refresh_token"],
                "reason": "user_sign_out",
            },
        )
        assert signout.status_code == 200, signout.text
        payload = signout.json()
        _assert_schema("auth-signout-response.schema.json", payload)
        assert payload == {"schema_version": "1.0", "revoked": True}
        # No Bearer credential is required for the dedicated boundary, and the
        # rotated credential is invalidated together with its family.
        assert client.get("/api/v1/auth/session", headers={"Authorization": f"Bearer {rotated['access_token']}"}).status_code == 401
        repeated = client.post(
            "/api/v1/auth/signout",
            json={"schema_version": "1.0", "refresh_token": issued["refresh_token"]},
        )
        assert repeated.status_code == 200
        assert repeated.json()["revoked"] is False


@pytest.mark.parametrize("action,path,id_field", [
    ("session", "/api/v1/auth/revoke", "session_id"),
    ("family", "/api/v1/auth/revoke-family", "family_id"),
])
def test_auth_revoke_is_bearer_scoped_and_idempotent(action: str, path: str, id_field: str) -> None:
    lifecycle = _lifecycle()
    with TestClient(_app(lifecycle)) as client:
        target_session = _issue(client).json()
        acting_session = _issue(client).json()
        headers = {"Authorization": f"Bearer {acting_session['access_token']}"}
        target = target_session["session"][id_field]
        body = {
            "schema_version": "1.0",
            "action": action,
            id_field: target,
            "reason": "user_requested",
            "idempotency_key": f"auth-revoke-{action}-001",
        }
        unauthenticated = client.post(path, json=body)
        assert unauthenticated.status_code == 401
        response = client.post(path, json=body, headers=headers)
        assert response.status_code == 200, response.text
        receipt = response.json()
        assert receipt["receipt_id"].startswith("arv_")
        assert receipt["action"] == action and receipt["revoked"] is True
        replay = client.post(path, json=body, headers=headers)
        assert replay.status_code == 200
        assert replay.json()["receipt_id"] == receipt["receipt_id"]
        conflict = client.post(path, json=body | {"reason": "different_reason"}, headers=headers)
        assert conflict.status_code == 409
        _assert_schema("auth-revocation-receipt.schema.json", receipt)
        assert set(receipt) == {
            "receipt_id", "action", "session_id", "family_id", "revoked", "revoked_at", "generation",
        }
        # The target's Bearer credential is invalidated by either action.  A
        # stale credential must not be able to replay the revocation endpoint,
        # even when the request is otherwise idempotent.
        target_headers = {"Authorization": f"Bearer {target_session['access_token']}"}
        assert client.get("/api/v1/auth/session", headers=target_headers).status_code == 401
        assert client.post(path, json=body, headers=target_headers).status_code == 401
        assert client.get("/api/v1/auth/session", headers=headers).status_code == 200

        # Both mutation routes are Bearer-protected and path-discriminated;
        # the opposite action must fail before a lifecycle mutation occurs.
        opposite = "family" if action == "session" else "session"
        mismatch = client.post(path, json=body | {"action": opposite}, headers=headers)
        assert mismatch.status_code == 422


def test_auth_refresh_uses_persisted_server_session_scope_and_rejects_client_scope() -> None:
    with TestClient(_app(_lifecycle())) as client:
        issued = _issue(client).json()
        legacy_scope = client.post(
            "/api/v1/auth/refresh",
            json={
                "schema_version": "1.0",
                "refresh_token": issued["refresh_token"],
                "workspace_id": "wsp_bbbbbbbbbbbb",
                "project_id": PROJECT,
            },
        )
        assert legacy_scope.status_code == 422
        # A token-only rotation uses the immutable scope persisted with the
        # session; no client assertion is accepted or required.
        accepted = client.post(
            "/api/v1/auth/refresh",
            json={
                "schema_version": "1.0",
                "refresh_token": issued["refresh_token"],
            },
        )
        assert accepted.status_code == 200


def test_session_project_switch_uses_server_membership_and_updates_existing_bearer_scope() -> None:
    memberships = {
        PROJECT: ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=7),
        SECOND_PROJECT: ScopeMembership(PRINCIPAL, WORKSPACE, SECOND_PROJECT, MembershipRole.VIEWER, policy_version=7),
    }
    lifecycle = InMemoryAuthLifecycle(
        TokenService(
            pepper="auth-switch-contract-pepper",
            access_ttl=timedelta(minutes=15),
            refresh_ttl=timedelta(days=30),
        ),
        membership_resolver=lambda _principal, _workspace, project: memberships.get(project),
        default_scope_resolver=lambda _principal: memberships[PROJECT],
    )
    with TestClient(_app(lifecycle)) as client:
        issued = _issue(client).json()
        bearer = {"Authorization": f"Bearer {issued['access_token']}"}
        switched = client.post(
            "/api/v1/session/project",
            headers=bearer,
            json={"project_id": SECOND_PROJECT},
        )
        assert switched.status_code == 200, switched.text
        assert switched.json()["scope"] == {"workspace_id": WORKSPACE, "project_id": SECOND_PROJECT}
        # Session.project_id is the server-owned mutable scope; the existing
        # access token now resolves the switched project on every request.
        assert client.get("/api/v1/session", headers=bearer).json()["scope"]["project_id"] == SECOND_PROJECT
        assert client.post(
            "/api/v1/session/project",
            headers=bearer,
            json={"project_id": SECOND_PROJECT, "workspace_id": WORKSPACE},
        ).status_code == 422
        assert client.post(
            "/api/v1/session/project",
            headers=bearer,
            json={"project_id": "prj_missing0001"},
        ).status_code == 404


def test_auth_issue_rejects_client_asserted_identity_role_and_policy() -> None:
    with TestClient(_app(_lifecycle())) as client:
        payload = {
            "schema_version": "1.0",
            "grant_type": "bootstrap_token",
            "bootstrap_token": BOOTSTRAP,
        }
        for injected in (
            {"workspace_id": WORKSPACE},
            {"project_id": PROJECT},
            {"principal_id": "prn_bbbbbbbbbbbb"},
            {"role": "owner"},
            {"policy_version": 999},
        ):
            response = client.post("/api/v1/auth/session", json=payload | injected)
            assert response.status_code == 422
            assert BOOTSTRAP not in response.text


def test_auth_issue_rejects_camel_case_bootstrap_field_before_authentication() -> None:
    authenticator_calls: list[bool] = []

    def authenticator(_credential: str) -> str:
        authenticator_calls.append(True)
        return PRINCIPAL

    from apps.api.main import create_app

    app = create_app(auth_lifecycle=_lifecycle(), bootstrap_authenticator=authenticator)
    payload = {
        "schema_version": "1.0",
        "grant_type": "bootstrap_token",
        "bootstrapToken": BOOTSTRAP,
    }
    with TestClient(app) as client:
        response = client.post("/api/v1/auth/session", json=payload)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert response.json()["error"]["message"] == "request validation failed"
    assert not authenticator_calls
    assert BOOTSTRAP not in response.text
