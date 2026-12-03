"""Focused synthetic coverage for the optional access-cookie transport."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthConfig,
    AoiTalkAuthReceiver,
    ProviderAuthorization,
)
from generation_studio.auth_lifecycle import InMemoryAuthLifecycle, ScopeMembership
from generation_studio.domain import MembershipRole
from generation_studio.security import TokenService

ISSUER = "https://aoitalk.example.invalid"
ORIGIN = "https://studio.example"
CALLBACK = f"{ORIGIN}/api/v1/auth/aoitalk/callback"
AUDIENCE = "urn:aoitalk:handoff:studio"
PRINCIPAL = "prn_cookie_user1"
WORKSPACE = "wsp_cookie_workspace1"
PROJECT = "prj_cookie_project1"


def _token(seed: str) -> str:
    return (seed + "x" * 43)[:43]


class _Provider:
    async def create_authorization_request(self, config, *, state: str, code_challenge: str):
        assert config.callback_uri.endswith("/api/v1/auth/aoitalk/callback")
        assert len(code_challenge) == 43
        return ProviderAuthorization(
            f"{ISSUER}/at/api/auth/handoff/client-authorize?request={_token('request')}&state={state}",
            60,
        )

    async def exchange_code(self, config, *, code: str, state: str, code_verifier: str):
        del code, state, code_verifier
        now = int(datetime.now(UTC).timestamp())
        return {"iss": ISSUER, "sub": "cookie-user", "aud": AUDIENCE, "iat": now, "exp": now + 30}


class _InvalidReceiptLifecycle(InMemoryAuthLifecycle):
    def revoke_with_receipt(self, **_kwargs):
        return {"action": "family", "revoked": True}


class _FailingReceiptLifecycle(InMemoryAuthLifecycle):
    def revoke_with_receipt(self, **_kwargs):
        raise RuntimeError("synthetic database failure")


class _CanonicalReceiptLifecycle(InMemoryAuthLifecycle):
    def revoke_with_receipt(self, **kwargs):
        receipt = super().revoke_with_receipt(**kwargs)
        return {key: receipt[key] for key in ("receipt_id", "action", "session_id", "family_id", "revoked", "revoked_at", "generation")}


class _ExtraReceiptLifecycle(_CanonicalReceiptLifecycle):
    def revoke_with_receipt(self, **kwargs):
        return super().revoke_with_receipt(**kwargs) | {"access_token": "receipt-secret"}


def _app(lifecycle_override: InMemoryAuthLifecycle | None = None, *, prefix: str = ""):
    from apps.api.main import create_app

    membership = ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=4)
    lifecycle = lifecycle_override
    if lifecycle is None:
        lifecycle = _CanonicalReceiptLifecycle(
            TokenService(
                pepper="cookie-contract-pepper",
                access_ttl=timedelta(minutes=15),
                refresh_ttl=timedelta(days=30),
            ),
            membership_resolver=lambda *_args: membership,
            default_scope_resolver=lambda _principal: membership,
        )
    else:
        lifecycle.membership_resolver = lambda *_args: membership
        lifecycle.default_scope_resolver = lambda _principal: membership
    receiver = AoiTalkAuthReceiver(
        AoiTalkAuthConfig(
            enabled=True,
            issuer=ISSUER,
            client_id="studio",
            client_secret="synthetic-only",
            callback_uri=f"{ORIGIN}{prefix}/api/v1/auth/aoitalk/callback",
            audience=AUDIENCE,
            identities={(ISSUER, "cookie-user"): PRINCIPAL},
            entry_path=f"{prefix}/studio" if prefix else "/",
        ),
        provider=_Provider(),
    )
    return create_app(auth_lifecycle=lifecycle, aoitalk_auth_receiver=receiver)


def _complete(client: TestClient, *, prefix: str = "") -> dict[str, object]:
    started = client.get("/api/v1/auth/aoitalk/start", follow_redirects=False)
    assert started.status_code == 303
    state = parse_qs(urlsplit(started.headers["location"]).query)["state"][0]
    callback = client.get(
        "/api/v1/auth/aoitalk/callback",
        params={"code": _token("code"), "state": state},
        follow_redirects=False,
    )
    assert callback.status_code == 303
    expected_completion = f"{prefix}/api/v1/auth/aoitalk/completion" if prefix else "/api/v1/auth/aoitalk/completion"
    assert callback.headers["location"] == expected_completion
    document = client.get(callback.headers["location"])
    assert document.status_code == 200
    assert "Content-Security-Policy" in document.headers
    assert "access_token" not in document.text
    assert 'lang="ja"' in document.text
    assert 'aria-live="polite"' in document.text
    assert "認証を完了できませんでした" in document.text
    assert "p.entry_path" not in document.text
    assert "if(!r.ok)" in document.text
    assert "catch(_e){location.replace" not in document.text
    clear_intent = "sessionStorage.removeItem('studio.cookie.logout-intent')"
    assert document.text.count(clear_intent) == 1
    assert document.text.index(clear_intent) < document.text.index("location.replace")
    head = client.head(callback.headers["location"])
    assert head.status_code == 200
    assert head.content == b""
    assert head.headers["Content-Security-Policy"] == document.headers["Content-Security-Policy"]
    assert head.headers["Content-Length"] == document.headers["Content-Length"]
    completed = client.post(
        f"{prefix}/api/v1/auth/aoitalk/complete",
        content=b"{}",
        headers={
            "Origin": ORIGIN,
            "Sec-Fetch-Site": "same-origin",
            "Content-Type": "application/json",
        },
    )
    assert completed.status_code == 200, completed.text
    payload = completed.json()
    assert payload["transport"] == "cookie"
    assert payload["can_refresh"] is False
    assert "access_token" not in completed.text and "refresh_token" not in completed.text
    return payload


def test_cookie_complete_current_session_check_and_logout() -> None:
    with TestClient(_app(), base_url=ORIGIN) as client:
        payload = _complete(client)
        current = client.get("/api/v1/auth/aoitalk/current")
        assert current.status_code == 200
        assert current.json() == payload
        check = client.get(
            "/api/v1/auth/aoitalk/session-check",
            headers={"X-AZV-Auth-Service": "site73", "X-AZV-Auth-Audience": AUDIENCE},
        )
        assert check.status_code == 200
        assert check.headers["X-AZV-Auth-Service"] == "site73"
        assert check.headers["X-AZV-Auth-Audience"] == AUDIENCE
        assert check.headers["X-AZV-Auth-Subject"] == PRINCIPAL
        logged_out = client.post(
            "/api/v1/auth/aoitalk/logout",
            content=b"{}",
            headers={
                "Origin": ORIGIN,
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/json",
            },
        )
        assert logged_out.status_code == 200
        assert logged_out.json() == {"schema_version": "1.0", "transport": "cookie", "revoked": True}
        assert any(
            item.startswith("__Host-studio_access=") and "Max-Age=0" in item
            for item in logged_out.headers.get_list("set-cookie")
        )
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 401


def test_logout_invalid_receipt_is_5xx_with_local_cookie_clear() -> None:
    with TestClient(_app(_InvalidReceiptLifecycle()), base_url=ORIGIN) as client:
        _complete(client)
        response = client.post(
            "/api/v1/auth/aoitalk/logout",
            content=b"{}",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"},
        )
        assert response.status_code == 503
        assert "revoked" not in response.text
        assert any(
            item.startswith("__Host-studio_access=") and "Max-Age=0" in item
            for item in response.headers.get_list("set-cookie")
        )
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 401


def test_logout_database_failure_is_5xx_with_local_cookie_clear() -> None:
    with TestClient(_app(_FailingReceiptLifecycle()), base_url=ORIGIN, raise_server_exceptions=False) as client:
        _complete(client)
        response = client.post(
            "/api/v1/auth/aoitalk/logout",
            content=b"{}",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"},
        )
        assert response.status_code == 503
        assert "revoked" not in response.text
        assert any(
            item.startswith("__Host-studio_access=") and "Max-Age=0" in item
            for item in response.headers.get_list("set-cookie")
        )
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 401


def test_logout_extra_receipt_secret_field_is_5xx_without_success_claim() -> None:
    with TestClient(_app(_ExtraReceiptLifecycle()), base_url=ORIGIN) as client:
        _complete(client)
        response = client.post(
            "/api/v1/auth/aoitalk/logout",
            content=b"{}",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"},
        )
        assert response.status_code == 503
        assert "receipt-secret" not in response.text
        assert "revoked" not in response.text
        assert any("Max-Age=0" in item for item in response.headers.get_list("set-cookie"))


def test_complete_rejects_fault_injected_bearer_projection_without_secret_response(monkeypatch) -> None:
    import apps.api.main as api_main

    monkeypatch.setattr(
        api_main,
        "cookie_snapshot",
        lambda _context, *, entry_path: {
            "schema_version": "1.0",
            "transport": "cookie",
            "can_refresh": False,
            "entry_path": entry_path,
            "session": {"access_token": "sta_fault_injection_secret", "refresh_token": "str_fault_injection_secret"},
        },
    )
    with TestClient(_app(), base_url=ORIGIN) as client:
        started = client.get("/api/v1/auth/aoitalk/start", follow_redirects=False)
        state = parse_qs(urlsplit(started.headers["location"]).query)["state"][0]
        callback = client.get(
            "/api/v1/auth/aoitalk/callback",
            params={"code": _token("code"), "state": state},
            follow_redirects=False,
        )
        assert callback.status_code == 303
        response = client.post(
            "/api/v1/auth/aoitalk/complete",
            content=b"{}",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"},
        )
        assert response.status_code == 503
        assert "sta_fault_injection_secret" not in response.text
        assert "str_fault_injection_secret" not in response.text
        assert "set-cookie" not in response.headers


def test_configured_prefix_mounts_completion_and_cookie_lifecycle_aliases() -> None:
    prefix = "/workbench"
    with TestClient(_app(prefix=prefix), base_url=ORIGIN) as client:
        payload = _complete(client, prefix=prefix)
        current = client.get(f"{prefix}/api/v1/auth/aoitalk/current")
        assert current.status_code == 200
        assert current.json() == payload
        check = client.get(
            f"{prefix}/api/v1/auth/aoitalk/session-check",
            headers={"X-AZV-Auth-Service": "site73", "X-AZV-Auth-Audience": AUDIENCE},
        )
        assert check.status_code == 200
        logout = client.post(
            f"{prefix}/api/v1/auth/aoitalk/logout",
            content=b"{}",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"},
        )
        assert logout.status_code == 200


def test_disabled_receiver_current_clears_unique_cookie_but_preserves_no_cookie_bearer_fallback() -> None:
    from apps.api.main import create_app

    membership = ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=4)
    lifecycle = _CanonicalReceiptLifecycle(
        TokenService(pepper="cookie-disabled-pepper"),
        membership_resolver=lambda *_args: membership,
        default_scope_resolver=lambda _principal: membership,
    )
    credentials = lifecycle.issue(PRINCIPAL)
    app = create_app(
        auth_lifecycle=lifecycle,
        aoitalk_auth_receiver=AoiTalkAuthReceiver(AoiTalkAuthConfig.disabled()),
    )
    with TestClient(app, base_url=ORIGIN) as client:
        client.cookies.set("__Host-studio_access", credentials.access_token, domain="studio.example", path="/")
        unavailable = client.get("/api/v1/auth/aoitalk/current")
        assert unavailable.status_code == 401
        assert any("Max-Age=0" in item for item in unavailable.headers.get_list("set-cookie"))
        no_cookie = client.get("/api/v1/auth/aoitalk/current")
        assert no_cookie.status_code == 401
        assert "set-cookie" not in no_cookie.headers


def test_cookie_mutation_and_mixed_headers_fail_closed_without_deleting_cookie() -> None:
    with TestClient(_app(), base_url=ORIGIN) as client:
        _complete(client)
        bad_origin = client.post(
            "/api/v1/auth/aoitalk/logout",
            content=b"{}",
            headers={
                "Origin": "https://evil.example",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/json",
            },
        )
        assert bad_origin.status_code == 403
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 200
        mixed = client.get(
            "/api/v1/auth/aoitalk/current",
            headers={"Authorization": "Bearer synthetic-bearer"},
        )
        assert mixed.status_code == 401
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 200
