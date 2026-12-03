"""Canonical PostgreSQL lifecycle coverage for the Cookie Pilot HTTP adapter."""

from __future__ import annotations

import httpx
import pytest
from generation_studio.auth_lifecycle import ScopeDenied

from tests.auth_contract._cookie_pg import (
    ACCESS_COOKIE_NAME,
    AUDIENCE,
    ORIGIN,
    access_cookie,
    assert_cookie_cleared,
    assert_no_cookie_write,
    parse_cookie_line,
    start_callback,
)

pytest_plugins = ("tests.auth_contract._cookie_pg",)

CSRF_HEADERS = {"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"}


@pytest.mark.asyncio
async def test_postgres_complete_sets_host_cookie_and_returns_only_current_snapshot(cookie_pg) -> None:
    boundary = cookie_pg
    async with boundary.client() as client:
        callback = await start_callback(client)
        assert callback.status_code == 303
        completion_path = callback.headers["location"]
        assert completion_path == "/api/v1/auth/aoitalk/completion"

        document = await client.get(completion_path)
        assert document.status_code == 200
        assert document.headers["Content-Security-Policy"].startswith("default-src 'none';")
        assert "access_token" not in document.text and "refresh_token" not in document.text

        completed = await client.post(
            "/api/v1/auth/aoitalk/complete",
            headers=CSRF_HEADERS,
            content=b"{}",
        )
        assert completed.status_code == 200, completed.status_code
        payload = completed.json()
        assert payload["schema_version"] == "1.0"
        assert payload["transport"] == "cookie"
        assert payload["can_refresh"] is False
        assert set(payload) == {"schema_version", "transport", "can_refresh", "session", "entry_path"}
        assert "access_token" not in completed.text and "refresh_token" not in completed.text
        assert payload["session"]["principal_id"] == boundary.principal_id
        assert payload["session"]["workspace_id"] == boundary.workspace_id
        assert payload["session"]["project_id"] == boundary.project_id
        assert payload["session"]["role"] == "editor"
        assert payload["session"]["policy_version"] == 7

        cookie = parse_cookie_line(completed, ACCESS_COOKIE_NAME)[ACCESS_COOKIE_NAME]
        assert cookie.value.startswith("sta_")
        assert cookie["secure"]
        assert cookie["httponly"]
        assert cookie["samesite"].lower() == "lax"
        assert cookie["path"] == "/"
        assert cookie["domain"] == ""
        assert int(cookie["max-age"]) > 0

        current = await client.get("/api/v1/auth/aoitalk/current")
        assert current.status_code == 200, current.status_code
        assert current.json() == payload
        assert_no_cookie_write(current)

        checked = await client.get(
            "/api/v1/auth/aoitalk/session-check",
            headers={"X-AZV-Auth-Service": "site73", "X-AZV-Auth-Audience": AUDIENCE},
        )
        assert checked.status_code == 200
        assert checked.content == b""
        assert checked.headers["X-AZV-Auth-Service"] == "site73"
        assert checked.headers["X-AZV-Auth-Audience"] == AUDIENCE
        assert checked.headers["X-AZV-Auth-Subject"] == boundary.principal_id
        assert_no_cookie_write(checked)


@pytest.mark.asyncio
async def test_current_rechecks_role_and_policy_and_bearer_reads_the_same_server_scope(cookie_pg) -> None:
    boundary = cookie_pg
    async with boundary.client() as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        cookie_value = access_cookie(client)
        cookie_context = await boundary.lifecycle.authenticate_access(cookie_value)

        bearer = await boundary.lifecycle.issue(boundary.principal_id)
        # Keep the Bearer comparison in a separate jar; mixed credentials are
        # deliberately rejected by the transport selector.
        async with boundary.client() as bearer_client:
            bearer_response = await bearer_client.get(
                "/api/v1/auth/session",
                headers={"Authorization": f"Bearer {bearer.access_token}"},
            )
            assert bearer_response.status_code == 200
            assert bearer_response.json()["project_id"] == boundary.project_id

            # Membership is resolved anew for both transports.  A role/policy
            # update changes the snapshot without minting a second cookie.
            await boundary.set_role_and_policy(role="viewer", policy_version=8)
            current = await client.get("/api/v1/auth/aoitalk/current")
            assert current.status_code == 200
            assert current.json()["session"]["role"] == "viewer"
            assert current.json()["session"]["policy_version"] == 8
            assert_no_cookie_write(current)
            bearer_after_update = await bearer_client.get(
                "/api/v1/auth/session",
                headers={"Authorization": f"Bearer {bearer.access_token}"},
            )
            assert bearer_after_update.status_code == 200
            assert bearer_after_update.json()["role"] == "viewer"
            with pytest.raises(ScopeDenied):
                await boundary.lifecycle.authorize(cookie_value, "image.write")

            # A stale policy version is rejected by the canonical lifecycle
            # for both transports and only the invalid cookie is cleared.
            await boundary.set_role_and_policy(role="editor", policy_version=6)
            stale_cookie = await client.get("/api/v1/auth/aoitalk/current")
            assert stale_cookie.status_code == 401
            assert_cookie_cleared(stale_cookie)
            bearer_stale = await bearer_client.get(
                "/api/v1/auth/session",
                headers={"Authorization": f"Bearer {bearer.access_token}"},
            )
            # ScopeViolation is intentionally hidden as 404 by the existing
            # Bearer boundary; either response is a denial with no fallback.
            assert bearer_stale.status_code in {401, 404}
            assert cookie_context.session_id != bearer.session_id


@pytest.mark.asyncio
async def test_expired_or_revoked_cookie_is_cleared_without_claiming_a_db_receipt(cookie_pg) -> None:
    boundary = cookie_pg
    before = await boundary.receipt_count()
    async with boundary.client() as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        expired_context = await boundary.lifecycle.authenticate_access(access_cookie(client))
        await boundary.set_expired(expired_context.session_id)
        expired = await client.get("/api/v1/auth/aoitalk/current")
        assert expired.status_code == 401
        assert_cookie_cleared(expired)
    assert await boundary.receipt_count() == before

    # Family revoke is performed through the canonical lifecycle, without a
    # Cookie Pilot receipt.  A subsequent cookie request must still be honest
    # about the local clear versus the already completed DB transition.
    revoked = await boundary.lifecycle.issue(boundary.principal_id)
    await boundary.lifecycle.revoke_family(revoked.family_id, reason="synthetic_cookie_revoke")
    async with boundary.client() as revoked_client:
        revoked_client.cookies.set(ACCESS_COOKIE_NAME, revoked.access_token, domain="studio.example", path="/")
        response = await revoked_client.get("/api/v1/auth/aoitalk/current")
        assert response.status_code == 401
        assert_cookie_cleared(response)
    assert await boundary.receipt_count() == before


@pytest.mark.asyncio
async def test_archived_project_and_disabled_principal_are_rejected_after_cookie_issue(cookie_pg) -> None:
    boundary = cookie_pg
    async with boundary.client() as archived_client:
        assert (await start_callback(archived_client)).status_code == 303
        assert (
            await archived_client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        await boundary.archive_project()
        archived = await archived_client.get("/api/v1/auth/aoitalk/current")
        assert archived.status_code == 401
        assert_cookie_cleared(archived)
    await boundary.archive_project(False)

    async with boundary.client() as disabled_client:
        assert (await start_callback(disabled_client)).status_code == 303
        assert (
            await disabled_client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        await boundary.disable_principal()
        disabled = await disabled_client.get("/api/v1/auth/aoitalk/current")
        assert disabled.status_code == 401
        assert_cookie_cleared(disabled)

@pytest.mark.asyncio
async def test_logout_revokes_only_current_family_and_preserves_other_family_scope(cookie_pg) -> None:
    boundary = cookie_pg
    other = await boundary.lifecycle.issue(boundary.principal_id)
    async with boundary.client() as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        current = await boundary.lifecycle.authenticate_access(access_cookie(client))
        response = await client.post("/api/v1/auth/aoitalk/logout", headers=CSRF_HEADERS, content=b"{}")
        assert response.status_code == 200
        assert response.json() == {"schema_version": "1.0", "transport": "cookie", "revoked": True}
        assert_cookie_cleared(response)
        assert (await client.get("/api/v1/auth/aoitalk/current")).status_code == 401

    assert await boundary.lifecycle.authenticate_access(other.access_token)
    receipts = await boundary.receipts_for_family(current.family_id)
    assert len(receipts) == 1
    assert receipts[0].action == "family"
    assert receipts[0].family_id == current.family_id
    assert receipts[0].principal_id == boundary.principal_id
    assert receipts[0].workspace_id == boundary.workspace_id
    assert receipts[0].project_id == boundary.project_id
    assert not await boundary.receipts_for_family(other.family_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["none", "malformed", "database"])
async def test_logout_receipt_failure_is_5xx_and_clears_local_cookie_honestly(cookie_pg, monkeypatch, failure: str) -> None:
    boundary = cookie_pg
    async with boundary.client(raise_app_exceptions=False) as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200

        async def revoke_with_failure(**_kwargs):
            if failure == "none":
                return None
            if failure == "malformed":
                return {"action": "family", "revoked": True}
            raise RuntimeError("synthetic database failure")

        monkeypatch.setattr(boundary.lifecycle, "revoke_with_receipt", revoke_with_failure)
        response = await client.post("/api/v1/auth/aoitalk/logout", headers=CSRF_HEADERS, content=b"{}")
        assert 500 <= response.status_code < 600
        assert '"revoked":true' not in response.text.replace(" ", "")
        assert_cookie_cleared(response)


@pytest.mark.asyncio
async def test_existing_bearer_issue_refresh_and_reuse_boundary_remains_unchanged(cookie_pg) -> None:
    boundary = cookie_pg
    first = await boundary.lifecycle.issue(boundary.principal_id)
    async with boundary.client() as client:
        current = await client.get(
            "/api/v1/auth/session",
            headers={"Authorization": f"Bearer {first.access_token}"},
        )
        assert current.status_code == 200
        assert current.json()["principal_id"] == boundary.principal_id
        rotated = await client.post(
            "/api/v1/auth/refresh",
            json={"schema_version": "1.0", "refresh_token": first.refresh_token},
        )
        assert rotated.status_code == 200, rotated.status_code
        body = rotated.json()
        assert body["access_token"].startswith("sta_")
        assert body["refresh_token"].startswith("str_")
        assert body["session"]["project_id"] == boundary.project_id
        stale = await client.get(
            "/api/v1/auth/session",
            headers={"Authorization": f"Bearer {first.access_token}"},
        )
        assert stale.status_code == 401
        fresh = await client.get(
            "/api/v1/auth/session",
            headers={"Authorization": f"Bearer {body['access_token']}"},
        )
        assert fresh.status_code == 200


@pytest.mark.asyncio
async def test_access_cookie_present_on_start_and_complete_is_rejected_without_switching_identity(cookie_pg) -> None:
    boundary = cookie_pg
    existing = await boundary.lifecycle.issue(boundary.principal_id)
    async with boundary.client() as client:
        client.cookies.set(ACCESS_COOKIE_NAME, existing.access_token, domain="studio.example", path="/")
        rejected_start = await client.get("/api/v1/auth/aoitalk/start")
        assert rejected_start.status_code == 400
        assert_no_cookie_write(rejected_start)
        client.cookies.delete(ACCESS_COOKIE_NAME, domain="studio.example", path="/")

        assert (await start_callback(client)).status_code == 303
        client.cookies.set(ACCESS_COOKIE_NAME, existing.access_token, domain="studio.example", path="/")
        rejected_complete = await client.post(
            "/api/v1/auth/aoitalk/complete",
            headers=CSRF_HEADERS,
            content=b"{}",
        )
        assert rejected_complete.status_code == 400
        assert_no_cookie_write(rejected_complete)


@pytest.mark.asyncio
async def test_reserved_companion_principal_is_rejected_by_aoitalk_issue_guard(cookie_pg) -> None:
    boundary = cookie_pg
    before = await boundary.session_count()
    async with boundary.client() as client:
        callback = await start_callback(client, code_seed="code_reserved")
        assert callback.status_code == 303
        rejected = await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        assert rejected.status_code in {502, 503}
        assert_no_cookie_write(rejected)
    assert await boundary.session_count() == before


@pytest.mark.asyncio
async def test_companion_cookie_cannot_escape_existing_operation_map(cookie_pg) -> None:
    boundary = cookie_pg
    credentials, _grant = await boundary.issue_companion()
    async with boundary.client() as client:
        client.cookies.set(ACCESS_COOKIE_NAME, credentials.access_token, domain="studio.example", path="/")
        # ``auth_context_dependency`` resolves the companion grant first.  The
        # current-session route is intentionally absent from its operation map.
        rejected = await client.get("/api/v1/auth/aoitalk/current")
        assert rejected.status_code == 403
        assert_no_cookie_write(rejected)


@pytest.mark.asyncio
async def test_aoitalk_routes_are_default_off_without_explicit_receiver(cookie_pg) -> None:
    boundary = cookie_pg
    from apps.api.main import create_app

    app = create_app(
        auth_lifecycle=boundary.lifecycle,
        auth_resolver=boundary.lifecycle,
        bootstrap_authenticator=lambda _value: None,
    )
    # Use a client bound to the explicitly OFF app; the fixture's enabled app
    # remains available to the other transport tests.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url=ORIGIN,
        follow_redirects=False,
    ) as off_client:
        response = await off_client.get("/api/v1/auth/aoitalk/start")
        assert response.status_code == 404
