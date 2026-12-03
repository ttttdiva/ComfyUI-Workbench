"""HTTP transport regressions that must hold for PostgreSQL-backed cookies."""

from __future__ import annotations

import base64
import json
import shutil

import httpx
import pytest
from generation_studio.aoitalk_auth_receiver import AoiTalkAuthConfig, HttpAoiTalkProviderClient

from tests.auth_contract._cookie_pg import (
    ACCESS_COOKIE_NAME,
    AUDIENCE,
    ISSUER,
    ORIGIN,
    access_cookie,
    assert_no_cookie_write,
    start_callback,
)

pytest_plugins = ("tests.auth_contract._cookie_pg",)

CSRF_HEADERS = {"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"}


@pytest.mark.asyncio
async def test_provider_protocol_uses_exact_five_fields_and_fixed_shapes() -> None:
    state = "s" * 43
    challenge = "c" * 43
    code = "o" * 43
    verifier = "v" * 43
    config = AoiTalkAuthConfig(
        enabled=True,
        issuer=ISSUER,
        client_id="synthetic-client",
        client_secret="synthetic-client-secret",
        callback_uri=f"{ORIGIN}/workbench/api/v1/auth/aoitalk/callback",
        audience=AUDIENCE,
        identities={(ISSUER, "provider-user"): "prn_provider_user"},
    )
    requests: list[tuple[str, dict[str, object]]] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert isinstance(body, dict)
        requests.append((request.url.path, body))
        if request.url.path.endswith("/requests"):
            return httpx.Response(
                200,
                json={
                    "authorization_url": f"{ISSUER}/at/api/auth/handoff/client-authorize?request={'r' * 43}&state={state}",
                    "expires_in": 60,
                },
            )
        return httpx.Response(200, json={"iss": ISSUER, "sub": "provider-user", "aud": AUDIENCE, "iat": 1, "exp": 2})

    client = HttpAoiTalkProviderClient(transport=httpx.MockTransport(handler))
    authorization = await client.create_authorization_request(config, state=state, code_challenge=challenge)
    assertion = await client.exchange_code(config, code=code, state=state, code_verifier=verifier)

    assert authorization.expires_in == 60
    assert set(requests[0][1]) == {"redirect_uri", "audience", "state", "code_challenge", "code_challenge_method"}
    assert requests[0][1] == {
        "redirect_uri": config.callback_uri,
        "audience": AUDIENCE,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    assert set(requests[1][1]) == {"code", "state", "redirect_uri", "audience", "code_verifier"}
    assert requests[1][1] == {
        "code": code,
        "state": state,
        "redirect_uri": config.callback_uri,
        "audience": AUDIENCE,
        "code_verifier": verifier,
    }
    assert set(assertion) == {"iss", "sub", "aud", "iat", "exp"}
    assert "access_token" not in json.dumps(requests)
    assert "refresh_token" not in json.dumps(requests)


@pytest.mark.asyncio
async def test_csrf_exact_origin_fetch_metadata_and_form_upload_rejections_preserve_cookie(cookie_pg) -> None:
    boundary = cookie_pg
    async with boundary.client() as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        original_cookie = access_cookie(client)

        unsafe_headers = [
            {"Origin": "https://evil.example", "Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"},
            {"Origin": ORIGIN, "Sec-Fetch-Site": "cross-site", "Content-Type": "application/json"},
            {"Sec-Fetch-Site": "same-origin", "Content-Type": "application/json"},
            {"Origin": ORIGIN, "Content-Type": "application/json"},
            [("Origin", ORIGIN), ("Origin", ORIGIN), ("Sec-Fetch-Site", "same-origin"), ("Content-Type", "application/json")],
            [("Origin", ORIGIN), ("Sec-Fetch-Site", "same-origin"), ("Sec-Fetch-Site", "same-origin"), ("Content-Type", "application/json")],
        ]
        for headers in unsafe_headers:
            response = await client.post("/api/v1/auth/aoitalk/logout", headers=headers, content=b"{}")
            assert response.status_code == 403
            assert_no_cookie_write(response)
            assert access_cookie(client) == original_cookie

        # The common cookie dependency runs before route parsing for both a
        # JSON form and the raw-byte upload route.
        form_rejected = await client.post(
            "/api/v1/session/project",
            headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "same-origin"},
            json={"project_id": boundary.project_id},
        )
        assert form_rejected.status_code == 403
        assert_no_cookie_write(form_rejected)
        upload_rejected = await client.post(
            "/api/v1/assets/upload",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "cross-site", "Content-Type": "application/octet-stream"},
            content=b"synthetic-upload",
        )
        assert upload_rejected.status_code == 403
        assert_no_cookie_write(upload_rejected)

        wrong_audience = await client.get(
            "/api/v1/auth/aoitalk/session-check",
            headers={"X-AZV-Auth-Service": "site73", "X-AZV-Auth-Audience": "urn:wrong"},
        )
        assert wrong_audience.status_code == 403
        assert_no_cookie_write(wrong_audience)
        assert (await client.get("/api/v1/auth/aoitalk/current")).status_code == 200


@pytest.mark.asyncio
async def test_duplicate_cookie_authorization_and_mixed_transport_fail_closed_without_clear(cookie_pg) -> None:
    boundary = cookie_pg
    async with boundary.client() as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        value = access_cookie(client)

        client.cookies.clear()
        duplicate = await client.get(
            "/api/v1/auth/aoitalk/current",
            headers=[
                ("Cookie", f"{ACCESS_COOKIE_NAME}={value}"),
                ("Cookie", f"{ACCESS_COOKIE_NAME}={value}"),
            ],
        )
        assert duplicate.status_code == 401
        assert_no_cookie_write(duplicate)

        client.cookies.set(ACCESS_COOKIE_NAME, value, domain="studio.example", path="/")
        mixed = await client.get(
            "/api/v1/auth/aoitalk/current",
            headers={"Authorization": "Bearer synthetic-bearer"},
        )
        assert mixed.status_code == 401
        assert_no_cookie_write(mixed)
        duplicate_authorization = await client.get(
            "/api/v1/auth/aoitalk/current",
            headers=[("Authorization", "Bearer one"), ("Authorization", "Bearer two")],
        )
        assert duplicate_authorization.status_code == 401
        assert_no_cookie_write(duplicate_authorization)
        assert (await client.get("/api/v1/auth/aoitalk/current")).status_code == 200


@pytest.mark.asyncio
async def test_callback_prefix_completion_get_head_csp_and_same_prefix_complete(cookie_pg) -> None:
    boundary = cookie_pg
    prefix = "/workbench"
    async with boundary.client(prefix=prefix) as client:
        callback = await start_callback(client)
        assert callback.status_code == 303
        completion_path = callback.headers["location"]
        assert completion_path == f"{prefix}/api/v1/auth/aoitalk/completion"

        document = await client.get(completion_path)
        head = await client.head(completion_path)
        assert document.status_code == head.status_code == 200
        assert document.content
        assert head.content == b""
        assert head.headers["Content-Length"] == str(len(document.content))
        csp = document.headers["Content-Security-Policy"]
        assert "default-src 'none'" in csp
        assert "connect-src 'self'" in csp
        assert "script-src 'sha256-" in csp
        assert "script-src *" not in csp and "style-src *" not in csp
        assert "access_token" not in document.text and "refresh_token" not in document.text
        assert f"fetch('{prefix}/api/v1/auth/aoitalk/complete'" not in document.text
        assert f'"{prefix}/api/v1/auth/aoitalk/complete"' in document.text
        assert "location.replace" in document.text

        completed = await client.post(
            f"{prefix}/api/v1/auth/aoitalk/complete",
            headers=CSRF_HEADERS,
            content=b"{}",
        )
        assert completed.status_code == 200, completed.status_code
        assert completed.json()["entry_path"] == f"{prefix}/studio"
        assert access_cookie(client).startswith("sta_")


@pytest.mark.asyncio
async def test_unknown_upgrade_has_no_websocket_bypass(cookie_pg) -> None:
    boundary = cookie_pg
    app = boundary.app
    assert not any(route.__class__.__name__.lower().endswith("websocketroute") for route in app.routes)
    async with boundary.client() as client:
        no_cookie = await client.get(
            "/api/v1/auth/aoitalk/current",
            headers={"Connection": "Upgrade", "Upgrade": "websocket"},
        )
        assert no_cookie.status_code == 401
        assert_no_cookie_write(no_cookie)
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        with_upgrade = await client.get(
            "/api/v1/auth/aoitalk/current",
            headers={"Connection": "Upgrade", "Upgrade": "websocket"},
        )
        assert with_upgrade.status_code == 200
        assert with_upgrade.json()["transport"] == "cookie"


@pytest.mark.asyncio
async def test_sse_and_range_routes_share_cookie_auth_dependency(cookie_pg) -> None:
    boundary = cookie_pg
    async with boundary.client() as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        value = access_cookie(client)

        client.cookies.clear()
        no_cookie_events = await client.get("/api/v1/events", params={"limit": 0})
        no_cookie_range = await client.get(
            "/api/v1/assets/ast_synthetic_missing/content",
            headers={"Range": "bytes=0-0"},
        )
        assert no_cookie_events.status_code == 401
        assert no_cookie_range.status_code == 401
        assert_no_cookie_write(no_cookie_events)
        assert_no_cookie_write(no_cookie_range)

        client.cookies.set(ACCESS_COOKIE_NAME, value, domain="studio.example", path="/")
        # Query validation/storage lookup happens only after the common cookie
        # dependency has accepted the canonical context.
        valid_events = await client.get("/api/v1/events", params={"limit": 0})
        valid_range = await client.get(
            "/api/v1/assets/ast_synthetic_missing/content",
            headers={"Range": "bytes=0-0"},
        )
        assert valid_events.status_code == 422
        assert valid_range.status_code in {404, 503}


@pytest.mark.asyncio
async def test_cookie_sse_range_and_raw_upload_success_match_bearer_scope(cookie_pg) -> None:
    boundary = cookie_pg
    app, _queue, media_root = boundary.build_media_app()
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url=ORIGIN, follow_redirects=False) as cookie_client:
            assert (await start_callback(cookie_client)).status_code == 303
            assert (
                await cookie_client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
            ).status_code == 200

            event_stream = await cookie_client.get("/api/v1/events")
            assert event_stream.status_code == 200
            assert event_stream.headers["content-type"].startswith("text/event-stream")
            assert "event: run.status\n" in event_stream.text
            assert event_stream.text.endswith("\n\n")

            media = base64.b64decode(
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
            )
            uploaded = await cookie_client.post(
                "/api/v1/assets/upload",
                headers={**CSRF_HEADERS, "Content-Type": "image/png"},
                content=media,
            )
            assert uploaded.status_code == 201, uploaded.status_code
            asset_id = uploaded.json()["asset_id"]
            ranged = await cookie_client.get(
                f"/api/v1/assets/{asset_id}/content",
                headers={"Range": "bytes=0-1"},
            )
            assert ranged.status_code == 206
            assert ranged.headers["Content-Range"] == f"bytes 0-1/{len(media)}"
            assert ranged.content == media[:2]

            rejected_upload = await cookie_client.post(
                "/api/v1/assets/upload",
                headers={"Origin": "https://evil.example", "Sec-Fetch-Site": "same-origin", "Content-Type": "image/png"},
                content=media,
            )
            assert rejected_upload.status_code == 403
            assert_no_cookie_write(rejected_upload)
            assert (await cookie_client.get("/api/v1/auth/aoitalk/current")).status_code == 200

        bearer = await boundary.lifecycle.issue(boundary.principal_id)
        async with httpx.AsyncClient(transport=transport, base_url=ORIGIN, follow_redirects=False) as bearer_client:
            bearer_events = await bearer_client.get(
                "/api/v1/events",
                headers={"Authorization": f"Bearer {bearer.access_token}"},
            )
        assert bearer_events.status_code == event_stream.status_code
        assert bearer_events.text == event_stream.text
    finally:
        shutil.rmtree(media_root, ignore_errors=True)


@pytest.mark.asyncio
async def test_unknown_provider_subject_does_not_issue_or_clear_existing_cookie(cookie_pg) -> None:
    boundary = cookie_pg
    async with boundary.client() as client:
        assert (await start_callback(client)).status_code == 303
        assert (
            await client.post("/api/v1/auth/aoitalk/complete", headers=CSRF_HEADERS, content=b"{}")
        ).status_code == 200
        existing = access_cookie(client)
        client.cookies.clear()

        callback = await start_callback(client, code_seed="code_unknown")
        assert callback.status_code == 403
        assert_no_cookie_write(callback)
        client.cookies.set(ACCESS_COOKIE_NAME, existing, domain="studio.example", path="/")
        assert (await client.get("/api/v1/auth/aoitalk/current")).status_code == 200
