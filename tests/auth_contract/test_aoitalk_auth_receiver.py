"""Contract tests for the optional AoiTalk receiver."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from fastapi.testclient import TestClient
from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthConfig,
    AoiTalkAuthPendingStore,
    AoiTalkAuthReceiver,
    AoiTalkAuthReceiverError,
    HttpAoiTalkProviderClient,
    ProviderAuthorization,
)
from generation_studio.auth_lifecycle import InMemoryAuthLifecycle, ScopeMembership
from generation_studio.domain import MembershipRole
from generation_studio.security import TokenService

ISSUER = "https://aoitalk.example.invalid"
CALLBACK = "https://studio.example/api/v1/auth/aoitalk/callback"
AUDIENCE = "urn:aoitalk:handoff:studio"
PRINCIPAL = "prn_12345678"


def token(seed: str) -> str:
    return (seed + "x" * 43)[:43]


class Clock:
    def __init__(self) -> None:
        self.value = datetime(2026, 10, 17, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.value


class Provider:
    def __init__(self) -> None:
        self.exchange_calls: list[tuple[str, str, str]] = []

    async def create_authorization_request(self, config, *, state: str, code_challenge: str):
        assert config.callback_uri == CALLBACK
        assert len(code_challenge) == 43
        return ProviderAuthorization(
            f"{ISSUER}/at/api/auth/handoff/client-authorize?request={token('request')}&state={state}",
            60,
        )

    async def exchange_code(self, config, *, code: str, state: str, code_verifier: str):
        self.exchange_calls.append((code, state, code_verifier))
        now = int(config_clock.value.timestamp())
        return {"iss": ISSUER, "sub": "user-1", "aud": AUDIENCE, "iat": now, "exp": now + 30}


config_clock = Clock()


def make_receiver(provider: Provider | None = None, *, resolver=None):
    config = AoiTalkAuthConfig(
        enabled=True,
        issuer=ISSUER,
        client_id="studio",
        client_secret="server-only",
        callback_uri=CALLBACK,
        audience=AUDIENCE,
        identities={(ISSUER, "user-1"): PRINCIPAL},
    )
    return AoiTalkAuthReceiver(
        config,
        provider=provider or Provider(),
        config_resolver=resolver,
        clock=config_clock,
        pending_store=AoiTalkAuthPendingStore(clock=config_clock),
    )


@pytest.mark.asyncio
async def test_start_callback_complete_uses_server_only_pending_state():
    provider = Provider()
    receiver = make_receiver(provider)
    started = await receiver.start()
    assert len(started.binding_cookie) == 43
    assert "server-only" not in started.authorization_url
    state = started.authorization_url.split("state=", 1)[1]
    payload = await receiver.callback(state=state, code=token("code"), cookie=started.binding_cookie)
    assert payload.iss == ISSUER
    issued: list[str] = []

    async def issue(principal: str):
        issued.append(principal)
        return {"principal": principal}

    result = await receiver.complete(
        cookie=started.binding_cookie,
        issue_credentials=issue,
        credential_payload=lambda credentials: {"credential": credentials["principal"]},
    )
    assert result == {"credential": PRINCIPAL}
    assert issued == [PRINCIPAL]
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.complete(
            cookie=started.binding_cookie,
            issue_credentials=issue,
            credential_payload=lambda credentials: credentials,
        )


@pytest.mark.asyncio
async def test_wrong_cookie_does_not_burn_pending_state_and_provider_failure_is_retryable():
    class FailingOnce(Provider):
        def __init__(self):
            super().__init__()
            self.failed = False

        async def exchange_code(self, config, *, code, state, code_verifier):
            if not self.failed:
                self.failed = True
                raise RuntimeError("transport")
            return await super().exchange_code(config, code=code, state=state, code_verifier=code_verifier)

    provider = FailingOnce()
    receiver = make_receiver(provider)
    started = await receiver.start()
    state = started.authorization_url.split("state=", 1)[1]
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.callback(state=state, code=token("code"), cookie=token("wrong"))
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.callback(state=state, code=token("code"), cookie=started.binding_cookie)
    assertion = await receiver.callback(state=state, code=token("code"), cookie=started.binding_cookie)
    assert assertion.sub == "user-1"


@pytest.mark.asyncio
async def test_complete_is_single_claim_under_concurrency():
    receiver = make_receiver()
    started = await receiver.start()
    state = started.authorization_url.split("state=", 1)[1]
    await receiver.callback(state=state, code=token("code"), cookie=started.binding_cookie)
    calls = 0

    async def issue(principal):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0)
        return {"principal": principal}

    async def complete():
        return await receiver.complete(
            cookie=started.binding_cookie,
            issue_credentials=issue,
            credential_payload=lambda credentials: credentials,
        )

    results = await asyncio.gather(complete(), complete(), return_exceptions=True)
    assert sum(isinstance(result, dict) for result in results) == 1
    assert calls == 1


@pytest.mark.asyncio
async def test_short_assertion_expiry_after_issue_await_is_rejected_and_cleaned_up():
    class ShortExpiry(Provider):
        async def exchange_code(self, config, *, code, state, code_verifier):
            now = int(config_clock.value.timestamp())
            return {"iss": ISSUER, "sub": "user-1", "aud": AUDIENCE, "iat": now, "exp": now + 1}

    receiver = make_receiver(ShortExpiry())
    started = await receiver.start()
    state = started.authorization_url.split("state=", 1)[1]
    await receiver.callback(state=state, code=token("code"), cookie=started.binding_cookie)
    revoked: list[object] = []

    async def issue(_principal):
        config_clock.value += timedelta(seconds=2)
        return {"family_id": "rtf_aaaaaaaa"}

    async def revoke(credentials):
        revoked.append(credentials)

    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.complete(
            cookie=started.binding_cookie,
            issue_credentials=issue,
            credential_payload=lambda credentials: credentials,
            revoke_credentials=revoke,
        )
    assert revoked == [{"family_id": "rtf_aaaaaaaa"}]
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.complete(
            cookie=started.binding_cookie,
            issue_credentials=issue,
            credential_payload=lambda credentials: credentials,
        )


@pytest.mark.asyncio
async def test_payload_failure_consumes_completion_and_does_not_issue_twice():
    receiver = make_receiver()
    started = await receiver.start()
    state = started.authorization_url.split("state=", 1)[1]
    await receiver.callback(state=state, code=token("code"), cookie=started.binding_cookie)
    issued = 0
    revoked: list[object] = []

    async def issue(_principal):
        nonlocal issued
        issued += 1
        return {"family_id": "rtf_bbbbbbbb"}

    async def payload(_credentials):
        raise RuntimeError("payload failure")

    async def revoke(credentials):
        revoked.append(credentials)

    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.complete(
            cookie=started.binding_cookie,
            issue_credentials=issue,
            credential_payload=payload,
            revoke_credentials=revoke,
        )
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.complete(
            cookie=started.binding_cookie,
            issue_credentials=issue,
            credential_payload=lambda credentials: credentials,
        )
    assert issued == 1
    assert revoked == [{"family_id": "rtf_bbbbbbbb"}]


def test_environment_config_is_disabled_by_default_and_rejects_unsafe_mapping():
    assert not AoiTalkAuthConfig.from_env({}).enabled
    env = {
        "GENERATION_STUDIO_AOITALK_AUTH_ENABLED": "true",
        "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID": "studio",
        "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET": "secret",
        "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI": CALLBACK,
        "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE": AUDIENCE,
        "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON": '[{"iss":"' + ISSUER + '","sub":"u","principal_id":"prn_12345678","role":"owner"}]',
    }
    with pytest.raises(ValueError):
        AoiTalkAuthConfig.from_env(env)


@pytest.mark.asyncio
async def test_http_provider_sends_exact_s2s_contract_without_proxy_or_redirects():
    config = AoiTalkAuthConfig(
        enabled=True,
        issuer=ISSUER,
        client_id="studio",
        client_secret="server-only",
        callback_uri=CALLBACK,
        audience=AUDIENCE,
        identities={(ISSUER, "user-1"): PRINCIPAL},
    )
    state = token("state")
    requests: list[httpx.Request] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/requests"):
            body = json.loads(request.content)
            assert set(body) == {"redirect_uri", "audience", "state", "code_challenge", "code_challenge_method"}
            assert body["state"] == state
            return httpx.Response(200, json={"authorization_url": f"{ISSUER}/at/api/auth/handoff/client-authorize?request={token('request')}&state={state}", "expires_in": 60})
        body = json.loads(request.content)
        assert set(body) == {"code", "state", "redirect_uri", "audience", "code_verifier"}
        return httpx.Response(200, json={"iss": ISSUER, "sub": "user-1", "aud": AUDIENCE, "iat": 1, "exp": 30})

    client = HttpAoiTalkProviderClient(transport=httpx.MockTransport(handler))
    result = await client.create_authorization_request(config, state=state, code_challenge=token("challenge"))
    assert result.authorization_url.endswith(f"request={token('request')}&state={state}")
    assertion = await client.exchange_code(config, code=token("code"), state=state, code_verifier=token("verifier"))
    assert assertion["sub"] == "user-1"
    assert len(requests) == 2
    assert requests[0].headers["authorization"].startswith("Basic ")


def test_fastapi_receiver_issues_existing_canonical_credentials_only_at_complete(monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_AOITALK_AUTH_ENABLED", raising=False)
    membership = ScopeMembership(
        PRINCIPAL,
        "wsp_aaaaaaaaaaaa",
        "prj_aaaaaaaaaaaa",
        MembershipRole.EDITOR,
        policy_version=3,
    )
    lifecycle = InMemoryAuthLifecycle(
        TokenService(pepper="aoitalk-test-pepper"),
        membership_resolver=lambda *_args: membership,
        default_scope_resolver=lambda _principal: membership,
    )
    receiver = make_receiver()
    from apps.api.main import create_app

    app = create_app(auth_lifecycle=lifecycle, auth_resolver=lifecycle, aoitalk_auth_receiver=receiver)
    with TestClient(app) as client:
        started = client.get("/api/v1/auth/aoitalk/start", follow_redirects=False)
        assert started.status_code == 303
        location = started.headers["location"]
        state = parse_qs(urlsplit(location).query)["state"][0]
        cookie = started.headers["set-cookie"].split(";", 1)[0]
        callback = client.get(
            "/api/v1/auth/aoitalk/callback",
            params={"code": token("code"), "state": state},
            headers={"Cookie": cookie},
            follow_redirects=False,
        )
        assert callback.status_code == 303
        assert callback.headers["location"] == "/api/v1/auth/aoitalk/completion"
        completed = client.post(
            "/api/v1/auth/aoitalk/complete",
            content=b"{}",
            headers={
                "Cookie": cookie,
                "Origin": "https://studio.example",
                "Sec-Fetch-Site": "same-origin",
                "Content-Type": "application/json",
            },
        )
        assert completed.status_code == 200, completed.text
        payload = completed.json()
        assert payload["transport"] == "cookie"
        assert payload["can_refresh"] is False
        assert "access_token" not in completed.text and "refresh_token" not in completed.text
        assert payload["session"]["principal_id"] == PRINCIPAL


def test_fastapi_receiver_is_404_when_optional_config_is_disabled(monkeypatch):
    for name in (
        "GENERATION_STUDIO_AOITALK_AUTH_ENABLED",
        "GENERATION_STUDIO_AOITALK_AUTH_ISSUER",
        "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID",
        "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET",
        "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI",
        "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE",
        "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON",
        "GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    from apps.api.main import create_app

    app = create_app()
    with TestClient(app) as client:
        response = client.get("/api/v1/auth/aoitalk/start")
    assert response.status_code == 404
