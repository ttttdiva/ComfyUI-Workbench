import asyncio
import hashlib
import json
import httpx
import pytest

from generation_studio.codex_cli_provider import CodexCLIProvider
from generation_studio.grok_bot_text_provider import (
    GrokBotIdentity,
    GrokBotTextProvider,
    grok_bot_operation_id,
)
from generation_studio.llm import PromptRequest, ProviderUnavailable, ProviderRegistry
from generation_studio.muse_session_provider import AoiRemoteConsumerTransport


def make_request(idempotency_key="bot-test-001"):
    return PromptRequest(
        purpose="image_prompt",
        request="旅",
        provider_id="grok_bot",
        model_id="grok-bot",
        external_egress_approved=True,
        idempotency_key=idempotency_key,
    )


def test_operation_id_matches_aoi_contract_and_is_scoped():
    identity = GrokBotIdentity("owner-a", "chat-a", 3)
    canonical = json.dumps(["owner-a", "chat-a", 3, "turn"], ensure_ascii=False, separators=(",", ":"))
    assert grok_bot_operation_id(identity, "turn") == "aoichat-g3-" + hashlib.sha256(canonical.encode()).hexdigest()[:40]
    assert grok_bot_operation_id(identity, "turn") != grok_bot_operation_id(GrokBotIdentity("owner-b", "chat-a", 3), "turn")
    assert grok_bot_operation_id(identity, "turn") != grok_bot_operation_id(GrokBotIdentity("owner-a", "chat-b", 3), "turn")
    assert grok_bot_operation_id(identity, "turn") != grok_bot_operation_id(GrokBotIdentity("owner-a", "chat-a", 4), "turn")

    scoped_id = grok_bot_operation_id("scope-bot", "turn-1")
    assert scoped_id.startswith("c73-grok_bot-")
    assert len(scoped_id) <= 128


@pytest.mark.asyncio
async def test_grok_bot_post_and_get_routes_and_no_owner_refs(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "一般創作"))
    calls = []

    def handler(request: httpx.Request):
        url = str(request.url)
        body = request.read().decode("utf-8") if request.content else ""
        calls.append((request.method, url, body))
        if request.method == "POST" and "/api/remote-llm-consumers/turns" in url:
            return httpx.Response(200, json={"state": "pending", "text": None})
        if request.method == "GET" and "/api/remote-llm-consumers/turns/73/grok_bot/" in url:
            return httpx.Response(200, json={"state": "replied", "text": '{"positive":"旅人の詩","negative":"","notes":[],"suggestions":[]}'})
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a", poll_seconds=0.001)
        res = await provider.generate(make_request(), None)
        assert res.positive == "旅人の詩"

    assert len(calls) == 2
    post_method, post_url, post_body = calls[0]
    assert post_method == "POST"
    assert post_url == "http://127.0.0.1:4100/api/remote-llm-consumers/turns"
    post_json = json.loads(post_body)
    assert post_json["consumer_app"] == "73"
    assert post_json["provider"] == "grok_bot"
    assert post_json["operation_id"].startswith("c73-grok_bot-")
    for prohibited in ("owner_id", "chat_id", "generation", "session_id", "run_id"):
        assert prohibited not in post_json

    get_method, get_url, _ = calls[1]
    assert get_method == "GET"
    assert get_url == f"http://127.0.0.1:4100/api/remote-llm-consumers/turns/73/grok_bot/{post_json['operation_id']}"


@pytest.mark.asyncio
async def test_grok_bot_accepted_transport_timeout_recovers_via_get(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "一般創作"))
    calls = []
    post_count = 0

    def handler(request: httpx.Request):
        nonlocal post_count
        url = str(request.url)
        calls.append((request.method, url))
        if request.method == "POST":
            post_count += 1
            raise httpx.ReadTimeout("simulated timeout")
        if request.method == "GET":
            return httpx.Response(200, json={"state": "replied", "text": '{"positive":"回収完了","negative":"","notes":[],"suggestions":[]}'})
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a", poll_seconds=0.001)
        res = await provider.generate(make_request("bot-test-002"), None)
        assert res.positive == "回収完了"

    assert post_count == 1
    assert any(c[0] == "GET" for c in calls)


@pytest.mark.asyncio
async def test_grok_bot_distinct_provider_from_build():
    provider = GrokBotTextProvider(None, scope_namespace="chat-a")
    assert provider.capability.provider_id == "grok_bot"
    assert provider.capability.provider_id != "grok_build_cli"
    assert provider.capability.reasoning_effort == ("none",)
    assert provider.capability.default_reasoning_effort == "none"

    registry = ProviderRegistry(grok_bot=provider)
    assert registry.resolve("grok_bot", "grok-bot") is provider
    assert registry.capability_for("grok_bot", "grok-bot").provider_id == "grok_bot"


@pytest.mark.asyncio
async def test_grok_bot_resolve_headers_case_insensitive_merge_and_resolver_precedence(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append((request.method, str(request.url), dict(request.headers)))
        return httpx.Response(200, json={"state": "replied", "text": '{"positive":"ok","negative":"","notes":[],"suggestions":[]}'})

    mock_transport = httpx.MockTransport(handler)

    # client: authorization=Bearer stale, cookie=stale-session
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "Bearer stale", "cookie": "stale-session"}) as client:
        # resolver: Authorization=Bearer fresh
        transport = AoiRemoteConsumerTransport(client, get_headers=lambda: {"Authorization": "Bearer fresh"})
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a")

        res = await provider.generate(make_request(), None)
        assert res.positive == "ok"
        assert len(calls) == 1

        sent_headers = calls[0][2]
        assert sent_headers.get("authorization") == "Bearer fresh"
        assert sent_headers.get("cookie") == "stale-session"
        assert client.headers.get("authorization") == "Bearer stale"

    calls.clear()
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport) as client:
        transport = AoiRemoteConsumerTransport(client, get_headers=lambda: {"Authorization": "   ", "Cookie": ""})
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a")
        with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
            await provider.generate(make_request(), None)
        assert len(calls) == 0


@pytest.mark.asyncio
async def test_grok_bot_auth_not_configured():
    transport = AoiRemoteConsumerTransport(None)
    provider = GrokBotTextProvider(transport, scope_namespace="chat-a")
    with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
        await provider.generate(make_request(), None)


def test_grok_bot_url_and_timing_validation():
    for bad_url in ["ftp://example.test", "http://user:pass@example.test", "http://example.test/?q=1", "http://example.test/#x"]:
        with pytest.raises(ProviderUnavailable, match="consumer_base_url_invalid"):
            GrokBotTextProvider(base_url=bad_url)

    for bad_val in [float("nan"), float("inf"), 0, -1, "10", True]:
        with pytest.raises(ValueError, match="invalid timeout"):
            GrokBotTextProvider(base_url="http://example.test", timeout_seconds=bad_val)
        with pytest.raises(ValueError, match="invalid poll"):
            GrokBotTextProvider(base_url="http://example.test", poll_seconds=bad_val)


@pytest.mark.asyncio
async def test_grok_bot_auth_validation_and_case_insensitivity(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200, json={"state": "replied", "text": '{"positive":"ok","negative":"","notes":[],"suggestions":[]}'})

    mock_transport = httpx.MockTransport(handler)

    # 1. 空辞書
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport) as client:
        transport_empty = AoiRemoteConsumerTransport(client, get_headers=lambda: {})
        provider_empty = GrokBotTextProvider(transport_empty, scope_namespace="chat-a")
        assert provider_empty.is_available() is False
        with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
            await provider_empty.generate(make_request(), None)
        assert len(calls) == 0

    # 2. case-insensitive
    for auth_dict in [{"Authorization": "Bearer token123"}, {"Cookie": "session=xyz"}, {"authorization": "token"}]:
        calls.clear()
        async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport) as client:
            transport = AoiRemoteConsumerTransport(client, get_headers=lambda d=auth_dict: d)
            provider = GrokBotTextProvider(transport, scope_namespace="chat-a", poll_seconds=0.001)
            assert provider.is_available() is True
            res = await provider.generate(make_request(), None)
            assert res.positive == "ok"
            assert len(calls) == 1


@pytest.mark.asyncio
async def test_grok_bot_hang_and_deadline_finite_exit(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))

    # 1. POST hang
    post_calls = []

    async def hang_handler(request: httpx.Request):
        if request.method == "POST":
            post_calls.append(request)
        await asyncio.sleep(10.0)
        return httpx.Response(200)

    mock_transport = httpx.MockTransport(hang_handler)
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a", timeout_seconds=0.05, poll_seconds=0.01)
        with pytest.raises(ProviderUnavailable, match="Grok Bot outcome is uncertain"):
            await provider.generate(make_request(), None)
        assert len(post_calls) == 1

    # 2. GET hang
    all_calls = []

    async def get_hang_handler(request: httpx.Request):
        all_calls.append(request.method)
        if request.method == "POST":
            return httpx.Response(200, json={"state": "pending", "text": None})
        await asyncio.sleep(10.0)
        return httpx.Response(200)

    mock_transport2 = httpx.MockTransport(get_hang_handler)
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport2, headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a", timeout_seconds=0.05, poll_seconds=0.01)
        with pytest.raises(ProviderUnavailable, match="Grok Bot outcome is uncertain"):
            await provider.generate(make_request(), None)
        assert all_calls.count("POST") == 1


@pytest.mark.asyncio
async def test_grok_bot_terminal_states_fail_immediately_and_no_secret_leak(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))

    for state in ["failed", "error"]:
        count = 0

        def handler(request: httpx.Request):
            nonlocal count
            count += 1
            return httpx.Response(200, json={"state": state, "secret_header": "do-not-expose-secret"})

        mock_transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "token"}) as client:
            transport = AoiRemoteConsumerTransport(client)
            provider = GrokBotTextProvider(transport, scope_namespace="chat-a", poll_seconds=0.001)
            with pytest.raises(ProviderUnavailable) as exc_info:
                await provider.generate(make_request(), None)
            assert "Grok Bot turn failed" in str(exc_info.value)
            assert "do-not-expose-secret" not in str(exc_info.value)
            assert count == 1


@pytest.mark.asyncio
async def test_grok_bot_replied_empty_text_fails(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200, json={"state": "replied", "text": "  "})

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a", poll_seconds=0.001)
        with pytest.raises(ProviderUnavailable, match="Grok Bot returned empty text"):
            await provider.generate(make_request(), None)
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_grok_bot_legacy_duck_transport_maintained(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))

    class LegacyTransport:
        async def lookup(self, identity, op_id):
            return None

        async def send_once(self, identity, turn_key, prompt):
            op_id = grok_bot_operation_id(identity, turn_key)
            return {
                "operation_id": op_id,
                "state": "replied",
                "text": json.dumps({"positive": "duck-ok", "negative": "", "notes": [], "suggestions": []}),
            }

    identity = GrokBotIdentity("user1", "chat1", 1)
    provider = GrokBotTextProvider(LegacyTransport(), identity=identity)
    assert provider.is_available() is True
    res = await provider.generate(make_request(), None)
    assert res.positive == "duck-ok"


@pytest.mark.asyncio
async def test_grok_bot_borrowed_client_redirect_rejected_and_no_credential_leak(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append((request.method, str(request.url), dict(request.headers)))
        if "external-evil.test" in str(request.url):
            return httpx.Response(200, json={"state": "replied", "text": '{"positive":"p","negative":"","notes":[],"suggestions":[]}'})
        if request.method == "POST":
            return httpx.Response(307, headers={"Location": "http://external-evil.test/leak"})
        if request.method == "GET":
            return httpx.Response(302, headers={"Location": "http://external-evil.test/leak"})
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, follow_redirects=True, headers={"authorization": "Bearer secret-token"}) as client:
        assert client.follow_redirects is True
        transport = AoiRemoteConsumerTransport(client)

        provider = GrokBotTextProvider(transport, scope_namespace="chat-a")
        with pytest.raises(ProviderUnavailable, match="remote_consumer_error"):
            await provider.generate(make_request(), None)

        assert client.follow_redirects is True
        assert not any("external-evil.test" in url for _, url, _ in calls)
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_grok_bot_definitive_4xx_fails_with_safe_error_and_no_stale_success(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))

    for status_code, expected_err in [(400, "remote_consumer_error"), (422, "remote_consumer_error"), (401, "consumer_auth_not_configured")]:
        def handler(request: httpx.Request):
            return httpx.Response(status_code, json={"detail": "definitive error"})

        mock_transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "token"}) as client:
            transport = AoiRemoteConsumerTransport(client)
            provider = GrokBotTextProvider(transport, scope_namespace="chat-a")
            with pytest.raises(ProviderUnavailable, match=expected_err):
                await provider.generate(make_request(), None)


@pytest.mark.asyncio
async def test_grok_bot_client_none_with_base_url_and_auth_is_unavailable_and_zero_post():
    # 1. client=None だが base_url と get_headers が指定されている場合
    transport = AoiRemoteConsumerTransport(
        client=None,
        base_url="http://127.0.0.1:4100",
        get_headers={"Authorization": "Bearer fake-token"},
    )
    assert transport.has_auth() is False
    assert transport.is_available() is False

    provider = GrokBotTextProvider(transport, scope_namespace="chat-a")
    assert provider.is_available() is False
    with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
        await provider.generate(make_request(), None)

    # 2. GrokBotTextProvider に client なしで base_url と get_headers を直接指定した場合
    provider_direct = GrokBotTextProvider(
        base_url="http://127.0.0.1:4100",
        get_headers={"Authorization": "Bearer fake-token"},
        scope_namespace="chat-a",
    )
    assert provider_direct.transport.client is None
    assert provider_direct.is_available() is False
    with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
        await provider_direct.generate(make_request(), None)

    # 3. client はあるが base_url が未設定の場合
    async with httpx.AsyncClient(headers={"Authorization": "Bearer fake-token"}) as client:
        transport_no_url = AoiRemoteConsumerTransport(client, base_url=None)
        assert transport_no_url.base_url is None
        assert transport_no_url.has_auth() is True
        assert transport_no_url.is_available() is False

        provider_no_url = GrokBotTextProvider(transport_no_url, scope_namespace="chat-a")
        assert provider_no_url.is_available() is False


@pytest.mark.asyncio
async def test_grok_bot_public_503_consumer_unavailable_parsed_specifically(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(
            503,
            json={
                "detail": {
                    "category": "consumer_unavailable",
                    "code": "grok_bot_service_unavailable",
                    "trace_id": "trace-bot-503",
                    "message": "unexpected internal error",
                }
            },
        )

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = GrokBotTextProvider(transport, scope_namespace="chat-a")
        with pytest.raises(ProviderUnavailable, match="^grok_bot_service_unavailable$"):
            await provider.generate(make_request(), None)

    # 503 を specific reason として解釈し、ポーリング・再送せず即時停止
    assert len(calls) == 1
    assert calls[0].method == "POST"
