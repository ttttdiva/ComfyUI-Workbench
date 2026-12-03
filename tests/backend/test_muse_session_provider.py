import asyncio
import json
import httpx
import pytest

from generation_studio.codex_cli_provider import CodexCLIProvider
from generation_studio.llm import PromptRequest, ProviderRegistry, ProviderUnavailable
from generation_studio.muse_session_provider import (
    AoiRemoteConsumerTransport,
    MuseSessionProvider,
    _parse_consumer_unavailable_code,
    muse_operation_id,
)


def make_request(idempotency_key="story-test-001"):
    return PromptRequest(
        purpose="image_prompt",
        request="港を歩く旅人",
        provider_id="muse_remote",
        model_id="muse_remote_default",
        external_egress_approved=True,
        idempotency_key=idempotency_key,
    )


@pytest.mark.asyncio
async def test_muse_post_pending_then_get_poll_and_no_owner_refs(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "一般的な物語の企画"))
    calls = []

    def handler(request: httpx.Request):
        url = str(request.url)
        body = request.read().decode("utf-8") if request.content else ""
        calls.append((request.method, url, body))
        if request.method == "POST" and "/api/remote-llm-consumers/turns" in url:
            return httpx.Response(200, json={"state": "pending", "text": None})
        if request.method == "GET" and "/api/remote-llm-consumers/turns/73/muse/" in url:
            return httpx.Response(200, json={"state": "replied", "text": '{"positive":"港の旅人","negative":"","notes":[],"suggestions":[]}'})
        return httpx.Response(404, json={"detail": {"code": "not_found"}})

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a", poll_seconds=0.001)
        res = await provider.generate(make_request(), None)
        assert res.positive == "港の旅人"

    assert len(calls) == 2
    post_method, post_url, post_body = calls[0]
    assert post_method == "POST"
    assert post_url == "http://127.0.0.1:4100/api/remote-llm-consumers/turns"
    post_json = json.loads(post_body)
    assert post_json["consumer_app"] == "73"
    assert post_json["provider"] == "muse"
    assert post_json["operation_id"].startswith("c73-muse-")
    assert "system" in post_json and "user" in post_json
    for prohibited in ("owner_id", "chat_id", "session_id", "run_id", "agent_id", "execution_profile_id"):
        assert prohibited not in post_json

    get_method, get_url, _ = calls[1]
    assert get_method == "GET"
    assert get_url == f"http://127.0.0.1:4100/api/remote-llm-consumers/turns/73/muse/{post_json['operation_id']}"


@pytest.mark.asyncio
async def test_muse_accepted_transport_timeout_recovers_via_get(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "創作"))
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
            return httpx.Response(200, json={"state": "replied", "text": '{"positive":"回収された結果","negative":"","notes":[],"suggestions":[]}'})
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a", poll_seconds=0.001)
        res = await provider.generate(make_request("story-test-002"), None)
        assert res.positive == "回収された結果"

    assert post_count == 1
    assert any(c[0] == "GET" for c in calls)


@pytest.mark.asyncio
async def test_muse_auth_not_configured_zero_post():
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200)

    transport = AoiRemoteConsumerTransport(None)
    provider = MuseSessionProvider(transport, scope_namespace="scope-a")
    with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
        await provider.generate(make_request(), None)
    assert len(calls) == 0

    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=httpx.MockTransport(handler)) as client:
        transport_no_auth = AoiRemoteConsumerTransport(client)
        provider_no_auth = MuseSessionProvider(transport_no_auth, scope_namespace="scope-a")
        with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
            await provider_no_auth.generate(make_request(), None)
    assert len(calls) == 0


@pytest.mark.asyncio
async def test_muse_cancellation():
    def handler(request: httpx.Request):
        return httpx.Response(200, json={"state": "pending", "text": None})

    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=httpx.MockTransport(handler), headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a", poll_seconds=0.01)
        cancel = asyncio.Event()
        cancel.set()
        with pytest.raises(asyncio.CancelledError):
            await provider.generate(make_request(), None, cancel=cancel)


def test_injected_provider_has_distinct_catalog_entry():
    provider = MuseSessionProvider(None, scope_namespace="scope-a")
    registry = ProviderRegistry(muse_remote=provider)
    resolved = registry.resolve("muse_remote", "muse_remote_default")
    assert resolved is provider
    assert registry.capability_for("muse_remote", "muse_remote_default").provider_id == "muse_remote"


@pytest.mark.asyncio
async def test_muse_resolve_headers_case_insensitive_merge_and_resolver_precedence(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append((request.method, str(request.url), dict(request.headers)))
        return httpx.Response(200, json={"state": "replied", "text": '{"positive":"ok","negative":"","notes":[],"suggestions":[]}'})

    mock_transport = httpx.MockTransport(handler)

    # 1. client に小文字 'authorization: Bearer stale' と 'cookie: stale-session' が設定されている
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "Bearer stale", "cookie": "stale-session"}) as client:
        # resolver は大文字 'Authorization: Bearer fresh' を返す
        transport = AoiRemoteConsumerTransport(client, get_headers=lambda: {"Authorization": "Bearer fresh"})
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")

        res = await provider.generate(make_request(), None)
        assert res.positive == "ok"
        assert len(calls) == 1

        sent_headers = calls[0][2]
        # case-insensitive merge により、'Bearer fresh' が使われ、'Bearer stale' は上書きされていること
        assert sent_headers.get("authorization") == "Bearer fresh"
        # cookie は client のものが維持されていること
        assert sent_headers.get("cookie") == "stale-session"
        # borrowed client 本体の headers は改変されていないこと（stale がそのまま残っている）
        assert client.headers.get("authorization") == "Bearer stale"

    # 2. resolver が Cookie を上書きする場合（大文字 Cookie 優先）
    calls.clear()
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "Bearer tok", "cookie": "old-cookie"}) as client:
        transport = AoiRemoteConsumerTransport(client, get_headers=lambda: {"Cookie": "new-cookie"})
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")

        res = await provider.generate(make_request(), None)
        assert res.positive == "ok"
        assert len(calls) == 1
        assert calls[0][2].get("cookie") == "new-cookie"
        assert calls[0][2].get("authorization") == "Bearer tok"


    # 3. resolver が空 header、client も auth なしの場合: HTTP 送信 0 回
    calls.clear()
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport) as client:
        transport = AoiRemoteConsumerTransport(client, get_headers=lambda: {"Authorization": "   ", "Cookie": ""})
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")
        with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
            await provider.generate(make_request(), None)
        assert len(calls) == 0


@pytest.mark.asyncio
async def test_consumer_ticket_is_resolved_for_each_request():
    tickets = iter(("ticket-one", "ticket-two"))
    seen = []

    async def headers():
        return {"X-Remote-Consumer-Ticket": next(tickets)}

    def handler(request):
        seen.append(request.headers.get("x-remote-consumer-ticket"))
        return httpx.Response(200, json={"state": "pending", "text": None})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        transport = AoiRemoteConsumerTransport(client, base_url="https://example.test/at", get_headers=headers)
        assert transport.is_available()
        await transport.post_turn(consumer_app="73", provider="muse", operation_id="op", system="", user="test")
        await transport.get_turn(consumer_app="73", provider="muse", operation_id="op")
    assert seen == ["ticket-one", "ticket-two"]

def test_muse_url_and_timing_validation():
    for bad_url in ["ftp://example.test", "http://user:pass@example.test", "http://example.test/?q=1", "http://example.test/#x"]:
        with pytest.raises(ProviderUnavailable, match="consumer_base_url_invalid"):
            MuseSessionProvider(base_url=bad_url)

    for bad_val in [float("nan"), float("inf"), 0, -1, "10", True]:
        with pytest.raises(ValueError, match="invalid timeout"):
            MuseSessionProvider(base_url="http://example.test", timeout_seconds=bad_val)
        with pytest.raises(ValueError, match="invalid poll"):
            MuseSessionProvider(base_url="http://example.test", poll_seconds=bad_val)


@pytest.mark.asyncio
async def test_muse_auth_validation_and_case_insensitivity(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200, json={"state": "replied", "text": '{"positive":"ok","negative":"","notes":[],"suggestions":[]}'})

    mock_transport = httpx.MockTransport(handler)

    # 1. get_headers が空辞書を返すとき: is_available は False、generate で POST 送信 0 回
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport) as client:
        transport_empty_fn = AoiRemoteConsumerTransport(client, get_headers=lambda: {})
        provider_empty = MuseSessionProvider(transport_empty_fn, scope_namespace="scope-a")
        assert provider_empty.is_available() is False
        with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
            await provider_empty.generate(make_request(), None)
        assert len(calls) == 0

    # 2. case-insensitive な Authorization / Cookie ヘッダーを正しく扱う
    for auth_dict in [{"Authorization": "Bearer token123"}, {"Cookie": "session=xyz"}, {"authorization": "token"}]:
        calls.clear()
        async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport) as client:
            transport = AoiRemoteConsumerTransport(client, get_headers=lambda d=auth_dict: d)
            provider = MuseSessionProvider(transport, scope_namespace="scope-a", poll_seconds=0.001)
            assert provider.is_available() is True
            res = await provider.generate(make_request(), None)
            assert res.positive == "ok"
            assert len(calls) == 1


@pytest.mark.asyncio
async def test_muse_hang_and_deadline_finite_exit(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))

    # 1. POST が hang しても caller total deadline で有限終了、POST は 1 回のみ
    post_calls = []

    async def hang_handler(request: httpx.Request):
        if request.method == "POST":
            post_calls.append(request)
        await asyncio.sleep(10.0)
        return httpx.Response(200)

    mock_transport = httpx.MockTransport(hang_handler)
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a", timeout_seconds=0.05, poll_seconds=0.01)
        with pytest.raises(ProviderUnavailable, match="Muse request timed out"):
            await provider.generate(make_request(), None)
        assert len(post_calls) == 1

    # 2. GET が hang しても caller total deadline で有限終了、POST は再送 0 回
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
        provider = MuseSessionProvider(transport, scope_namespace="scope-a", timeout_seconds=0.05, poll_seconds=0.01)
        with pytest.raises(ProviderUnavailable, match="Muse request timed out"):
            await provider.generate(make_request(), None)
        assert all_calls.count("POST") == 1


@pytest.mark.asyncio
async def test_muse_terminal_states_fail_immediately_and_no_secret_leak(monkeypatch):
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
            provider = MuseSessionProvider(transport, scope_namespace="scope-a", poll_seconds=0.001)
            with pytest.raises(ProviderUnavailable) as exc_info:
                await provider.generate(make_request(), None)
            assert "Muse turn failed" in str(exc_info.value)
            assert "do-not-expose-secret" not in str(exc_info.value)
            assert count == 1


@pytest.mark.asyncio
async def test_muse_replied_empty_text_fails_without_polling(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200, json={"state": "replied", "text": "   "})

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a", poll_seconds=0.001)
        with pytest.raises(ProviderUnavailable, match="Muse returned empty text"):
            await provider.generate(make_request(), None)
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_muse_borrowed_client_redirect_rejected_and_no_credential_leak(monkeypatch):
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
    # borrowed client は follow_redirects=True 設定
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, follow_redirects=True, headers={"authorization": "Bearer secret-token"}) as client:
        assert client.follow_redirects is True
        transport = AoiRemoteConsumerTransport(client)

        # 1. POST での redirect 拒否
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")
        with pytest.raises(ProviderUnavailable, match="remote_consumer_error"):
            await provider.generate(make_request(), None)

        # client.follow_redirects 設定を破壊していないこと
        assert client.follow_redirects is True
        # redirect 先へのリクエストが飛んでいないこと（漏洩防止）
        assert not any("external-evil.test" in url for _, url, _ in calls)
        assert len(calls) == 1

        # 2. GET での redirect 拒否
        calls.clear()
        with pytest.raises(ProviderUnavailable, match="remote_consumer_error"):
            await transport.get_turn(consumer_app="73", provider="muse", operation_id="op-1")
        assert not any("external-evil.test" in url for _, url, _ in calls)
        assert len(calls) == 1


@pytest.mark.asyncio
async def test_muse_definitive_4xx_fails_with_safe_error_and_no_stale_success(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))

    for status_code, expected_err in [(400, "remote_consumer_error"), (422, "remote_consumer_error"), (401, "consumer_auth_not_configured")]:
        def handler(request: httpx.Request):
            return httpx.Response(status_code, json={"detail": "definitive error"})

        mock_transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(base_url="http://example.test", transport=mock_transport, headers={"authorization": "token"}) as client:
            transport = AoiRemoteConsumerTransport(client)
            provider = MuseSessionProvider(transport, scope_namespace="scope-a")
            with pytest.raises(ProviderUnavailable, match=expected_err):
                await provider.generate(make_request(), None)


@pytest.mark.asyncio
async def test_muse_client_none_with_base_url_and_auth_is_unavailable_and_zero_post():
    # 1. client=None だが base_url と get_headers が指定されている場合
    transport = AoiRemoteConsumerTransport(
        client=None,
        base_url="http://127.0.0.1:4100",
        get_headers={"Authorization": "Bearer fake-token"},
    )
    assert transport.has_auth() is False
    assert transport.is_available() is False

    provider = MuseSessionProvider(transport, scope_namespace="scope-a")
    assert provider.is_available() is False
    with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
        await provider.generate(make_request(), None)

    # 2. MuseSessionProvider に client なしで base_url と get_headers を直接指定した場合
    provider_direct = MuseSessionProvider(
        base_url="http://127.0.0.1:4100",
        get_headers={"Authorization": "Bearer fake-token"},
        scope_namespace="scope-a",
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

        provider_no_url = MuseSessionProvider(transport_no_url, scope_namespace="scope-a")
        assert provider_no_url.is_available() is False


@pytest.mark.parametrize("code", [
    "consumer_unavailable",
    "muse_canonical_binding_not_configured",
    "muse_session_unavailable",
    "muse_service_unavailable",
    "grok_bot_service_unavailable",
    "provider_unavailable",
])
def test_public_consumer_unavailable_codes(code):
    response = httpx.Response(503, json={"detail": {"category": "consumer_unavailable", "code": code}})
    assert _parse_consumer_unavailable_code(response) == code


def test_unregistered_consumer_unavailable_code_is_not_exposed():
    response = httpx.Response(503, json={"detail": {
        "category": "consumer_unavailable",
        "code": "synthetic_private_code_987654",
        "message": "synthetic_private_code_987654",
    }})
    assert _parse_consumer_unavailable_code(response) == "remote_consumer_error"


@pytest.mark.asyncio
async def test_muse_public_503_consumer_unavailable_parsed_specifically_on_post(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(
            503,
            json={
                "detail": {
                    "category": "consumer_unavailable",
                    "code": "muse_canonical_binding_not_configured",
                    "trace_id": "trace-503-post-01",
                    "message": "unexpected internal error",
                }
            },
        )

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")
        with pytest.raises(ProviderUnavailable, match="^muse_canonical_binding_not_configured$"):
            await provider.generate(make_request(), None)

    # 41 503 public envelope を specific unavailability reason として解釈し、ポーリング・再送せず即時停止
    assert len(calls) == 1
    assert calls[0].method == "POST"


@pytest.mark.asyncio
async def test_muse_public_503_consumer_unavailable_parsed_specifically_on_get_recovery(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        if request.method == "POST":
            raise httpx.ReadTimeout("simulated timeout")
        if request.method == "GET":
            return httpx.Response(
                503,
                json={
                    "detail": {
                        "category": "consumer_unavailable",
                        "code": "muse_canonical_binding_not_configured",
                        "trace_id": "trace-503-get-01",
                        "message": "unexpected internal error",
                    }
                },
            )
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a", poll_seconds=0.001)
        with pytest.raises(ProviderUnavailable, match="^muse_canonical_binding_not_configured$"):
            await provider.generate(make_request("recover-503"), None)

    # GET で 503 を受け取った時点で即時停止（タイムアウトまで空転ループしない）
    assert len(calls) == 2
    assert calls[0].method == "POST"
    assert calls[1].method == "GET"


@pytest.mark.asyncio
async def test_muse_503_non_consumer_unavailable_or_malformed_falls_back_to_safe_remote_error(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))

    # 1. category: internal_error (41 の内部エラー境界サニタイズ結果)
    def handler_internal(request: httpx.Request):
        return httpx.Response(
            503,
            json={
                "detail": {
                    "category": "internal_error",
                    "code": "internal_error",
                    "trace_id": "trace-internal-01",
                    "message": "unexpected internal error",
                }
            },
        )

    async with httpx.AsyncClient(base_url="http://example.test", transport=httpx.MockTransport(handler_internal), headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")
        with pytest.raises(ProviderUnavailable, match="^remote_consumer_error$"):
            await provider.generate(make_request(), None)

    # 2. non-JSON / HTML 503 (中間プロキシ等)
    def handler_html(request: httpx.Request):
        return httpx.Response(503, text="<html><body>503 Service Unavailable</body></html>")

    async with httpx.AsyncClient(base_url="http://example.test", transport=httpx.MockTransport(handler_html), headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")
        with pytest.raises(ProviderUnavailable, match="^remote_consumer_error$"):
            await provider.generate(make_request(), None)

    # 3. 許可外の不正code / 秘密情報混入試行
    def handler_leak(request: httpx.Request):
        return httpx.Response(
            503,
            json={
                "detail": {
                    "category": "consumer_unavailable",
                    "code": "secret_token=leak-private-456",
                    "trace_id": "trace-leak-01",
                }
            },
        )

    async with httpx.AsyncClient(base_url="http://example.test", transport=httpx.MockTransport(handler_leak), headers={"authorization": "token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        provider = MuseSessionProvider(transport, scope_namespace="scope-a")
        with pytest.raises(ProviderUnavailable) as exc_info:
            await provider.generate(make_request(), None)
        assert str(exc_info.value) == "remote_consumer_error"
        assert "leak-private-456" not in str(exc_info.value)
