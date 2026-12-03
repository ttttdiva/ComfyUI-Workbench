import asyncio
import json
import httpx
import pytest

from generation_studio.codex_cli_provider import CodexCLIProvider
from generation_studio.llm import (
    ANTIGRAVITY_CLI_PROVIDER_ID,
    GROK_BUILD_CLI_PROVIDER_ID,
    GROK_BOT_PROVIDER_ID,
    MUSE_REMOTE_PROVIDER_ID,
    PromptAssetBundle,
    PromptRequest,
    ProviderCapability,
    ProviderRegistry,
    ProviderUnavailable,
)
from generation_studio.muse_session_provider import (
    AoiRemoteConsumerTransport,
    MuseSessionProvider,
)
from generation_studio.grok_bot_text_provider import (
    GrokBotTextProvider,
)


def make_request(provider_id: str, model_id: str, idempotency_key: str = "e2e-op-001"):
    return PromptRequest(
        purpose="image_prompt",
        request="美しい港町と旅人",
        provider_id=provider_id,
        model_id=model_id,
        external_egress_approved=True,
        idempotency_key=idempotency_key,
    )


def test_registry_di_coexistence_and_unconfigured_defaults():
    # 1. 未設定デフォルトの ProviderRegistry
    registry = ProviderRegistry()
    capabilities = {c.provider_id: c for c in registry.capabilities()}

    # GrokBot/Build/Muse/AGY が全て別 route としてカタログに存在すること
    assert ANTIGRAVITY_CLI_PROVIDER_ID in capabilities
    assert GROK_BUILD_CLI_PROVIDER_ID in capabilities
    assert MUSE_REMOTE_PROVIDER_ID in capabilities
    assert GROK_BOT_PROVIDER_ID in capabilities

    # 未設定時は available false / status unavailable
    muse_cap = capabilities[MUSE_REMOTE_PROVIDER_ID]
    assert muse_cap.status == "unavailable"
    assert registry.muse_remote.is_available() is False

    bot_cap = capabilities[GROK_BOT_PROVIDER_ID]
    assert bot_cap.status == "unavailable"
    assert registry.grok_bot.is_available() is False

    # 未設定のまま呼び出すと consumer_auth_not_configured
    with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
        asyncio.run(registry.muse_remote.generate(make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default"), None))

    with pytest.raises(ProviderUnavailable, match="consumer_auth_not_configured"):
        asyncio.run(registry.grok_bot.generate(make_request(GROK_BOT_PROVIDER_ID, "grok-bot"), None))


@pytest.mark.asyncio
async def test_muse_fake_http_e2e_flow(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "プロンプト生成指示"))
    calls = []

    def handler(request: httpx.Request):
        url = str(request.url)
        body = request.read().decode("utf-8") if request.content else ""
        calls.append((request.method, url, body))
        if request.method == "POST" and "/api/remote-llm-consumers/turns" in url:
            return httpx.Response(200, json={"state": "pending", "text": None})
        if request.method == "GET" and "/api/remote-llm-consumers/turns/73/muse/" in url:
            return httpx.Response(200, json={
                "state": "replied",
                "text": json.dumps({"positive": "青空の港町", "negative": "", "notes": [], "suggestions": []})
            })
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        muse = MuseSessionProvider(transport, scope_namespace="scope-test", poll_seconds=0.001)
        registry = ProviderRegistry(muse_remote=muse)

        # ProviderRegistry.resolve 経由で取得して実行
        resolved = registry.resolve(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default")
        res = await resolved.generate(make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default", "e2e-muse-01"), None)
        assert res.positive == "青空の港町"

    # POST 1回 -> GET 1回
    assert len(calls) == 2
    assert calls[0][0] == "POST"
    post_body = json.loads(calls[0][2])
    assert post_body["consumer_app"] == "73"
    assert post_body["provider"] == "muse"
    assert calls[1][0] == "GET"
    assert post_body["operation_id"] in calls[1][1]


@pytest.mark.asyncio
async def test_grok_bot_fake_http_e2e_flow(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "プロンプト生成指示"))
    calls = []

    def handler(request: httpx.Request):
        url = str(request.url)
        body = request.read().decode("utf-8") if request.content else ""
        calls.append((request.method, url, body))
        if request.method == "POST" and "/api/remote-llm-consumers/turns" in url:
            return httpx.Response(200, json={"state": "uncertain", "text": None})
        if request.method == "GET" and "/api/remote-llm-consumers/turns/73/grok_bot/" in url:
            return httpx.Response(200, json={
                "state": "replied",
                "text": json.dumps({"positive": "夕暮れの灯台", "negative": "", "notes": [], "suggestions": []})
            })
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        bot = GrokBotTextProvider(transport, scope_namespace="scope-bot", poll_seconds=0.001)
        registry = ProviderRegistry(grok_bot=bot)

        resolved = registry.resolve(GROK_BOT_PROVIDER_ID, "grok-bot")
        res = await resolved.generate(make_request(GROK_BOT_PROVIDER_ID, "grok-bot", "e2e-bot-01"), None)
        assert res.positive == "夕暮れの灯台"

    assert len(calls) == 2
    assert calls[0][0] == "POST"
    post_body = json.loads(calls[0][2])
    assert post_body["consumer_app"] == "73"
    assert post_body["provider"] == "grok_bot"
    assert calls[1][0] == "GET"
    assert post_body["operation_id"] in calls[1][1]


@pytest.mark.asyncio
async def test_accepted_timeout_recovers_via_get_without_resend(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "プロンプト生成指示"))
    calls = []
    post_count = 0

    def handler(request: httpx.Request):
        nonlocal post_count
        if request.method == "POST":
            post_count += 1
            raise httpx.ReadTimeout("simulated timeout")
        if request.method == "GET":
            calls.append(request.method)
            return httpx.Response(200, json={
                "state": "replied",
                "text": json.dumps({"positive": "回収された景色", "negative": "", "notes": [], "suggestions": []})
            })
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        muse = MuseSessionProvider(transport, scope_namespace="scope-test", poll_seconds=0.001)
        registry = ProviderRegistry(muse_remote=muse)

        resolved = registry.resolve(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default")
        res = await resolved.generate(make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default", "e2e-recover-01"), None)
        assert res.positive == "回収された景色"

    assert post_count == 1
    assert len(calls) >= 1

from fastapi.testclient import TestClient
from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext

TEST_SCOPE = ScopeContext(
    principal_id="prn_consumer_e2e01",
    session_id="ses_consumer_e2e01",
    workspace_id="wsp_consumer_e2e01",
    project_id="prj_consumer_e2e01",
    role=MembershipRole.OWNER,
)


def test_create_app_default_unconfigured_availability():
    app = create_app(scope=TEST_SCOPE)
    with TestClient(app) as client:
        res = client.get("/api/v1/assistant/capabilities")
        assert res.status_code == 200
        providers = {p["provider_id"]: p for p in res.json()["providers"]}

        muse_p = providers["llp_muse_remote"]
        assert muse_p["status"] == "unavailable"
        assert muse_p["configured"] is False
        assert muse_p["available"] is False

        bot_p = providers["llp_grok_bot"]
        assert bot_p["status"] == "unavailable"
        assert bot_p["configured"] is False
        assert bot_p["available"] is False


@pytest.mark.asyncio
async def test_create_app_with_injected_providers_e2e_and_contract(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    posted_payloads = []

    def handler(request: httpx.Request):
        url = str(request.url)
        body = json.loads(request.read().decode("utf-8")) if request.content else {}
        if request.method == "POST":
            posted_payloads.append(body)
            return httpx.Response(200, json={"state": "replied", "text": json.dumps({"positive": "港町の風景", "negative": "", "notes": [], "suggestions": []})})
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer fake-token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        muse = MuseSessionProvider(transport, scope_namespace="test-scope")
        grok_bot = GrokBotTextProvider(transport, scope_namespace="test-scope")

        app = create_app(scope=TEST_SCOPE, muse_remote=muse, grok_bot=grok_bot)
        with TestClient(app) as test_client:
            res = test_client.get("/api/v1/assistant/capabilities")
            assert res.status_code == 200
            providers = {p["provider_id"]: p for p in res.json()["providers"]}

            muse_p = providers["llp_muse_remote"]
            assert muse_p["status"] == "available"
            assert muse_p["configured"] is True
            assert muse_p["available"] is True

            bot_p = providers["llp_grok_bot"]
            assert bot_p["status"] == "available"
            assert bot_p["configured"] is True
            assert bot_p["available"] is True

            # PromptStore (app.state.studio.llm_store) 同一インスタンス確認
            llm_store = app.state.studio.llm_store
            assert llm_store.providers.muse_remote is muse
            assert llm_store.providers.grok_bot is grok_bot

            # typed な generate 実行
            req = make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default", "api-e2e-01")
            output = await llm_store.providers.muse_remote.generate(req, None)
            assert output.positive == "港町の風景"

            # 41 consumer 契約検証: body に owner/role/session/run/Agent 等の不要参照を含めない
            assert len(posted_payloads) == 1
            payload = posted_payloads[0]
            assert payload["consumer_app"] == "73"
            assert payload["provider"] == "muse"
            assert "operation_id" in payload
            assert "system" in payload
            assert "user" in payload

            forbidden_keys = {"owner", "role", "session", "run", "Agent", "profile", "workspace_id", "project_id"}
            for key in forbidden_keys:
                assert key not in payload, f"forbidden key '{key}' found in payload"

            # GrokBot 経由の typed な generate 実行
            req_bot = make_request(GROK_BOT_PROVIDER_ID, "grok-bot", "api-e2e-bot-01")
            output_bot = await llm_store.providers.grok_bot.generate(req_bot, None)
            assert output_bot.positive == "港町の風景"

            assert len(posted_payloads) == 2
            payload_bot = posted_payloads[1]
            assert payload_bot["consumer_app"] == "73"
            assert payload_bot["provider"] == "grok_bot"
            assert "operation_id" in payload_bot
            assert "system" in payload_bot
            assert "user" in payload_bot
            for key in forbidden_keys:
                assert key not in payload_bot, f"forbidden key '{key}' found in payload_bot"


def test_create_app_with_unconnected_injected_providers_is_unavailable():
    muse = MuseSessionProvider(
        base_url="http://127.0.0.1:4100",
        get_headers={"Authorization": "Bearer fake-token"},
        scope_namespace="scope-test",
    )
    grok_bot = GrokBotTextProvider(
        base_url="http://127.0.0.1:4100",
        get_headers={"Authorization": "Bearer fake-token"},
        scope_namespace="scope-test",
    )
    assert muse.is_available() is False
    assert grok_bot.is_available() is False

    app = create_app(scope=TEST_SCOPE, muse_remote=muse, grok_bot=grok_bot)
    with TestClient(app) as test_client:
        res = test_client.get("/api/v1/assistant/capabilities")
        assert res.status_code == 200
        providers = {p["provider_id"]: p for p in res.json()["providers"]}

        muse_p = providers["llp_muse_remote"]
        assert muse_p["status"] == "unavailable"
        assert muse_p["configured"] is False
        assert muse_p["available"] is False

        bot_p = providers["llp_grok_bot"]
        assert bot_p["status"] == "unavailable"
        assert bot_p["configured"] is False
        assert bot_p["available"] is False


@pytest.mark.asyncio
async def test_remote_consumer_503_public_envelope_and_auth_distinction_e2e(monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    calls = []
    current_status = 503
    current_response_json = {
        "detail": {
            "category": "consumer_unavailable",
            "code": "muse_canonical_binding_not_configured",
            "trace_id": "trace-canonical-503",
            "message": "unexpected internal error",
        }
    }

    def handler(request: httpx.Request):
        calls.append((request.method, str(request.url)))
        return httpx.Response(current_status, json=current_response_json)

    mock_transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:4100", transport=mock_transport, headers={"authorization": "Bearer fake-token"}) as client:
        transport = AoiRemoteConsumerTransport(client)
        muse = MuseSessionProvider(transport, scope_namespace="test-scope")
        grok_bot = GrokBotTextProvider(transport, scope_namespace="test-scope")
        app = create_app(scope=TEST_SCOPE, muse_remote=muse, grok_bot=grok_bot)

        llm_store = app.state.studio.llm_store

        # 1. 503 consumer_unavailable envelope: 特定の理由として解釈され、内部エラー（remote_consumer_error）や成功に捏造されない
        calls.clear()
        current_status = 503
        current_response_json = {
            "detail": {
                "category": "consumer_unavailable",
                "code": "muse_canonical_binding_not_configured",
                "trace_id": "trace-canonical-503",
                "message": "unexpected internal error",
            }
        }
        with pytest.raises(ProviderUnavailable, match="^muse_canonical_binding_not_configured$"):
            await llm_store.providers.muse_remote.generate(make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default", "e2e-503-01"), None)
        assert len(calls) == 1
        assert calls[0][0] == "POST"

        # GrokBot に対する 503 も特定コードとして解釈され、GrokBuild等への route 切替/fallback は行われない
        calls.clear()
        current_status = 503
        current_response_json = {
            "detail": {
                "category": "consumer_unavailable",
                "code": "grok_bot_service_unavailable",
                "trace_id": "trace-grok-503",
                "message": "unexpected internal error",
            }
        }
        with pytest.raises(ProviderUnavailable, match="^grok_bot_service_unavailable$"):
            await llm_store.providers.grok_bot.generate(make_request(GROK_BOT_PROVIDER_ID, "grok-bot", "e2e-bot-503-01"), None)
        assert len(calls) == 1
        assert calls[0][0] == "POST"

        # 2. 401 (caller 認証欠落) は consumer_auth_not_configured として 503 と区別される
        calls.clear()
        current_status = 401
        current_response_json = {"detail": {"code": "authentication_required"}}
        with pytest.raises(ProviderUnavailable, match="^consumer_auth_not_configured$"):
            await llm_store.providers.muse_remote.generate(make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default", "e2e-401-01"), None)
        assert len(calls) == 1

        # 3. 403 (caller principal 無効) も consumer_auth_not_configured として 503 と区別される
        calls.clear()
        current_status = 403
        current_response_json = {"detail": {"code": "principal_invalid"}}
        with pytest.raises(ProviderUnavailable, match="^consumer_auth_not_configured$"):
            await llm_store.providers.muse_remote.generate(make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default", "e2e-403-01"), None)
        assert len(calls) == 1


def test_missing_configured_client_zero_http_calls_and_remains_unavailable():
    calls = []

    def handler(request: httpx.Request):
        calls.append(request)
        return httpx.Response(200)

    # client 未設定（None）の normal client
    unconfigured_transport = AoiRemoteConsumerTransport(None)
    unconfigured_muse = MuseSessionProvider(unconfigured_transport, scope_namespace="test-scope")
    unconfigured_bot = GrokBotTextProvider(unconfigured_transport, scope_namespace="test-scope")

    assert unconfigured_muse.is_available() is False
    assert unconfigured_bot.is_available() is False

    with pytest.raises(ProviderUnavailable, match="^consumer_auth_not_configured$"):
        asyncio.run(unconfigured_muse.generate(make_request(MUSE_REMOTE_PROVIDER_ID, "muse_remote_default"), None))
    with pytest.raises(ProviderUnavailable, match="^consumer_auth_not_configured$"):
        asyncio.run(unconfigured_bot.generate(make_request(GROK_BOT_PROVIDER_ID, "grok-bot"), None))

    # HTTP リクエストは 0 回（HTTP 0）
    assert len(calls) == 0
