"""合成設定と transport による consumer 接続先の契約。"""
import ast
from datetime import datetime, timezone
from pathlib import Path

import httpcore
import httpx
import pytest

from generation_studio.aoitalk_auth_receiver import AoiTalkAuthConfig, PrivateConsumerGrant
from generation_studio.consumer_execution import (
    ConsumerExecutionContext, bind_consumer_execution, consumer_config_from_root,
    create_consumer_providers,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import ProviderUnavailable

ROOT = Path(__file__).resolve().parents[2]
KEY = "GENERATION_STUDIO_AOITALK_CONSUMER_GATEWAY_ORIGIN"
NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def guard(monkeypatch):
    original = Path.open

    def safe_open(path, *args, **kwargs):
        if path.resolve() == (ROOT / ".env").resolve() or "secret" in path.name.lower():
            raise AssertionError("実設定の読み取りは禁止")
        return original(path, *args, **kwargs)

    def no_network(*args, **kwargs):
        raise AssertionError("実ネットワークは禁止")

    monkeypatch.setattr(Path, "open", safe_open)
    monkeypatch.setattr(httpcore.AsyncConnectionPool, "handle_async_request", no_network)
    monkeypatch.setattr(httpcore.ConnectionPool, "handle_request", no_network)


@pytest.fixture
def synthetic_config(tmp_path):
    path = tmp_path / "synthetic.env"

    def make(origin=None):
        text = ("GENERATION_STUDIO_AOITALK_AUTH_ENABLED=true\n"
                "GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED=true\n"
                "GENERATION_STUDIO_AOITALK_AUTH_ISSUER=https://aoitalk.example.invalid\n"
                "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID=client73\n"
                "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET=synthetic\n"
                "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI=https://studio.example/api/v1/auth/aoitalk/callback\n"
                "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE=urn:studio:73\n")
        if origin is not None:
            text += f"{KEY}={origin}\n"
        path.write_text(text, encoding="utf-8")
        return lambda: consumer_config_from_root(path)

    return make


@pytest.mark.parametrize("origin", [
    "https://127.0.0.1:6002", "http://localhost:6002", "http://127.0.0.1:6003",
    "http://127.0.0.1:bad", "http://user@127.0.0.1:6002", "http://127.0.0.1:6002/",
    "http://127.0.0.1:6002/path", "http://127.0.0.1:6002?x=1",
    "http://127.0.0.1:6002#x", "http://example.com", "http://127.0.0.1:6002?",
])
def test_invalid_origin_fails_closed(synthetic_config, origin):
    supplier = synthetic_config(origin)
    with pytest.raises(ProviderUnavailable):
        supplier()
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("HTTP 禁止")))
    provider, _ = create_consumer_providers(object(), client=client, config_supplier=supplier)
    assert provider.transport.base_url is None


@pytest.mark.parametrize("caller", ["apps/api/main.py", "apps/worker/main.py"])
@pytest.mark.parametrize("origin,expected", [(None, "https://aoitalk.example.invalid/at"), ("", "https://aoitalk.example.invalid/at"), ("http://127.0.0.1:6002", "http://127.0.0.1:6002")])
@pytest.mark.asyncio
async def test_normal_callers_route_with_bound_ticket(synthetic_config, caller, origin, expected):
    tree = ast.parse((ROOT / caller).read_text(encoding="utf-8"))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "create_consumer_providers" and len(node.args) == 1
               and not node.keywords for node in ast.walk(tree))
    supplier = synthetic_config(origin)
    config = supplier()
    assert config.issuer == "https://aoitalk.example.invalid"
    seen = []

    class Lifecycle:
        async def load_bound_consumer_grant(self, **kwargs):
            assert kwargs["principal_id"] == "prn_consumer_user_a" and kwargs["session_id"] == "ses_consumer_session_a"
            return PrivateConsumerGrant("synthetic-ticket", int(NOW.timestamp()) + 30, "proof", int(NOW.timestamp()) + 3600, "client73", "73", "subject")

    def handler(request):
        seen.append((str(request.url), request.headers.get("x-remote-consumer-ticket")))
        return httpx.Response(200, json={"state": "pending"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        muse, bot = create_consumer_providers(Lifecycle(), client=client, config_supplier=supplier, clock=lambda: NOW)
        scope = ScopeContext(principal_id="prn_consumer_user_a", session_id="ses_consumer_session_a", workspace_id="wsp_consumer_chain01", project_id="prj_consumer_chain01", role=MembershipRole.EDITOR)
        with bind_consumer_execution(ConsumerExecutionContext(scope, lambda: scope)):
            for provider in (muse, bot):
                await provider.transport.post_turn(consumer_app="73", provider="muse", operation_id="op", system="synthetic", user="synthetic")
    assert seen == [(expected + "/api/remote-llm-consumers/turns", "synthetic-ticket")] * 2


def test_disabled_receiver_stays_disabled():
    config = AoiTalkAuthConfig.from_env({"GENERATION_STUDIO_AOITALK_AUTH_ENABLED": "false", KEY: "http://127.0.0.1:6002"})
    assert not config.enabled and not config.consumer_exchange_enabled
