"""通常SSOのconsumer交換とセッション内非公開保存の合成契約。"""
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthConfig, AoiTalkAuthReceiver, AoiTalkAuthReceiverError,
    HttpAoiTalkProviderClient, ProviderAuthorization,
)

NOW = datetime(2026, 10, 17, tzinfo=UTC)
ISSUER = "https://synthetic.example"
PRINCIPAL = "prn_synthetic1"
TOKEN = "x" * 43


def config():
    return AoiTalkAuthConfig(enabled=True, issuer=ISSUER, client_id="client73", client_secret="synthetic", callback_uri="https://studio.example/api/v1/auth/aoitalk/callback", audience="urn:synthetic:studio", identities={(ISSUER, "subject"): PRINCIPAL}, consumer_exchange_enabled=True)


class Provider:
    def __init__(self, mutation=None):
        self.mutation = mutation
        self.calls = 0

    async def create_authorization_request(self, config, *, state, code_challenge):
        return ProviderAuthorization(f"{ISSUER}/at/api/auth/handoff/client-authorize?request={TOKEN}&state={state}", 60)

    async def exchange_code(self, config, *, code, state, code_verifier):
        self.calls += 1
        now = int(NOW.timestamp())
        result = {"ticket": "synthetic-ticket", "expires_at": now + 30, "renewal_proof": "synthetic-proof", "source_expires_at": now + 600, "identity": {"iss": ISSUER, "sub": "subject", "aud": config.audience, "iat": now, "exp": now + 30}}
        if self.mutation:
            self.mutation(result)
        return result


async def start(receiver):
    started = await receiver.start()
    return started, parse_qs(urlsplit(started.authorization_url).query)["state"][0]


@pytest.mark.asyncio
async def test_exchange_session_binding_and_public_payload():
    provider = Provider()
    receiver = AoiTalkAuthReceiver(config(), provider=provider, clock=lambda: NOW)
    started, state = await start(receiver)
    await receiver.callback(state=state, code=TOKEN, cookie=started.binding_cookie)
    saved = {}
    async def save(**kwargs):
        saved.update(kwargs)
    async def issue(principal):
        return SimpleNamespace(session_id="ses_synthetic1", principal_id=principal)
    payload = await receiver.complete(cookie=started.binding_cookie, issue_credentials=issue, credential_payload=lambda _: {"principal_id": PRINCIPAL}, save_private_grant=save)
    assert payload == {"principal_id": PRINCIPAL}
    assert saved["session_id"] == "ses_synthetic1" and saved["principal_id"] == PRINCIPAL
    assert saved["grant"].consumer_app == "73" and saved["grant"].client_id == "client73"
    assert "synthetic-ticket" not in str(payload) and "synthetic-proof" not in str(payload)
    assert "synthetic-ticket" not in repr(saved["grant"])
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.callback(state=state, code=TOKEN, cookie=started.binding_cookie)
    assert provider.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", [
    lambda r: r["identity"].update(sub="unknown"),
    lambda r: r["identity"].update(aud="urn:wrong"),
    lambda r: r["identity"].update(iss="https://wrong.example"),
    lambda r: r["identity"].update(nonce="unexpected"),
    lambda r: r.update(source_expires_at=int(NOW.timestamp()) - 1),
    lambda r: r.update(expires_at=int(NOW.timestamp()) + 61),
])
async def test_bad_response_burns_one_shot(mutation):
    provider = Provider(mutation)
    receiver = AoiTalkAuthReceiver(config(), provider=provider, clock=lambda: NOW)
    started, state = await start(receiver)
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.callback(state=state, code=TOKEN, cookie=started.binding_cookie)
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.callback(state=state, code=TOKEN, cookie=started.binding_cookie)
    assert provider.calls == 1


@pytest.mark.asyncio
async def test_wrong_cookie_and_config_change_are_rejected():
    current = [config()]
    provider = Provider()
    receiver = AoiTalkAuthReceiver(current[0], provider=provider, config_resolver=lambda: current[0], clock=lambda: NOW)
    started, state = await start(receiver)
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.callback(state=state, code=TOKEN, cookie="y" * 43)
    current[0] = replace(current[0], client_id="another-client")
    with pytest.raises(AoiTalkAuthReceiverError):
        await receiver.callback(state=state, code=TOKEN, cookie=started.binding_cookie)
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_http_consumer_exchange_uses_existing_prefix_and_basic_once():
    calls = []
    async def handler(request):
        import json
        calls.append(request)
        body = json.loads(request.content)
        assert str(request.url) == ISSUER + "/at/api/auth/handoff/consumer-exchange"
        assert request.headers["authorization"].startswith("Basic ")
        assert set(body) == {"code", "state", "redirect_uri", "audience", "code_verifier", "consumer_app"}
        assert body["consumer_app"] == "73"
        return httpx.Response(200, json={"fixture": True})
    provider = HttpAoiTalkProviderClient(transport=httpx.MockTransport(handler))
    assert await provider.exchange_code(config(), code=TOKEN, state=TOKEN, code_verifier=TOKEN) == {"fixture": True}
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_private_grant_sql_session_persistence_and_boundaries():
    from generation_studio.aoitalk_auth_receiver import PrivateConsumerGrant
    from generation_studio.auth_postgres import PostgresAuthLifecycle, AuthPostgresError
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as db:
        await db.execute(text("""CREATE TABLE sessions (
            id TEXT PRIMARY KEY, principal_id TEXT NOT NULL, refresh_family_id TEXT NOT NULL,
            access_token_hash TEXT NOT NULL, refresh_token_hash TEXT NOT NULL,
            workspace_id TEXT, project_id TEXT, access_expires_at DATETIME NOT NULL,
            refresh_expires_at DATETIME NOT NULL, expires_at DATETIME NOT NULL,
            revoked_at DATETIME, policy_version INTEGER NOT NULL, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            private_consumer_grant JSON)"""))
        await db.execute(text("""INSERT INTO sessions VALUES
            ('ses_synthetic1', 'prn_synthetic1', 'fam_synthetic1', 'synthetic-a', 'synthetic-b',
             NULL, NULL, '2026-10-18', '2026-10-18', '2026-10-18', NULL, 1, '2026-10-17', NULL)"""))
        await db.execute(text("CREATE TABLE principals (id TEXT PRIMARY KEY, principal_type TEXT NOT NULL, display_name TEXT NOT NULL, disabled BOOLEAN NOT NULL, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP)"))
        await db.execute(text("CREATE TABLE refresh_token_families (id TEXT PRIMARY KEY, principal_id TEXT NOT NULL, revoked_at DATETIME, generation INTEGER NOT NULL, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP)"))
        await db.execute(text("CREATE TABLE refresh_token_records (token_hash TEXT PRIMARY KEY, session_id TEXT NOT NULL, refresh_family_id TEXT NOT NULL, generation INTEGER NOT NULL, expires_at DATETIME NOT NULL, used_at DATETIME, revoked_at DATETIME, created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP)"))
        await db.execute(text("INSERT INTO principals (id, principal_type, display_name, disabled) VALUES ('prn_synthetic1', 'human', 'synthetic', 0)"))
    from generation_studio.auth_lifecycle import ScopeMembership
    from generation_studio.domain import MembershipRole
    from generation_studio.security import TokenService
    membership = ScopeMembership(PRINCIPAL, "wsp_synthetic1", "prj_synthetic1", MembershipRole.EDITOR, policy_version=1)
    store = PostgresAuthLifecycle(async_sessionmaker(engine, expire_on_commit=False), TokenService(pepper="synthetic-pepper"), clock=lambda: NOW, membership_resolver=lambda *_: membership, default_scope_resolver=lambda *_: membership)
    kwargs = dict(session_id="ses_synthetic1", principal_id=PRINCIPAL, client_id="client73", subject="subject")
    assert await store.load_private_consumer_grant(**kwargs) is None
    grant = PrivateConsumerGrant("synthetic-ticket", int(NOW.timestamp()) + 30, "synthetic-proof", int(NOW.timestamp()) + 600, "client73", "73", "subject")
    await store.save_private_consumer_grant(session_id=kwargs["session_id"], principal_id=PRINCIPAL, grant=grant)
    assert await store.load_private_consumer_grant(**kwargs) == grant
    for changed in ({"principal_id": "prn_wrong"}, {"session_id": "ses_wrong"}, {"client_id": "wrong"}, {"subject": "wrong"}, {"consumer_app": "86"}):
        assert await store.load_private_consumer_grant(**(kwargs | changed)) is None
    with pytest.raises(AuthPostgresError):
        await store.save_private_consumer_grant(session_id=kwargs["session_id"], principal_id=PRINCIPAL, grant=replace(grant, consumer_app="86"))
    async with engine.begin() as db:
        await db.execute(text("UPDATE sessions SET revoked_at = '2026-10-17' WHERE id = 'ses_synthetic1'"))
    assert await store.load_private_consumer_grant(**kwargs) is None
    receiver = AoiTalkAuthReceiver(config(), provider=Provider(), clock=lambda: NOW)
    started, state = await start(receiver)
    await receiver.callback(state=state, code=TOKEN, cookie=started.binding_cookie)
    issued = []
    async def issue(principal):
        result = await store.issue(principal)
        issued.append(result)
        return result
    payload = await receiver.complete(cookie=started.binding_cookie, issue_credentials=issue, credential_payload=lambda c: {"session_id": c.session_id}, save_private_grant=store.save_private_consumer_grant)
    assert payload == {"session_id": issued[0].session_id}
    assert "synthetic-ticket" not in str(payload) and "synthetic-proof" not in str(payload)
    assert await store.load_private_consumer_grant(**(kwargs | {"session_id": issued[0].session_id})) == grant
    await engine.dispose()


@pytest.mark.asyncio
async def test_wrong_issued_principal_and_storage_failure_revoke_session():
    for wrong_principal in (True, False):
        receiver = AoiTalkAuthReceiver(config(), provider=Provider(), clock=lambda: NOW)
        started, state = await start(receiver)
        await receiver.callback(state=state, code=TOKEN, cookie=started.binding_cookie)
        revoked = []
        async def issue(_principal):
            return SimpleNamespace(session_id="ses_synthetic1", principal_id="prn_wrong" if wrong_principal else PRINCIPAL)
        async def save(**_kwargs):
            raise RuntimeError("synthetic failure")
        async def revoke(credentials):
            revoked.append(credentials.session_id)
        with pytest.raises(AoiTalkAuthReceiverError):
            await receiver.complete(cookie=started.binding_cookie, issue_credentials=issue, credential_payload=lambda _: {}, save_private_grant=save, revoke_credentials=revoke)
        assert revoked == ["ses_synthetic1"]
