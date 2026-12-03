"""End-to-end synthetic acceptance contract for the consumer API -> worker chain.

Validates:
1. Direct lifecycle grant persistence (normal SSO complete is covered separately below).
2. API normal authenticated POST /api/v1/prompt-generation-jobs creates job with caller's session_id.
3. Job is saved to PostgreSQL/SQLite store with private session_id reference.
4. Real worker / provider factory (create_consumer_providers) executes the job via MuseSessionProvider.
5. fakeHTTP POST receives initial consumer ticket.
6. Clock advance past ticket TTL triggers renewal via renew_consumer_grant and saves renewed grant.
7. Polling GET receives renewed ticket and completed reply.
8. Two owners parallel isolation (owner A vs owner B).
9. Negatives: revoked session, missing workspace membership, source SSO expiration, body authref spoofing.
10. consumer_config_from_root fixture verification.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
from typing import Any
import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import CheckConstraint, Integer, MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthConfig,
    AoiTalkAuthReceiver,
    PrivateConsumerGrant,
)
from generation_studio.auth_postgres import PostgresAuthLifecycle
from generation_studio.codex_cli_provider import CodexCLIProvider
from generation_studio.consumer_execution import (
    ConsumerExecutionContext,
    bind_consumer_execution,
    consumer_config_from_root,
    create_consumer_providers,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    MUSE_REMOTE_PROVIDER_ID,
    PostgresPromptStore,
    PromptAssetBundle,
    PromptGenerationJobRecord,
    PromptRequest,
    ProviderRegistry,
    ProviderUnavailable,
)
from generation_studio.models import (
    Base,
    FewShotSetRecord,
    OutputFormatRecord,
    Principal,
    Project,
    ProjectMembership,
    RefreshTokenFamily,
    Session as SessionRecord,
    SystemInstructionRecord,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.security import AuthContext
from apps.api.main import create_app


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


# 固定日時だと、実時計で動く経路（PromptStoreのsession期限検査など）が日付経過で期限切れになる。
NOW = datetime.now(timezone.utc).replace(microsecond=0)
EPOCH = int(NOW.timestamp())

WORKSPACE_ID = "wsp_consumer_chain01"
PROJECT_ID = "prj_consumer_chain01"
PRINCIPAL_A = "prn_consumer_user_a"
PRINCIPAL_B = "prn_consumer_user_b"
SESSION_A = "ses_consumer_session_a"
SESSION_B = "ses_consumer_session_b"
FAMILY_A = "rtf_consumer_family_a"
FAMILY_B = "rtf_consumer_family_b"


class _FakeCompanionSessions:
    async def access_grant(self, context: Any) -> Any:
        return None

    async def reject_reserved_principal(self, principal_id: str) -> None:
        pass


_TABLES = (
    "workspaces",
    "projects",
    "principals",
    "refresh_token_families",
    "refresh_token_records",
    "sessions",
    "workspace_memberships",
    "project_memberships",
    "llm_system_instructions",
    "llm_few_shot_sets",
    "llm_output_formats",
    "llm_provider_models",
    "llm_prompt_generation_jobs",
    "llm_prompt_drafts",
    "llm_prompt_revisions",
    "llm_workflow_proposals",
    "llm_events",
)


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in _TABLES:
        Base.metadata.tables[name].to_metadata(metadata)
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    if "llm_events" in metadata.tables:
        metadata.tables["llm_events"].columns["sequence"].type = Integer()
        metadata.tables["llm_events"].columns["sequence"].identity = None
        metadata.tables["llm_events"].columns["sequence"].autoincrement = True
    return metadata


@pytest.fixture
async def chain_db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", future=True)
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    async with factory() as session:
        session.add(Workspace(id=WORKSPACE_ID, name="Chain WS"))
        session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="Chain Project", archived=False))
        session.add_all([
            Principal(id=PRINCIPAL_A, display_name="User A", disabled=False),
            Principal(id=PRINCIPAL_B, display_name="User B", disabled=False),
        ])
        session.add_all([
            RefreshTokenFamily(id=FAMILY_A, principal_id=PRINCIPAL_A, generation=0),
            RefreshTokenFamily(id=FAMILY_B, principal_id=PRINCIPAL_B, generation=0),
        ])
        session.add_all([
            SessionRecord(
                id=SESSION_A,
                refresh_family_id=FAMILY_A,
                principal_id=PRINCIPAL_A,
                access_token_hash="hash_access_a",
                refresh_token_hash="hash_refresh_a",
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                access_expires_at=NOW + timedelta(hours=24),
                refresh_expires_at=NOW + timedelta(hours=24),
                expires_at=NOW + timedelta(hours=24),
                policy_version=1,
            ),
            SessionRecord(
                id=SESSION_B,
                refresh_family_id=FAMILY_B,
                principal_id=PRINCIPAL_B,
                access_token_hash="hash_access_b",
                refresh_token_hash="hash_refresh_b",
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                access_expires_at=NOW + timedelta(hours=24),
                refresh_expires_at=NOW + timedelta(hours=24),
                expires_at=NOW + timedelta(hours=24),
                policy_version=1,
            ),
        ])
        session.add_all([
            WorkspaceMembership(workspace_id=WORKSPACE_ID, principal_id=PRINCIPAL_A, role="editor", policy_version=1),
            WorkspaceMembership(workspace_id=WORKSPACE_ID, principal_id=PRINCIPAL_B, role="editor", policy_version=1),
            ProjectMembership(workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, principal_id=PRINCIPAL_A, role="editor"),
            ProjectMembership(workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, principal_id=PRINCIPAL_B, role="editor"),
        ])
        session.add_all([
            SystemInstructionRecord(id="siv_consumer_001", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="image", asset_family="image", purpose="image_prompt", version=1, body="system", checksum="a" * 64),
            FewShotSetRecord(id="fsv_consumer_001", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="image", asset_family="image", purpose="image_prompt", version=1, examples_json=[], checksum="b" * 64),
            OutputFormatRecord(id="ofv_consumer_001", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="image", asset_family="image", purpose="image_prompt", version=1, schema_json={}, checksum="c" * 64),
        ])
        await session.commit()

    try:
        yield factory
    finally:
        await engine.dispose()


class _MockPromptAssets:
    def load(self, media: str = "image", *, purpose: str = "image_prompt", **_kwargs: Any) -> PromptAssetBundle:
        return PromptAssetBundle(
            system_instruction_id="siv_consumer_001",
            few_shot_set_id="fsv_consumer_001",
            output_format_id="ofv_consumer_001",
            system_instruction_version=1,
            few_shot_version=1,
            output_format_version=1,
            system_instruction="test system instruction",
            few_shot_examples=[],
            output_format={},
            checksums={"system": "a" * 64, "few_shot": "b" * 64, "output_format": "c" * 64},
            storage_media=media,
            purpose=purpose,
            asset_family="image",
        )


def _config():
    return AoiTalkAuthConfig(
        enabled=True,
        issuer="https://aoitalk.example.invalid",
        client_id="client73",
        client_secret="secret73",
        callback_uri="https://studio.example/api/v1/auth/aoitalk/callback",
        audience="urn:studio:73",
        identities={
            ("https://aoitalk.example.invalid", "sub_a"): PRINCIPAL_A,
            ("https://aoitalk.example.invalid", "sub_b"): PRINCIPAL_B,
        },
        consumer_exchange_enabled=True,
    )


@pytest.mark.asyncio
async def test_consumer_factory_public_mount_and_explicit_overrides(monkeypatch):
    config = _config()
    scope = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    urls = []

    class Lifecycle:
        async def load_bound_consumer_grant(self, **_kwargs):
            return PrivateConsumerGrant("ticket", EPOCH + 30, "proof", EPOCH + 3600, config.client_id, "73", "sub_a")

    def handler(request):
        urls.append(str(request.url))
        return httpx.Response(200, json={"state": "pending"})

    real_client = httpx.AsyncClient
    default_client = real_client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", lambda: default_client)
    explicit_client = real_client(base_url="https://gateway.example/private", transport=httpx.MockTransport(handler))
    try:
        default, _ = create_consumer_providers(Lifecycle(), config_supplier=lambda: config, clock=lambda: NOW)
        explicit_base, _ = create_consumer_providers(Lifecycle(), client=explicit_client, base_url="https://override.example/custom", config_supplier=lambda: config, clock=lambda: NOW)
        client_base, _ = create_consumer_providers(Lifecycle(), client=explicit_client, config_supplier=lambda: config, clock=lambda: NOW)
        with bind_consumer_execution(ConsumerExecutionContext(scope, lambda: scope)):
            for provider in (default, explicit_base, client_base):
                await provider.transport.post_turn(consumer_app="73", provider="muse", operation_id="op", system="system", user="user")
        assert urls == [
            "https://aoitalk.example.invalid/at/api/remote-llm-consumers/turns",
            "https://override.example/custom/api/remote-llm-consumers/turns",
            "https://gateway.example/private/api/remote-llm-consumers/turns",
        ]
        assert config.issuer == "https://aoitalk.example.invalid"
    finally:
        await default_client.aclose()
        await explicit_client.aclose()


class _MockRenewalProvider:
    def __init__(self, renew_ticket="ticket_renewed_01", renew_ttl=60):
        self.renew_ticket = renew_ticket
        self.renew_ttl = renew_ttl
        self.calls = []

    async def renew_consumer_grant(self, config, grant, clock=None):
        self.calls.append((config, grant))
        current_time = int(clock().timestamp()) if clock else EPOCH
        if grant.source_expires_at <= current_time:
            from generation_studio.aoitalk_auth_receiver import AoiTalkAuthProviderError
            raise AoiTalkAuthProviderError("source expired")
        new_expires = min(current_time + self.renew_ttl, grant.source_expires_at)
        return PrivateConsumerGrant(
            ticket=self.renew_ticket,
            expires_at=new_expires,
            renewal_proof=grant.renewal_proof,
            source_expires_at=grant.source_expires_at,
            client_id=grant.client_id,
            consumer_app=grant.consumer_app,
            subject=grant.subject,
        )


def _make_prompt_request(key: str) -> PromptRequest:
    return PromptRequest(
        media="image",
        purpose="image_prompt",
        request="test scene",
        provider_id="muse_remote",
        model_id="muse_remote_default",
        external_egress_approved=True,
        idempotency_key=key,
    )


@pytest.mark.asyncio
async def test_full_consumer_chain_sso_api_worker_renewal(chain_db, monkeypatch):
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    factory = chain_db
    simulated_now = NOW

    def clock():
        return simulated_now

    lifecycle = PostgresAuthLifecycle(factory, clock=clock)
    config = _config()

    # 1. Directly seed the grant; this does not exercise SSO complete.
    grant_a = PrivateConsumerGrant(
        ticket="ticket_initial_a",
        expires_at=int(simulated_now.timestamp()) + 30,
        renewal_proof="proof_a",
        source_expires_at=int(simulated_now.timestamp()) + 3600,
        client_id=config.client_id,
        consumer_app="73",
        subject="sub_a",
    )
    await lifecycle.save_private_consumer_grant(
        session_id=SESSION_A,
        principal_id=PRINCIPAL_A,
        grant=grant_a,
    )

    # Verify grant persisted
    loaded_grant = await lifecycle.load_bound_consumer_grant(
        session_id=SESSION_A,
        principal_id=PRINCIPAL_A,
        client_id=config.client_id,
        consumer_app="73",
    )
    assert loaded_grant.ticket == "ticket_initial_a"

    # 2. Setup API with session_factory and auth_resolver
    scope_a = ScopeContext(
        principal_id=PRINCIPAL_A,
        session_id=SESSION_A,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.EDITOR,
    )

    class TestAuthResolver:
        async def resolve(self, auth_header):
            return AuthContext(
                principal_id=PRINCIPAL_A,
                session_id=SESSION_A,
                expires_at=simulated_now + timedelta(hours=1),
                scope=scope_a,
            )

    app = create_app(
        session_factory=factory,
        auth_lifecycle=lifecycle,
        auth_resolver=TestAuthResolver(),
        companion_sessions=_FakeCompanionSessions(),
        llm_store=PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets()),
    )

    client = TestClient(app)

    # 3. API normal authenticated create
    req_payload = {
        "workspace_id": WORKSPACE_ID,
        "project_id": PROJECT_ID,
        "provider_id": "muse_remote",
        "model_id": "muse_remote_default",
        "media": "image",
        "purpose": "image_prompt",
        "intent": "テストプロンプトの作成",
        "consent": {"approved": True, "external_egress": True},
        "idempotency_key": "idemp_chain_001",
    }
    resp = client.post(
        "/api/v1/prompt-generation-jobs",
        json=req_payload,
        headers={"authorization": "Bearer token_a"},
    )
    assert resp.status_code == 202, resp.text
    job_data = resp.json()
    job_id = job_data["prompt_generation_job_id"]
    assert "session_id" not in job_data
    assert "ticket" not in str(job_data)

    # 4. Verify savedJob in database has private session_id
    async with factory() as session:
        job_record = (await session.execute(
            select(PromptGenerationJobRecord).where(PromptGenerationJobRecord.id == job_id)
        )).scalar_one()
        assert job_record.principal_id == PRINCIPAL_A
        assert job_record.session_id == SESSION_A

    # 5. Real worker / provider factory (create_consumer_providers)
    http_calls = []

    def fake_handler(request: httpx.Request):
        nonlocal simulated_now
        url = str(request.url)
        method = request.method
        headers = dict(request.headers)
        body = json.loads(request.read().decode("utf-8")) if request.content else {}
        http_calls.append((method, url, headers, body))
        if method == "POST" and "/api/remote-llm-consumers/turns" in url:
            simulated_now = simulated_now + timedelta(seconds=40)
            return httpx.Response(200, json={"state": "pending", "text": None})
        if method == "GET" and "/api/remote-llm-consumers/turns/73/muse/" in url:
            return httpx.Response(200, json={
                "state": "replied",
                "text": json.dumps({"positive": "港町の美しい風景", "negative": "", "notes": [], "suggestions": []}),
            })
        return httpx.Response(404)

    mock_transport = httpx.MockTransport(fake_handler)
    renewal_provider = _MockRenewalProvider(renew_ticket="ticket_renewed_a", renew_ttl=50)

    async with httpx.AsyncClient(base_url="https://aoitalk.example.invalid", transport=mock_transport) as worker_http_client:
        worker_muse, worker_grok_bot = create_consumer_providers(
            lifecycle,
            client=worker_http_client,
            config_supplier=lambda: config,
            renewal_provider=renewal_provider,
            clock=clock,
        )

        worker_registry = ProviderRegistry(muse_remote=worker_muse, grok_bot=worker_grok_bot)
        worker_prompt_store = PostgresPromptStore(
            factory,
            providers=worker_registry,
            assets=_MockPromptAssets(),
        )

        # 6. Execute job worker processing
        worker_muse.poll_seconds = 0.001

        worker_scope = ScopeContext(
            principal_id="prn_worker_daemon01",
            session_id="ses_worker_daemon01",
            workspace_id=WORKSPACE_ID,
            project_id=PROJECT_ID,
            role=MembershipRole.OWNER,
        )

        processed_job = await worker_prompt_store.process_job(
            worker_scope,
            job_id,
            worker_id="wrk_chain_00000001",
        )

        assert processed_job.status == "succeeded", f"error_code={processed_job.error_code}, diag={processed_job.diagnostic}, calls={http_calls}"
        assert processed_job.draft_id is not None
        draft = worker_prompt_store.drafts[processed_job.draft_id]
        assert draft.revisions[-1].output.positive == "港町の美しい風景"

    # 7. Verify HTTP call details
    assert len(http_calls) == 2
    post_call, get_call = http_calls[0], http_calls[1]

    assert post_call[0] == "POST"
    assert post_call[2]["x-remote-consumer-ticket"] == "ticket_initial_a"
    assert post_call[3]["consumer_app"] == "73"
    assert post_call[3]["provider"] == "muse"

    assert get_call[0] == "GET"
    assert get_call[2]["x-remote-consumer-ticket"] == "ticket_renewed_a"
    assert len(renewal_provider.calls) == 1

    # Verify renewed grant persisted in lifecycle
    reloaded_grant = await lifecycle.load_bound_consumer_grant(
        session_id=SESSION_A,
        principal_id=PRINCIPAL_A,
        client_id=config.client_id,
        consumer_app="73",
    )
    assert reloaded_grant.ticket == "ticket_renewed_a"


@pytest.mark.asyncio
async def test_two_owners_parallel_isolation(chain_db, monkeypatch):
    """Case 01 / Case 08: Two distinct owners parallel isolation."""
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    factory = chain_db
    now = NOW

    def clock():
        return now

    lifecycle = PostgresAuthLifecycle(factory, clock=clock)
    config = _config()

    grant_a = PrivateConsumerGrant("ticket_a", int(now.timestamp()) + 30, "proof_a", int(now.timestamp()) + 3600, config.client_id, "73", "sub_a")
    grant_b = PrivateConsumerGrant("ticket_b", int(now.timestamp()) + 30, "proof_b", int(now.timestamp()) + 3600, config.client_id, "73", "sub_b")
    await lifecycle.save_private_consumer_grant(session_id=SESSION_A, principal_id=PRINCIPAL_A, grant=grant_a)
    await lifecycle.save_private_consumer_grant(session_id=SESSION_B, principal_id=PRINCIPAL_B, grant=grant_b)

    scope_a = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    scope_b = ScopeContext(principal_id=PRINCIPAL_B, session_id=SESSION_B, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)

    initial_store = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    job_a = await initial_store.create_job(scope_a, _make_prompt_request("idemp_owner_a"))
    job_b = await initial_store.create_job(scope_b, _make_prompt_request("idemp_owner_b"))

    received_tickets = []

    def handler(request: httpx.Request):
        received_tickets.append((str(request.url), request.headers.get("x-remote-consumer-ticket")))
        return httpx.Response(200, json={"state": "replied", "text": json.dumps({"positive": "ok", "negative": "", "notes": [], "suggestions": []})})

    async with httpx.AsyncClient(base_url="https://aoitalk.example.invalid", transport=httpx.MockTransport(handler)) as http_client:
        muse, bot = create_consumer_providers(lifecycle, client=http_client, config_supplier=lambda: config, clock=clock)
        registry_a = ProviderRegistry(muse_remote=muse, grok_bot=bot)
        registry_b = ProviderRegistry(muse_remote=muse, grok_bot=bot)
        store_a = PostgresPromptStore(factory, providers=registry_a, assets=_MockPromptAssets())
        store_b = PostgresPromptStore(factory, providers=registry_b, assets=_MockPromptAssets())
        worker_scope = ScopeContext(principal_id="prn_worker_daemon01", session_id="ses_worker_daemon01", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.OWNER)

        await asyncio.gather(
            store_a.process_job(worker_scope, job_a.job_id, worker_id="wrk_chain_00000001"),
            store_b.process_job(worker_scope, job_b.job_id, worker_id="wrk_chain_00000002"),
        )

    assert any("ticket_a" == t for _, t in received_tickets)
    assert any("ticket_b" == t for _, t in received_tickets)
    assert len(received_tickets) == 2


@pytest.mark.asyncio
async def test_session_revoked_negative(chain_db, monkeypatch):
    """Case 04: Revoked session fails closed immediately."""
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    factory = chain_db
    now = NOW

    def clock():
        return now

    lifecycle = PostgresAuthLifecycle(factory, clock=clock)
    config = _config()

    grant_a = PrivateConsumerGrant("ticket_a", int(now.timestamp()) + 30, "proof_a", int(now.timestamp()) + 3600, config.client_id, "73", "sub_a")
    await lifecycle.save_private_consumer_grant(session_id=SESSION_A, principal_id=PRINCIPAL_A, grant=grant_a)

    scope_a = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    initial_store = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    job = await initial_store.create_job(scope_a, _make_prompt_request("idemp_rev"))

    # Revoke session
    async with factory() as session:
        s_row = (await session.execute(select(SessionRecord).where(SessionRecord.id == SESSION_A))).scalar_one()
        s_row.revoked_at = now
        await session.commit()

    http_called = False

    def handler(request: httpx.Request):
        nonlocal http_called
        http_called = True
        return httpx.Response(200)

    async with httpx.AsyncClient(base_url="https://aoitalk.example.invalid", transport=httpx.MockTransport(handler)) as http_client:
        muse, bot = create_consumer_providers(lifecycle, client=http_client, config_supplier=lambda: config, clock=clock)
        store = PostgresPromptStore(factory, providers=ProviderRegistry(muse_remote=muse, grok_bot=bot), assets=_MockPromptAssets())
        worker_scope = ScopeContext(principal_id="prn_worker_daemon01", session_id="ses_worker_daemon01", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.OWNER)

        with pytest.raises(ProviderUnavailable, match="private consumer grant unavailable"):
            await store.process_job(worker_scope, job.job_id, worker_id="wrk_chain_00000001")

    assert not http_called


@pytest.mark.asyncio
async def test_membership_missing_negative(chain_db, monkeypatch):
    """Membership missing fails closed immediately."""
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    factory = chain_db
    now = NOW

    def clock():
        return now

    lifecycle = PostgresAuthLifecycle(factory, clock=clock)
    config = _config()

    grant_a = PrivateConsumerGrant("ticket_a", int(now.timestamp()) + 30, "proof_a", int(now.timestamp()) + 3600, config.client_id, "73", "sub_a")
    await lifecycle.save_private_consumer_grant(session_id=SESSION_A, principal_id=PRINCIPAL_A, grant=grant_a)

    scope_a = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    initial_store = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    job = await initial_store.create_job(scope_a, _make_prompt_request("idemp_no_mem"))

    # Remove membership
    async with factory() as session:
        wm = (await session.execute(select(WorkspaceMembership).where(WorkspaceMembership.principal_id == PRINCIPAL_A))).scalar_one()
        await session.delete(wm)
        await session.commit()

    http_called = False

    def handler(request: httpx.Request):
        nonlocal http_called
        http_called = True
        return httpx.Response(200)

    async with httpx.AsyncClient(base_url="https://aoitalk.example.invalid", transport=httpx.MockTransport(handler)) as http_client:
        muse, bot = create_consumer_providers(lifecycle, client=http_client, config_supplier=lambda: config, clock=clock)
        store = PostgresPromptStore(factory, providers=ProviderRegistry(muse_remote=muse, grok_bot=bot), assets=_MockPromptAssets())
        worker_scope = ScopeContext(principal_id="prn_worker_daemon01", session_id="ses_worker_daemon01", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.OWNER)

        with pytest.raises(ProviderUnavailable, match="private consumer grant unavailable"):
            await store.process_job(worker_scope, job.job_id, worker_id="wrk_chain_00000001")

    assert not http_called


@pytest.mark.asyncio
async def test_source_sso_expired_negative(chain_db, monkeypatch):
    """Case 03: Source SSO expiry cannot be extended by renewal."""
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    factory = chain_db
    current_time = NOW

    def clock():
        return current_time

    lifecycle = PostgresAuthLifecycle(factory, clock=clock)
    config = _config()

    grant_a = PrivateConsumerGrant("ticket_a", int(current_time.timestamp()) + 10, "proof_a", int(current_time.timestamp()) + 20, config.client_id, "73", "sub_a")
    await lifecycle.save_private_consumer_grant(session_id=SESSION_A, principal_id=PRINCIPAL_A, grant=grant_a)

    scope_a = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)
    initial_store = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    job = await initial_store.create_job(scope_a, _make_prompt_request("idemp_exp"))

    # Advance clock past source_expires_at (+30s)
    current_time = current_time + timedelta(seconds=30)

    http_called = False

    def handler(r):
        nonlocal http_called
        http_called = True
        return httpx.Response(200)

    async with httpx.AsyncClient(base_url="https://aoitalk.example.invalid", transport=httpx.MockTransport(handler)) as http_client:
        muse, bot = create_consumer_providers(lifecycle, client=http_client, config_supplier=lambda: config, clock=clock)
        store = PostgresPromptStore(factory, providers=ProviderRegistry(muse_remote=muse, grok_bot=bot), assets=_MockPromptAssets())
        worker_scope = ScopeContext(principal_id="prn_worker_daemon01", session_id="ses_worker_daemon01", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.OWNER)

        failed_job = await store.process_job(worker_scope, job.job_id, worker_id="wrk_chain_00000001")
        assert failed_job.status == "failed"
        assert failed_job.error_code == "provider_unavailable"

    assert not http_called


@pytest.mark.asyncio
async def test_body_auth_session_id_spoof_rejected(chain_db):
    """Case 05: Body field cannot spoof session_id or auth reference."""
    factory = chain_db
    simulated_now = NOW

    def clock():
        return simulated_now

    lifecycle = PostgresAuthLifecycle(factory, clock=clock)
    scope_a = ScopeContext(principal_id=PRINCIPAL_A, session_id=SESSION_A, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.EDITOR)

    class TestAuthResolver:
        async def resolve(self, auth_header):
            return AuthContext(
                principal_id=PRINCIPAL_A,
                session_id=SESSION_A,
                expires_at=simulated_now + timedelta(hours=1),
                scope=scope_a,
            )

    app = create_app(
        session_factory=factory,
        auth_lifecycle=lifecycle,
        auth_resolver=TestAuthResolver(),
        companion_sessions=_FakeCompanionSessions(),
        llm_store=PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets()),
    )
    client = TestClient(app)

    # Attempt to inject auth_session_id in body
    spoofed_payload = {
        "workspace_id": WORKSPACE_ID,
        "project_id": PROJECT_ID,
        "provider_id": "muse_remote",
        "model_id": "muse_remote_default",
        "media": "image",
        "purpose": "image_prompt",
        "intent": "テストプロンプト",
        "consent": {"approved": True, "external_egress": True},
        "idempotency_key": "idemp_spoof_001",
        "auth_session_id": SESSION_B,  # FORGED
    }

    resp = client.post(
        "/api/v1/prompt-generation-jobs",
        json=spoofed_payload,
        headers={"authorization": "Bearer token_a"},
    )
    # Pydantic extra="forbid" rejects the forged field
    assert resp.status_code == 422


def test_consumer_config_from_root_synthetic_fixture(tmp_path):
    """Verify consumer_config_from_root loads complete typed config without dropping leaves."""
    env_content = """# Synthetic root config
GENERATION_STUDIO_AOITALK_AUTH_ENABLED=true
GENERATION_STUDIO_AOITALK_AUTH_ISSUER=https://aoitalk.example.invalid
GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID=client73
GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET=secret73
GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI=https://aoitalk.example.invalid/api/v1/auth/aoitalk/callback
GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE=urn:studio:73
GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED=true
GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH=/entry
"""
    env_file = tmp_path / ".env"
    env_file.write_text(env_content, encoding="utf-8")

    cfg = consumer_config_from_root(env_path=env_file)
    assert cfg.enabled is True
    assert cfg.consumer_exchange_enabled is True
    assert cfg.issuer == "https://aoitalk.example.invalid"
    assert cfg.client_id == "client73"
    assert cfg.client_secret == "secret73"
    assert cfg.audience == "urn:studio:73"
    assert cfg.entry_path == "/entry"


@pytest.mark.asyncio
async def test_normal_complete_project_job_worker_renewal(chain_db, monkeypatch):
    """通常routerと実lifecycleを合成provider・SQLite・HTTPで一連に接続する。"""
    import builtins
    import httpcore
    from pathlib import Path
    from urllib.parse import parse_qs, urlsplit
    from generation_studio.aoitalk_auth_receiver import ProviderAuthorization
    from generation_studio.auth_lifecycle import ScopeMembership
    from generation_studio.security import TokenService
    import generation_studio.consumer_execution as consumer_execution

    simulated_now = datetime.now(timezone.utc)
    def clock():
        return simulated_now

    # 実設定やowner secretへのファイルアクセスは失敗させる。
    original_open = builtins.open
    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (str, Path)):
            name = Path(file).name.lower()
            if name == ".env" or "secret" in name:
                raise AssertionError("synthetic test attempted a secret file read")
        return original_open(file, *args, **kwargs)
    monkeypatch.setattr(builtins, "open", guarded_open)
    original_path_open = Path.open
    def guarded_path_open(path, *args, **kwargs):
        if path.name.lower() == ".env" or "secret" in path.name.lower():
            raise AssertionError("synthetic test attempted a secret file read")
        return original_path_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    async def reject_network(*_args, **_kwargs):
        raise AssertionError("network access")
    monkeypatch.setattr(httpcore.AsyncConnectionPool, "handle_async_request", reject_network)
    monkeypatch.setattr(consumer_execution, "consumer_config_from_root",
                        lambda **_: (_ for _ in ()).throw(AssertionError("root config read")))
    monkeypatch.setattr(CodexCLIProvider, "_prompt", staticmethod(lambda req, assets: "指示"))
    config = _config()

    class Provider:
        async def create_authorization_request(self, config, *, state, code_challenge):
            return ProviderAuthorization(f"{config.issuer}/at/api/auth/handoff/client-authorize?request={'x' * 43}&state={state}", 60)

        async def exchange_code(self, config, *, code, state, code_verifier):
            now = int(clock().timestamp())
            return {"ticket": "synthetic-initial", "expires_at": now + 30,
                    "renewal_proof": "synthetic-proof", "source_expires_at": now + 600,
                    "identity": {"iss": config.issuer, "sub": "sub_a", "aud": config.audience,
                                 "iat": now, "exp": now + 30}}

    lifecycle = PostgresAuthLifecycle(
        chain_db, TokenService(pepper="synthetic-pepper"), clock=clock,
        default_scope_resolver=lambda principal: ScopeMembership(
            principal, WORKSPACE_ID, None, MembershipRole.EDITOR, policy_version=1),
    )
    receiver = AoiTalkAuthReceiver(config, provider=Provider(), clock=clock)
    calls = []
    def handler(request):
        nonlocal simulated_now
        calls.append((request.method, request.headers.get("x-remote-consumer-ticket")))
        if request.method == "POST":
            simulated_now += timedelta(seconds=40)
            return httpx.Response(200, json={"state": "pending", "text": None})
        return httpx.Response(200, json={"state": "replied", "text": json.dumps(
            {"positive": "合成結果", "negative": "", "notes": [], "suggestions": []})})

    renewal = _MockRenewalProvider(renew_ticket="synthetic-renewed", renew_ttl=50)
    async with httpx.AsyncClient(base_url="https://synthetic.example", transport=httpx.MockTransport(handler)) as remote:
        # create_appとworkerの双方に実factoryの明示DI結果を渡す。
        muse, grok = create_consumer_providers(lifecycle, client=remote,
            config_supplier=lambda: config, renewal_provider=renewal, clock=clock)
        muse.poll_seconds = 0.001
        app = create_app(session_factory=chain_db, auth_lifecycle=lifecycle,
            aoitalk_auth_receiver=receiver, companion_sessions=_FakeCompanionSessions(),
            bootstrap_authenticator=lambda _: None, muse_remote=muse, grok_bot=grok,
            llm_store=PostgresPromptStore(chain_db, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets()))
        headers = {"Origin": "https://studio.example", "Sec-Fetch-Site": "same-origin"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://studio.example") as client:
            started = await client.get("/api/v1/auth/aoitalk/start")
            assert started.status_code == 303
            state = parse_qs(urlsplit(started.headers["location"]).query)["state"][0]
            callback = await client.get("/api/v1/auth/aoitalk/callback", params={"state": state, "code": "x" * 43})
            assert callback.status_code == 303
            completed = await client.post("/api/v1/auth/aoitalk/complete", headers=headers, json={})
            assert completed.status_code == 200
            assert "synthetic-initial" not in completed.text and "synthetic-proof" not in completed.text
            current = await client.get("/api/v1/session")
            assert current.status_code == 200
            session_id = current.json()["session_id"]
            assert current.json()["scope"]["project_id"] is None
            grant = await lifecycle.load_bound_consumer_grant(session_id=session_id, principal_id=PRINCIPAL_A, client_id=config.client_id, consumer_app="73")
            assert grant.ticket == "synthetic-initial"
            switched = await client.post("/api/v1/session/project", headers=headers, json={"project_id": PROJECT_ID})
            assert switched.status_code == 200
            assert switched.json()["session_id"] == session_id
            assert switched.json()["scope"]["project_id"] == PROJECT_ID
            assert await lifecycle.load_bound_consumer_grant(session_id=session_id, principal_id=PRINCIPAL_A, client_id=config.client_id, consumer_app="73") == grant
            response = await client.post("/api/v1/prompt-generation-jobs", headers=headers, json={
                "workspace_id": WORKSPACE_ID, "project_id": PROJECT_ID, "provider_id": "muse_remote",
                "model_id": "muse_remote_default", "media": "image", "purpose": "image_prompt",
                "intent": "合成テスト", "consent": {"approved": True, "external_egress": True},
                "idempotency_key": "idemp_normal_chain_01"})
            assert response.status_code == 202
            job_id = response.json()["prompt_generation_job_id"]
            assert "session_id" not in response.json() and "synthetic-initial" not in response.text

        async with chain_db() as db:
            job = (await db.execute(select(PromptGenerationJobRecord).where(PromptGenerationJobRecord.id == job_id))).scalar_one()
            assert (job.principal_id, job.session_id) == (PRINCIPAL_A, session_id)
        registry = ProviderRegistry(muse_remote=muse, grok_bot=grok)
        store = PostgresPromptStore(chain_db, providers=registry, assets=_MockPromptAssets())
        scope = ScopeContext(principal_id="prn_worker_daemon01", session_id="ses_worker_daemon01",
                             workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.OWNER)
        processed = await store.process_job(scope, job_id, worker_id="wrk_chain_00000001")
        assert processed.status == "succeeded", processed.error_code
        assert store.drafts[processed.draft_id].revisions[-1].output.positive == "合成結果"
        assert calls == [("POST", "synthetic-initial"), ("GET", "synthetic-renewed")]
        assert len(renewal.calls) == 1
        renewed = await lifecycle.load_bound_consumer_grant(session_id=session_id, principal_id=PRINCIPAL_A, client_id=config.client_id, consumer_app="73")
        assert renewed.ticket == "synthetic-renewed"
