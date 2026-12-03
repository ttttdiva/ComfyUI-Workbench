"""Tests for PromptGenerationJob AuthSession reference persistence and recovery."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, event, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from generation_studio.auth_lifecycle import ScopeDenied, ScopeMembership
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    InMemoryPromptStore,
    PostgresPromptStore,
    PromptAssetBundle,
    PromptGenerationJob,
    PromptJobAuthContext,
    PromptJobAuthResolver,
    PromptRequest,
    ProviderRegistry,
)
from generation_studio.models import (
    Base,
    FewShotSetRecord,
    OutputFormatRecord,
    Principal,
    Project,
    ProjectMembership,
    PromptGenerationJobRecord,
    RefreshTokenFamily,
    Session as SessionRecord,
    SystemInstructionRecord,
    Workspace,
    WorkspaceMembership,
)


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


_TABLES = (
    "workspaces",
    "projects",
    "principals",
    "refresh_token_families",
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

NOW = datetime(2026, 11, 2, 12, 0, 0, tzinfo=timezone.utc)
WORKSPACE_ID = "wsp_auth_job_01"
PROJECT_ID = "prj_auth_job_01"
PRINCIPAL_ID = "prn_auth_job_01"
SESSION_ID_1 = "ses_auth_job_01"
SESSION_ID_2 = "ses_auth_job_02"
FAMILY_ID = "fam_auth_job_01"
SIV_ID = "siv_auth_job_01"
FSV_ID = "fsv_auth_job_01"
OFV_ID = "ofv_auth_job_01"


class _MockPromptAssets:
    def load(self, _media: str, *, purpose: str, **_kwargs: Any) -> PromptAssetBundle:
        return PromptAssetBundle(
            system_instruction_id=SIV_ID,
            few_shot_set_id=FSV_ID,
            output_format_id=OFV_ID,
            system_instruction_version=1,
            few_shot_version=1,
            output_format_version=1,
            system_instruction="test system instruction",
            few_shot_examples=[],
            output_format={},
            checksums={"system": "a" * 64, "few_shot": "b" * 64, "output_format": "c" * 64},
            storage_media="video",
            purpose=purpose,
            asset_family="h3_base",
        )


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in _TABLES:
        Base.metadata.tables[name].to_metadata(metadata)
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def synthetic_db():
    engine: AsyncEngine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(_sqlite_metadata().create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)

    async with factory() as session:
        session.add(Workspace(id=WORKSPACE_ID, name="Auth Job WS"))
        session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="Auth Job Prj"))
        session.add(Principal(id=PRINCIPAL_ID, principal_type="human", display_name="Test Principal", disabled=False))
        session.add(RefreshTokenFamily(id=FAMILY_ID, principal_id=PRINCIPAL_ID, generation=0))
        session.add(
            SessionRecord(
                id=SESSION_ID_1,
                principal_id=PRINCIPAL_ID,
                refresh_family_id=FAMILY_ID,
                access_token_hash="hash_access_1",
                refresh_token_hash="hash_refresh_1",
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                access_expires_at=NOW + timedelta(hours=1),
                refresh_expires_at=NOW + timedelta(days=7),
                expires_at=NOW + timedelta(hours=1),
                policy_version=1,
            )
        )
        session.add(
            SessionRecord(
                id=SESSION_ID_2,
                principal_id=PRINCIPAL_ID,
                refresh_family_id=FAMILY_ID,
                access_token_hash="hash_access_2",
                refresh_token_hash="hash_refresh_2",
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                access_expires_at=NOW + timedelta(hours=1),
                refresh_expires_at=NOW + timedelta(days=7),
                expires_at=NOW + timedelta(hours=1),
                policy_version=1,
            )
        )
        session.add(
            WorkspaceMembership(
                workspace_id=WORKSPACE_ID,
                principal_id=PRINCIPAL_ID,
                role="editor",
                policy_version=1,
            )
        )
        session.add(ProjectMembership(principal_id=PRINCIPAL_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role="editor"))
        session.add_all(
            [
                SystemInstructionRecord(id=SIV_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="video", asset_family="h3_base", purpose="h3_base", version=1, body="system", checksum="a" * 64),
                FewShotSetRecord(id=FSV_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="video", asset_family="h3_base", purpose="h3_base", version=1, examples_json=[], checksum="b" * 64),
                OutputFormatRecord(id=OFV_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="video", asset_family="h3_base", purpose="h3_base", version=1, schema_json={}, checksum="c" * 64),
            ]
        )
        await session.commit()

    try:
        yield factory
    finally:
        await engine.dispose()


def _scope(session_id: str = SESSION_ID_1) -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id=session_id,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.EDITOR,
    )


def _request(idempotency_key: str = "key_auth_job_01") -> PromptRequest:
    return PromptRequest(
        media="video",
        purpose="h3_base",
        request="Create a majestic landscape scene",
        idempotency_key=idempotency_key,
    )


@pytest.mark.asyncio
async def test_create_store_reload_private_auth_session_context(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    scope = _scope(SESSION_ID_1)
    req = _request("idemp_create_store_01")

    # 1. Create job
    job = await store.create_job(scope, req)
    assert job._session_id == SESSION_ID_1
    assert job.auth_session_id == SESSION_ID_1

    # 2. Check direct PostgreSQL row
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row is not None
        assert row.session_id == SESSION_ID_1
        assert row.auth_session_id == SESSION_ID_1

    # 3. Reload job via store get_job
    reloaded = await store.get_job(scope, job.job_id)
    assert reloaded._session_id == SESSION_ID_1
    assert reloaded.auth_session_id == SESSION_ID_1

    # 4. Reload via restarted store and load_scope
    restarted = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    await restarted.load_scope(scope)
    assert restarted.jobs[job.job_id]._session_id == SESSION_ID_1

    # 5. Resolve auth context
    context = await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)
    assert context.is_valid is True
    assert context.consumer_available is True
    assert context.status == "valid"
    assert context.session_id == SESSION_ID_1
    assert context.principal_id == PRINCIPAL_ID
    assert context.workspace_id == WORKSPACE_ID
    assert context.project_id == PROJECT_ID
    assert context.scope is not None
    assert context.scope.session_id == SESSION_ID_1
    assert context.scope.principal_id == PRINCIPAL_ID
    assert context.scope.role == MembershipRole.EDITOR

    # require_consumer_scope succeeds
    consumer_scope = context.require_consumer_scope()
    assert consumer_scope.session_id == SESSION_ID_1


@pytest.mark.asyncio
async def test_same_owner_two_session_replay_retains_initial_reference(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    req = _request("idemp_two_session_replay_01")

    # First session creates the job
    scope1 = _scope(SESSION_ID_1)
    job1 = await store.create_job(scope1, req)
    assert job1._session_id == SESSION_ID_1

    # Direct DB check
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job1.job_id)
        assert row is not None and row.session_id == SESSION_ID_1

    # Second session re適 applies same request with same idempotency key
    scope2 = _scope(SESSION_ID_2)
    job2 = await store.create_job(scope2, req)
    assert job2.job_id == job1.job_id
    # Must retain initial session reference and NOT silently rebind to SESSION_ID_2
    assert job2._session_id == SESSION_ID_1
    assert job2.auth_session_id == SESSION_ID_1

    # Direct DB row check: still initial session
    async with factory() as session:
        row2 = await session.get(PromptGenerationJobRecord, job1.job_id)
        assert row2 is not None and row2.session_id == SESSION_ID_1

    # In-memory store replay test as well
    mem_store = InMemoryPromptStore(
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    mem_store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    m_job1 = await mem_store.create_job(scope1, req)
    assert m_job1._session_id == SESSION_ID_1
    m_job2 = await mem_store.create_job(scope2, req)
    assert m_job2.job_id == m_job1.job_id
    assert m_job2._session_id == SESSION_ID_1


@pytest.mark.asyncio
async def test_forged_body_field_cannot_override(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    # PromptRequest extra="forbid" rejects any forged session_id
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        PromptRequest(
            media="video",
            purpose="h3_base",
            request="forged test",
            idempotency_key="forged-01",
            session_id="ses_forged_123",  # type: ignore[call-arg]
        )

    with pytest.raises(ValidationError):
        PromptRequest(
            media="video",
            purpose="h3_base",
            request="forged test",
            idempotency_key="forged-02",
            auth_session_id="ses_forged_123",  # type: ignore[call-arg]
        )

    # Even if someone constructs a valid request, the session is taken ONLY from scope.session_id
    scope = _scope(SESSION_ID_1)
    req = _request("idemp_forged_01")
    job = await store.create_job(scope, req)
    assert job._session_id == SESSION_ID_1

    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row is not None and row.session_id == SESSION_ID_1


@pytest.mark.asyncio
async def test_revoked_session_rejected(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    scope = _scope(SESSION_ID_1)
    req = _request("idemp_revoked_01")
    job = await store.create_job(scope, req)

    # Revoke session in DB
    async with factory() as session:
        s_row = await session.get(SessionRecord, SESSION_ID_1)
        assert s_row is not None
        s_row.revoked_at = NOW
        await session.commit()

    # Resolver rejects revoked session
    context = await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)
    assert context.is_valid is False
    assert context.consumer_available is False
    assert context.status == "session_revoked"
    assert context.scope is None

    with pytest.raises(ScopeDenied, match="revoked"):
        context.require_consumer_scope()

    with pytest.raises(ScopeDenied, match="revoked"):
        context.require_valid()


@pytest.mark.asyncio
async def test_wrong_owner_session_rejected(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    scope = _scope(SESSION_ID_1)
    req = _request("idemp_wrong_owner_01")
    job = await store.create_job(scope, req)

    # Create another principal and rebind session row to the other principal
    other_principal = "prn_other_intruder"
    async with factory() as session:
        session.add(Principal(id=other_principal, principal_type="human", display_name="Other", disabled=False))
        s_row = await session.get(SessionRecord, SESSION_ID_1)
        assert s_row is not None
        s_row.principal_id = other_principal
        await session.commit()

    # Resolver detects mismatch between job.principal_id and session.principal_id
    context = await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)
    assert context.is_valid is False
    assert context.consumer_available is False
    assert context.status == "wrong_owner"
    assert context.scope is None

    with pytest.raises(ScopeDenied, match="owner"):
        context.require_consumer_scope()


@pytest.mark.asyncio
async def test_disabled_principal_and_expired_session_rejected(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    scope = _scope(SESSION_ID_1)
    req = _request("idemp_disabled_01")
    job = await store.create_job(scope, req)

    # 1. Test disabled principal
    async with factory() as session:
        p_row = await session.get(Principal, PRINCIPAL_ID)
        assert p_row is not None
        p_row.disabled = True
        await session.commit()

    context = await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)
    assert context.is_valid is False
    assert context.status == "principal_disabled"

    # Re-enable principal
    async with factory() as session:
        p_row = await session.get(Principal, PRINCIPAL_ID)
        assert p_row is not None
        p_row.disabled = False
        await session.commit()

    # 2. Test expired session (clock after refresh_expires_at)
    future = NOW + timedelta(days=30)
    context_expired = await store.resolve_job_auth_context(job.job_id, clock=lambda: future)
    assert context_expired.is_valid is False
    assert context_expired.status == "session_expired"


@pytest.mark.asyncio
async def test_public_serialization_omits_reference(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    events: list[Any] = []
    store._emit = lambda _s, event_type, payload: events.append({"type": event_type, "payload": payload})  # type: ignore[method-assign]

    scope = _scope(SESSION_ID_1)
    req = _request("idemp_public_omit_01")
    job = await store.create_job(scope, req)

    # 1. model_dump must NOT contain session_id or auth_session_id
    dump = job.model_dump()
    assert "session_id" not in dump
    assert "_session_id" not in dump
    assert "auth_session_id" not in dump

    # 2. model_dump_json must NOT expose SESSION_ID_1
    dump_json = job.model_dump_json()
    assert SESSION_ID_1 not in dump_json
    assert "session_id" not in dump_json

    # 3. repr and str must NOT leak SESSION_ID_1
    assert SESSION_ID_1 not in repr(job)
    assert SESSION_ID_1 not in str(job)

    # 4. emitted events must NOT leak SESSION_ID_1
    for event in events:
        assert SESSION_ID_1 not in str(event)


@pytest.mark.asyncio
async def test_legacy_missing_session_remains_available_for_standalone_jobs(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    legacy_job_id = "pgj_legacy_standalone_01"
    # Direct insert of legacy job record with session_id=None
    async with factory() as session:
        session.add(
            PromptGenerationJobRecord(
                id=legacy_job_id,
                principal_id=PRINCIPAL_ID,
                session_id=None,
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                media="video",
                purpose="h3_base",
                request_text="Legacy standalone scene",
                request_json={"media": "video", "purpose": "h3_base", "request": "Legacy standalone scene", "idempotency_key": "legacy-key-01"},
                provider_id="fake",
                model_id="fake-v1",
                system_instruction_id=SIV_ID,
                few_shot_set_id=FSV_ID,
                output_format_id=OFV_ID,
                request_digest="e" * 64,
                idempotency_key="legacy-key-01",
                status="queued",
            )
        )
        await session.commit()

    # Loading job via get_job succeeds and doesn't break standalone job
    scope = _scope(SESSION_ID_1)
    legacy_job = await store.get_job(scope, legacy_job_id)
    assert legacy_job._session_id is None
    assert legacy_job.auth_session_id is None

    # Resolving auth context: valid for standalone, specific unavailable for consumer use
    context = await store.resolve_job_auth_context(legacy_job_id, clock=lambda: NOW)
    assert context.is_valid is True  # does not break standalone job
    assert context.consumer_available is False  # unavailable for consumer use
    assert context.session_id is None
    assert context.status == "unavailable_missing_session"

    # require_valid succeeds (standalone job is ok)
    context.require_valid()

    # require_consumer_scope fails with specific unavailable error
    with pytest.raises(ScopeDenied, match="unavailable"):
        context.require_consumer_scope()


@pytest.mark.asyncio
async def test_worker_session_is_not_caller_identity_and_no_authority_exception(synthetic_db):
    factory = synthetic_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_MockPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]

    scope = _scope(SESSION_ID_1)
    req = _request("idemp_worker_identity_01")
    job = await store.create_job(scope, req)

    # Worker scope with WORKER role and worker credentials
    worker_scope = ScopeContext(
        principal_id="prn_worker_daemon",
        session_id="ses_worker_daemon",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.WORKER,
    )

    # Resolver called by worker
    context = await store.resolve_job_auth_context(
        job.job_id,
        clock=lambda: NOW,
        worker_scope=worker_scope,
    )

    # Caller identity MUST be the creator (PRINCIPAL_ID, SESSION_ID_1), NOT worker
    assert context.principal_id == PRINCIPAL_ID
    assert context.session_id == SESSION_ID_1
    assert context.scope is not None
    assert context.scope.principal_id == PRINCIPAL_ID
    assert context.scope.session_id == SESSION_ID_1

    # Now revoke creator's session
    async with factory() as session:
        s_row = await session.get(SessionRecord, SESSION_ID_1)
        assert s_row is not None
        s_row.revoked_at = NOW
        await session.commit()

    # Even with worker_scope, there is NO authority exception: must still be rejected!
    revoked_context = await store.resolve_job_auth_context(
        job.job_id,
        clock=lambda: NOW,
        worker_scope=worker_scope,
    )
    assert revoked_context.is_valid is False
    assert revoked_context.status == "session_revoked"
    with pytest.raises(ScopeDenied):
        revoked_context.require_consumer_scope()


@pytest.mark.asyncio
async def test_current_project_membership_controls_job_scope(synthetic_db):
    store = PostgresPromptStore(synthetic_db, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    store._emit = lambda *_args, **_kwargs: None
    job = await store.create_job(_scope(), _request("membership-current"))
    async with synthetic_db() as session:
        membership = await session.get(ProjectMembership, (PRINCIPAL_ID, WORKSPACE_ID, PROJECT_ID))
        await session.delete(membership)
        await session.commit()
    assert (await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)).status == "membership_denied"
    async with synthetic_db() as session:
        session.add(ProjectMembership(principal_id=PRINCIPAL_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role="viewer"))
        await session.commit()
    context = await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)
    assert context.require_consumer_scope().role == MembershipRole.VIEWER
    async with synthetic_db() as session:
        membership = await session.get(ProjectMembership, (PRINCIPAL_ID, WORKSPACE_ID, PROJECT_ID))
        membership.role = "admin"
        await session.commit()
    assert (await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)).require_consumer_scope().role == MembershipRole.ADMIN
    async with synthetic_db() as session:
        membership = await session.get(ProjectMembership, (PRINCIPAL_ID, WORKSPACE_ID, PROJECT_ID))
        await session.delete(membership)
        await session.commit()
    assert (await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)).status == "membership_denied"


@pytest.mark.asyncio
async def test_resolver_selects_only_identity_metadata(synthetic_db):
    store = PostgresPromptStore(synthetic_db, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    store._emit = lambda *_args, **_kwargs: None
    job = await store.create_job(_scope(), _request("safe-columns"))
    statements = []
    engine = synthetic_db.kw["bind"].sync_engine
    def capture(_conn, _cursor, statement, _parameters, _context, _executemany):
        if statement.lstrip().lower().startswith("select"):
            statements.append(statement.lower())
    event.listen(engine, "before_cursor_execute", capture)
    try:
        assert (await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)).consumer_available
    finally:
        event.remove(engine, "before_cursor_execute", capture)
    assert statements
    assert all(forbidden not in statement for statement in statements for forbidden in ("private_consumer_grant", "token_hash", "request_json", "request_text", "request_digest"))


@pytest.mark.asyncio
async def test_inmemory_session_is_unverified_and_legacy_standalone_works():
    store = InMemoryPromptStore(providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    store._emit = lambda *_args, **_kwargs: None
    job = await store.create_job(_scope(), _request("memory-auth"))
    worker = ScopeContext(principal_id="prn_worker_daemon", session_id="ses_worker_daemon", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.WORKER)
    context = await store.resolve_job_auth_context(job.job_id, worker_scope=worker)
    assert context.session_id == SESSION_ID_1
    assert not context.is_valid and not context.consumer_available and context.scope is None
    with pytest.raises(ScopeDenied):
        context.require_consumer_scope()
    store.jobs[job.job_id]._session_id = None
    legacy = await store.resolve_job_auth_context(job.job_id)
    assert legacy.is_valid and not legacy.consumer_available
    legacy.require_valid()



@pytest.mark.asyncio
async def test_refresh_expiry_boundary_and_family_revocation(synthetic_db):
    store = PostgresPromptStore(synthetic_db, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    store._emit = lambda *_args, **_kwargs: None
    job = await store.create_job(_scope(), _request("expiry-boundary"))
    expiry = NOW + timedelta(days=7)
    assert (await store.resolve_job_auth_context(job.job_id, clock=lambda: expiry - timedelta(microseconds=1))).consumer_available
    assert (await store.resolve_job_auth_context(job.job_id, clock=lambda: expiry)).status == "session_expired"
    async with synthetic_db() as session:
        family = await session.get(RefreshTokenFamily, FAMILY_ID)
        family.revoked_at = NOW
        await session.commit()
    context = await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW)
    assert context.status == "session_revoked" and not context.consumer_available


def test_session_reference_migration_contract(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "db/migrations/versions/0068_prompt_job_auth_session.py"
    spec = importlib.util.spec_from_file_location("prompt_job_session_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.down_revision == "0067_private_consumer_grant"
    operations = []
    monkeypatch.setattr(module.op, "add_column", lambda table, column: operations.append((table, column)))
    monkeypatch.setattr(module.op, "drop_column", lambda table, column: operations.append((table, column)))
    module.upgrade()
    table, column = operations.pop()
    assert (table, column.name, column.nullable) == ("llm_prompt_generation_jobs", "session_id", True)
    module.downgrade()
    assert operations == [("llm_prompt_generation_jobs", "session_id")]


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [
    {"workspace_id": "wsp_other_worker_scope"},
    {"project_id": "prj_other_worker_scope"},
    {"project_id": None},
])
async def test_worker_scope_limits_job_metadata_lookup(synthetic_db, change):
    store = PostgresPromptStore(synthetic_db, providers=ProviderRegistry(include_fake=True), assets=_MockPromptAssets())
    store._emit = lambda *_args, **_kwargs: None
    job = await store.create_job(_scope(), _request("worker-scope-isolation"))
    worker = ScopeContext(
        principal_id="prn_worker_daemon", session_id="ses_worker_daemon",
        workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=MembershipRole.WORKER,
    ).model_copy(update=change)
    with pytest.raises((ScopeDenied, KeyError)):
        await store.resolve_job_auth_context(job.job_id, clock=lambda: NOW, worker_scope=worker)
