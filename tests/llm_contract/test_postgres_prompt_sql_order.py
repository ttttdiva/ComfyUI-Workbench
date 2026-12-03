from __future__ import annotations

from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, event, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.canvas import CanvasAgentPlan
from generation_studio.llm import (
    CANVAS_PROMPT_MAX_ATTEMPTS,
    InMemoryPromptStore,
    PromptAssetLoader,
    PromptAssetBundle,
    PromptDraft,
    PromptGenerationJob,
    PromptOutput,
    PromptRequest,
    PromptRevision,
    PostgresPromptStore,
    ProviderRegistry,
    _stable_opaque_id,
    canvas_agent_prompt_ids,
)
from generation_studio.models import (
    Base,
    FewShotSetRecord,
    LLMProviderRecord,
    OutputFormatRecord,
    LLMEventRecord,
    Project,
    PromptDraftRecord,
    PromptGenerationJobRecord,
    PromptRevisionRecord,
    SystemInstructionRecord,
    WorkflowProposalRecord,
    Workspace,
)


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_prompt_order(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


_TABLES = (
    "workspaces",
    "projects",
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

WORKSPACE_ID = "wsp_llm_order_01"
PROJECT_ID = "prj_llm_order_01"
PRINCIPAL_ID = "prn_llm_order_01"
JOB_ID = "pgj_llm_order_01"
SIV_ID = "siv_llm_order_01"
FSV_ID = "fsv_llm_order_01"
OFV_ID = "ofv_llm_order_01"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id="ses_llm_order_01",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.WORKER,
    )


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in _TABLES:
        Base.metadata.tables[name].to_metadata(metadata)
    # Prompt constraints include PostgreSQL-only regex operators.  The FK
    # constraints remain enabled; only dialect-specific checks are removed.
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def prompt_order_db() -> AsyncIterator[tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]]]:
    engine: AsyncEngine = create_async_engine("sqlite+aiosqlite:///:memory:")
    statements: list[tuple[str, Any]] = []

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def _capture_prompt_mutations(
        _connection: Any,
        _cursor: Any,
        statement: str,
        parameters: Any,
        _context: Any,
        _executemany: bool,
    ) -> None:
        normalized = statement.lstrip().upper()
        if normalized.startswith(
            (
                "INSERT INTO LLM_PROMPT",
                "UPDATE LLM_PROMPT",
                "INSERT INTO LLM_PROVIDER_MODELS",
            )
        ):
            # SQLite binds values separately from the statement text; retain
            # parameters too so parent/child INSERT identity can be asserted.
            statements.append((statement, parameters))

    async with engine.begin() as connection:
        await connection.run_sync(_sqlite_metadata().create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        async with factory() as session:
            # Scope FKs are composite and intentionally have no ORM
            # relationships, so seed each dependency layer explicitly.
            session.add(Workspace(id=WORKSPACE_ID, name="LLM SQL ordering"))
            await session.commit()
            session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="LLM SQL ordering"))
            await session.commit()
            session.add_all(
                [
                    SystemInstructionRecord(id=SIV_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="video", asset_family="h3_base", purpose="h3_base", version=1, body="system", checksum="a" * 64),
                    FewShotSetRecord(id=FSV_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="video", asset_family="h3_base", purpose="h3_base", version=1, examples_json=[], checksum="b" * 64),
                    OutputFormatRecord(id=OFV_ID, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, media="video", asset_family="h3_base", purpose="h3_base", version=1, schema_json={}, checksum="c" * 64),
                ]
            )
            await session.commit()
            session.add(
                PromptGenerationJobRecord(
                    id=JOB_ID,
                    principal_id=PRINCIPAL_ID,
                    workspace_id=WORKSPACE_ID,
                    project_id=PROJECT_ID,
                    media="video",
                    purpose="h3_base",
                    request_text="A safe H3 scene",
                    request_json={"media": "video", "purpose": "h3_base", "request": "A safe H3 scene", "idempotency_key": "llm-order-job-01"},
                    provider_id="fake",
                    model_id="fake-v1",
                    system_instruction_id=SIV_ID,
                    few_shot_set_id=FSV_ID,
                    output_format_id=OFV_ID,
                    request_digest="d" * 64,
                    idempotency_key="llm-order-job-01",
                    status="succeeded",
                )
            )
            await session.commit()
        yield factory, statements
    finally:
        await engine.dispose()


def _request(key: str = "llm-order-request-01") -> PromptRequest:
    return PromptRequest(
        media="video",
        purpose="h3_base",
        request="A safe H3 scene",
        idempotency_key=key,
    )


def _revision(
    revision_id: str,
    draft_id: str,
    revision: int,
    *,
    parent_revision_id: str | None = None,
    context_refs: tuple[dict[str, Any], ...] = (),
) -> PromptRevision:
    return PromptRevision(
        revision_id=revision_id,
        draft_id=draft_id,
        revision=revision,
        parent_revision_id=parent_revision_id,
        output=PromptOutput(positive=f"scene {revision}"),
        provider_id="fake",
        model_id="fake-v1",
        system_instruction_version=1,
        few_shot_version=1,
        output_format_version=1,
        system_instruction_version_id=SIV_ID,
        few_shot_set_version_id=FSV_ID,
        output_format_version_id=OFV_ID,
        asset_checksums={"system": "a" * 64, "few_shot": "b" * 64, "output_format": "c" * 64},
        input_checksum="d" * 64,
        context_refs=context_refs,
    )


@pytest.mark.asyncio
async def test_prompt_write_flushes_revision_before_draft_current_pointer(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, statements = prompt_order_db
    draft_id = "pdr_llm_order_01"
    revision_id = "prv_llm_order_01"
    draft = PromptDraft(
        draft_id=draft_id,
        job_id=JOB_ID,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        input=_request(),
        current_revision_id=revision_id,
    )
    revision = _revision(revision_id, draft_id, 1)

    store = PostgresPromptStore(factory)
    await store._write(_scope(), draft=draft, revisions=[revision])

    inserts = [index for index, (statement, _parameters) in enumerate(statements) if "insert into llm_prompt_revisions" in statement.lower()]
    pointer_updates = [index for index, (statement, _parameters) in enumerate(statements) if "update llm_prompt_drafts" in statement.lower() and "current_revision_id" in statement.lower()]
    assert inserts and pointer_updates
    assert max(inserts) < min(pointer_updates)

    async with factory() as session:
        row = await session.get(PromptDraftRecord, draft_id)
        persisted_revision = await session.get(PromptRevisionRecord, revision_id)
        assert persisted_revision is not None
        assert row is not None and row.current_revision_id == revision_id


@pytest.mark.asyncio
async def test_get_draft_rehydrates_role_aware_refs_from_current_revision(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, _statements = prompt_order_db
    draft_id = "pdr_llm_order_refs"
    revision_id = "prv_llm_order_refs"
    asset_id = "ast_llm_order_source"
    reference = {
        "source_type": "asset",
        "source_id": asset_id,
        "role": "source_asset",
        "checksum": "e" * 64,
    }
    request = _request("llm-order-request-refs").model_copy(
        update={"context_asset_ids": (asset_id,)}
    )
    draft = PromptDraft(
        draft_id=draft_id,
        job_id=JOB_ID,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        input=request,
        current_revision_id=revision_id,
    )
    revision = _revision(
        revision_id,
        draft_id,
        1,
        context_refs=(reference,),
    )

    store = PostgresPromptStore(factory)
    await store._write(_scope(), draft=draft, revisions=[revision])

    restarted = PostgresPromptStore(factory)
    recovered = await restarted.get_draft(_scope(), draft_id)
    assert recovered.context_refs == (reference,)

    # An empty current revision is an intentional clear, not a signal to
    # reconstruct the old request-level reference with a generic role.
    cleared_id = "prv_llm_order_refs_clear"
    cleared = _revision(
        cleared_id,
        draft_id,
        2,
        parent_revision_id=revision_id,
        context_refs=(),
    )
    await store._write(
        _scope(),
        draft=draft.model_copy(update={"current_revision_id": cleared_id}),
        revisions=[cleared],
    )
    recovered_after_clear = await PostgresPromptStore(factory).get_draft(
        _scope(), draft_id
    )
    assert recovered_after_clear.context_refs == ()
    hydrated = PostgresPromptStore(factory)
    await hydrated.load_scope(_scope())
    assert hydrated.drafts[draft_id].context_refs == ()


@pytest.mark.asyncio
async def test_prompt_write_orders_new_parent_revision_before_child(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, statements = prompt_order_db
    draft_id = "pdr_llm_order_02"
    parent_id = "prv_llm_order_parent"
    child_id = "prv_llm_order_child"
    draft = PromptDraft(
        draft_id=draft_id,
        job_id=JOB_ID,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        input=_request("llm-order-request-02"),
        current_revision_id=child_id,
    )
    parent = _revision(parent_id, draft_id, 1)
    child = _revision(child_id, draft_id, 2, parent_revision_id=parent_id)

    store = PostgresPromptStore(factory)
    # Deliberately pass child first: dependency ordering must not rely on
    # caller/list order when both lineage rows are new in one transaction.
    await store._write(_scope(), draft=draft, revisions=[child, parent])

    revision_inserts = [
        (index, parameters)
        for index, (statement, parameters) in enumerate(statements)
        if "insert into llm_prompt_revisions" in statement.lower()
    ]
    assert len(revision_inserts) == 2
    assert revision_inserts[0][1][0] == parent_id
    assert revision_inserts[1][1][0] == child_id
    assert revision_inserts[0][0] < revision_inserts[1][0]


def _canvas_request(key: str = "llm-canvas-plan-01") -> PromptRequest:
    return PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="Canvas typed plan",
        provider_id="fake",
        model_id="fake-v1",
        canvas_id="cvs_llm_canvas_01",
        canvas_revision_id="cvr_llm_canvas_01",
        canvas_revision_checksum="f" * 64,
        canvas_plan_mode="reviewed",
        idempotency_key=key,
    )


@pytest.mark.asyncio
async def test_canvas_conversation_list_survives_repository_restart_and_filters_principal(prompt_order_db):
    factory, _ = prompt_order_db
    store = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True))
    store._emit = lambda *_args, **_kwargs: None
    request = _canvas_request("conversation-context-persistence").model_copy(update={"canvas_selected_node_ids": ("cvn_context_selected",), "canvas_context": {"revision_id": "cvr_llm_canvas_01", "revision_checksum": "f" * 64, "selected_node_ids": ["cvn_context_selected"], "references": [], "model": {"selected": [{"title": "合成作品"}], "recent_turns": [{"role": "user", "content": "照明を保って"}]}}})
    created = await store.create_job(_scope(), request)
    restarted = PostgresPromptStore(factory)
    rows = await restarted.list_canvas_agent_jobs(_scope(), request.canvas_id)
    assert [job.job_id for job in rows] == [created.job_id]
    assert rows[0].request.canvas_context == request.canvas_context
    assert await restarted.list_canvas_agent_jobs(_scope(), "cvs_other_canvas_01") == []
    other_editor = _scope().model_copy(update={"principal_id": "prn_other_editor_01", "role": MembershipRole.EDITOR})
    assert await restarted.list_canvas_agent_jobs(other_editor, request.canvas_id) == []


def _canvas_rows(job: Any, request: PromptRequest, assets: Any) -> tuple[PromptDraft, PromptRevision]:
    draft_id, revision_id = canvas_agent_prompt_ids(job.job_id)
    plan = CanvasAgentPlan(
        plan_id=_stable_opaque_id("cap", f"canvas-agent:{job.job_id}"),
        canvas_id=request.canvas_id,
        base_canvas_revision_id=request.canvas_revision_id,
        base_canvas_checksum=request.canvas_revision_checksum,
        summary="Canvas typed plan",
        actions=(),
    )
    structured = {"kind": "canvas_agent_plan", **plan.model_dump(mode="json")}
    output = PromptOutput(positive="Canvas typed plan", structured_content=structured)
    revision = PromptRevision(
        revision_id=revision_id,
        draft_id=draft_id,
        revision=1,
        output=output,
        canonical_json=structured,
        provider_id=job.provider_id,
        model_id=job.model_id,
        system_instruction_version=assets.system_instruction_version,
        few_shot_version=assets.few_shot_version,
        output_format_version=assets.output_format_version,
        system_instruction_version_id=assets.system_instruction_id,
        few_shot_set_version_id=assets.few_shot_set_id,
        output_format_version_id=assets.output_format_id,
        asset_checksums=assets.checksums,
        input_checksum=job.request_digest,
        context_refs=(),
    )
    draft = PromptDraft(
        draft_id=draft_id,
        job_id=job.job_id,
        workspace_id=job.workspace_id,
        project_id=job.project_id,
        input=request,
        current_revision_id=revision_id,
        label="Canvas typed plan",
        revisions=(revision,),
        input_checksum=job.request_digest,
    )
    return draft, revision


def _seeded_postgres_job(request: PromptRequest) -> PromptGenerationJob:
    """Build a job matching the fixture's pre-seeded video asset rows."""

    return PromptGenerationJob(
        job_id=_stable_opaque_id("pgj", request.idempotency_key),
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID,
        request=request,
        provider_id="fake",
        model_id="fake-v1",
        system_instruction_id=SIV_ID,
        few_shot_set_id=FSV_ID,
        output_format_id=OFV_ID,
        request_digest="d" * 64,
        purpose=request.purpose or "h3_base",
    )


class _SeededPromptAssets:
    """Adapter returning the fixture's intentionally minimal asset rows."""

    def load(self, _media: str, *, purpose: str, **_kwargs: Any) -> PromptAssetBundle:
        return PromptAssetBundle(
            system_instruction_id=SIV_ID,
            few_shot_set_id=FSV_ID,
            output_format_id=OFV_ID,
            system_instruction_version=1,
            few_shot_version=1,
            output_format_version=1,
            system_instruction="system",
            few_shot_examples=[],
            output_format={},
            checksums={"system": "a" * 64, "few_shot": "b" * 64, "output_format": "c" * 64},
            storage_media="video",
            purpose=purpose,
            asset_family="h3_base",
        )


@pytest.mark.asyncio
async def test_postgres_provider_catalog_upsert_evolves_scoped_row_and_is_idempotent(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, statements = prompt_order_db
    legacy_id = _stable_opaque_id("lpm", "legacy-provider-catalog")
    legacy_capabilities = {
        "media": ["image", "improve"],
        "local_only": True,
        "supports_cancel": False,
    }
    async with factory() as session:
        session.add(
            LLMProviderRecord(
                id=legacy_id,
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                provider_id="fake",
                model_id="fake-v1",
                capabilities_json=legacy_capabilities,
                provenance_json={"verification": "model_missing", "catalog": "legacy"},
                enabled=False,
            )
        )
        await session.commit()

    # The catalog is server-owned; the configured projection refreshes the
    # persisted provenance without accepting any provider/model values from
    # the job request.
    providers = ProviderRegistry(
        include_fake=True,
        capabilities_config={
            "fake": {"provenance": {"verification": "configured", "catalog": "server"}},
        },
    )
    capability = providers.capability_for("fake", "fake-v1")
    store = PostgresPromptStore(
        factory,
        providers=providers,
        assets=_SeededPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    job = _seeded_postgres_job(_request("llm-provider-catalog-upsert-01"))

    await store._write(_scope(), job=job)
    # A replay of the same server-owned catalog is an update of the same
    # scoped row, not a second row or an immutable-snapshot conflict.
    await store._write(_scope(), job=job)

    async with factory() as session:
        rows = (
            await session.scalars(
                select(LLMProviderRecord).where(
                    LLMProviderRecord.workspace_id == WORKSPACE_ID,
                    LLMProviderRecord.project_id == PROJECT_ID,
                    LLMProviderRecord.provider_id == "fake",
                    LLMProviderRecord.model_id == "fake-v1",
                )
            )
        ).all()
        assert len(rows) == 1
        row = rows[0]
        assert row.id == legacy_id
        assert row.provider_id == capability.provider_id
        assert row.model_id == capability.model_id
        assert row.capabilities_json == {
            "media": list(capability.media),
            "local_only": capability.local_only,
            "supports_cancel": capability.supports_cancel,
        }
        assert row.provenance_json == capability.provenance
        assert row.enabled is capability.enabled

    provider_sql = [
        statement.lower()
        for statement, _parameters in statements
        if "insert into llm_provider_models" in statement.lower()
        and "on conflict" in statement.lower()
    ]
    assert len(provider_sql) >= 2
    assert all("do update" in statement for statement in provider_sql)
    assert all(
        "on conflict (workspace_id, project_id, provider_id, model_id)" in statement
        for statement in provider_sql
    )
    assert all(
        "capabilities_json" in statement
        and "provenance_json" in statement
        and "enabled" in statement
        for statement in provider_sql
    )


@pytest.mark.asyncio
async def test_canvas_agent_persistence_uses_storage_media_and_deterministic_winner(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, _statements = prompt_order_db
    request = _canvas_request()
    store = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True))
    # This focused SQLite fixture intentionally omits PostgreSQL's identity
    # sequence semantics for ``llm_events``; suppress the non-essential
    # lifecycle event while exercising the Prompt rows below.
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    job = await store.create_job(_scope(), request)
    assets = PromptAssetLoader().load("canvas", purpose="canvas_plan")
    draft, revision = _canvas_rows(job, request, assets)

    winner_job, winner_draft, winner_revision = await store.persist_canvas_agent_plan(
        _scope(), job=job, draft=draft, revision=revision
    )
    draft_id, revision_id = canvas_agent_prompt_ids(job.job_id)
    assert winner_job.job_id == job.job_id
    assert winner_job.status == "succeeded"
    assert winner_job.draft_id == draft_id
    assert winner_draft.draft_id == draft_id
    assert winner_revision.revision_id == revision_id

    async with factory() as session:
        asset_row = await session.get(
            SystemInstructionRecord,
            (WORKSPACE_ID, PROJECT_ID, assets.system_instruction_id),
        )
        job_row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert asset_row is not None and asset_row.media == "image"
        assert job_row is not None and job_row.status == "succeeded"
        assert job_row.max_attempts == 1

    # A replay after a fresh store instance hydrates the same immutable winner.
    restarted = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True))
    replay = await restarted.persist_canvas_agent_plan(
        _scope(), job=job, draft=draft, revision=revision
    )
    assert replay[0].job_id == winner_job.job_id
    assert replay[1].draft_id == winner_draft.draft_id
    assert replay[2].revision_id == winner_revision.revision_id
    assert (await restarted.get_canvas_agent_job(_scope(), request.canvas_id, job.job_id)).job_id == job.job_id
    assert (
        await restarted.get_canvas_agent_plan_revision(
            _scope(), request.canvas_id, _stable_opaque_id("cap", f"canvas-agent:{job.job_id}")
        )
    ).revision_id == revision_id
    assert (await restarted.get_job(_scope(), job.job_id)).job_id == job.job_id
    assert (await restarted.get_draft(_scope(), draft_id)).draft_id == draft_id
    assert (await restarted.get_revision(_scope(), revision_id)).revision_id == revision_id
    hidden_jobs, hidden_cursor = await restarted.list_jobs(_scope(), include_canvas=False)
    assert all(item.request.media != "canvas" for item in hidden_jobs)
    assert [item.draft_id for item in await restarted.list_drafts(_scope())] == [draft_id]


@pytest.mark.asyncio
async def test_postgres_canvas_attempt_policy_repairs_stale_row_on_claim_and_recovery(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, _statements = prompt_order_db
    request = PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="A bounded Canvas plan",
        idempotency_key="canvas-attempt-policy-01",
    )
    store = PostgresPromptStore(factory, providers=ProviderRegistry(include_fake=True))
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    job = await store.create_job(_scope(), request)
    assert job.max_attempts == CANVAS_PROMPT_MAX_ATTEMPTS == 1

    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row is not None and row.max_attempts == 1
        row.max_attempts = 3
        row.status = "queued"
        row.attempt = 0
        await session.commit()

    # The final repository write is also a server-owned boundary.  A stale
    # model-copy/fake projection cannot reintroduce the generic retry budget.
    stale_write = job.model_copy(
        update={
            "max_attempts": 3,
        }
    )
    await store._write(_scope(), job=stale_write)
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row is not None and row.max_attempts == 1
        assert row.purpose == "canvas_plan"
        assert row.request_json["purpose"] == "canvas_plan"

    claimed = await store.claim_job(_scope(), job_id=job.job_id, worker_id="wrk_canvas_policy_01")
    assert claimed is not None and claimed.max_attempts == 1 and claimed.attempt == 1
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row is not None and row.max_attempts == 1
        row.max_attempts = 3
        row.status = "running"
        row.attempt = 0
        row.lease_owner = "wrk_canvas_policy_01"
        row.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        await session.commit()

    recovered = await store.recover_jobs(_scope(), worker_id="wrk_canvas_recovery_01")
    assert len(recovered) == 1
    assert recovered[0].max_attempts == 1
    assert recovered[0].fencing_token == claimed.fencing_token + 1

    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row is not None
        row.max_attempts = 3
        row.status = "running"
        row.attempt = 1
        row.lease_owner = "wrk_canvas_policy_01"
        row.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=5)
        await session.commit()

    exhausted = await store.recover_jobs(_scope(), worker_id="wrk_canvas_recovery_02")
    assert len(exhausted) == 1
    assert exhausted[0].status == "failed"
    assert exhausted[0].error_code == "worker_lease_expired"
    assert exhausted[0].fencing_token == claimed.fencing_token + 2
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, job.job_id)
        assert row is not None
        assert row.max_attempts == 1
        assert row.status == "failed"
        assert row.cancel_requested is True
        assert row.lease_owner is None
        assert row.lease_expires_at is None


@pytest.mark.asyncio
async def test_canvas_agent_read_seam_is_principal_aware_and_typed() -> None:
    owner = _scope()
    viewer = owner.model_copy(update={"principal_id": "prn_llm_order_viewer", "role": MembershipRole.VIEWER})
    store = InMemoryPromptStore()
    request = _canvas_request("llm-canvas-plan-acl")
    job = await store.create_job(owner, request)
    assets = store.assets.load("canvas", purpose="canvas_plan")
    draft, revision = _canvas_rows(job, request, assets)
    await store.persist_canvas_agent_plan(owner, job=job, draft=draft, revision=revision)

    assert (await store.get_canvas_agent_job(owner, request.canvas_id, job.job_id)).job_id == job.job_id
    with pytest.raises(KeyError):
        await store.get_canvas_agent_job(viewer, request.canvas_id, job.job_id)
    plan_id = _stable_opaque_id("cap", f"canvas-agent:{job.job_id}")
    assert (await store.get_canvas_agent_plan_revision(owner, request.canvas_id, plan_id)).revision_id == revision.revision_id
    with pytest.raises(KeyError):
        await store.get_canvas_agent_plan_revision(viewer, request.canvas_id, plan_id)


@pytest.mark.asyncio
async def test_internal_prompt_store_remains_canvas_capable() -> None:
    owner = _scope()
    store = InMemoryPromptStore()
    request = _canvas_request("llm-canvas-generic-hide")
    job = await store.create_job(owner, request)
    assets = store.assets.load("canvas", purpose="canvas_plan")
    draft, revision = _canvas_rows(job, request, assets)
    await store.persist_canvas_agent_plan(owner, job=job, draft=draft, revision=revision)

    hidden_jobs, next_cursor = await store.list_jobs(owner, include_canvas=False)
    assert hidden_jobs == [] and next_cursor is None
    visible_jobs, _ = await store.list_jobs(owner, include_canvas=True)
    assert [item.job_id for item in visible_jobs] == [job.job_id]
    assert (await store.get_job(owner, job.job_id)).job_id == job.job_id
    assert (await store.get_draft(owner, draft.draft_id)).draft_id == draft.draft_id
    assert (await store.get_revision(owner, revision.revision_id)).revision_id == revision.revision_id
    assert len(await store.list_revisions(owner, draft.draft_id)) == 1
    assert [item.draft_id for item in await store.list_drafts(owner)] == [draft.draft_id]
    assert len(await store.events_since(owner)) >= 1
    # The dedicated Canvas read is still available through its ACL seam.
    assert (await store.get_canvas_agent_job(owner, request.canvas_id, job.job_id)).job_id == job.job_id


@pytest.mark.asyncio
async def test_inmemory_list_drafts_filters_canvas_before_limit() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    image_request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="legacy image creation",
        idempotency_key="llm-draft-list-image-01",
    )
    image_draft = PromptDraft(
        draft_id="pdr_llm_draft_list_image",
        job_id="pgj_llm_draft_list_image",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        input=image_request,
    )
    store.drafts[image_draft.draft_id] = image_draft
    for index in range(205):
        request = _canvas_request(f"llm-draft-list-canvas-{index:03d}")
        draft = PromptDraft(
            draft_id=f"pdr_llm_draft_list_canvas_{index:03d}",
            job_id=f"pgj_llm_draft_list_canvas_{index:03d}",
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            input=request,
        )
        store.drafts[draft.draft_id] = draft
    visible = await store.list_drafts(scope, limit=100, include_canvas=False)
    assert [item.draft_id for item in visible] == [image_draft.draft_id]
    all_rows = await store.list_drafts(scope, limit=100, include_canvas=True)
    assert len(all_rows) == 100
    assert all(item.input.media == "canvas" for item in all_rows)


@pytest.mark.asyncio
async def test_postgres_list_drafts_filters_canvas_before_limit(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, _statements = prompt_order_db
    created_at = datetime.now(timezone.utc)
    canvas_jobs: list[PromptGenerationJobRecord] = []
    canvas_drafts: list[PromptDraftRecord] = []
    for index in range(205):
        job_id = f"pgj_llm_draft_pg_canvas_{index:03d}"
        draft_id = f"pdr_llm_draft_pg_canvas_{index:03d}"
        request = _canvas_request(f"llm-draft-pg-canvas-{index:03d}")
        canvas_jobs.append(
            PromptGenerationJobRecord(
                id=job_id,
                principal_id=PRINCIPAL_ID,
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                media="canvas",
                purpose="canvas_plan",
                request_text=request.request,
                request_json=request.model_dump(mode="json"),
                provider_id="fake",
                model_id="fake-v1",
                system_instruction_id=SIV_ID,
                few_shot_set_id=FSV_ID,
                output_format_id=OFV_ID,
                request_digest="1" * 64,
                idempotency_key=request.idempotency_key,
                status="succeeded",
                output_json={"draft_id": draft_id},
                created_at=created_at + timedelta(milliseconds=index),
            )
        )
        canvas_drafts.append(
            PromptDraftRecord(
                id=draft_id,
                workspace_id=WORKSPACE_ID,
                project_id=PROJECT_ID,
                job_id=job_id,
                current_revision_id=None,
                status="preview",
                input_json=request.model_dump(mode="json"),
                created_at=created_at + timedelta(milliseconds=index),
            )
        )
    image_job_id = "pgj_llm_draft_pg_image"
    image_draft_id = "pdr_llm_draft_pg_image"
    image_request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="old image creation",
        idempotency_key="llm-draft-pg-image-01",
    )
    image_job = PromptGenerationJobRecord(
        id=image_job_id,
        principal_id=PRINCIPAL_ID,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        media="image",
        purpose="image_prompt",
        request_text=image_request.request,
        request_json=image_request.model_dump(mode="json"),
        provider_id="fake",
        model_id="fake-v1",
        system_instruction_id=SIV_ID,
        few_shot_set_id=FSV_ID,
        output_format_id=OFV_ID,
        request_digest="2" * 64,
        idempotency_key=image_request.idempotency_key,
        status="succeeded",
        output_json={"draft_id": image_draft_id},
        created_at=created_at - timedelta(days=1),
    )
    image_draft = PromptDraftRecord(
        id=image_draft_id,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        job_id=image_job_id,
        current_revision_id=None,
        status="preview",
        input_json=image_request.model_dump(mode="json"),
        created_at=created_at - timedelta(days=1),
    )
    async with factory() as session:
        session.add_all([*canvas_jobs, image_job])
        await session.flush()
        session.add_all([*canvas_drafts, image_draft])
        await session.commit()

    store = PostgresPromptStore(factory)
    select_statements: list[str] = []

    @event.listens_for(factory.kw["bind"].sync_engine, "before_cursor_execute")
    def capture_selects(_connection: Any, _cursor: Any, statement: str, _parameters: Any, _context: Any, _executemany: bool) -> None:
        if statement.lstrip().upper().startswith("SELECT"):
            select_statements.append(statement)

    visible = await store.list_drafts(_scope(), limit=100, include_canvas=False)
    assert [item.draft_id for item in visible] == [image_draft_id]
    select_statements.clear()
    all_rows = await store.list_drafts(_scope(), limit=100, include_canvas=True)
    assert len(select_statements) == 2
    assert sum("FROM llm_prompt_revisions" in sql for sql in select_statements) == 1
    assert len(all_rows) == 100
    assert all(item.input.media == "canvas" for item in all_rows)


@pytest.mark.asyncio
async def test_inmemory_cancel_is_terminal_fenced_and_terminal_success_wins() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    job = await store.create_job(scope, _request("llm-cancel-memory-01"))
    claimed = await store.claim_job(scope, job_id=job.job_id, worker_id="wrk_cancel_memory_01")
    assert claimed is not None

    cancelled = await store.cancel_job(scope, job.job_id)
    assert cancelled.status == "cancelled"
    assert cancelled.cancel_requested is True
    assert cancelled.fencing_token == claimed.fencing_token + 1
    assert cancelled.lease_owner is None
    assert cancelled.claimed_by is None
    assert cancelled.lease_expires_at is None
    assert await store.claim_job(scope, job_id=job.job_id, worker_id="wrk_cancel_memory_02") is None

    # Cancellation after a committed success is a no-op and leaves every
    # terminal field untouched (including the fence and output pointer).
    succeeded = cancelled.model_copy(
        update={
            "status": "succeeded",
            "cancel_requested": False,
            "fencing_token": cancelled.fencing_token + 4,
            "draft_id": "pdr_llm_cancel_memory_success",
        }
    )
    store.jobs[job.job_id] = succeeded
    before = succeeded.model_dump(mode="json")
    replay = await store.cancel_job(scope, job.job_id)
    assert replay.model_dump(mode="json") == before


@pytest.mark.asyncio
async def test_postgres_cancel_fences_row_and_rejects_late_snapshot(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, _statements = prompt_order_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_SeededPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    created = _seeded_postgres_job(_request("llm-cancel-postgres-01"))
    await store._write(_scope(), job=created)
    claimed = await store.claim_job(
        _scope(), job_id=created.job_id, worker_id="wrk_cancel_postgres_01"
    )
    assert claimed is not None

    cancelled = await store.cancel_job(_scope(), created.job_id)
    assert cancelled.status == "cancelled"
    assert cancelled.cancel_requested is True
    assert cancelled.fencing_token == claimed.fencing_token + 1
    assert cancelled.lease_owner is None
    assert cancelled.claimed_by is None
    assert cancelled.lease_expires_at is None
    assert await store.claim_job(
        _scope(), job_id=created.job_id, worker_id="wrk_cancel_postgres_02"
    ) is None

    # A provider completion carrying the old owner/fence must not resurrect
    # the durable terminal cancellation or attach a draft after the fact.
    late = claimed.model_copy(
        update={
            "status": "succeeded",
            "draft_id": "pdr_llm_cancel_postgres_late",
            "cancel_requested": False,
        }
    )
    await store._write(_scope(), job=late)
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, created.job_id)
        assert row is not None
        assert row.status == "cancelled"
        assert row.cancel_requested is True
        assert row.fencing_token == cancelled.fencing_token
        assert row.lease_owner is None
        assert row.output_json is None


@pytest.mark.asyncio
async def test_postgres_cancel_after_success_is_noop(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, _statements = prompt_order_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_SeededPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    created = _seeded_postgres_job(_request("llm-cancel-postgres-02"))
    await store._write(_scope(), job=created)
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, created.job_id)
        assert row is not None
        row.status = "succeeded"
        row.output_json = {"draft_id": "pdr_llm_cancel_postgres_done"}
        row.fencing_token = 7
        row.lease_owner = "wrk_cancel_postgres_done"
        row.cancel_requested = False
        await session.commit()

    before = await store.get_job(_scope(), created.job_id)
    replay = await store.cancel_job(_scope(), created.job_id)
    assert replay.model_dump(mode="json") == before.model_dump(mode="json")
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, created.job_id)
        assert row is not None
        assert row.status == "succeeded"
        assert row.fencing_token == 7
        assert row.cancel_requested is False
        assert row.output_json == {"draft_id": "pdr_llm_cancel_postgres_done"}


@pytest.mark.asyncio
async def test_inmemory_claim_terminalizes_exhausted_canvas_without_retry() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    request = _canvas_request("llm-canvas-claim-exhausted-01")
    created = await store.create_job(scope, request)
    claimed = await store.claim_job(scope, job_id=created.job_id, worker_id="wrk_canvas_claim_01")
    assert claimed is not None

    # Simulate a stale lease after the single server-owned attempt.  A direct
    # claim must fence and terminalize it rather than raising on an undefined
    # timestamp or silently making a second provider attempt.
    store.jobs[created.job_id] = claimed.model_copy(
        update={
            "max_attempts": 3,
            "lease_expires_at": datetime.now(timezone.utc) - timedelta(seconds=1),
        }
    )
    assert await store.claim_job(scope, job_id=created.job_id, worker_id="wrk_canvas_claim_02") is None
    terminal = await store.get_job(scope, created.job_id)
    assert terminal.status == "failed"
    assert terminal.error_code == "worker_lease_expired"
    assert terminal.attempt == 1
    assert terminal.max_attempts == 1
    assert terminal.fencing_token == claimed.fencing_token + 1
    assert terminal.lease_owner is None
    assert terminal.lease_expires_at is None


@pytest.mark.asyncio
async def test_postgres_terminal_same_status_replay_is_event_only(
    prompt_order_db: tuple[async_sessionmaker[AsyncSession], list[tuple[str, Any]]],
) -> None:
    factory, _statements = prompt_order_db
    store = PostgresPromptStore(
        factory,
        providers=ProviderRegistry(include_fake=True),
        assets=_SeededPromptAssets(),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    request = _request("llm-terminal-replay-01")
    created = _seeded_postgres_job(request)
    await store._write(_scope(), job=created)
    claimed = await store.claim_job(_scope(), job_id=created.job_id, worker_id="wrk_terminal_replay_01")
    assert claimed is not None

    original_draft_id = "pdr_llm_terminal_replay_original"
    original_revision_id = "prv_llm_terminal_replay_original"
    original_revision = _revision(original_revision_id, original_draft_id, 1)
    original_draft = PromptDraft(
        draft_id=original_draft_id,
        job_id=created.job_id,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        input=request,
        current_revision_id=original_revision_id,
        revisions=(original_revision,),
    )
    succeeded = claimed.model_copy(update={"status": "succeeded", "draft_id": original_draft_id})
    await store._write(_scope(), job=succeeded, draft=original_draft, revisions=[original_revision])

    extra_draft_id = "pdr_llm_terminal_replay_extra"
    extra_revision_id = "prv_llm_terminal_replay_extra"
    extra_revision = _revision(extra_revision_id, extra_draft_id, 1)
    extra_draft = original_draft.model_copy(
        update={"draft_id": extra_draft_id, "current_revision_id": extra_revision_id, "revisions": (extra_revision,)}
    )
    replay = succeeded.model_copy(update={"draft_id": extra_draft_id})
    await store._write(_scope(), job=replay, draft=extra_draft, revisions=[extra_revision])

    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, created.job_id)
        assert row is not None
        assert row.status == "succeeded"
        assert row.output_json == {"draft_id": original_draft_id}
        assert await session.get(PromptDraftRecord, original_draft_id) is not None
        assert await session.get(PromptDraftRecord, extra_draft_id) is None
        assert await session.get(PromptRevisionRecord, original_revision_id) is not None
        assert await session.get(PromptRevisionRecord, extra_revision_id) is None
