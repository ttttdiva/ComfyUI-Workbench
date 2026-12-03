"""実PostgreSQLでPromptJobのfailure診断永続化を検証する。

``LLM_DIAGNOSTICS_TEST_DATABASE_URL``だけを明示的に読み、専用schema内の
LLM表とscope依存表だけを作成する。通常DB、root ``.env``、launcher設定は
参照しない。provider呼出しは行わず、mock LLMのfailure分類を既存の
``output_json``へcommitした後、新しいStoreで再読込する。
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    FakeLLMProvider,
    PostgresPromptStore,
    PromptDiagnostic,
    PromptExecution,
    PromptRequest,
    PromptRevision,
    ProviderRegistry,
)
from generation_studio.models import (
    Base,
    Project,
    PromptGenerationJobRecord,
    PromptRevisionRecord,
    Workspace,
)
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool
from sqlalchemy.schema import CreateSchema, DropSchema

ENV_NAME = "LLM_DIAGNOSTICS_TEST_DATABASE_URL"
_LLM_TABLES = (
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

WORKSPACE_ID = "wsp_73_01_diag_pg01"
PROJECT_ID = "prj_73_01_diag_pg01"
PRINCIPAL_ID = "prn_73_01_diag_pg01"


class _ProjectedFake(FakeLLMProvider):
    """実providerを呼ばず、adapter最終設定の投影だけを再現する。"""

    @classmethod
    def _payload(cls, _request: PromptRequest, _compiled: object) -> dict[str, object]:
        return {
            "reasoning_effort": "low",
            "temperature": 0.0,
            "top_p": 0.95,
            "api_key": "must-not-persist",
            "endpoint": "https://provider.invalid/private",
        }


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id="ses_73_01_diag_pg01",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.OWNER,
    )


@pytest.fixture
async def llm_diagnostics_db() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    url = os.environ.get(ENV_NAME)
    if not url:
        pytest.skip(f"{ENV_NAME}の明示設定がないため実DB検証をskip")
    if not url.startswith("postgresql+asyncpg://"):
        pytest.fail(f"{ENV_NAME}はPostgreSQL+asyncpg URLが必要です")

    schema = "llm_diag_" + uuid.uuid4().hex
    assert re.fullmatch(r"llm_diag_[a-f0-9]{32}", schema)
    settings = {
        "application_name": "73-llm-diagnostics-isolated-test",
        "statement_timeout": "30000",
        "lock_timeout": "5000",
        "search_path": "pg_catalog",
    }
    admin_engine = create_async_engine(
        url,
        poolclass=NullPool,
        hide_parameters=True,
        connect_args={"server_settings": settings},
    )
    engine: AsyncEngine | None = None
    schema_created = False
    try:
        async with admin_engine.begin() as connection:
            await connection.execute(CreateSchema(schema))
        schema_created = True
        engine = create_async_engine(
            url,
            poolclass=NullPool,
            hide_parameters=True,
            connect_args={
                "server_settings": {
                    **settings,
                    "search_path": schema,
                }
            },
            execution_options={"schema_translate_map": {None: schema}},
        )
        async with engine.begin() as connection:
            await connection.run_sync(
                lambda sync: Base.metadata.create_all(
                    sync,
                    tables=[Base.metadata.tables[name] for name in _LLM_TABLES],
                )
            )
            escaped = await connection.scalar(
                text(
                    "SELECT count(*) FROM pg_catalog.pg_constraint c "
                    "JOIN pg_catalog.pg_namespace own_ns ON own_ns.oid=c.connamespace "
                    "JOIN pg_catalog.pg_class target ON target.oid=c.confrelid "
                    "JOIN pg_catalog.pg_namespace target_ns ON target_ns.oid=target.relnamespace "
                    "WHERE c.contype='f' AND own_ns.nspname=:schema "
                    "AND target_ns.nspname<>:schema"
                ),
                {"schema": schema},
            )
            assert escaped == 0
        factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
        yield factory
    finally:
        if engine is not None:
            await engine.dispose()
        try:
            if schema_created:
                async with admin_engine.begin() as connection:
                    await connection.execute(DropSchema(schema, cascade=True))
        finally:
            await admin_engine.dispose()


@pytest.mark.asyncio
async def test_postgres_failure_diagnostic_commits_and_reloads(
    llm_diagnostics_db: async_sessionmaker[AsyncSession],
) -> None:
    scope = _scope()
    async with llm_diagnostics_db() as session:
        session.add(Workspace(id=WORKSPACE_ID, name="isolated LLM diagnostics"))
        await session.flush()
        session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="isolated LLM diagnostics"))
        await session.commit()

    store = PostgresPromptStore(
        llm_diagnostics_db,
        providers=ProviderRegistry(include_fake=True),
    )
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="mock diagnostic persistence",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key="pg-diagnostic-failure-01",
    )
    created = await store.create_job(scope, request)
    failed = created.model_copy(
        update={
            "status": "failed",
            "error_code": "provider_refused",
            "diagnostic": PromptDiagnostic(kind="structured_refusal", http_status=400),
            "updated_at": datetime.now(UTC),
        }
    )
    await store._write(scope, job=failed)

    restarted = PostgresPromptStore(
        llm_diagnostics_db,
        providers=ProviderRegistry(include_fake=True),
    )
    restarted._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    recovered = await restarted.get_job(scope, created.job_id)
    assert recovered.status == "failed"
    assert recovered.error_code == "provider_refused"
    assert recovered.diagnostic is not None
    assert recovered.diagnostic.kind == "structured_refusal"
    assert recovered.diagnostic.http_status == 400

    async with llm_diagnostics_db() as session:
        row = await session.get(PromptGenerationJobRecord, created.job_id)
    assert row is not None
    assert row.output_json == {
        "diagnostic": {"kind": "structured_refusal", "http_status": 400}
    }


@pytest.mark.asyncio
async def test_postgres_success_execution_and_revision_lineage_survive_restart(
    llm_diagnostics_db: async_sessionmaker[AsyncSession],
) -> None:
    """実生成なしでactual設定、編集継承、None canonicalを確認する。"""

    scope = _scope()
    async with llm_diagnostics_db() as session:
        session.add(Workspace(id=WORKSPACE_ID, name="isolated LLM execution"))
        await session.flush()
        session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="isolated LLM execution"))
        await session.commit()

    providers = ProviderRegistry(include_fake=True)
    providers._providers["fake", "fake-v1"] = _ProjectedFake()
    store = PostgresPromptStore(llm_diagnostics_db, providers=providers)
    store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="mock execution history",
        provider_id="fake",
        model_id="fake-v1",
        reasoning_effort="high",
        idempotency_key="pg-execution-success-01",
    )
    created = await store.create_job(scope, request)
    completed = await store.process_job(
        scope,
        created.job_id,
        worker_id="wrk_73_01_exec01",
    )
    expected_execution = PromptExecution(
        actual_provider="fake",
        actual_model="fake-v1",
        effective_settings={
            "reasoning_effort": "low",
            "temperature": 0.0,
            "top_p": 0.95,
        },
    )
    assert completed.status == "succeeded"
    assert completed.execution == expected_execution
    async with llm_diagnostics_db() as session:
        job_row = await session.get(PromptGenerationJobRecord, created.job_id)
    assert job_row is not None
    assert set(job_row.output_json) == {"draft_id", "execution"}
    assert job_row.output_json["execution"] == expected_execution.model_dump(mode="json")
    assert "must-not-persist" not in str(job_row.output_json)
    assert "provider.invalid" not in str(job_row.output_json)

    restarted = PostgresPromptStore(llm_diagnostics_db, providers=providers)
    restarted._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    recovered = await restarted.get_job(scope, created.job_id)
    assert recovered.execution == expected_execution
    draft = await restarted.get_draft(scope, recovered.draft_id)
    current = await restarted.get_revision(scope, draft.current_revision_id)
    assert current.execution == expected_execution
    assert current.canonical_json is not None
    assert "execution" not in current.canonical_json

    edited = await restarted.edit_draft(
        scope,
        draft.draft_id,
        current.output.model_copy(update={"positive": "edited mock output"}),
        idempotency_key="pg-execution-edit-01",
    )
    assert edited.execution == current.execution
    edited_store = PostgresPromptStore(llm_diagnostics_db, providers=providers)
    edited_store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    edited_reloaded = await edited_store.get_revision(scope, edited.revision_id)
    assert edited_reloaded.execution == expected_execution

    # A revision may intentionally have no semantic canonical snapshot.  The
    # reserved execution key must round-trip without turning None into {}.
    none_canonical = PromptRevision(
        revision_id="prv_73_01_diag_nonecanon",
        draft_id=draft.draft_id,
        revision=edited_reloaded.revision + 1,
        parent_revision_id=edited_reloaded.revision_id,
        output=edited_reloaded.output,
        execution=edited_reloaded.execution,
        canonical_json=None,
        provider_id=edited_reloaded.provider_id,
        model_id=edited_reloaded.model_id,
        system_instruction_version=edited_reloaded.system_instruction_version,
        few_shot_version=edited_reloaded.few_shot_version,
        output_format_version=edited_reloaded.output_format_version,
        system_instruction_version_id=edited_reloaded.system_instruction_version_id,
        few_shot_set_version_id=edited_reloaded.few_shot_set_version_id,
        output_format_version_id=edited_reloaded.output_format_version_id,
        asset_checksums=edited_reloaded.asset_checksums,
        input_checksum=edited_reloaded.input_checksum,
        context_refs=edited_reloaded.context_refs,
        edited=True,
    )
    current_draft = await edited_store.get_draft(scope, draft.draft_id)
    none_draft = current_draft.model_copy(
        update={
            "current_revision_id": none_canonical.revision_id,
            "revisions": (*current_draft.revisions, none_canonical),
            "status": "edited",
        }
    )
    await edited_store._write(scope, draft=none_draft, revisions=[none_canonical])

    final_store = PostgresPromptStore(llm_diagnostics_db, providers=providers)
    final_store._emit = lambda *_args, **_kwargs: None  # type: ignore[method-assign]
    final_revision = await final_store.get_revision(scope, none_canonical.revision_id)
    assert final_revision.canonical_json is None
    assert final_revision.execution == expected_execution
    async with llm_diagnostics_db() as session:
        revision_row = await session.get(PromptRevisionRecord, none_canonical.revision_id)
    assert revision_row is not None
    assert revision_row.canonical_json == {
        "execution": expected_execution.model_dump(mode="json")
    }
    assert revision_row.canonical_checksum is None
