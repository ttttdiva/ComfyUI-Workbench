"""MOSS seedのproject lockとprincipal跨ぎ再利用を検証する。"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.models import (
    Base,
    Principal,
    Project,
    WorkflowCapability,
    WorkflowDefinition,
    WorkflowVersion,
    Workspace,
)
from generation_studio.moss_image_profiles import MOSS_IMAGE_DMD_PROFILE
from generation_studio.moss_image_workflows import builtin_moss_image_workflow_definition
from generation_studio.workflow import PostgresWorkflowRegistry
from sqlalchemy import CheckConstraint, MetaData, func, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.ext.compiler import compiles


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_moss_seed(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


_TABLES = (
    "principals",
    "workspaces",
    "projects",
    "workflow_definitions",
    "workflow_versions",
    "workflow_capabilities",
    "idempotency_keys",
)

WORKSPACE_ID = "wsp_moss_seed_workspace"
PROJECT_ID = "prj_moss_seed_project"
OWNER_ID = "prn_moss_seed_owner"
OTHER_OWNER_ID = "prn_moss_seed_other"


def _scope(principal_id: str) -> ScopeContext:
    return ScopeContext(
        principal_id=principal_id,
        session_id="ses_moss_seed_session",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.OWNER,
    )


def _metadata() -> MetaData:
    metadata = MetaData()
    for name in _TABLES:
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


def test_moss_project_lock_compiles_as_no_key_update_before_child_locks() -> None:
    statement = PostgresWorkflowRegistry._moss_project_lock_query(_scope(OWNER_ID))
    sql = str(statement.compile(dialect=postgresql.dialect()))

    assert "FROM projects" in sql
    assert "FOR NO KEY UPDATE" in sql
    assert "FOR UPDATE" not in sql


@pytest.fixture
async def moss_seed_db(tmp_path) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'moss-seed.db'}"
    )
    async with engine.begin() as connection:
        await connection.run_sync(_metadata().create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        session.add_all(
            [
                Principal(id=OWNER_ID, display_name="MOSS seed owner"),
                Principal(id=OTHER_OWNER_ID, display_name="MOSS seed second owner"),
                Workspace(id=WORKSPACE_ID, name="MOSS seed workspace"),
                Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="MOSS seed project"),
            ]
        )
        await session.commit()
    try:
        yield factory
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgres_moss_seed_reuses_exact_version_across_principals(
    moss_seed_db: async_sessionmaker[AsyncSession],
) -> None:
    registry = PostgresWorkflowRegistry(moss_seed_db)
    payload = builtin_moss_image_workflow_definition().model_dump(mode="json")

    first = await registry.create_definition(
        _scope(OWNER_ID),
        payload,
        idempotency_key="builtin-image-moss-image-v1",
    )
    assert first["verification"] == "unverified"
    assert first["active"] is False
    assert first["immutable"] is True

    async with moss_seed_db() as session:
        version = await session.scalar(
            select(WorkflowVersion).where(WorkflowVersion.id == first["workflow_version_id"])
        )
        definition = await session.scalar(
            select(WorkflowDefinition).where(WorkflowDefinition.id == first["workflow_definition_id"])
        )
        assert version is not None
        assert definition is not None
        definition.active_version_id = version.id
        session.add(
            WorkflowCapability(
                id=opaque_id("wfc"),
                workflow_version_id=version.id,
                capability="runtime_smoke",
                available=True,
                evidence_json={"status": "verified"},
            )
        )
        await session.commit()

    replay = await registry.create_definition(
        _scope(OTHER_OWNER_ID),
        payload,
        idempotency_key="builtin-image-moss-image-v1",
    )
    assert replay["workflow_definition_id"] == first["workflow_definition_id"]
    assert replay["workflow_version_id"] == first["workflow_version_id"]
    assert replay["verification"] == "verified"
    assert replay["active"] is True
    assert replay["immutable"] is True

    async with moss_seed_db() as session:
        assert await session.scalar(select(func.count()).select_from(WorkflowDefinition)) == 1
        assert await session.scalar(select(func.count()).select_from(WorkflowVersion)) == 1


@pytest.mark.asyncio
async def test_postgres_moss_dmd_seed_reuses_exact_version_and_does_not_reuse_base(
    moss_seed_db: async_sessionmaker[AsyncSession],
) -> None:
    registry = PostgresWorkflowRegistry(moss_seed_db)
    payload = builtin_moss_image_workflow_definition(MOSS_IMAGE_DMD_PROFILE).model_dump(mode="json")
    key = "builtin-image-moss-image-v1-dmd-8"

    first = await registry.create_definition(_scope(OWNER_ID), payload, idempotency_key=key)
    assert first["verification"] == "unverified"
    assert first["active"] is False

    async with moss_seed_db() as session:
        version = await session.scalar(
            select(WorkflowVersion).where(WorkflowVersion.id == first["workflow_version_id"])
        )
        definition = await session.scalar(
            select(WorkflowDefinition).where(WorkflowDefinition.id == first["workflow_definition_id"])
        )
        assert version is not None and definition is not None
        definition.active_version_id = version.id
        session.add(
            WorkflowCapability(
                id=opaque_id("wfc"),
                workflow_version_id=version.id,
                capability="runtime_smoke",
                available=True,
                evidence_json={"status": "verified"},
            )
        )
        await session.commit()

    replay = await registry.create_definition(_scope(OTHER_OWNER_ID), payload, idempotency_key=key)
    assert replay["workflow_definition_id"] == first["workflow_definition_id"]
    assert replay["workflow_version_id"] == first["workflow_version_id"]
    assert replay["verification"] == "verified"
    assert replay["active"] is True

    base_payload = builtin_moss_image_workflow_definition().model_dump(mode="json")
    base = await registry.create_definition(
        _scope(OWNER_ID),
        base_payload,
        idempotency_key="builtin-image-moss-image-v1",
    )
    assert base["workflow_version_id"] != first["workflow_version_id"]
    async with moss_seed_db() as session:
        assert await session.scalar(select(func.count()).select_from(WorkflowDefinition)) == 2
        assert await session.scalar(select(func.count()).select_from(WorkflowVersion)) == 2


@pytest.mark.asyncio
async def test_non_moss_workflow_key_does_not_take_moss_project_lock(
    moss_seed_db: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = PostgresWorkflowRegistry(moss_seed_db)
    calls: list[str] = []

    def forbidden_lock(scope: ScopeContext) -> Any:
        calls.append(scope.project_id or "")
        raise AssertionError("non-MOSS workflow registration must not take the MOSS project lock")

    monkeypatch.setattr(
        PostgresWorkflowRegistry,
        "_moss_project_lock_query",
        staticmethod(forbidden_lock),
    )
    payload = builtin_moss_image_workflow_definition(MOSS_IMAGE_DMD_PROFILE).model_dump(mode="json")
    result = await registry.create_definition(
        _scope(OWNER_ID),
        payload,
        idempotency_key="builtin-image-moss-image-v1-dmd-8-extra",
    )
    assert result["verification"] == "unverified"
    assert calls == []
