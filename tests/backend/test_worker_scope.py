from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from generation_studio.models import (
    Base,
    Principal,
    Project,
    ProjectMembership,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.worker_scope import has_worker_project_membership
from sqlalchemy import CheckConstraint, MetaData, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


@pytest.fixture
async def worker_scope_db() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    metadata = MetaData()
    for name in (
        "principals",
        "workspaces",
        "projects",
        "workspace_memberships",
        "project_memberships",
    ):
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)

    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        yield factory
    finally:
        await engine.dispose()


async def _seed_worker_scope(factory: async_sessionmaker[AsyncSession]) -> None:
    async with factory() as session:
        session.add_all(
            [
                Principal(
                    id="prn_worker_scope",
                    principal_type="service",
                    display_name="worker scope test",
                    disabled=False,
                ),
                Workspace(id="wsp_worker_scope", name="worker scope test"),
                Workspace(id="wsp_other_scope", name="other workspace"),
                Project(
                    id="prj_worker_scope",
                    workspace_id="wsp_worker_scope",
                    name="worker target",
                    archived=False,
                ),
                Project(
                    id="prj_archived_scope",
                    workspace_id="wsp_worker_scope",
                    name="archived target",
                    archived=True,
                ),
                Project(
                    id="prj_other_scope",
                    workspace_id="wsp_other_scope",
                    name="other workspace target",
                    archived=False,
                ),
                WorkspaceMembership(
                    principal_id="prn_worker_scope",
                    workspace_id="wsp_worker_scope",
                    role="worker",
                ),
                WorkspaceMembership(
                    principal_id="prn_worker_scope",
                    workspace_id="wsp_other_scope",
                    role="worker",
                ),
                ProjectMembership(
                    principal_id="prn_worker_scope",
                    workspace_id="wsp_worker_scope",
                    project_id="prj_worker_scope",
                    role="worker",
                ),
                ProjectMembership(
                    principal_id="prn_worker_scope",
                    workspace_id="wsp_worker_scope",
                    project_id="prj_archived_scope",
                    role="worker",
                ),
                ProjectMembership(
                    principal_id="prn_worker_scope",
                    workspace_id="wsp_other_scope",
                    project_id="prj_other_scope",
                    role="worker",
                ),
            ]
        )
        await session.commit()


@pytest.mark.asyncio
async def test_worker_project_membership_query_accepts_live_service_worker_scope(
    worker_scope_db: async_sessionmaker[AsyncSession],
) -> None:
    await _seed_worker_scope(worker_scope_db)
    async with worker_scope_db() as session:
        assert await has_worker_project_membership(
            session,
            principal_id="prn_worker_scope",
            workspace_id="wsp_worker_scope",
            project_id="prj_worker_scope",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mutation", "project_id"),
    [
        ("workspace_viewer", "prj_worker_scope"),
        ("project_viewer", "prj_worker_scope"),
        ("project_editor", "prj_worker_scope"),
        ("other_workspace", "prj_other_scope"),
        ("archived", "prj_archived_scope"),
        ("human", "prj_worker_scope"),
        ("disabled", "prj_worker_scope"),
    ],
)
async def test_worker_project_membership_query_rejects_out_of_scope_rows(
    worker_scope_db: async_sessionmaker[AsyncSession],
    mutation: str,
    project_id: str,
) -> None:
    await _seed_worker_scope(worker_scope_db)
    async with worker_scope_db() as session:
        if mutation == "workspace_viewer":
            await session.execute(
                update(WorkspaceMembership)
                .where(
                    WorkspaceMembership.principal_id == "prn_worker_scope",
                    WorkspaceMembership.workspace_id == "wsp_worker_scope",
                )
                .values(role="viewer")
            )
        elif mutation in {"project_viewer", "project_editor"}:
            await session.execute(
                update(ProjectMembership)
                .where(
                    ProjectMembership.principal_id == "prn_worker_scope",
                    ProjectMembership.workspace_id == "wsp_worker_scope",
                    ProjectMembership.project_id == "prj_worker_scope",
                )
                .values(role="viewer" if mutation == "project_viewer" else "editor")
            )
        elif mutation == "human":
            await session.execute(
                update(Principal)
                .where(Principal.id == "prn_worker_scope")
                .values(principal_type="human")
            )
        elif mutation == "disabled":
            await session.execute(
                update(Principal)
                .where(Principal.id == "prn_worker_scope")
                .values(disabled=True)
            )
        await session.commit()
        if mutation == "other_workspace":
            assert await has_worker_project_membership(
                session,
                principal_id="prn_worker_scope",
                workspace_id="wsp_other_scope",
                project_id="prj_other_scope",
            )
        assert not await has_worker_project_membership(
            session,
            principal_id="prn_worker_scope",
            workspace_id="wsp_worker_scope",
            project_id=project_id,
        )
