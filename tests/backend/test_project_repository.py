from __future__ import annotations

import asyncio
import hashlib
import os
from collections.abc import AsyncIterator
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, delete, event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from generation_studio.domain import (
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    opaque_id,
)
from generation_studio.models import (
    Asset,
    Base,
    Principal,
    Project,
    ProjectMembership,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.repository import PostgresRunRepository


@pytest.fixture
async def project_repository_db() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    metadata = MetaData()
    for name in (
        "principals",
        "workspaces",
        "projects",
        "workspace_memberships",
        "project_memberships",
        "project_create_idempotency",
    ):
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
        dbapi_connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        yield factory
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_project_create_is_workspace_admin_scoped_and_durable_idempotent(
    project_repository_db: async_sessionmaker[AsyncSession],
) -> None:
    principal_id, workspace_id, current_project_id = opaque_id("prn"), opaque_id("wsp"), opaque_id("prj")
    scope = ScopeContext(
        principal_id=principal_id,
        session_id=opaque_id("ses"),
        workspace_id=workspace_id,
        project_id=current_project_id,
        # Project role is intentionally narrower than workspace role.
        role=MembershipRole.EDITOR,
    )
    async with project_repository_db() as session:
        session.add_all([Principal(id=principal_id, display_name="project test"), Workspace(id=workspace_id, name="workspace")])
        await session.flush()
        session.add(WorkspaceMembership(principal_id=principal_id, workspace_id=workspace_id, role=MembershipRole.ADMIN.value))
        await session.flush()
        session.add(Project(id=current_project_id, workspace_id=workspace_id, name="current"))
        await session.flush()
        session.add(ProjectMembership(principal_id=principal_id, workspace_id=workspace_id, project_id=current_project_id, role=MembershipRole.EDITOR.value))
        await session.commit()

    async with project_repository_db() as session:
        repository = PostgresRunRepository(session)
        first = await repository.create_project(scope, workspace_id, "new project", idempotency_key="project-create-test-001")
        replay = await repository.create_project(scope, workspace_id, "new project", idempotency_key="project-create-test-001")
        assert replay["project_id"] == first["project_id"]
        with pytest.raises(IdempotencyConflict):
            await repository.create_project(scope, workspace_id, "renamed", idempotency_key="project-create-test-001")
        await session.commit()

    async with project_repository_db() as session:
        projects = await PostgresRunRepository(session).list_projects(scope)
        assert {row["project_id"] for row in projects} == {current_project_id, first["project_id"]}
        membership = await session.scalar(
            select(WorkspaceMembership).where(
                WorkspaceMembership.principal_id == principal_id,
                WorkspaceMembership.workspace_id == workspace_id,
            )
        )
        assert membership is not None
        membership.role = MembershipRole.VIEWER.value
        await session.commit()

    async with project_repository_db() as session:
        with pytest.raises(ScopeViolation):
            await PostgresRunRepository(session).create_project(
                scope,
                workspace_id,
                "denied",
                idempotency_key="project-create-test-002",
            )
        await session.rollback()


async def _real_writable_scope(factory: async_sessionmaker[AsyncSession]) -> ScopeContext | None:
    """Resolve an existing writable project for the dedicated PostgreSQL gate."""

    async with factory() as session:
        membership = await session.scalar(
            select(ProjectMembership)
            .join(
                Project,
                (Project.workspace_id == ProjectMembership.workspace_id)
                & (Project.id == ProjectMembership.project_id),
            )
            .where(
                Project.archived.is_(False),
                ProjectMembership.role.in_(
                    (
                        MembershipRole.OWNER.value,
                        MembershipRole.ADMIN.value,
                        MembershipRole.EDITOR.value,
                    )
                ),
            )
            .order_by(ProjectMembership.created_at)
        )
    if membership is None:
        return None
    return ScopeContext(
        principal_id=str(membership.principal_id),
        session_id=opaque_id("ses"),
        workspace_id=str(membership.workspace_id),
        project_id=str(membership.project_id),
        role=MembershipRole(str(membership.role)),
    )


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_real_postgres_create_asset_backfills_only_missing_dimensions_and_replays_race_winner() -> None:
    """Exercise scoped Asset deduplication against the migrated PostgreSQL schema.

    The first half checks the ordinary existing-row path: only a missing width
    is filled, an existing height is preserved, and all CAS identity fields
    remain those of the first row.  The second half gates the losing INSERT
    until the winner commits, forcing PostgreSQL's unique-check race through
    the savepoint/IntegrityError recovery path.
    """

    class _FlushGateSession:
        """Pause one real session immediately before its competing INSERT."""

        def __init__(
            self,
            session: AsyncSession,
            started: asyncio.Event,
            release: asyncio.Event,
        ) -> None:
            self._session = session
            self._started = started
            self._release = release

        def __getattr__(self, name: str) -> Any:
            return getattr(self._session, name)

        async def flush(self, *args: Any, **kwargs: Any) -> None:
            self._started.set()
            await self._release.wait()
            await self._session.flush(*args, **kwargs)

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope: ScopeContext | None = None
    checksums: list[str] = []
    try:
        scope = await _real_writable_scope(factory)
        if scope is None:
            pytest.skip("dedicated PostgreSQL database has no writable project membership")

        first_checksum = hashlib.sha256(opaque_id("chk").encode("utf-8")).hexdigest()
        checksums.append(first_checksum)
        first_id = opaque_id("ast")
        original = {
            "asset_id": first_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": first_checksum,
            "mime_type": "image/png",
            "byte_size": 123,
            "width": None,
            "height": 64,
            "storage_key": f"test/{first_id}/original.png",
            "source": "postgres-dimension-test",
            "metadata": {"origin": "first"},
            "provenance": {"origin": "first"},
        }
        backfill = {
            **original,
            "asset_id": opaque_id("ast"),
            "mime_type": "image/webp",
            "byte_size": 999,
            "width": 832,
            "height": 1216,
            "storage_key": "test/competing/webp",
            "source": "competing-writer",
            "metadata": {"origin": "second"},
            "provenance": {"origin": "second"},
        }
        preserve_nonnull = {
            **backfill,
            "asset_id": opaque_id("ast"),
            "width": 2048,
            "height": 2048,
            "storage_key": "test/third-writer/content",
        }

        async with factory() as session:
            repository = PostgresRunRepository(session)
            assert await repository.create_asset(scope, original) == first_id
            await session.commit()

        async with factory() as session:
            repository = PostgresRunRepository(session)
            assert await repository.create_asset(scope, backfill) == first_id
            await session.commit()

        async with factory() as session:
            repository = PostgresRunRepository(session)
            assert await repository.create_asset(scope, preserve_nonnull) == first_id
            await session.commit()

        async with factory() as session:
            row = await session.scalar(
                select(Asset).where(
                    Asset.id == first_id,
                    Asset.workspace_id == scope.workspace_id,
                    Asset.project_id == scope.project_id,
                )
            )
            assert row is not None
            assert row.checksum == first_checksum
            assert row.mime_type == original["mime_type"]
            assert row.byte_size == original["byte_size"]
            assert row.storage_key == original["storage_key"]
            assert row.source == original["source"]
            assert row.metadata_json == original["metadata"]
            assert row.provenance_json == original["provenance"]
            assert row.width == backfill["width"]
            # A non-NULL dimension is never overwritten by a retry.
            assert row.height == original["height"]

        race_checksum = hashlib.sha256(opaque_id("chk").encode("utf-8")).hexdigest()
        checksums.append(race_checksum)
        race_winner_id = opaque_id("ast")
        race_winner = {
            "asset_id": race_winner_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": race_checksum,
            "mime_type": "image/png",
            "byte_size": 17,
            "width": None,
            "height": None,
            "storage_key": f"test/{race_winner_id}/winner.png",
            "source": "race-winner",
            "metadata": {"winner": True},
            "provenance": {"winner": "exact"},
        }
        race_loser = {
            **race_winner,
            "asset_id": opaque_id("ast"),
            "mime_type": "image/jpeg",
            "byte_size": 777,
            "width": 640,
            "height": 480,
            "storage_key": "test/race-loser/content",
            "source": "race-loser",
            "metadata": {"winner": False},
            "provenance": {"winner": "parsed"},
        }
        started = asyncio.Event()
        release = asyncio.Event()
        race_task: asyncio.Task[str] | None = None
        async with factory() as winner_session, factory() as loser_session:
            assert await PostgresRunRepository(winner_session).create_asset(scope, race_winner) == race_winner_id
            gated = _FlushGateSession(loser_session, started, release)
            race_task = asyncio.create_task(PostgresRunRepository(gated).create_asset(scope, race_loser))
            try:
                await asyncio.wait_for(started.wait(), timeout=10)
                await winner_session.commit()
                release.set()
                assert await asyncio.wait_for(race_task, timeout=10) == race_winner_id
                await loser_session.commit()
            finally:
                release.set()
                if race_task is not None and not race_task.done():
                    race_task.cancel()
                    await asyncio.gather(race_task, return_exceptions=True)

        async with factory() as session:
            row = await session.scalar(
                select(Asset).where(
                    Asset.id == race_winner_id,
                    Asset.workspace_id == scope.workspace_id,
                    Asset.project_id == scope.project_id,
                )
            )
            assert row is not None
            assert row.checksum == race_checksum
            assert row.mime_type == race_winner["mime_type"]
            assert row.byte_size == race_winner["byte_size"]
            assert row.storage_key == race_winner["storage_key"]
            assert row.source == race_winner["source"]
            assert row.metadata_json == race_winner["metadata"]
            assert row.provenance_json == race_winner["provenance"]
            assert row.width == race_loser["width"]
            assert row.height == race_loser["height"]
    finally:
        if scope is not None and checksums:
            async with factory() as session:
                await session.execute(
                    delete(Asset).where(
                        Asset.workspace_id == scope.workspace_id,
                        Asset.project_id == scope.project_id,
                        Asset.checksum.in_(checksums),
                    )
                )
                await session.commit()
        await engine.dispose()
