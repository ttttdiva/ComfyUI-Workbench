from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, event, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from generation_studio.auth_lifecycle import InvalidRefreshToken, ScopeMembership
from generation_studio.auth_postgres import AuthPostgresRepository
from generation_studio.domain import MembershipRole
from generation_studio.models import (
    Base,
    Principal,
    RefreshTokenFamily,
    RefreshTokenRecord,
    Session,
    Workspace,
)
from generation_studio.security import TokenService


_AUTH_TABLES = (
    "principals",
    "workspaces",
    "projects",
    "refresh_token_families",
    "sessions",
    "refresh_token_records",
)


def _sqlite_auth_metadata() -> MetaData:
    """Copy only auth dependencies, omitting PostgreSQL-only CHECK syntax."""

    metadata = MetaData()
    for name in _AUTH_TABLES:
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def auth_sql_order_db() -> AsyncIterator[tuple[async_sessionmaker[AsyncSession], list[str]]]:
    """Run the repository against a real SQLAlchemy engine and capture INSERTs."""

    engine: AsyncEngine = create_async_engine("sqlite+aiosqlite:///:memory:")
    statements: list[str] = []

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def _capture_insert(
        _connection: Any,
        _cursor: Any,
        statement: str,
        _parameters: Any,
        _context: Any,
        _executemany: bool,
    ) -> None:
        if statement.lstrip().upper().startswith("INSERT INTO"):
            statements.append(statement)

    async with engine.begin() as connection:
        await connection.run_sync(_sqlite_auth_metadata().create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        yield factory, statements
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_issue_flushes_session_before_refresh_fk_insert(
    auth_sql_order_db: tuple[async_sessionmaker[AsyncSession], list[str]],
) -> None:
    factory, statements = auth_sql_order_db
    principal_id = "prn_auth_sql_order_01"
    workspace_id = "wsp_auth_sql_order_01"

    async with factory() as session:
        session.add_all(
            [
                Principal(id=principal_id, display_name="Auth SQL order"),
                Workspace(id=workspace_id, name="Auth SQL order"),
            ]
        )
        await session.commit()
    statements.clear()

    membership = ScopeMembership(
        principal_id,
        workspace_id,
        None,
        MembershipRole.OWNER,
        policy_version=1,
    )
    async with factory() as session:
        repository = AuthPostgresRepository(
            session,
            TokenService("auth-sql-order-test-pepper"),
            membership_resolver=lambda *_args: membership,
        )
        issued = await repository.issue(principal_id, workspace_id)
        await session.commit()

    inserted_tables = [
        statement.split("INSERT INTO", 1)[1].lstrip().split(None, 1)[0].strip('"')
        for statement in statements
    ]
    assert inserted_tables.index("refresh_token_families") < inserted_tables.index("sessions")
    assert inserted_tables.index("sessions") < inserted_tables.index("refresh_token_records")

    async with factory() as session:
        assert await session.get(Session, issued.session_id) is not None
        assert (
            await session.scalar(
                select(RefreshTokenRecord).where(
                    RefreshTokenRecord.session_id == issued.session_id
                )
            )
            is not None
        )


@pytest.mark.asyncio
async def test_signout_by_consumed_refresh_row_revokes_family_without_rotation(
    auth_sql_order_db: tuple[async_sessionmaker[AsyncSession], list[str]],
) -> None:
    factory, _statements = auth_sql_order_db
    principal_id = "prn_auth_signout_sql_01"
    workspace_id = "wsp_auth_signout_sql_01"
    async with factory() as session:
        session.add_all(
            [
                Principal(id=principal_id, display_name="Auth sign-out"),
                Workspace(id=workspace_id, name="Auth sign-out"),
            ]
        )
        await session.commit()

    membership = ScopeMembership(
        principal_id,
        workspace_id,
        None,
        MembershipRole.OWNER,
        policy_version=1,
    )
    async with factory() as session:
        repository = AuthPostgresRepository(
            session,
            TokenService("auth-signout-sql-test-pepper"),
            membership_resolver=lambda *_args: membership,
        )
        issued = await repository.issue(principal_id, workspace_id)
        await session.commit()
        rotated = await repository.refresh(issued.refresh_token)
        await session.commit()

        # The old refresh row was consumed by rotation, but remains the
        # authoritative family lookup key for dedicated sign-out.
        assert await repository.revoke_family_by_refresh_token(issued.refresh_token, reason="user_sign_out") is True
        assert await repository.revoke_family_by_refresh_token(issued.refresh_token, reason="user_sign_out") is False
        await session.commit()

    async with factory() as session:
        family = await session.get(RefreshTokenFamily, issued.family_id)
        assert family is not None and family.revoked_at is not None
        records = list((await session.execute(select(RefreshTokenRecord).where(RefreshTokenRecord.refresh_family_id == issued.family_id))).scalars())
        assert records and all(record.revoked_at is not None for record in records)
        # The rotated credential is no longer usable after family revoke.
        async with factory() as verify_session:
            verify_repository = AuthPostgresRepository(
                verify_session,
                TokenService("auth-signout-sql-test-pepper"),
                membership_resolver=lambda *_args: membership,
            )
            with pytest.raises(InvalidRefreshToken):
                await verify_repository.refresh(rotated.refresh_token)
