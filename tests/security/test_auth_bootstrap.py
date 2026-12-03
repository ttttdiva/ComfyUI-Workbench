from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from generation_studio.auth_bootstrap import (
    BootstrapAuthenticator,
    BootstrapConfigurationError,
    BootstrapProvisionConfig,
    provision_auth_state,
)
from generation_studio.models import (
    Base,
    Principal,
    ProjectMembership,
    RefreshTokenRecord,
    Session,
    WorkspaceMembership,
)
from generation_studio.security import AuthenticationError


_TABLES = (
    "principals",
    "workspaces",
    "projects",
    "workspace_memberships",
    "project_memberships",
    "refresh_token_families",
    "sessions",
    "refresh_token_records",
)


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in _TABLES:
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def auth_db() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine: AsyncEngine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(_sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        yield factory
    finally:
        await engine.dispose()


def _config() -> BootstrapProvisionConfig:
    return BootstrapProvisionConfig(
        database_url="postgresql+asyncpg://studio@127.0.0.1/studio",
        token_pepper="bootstrap-test-pepper",
        principal_id="prn_bootstrap_owner_01",
        workspace_id="wsp_bootstrap_workspace_01",
        project_id="prj_bootstrap_project_01",
        worker_principal_id="prn_bootstrap_worker_01",
        worker_session_id="ses_bootstrap_worker_01",
    )


def test_bootstrap_authenticator_is_explicit_and_redacts_credentials() -> None:
    token = "bst_" + "A" * 24
    auth = BootstrapAuthenticator.from_env(
        {
            "GENERATION_STUDIO_BOOTSTRAP_TOKEN": token,
            "GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID": "prn_bootstrap_owner_01",
        }
    )
    assert auth is not None
    assert auth(token) == "prn_bootstrap_owner_01"
    assert token not in repr(auth)
    with pytest.raises(AuthenticationError):
        auth("bst_" + "B" * 24)
    assert BootstrapAuthenticator.from_env({}) is None


def test_bootstrap_configuration_fails_closed_without_guessing_principal() -> None:
    with pytest.raises(BootstrapConfigurationError):
        BootstrapAuthenticator.from_env(
            {
                "GENERATION_STUDIO_BOOTSTRAP_TOKEN": "bst_" + "A" * 24,
            }
        )


@pytest.mark.asyncio
async def test_provision_is_idempotent_and_stores_worker_credential_hash_only(
    auth_db: async_sessionmaker[AsyncSession],
) -> None:
    config = _config()
    first = await provision_auth_state(auth_db, config)
    second = await provision_auth_state(auth_db, config)
    assert first == second

    async with auth_db() as session:
        principals = (await session.scalars(select(Principal))).all()
        memberships = (await session.scalars(select(WorkspaceMembership))).all()
        project_memberships = (await session.scalars(select(ProjectMembership))).all()
        worker_session = await session.get(Session, config.worker_session_id)
        refresh = (await session.scalars(select(RefreshTokenRecord))).all()
    assert {row.id for row in principals} == {config.principal_id, config.worker_principal_id}
    assert {row.role for row in memberships} == {"owner", "worker"}
    assert {row.role for row in project_memberships} == {"owner", "worker"}
    assert worker_session is not None
    assert worker_session.access_token_hash.startswith(("0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "a", "b", "c", "d", "e", "f"))
    assert len(worker_session.access_token_hash) == 64
    assert len(refresh) == 1


@pytest.mark.asyncio
async def test_provision_rejects_existing_worker_scope_mismatch(
    auth_db: async_sessionmaker[AsyncSession],
) -> None:
    config = _config()
    await provision_auth_state(auth_db, config)
    bad = BootstrapProvisionConfig(**{**config.__dict__, "project_id": "prj_bootstrap_project_02"})
    with pytest.raises(BootstrapConfigurationError):
        await provision_auth_state(auth_db, bad)
