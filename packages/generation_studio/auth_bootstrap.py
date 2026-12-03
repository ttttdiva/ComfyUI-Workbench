"""Production bootstrap authentication and durable identity provisioning.

The browser's first credential is a setup-owned ``bst_`` value.  It is read
from the process environment (or the runtime environment file loaded by the
launcher), compared in memory, and never written to PostgreSQL, audit rows,
logs, or a generated response other than the one-time session issue response.
The database stores only the durable identities and the hash-only worker
session required by the worker boundary.

The module deliberately keeps the setup contract small and explicit:

``GENERATION_STUDIO_BOOTSTRAP_TOKEN``
    One owner bootstrap credential.  ``..._OWNER_TOKEN`` is accepted as an
    equivalent spelling.  The value must match the ``bst_`` wire format.
``GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID`` (or ``GENERATION_STUDIO_PRINCIPAL_ID``)
    Stable owner principal ID.
``GENERATION_STUDIO_WORKSPACE_ID`` / ``GENERATION_STUDIO_PROJECT_ID``
    Stable initial workspace and project IDs.  Worker-specific aliases are
    accepted for compatibility with the worker entrypoint.
``GENERATION_STUDIO_WORKER_PRINCIPAL_ID`` / ``..._SESSION_ID``
    Stable service principal and session IDs.  The session row is provisioned
    with random hash-only credentials; the plaintext values are discarded
    because the worker authorizes through its server-owned scope IDs.

``provision_auth_state`` is intentionally separate from ``create_app``.  A
launcher runs the idempotent provision command after Alembic migrations and
before starting API/worker processes.  API import therefore remains safe when
configuration is incomplete while the normal production path still wires the
real authenticator whenever the token contract is present.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
import json
import os
import re
import secrets
from typing import Mapping, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .auth_lifecycle import AuthLifecycleError
from .database import create_engine, create_session_factory
from .domain import MembershipRole, opaque_id
from .models import (
    Principal,
    Project,
    ProjectMembership,
    RefreshTokenFamily,
    RefreshTokenRecord,
    Session as StudioSession,
    Workspace,
    WorkspaceMembership,
)
from .security import AuthenticationError, TokenService


_OPAQUE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{8,160}$")
_WORKER_ID_RE = re.compile(r"^wrk_[A-Za-z0-9_-]{8,60}$")
_BOOTSTRAP_TOKEN_RE = re.compile(r"^bst_[A-Za-z0-9_-]{16,256}$")


class BootstrapConfigurationError(AuthLifecycleError):
    """The setup contract is absent, malformed, or internally inconsistent."""


def _env(name: str) -> str | None:
    value = os.environ.get(name)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _first_env(*names: str) -> str | None:
    for name in names:
        value = _env(name)
        if value is not None:
            return value
    return None


def _opaque(value: str | None, prefix: str, name: str) -> str:
    if value is None or _OPAQUE_ID_RE.fullmatch(value) is None or not value.startswith(f"{prefix}_"):
        raise BootstrapConfigurationError(f"{name} is not a valid opaque Studio identifier")
    if any(char in value for char in "\r\n\x00"):
        raise BootstrapConfigurationError(f"{name} contains an unsafe character")
    return value


def _bootstrap_token(value: str | None, name: str) -> str:
    if value is None or _BOOTSTRAP_TOKEN_RE.fullmatch(value) is None:
        raise BootstrapConfigurationError(f"{name} is not a valid bootstrap credential")
    return value


@dataclass(frozen=True)
class BootstrapAuthenticator:
    """Constant-time in-memory mapping from bootstrap credentials to principals.

    Raw bootstrap values intentionally remain private to this process.  The
    custom representation prevents accidental ``repr``/logging disclosure in
    launcher diagnostics or test failures.
    """

    _credentials: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not self._credentials:
            raise BootstrapConfigurationError("at least one bootstrap credential is required")
        seen: set[str] = set()
        for token, principal_id in self._credentials:
            _bootstrap_token(token, "bootstrap token")
            _opaque(principal_id, "prn", "bootstrap principal")
            if token in seen:
                raise BootstrapConfigurationError("duplicate bootstrap credential")
            seen.add(token)

    def __repr__(self) -> str:  # pragma: no cover - defensive redaction
        return f"{type(self).__name__}(configured={len(self._credentials)})"

    def __call__(self, value: str) -> str:
        if not isinstance(value, str) or _BOOTSTRAP_TOKEN_RE.fullmatch(value) is None:
            raise AuthenticationError("invalid bootstrap credential")
        # Do not use a dictionary lookup: a constant-time comparison keeps the
        # credential boundary uniform and avoids retaining a token-indexed
        # public object that callers might accidentally inspect.
        principal_id: str | None = None
        for configured, candidate in self._credentials:
            if secrets.compare_digest(configured, value):
                principal_id = candidate
                break
        if principal_id is None:
            raise AuthenticationError("invalid bootstrap credential")
        return principal_id

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "BootstrapAuthenticator | None":
        """Build the production authenticator from launcher-provided env.

        Missing bootstrap values return ``None`` so ``create_app`` can keep its
        fail-closed 503 behavior.  A partially supplied or malformed contract
        raises ``BootstrapConfigurationError``; callers should not guess a
        fallback principal or token.
        """

        env = os.environ if environ is None else environ

        def value(name: str) -> str | None:
            raw = env.get(name)
            if raw is None:
                return None
            raw = str(raw).strip()
            return raw or None

        owner_token = value("GENERATION_STUDIO_BOOTSTRAP_TOKEN") or value("GENERATION_STUDIO_BOOTSTRAP_OWNER_TOKEN")
        owner_principal = value("GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID") or value("GENERATION_STUDIO_BOOTSTRAP_OWNER_PRINCIPAL_ID") or value("GENERATION_STUDIO_PRINCIPAL_ID")
        viewer_token = value("GENERATION_STUDIO_BOOTSTRAP_VIEWER_TOKEN")
        viewer_principal = value("GENERATION_STUDIO_BOOTSTRAP_VIEWER_PRINCIPAL_ID")

        if owner_token is None and viewer_token is None:
            return None

        credentials: list[tuple[str, str]] = []
        if owner_token is not None:
            credentials.append((_bootstrap_token(owner_token, "GENERATION_STUDIO_BOOTSTRAP_TOKEN"), _opaque(owner_principal, "prn", "GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID")))
        elif owner_principal is not None:
            raise BootstrapConfigurationError("owner principal is configured without a bootstrap token")
        if viewer_token is not None:
            credentials.append((_bootstrap_token(viewer_token, "GENERATION_STUDIO_BOOTSTRAP_VIEWER_TOKEN"), _opaque(viewer_principal, "prn", "GENERATION_STUDIO_BOOTSTRAP_VIEWER_PRINCIPAL_ID")))
        elif viewer_principal is not None:
            raise BootstrapConfigurationError("viewer principal is configured without a bootstrap token")
        return cls(tuple(credentials))


# Function spelling used by ``apps.api.main`` and by lightweight launchers.
bootstrap_authenticator_from_env = BootstrapAuthenticator.from_env


@dataclass(frozen=True, repr=False)
class BootstrapProvisionConfig:
    """Validated, non-secret setup values used by durable provisioning."""

    database_url: str
    token_pepper: str
    principal_id: str
    workspace_id: str
    project_id: str
    worker_principal_id: str
    worker_session_id: str
    worker_id: str | None = None
    workspace_name: str = "Generation Studio"
    project_name: str = "Default Project"
    principal_name: str = "Generation Studio Owner"
    worker_name: str = "Generation Studio Worker"

    def __repr__(self) -> str:  # pragma: no cover - defensive redaction
        return (
            "BootstrapProvisionConfig("
            f"database_url=<configured>, principal_id={self.principal_id!r}, "
            f"workspace_id={self.workspace_id!r}, project_id={self.project_id!r}, "
            f"worker_principal_id={self.worker_principal_id!r}, worker_session_id={self.worker_session_id!r}, "
            "token_pepper=<redacted>)"
        )

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "BootstrapProvisionConfig":
        env = os.environ if environ is None else environ

        def required(name: str) -> str:
            value = env.get(name)
            if value is None or not str(value).strip():
                raise BootstrapConfigurationError(f"required setup configuration is missing: {name}")
            return str(value).strip()

        database_url = required("GENERATION_STUDIO_DATABASE_URL")
        if not database_url.startswith("postgresql+asyncpg://"):
            raise BootstrapConfigurationError("GENERATION_STUDIO_DATABASE_URL must use PostgreSQL+asyncpg")
        token_pepper = required("GENERATION_STUDIO_TOKEN_PEPPER")
        # Setup must provide the credential even though it is not persisted by
        # this module.  This catches a launcher that would otherwise provision
        # rows it can never use for a production session.
        bootstrap_token = env.get("GENERATION_STUDIO_BOOTSTRAP_TOKEN") or env.get("GENERATION_STUDIO_BOOTSTRAP_OWNER_TOKEN")
        _bootstrap_token(str(bootstrap_token).strip() if bootstrap_token is not None else None, "GENERATION_STUDIO_BOOTSTRAP_TOKEN")

        principal_id = _opaque(
            env.get("GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID") or env.get("GENERATION_STUDIO_BOOTSTRAP_OWNER_PRINCIPAL_ID") or env.get("GENERATION_STUDIO_PRINCIPAL_ID"),
            "prn",
            "GENERATION_STUDIO_BOOTSTRAP_PRINCIPAL_ID",
        )
        workspace_id = _opaque(
            env.get("GENERATION_STUDIO_WORKSPACE_ID") or env.get("GENERATION_STUDIO_BOOTSTRAP_WORKSPACE_ID") or env.get("GENERATION_STUDIO_WORKER_WORKSPACE_ID"),
            "wsp",
            "GENERATION_STUDIO_WORKSPACE_ID",
        )
        project_id = _opaque(
            env.get("GENERATION_STUDIO_PROJECT_ID") or env.get("GENERATION_STUDIO_BOOTSTRAP_PROJECT_ID") or env.get("GENERATION_STUDIO_WORKER_PROJECT_ID"),
            "prj",
            "GENERATION_STUDIO_PROJECT_ID",
        )
        worker_principal_id = _opaque(env.get("GENERATION_STUDIO_WORKER_PRINCIPAL_ID"), "prn", "GENERATION_STUDIO_WORKER_PRINCIPAL_ID")
        worker_session_id = _opaque(env.get("GENERATION_STUDIO_WORKER_SESSION_ID"), "ses", "GENERATION_STUDIO_WORKER_SESSION_ID")
        worker_id = env.get("GENERATION_STUDIO_WORKER_ID")
        if worker_id is not None and worker_id.strip() and _WORKER_ID_RE.fullmatch(worker_id.strip()) is None:
            raise BootstrapConfigurationError("GENERATION_STUDIO_WORKER_ID is not a valid worker ID")
        return cls(
            database_url=database_url,
            token_pepper=token_pepper,
            principal_id=principal_id,
            workspace_id=workspace_id,
            project_id=project_id,
            worker_principal_id=worker_principal_id,
            worker_session_id=worker_session_id,
            worker_id=worker_id.strip() if worker_id else None,
            workspace_name=(env.get("GENERATION_STUDIO_WORKSPACE_NAME") or "Generation Studio").strip()[:160],
            project_name=(env.get("GENERATION_STUDIO_PROJECT_NAME") or "Default Project").strip()[:160],
            principal_name=(env.get("GENERATION_STUDIO_PRINCIPAL_NAME") or "Generation Studio Owner").strip()[:160],
            worker_name=(env.get("GENERATION_STUDIO_WORKER_NAME") or "Generation Studio Worker").strip()[:160],
        )


@dataclass(frozen=True, repr=False)
class ProvisionedAuthState:
    """Public, secret-free result emitted by the setup command."""

    principal_id: str
    workspace_id: str
    project_id: str
    worker_principal_id: str
    worker_session_id: str

    def __repr__(self) -> str:
        return (
            "ProvisionedAuthState("
            f"principal_id={self.principal_id!r}, workspace_id={self.workspace_id!r}, "
            f"project_id={self.project_id!r}, worker_principal_id={self.worker_principal_id!r}, "
            f"worker_session_id={self.worker_session_id!r})"
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "principal_id": self.principal_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "worker_principal_id": self.worker_principal_id,
            "worker_session_id": self.worker_session_id,
        }


async def _get_or_create_principal(
    session: AsyncSession,
    principal_id: str,
    *,
    principal_type: str,
    display_name: str,
) -> Principal:
    row = await session.get(Principal, principal_id)
    if row is None:
        row = Principal(id=principal_id, principal_type=principal_type, display_name=display_name, disabled=False)
        session.add(row)
        await session.flush()
        return row
    if row.principal_type != principal_type or bool(row.disabled):
        raise BootstrapConfigurationError("existing principal does not match the setup contract")
    return row


async def _get_or_create_workspace(session: AsyncSession, config: BootstrapProvisionConfig) -> Workspace:
    row = await session.get(Workspace, config.workspace_id)
    if row is None:
        row = Workspace(id=config.workspace_id, name=config.workspace_name, policy_version=1)
        session.add(row)
        await session.flush()
    return row


async def _get_or_create_project(session: AsyncSession, config: BootstrapProvisionConfig) -> Project:
    row = await session.get(Project, config.project_id)
    if row is None:
        row = Project(id=config.project_id, workspace_id=config.workspace_id, name=config.project_name, archived=False)
        session.add(row)
        await session.flush()
    elif row.workspace_id != config.workspace_id or bool(row.archived):
        raise BootstrapConfigurationError("existing project does not match the setup contract")
    return row


async def _ensure_membership(
    session: AsyncSession,
    *,
    principal_id: str,
    workspace_id: str,
    project_id: str,
    role: MembershipRole,
    policy_version: int = 1,
) -> None:
    workspace_membership = await session.get(WorkspaceMembership, (principal_id, workspace_id))
    if workspace_membership is None:
        session.add(
            WorkspaceMembership(
                principal_id=principal_id,
                workspace_id=workspace_id,
                role=role.value,
                policy_version=policy_version,
            )
        )
        await session.flush()
    elif workspace_membership.role != role.value:
        raise BootstrapConfigurationError("existing workspace membership has a different role")

    project_membership = await session.get(ProjectMembership, (principal_id, workspace_id, project_id))
    if project_membership is None:
        session.add(
            ProjectMembership(
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                role=role.value,
            )
        )
        await session.flush()
    elif project_membership.role != role.value:
        raise BootstrapConfigurationError("existing project membership has a different role")


async def _ensure_worker_session(
    session: AsyncSession,
    config: BootstrapProvisionConfig,
    token_service: TokenService,
) -> None:
    existing = await session.get(StudioSession, config.worker_session_id)
    if existing is not None:
        if (
            existing.principal_id != config.worker_principal_id
            or existing.workspace_id != config.workspace_id
            or existing.project_id != config.project_id
            or existing.revoked_at is not None
        ):
            raise BootstrapConfigurationError("existing worker session does not match the setup contract")
        family = await session.get(RefreshTokenFamily, existing.refresh_family_id)
        if family is None or family.principal_id != config.worker_principal_id or family.revoked_at is not None:
            raise BootstrapConfigurationError("existing worker session family is invalid")
        refresh = await session.scalar(
            select(RefreshTokenRecord).where(
                RefreshTokenRecord.token_hash == existing.refresh_token_hash,
                RefreshTokenRecord.session_id == existing.id,
                RefreshTokenRecord.refresh_family_id == family.id,
                RefreshTokenRecord.used_at.is_(None),
                RefreshTokenRecord.revoked_at.is_(None),
            )
        )
        if refresh is None:
            raise BootstrapConfigurationError("existing worker session has no active refresh record")
        return

    # TokenService creates opaque plaintext values only in memory.  The
    # ``Session`` and ``RefreshTokenRecord`` rows receive HMAC digests; the
    # worker never receives or logs these credentials.
    issued = token_service.issue(config.worker_principal_id, session_id=config.worker_session_id)
    family_id = opaque_id("rtf")
    family = RefreshTokenFamily(id=family_id, principal_id=config.worker_principal_id, generation=0)
    worker_session = StudioSession(
        id=config.worker_session_id,
        principal_id=config.worker_principal_id,
        refresh_family_id=family_id,
        access_token_hash=issued.access_token_hash,
        refresh_token_hash=issued.refresh_token_hash,
        workspace_id=config.workspace_id,
        project_id=config.project_id,
        access_expires_at=issued.access_expires_at,
        refresh_expires_at=issued.refresh_expires_at,
        expires_at=issued.access_expires_at,
        policy_version=1,
        revoked_at=None,
    )
    refresh = RefreshTokenRecord(
        token_hash=issued.refresh_token_hash,
        session_id=config.worker_session_id,
        refresh_family_id=family_id,
        generation=0,
        expires_at=issued.refresh_expires_at,
        used_at=None,
        revoked_at=None,
    )
    # Explicit flush ordering follows PostgresAuthLifecycle and protects the
    # foreign-key graph on both PostgreSQL and the lightweight SQL test DB.
    session.add(family)
    await session.flush()
    session.add(worker_session)
    await session.flush()
    session.add(refresh)
    await session.flush()


async def provision_auth_state(
    session_factory: async_sessionmaker[AsyncSession],
    config: BootstrapProvisionConfig,
    *,
    token_service: TokenService | None = None,
) -> ProvisionedAuthState:
    """Create the initial identities/memberships/worker session idempotently.

    Existing rows are validated, never replaced.  A mismatch or a disabled
    principal fails closed rather than silently changing ownership.  The
    entire graph is committed in one transaction so a launcher retry cannot
    leave a partially provisioned identity behind.
    """

    service = token_service or TokenService(config.token_pepper)
    async with session_factory() as session:
        async with session.begin():
            await _get_or_create_principal(
                session,
                config.principal_id,
                principal_type="human",
                display_name=config.principal_name,
            )
            await _get_or_create_principal(
                session,
                config.worker_principal_id,
                principal_type="service",
                display_name=config.worker_name,
            )
            await _get_or_create_workspace(session, config)
            await _get_or_create_project(session, config)
            await _ensure_membership(
                session,
                principal_id=config.principal_id,
                workspace_id=config.workspace_id,
                project_id=config.project_id,
                role=MembershipRole.OWNER,
            )
            await _ensure_membership(
                session,
                principal_id=config.worker_principal_id,
                workspace_id=config.workspace_id,
                project_id=config.project_id,
                role=MembershipRole.WORKER,
            )
            await _ensure_worker_session(session, config, service)
    return ProvisionedAuthState(
        principal_id=config.principal_id,
        workspace_id=config.workspace_id,
        project_id=config.project_id,
        worker_principal_id=config.worker_principal_id,
        worker_session_id=config.worker_session_id,
    )


async def provision_auth_state_from_env(
    *,
    config: BootstrapProvisionConfig | None = None,
) -> ProvisionedAuthState:
    setup = config or BootstrapProvisionConfig.from_env()
    engine = create_engine(setup.database_url)
    factory = create_session_factory(engine)
    try:
        return await provision_auth_state(factory, setup)
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    """CLI used by ``setup.bat``/``run.bat`` after Alembic upgrade.

    It prints only stable opaque IDs; no environment value, URL, pepper, or
    bootstrap credential is echoed.
    """

    parser = argparse.ArgumentParser(description="Provision Generation Studio auth identities")
    parser.parse_args(argv)
    result = asyncio.run(provision_auth_state_from_env())
    print(json.dumps(result.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised by launcher
    raise SystemExit(main())


__all__ = [
    "BootstrapAuthenticator",
    "BootstrapConfigurationError",
    "BootstrapProvisionConfig",
    "ProvisionedAuthState",
    "bootstrap_authenticator_from_env",
    "main",
    "provision_auth_state",
    "provision_auth_state_from_env",
]
