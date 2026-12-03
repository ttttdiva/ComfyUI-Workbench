"""Isolated PostgreSQL helpers for the Cookie Pilot contract tests.

The fixture intentionally accepts one explicit synthetic URL only.  It never
falls back to ``GENERATION_STUDIO_DATABASE_URL`` or to SQLite, because these
tests are meant to exercise the real PostgreSQL auth lifecycle.
"""

from __future__ import annotations

import os
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthConfig,
    AoiTalkAuthReceiver,
    ProviderAuthorization,
)
from generation_studio.auth_postgres import PostgresAuthLifecycle
from generation_studio.companion_sessions import (
    CONTRACT_VERSION_VIDEO,
    CompanionIssueRequest,
    CompanionSessionService,
)
from generation_studio.domain import MembershipRole
from generation_studio.models import (
    AuthRevocationReceipt,
    Base,
    CompanionConnection,
    CompanionSessionBinding,
    Principal,
    Project,
    ProjectMembership,
    RefreshTokenFamily,
    RefreshTokenRecord,
    Session,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.security import TokenService
from generation_studio.storage import CasStorage
from sqlalchemy import MetaData, delete, func, select, update
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from apps.api.aoitalk_cookie_auth import ACCESS_COOKIE_NAME
from apps.api.main import FakeRunStore, create_app

SYNTHETIC_URL_ENV = "AOITALK_COOKIE_POSTGRES_URL"
ORIGIN = "https://studio.example"
ISSUER = "https://synthetic-provider.example"
AUDIENCE = "urn:synthetic:aoitalk:cookie"

_AUTH_TABLES = (
    "principals",
    "workspaces",
    "projects",
    "workspace_memberships",
    "project_memberships",
    "refresh_token_families",
    "sessions",
    "refresh_token_records",
    "auth_revocation_receipts",
    "companion_connections",
    "companion_session_bindings",
)


def token(seed: str) -> str:
    """Return the provider's fixed 43-character opaque token shape."""

    return (seed + "_" + "x" * 64)[:43]


def _synthetic_url() -> str:
    raw = os.environ.get(SYNTHETIC_URL_ENV)
    if not raw:
        pytest.skip(f"{SYNTHETIC_URL_ENV} is required for isolated PostgreSQL Cookie Pilot tests")
    parsed = make_url(raw)
    # The caller/runtime worker owns the cluster.  Keep this guard deliberately
    # narrow so an accidentally inherited production URL cannot be mutated.
    assert parsed.drivername == "postgresql+asyncpg"
    assert parsed.host == "127.0.0.1"
    assert parsed.port is not None
    assert parsed.database and "synthetic" in parsed.database.casefold()
    return raw


def _auth_metadata() -> MetaData:
    metadata = MetaData()
    for name in _AUTH_TABLES:
        Base.metadata.tables[name].to_metadata(metadata)
    return metadata


class SyntheticProvider:
    """Provider fake at the receiver boundary, with no generic OAuth branch."""

    def __init__(self, principal_id: str) -> None:
        self.principal_id = principal_id
        self.exchange_count = 0
        self.exchange_lengths: list[tuple[int, int, int]] = []

    async def create_authorization_request(self, config: AoiTalkAuthConfig, *, state: str, code_challenge: str):
        assert config.callback_uri.endswith("/api/v1/auth/aoitalk/callback")
        assert len(state) == 43
        assert len(code_challenge) == 43
        return ProviderAuthorization(
            f"{ISSUER}/at/api/auth/handoff/client-authorize?request={token('request')}&state={state}",
            60,
        )

    async def exchange_code(self, config: AoiTalkAuthConfig, *, code: str, state: str, code_verifier: str):
        self.exchange_count += 1
        self.exchange_lengths.append((len(code), len(state), len(code_verifier)))
        assert len(code) == len(state) == len(code_verifier) == 43
        now = int(__import__("time").time())
        subject = "cookie-editor"
        if code.startswith("code_unknown"):
            subject = "cookie-unknown"
        elif code.startswith("code_reserved"):
            subject = "cookie-reserved"
        return {"iss": ISSUER, "sub": subject, "aud": AUDIENCE, "iat": now, "exp": now + 30}


class SyntheticMediaQueue(FakeRunStore):
    """Small in-process event/asset source used after cookie auth succeeds."""

    def seed_event(self, *, workspace_id: str, project_id: str) -> None:
        from generation_studio.domain import event_cursor, utc_now

        cursor = event_cursor(1)
        self._events.append(
            {
                "event_id": cursor,
                "sequence": 1,
                "cursor": cursor,
                "run_id": "run_cookie_event_20261017",
                "workspace_id": workspace_id,
                "project_id": project_id,
                "event_type": "run.succeeded",
                "status": "succeeded",
                "payload": {"reason": "synthetic"},
                "created_at": utc_now(),
            }
        )


@dataclass
class CookiePgBoundary:
    url: str
    engine: AsyncEngine
    factory: async_sessionmaker[AsyncSession]
    lifecycle: PostgresAuthLifecycle
    principal_id: str
    workspace_id: str
    project_id: str
    archived_project_id: str
    reserved_principal_id: str
    companion_connection_id: str
    companion_proof: str
    provider: SyntheticProvider
    app: FastAPI

    def config(self, prefix: str = "") -> AoiTalkAuthConfig:
        normalized = "" if not prefix or prefix == "/" else "/" + prefix.strip("/")
        return AoiTalkAuthConfig(
            enabled=True,
            issuer=ISSUER,
            client_id="synthetic-client",
            client_secret="synthetic-client-secret",
            callback_uri=f"{ORIGIN}{normalized}/api/v1/auth/aoitalk/callback",
            audience=AUDIENCE,
            identities={
                (ISSUER, "cookie-editor"): self.principal_id,
                (ISSUER, "cookie-reserved"): self.reserved_principal_id,
            },
            entry_path=f"{normalized or ''}/studio",
        )

    def build_app(self, prefix: str = "") -> FastAPI:
        receiver = AoiTalkAuthReceiver(self.config(prefix), provider=self.provider)
        return create_app(
            database_url=self.url,
            auth_lifecycle=self.lifecycle,
            auth_resolver=self.lifecycle,
            aoitalk_auth_receiver=receiver,
            bootstrap_authenticator=lambda _value: None,
        )

    def build_media_app(self) -> tuple[FastAPI, SyntheticMediaQueue, Path]:
        root = Path(tempfile.mkdtemp(prefix="cookie-media-", dir=Path(__file__).resolve().parents[2] / ".runtime"))
        storage = CasStorage(root)
        queue = SyntheticMediaQueue()
        queue.seed_event(workspace_id=self.workspace_id, project_id=self.project_id)
        app = create_app(
            queue=queue,
            storage=storage,
            auth_lifecycle=self.lifecycle,
            auth_resolver=self.lifecycle,
            aoitalk_auth_receiver=AoiTalkAuthReceiver(self.config(), provider=self.provider),
            bootstrap_authenticator=lambda _value: None,
        )
        return app, queue, root

    async def issue_companion(self):
        service = CompanionSessionService(self.lifecycle)
        return await service.issue(
            CompanionIssueRequest(
                contract_version=CONTRACT_VERSION_VIDEO,
                client_id="cinegraph",
                connection_id=self.companion_connection_id,
                grant_type="connection_credential",
                connection_proof=self.companion_proof,
            )
        )

    def client(self, *, prefix: str = "", raise_app_exceptions: bool = True) -> httpx.AsyncClient:
        app = self.app if not prefix else self.build_app(prefix)
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
        return httpx.AsyncClient(transport=transport, base_url=ORIGIN, follow_redirects=False)

    async def set_expired(self, session_id: str) -> None:
        from datetime import UTC, datetime, timedelta

        async with self.factory() as db:
            expired = datetime.now(UTC) - timedelta(seconds=5)
            await db.execute(
                update(Session)
                .where(Session.id == session_id)
                .values(access_expires_at=expired, expires_at=expired)
            )
            await db.commit()

    async def set_role_and_policy(self, *, role: str, policy_version: int) -> None:
        async with self.factory() as db:
            await db.execute(
                update(ProjectMembership)
                .where(
                    ProjectMembership.principal_id == self.principal_id,
                    ProjectMembership.workspace_id == self.workspace_id,
                    ProjectMembership.project_id == self.project_id,
                )
                .values(role=role)
            )
            await db.execute(
                update(WorkspaceMembership)
                .where(
                    WorkspaceMembership.principal_id == self.principal_id,
                    WorkspaceMembership.workspace_id == self.workspace_id,
                )
                .values(policy_version=policy_version)
            )
            await db.execute(
                update(Workspace).where(Workspace.id == self.workspace_id).values(policy_version=policy_version)
            )
            await db.commit()

    async def archive_project(self, archived: bool = True) -> None:
        async with self.factory() as db:
            await db.execute(update(Project).where(Project.id == self.project_id).values(archived=archived))
            await db.commit()

    async def disable_principal(self, disabled: bool = True) -> None:
        async with self.factory() as db:
            await db.execute(update(Principal).where(Principal.id == self.principal_id).values(disabled=disabled))
            await db.commit()

    async def receipt_count(self) -> int:
        async with self.factory() as db:
            return int(await db.scalar(select(func.count()).select_from(AuthRevocationReceipt)))

    async def session_count(self) -> int:
        async with self.factory() as db:
            return int(await db.scalar(select(func.count()).select_from(Session)))

    async def receipts_for_family(self, family_id: str) -> list[AuthRevocationReceipt]:
        async with self.factory() as db:
            return list(
                (
                    await db.scalars(
                        select(AuthRevocationReceipt).where(AuthRevocationReceipt.family_id == family_id)
                    )
                ).all()
            )

    async def cleanup(self) -> None:
        """Remove only this fixture's synthetic principal/workspace rows."""

        async with self.factory() as db:
            family_ids = select(RefreshTokenFamily.id).where(
                RefreshTokenFamily.principal_id.in_([self.principal_id, self.reserved_principal_id])
            )
            session_ids = select(Session.id).where(
                Session.principal_id.in_([self.principal_id, self.reserved_principal_id])
            )
            await db.execute(
                delete(CompanionSessionBinding).where(CompanionSessionBinding.refresh_family_id.in_(family_ids))
            )
            await db.execute(
                delete(AuthRevocationReceipt).where(
                    AuthRevocationReceipt.principal_id.in_([self.principal_id, self.reserved_principal_id])
                )
            )
            await db.execute(delete(RefreshTokenRecord).where(RefreshTokenRecord.session_id.in_(session_ids)))
            await db.execute(delete(Session).where(Session.principal_id.in_([self.principal_id, self.reserved_principal_id])))
            await db.execute(
                delete(RefreshTokenFamily).where(
                    RefreshTokenFamily.principal_id.in_([self.principal_id, self.reserved_principal_id])
                )
            )
            await db.execute(
                delete(CompanionConnection).where(
                    CompanionConnection.principal_id == self.reserved_principal_id
                )
            )
            await db.execute(
                delete(ProjectMembership).where(
                    ProjectMembership.principal_id.in_([self.principal_id, self.reserved_principal_id])
                )
            )
            await db.execute(
                delete(WorkspaceMembership).where(
                    WorkspaceMembership.principal_id.in_([self.principal_id, self.reserved_principal_id])
                )
            )
            await db.execute(delete(Project).where(Project.workspace_id == self.workspace_id))
            await db.execute(delete(Workspace).where(Workspace.id == self.workspace_id))
            await db.execute(
                delete(Principal).where(
                    Principal.id.in_([self.principal_id, self.reserved_principal_id])
                )
            )
            await db.commit()


@pytest_asyncio.fixture
async def cookie_pg(monkeypatch: pytest.MonkeyPatch) -> Any:
    url = _synthetic_url()
    # Do not let app composition consult a caller's normal Studio/bootstrap/
    # provider configuration.  The explicit lifecycle, receiver, and URL
    # below are the complete synthetic boundary for this fixture.
    for name in tuple(os.environ):
        if name.startswith(("GENERATION_STUDIO_", "AOITALK_")) and name != SYNTHETIC_URL_ENV:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    engine = create_async_engine(url, poolclass=NullPool)
    metadata = _auth_metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    suffix = uuid.uuid4().hex[:16]
    principal_id = f"prn_synth_{suffix}"
    workspace_id = f"wsp_synth_{suffix}"
    project_id = f"prj_synth_{suffix}"
    archived_project_id = f"prj_archived_{suffix}"
    reserved_principal_id = f"prn_reserved_{suffix}"
    companion_connection_id = f"cnx_cookie_{suffix}"
    companion_proof = f"synthetic-companion-proof-{suffix}-only"
    token_service = TokenService("synthetic-cookie-postgres-test-pepper")
    async with factory() as db:
        db.add_all(
            [
                Principal(id=principal_id, principal_type="human", display_name="Synthetic Cookie User", disabled=False),
                Principal(id=reserved_principal_id, principal_type="service", display_name="Synthetic Companion", disabled=False),
                Workspace(id=workspace_id, name="Synthetic Cookie Workspace", policy_version=7),
            ]
        )
        await db.flush()
        db.add_all(
            [
                Project(id=project_id, workspace_id=workspace_id, name="Synthetic Active", archived=False),
                Project(id=archived_project_id, workspace_id=workspace_id, name="Synthetic Archived", archived=True),
            ]
        )
        await db.flush()
        db.add(
            WorkspaceMembership(
                principal_id=principal_id,
                workspace_id=workspace_id,
                role="editor",
                policy_version=7,
            )
        )
        db.add(
            WorkspaceMembership(
                principal_id=reserved_principal_id,
                workspace_id=workspace_id,
                role="worker",
                policy_version=7,
            )
        )
        await db.flush()
        db.add(
            ProjectMembership(
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                role="editor",
            )
        )
        db.add(
            ProjectMembership(
                principal_id=reserved_principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                role="worker",
            )
        )
        db.add(
            CompanionConnection(
                id=companion_connection_id,
                client_id="cinegraph",
                contract_version=CONTRACT_VERSION_VIDEO,
                principal_id=reserved_principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                proof_hash=token_service.digest("cinegraph-connection-proof:" + companion_proof),
                preset_pins={"pst_cookie_20261017": "psr_cookie_20261017"},
                video_pins={},
                credential_version=1,
                expires_at=datetime.now(UTC) + timedelta(hours=1),
                revoked_at=None,
                rate_window_at=None,
                rate_count=0,
            )
        )
        await db.commit()

    provider = SyntheticProvider(principal_id)
    lifecycle = PostgresAuthLifecycle(
        factory,
        token_service,
        role_policy={"image.write": {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.EDITOR}},
    )
    boundary = CookiePgBoundary(
        url=url,
        engine=engine,
        factory=factory,
        lifecycle=lifecycle,
        principal_id=principal_id,
        workspace_id=workspace_id,
        project_id=project_id,
        archived_project_id=archived_project_id,
        reserved_principal_id=reserved_principal_id,
        companion_connection_id=companion_connection_id,
        companion_proof=companion_proof,
        provider=provider,
        app=create_app(
            database_url=url,
            auth_lifecycle=lifecycle,
            auth_resolver=lifecycle,
            aoitalk_auth_receiver=AoiTalkAuthReceiver(
                AoiTalkAuthConfig(
                    enabled=True,
                    issuer=ISSUER,
                    client_id="synthetic-client",
                    client_secret="synthetic-client-secret",
                    callback_uri=f"{ORIGIN}/api/v1/auth/aoitalk/callback",
                    audience=AUDIENCE,
                    identities={
                        (ISSUER, "cookie-editor"): principal_id,
                        (ISSUER, "cookie-reserved"): reserved_principal_id,
                    },
                    entry_path="/studio",
                ),
                provider=provider,
            ),
            bootstrap_authenticator=lambda _value: None,
        ),
    )
    try:
        yield boundary
    finally:
        await boundary.cleanup()
        await engine.dispose()


async def start_callback(
    client: httpx.AsyncClient,
    *,
    code_seed: str = "code_editor",
    start_path: str = "/api/v1/auth/aoitalk/start",
    callback_path: str = "/api/v1/auth/aoitalk/callback",
) -> httpx.Response:
    started = await client.get(start_path)
    assert started.status_code == 303
    query = parse_qs(urlsplit(started.headers["location"]).query)
    state_values = query.get("state")
    assert state_values and len(state_values) == 1 and len(state_values[0]) == 43
    callback = await client.get(
        callback_path,
        params={"code": token(code_seed), "state": state_values[0]},
    )
    return callback


def access_cookie(client: httpx.AsyncClient) -> str:
    value = client.cookies.get(ACCESS_COOKIE_NAME)
    assert isinstance(value, str) and value.startswith("sta_")
    return value


def set_cookie_lines(response: httpx.Response) -> list[str]:
    return response.headers.get_list("set-cookie")


def assert_cookie_cleared(response: httpx.Response) -> None:
    assert any(
        line.startswith(f"{ACCESS_COOKIE_NAME}=") and "Max-Age=0" in line and "Path=/" in line
        for line in set_cookie_lines(response)
    )


def assert_no_cookie_write(response: httpx.Response) -> None:
    assert not any(line.startswith(f"{ACCESS_COOKIE_NAME}=") for line in set_cookie_lines(response))


def parse_cookie_line(response: httpx.Response, name: str) -> SimpleCookie[str]:
    parsed: SimpleCookie[str] = SimpleCookie()
    for line in set_cookie_lines(response):
        if line.startswith(f"{name}="):
            parsed.load(line)
    assert name in parsed
    return parsed


__all__ = [
    "ACCESS_COOKIE_NAME",
    "AUDIENCE",
    "ISSUER",
    "ORIGIN",
    "SYNTHETIC_URL_ENV",
    "CookiePgBoundary",
    "access_cookie",
    "assert_cookie_cleared",
    "assert_no_cookie_write",
    "cookie_pg",
    "parse_cookie_line",
    "set_cookie_lines",
    "start_callback",
    "token",
]
