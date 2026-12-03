from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from generation_studio.auth_lifecycle import (
    AuthAuditEvent,
    AuthenticatedContext,
    InvalidRefreshToken,
    RefreshReuseDetected,
    ScopeMembership,
    ScopeDenied,
    TokenExpired,
)
from generation_studio.auth_repository import (
    AuthFamilyRow,
    AuthOutboxRow,
    AuthRefreshRow,
    AuthRepositoryConflict,
    AuthSessionRow,
    IdentityAuthRowFactory,
    SqlAlchemyAuthRepository,
)
from generation_studio.domain import MembershipRole, opaque_id
from generation_studio.security import TokenService


class FakeClock:
    def __init__(self) -> None:
        self.value = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.value


@dataclass
class FakeState:
    families: dict[str, AuthFamilyRow] = field(default_factory=dict)
    sessions: dict[str, AuthSessionRow] = field(default_factory=dict)
    refresh: dict[str, AuthRefreshRow] = field(default_factory=dict)
    memberships: dict[tuple[str, str, str | None], ScopeMembership] = field(default_factory=dict)
    audit: list[AuthAuditEvent] = field(default_factory=list)
    outbox: list[AuthOutboxRow] = field(default_factory=list)
    fail_on: str | None = None


class FakeDatabase:
    def __init__(self) -> None:
        self.state = FakeState()
        self.lock = asyncio.Lock()


class FakeTransaction:
    def __init__(self, session: FakeSession) -> None:
        self.session = session

    async def __aenter__(self) -> FakeTransaction:
        await self.session.database.lock.acquire()
        self.session.state = copy.deepcopy(self.session.database.state)
        return self

    async def __aexit__(self, exc_type: Any, _value: Any, _traceback: Any) -> None:
        if exc_type is None:
            self.session.database.state = self.session.state
        self.session.database.lock.release()


class FakeSession:
    def __init__(self, database: FakeDatabase) -> None:
        self.database = database
        self.state = database.state

    async def __aenter__(self) -> FakeSession:
        return self

    async def __aexit__(self, _exc_type: Any, _value: Any, _traceback: Any) -> None:
        return None

    def begin(self) -> FakeTransaction:
        return FakeTransaction(self)


class FakeSessionFactory:
    def __init__(self, database: FakeDatabase) -> None:
        self.database = database

    def __call__(self) -> FakeSession:
        return FakeSession(self.database)


class FakeLoader:
    async def load_family(self, session: FakeSession, family_id: str, *, for_update: bool = False) -> AuthFamilyRow | None:
        return copy.deepcopy(session.state.families.get(family_id))

    async def load_session(self, session: FakeSession, session_id: str, *, for_update: bool = False) -> AuthSessionRow | None:
        return copy.deepcopy(session.state.sessions.get(session_id))

    async def load_session_by_access_hash(self, session: FakeSession, token_hash: str, *, for_update: bool = False) -> AuthSessionRow | None:
        return next((copy.deepcopy(row) for row in session.state.sessions.values() if row.access_token_hash == token_hash), None)

    async def load_refresh_by_hash(self, session: FakeSession, token_hash: str, *, for_update: bool = False) -> AuthRefreshRow | None:
        return copy.deepcopy(session.state.refresh.get(token_hash))

    async def list_family_sessions(self, session: FakeSession, family_id: str, *, for_update: bool = False) -> tuple[AuthSessionRow, ...]:
        return tuple(copy.deepcopy(row) for row in session.state.sessions.values() if row.family_id == family_id)

    async def load_membership(self, session: FakeSession, principal_id: str, workspace_id: str, project_id: str | None) -> ScopeMembership | None:
        return copy.deepcopy(session.state.memberships.get((principal_id, workspace_id, project_id)))

    async def list_families(self, session: FakeSession) -> tuple[AuthFamilyRow, ...]:
        return tuple(copy.deepcopy(row) for row in session.state.families.values())

    async def list_sessions(self, session: FakeSession) -> tuple[AuthSessionRow, ...]:
        return tuple(copy.deepcopy(row) for row in session.state.sessions.values())

    async def list_refresh_tokens(self, session: FakeSession) -> tuple[AuthRefreshRow, ...]:
        return tuple(copy.deepcopy(row) for row in session.state.refresh.values())

    async def list_audit(self, session: FakeSession) -> tuple[AuthAuditEvent, ...]:
        return tuple(copy.deepcopy(row) for row in session.state.audit)

    async def list_outbox(self, session: FakeSession) -> tuple[AuthOutboxRow, ...]:
        return tuple(copy.deepcopy(row) for row in session.state.outbox)


class FakeWriter:
    def _fail(self, session: FakeSession, operation: str) -> None:
        if session.state.fail_on == operation:
            raise RuntimeError(f"injected {operation} failure")

    async def insert_family(self, session: FakeSession, row: AuthFamilyRow) -> None:
        self._fail(session, "insert_family")
        if row.family_id in session.state.families:
            raise AuthRepositoryConflict("duplicate family")
        session.state.families[row.family_id] = copy.deepcopy(row)

    async def insert_session(self, session: FakeSession, row: AuthSessionRow) -> None:
        self._fail(session, "insert_session")
        if row.session_id in session.state.sessions:
            raise AuthRepositoryConflict("duplicate session")
        session.state.sessions[row.session_id] = copy.deepcopy(row)

    async def insert_refresh(self, session: FakeSession, row: AuthRefreshRow) -> None:
        self._fail(session, "insert_refresh")
        if row.token_hash in session.state.refresh:
            raise AuthRepositoryConflict("duplicate refresh")
        session.state.refresh[row.token_hash] = copy.deepcopy(row)

    async def update_family(self, session: FakeSession, row: AuthFamilyRow, *, expected_generation: int | None = None) -> None:
        self._fail(session, "update_family")
        current = session.state.families.get(row.family_id)
        if current is None or (expected_generation is not None and current.generation != expected_generation):
            raise AuthRepositoryConflict("family CAS failed")
        session.state.families[row.family_id] = copy.deepcopy(row)

    async def update_session(self, session: FakeSession, row: AuthSessionRow, *, expected_generation: int | None = None, expected_access_hash: str | None = None) -> None:
        self._fail(session, "update_session")
        current = session.state.sessions.get(row.session_id)
        if current is None or (expected_generation is not None and current.generation != expected_generation) or (expected_access_hash is not None and current.access_token_hash != expected_access_hash):
            raise AuthRepositoryConflict("session CAS failed")
        session.state.sessions[row.session_id] = copy.deepcopy(row)

    async def update_refresh(self, session: FakeSession, row: AuthRefreshRow, *, expected_used: bool | None = None) -> None:
        self._fail(session, "update_refresh")
        current = session.state.refresh.get(row.token_hash)
        if current is None or (expected_used is not None and current.used != expected_used):
            raise AuthRepositoryConflict("refresh CAS failed")
        session.state.refresh[row.token_hash] = copy.deepcopy(row)

    async def insert_audit(self, session: FakeSession, row: AuthAuditEvent) -> None:
        self._fail(session, "insert_audit")
        session.state.audit.append(copy.deepcopy(row))

    async def insert_outbox(self, session: FakeSession, row: AuthOutboxRow) -> None:
        self._fail(session, "insert_outbox")
        session.state.outbox.append(copy.deepcopy(row))


def _service(database: FakeDatabase, clock: FakeClock, *, role_policy: Any = None) -> SqlAlchemyAuthRepository:
    return SqlAlchemyAuthRepository(
        FakeSessionFactory(database),
        FakeLoader(),
        FakeWriter(),
        token_service=TokenService(pepper="repository-test-pepper", access_ttl=timedelta(minutes=5), refresh_ttl=timedelta(days=7)),
        row_factory=IdentityAuthRowFactory(),
        role_policy=role_policy,
        clock=clock,
    )


def _ids() -> tuple[str, str, str]:
    return opaque_id("prn"), opaque_id("wsp"), opaque_id("prj")


async def _seed(database: FakeDatabase, principal: str, workspace: str, project: str, *, version: int = 3) -> None:
    database.state.memberships[(principal, workspace, project)] = ScopeMembership(principal, workspace, project, MembershipRole.OWNER, version)


@pytest.mark.asyncio
async def test_issue_access_refresh_are_hash_only_and_emit_audit_outbox() -> None:
    principal, workspace, project = _ids()
    database = FakeDatabase()
    clock = FakeClock()
    await _seed(database, principal, workspace, project)
    auth = _service(database, clock)

    issued = await auth.issue(principal, workspace, project, policy_version=2)
    assert await auth.authenticate_access(issued.access_token, operation=None)
    rotated = await auth.refresh(issued.refresh_token)
    assert rotated.generation == 1
    encoded = json.dumps(await auth.hydrate(), default=str)
    assert issued.access_token not in encoded
    assert issued.refresh_token not in encoded
    assert all(event.metadata.get("token") is None for event in database.state.audit)
    assert {event.event_type for event in database.state.audit} >= {"session_issued", "refresh_rotated"}
    assert len(database.state.outbox) == len(database.state.audit)


@pytest.mark.asyncio
async def test_concurrent_two_repository_instances_one_refresh_wins_then_replay_revokes_family() -> None:
    principal, workspace, project = _ids()
    database = FakeDatabase()
    clock = FakeClock()
    await _seed(database, principal, workspace, project)
    first = _service(database, clock)
    second = _service(database, clock)
    issued = await first.issue(principal, workspace, project)

    results = await asyncio.gather(first.refresh(issued.refresh_token), second.refresh(issued.refresh_token), return_exceptions=True)
    assert sum(isinstance(result, RefreshReuseDetected) for result in results) == 1
    assert sum(not isinstance(result, Exception) for result in results) == 1
    family = database.state.families[issued.family_id]
    session = database.state.sessions[issued.session_id]
    assert family.revoked_at is not None and session.revoked_at is not None
    with pytest.raises(InvalidRefreshToken):
        await first.refresh(issued.refresh_token)


@pytest.mark.asyncio
async def test_fault_rolls_back_issue_and_rotation_without_partial_audit_or_outbox() -> None:
    principal, workspace, project = _ids()
    database = FakeDatabase()
    clock = FakeClock()
    await _seed(database, principal, workspace, project)
    auth = _service(database, clock)
    database.state.fail_on = "insert_outbox"
    with pytest.raises(RuntimeError):
        await auth.issue(principal, workspace, project)
    assert not database.state.families and not database.state.sessions and not database.state.refresh
    assert not database.state.audit and not database.state.outbox

    database.state.fail_on = None
    issued = await auth.issue(principal, workspace, project)
    before = copy.deepcopy(database.state)
    database.state.fail_on = "update_session"
    before.fail_on = "update_session"
    with pytest.raises(RuntimeError):
        await auth.refresh(issued.refresh_token)
    assert database.state == before


@pytest.mark.asyncio
async def test_membership_policy_scope_and_revoke_are_rechecked_durably() -> None:
    principal, workspace, project = _ids()
    database = FakeDatabase()
    clock = FakeClock()
    await _seed(database, principal, workspace, project, version=2)
    auth = _service(database, clock, role_policy={"image.write": {MembershipRole.OWNER}})
    with pytest.raises(ScopeDenied):
        await auth.issue(principal, workspace, project, policy_version=3)
    database.state.memberships[(principal, workspace, project)] = ScopeMembership(principal, workspace, project, MembershipRole.OWNER, 3)
    issued = await auth.issue(principal, workspace, project, policy_version=2)
    database.state.memberships[(principal, workspace, project)] = ScopeMembership(principal, workspace, project, MembershipRole.VIEWER, 2)
    with pytest.raises(ScopeDenied):
        await auth.authenticate_access(issued.access_token, operation="image.write")
    assert await auth.revoke_session(issued.session_id, reason="user sign-out") is True
    assert await auth.revoke_session(issued.session_id) is False
    with pytest.raises(InvalidRefreshToken):
        await auth.refresh(issued.refresh_token)
