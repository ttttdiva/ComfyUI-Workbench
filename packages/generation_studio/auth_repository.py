"""Async persistence seam for the standalone Studio authentication lifecycle.

This module deliberately stops at a typed SQLAlchemy boundary.  It does not
import ORM models or migrations: a concrete deployment injects an async
session factory, row loader, row writer, and row factory.  The service keeps
all token values in the request process only; rows, audit records, outbox
payloads, and restart snapshots contain HMAC digests and opaque identifiers.

The refresh operation locks the family/session/refresh rows in one database
transaction and uses compare-and-swap expectations in the writer port.  A
replayed refresh is committed as a family revocation before the replay error
is returned, while every other failure rolls the transaction back.
"""

from __future__ import annotations

import copy
import inspect
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Protocol, TypeVar, runtime_checkable

from .auth_lifecycle import (
    AuthAuditEvent,
    AuthenticatedContext,
    InvalidRefreshToken,
    IssuedCredentials,
    RefreshReuseDetected,
    ScopeDenied,
    ScopeMembership,
    TokenExpired,
    _validate_safe_metadata,
)
from .domain import MembershipRole, ScopeContext, opaque_id
from .security import AuthenticationError, IssuedSession, TokenService

T = TypeVar("T")
MembershipResolver = Callable[[str, str, str | None], Any]
RolePolicy = Mapping[str, Sequence[MembershipRole | str]] | Callable[[str, ScopeMembership], bool]
Clock = Callable[[], datetime]


class AuthRepositoryError(AuthenticationError):
    """Base error for the persistence seam."""


class AuthRepositoryNotFound(AuthRepositoryError, LookupError):
    """Missing or cross-scope row (same public semantics for both)."""


class AuthRepositoryConflict(AuthRepositoryError):
    """Unique/CAS conflict in a concurrent transaction."""


class AuthRepositoryTransactionError(AuthRepositoryError):
    """Unexpected callback/flush failure after transaction rollback."""


class AuthRepositoryValidationError(AuthRepositoryError):
    """Malformed persistence projection or unsafe audit payload."""


@dataclass(frozen=True)
class AuthFamilyRow:
    family_id: str
    principal_id: str
    generation: int = 0
    revoked_at: datetime | None = None


@dataclass(frozen=True)
class AuthSessionRow:
    session_id: str
    family_id: str
    principal_id: str
    workspace_id: str
    project_id: str | None
    role: MembershipRole
    policy_version: int
    access_token_hash: str
    refresh_token_hash: str
    access_expires_at: datetime
    refresh_expires_at: datetime
    generation: int = 0
    revoked_at: datetime | None = None

    @property
    def current_refresh_hash(self) -> str:
        return self.refresh_token_hash


@dataclass(frozen=True)
class AuthRefreshRow:
    token_hash: str
    session_id: str
    family_id: str
    generation: int
    expires_at: datetime
    used: bool = False


@dataclass(frozen=True)
class AuthOutboxRow:
    outbox_id: str
    event_id: str
    event_type: str
    aggregate_type: str
    aggregate_id: str
    principal_id: str | None
    family_id: str | None
    session_id: str | None
    workspace_id: str | None
    project_id: str | None
    payload: Mapping[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    published_at: datetime | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "outbox_id": self.outbox_id,
            "event_id": self.event_id,
            "event_type": self.event_type,
            "aggregate_type": self.aggregate_type,
            "aggregate_id": self.aggregate_id,
            "principal_id": self.principal_id,
            "family_id": self.family_id,
            "session_id": self.session_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "payload": copy.deepcopy(dict(self.payload)),
            "created_at": self.created_at.isoformat(),
            "published_at": self.published_at.isoformat() if self.published_at else None,
        }


@dataclass(frozen=True)
class AuthPersistenceSnapshot:
    """Hash-only state used for fake restart/hydration evidence."""

    schema_version: int = 1
    token_hash: str = "hmac-sha256"
    families: tuple[AuthFamilyRow, ...] = ()
    sessions: tuple[AuthSessionRow, ...] = ()
    refresh_tokens: tuple[AuthRefreshRow, ...] = ()
    audit: tuple[AuthAuditEvent, ...] = ()
    outbox: tuple[AuthOutboxRow, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "token_hash": self.token_hash,
            "families": [
                {
                    "family_id": row.family_id,
                    "principal_id": row.principal_id,
                    "generation": row.generation,
                    "revoked_at": row.revoked_at.isoformat() if row.revoked_at else None,
                }
                for row in self.families
            ],
            "sessions": [
                {
                    "session_id": row.session_id,
                    "family_id": row.family_id,
                    "principal_id": row.principal_id,
                    "workspace_id": row.workspace_id,
                    "project_id": row.project_id,
                    "role": row.role.value,
                    "policy_version": row.policy_version,
                    "access_token_hash": row.access_token_hash,
                    "refresh_token_hash": row.refresh_token_hash,
                    "current_refresh_hash": row.refresh_token_hash,
                    "access_expires_at": row.access_expires_at.isoformat(),
                    "refresh_expires_at": row.refresh_expires_at.isoformat(),
                    "generation": row.generation,
                    "revoked_at": row.revoked_at.isoformat() if row.revoked_at else None,
                }
                for row in self.sessions
            ],
            "refresh_tokens": [
                {
                    "token_hash": row.token_hash,
                    "session_id": row.session_id,
                    "family_id": row.family_id,
                    "generation": row.generation,
                    "expires_at": row.expires_at.isoformat(),
                    "used": row.used,
                }
                for row in self.refresh_tokens
            ],
            "audit": [event.to_dict() for event in self.audit],
            "outbox": [row.to_dict() for row in self.outbox],
        }


@runtime_checkable
class AuthSessionFactory(Protocol):
    def __call__(self) -> Any: ...


@runtime_checkable
class AuthRowLoader(Protocol):
    """Load neutral rows; implementations must apply scope predicates in SQL."""

    async def load_family(self, session: Any, family_id: str, *, for_update: bool = False) -> AuthFamilyRow | None: ...

    async def load_session(self, session: Any, session_id: str, *, for_update: bool = False) -> AuthSessionRow | None: ...

    async def load_session_by_access_hash(self, session: Any, token_hash: str, *, for_update: bool = False) -> AuthSessionRow | None: ...

    async def load_refresh_by_hash(self, session: Any, token_hash: str, *, for_update: bool = False) -> AuthRefreshRow | None: ...

    async def list_family_sessions(self, session: Any, family_id: str, *, for_update: bool = False) -> Sequence[AuthSessionRow]: ...

    async def load_membership(self, session: Any, principal_id: str, workspace_id: str, project_id: str | None) -> Any: ...


@runtime_checkable
class AuthRowWriter(Protocol):
    """Insert/update methods own concrete SQLAlchemy rows and CAS predicates."""

    async def insert_family(self, session: Any, row: Any) -> None: ...

    async def insert_session(self, session: Any, row: Any) -> None: ...

    async def insert_refresh(self, session: Any, row: Any) -> None: ...

    async def update_family(self, session: Any, row: Any, *, expected_generation: int | None = None) -> None: ...

    async def update_session(self, session: Any, row: Any, *, expected_generation: int | None = None, expected_access_hash: str | None = None) -> None: ...

    async def update_refresh(self, session: Any, row: Any, *, expected_used: bool | None = None) -> None: ...

    async def insert_audit(self, session: Any, row: Any) -> None: ...

    async def insert_outbox(self, session: Any, row: Any) -> None: ...


@runtime_checkable
class AuthRowFactory(Protocol):
    """Convert neutral rows to ORM rows at the deployment boundary."""

    def family_row(self, row: AuthFamilyRow) -> Any: ...

    def session_row(self, row: AuthSessionRow) -> Any: ...

    def refresh_row(self, row: AuthRefreshRow) -> Any: ...

    def audit_row(self, row: AuthAuditEvent) -> Any: ...

    def outbox_row(self, row: AuthOutboxRow) -> Any: ...


class IdentityAuthRowFactory:
    """Default factory useful for fake adapters and projection-aware writers."""

    def family_row(self, row: AuthFamilyRow) -> AuthFamilyRow:
        return row

    def session_row(self, row: AuthSessionRow) -> AuthSessionRow:
        return row

    def refresh_row(self, row: AuthRefreshRow) -> AuthRefreshRow:
        return row

    def audit_row(self, row: AuthAuditEvent) -> AuthAuditEvent:
        return row

    def outbox_row(self, row: AuthOutboxRow) -> AuthOutboxRow:
        return row


_OPAQUE_ID = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{8,160}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise AuthRepositoryValidationError("timestamp must include timezone")
    return value.astimezone(timezone.utc)


def _id(value: Any, prefix: str, field: str) -> str:
    if not isinstance(value, str) or _OPAQUE_ID.fullmatch(value) is None or not value.startswith(f"{prefix}_"):
        raise AuthRepositoryValidationError(f"{field} is not an opaque Studio identifier")
    return value


def _optional_id(value: Any, prefix: str, field: str) -> str | None:
    if value is None:
        return None
    return _id(value, prefix, field)


def _hash(value: Any, field: str) -> str:
    if not isinstance(value, str) or _HASH.fullmatch(value) is None:
        raise AuthRepositoryValidationError(f"{field} is not a SHA-256 digest")
    return value


def _generation(value: Any, field: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise AuthRepositoryValidationError(f"{field} is invalid")
    return value


def _role(value: MembershipRole | str) -> MembershipRole:
    try:
        return value if isinstance(value, MembershipRole) else MembershipRole(str(value))
    except ValueError as exc:
        raise AuthRepositoryValidationError("membership role is invalid") from exc


def _safe_reason(reason: str) -> str:
    if not isinstance(reason, str) or not reason or len(reason) > 80:
        return "explicit"
    try:
        _validate_safe_metadata(reason, field_name="reason")
    except Exception:
        return "redacted"
    if re.search(r"token|secret|password|authorization|credential|cookie|api[_-]?key", reason, re.I):
        return "redacted"
    return reason


def _validate_family_row(row: AuthFamilyRow) -> AuthFamilyRow:
    if not isinstance(row, AuthFamilyRow):
        raise AuthRepositoryValidationError("family projection is invalid")
    _id(row.family_id, "rtf", "family_id")
    _id(row.principal_id, "prn", "principal_id")
    _generation(row.generation, "family generation")
    if row.revoked_at is not None:
        _utc(row.revoked_at)
    return row


def _validate_session_row(row: AuthSessionRow) -> AuthSessionRow:
    if not isinstance(row, AuthSessionRow):
        raise AuthRepositoryValidationError("session projection is invalid")
    _id(row.session_id, "ses", "session_id")
    _id(row.family_id, "rtf", "family_id")
    _id(row.principal_id, "prn", "principal_id")
    _id(row.workspace_id, "wsp", "workspace_id")
    _optional_id(row.project_id, "prj", "project_id")
    _role(row.role)
    _generation(row.policy_version, "policy version", minimum=1)
    _hash(row.access_token_hash, "access token hash")
    _hash(row.refresh_token_hash, "refresh token hash")
    _utc(row.access_expires_at)
    _utc(row.refresh_expires_at)
    _generation(row.generation, "session generation")
    if row.revoked_at is not None:
        _utc(row.revoked_at)
    return replace(row, role=_role(row.role))


def _validate_refresh_row(row: AuthRefreshRow) -> AuthRefreshRow:
    if not isinstance(row, AuthRefreshRow):
        raise AuthRepositoryValidationError("refresh projection is invalid")
    _hash(row.token_hash, "refresh token hash")
    _id(row.session_id, "ses", "refresh session_id")
    _id(row.family_id, "rtf", "refresh family_id")
    _generation(row.generation, "refresh generation")
    _utc(row.expires_at)
    if type(row.used) is not bool:
        raise AuthRepositoryValidationError("refresh used flag is invalid")
    return row


async def _await(value: T | Awaitable[T]) -> T:
    return await value if inspect.isawaitable(value) else value


@dataclass(frozen=True)
class _ReplayCommit:
    error: RefreshReuseDetected


class SqlAlchemyAuthRepository:
    """Async auth service over injected SQLAlchemy session/row ports."""

    def __init__(
        self,
        session_factory: AuthSessionFactory,
        loader: AuthRowLoader,
        writer: AuthRowWriter,
        *,
        token_service: TokenService,
        row_factory: AuthRowFactory | None = None,
        membership_resolver: MembershipResolver | None = None,
        role_policy: RolePolicy | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.loader = loader
        self.writer = writer
        self.row_factory = row_factory or IdentityAuthRowFactory()
        self.membership_resolver = membership_resolver
        self.role_policy = role_policy
        self.token_service = token_service
        self.clock = clock or _now

    async def _transaction(self, operation: Callable[[Any], Any]) -> Any:
        """Run operation in a real session transaction, rolling back on error."""

        resource = await _await(self.session_factory())

        async def execute(session: Any) -> Any:
            begin = getattr(session, "begin", None)
            if callable(begin):
                context = begin()
                if hasattr(context, "__aenter__"):
                    async with context:
                        return await _await(operation(session))
                await _await(context)
                try:
                    result = await _await(operation(session))
                    commit = getattr(session, "commit", None)
                    if callable(commit):
                        await _await(commit())
                    return result
                except Exception:
                    rollback = getattr(session, "rollback", None)
                    if callable(rollback):
                        await _await(rollback())
                    raise
            try:
                result = await _await(operation(session))
                commit = getattr(session, "commit", None)
                if callable(commit):
                    await _await(commit())
                return result
            except Exception:
                rollback = getattr(session, "rollback", None)
                if callable(rollback):
                    await _await(rollback())
                raise

        if hasattr(resource, "__aenter__"):
            async with resource as session:
                return await execute(session)
        return await execute(resource)

    async def _membership(
        self,
        session: Any,
        principal_id: str,
        workspace_id: str,
        project_id: str | None,
        *,
        minimum_policy_version: int,
    ) -> ScopeMembership:
        if self.membership_resolver is not None:
            resolved = await _await(self.membership_resolver(principal_id, workspace_id, project_id))
        else:
            loader = getattr(self.loader, "load_membership", None)
            if not callable(loader):
                raise ScopeDenied("membership resolver is not configured")
            resolved = await _await(loader(session, principal_id, workspace_id, project_id))
        if resolved is None:
            raise ScopeDenied("membership is missing")
        try:
            membership = ScopeMembership.from_value(
                resolved,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
            )
        except Exception as exc:
            raise ScopeDenied("membership is invalid") from exc
        if membership.policy_version < minimum_policy_version:
            raise ScopeDenied("membership policy version is stale")
        return membership

    def _require_policy(self, operation: str | None, membership: ScopeMembership) -> None:
        if operation is None or self.role_policy is None:
            return
        if isinstance(self.role_policy, Mapping):
            roles = self.role_policy.get(operation)
            allowed = roles is not None and membership.role in {_role(item) for item in roles}
        else:
            allowed = bool(self.role_policy(operation, membership))
        if not allowed:
            raise ScopeDenied("role policy denied the operation")

    async def issue(
        self,
        principal_id: str,
        workspace_id: str,
        project_id: str | None = None,
        *,
        role: MembershipRole | str = MembershipRole.VIEWER,
        policy_version: int = 1,
        session_id: str | None = None,
        family_id: str | None = None,
    ) -> IssuedCredentials:
        principal_id = _id(principal_id, "prn", "principal_id")
        workspace_id = _id(workspace_id, "wsp", "workspace_id")
        project_id = _optional_id(project_id, "prj", "project_id")
        if type(policy_version) is not int or policy_version < 1:
            raise ScopeDenied("policy version is invalid")
        requested_role = _role(role)
        sid = _id(session_id, "ses", "session_id") if session_id is not None else opaque_id("ses")
        fid = _id(family_id, "rtf", "family_id") if family_id is not None else opaque_id("rtf")

        async def operation(session: Any) -> IssuedCredentials:
            membership = await self._membership(
                session,
                principal_id,
                workspace_id,
                project_id,
                minimum_policy_version=policy_version,
            )
            issued = self.token_service.issue(principal_id, session_id=sid)
            family = AuthFamilyRow(fid, principal_id, generation=0)
            issued_at = _utc(self.clock())
            access_expires_at = issued_at + self.token_service.access_ttl
            refresh_expires_at = issued_at + self.token_service.refresh_ttl
            session_row = AuthSessionRow(
                sid,
                fid,
                principal_id,
                workspace_id,
                project_id,
                membership.role if membership else requested_role,
                membership.policy_version,
                _hash(issued.access_token_hash, "access token hash"),
                _hash(issued.refresh_token_hash, "refresh token hash"),
                access_expires_at,
                refresh_expires_at,
            )
            refresh_row = AuthRefreshRow(issued.refresh_token_hash, sid, fid, 0, refresh_expires_at)
            await _await(self.writer.insert_family(session, self.row_factory.family_row(family)))
            await _await(self.writer.insert_session(session, self.row_factory.session_row(session_row)))
            await _await(self.writer.insert_refresh(session, self.row_factory.refresh_row(refresh_row)))
            await self._emit(session, "session_issued", session_row, family=family, generation=0, metadata={"kind": "access+refresh"})
            return self._credentials(issued, session_row)

        return await self._transaction(operation)

    issue_session = issue

    async def authenticate_access(
        self,
        access_token: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        operation: str | None = None,
    ) -> AuthenticatedContext:
        digest = self._digest(access_token, "access")
        if workspace_id is not None:
            workspace_id = _id(workspace_id, "wsp", "workspace_id")
        if project_id is not None:
            project_id = _id(project_id, "prj", "project_id")

        async def read(session: Any) -> AuthenticatedContext:
            row = await _await(self.loader.load_session_by_access_hash(session, digest, for_update=False))
            if row is None:
                raise AuthenticationError("invalid session")
            row = _validate_session_row(row)
            family = await _await(self.loader.load_family(session, row.family_id, for_update=False))
            if family is not None:
                family = _validate_family_row(family)
            if family is None or family.revoked_at is not None or row.revoked_at is not None:
                raise AuthenticationError("session is revoked")
            now = _utc(self.clock())
            if _utc(row.access_expires_at) <= now:
                raise TokenExpired("access token is expired")
            if workspace_id is not None and workspace_id != row.workspace_id:
                raise ScopeDenied("workspace is outside principal scope")
            if project_id is not None and project_id != row.project_id:
                raise ScopeDenied("project is outside principal scope")
            membership = await self._membership(
                session,
                row.principal_id,
                row.workspace_id,
                row.project_id,
                minimum_policy_version=row.policy_version,
            )
            self._require_policy(operation, membership)
            scope = ScopeContext(
                principal_id=row.principal_id,
                session_id=row.session_id,
                workspace_id=row.workspace_id,
                project_id=row.project_id,
                role=membership.role,
                policy_version=membership.policy_version,
            )
            return AuthenticatedContext(row.principal_id, row.session_id, row.family_id, row.generation, row.access_expires_at, scope)

        return await self._transaction(read)

    resolve_access = authenticate_access
    validate_access = authenticate_access

    async def require_role(
        self,
        access_token: str,
        *roles: MembershipRole | str,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> AuthenticatedContext:
        context = await self.authenticate_access(access_token, workspace_id=workspace_id, project_id=project_id)
        accepted = {_role(role) for role in roles}
        if accepted and context.scope.role not in accepted:
            raise ScopeDenied("role is not permitted for this operation")
        return context

    authorize = authenticate_access

    async def authenticate(self, authorization: str | None, **kwargs: Any) -> AuthenticatedContext:
        if not authorization or not authorization.startswith("Bearer "):
            raise AuthenticationError("Bearer authentication is required")
        token = authorization[7:].strip()
        if not token:
            raise AuthenticationError("Bearer authentication is required")
        return await self.authenticate_access(token, **kwargs)

    async def refresh(
        self,
        refresh_token: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> IssuedCredentials:
        digest = self._digest(refresh_token, "refresh")
        if workspace_id is not None:
            workspace_id = _id(workspace_id, "wsp", "workspace_id")
        if project_id is not None:
            project_id = _id(project_id, "prj", "project_id")

        async def operation(session: Any) -> IssuedCredentials | _ReplayCommit:
            refresh = await _await(self.loader.load_refresh_by_hash(session, digest, for_update=True))
            if refresh is None:
                raise InvalidRefreshToken("invalid refresh token")
            refresh = _validate_refresh_row(refresh)
            family = await _await(self.loader.load_family(session, refresh.family_id, for_update=True))
            if family is not None:
                family = _validate_family_row(family)
            row = await _await(self.loader.load_session(session, refresh.session_id, for_update=True))
            if row is not None:
                row = _validate_session_row(row)
            if (
                family is None
                or row is None
                or row.family_id != family.family_id
                or refresh.family_id != row.family_id
                or family.principal_id != row.principal_id
            ):
                raise InvalidRefreshToken("invalid refresh session")
            if family.revoked_at is not None or row.revoked_at is not None:
                raise InvalidRefreshToken("refresh family is revoked")
            if refresh.used or refresh.generation != family.generation:
                await self._revoke_family_tx(session, family, row, reason="refresh_reuse_detected")
                return _ReplayCommit(RefreshReuseDetected("refresh token reuse revoked the family"))
            if row.generation != family.generation or refresh.token_hash != row.refresh_token_hash:
                raise InvalidRefreshToken("refresh token is not the current session token")
            now = _utc(self.clock())
            if _utc(refresh.expires_at) <= now or _utc(row.refresh_expires_at) <= now:
                await self._emit(session, "refresh_expired", row, family=family, generation=row.generation)
                raise TokenExpired("refresh token is expired")
            if workspace_id is not None and workspace_id != row.workspace_id:
                raise ScopeDenied("workspace is outside principal scope")
            if project_id is not None and project_id != row.project_id:
                raise ScopeDenied("project is outside principal scope")
            membership = await self._membership(
                session,
                row.principal_id,
                row.workspace_id,
                row.project_id,
                minimum_policy_version=row.policy_version,
            )
            refresh_used = replace(refresh, used=True)
            next_family = replace(family, generation=family.generation + 1)
            issued = self.token_service.issue(row.principal_id, session_id=row.session_id)
            issued_at = _utc(self.clock())
            next_row = replace(
                row,
                role=membership.role,
                policy_version=membership.policy_version,
                access_token_hash=_hash(issued.access_token_hash, "access token hash"),
                refresh_token_hash=_hash(issued.refresh_token_hash, "refresh token hash"),
                access_expires_at=issued_at + self.token_service.access_ttl,
                refresh_expires_at=issued_at + self.token_service.refresh_ttl,
                generation=next_family.generation,
            )
            next_refresh = AuthRefreshRow(
                issued.refresh_token_hash,
                row.session_id,
                row.family_id,
                next_family.generation,
                next_row.refresh_expires_at,
            )
            await _await(self.writer.update_refresh(session, self.row_factory.refresh_row(refresh_used), expected_used=False))
            await _await(self.writer.update_family(session, self.row_factory.family_row(next_family), expected_generation=family.generation))
            await _await(
                self.writer.update_session(
                    session,
                    self.row_factory.session_row(next_row),
                    expected_generation=row.generation,
                    expected_access_hash=row.access_token_hash,
                )
            )
            await _await(self.writer.insert_refresh(session, self.row_factory.refresh_row(next_refresh)))
            await self._emit(session, "refresh_rotated", next_row, family=next_family, generation=next_family.generation)
            return self._credentials(issued, next_row)

        result = await self._transaction(operation)
        if isinstance(result, _ReplayCommit):
            raise result.error
        return result

    rotate_refresh = refresh

    async def revoke_session(self, session_id: str, *, reason: str = "explicit") -> bool:
        session_id = _id(session_id, "ses", "session_id")

        async def operation(session: Any) -> bool:
            row = await _await(self.loader.load_session(session, session_id, for_update=True))
            if row is None or row.revoked_at is not None:
                return False
            row = _validate_session_row(row)
            family = await _await(self.loader.load_family(session, row.family_id, for_update=True))
            if family is not None:
                family = _validate_family_row(family)
            next_row = replace(row, revoked_at=_utc(self.clock()))
            await _await(
                self.writer.update_session(
                    session,
                    self.row_factory.session_row(next_row),
                    expected_generation=row.generation,
                    expected_access_hash=row.access_token_hash,
                )
            )
            await self._emit(session, "session_revoked", next_row, family=family, generation=row.generation, metadata={"reason": _safe_reason(reason)})
            return True

        return await self._transaction(operation)

    async def revoke_family(self, family_id: str, *, reason: str = "explicit") -> bool:
        family_id = _id(family_id, "rtf", "family_id")

        async def operation(session: Any) -> bool:
            family = await _await(self.loader.load_family(session, family_id, for_update=True))
            if family is None or family.revoked_at is not None:
                return False
            family = _validate_family_row(family)
            sessions = list(await _await(self.loader.list_family_sessions(session, family_id, for_update=True)))
            sessions = [_validate_session_row(row) for row in sessions]
            if any(row.family_id != family.family_id or row.principal_id != family.principal_id for row in sessions):
                raise AuthRepositoryValidationError("family session scope is inconsistent")
            revoked_at = _utc(self.clock())
            next_family = replace(family, revoked_at=revoked_at)
            await _await(self.writer.update_family(session, self.row_factory.family_row(next_family), expected_generation=family.generation))
            first: AuthSessionRow | None = None
            for row in sessions:
                first = first or row
                if row.revoked_at is None:
                    await _await(
                        self.writer.update_session(
                            session,
                            self.row_factory.session_row(replace(row, revoked_at=revoked_at)),
                            expected_generation=row.generation,
                            expected_access_hash=row.access_token_hash,
                        )
                    )
            await self._emit(session, "family_revoked", first, family=next_family, generation=family.generation, metadata={"reason": _safe_reason(reason)})
            return True

        return await self._transaction(operation)

    revoke_refresh_family = revoke_family

    async def hydrate(self) -> AuthPersistenceSnapshot:
        """Read all durable rows for restart/evidence without raw credentials."""

        async def operation(session: Any) -> AuthPersistenceSnapshot:
            list_families = getattr(self.loader, "list_families", None)
            list_sessions = getattr(self.loader, "list_sessions", None)
            list_refresh = getattr(self.loader, "list_refresh_tokens", None)
            list_audit = getattr(self.loader, "list_audit", None)
            list_outbox = getattr(self.loader, "list_outbox", None)
            loaders = (list_families, list_sessions, list_refresh, list_audit, list_outbox)
            if not all(callable(item) for item in loaders):
                raise AuthRepositoryValidationError("loader does not expose restart hydration")
            families = tuple(await _await(list_families(session)))
            sessions = tuple(await _await(list_sessions(session)))
            refresh_tokens = tuple(await _await(list_refresh(session)))
            audit = tuple(await _await(list_audit(session)))
            outbox = tuple(await _await(list_outbox(session)))
            return AuthPersistenceSnapshot(
                families=families,
                sessions=sessions,
                refresh_tokens=refresh_tokens,
                audit=audit,
                outbox=outbox,
            )

        snapshot = await self._transaction(operation)
        self._validate_snapshot(snapshot)
        return snapshot

    export_state = hydrate

    async def _revoke_family_tx(
        self,
        session: Any,
        family: AuthFamilyRow,
        source: AuthSessionRow | None,
        *,
        reason: str,
    ) -> None:
        sessions = list(await _await(self.loader.list_family_sessions(session, family.family_id, for_update=True)))
        sessions = [_validate_session_row(row) for row in sessions]
        if any(row.family_id != family.family_id or row.principal_id != family.principal_id for row in sessions):
            raise AuthRepositoryValidationError("family session scope is inconsistent")
        revoked_at = _utc(self.clock())
        next_family = family if family.revoked_at is not None else replace(family, revoked_at=revoked_at)
        if family.revoked_at is None:
            await _await(self.writer.update_family(session, self.row_factory.family_row(next_family), expected_generation=family.generation))
        first = source
        for row in sessions:
            first = first or row
            if row.revoked_at is None:
                await _await(
                    self.writer.update_session(
                        session,
                        self.row_factory.session_row(replace(row, revoked_at=revoked_at)),
                        expected_generation=row.generation,
                        expected_access_hash=row.access_token_hash,
                    )
                )
        await self._emit(session, "family_revoked", first, family=next_family, generation=next_family.generation, metadata={"reason": reason})

    async def _emit(
        self,
        session: Any,
        event_type: str,
        row: AuthSessionRow | None,
        *,
        family: AuthFamilyRow | None = None,
        generation: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        safe_metadata = copy.deepcopy(dict(metadata or {}))
        try:
            _validate_safe_metadata(safe_metadata)
        except Exception as exc:
            raise AuthRepositoryValidationError("unsafe auth audit metadata") from exc
        event = AuthAuditEvent(
            event_id=opaque_id("aev"),
            event_type=event_type,
            occurred_at=_utc(self.clock()),
            principal_id=row.principal_id if row else family.principal_id if family else None,
            session_id=row.session_id if row else None,
            family_id=family.family_id if family else row.family_id if row else None,
            workspace_id=row.workspace_id if row else None,
            project_id=row.project_id if row else None,
            generation=generation,
            metadata=safe_metadata,
        )
        outbox = AuthOutboxRow(
            outbox_id=opaque_id("obx"),
            event_id=event.event_id,
            event_type=event_type,
            aggregate_type="auth",
            aggregate_id=event.session_id or event.family_id or event.event_id,
            principal_id=event.principal_id,
            family_id=event.family_id,
            session_id=event.session_id,
            workspace_id=event.workspace_id,
            project_id=event.project_id,
            payload={"event_type": event_type, "generation": generation},
            created_at=event.occurred_at,
        )
        await _await(self.writer.insert_audit(session, self.row_factory.audit_row(event)))
        await _await(self.writer.insert_outbox(session, self.row_factory.outbox_row(outbox)))

    def _credentials(self, issued: IssuedSession, row: AuthSessionRow) -> IssuedCredentials:
        return IssuedCredentials(
            row.session_id,
            row.family_id,
            row.principal_id,
            row.workspace_id,
            row.project_id,
            row.generation,
            issued.access_token,
            issued.refresh_token,
            row.access_token_hash,
            row.refresh_token_hash,
            row.access_expires_at,
            row.refresh_expires_at,
        )

    def _digest(self, token: str, kind: str) -> str:
        if not isinstance(token, str) or len(token) < 20 or len(token) > 512 or any(char in token for char in "\r\n\x00"):
            raise AuthenticationError(f"invalid {kind} token")
        try:
            return _hash(self.token_service.digest(token), f"{kind} token hash")
        except Exception as exc:
            raise AuthenticationError(f"invalid {kind} token") from exc

    @staticmethod
    def _validate_snapshot(snapshot: AuthPersistenceSnapshot) -> None:
        if snapshot.schema_version != 1 or snapshot.token_hash != "hmac-sha256":
            raise AuthRepositoryValidationError("unsupported auth snapshot")
        families = {row.family_id: row for row in snapshot.families}
        sessions = {row.session_id: row for row in snapshot.sessions}
        if len(families) != len(snapshot.families) or len(sessions) != len(snapshot.sessions):
            raise AuthRepositoryValidationError("duplicate auth snapshot rows")
        for family in families.values():
            _id(family.family_id, "rtf", "family_id")
            _id(family.principal_id, "prn", "principal_id")
            _generation(family.generation, "family generation")
        active: dict[str, str] = {}
        for row in sessions.values():
            row = _validate_session_row(row)
            _id(row.session_id, "ses", "session_id")
            _id(row.family_id, "rtf", "family_id")
            _id(row.principal_id, "prn", "principal_id")
            _id(row.workspace_id, "wsp", "workspace_id")
            _optional_id(row.project_id, "prj", "project_id")
            family = families.get(row.family_id)
            if family is None or family.principal_id != row.principal_id or row.generation != family.generation:
                raise AuthRepositoryValidationError("session/family snapshot link is invalid")
            _hash(row.access_token_hash, "access token hash")
            _hash(row.refresh_token_hash, "refresh token hash")
            _generation(row.generation, "session generation")
            _generation(row.policy_version, "policy version", minimum=1)
            _role(row.role)
        refreshes = {row.token_hash: row for row in snapshot.refresh_tokens}
        if len(refreshes) != len(snapshot.refresh_tokens):
            raise AuthRepositoryValidationError("duplicate refresh snapshot rows")
        for refresh in refreshes.values():
            refresh = _validate_refresh_row(refresh)
            _hash(refresh.token_hash, "refresh token hash")
            _id(refresh.session_id, "ses", "refresh session_id")
            _id(refresh.family_id, "rtf", "refresh family_id")
            row = sessions.get(refresh.session_id)
            family = families.get(refresh.family_id)
            if row is None or family is None or row.family_id != refresh.family_id or family.principal_id != row.principal_id:
                raise AuthRepositoryValidationError("refresh snapshot link is invalid")
            if type(refresh.used) is not bool or refresh.generation > family.generation or refresh.generation > row.generation:
                raise AuthRepositoryValidationError("refresh snapshot generation is invalid")
            if refresh.used and refresh.generation >= family.generation:
                raise AuthRepositoryValidationError("used refresh has current generation")
            if not refresh.used:
                if refresh.generation != family.generation or refresh.generation != row.generation or row.session_id in active:
                    raise AuthRepositoryValidationError("current refresh snapshot is invalid")
                active[row.session_id] = refresh.token_hash
        for row in sessions.values():
            if active.get(row.session_id) != row.refresh_token_hash:
                raise AuthRepositoryValidationError("session current refresh is missing")
        for event in snapshot.audit:
            _id(event.event_id, "aev", "audit event_id")
            if not isinstance(event.event_type, str) or not event.event_type or len(event.event_type) > 80 or any(char in event.event_type for char in "\r\n\x00"):
                raise AuthRepositoryValidationError("audit event type is invalid")
            try:
                _validate_safe_metadata(event.event_type, field_name="audit event_type")
            except Exception as exc:
                raise AuthRepositoryValidationError("audit event type is unsafe") from exc
            principal_id = _optional_id(event.principal_id, "prn", "audit principal_id")
            session_id = _optional_id(event.session_id, "ses", "audit session_id")
            family_id = _optional_id(event.family_id, "rtf", "audit family_id")
            workspace_id = _optional_id(event.workspace_id, "wsp", "audit workspace_id")
            project_id = _optional_id(event.project_id, "prj", "audit project_id")
            session = sessions.get(session_id) if session_id else None
            family = families.get(family_id) if family_id else None
            if session_id and (session is None or family_id is None or principal_id != session.principal_id or workspace_id != session.workspace_id or project_id != session.project_id):
                raise AuthRepositoryValidationError("audit session scope is invalid")
            if family_id and (family is None or principal_id != family.principal_id):
                raise AuthRepositoryValidationError("audit family scope is invalid")
            if event.generation is not None:
                _generation(event.generation, "audit generation")
                if (session is not None and event.generation > session.generation) or (family is not None and event.generation > family.generation):
                    raise AuthRepositoryValidationError("audit generation is ahead of state")
            _validate_safe_metadata(event.metadata)
        for outbox in snapshot.outbox:
            _id(outbox.outbox_id, "obx", "outbox_id")
            _id(outbox.event_id, "aev", "outbox event_id")
            if not isinstance(outbox.event_type, str) or not outbox.event_type or len(outbox.event_type) > 80:
                raise AuthRepositoryValidationError("outbox event type is invalid")
            _validate_safe_metadata(outbox.event_type, field_name="outbox event_type")
            _validate_safe_metadata(outbox.payload)


PostgresAuthRepository = SqlAlchemyAuthRepository
AuthRepository = SqlAlchemyAuthRepository


__all__ = [
    "AuthFamilyRow",
    "AuthOutboxRow",
    "AuthPersistenceSnapshot",
    "AuthRefreshRow",
    "AuthRepository",
    "AuthRepositoryConflict",
    "AuthRepositoryError",
    "AuthRepositoryNotFound",
    "AuthRepositoryTransactionError",
    "AuthRepositoryValidationError",
    "AuthRowFactory",
    "AuthRowLoader",
    "AuthRowWriter",
    "AuthSessionFactory",
    "AuthSessionRow",
    "IdentityAuthRowFactory",
    "PostgresAuthRepository",
    "SqlAlchemyAuthRepository",
]
