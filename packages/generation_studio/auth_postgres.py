"""PostgreSQL-backed authentication lifecycle.

The in-memory lifecycle in :mod:`auth_lifecycle` is useful for deterministic
HTTP tests, but production authentication must survive an API restart and
must serialize refresh rotation across workers.  This module owns that
durable boundary:

* Studio access/refresh credentials are stored only as HMAC digests;
  the optional external consumer grant is private to its session row;
* refresh rows and their family/session rows are locked in one transaction;
* consumed refresh generations remain queryable for reuse detection;
* a replay revokes every session and refresh row in the family before the
  error is returned; and
* membership/role/policy are always resolved from server-owned rows (or an
  explicitly injected server callback), never from request fields.

``PostgresAuthLifecycle`` owns transaction boundaries around
``AuthPostgresRepository``.  The repository itself accepts an
``AsyncSession`` so callers that already have a larger transaction can use
the same row-locking primitives without a process-local credential cache.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable, Iterable, Mapping
from datetime import datetime, timezone
from typing import Any, Protocol, TypeVar

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .aoitalk_auth_receiver import PrivateConsumerGrant
from .auth_lifecycle import (
    AuthenticatedContext,
    AuthLifecycleError,
    InvalidRefreshToken,
    IssuedCredentials,
    MembershipResolver,
    RefreshReuseDetected,
    ScopeDenied,
    ScopeMembership,
    TokenExpired,
)
from .domain import MembershipRole, ScopeContext, body_digest, opaque_id
from .models import (
    AuthRevocationReceipt,
    Principal,
    Project,
    ProjectMembership,
    RefreshTokenFamily,
    RefreshTokenRecord,
    Session,
    WorkspaceMembership,
)
from .security import AuthContext, AuthenticationError, TokenService


Clock = Callable[[], datetime]
T = TypeVar("T")

_OPAQUE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{8,160}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"^(?:sta|str)_[A-Za-z0-9_-]{8,256}$")


class AuthPostgresError(AuthLifecycleError):
    """Base error for the durable auth repository."""


class AuthRevocationConflict(AuthPostgresError):
    """A scoped idempotency key was reused with a different request body."""


class PrincipalNotFound(AuthPostgresError):
    """The bootstrap resolver returned a principal absent from Studio DB."""


class MembershipNotFound(ScopeDenied):
    """A principal has no active membership for the requested scope."""


class AuthMembershipResolver(Protocol):
    """Server-owned membership callback used by tests or policy services."""

    def __call__(
        self, principal_id: str, workspace_id: str, project_id: str | None
    ) -> ScopeMembership | MembershipRole | str | Mapping[str, Any] | None:
        ...


def _utc(value: datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _validate_id(value: str, prefix: str, name: str, *, nullable: bool = False) -> str | None:
    if value is None and nullable:
        return None
    if not isinstance(value, str) or _OPAQUE_ID_RE.fullmatch(value) is None or not value.startswith(f"{prefix}_"):
        raise AuthLifecycleError(f"{name} is not a valid opaque Studio identifier")
    if any(char in value for char in "\r\n\x00"):
        raise AuthLifecycleError(f"{name} contains an unsafe character")
    return value


def _safe_token(value: str, kind: str) -> str:
    if not isinstance(value, str) or _TOKEN_RE.fullmatch(value) is None:
        raise AuthenticationError(f"invalid {kind} token")
    return value


def _safe_hash(value: str, field: str) -> str:
    if not isinstance(value, str) or _HEX64_RE.fullmatch(value) is None:
        raise AuthPostgresError(f"persisted {field} is malformed")
    return value


def _safe_reason(reason: str) -> str:
    if not isinstance(reason, str) or not reason or len(reason) > 80:
        return "explicit"
    # Reasons are metadata only.  Keep control characters and token-looking
    # values out of audit/logging integrations that may consume this value.
    if any(char in reason for char in "\r\n\x00"):
        return "redacted"
    if re.search(r"token|secret|password|authorization|credential|cookie|api[_-]?key", reason, re.I):
        return "redacted"
    if re.search(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[/\\])\.\.?[/\\])", reason):
        return "redacted"
    return reason


async def _maybe_await(value: T | Awaitable[T]) -> T:
    if inspect.isawaitable(value):
        return await value
    return value


def _scalar_one_or_none(result: Any) -> Any:
    """Read SQLAlchemy results while remaining friendly to fake sessions."""

    method = getattr(result, "scalar_one_or_none", None)
    if callable(method):
        return method()
    scalars = getattr(result, "scalars", None)
    if callable(scalars):
        rows = scalars()
        first = getattr(rows, "first", None)
        if callable(first):
            return first()
    first = getattr(result, "first", None)
    if callable(first):
        row = first()
        if row is None:
            return None
        return row[0] if isinstance(row, tuple) and len(row) == 1 else row
    return None


def _first_pair(result: Any) -> tuple[Any, Any] | None:
    first = getattr(result, "first", None)
    if callable(first):
        row = first()
    else:
        row = None
    if row is None:
        return None
    if isinstance(row, tuple) and len(row) >= 2:
        return row[0], row[1]
    # SQLAlchemy Row supports positional indexing but isn't a tuple on all
    # versions.  Keep this branch intentionally narrow and fail closed.
    try:
        return row[0], row[1]
    except (IndexError, KeyError, TypeError):
        return None


class AuthPostgresRepository:
    """One-transaction auth operations over a PostgreSQL ``AsyncSession``."""

    def __init__(
        self,
        session: AsyncSession,
        token_service: TokenService,
        *,
        clock: Clock | None = None,
        membership_resolver: AuthMembershipResolver | MembershipResolver | None = None,
        default_scope_resolver: Callable[[str], Any] | None = None,
        role_policy: Mapping[str, Iterable[MembershipRole | str]]
        | Callable[[str, ScopeMembership], bool]
        | None = None,
    ) -> None:
        self.session = session
        self.token_service = token_service
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.membership_resolver = membership_resolver
        self.default_scope_resolver = default_scope_resolver
        self.role_policy = role_policy

    # ------------------------------------------------------------------
    # server-owned membership and scope
    # ------------------------------------------------------------------

    async def resolve_membership(
        self, principal_id: str, workspace_id: str, project_id: str | None
    ) -> ScopeMembership:
        principal_id = _validate_id(principal_id, "prn", "principal_id")  # type: ignore[assignment]
        workspace_id = _validate_id(workspace_id, "wsp", "workspace_id")  # type: ignore[assignment]
        project_id = _validate_id(project_id, "prj", "project_id", nullable=True)

        if self.membership_resolver is not None:
            resolved = await _maybe_await(self.membership_resolver(principal_id, workspace_id, project_id))
            if resolved is None:
                raise MembershipNotFound("membership is missing")
            try:
                return ScopeMembership.from_value(
                    resolved,
                    principal_id=principal_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                )
            except ScopeDenied:
                raise
            except Exception as exc:
                raise ScopeDenied("membership is malformed") from exc

        workspace = await self.session.scalar(
            select(WorkspaceMembership).where(
                WorkspaceMembership.principal_id == principal_id,
                WorkspaceMembership.workspace_id == workspace_id,
            )
        )
        if workspace is None:
            raise MembershipNotFound("workspace membership is missing")

        role = workspace.role
        if project_id is not None:
            project_row = await self.session.scalar(
                select(Project).where(
                    Project.id == project_id,
                    Project.workspace_id == workspace_id,
                    Project.archived.is_(False),
                )
            )
            if project_row is None:
                raise MembershipNotFound("project is unavailable")
            project = await self.session.scalar(
                select(ProjectMembership).where(
                    ProjectMembership.principal_id == principal_id,
                    ProjectMembership.workspace_id == workspace_id,
                    ProjectMembership.project_id == project_id,
                )
            )
            if project is None:
                raise MembershipNotFound("project membership is missing")
            role = project.role
        try:
            membership = ScopeMembership(
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                role=MembershipRole(role),
                policy_version=int(workspace.policy_version),
            )
        except (TypeError, ValueError) as exc:
            raise ScopeDenied("persisted membership is malformed") from exc
        return membership

    async def resolve_default_scope(self, principal_id: str) -> ScopeMembership:
        """Resolve exactly one server-owned default scope for a principal.

        A launcher may supply a validated callback for a configured initial
        workspace/project.  Without one, derive candidates from durable
        memberships and reject missing or ambiguous results.  The API never
        chooses the first row, because that would turn a multi-tenant
        principal into an implicit cross-scope grant.
        """

        principal_id = _validate_id(principal_id, "prn", "principal_id")  # type: ignore[assignment]
        resolver = self.default_scope_resolver
        if resolver is not None:
            value = await _maybe_await(resolver(principal_id))
            if value is None:
                raise MembershipNotFound("default scope is missing")
            if isinstance(value, (list, tuple, set, frozenset)):
                values = list(value)
                if len(values) != 1:
                    raise ScopeDenied("default scope is not unique")
                value = values[0]
            if isinstance(value, ScopeMembership):
                return await self.resolve_membership(principal_id, value.workspace_id, value.project_id)
            if isinstance(value, Mapping):
                workspace_id = value.get("workspace_id")
                project_id = value.get("project_id")
                if not isinstance(workspace_id, str):
                    raise ScopeDenied("default workspace_id is missing")
                if project_id is not None and not isinstance(project_id, str):
                    raise ScopeDenied("default project_id is malformed")
                return await self.resolve_membership(principal_id, workspace_id, project_id)
            raise ScopeDenied("default scope value is malformed")

        workspace_rows = list(
            (
                await self.session.scalars(
                    select(WorkspaceMembership).where(WorkspaceMembership.principal_id == principal_id)
                )
            ).all()
        )
        if not workspace_rows:
            raise MembershipNotFound("workspace membership is missing")
        project_rows = list(
            (
                await self.session.scalars(
                    select(ProjectMembership).where(ProjectMembership.principal_id == principal_id)
                )
            ).all()
        )
        project_keys = {(row.workspace_id, row.project_id) for row in project_rows}
        projects: dict[tuple[str, str], Project] = {}
        if project_keys:
            project_rows_db = list(
                (
                    await self.session.scalars(
                        select(Project).where(
                            Project.id.in_([project_id for _workspace_id, project_id in project_keys]),
                            Project.workspace_id.in_([workspace_id for workspace_id, _project_id in project_keys]),
                            Project.archived.is_(False),
                        )
                    )
                ).all()
            )
            projects = {(row.workspace_id, row.id): row for row in project_rows_db}
        candidates: list[ScopeMembership] = []
        for workspace in workspace_rows:
            scoped_projects = [
                row for row in project_rows
                if row.workspace_id == workspace.workspace_id and (row.workspace_id, row.project_id) in projects
            ]
            if scoped_projects:
                for project in scoped_projects:
                    candidates.append(
                        ScopeMembership(
                            principal_id=principal_id,
                            workspace_id=workspace.workspace_id,
                            project_id=project.project_id,
                            role=project.role,
                            policy_version=int(workspace.policy_version),
                        )
                    )
            elif not any(row.workspace_id == workspace.workspace_id for row in project_rows):
                candidates.append(
                    ScopeMembership(
                        principal_id=principal_id,
                        workspace_id=workspace.workspace_id,
                        project_id=None,
                        role=workspace.role,
                        policy_version=int(workspace.policy_version),
                    )
                )
        if len(candidates) != 1:
            raise ScopeDenied("default scope is not unique")
        return candidates[0]

    async def _principal_locked(self, principal_id: str) -> Principal:
        statement = (
            select(Principal)
            .where(Principal.id == principal_id)
            .with_for_update()
        )
        principal = await self.session.scalar(statement)
        if principal is None:
            raise PrincipalNotFound("principal is not provisioned in Studio")
        if bool(principal.disabled):
            raise AuthenticationError("principal is disabled")
        return principal

    async def _family_locked(self, family_id: str) -> RefreshTokenFamily | None:
        statement = (
            select(RefreshTokenFamily)
            .where(RefreshTokenFamily.id == family_id)
            .with_for_update()
        )
        return await self.session.scalar(statement)

    async def _session_locked(self, session_id: str) -> Session | None:
        statement = select(Session).where(Session.id == session_id).with_for_update()
        return await self.session.scalar(statement)

    async def _refresh_record_locked(self, digest: str) -> RefreshTokenRecord | None:
        statement = (
            select(RefreshTokenRecord)
            .where(RefreshTokenRecord.token_hash == digest)
            .with_for_update()
        )
        return await self.session.scalar(statement)

    async def _refresh_record(self, digest: str) -> RefreshTokenRecord | None:
        """Read a refresh digest without taking a lock.

        ``refresh`` uses this first only to discover the family/session keys;
        it then acquires locks in the global order family -> session -> token
        record.  That ordering matches family/session revocation and avoids a
        refresh/revoke deadlock under concurrent requests.
        """

        return await self.session.scalar(
            select(RefreshTokenRecord).where(RefreshTokenRecord.token_hash == digest)
        )

    @staticmethod
    def _scope_from(session_row: Session, membership: ScopeMembership) -> ScopeContext:
        try:
            return ScopeContext(
                principal_id=session_row.principal_id,
                session_id=session_row.id,
                workspace_id=session_row.workspace_id or "",
                project_id=session_row.project_id,
                role=membership.role,
                policy_version=membership.policy_version,
            )
        except Exception as exc:
            raise ScopeDenied("persisted session scope is malformed") from exc

    def _check_requested_scope(
        self, row: Session, workspace_id: str | None, project_id: str | None
    ) -> None:
        if workspace_id is not None:
            _validate_id(workspace_id, "wsp", "workspace_id")
            if row.workspace_id != workspace_id:
                raise ScopeDenied("workspace is outside the session scope")
        if project_id is not None:
            _validate_id(project_id, "prj", "project_id")
            if row.project_id != project_id:
                raise ScopeDenied("project is outside the session scope")

    def _require_policy(self, operation: str | None, membership: ScopeMembership) -> None:
        if operation is None or self.role_policy is None:
            return
        if isinstance(self.role_policy, Mapping):
            roles = self.role_policy.get(operation)
            allowed = roles is not None and membership.role in {
                role if isinstance(role, MembershipRole) else MembershipRole(str(role))
                for role in roles
            }
        else:
            allowed = bool(self.role_policy(operation, membership))
        if not allowed:
            raise ScopeDenied("role policy denied the operation")

    # ------------------------------------------------------------------
    # issue and access resolution
    # ------------------------------------------------------------------

    async def issue(
        self,
        principal_id: str,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> IssuedCredentials:
        """Issue one session/family after resolving server-side membership."""

        principal_id = _validate_id(principal_id, "prn", "principal_id")  # type: ignore[assignment]
        if workspace_id is None:
            if project_id is not None:
                raise ScopeDenied("project scope cannot be selected without a workspace")
        else:
            workspace_id = _validate_id(workspace_id, "wsp", "workspace_id")  # type: ignore[assignment]
            project_id = _validate_id(project_id, "prj", "project_id", nullable=True)

        # Locking the principal serializes disable/revoke with issuance.  The
        # membership lookup is server-owned; no role/policy argument is
        # accepted from the API caller.
        await self._principal_locked(principal_id)
        if workspace_id is None:
            default_membership = await self.resolve_default_scope(principal_id)
            workspace_id = default_membership.workspace_id
            project_id = default_membership.project_id
        membership = await self.resolve_membership(principal_id, workspace_id, project_id)
        family_id = opaque_id("rtf")
        issued = self.token_service.issue(principal_id)
        access_expires_at = _utc(issued.access_expires_at)
        refresh_expires_at = _utc(issued.refresh_expires_at)
        family = RefreshTokenFamily(id=family_id, principal_id=principal_id, generation=0)
        session_row = Session(
            id=issued.session_id,
            principal_id=principal_id,
            refresh_family_id=family_id,
            access_token_hash=_safe_hash(issued.access_token_hash, "access token hash"),
            refresh_token_hash=_safe_hash(issued.refresh_token_hash, "refresh token hash"),
            workspace_id=workspace_id,
            project_id=project_id,
            access_expires_at=access_expires_at,
            refresh_expires_at=refresh_expires_at,
            # Foundation compatibility; access is the short-lived credential.
            expires_at=access_expires_at,
            policy_version=membership.policy_version,
        )
        refresh_row = RefreshTokenRecord(
            token_hash=_safe_hash(issued.refresh_token_hash, "refresh token hash"),
            session_id=issued.session_id,
            refresh_family_id=family_id,
            generation=0,
            expires_at=refresh_expires_at,
        )
        # Flush each parent before adding the next dependent row.  These
        # models intentionally do not declare ORM relationships, so the unit
        # of work is free to order INSERTs by mapper/table discovery rather
        # than by the database foreign-key graph.  In particular, inserting
        # ``refresh_token_records`` before ``sessions`` violates its
        # ``session_id -> sessions.id`` FK on PostgreSQL.  Staging the flushes
        # keeps all writes in this transaction while making the dependency
        # order explicit (family -> session -> refresh record).
        self.session.add(family)
        await self.session.flush()
        self.session.add(session_row)
        await self.session.flush()
        self.session.add(refresh_row)
        # Ensure database constraints (including duplicate digest/family IDs)
        # are observed before returning plaintext credentials to the caller.
        await self.session.flush()
        return IssuedCredentials(
            session_id=issued.session_id,
            family_id=family_id,
            principal_id=principal_id,
            workspace_id=workspace_id,
            project_id=project_id,
            generation=0,
            access_token=issued.access_token,
            refresh_token=issued.refresh_token,
            access_token_hash=issued.access_token_hash,
            refresh_token_hash=issued.refresh_token_hash,
            access_expires_at=access_expires_at,
            refresh_expires_at=refresh_expires_at,
        )

    issue_session = issue

    async def authenticate_access(
        self,
        access_token: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        operation: str | None = None,
    ) -> AuthenticatedContext:
        """Resolve a Bearer digest and re-check current membership/policy."""

        access_token = _safe_token(access_token, "access")
        digest = _safe_hash(self.token_service.digest(access_token), "access token hash")
        statement = (
            select(Session, Principal)
            .join(Principal, Principal.id == Session.principal_id)
            .where(Session.access_token_hash == digest)
        )
        pair = _first_pair(await self.session.execute(statement))
        if pair is None:
            raise AuthenticationError("invalid session")
        row, principal = pair
        if bool(principal.disabled):
            raise AuthenticationError("principal is disabled")
        family = await self.session.scalar(
            select(RefreshTokenFamily).where(RefreshTokenFamily.id == row.refresh_family_id)
        )
        if family is None or family.revoked_at is not None or row.revoked_at is not None:
            raise AuthenticationError("session is revoked")
        access_expires_at = getattr(row, "access_expires_at", None) or getattr(row, "expires_at", None)
        if access_expires_at is None or _utc(access_expires_at) <= _utc(self.clock()):
            raise TokenExpired("access token is expired")
        # Constant-time digest check even though the indexed lookup already
        # matched, protecting callers that supply a custom/fake session.
        try:
            self.token_service.verify_digest(
                access_token,
                row.access_token_hash,
                _utc(access_expires_at),
                row.revoked_at,
            )
        except AuthenticationError:
            raise
        self._check_requested_scope(row, workspace_id, project_id)
        membership = await self.resolve_membership(row.principal_id, row.workspace_id or "", row.project_id)
        if membership.policy_version < int(row.policy_version):
            raise ScopeDenied("membership policy version is stale")
        self._require_policy(operation, membership)
        scope = self._scope_from(row, membership)
        return AuthenticatedContext(
            principal_id=row.principal_id,
            session_id=row.id,
            family_id=row.refresh_family_id,
            generation=int(family.generation),
            expires_at=_utc(access_expires_at),
            scope=scope,
            refresh_expires_at=_utc(row.refresh_expires_at),
        )

    resolve_access = authenticate_access
    validate_access = authenticate_access

    async def switch_project(self, session_id: str, project_id: str) -> AuthenticatedContext:
        """Atomically switch an active session within its current workspace.

        The target membership is resolved from durable rows (or the injected
        server-owned resolver); no workspace or role supplied by a browser is
        accepted.  The existing access/refresh hashes remain valid while the
        session scope row is updated under a lock.
        """

        session_id = _validate_id(session_id, "ses", "session_id")  # type: ignore[assignment]
        project_id = _validate_id(project_id, "prj", "project_id")  # type: ignore[assignment]
        unlocked = await self.session.scalar(select(Session).where(Session.id == session_id))
        if unlocked is None:
            raise AuthenticationError("invalid session")
        family = await self._family_locked(unlocked.refresh_family_id)
        row = await self._session_locked(session_id)
        if row is None or family is None:
            raise AuthenticationError("invalid session")
        if row.refresh_family_id != family.id or row.principal_id != family.principal_id:
            raise AuthenticationError("session scope links are inconsistent")
        if family.revoked_at is not None or row.revoked_at is not None:
            raise AuthenticationError("session is revoked")
        principal = await self.session.scalar(select(Principal).where(Principal.id == row.principal_id))
        if principal is None or bool(principal.disabled):
            raise AuthenticationError("principal is disabled")
        access_expires_at = getattr(row, "access_expires_at", None) or getattr(row, "expires_at", None)
        if access_expires_at is None or _utc(access_expires_at) <= _utc(self.clock()):
            raise TokenExpired("access token is expired")
        workspace_id = row.workspace_id
        if workspace_id is None:
            raise ScopeDenied("session workspace is unavailable")
        membership = await self.resolve_membership(row.principal_id, workspace_id, project_id)
        row.project_id = project_id
        row.policy_version = membership.policy_version
        await self.session.flush()
        return AuthenticatedContext(
            principal_id=row.principal_id,
            session_id=row.id,
            family_id=row.refresh_family_id,
            generation=int(family.generation),
            expires_at=_utc(access_expires_at),
            scope=self._scope_from(row, membership),
            refresh_expires_at=_utc(row.refresh_expires_at),
        )

    async def authenticate(self, authorization: str | None, **kwargs: Any) -> AuthenticatedContext:
        if not authorization or not authorization.startswith("Bearer "):
            raise AuthenticationError("Bearer authentication is required")
        token = authorization[7:].strip()
        if not token:
            raise AuthenticationError("Bearer authentication is required")
        return await self.authenticate_access(token, **kwargs)

    async def resolve(self, authorization: str | None, **kwargs: Any) -> AuthContext:
        """``ScopeResolver`` adapter returning the shared ``AuthContext``."""

        return (await self.authenticate(authorization, **kwargs)).as_auth_context()

    # ------------------------------------------------------------------
    # refresh rotation
    # ------------------------------------------------------------------

    async def refresh(
        self,
        refresh_token: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> IssuedCredentials:
        """Rotate a single-use refresh row under family/session locks."""

        refresh_token = _safe_token(refresh_token, "refresh")
        digest = _safe_hash(self.token_service.digest(refresh_token), "refresh token hash")
        record = await self._refresh_record(digest)
        if record is None:
            raise InvalidRefreshToken("invalid refresh token")
        family = await self._family_locked(record.refresh_family_id)
        session_row = await self._session_locked(record.session_id)
        # Re-read under the lock after family/session ordering.  Another
        # rotation may have consumed the first snapshot while we waited.
        record = await self._refresh_record_locked(digest)
        if record is None:
            raise InvalidRefreshToken("invalid refresh token")
        if session_row is None or family is None:
            raise InvalidRefreshToken("invalid refresh session")
        if session_row.refresh_family_id != family.id or session_row.principal_id != family.principal_id:
            raise InvalidRefreshToken("refresh scope links are inconsistent")
        principal = await self.session.scalar(select(Principal).where(Principal.id == session_row.principal_id))
        if principal is None or bool(principal.disabled):
            raise AuthenticationError("principal is disabled")
        if family.revoked_at is not None or session_row.revoked_at is not None:
            raise InvalidRefreshToken("refresh family is revoked")

        # Check caller-supplied scope before consuming a token.  A rejected
        # cross-tenant request therefore leaves the current generation valid.
        self._check_requested_scope(session_row, workspace_id, project_id)

        if record.revoked_at is not None:
            raise InvalidRefreshToken("refresh token is revoked")
        if record.used_at is not None or int(record.generation) != int(family.generation):
            # Reuse is a security event.  Persist the family-wide revocation
            # and let the lifecycle wrapper commit even though this method
            # raises to the HTTP boundary.
            await self._revoke_family_locked(family, reason="refresh_reuse_detected")
            error = RefreshReuseDetected("refresh token reuse revoked the family")
            setattr(error, "commit_required", True)
            raise error

        now = _utc(self.clock())
        if _utc(record.expires_at) <= now or _utc(
            getattr(session_row, "refresh_expires_at", record.expires_at)
        ) <= now:
            raise TokenExpired("refresh token is expired")

        membership = await self.resolve_membership(
            session_row.principal_id, session_row.workspace_id or "", session_row.project_id
        )
        if membership.policy_version < int(session_row.policy_version):
            raise ScopeDenied("membership policy version is stale")
        issued = self.token_service.issue(session_row.principal_id, session_id=session_row.id)
        new_generation = int(family.generation) + 1
        access_expires_at = _utc(issued.access_expires_at)
        refresh_expires_at = _utc(issued.refresh_expires_at)

        # Mark old history before replacing the current digest.  All writes
        # are part of the caller's transaction and are guarded by row locks.
        record.used_at = now
        family.generation = new_generation
        session_row.access_token_hash = _safe_hash(issued.access_token_hash, "access token hash")
        session_row.refresh_token_hash = _safe_hash(issued.refresh_token_hash, "refresh token hash")
        session_row.access_expires_at = access_expires_at
        session_row.refresh_expires_at = refresh_expires_at
        session_row.expires_at = access_expires_at
        session_row.policy_version = membership.policy_version
        self.session.add(
            RefreshTokenRecord(
                token_hash=_safe_hash(issued.refresh_token_hash, "refresh token hash"),
                session_id=session_row.id,
                refresh_family_id=family.id,
                generation=new_generation,
                expires_at=refresh_expires_at,
            )
        )
        await self.session.flush()
        return IssuedCredentials(
            session_id=session_row.id,
            family_id=family.id,
            principal_id=session_row.principal_id,
            workspace_id=session_row.workspace_id or "",
            project_id=session_row.project_id,
            generation=new_generation,
            access_token=issued.access_token,
            refresh_token=issued.refresh_token,
            access_token_hash=issued.access_token_hash,
            refresh_token_hash=issued.refresh_token_hash,
            access_expires_at=access_expires_at,
            refresh_expires_at=refresh_expires_at,
        )

    rotate_refresh = refresh

    # ------------------------------------------------------------------
    # revocation
    # ------------------------------------------------------------------

    async def _revoke_family_locked(self, family: RefreshTokenFamily, *, reason: str) -> None:
        if family.revoked_at is None:
            family.revoked_at = _utc(self.clock())
        # ``with_for_update`` is required here: a concurrent rotation must
        # not issue a new digest after family revocation.
        session_result = await self.session.execute(
            select(Session).where(Session.refresh_family_id == family.id).with_for_update()
        )
        sessions = list(getattr(session_result, "scalars", lambda: ())())
        for row in sessions:
            if row.revoked_at is None:
                row.revoked_at = family.revoked_at
        record_result = await self.session.execute(
            select(RefreshTokenRecord)
            .where(RefreshTokenRecord.refresh_family_id == family.id)
            .with_for_update()
        )
        records = list(getattr(record_result, "scalars", lambda: ())())
        for record in records:
            if record.revoked_at is None:
                record.revoked_at = family.revoked_at
        # ``reason`` is accepted only as bounded metadata for callers that
        # attach their own audit event; it is never persisted with a token.
        _safe_reason(reason)

    async def revoke_session(
        self,
        session_id: str,
        *,
        reason: str = "explicit",
        principal_id: str | None = None,
        actor_principal_id: str | None = None,
    ) -> bool:
        session_id = _validate_id(session_id, "ses", "session_id")  # type: ignore[assignment]
        owner = actor_principal_id or principal_id
        # Acquire the family lock before the session lock, matching refresh
        # and family revocation.  The first read is only key discovery.
        unlocked_row = await self.session.scalar(select(Session).where(Session.id == session_id))
        if unlocked_row is None:
            return False
        await self._family_locked(unlocked_row.refresh_family_id)
        row = await self._session_locked(session_id)
        if row is None:
            return False
        if owner is not None and row.principal_id != _validate_id(owner, "prn", "principal_id"):
            raise ScopeDenied("session is outside the principal scope")
        if row.revoked_at is not None:
            return False
        row.revoked_at = _utc(self.clock())
        refresh_result = await self.session.execute(
            select(RefreshTokenRecord)
            .where(RefreshTokenRecord.session_id == row.id)
            .with_for_update()
        )
        for record in list(getattr(refresh_result, "scalars", lambda: ())()):
            if record.revoked_at is None:
                record.revoked_at = row.revoked_at
        _safe_reason(reason)
        await self.session.flush()
        return True

    async def revoke_family(
        self,
        family_id: str,
        *,
        reason: str = "explicit",
        principal_id: str | None = None,
        actor_principal_id: str | None = None,
    ) -> bool:
        family_id = _validate_id(family_id, "rtf", "family_id")  # type: ignore[assignment]
        owner = actor_principal_id or principal_id
        family = await self._family_locked(family_id)
        if family is None:
            return False
        if owner is not None and family.principal_id != _validate_id(owner, "prn", "principal_id"):
            raise ScopeDenied("refresh family is outside the principal scope")
        already = family.revoked_at is not None
        await self._revoke_family_locked(family, reason=reason)
        await self.session.flush()
        return not already

    async def revoke_family_by_refresh_token(
        self,
        refresh_token: str,
        *,
        reason: str = "explicit",
    ) -> bool:
        """Revoke a refresh family by credential, without performing rotation.

        This is the dedicated browser sign-out boundary.  The refresh digest
        locates a retained history row, then the family lock serializes this
        mutation with an in-flight rotation.  If rotation wins the lock, the
        new generation is included by ``_revoke_family_locked``; if sign-out
        wins, refresh observes the revoked family and cannot issue a token.
        Consumed/expired rows remain valid lookup keys for this operation so a
        client-side abort after a server-side rotation still revokes the full
        family.  No credential value is persisted or returned.
        """

        refresh_token = _safe_token(refresh_token, "refresh")
        digest = _safe_hash(self.token_service.digest(refresh_token), "refresh token hash")
        # Discover the lock key without locking; _family_locked is the first
        # lock in both refresh and family-revocation paths and prevents a
        # family/session deadlock under concurrent requests.
        record = await self._refresh_record(digest)
        if record is None:
            raise InvalidRefreshToken("invalid refresh token")
        family = await self._family_locked(record.refresh_family_id)
        # Keep the same family -> session -> refresh-record order as refresh
        # and the existing explicit revoke paths; taking the record lock first
        # would permit a cross-request deadlock.
        session_row = await self._session_locked(record.session_id)
        locked_record = await self._refresh_record_locked(digest)
        if family is None or locked_record is None or session_row is None:
            raise InvalidRefreshToken("invalid refresh session")
        if locked_record.refresh_family_id != family.id:
            raise InvalidRefreshToken("refresh scope links are inconsistent")
        if session_row.id != locked_record.session_id or session_row.refresh_family_id != family.id or session_row.principal_id != family.principal_id:
            raise InvalidRefreshToken("refresh scope links are inconsistent")
        already = family.revoked_at is not None
        await self._revoke_family_locked(family, reason=reason)
        await self.session.flush()
        return not already

    # Alias for adapters that name the operation after the browser action.
    sign_out = revoke_family_by_refresh_token

    revoke_refresh_family = revoke_family

    async def revoke_with_receipt(
        self,
        *,
        action: str,
        target_id: str,
        principal_id: str,
        workspace_id: str,
        project_id: str | None,
        idempotency_key: str,
        reason: str = "explicit",
    ) -> dict[str, Any]:
        """Revoke a scoped target and persist an idempotent public receipt.

        The request digest covers action, target, scope, idempotency key and
        bounded reason.  A second request with the same scoped idempotency key
        but a different body raises ``AuthRepositoryConflict``-style
        ``AuthPostgresError``; callers map that typed conflict to HTTP 409.
        The returned mapping intentionally contains only the seven fields in
        ``auth-revocation-receipt.schema.json``.
        """

        if action not in {"session", "family"}:
            raise AuthLifecycleError("invalid revocation action")
        principal_id = _validate_id(principal_id, "prn", "principal_id")  # type: ignore[assignment]
        workspace_id = _validate_id(workspace_id, "wsp", "workspace_id")  # type: ignore[assignment]
        project_id = _validate_id(project_id, "prj", "project_id", nullable=True)
        _safe_reason(reason)
        if not isinstance(idempotency_key, str) or not 8 <= len(idempotency_key) <= 256:
            raise AuthLifecycleError("invalid revocation idempotency key")
        if any(char in idempotency_key for char in "\r\n\x00"):
            raise AuthLifecycleError("invalid revocation idempotency key")
        expected_prefix = "ses" if action == "session" else "rtf"
        target_id = _validate_id(target_id, expected_prefix, "revocation target")  # type: ignore[assignment]
        request_digest = body_digest(
            {
                "action": action,
                "target_id": target_id,
                "principal_id": principal_id,
                "workspace_id": workspace_id,
                "project_id": project_id,
                "idempotency_key": idempotency_key,
                "reason": _safe_reason(reason),
            }
        )
        existing = await self.session.scalar(
            select(AuthRevocationReceipt)
            .where(
                AuthRevocationReceipt.principal_id == principal_id,
                AuthRevocationReceipt.workspace_id == workspace_id,
                AuthRevocationReceipt.project_id == project_id,
                AuthRevocationReceipt.action == action,
                AuthRevocationReceipt.idempotency_key == idempotency_key,
            )
            .with_for_update()
        )
        if existing is not None:
            if existing.request_digest != request_digest:
                raise AuthRevocationConflict("revocation idempotency key conflicts with a prior request")
            return self._receipt_payload(existing)

        now = _utc(self.clock())
        generation = 0
        revoked = False
        receipt_session_id: str | None = None
        receipt_family_id: str | None = None
        if action == "session":
            # Discover the family key without a lock, then acquire family ->
            # session in the same order as refresh/family revoke.
            unlocked_row = await self.session.scalar(select(Session).where(Session.id == target_id))
            if unlocked_row is None:
                raise InvalidRefreshToken("revocation target is not found")
            family = await self._family_locked(unlocked_row.refresh_family_id)
            row = await self._session_locked(target_id)
            if row is None:
                raise InvalidRefreshToken("revocation target is not found")
            self._check_requested_scope(row, workspace_id, project_id)
            if row.principal_id != principal_id:
                raise ScopeDenied("revocation target is outside principal scope")
            generation = int(family.generation) if family is not None else 0
            revoked = await self.revoke_session(
                target_id,
                reason=reason,
                actor_principal_id=principal_id,
            )
            receipt_session_id = target_id
            receipt_family_id = row.refresh_family_id
        else:
            family = await self._family_locked(target_id)
            if family is None:
                raise InvalidRefreshToken("revocation target is not found")
            if family.principal_id != principal_id:
                raise ScopeDenied("revocation target is outside principal scope")
            # Verify at least one session in the requested scope before family
            # revocation; a family must never be adopted across tenants.
            session_result = await self.session.execute(
                select(Session).where(Session.refresh_family_id == target_id).with_for_update()
            )
            family_sessions = list(getattr(session_result, "scalars", lambda: ())())
            if not family_sessions or not any(
                row.workspace_id == workspace_id and row.project_id == project_id for row in family_sessions
            ):
                raise ScopeDenied("revocation target is outside session scope")
            generation = int(family.generation)
            revoked = await self.revoke_family(
                target_id,
                reason=reason,
                actor_principal_id=principal_id,
            )
            receipt_family_id = target_id

        receipt = AuthRevocationReceipt(
            receipt_id=opaque_id("arv"),
            action=action,
            session_id=receipt_session_id,
            family_id=receipt_family_id,
            principal_id=principal_id,
            workspace_id=workspace_id,
            project_id=project_id,
            idempotency_key=idempotency_key,
            request_digest=request_digest,
            revoked=bool(revoked),
            generation=generation,
            revoked_at=now,
            reason=_safe_reason(reason),
        )
        # ``ON CONFLICT DO NOTHING`` handles two API workers racing on the
        # same scoped idempotency key.  The expression unique index in 0009
        # also treats project=NULL as a real value rather than PostgreSQL's
        # default NULL-distinct behavior.
        insert_result = await self.session.execute(
            pg_insert(AuthRevocationReceipt)
            .values(
                receipt_id=receipt.receipt_id,
                action=receipt.action,
                session_id=receipt.session_id,
                family_id=receipt.family_id,
                principal_id=receipt.principal_id,
                workspace_id=receipt.workspace_id,
                project_id=receipt.project_id,
                idempotency_key=receipt.idempotency_key,
                request_digest=receipt.request_digest,
                revoked=receipt.revoked,
                generation=receipt.generation,
                revoked_at=receipt.revoked_at,
                reason=receipt.reason,
            )
            .on_conflict_do_nothing()
        )
        if getattr(insert_result, "rowcount", 1) == 0:
            existing = await self.session.scalar(
                select(AuthRevocationReceipt)
                .where(
                    AuthRevocationReceipt.principal_id == principal_id,
                    AuthRevocationReceipt.workspace_id == workspace_id,
                    AuthRevocationReceipt.project_id == project_id,
                    AuthRevocationReceipt.action == action,
                    AuthRevocationReceipt.idempotency_key == idempotency_key,
                )
                .with_for_update()
            )
            if existing is None:
                raise AuthPostgresError("revocation receipt conflict could not be reloaded")
            if existing.request_digest != request_digest:
                raise AuthRevocationConflict("revocation idempotency key conflicts with a prior request")
            return self._receipt_payload(existing)
        await self.session.flush()
        return self._receipt_payload(receipt)

    @staticmethod
    def _receipt_payload(receipt: AuthRevocationReceipt) -> dict[str, Any]:
        return {
            "receipt_id": receipt.receipt_id,
            "action": receipt.action,
            "session_id": receipt.session_id if receipt.action == "session" else None,
            "family_id": receipt.family_id if receipt.action == "family" else None,
            "revoked": bool(receipt.revoked),
            "revoked_at": _utc(receipt.revoked_at),
            "generation": int(receipt.generation),
        }

    create_revocation_receipt = revoke_with_receipt

    async def require_role(
        self,
        access_token: str,
        *roles: MembershipRole | str,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> AuthenticatedContext:
        context = await self.authenticate_access(
            access_token, workspace_id=workspace_id, project_id=project_id
        )
        accepted = {
            role if isinstance(role, MembershipRole) else MembershipRole(str(role))
            for role in roles
        }
        if accepted and context.scope.role not in accepted:
            raise ScopeDenied("role is not permitted for this operation")
        return context

    async def authorize(
        self,
        access_token: str,
        operation: str,
        **kwargs: Any,
    ) -> AuthenticatedContext:
        return await self.authenticate_access(access_token, operation=operation, **kwargs)


class PostgresAuthLifecycle:
    """Transaction-owning facade used by API routes and worker resolvers."""

    is_fake = False

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | Callable[[], Any],
        token_service: TokenService | None = None,
        *,
        clock: Clock | None = None,
        membership_resolver: AuthMembershipResolver | MembershipResolver | None = None,
        default_scope_resolver: Callable[[str], Any] | None = None,
        role_policy: Mapping[str, Iterable[MembershipRole | str]]
        | Callable[[str, ScopeMembership], bool]
        | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.token_service = token_service or TokenService()
        self.clock = clock
        self.membership_resolver = membership_resolver
        self.default_scope_resolver = default_scope_resolver
        self.role_policy = role_policy

    def _repo(self, session: AsyncSession) -> AuthPostgresRepository:
        return AuthPostgresRepository(
            session,
            self.token_service,
            clock=self.clock,
            membership_resolver=self.membership_resolver,
            default_scope_resolver=self.default_scope_resolver,
            role_policy=self.role_policy,
        )

    async def _write(self, callback: Callable[[AuthPostgresRepository], Awaitable[T]]) -> T:
        async with self.session_factory() as session:
            try:
                value = await callback(self._repo(session))
                await session.commit()
                return value
            except Exception as exc:
                # Replay revocation is intentionally committed before the
                # security error leaves the boundary; otherwise rollback would
                # erase the family-wide revoke and make restart reuse possible.
                if bool(getattr(exc, "commit_required", False)):
                    await session.commit()
                else:
                    await session.rollback()
                raise

    async def _read(self, callback: Callable[[AuthPostgresRepository], Awaitable[T]]) -> T:
        async with self.session_factory() as session:
            try:
                value = await callback(self._repo(session))
                # Reads normally do not mutate.  Rollback releases any
                # transaction opened by PostgreSQL and avoids accidental
                # persistence from a custom membership callback.
                await session.rollback()
                return value
            except Exception:
                await session.rollback()
                raise

    async def save_private_consumer_grant(self, *, session_id: str, principal_id: str, grant: PrivateConsumerGrant) -> None:
        if (not isinstance(grant, PrivateConsumerGrant) or grant.consumer_app != "73"
            or not all(isinstance(v, str) and v for v in (grant.ticket, grant.renewal_proof, grant.client_id, grant.subject))
            or type(grant.expires_at) is not int or type(grant.source_expires_at) is not int
            or grant.expires_at > grant.source_expires_at):
            raise AuthPostgresError("invalid private grant")
        async with self.session_factory() as session:
            try:
                row = await session.scalar(select(Session).where(Session.id == session_id, Session.principal_id == principal_id, Session.revoked_at.is_(None)).with_for_update())
                now = (self.clock or (lambda: datetime.now(timezone.utc)))().timestamp()
                if row is None or _utc(row.refresh_expires_at).timestamp() <= now or grant.source_expires_at <= now or not now < grant.expires_at <= now + 60:
                    raise AuthPostgresError("private grant unavailable")
                row.private_consumer_grant = {"ticket": grant.ticket, "expires_at": grant.expires_at, "renewal_proof": grant.renewal_proof, "source_expires_at": grant.source_expires_at, "client_id": grant.client_id, "consumer_app": grant.consumer_app, "subject": grant.subject}
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    async def load_private_consumer_grant(self, *, session_id: str, principal_id: str, client_id: str, subject: str, consumer_app: str = "73") -> PrivateConsumerGrant | None:
        if consumer_app != "73":
            return None
        async with self.session_factory() as session:
            row = await session.scalar(select(Session).where(Session.id == session_id, Session.principal_id == principal_id, Session.revoked_at.is_(None)))
            now = (self.clock or (lambda: datetime.now(timezone.utc)))().timestamp()
            data = row.private_consumer_grant if row is not None and _utc(row.refresh_expires_at).timestamp() > now else None
            if not isinstance(data, dict) or set(data) != {"ticket", "expires_at", "renewal_proof", "source_expires_at", "client_id", "consumer_app", "subject"}:
                return None
            try:
                grant = PrivateConsumerGrant(**data)
                if grant.client_id != client_id or grant.consumer_app != consumer_app or grant.subject != subject or type(grant.source_expires_at) is not int or grant.source_expires_at <= now:
                    return None
                return grant
            except (TypeError, ValueError):
                return None

    async def load_bound_consumer_grant(self, *, session_id: str, principal_id: str, client_id: str, consumer_app: str = "73") -> PrivateConsumerGrant | None:
        """保存済み session に結び付いた consumer grant のみ取得する。"""
        if consumer_app != "73":
            return None
        async with self.session_factory() as session:
            row = (await session.execute(
                select(Session.private_consumer_grant, Session.refresh_expires_at).where(
                    Session.id == session_id, Session.principal_id == principal_id, Session.revoked_at.is_(None)
                )
            )).first()
            now = (self.clock or (lambda: datetime.now(timezone.utc)))().timestamp()
            data = row.private_consumer_grant if row is not None and _utc(row.refresh_expires_at).timestamp() > now else None
            if not isinstance(data, dict) or set(data) != {"ticket", "expires_at", "renewal_proof", "source_expires_at", "client_id", "consumer_app", "subject"}:
                return None
            try:
                grant = PrivateConsumerGrant(**data)
                if (grant.client_id != client_id or grant.consumer_app != consumer_app
                    or not all(isinstance(v, str) and v for v in (grant.subject, grant.ticket, grant.renewal_proof))
                    or type(grant.expires_at) is not int or type(grant.source_expires_at) is not int
                    or grant.expires_at > grant.source_expires_at or grant.source_expires_at <= now):
                    return None
                return grant
            except (TypeError, ValueError):
                return None

    async def resolve_membership(self, principal_id: str, workspace_id: str, project_id: str | None) -> ScopeMembership:
        """Read-only durable membership lookup for the direct execution context."""

        return await self._read(lambda repo: repo.resolve_membership(principal_id, workspace_id, project_id))

    async def issue(self, principal_id: str, workspace_id: str | None = None, project_id: str | None = None) -> IssuedCredentials:
        return await self._write(lambda repo: repo.issue(principal_id, workspace_id, project_id))

    issue_session = issue

    async def authenticate_access(self, access_token: str, **kwargs: Any) -> AuthenticatedContext:
        return await self._read(lambda repo: repo.authenticate_access(access_token, **kwargs))

    resolve_access = authenticate_access
    validate_access = authenticate_access

    async def authenticate(self, authorization: str | None, **kwargs: Any) -> AuthenticatedContext:
        return await self._read(lambda repo: repo.authenticate(authorization, **kwargs))

    async def resolve(self, authorization: str | None, **kwargs: Any) -> AuthContext:
        return (await self.authenticate(authorization, **kwargs)).as_auth_context()

    async def switch_project(self, session_id: str, project_id: str) -> AuthenticatedContext:
        return await self._write(lambda repo: repo.switch_project(session_id, project_id))

    async def refresh(self, refresh_token: str, **kwargs: Any) -> IssuedCredentials:
        return await self._write(lambda repo: repo.refresh(refresh_token, **kwargs))

    rotate_refresh = refresh

    async def revoke_session(self, session_id: str, **kwargs: Any) -> bool:
        return await self._write(lambda repo: repo.revoke_session(session_id, **kwargs))

    async def revoke_family(self, family_id: str, **kwargs: Any) -> bool:
        return await self._write(lambda repo: repo.revoke_family(family_id, **kwargs))

    async def revoke_family_by_refresh_token(self, refresh_token: str, **kwargs: Any) -> bool:
        return await self._write(lambda repo: repo.revoke_family_by_refresh_token(refresh_token, **kwargs))

    sign_out = revoke_family_by_refresh_token

    revoke_refresh_family = revoke_family

    async def revoke_with_receipt(self, **kwargs: Any) -> dict[str, Any]:
        return await self._write(lambda repo: repo.revoke_with_receipt(**kwargs))

    create_revocation_receipt = revoke_with_receipt

    async def require_role(self, access_token: str, *roles: MembershipRole | str, **kwargs: Any) -> AuthenticatedContext:
        return await self._read(lambda repo: repo.require_role(access_token, *roles, **kwargs))

    async def authorize(self, access_token: str, operation: str, **kwargs: Any) -> AuthenticatedContext:
        return await self._read(lambda repo: repo.authorize(access_token, operation, **kwargs))


# Short aliases make the intended production dependency obvious to API
# composition code while preserving the explicit class names for callers that
# prefer repository/service terminology.
AuthLifecycleRepository = AuthPostgresRepository
DurableAuthLifecycle = PostgresAuthLifecycle
PostgresAuthRepository = AuthPostgresRepository
PostgresAuthStore = PostgresAuthLifecycle
AuthPostgresStore = PostgresAuthLifecycle


__all__ = [
    "AuthLifecycleRepository",
    "AuthMembershipResolver",
    "AuthPostgresError",
    "AuthRevocationConflict",
    "AuthPostgresRepository",
    "AuthPostgresStore",
    "AuthRevocationReceipt",
    "DurableAuthLifecycle",
    "MembershipNotFound",
    "PostgresAuthLifecycle",
    "PostgresAuthRepository",
    "PostgresAuthStore",
    "PrincipalNotFound",
]
