"""Typed in-memory authentication lifecycle used by fake/runtime tests.

The production authentication boundary is implemented in :mod:`security` and
persists ``Session``/``RefreshTokenFamily`` rows in PostgreSQL.  This module is
deliberately a small, persistence-free companion for deterministic tests.  It
keeps exactly the same security invariants at the boundary:

* access and refresh values are opaque and are only returned at issuance;
* all indexes, snapshots, and audit records contain token digests, never raw
  credentials;
* refresh values are single-use and rotate a family generation atomically;
* replay of an already-consumed refresh value revokes the complete family;
* scope and role membership are resolved by a caller-owned callback on every
  access/refresh decision; and
* exported state is secret-safe and can be restored after a fake restart when
  the same external ``TokenService`` pepper is supplied.

This is **not** a production store and intentionally does not modify the
PostgreSQL models, API routes, or the existing ``security.py`` module.
"""

from __future__ import annotations

import math
import re
import threading
import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from .domain import MembershipRole, ScopeContext, ScopeViolation, opaque_id
from .security import AuthContext, AuthenticationError, IssuedSession, TokenService


class AuthLifecycleError(AuthenticationError):
    """Base exception for the in-memory authentication lifecycle."""


class ScopeDenied(ScopeViolation, AuthLifecycleError):
    """The requested scope or current membership is not permitted."""


class TokenExpired(AuthLifecycleError):
    """An access or refresh credential is past its expiry."""


class RefreshReuseDetected(AuthLifecycleError):
    """A consumed refresh credential was presented again."""


class InvalidRefreshToken(AuthLifecycleError):
    """The refresh credential is unknown, malformed, or revoked."""


class AuthRevocationConflict(AuthLifecycleError):
    """A revoke idempotency key was reused with a different request body."""


@dataclass(frozen=True)
class ScopeMembership:
    """Current server-owned membership returned by the resolver callback."""

    principal_id: str
    workspace_id: str
    project_id: str | None
    role: MembershipRole
    policy_version: int = 1

    @classmethod
    def from_value(
        cls,
        value: "ScopeMembership | MembershipRole | str | Mapping[str, Any]",
        *,
        principal_id: str,
        workspace_id: str,
        project_id: str | None,
    ) -> "ScopeMembership":
        """Normalize common callback return shapes without trusting headers."""

        if isinstance(value, cls):
            membership = value
        elif isinstance(value, Mapping):
            raw_role = value.get("role")
            if raw_role is None:
                raise ScopeDenied("membership role is missing")
            raw_policy_version = value.get("policy_version", 1)
            if type(raw_policy_version) is not int or raw_policy_version < 1:
                raise ScopeDenied("membership policy version is invalid")
            membership = cls(
                principal_id=str(value.get("principal_id", principal_id)),
                workspace_id=str(value.get("workspace_id", workspace_id)),
                project_id=value.get("project_id", project_id),
                role=_role(raw_role),
                policy_version=raw_policy_version,
            )
        else:
            membership = cls(
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                role=_role(value),
            )

        if membership.principal_id != principal_id or membership.workspace_id != workspace_id:
            raise ScopeDenied("membership is outside the session scope")
        if membership.project_id != project_id:
            raise ScopeDenied("project membership is outside the session scope")
        if type(membership.policy_version) is not int or membership.policy_version < 1:
            raise ScopeDenied("membership policy version is invalid")
        return membership


def _role(value: MembershipRole | str) -> MembershipRole:
    try:
        return value if isinstance(value, MembershipRole) else MembershipRole(str(value))
    except ValueError as exc:
        raise ScopeDenied("membership role is invalid") from exc


class MembershipResolver(Protocol):
    """Resolve current membership for a principal and typed scope."""

    def __call__(self, principal_id: str, workspace_id: str, project_id: str | None) -> ScopeMembership | MembershipRole | str | Mapping[str, Any] | None:
        ...


DefaultScopeValue = ScopeMembership | ScopeContext | Mapping[str, Any] | Sequence[Any] | None
DefaultScopeResolver = Callable[[str], DefaultScopeValue]


RolePolicy = Mapping[str, Iterable[MembershipRole | str]] | Callable[[str, ScopeMembership], bool]
Clock = Callable[[], datetime]

_OPAQUE_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,31}_[A-Za-z0-9_-]{8,160}$")
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")
_SECRET_KEY_RE = re.compile(
    r"(?:access|refresh)?[_-]?(?:token|secret|password|authorization|credential|cookie)|"
    r"api[_-]?key|bearer|private[_-]?key",
    re.I,
)
_TOKEN_VALUE_RE = re.compile(r"(?:^|\s)(?:Bearer\s+)?(?:sta|str|sk|key|tok|sec)_[A-Za-z0-9_-]{8,}", re.I)
_PATH_VALUE_RE = re.compile(
    r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.{1,2}(?:[\\/]|$))"
)
_PATH_KEY_RE = re.compile(r"(?:^|[_-])(?:path|file|filename|directory|dir)(?:$|[_-])", re.I)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _validate_scope_id(value: str, prefix: str, field_name: str) -> str:
    # ``ScopeContext`` performs the canonical full opaque-id validation.  Do a
    # small prefix check first so malformed fake fixtures fail closed with a
    # typed auth error rather than leaking a Pydantic implementation detail.
    if not isinstance(value, str) or not _OPAQUE_ID_RE.fullmatch(value) or not value.startswith(f"{prefix}_"):
        raise ScopeDenied(f"{field_name} is not an opaque Studio identifier")
    if any(char in value for char in "\r\n\x00"):
        raise ScopeDenied(f"{field_name} contains an unsafe character")
    return value


def _snapshot_id(value: Any, prefix: str, field_name: str, *, nullable: bool = False) -> str | None:
    """Validate an identifier from untrusted exported state without coercion."""

    if value is None and nullable:
        return None
    if not isinstance(value, str):
        raise AuthLifecycleError(f"snapshot {field_name} is invalid")
    try:
        return _validate_scope_id(value, prefix, field_name)
    except ScopeDenied as exc:
        raise AuthLifecycleError(f"snapshot {field_name} is invalid") from exc


def _snapshot_hash(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _HASH_RE.fullmatch(value) is None:
        raise AuthLifecycleError(f"snapshot {field_name} is invalid")
    return value


def _snapshot_int(value: Any, field_name: str, *, minimum: int = 0) -> int:
    # bool is an int subclass but is not a valid generation/policy value.
    if type(value) is not int or value < minimum:
        raise AuthLifecycleError(f"snapshot {field_name} is invalid")
    return value


def _snapshot_bool(value: Any, field_name: str) -> bool:
    if type(value) is not bool:
        raise AuthLifecycleError(f"snapshot {field_name} is invalid")
    return value


def _policy_version(value: Any, field_name: str = "policy version") -> int:
    if type(value) is not int or value < 1:
        raise ScopeDenied(f"{field_name} is invalid")
    return value


@dataclass(frozen=True, repr=False)
class IssuedCredentials:
    """Plaintext credentials returned once to the caller at issuance/rotation.

    The custom representation is intentionally redacted so accidental test
    logging cannot print a usable credential.  Persistence callers should use
    the digest fields only.
    """

    session_id: str
    family_id: str
    principal_id: str
    workspace_id: str
    project_id: str | None
    generation: int
    access_token: str
    refresh_token: str
    access_token_hash: str
    refresh_token_hash: str
    access_expires_at: datetime
    refresh_expires_at: datetime

    @property
    def refresh_family_id(self) -> str:
        """Compatibility spelling used by the PostgreSQL model."""

        return self.family_id

    def __repr__(self) -> str:  # pragma: no cover - exercised by safety tests
        return (
            "IssuedCredentials("
            f"session_id={self.session_id!r}, family_id={self.family_id!r}, "
            f"principal_id={self.principal_id!r}, generation={self.generation}, "
            "access_token=<redacted>, refresh_token=<redacted>)"
        )

    def as_persistence(self) -> Mapping[str, Any]:
        """Return the hash-only subset suitable for a persistence boundary."""

        return {
            "session_id": self.session_id,
            "family_id": self.family_id,
            "principal_id": self.principal_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "generation": self.generation,
            "access_token_hash": self.access_token_hash,
            "refresh_token_hash": self.refresh_token_hash,
            "access_expires_at": self.access_expires_at.isoformat(),
            "refresh_expires_at": self.refresh_expires_at.isoformat(),
        }


@dataclass(frozen=True)
class AuthenticatedContext:
    """Resolved access context including family generation for tests/workers."""

    principal_id: str
    session_id: str
    family_id: str
    generation: int
    expires_at: datetime
    scope: ScopeContext
    refresh_expires_at: datetime | None = None

    def as_auth_context(self) -> AuthContext:
        return AuthContext(
            self.principal_id,
            self.session_id,
            self.expires_at,
            self.scope,
            self.family_id,
            self.generation,
            self.refresh_expires_at,
        )


@dataclass(frozen=True)
class AuthAuditEvent:
    """Secret-free audit event; no token value or token digest is emitted."""

    event_id: str
    event_type: str
    occurred_at: datetime
    principal_id: str | None = None
    session_id: str | None = None
    family_id: str | None = None
    workspace_id: str | None = None
    project_id: str | None = None
    generation: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type,
            "occurred_at": self.occurred_at.isoformat(),
            "principal_id": self.principal_id,
            "session_id": self.session_id,
            "family_id": self.family_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
            "generation": self.generation,
            "metadata": deepcopy(dict(self.metadata)),
        }


@dataclass
class _FamilyState:
    family_id: str
    principal_id: str
    generation: int = 0
    revoked_at: datetime | None = None
    session_ids: set[str] = field(default_factory=set)


@dataclass
class _SessionState:
    session_id: str
    family_id: str
    principal_id: str
    workspace_id: str
    project_id: str | None
    role: MembershipRole
    policy_version: int
    access_token_hash: str
    current_refresh_hash: str
    access_expires_at: datetime
    refresh_expires_at: datetime
    generation: int
    revoked_at: datetime | None = None


@dataclass
class _RefreshState:
    token_hash: str
    session_id: str
    family_id: str
    generation: int
    expires_at: datetime
    used: bool = False


class InMemoryAuthLifecycle:
    """Concurrency-safe fake lifecycle mirroring Session/RefreshTokenFamily."""

    SNAPSHOT_VERSION = 1

    def __init__(
        self,
        token_service: TokenService | None = None,
        *,
        clock: Clock | None = None,
        membership_resolver: MembershipResolver | None = None,
        default_scope_resolver: DefaultScopeResolver | None = None,
        role_policy: RolePolicy | None = None,
    ) -> None:
        self.token_service = token_service or TokenService()
        self.clock = clock or _now
        self.membership_resolver = membership_resolver
        # A bootstrap credential identifies a principal, not a tenant.  The
        # optional resolver is the server-owned policy boundary used when the
        # issue caller omits a scope.  It must return exactly one scope; a
        # missing/ambiguous result fails closed instead of guessing.
        self.default_scope_resolver = default_scope_resolver
        self.role_policy = role_policy
        self._lock = threading.RLock()
        self._families: dict[str, _FamilyState] = {}
        self._sessions: dict[str, _SessionState] = {}
        self._access_index: dict[str, str] = {}
        self._refresh_index: dict[str, _RefreshState] = {}
        self._audit: list[AuthAuditEvent] = []
        self._revocation_receipts: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}

    # -- issue / resolve -------------------------------------------------

    def resolve_membership(self, principal_id: str, workspace_id: str, project_id: str | None) -> ScopeMembership:
        """Membership lookup for the direct execution context (no session)."""

        return self._membership(principal_id, workspace_id, project_id)

    def issue(
        self,
        principal_id: str,
        workspace_id: str | None = None,
        project_id: str | None = None,
        *,
        role: MembershipRole | str = MembershipRole.VIEWER,
        policy_version: int = 1,
        session_id: str | None = None,
        family_id: str | None = None,
    ) -> IssuedCredentials:
        """Issue a new session and family, retaining only token digests."""

        principal_id = _validate_scope_id(principal_id, "prn", "principal_id")
        if workspace_id is None:
            if project_id is not None:
                raise ScopeDenied("project scope cannot be selected without a workspace")
            default_membership = self._resolve_default_scope(principal_id)
            workspace_id = default_membership.workspace_id
            project_id = default_membership.project_id
        else:
            workspace_id = _validate_scope_id(workspace_id, "wsp", "workspace_id")
            if project_id is not None:
                project_id = _validate_scope_id(project_id, "prj", "project_id")
            default_membership = None
        policy_version = _policy_version(policy_version)

        with self._lock:
            membership = self._membership(
                principal_id,
                workspace_id,
                project_id,
                fallback=default_membership or ScopeMembership(principal_id, workspace_id, project_id, _role(role), policy_version),
                minimum_policy_version=policy_version,
            )
            sid = _validate_scope_id(session_id, "ses", "session_id") if session_id is not None else opaque_id("ses")
            fid = _validate_scope_id(family_id, "rtf", "family_id") if family_id is not None else opaque_id("rtf")
            if fid in self._families:
                raise AuthLifecycleError("refresh family already exists")
            issued = self.token_service.issue(principal_id, session_id=sid)
            now = _utc(self.clock())
            access_expiry = now + self.token_service.access_ttl
            refresh_expiry = now + self.token_service.refresh_ttl
            family = _FamilyState(fid, principal_id)
            session = _SessionState(
                sid,
                fid,
                principal_id,
                workspace_id,
                project_id,
                membership.role,
                membership.policy_version,
                issued.access_token_hash,
                issued.refresh_token_hash,
                access_expiry,
                refresh_expiry,
                family.generation,
            )
            self._families[fid] = family
            self._sessions[sid] = session
            family.session_ids.add(sid)
            self._access_index[issued.access_token_hash] = sid
            self._refresh_index[issued.refresh_token_hash] = _RefreshState(issued.refresh_token_hash, sid, fid, family.generation, refresh_expiry)
            self._record("session_issued", session, generation=family.generation, metadata={"kind": "access+refresh"})
            return self._credentials(issued, session)

    issue_session = issue

    def _resolve_default_scope(self, principal_id: str) -> ScopeMembership:
        """Resolve the one server-owned scope allowed for bootstrap issue.

        The callback intentionally receives only the authenticated principal;
        workspace/project values come from server configuration or membership
        storage.  Returning a sequence is supported for DB-backed adapters so
        ambiguity can be detected rather than selecting the first row.
        """

        resolver = self.default_scope_resolver
        if resolver is None:
            raise ScopeDenied("default scope resolver is not configured")
        try:
            value = resolver(principal_id)
        except ScopeDenied:
            raise
        except Exception as exc:
            raise ScopeDenied("default scope resolution failed") from exc
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray, Mapping, ScopeMembership, ScopeContext)):
            values = list(value)
            if len(values) != 1:
                raise ScopeDenied("default scope is not unique")
            value = values[0]
        if value is None:
            raise ScopeDenied("default scope is missing")
        if isinstance(value, ScopeContext):
            value = {
                "principal_id": value.principal_id,
                "workspace_id": value.workspace_id,
                "project_id": value.project_id,
                "role": value.role,
                "policy_version": value.policy_version,
            }
        if isinstance(value, Mapping):
            workspace_id = value.get("workspace_id")
            project_id = value.get("project_id")
        elif isinstance(value, ScopeMembership):
            workspace_id = value.workspace_id
            project_id = value.project_id
        else:
            raise ScopeDenied("default scope value is malformed")
        workspace_id = _validate_scope_id(workspace_id, "wsp", "default workspace_id")
        if project_id is not None:
            project_id = _validate_scope_id(project_id, "prj", "default project_id")
        try:
            membership = ScopeMembership.from_value(
                value,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
            )
        except (TypeError, ValueError) as exc:
            raise ScopeDenied("default scope membership is malformed") from exc
        return membership

    def authenticate_access(
        self,
        access_token: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        operation: str | None = None,
    ) -> AuthenticatedContext:
        """Resolve an access token and re-check current membership/policy."""

        digest = self._digest(access_token, kind="access")
        with self._lock:
            sid = self._access_index.get(digest)
            session = self._sessions.get(sid or "")
            if session is None:
                raise AuthenticationError("invalid session")
            family = self._families.get(session.family_id)
            if family is None or family.revoked_at is not None or session.revoked_at is not None:
                raise AuthenticationError("session is revoked")
            now = _utc(self.clock())
            if session.access_expires_at <= now:
                self._record("access_expired", session, generation=session.generation)
                raise TokenExpired("access token is expired")
            if workspace_id is not None and workspace_id != session.workspace_id:
                raise ScopeDenied("workspace is outside principal scope")
            if project_id is not None and project_id != session.project_id:
                raise ScopeDenied("project is outside principal scope")
            membership = self._membership(
                session.principal_id,
                session.workspace_id,
                session.project_id,
                fallback=ScopeMembership(session.principal_id, session.workspace_id, session.project_id, session.role, session.policy_version),
                minimum_policy_version=session.policy_version,
            )
            if operation is not None:
                self._require_policy(operation, membership)
            scope = self._scope(session, membership)
            return AuthenticatedContext(
                session.principal_id,
                session.session_id,
                session.family_id,
                session.generation,
                session.access_expires_at,
                scope,
                session.refresh_expires_at,
            )

    resolve_access = authenticate_access
    validate_access = authenticate_access

    def switch_project(self, session_id: str, project_id: str) -> AuthenticatedContext:
        """Atomically move an active session to another project.

        The target is resolved through the server-owned membership callback;
        callers cannot assert workspace or role.  The access/refresh hashes
        remain unchanged, so the existing Bearer credential immediately
        resolves the new persisted scope on the next request.
        """

        session_id = _validate_scope_id(session_id, "ses", "session_id")
        project_id = _validate_scope_id(project_id, "prj", "project_id")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                raise AuthenticationError("invalid session")
            family = self._families.get(session.family_id)
            if family is None or family.revoked_at is not None or session.revoked_at is not None:
                raise AuthenticationError("session is revoked")
            if session.access_expires_at <= _utc(self.clock()):
                self._record("access_expired", session, generation=session.generation)
                raise TokenExpired("access token is expired")
            previous_project_id = session.project_id
            if self.membership_resolver is None and project_id != previous_project_id:
                # A fake lifecycle without a server-owned membership source
                # cannot safely discover a target project.
                raise ScopeDenied("membership resolver is not configured")
            membership = self._membership(
                session.principal_id,
                session.workspace_id,
                project_id,
                fallback=(
                    ScopeMembership(
                        session.principal_id,
                        session.workspace_id,
                        project_id,
                        session.role,
                        session.policy_version,
                    )
                    if project_id == previous_project_id
                    else None
                ),
            )
            session.project_id = project_id
            session.role = membership.role
            session.policy_version = membership.policy_version
            self._record(
                "session_project_switched",
                session,
                generation=session.generation,
                metadata={
                    "previous_project_id": previous_project_id,
                    "project_id": project_id,
                },
            )
            return AuthenticatedContext(
                session.principal_id,
                session.session_id,
                session.family_id,
                session.generation,
                session.access_expires_at,
                self._scope(session, membership),
                session.refresh_expires_at,
            )

    def authenticate(self, authorization: str | None, **kwargs: Any) -> AuthenticatedContext:
        """Resolve a ``Bearer`` value without trusting any scope header."""

        if not authorization or not authorization.startswith("Bearer "):
            raise AuthenticationError("Bearer authentication is required")
        token = authorization[7:].strip()
        if not token:
            raise AuthenticationError("Bearer authentication is required")
        return self.authenticate_access(token, **kwargs)

    # -- refresh / revoke ------------------------------------------------

    def refresh(
        self,
        refresh_token: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> IssuedCredentials:
        """Atomically rotate a single-use refresh token within its family."""

        digest = self._digest(refresh_token, kind="refresh")
        with self._lock:
            refresh_state = self._refresh_index.get(digest)
            if refresh_state is None:
                raise InvalidRefreshToken("invalid refresh token")
            session = self._sessions.get(refresh_state.session_id)
            family = self._families.get(refresh_state.family_id)
            if session is None or family is None:
                raise InvalidRefreshToken("invalid refresh session")
            if family.revoked_at is not None or session.revoked_at is not None:
                raise InvalidRefreshToken("refresh family is revoked")
            if refresh_state.used or refresh_state.generation != family.generation:
                self._revoke_family_locked(family, reason="refresh_reuse_detected")
                self._record("refresh_reuse_detected", session, generation=family.generation)
                raise RefreshReuseDetected("refresh token reuse revoked the family")
            now = _utc(self.clock())
            if refresh_state.expires_at <= now or session.refresh_expires_at <= now:
                self._record("refresh_expired", session, generation=session.generation)
                raise TokenExpired("refresh token is expired")
            if workspace_id is not None and workspace_id != session.workspace_id:
                raise ScopeDenied("workspace is outside principal scope")
            if project_id is not None and project_id != session.project_id:
                raise ScopeDenied("project is outside principal scope")
            membership = self._membership(
                session.principal_id,
                session.workspace_id,
                session.project_id,
                fallback=ScopeMembership(session.principal_id, session.workspace_id, session.project_id, session.role, session.policy_version),
                minimum_policy_version=session.policy_version,
            )

            refresh_state.used = True
            family.generation += 1
            issued = self.token_service.issue(session.principal_id, session_id=session.session_id)
            access_expiry = now + self.token_service.access_ttl
            refresh_expiry = now + self.token_service.refresh_ttl
            self._access_index.pop(session.access_token_hash, None)
            session.access_token_hash = issued.access_token_hash
            session.current_refresh_hash = issued.refresh_token_hash
            session.access_expires_at = access_expiry
            session.refresh_expires_at = refresh_expiry
            session.generation = family.generation
            self._access_index[issued.access_token_hash] = session.session_id
            self._refresh_index[issued.refresh_token_hash] = _RefreshState(issued.refresh_token_hash, session.session_id, family.family_id, family.generation, refresh_expiry)
            self._record("refresh_rotated", session, generation=family.generation)
            return self._credentials(issued, session)

    rotate_refresh = refresh

    def revoke_session(self, session_id: str, *, reason: str = "explicit") -> bool:
        """Revoke one session; repeated calls are idempotent."""

        session_id = _validate_scope_id(session_id, "ses", "session_id")
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return False
            if session.revoked_at is not None:
                return False
            session.revoked_at = _utc(self.clock())
            self._access_index.pop(session.access_token_hash, None)
            self._record("session_revoked", session, generation=session.generation, metadata={"reason": _safe_reason(reason)})
            return True

    def revoke_family(self, family_id: str, *, reason: str = "explicit") -> bool:
        """Revoke a family and all of its sessions; repeated calls are no-op."""

        family_id = _validate_scope_id(family_id, "rtf", "family_id")
        with self._lock:
            family = self._families.get(family_id)
            if family is None:
                return False
            if family.revoked_at is not None:
                return False
            self._revoke_family_locked(family, reason=_safe_reason(reason))
            return True

    def revoke_family_by_refresh_token(self, refresh_token: str, *, reason: str = "explicit") -> bool:
        """Revoke the family identified by a refresh credential without rotating it.

        Sign-out cannot rely on the access credential: a refresh response may
        have committed on the server after the browser aborted its request.
        The consumed refresh digest therefore remains the authoritative lookup
        key for the family.  We deliberately accept a consumed or expired
        record as a sign-out target (the row is retained for replay detection),
        while an unknown/malformed credential fails closed.  No plaintext
        credential is persisted, returned, or included in audit metadata.
        """

        digest = self._digest(refresh_token, kind="refresh")
        with self._lock:
            refresh_state = self._refresh_index.get(digest)
            if refresh_state is None:
                raise InvalidRefreshToken("invalid refresh token")
            family = self._families.get(refresh_state.family_id)
            session = self._sessions.get(refresh_state.session_id)
            if family is None or session is None or session.family_id != family.family_id:
                raise InvalidRefreshToken("invalid refresh session")
            already = family.revoked_at is not None
            self._revoke_family_locked(family, reason=_safe_reason(reason))
            return not already

    # Explicit alias used by API adapters so the intent is unambiguous while
    # retaining the existing family-revoke method for bearer-admin callers.
    sign_out = revoke_family_by_refresh_token

    revoke_refresh_family = revoke_family

    def revoke_with_receipt(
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
        """Revoke with lifecycle-owned idempotency state.

        Keeping the receipt beside the fake lifecycle (rather than in the API
        process) mirrors the durable PostgreSQL table and makes same-key
        different-body conflicts deterministic across route invocations.
        """
        if action not in {"session", "family"}:
            raise AuthLifecycleError("invalid revocation action")
        body = {"action": action, "target_id": target_id, "reason": _safe_reason(reason), "workspace_id": workspace_id, "project_id": project_id}
        digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
        key = (principal_id, workspace_id, project_id or "", action, idempotency_key)
        with self._lock:
            previous = self._revocation_receipts.get(key)
            if previous is not None:
                if previous["request_digest"] != digest:
                    raise AuthRevocationConflict("revocation idempotency key was reused with a different body")
                return dict(previous)
            if action == "session":
                row = self._sessions.get(target_id)
                if row is None or row.principal_id != principal_id or row.workspace_id != workspace_id or row.project_id != project_id:
                    raise ScopeDenied("revocation target is outside the session scope")
                revoked = self.revoke_session(target_id, reason=reason)
                generation = row.generation
                session_id, family_id = target_id, None
            else:
                family = self._families.get(target_id)
                if family is None or family.principal_id != principal_id:
                    raise ScopeDenied("revocation target is outside the session scope")
                if not any(
                    self._sessions.get(sid) is not None
                    and self._sessions[sid].workspace_id == workspace_id
                    and self._sessions[sid].project_id == project_id
                    for sid in family.session_ids
                ):
                    raise ScopeDenied("revocation target is outside the session scope")
                revoked = self.revoke_family(target_id, reason=reason)
                generation = family.generation
                session_id, family_id = None, target_id
            receipt = {
                "receipt_id": opaque_id("arv"),
                "action": action,
                "session_id": session_id,
                "family_id": family_id,
                "principal_id": principal_id,
                "workspace_id": workspace_id,
                "project_id": project_id,
                "idempotency_key": idempotency_key,
                "request_digest": digest,
                "revoked": bool(revoked),
                "generation": int(generation),
                "revoked_at": _utc(self.clock()),
                "reason": _safe_reason(reason),
            }
            self._revocation_receipts[key] = dict(receipt)
            return receipt

    def _revoke_family_locked(self, family: _FamilyState, *, reason: str) -> None:
        if family.revoked_at is not None:
            return
        family.revoked_at = _utc(self.clock())
        for sid in tuple(family.session_ids):
            session = self._sessions.get(sid)
            if session is None:
                continue
            if session.revoked_at is None:
                session.revoked_at = family.revoked_at
                self._access_index.pop(session.access_token_hash, None)
        session = self._sessions.get(next(iter(family.session_ids), ""))
        self._record("family_revoked", session, family=family, generation=family.generation, metadata={"reason": reason})

    # -- membership / role policy ---------------------------------------

    def require_role(
        self,
        access_token: str,
        *roles: MembershipRole | str,
        workspace_id: str | None = None,
        project_id: str | None = None,
    ) -> AuthenticatedContext:
        """Resolve access and require one of the current membership roles."""

        context = self.authenticate_access(access_token, workspace_id=workspace_id, project_id=project_id)
        accepted = {_role(role) for role in roles}
        if accepted and context.scope.role not in accepted:
            raise ScopeDenied("role is not permitted for this operation")
        return context

    authorize = lambda self, access_token, operation, **kwargs: self.authenticate_access(access_token, operation=operation, **kwargs)

    # -- secret-safe export / restore -----------------------------------

    def audit_events(self) -> tuple[AuthAuditEvent, ...]:
        with self._lock:
            return tuple(self._audit)

    def export_audit(self) -> list[dict[str, Any]]:
        with self._lock:
            return [event.to_dict() for event in self._audit]

    def export_state(self) -> dict[str, Any]:
        """Export only hash/expiry/scope state; raw tokens cannot be restored."""

        with self._lock:
            return {
                "schema_version": self.SNAPSHOT_VERSION,
                "exported_at": _utc(self.clock()).isoformat(),
                "token_hash": "hmac-sha256",
                "families": [
                    {
                        "family_id": family.family_id,
                        "principal_id": family.principal_id,
                        "generation": family.generation,
                        "revoked_at": family.revoked_at.isoformat() if family.revoked_at else None,
                    }
                    for family in self._families.values()
                ],
                "sessions": [
                    {
                        "session_id": session.session_id,
                        "family_id": session.family_id,
                        "principal_id": session.principal_id,
                        "workspace_id": session.workspace_id,
                        "project_id": session.project_id,
                        "role": session.role.value,
                        "policy_version": session.policy_version,
                        "access_token_hash": session.access_token_hash,
                        "current_refresh_hash": session.current_refresh_hash,
                        "access_expires_at": session.access_expires_at.isoformat(),
                        "refresh_expires_at": session.refresh_expires_at.isoformat(),
                        "generation": session.generation,
                        "revoked_at": session.revoked_at.isoformat() if session.revoked_at else None,
                    }
                    for session in self._sessions.values()
                ],
                "refresh_tokens": [
                    {
                        "token_hash": refresh.token_hash,
                        "session_id": refresh.session_id,
                        "family_id": refresh.family_id,
                        "generation": refresh.generation,
                        "expires_at": refresh.expires_at.isoformat(),
                        "used": refresh.used,
                    }
                    for refresh in self._refresh_index.values()
                ],
                "audit": self.export_audit(),
            }

    export = export_state

    @classmethod
    def restore(
        cls,
        snapshot: Mapping[str, Any],
        *,
        token_service: TokenService,
        clock: Clock | None = None,
        membership_resolver: MembershipResolver | None = None,
        default_scope_resolver: DefaultScopeResolver | None = None,
        role_policy: RolePolicy | None = None,
    ) -> "InMemoryAuthLifecycle":
        lifecycle = cls(
            token_service,
            clock=clock,
            membership_resolver=membership_resolver,
            default_scope_resolver=default_scope_resolver,
            role_policy=role_policy,
        )
        lifecycle.restore_state(snapshot)
        return lifecycle

    def restore_state(self, snapshot: Mapping[str, Any]) -> None:
        """Restore a hash-only snapshot after a fake process restart.

        Exported state is untrusted input.  Build and validate complete local
        indexes first, then swap them in atomically so a failed restore cannot
        partially replace a live lifecycle.
        """

        if not isinstance(snapshot, Mapping):
            raise AuthLifecycleError("auth snapshot is invalid")
        schema_version = snapshot.get("schema_version")
        if type(schema_version) is not int or schema_version != self.SNAPSHOT_VERSION:
            raise AuthLifecycleError("unsupported auth snapshot version")
        if snapshot.get("token_hash") != "hmac-sha256":
            raise AuthLifecycleError("unsupported token hash algorithm")

        with self._lock:
            families: dict[str, _FamilyState] = {}
            sessions: dict[str, _SessionState] = {}
            refresh_index: dict[str, _RefreshState] = {}
            access_index: dict[str, str] = {}
            access_hashes: set[str] = set()

            for raw in _list_of_mappings(snapshot.get("families")):
                family_id = _snapshot_id(raw.get("family_id"), "rtf", "family_id")
                principal_id = _snapshot_id(raw.get("principal_id"), "prn", "principal_id")
                assert family_id is not None and principal_id is not None
                if family_id in families:
                    raise AuthLifecycleError("duplicate refresh family")
                families[family_id] = _FamilyState(
                    family_id,
                    principal_id,
                    _snapshot_int(raw.get("generation", 0), "family generation"),
                    _parse_time(raw.get("revoked_at")),
                )

            for raw in _list_of_mappings(snapshot.get("sessions")):
                session_id = _snapshot_id(raw.get("session_id"), "ses", "session_id")
                family_id = _snapshot_id(raw.get("family_id"), "rtf", "family_id")
                principal_id = _snapshot_id(raw.get("principal_id"), "prn", "principal_id")
                workspace_id = _snapshot_id(raw.get("workspace_id"), "wsp", "workspace_id")
                project_id = _snapshot_id(raw.get("project_id"), "prj", "project_id", nullable=True)
                assert session_id is not None and family_id is not None and principal_id is not None and workspace_id is not None
                family = families.get(family_id)
                if family is None:
                    raise AuthLifecycleError("session references unknown family")
                if family.principal_id != principal_id:
                    raise AuthLifecycleError("session principal does not match family")
                if session_id in sessions:
                    raise AuthLifecycleError("duplicate session")
                role = _role(raw.get("role", MembershipRole.VIEWER.value))
                policy_version = _snapshot_int(raw.get("policy_version", 1), "policy version", minimum=1)
                generation = _snapshot_int(raw.get("generation", 0), "session generation")
                if generation != family.generation:
                    raise AuthLifecycleError("session generation does not match family")
                access_token_hash = _snapshot_hash(raw.get("access_token_hash"), "access token hash")
                current_refresh_hash = _snapshot_hash(raw.get("current_refresh_hash"), "current refresh hash")
                if access_token_hash in access_hashes:
                    raise AuthLifecycleError("duplicate access token hash")
                access_hashes.add(access_token_hash)
                session = _SessionState(
                    session_id,
                    family_id,
                    principal_id,
                    workspace_id,
                    project_id,
                    role,
                    policy_version,
                    access_token_hash,
                    current_refresh_hash,
                    _parse_required_time(raw.get("access_expires_at")),
                    _parse_required_time(raw.get("refresh_expires_at")),
                    generation,
                    _parse_time(raw.get("revoked_at")),
                )
                sessions[session_id] = session
                family.session_ids.add(session_id)
                if session.revoked_at is None and family.revoked_at is None:
                    access_index[access_token_hash] = session_id

            active_refresh_by_session: dict[str, str] = {}
            for raw in _list_of_mappings(snapshot.get("refresh_tokens")):
                token_hash = _snapshot_hash(raw.get("token_hash"), "refresh token hash")
                if token_hash in refresh_index:
                    raise AuthLifecycleError("duplicate refresh token hash")
                session_id = _snapshot_id(raw.get("session_id"), "ses", "refresh session_id")
                family_id = _snapshot_id(raw.get("family_id"), "rtf", "refresh family_id")
                assert session_id is not None and family_id is not None
                session = sessions.get(session_id)
                family = families.get(family_id)
                if session is None or family is None:
                    raise AuthLifecycleError("refresh token references unknown session/family")
                if session.family_id != family_id or family.principal_id != session.principal_id:
                    raise AuthLifecycleError("refresh token scope links are inconsistent")
                generation = _snapshot_int(raw.get("generation", 0), "refresh generation")
                if generation > family.generation or generation > session.generation:
                    raise AuthLifecycleError("refresh generation is ahead of family")
                used = _snapshot_bool(raw.get("used", False), "refresh used flag")
                if used and generation >= family.generation:
                    raise AuthLifecycleError("used refresh token has current generation")
                if not used:
                    if generation != family.generation or generation != session.generation:
                        raise AuthLifecycleError("unused refresh token is not current generation")
                    if session_id in active_refresh_by_session:
                        raise AuthLifecycleError("session has multiple current refresh tokens")
                    active_refresh_by_session[session_id] = token_hash
                refresh_index[token_hash] = _RefreshState(
                    token_hash,
                    session_id,
                    family_id,
                    generation,
                    _parse_required_time(raw.get("expires_at")),
                    used,
                )

            for session_id, session in sessions.items():
                current = refresh_index.get(session.current_refresh_hash)
                if current is None or current.session_id != session_id or current.family_id != session.family_id:
                    raise AuthLifecycleError("session current refresh link is invalid")
                if current.used or current.generation != session.generation:
                    raise AuthLifecycleError("session current refresh is not active")
                if active_refresh_by_session.get(session_id) != session.current_refresh_hash:
                    raise AuthLifecycleError("session current refresh is not indexed")
                if current.expires_at != session.refresh_expires_at:
                    raise AuthLifecycleError("session refresh expiry does not match current token")

            audit = [
                _audit_from_mapping(raw, families=families, sessions=sessions)
                for raw in _list_of_mappings(snapshot.get("audit"))
            ]
            self._families = families
            self._sessions = sessions
            self._access_index = access_index
            self._refresh_index = refresh_index
            self._audit = audit

    restore_export = restore_state

    # -- internals -------------------------------------------------------

    def _digest(self, token: str, *, kind: str) -> str:
        if not isinstance(token, str) or len(token) < 20 or any(char in token for char in "\r\n\x00"):
            raise AuthenticationError(f"invalid {kind} token")
        try:
            return self.token_service.digest(token)
        except (TypeError, ValueError) as exc:
            raise AuthenticationError(f"invalid {kind} token") from exc

    def _membership(
        self,
        principal_id: str,
        workspace_id: str,
        project_id: str | None,
        *,
        fallback: ScopeMembership | None = None,
        minimum_policy_version: int | None = None,
    ) -> ScopeMembership:
        if self.membership_resolver is None:
            if fallback is None:
                raise ScopeDenied("membership resolver is not configured")
            membership = fallback
        else:
            resolved = self.membership_resolver(principal_id, workspace_id, project_id)
            if resolved is None:
                raise ScopeDenied("membership is missing")
            membership = ScopeMembership.from_value(resolved, principal_id=principal_id, workspace_id=workspace_id, project_id=project_id)
        if minimum_policy_version is not None and membership.policy_version < minimum_policy_version:
            raise ScopeDenied("membership policy version is stale")
        return membership

    def _scope(self, session: _SessionState, membership: ScopeMembership) -> ScopeContext:
        try:
            return ScopeContext(
                principal_id=session.principal_id,
                session_id=session.session_id,
                workspace_id=session.workspace_id,
                project_id=session.project_id,
                role=membership.role,
                policy_version=membership.policy_version,
            )
        except Exception as exc:
            raise ScopeDenied("resolved membership scope is malformed") from exc

    def _require_policy(self, operation: str, membership: ScopeMembership) -> None:
        if self.role_policy is None:
            return
        allowed: bool
        if isinstance(self.role_policy, Mapping):
            roles = self.role_policy.get(operation)
            allowed = roles is not None and membership.role in {_role(role) for role in roles}
        else:
            allowed = bool(self.role_policy(operation, membership))
        if not allowed:
            raise ScopeDenied("role policy denied the operation")

    def _credentials(self, issued: IssuedSession, session: _SessionState) -> IssuedCredentials:
        return IssuedCredentials(
            session.session_id,
            session.family_id,
            session.principal_id,
            session.workspace_id,
            session.project_id,
            session.generation,
            issued.access_token,
            issued.refresh_token,
            session.access_token_hash,
            session.current_refresh_hash,
            session.access_expires_at,
            session.refresh_expires_at,
        )

    def _record(
        self,
        event_type: str,
        session: _SessionState | None,
        *,
        family: _FamilyState | None = None,
        generation: int | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        safe_metadata = deepcopy(dict(metadata or {}))
        _validate_safe_metadata(safe_metadata)
        family = family or (self._families.get(session.family_id) if session is not None else None)
        event = AuthAuditEvent(
            event_id=opaque_id("aev"),
            event_type=event_type,
            occurred_at=_utc(self.clock()),
            principal_id=session.principal_id if session else family.principal_id if family else None,
            session_id=session.session_id if session else None,
            family_id=family.family_id if family else session.family_id if session else None,
            workspace_id=session.workspace_id if session else None,
            project_id=session.project_id if session else None,
            generation=generation,
            metadata=safe_metadata,
        )
        self._audit.append(event)


def _safe_reason(reason: str) -> str:
    if not isinstance(reason, str) or not reason or len(reason) > 80:
        return "explicit"
    try:
        _validate_safe_metadata(reason, field_name="reason")
    except AuthLifecycleError:
        return "redacted"
    if re.search(r"token|secret|password|authorization|credential|cookie|api[_-]?key", reason, re.I):
        return "redacted"
    return reason


def _validate_safe_metadata(value: Any, *, field_name: str = "metadata", _seen: set[int] | None = None) -> None:
    """Reject nested audit values that could disclose secrets or filesystem paths."""

    seen = _seen if _seen is not None else set()
    if isinstance(value, Mapping):
        marker = id(value)
        if marker in seen:
            raise AuthLifecycleError(f"{field_name} contains a cycle")
        seen.add(marker)
        try:
            for key, child in value.items():
                if not isinstance(key, str) or not key or len(key) > 80:
                    raise AuthLifecycleError(f"{field_name} has an invalid key")
                if _SECRET_KEY_RE.search(key) or _PATH_KEY_RE.search(key):
                    raise AuthLifecycleError("secret-like audit field is not allowed")
                _validate_safe_metadata(child, field_name=f"{field_name}.{key}", _seen=seen)
        finally:
            seen.remove(marker)
        return
    if isinstance(value, (list, tuple)):
        marker = id(value)
        if marker in seen:
            raise AuthLifecycleError(f"{field_name} contains a cycle")
        seen.add(marker)
        try:
            for index, child in enumerate(value):
                _validate_safe_metadata(child, field_name=f"{field_name}[{index}]", _seen=seen)
        finally:
            seen.remove(marker)
        return
    if value is None or type(value) is bool or type(value) is int:
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise AuthLifecycleError(f"{field_name} is not finite")
        return
    if isinstance(value, str):
        if len(value) > 512 or any(char in value for char in "\r\n\x00"):
            raise AuthLifecycleError(f"{field_name} contains unsafe characters")
        if (
            _TOKEN_VALUE_RE.search(value)
            or _PATH_VALUE_RE.search(value)
            or "/" in value
            or "\\" in value
            or _SECRET_KEY_RE.search(value)
            or _HASH_RE.fullmatch(value)
        ):
            raise AuthLifecycleError(f"{field_name} contains a secret or path")
        return
    raise AuthLifecycleError(f"{field_name} has an unsupported value")


def _parse_time(value: Any) -> datetime | None:
    if value is None:
        return None
    return _parse_required_time(value)


def _parse_required_time(value: Any) -> datetime:
    if not isinstance(value, str):
        raise AuthLifecycleError("snapshot timestamp is invalid")
    try:
        return _utc(datetime.fromisoformat(value))
    except ValueError as exc:
        raise AuthLifecycleError("snapshot timestamp is invalid") from exc


def _list_of_mappings(value: Any) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise AuthLifecycleError("snapshot collection is invalid")
    rows: list[Mapping[str, Any]] = []
    for row in value:
        if not isinstance(row, Mapping):
            raise AuthLifecycleError("snapshot row is invalid")
        rows.append(row)
    return rows


def _audit_from_mapping(
    raw: Mapping[str, Any],
    *,
    families: Mapping[str, _FamilyState],
    sessions: Mapping[str, _SessionState],
) -> AuthAuditEvent:
    """Parse one audit row and verify all optional scope cross-links."""

    if not isinstance(raw, Mapping):
        raise AuthLifecycleError("audit row is invalid")
    event_id = _snapshot_id(raw.get("event_id"), "aev", "audit event_id")
    if event_id is None:
        raise AuthLifecycleError("audit event_id is invalid")
    event_type = raw.get("event_type")
    if not isinstance(event_type, str) or not event_type or len(event_type) > 80 or any(char in event_type for char in "\r\n\x00"):
        raise AuthLifecycleError("audit event_type is invalid")
    if _SECRET_KEY_RE.search(event_type) or _TOKEN_VALUE_RE.search(event_type) or _PATH_VALUE_RE.search(event_type):
        raise AuthLifecycleError("audit event_type is unsafe")
    metadata = raw.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise AuthLifecycleError("audit metadata is invalid")
    _validate_safe_metadata(metadata)

    principal_id = _snapshot_id(raw.get("principal_id"), "prn", "audit principal_id", nullable=True)
    session_id = _snapshot_id(raw.get("session_id"), "ses", "audit session_id", nullable=True)
    family_id = _snapshot_id(raw.get("family_id"), "rtf", "audit family_id", nullable=True)
    workspace_id = _snapshot_id(raw.get("workspace_id"), "wsp", "audit workspace_id", nullable=True)
    project_id = _snapshot_id(raw.get("project_id"), "prj", "audit project_id", nullable=True)
    generation_raw = raw.get("generation")
    generation = None if generation_raw is None else _snapshot_int(generation_raw, "audit generation")

    session = sessions.get(session_id) if session_id is not None else None
    family = families.get(family_id) if family_id is not None else None
    if session_id is not None and session is None:
        raise AuthLifecycleError("audit references unknown session")
    if family_id is not None and family is None:
        raise AuthLifecycleError("audit references unknown family")
    if session is not None:
        if family_id is None or principal_id is None or workspace_id is None:
            raise AuthLifecycleError("audit session scope is incomplete")
        if family is not None and session.family_id != family.family_id:
            raise AuthLifecycleError("audit session/family link is inconsistent")
        if principal_id is not None and principal_id != session.principal_id:
            raise AuthLifecycleError("audit principal/session link is inconsistent")
        if workspace_id is not None and workspace_id != session.workspace_id:
            raise AuthLifecycleError("audit workspace/session link is inconsistent")
        if project_id != session.project_id:
            raise AuthLifecycleError("audit project/session link is inconsistent")
        if generation is not None and generation > session.generation:
            raise AuthLifecycleError("audit generation is ahead of session")
    if family is not None:
        if principal_id is None:
            raise AuthLifecycleError("audit family principal is missing")
        if principal_id is not None and principal_id != family.principal_id:
            raise AuthLifecycleError("audit principal/family link is inconsistent")
        if generation is not None and generation > family.generation:
            raise AuthLifecycleError("audit generation is ahead of family")
    if session is None and project_id is not None and workspace_id is None:
        # A project without its parent workspace is not a meaningful scope.
        raise AuthLifecycleError("audit project scope is incomplete")

    return AuthAuditEvent(
        event_id=event_id,
        event_type=event_type,
        occurred_at=_parse_required_time(raw.get("occurred_at")),
        principal_id=principal_id,
        session_id=session_id,
        family_id=family_id,
        workspace_id=workspace_id,
        project_id=project_id,
        generation=generation,
        metadata=deepcopy(dict(metadata)),
    )


InMemoryAuthStore = InMemoryAuthLifecycle
AuthLifecycle = InMemoryAuthLifecycle


__all__ = [
    "AuthAuditEvent",
    "AuthContext",
    "AuthLifecycle",
    "AuthLifecycleError",
    "AuthenticatedContext",
    "DefaultScopeResolver",
    "InMemoryAuthLifecycle",
    "InMemoryAuthStore",
    "InvalidRefreshToken",
    "IssuedCredentials",
    "MembershipResolver",
    "RefreshReuseDetected",
    "ScopeDenied",
    "ScopeMembership",
    "TokenExpired",
]
