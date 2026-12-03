"""Authentication, scope policy, and untrusted input guards."""

from __future__ import annotations

import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Protocol, runtime_checkable

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .domain import (
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    hash_token,
    opaque_id,
)
from .models import Principal, ProjectMembership, RefreshTokenFamily, Session, WorkspaceMembership


class AuthenticationError(Exception):
    """Invalid, expired, revoked, or replayed session token."""


@dataclass(frozen=True)
class AuthContext:
    """Trusted identity and resolved scope returned by an auth resolver."""

    principal_id: str
    session_id: str
    expires_at: datetime
    scope: ScopeContext
    # Optional lifecycle metadata used by the canonical auth/session
    # envelope.  Defaults preserve compatibility with the Foundation resolver
    # callers that only need principal/session/scope.
    family_id: str | None = None
    generation: int = 0
    refresh_expires_at: datetime | None = None


@runtime_checkable
class ScopeResolver(Protocol):
    """Resolve only a Bearer token; request headers are never a scope input."""

    async def resolve(self, authorization: str | None) -> AuthContext:
        ...


class FailClosedScopeResolver:
    """Production-safe default when no PostgreSQL auth resolver is configured."""

    async def resolve(self, authorization: str | None) -> AuthContext:
        raise AuthenticationError("authentication resolver is not configured")


class FakeScopeResolver:
    """Explicit test/dev resolver; it never trusts arbitrary scope headers."""

    def __init__(self, scope: ScopeContext, *, token: str = "fake-access-token-please-inject"):
        self.scope = scope
        self.token = token
        self.expires_at = datetime.now(timezone.utc) + timedelta(hours=1)

    async def resolve(self, authorization: str | None) -> AuthContext:
        if authorization is not None and authorization != f"Bearer {self.token}":
            raise AuthenticationError("invalid fake bearer token")
        return AuthContext(self.scope.principal_id, self.scope.session_id, self.expires_at, self.scope)


def _parse_bearer(authorization: str | None) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise AuthenticationError("Bearer authentication is required")
    token = authorization[7:].strip()
    if not token or len(token) < 20 or len(token) > 512 or any(char in token for char in "\r\n"):
        raise AuthenticationError("invalid bearer token")
    return token


class PostgresScopeResolver:
    """Resolve Bearer hash → session → membership role in PostgreSQL."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession], token_service: "TokenService"):
        self.session_factory = session_factory
        self.token_service = token_service

    async def resolve(self, authorization: str | None) -> AuthContext:
        token = _parse_bearer(authorization)
        digest = self.token_service.digest(token)
        async with self.session_factory() as session:
            row = await session.execute(
                select(Session, Principal)
                .join(Principal, Principal.id == Session.principal_id)
                .where(Session.access_token_hash == digest)
            )
            pair = row.first()
            if pair is None:
                raise AuthenticationError("invalid session")
            db_session, principal = pair
            if principal.disabled:
                raise AuthenticationError("principal is disabled")
            family = await session.scalar(
                select(RefreshTokenFamily).where(RefreshTokenFamily.id == db_session.refresh_family_id)
            )
            if family is None or family.revoked_at is not None:
                raise AuthenticationError("session family is revoked")
            self.token_service.verify_digest(token, db_session.access_token_hash, db_session.expires_at, db_session.revoked_at)
            if not db_session.workspace_id:
                raise AuthenticationError("session has no workspace scope")
            membership = await session.scalar(
                select(WorkspaceMembership).where(
                    WorkspaceMembership.principal_id == db_session.principal_id,
                    WorkspaceMembership.workspace_id == db_session.workspace_id,
                )
            )
            if membership is None:
                raise AuthenticationError("workspace membership is missing")
            role = membership.role
            if db_session.project_id:
                project_membership = await session.scalar(
                    select(ProjectMembership).where(
                        ProjectMembership.principal_id == db_session.principal_id,
                        ProjectMembership.workspace_id == db_session.workspace_id,
                        ProjectMembership.project_id == db_session.project_id,
                    )
                )
                if project_membership is None:
                    raise AuthenticationError("project membership is missing")
                role = project_membership.role
            try:
                scope = ScopeContext(
                    principal_id=db_session.principal_id,
                    session_id=db_session.id,
                    workspace_id=db_session.workspace_id,
                    project_id=db_session.project_id,
                    role=MembershipRole(role),
                    policy_version=db_session.policy_version,
                )
            except ValueError as exc:
                raise AuthenticationError("invalid persisted membership role") from exc
            return AuthContext(
                db_session.principal_id,
                db_session.id,
                db_session.access_expires_at,
                scope,
                family.id,
                int(family.generation),
                db_session.refresh_expires_at,
            )


_SECRET_KEY = re.compile(
    r"(?:^|[^A-Za-z0-9])(?:access[_-]?token|token|secret|password|cookie|authorization|api[_-]?key|credential)(?:$|[^A-Za-z0-9])",
    re.I,
)
_ABSOLUTE_PATH = re.compile(r"(?:^[A-Za-z]:[\\/]|^[/\\]{1,2}|(?:^|[\\/])\.\.(?:[\\/]|$))")
_PROMPT_SECRET_OR_PATH = re.compile(
    r"(?:"
    r"[A-Za-z][A-Za-z0-9+.-]{0,31}://"
    r"|(?<![A-Za-z0-9+.-])(?:data|mailto|javascript|tel|urn):"
    r"|\b(?:sk|rk)[-_](?:live[-_]|test[-_]|proj[-_])?[a-z0-9_-]{8,}"
    r"|\b(?:gh[pousr]_|github_pat_|xox[baprs]-)[a-z0-9_-]{8,}"
    r"|\b(?:hf_|sta_|str_)[a-z0-9_-]{20,}"
    r"|\beyJ[a-z0-9_-]{10,}\.[a-z0-9_-]+\.[a-z0-9_-]+"
    r"|\bAKIA[A-Z0-9]{16}\b|\bAIza[a-z0-9_-]{20,}"
    r"|(?:^|\s)(?:bearer\s+|(?:api[_-]?key|access[_-]?token|refresh[_-]?token|token|authorization|credential|cookie|private[_-]?key|password|secret)\s*[:=])"
    r"|(?:^|\s)(?:[A-Za-z]:[\\/]|\.\.?[\\/])"
    r"|(?:^|\s)[^\s,]+[\\/][^\s,]+\.(?:safetensors|ckpt|pt|pth|bin|json|ya?ml|png|jpe?g|webp)(?:$|\s)"
    r")",
    re.IGNORECASE,
)


def reject_secret_or_path(value: Any, field: str = "value") -> None:
    """Recursively reject credentials and filesystem paths in persisted DTOs."""

    if isinstance(value, Mapping):
        for key, child in value.items():
            key = str(key)
            if _SECRET_KEY.search(key):
                raise ValueError(f"secret-like field is not allowed: {field}.{key}")
            reject_secret_or_path(child, f"{field}.{key}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            reject_secret_or_path(child, f"{field}[{index}]")
    elif isinstance(value, str) and (_ABSOLUTE_PATH.search(value) or "\x00" in value):
        raise ValueError(f"unsafe path/value in {field}")


def reject_prompt_source(value: str, field: str = "prompt") -> None:
    """Reject secrets, URLs, and likely filesystem paths in prompt text.

    Prompt templates remain ordinary provider-neutral text, but they are
    persisted and later replayed as immutable library revisions.  Keep the
    scanner intentionally narrow so normal tags/namespaces with slashes are
    still valid while obvious credentials, external URLs, and model files are
    rejected at the server boundary.
    """

    if not isinstance(value, str) or "\x00" in value or _PROMPT_SECRET_OR_PATH.search(value):
        raise ValueError(f"unsafe prompt source in {field}")


@dataclass(frozen=True)
class IssuedSession:
    session_id: str
    principal_id: str
    access_token: str
    refresh_token: str
    access_token_hash: str
    refresh_token_hash: str
    access_expires_at: datetime
    refresh_expires_at: datetime


class TokenService:
    """Opaque access/refresh token issuer.

    Only SHA-256/HMAC digests are returned to persistence callers.  The
    plaintext values exist in the return object solely at issuance time.
    """

    def __init__(self, pepper: str | None = None, access_ttl: timedelta = timedelta(minutes=15), refresh_ttl: timedelta = timedelta(days=30)):
        self.pepper = pepper or secrets.token_hex(32)
        self.access_ttl = access_ttl
        self.refresh_ttl = refresh_ttl

    def issue(self, principal_id: str, session_id: str | None = None) -> IssuedSession:
        sid = session_id or opaque_id("ses")
        now = datetime.now(timezone.utc)
        access = f"sta_{secrets.token_urlsafe(32)}"
        refresh = f"str_{secrets.token_urlsafe(48)}"
        return IssuedSession(
            session_id=sid,
            principal_id=principal_id,
            access_token=access,
            refresh_token=refresh,
            access_token_hash=hash_token(access, self.pepper),
            refresh_token_hash=hash_token(refresh, self.pepper),
            access_expires_at=now + self.access_ttl,
            refresh_expires_at=now + self.refresh_ttl,
        )

    def digest(self, token: str) -> str:
        return hash_token(token, self.pepper)

    def verify_digest(self, token: str, expected_digest: str, expires_at: datetime, revoked_at: datetime | None = None) -> None:
        if revoked_at is not None or expires_at <= datetime.now(timezone.utc):
            raise AuthenticationError("session is expired or revoked")
        if not secrets.compare_digest(self.digest(token), expected_digest):
            raise AuthenticationError("invalid session token")


class ScopePolicy:
    """Triple-layer scope guard used by API services and worker callbacks."""

    def require_workspace(self, scope: ScopeContext, workspace_id: str) -> None:
        if scope.workspace_id != workspace_id:
            raise ScopeViolation("workspace is outside principal scope")

    def require_project(self, scope: ScopeContext, workspace_id: str, project_id: str) -> None:
        self.require_workspace(scope, workspace_id)
        if scope.project_id != project_id:
            raise ScopeViolation("project is outside principal scope")

    def require_role(self, scope: ScopeContext, *roles: MembershipRole) -> None:
        if scope.role not in roles:
            raise ScopeViolation("role is not permitted for this operation")

    def require_write(self, scope: ScopeContext) -> None:
        if not scope.can_write():
            raise ScopeViolation("write permission is required")

    def require_admin(self, scope: ScopeContext) -> None:
        if not scope.can_admin():
            raise ScopeViolation("administrator permission is required")


__all__ = [
    "AuthContext",
    "AuthenticationError",
    "FailClosedScopeResolver",
    "FakeScopeResolver",
    "IssuedSession",
    "PostgresScopeResolver",
    "ScopePolicy",
    "ScopeResolver",
    "TokenService",
    "reject_prompt_source",
    "reject_secret_or_path",
]
