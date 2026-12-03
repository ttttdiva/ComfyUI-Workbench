"""Credential-free direct entry for the Studio application.

The direct entry is the normal way to use Studio from this PC and from other
PCs that reach the PC directly.  It is selected by the *listener that accepted
the connection*, never by a request header, Host, Origin, client address, or
browser state:

* The launcher starts a dedicated API process with the trusted
  ``GENERATION_STUDIO_PROCESS_ENTRYPOINT=direct`` marker on a loopback port.
* Only the direct Caddy site proxies to that port.  The authenticated public
  Caddy site keeps proxying to the public API port.
* Every request is checked against the ASGI ``server`` socket tuple, so a
  public-API process can never answer as direct even if a header claims so.

Requests on this entry need no cookie, session, or token.  The workspace,
project, and principal that domain operations require are an *execution
context* resolved from launcher configuration plus the existing durable
membership rows.  They are not credentials and are never issued to clients.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from fastapi import HTTPException, Request

from generation_studio.domain import ScopeContext
from generation_studio.security import AuthContext

DIRECT_HOST = "127.0.0.1"
DIRECT_PORT = 8001
ENTRY_PATH = "/api/v1/entry"
ENTRY_CONTEXT_PATH = "/api/v1/entry/context"
DIRECT_MARKER = "direct"

# Credential-issuing and companion surfaces belong to the authenticated public
# entry.  The direct process does not mount a second copy of them.
DIRECT_BLOCKED_PREFIXES = (
    "/api/v1/auth/",
    "/api/v1/external/companion-sessions",
)

_ID_PATTERNS = {
    "principal_id": re.compile(r"^prn_[A-Za-z0-9_-]{8,160}$"),
    "workspace_id": re.compile(r"^wsp_[A-Za-z0-9_-]{8,160}$"),
    "project_id": re.compile(r"^prj_[A-Za-z0-9_-]{8,160}$"),
}
_FORBIDDEN_SCOPE_HEADERS = frozenset(
    {"x-principal", "x-principal-id", "x-session", "x-session-id", "x-workspace", "x-workspace-id", "x-project", "x-project-id", "x-role"}
)
_FORBIDDEN_SCOPE_PREFIXES = ("x-principal-", "x-session-", "x-workspace-", "x-project-", "x-role-")
_CONTEXT_LIFETIME = timedelta(hours=12)

MembershipLookup = Callable[[str, str, "str | None"], Awaitable[Any]]


class DirectEntryConfigurationError(ValueError):
    """The direct process was started without a complete execution context."""


def _validated_id(value: Any, field_name: str) -> str:
    text = str(value or "").strip()
    if not _ID_PATTERNS[field_name].fullmatch(text):
        raise DirectEntryConfigurationError(f"{field_name} must name an existing {field_name.split('_', 1)[0]} identity")
    return text


@dataclass(frozen=True)
class DirectEntryConfig:
    """Launcher-owned direct listener and execution context."""

    principal_id: str
    workspace_id: str
    project_id: str
    host: str = DIRECT_HOST
    port: int = DIRECT_PORT

    def __post_init__(self) -> None:
        if self.host != DIRECT_HOST:
            raise DirectEntryConfigurationError("direct API listener must be literal 127.0.0.1 behind the direct site")
        if not isinstance(self.port, int) or isinstance(self.port, bool) or not 1024 <= self.port <= 65535:
            raise DirectEntryConfigurationError("direct API port must be a user-space TCP port")
        _validated_id(self.principal_id, "principal_id")
        _validated_id(self.workspace_id, "workspace_id")
        _validated_id(self.project_id, "project_id")

    @property
    def session_id(self) -> str:
        # A stable, non-secret execution-context id so domain records that
        # carry ``session_id`` stay well-formed.  It is not a DB session row
        # and cannot be presented anywhere as a credential.
        return "ses_direct_" + self.principal_id.split("_", 1)[1][:48]

    @classmethod
    def from_env(cls, environ: Mapping[str, str]) -> DirectEntryConfig:
        raw_port = str(environ.get("GENERATION_STUDIO_DIRECT_API_PORT", "") or DIRECT_PORT).strip()
        try:
            port = int(raw_port)
        except ValueError as exc:
            raise DirectEntryConfigurationError("direct API port must be a user-space TCP port") from exc
        return cls(
            principal_id=_validated_id(environ.get("GENERATION_STUDIO_DIRECT_PRINCIPAL_ID"), "principal_id"),
            workspace_id=_validated_id(environ.get("GENERATION_STUDIO_DIRECT_WORKSPACE_ID"), "workspace_id"),
            project_id=_validated_id(environ.get("GENERATION_STUDIO_DIRECT_PROJECT_ID"), "project_id"),
            port=port,
        )


def is_direct_listener(request: Request, config: DirectEntryConfig) -> bool:
    """True only when the accepting socket is the configured direct port."""

    server = request.scope.get("server")
    return (
        isinstance(server, (tuple, list))
        and len(server) == 2
        and server[0] == config.host
        and server[1] == config.port
    )


def reject_scope_headers(request: Request) -> None:
    if any(
        name.lower() in _FORBIDDEN_SCOPE_HEADERS or name.lower().startswith(_FORBIDDEN_SCOPE_PREFIXES)
        for name in request.headers
    ):
        raise HTTPException(status_code=400, detail="scope headers are not accepted")


class DirectExecutionContext:
    """Process-wide execution context for the credential-free entry.

    Studio is a single-owner workbench, so the direct entry shares one
    selected project across this PC and other direct clients.  A project
    switch is accepted only after the durable membership lookup confirms it.
    """

    def __init__(self, config: DirectEntryConfig, membership_lookup: MembershipLookup) -> None:
        self.config = config
        self._membership_lookup = membership_lookup
        self._project_id = config.project_id
        self._lock = threading.Lock()

    @property
    def project_id(self) -> str:
        with self._lock:
            return self._project_id

    async def _context_for(self, project_id: str, *, denied_status: int = 503) -> AuthContext:
        try:
            membership = await self._membership_lookup(self.config.principal_id, self.config.workspace_id, project_id)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001 - never surfaces as a sign-in prompt
            # A missing configured membership is an operator configuration
            # problem (503); a denied project switch is a 403.  Neither asks
            # the client for credentials.
            detail = "direct execution context is unavailable" if denied_status == 503 else "project is outside the direct execution context"
            raise HTTPException(status_code=denied_status, detail=detail) from exc
        role = getattr(membership, "role", None)
        if role is None:
            raise HTTPException(status_code=503, detail="direct execution context is unavailable")
        scope = ScopeContext(
            principal_id=self.config.principal_id,
            session_id=self.config.session_id,
            workspace_id=self.config.workspace_id,
            project_id=project_id,
            role=role,
            policy_version=int(getattr(membership, "policy_version", 1) or 1),
        )
        return AuthContext(
            principal_id=self.config.principal_id,
            session_id=self.config.session_id,
            expires_at=datetime.now(timezone.utc) + _CONTEXT_LIFETIME,
            scope=scope,
        )

    async def resolve(self) -> AuthContext:
        return await self._context_for(self.project_id)

    async def switch_project(self, project_id: str) -> AuthContext:
        try:
            target = _validated_id(project_id, "project_id")
        except DirectEntryConfigurationError as exc:
            raise HTTPException(status_code=422, detail="project_id is invalid") from exc
        context = await self._context_for(target, denied_status=403)
        with self._lock:
            self._project_id = target
        return context


def entry_descriptor(entry: str) -> dict[str, Any]:
    return {"schema_version": "1.0", "entry": entry, "auth_required": entry != DIRECT_MARKER}


def context_snapshot(context: AuthContext) -> dict[str, Any]:
    scope = context.scope
    return {
        "schema_version": "1.0",
        "entry": DIRECT_MARKER,
        "auth_required": False,
        "session": {
            "session_id": context.session_id,
            "principal_id": context.principal_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "role": getattr(scope.role, "value", str(scope.role)),
            "policy_version": int(scope.policy_version),
        },
    }


__all__ = [
    "DIRECT_BLOCKED_PREFIXES",
    "DIRECT_HOST",
    "DIRECT_MARKER",
    "DIRECT_PORT",
    "ENTRY_CONTEXT_PATH",
    "ENTRY_PATH",
    "DirectEntryConfig",
    "DirectEntryConfigurationError",
    "DirectExecutionContext",
    "context_snapshot",
    "entry_descriptor",
    "is_direct_listener",
    "reject_scope_headers",
]
