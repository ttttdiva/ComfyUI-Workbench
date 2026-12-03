"""Isolated loopback cookie authentication for the local Studio listener.

The local listener is a separate process boundary.  It has one explicit
server-owned scope and a distinct cookie namespace; request headers, the
client address, and the Host header can never select that scope.  The module
contains only the source-level pilot and is disabled unless a caller supplies
an enabled :class:`LocalDirectConfig`.
"""

from __future__ import annotations

import html
import json
import mimetypes
import os
import re
import secrets
import threading
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response
from generation_studio.aoitalk_auth_receiver import (
    _validate_audience as _validate_receiver_audience,
)
from generation_studio.auth_lifecycle import ScopeDenied, TokenExpired
from generation_studio.domain import ScopeViolation
from generation_studio.security import AuthContext, AuthenticationError

from apps.api.aoitalk_cookie_auth import (
    ACCESS_COOKIE_NAME,
    CookieAuthInputError,
    CookieTransportPolicy,
    clear_access_cookie,
    cookie_snapshot,
    mark_cookie_clear,
    read_cookie,
    select_transport,
    server_idempotency_key,
    set_access_cookie,
    validate_family_receipt,
)

LOCAL_ACCESS_COOKIE_NAME = "__Host-studio_local_access"
LOCAL_FLOW_COOKIE_NAME = "__Host-studio_local_flow"
LOCAL_HOST = "127.0.0.1"
LOCAL_PORT = 18073
LOCAL_ORIGIN = f"https://{LOCAL_HOST}:{LOCAL_PORT}"
LOCAL_ENTRY_PATH = "/api/v1/auth/local/entry"
LOCAL_COMPLETE_PATH = "/api/v1/auth/local/complete"
LOCAL_CURRENT_PATH = "/api/v1/auth/local/current"
LOCAL_SESSION_CHECK_PATH = "/api/v1/auth/local/session-check"
LOCAL_LOGOUT_PATH = "/api/v1/auth/local/logout"

_ID_PATTERNS = {
    "principal_id": re.compile(r"^prn_[A-Za-z0-9_-]{8,160}$"),
    "workspace_id": re.compile(r"^wsp_[A-Za-z0-9_-]{8,160}$"),
    "project_id": re.compile(r"^prj_[A-Za-z0-9_-]{8,160}$"),
}
_FLOW_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
_LOCAL_AUTH_SERVICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_LOCAL_HEADER_NAMES = frozenset(
    {
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-proto",
        "x-forwarded-prefix",
    }
)
_FORBIDDEN_SCOPE_HEADERS = frozenset(
    {
        "x-principal",
        "x-principal-id",
        "x-session",
        "x-session-id",
        "x-workspace",
        "x-workspace-id",
        "x-project",
        "x-project-id",
        "x-role",
    }
)
_FORBIDDEN_SCOPE_PREFIXES = ("x-principal-", "x-session-", "x-workspace-", "x-project-", "x-role-")


class LocalAuthConfigurationError(ValueError):
    """The local pilot is not explicitly and safely configured."""


def _strict_bool(value: Any, *, name: str) -> bool:
    if not isinstance(value, str):
        raise LocalAuthConfigurationError(f"{name} must be a boolean")
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise LocalAuthConfigurationError(f"{name} must be a boolean")


def _validated_id(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or _ID_PATTERNS[field_name].fullmatch(value) is None:
        raise LocalAuthConfigurationError(f"{field_name} must be an explicit Studio identifier")
    return value


def _validated_path(value: Any, field_name: str) -> str:
    if value != "/":
        raise LocalAuthConfigurationError(f"{field_name} must be the fixed protected root path")
    parsed = urlsplit(value)
    if parsed.query or parsed.fragment or "\\" in value or "\x00" in value or ".." in parsed.path.split("/"):
        raise LocalAuthConfigurationError(f"{field_name} is unsafe")
    return value


def _validated_auth_service(value: Any, field_name: str) -> str:
    """Validate the non-secret service binding without normalizing it."""

    if (
        not isinstance(value, str)
        or value != value.strip()
        or not value
        or _LOCAL_AUTH_SERVICE_RE.fullmatch(value) is None
    ):
        raise LocalAuthConfigurationError(f"{field_name} is invalid")
    return value


def _validated_auth_audience(value: Any, field_name: str) -> str:
    """Validate the exact audience URI used by the adjacent receiver."""

    if not isinstance(value, str) or value != value.strip():
        raise LocalAuthConfigurationError(f"{field_name} is invalid")
    try:
        # Keep local direct's audience binding byte-for-byte aligned with the
        # public receiver: canonical HTTPS netloc/path, no query/fragment,
        # percent encoding, dot segments, credentials, or control characters.
        return _validate_receiver_audience(value)
    except (TypeError, ValueError) as exc:
        raise LocalAuthConfigurationError(f"{field_name} is invalid") from exc


@dataclass(frozen=True)
class LocalDirectConfig:
    """Validated process-owned local listener and scope selection."""

    enabled: bool = False
    host: str = LOCAL_HOST
    port: int = LOCAL_PORT
    origin: str | None = None
    principal_id: str | None = None
    workspace_id: str | None = None
    project_id: str | None = None
    protected_path: str = "/"
    static_root: Path | None = None
    tls_certfile: Path | None = None
    tls_keyfile: Path | None = None
    service: str | None = None
    audience: str | None = None
    flow_ttl_seconds: int = 60
    flow_capacity: int = 32

    def __post_init__(self) -> None:
        if self.host != LOCAL_HOST:
            raise LocalAuthConfigurationError("local listener host must be literal 127.0.0.1")
        if type(self.port) is not int or not (1024 <= self.port <= 65535) or self.port in {6003, 8000}:
            raise LocalAuthConfigurationError("local listener port is invalid")
        expected_origin = f"https://{self.host}:{self.port}"
        origin = self.origin or expected_origin
        if origin != expected_origin:
            raise LocalAuthConfigurationError("local listener origin must be the exact HTTPS literal origin")
        parsed = urlsplit(origin)
        if parsed.scheme != "https" or parsed.hostname != LOCAL_HOST or parsed.port != self.port or parsed.path or parsed.query or parsed.fragment:
            raise LocalAuthConfigurationError("local listener origin is invalid")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "protected_path", _validated_path(self.protected_path, "protected_path"))
        if self.static_root is not None:
            try:
                object.__setattr__(self, "static_root", Path(self.static_root).resolve())
            except (TypeError, ValueError, OSError) as exc:
                raise LocalAuthConfigurationError("local static root is invalid") from exc
        for field_name in ("tls_certfile", "tls_keyfile"):
            value = getattr(self, field_name)
            if value is not None:
                try:
                    path = Path(value)
                except (TypeError, ValueError, OSError) as exc:
                    raise LocalAuthConfigurationError(f"local {field_name} is invalid") from exc
                if not path.is_absolute():
                    raise LocalAuthConfigurationError(f"local {field_name} must be an absolute path")
                object.__setattr__(self, field_name, path)
        if self.enabled:
            for field_name in ("principal_id", "workspace_id", "project_id"):
                _validated_id(getattr(self, field_name), field_name)
        elif any(value is not None for value in (self.principal_id, self.workspace_id, self.project_id)):
            # Disabled source defaults may carry no partial mapping.  This
            # prevents a typo from silently becoming a future activation.
            for field_name in ("principal_id", "workspace_id", "project_id"):
                value = getattr(self, field_name)
                if value is not None:
                    _validated_id(value, field_name)
        if type(self.flow_ttl_seconds) is not int or not 1 <= self.flow_ttl_seconds <= 300:
            raise LocalAuthConfigurationError("local flow TTL is invalid")
        if type(self.flow_capacity) is not int or not 1 <= self.flow_capacity <= 256:
            raise LocalAuthConfigurationError("local flow capacity is invalid")
        for field_name in ("service", "audience"):
            value = getattr(self, field_name)
            if value is not None:
                if field_name == "service":
                    _validated_auth_service(value, f"local {field_name}")
                else:
                    _validated_auth_audience(value, f"local {field_name}")
        if (self.service is None) != (self.audience is None):
            raise LocalAuthConfigurationError("local service and audience must be configured together")

    @property
    def policy(self) -> CookieTransportPolicy:
        return CookieTransportPolicy(
            cookie_name=LOCAL_ACCESS_COOKIE_NAME,
            origin=self.origin or LOCAL_ORIGIN,
            entry_path=LOCAL_ENTRY_PATH,
            audience=self.audience,
            service=self.service,
            reject_cookie_names=frozenset({ACCESS_COOKIE_NAME}),
        )

    def default_scope(self, principal_id: str) -> Mapping[str, str]:
        """Return only the configured IDs; membership supplies role/policy."""

        if not self.enabled or principal_id != self.principal_id:
            raise ScopeViolation("local principal mapping is unavailable")
        assert self.workspace_id is not None and self.project_id is not None
        return {
            "principal_id": principal_id,
            "workspace_id": self.workspace_id,
            "project_id": self.project_id,
        }

    @classmethod
    def disabled(cls) -> LocalDirectConfig:
        return cls(enabled=False)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> LocalDirectConfig:
        """Read only ``GENERATION_STUDIO_LOCAL_*`` pilot settings."""

        env = dict(os.environ if environ is None else environ)
        raw_enabled = env.get("GENERATION_STUDIO_LOCAL_DIRECT_ENABLED")
        if raw_enabled is None or not raw_enabled.strip():
            return cls.disabled()
        enabled = _strict_bool(raw_enabled, name="GENERATION_STUDIO_LOCAL_DIRECT_ENABLED")
        if not enabled:
            return cls.disabled()
        raw_port = env.get("GENERATION_STUDIO_LOCAL_API_PORT", str(LOCAL_PORT)).strip()
        try:
            port = int(raw_port, 10)
        except (TypeError, ValueError) as exc:
            raise LocalAuthConfigurationError("GENERATION_STUDIO_LOCAL_API_PORT is invalid") from exc
        static_value = env.get("GENERATION_STUDIO_LOCAL_FRONTEND_ROOT")
        service = (
            _validated_auth_service(env.get("GENERATION_STUDIO_LOCAL_AUTH_SERVICE"), "GENERATION_STUDIO_LOCAL_AUTH_SERVICE")
            if "GENERATION_STUDIO_LOCAL_AUTH_SERVICE" in env
            else None
        )
        audience = (
            _validated_auth_audience(env.get("GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE"), "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE")
            if "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE" in env
            else None
        )
        return cls(
            enabled=True,
            port=port,
            origin=env.get("GENERATION_STUDIO_LOCAL_ORIGIN") or None,
            principal_id=_validated_id(env.get("GENERATION_STUDIO_LOCAL_PRINCIPAL_ID"), "principal_id"),
            workspace_id=_validated_id(env.get("GENERATION_STUDIO_LOCAL_WORKSPACE_ID"), "workspace_id"),
            project_id=_validated_id(env.get("GENERATION_STUDIO_LOCAL_PROJECT_ID"), "project_id"),
            protected_path="/",
            static_root=Path(static_value).resolve() if static_value else None,
            service=service,
            audience=audience,
        )


@dataclass(frozen=True)
class _LocalFlow:
    flow_id: str
    nonce: str
    expires_at: float


class LocalAuthFlowStore:
    """Bounded in-memory single-use entry flow state."""

    def __init__(self, *, ttl_seconds: int = 60, capacity: int = 32, clock: Callable[[], float] | None = None) -> None:
        self.ttl_seconds = ttl_seconds
        self.capacity = capacity
        self.clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._flows: dict[str, _LocalFlow] = {}

    def _prune(self, now: float) -> None:
        expired = [key for key, flow in self._flows.items() if flow.expires_at <= now]
        for key in expired:
            self._flows.pop(key, None)
        while len(self._flows) >= self.capacity:
            self._flows.pop(next(iter(self._flows)), None)

    def issue(self) -> _LocalFlow:
        now = float(self.clock())
        with self._lock:
            self._prune(now)
            flow = _LocalFlow(
                flow_id=secrets.token_urlsafe(32),
                nonce=secrets.token_urlsafe(32),
                expires_at=now + self.ttl_seconds,
            )
            self._flows[flow.flow_id] = flow
            return flow

    def consume(self, flow_id: str, nonce: str) -> bool:
        if not isinstance(flow_id, str) or not isinstance(nonce, str):
            return False
        if _FLOW_TOKEN_RE.fullmatch(flow_id) is None or _FLOW_TOKEN_RE.fullmatch(nonce) is None:
            return False
        now = float(self.clock())
        with self._lock:
            flow = self._flows.pop(flow_id, None)
            if flow is None or flow.expires_at <= now:
                return False
            return secrets.compare_digest(flow.nonce, nonce)


def _single_header(request: Request, name: str) -> str | None:
    values = request.headers.getlist(name)
    if len(values) != 1:
        return None if not values else "__duplicate__"
    return values[0]


def enforce_local_boundary(request: Request, config: LocalDirectConfig, *, require_origin: bool = False) -> None:
    """Require the listener's real ASGI provenance plus exact HTTPS origin."""

    if not config.enabled:
        raise HTTPException(status_code=404, detail="not found")
    if any(name.lower() in _LOCAL_HEADER_NAMES for name in request.headers):
        raise HTTPException(status_code=404, detail="not found")
    scope = request.scope
    if scope.get("scheme") != "https":
        raise HTTPException(status_code=404, detail="not found")
    server = scope.get("server")
    if not isinstance(server, (tuple, list)) or len(server) != 2 or server[0] != config.host or server[1] != config.port:
        raise HTTPException(status_code=404, detail="not found")
    host = _single_header(request, "host")
    if host != config.host + f":{config.port}":
        raise HTTPException(status_code=404, detail="not found")
    client = scope.get("client")
    if not isinstance(client, (tuple, list)) or not client or client[0] != "127.0.0.1":
        raise HTTPException(status_code=404, detail="not found")
    if require_origin and (_single_header(request, "origin") != config.origin or _single_header(request, "sec-fetch-site") != "same-origin"):
        raise HTTPException(status_code=403, detail="same-origin request required")


def require_local_entry_metadata(request: Request) -> None:
    """Only allow a browser navigation from the loopback document context."""

    fetch_site = _single_header(request, "sec-fetch-site")
    fetch_mode = _single_header(request, "sec-fetch-mode")
    fetch_dest = _single_header(request, "sec-fetch-dest")
    if fetch_site not in {"none", "same-origin"} or fetch_mode != "navigate" or fetch_dest != "document":
        raise HTTPException(status_code=403, detail="browser navigation metadata required")


def reject_local_scope_headers(request: Request) -> None:
    if any(
        name.lower() in _FORBIDDEN_SCOPE_HEADERS
        or any(name.lower().startswith(prefix) for prefix in _FORBIDDEN_SCOPE_PREFIXES)
        for name in request.headers
    ):
        raise AuthenticationError("scope headers are not accepted")


async def local_auth_context_dependency(
    request: Request,
    *,
    config: LocalDirectConfig,
    auth_call: Callable[..., Awaitable[Any]],
) -> AuthContext:
    """Resolve only the local cookie through the canonical lifecycle."""

    enforce_local_boundary(request, config, require_origin=request.method.upper() in {"POST", "PUT", "PATCH", "DELETE"})
    reject_local_scope_headers(request)
    try:
        authorization, access_cookie = select_transport(request, policy=config.policy)
    except CookieAuthInputError as exc:
        raise AuthenticationError("local cookie transport is invalid") from exc
    if authorization is not None or access_cookie is None:
        raise AuthenticationError("local cookie authentication is required")
    try:
        result = await auth_call("authenticate_access", access_cookie)
    except TokenExpired:
        mark_cookie_clear(request, LOCAL_ACCESS_COOKIE_NAME)
        request.state.local_cookie_clear = True
        request.state.local_cookie_recoverable = True
        raise AuthenticationError("local cookie authentication failed")
    except ScopeViolation:
        raise AuthenticationError("local cookie authentication failed")
    except AuthenticationError:
        mark_cookie_clear(request, LOCAL_ACCESS_COOKIE_NAME)
        request.state.local_cookie_clear = True
        request.state.local_cookie_recoverable = True
        raise AuthenticationError("local cookie authentication failed")
    if hasattr(result, "as_auth_context"):
        result = result.as_auth_context()
    if not isinstance(result, AuthContext):
        raise AuthenticationError("local authentication returned invalid context")
    if (
        result.principal_id != config.principal_id
        or result.scope.workspace_id != config.workspace_id
        or result.scope.project_id != config.project_id
    ):
        raise AuthenticationError("local cookie scope is not configured")
    request.state.local_auth_transport = "cookie"
    return result


def _clear_flow_cookie(response: Response) -> None:
    response.set_cookie(
        LOCAL_FLOW_COOKIE_NAME,
        "",
        max_age=0,
        expires=0,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )


def _entry_document(nonce: str) -> str:
    safe_nonce = html.escape(nonce, quote=True)
    return (
        '<!doctype html><html lang="ja"><head><meta charset="utf-8">'
        '<meta name="studio-auth-entrypoint" content="local">'
        f'<meta name="studio-auth-nonce" content="{safe_nonce}"></head><body>'
        '<p id="studio-auth-status" aria-live="polite">認証を確認しています。</p>'
        f'<script nonce="{safe_nonce}">'
        "(async()=>{const key='studio.cookie.logout-intent';"
        "const stop=()=>{const p=document.getElementById('studio-auth-status');if(p)p.textContent='認証を完了できませんでした。'};"
        "let storage;try{storage=window.sessionStorage;storage.getItem(key)}catch(_e){stop();return}"
        "const complete=async()=>{try{const s=document.querySelector('meta[name=studio-auth-nonce]');"
        "const n=s&&s.content;const r=await fetch('"
        + LOCAL_COMPLETE_PATH
        + "',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json'},body:JSON.stringify({nonce:n})});"
        "if(!r.ok){throw new Error('auth')};const p=await r.json();"
        "if(!p||p.entry_path!==undefined&&typeof p.entry_path!=='string'){throw new Error('snapshot')};"
        "location.replace(p.entry_path||'/')}catch(_e){stop()}};"
        "try{if(storage.getItem(key)==='1'){const p=document.getElementById('studio-auth-status');"
        "p.textContent='認証を再開するにはボタンを押してください。';const b=document.createElement('button');"
        "b.type='button';b.textContent='認証を再開';p.appendChild(document.createTextNode(' '));p.appendChild(b);"
        "b.addEventListener('click',()=>{try{storage.removeItem(key)}catch(_e){stop();return}complete()},{once:true})"
        "}else{complete()}}catch(_e){stop()}})();"
        "</script></body></html>"
    )


def _reject_duplicate_json(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


async def _read_complete_payload(request: Request) -> dict[str, Any]:
    if request.query_params:
        raise HTTPException(status_code=400, detail="request rejected")
    if _single_header(request, "content-type") != "application/json":
        raise HTTPException(status_code=415, detail="request rejected")
    length = _single_header(request, "content-length")
    if length == "__duplicate__":
        raise HTTPException(status_code=400, detail="request rejected")
    if length is not None:
        try:
            if int(length) < 0 or int(length) > 4096:
                raise HTTPException(status_code=413, detail="request rejected")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="request rejected") from exc
    chunks: list[bytes] = []
    size = 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > 4096:
                raise HTTPException(status_code=413, detail="request rejected")
            chunks.append(chunk)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - ASGI stream failure
        raise HTTPException(status_code=400, detail="request rejected") from exc
    try:
        payload = json.loads(b"".join(chunks), object_pairs_hook=_reject_duplicate_json)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request rejected") from exc
    nonce = payload.get("nonce") if isinstance(payload, dict) else None
    if not isinstance(payload, dict) or set(payload) != {"nonce"} or not isinstance(nonce, str) or _FLOW_TOKEN_RE.fullmatch(nonce) is None:
        raise HTTPException(status_code=400, detail="request rejected")
    return payload


def _local_headers() -> dict[str, str]:
    return {"Cache-Control": "no-store", "Pragma": "no-cache", "Referrer-Policy": "no-referrer"}


def _local_entry_response(config: LocalDirectConfig, flow_store: LocalAuthFlowStore) -> HTMLResponse:
    flow = flow_store.issue()
    response = HTMLResponse(
        _entry_document(flow.nonce),
        headers={
            **_local_headers(),
            "Content-Security-Policy": f"default-src 'none'; script-src 'nonce-{flow.nonce}'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; object-src 'none'",
        },
    )
    response.set_cookie(
        LOCAL_FLOW_COOKIE_NAME,
        flow.flow_id,
        max_age=config.flow_ttl_seconds,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )
    return response


async def _cleanup_issued_credentials(
    auth_call: Callable[..., Awaitable[Any]],
    credentials: Any,
) -> bool:
    """Revoke an issued family before surfacing completion failure."""

    family_id = getattr(credentials, "family_id", None)
    principal_id = getattr(credentials, "principal_id", None)
    workspace_id = getattr(credentials, "workspace_id", None)
    project_id = getattr(credentials, "project_id", None)
    if not all(isinstance(value, str) for value in (family_id, principal_id, workspace_id)):
        return False
    try:
        receipt = await auth_call(
            "revoke_with_receipt",
            action="family",
            target_id=family_id,
            principal_id=principal_id,
            workspace_id=workspace_id,
            project_id=project_id if isinstance(project_id, str) else None,
            idempotency_key=server_idempotency_key("local-completion-cleanup"),
            reason="local_completion_cleanup",
        )
    except Exception:  # noqa: BLE001 - cleanup outcome is returned as a boolean
        return False
    return (
        isinstance(receipt, Mapping)
        and receipt.get("action") == "family"
        and receipt.get("family_id") == family_id
        and receipt.get("revoked") is True
    )


def create_local_auth_router(
    config: LocalDirectConfig,
    *,
    auth_context_dependency: Callable[..., Awaitable[AuthContext]],
    auth_call: Callable[..., Awaitable[Any]],
    flow_store: LocalAuthFlowStore | None = None,
) -> APIRouter:
    """Create only the fixed local entry/completion/session routes."""

    router = APIRouter()
    flows = flow_store or LocalAuthFlowStore(ttl_seconds=config.flow_ttl_seconds, capacity=config.flow_capacity)

    @router.api_route(LOCAL_ENTRY_PATH, methods=["GET", "HEAD"])
    async def local_entry(request: Request) -> Response:
        enforce_local_boundary(request, config)
        reject_local_scope_headers(request)
        require_local_entry_metadata(request)
        if request.query_params:
            raise HTTPException(status_code=404, detail="not found")
        origin = _single_header(request, "origin")
        if origin not in {None, config.origin}:
            raise HTTPException(status_code=403, detail="same-origin request required")
        try:
            authorization, access_cookie = select_transport(request, policy=config.policy)
        except CookieAuthInputError as exc:
            raise HTTPException(status_code=400, detail="request rejected") from exc
        if authorization is not None:
            raise HTTPException(status_code=400, detail="request rejected")
        if access_cookie is None:
            return _local_entry_response(config, flows)
        try:
            await auth_context_dependency(request)
        except AuthenticationError:
            if not bool(getattr(request.state, "local_cookie_recoverable", False)):
                raise
            response = _local_entry_response(config, flows)
            clear_access_cookie(response, policy=config.policy)
            return response
        except Exception as exc:  # noqa: BLE001 - database/runtime failure is fail-closed
            raise HTTPException(status_code=503, detail="local authentication is unavailable") from exc
        return RedirectResponse(config.protected_path, status_code=303, headers=_local_headers())

    @router.post(LOCAL_COMPLETE_PATH)
    async def local_complete(request: Request) -> Response:
        enforce_local_boundary(request, config, require_origin=True)
        reject_local_scope_headers(request)
        try:
            authorization, local_access = select_transport(request, policy=config.policy)
        except CookieAuthInputError as exc:
            raise HTTPException(status_code=400, detail="request rejected") from exc
        if authorization is not None or local_access is not None:
            raise HTTPException(status_code=400, detail="request rejected")
        payload = await _read_complete_payload(request)
        try:
            flow_id = read_cookie(request, LOCAL_FLOW_COOKIE_NAME)
        except CookieAuthInputError as exc:
            raise HTTPException(status_code=400, detail="request rejected") from exc
        if not isinstance(flow_id, str) or not flows.consume(flow_id, payload["nonce"]):
            raise HTTPException(status_code=400, detail="request rejected")
        credentials: Any | None = None
        try:
            credentials = await auth_call("issue", config.principal_id, config.workspace_id, config.project_id)
            context = await auth_call("authenticate_access", credentials.access_token)
            if hasattr(context, "as_auth_context"):
                context = context.as_auth_context()
            if not isinstance(context, AuthContext):
                raise RuntimeError("local authentication returned invalid context")
            if (
                context.principal_id != config.principal_id
                or context.scope.workspace_id != config.workspace_id
                or context.scope.project_id != config.project_id
            ):
                raise AuthenticationError("local authentication returned an unexpected scope")
            response = JSONResponse(
                content=jsonable_encoder(cookie_snapshot(context, entry_path=config.protected_path)),
                headers=_local_headers(),
            )
            set_access_cookie(response, credentials, policy=config.policy)
            _clear_flow_cookie(response)
            return response
        except (AuthenticationError, ScopeViolation, ScopeDenied) as exc:
            if credentials is None:
                raise HTTPException(status_code=403, detail="local authentication is unavailable") from exc
            if not await _cleanup_issued_credentials(auth_call, credentials):
                raise HTTPException(status_code=503, detail="local authentication cleanup is unconfirmed") from exc
            raise HTTPException(status_code=503, detail="local authentication is unavailable") from exc
        except Exception as exc:  # noqa: BLE001 - sanitize lifecycle/database failures
            if credentials is not None and not await _cleanup_issued_credentials(auth_call, credentials):
                raise HTTPException(status_code=503, detail="local authentication cleanup is unconfirmed") from exc
            raise HTTPException(status_code=503, detail="local authentication is unavailable") from exc

    @router.get(LOCAL_CURRENT_PATH)
    async def local_current(
        request: Request,
        context: AuthContext = Depends(auth_context_dependency),  # noqa: B008
    ) -> JSONResponse:
        return JSONResponse(
            content=jsonable_encoder(cookie_snapshot(context, entry_path=config.protected_path)),
            headers=_local_headers(),
        )

    @router.get(LOCAL_SESSION_CHECK_PATH)
    async def local_session_check(
        request: Request,
        context: AuthContext = Depends(auth_context_dependency),  # noqa: B008
    ) -> Response:
        headers = _local_headers()
        if config.service is None or config.audience is None:
            raise HTTPException(status_code=503, detail="local authentication service scope is unavailable")
        if _single_header(request, "x-azv-auth-service") != config.service or _single_header(request, "x-azv-auth-audience") != config.audience:
            raise HTTPException(status_code=403, detail="authentication service scope rejected")
        headers.update(
            {
                "X-AZV-Auth-Service": config.service,
                "X-AZV-Auth-Audience": config.audience,
                "X-AZV-Auth-Subject": context.principal_id,
            }
        )
        return Response(status_code=200, content=b"", headers=headers)

    @router.post(LOCAL_LOGOUT_PATH)
    async def local_logout(
        request: Request,
        context: AuthContext = Depends(auth_context_dependency),  # noqa: B008
    ) -> Response:
        await _read_empty_local_json(request)
        family_id = getattr(context, "family_id", None)
        if not isinstance(family_id, str) or not family_id:
            raise AuthenticationError("local cookie session family is unavailable")
        try:
            receipt = await auth_call(
                "revoke_with_receipt",
                action="family",
                target_id=family_id,
                principal_id=context.principal_id,
                workspace_id=context.scope.workspace_id,
                project_id=context.scope.project_id,
                idempotency_key=server_idempotency_key("local-cookie-logout"),
                reason="local_cookie_self_logout",
            )
            revoked = validate_family_receipt(receipt, context)
        except Exception:  # noqa: BLE001 - do not claim DB success
            response = Response(status_code=503, content=b"", headers=_local_headers())
            clear_access_cookie(response, policy=config.policy)
            return response
        response = JSONResponse(
            content={"schema_version": "1.0", "transport": "cookie", "revoked": revoked},
            headers=_local_headers(),
        )
        clear_access_cookie(response, policy=config.policy)
        return response

    return router


async def _read_empty_local_json(request: Request) -> None:
    if request.query_params or _single_header(request, "content-type") != "application/json":
        raise HTTPException(status_code=415 if not request.query_params else 400, detail="request rejected")
    length = _single_header(request, "content-length")
    if length == "__duplicate__":
        raise HTTPException(status_code=400, detail="request rejected")
    try:
        if length is not None and not 0 <= int(length) <= 4096:
            raise HTTPException(status_code=413, detail="request rejected")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="request rejected") from exc
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > 4096:
            raise HTTPException(status_code=413, detail="request rejected")
        chunks.append(chunk)
    try:
        payload = json.loads(b"".join(chunks), object_pairs_hook=_reject_duplicate_json)
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request rejected") from exc
    if payload != {}:
        raise HTTPException(status_code=400, detail="request rejected")


def _safe_static_path(root: Path, request_path: str) -> Path:
    decoded = unquote(request_path)
    if "\x00" in decoded or "\\" in decoded:
        raise HTTPException(status_code=404, detail="not found")
    parts = [part for part in decoded.split("/") if part]
    if any(part in {".", ".."} for part in parts):
        raise HTTPException(status_code=404, detail="not found")
    candidate = (root / Path(*parts)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="not found") from exc
    return candidate


async def _require_static_context(request: Request, config: LocalDirectConfig, auth_context_dependency: Callable[..., Awaitable[AuthContext]]) -> AuthContext:
    return await auth_context_dependency(request)


def create_local_static_router(
    config: LocalDirectConfig,
    *,
    auth_context_dependency: Callable[..., Awaitable[AuthContext]],
) -> APIRouter:
    """Serve a configured production dist only after local authentication."""

    router = APIRouter()

    async def serve(request: Request, request_path: str, *, context: AuthContext | None = None) -> Response:
        enforce_local_boundary(request, config)
        if context is None:
            await _require_static_context(request, config, auth_context_dependency)
        root = config.static_root
        if root is None or not root.is_dir():
            raise HTTPException(status_code=503, detail="local frontend is unavailable")
        candidate = _safe_static_path(root, request_path)
        if candidate.is_dir():
            candidate = _safe_static_path(root, f"{request_path.rstrip('/')}/index.html")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="not found")
        media_type, _ = mimetypes.guess_type(str(candidate))
        if candidate.name == "index.html":
            try:
                document = candidate.read_text(encoding="utf-8")
            except (OSError, UnicodeError) as exc:
                raise HTTPException(status_code=503, detail="local frontend is unavailable") from exc
            entrypoint_meta = re.compile(
                r"<meta\b[^>]*\bname\s*=\s*(?:\"studio-auth-entrypoint\"|'studio-auth-entrypoint'|studio-auth-entrypoint)[^>]*>",
                re.IGNORECASE,
            )
            document = entrypoint_meta.sub("", document)
            meta = '<meta name="studio-auth-entrypoint" content="local">'
            if re.search(r"<head(?:\s[^>]*)?>", document, re.IGNORECASE):
                document = re.sub(r"(<head(?:\s[^>]*)?>)", r"\1" + meta, document, count=1, flags=re.IGNORECASE)
            else:
                document = meta + document
            return HTMLResponse(document, headers={**_local_headers(), "X-Content-Type-Options": "nosniff"})
        return FileResponse(candidate, media_type=media_type, headers={**_local_headers(), "X-Content-Type-Options": "nosniff"})

    @router.api_route("/", methods=["GET", "HEAD"])
    async def local_root(request: Request) -> Response:
        enforce_local_boundary(request, config)
        reject_local_scope_headers(request)
        require_local_entry_metadata(request)
        origin = _single_header(request, "origin")
        if origin not in {None, config.origin}:
            raise HTTPException(status_code=403, detail="same-origin request required")
        try:
            authorization, access_cookie = select_transport(request, policy=config.policy)
        except CookieAuthInputError as exc:
            raise AuthenticationError("local cookie transport is invalid") from exc
        if authorization is not None:
            raise AuthenticationError("local cookie authentication is required")
        if access_cookie is None:
            return RedirectResponse(LOCAL_ENTRY_PATH, status_code=303, headers=_local_headers())
        try:
            context = await auth_context_dependency(request)
        except AuthenticationError:
            if bool(getattr(request.state, "local_cookie_recoverable", False)):
                response = RedirectResponse(LOCAL_ENTRY_PATH, status_code=303, headers=_local_headers())
                clear_access_cookie(response, policy=config.policy)
                return response
            raise
        except Exception as exc:  # noqa: BLE001 - DB/runtime errors never reissue
            raise HTTPException(status_code=503, detail="local frontend authentication is unavailable") from exc
        return await serve(request, "index.html", context=context)

    @router.api_route("/{request_path:path}", methods=["GET", "HEAD"])
    async def local_static(request: Request, request_path: str) -> Response:
        if request_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="not found")
        return await serve(request, request_path)

    return router


__all__ = [
    "LOCAL_ACCESS_COOKIE_NAME",
    "LOCAL_COMPLETE_PATH",
    "LOCAL_CURRENT_PATH",
    "LOCAL_ENTRY_PATH",
    "LOCAL_FLOW_COOKIE_NAME",
    "LOCAL_HOST",
    "LOCAL_LOGOUT_PATH",
    "LOCAL_ORIGIN",
    "LOCAL_PORT",
    "LOCAL_SESSION_CHECK_PATH",
    "LocalAuthConfigurationError",
    "LocalAuthFlowStore",
    "LocalDirectConfig",
    "create_local_auth_router",
    "create_local_static_router",
    "enforce_local_boundary",
    "local_auth_context_dependency",
    "require_local_entry_metadata",
    "reject_local_scope_headers",
]
