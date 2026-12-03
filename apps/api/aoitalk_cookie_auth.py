"""Cookie transport helpers for the optional AoiTalk receiver.

The browser handoff itself is owned by ``aoitalk_auth_routes``.  This module
only owns the deliberately narrow adapter from the opaque Studio access token
cookie to the canonical authentication lifecycle.  It never resolves scope
from browser headers and it never creates a refresh transport.
"""

from __future__ import annotations

import json
import math
import re
import secrets
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from generation_studio.aoitalk_auth_receiver import AoiTalkAuthConfig
from generation_studio.security import AuthContext, AuthenticationError

ACCESS_COOKIE_NAME = "__Host-studio_access"
LOCAL_ACCESS_COOKIE_NAME = "__Host-studio_local_access"
_FOREIGN_PUBLIC_COOKIE_NAMES = frozenset({LOCAL_ACCESS_COOKIE_NAME})
COOKIE_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{8,512}$")
COOKIE_NAME_RE = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")
_MAX_COOKIE_HEADER_BYTES = 16 * 1024
_MAX_JSON_BYTES = 8 * 1024
_COOKIE_RECEIPT_KEYS = frozenset({"receipt_id", "action", "session_id", "family_id", "revoked", "revoked_at", "generation"})


@dataclass(frozen=True)
class CookieTransportPolicy:
    """Server-owned policy for one opaque access-cookie transport.

    The public AoiTalk adapter keeps its historical constants and config
    boundary.  New isolated listeners can use this small value object to
    choose a different cookie name and exact origin without copying the
    parser, cookie attributes, or receipt projection.  ``reject_cookie_names``
    is useful when two listeners deliberately use disjoint cookie namespaces.
    """

    cookie_name: str
    origin: str
    entry_path: str
    audience: str | None = None
    service: str | None = None
    reject_cookie_names: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if not isinstance(self.cookie_name, str) or COOKIE_NAME_RE.fullmatch(self.cookie_name) is None:
            raise ValueError("cookie name is invalid")
        if not isinstance(self.origin, str) or not self.origin or any(char in self.origin for char in "\r\n\x00"):
            raise ValueError("cookie origin is invalid")
        parsed = urlsplit(self.origin)
        if (
            parsed.scheme != "https"
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("cookie origin must be an exact HTTPS origin")
        if not isinstance(self.entry_path, str) or not self.entry_path.startswith("/") or self.entry_path != self.entry_path.strip():
            raise ValueError("cookie entry path is invalid")
        entry = urlsplit(self.entry_path)
        if entry.query or entry.fragment or "\\" in self.entry_path or "\x00" in self.entry_path:
            raise ValueError("cookie entry path is invalid")
        if self.audience is not None and (not isinstance(self.audience, str) or not self.audience.strip()):
            raise ValueError("cookie audience is invalid")
        if self.service is not None and (not isinstance(self.service, str) or not self.service.strip()):
            raise ValueError("cookie service is invalid")
        if (self.service is None) != (self.audience is None):
            raise ValueError("cookie service and audience must be configured together")
        rejected = frozenset(self.reject_cookie_names)
        if any(COOKIE_NAME_RE.fullmatch(value or "") is None for value in rejected):
            raise ValueError("rejected cookie name is invalid")
        object.__setattr__(self, "reject_cookie_names", rejected)

    @property
    def host(self) -> str:
        """Return the exact host:port portion used by the boundary guard."""

        return urlsplit(self.origin).netloc


class CookieAuthInputError(AuthenticationError):
    """An ambiguous or malformed transport input.

    This error deliberately carries no ``clear_cookie`` marker.  A malformed
    request must not delete a still-valid browser session (for example, when a
    CSRF request adds a duplicate header).
    """


def _single_header(request: Request, name: str) -> str | None:
    values = request.headers.getlist(name)
    if len(values) != 1:
        return None if not values else "__duplicate__"
    return values[0]


def _cookie_parts(header: str) -> list[tuple[str, str]]:
    if not isinstance(header, str) or len(header.encode("latin-1", errors="ignore")) > _MAX_COOKIE_HEADER_BYTES:
        raise CookieAuthInputError("malformed cookie header")
    if not header.strip():
        raise CookieAuthInputError("malformed cookie header")
    result: list[tuple[str, str]] = []
    for raw_part in header.split(";"):
        part = raw_part.strip()
        if not part:
            continue
        name, separator, value = part.partition("=")
        name = name.strip()
        if not separator or not name or COOKIE_NAME_RE.fullmatch(name) is None:
            raise CookieAuthInputError("malformed cookie header")
        if any(ord(char) < 0x20 or ord(char) == 0x7F or char in ";\r\n" for char in value):
            raise CookieAuthInputError("malformed cookie header")
        result.append((name, value.strip()))
    if not result:
        raise CookieAuthInputError("malformed cookie header")
    return result


def read_cookie(request: Request, cookie_name: str) -> str | None:
    """Read one cookie name while rejecting duplicate and malformed headers."""

    values: list[str] = []
    for header in request.headers.getlist("cookie"):
        for name, value in _cookie_parts(header):
            if name == cookie_name:
                values.append(value)
    if len(values) > 1:
        raise CookieAuthInputError("duplicate cookie")
    return values[0] if values else None


def authorization_header(request: Request) -> str | None:
    """Return the single Authorization value, rejecting duplicates."""

    values = request.headers.getlist("authorization")
    if len(values) > 1:
        raise CookieAuthInputError("duplicate authorization header")
    return values[0] if values else None


def select_transport(
    request: Request,
    *,
    policy: CookieTransportPolicy | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(authorization, access_cookie)`` with mixed input rejected."""

    authorization = authorization_header(request)
    cookie_name = policy.cookie_name if policy is not None else ACCESS_COOKIE_NAME
    rejected_cookie_names = policy.reject_cookie_names if policy is not None else _FOREIGN_PUBLIC_COOKIE_NAMES
    if rejected_cookie_names:
        for header in request.headers.getlist("cookie"):
            for name, _value in _cookie_parts(header):
                if name in rejected_cookie_names:
                    raise CookieAuthInputError("foreign cookie")
    cookie = read_cookie(request, cookie_name)
    if cookie is not None:
        if authorization is not None:
            raise CookieAuthInputError("cookie and authorization cannot be combined")
        if COOKIE_TOKEN_RE.fullmatch(cookie) is None:
            raise CookieAuthInputError("malformed access cookie")
        return None, cookie
    return authorization, None


def require_cookie_mutation(
    request: Request,
    config: AoiTalkAuthConfig | CookieTransportPolicy,
) -> None:
    """Apply the exact configured same-origin and Fetch Metadata boundary."""

    origin = _single_header(request, "origin")
    fetch_site = _single_header(request, "sec-fetch-site")
    expected_origin = config.origin if isinstance(config, CookieTransportPolicy) else config.callback_origin
    if origin != expected_origin or fetch_site != "same-origin":
        raise HTTPException(status_code=403, detail="same-origin request required")


def mark_cookie_clear(request: Request, cookie_name: str = ACCESS_COOKIE_NAME) -> None:
    request.state.aoitalk_cookie_clear = True
    request.state.cookie_clear_name = cookie_name


def clear_access_cookie(response: Response, *, policy: CookieTransportPolicy | None = None) -> None:
    cookie_name = policy.cookie_name if policy is not None else ACCESS_COOKIE_NAME
    response.set_cookie(
        cookie_name,
        "",
        max_age=0,
        expires=0,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )


def set_access_cookie(
    response: Response,
    credentials: Any,
    *,
    policy: CookieTransportPolicy | None = None,
) -> None:
    """Set an access cookie whose lifetime cannot exceed lifecycle expiry."""

    token = getattr(credentials, "access_token", None)
    expires_at = getattr(credentials, "access_expires_at", None)
    if not isinstance(token, str) or COOKIE_TOKEN_RE.fullmatch(token) is None:
        raise ValueError("issued access credential is invalid")
    if not isinstance(expires_at, datetime):
        raise TypeError("issued access expiry is invalid")
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    expires_at = expires_at.astimezone(UTC)
    # Floor the relative lifetime so Max-Age cannot extend past the canonical
    # lifecycle expiry by a fractional second.
    lifetime = math.floor((expires_at - datetime.now(UTC)).total_seconds())
    if lifetime <= 0:
        raise ValueError("issued access credential is expired")
    cookie_name = policy.cookie_name if policy is not None else ACCESS_COOKIE_NAME
    response.set_cookie(
        cookie_name,
        token,
        max_age=lifetime,
        expires=expires_at,
        path="/",
        secure=True,
        httponly=True,
        samesite="lax",
    )


def session_fields(context: AuthContext) -> dict[str, Any]:
    """Project the canonical current-session fields without credentials."""

    scope = context.scope
    return {
        "session_id": context.session_id,
        "family_id": getattr(context, "family_id", None),
        "principal_id": context.principal_id,
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "role": getattr(scope.role, "value", str(scope.role)),
        "policy_version": int(getattr(scope, "policy_version", 1)),
        "generation": int(getattr(context, "generation", 0)),
        "access_expires_at": context.expires_at,
        "refresh_expires_at": getattr(context, "refresh_expires_at", None) or context.expires_at,
    }


def cookie_snapshot(context: AuthContext, *, entry_path: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "transport": "cookie",
        "can_refresh": False,
        "session": session_fields(context),
        "entry_path": entry_path,
    }


def server_idempotency_key(prefix: str) -> str:
    return f"{prefix}-{secrets.token_urlsafe(32)}"


def validate_family_receipt(receipt: Any, context: AuthContext) -> bool:
    """Validate the canonical family-revocation receipt before responding."""

    if not isinstance(receipt, Mapping) or set(receipt) != _COOKIE_RECEIPT_KEYS:
        raise HTTPException(status_code=503, detail="authentication lifecycle returned an invalid receipt")
    receipt_id = receipt.get("receipt_id")
    if not isinstance(receipt_id, str) or re.fullmatch(r"arv_[A-Za-z0-9_-]{8,160}", receipt_id) is None:
        raise HTTPException(status_code=503, detail="authentication lifecycle returned an invalid receipt")
    if receipt.get("action") != "family" or receipt.get("session_id") is not None:
        raise HTTPException(status_code=503, detail="authentication lifecycle returned an invalid receipt")
    if receipt.get("family_id") != getattr(context, "family_id", None):
        raise HTTPException(status_code=503, detail="authentication lifecycle returned an invalid receipt")
    if type(receipt.get("revoked")) is not bool:
        raise HTTPException(status_code=503, detail="authentication lifecycle returned an invalid receipt")
    if not isinstance(receipt.get("revoked_at"), datetime):
        raise HTTPException(status_code=503, detail="authentication lifecycle returned an invalid receipt")
    if type(receipt.get("generation")) is not int or receipt["generation"] < 0:
        raise HTTPException(status_code=503, detail="authentication lifecycle returned an invalid receipt")
    return receipt["revoked"]


async def read_empty_json(request: Request) -> None:
    """Require the exact JSON object ``{}`` with a bounded request body."""

    if request.query_params:
        raise HTTPException(status_code=400, detail="request rejected")
    content_type = _single_header(request, "content-type")
    if content_type != "application/json":
        raise HTTPException(status_code=415, detail="request rejected")
    content_length = _single_header(request, "content-length")
    if content_length == "__duplicate__":
        raise HTTPException(status_code=400, detail="request rejected")
    if content_length is not None:
        try:
            if int(content_length) < 0 or int(content_length) > _MAX_JSON_BYTES:
                raise HTTPException(status_code=413, detail="request rejected")
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="request rejected") from exc
    chunks: list[bytes] = []
    size = 0
    try:
        async for chunk in request.stream():
            size += len(chunk)
            if size > _MAX_JSON_BYTES:
                raise HTTPException(status_code=413, detail="request rejected")
            chunks.append(chunk)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - ASGI stream failure
        raise HTTPException(status_code=400, detail="request rejected") from exc
    try:
        payload = json.loads(
            b"".join(chunks),
            object_pairs_hook=lambda pairs: _reject_duplicate_json(pairs),
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail="request rejected") from exc
    if not isinstance(payload, dict) or payload != {}:
        raise HTTPException(status_code=400, detail="request rejected")


def _reject_duplicate_json(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def _require_cookie_transport(request: Request) -> None:
    if getattr(request.state, "aoitalk_auth_transport", None) != "cookie":
        raise AuthenticationError("cookie authentication is required")


def _config_or_503(receiver: Any) -> AoiTalkAuthConfig:
    try:
        config = receiver.current_config()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="authentication receiver is unavailable") from exc
    if not isinstance(config, AoiTalkAuthConfig) or not config.enabled:
        raise HTTPException(status_code=503, detail="authentication receiver is unavailable")
    return config


def create_aoitalk_cookie_router(
    receiver: Any,
    *,
    auth_context_dependency: Callable[..., Awaitable[AuthContext]],
    auth_call: Callable[..., Awaitable[Any]],
    route_prefix: str = "",
) -> APIRouter:
    """Create current/session-check/logout routes for access-cookie auth."""

    router = APIRouter(prefix=route_prefix)

    @router.get("/api/v1/auth/aoitalk/current")
    async def aoitalk_current(
        request: Request,
        context: AuthContext = Depends(auth_context_dependency),  # noqa: B008
    ) -> JSONResponse:
        _require_cookie_transport(request)
        config = _config_or_503(receiver)
        return JSONResponse(
            content=jsonable_encoder(cookie_snapshot(context, entry_path=config.entry_path)),
            headers={"Cache-Control": "no-store", "Pragma": "no-cache", "Referrer-Policy": "no-referrer"},
        )

    @router.get("/api/v1/auth/aoitalk/session-check")
    async def aoitalk_session_check(
        request: Request,
        context: AuthContext = Depends(auth_context_dependency),  # noqa: B008
    ) -> Response:
        _require_cookie_transport(request)
        config = _config_or_503(receiver)
        service = _single_header(request, "x-azv-auth-service")
        audience = _single_header(request, "x-azv-auth-audience")
        if service != "site73" or audience != config.audience:
            raise HTTPException(status_code=403, detail="authentication service scope rejected")
        return Response(
            status_code=200,
            content=b"",
            headers={
                "Cache-Control": "no-store",
                "Pragma": "no-cache",
                "Referrer-Policy": "no-referrer",
                "X-AZV-Auth-Service": "site73",
                "X-AZV-Auth-Audience": config.audience,
                "X-AZV-Auth-Subject": context.principal_id,
            },
        )

    @router.post("/api/v1/auth/aoitalk/logout")
    async def aoitalk_logout(
        request: Request,
        context: AuthContext = Depends(auth_context_dependency),  # noqa: B008
    ) -> JSONResponse:
        _require_cookie_transport(request)
        config = _config_or_503(receiver)
        require_cookie_mutation(request, config)
        await read_empty_json(request)
        family_id = getattr(context, "family_id", None)
        if not isinstance(family_id, str) or not family_id:
            raise AuthenticationError("cookie session family is unavailable")
        try:
            receipt = await auth_call(
                "revoke_with_receipt",
                action="family",
                target_id=family_id,
                principal_id=context.principal_id,
                workspace_id=context.scope.workspace_id,
                project_id=context.scope.project_id,
                idempotency_key=server_idempotency_key("aoitalk-cookie-logout"),
                reason="cookie_self_logout",
            )
            revoked = validate_family_receipt(receipt, context)
        except Exception:  # noqa: BLE001 - logout failures are sanitized below
            # The browser explicitly requested logout after passing the
            # cookie/CSRF boundary.  Clear its local transport while returning
            # a sanitized failure; never claim that the database revoke won.
            failure = Response(
                status_code=503,
                content=b"",
                headers={"Cache-Control": "no-store", "Pragma": "no-cache", "Referrer-Policy": "no-referrer"},
            )
            clear_access_cookie(failure)
            return failure
        response = JSONResponse(
            content={
                "schema_version": "1.0",
                "transport": "cookie",
                "revoked": revoked,
            },
            headers={"Cache-Control": "no-store", "Pragma": "no-cache", "Referrer-Policy": "no-referrer"},
        )
        clear_access_cookie(response)
        return response

    return router


__all__ = [
    "ACCESS_COOKIE_NAME",
    "CookieAuthInputError",
    "CookieTransportPolicy",
    "LOCAL_ACCESS_COOKIE_NAME",
    "authorization_header",
    "clear_access_cookie",
    "cookie_snapshot",
    "create_aoitalk_cookie_router",
    "mark_cookie_clear",
    "read_cookie",
    "require_cookie_mutation",
    "select_transport",
    "server_idempotency_key",
    "session_fields",
    "set_access_cookie",
    "validate_family_receipt",
]
