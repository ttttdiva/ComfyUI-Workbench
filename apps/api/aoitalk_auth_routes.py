"""HTTP adapter for the optional AoiTalk handoff receiver."""

from __future__ import annotations

import base64
import hashlib
import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse, Response
from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthReceiver,
    AoiTalkAuthReceiverError,
)

from apps.api.aoitalk_cookie_auth import (
    ACCESS_COOKIE_NAME,
    CookieAuthInputError,
    read_cookie,
    set_access_cookie,
)

_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "Pragma": "no-cache",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
}

_COOKIE_PAYLOAD_KEYS = frozenset({"schema_version", "transport", "can_refresh", "session", "entry_path"})
_COOKIE_SESSION_KEYS = frozenset({
    "session_id",
    "family_id",
    "principal_id",
    "workspace_id",
    "project_id",
    "role",
    "policy_version",
    "generation",
    "access_expires_at",
    "refresh_expires_at",
})
_COOKIE_SECRET_KEYS = frozenset({"access_token", "refresh_token", "token_type", "credential", "cookie"})
_COOKIE_ID_PATTERNS = {
    "session_id": re.compile(r"^ses_[A-Za-z0-9_-]{8,160}$"),
    "family_id": re.compile(r"^rtf_[A-Za-z0-9_-]{8,160}$"),
    "principal_id": re.compile(r"^prn_[A-Za-z0-9_-]{8,160}$"),
    "workspace_id": re.compile(r"^wsp_[A-Za-z0-9_-]{8,160}$"),
    "project_id": re.compile(r"^prj_[A-Za-z0-9_-]{8,160}$"),
}


def _empty(status_code: int) -> Response:
    return Response(status_code=status_code, content=b"", headers=dict(_SECURITY_HEADERS))


def _single_header(request: Request, name: str) -> str | None:
    values = request.headers.getlist(name)
    if len(values) != 1:
        return None if not values else "__duplicate__"
    return values[0]


def _request_cookie(request: Request, cookie_name: str) -> str | None:
    try:
        return read_cookie(request, cookie_name)
    except CookieAuthInputError:
        return None


def _cookie_name_present(request: Request, cookie_name: str) -> bool:
    try:
        return read_cookie(request, cookie_name) is not None
    except CookieAuthInputError:
        return True


def _completion_path(config: Any) -> str:
    parsed = urlsplit(config.callback_uri)
    suffix = "/api/v1/auth/aoitalk/callback"
    prefix = parsed.path[: -len(suffix)] if parsed.path.endswith(suffix) else ""
    return f"{prefix}/api/v1/auth/aoitalk/completion"


def _complete_path(config: Any) -> str:
    parsed = urlsplit(config.callback_uri)
    suffix = "/api/v1/auth/aoitalk/callback"
    prefix = parsed.path[: -len(suffix)] if parsed.path.endswith(suffix) else ""
    return f"{prefix}/api/v1/auth/aoitalk/complete"


def callback_route_prefix(config: Any) -> str:
    """Return the exact normalized ingress prefix from the callback URI."""

    parsed = urlsplit(config.callback_uri)
    suffix = "/api/v1/auth/aoitalk/callback"
    return parsed.path[: -len(suffix)] if parsed.path.endswith(suffix) else ""


def _completion_document(config: Any) -> tuple[bytes, str]:
    """Return the fixed bootstrap document and its hash-based CSP."""

    # ``entry_path`` is already validated by AoiTalkAuthConfig.  Escape HTML
    # significant characters as an extra guard before embedding it in JS.
    entry_path = json.dumps(config.entry_path, separators=(",", ":"), ensure_ascii=True)
    complete_path = json.dumps(_complete_path(config), separators=(",", ":"), ensure_ascii=True)
    entry_path = entry_path.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    complete_path = complete_path.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    script = (
        "(async()=>{"
        "const fallback=" + entry_path + ";"
        "const complete=" + complete_path + ";"
        "const status=document.getElementById('status');"
        "const fail=()=>{status.textContent='認証を完了できませんでした。元のウィンドウで再検証してください。';};"
        "const id=(value,prefix)=>typeof value==='string'&&new RegExp('^'+prefix+'_[A-Za-z0-9_-]{8,160}$').test(value);"
        "const instant=value=>typeof value==='string'&&Number.isFinite(Date.parse(value));"
        "const validSession=session=>Boolean(session&&typeof session==='object'"
        "&&id(session.session_id,'ses')&&id(session.family_id,'rtf')"
        "&&id(session.principal_id,'prn')&&id(session.workspace_id,'wsp')"
        "&&(session.project_id===null||id(session.project_id,'prj'))"
        "&&typeof session.role==='string'&&session.role.length>0"
        "&&Number.isInteger(session.policy_version)&&session.policy_version>=1"
        "&&Number.isInteger(session.generation)&&session.generation>=0"
        "&&instant(session.access_expires_at)&&Date.parse(session.access_expires_at)>Date.now()"
        "&&instant(session.refresh_expires_at));"
        "try{"
        "const r=await fetch(complete,{method:'POST',credentials:'same-origin',"
        "headers:{'Content-Type':'application/json'},body:'{}'});"
        "if(!r.ok){fail();return;}"
        "const p=await r.json();"
        "if(!p||p.schema_version!=='1.0'||p.transport!=='cookie'||p.can_refresh!==false||!validSession(p.session)){fail();return;}"
        "try{sessionStorage.removeItem('studio.cookie.logout-intent')}catch(_e){}"
        "location.replace(fallback);"
        "}catch(_e){fail();}"
        "})();"
    )
    script_hash = base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")
    csp = (
        "default-src 'none'; connect-src 'self'; script-src 'sha256-"
        + script_hash
        + "'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; "
        "referrer no-referrer; style-src 'none'; object-src 'none'"
    )
    document = (
        "<!doctype html><html lang=\"ja\"><head><meta charset=\"utf-8\"><title>認証を完了しています</title></head>"
        "<body><p id=\"status\" role=\"status\" aria-live=\"polite\">認証を完了しています…</p><script>"
        + script
        + "</script></body></html>"
    ).encode("utf-8")
    return document, csp


def _query_exact(request: Request, expected: set[str]) -> dict[str, str] | None:
    pairs = list(request.query_params.multi_items())
    if len(pairs) != len(expected) or {key for key, _ in pairs} != expected:
        return None
    result: dict[str, str] = {}
    for key, value in pairs:
        if key in result:
            return None
        result[key] = value
    return result


def _origin_ok(request: Request, expected: str) -> bool:
    origin = _single_header(request, "origin")
    return origin == expected


def _validate_cookie_payload(payload: Any, *, entry_path: str) -> None:
    """Keep a mistaken Bearer projection from crossing the cookie boundary."""

    def contains_secret_key(value: Any) -> bool:
        if isinstance(value, Mapping):
            return any(
                (isinstance(key, str) and key in _COOKIE_SECRET_KEYS) or contains_secret_key(item)
                for key, item in value.items()
            )
        if isinstance(value, list):
            return any(contains_secret_key(item) for item in value)
        return False

    if not isinstance(payload, Mapping) or set(payload) != _COOKIE_PAYLOAD_KEYS:
        raise ValueError("cookie projection envelope is invalid")
    if contains_secret_key(payload):
        raise ValueError("cookie projection contains credentials")
    if payload.get("schema_version") != "1.0" or payload.get("transport") != "cookie" or payload.get("can_refresh") is not False:
        raise ValueError("cookie projection envelope is invalid")
    if payload.get("entry_path") != entry_path:
        raise ValueError("cookie projection entry path is invalid")
    session = payload.get("session")
    if not isinstance(session, Mapping) or set(session) != _COOKIE_SESSION_KEYS:
        raise ValueError("cookie projection session is invalid")
    for field_name, pattern in _COOKIE_ID_PATTERNS.items():
        value = session.get(field_name)
        if field_name == "project_id" and value is None:
            continue
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError("cookie projection session is invalid")
    if not isinstance(session.get("role"), str) or not session["role"]:
        raise ValueError("cookie projection session is invalid")
    if type(session.get("policy_version")) is not int or session["policy_version"] < 1:
        raise ValueError("cookie projection session is invalid")
    if type(session.get("generation")) is not int or session["generation"] < 0:
        raise ValueError("cookie projection session is invalid")
    for field_name in ("access_expires_at", "refresh_expires_at"):
        value = session.get(field_name)
        if not isinstance(value, str):
            raise TypeError("cookie projection session is invalid")
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise ValueError("cookie projection session is invalid") from exc
        if parsed.tzinfo is None:
            raise ValueError("cookie projection session is invalid")
    access_expiry = datetime.fromisoformat(session["access_expires_at"]).astimezone(UTC)
    if access_expiry <= datetime.now(UTC):
        raise ValueError("cookie projection session is expired")


def create_aoitalk_auth_router(
    receiver: AoiTalkAuthReceiver,
    *,
    issue_credentials: Callable[[str], Any | Awaitable[Any]],
    credential_payload: Callable[[Any], Any | Awaitable[Mapping[str, Any]]],
    revoke_credentials: Callable[[Any], Any | Awaitable[Any]] | None = None,
    save_private_grant: Callable[..., Any] | None = None,
    access_cookie_setter: Callable[[Response, Any], None] = set_access_cookie,
    route_prefix: str = "",
) -> APIRouter:
    """Create the optional handoff routes without changing API auth dependencies."""

    router = APIRouter(prefix=route_prefix)

    @router.get("/api/v1/auth/aoitalk/start")
    async def aoitalk_start(request: Request) -> Response:
        # The route intentionally has no request parameters.  This also
        # avoids accepting a caller supplied return URL or any client state.
        if request.query_params or _single_header(request, "authorization") is not None:
            return _empty(400)
        try:
            start_cookie_name = receiver.current_config().cookie_name
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - sanitize every unexpected configuration failure
            return _empty(503)
        try:
            if read_cookie(request, ACCESS_COOKIE_NAME) is not None:
                return _empty(400)
        except CookieAuthInputError:
            return _empty(400)
        if _cookie_name_present(request, start_cookie_name) and _request_cookie(request, start_cookie_name) is None:
            return _empty(400)
        try:
            result = await receiver.start()
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - never expose provider/config details
            return _empty(503)
        try:
            cookie_name = receiver.current_config().cookie_name
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - keep failure responses empty
            return _empty(503)
        response = Response(status_code=303, content=b"", headers={**_SECURITY_HEADERS, "Location": result.authorization_url})
        response.set_cookie(
            cookie_name,
            result.binding_cookie,
            max_age=result.max_age,
            path="/",
            secure=True,
            httponly=True,
            samesite="lax",
        )
        return response

    @router.get("/api/v1/auth/aoitalk/callback")
    async def aoitalk_callback(request: Request) -> Response:
        if _single_header(request, "authorization") is not None:
            return _empty(400)
        values = _query_exact(request, {"code", "state"})
        if values is None:
            return _empty(400)
        try:
            cookie_name = receiver.current_config().cookie_name
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - sanitize every unexpected configuration failure
            return _empty(503)
        try:
            if read_cookie(request, ACCESS_COOKIE_NAME) is not None:
                return _empty(400)
        except CookieAuthInputError:
            return _empty(400)
        try:
            cookie = read_cookie(request, cookie_name)
        except CookieAuthInputError:
            return _empty(400)
        if cookie is None:
            return _empty(400)
        try:
            await receiver.callback(state=values["state"], code=values["code"], cookie=cookie)
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - keep provider details out of the callback response
            return _empty(503)
        try:
            config = receiver.current_config()
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - sanitize every unexpected configuration failure
            return _empty(503)
        response = Response(
            status_code=303,
            content=b"",
            headers={**_SECURITY_HEADERS, "Location": _completion_path(config)},
        )
        return response

    @router.api_route("/api/v1/auth/aoitalk/completion", methods=["GET", "HEAD"])
    async def aoitalk_completion(request: Request) -> Response:
        """Serve the tiny same-origin completion bootstrap document."""

        try:
            config = receiver.current_config()
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - keep optional configuration opaque
            return _empty(503)
        document, csp = _completion_document(config)
        headers = {
            **_SECURITY_HEADERS,
            "Content-Security-Policy": csp,
            "Content-Type": "text/html; charset=utf-8",
            "Content-Length": str(len(document)),
        }
        return Response(status_code=200, content=b"" if request.method == "HEAD" else document, headers=headers)

    @router.post("/api/v1/auth/aoitalk/complete")
    async def aoitalk_complete(request: Request) -> Response:
        try:
            config = receiver.current_config()
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - keep complete responses empty on unexpected failure
            return _empty(503)
        if _single_header(request, "authorization") is not None:
            return _empty(400)
        try:
            if read_cookie(request, ACCESS_COOKIE_NAME) is not None:
                return _empty(400)
        except CookieAuthInputError:
            return _empty(400)
        if not _origin_ok(request, config.callback_origin):
            return _empty(403)
        fetch_site = _single_header(request, "sec-fetch-site")
        if fetch_site != "same-origin":
            return _empty(403)
        content_type = _single_header(request, "content-type")
        if content_type != "application/json":
            return _empty(415)
        content_length = _single_header(request, "content-length")
        if content_length == "__duplicate__":
            return _empty(400)
        if content_length is not None:
            try:
                if int(content_length) > 8192 or int(content_length) < 0:
                    return _empty(413)
            except ValueError:
                return _empty(400)
        try:
            cookie = read_cookie(request, config.cookie_name)
        except CookieAuthInputError:
            return _empty(400)
        if cookie is None:
            return _empty(400)
        try:
            chunks: list[bytes] = []
            body_size = 0
            async for chunk in request.stream():
                body_size += len(chunk)
                if body_size > 8192:
                    return _empty(413)
                chunks.append(chunk)
            body = b"".join(chunks)
        except Exception:  # noqa: BLE001 - bounded stream failures are sanitized
            return _empty(400)
        if len(body) > 8192:
            return _empty(413)
        try:
            parsed = json.loads(
                body,
                object_pairs_hook=lambda pairs: _reject_duplicate_json(pairs),
            )
        except (TypeError, ValueError, json.JSONDecodeError):
            return _empty(400)
        if parsed != {} or not isinstance(parsed, dict):
            return _empty(400)
        issued_holder: dict[str, Any] = {}

        async def issue_for_complete(principal_id: str) -> Any:
            result = issue_credentials(principal_id)
            if inspect.isawaitable(result):
                result = await result
            issued_holder["credentials"] = result
            return result

        try:
            payload = await receiver.complete(
                cookie=cookie,
                issue_credentials=issue_for_complete,
                credential_payload=credential_payload,
                revoke_credentials=revoke_credentials,
                save_private_grant=save_private_grant,
            )
        except AoiTalkAuthReceiverError as exc:
            return _empty(exc.status_code)
        except Exception:  # noqa: BLE001 - keep issue/provider details out of the response
            return _empty(503)
        try:
            encoded_payload = jsonable_encoder(dict(payload))
            _validate_cookie_payload(encoded_payload, entry_path=config.entry_path)
            credentials = issued_holder.get("credentials")
            if credentials is None:
                raise ValueError("completion did not produce credentials")
            response = JSONResponse(content=encoded_payload, headers=dict(_SECURITY_HEADERS))
            access_cookie_setter(response, credentials)
            response.set_cookie(
                config.cookie_name,
                "",
                max_age=0,
                expires=0,
                path="/",
                secure=True,
                httponly=True,
                samesite="lax",
            )
            return response
        except Exception:  # noqa: BLE001 - serialization failures remain empty responses
            if revoke_credentials is not None and issued_holder.get("credentials") is not None:
                try:
                    cleanup = revoke_credentials(issued_holder["credentials"])
                    if inspect.isawaitable(cleanup):
                        await cleanup
                except BaseException:  # noqa: BLE001 - keep response fail-closed
                    issued_holder.pop("credentials", None)
            return _empty(503)

    return router


def _reject_duplicate_json(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


__all__ = ["callback_route_prefix", "create_aoitalk_auth_router"]
