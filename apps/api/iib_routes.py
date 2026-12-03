"""Authenticated bridge to the optional Infinite Image Browsing companion."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
import hashlib
import os
import re
from typing import Any

import httpx
from fastapi import APIRouter, Depends, HTTPException, Response

_IIB_BASE_RE = re.compile(r"^/[A-Za-z0-9][A-Za-z0-9/_-]{0,127}$")
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
Probe = Callable[[str], Awaitable[bool]]


def _enabled() -> bool:
    return os.environ.get("GENERATION_STUDIO_IIB_ENABLED", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
        "enabled",
    }


def _base_path() -> str:
    value = os.environ.get("GENERATION_STUDIO_IIB_BASE", "/iib").strip() or "/iib"
    if not _IIB_BASE_RE.fullmatch(value) or ".." in value or "//" in value:
        raise HTTPException(status_code=503, detail="IIB integration is unavailable")
    return value.rstrip("/") or "/iib"


def _loopback_url() -> str:
    host = os.environ.get("GENERATION_STUDIO_IIB_HOST", "127.0.0.1").strip()
    if host not in _LOOPBACK_HOSTS:
        raise HTTPException(status_code=503, detail="IIB integration is unavailable")
    try:
        port = int(os.environ.get("GENERATION_STUDIO_IIB_PORT", "7860"))
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="IIB integration is unavailable") from exc
    if port < 1 or port > 65535:
        raise HTTPException(status_code=503, detail="IIB integration is unavailable")
    host_for_url = f"[{host}]" if ":" in host else host
    return f"http://{host_for_url}:{port}{_base_path()}"


async def _probe_iib(url: str) -> bool:
    try:
        async with httpx.AsyncClient(timeout=1.5, follow_redirects=False) as client:
            response = await client.get(url)
        return response.status_code == 200
    except (httpx.HTTPError, OSError):
        return False


def create_iib_router(auth_dependency: Callable[..., Any], *, probe: Probe | None = None) -> APIRouter:
    """Create the IIB bridge without making IIB part of Studio's canonical state."""

    router = APIRouter()
    readiness_probe = probe or _probe_iib

    async def status_payload() -> dict[str, object]:
        enabled = _enabled()
        if not enabled:
            return {"enabled": False, "available": False}
        secret = os.environ.get("GENERATION_STUDIO_IIB_SECRET_KEY", "")
        if not secret:
            return {"enabled": True, "available": False}
        base = _base_path()
        available = await readiness_probe(_loopback_url())
        return {
            "enabled": True,
            "available": available,
            **({"path": base} if available else {}),
        }

    @router.get("/api/v1/integrations/iib/status")
    async def iib_status(_context: Any = Depends(auth_dependency)) -> dict[str, object]:
        return await status_payload()

    @router.post("/api/v1/integrations/iib/session")
    async def iib_session(
        response: Response,
        _context: Any = Depends(auth_dependency),
    ) -> dict[str, object]:
        if not _enabled():
            raise HTTPException(status_code=503, detail="IIB integration is unavailable")
        secret = os.environ.get("GENERATION_STUDIO_IIB_SECRET_KEY", "")
        if not secret:
            raise HTTPException(status_code=503, detail="IIB integration is unavailable")
        base = _base_path()
        if not await readiness_probe(_loopback_url()):
            raise HTTPException(status_code=503, detail="IIB integration is unavailable")
        token = hashlib.sha256((secret + "_ciallo").encode("utf-8")).hexdigest()
        response.set_cookie(
            key="IIB_S",
            value=token,
            secure=True,
            httponly=True,
            samesite="strict",
            path=base,
        )
        return {"enabled": True, "available": True, "path": base}

    return router
