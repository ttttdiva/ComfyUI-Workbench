"""Loopback-only lifecycle control for the supervised public API."""

from __future__ import annotations

import ipaddress
import threading

from fastapi import APIRouter, HTTPException, Request, Response


def create_launcher_control_router() -> APIRouter:
    router = APIRouter()

    @router.post("/api/v1/internal/launcher/shutdown", include_in_schema=False)
    async def request_launcher_shutdown(request: Request) -> Response:
        client = request.client
        try:
            is_loopback = client is not None and ipaddress.ip_address(client.host).is_loopback
        except ValueError:
            is_loopback = False
        if not is_loopback:
            raise HTTPException(status_code=404, detail="not found")
        if request.headers.get("origin") or request.headers.get("cookie"):
            raise HTTPException(status_code=403, detail="local launcher request required")
        if await request.body():
            raise HTTPException(status_code=400, detail="empty request body required")

        shutdown_requested = getattr(request.app.state, "launcher_shutdown_requested", None)
        if not isinstance(shutdown_requested, threading.Event):
            raise HTTPException(status_code=503, detail="launcher lifecycle is unavailable")
        shutdown_requested.set()
        return Response(status_code=202)

    return router
