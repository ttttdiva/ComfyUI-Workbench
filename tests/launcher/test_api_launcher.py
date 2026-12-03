from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from fastapi import FastAPI

from apps.api.launcher import serve_until_shutdown
from apps.api.launcher_control import create_launcher_control_router


class _FakeUvicornServer:
    def __init__(self) -> None:
        self.should_exit = False
        self.started = asyncio.Event()
        self.completed = False

    async def serve(self) -> None:
        self.started.set()
        while not self.should_exit:
            await asyncio.sleep(0.005)
        self.completed = True


@pytest.mark.asyncio
async def test_launcher_shutdown_event_uses_uvicorn_graceful_exit_without_kill() -> None:
    app = SimpleNamespace(state=SimpleNamespace())
    shutdown_requested = threading.Event()
    server = _FakeUvicornServer()

    task = asyncio.create_task(serve_until_shutdown(app, server, shutdown_requested))
    await asyncio.wait_for(server.started.wait(), timeout=1)
    shutdown_requested.set()
    await asyncio.wait_for(task, timeout=1)

    assert server.should_exit is True
    assert server.completed is True
    assert app.state.launcher_shutdown_requested is None


@pytest.mark.asyncio
async def test_real_uvicorn_loopback_shutdown_runs_normal_server_cleanup() -> None:
    app = FastAPI()
    app.include_router(create_launcher_control_router())
    shutdown_requested = threading.Event()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="critical"))
    server_task = asyncio.create_task(serve_until_shutdown(app, server, shutdown_requested))
    try:
        for _ in range(200):
            if server.started and server.servers:
                break
            await asyncio.sleep(0.01)
        assert server.started and server.servers
        port = server.servers[0].sockets[0].getsockname()[1]
        async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
            response = await client.post("/api/v1/internal/launcher/shutdown")
        assert response.status_code == 202
        assert shutdown_requested.is_set()
        await asyncio.wait_for(server_task, timeout=3)
        assert server.should_exit is True
    finally:
        if not server_task.done():
            server.should_exit = True
            await asyncio.wait_for(server_task, timeout=3)
