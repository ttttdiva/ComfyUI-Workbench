from __future__ import annotations

import threading

from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.launcher_control import create_launcher_control_router
from apps.api.main import create_app


def _client(remote: str = "127.0.0.1") -> tuple[TestClient, FastAPI]:
    app = FastAPI()
    app.include_router(create_launcher_control_router())
    app.state.launcher_shutdown_requested = threading.Event()
    return TestClient(app, client=(remote, 43123)), app


def test_launcher_shutdown_is_loopback_only_and_sets_the_supervisor_event() -> None:
    client, app = _client()

    response = client.post("/api/v1/internal/launcher/shutdown")

    assert response.status_code == 202
    assert app.state.launcher_shutdown_requested.is_set()


def test_launcher_shutdown_rejects_remote_origin_cookie_and_body() -> None:
    remote_client, remote_app = _client("192.0.2.15")
    assert remote_client.post("/api/v1/internal/launcher/shutdown").status_code == 404
    assert not remote_app.state.launcher_shutdown_requested.is_set()

    client, app = _client()
    assert client.post("/api/v1/internal/launcher/shutdown", headers={"Origin": "https://example.invalid"}).status_code == 403
    assert client.post("/api/v1/internal/launcher/shutdown", headers={"Cookie": "session=ignored"}).status_code == 403
    assert client.post("/api/v1/internal/launcher/shutdown", content=b"unexpected").status_code == 400
    assert not app.state.launcher_shutdown_requested.is_set()


def test_launcher_shutdown_fails_closed_when_runner_has_no_control_event() -> None:
    app = FastAPI()
    app.include_router(create_launcher_control_router())

    response = TestClient(app, client=("127.0.0.1", 43123)).post("/api/v1/internal/launcher/shutdown")

    assert response.status_code == 503


def test_public_app_mounts_launcher_shutdown_outside_openapi() -> None:
    app = create_app()
    path = "/api/v1/internal/launcher/shutdown"
    shutdown_requested = threading.Event()
    app.state.launcher_shutdown_requested = shutdown_requested
    client = TestClient(app, client=("127.0.0.1", 43123))

    assert client.post(path).status_code == 202
    assert shutdown_requested.is_set()
    assert path not in app.openapi()["paths"]
