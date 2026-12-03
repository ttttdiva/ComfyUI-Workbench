from __future__ import annotations

import hashlib

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from apps.api.iib_routes import create_iib_router


async def _auth(authorization: str | None = Header(default=None)) -> object:
    if authorization != "Bearer valid":
        raise HTTPException(status_code=401, detail="authentication required")
    return object()


def _app(monkeypatch, *, enabled: str = "true", secret: str = "server-secret", available: bool = True) -> FastAPI:
    monkeypatch.setenv("GENERATION_STUDIO_IIB_ENABLED", enabled)
    monkeypatch.setenv("GENERATION_STUDIO_IIB_SECRET_KEY", secret)
    monkeypatch.setenv("GENERATION_STUDIO_IIB_HOST", "127.0.0.1")
    monkeypatch.setenv("GENERATION_STUDIO_IIB_PORT", "7860")
    monkeypatch.setenv("GENERATION_STUDIO_IIB_BASE", "/iib")

    async def probe(url: str) -> bool:
        assert url == "http://127.0.0.1:7860/iib"
        return available

    app = FastAPI()
    app.include_router(create_iib_router(_auth, probe=probe))
    return app


def test_iib_session_requires_existing_bearer_boundary(monkeypatch) -> None:
    with TestClient(_app(monkeypatch)) as client:
        response = client.post("/api/v1/integrations/iib/session")
    assert response.status_code == 401
    assert "IIB_S" not in response.cookies


def test_iib_session_sets_only_scoped_secure_http_only_cookie(monkeypatch) -> None:
    secret = "server-secret"
    with TestClient(_app(monkeypatch, secret=secret)) as client:
        response = client.post(
            "/api/v1/integrations/iib/session",
            headers={"Authorization": "Bearer valid"},
        )
    assert response.status_code == 200
    assert response.json() == {"enabled": True, "available": True, "path": "/iib"}
    header = response.headers["set-cookie"]
    expected = hashlib.sha256((secret + "_ciallo").encode("utf-8")).hexdigest()
    assert f"IIB_S={expected}" in header
    assert "HttpOnly" in header
    assert "Secure" in header
    assert "SameSite=strict" in header
    assert "Path=/iib" in header
    assert secret not in response.text
    assert expected not in response.text


def test_iib_session_fails_closed_when_companion_is_unavailable(monkeypatch) -> None:
    with TestClient(_app(monkeypatch, available=False)) as client:
        response = client.post(
            "/api/v1/integrations/iib/session",
            headers={"Authorization": "Bearer valid"},
        )
    assert response.status_code == 503
    assert "IIB_S" not in response.cookies


def test_iib_status_never_projects_secret_or_local_path(monkeypatch) -> None:
    secret = "status-server-secret"
    with TestClient(_app(monkeypatch, secret=secret)) as client:
        response = client.get(
            "/api/v1/integrations/iib/status",
            headers={"Authorization": "Bearer valid"},
        )
    assert response.status_code == 200
    assert response.json() == {"enabled": True, "available": True, "path": "/iib"}
    assert secret not in response.text
    assert "127.0.0.1" not in response.text
