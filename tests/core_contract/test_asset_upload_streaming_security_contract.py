from __future__ import annotations

import inspect
import struct

from fastapi.testclient import TestClient

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.storage import CasStorage


PNG = (
    b"\x89PNG\r\n\x1a\n"
    + struct.pack(">I", 13)
    + b"IHDR"
    + struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    + b"\x00\x00\x00\x00"
)
JPEG = b"\xff\xd8\xff\xe0\x00\x02\xff\xd9"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def test_asset_upload_route_uses_asgi_receive_not_full_body_buffering() -> None:
    from apps.api import main

    source = inspect.getsource(main.create_app)
    start = source.index("async def upload_asset(")
    end = source.index('@app.post("/api/v1/assets/upload"', start)
    handler = source[start:end]
    assert "ASGIUploadService" in handler
    assert "request.receive" in handler
    assert "request.body(" not in handler
    assert "await request.stream(" not in handler


def test_asset_upload_rejects_spoofed_mime_and_oversize_without_cas_residue(tmp_path) -> None:
    from apps.api.main import create_app

    storage = CasStorage(tmp_path / "cas", max_bytes=64)
    with TestClient(create_app(scope=_scope(), storage=storage)) as client:
        spoofed = client.post(
            "/api/v1/assets/upload",
            content=JPEG,
            headers={"Content-Type": "image/png"},
        )
        assert spoofed.status_code == 415, spoofed.text
        assert not any(storage.objects.rglob("*"))
        assert not any(storage.quarantine.iterdir())

        unsupported = client.post(
            "/api/v1/assets/upload",
            content=PNG,
            headers={"Content-Type": "application/octet-stream"},
        )
        assert unsupported.status_code == 415, unsupported.text
        assert not any(storage.quarantine.iterdir())

        oversized = client.post(
            "/api/v1/assets/upload",
            content=b"x",
            headers={"Content-Type": "image/png", "Content-Length": "65"},
        )
        assert oversized.status_code == 413, oversized.text
        assert not any(storage.objects.rglob("*"))
        assert not any(storage.quarantine.iterdir())

        accepted = client.post(
            "/api/v1/assets/upload",
            content=PNG,
            headers={"Content-Type": "image/png"},
        )
        assert accepted.status_code == 201, accepted.text
        assert accepted.json()["mime_type"] == "image/png"
