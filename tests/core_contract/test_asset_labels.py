from __future__ import annotations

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


def _scope(*, role: MembershipRole = MembershipRole.OWNER, project: str = "prj_aaaaaaaaaaaa") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id=project,
        role=role,
    )


def test_upload_and_rename_asset_label_are_scoped_and_cas_stable(tmp_path) -> None:
    from apps.api.main import create_app

    storage = CasStorage(tmp_path / "cas")
    with TestClient(create_app(scope=_scope(), storage=storage)) as client:
        uploaded = client.post(
            "/api/v1/assets/upload",
            content=PNG,
            headers={"Content-Type": "image/png", "X-Asset-Label": r"C:\\imports\\character-a.png"},
        )
        assert uploaded.status_code == 201, uploaded.text
        original = uploaded.json()
        assert original["label"] == "character-a.png"
        checksum = original["checksum"]

        renamed = client.patch(
            f"/api/v1/assets/{original['asset_id']}",
            json={"label": "Character A 正面"},
        )
        assert renamed.status_code == 200, renamed.text
        assert renamed.json()["label"] == "Character A 正面"
        assert renamed.json()["checksum"] == checksum

        listed = client.get("/api/v1/assets").json()["items"]
        assert listed[0]["label"] == "Character A 正面"

        assert client.patch(
            "/api/v1/assets/ast_bbbbbbbbbbbb",
            json={"label": "No leak"},
        ).status_code == 404


def test_asset_label_rename_requires_project_write_scope(tmp_path) -> None:
    from apps.api.main import create_app

    storage = CasStorage(tmp_path / "cas")
    with TestClient(create_app(scope=_scope(role=MembershipRole.VIEWER), storage=storage)) as client:
        response = client.patch("/api/v1/assets/ast_aaaaaaaaaaaa", json={"label": "Denied"})
    # ScopeViolation is intentionally projected as a not-found envelope so a
    # caller cannot use rename as an existence oracle.
    assert response.status_code == 404
