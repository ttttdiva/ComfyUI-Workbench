from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from packages.contracts.validate import (
    validate_asset_content_route_semantics,
    validate_job_asset_route_semantics,
)
from generation_studio.domain import MembershipRole, ScopeContext


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_ROOT = ROOT / "packages" / "contracts" / "json-schema"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def _validator(name: str) -> Draft202012Validator:
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in SCHEMA_ROOT.glob("*.schema.json")]
    registry = Registry().with_resources(
        (document["$id"], Resource.from_contents(document))
        for document in documents
        if isinstance(document.get("$id"), str)
    )
    return Draft202012Validator(
        json.loads((SCHEMA_ROOT / name).read_text(encoding="utf-8")),
        registry=registry,
    )


def test_asset_metadata_and_job_routes_are_relative_and_id_aligned() -> None:
    asset_id = "ast_aaaaaaaaaaaa"
    route = f"/api/v1/assets/{asset_id}/content"
    asset = {
        "schema_version": "1.0",
        "asset_id": asset_id,
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "kind": "video",
        "mime_type": "video/mp4",
        "checksum": "0" * 64,
        "byte_size": 12,
        "content_url": route,
        "storage_key": "objects/sha256/00/00/" + "0" * 64,
        "state": "ready",
        "provenance": {"source": {"value": "worker", "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    }
    assert not list(_validator("asset-metadata.schema.json").iter_errors(asset))
    assert validate_asset_content_route_semantics(asset) == []
    assert validate_asset_content_route_semantics({**asset, "content_url": "/api/v1/assets/ast_bbbbbbbbbbbb/content"})

    job = {"output_asset_ids": [asset_id], "output_asset_urls": [route]}
    assert validate_job_asset_route_semantics(job) == []
    assert validate_job_asset_route_semantics({**job, "output_asset_urls": []})


def test_asset_content_route_streams_full_and_range_bytes_without_redirect() -> None:
    from apps.api.main import create_app
    # Minimal ISO-BMFF header accepted by the bounded upload probe.  The
    # route must return these exact bytes for full and range reads.
    payload = b"\x00\x00\x00\x18ftypisom\x00\x00\x00\x00"
    with TestClient(create_app(scope=_scope())) as client:
        uploaded = client.post("/api/v1/assets/upload", content=payload, headers={"Content-Type": "video/mp4"})
        assert uploaded.status_code == 201, uploaded.text
        metadata = uploaded.json()
        assert not list(_validator("asset-metadata.schema.json").iter_errors(metadata))
        assert metadata["content_url"] == f"/api/v1/assets/{metadata['asset_id']}/content"

        complete = client.get(metadata["content_url"], follow_redirects=False)
        assert complete.status_code == 200
        assert complete.content == payload
        assert complete.headers["accept-ranges"] == "bytes"
        assert complete.headers["etag"] == f'"{metadata["checksum"]}"'
        assert "location" not in complete.headers

        partial = client.get(metadata["content_url"], headers={"Range": "bytes=2-5"}, follow_redirects=False)
        assert partial.status_code == 206
        assert partial.content == payload[2:6]
        assert partial.headers["content-range"] == f"bytes 2-5/{len(payload)}"

        assert client.get("/api/v1/assets/ast_bbbbbbbbbbbb/content").status_code == 404
        assert client.get("/api/v1/assets/run_wrongprefix/content").status_code == 422
