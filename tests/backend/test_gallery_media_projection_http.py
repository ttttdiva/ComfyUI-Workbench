from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import GalleryItem, MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue


SCOPE = ScopeContext(
    principal_id="prn_gallery_media_01",
    session_id="ses_gallery_media_01",
    workspace_id="wsp_gallery_media_01",
    project_id="prj_gallery_media_01",
    role=MembershipRole.OWNER,
)


@pytest.mark.asyncio
async def test_gallery_http_projects_canonical_asset_media_type_and_legacy_fallback() -> None:
    app = create_app(scope=SCOPE, queue=InMemoryRunQueue())
    core = app.state.studio.core_store
    base = datetime(2026, 10, 15, tzinfo=timezone.utc)
    fixtures = (
        ("gal_gallery_media_01", "ast_gallery_media_01", "image", "image/png", "picture", "a"),
        ("gal_gallery_media_02", "ast_gallery_media_02", "video", "video/mp4", "video", "b"),
        ("gal_gallery_media_03", "ast_gallery_media_03", "audio", "audio/wav", "audio", "c"),
        ("gal_gallery_media_04", "ast_gallery_unknown_04", "document", "application/octet-stream", "picture", "d"),
        ("gal_gallery_media_05", "ast_gallery_legacy_05", None, None, "picture", "e"),
    )

    for index, (gallery_id, asset_id, kind, mime_type, _expected_media_type, checksum_prefix) in enumerate(fixtures):
        if kind is not None and mime_type is not None:
            checksum = checksum_prefix * 64
            core.register_asset(
                {
                    "asset_id": asset_id,
                    "workspace_id": SCOPE.workspace_id,
                    "project_id": SCOPE.project_id,
                    "kind": kind,
                    "mime_type": mime_type,
                    "checksum": checksum,
                    "byte_size": 1,
                    "state": "ready",
                    "storage_key": f"objects/{asset_id}",
                }
            )
        await core.record_gallery_item(
            SCOPE,
            GalleryItem(
                gallery_id=gallery_id,
                workspace_id=SCOPE.workspace_id,
                project_id=SCOPE.project_id,
                asset_id=asset_id,
                checksum=checksum_prefix * 64,
                created_at=base + timedelta(seconds=index),
            ),
        )

    with TestClient(app) as client:
        response = client.get("/api/v1/gallery")

    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert [(item["gallery_id"], item["media_type"]) for item in items] == [
        (gallery_id, expected_media_type)
        for gallery_id, _asset_id, _kind, _mime_type, expected_media_type, _checksum_prefix in fixtures
    ]
    assert [
        (item["gallery_id"], item["source_id"], item["checksum"], item["backing_asset_id"], item["backing_asset_checksum"])
        for item in items
    ] == [
        (gallery_id, asset_id, checksum_prefix * 64, asset_id, checksum_prefix * 64 if _kind is not None else None)
        for gallery_id, asset_id, _kind, _mime_type, _expected_media_type, checksum_prefix in fixtures
    ]


@pytest.mark.asyncio
async def test_gallery_http_keeps_semantic_and_backing_asset_checksums_separate() -> None:
    app = create_app(scope=SCOPE, queue=InMemoryRunQueue())
    core = app.state.studio.core_store
    asset_id = "ast_gallery_divergent_01"
    output_version_id = "outv_gallery_divergent_01"
    backing_checksum = "a" * 64
    semantic_checksum = "b" * 64
    core.register_asset(
        {
            "asset_id": asset_id,
            "workspace_id": SCOPE.workspace_id,
            "project_id": SCOPE.project_id,
            "kind": "image",
            "mime_type": "image/png",
            "checksum": backing_checksum,
            "byte_size": 1,
            "state": "ready",
            "storage_key": f"objects/{asset_id}",
        }
    )
    await core.record_gallery_item(
        SCOPE,
        GalleryItem(
            gallery_id="gal_gallery_divergent_01",
            workspace_id=SCOPE.workspace_id,
            project_id=SCOPE.project_id,
            asset_id=asset_id,
            output_version_id=output_version_id,
            checksum=semantic_checksum,
            created_at=datetime(2026, 10, 15, tzinfo=timezone.utc),
        ),
    )

    with TestClient(app) as client:
        response = client.get("/api/v1/gallery")

    assert response.status_code == 200, response.text
    item = response.json()["items"][0]
    assert item["checksum"] == semantic_checksum
    assert item["backing_asset_checksum"] == backing_checksum


@pytest.mark.asyncio
async def test_gallery_http_uses_one_batch_asset_read_for_100_rows() -> None:
    app = create_app(scope=SCOPE, queue=InMemoryRunQueue())
    core = app.state.studio.core_store
    media_fixtures = (("image", "image/png", "picture"), ("video", "video/mp4", "video"), ("audio", "audio/wav", "audio"))
    gallery_ids: list[str] = []
    asset_ids: list[str] = []

    for index in range(100):
        gallery_id = f"gal_gallery_batch_{index:03d}"
        asset_id = f"ast_gallery_batch_{index:03d}"
        kind, mime_type, _expected_media_type = media_fixtures[index % len(media_fixtures)]
        checksum = f"{index + 1:064x}"
        output_version_id = f"outv_gallery_batch_{index:03d}" if index == 42 else None
        core.register_asset(
            {
                "asset_id": asset_id,
                "workspace_id": SCOPE.workspace_id,
                "project_id": SCOPE.project_id,
                "kind": kind,
                "mime_type": mime_type,
                "checksum": checksum,
                "byte_size": 1,
                "state": "ready",
                "storage_key": f"objects/{asset_id}",
            }
        )
        await core.record_gallery_item(
            SCOPE,
            GalleryItem(
                gallery_id=gallery_id,
                workspace_id=SCOPE.workspace_id,
                project_id=SCOPE.project_id,
                asset_id=asset_id,
                output_version_id=output_version_id,
                checksum=checksum,
                created_at=datetime(2026, 10, 15, tzinfo=timezone.utc) + timedelta(seconds=index),
            ),
        )
        gallery_ids.append(gallery_id)
        asset_ids.append(asset_id)

    calls = {"batch": 0, "getter": 0}
    batch_reader = core.get_assets_metadata
    single_reader = core.get_asset

    async def counted_batch(scope: ScopeContext, ids: tuple[str, ...]) -> dict[str, dict[str, object]]:
        calls["batch"] += 1
        return await batch_reader(scope, ids)

    async def counted_single(scope: ScopeContext, asset_id: str) -> dict[str, object] | None:
        calls["getter"] += 1
        return await single_reader(scope, asset_id)

    core.get_assets_metadata = counted_batch
    core.get_asset = counted_single

    with TestClient(app) as client:
        response = client.get("/api/v1/gallery")

    assert response.status_code == 200, response.text
    items = response.json()["items"]
    assert len(items) == 100
    assert calls == {"batch": 1, "getter": 0}
    assert [items[index]["media_type"] for index in range(3)] == ["picture", "video", "audio"]
    assert items[42]["gallery_id"] == gallery_ids[42]
    assert items[42]["source_id"] == "outv_gallery_batch_042"
    assert items[42]["checksum"] == f"{43:064x}"


@pytest.mark.asyncio
async def test_gallery_projects_scoped_parent_version_for_derived_outputs() -> None:
    queue = InMemoryRunQueue()
    async def parents(scope, ids):
        assert scope == SCOPE
        assert ids == ['outv_gallery_child_01']
        return {'outv_gallery_child_01': 'outv_gallery_parent_01', 'outv_other_scope': 'outv_other_parent_01'}
    queue.resolve_output_version_parents = parents
    app = create_app(scope=SCOPE, queue=queue)
    await app.state.studio.core_store.record_gallery_item(SCOPE, GalleryItem(
        gallery_id='gal_gallery_child_01', workspace_id=SCOPE.workspace_id,
        project_id=SCOPE.project_id, asset_id='ast_gallery_child_01',
        output_version_id='outv_gallery_child_01', checksum='a' * 64,
        created_at=datetime(2026, 10, 15, tzinfo=timezone.utc)))
    with TestClient(app) as client:
        response = client.get('/api/v1/gallery')
    assert response.status_code == 200
    assert response.json()['items'][0]['parent_output_version_id'] == 'outv_gallery_parent_01'
