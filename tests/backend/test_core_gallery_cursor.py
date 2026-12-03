from __future__ import annotations

from datetime import UTC, datetime

import pytest

from generation_studio.core import InMemoryCoreStore
from generation_studio.domain import GalleryItem, MembershipRole, ScopeContext

SCOPE = ScopeContext(
    principal_id="prn_gallery_cursor_01",
    session_id="ses_gallery_cursor_01",
    workspace_id="wsp_gallery_cursor_01",
    project_id="prj_gallery_cursor_01",
    role=MembershipRole.OWNER,
)


@pytest.mark.asyncio
async def test_gallery_cursor_anchors_created_at_order_without_duplicate_rows() -> None:
    store = InMemoryCoreStore(object())
    base = datetime(2026, 1, 1, tzinfo=UTC)
    # Opaque IDs intentionally do not share created_at ordering.  Filtering
    # by ``gallery_id > cursor`` would return the first row again on page two.
    rows = (
        GalleryItem(
            gallery_id="gal_z_cursor_0001",
            workspace_id=SCOPE.workspace_id,
            project_id=SCOPE.project_id,
            asset_id="ast_gallery_cursor_0001",
            checksum="a" * 64,
            created_at=base,
        ),
        GalleryItem(
            gallery_id="gal_a_cursor_0002",
            workspace_id=SCOPE.workspace_id,
            project_id=SCOPE.project_id,
            asset_id="ast_gallery_cursor_0002",
            checksum="b" * 64,
            created_at=base.replace(microsecond=1),
        ),
        GalleryItem(
            gallery_id="gal_m_cursor_0003",
            workspace_id=SCOPE.workspace_id,
            project_id=SCOPE.project_id,
            asset_id="ast_gallery_cursor_0003",
            checksum="c" * 64,
            created_at=base.replace(microsecond=2),
        ),
    )
    for row in rows:
        await store.record_gallery_item(SCOPE, row)

    first = await store.list_gallery(SCOPE, limit=2)
    second = await store.list_gallery(SCOPE, limit=2, cursor=first[-1].gallery_id)

    assert [row.gallery_id for row in first + second] == [row.gallery_id for row in rows]
