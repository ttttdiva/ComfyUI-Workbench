"""v3承認と固定video pin変更による既存session失効を確認する。"""

import pytest
from generation_studio.companion_sessions import (
    CONTRACT_VERSION_VIDEO,
    OPERATIONS_BY_VERSION,
    operation_for,
)
from generation_studio.models import CompanionConnection

from tests.security.test_companion_sessions import (  # noqa: F401 -- pytest fixture共有
    CONNECTION,
    ROOT,
    bearer,
    boundary,
    issue_body,
)


@pytest.mark.asyncio
async def test_video_version_cannot_be_self_requested_and_pins_invalidate_access(boundary):  # noqa: F811
    b = boundary
    assert (
        await b.client.post(ROOT, json=issue_body(contract_version=CONTRACT_VERSION_VIDEO))
    ).status_code == 401
    async with b.factory() as db:
        row = await db.get(CompanionConnection, CONNECTION)
        row.contract_version = CONTRACT_VERSION_VIDEO
        row.video_pins = {"wsl_synthetic_video": {"generation_model_id": "gmd_synthetic_video"}}
        await db.commit()
    result = await b.client.post(ROOT, json=issue_body(contract_version=CONTRACT_VERSION_VIDEO))
    assert result.status_code == 201
    value = result.json()
    assert value["session"]["allowed_operations"] == list(
        OPERATIONS_BY_VERSION[CONTRACT_VERSION_VIDEO]
    )
    assert (
        await b.client.get("/api/v1/external/presets", headers=bearer(value))
    ).status_code == 200
    async with b.factory() as db:
        row = await db.get(CompanionConnection, CONNECTION)
        row.video_pins = {"wsl_synthetic_video": {"generation_model_id": "gmd_other_video"}}
        await db.commit()
    assert (
        await b.client.get("/api/v1/external/presets", headers=bearer(value))
    ).status_code == 401


def test_video_allowlist_is_exact_and_older_versions_keep_their_permissions():
    assert (
        operation_for("POST", "/api/v1/external/video-generations/preflight")
        == "external.videos.generate"
    )
    assert (
        operation_for("GET", "/api/v1/external/video-generations/vjob_synthetic_video")
        == "external.videos.read"
    )
    assert operation_for("GET", "/api/v1/external/video-generations/refmods") is None
    assert (
        operation_for("POST", "/api/v1/external/video-generations/vjob_synthetic_video/cancel")
        == "external.videos.cancel"
    )
    for path in [
        "/api/v1/video/plans/manual",
        "/api/v1/jobs/run_synthetic_video/cancel",
        "/api/v1/external/video-generations/vjob_synthetic_video/retry",
    ]:
        assert operation_for("POST", path) is None
    assert "external.videos.generate" not in OPERATIONS_BY_VERSION["cinegraph-workbench-session/2"]
