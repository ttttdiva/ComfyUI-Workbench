from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.security import FakeScopeResolver
from generation_studio.video import InMemoryVideoStore, PostgresVideoStore, VideoNotFound, VideoPlan
from sqlalchemy.dialects import postgresql

from apps.api.main import create_app

KEY = "video-plan-test-01"


def scope() -> ScopeContext:
    return ScopeContext(principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa", project_id="prj_aaaaaaaaaaaa", role=MembershipRole.OWNER)


def plan() -> VideoPlan:
    return VideoPlan.model_validate({
        "video_plan_id": "vpl_aaaaaaaaaaaa", "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
        "mode": "manual", "prompt": "a moving camera", "plan_checksum": "a" * 64,
        "idempotency_key": KEY,
        "workflow_selection": {"workflow_selector_id": "wsl_aaaaaaaaaaaa", "workflow_version_id": "wfv_aaaaaaaaaaaa", "render_profile_id": "rpf_aaaaaaaaaaaa", "generation_model_id": "gmd_aaaaaaaaaaaa", "verified": True},
        "media_settings": {"duration_ms": 1500, "fps": 24, "width": 640, "height": 360, "codec": "h264", "audio": {"enabled": False, "codec": "none"}, "poster": {"enabled": True, "mode": "first_frame"}},
    })


def seeded_store() -> InMemoryVideoStore:
    store = InMemoryVideoStore(queue=Mock())
    item = plan()
    key = ("prn_aaaaaaaaaaaa", "wsp_aaaaaaaaaaaa", "prj_aaaaaaaaaaaa")
    store.plans[(key, item.video_plan_id)] = item
    store.plan_idempotency[(key, KEY)] = (item.video_plan_id, item.plan_checksum)
    store.create_plan = AsyncMock(side_effect=AssertionError("GET created a plan"))
    return store


def test_get_plan_by_key_auth_scope_and_read_only() -> None:
    store = seeded_store()
    path = f"/api/v1/video/plans/by-idempotency/{KEY}"
    with TestClient(create_app(scope=scope(), video_store=store)) as client:
        found = client.get(path)
        assert found.status_code == 200
        assert found.json() == client.get("/api/v1/video/plans/vpl_aaaaaaaaaaaa").json()
        assert client.get("/api/v1/video/plans/by-idempotency/another-key").status_code == 404
        assert client.get("/api/v1/video/plans/by-idempotency/short").status_code == 422
    for field, value in (("principal_id", "prn_bbbbbbbbbbbb"), ("workspace_id", "wsp_bbbbbbbbbbbb"), ("project_id", "prj_bbbbbbbbbbbb")):
        with TestClient(create_app(scope=scope().model_copy(update={field: value}), video_store=store)) as client:
            assert client.get(path).status_code == 404
    store.create_plan.assert_not_called()
    assert not store.queue.mock_calls


def test_get_plan_auth_boundary() -> None:
    path = f"/api/v1/video/plans/by-idempotency/{KEY}"
    with TestClient(create_app(video_store=seeded_store())) as client:
        assert client.get(path).status_code == 401
    companion = SimpleNamespace(access_grant=AsyncMock(return_value=SimpleNamespace(allowed_operations=())))
    with TestClient(create_app(auth_resolver=FakeScopeResolver(scope()), video_store=seeded_store(), companion_sessions=companion)) as client:
        assert client.get(path).status_code == 403


@pytest.mark.asyncio
async def test_postgres_lookup_is_single_scoped_select() -> None:
    class Session:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def scalar(self, statement):
            statements.append(statement)
    statements = []
    store = PostgresVideoStore(lambda: Session(), Mock())
    with pytest.raises(VideoNotFound):
        await store.get_plan_by_idempotency(scope(), KEY)
    assert len(statements) == 1
    compiled = statements[0].compile(dialect=postgresql.dialect())
    sql = str(compiled).lower()
    assert sql.startswith("select ") and "for update" not in sql
    assert set(compiled.params.values()) == {"prn_aaaaaaaaaaaa", "wsp_aaaaaaaaaaaa", "prj_aaaaaaaaaaaa", KEY}
    for column in ("principal_id", "workspace_id", "project_id", "idempotency_key"):
        assert f"video_plans.{column} =" in sql
