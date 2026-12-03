"""Production Video API must not project the in-memory fake catalog.

``PostgresVideoStore`` intentionally shares validation helpers by subclassing
``InMemoryVideoStore``.  The HTTP catalog routes therefore need an explicit
durable-store guard; otherwise a production process advertises the fake
selector/profile IDs even when PostgreSQL is configured.
"""

from __future__ import annotations

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue
from generation_studio.video import PostgresVideoStore, VideoWorkflowSelector
from apps.api.main import create_app
from fastapi.testclient import TestClient


class _Registry:
    async def resolve_video_selector(
        self, scope, selector_id, *, workflow_version_id=None, model_id=None, adapter_id=None,
    ):
        # profileの追加選択肢も、同じscoped Registryから解決する。
        assert scope.workspace_id == "wsp_video_api_01"
        assert scope.project_id == "prj_video_api_01"
        assert selector_id == "wsl_real_h3_01"
        assert workflow_version_id == "wfv_real_h3_01"
        assert model_id == "gmd_real_h3_01"
        assert adapter_id == "wad_real_h3_01"
        return VideoWorkflowSelector(
            selector_id=selector_id,
            workflow_version_id=workflow_version_id,
            model_id=model_id,
            adapter_id=adapter_id,
            render_profile_id="rpf_real_h3_01",
            verified=True,
            evidence={"profile_id": "vpf_real_h3_01", "runtime_kind": "local_comfy"},
        )

    async def list_capabilities(self, _scope, *, limit=100, cursor=None):
        del limit, cursor
        return ([
            {
                "video_capability_id": "vcap_real_h3_01",
                "workspace_id": "wsp_video_api_01",
                "project_id": "prj_video_api_01",
                "name": "text_to_video",
                "label": "Text to video",
                "kind": "feature",
                "enabled": True,
                "verification": "verified",
                "workflow_selector_ids": ["wsl_real_h3_01"],
                "workflow_version_ids": ["wfv_real_h3_01"],
                "render_profile_ids": ["rpf_real_h3_01"],
                "generation_model_ids": ["gmd_real_h3_01"],
                "adapter_ids": ["wad_real_h3_01"],
                "pipeline_preset_ids": [],
                "supported_binding_roles": [],
                "observed_at": None,
            }
        ], None)

    async def list_profiles(self, _scope, *, limit=100, cursor=None):
        del limit, cursor
        return ([
            {
                "video_profile_id": "vpf_real_h3_01",
                "workspace_id": "wsp_video_api_01",
                "project_id": "prj_video_api_01",
                "label": "MiniMax H3 T2VA",
                "purpose": "video_prompt",
                "workflow_selector_id": "wsl_real_h3_01",
                "workflow_version_id": "wfv_real_h3_01",
                "render_profile_id": "rpf_real_h3_01",
                "generation_model_ids": ["gmd_real_h3_01"],
                "adapter_ids": ["wad_real_h3_01"],
                "pipeline_preset_ids": [],
                "supported_binding_roles": [],
                "supported_codecs": ["h264"],
                "supports_audio": True,
                "supports_poster": True,
                "verification": "verified",
                "enabled": True,
                "created_at": None,
            }
        ], None)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_video_api_01",
        session_id="ses_video_api_01",
        workspace_id="wsp_video_api_01",
        project_id="prj_video_api_01",
        role=MembershipRole.OWNER,
    )


def test_postgres_video_store_is_not_projected_as_fake_catalog() -> None:
    # Construct only the route-facing durable shape.  The registry is the
    # server-owned source of truth and no database/network call is required
    # for this focused inheritance regression test.
    store = object.__new__(PostgresVideoStore)
    store.workflow_registry = _Registry()
    scope = _scope()
    app = create_app(scope=scope, queue=InMemoryRunQueue(), video_store=store)

    with TestClient(app) as client:
        capabilities = client.get("/api/v1/video/capabilities")
        profiles = client.get("/api/v1/video/profiles")

    assert capabilities.status_code == 200
    assert profiles.status_code == 200
    assert capabilities.json()["capabilities"][0]["video_capability_id"] == "vcap_real_h3_01"
    assert profiles.json()["items"][0]["video_profile_id"] == "vpf_real_h3_01"
    assert "vcap_fake_00000001" not in capabilities.text
    assert "vpf_fake_video_01" not in profiles.text
