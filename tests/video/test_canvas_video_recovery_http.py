"""旧動画receiptの確定拒否→同じchild/keyで再準備するCPU HTTP経路。"""

from __future__ import annotations

from fastapi.testclient import TestClient
from generation_studio.canvas import CanvasExecutionDispatcher, InMemoryCanvasStore
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.queue import InMemoryRunQueue
from generation_studio.video import (
    InMemoryVideoStore,
    InMemoryVideoWorkflowRegistry,
    VideoWorkflowSelector,
)

from apps.api.main import create_app


def test_http_rejects_legacy_settings_without_run_then_replays_one_corrected_run() -> None:
    scope = ScopeContext(
        principal_id="prn_video_recovery",
        session_id="ses_video_recovery",
        workspace_id="wsp_video_recovery",
        project_id="prj_video_recovery",
        role=MembershipRole.OWNER,
    )
    queue = InMemoryRunQueue()
    selector = VideoWorkflowSelector(
        selector_id="wsl_video_recovery",
        workflow_version_id="wfv_video_recovery",
        model_id="gmd_video_recovery",
        adapter_id="wad_video_recovery",
        render_profile_id="rpf_video_recovery",
        capabilities=("image_to_video",),
        verified=True,
        evidence={
            "native_h3": True,
            "h3_mode": "I2VA",
            "default_capability": "image_to_video",
            "supported_binding_roles": ["first_frame"],
            "supported_codecs": ["h264"],
            "supports_audio": True,
            "supports_poster": True,
            "defaults": {
                "duration_ms": 1625,
                "frame_count": 39,
                "width": 768,
                "height": 768,
                "fps": 24,
                "codec": "h264",
                "audio": True,
                "poster_enabled": True,
            },
        },
    )
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selector, workspace_id=scope.workspace_id, project_id=scope.project_id or "")

    async def resolve_source(_scope, binding):
        return {
            "asset_id": binding.source_id,
            "checksum": "a" * 64,
            "mime_type": "image/png",
            "state": "ready",
            "width": 768,
            "height": 768,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
        }

    async def resolve_media(_scope, bindings):
        return {
            binding["source_id"]: {"checksum": "a" * 64, "mime_type": "image/png"}
            for binding in bindings
        }

    video = InMemoryVideoStore(
        queue, workflow_registry=registry, asset_metadata_resolver=resolve_media
    )
    canvas = InMemoryCanvasStore(
        source_resolver=resolve_source, dispatcher=CanvasExecutionDispatcher(video_store=video)
    )
    with TestClient(
        create_app(scope=scope, queue=queue, canvas_store=canvas, video_store=video)
    ) as client:
        created = client.post("/api/v1/canvases", json={"title": "合成動画Resume"}).json()
        path = f"/api/v1/canvases/{created['canvas_id']}/actions"

        def action(kind, payload, key):
            current = client.get(f"/api/v1/canvases/{created['canvas_id']}").json()["revision"]
            response = client.post(
                path,
                json={
                    "action_type": kind,
                    "payload": payload,
                    "expected_revision_id": current["revision_id"],
                    "expected_revision_checksum": current["checksum"],
                    "idempotency_key": key,
                },
            )
            assert response.status_code == 201, response.json()

        action(
            "add_node",
            {"node": {"node_id": "cvn_video_source", "kind": "image", "title": "合成画像"}},
            "recovery-source-add",
        )
        action(
            "bind_existing_output",
            {
                "node_id": "cvn_video_source",
                "binding": {"source_type": "asset", "source_id": "ast_video_source"},
            },
            "recovery-source-bind",
        )
        action(
            "add_node",
            {
                "node": {
                    "node_id": "cvn_video_child",
                    "kind": "video",
                    "title": "動画",
                    "instruction": "Slow natural sway",
                    "execution": {"kind": "video", "workflow_selector_id": selector.selector_id},
                },
                "branch_source": {"source_node_id": "cvn_video_source", "operation": "video_i2va"},
            },
            "recovery-video-add",
        )
        before = client.get(f"/api/v1/canvases/{created['canvas_id']}").json()["revision"]
        settings = {**selector.evidence["defaults"], "denoise": 1}
        legacy = {
            "action_type": "generate_node",
            "node_id": "cvn_video_child",
            "payload": {"request": "Slow natural sway", "generation_settings": settings},
            "expected_revision_id": before["revision_id"],
            "expected_revision_checksum": before["checksum"],
            "idempotency_key": "canvas-video-branch:legacy-http:generate",
        }
        for _ in range(2):
            response = client.post(path, json=legacy)
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "canvas_video_legacy_settings_rejected"
        assert not queue._runs and not video.plans and not video.jobs
        assert (
            client.get(f"/api/v1/canvases/{created['canvas_id']}").json()["revision"]["revision_id"]
            == before["revision_id"]
        )
        assert not any(
            row.idempotency_key == legacy["idempotency_key"] for row in canvas.actions.values()
        )
        corrected = {
            **legacy,
            "payload": {
                **legacy["payload"],
                "generation_settings": {
                    key: value for key, value in settings.items() if key != "denoise"
                },
            },
        }
        first = client.post(path, json=corrected)
        replay = client.post(path, json=corrected)
        assert first.status_code == replay.status_code == 201
        assert first.json()["action_id"] == replay.json()["action_id"]
        assert len(queue._runs) == len(video.jobs) == 1
        assert client.post(path, json=legacy).status_code == 409
        assert len(queue._runs) == 1
