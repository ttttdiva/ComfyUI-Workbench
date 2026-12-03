from __future__ import annotations

from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def test_semantic_mask_shared_run_checks_source_pin_and_replays(tmp_path) -> None:
    from generation_studio.comfy import ComfyCapabilities, FakeComfyAdapter
    from generation_studio.body_repair import SAM31_CHECKPOINT
    class RecognitionAdapter(FakeComfyAdapter):
        async def capabilities(self):
            return ComfyCapabilities("test", "a" * 64, node_classes=("SAM3_Detect",), node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": (SAM31_CHECKPOINT,)}})
    queue = InMemoryRunQueue()
    with TestClient(create_app(scope=_scope(), queue=queue, adapter=RecognitionAdapter(), storage=CasStorage(tmp_path / "cas"))) as client:
        asset = client.post("/api/v1/assets/upload", content=_png(), headers={"content-type": "image/png"}).json()
        request = {"source_type": "asset", "source_id": asset["asset_id"], "source_checksum": "0" * 64, "operation": "semantic_mask", "parameters": {"target": "eyes"}, "idempotency_key": "semantic-mask-contract-001"}
        assert client.post("/api/v1/image-tools/runs", json=request).status_code == 409
        assert not queue._runs
        request["source_checksum"] = asset["checksum"]
        response = client.post("/api/v1/image-tools/runs", json=request)
        assert response.status_code == 202, response.text
        replay = client.post("/api/v1/image-tools/runs", json=request)
        assert replay.json()["run_id"] == response.json()["run_id"]
        assert len(queue._runs) == 1
        job = client.get("/api/v1/jobs/" + response.json()["run_id"]).json()
        assert job["purpose"] == "image_tool"
        assert job["executor_kind"] == "local_image_tool"


def _png(size=(16, 12), color=(120, 80, 200, 255)) -> bytes:
    image = Image.new("RGBA", size, color)
    payload = BytesIO()
    image.save(payload, format="PNG")
    return payload.getvalue()


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_image_tools_http_vertical_slice(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(
        scope=scope,
        queue=queue,
        storage=CasStorage(tmp_path / "cas"),
    )

    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/assets/upload",
            content=_png(),
            headers={"content-type": "image/png"},
        )
        assert uploaded.status_code == 201, uploaded.text
        asset_id = uploaded.json()["asset_id"]

        metadata = client.get(f"/api/v1/image-tools/metadata/asset/{asset_id}")
        assert metadata.status_code == 200, metadata.text
        assert metadata.json()["metadata"]["format"] == "PNG"
        assert metadata.json()["metadata"]["width"] == 16
        assert metadata.json()["metadata"]["height"] == 12
        assert metadata.json()["parent_available"] is False

        created = client.post(
            "/api/v1/image-tools/runs",
            json={
                "source_type": "asset",
                "source_id": asset_id,
                "operation": "resize",
                "parameters": {"width": 8, "height": 6},
                "idempotency_key": "image-tool-contract-001",
            },
        )
        assert created.status_code == 202, created.text
        run_id = created.json()["run_id"]

        job = client.get(f"/api/v1/jobs/{run_id}")
        assert job.status_code == 200, job.text
        payload = job.json()
        assert payload["purpose"] == "image_tool"
        assert payload["executor_kind"] == "local_image_tool"
        assert payload["output_kind"] == "image"
        assert payload["input_asset_ids"] == [asset_id]

        mask = client.post(
            "/api/v1/image-tools/masks",
            content=_png(size=(16, 12), color=(255, 255, 255, 255)),
            headers={"content-type": "image/png"},
        )
        assert mask.status_code == 201, mask.text
        assert mask.json()["mime_type"] == "image/png"

        preview = client.post(
            "/api/v1/image-tools/batch/preview",
            json={
                "operation": "mosaic",
                "sources": [
                    {"source_type": "asset", "source_id": asset_id},
                    {"source_type": "asset", "source_id": asset_id},
                ],
            },
        )
        assert preview.status_code == 200, preview.text
        assert preview.json()["count"] == 2
        assert preview.json()["execution_available"] is True


def test_image_tools_phase2_capabilities_and_durable_batch(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(
        scope=scope,
        queue=queue,
        storage=CasStorage(tmp_path / "cas"),
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/assets/upload",
            content=_png(),
            headers={"content-type": "image/png"},
        )
        assert uploaded.status_code == 201, uploaded.text
        asset_id = uploaded.json()["asset_id"]

        capabilities = client.get("/api/v1/image-tools/capabilities")
        assert capabilities.status_code == 200, capabilities.text
        assert any(row["profile_id"] == "local_lanczos" for row in capabilities.json()["operations"]["upscale"])

        created = client.post(
            "/api/v1/image-tools/batches",
            json={
                "sources": [
                    {"source_type": "asset", "source_id": asset_id},
                    {"source_type": "asset", "source_id": asset_id},
                ],
                "operation": "resize",
                "parameters": {"width": 8, "height": 6},
                "idempotency_key": "image-tool-batch-contract-001",
            },
        )
        assert created.status_code == 202, created.text
        batch = created.json()
        assert batch["batch_id"].startswith("itb_")
        assert batch["total"] == 2
        assert [item["index"] for item in batch["items"]] == [0, 1]
        run_ids = [item["run_id"] for item in batch["items"]]

        fetched = client.get(f"/api/v1/image-tools/batches/{batch['batch_id']}")
        assert fetched.status_code == 200, fetched.text
        assert [item["run_id"] for item in fetched.json()["items"]] == run_ids
        replay = client.post(
            "/api/v1/image-tools/batches",
            json={
                "sources": [
                    {"source_type": "asset", "source_id": asset_id},
                    {"source_type": "asset", "source_id": asset_id},
                ],
                "operation": "resize",
                "parameters": {"width": 8, "height": 6},
                "idempotency_key": "image-tool-batch-contract-001",
            },
        )
        assert replay.status_code == 202, replay.text
        assert [item["run_id"] for item in replay.json()["items"]] == run_ids

        conflict = client.post(
            "/api/v1/image-tools/batches",
            json={
                "sources": [
                    {"source_type": "asset", "source_id": asset_id},
                    {"source_type": "asset", "source_id": asset_id},
                ],
                "operation": "resize",
                "parameters": {"width": 9, "height": 6},
                "idempotency_key": "image-tool-batch-contract-001",
            },
        )
        assert conflict.status_code == 409


        cancelled = client.post(f"/api/v1/image-tools/batches/{batch['batch_id']}/cancel")
        assert cancelled.status_code == 200, cancelled.text
        assert cancelled.json()["counts"]["cancelled"] == 2

        retried = client.post(
            f"/api/v1/image-tools/batches/{batch['batch_id']}/items/{run_ids[0]}/retry"
        )
        assert retried.status_code == 202, retried.text
        retry_items = {item["run_id"]: item for item in retried.json()["items"]}
        assert retry_items[run_ids[0]]["status"] == "queued"
        assert retry_items[run_ids[1]]["status"] == "cancelled"


def test_image_tools_rejects_unknown_external_profile_before_run_allocation(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(
        scope=scope,
        queue=queue,
        storage=CasStorage(tmp_path / "cas"),
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/assets/upload",
            content=_png(),
            headers={"content-type": "image/png"},
        )
        asset_id = uploaded.json()["asset_id"]
        response = client.post(
            "/api/v1/image-tools/runs",
            json={
                "source_type": "asset",
                "source_id": asset_id,
                "operation": "upscale",
                "parameters": {"profile_id": "not-installed", "scale": 2},
                "idempotency_key": "image-tool-profile-invalid-001",
            },
        )
        assert response.status_code == 422


def test_image_tools_rejects_restore_parent_for_plain_asset(tmp_path) -> None:
    scope = _scope()
    app = create_app(
        scope=scope,
        queue=InMemoryRunQueue(),
        storage=CasStorage(tmp_path / "cas"),
    )
    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/assets/upload",
            content=_png(),
            headers={"content-type": "image/png"},
        )
        asset_id = uploaded.json()["asset_id"]
        response = client.post(
            "/api/v1/image-tools/runs",
            json={
                "source_type": "asset",
                "source_id": asset_id,
                "operation": "restore_parent",
                "parameters": {},
                "idempotency_key": "image-tool-contract-restore-001",
            },
        )
        assert response.status_code == 422


def test_image_tools_preview_is_ephemeral_and_bounded(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    app = create_app(scope=scope, queue=queue, storage=CasStorage(tmp_path / "cas"))
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/assets/upload", content=_png(size=(64, 32)), headers={"content-type": "image/png"})
        asset_id = uploaded.json()["asset_id"]
        before = client.get("/api/v1/assets").json() if client.get("/api/v1/assets").status_code == 200 else None

        preview = client.post(
            "/api/v1/image-tools/preview",
            json={
                "source_type": "asset",
                "source_id": asset_id,
                "operation": "adjust",
                "parameters": {"brightness": 1.4},
                "max_edge": 128,
            },
        )
        assert preview.status_code == 200, preview.text
        assert preview.headers["content-type"] == "image/png"
        assert preview.headers["cache-control"] == "no-store"
        assert preview.headers["x-image-tool-output-width"] == "64"
        with Image.open(BytesIO(preview.content)) as image:
            assert image.size == (64, 32)
        # No Run is allocated for a preview.
        assert queue._runs == {}
        if before is not None:
            assert client.get("/api/v1/assets").json() == before

        ai_profile = client.post(
            "/api/v1/image-tools/preview",
            json={"source_type": "asset", "source_id": asset_id, "operation": "upscale", "parameters": {"profile_id": "not-installed", "scale": 2}},
        )
        assert ai_profile.status_code == 409

        capabilities = client.get("/api/v1/image-tools/capabilities").json()
        assert capabilities["fonts"][0]["font_id"] == "default"
        assert capabilities["metadata_preserving_formats"] == ["jpeg", "png", "webp"]


def test_image_tools_batch_limits_and_scope_isolation(tmp_path) -> None:
    import asyncio

    from generation_studio.domain import MembershipRole

    owner = _scope()
    queue = InMemoryRunQueue()
    app = create_app(scope=owner, queue=queue, storage=CasStorage(tmp_path / "cas"))
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/assets/upload", content=_png(), headers={"content-type": "image/png"})
        asset_id = uploaded.json()["asset_id"]
        too_many = client.post(
            "/api/v1/image-tools/batches",
            json={
                "sources": [{"source_type": "asset", "source_id": asset_id}] * 501,
                "operation": "resize",
                "parameters": {"width": 8, "height": 6},
                "idempotency_key": "image-tool-batch-too-many",
            },
        )
        assert too_many.status_code == 422
        created = client.post(
            "/api/v1/image-tools/batches",
            json={
                "sources": [{"source_type": "asset", "source_id": asset_id}] * 3,
                "operation": "convert",
                "parameters": {"format": "webp", "quality": 80, "strip_metadata": True},
                "idempotency_key": "image-tool-batch-isolation",
            },
        )
        assert created.status_code == 202, created.text
        batch_id = created.json()["batch_id"]
        assert created.json()["total"] == 3
        for item in created.json()["items"]:
            assert item["source_id"] == asset_id and item["operation"] == "convert"

        other_project = ScopeContext(
            principal_id=owner.principal_id,
            session_id=owner.session_id,
            workspace_id=owner.workspace_id,
            project_id=opaque_id("prj"),
            role=MembershipRole.OWNER,
        )
        other_principal = ScopeContext(
            principal_id=opaque_id("prn"),
            session_id=opaque_id("ses"),
            workspace_id=owner.workspace_id,
            project_id=owner.project_id,
            role=MembershipRole.EDITOR,
        )
        assert asyncio.run(queue.list_runs_for_image_tool_batch(other_project, batch_id)) == []
        assert asyncio.run(queue.list_runs_for_image_tool_batch(other_principal, batch_id)) == []
        assert len(asyncio.run(queue.list_runs_for_image_tool_batch(owner, batch_id))) == 3

        missing = client.get("/api/v1/image-tools/batches/itb_doesnotexist000")
        assert missing.status_code == 404


def test_auto_censor_status_unavailable_without_71(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("CENSOR_ENGINE_ROOT", str(tmp_path / "no-engine"))
    scope = _scope()
    app = create_app(scope=scope, queue=InMemoryRunQueue(), storage=CasStorage(tmp_path / "cas"))
    with TestClient(app) as client:
        response = client.get("/api/v1/image-tools/auto-censor")
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["available"] is False
        assert payload["presets"] == []
        assert payload["reason"] == "engine_unavailable"
        assert "D:" not in response.text
        assert "\\" not in payload["reason"]


def test_auto_censor_detect_returns_png_with_fake_engine(tmp_path, monkeypatch) -> None:
    import base64
    import json

    from generation_studio import auto_censor

    root = tmp_path / "71_ManualImageCensor"
    (root / "src" / "censor").mkdir(parents=True)
    (root / "src" / "censor" / "integrate.py").write_text("# stub\n", encoding="utf-8")
    (root / "venv" / "Scripts").mkdir(parents=True)
    (root / "venv" / "Scripts" / "python.exe").write_bytes(b"")
    monkeypatch.setenv("CENSOR_ENGINE_ROOT", str(root))

    mask = _png(size=(16, 12), color=(255, 255, 255, 255))

    class _FakeProc:
        def __init__(self, **_kwargs) -> None:
            self._written = False

        def poll(self):
            return None

        def kill(self) -> None:
            return None

        def wait(self, timeout=None):
            return 0

        def write(self, data: bytes) -> int:
            self._written = True
            return len(data)

        def flush(self) -> None:
            return None

        def readline(self) -> bytes:
            body = {
                "ok": True,
                "mask_png_base64": base64.b64encode(mask).decode("ascii"),
                "error": None,
            }
            return json.dumps(body).encode("utf-8") + b"\n"

        @property
        def stdin(self):
            return self

        @property
        def stdout(self):
            return self

    monkeypatch.setattr(auto_censor.subprocess, "Popen", lambda *_a, **_k: _FakeProc(**_k))

    scope = _scope()
    app = create_app(scope=scope, queue=InMemoryRunQueue(), storage=CasStorage(tmp_path / "cas"))
    with TestClient(app) as client:
        uploaded = client.post("/api/v1/assets/upload", content=_png(), headers={"content-type": "image/png"})
        assert uploaded.status_code == 201, uploaded.text
        asset_id = uploaded.json()["asset_id"]

        detected = client.post(
            "/api/v1/image-tools/auto-censor",
            json={"source_type": "asset", "source_id": asset_id, "preset_id": "default"},
        )
        assert detected.status_code == 200, detected.text
        assert detected.headers["content-type"].startswith("image/png")
        assert detected.content.startswith(b"\x89PNG")
        with Image.open(BytesIO(detected.content)) as image:
            assert image.size == (16, 12)
