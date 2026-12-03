from __future__ import annotations

from io import BytesIO
import hashlib
import json
import zipfile

from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def _png(color=(10, 120, 200)) -> bytes:
    info = PngImagePlugin.PngInfo()
    info.add_text("parameters", "1girl, smile\nNegative prompt: lowres\nSteps: 20, Seed: 7, Model: demo")
    info.add_text("workflow", json.dumps({"nodes": [{"widgets_values": ["C:/private/models/x.safetensors"]}]}))
    buffer = BytesIO()
    Image.new("RGB", (16, 16), color).save(buffer, format="PNG", pnginfo=info)
    return buffer.getvalue()


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_dataset_handoff_bundle_is_safe_and_deterministic(tmp_path, monkeypatch) -> None:
    outbox = tmp_path / "outbox"
    outbox.mkdir()
    monkeypatch.setenv("GENERATION_STUDIO_DATASET_HANDOFF_OUTBOX", str(outbox))
    app = create_app(scope=_scope(), queue=InMemoryRunQueue(), storage=CasStorage(tmp_path / "cas"))
    with TestClient(app) as client:
        content = _png()
        asset_id = client.post("/api/v1/assets/upload", content=content, headers={"content-type": "image/png"}).json()["asset_id"]
        capabilities = client.get("/api/v1/dataset-handoffs/capabilities").json()
        assert capabilities["outbox_configured"] is True
        assert str(outbox) not in json.dumps(capabilities)
        request = {
            "sources": [{"source_type": "asset", "source_id": asset_id, "label": "My Output 01"}],
            "include_generation_metadata": True,
            "idempotency_key": "dataset-handoff-contract-1",
        }
        created = client.post("/api/v1/dataset-handoffs", json=request)
        assert created.status_code == 201, created.text
        body = created.json()
        assert body["handoff_id"].startswith("dsh_") and body["item_count"] == 1
        assert str(outbox) not in created.text
        replay = client.post("/api/v1/dataset-handoffs", json=request)
        assert replay.json()["handoff_id"] == body["handoff_id"]

        with zipfile.ZipFile(outbox / body["bundle_name"]) as archive:
            manifest = json.loads(archive.read("manifest.json"))
            checksum = hashlib.sha256(content).hexdigest()
            assert archive.read(f"images/{checksum}.png") == content
        item = manifest["items"][0]
        assert manifest["schema"] == "generation-studio.dataset-handoff"
        assert item["checksum"] == checksum
        assert item["sourceAssetId"] == asset_id
        assert item["label"] == "My Output 01"
        assert item["prompt"] == "1girl, smile"
        assert item["negativePrompt"] == "lowres"
        assert item["generation"]["seed"] == "7"
        text = json.dumps(manifest)
        assert "private" not in text and "workflow" not in text and "token" not in text.lower()

        download = client.post("/api/v1/dataset-handoffs/bundle", json={**request, "include_generation_metadata": False})
        assert download.status_code == 200
        assert download.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(BytesIO(download.content)) as archive:
            assert "prompt" not in json.loads(archive.read("manifest.json"))["items"][0]


def test_dataset_handoff_requires_outbox_for_store(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_DATASET_HANDOFF_OUTBOX", str(tmp_path / "missing"))
    app = create_app(scope=_scope(), queue=InMemoryRunQueue(), storage=CasStorage(tmp_path / "cas"))
    with TestClient(app) as client:
        asset_id = client.post("/api/v1/assets/upload", content=_png(), headers={"content-type": "image/png"}).json()["asset_id"]
        response = client.post("/api/v1/dataset-handoffs", json={"sources": [{"source_type": "asset", "source_id": asset_id}], "idempotency_key": "dataset-handoff-missing"})
        assert response.status_code == 409
        too_many = client.post("/api/v1/dataset-handoffs/bundle", json={"sources": [{"source_type": "asset", "source_id": asset_id}] * 201, "idempotency_key": "dataset-handoff-too-many"})
        assert too_many.status_code == 422
