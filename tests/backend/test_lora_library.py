from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import FakeComfyAdapter, comfy_lora_adapter_id
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.lora_library import configured_lora_roots, lora_preview, scan_lora_library
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from PIL import Image, PngImagePlugin

from apps.api.main import create_app


def fixture_lora(root: Path, name: str = "style/ink.safetensors") -> Path:
    model = root / name
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"model fixture")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("parameters", "非公開の生成metadata")
    Image.new("RGB", (768, 512), "blue").save(model.with_suffix(".png"), pnginfo=metadata)
    return model


def test_preview_is_bounded_and_removes_source_metadata(tmp_path):
    fixture_lora(tmp_path)
    entry = next(iter(scan_lora_library((tmp_path,)).values()))
    assert entry.adapter_id == comfy_lora_adapter_id("style/ink.safetensors")
    assert str(tmp_path) not in str(entry.public())
    assert entry.public()["category"] == "style"
    assert entry.public()["display_name"] == "ink"
    with Image.open(BytesIO(lora_preview(entry))) as image:
        assert image.format == "WEBP"
        assert image.size == (384, 256)
        assert "parameters" not in image.info


def test_missing_and_corrupt_previews_fail_closed(tmp_path):
    model = fixture_lora(tmp_path)
    model.with_suffix(".png").write_bytes(b"not an image")
    entry = next(iter(scan_lora_library((tmp_path,)).values()))
    assert lora_preview(entry) is None
    model.with_suffix(".png").unlink()
    entry = next(iter(scan_lora_library((tmp_path,)).values()))
    assert entry.public()["preview_url"] is None


def test_ambiguous_names_do_not_choose_arbitrary_model(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    fixture_lora(first)
    fixture_lora(second)
    assert scan_lora_library((first, second)) == {}


def test_preview_symlink_outside_model_root_is_rejected(tmp_path):
    root = tmp_path / "models"
    model = fixture_lora(root)
    outside = tmp_path / "private.png"
    Image.new("RGB", (10, 10)).save(outside)
    model.with_suffix(".png").unlink()
    try:
        model.with_suffix(".png").symlink_to(outside)
    except OSError:
        pytest.skip("symlink権限がない環境")
    entry = next(iter(scan_lora_library((root,)).values()))
    assert entry.preview is None


def test_extra_model_paths_resolve_only_configured_lora_directories(tmp_path):
    ui = tmp_path / "ComfyUI"
    ui.mkdir()
    root = tmp_path / "local-models" / "loras"
    fixture_lora(root)
    (ui / "extra_model_paths.yaml").write_text(
        "local:\n  base_path: ../local-models\n  loras: loras\n", encoding="utf-8"
    )
    assert configured_lora_roots({"GENERATION_STUDIO_COMFY_ROOT": str(tmp_path)}) == (
        root.resolve(),
    )


def test_authenticated_library_catalog_and_preview_routes(tmp_path, monkeypatch):
    root = tmp_path / "ComfyUI" / "models" / "loras"
    fixture_lora(root)
    monkeypatch.setenv("GENERATION_STUDIO_COMFY_ROOT", str(tmp_path))
    monkeypatch.delenv("COMFYUI_PORTABLE_ROOT", raising=False)
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    adapter = FakeComfyAdapter(
        checkpoint_names=("model.safetensors",), lora_names=("style/ink.safetensors",)
    )
    client = TestClient(
        create_app(
            queue=InMemoryRunQueue(),
            adapter=adapter,
            scope=scope,
            auth_resolver=FakeScopeResolver(scope),
        )
    )
    items = client.get("/api/v1/image-generation/loras").json()["items"]
    assert len(items) == 1
    route = items[0]["preview_url"]
    response = client.get(route)
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/webp"
    assert response.headers["cache-control"] == "private, no-store"
    assert client.get("/api/v1/image-generation/loras/wad_unknown123/preview").status_code == 404
    catalog = client.get("/api/v1/image-generation/catalog").json()
    choice = next(row for row in catalog["selections"] if row["lora_options"])
    assert choice["lora_options"][0]["preview_url"] == route
    assert choice["max_loras"] == 4
    assert str(tmp_path) not in str(catalog)
    unauthenticated = TestClient(create_app())
    assert unauthenticated.get("/api/v1/image-generation/loras").status_code == 401
    assert unauthenticated.get(route).status_code == 401


def test_fingerprint_changes_when_lora_is_added(tmp_path):
    from generation_studio.lora_library import lora_roots_fingerprint

    before = lora_roots_fingerprint((tmp_path,))
    (tmp_path / "new.safetensors").touch()
    assert lora_roots_fingerprint((tmp_path,)) != before
