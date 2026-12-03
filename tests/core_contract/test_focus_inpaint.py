from __future__ import annotations

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_tools import (
    ImageToolSnapshot,
    apply_image_tool,
    plan_focus_region,
    prepare_focus_inpaint,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def _png(image: Image.Image) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def _source(size=(1200, 800)) -> bytes:
    return _png(Image.new("RGBA", size, (10, 20, 30, 255)))


def _mask(size=(1200, 800), box=(600, 300, 700, 380)) -> bytes:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    return _png(mask)


def test_focus_region_adds_context_and_targets_about_one_megapixel() -> None:
    mask = Image.open(BytesIO(_mask())).convert("L")
    region = plan_focus_region(mask, context_margin=0.25, target_pixels=1_048_576, mask_expand=0)
    assert region.x < 600 and region.y < 300 and region.x + region.width > 700 and region.y + region.height > 380
    assert region.target_width % 64 == 0 and region.target_height % 64 == 0
    assert 0.8 < region.target_width * region.target_height / 1_048_576 < 1.25
    edge = plan_focus_region(Image.open(BytesIO(_mask(box=(0, 0, 5, 5)))).convert("L"), context_margin=0.5, target_pixels=1_048_576, mask_expand=0)
    assert edge.x == 0 and edge.y == 0 and edge.width >= 64 and edge.height >= 64
    with pytest.raises(ValueError, match="does not select"):
        plan_focus_region(Image.new("L", (64, 64), 0))


def test_focus_scale_uses_expanded_crop_and_preserves_legacy() -> None:
    mask = Image.open(BytesIO(_mask(size=(600, 500), box=(200, 100, 399, 199)))).convert("L")
    legacy = plan_focus_region(mask, context_margin=0.25, mask_expand=0)
    assert legacy.box() == {"x": 150, "y": 50, "width": 300, "height": 200}
    assert (legacy.target_width, legacy.target_height) == (1280, 832)
    scaled = plan_focus_region(mask, context_margin=0.25, mask_expand=0, target_pixels=4_194_304, scale_factor=2)
    assert scaled.box() == legacy.box()
    assert (scaled.target_width, scaled.target_height) == (576, 384)
    expanded = plan_focus_region(mask, context_margin=0, mask_expand=10, scale_factor=2)
    assert expanded.box() == {"x": 190, "y": 90, "width": 220, "height": 120}
    assert (expanded.target_width, expanded.target_height) == (448, 256)
    edge = Image.open(BytesIO(_mask(size=(300, 300), box=(0, 0, 5, 5)))).convert("L")
    region = plan_focus_region(edge, context_margin=0, mask_expand=0, scale_factor=4)
    assert region.box() == {"x": 0, "y": 0, "width": 64, "height": 64}
    assert (region.target_width, region.target_height) == (256, 256)


@pytest.mark.parametrize("factor", [float("nan"), float("inf"), float("-inf"), True, False, 0.249, 8.001, "2"])
def test_focus_scale_rejects_invalid_factor(factor) -> None:
    with pytest.raises(ValueError, match="scale factor"):
        plan_focus_region(Image.new("L", (300, 300), 255), scale_factor=factor)


@pytest.mark.parametrize("factor", [0.25, 8])
def test_focus_scale_rejects_unsupported_result_size(factor) -> None:
    with pytest.raises(ValueError, match="scaled target resolution"):
        plan_focus_region(Image.new("L", (300, 300), 255), scale_factor=factor)


def test_prepare_returns_enlarged_crop_and_matching_mask_without_touching_source() -> None:
    source = _source()
    region, crop, crop_mask = prepare_focus_inpaint(source, _mask(), context_margin=0.25, target_pixels=1_048_576, mask_expand=4)
    crop_image = Image.open(BytesIO(crop))
    mask_image = Image.open(BytesIO(crop_mask))
    assert crop_image.size == mask_image.size == (region.target_width, region.target_height)
    assert mask_image.convert("L").getextrema() == (0, 255)
    assert source == _source()


def test_focus_composite_replaces_only_the_masked_area_with_feather() -> None:
    source = _source()
    mask = _mask()
    region, _crop, _crop_mask = prepare_focus_inpaint(source, mask)
    patch = _png(Image.new("RGBA", (region.target_width, region.target_height), (255, 0, 0, 255)))
    snapshot = ImageToolSnapshot(
        operation="focus_composite",
        source_type="output_version",
        source_id="outv_source12345",
        source_asset_id="ast_source12345",
        source_checksum="a" * 64,
        source_output_version_id="outv_source12345",
        source_output_id="out_source12345",
        mask_asset_id="ast_mask1234567",
        mask_checksum="b" * 64,
        overlay_asset_id="ast_patch123456",
        overlay_checksum="c" * 64,
        parameters={"box": region.box(), "feather": 8, "mask_expand": 4},
    )
    result = apply_image_tool(source, snapshot, mask_bytes=mask, overlay_bytes=patch)
    output = Image.open(BytesIO(result.content)).convert("RGBA")
    assert (result.width, result.height) == (1200, 800)
    assert output.getpixel((650, 340)) == (255, 0, 0, 255)
    assert output.getpixel((100, 100)) == (10, 20, 30, 255)
    # Inside the crop box but far from the mask stays original.
    assert output.getpixel((region.x + 1, region.y + 1)) == (10, 20, 30, 255)
    # Feathered edge blends.
    edge = output.getpixel((600 - 4 - 1, 340))
    assert edge != (255, 0, 0, 255)


def test_focus_composite_snapshot_requires_patch_mask_and_box() -> None:
    base = dict(operation="focus_composite", source_type="asset", source_id="ast_source12345", source_asset_id="ast_source12345", source_checksum="a" * 64)
    with pytest.raises(ValueError):
        ImageToolSnapshot(**base, parameters={"box": {"x": 0, "y": 0, "width": 1, "height": 1}})
    with pytest.raises(ValueError):
        ImageToolSnapshot(**base, mask_asset_id="ast_mask1234567", mask_checksum="b" * 64, overlay_asset_id="ast_patch123456", overlay_checksum="c" * 64, parameters={"box": {"x": 0, "y": 0, "width": 1}})
    with pytest.raises(ValueError):
        ImageToolSnapshot(**base, mask_asset_id="ast_mask1234567", mask_checksum="b" * 64, overlay_asset_id="ast_patch123456", overlay_checksum="c" * 64, parameters={"box": {"x": 0, "y": 0, "width": 1, "height": 1}, "feather": 999})
    with pytest.raises(ValueError, match="overlay asset"):
        ImageToolSnapshot(operation="blur", source_type="asset", source_id="ast_source12345", source_asset_id="ast_source12345", source_checksum="a" * 64, overlay_asset_id="ast_patch123456", overlay_checksum="c" * 64)


def test_focus_inpaint_http_prepare_and_composite_run(tmp_path) -> None:
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    app = create_app(scope=scope, queue=InMemoryRunQueue(), storage=CasStorage(tmp_path / "cas"))
    with TestClient(app) as client:
        source = client.post("/api/v1/assets/upload", content=_source(), headers={"content-type": "image/png"})
        assert source.status_code == 201, source.text
        source_id = source.json()["asset_id"]
        mask = client.post("/api/v1/image-tools/masks", content=_mask(), headers={"content-type": "image/png"})
        assert mask.status_code == 201, mask.text
        mask_id = mask.json()["asset_id"]
        prepared = client.post("/api/v1/image-tools/focus-inpaint/prepare", json={"source_type": "asset", "source_id": source_id, "mask_asset_id": mask_id, "context_margin": 0.25, "target_megapixels": 1.0, "mask_expand": 4})
        assert prepared.status_code == 201, prepared.text
        body = prepared.json()
        assert body["scale_factor"] is None
        assert body["source_id"] == source_id and body["mask_asset_id"] == mask_id
        assert body["crop_asset"]["width"] == body["target_width"] and body["crop_mask_asset"]["height"] == body["target_height"]
        assert body["crop_asset"]["asset_id"] not in {source_id, mask_id}
        scaled = client.post("/api/v1/image-tools/focus-inpaint/prepare", json={"source_type": "asset", "source_id": source_id, "mask_asset_id": mask_id, "context_margin": 0.25, "mask_expand": 4, "target_megapixels": 4, "scale_factor": 4})
        assert scaled.status_code == 201, scaled.text
        scaled_body = scaled.json()
        assert scaled_body["scale_factor"] == 4
        assert scaled_body["box"] == body["box"]
        assert scaled_body["target_width"] == 640 and scaled_body["target_height"] == 576
        before = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
        for value in (True, False, 0.24, 8.01, "2", 0.25):
            rejected_scale = client.post("/api/v1/image-tools/focus-inpaint/prepare", json={"source_type": "asset", "source_id": source_id, "mask_asset_id": mask_id, "scale_factor": value})
            assert rejected_scale.status_code == 422, rejected_scale.text
        for value in ("NaN", "Infinity", "-Infinity"):
            raw = f'{{"source_type":"asset","source_id":"{source_id}","mask_asset_id":"{mask_id}","scale_factor":{value}}}'
            rejected_scale = client.post("/api/v1/image-tools/focus-inpaint/prepare", content=raw, headers={"content-type": "application/json"})
            assert rejected_scale.status_code == 422, rejected_scale.text
        after = {p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file()}
        assert after == before
        created = client.post(
            "/api/v1/image-tools/runs",
            json={
                "source_type": "asset",
                "source_id": source_id,
                "operation": "focus_composite",
                "mask_asset_id": mask_id,
                "overlay_asset_id": body["crop_asset"]["asset_id"],
                "parameters": {"box": body["box"], "feather": 8, "mask_expand": 4},
                "idempotency_key": "focus-composite-contract-01",
            },
        )
        assert created.status_code == 202, created.text
        job = client.get(f"/api/v1/jobs/{created.json()['run_id']}").json()
        assert job["purpose"] == "image_tool"
        assert set(job["input_asset_ids"]) == {source_id, mask_id, body["crop_asset"]["asset_id"]}
        empty_mask = client.post("/api/v1/image-tools/masks", content=_png(Image.new("L", (1200, 800), 0)), headers={"content-type": "image/png"}).json()["asset_id"]
        rejected = client.post("/api/v1/image-tools/focus-inpaint/prepare", json={"source_type": "asset", "source_id": source_id, "mask_asset_id": empty_mask})
        assert rejected.status_code == 422
