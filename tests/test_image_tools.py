from io import BytesIO

from PIL import Image, PngImagePlugin
import pytest

from generation_studio.image_tool_runtime import image_tool_capabilities
from generation_studio.image_tools import ImageToolSnapshot, apply_image_tool, inspect_image_metadata, normalize_mask_bytes


def png(color=(255, 0, 0, 255), size=(32, 32), info=None):
    image = Image.new("RGBA", size, color)
    output = BytesIO()
    image.save(output, format="PNG", pnginfo=info)
    return output.getvalue()


def snapshot(operation, **kwargs):
    base = dict(
        operation=operation,
        source_type="asset",
        source_id="ast_source1234",
        source_asset_id="ast_source1234",
        source_checksum="a" * 64,
        parameters={},
    )
    base.update(kwargs)
    return ImageToolSnapshot(**base)


def test_blackout_preserves_source_and_returns_png():
    result = apply_image_tool(png(), snapshot("blackout"))
    assert result.mime_type == "image/png"
    assert (result.width, result.height) == (32, 32)
    with Image.open(BytesIO(result.content)) as image:
        assert image.getpixel((2, 2))[:3] == (0, 0, 0)


def test_masked_blackout_only_changes_selected_half():
    mask = Image.new("L", (32, 32), 0)
    for x in range(16):
        for y in range(32):
            mask.putpixel((x, y), 255)
    raw = BytesIO()
    mask.save(raw, format="PNG")
    snap = snapshot(
        "blackout",
        mask_asset_id="ast_mask123456",
        mask_checksum="b" * 64,
    )
    result = apply_image_tool(png(), snap, mask_bytes=raw.getvalue())
    with Image.open(BytesIO(result.content)) as image:
        assert image.getpixel((2, 2))[:3] == (0, 0, 0)
        assert image.getpixel((30, 2))[:3] == (255, 0, 0)


def test_restore_parent_uses_masked_parent_pixels():
    mask = Image.new("L", (32, 32), 255)
    mask_raw = BytesIO()
    mask.save(mask_raw, format="PNG")
    snap = ImageToolSnapshot(
        operation="restore_parent",
        source_type="output_version",
        source_id="outv_child1234",
        source_asset_id="ast_child12345",
        source_checksum="a" * 64,
        source_output_version_id="outv_child1234",
        source_output_id="out_child12345",
        mask_asset_id="ast_mask123456",
        mask_checksum="b" * 64,
        parent_asset_id="ast_parent1234",
        parent_checksum="c" * 64,
        parent_output_version_id="outv_parent1234",
        parent_output_id="out_parent1234",
        parameters={},
    )
    result = apply_image_tool(
        png((255, 0, 0, 255)),
        snap,
        mask_bytes=mask_raw.getvalue(),
        parent_bytes=png((0, 255, 0, 255)),
    )
    with Image.open(BytesIO(result.content)) as image:
        assert image.getpixel((2, 2))[:3] == (0, 255, 0)


def test_crop_uses_bounded_source_rectangle():
    source = Image.new("RGBA", (10, 8), (255, 0, 0, 255))
    for x in range(5, 10):
        for y in range(8):
            source.putpixel((x, y), (0, 255, 0, 255))
    raw = BytesIO()
    source.save(raw, format="PNG")
    result = apply_image_tool(
        raw.getvalue(),
        snapshot("crop", parameters={"x": 5, "y": 1, "width": 4, "height": 3}),
    )
    assert (result.width, result.height) == (4, 3)
    with Image.open(BytesIO(result.content)) as image:
        assert image.getpixel((0, 0))[:3] == (0, 255, 0)


def test_mask_normalization_uses_black_white_luminance_not_opaque_alpha():
    mask = Image.new("RGBA", (2, 1), (0, 0, 0, 255))
    mask.putpixel((1, 0), (255, 255, 255, 255))
    raw = BytesIO()
    mask.save(raw, format="PNG")
    normalized, width, height = normalize_mask_bytes(raw.getvalue())
    assert (width, height) == (2, 1)
    with Image.open(BytesIO(normalized)) as image:
        assert list(image.convert("L").getdata()) == [0, 255]


def test_background_remove_corner_profile_produces_transparency():
    image = Image.new("RGBA", (20, 20), (255, 255, 255, 255))
    for x in range(6, 14):
        for y in range(6, 14):
            image.putpixel((x, y), (255, 0, 0, 255))
    raw = BytesIO()
    image.save(raw, format="PNG")
    result = apply_image_tool(
        raw.getvalue(),
        snapshot("background_remove", parameters={"profile_id": "solid_color", "mode": "corner", "tolerance": 12, "feather": 0}),
    )
    with Image.open(BytesIO(result.content)) as output:
        assert output.mode == "RGBA"
        assert output.getpixel((0, 0))[3] == 0
        assert output.getpixel((10, 10))[3] == 255


def test_adjust_and_upscale_are_deterministic_local_operations():
    adjusted = apply_image_tool(
        png((100, 80, 60, 255), size=(8, 6)),
        snapshot("adjust", parameters={"brightness": 1.2, "contrast": 1.0, "saturation": 1.0, "sharpness": 1.0, "gamma": 1.0}),
    )
    with Image.open(BytesIO(adjusted.content)) as output:
        assert output.getpixel((0, 0))[0] > 100

    upscaled = apply_image_tool(
        adjusted.content,
        snapshot("upscale", parameters={"profile_id": "local_lanczos", "scale": 2}),
    )
    assert (upscaled.width, upscaled.height) == (16, 12)


def test_convert_returns_requested_mime_and_strips_embedded_generation_metadata():
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "prompt text\nSteps: 20, Seed: 7")
    source = png(info=meta)
    converted = apply_image_tool(
        source,
        snapshot("convert", parameters={"format": "jpeg", "quality": 90, "strip_metadata": True}),
    )
    assert converted.mime_type == "image/jpeg"
    with Image.open(BytesIO(converted.content)) as output:
        assert output.format == "JPEG"
        assert "parameters" not in output.info

    stripped = apply_image_tool(
        source,
        snapshot("metadata_strip", parameters={"format": "png", "quality": 90}),
    )
    with Image.open(BytesIO(stripped.content)) as output:
        assert "parameters" not in output.info


def test_text_and_image_watermark_generate_new_png():
    text_result = apply_image_tool(
        png(size=(64, 64)),
        snapshot("watermark_text", parameters={"text": "sample", "font_size": 16, "opacity": 200, "tile": False, "x": 0.02, "y": 0.02}),
    )
    assert text_result.mime_type == "image/png"

    overlay = png((0, 255, 0, 255), size=(8, 8))
    image_result = apply_image_tool(
        png((255, 0, 0, 255), size=(64, 64)),
        snapshot(
            "watermark_image",
            overlay_asset_id="ast_overlay1234",
            overlay_checksum="d" * 64,
            parameters={"scale": 0.25, "opacity": 255, "x": 0.0, "y": 0.0},
        ),
        overlay_bytes=overlay,
    )
    with Image.open(BytesIO(image_result.content)) as output:
        assert output.getpixel((0, 0))[:3] == (0, 255, 0)


def test_overlay_asset_is_rejected_for_unrelated_operations():
    with pytest.raises(ValueError):
        snapshot(
            "resize",
            overlay_asset_id="ast_overlay1234",
            overlay_checksum="d" * 64,
            parameters={"width": 16, "height": 16},
        )


def test_builtin_image_tool_profiles_expose_no_command_or_path():
    capabilities = image_tool_capabilities(raw="")
    rows = [profile for profiles in capabilities["operations"].values() for profile in profiles]
    assert any(profile["profile_id"] == "local_lanczos" for profile in rows)
    assert all("command" not in profile for profile in rows)
    assert all("path" not in profile for profile in rows)


def test_a1111_metadata_is_allowlisted():
    meta = PngImagePlugin.PngInfo()
    meta.add_text(
        "parameters",
        "a girl, portrait\nNegative prompt: blurry\nSteps: 28, Sampler: Euler a, CFG scale: 7, Seed: 123",
    )
    result = inspect_image_metadata(png(info=meta))
    assert result["source_format"] == "a1111"
    assert result["prompt"] == "a girl, portrait"
    assert result["negative_prompt"] == "blurry"
    assert result["seed"] == "123"
    assert "parameters" not in result


def test_restore_parent_rejects_asset_source():
    with pytest.raises(ValueError):
        snapshot(
            "restore_parent",
            mask_asset_id="ast_mask123456",
            mask_checksum="b" * 64,
        )
