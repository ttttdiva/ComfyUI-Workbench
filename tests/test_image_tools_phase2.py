from io import BytesIO
import json

from PIL import Image, PngImagePlugin
import pytest

from generation_studio import image_tool_runtime
from generation_studio.image_tool_fonts import font_capabilities
from generation_studio.image_tool_runtime import image_tool_capabilities, resolve_profile
from generation_studio.image_tools import (
    ImageToolSnapshot,
    apply_image_tool,
    inspect_image_metadata,
    render_image_tool_preview,
)


def png(color=(255, 0, 0, 255), size=(32, 32), info=None, fmt="PNG"):
    image = Image.new("RGBA", size, color)
    output = BytesIO()
    if fmt == "PNG":
        image.save(output, format="PNG", pnginfo=info)
    else:
        image.convert("RGB").save(output, format=fmt)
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


def a1111_source() -> bytes:
    info = PngImagePlugin.PngInfo()
    info.add_text(
        "parameters",
        "1girl, 笑顔\nNegative prompt: lowres\nSteps: 28, Sampler: Euler a, CFG scale: 5, Seed: 42, Size: 32x32, Model: animeModel",
    )
    # A raw ComfyUI graph may carry filesystem paths; it must never be copied.
    info.add_text("workflow", json.dumps({"nodes": [{"widgets_values": ["C:/secret/models/x.safetensors"]}]}))
    return png(info=info)


@pytest.mark.parametrize("fmt,mime", [("png", "image/png"), ("jpeg", "image/jpeg"), ("webp", "image/webp")])
def test_convert_keeps_only_safe_generation_metadata_when_strip_is_off(fmt, mime):
    result = apply_image_tool(a1111_source(), snapshot("convert", parameters={"format": fmt, "strip_metadata": False}))
    assert result.mime_type == mime
    inspected = inspect_image_metadata(result.content)
    assert inspected["prompt"] == "1girl, 笑顔"
    assert inspected["negative_prompt"] == "lowres"
    assert inspected["seed"] == "42"
    assert inspected["model"] == "animeModel"
    assert "has_comfy_workflow" not in inspected
    assert b"secret" not in result.content


@pytest.mark.parametrize("fmt", ["png", "jpeg", "webp", "tiff"])
def test_convert_strip_on_removes_generation_metadata(fmt):
    result = apply_image_tool(a1111_source(), snapshot("convert", parameters={"format": fmt, "strip_metadata": True}))
    inspected = inspect_image_metadata(result.content)
    assert "prompt" not in inspected
    assert "source_format" not in inspected


def test_metadata_strip_cannot_keep_metadata_and_tiff_cannot_claim_preservation():
    with pytest.raises(ValueError):
        snapshot("metadata_strip", parameters={"format": "png", "strip_metadata": False})
    with pytest.raises(ValueError, match="cannot be preserved"):
        snapshot("convert", parameters={"format": "tiff", "strip_metadata": False})
    stripped = apply_image_tool(a1111_source(), snapshot("metadata_strip", parameters={"format": "webp"}))
    assert stripped.mime_type == "image/webp"
    assert "prompt" not in inspect_image_metadata(stripped.content)


def test_convert_jpeg_flattens_alpha_and_png_keeps_alpha():
    transparent = png(color=(0, 0, 0, 0))
    jpeg = apply_image_tool(transparent, snapshot("convert", parameters={"format": "jpeg"}))
    with Image.open(BytesIO(jpeg.content)) as image:
        assert image.mode == "RGB"
        assert image.getpixel((1, 1)) == (255, 255, 255)
    kept = apply_image_tool(transparent, snapshot("convert", parameters={"format": "png"}))
    with Image.open(BytesIO(kept.content)) as image:
        assert image.convert("RGBA").getpixel((1, 1))[3] == 0


def test_text_overlay_supports_font_outline_multiline_rotation_and_balloon():
    params = {
        "text": "Line one\nLine two",
        "font_id": "default",
        "font_size": 12,
        "color": "#ff0000",
        "outline_width": 1,
        "outline_color": "#000000",
        "rotation": 15,
        "align": "center",
        "balloon": True,
        "opacity": 255,
        "x": 0.5,
        "y": 0.5,
    }
    source = png(color=(0, 128, 0, 255), size=(128, 96))
    result = apply_image_tool(source, snapshot("watermark_text", parameters=params))
    assert (result.width, result.height) == (128, 96)
    with Image.open(BytesIO(result.content)) as image:
        colors = {pixel[:3] for pixel in image.convert("RGBA").getdata()}
    assert (255, 255, 255) in colors  # balloon body
    assert any(red > 200 and green < 80 and blue < 80 for red, green, blue in colors)


@pytest.mark.parametrize(
    "params",
    [
        {"text": "x", "font_id": "no-such-font"},
        {"text": "x", "color": "red"},
        {"text": "x", "outline_width": 64},
        {"text": "x", "rotation": 720},
        {"text": "x", "align": "justify"},
        {"text": "x", "tile": True, "balloon": True},
    ],
)
def test_text_overlay_rejects_invalid_parameters(params):
    with pytest.raises(ValueError):
        snapshot("watermark_text", parameters=params)


def test_image_overlay_rotation_and_opacity_keep_source_size():
    overlay = png(color=(0, 0, 255, 255), size=(16, 16))
    result = apply_image_tool(
        png(size=(64, 64)),
        snapshot(
            "watermark_image",
            overlay_asset_id="ast_overlay1234",
            overlay_checksum="b" * 64,
            parameters={"scale": 0.5, "rotation": 45, "opacity": 128, "x": 1, "y": 1},
        ),
        overlay_bytes=overlay,
    )
    assert (result.width, result.height) == (64, 64)
    with Image.open(BytesIO(result.content)) as image:
        rgba = image.convert("RGBA")
        assert rgba.getpixel((0, 0))[:3] == (255, 0, 0)
        blended = rgba.getpixel((50, 50))
        assert blended[0] < 255 and blended[2] > 0


def test_fonts_expose_ids_but_never_paths():
    fonts = font_capabilities()
    assert fonts[0]["font_id"] == "default" and fonts[0]["available"] is True
    for row in fonts:
        assert set(row) == {"font_id", "label", "available", "japanese"}
        assert ":\\" not in row["label"] and ".tt" not in row["label"].lower()


def test_operator_profile_requires_existing_weights_and_is_never_substituted(tmp_path):
    weights = tmp_path / "weights.pth"
    raw = json.dumps({
        "profiles": [{
            "profile_id": "ai_upscale_test",
            "operation": "upscale",
            "label": "Test AI upscaler",
            "command": ["python"],
            "required_paths": [str(weights)],
        }]
    })
    profile = resolve_profile("upscale", "ai_upscale_test", raw)
    assert profile is not None and profile.available is False and profile.verification == "unavailable"
    capabilities = image_tool_capabilities(raw)
    public = next(row for row in capabilities["operations"]["upscale"] if row["profile_id"] == "ai_upscale_test")
    assert public["available"] is False
    assert "command" not in public and "required_paths" not in public
    assert str(tmp_path) not in json.dumps(capabilities)

    from generation_studio.image_tools_advanced import apply_advanced_image_tool

    with pytest.raises(ValueError, match="unavailable"):
        apply_advanced_image_tool(png(), "upscale", {"profile_id": "ai_upscale_test", "scale": 2}, operator_profiles_json=raw)


def test_operator_profiles_load_from_runtime_file(monkeypatch, tmp_path):
    path = tmp_path / "profiles.json"
    path.write_text(json.dumps({"profiles": [{
        "profile_id": "file_profile",
        "operation": "background_remove",
        "label": "File profile",
        "command": [str(tmp_path / "missing.exe")],
    }]}), encoding="utf-8")
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_TOOL_PROFILES_FILE", str(path))
    rows = image_tool_capabilities()["operations"]["background_remove"]
    assert [(row["profile_id"], row["available"]) for row in rows] == [("solid_color", True), ("file_profile", False)]
    assert image_tool_runtime.resolve_profile("background_remove", "file_profile").available is False


def test_builtin_profiles_are_labelled_non_ai():
    for rows in image_tool_capabilities()["operations"].values():
        for row in rows:
            assert row["builtin"] is True
            assert row["verification"] == "builtin"
            assert "non-AI" in row["label"]


def test_background_remove_alpha_and_upscale_dimensions():
    source = Image.new("RGBA", (20, 10), (255, 255, 255, 255))
    source.paste((200, 30, 30, 255), (6, 2, 14, 8))
    payload = BytesIO()
    source.save(payload, format="PNG")
    removed = apply_image_tool(payload.getvalue(), snapshot("background_remove", parameters={"feather": 0}))
    with Image.open(BytesIO(removed.content)) as image:
        rgba = image.convert("RGBA")
        assert rgba.getpixel((0, 0))[3] == 0
        assert rgba.getpixel((10, 5))[3] == 255
    upscaled = apply_image_tool(payload.getvalue(), snapshot("upscale", parameters={"scale": 3}))
    assert (upscaled.width, upscaled.height) == (60, 30)


def test_preview_is_bounded_and_refuses_external_profiles():
    source = png(size=(2048, 1024))
    preview = render_image_tool_preview(source, snapshot("adjust", parameters={"brightness": 1.5}), max_edge=512)
    assert preview.mime_type == "image/png"
    assert (preview.width, preview.height) == (2048, 1024)
    with Image.open(BytesIO(preview.content)) as image:
        assert image.size == (512, 256)
    with pytest.raises(ValueError):
        render_image_tool_preview(png(size=(64, 64)), snapshot("adjust"), max_pixels=1000)
