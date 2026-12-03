from __future__ import annotations

import hashlib
from io import BytesIO

import pytest
from generation_studio.generated_image_save import (
    GeneratedImageSaveError,
    build_generation_studio_projection,
    capture_image_metadata,
    save_generated_image,
)
from generation_studio.image_metadata import extract_image_metadata
from generation_studio.image_save_settings import ImageSaveSettings
from generation_studio.image_tools import inspect_image_metadata
from PIL import Image, PngImagePlugin
from pydantic import ValidationError

from apps.api.main import _provider_image_settings, _safe_image_postprocess_snapshot


def _png_fixture() -> bytes:
    image = Image.new("RGBA", (3, 2), (255, 0, 0, 128))
    info = PngImagePlugin.PngInfo()
    workflow = '{"1":{"class_type":"KSampler","inputs":{"seed":7}}}'
    info.add_text("prompt", workflow)
    info.add_text("workflow", workflow)
    output = BytesIO()
    image.save(output, format="PNG", pnginfo=info, icc_profile=b"icc-fixture")
    return output.getvalue()


def test_image_save_contract_is_strict_and_extra_forbidden() -> None:
    assert ImageSaveSettings(format="jpeg").model_dump(mode="json") == {
        "format": "jpeg",
        "quality": 90,
        "jpeg_background": "#ffffff",
    }
    for quality in (True, 0, 101, 90.0):
        with pytest.raises(ValidationError):
            ImageSaveSettings(format="jpeg", quality=quality)
    with pytest.raises(ValidationError):
        ImageSaveSettings.model_validate({"format": "jpeg", "unexpected": True})


def test_jpeg_roundtrip_preserves_studio_projection_alpha_icc_and_workflow() -> None:
    source = _png_fixture()
    metadata = capture_image_metadata(source)
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "jpeg", "quality": 90, "jpeg_background": "#ffffff"},
        source_metadata=metadata,
        studio_projection={
            "prompt": "draft prompt",
            "actual_prompt": "resolved prompt",
            "negative_prompt": "draft negative",
            "seed": 13,
            "loras": [{"adapter_id": "wad_fixture123456", "strength": 0.7}],
        },
    )
    assert result.mime_type == "image/jpeg"
    assert result.width == 3
    assert result.height == 2
    with Image.open(BytesIO(result.content)) as opened:
        assert opened.format == "JPEG"
        assert opened.info.get("icc_profile") == b"icc-fixture"
        restored = extract_image_metadata(opened)
    assert restored.studio["prompt"] == "draft prompt"
    assert restored.studio["actual_prompt"] == "resolved prompt"
    assert restored.studio["seed"] == 13
    assert restored.comfy["workflow"]


def test_flux3_nested_receipt_roundtrips_through_jpeg_metadata_reader() -> None:
    source = _png_fixture()
    result = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "jpeg", "quality": 88, "jpeg_background": "#ffffff"},
        source_metadata=capture_image_metadata(source),
        studio_projection={
            "prompt": "a secret garden with a cookie on a table and signature hairstyle",
            "seed": 730420,
            "steps": 16,
            "cfg": 1.0,
            "width": 2048,
            "height": 1152,
            "workflow": {"workflow_key": "builtin_flux3_klein", "workflow_version_id": "wfv_flux3_roundtrip_12345678"},
            "flux3_klein": {
                "original_prompt": "a secret garden with a cookie on a table and signature hairstyle",
                "expanded_prompt": "A studio photograph of a secret garden with a cookie on a table and a signature hairstyle",
                "prompt_upsampling_enabled": True,
                "prompt_upsampler_model": "qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",
                "face_refine_enabled": False,
                "hand_refine_enabled": True,
                "seed": 730420,
                "steps": 16,
                "cfg": 1.0,
                "width": 2048,
                "height": 1152,
                "workflow_key": "builtin_flux3_klein",
                "workflow_version_id": "wfv_flux3_roundtrip_12345678",
            },
        },
    )
    inspected = inspect_image_metadata(result.content)
    studio = inspected["studio"]
    assert studio["original_prompt"] == "a secret garden with a cookie on a table and signature hairstyle"
    assert studio["expanded_prompt"] == "A studio photograph of a secret garden with a cookie on a table and a signature hairstyle"
    assert studio["prompt_upsampling_enabled"] is True
    assert studio["prompt_upsampler_model"].endswith("_w4a8.safetensors")
    assert studio["face_refine_enabled"] is False
    assert studio["hand_refine_enabled"] is True
    assert studio["seed"] == 730420
    assert studio["steps"] == 16
    assert studio["cfg"] == 1.0
    assert studio["width"] == 2048
    assert studio["height"] == 1152
    assert studio["workflow_key"] == "builtin_flux3_klein"
    assert studio["workflow_version_id"] == "wfv_flux3_roundtrip_12345678"
    assert studio["history_projection"] is True


def test_secret_workflow_fails_closed_before_jpeg_publish() -> None:
    image = Image.new("RGB", (2, 2), (20, 30, 40))
    info = PngImagePlugin.PngInfo()
    info.add_text("workflow", '{"1":{"inputs":{"api_key":"secret"}}}')
    source = BytesIO()
    image.save(source, format="PNG", pnginfo=info)
    with pytest.raises(GeneratedImageSaveError) as error:
        save_generated_image(
            source.getvalue(),
            mime_type="image/png",
            settings={"format": "jpeg"},
        )
    assert error.value.code == "image_save_failed"


def test_oversized_workflow_warning_fails_closed_before_jpeg_publish() -> None:
    image = Image.new("RGB", (1, 1), (20, 30, 40))
    info = PngImagePlugin.PngInfo()
    oversized = '{"1":{"inputs":{"text":"' + ("a" * (2 * 1024 * 1024)) + '"}}}'
    info.add_text("workflow", oversized)
    source = BytesIO()
    image.save(source, format="PNG", pnginfo=info)
    with pytest.raises(GeneratedImageSaveError) as error:
        save_generated_image(
            source.getvalue(),
            mime_type="image/png",
            settings={"format": "jpeg"},
        )
    assert error.value.code == "image_save_failed"


def test_explicit_png_keeps_alpha_and_orientation_is_applied_once() -> None:
    image = Image.new("RGBA", (2, 1), (0, 255, 0, 100))
    output = BytesIO()
    image.save(output, format="PNG")
    result = save_generated_image(
        output.getvalue(),
        mime_type="image/png",
        settings={"format": "png"},
        source_metadata=capture_image_metadata(output.getvalue()),
    )
    with Image.open(BytesIO(result.content)) as restored:
        assert restored.mode == "RGBA"
        assert restored.getpixel((0, 0))[3] == 100

    oriented = Image.new("RGB", (2, 1), (0, 0, 255))
    exif = Image.Exif()
    exif[274] = 6
    source = BytesIO()
    oriented.save(source, format="JPEG", exif=exif.tobytes())
    rotated = save_generated_image(
        source.getvalue(),
        mime_type="image/jpeg",
        settings={"format": "jpeg"},
        source_metadata=capture_image_metadata(source.getvalue()),
    )
    assert (rotated.width, rotated.height) == (1, 2)
    with Image.open(BytesIO(rotated.content)) as restored:
        assert restored.getexif().get(274, 1) == 1


def test_generation_projection_uses_provider_seed_and_history_shapes() -> None:
    projection = build_generation_studio_projection(
        {
            "prompt": "resolved prompt",
            "negative_prompt": "resolved negative",
            "seed": 7,
            "image_save": {"format": "jpeg", "quality": 88},
            "recommendation_resolution": {
                "resolved": True,
                "draft_positive_prompt": "draft prompt",
                "draft_negative_prompt": "draft negative",
            },
            "recommendation_switches": {
                "model": {"settings_enabled": True},
                "loras": {"wad_fixture123456": {"prompt_enabled": False}},
            },
            "image_selection": {
                "image_model_selection_id": "ims_fixture123456",
                "lora_selections": [{"adapter_id": "wad_fixture123456", "strength": 0.7}],
                "settings": {"steps": 24, "sampler_name": "euler"},
            },
            "workflow_definition_id": "wfd_fixture123456",
            "workflow_version_id": "wfv_fixture123456",
        },
        generation_facts={"actual_seed": 42, "seed_provenance": "provider_reported"},
    )
    assert projection["prompt"] == "draft prompt"
    assert projection["actual_prompt"] == "resolved prompt"
    assert projection["negative_prompt"] == "draft negative"
    assert projection["seed"] == 42
    assert projection["loras"] == [{"adapter_id": "wad_fixture123456", "strength": 0.7}]
    assert projection["image_save"] == {"format": "jpeg", "quality": 88, "jpeg_background": "#ffffff"}
    assert projection["workflow"] == {
        "workflow_definition_id": "wfd_fixture123456",
        "workflow_version_id": "wfv_fixture123456",
    }


def test_creation_prompt_pin_save_setting_never_enters_provider_controls() -> None:
    provider = _provider_image_settings(
        {"steps": 28, "image_save": {"format": "jpeg"}},
        {"image_save": {"format": "png"}, "sampler": "euler"},
    )
    assert provider == {"steps": 28, "sampler": "euler"}


def test_projection_preserves_empty_drafts_and_manifest_setting_precedence() -> None:
    projection = build_generation_studio_projection(
        {
            "prompt": "resolved overlay",
            "negative_prompt": "",
            "generation_settings": {"steps": 8, "sampler": "client"},
            "recommendation_resolution": {
                "resolved": True,
                "draft_positive_prompt": "",
                "draft_negative_prompt": "",
            },
            "image_selection": {"settings": {"steps": 12, "sampler": "selection"}},
        },
        manifest={
            "prompt": "resolved overlay",
            "image_selection": {"settings": {"steps": 24, "sampler": "manifest"}},
        },
    )
    assert projection["prompt"] == ""
    assert projection["negative_prompt"] == ""
    assert projection["actual_prompt"] == "resolved overlay"
    assert projection["steps"] == 24
    assert projection["sampler"] == "manifest"


@pytest.mark.parametrize("status", ("disabled", "no_mask", "applied"))
def test_history_postprocess_prefers_final_jpeg_checksum(status: str) -> None:
    source = _png_fixture()
    final = save_generated_image(
        source,
        mime_type="image/png",
        settings={"format": "jpeg", "quality": 84},
    )
    source_checksum = hashlib.sha256(source).hexdigest()
    snapshot = _safe_image_postprocess_snapshot(
        {
            "image_postprocess": {
                "operation": "auto_mosaic",
                "status": status,
                "source_checksum": source_checksum,
                "output_checksum": source_checksum,
                "step_order": ["generate", "auto_mosaic"],
            },
            "image_save": dict(final.provenance["image_save"]),
        }
    )
    assert snapshot is not None
    assert snapshot.output_checksum == final.output_checksum
    assert snapshot.source_checksum == source_checksum


def test_comfy_is_changed_fingerprint_with_local_path_is_stripped_not_rejected() -> None:
    """Kaloscope の encoder loader は is_changed にモデルの絶対パスを入れる。保存は通し、パスは残さない。"""

    graph = {
        "5": {
            "class_type": "KaloscopeStyleEncoderLoader",
            "inputs": {"model_folder": "artist-v1", "device": "auto"},
            "is_changed": [["auto", ["D:\models\kaloscope\artist-v1\encoder.safetensors", 1, 2]]],
        },
        "6": {"class_type": "SaveImage", "inputs": {"filename_prefix": "codex_validation/x", "images": ["5", 0]}},
    }
    image = Image.new("RGB", (4, 4), (10, 20, 30))
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", __import__("json").dumps(graph))
    output = BytesIO()
    image.save(output, format="PNG", pnginfo=info)
    for fmt in ("png", "webp", "jpeg"):
        result = save_generated_image(output.getvalue(), mime_type="image/png", settings={"format": fmt})
        raw = bytes(result.content)
        assert b"is_changed" not in raw and b"D:\\" not in raw
        if fmt == "png":
            kept = __import__("json").loads(Image.open(BytesIO(raw)).info["prompt"])
            assert kept["5"]["inputs"] == graph["5"]["inputs"]
            assert "is_changed" not in kept["5"]
