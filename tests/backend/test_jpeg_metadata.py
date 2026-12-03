from __future__ import annotations

import hashlib
import io
import json
from dataclasses import replace

from generation_studio.image_metadata import (
    embed_jpeg_metadata,
    extract_image_metadata,
    plan_metadata_write,
)
from generation_studio.image_tools import inspect_image_metadata
from PIL import Image, PngImagePlugin


def _source_png(*, workflow: str, parameters: str | None = None) -> bytes:
    image = Image.new("RGB", (32, 24), (40, 80, 120))
    info = PngImagePlugin.PngInfo()
    info.add_text("prompt", json.dumps({"1": {"class_type": "KSampler"}}, separators=(",", ":")))
    info.add_text("workflow", workflow)
    if parameters is not None:
        info.add_text("parameters", parameters)
    output = io.BytesIO()
    image.save(output, format="PNG", pnginfo=info)
    return output.getvalue()


def _jpeg_base(source: bytes) -> bytes:
    with Image.open(io.BytesIO(source)) as opened:
        output = io.BytesIO()
        opened.save(output, format="JPEG", quality=92)
    return output.getvalue()


def test_jpeg_common_codec_roundtrips_provider_and_studio_projection() -> None:
    source = _source_png(
        workflow=json.dumps({"nodes": [{"id": 1, "class_type": "KSampler"}]}),
        parameters="元prompt\nNegative prompt: lowres\nSteps: 20, Seed: 42",
    )
    with Image.open(io.BytesIO(source)) as opened:
        bundle = replace(
            extract_image_metadata(opened),
            studio={
                "prompt": "canonical studio prompt",
                "negative_prompt": "",
                "actual_seed": 42,
                "seed_provenance": "provider_reported",
                "model_selection_id": "ims_fixture_12345678",
                "lora_ids": ["wad_fixture_12345678"],
            },
        )

    encoded = embed_jpeg_metadata(
        _jpeg_base(source),
        bundle,
        source_checksum=hashlib.sha256(source).hexdigest(),
    )

    with Image.open(io.BytesIO(encoded)) as opened:
        restored = extract_image_metadata(opened)
        assert restored.comfy["workflow"] == bundle.comfy["workflow"]
        assert restored.a1111_parameters == bundle.a1111_parameters
        assert restored.studio == bundle.studio
    inspected = inspect_image_metadata(encoded)
    assert inspected["has_comfy_workflow"] is True
    assert "workflow" not in inspected
    assert inspected["prompt"] == "canonical studio prompt"
    assert inspected["negative_prompt"] == ""
    assert inspected["actual_seed"] == 42
    assert inspected["model_selection_id"] == "ims_fixture_12345678"


def test_jpeg_extended_xmp_roundtrips_workflow_over_app1_limit() -> None:
    workflow = json.dumps({"nodes": [{"id": 1, "data": "x" * 70_000}]}, separators=(",", ":"))
    source = _source_png(workflow=workflow)
    with Image.open(io.BytesIO(source)) as opened:
        bundle = extract_image_metadata(opened)

    encoded = embed_jpeg_metadata(
        _jpeg_base(source),
        bundle,
        source_checksum=hashlib.sha256(source).hexdigest(),
    )

    with Image.open(io.BytesIO(encoded)) as opened:
        restored = extract_image_metadata(opened)
    assert restored.comfy["workflow"] == workflow


def test_jpeg_codec_removes_secret_workflow_values_and_keeps_icc() -> None:
    source = _source_png(
        workflow=json.dumps(
            {"nodes": [{"widgets_values": ["C:/secret/models/private.safetensors"]}]},
            separators=(",", ":"),
        )
    )
    with Image.open(io.BytesIO(source)) as opened:
        bundle = extract_image_metadata(opened)
    encoded = embed_jpeg_metadata(
        _jpeg_base(source),
        bundle,
        source_checksum=hashlib.sha256(source).hexdigest(),
    )
    assert b"private.safetensors" not in encoded
    with Image.open(io.BytesIO(encoded)) as opened:
        assert "workflow" not in extract_image_metadata(opened).comfy

    image = Image.new("RGB", (8, 8), (10, 20, 30))
    source_with_icc = io.BytesIO()
    image.save(source_with_icc, format="JPEG", icc_profile=b"ICC_PROFILE_DATA")
    with Image.open(io.BytesIO(source_with_icc.getvalue())) as opened:
        icc_bundle = extract_image_metadata(opened)
    encoded_with_icc = embed_jpeg_metadata(
        source_with_icc.getvalue(),
        icc_bundle,
        source_checksum=hashlib.sha256(source_with_icc.getvalue()).hexdigest(),
    )
    with Image.open(io.BytesIO(encoded_with_icc)) as opened:
        assert opened.info["icc_profile"] == b"ICC_PROFILE_DATA"


def test_utf16_exif_user_comment_is_not_reembedded_for_any_target() -> None:
    image = Image.new("RGB", (8, 8), (10, 20, 30))
    exif = image.getexif()
    exif.get_ifd(0x8769)[0x9286] = b"UNICODE\x00" + "Bearer secret-token".encode("utf-16-be")
    source = io.BytesIO()
    image.save(source, format="JPEG", exif=exif.tobytes())
    with Image.open(io.BytesIO(source.getvalue())) as opened:
        bundle = extract_image_metadata(opened)
    assert bundle.exif_bytes is None
    forced = replace(bundle, exif_bytes=exif.tobytes())
    for target in ("png", "webp", "jpeg"):
        plan = plan_metadata_write(
            forced,
            target=target,
            source_checksum=hashlib.sha256(source.getvalue()).hexdigest(),
            preserve=True,
        )
        assert plan.exif_bytes is None
    encoded = embed_jpeg_metadata(
        _jpeg_base(source.getvalue()),
        forced,
        source_checksum=hashlib.sha256(source.getvalue()).hexdigest(),
    )
    assert b"secret-token" not in encoded
