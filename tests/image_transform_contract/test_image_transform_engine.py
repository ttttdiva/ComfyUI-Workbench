from __future__ import annotations

import hashlib
import io
import json

from generation_studio.image_transform import (
    ImageTransformMetadataPolicy,
    ImageTransformOutputFormat,
    ImageTransformSpec,
    transform_image_bytes,
)
from PIL import Image, PngImagePlugin
from PIL.ExifTags import IFD as ExifIFD
from PIL.ExifTags import Base as ExifBase


def png_bytes(
    *,
    mode: str = "RGBA",
    size: tuple[int, int] = (64, 48),
    text: dict[str, str] | None = None,
) -> bytes:
    image = Image.new(mode, size, (255, 0, 0, 128) if mode == "RGBA" else (255, 0, 0))
    pnginfo = None
    if text:
        pnginfo = PngImagePlugin.PngInfo()
        for key, value in text.items():
            pnginfo.add_text(key, value)
    output = io.BytesIO()
    image.save(output, format="PNG", pnginfo=pnginfo)
    return output.getvalue()


def transform(source: bytes, spec: ImageTransformSpec):
    return transform_image_bytes(
        source,
        expected_mime_type="image/png",
        source_checksum=hashlib.sha256(source).hexdigest(),
        source_label="source.png",
        spec=spec,
    )


def decode_user_comment(raw: bytes) -> str:
    assert len(raw) >= 8
    prefix, payload = raw[:8], raw[8:]
    if prefix == b"ASCII\x00\x00\x00":
        return payload.rstrip(b"\x00").decode("ascii")
    assert prefix == b"UNICODE\x00"
    return payload.rstrip(b"\x00").decode("utf-16-be")


def test_comfy_png_metadata_is_reencoded_to_webp_exif() -> None:
    prompt = json.dumps({"6": {"class_type": "KSampler"}}, separators=(",", ":"))
    workflow = json.dumps({"nodes": [{"id": 6}]}, separators=(",", ":"))
    source = png_bytes(text={"prompt": prompt, "workflow": workflow})

    result = transform(
        source,
        ImageTransformSpec(
            output_format=ImageTransformOutputFormat.WEBP,
            webp_lossless=True,
            quality=100,
        ),
    )

    assert result.mime_type == "image/webp"
    assert "comfyui" in result.detected_metadata
    assert "comfyui" in result.embedded_metadata
    with Image.open(io.BytesIO(result.payload)) as converted:
        exif = converted.getexif()
        assert exif[0x0110] == f"prompt:{prompt}"
        assert exif[0x010F] == f"workflow:{workflow}"


def test_a1111_parameters_are_reencoded_to_jpeg_user_comment() -> None:
    parameters = "portrait, test\nNegative prompt: blur\nSteps: 20, Seed: 1"
    source = png_bytes(mode="RGB", text={"parameters": parameters})

    result = transform(
        source,
        ImageTransformSpec(
            output_format=ImageTransformOutputFormat.JPEG,
            quality=92,
        ),
    )

    assert "automatic1111" in result.detected_metadata
    assert "automatic1111" in result.embedded_metadata
    with Image.open(io.BytesIO(result.payload)) as converted:
        exif_ifd = converted.getexif().get_ifd(ExifIFD.Exif)
        raw = exif_ifd[ExifBase.UserComment]
        assert isinstance(raw, bytes)
        assert decode_user_comment(raw) == parameters


def test_novelai_png_text_is_reencoded_to_webp_exif() -> None:
    comment = json.dumps(
        {
            "prompt": "1girl",
            "steps": 28,
            "sampler": "k_euler",
            "signed_hash": "ZmFrZQ==",
        },
        separators=(",", ":"),
    )
    source = png_bytes(
        text={
            "Description": "1girl",
            "Source": "NovelAI",
            "Comment": comment,
        }
    )

    result = transform(
        source,
        ImageTransformSpec(
            output_format=ImageTransformOutputFormat.WEBP,
            webp_lossless=True,
            quality=100,
        ),
    )

    assert "novelai" in result.detected_metadata
    assert "novelai" in result.embedded_metadata
    with Image.open(io.BytesIO(result.payload)) as converted:
        exif = converted.getexif()
        assert exif[ExifBase.ImageDescription] == "1girl"
        assert exif[ExifBase.Software] == "NovelAI"
        raw = exif.get_ifd(ExifIFD.Exif)[ExifBase.UserComment]
        assert isinstance(raw, bytes)
        parsed = json.loads(decode_user_comment(raw))
        assert parsed["prompt"] == "1girl"
        assert parsed["signed_hash"] == "ZmFrZQ=="


def test_novelai_fields_without_webp_exif_slot_are_kept_in_sidecar() -> None:
    # Real NovelAI V4/V5 PNGs carry Software and Source together plus
    # Generation_time; WebP EXIF has only one Software tag for them.
    comment = json.dumps(
        {"prompt": "1girl", "steps": 28, "signed_hash": "ZmFrZQ=="},
        separators=(",", ":"),
    )
    text = {
        "Title": "AI generated image",
        "Description": "1girl",
        "Software": "NovelAI",
        "Source": "NovelAI Diffusion V5 0ADF9AB7",
        "Generation_time": "3.1",
        "Comment": comment,
    }
    source = png_bytes(text=text)

    result = transform(
        source,
        ImageTransformSpec(
            output_format=ImageTransformOutputFormat.WEBP,
            webp_lossless=True,
            quality=100,
        ),
    )

    assert "novelai" in result.embedded_metadata
    with Image.open(io.BytesIO(result.payload)) as converted:
        exif = converted.getexif()
        assert exif[ExifBase.Software] == "NovelAI Diffusion V5 0ADF9AB7"
        assert exif[ExifBase.DocumentName] == "AI generated image"
    assert len(result.sidecars) == 1
    sidecar = json.loads(result.sidecars[0].payload)
    assert sidecar["metadata"]["novelai"] == text
    assert any(
        "without a WebP EXIF slot" in warning and "Generation_time" in warning and "Software" in warning
        for warning in result.warnings
    )
    assert not any("NovelAI signed metadata" in warning for warning in result.warnings)


def test_jpeg_embeds_complete_comfy_and_novelai_metadata_without_sidecar() -> None:
    comment = json.dumps(
        {"prompt": "1girl", "steps": 28, "signed_hash": "ZmFrZQ=="},
        separators=(",", ":"),
    )
    source = png_bytes(
        text={
            "prompt": json.dumps({"1": {"class_type": "SaveImage"}}),
            "workflow": json.dumps({"nodes": []}),
            "Description": "1girl",
            "Source": "NovelAI",
            "Comment": comment,
        }
    )

    result = transform(
        source,
        ImageTransformSpec(output_format=ImageTransformOutputFormat.JPEG),
    )

    assert not result.sidecars
    assert "comfyui" in result.embedded_metadata
    assert "novelai" in result.embedded_metadata
    with Image.open(io.BytesIO(result.payload)) as converted:
        assert converted.getexif()[ExifBase.Model].startswith("prompt:")
        assert converted.getexif()[ExifBase.Make].startswith("workflow:")
    assert any("NovelAI signed metadata" in warning for warning in result.warnings)


def test_alpha_is_composited_and_resize_is_applied_for_jpeg() -> None:
    source = png_bytes(mode="RGBA", size=(80, 60))

    result = transform(
        source,
        ImageTransformSpec(
            output_format=ImageTransformOutputFormat.JPEG,
            resize_percent=50,
            jpeg_background="#ffffff",
            metadata_policy=ImageTransformMetadataPolicy.DROP,
        ),
    )

    assert (result.width, result.height) == (40, 30)
    with Image.open(io.BytesIO(result.payload)) as converted:
        assert converted.mode == "RGB"
        assert converted.size == (40, 30)
