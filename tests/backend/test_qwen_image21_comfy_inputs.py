"""Qwen-Image-2.1 Comfy reference-input facts regression.

Pure parts only: in-memory fixtures, no real images, models, GPU, database,
or network.
"""

from __future__ import annotations

import io
import struct
import zlib
from dataclasses import FrozenInstanceError

import pytest
from generation_studio.qwen_image21_comfy_inputs import (
    QwenImage21ComfyInputError,
    QwenImage21ComfyReference,
    inspect_qwen_image21_reference,
)
from PIL import Image


def _image_bytes(
    *,
    width: int = 640,
    height: int = 480,
    format: str = "PNG",
    orientation: int | None = None,
    description: str | None = None,
    frames: int = 1,
) -> bytes:
    buffer = io.BytesIO()
    image = Image.new("RGB", (width, height), "red")
    save_kwargs: dict[str, object] = {}
    if orientation is not None or description is not None:
        exif = Image.Exif()
        if orientation is not None:
            exif[274] = orientation
        if description is not None:
            exif[270] = description
        save_kwargs["exif"] = exif
    if frames > 1:
        extra = Image.new("RGB", (width, height), "blue")
        save_kwargs["save_all"] = True
        save_kwargs["append_images"] = [extra]
        save_kwargs["duration"] = 100
        save_kwargs["loop"] = 0
    image.save(buffer, format, **save_kwargs)
    return buffer.getvalue()


def _zero_width_png_bytes() -> bytes:
    png = bytearray(_image_bytes(width=16, height=16))
    png[16:20] = struct.pack(">I", 0)
    png[29:33] = struct.pack(">I", zlib.crc32(bytes(png[12:29])) & 0xFFFFFFFF)
    return bytes(png)


def test_png_reports_stored_dimensions() -> None:
    reference = inspect_qwen_image21_reference(_image_bytes(), mime_type="image/png")
    assert reference == QwenImage21ComfyReference(width=640, height=480, mime_type="image/png")


def test_webp_reports_stored_dimensions() -> None:
    reference = inspect_qwen_image21_reference(_image_bytes(format="WEBP"), mime_type="image/webp")
    assert (reference.width, reference.height) == (640, 480)


def test_mime_type_is_normalized() -> None:
    reference = inspect_qwen_image21_reference(
        _image_bytes(format="JPEG"), mime_type="Image/JPEG; charset=binary"
    )
    assert reference.mime_type == "image/jpeg"
    assert (reference.width, reference.height) == (640, 480)


@pytest.mark.parametrize("orientation", [1, 3])
def test_jpeg_keeps_dimensions_for_orientations_1_and_3(orientation: int) -> None:
    reference = inspect_qwen_image21_reference(
        _image_bytes(format="JPEG", orientation=orientation), mime_type="image/jpeg"
    )
    assert (reference.width, reference.height) == (640, 480)


@pytest.mark.parametrize("orientation", [5, 6, 7, 8])
def test_jpeg_swaps_dimensions_for_transposing_orientations(orientation: int) -> None:
    reference = inspect_qwen_image21_reference(
        _image_bytes(format="JPEG", orientation=orientation), mime_type="image/jpeg"
    )
    assert (reference.width, reference.height) == (480, 640)


def test_empty_bytes_are_rejected() -> None:
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(b"", mime_type="image/png")
    assert excinfo.value.code == "empty_input"


def test_unreadable_bytes_are_rejected_without_content() -> None:
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(b"not-an-image", mime_type="image/png")
    assert excinfo.value.code == "invalid_image"
    assert "not-an-image" not in str(excinfo.value)


def test_truncated_bytes_are_rejected() -> None:
    data = _image_bytes()[:100]
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(data, mime_type="image/png")
    assert excinfo.value.code == "invalid_image"


def test_zero_dimension_png_is_rejected() -> None:
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(_zero_width_png_bytes(), mime_type="image/png")
    assert excinfo.value.code == "invalid_image"


def test_mime_mismatch_is_rejected() -> None:
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(_image_bytes(), mime_type="image/jpeg")
    assert excinfo.value.code == "mime_mismatch"


def test_error_message_contains_no_exif_text() -> None:
    marker = "marker-exif-text-82330925"
    data = _image_bytes(format="JPEG", description=marker)
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(data, mime_type="image/png")
    assert excinfo.value.code == "mime_mismatch"
    assert marker not in str(excinfo.value)


@pytest.mark.parametrize("mime_type", ["image/gif", "image/bmp", "text/plain", ""])
def test_unsupported_mime_type_is_rejected(mime_type: str) -> None:
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(_image_bytes(), mime_type=mime_type)
    assert excinfo.value.code == "unsupported_mime_type"


def test_animated_webp_is_rejected_as_multi_frame() -> None:
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(
            _image_bytes(format="WEBP", frames=2), mime_type="image/webp"
        )
    assert excinfo.value.code == "multi_frame"


def test_decompression_bomb_warning_is_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 200_000)
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(_image_bytes(format="JPEG"), mime_type="image/jpeg")
    assert excinfo.value.code == "decompression_bomb"


def test_decompression_bomb_error_is_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1_000)
    with pytest.raises(QwenImage21ComfyInputError) as excinfo:
        inspect_qwen_image21_reference(_image_bytes(format="JPEG"), mime_type="image/jpeg")
    assert excinfo.value.code == "decompression_bomb"


def test_input_bytes_are_not_mutated() -> None:
    data = _image_bytes(format="JPEG", orientation=6)
    snapshot = bytes(data)
    inspect_qwen_image21_reference(data, mime_type="image/jpeg")
    assert data == snapshot


def test_reference_is_frozen() -> None:
    reference = inspect_qwen_image21_reference(_image_bytes(), mime_type="image/png")
    with pytest.raises(FrozenInstanceError):
        reference.width = 1


def test_error_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        inspect_qwen_image21_reference(b"", mime_type="image/png")
