"""Pure reference-image facts for Qwen-Image-2.1 ComfyUI edits.

``inspect_qwen_image21_reference`` reads only the width, height, and MIME
type of one in-memory reference image, expressed the way Comfy's LoadImage
sees it: EXIF Orientation 5/6/7/8 swaps the stored width and height, exactly
like ``ImageOps.exif_transpose``.

This module is deliberately small and side-effect free:

* It reads only header facts (format, frame count, size, EXIF Orientation)
  plus a ``verify()`` integrity pass.  It never transforms, re-encodes, or
  saves the image, and never mutates the input bytes.
* It returns no EXIF values and no image content, and its error messages
  never contain image content, EXIF text, or a path.
* It adds no new byte or pixel limit; the caller's existing CAS upload limit
  still bounds what reaches this helper.
* It does not touch models, profiles, graphs, CAS, the database, HTTP,
  Comfy, or the GPU, and it performs no API or worker wiring.
"""

from __future__ import annotations

import io
import struct
import warnings
from dataclasses import dataclass

from PIL import Image

__all__ = [
    "QwenImage21ComfyInputError",
    "QwenImage21ComfyReference",
    "inspect_qwen_image21_reference",
]

_EXIF_ORIENTATION_TAG = 274
_SWAP_ORIENTATIONS = frozenset({5, 6, 7, 8})

_SUPPORTED_MIME_TYPES = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/webp": "WEBP",
}


class QwenImage21ComfyInputError(ValueError):
    """Typed fail-closed error for an unusable Qwen reference image."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class QwenImage21ComfyReference:
    """Display dimensions of one reference image, as Comfy LoadImage sees them.

    Only the facts an edit run needs to freeze before the worker starts:
    the EXIF-transposed width and height, and the normalized MIME type.
    """

    width: int
    height: int
    mime_type: str


def _normalize_mime_type(mime_type: str) -> str:
    if not isinstance(mime_type, str):
        raise QwenImage21ComfyInputError(
            "reference mime type is not a string",
            code="unsupported_mime_type",
        )
    return mime_type.split(";", 1)[0].strip().lower()


def _exif_orientation(image: Image.Image) -> int | None:
    """Return the EXIF Orientation value, or ``None`` when it cannot be read.

    Unreadable EXIF leaves the dimensions unchanged, matching
    ``ImageOps.exif_transpose``, which returns the image unchanged when its
    EXIF cannot be read.
    """

    try:
        exif = image.getexif()
    except (OSError, SyntaxError, ValueError, struct.error):
        return None
    orientation = exif.get(_EXIF_ORIENTATION_TAG)
    return orientation if isinstance(orientation, int) else None


def inspect_qwen_image21_reference(data: bytes, *, mime_type: str) -> QwenImage21ComfyReference:
    """Return the display facts of one single-frame reference image.

    ``data`` is the exact uploaded bytes; it is never mutated.  ``mime_type``
    is the declared type, lowercased with parameters stripped, and must agree
    with the format Pillow actually finds in ``data``.
    """

    normalized_mime_type = _normalize_mime_type(mime_type)
    expected_format = _SUPPORTED_MIME_TYPES.get(normalized_mime_type)
    if expected_format is None:
        raise QwenImage21ComfyInputError(
            "unsupported reference mime type",
            code="unsupported_mime_type",
        )
    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise QwenImage21ComfyInputError(
            "reference image bytes are empty",
            code="empty_input",
        )

    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                if image.format != expected_format:
                    raise QwenImage21ComfyInputError(
                        "reference mime type does not match the image format",
                        code="mime_mismatch",
                    )
                if getattr(image, "n_frames", 1) != 1:
                    raise QwenImage21ComfyInputError(
                        "reference image has multiple frames",
                        code="multi_frame",
                    )
                width, height = image.size
                if width <= 0 or height <= 0:
                    raise QwenImage21ComfyInputError(
                        "reference image has invalid dimensions",
                        code="invalid_dimensions",
                    )
                if _exif_orientation(image) in _SWAP_ORIENTATIONS:
                    width, height = height, width
        except QwenImage21ComfyInputError:
            raise
        except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
            raise QwenImage21ComfyInputError(
                "reference image exceeds the decompression bomb limit",
                code="decompression_bomb",
            ) from exc
        except (OSError, ValueError, SyntaxError, EOFError) as exc:
            raise QwenImage21ComfyInputError(
                "reference image bytes are not a readable image",
                code="invalid_image",
            ) from exc

    return QwenImage21ComfyReference(width=width, height=height, mime_type=normalized_mime_type)
