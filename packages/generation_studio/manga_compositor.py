"""Deterministic four-panel composition for the NovelAI manga fallback path.

NovelAI V5 is good at a single panel but does not reliably obey a whole-page
``2x2``/character-continuity contract.  The fallback therefore generates four
individual panels and composes them locally.  This module owns only the
geometry and image-byte boundary; it never calls a provider or stores a
credential.
"""

from __future__ import annotations

import io
from collections.abc import Sequence

from PIL import Image, ImageOps

MANGA_PANEL_COUNT = 4
MANGA_DEFAULT_GUTTER_PX = 24
MANGA_MAX_PANEL_DIMENSION = 4096
MANGA_MAX_INPUT_BYTES = 64 * 1024 * 1024
MANGA_MAX_OUTPUT_BYTES = 64 * 1024 * 1024

# Input order is NovelAI manga reading order.  Output slots are physical
# (row, column) positions in a left-to-right raster canvas.
READING_ORDER_SLOTS: tuple[tuple[int, int], ...] = (
    (0, 1),  # upper-right
    (0, 0),  # upper-left
    (1, 1),  # lower-right
    (1, 0),  # lower-left
)


class MangaCompositionError(ValueError):
    """Raised when panel bytes cannot be composed safely."""


def compose_manga_panels(
    panel_images: Sequence[bytes],
    *,
    gutter_px: int = MANGA_DEFAULT_GUTTER_PX,
    background: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    """Compose exactly four same-sized PNG/JPEG panels into a 2x2 page.

    ``panel_images`` must be supplied in right-to-left reading order:
    upper-right, upper-left, lower-right, lower-left.  The returned bytes are
    always a PNG with a white (or explicitly supplied RGB) gutter.
    """

    if len(panel_images) != MANGA_PANEL_COUNT:
        raise MangaCompositionError("exactly four panel images are required")
    if isinstance(gutter_px, bool) or not isinstance(gutter_px, int) or not 0 <= gutter_px <= 256:
        raise MangaCompositionError("gutter_px must be an integer between 0 and 256")
    if (
        not isinstance(background, tuple)
        or len(background) != 3
        or any(isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255 for value in background)
    ):
        raise MangaCompositionError("background must be an RGB tuple")
    total_bytes = sum(len(value) for value in panel_images)
    if total_bytes > MANGA_MAX_INPUT_BYTES:
        raise MangaCompositionError("panel input exceeds the byte limit")

    decoded: list[Image.Image] = []
    try:
        for index, payload in enumerate(panel_images):
            if not isinstance(payload, bytes) or not payload:
                raise MangaCompositionError(f"panel {index} is empty")
            with Image.open(io.BytesIO(payload)) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                if (
                    image.width < 1
                    or image.height < 1
                    or image.width > MANGA_MAX_PANEL_DIMENSION
                    or image.height > MANGA_MAX_PANEL_DIMENSION
                ):
                    raise MangaCompositionError(f"panel {index} dimensions are invalid")
                decoded.append(image.copy())
    except MangaCompositionError:
        raise
    except Exception as exc:  # noqa: BLE001 - sanitize image decoder details
        raise MangaCompositionError("panel bytes are not valid images") from exc

    width, height = decoded[0].size
    if any(image.size != (width, height) for image in decoded[1:]):
        raise MangaCompositionError("all panels must have the same dimensions")
    canvas = Image.new("RGB", (width * 2 + gutter_px, height * 2 + gutter_px), background)
    for image, (row, column) in zip(decoded, READING_ORDER_SLOTS, strict=True):
        canvas.paste(image, (column * (width + gutter_px), row * (height + gutter_px)))
    output = io.BytesIO()
    canvas.save(output, format="PNG", optimize=True)
    data = output.getvalue()
    if len(data) > MANGA_MAX_OUTPUT_BYTES:
        raise MangaCompositionError("composed page exceeds the byte limit")
    return data


__all__ = [
    "MANGA_DEFAULT_GUTTER_PX",
    "MANGA_MAX_INPUT_BYTES",
    "MANGA_MAX_OUTPUT_BYTES",
    "MANGA_MAX_PANEL_DIMENSION",
    "MANGA_PANEL_COUNT",
    "MangaCompositionError",
    "READING_ORDER_SLOTS",
    "compose_manga_panels",
]
