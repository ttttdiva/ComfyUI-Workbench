from __future__ import annotations

import io
from collections import deque
from dataclasses import dataclass

from PIL import Image, ImageChops, ImageFilter

from .body_repair import BodyRepairCleanupPolicy


@dataclass(frozen=True)
class MaskDescriptor:
    width: int
    height: int
    bbox_xyxy: tuple[int, int, int, int] | None
    area_ratio: float


@dataclass(frozen=True)
class AutoRepairMask:
    png: bytes
    descriptor: MaskDescriptor
    warnings: tuple[str, ...]


def _load_luma(data: bytes) -> Image.Image:
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("L").copy()


def _png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=False)
    return output.getvalue()


def _binary(image: Image.Image) -> Image.Image:
    return image.point(lambda value: 255 if value >= 128 else 0, mode="L")


def _count_on(image: Image.Image) -> int:
    histogram = image.histogram()
    return int(histogram[255])


def mask_descriptor(data: bytes) -> MaskDescriptor:
    image = _binary(_load_luma(data))
    width, height = image.size
    bbox = image.getbbox()
    return MaskDescriptor(
        width=width,
        height=height,
        bbox_xyxy=tuple(int(value) for value in bbox) if bbox else None,
        area_ratio=_count_on(image) / max(1, width * height),
    )


def _dilate(image: Image.Image, pixels: int) -> Image.Image:
    result = image
    remaining = int(max(0, pixels))
    while remaining > 0:
        radius = min(15, remaining)
        size = radius * 2 + 1
        result = result.filter(ImageFilter.MaxFilter(size=size))
        remaining -= radius
    return result


def _fit_analysis(image: Image.Image, max_dimension: int) -> tuple[Image.Image, float]:
    width, height = image.size
    largest = max(width, height)
    if largest <= max_dimension:
        return image, 1.0
    scale = max_dimension / largest
    size = (
        max(1, round(width * scale)),
        max(1, round(height * scale)),
    )
    return image.resize(size, Image.Resampling.NEAREST), scale


def _filter_components(
    candidate: Image.Image,
    proximity: Image.Image,
    *,
    min_pixels: int,
) -> Image.Image:
    width, height = candidate.size
    source = bytearray(candidate.tobytes())
    near = proximity.tobytes()
    visited = bytearray(width * height)
    retained = bytearray(width * height)

    for start in range(width * height):
        if source[start] == 0 or visited[start]:
            continue

        queue: deque[int] = deque([start])
        visited[start] = 1
        component: list[int] = []
        touches_source = False

        while queue:
            current = queue.popleft()
            component.append(current)
            if near[current]:
                touches_source = True

            x = current % width
            y = current // width

            if x > 0:
                nxt = current - 1
                if source[nxt] and not visited[nxt]:
                    visited[nxt] = 1
                    queue.append(nxt)
            if x + 1 < width:
                nxt = current + 1
                if source[nxt] and not visited[nxt]:
                    visited[nxt] = 1
                    queue.append(nxt)
            if y > 0:
                nxt = current - width
                if source[nxt] and not visited[nxt]:
                    visited[nxt] = 1
                    queue.append(nxt)
            if y + 1 < height:
                nxt = current + width
                if source[nxt] and not visited[nxt]:
                    visited[nxt] = 1
                    queue.append(nxt)

        if touches_source and len(component) >= min_pixels:
            for index in component:
                retained[index] = 255

    return Image.frombytes("L", (width, height), bytes(retained))


def derive_auto_repair_mask(
    observed_mask_png: bytes,
    inferred_mask_png: bytes,
    policy: BodyRepairCleanupPolicy,
) -> AutoRepairMask:
    observed = _binary(_load_luma(observed_mask_png))
    inferred = _binary(_load_luma(inferred_mask_png))

    if observed.size != inferred.size:
        raise ValueError("observed and inferred body masks must have identical dimensions")

    original_size = inferred.size
    observed_small, scale = _fit_analysis(observed, policy.analysis_max_dimension)
    inferred_small = inferred.resize(observed_small.size, Image.Resampling.NEAREST)

    scale_px = lambda value: max(0, round(value * scale))

    observed_guard = _dilate(observed_small, scale_px(policy.observed_guard_px))
    raw_missing = ImageChops.multiply(
        inferred_small,
        ImageChops.invert(observed_guard),
    )

    proximity = _dilate(
        observed_small,
        max(1, scale_px(policy.connection_radius_px)),
    )

    min_pixels = max(
        8,
        round(
            observed_small.width
            * observed_small.height
            * policy.min_component_area_ratio
        ),
    )

    retained = _filter_components(
        raw_missing,
        proximity,
        min_pixels=min_pixels,
    )

    retained = _dilate(
        retained,
        scale_px(policy.repair_dilate_px),
    )

    inferred_limit = _dilate(
        inferred_small,
        scale_px(policy.inferred_margin_px),
    )
    retained = ImageChops.multiply(retained, inferred_limit)
    retained = _binary(retained)

    if retained.size != original_size:
        retained = retained.resize(original_size, Image.Resampling.NEAREST)
        retained = _binary(retained)

    descriptor = MaskDescriptor(
        width=retained.width,
        height=retained.height,
        bbox_xyxy=tuple(int(value) for value in retained.getbbox())
        if retained.getbbox()
        else None,
        area_ratio=_count_on(retained) / max(1, retained.width * retained.height),
    )

    if descriptor.area_ratio > policy.max_auto_area_ratio:
        raise ValueError("repair_mask_too_large")

    warnings: list[str] = []
    if descriptor.area_ratio == 0:
        warnings.append(
            "No safe automatic missing-body region was found. Add a repair mask manually."
        )

    return AutoRepairMask(
        png=_png(retained),
        descriptor=descriptor,
        warnings=tuple(warnings),
    )


def validate_manual_mask(
    data: bytes,
    *,
    expected_width: int,
    expected_height: int,
    max_area_ratio: float,
) -> tuple[bytes, MaskDescriptor]:
    mask = _binary(_load_luma(data))
    if mask.size != (expected_width, expected_height):
        raise ValueError("manual repair mask dimensions do not match source image")

    descriptor = MaskDescriptor(
        width=mask.width,
        height=mask.height,
        bbox_xyxy=tuple(int(value) for value in mask.getbbox())
        if mask.getbbox()
        else None,
        area_ratio=_count_on(mask) / max(1, mask.width * mask.height),
    )

    if descriptor.area_ratio <= 0:
        raise ValueError("manual repair mask is empty")
    if descriptor.area_ratio > max_area_ratio:
        raise ValueError("manual repair mask covers too much of the image")

    return _png(mask), descriptor


def feather_mask(binary_mask_png: bytes, feather_px: int) -> bytes:
    mask = _binary(_load_luma(binary_mask_png))
    if feather_px <= 0:
        return _png(mask)
    softened = mask.filter(ImageFilter.GaussianBlur(radius=float(feather_px)))
    return _png(softened)
