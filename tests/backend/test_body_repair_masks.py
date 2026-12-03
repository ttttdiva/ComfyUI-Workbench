from __future__ import annotations

import io

import pytest
from PIL import Image

from generation_studio.body_repair import BodyRepairCleanupPolicy
from generation_studio.body_repair_masks import (
    derive_auto_repair_mask,
    feather_mask,
    mask_descriptor,
    validate_manual_mask,
)


def _mask(width: int, height: int, rectangles: tuple[tuple[int, int, int, int], ...]) -> bytes:
    image = Image.new("L", (width, height), 0)
    pixels = image.load()
    for x1, y1, x2, y2 in rectangles:
        for y in range(y1, y2):
            for x in range(x1, x2):
                pixels[x, y] = 255
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _small_cleanup(**overrides: object) -> BodyRepairCleanupPolicy:
    values: dict[str, object] = {
        "analysis_max_dimension": 256,
        "observed_guard_px": 0,
        "connection_radius_px": 3,
        "min_component_area_ratio": 0.0,
        "repair_dilate_px": 0,
        "inferred_margin_px": 0,
    }
    values.update(overrides)
    return BodyRepairCleanupPolicy(**values)


def test_auto_mask_keeps_only_inferred_missing_limb() -> None:
    # The observed mask contains the torso and the inferred mask adds an arm.
    observed = _mask(64, 64, ((28, 16, 38, 50),))
    inferred = _mask(64, 64, ((28, 16, 38, 50), (38, 28, 49, 35)))

    result = derive_auto_repair_mask(observed, inferred, _small_cleanup())
    descriptor = result.descriptor

    assert descriptor.area_ratio > 0
    assert descriptor.bbox_xyxy is not None
    x1, y1, x2, y2 = descriptor.bbox_xyxy
    assert x1 >= 38
    assert y1 <= 28 < y2
    assert x2 >= 49
    # The observed torso itself is not selected for repair.
    with Image.open(io.BytesIO(result.png)) as image:
        assert image.getpixel((32, 32)) == 0
        assert image.getpixel((45, 31)) == 255


def test_auto_mask_drops_false_components_far_from_observed_person() -> None:
    observed = _mask(64, 64, ((28, 16, 38, 50),))
    inferred = _mask(
        64,
        64,
        (
            (28, 16, 38, 50),
            (38, 28, 49, 35),
            (2, 2, 10, 10),  # unrelated inferred person/component
        ),
    )

    result = derive_auto_repair_mask(observed, inferred, _small_cleanup())
    with Image.open(io.BytesIO(result.png)) as image:
        assert image.getpixel((5, 5)) == 0
        assert image.getpixel((45, 31)) == 255


def test_auto_mask_drops_tiny_component() -> None:
    observed = _mask(64, 64, ((28, 16, 38, 50),))
    inferred = _mask(
        64,
        64,
        (
            (28, 16, 38, 50),
            (38, 28, 49, 35),
            (39, 20, 40, 21),  # one-pixel inferred noise
        ),
    )
    result = derive_auto_repair_mask(
        observed,
        inferred,
        _small_cleanup(min_component_area_ratio=0.01),
    )
    with Image.open(io.BytesIO(result.png)) as image:
        assert image.getpixel((39, 20)) == 0
        assert image.getpixel((45, 31)) == 255


def test_auto_mask_fails_closed_when_candidate_is_whole_person() -> None:
    observed = _mask(64, 64, ((31, 31, 33, 33),))
    inferred = _mask(64, 64, ((8, 8, 56, 56),))

    with pytest.raises(ValueError, match="repair_mask_too_large"):
        derive_auto_repair_mask(
            observed,
            inferred,
            _small_cleanup(max_auto_area_ratio=0.35),
        )


def test_empty_auto_mask_is_warning_not_silent_success() -> None:
    observed = _mask(32, 32, ((8, 8, 24, 24),))
    result = derive_auto_repair_mask(observed, observed, _small_cleanup())

    assert result.descriptor.area_ratio == 0
    assert result.descriptor.bbox_xyxy is None
    assert result.warnings
    assert "No safe automatic" in result.warnings[0]


def test_manual_empty_mask_is_rejected() -> None:
    with pytest.raises(ValueError, match="manual repair mask is empty"):
        validate_manual_mask(
            _mask(32, 32, ()),
            expected_width=32,
            expected_height=32,
            max_area_ratio=0.45,
        )


def test_manual_dimension_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="dimensions do not match"):
        validate_manual_mask(
            _mask(31, 32, ((1, 1, 3, 3),)),
            expected_width=32,
            expected_height=32,
            max_area_ratio=0.45,
        )


def test_manual_mask_over_area_limit_is_rejected() -> None:
    with pytest.raises(ValueError, match="covers too much"):
        validate_manual_mask(
            _mask(32, 32, ((0, 0, 32, 16),)),
            expected_width=32,
            expected_height=32,
            max_area_ratio=0.45,
        )


def test_feathering_does_not_mutate_canonical_binary_mask() -> None:
    binary = _mask(32, 32, ((8, 8, 24, 24),))
    before = mask_descriptor(binary)
    softened = feather_mask(binary, 4)

    assert softened != binary
    # The binary contract remains the original exact mask; feathering is a
    # separate latent-only image and never changes that source asset.
    assert mask_descriptor(binary) == before
    with Image.open(io.BytesIO(softened)) as image:
        assert any(value not in {0, 255} for value in image.tobytes())
