"""CPU regression for source-video and stretched-mask spatial alignment."""
from __future__ import annotations


def _source_x_to_canvas(x: float, source_w: int, source_h: int,
                        target_w: int, target_h: int, crop: str) -> float:
    if crop == "disabled":
        return (x + 0.5) * target_w / source_w - 0.5
    if crop != "center":
        raise AssertionError(f"unexpected crop mode: {crop}")
    old_aspect = source_w / source_h
    new_aspect = target_w / target_h
    crop_left = round((source_w - source_w * (new_aspect / old_aspect)) / 2)
    cropped_source_w = source_w - crop_left * 2
    return (x + 0.5 - crop_left) * target_w / cropped_source_w - 0.5


def _mask_x_to_canvas(x: float, source_w: int, target_w: int) -> float:
    # Native resize_mask_to_canvas uses trilinear interpolation with no crop.
    return (x + 0.5) * target_w / source_w - 0.5


def test_center_crop_moves_edge_landmarks_relative_to_stretched_mask():
    source_w, source_h = 540, 1200
    target_w, target_h = 512, 1152
    edge_landmarks = (3.0, source_w - 4.0)

    center_offsets = [
        _source_x_to_canvas(x, source_w, source_h, target_w, target_h, "center")
        - _mask_x_to_canvas(x, source_w, target_w)
        for x in edge_landmarks
    ]
    stretch_offsets = [
        _source_x_to_canvas(x, source_w, source_h, target_w, target_h, "disabled")
        - _mask_x_to_canvas(x, source_w, target_w)
        for x in edge_landmarks
    ]

    assert all(abs(offset) > 2.5 for offset in center_offsets)
    assert all(abs(offset) < 1e-9 for offset in stretch_offsets)
