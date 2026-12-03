from __future__ import annotations

import pytest

from generation_studio.core import h3_resolve_upscale_canvas, h3_upscale_provenance
from generation_studio.domain import DomainError
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph


def test_h3_upscale_provenance_resolves_fixed_profile_and_dimensions() -> None:
    result = h3_upscale_provenance(
        h3_native_t2va_graph(width=1344, height=768),
        {"h3_upscale": {"enabled": True}},
    )
    assert result == {
        "upscale_requested": True,
        "resolved_profile": "mmh3_2x_whole_frame_v2",
        "base_dimensions": {"width": 1344, "height": 768},
        "target_dimensions": {"width": 2688, "height": 1536},
    }


def test_h3_upscale_provenance_is_off_and_unknown_without_valid_graph() -> None:
    assert h3_upscale_provenance({}, {}) == {
        "upscale_requested": False,
        "resolved_profile": None,
        "base_dimensions": None,
        "target_dimensions": None,
    }
    result = h3_upscale_provenance(
        {"1": h3_native_t2va_graph()["6"], "2": h3_native_t2va_graph()["6"]},
        {"h3_upscale": {"enabled": True}},
    )
    assert result["upscale_requested"] is True
    assert result["resolved_profile"] == "mmh3_2x_whole_frame_v2"
    assert result["base_dimensions"] is None
    assert result["target_dimensions"] is None


def test_h3_upscale_provenance_pins_request_resolved_canvas_over_template() -> None:
    result = h3_upscale_provenance(
        h3_native_t2va_graph(width=1344, height=768),
        {"h3_upscale": {"enabled": True}},
        resolved_canvas=(768, 768),
    )
    assert result["base_dimensions"] == {"width": 768, "height": 768}
    assert result["target_dimensions"] == {"width": 1536, "height": 1536}


def test_h3_upscale_canvas_is_server_pinned_for_legacy_ui_requests() -> None:
    named, canvas = h3_resolve_upscale_canvas({}, {"h3_upscale": {"enabled": True}})
    assert named["width"] == 768
    assert named["height"] == 768
    assert canvas == (768, 768)
    with pytest.raises(DomainError, match="768x768"):
        h3_resolve_upscale_canvas({"width": 1344, "height": 768}, {"h3_upscale": {"enabled": True}})
