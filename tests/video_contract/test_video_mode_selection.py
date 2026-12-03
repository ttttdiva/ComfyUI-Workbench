"""Verified native H3 mode selection regressions."""

from __future__ import annotations

import pytest

from generation_studio.video import VideoWorkflowSelector, VideoWorkflowUnavailable, _selector_h3_mode


def _selector(*, roles: list[str], capabilities: tuple[str, ...] = ("image_to_video",)) -> VideoWorkflowSelector:
    return VideoWorkflowSelector(
        selector_id="wsl_mode_selection",
        workflow_version_id="wfv_mode_selection",
        render_profile_id="rpf_mode_selection",
        model_id="gmd_mode_selection",
        adapter_id="wad_mode_selection",
        capabilities=capabilities,
        evidence={"native_h3": True, "supported_binding_roles": roles},
        verified=True,
    )


def test_native_h3_dual_frame_without_registry_mode_fails_closed() -> None:
    with pytest.raises(VideoWorkflowUnavailable, match="dual-frame mode"):
        _selector_h3_mode(
            _selector(roles=["first_frame", "last_frame"]),
            [],
        )


def test_native_h3_single_frame_still_resolves_verified_i2va() -> None:
    assert _selector_h3_mode(
        _selector(roles=["first_frame"]),
        [{"role": "first_frame"}],
    ) == "I2VA"
