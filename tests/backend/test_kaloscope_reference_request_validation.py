"""Kaloscope Reference Style Only が参照画像 1 枚を受け付けることの契約テスト。"""

from __future__ import annotations

import pytest
from generation_studio.moss_image_profiles import (
    MOSS_KALOSCOPE_ENGINE_ID,
    MOSS_KALOSCOPE_PROFILES,
    MOSS_KALOSCOPE_REFERENCE_PROFILE,
)

from apps.api.main import _validate_canonical_image_run_semantics

ASSET = "ast_kaloscope_reference_0001"


def _selection(profile) -> dict:
    return {
        "image_model_selection_id": profile.selection_id,
        "engine_id": MOSS_KALOSCOPE_ENGINE_ID,
        "family_id": profile.family_id,
        "model_id": profile.model_id,
        "executor_kind": "comfy",
    }


def _payload(profile, *, inputs=(ASSET,), roles=None) -> dict:
    return {
        "image_model_selection_id": profile.selection_id,
        "input_asset_ids": list(inputs),
        "attachment_roles": roles if roles is not None else {asset: "reference" for asset in inputs},
        "generation_settings": {"width": 512, "height": 512, "seed": 0, "steps": 50, "cfg": 3, "style_strength": 1, "auto_mosaic_enabled": False},
        "image_semantics": {},
    }


def test_reference_profile_accepts_exactly_one_reference_asset():
    profile = MOSS_KALOSCOPE_REFERENCE_PROFILE
    _validate_canonical_image_run_semantics(_payload(profile), _selection(profile))


@pytest.mark.parametrize(
    "inputs, roles",
    [
        ((), {}),
        ((ASSET, "ast_kaloscope_reference_0002"), None),
        ((ASSET,), {ASSET: "pose_structure"}),
    ],
)
def test_reference_profile_rejects_other_input_shapes(inputs, roles):
    profile = MOSS_KALOSCOPE_REFERENCE_PROFILE
    with pytest.raises(ValueError):
        _validate_canonical_image_run_semantics(_payload(profile, inputs=inputs, roles=roles), _selection(profile))


def test_other_kaloscope_profiles_still_reject_input_images():
    for profile in MOSS_KALOSCOPE_PROFILES:
        if profile.is_kaloscope_reference:
            continue
        payload = _payload(profile)
        payload["generation_settings"].pop("style_strength")
        with pytest.raises(ValueError, match="does not accept reference images"):
            _validate_canonical_image_run_semantics(payload, _selection(profile))
