from __future__ import annotations

import copy

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from packages.contracts.validate import validate_h3_workflow_controls_semantics
from generation_studio.h3 import H3_UPSCALE_PROFILE_V2, H3WorkflowControls


def _schema() -> dict:
    import json
    from pathlib import Path

    path = Path(__file__).parents[2] / "packages" / "contracts" / "json-schema" / "h3-workflow-controls.schema.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _legacy_payload() -> dict:
    return {
        "variation": None,
        "strength": None,
        "denoise": None,
        "seed": None,
        "reference_strength": None,
        "pipeline_preset_id": None,
        "generation_model_id": None,
        "adapter_id": None,
        "duration_seconds": None,
        "adapter_strength": None,
        "stage_settings": [],
    }


def test_h3_upscale_defaults_off_for_legacy_payload() -> None:
    controls = H3WorkflowControls.model_validate(_legacy_payload())
    assert controls.h3_upscale.enabled is False
    assert H3_UPSCALE_PROFILE_V2 == "mmh3_2x_whole_frame_v2"


def test_h3_upscale_accepts_only_boolean_intent() -> None:
    payload = _legacy_payload()
    payload["h3_upscale"] = {"enabled": True}
    controls = H3WorkflowControls.model_validate(payload)
    assert controls.h3_upscale.enabled is True

    malformed_type = copy.deepcopy(payload)
    malformed_type["h3_upscale"]["enabled"] = "true"
    with pytest.raises(ValidationError):
        H3WorkflowControls.model_validate(malformed_type)

    unknown_field = copy.deepcopy(payload)
    unknown_field["h3_upscale"]["model_name"] = "minimax_h3_latent_upscaler_3d_fp16.safetensors"
    with pytest.raises(ValidationError):
        H3WorkflowControls.model_validate(unknown_field)


def test_h3_upscale_schema_is_optional_for_old_payloads_and_forbids_internals() -> None:
    schema = _schema()
    validator = Draft202012Validator(schema)
    assert list(validator.iter_errors(_legacy_payload())) == []

    enabled = _legacy_payload()
    enabled["h3_upscale"] = {"enabled": True}
    assert list(validator.iter_errors(enabled)) == []

    unknown = copy.deepcopy(enabled)
    unknown["h3_upscale"]["tile_width"] = 864
    assert list(validator.iter_errors(unknown))

    malformed_type = copy.deepcopy(enabled)
    malformed_type["h3_upscale"]["enabled"] = "true"
    assert list(validator.iter_errors(malformed_type))


def test_h3_upscale_registry_gate_only_activates_for_true_intent() -> None:
    registry = {
        "supported_controls": [],
        "pipeline_preset_ids": [],
        "model_ids": [],
        "adapter_ids": [],
        "stage_controls": [],
    }
    assert validate_h3_workflow_controls_semantics(_legacy_payload(), registry) == []
    enabled = _legacy_payload()
    enabled["h3_upscale"] = {"enabled": True}
    errors = validate_h3_workflow_controls_semantics(enabled, registry)
    assert any("h3_upscale" in error for error in errors)
    registry["supported_controls"] = ["h3_upscale"]
    assert validate_h3_workflow_controls_semantics(enabled, registry) == []
