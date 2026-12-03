from __future__ import annotations

import json
from pathlib import Path

import pytest
from generation_studio.image_catalog import BFL_REGION_CAPABILITIES
from generation_studio.image_semantics import (
    ImageGenerationSemantics,
    ImageNormalizedBox,
    ImageRegionPlan,
    ImageStructuredCapabilities,
    normalized_box_coordinates,
    project_variation_character_semantics,
    validate_image_semantics_for_capabilities,
)
from jsonschema import Draft202012Validator
from pydantic import ValidationError

BOX = {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}
ASSET = "ast_source_12345678"


def plan(operation="create", **extra):
    region = {"region_id": "subject", "operation": operation, "description": "赤い花"}
    if operation != "create":
        region.update(source_asset_id=ASSET, source_box=BOX)
    if operation != "remove":
        region["target_box"] = BOX
    region.update(extra)
    return {"schema_version": 1, "kind": "layout" if operation == "create" else "edit", "target_aspect_ratio": "1:1", "regions": [region]}


@pytest.mark.parametrize("operation", ("create", "keep", "move", "replace", "remove"))
def test_region_operations_round_trip_and_assets(operation):
    payload = plan(operation)
    semantics = ImageGenerationSemantics(region_plan=payload)
    assert ImageGenerationSemantics.model_validate_json(semantics.model_dump_json()) == semantics
    assert not semantics.empty
    assert semantics.referenced_asset_ids() == (() if operation == "create" else (ASSET,))
    validate_image_semantics_for_capabilities(semantics, BFL_REGION_CAPABILITIES)
    with pytest.raises(ValueError, match="does not support"):
        validate_image_semantics_for_capabilities(semantics, ImageStructuredCapabilities())


def test_legacy_semantics_digest_shape_is_unchanged():
    assert ImageGenerationSemantics().model_dump(mode="json") == {
        "characters": [], "preserve_character_order": True, "image_to_image": None,
        "inpaint": None, "vibes": [],
    }
    assert "region_layout" not in ImageStructuredCapabilities().model_dump()


@pytest.mark.parametrize("field,value", [("x", True), ("x", "0.1"), ("x", float("nan")), ("width", float("inf")), ("width", 0), ("x", 0.9), ("width", 0.0001)])
def test_boxes_reject_invalid_values_and_quantized_zero_area(field, value):
    with pytest.raises(ValidationError):
        ImageNormalizedBox(**{**BOX, field: value})


def test_decimal_half_up_golden():
    box = ImageNormalizedBox(x=0.0005, y=0.1005, width=0.3000, height=0.4000)
    assert normalized_box_coordinates(box) == (101, 1, 501, 301)
    assert normalized_box_coordinates(ImageNormalizedBox(x=0.1, y=0.2, width=0.9, height=0.8)) == (200, 100, 1000, 1000)


@pytest.mark.parametrize("operation,extra", [
    ("create", {"source_asset_id": ASSET}), ("create", {"target_box": None}),
    ("keep", {"target_box": {**BOX, "x": 0.2}}), ("move", {"target_box": None}),
    ("replace", {"source_asset_id": None}), ("remove", {"target_box": BOX}),
    ("remove", {"source_box": None}), ("create", {"description": "  "}),
    ("create", {"region_id": "非ASCII"}),
])
def test_operation_invariants(operation, extra):
    with pytest.raises(ValidationError):
        ImageRegionPlan.model_validate(plan(operation, **extra))


def test_plan_ids_limits_and_layout_operations():
    payload = plan()
    with pytest.raises(ValidationError):
        ImageRegionPlan.model_validate({**payload, "regions": payload["regions"] * 2})
    with pytest.raises(ValidationError):
        ImageRegionPlan.model_validate({**plan("move"), "kind": "layout"})
    with pytest.raises(ValidationError):
        ImageRegionPlan.model_validate({**payload, "regions": []})
    with pytest.raises(ValidationError):
        ImageRegionPlan.model_validate({**payload, "schema_version": True})


@pytest.mark.parametrize("extra", [
    {"characters": [{"prompt": "person"}]},
    {"image_to_image": {"asset_id": ASSET}},
    {"inpaint": {"asset_id": ASSET, "mask_asset_id": "ast_mask_123456789"}},
    {"vibes": [{"asset_id": ASSET}]},
])
def test_region_combination_is_rejected(extra):
    with pytest.raises(ValidationError, match="cannot be combined"):
        ImageGenerationSemantics(region_plan=plan(), **extra)


def test_region_schema_accepts_plan_and_rejects_missing_source():
    path = Path(__file__).resolve().parents[2] / "packages/contracts/json-schema/image-generation-semantics.schema.json"
    schema = json.loads(path.read_text())
    validator = Draft202012Validator(schema)
    validator.validate({"characters": [{"label": " Mika ", "prompt": "person"}]})
    validator.validate({"characters": [{"label": None, "prompt": "person"}]})
    for label in ("x" * 81, "a\nb", "a\n", "a\r", "a\x00b", "a\x00"):
        assert list(validator.iter_errors({"characters": [{"label": label, "prompt": "person"}]}))
    validator.validate({"region_plan": plan("replace")})
    invalid = plan("replace", source_asset_id=None)
    assert list(validator.iter_errors({"region_plan": invalid}))
    assert list(validator.iter_errors({"region_plan": plan(), "characters": [{"prompt": "person"}]}))


def test_variation_projection_cannot_bypass_region_combination_validation():
    with pytest.raises(ValueError, match="cannot be combined"):
        project_variation_character_semantics(ImageGenerationSemantics(region_plan=plan()), [{"positive_prompt": "person"}], party_size=1)
