from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from apps.api.image_generation_contracts import ImageGenerationRequest

jsonschema = pytest.importorskip("jsonschema")


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "packages/contracts/json-schema/image-generation-request.schema.json"


def _base_request() -> dict[str, Any]:
    return {
        "prompt": "jpeg contract",
        "input_asset_ids": [],
        "idempotency_key": "jpeg-contract-001",
    }


def _schema_validator() -> Any:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


@pytest.mark.parametrize(
    "image_save",
    [
        pytest.param("__omitted__", id="omitted"),
        pytest.param(None, id="null"),
        pytest.param({"format": "png"}, id="png"),
        pytest.param({"format": "jpeg"}, id="jpeg-defaults"),
        pytest.param(
            {"format": "jpeg", "quality": 1, "jpeg_background": "#A1b2C3"},
            id="jpeg-explicit",
        ),
        pytest.param({"format": "webp"}, id="webp-defaults"),
        pytest.param({"format": "webp", "quality": 95}, id="webp-explicit"),
    ],
)
def test_image_save_valid_payloads_match_dto_and_schema(image_save: object) -> None:
    payload = _base_request()
    if image_save != "__omitted__":
        payload["image_save"] = image_save

    _schema_validator().validate(payload)
    request = ImageGenerationRequest.model_validate(payload)

    if image_save is None or image_save == "__omitted__":
        assert request.image_save is None
    else:
        assert request.image_save is not None
        assert request.image_save.model_dump(mode="json") == {
            "format": image_save["format"],
            "quality": image_save.get("quality", 85 if image_save["format"] == "webp" else 90),
            "jpeg_background": image_save.get("jpeg_background", "#ffffff"),
        }


@pytest.mark.parametrize(
    "image_save",
    [
        pytest.param({"format": "jpeg", "quality": True}, id="boolean-quality"),
        pytest.param({"format": "jpeg", "quality": 0}, id="quality-too-low"),
        pytest.param({"format": "jpeg", "quality": 101}, id="quality-too-high"),
        pytest.param({"format": "jpeg", "jpeg_background": "#fff"}, id="invalid-background"),
        pytest.param({"format": "jpeg", "unexpected": True}, id="unknown-extra"),
        pytest.param({"quality": 90}, id="missing-format"),
        pytest.param({"format": "avif"}, id="unsupported-format"),
    ],
)
def test_image_save_invalid_payloads_match_dto_and_schema(image_save: object) -> None:
    payload = _base_request() | {"image_save": image_save}

    assert not _schema_validator().is_valid(payload)
    with pytest.raises(ValidationError):
        ImageGenerationRequest.model_validate(payload)
