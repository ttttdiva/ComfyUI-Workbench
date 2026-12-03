from __future__ import annotations

import pytest
from generation_studio.repair_sequence import (
    RepairSequenceSnapshot,
    RepairSequenceStage,
    choose_person_by_mask_intersection,
    load_repair_mask_presets,
    repair_sequence_body_repair_key,
    repair_sequence_composite_key,
    repair_sequence_key,
    stage_for_body_repair_status,
    validate_focus_parent,
)

SOURCE = {
    "output_version_id": "outv_source12345",
    "output_id": "out_source12345",
    "asset_id": "ast_source12345",
    "checksum": "a" * 64,
}


def test_repair_sequence_keys_are_stable_and_phase_scoped() -> None:
    key = "repair-sequence-test-001"
    assert repair_sequence_body_repair_key(key) == repair_sequence_body_repair_key(key)
    assert repair_sequence_composite_key(key) != repair_sequence_body_repair_key(key)
    assert repair_sequence_key(key, "focus").startswith("repair-sequence-focus-")
    with pytest.raises(ValueError):
        repair_sequence_key("short", "focus")


def test_sequence_requires_the_exact_focus_parent_identity() -> None:
    validate_focus_parent(source=SOURCE, parent=dict(SOURCE))
    with pytest.raises(ValueError, match="not derived"):
        validate_focus_parent(
            source=SOURCE,
            parent={**SOURCE, "checksum": "b" * 64},
        )
    with pytest.raises(ValueError, match="no source"):
        validate_focus_parent(source=SOURCE, parent=None)


def test_sequence_projection_maps_body_repair_terminal_state() -> None:
    assert stage_for_body_repair_status("detecting") == RepairSequenceStage.BODY_REPAIR
    assert stage_for_body_repair_status("failed") == RepairSequenceStage.FAILED
    assert stage_for_body_repair_status("failed", error_code="cancelled") == RepairSequenceStage.CANCELLED
    assert stage_for_body_repair_status("completed") == RepairSequenceStage.BODY_REPAIR
    assert (
        stage_for_body_repair_status(
            "completed",
            result_output_version_id="outv_result12345",
        )
        == RepairSequenceStage.COMPLETED
    )


def test_sequence_projection_contains_only_opaque_media_identity() -> None:
    snapshot = RepairSequenceSnapshot(
        status=RepairSequenceStage.BODY_REPAIR,
        source_output_version_id=SOURCE["output_version_id"],
        source_output_id=SOURCE["output_id"],
        source_asset_id=SOURCE["asset_id"],
        source_checksum=SOURCE["checksum"],
        mask_asset_id="ast_mask12345",
        mask_checksum="b" * 64,
        focus_output_version_id="outv_focus12345",
        body_repair_plan_id="brp_plan12345",
    )
    assert "storage_key" not in snapshot.model_dump()
    assert snapshot.status == RepairSequenceStage.BODY_REPAIR


def _mask(width: int, height: int, box: tuple[int, int, int, int]) -> bytes:
    from io import BytesIO

    from PIL import Image, ImageDraw

    image = Image.new("L", (width, height), 0)
    ImageDraw.Draw(image).rectangle(box, fill=255)
    output = BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def test_person_intersection_selects_one_person_and_stops_on_tie_or_miss() -> None:
    source = _mask(32, 32, (2, 2, 8, 8))
    assert choose_person_by_mask_intersection(
        source,
        {0: _mask(32, 32, (0, 0, 10, 10)), 1: _mask(32, 32, (20, 20, 28, 28))},
        tie_margin=0.01,
    ) == 0
    with pytest.raises(ValueError, match="ambiguous"):
        choose_person_by_mask_intersection(
            source,
            {0: _mask(32, 32, (0, 0, 10, 10)), 1: _mask(32, 32, (0, 0, 10, 10))},
        )
    with pytest.raises(ValueError, match="not_found"):
        choose_person_by_mask_intersection(
            source,
            {0: _mask(32, 32, (20, 20, 28, 28))},
        )


def test_mask_preset_loader_is_bounded_and_fails_closed(tmp_path) -> None:
    import json

    valid = tmp_path / "valid.json"
    valid.write_text(
        json.dumps({
            "schema": "repair-mask-presets/v1",
            "presets": [{"id": "neutral-area", "label": "Neutral area", "phrase": "a neutral repair area"}],
        }),
        encoding="utf-8",
    )
    catalog = load_repair_mask_presets(valid)
    assert catalog.available is True
    assert catalog.presets[0].id == "neutral-area"
    assert catalog.presets[0].phrase == "a neutral repair area"

    missing = load_repair_mask_presets(tmp_path / "missing.json")
    assert missing.available is False and missing.reason == "missing" and missing.presets == ()

    unknown = tmp_path / "unknown.json"
    unknown.write_text(json.dumps({"schema": "other/v1", "presets": []}), encoding="utf-8")
    rejected = load_repair_mask_presets(unknown)
    assert rejected.available is False and rejected.reason == "unknown_schema" and rejected.presets == ()


def test_default_mask_preset_catalog_reads_the_server_owned_data_file() -> None:
    catalog = load_repair_mask_presets()

    assert catalog.available is True
    assert catalog.schema_name == "repair-mask-presets/v1"
    assert any(item.id == "joined-hips" and item.phrase for item in catalog.presets)
