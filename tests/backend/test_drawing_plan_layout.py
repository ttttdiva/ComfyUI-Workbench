"""漫画編集 v2 の保存・座標・未接続境界を、外部生成なしで確認する。"""

import json
from copy import deepcopy

import pytest

from generation_studio.drawing_plan import DrawingPlanError, DrawingPlanService, validate_drawing_plan
from generation_studio.drawing_plan_rendering import (
    render_drawing_plan_page,
    render_drawing_plan_panel,
)
from generation_studio.image_semantics import ImageStructuredCapabilities
from tests.backend.test_drawing_plan import _create_sequence, _document, _plan, _service

CAPABILITIES = ImageStructuredCapabilities(
    multi_character=True, max_character_prompts=6, character_positioning=True
)


def _v2_plan():
    plan = _plan(_document(), schema="drawing_plan.v2")
    page = plan["pages"][0]
    page["canvas"] = {"width": 1200, "height": 1800}
    panel = page["panels"][0]
    panel["frame"] = {"kind": "rect", "x": 0.1, "y": 0.2, "width": 0.4, "height": 0.6}
    panel["appearances"][0]["position"] = {"x": 0.25, "y": 0.75}
    return plan


@pytest.mark.asyncio
async def test_v2_save_reload_preserves_metadata_and_v1_history():
    sequences = _service()
    sequence = _create_sequence(sequences)
    service = DrawingPlanService(sequences)
    v1 = await service.save_drawing_plan(
        sequence.id, _plan(_document()), sequence_revision=sequence.revision
    )
    plan = _v2_plan()
    panel = plan["pages"][0]["panels"][0]
    panel["visual"] = {
        "kind": "page_crop",
        "output_version_id": "outv_reference",
        "crop": {"x": 0.2, "y": 0.3, "width": 0.5, "height": 0.4},
    }
    panel["dialogues"][0]["lettering"] = {
        "mode": "overlay",
        "bounds": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4},
        "writing_mode": "vertical-rl",
        "bubble_shape": "ellipse",
        "font_id": "noto-sans-jp",
        "font_size": 36,
    }
    saved = await service.save_drawing_plan(
        sequence.id, plan, sequence_revision=v1["sequence_revision"]
    )
    fetched = await DrawingPlanService(sequences).get_drawing_plan(sequence.id)
    assert fetched["plan"]["schema"] == "drawing_plan.v2"
    assert fetched["plan"]["pages"] == plan["pages"]
    assert fetched["versions"][0]["sha256"] == v1["plan_sha256"]
    assert sequences.get(sequence.id).provenance["drawing_plan"]["schema"] == "drawing_plan.v2"
    same = await service.save_drawing_plan(
        sequence.id, deepcopy(plan), sequence_revision=saved["sequence_revision"]
    )
    assert same["unchanged"] is True
    assert same["plan_revision"] == saved["plan_revision"]

    # 枠を移動しても元画像の切抜きとコマ内人物位置は維持する。
    moved = deepcopy(plan)
    moved["pages"][0]["panels"][0]["frame"]["x"] = 0.3
    changed = await service.save_drawing_plan(
        sequence.id, moved, sequence_revision=same["sequence_revision"]
    )
    restored = await DrawingPlanService(sequences).get_drawing_plan(sequence.id)
    assert changed["plan_sha256"] != saved["plan_sha256"]
    assert restored["plan"]["pages"][0]["panels"][0]["visual"] == panel["visual"]
    assert restored["plan"]["pages"][0]["panels"][0]["appearances"] == panel["appearances"]


@pytest.mark.asyncio
async def test_v1_client_cannot_erase_v2_metadata_by_downgrading():
    sequences = _service()
    sequence = _create_sequence(sequences)
    service = DrawingPlanService(sequences)
    saved = await service.save_drawing_plan(
        sequence.id, _v2_plan(), sequence_revision=sequence.revision
    )
    before = await service.get_drawing_plan(sequence.id)
    with pytest.raises(DrawingPlanError) as exc:
        await service.save_drawing_plan(
            sequence.id, _plan(_document()), sequence_revision=saved["sequence_revision"]
        )
    assert any(e["code"] == "schema_downgrade_forbidden" for e in exc.value.errors)
    assert await service.get_drawing_plan(sequence.id) == before


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1, True, "0.5", None])
def test_invalid_position_returns_json_safe_validation_errors(value):
    plan = _v2_plan()
    plan["pages"][0]["panels"][0]["appearances"][0]["position"]["x"] = value
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    assert result["normalized_plan"] is None
    assert result["plan_sha256"] is None
    assert any(e["code"] == "invalid_layout_number" for e in result["errors"])
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("frame", {"kind": "rect", "x": 0.9, "y": 0, "width": 0.2, "height": 1},
         "invalid_layout_geometry"),
        ("frame", {"kind": "polygon", "x": 0, "y": 0, "width": 1, "height": 1},
         "invalid_layout_enum"),
        ("frame", {"kind": "rect", "x": 0, "y": 0, "width": 1, "height": 1, "angle": 0},
         "unknown_layout_field"),
        ("visual", {"kind": "page_crop", "output_version_id": "outv_reference"},
         "invalid_layout_geometry"),
        ("visual", {"kind": "output", "output_version_id": "D:/image.png"},
         "invalid_visual_output"),
    ],
)
def test_unsupported_or_incomplete_edit_metadata_is_rejected(field, value, code):
    plan = _v2_plan()
    plan["pages"][0]["panels"][0][field] = value
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    assert any(e["code"] == code for e in result["errors"])


def test_v1_rejects_v2_metadata_without_migration():
    plan = _v2_plan()
    plan["schema"] = "drawing_plan.v1"
    result = validate_drawing_plan(plan)
    assert result["valid"] is False
    assert {e["code"] for e in result["errors"]} == {"v2_metadata_requires_v2"}


def test_explicit_position_uses_local_for_panel_and_transformed_for_page():
    plan = _v2_plan()
    before = deepcopy(plan)
    page = render_drawing_plan_page(plan, "pg1", capabilities=CAPABILITIES)
    panel = render_drawing_plan_panel(plan, "pg1", "pn1", capabilities=CAPABILITIES)
    assert not page.unsupported
    assert not panel.unsupported
    assert page.semantics.characters[0].position.x == pytest.approx(0.2)
    assert page.semantics.characters[0].position.y == pytest.approx(0.65)
    assert panel.semantics.characters[0].position.x == pytest.approx(0.25)
    assert panel.semantics.characters[0].position.y == pytest.approx(0.75)
    assert page.correspondences[0]["local_position"] == {"x": 0.25, "y": 0.75}
    assert page.correspondences[0]["position_space"] == "page"
    assert panel.correspondences[0]["position_space"] == "panel"
    assert any(e["code"] == "panel_layout_advisory" for e in page.needs_confirmation)
    assert not any(e["code"] == "panel_layout_advisory" for e in panel.needs_confirmation)
    assert plan == before


def test_page_position_requires_frame_but_individual_panel_does_not():
    plan = _v2_plan()
    del plan["pages"][0]["panels"][0]["frame"]
    page = render_drawing_plan_page(plan, "pg1", capabilities=CAPABILITIES)
    panel = render_drawing_plan_panel(plan, "pg1", "pn1", capabilities=CAPABILITIES)
    assert any(e["code"] == "panel_frame_required" for e in page.unsupported)
    assert not panel.unsupported


def test_v2_does_not_guess_missing_position_and_v1_keeps_slot_fallback():
    plan = _v2_plan()
    del plan["pages"][0]["panels"][0]["appearances"][0]["position"]
    page = render_drawing_plan_page(plan, "pg1", capabilities=CAPABILITIES)
    assert page.semantics.characters[0].position is None
    legacy = render_drawing_plan_page(_plan(_document()), "pg1", capabilities=CAPABILITIES)
    assert legacy.semantics.characters[0].position.x == pytest.approx(0.5)
    assert legacy.semantics.characters[0].position.y == pytest.approx(0.5)


def test_explicit_position_is_not_replaced_by_region_fallback():
    caps = ImageStructuredCapabilities(
        multi_character=True, max_character_prompts=6, character_region_fallback=True
    )
    page = render_drawing_plan_page(_v2_plan(), "pg1", capabilities=caps)
    assert any(e["code"] == "character_positioning_unsupported" for e in page.unsupported)
    assert page.semantics.characters[0].region is None


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("visual", {"kind": "output", "output_version_id": "outv_reference"},
         "panel_visual_rendering_unsupported"),
        ("lettering", {"mode": "overlay"}, "lettering_overlay_unsupported"),
        ("lettering", {"mode": "generated", "writing_mode": "vertical-rl"},
         "lettering_style_unsupported"),
    ],
)
def test_saved_but_unconnected_metadata_is_not_silently_rendered(field, value, code):
    plan = _v2_plan()
    panel = plan["pages"][0]["panels"][0]
    if field == "lettering":
        panel["dialogues"][0]["lettering"] = value
    else:
        panel[field] = value
    assert validate_drawing_plan(plan)["valid"]
    rendered = render_drawing_plan_page(plan, "pg1", capabilities=CAPABILITIES)
    assert any(e["code"] == code for e in rendered.unsupported)
    if field == "lettering" and value["mode"] == "overlay":
        assert "Text: 「行こう」" not in rendered.semantics.characters[0].prompt


def test_generated_lettering_without_style_keeps_existing_dialogue_rendering():
    plan = _v2_plan()
    plan["pages"][0]["panels"][0]["dialogues"][0]["lettering"] = {"mode": "generated"}
    rendered = render_drawing_plan_page(plan, "pg1", capabilities=CAPABILITIES)
    assert not rendered.unsupported
    assert "Text: 「行こう」" in rendered.semantics.characters[0].prompt
