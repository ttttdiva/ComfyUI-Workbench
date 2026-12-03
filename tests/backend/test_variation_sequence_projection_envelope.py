from __future__ import annotations

from copy import deepcopy

import pytest

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.variation_program_routes import _plan_combinations
from generation_studio.storyboard_planner import (
    StoryboardPlannerError,
    project_variation_frames_to_sequence_payload,
)
from generation_studio.variation_program import (
    CompiledPromptFrame,
    canonical_compiled_prompt_frame_projection,
    canonical_prompt_program_member_projection,
)

from .test_variation_sequence_execution import _plan_with_two_frames


def test_projection_keeps_compiled_frame_envelope_and_shared_pins_from_saved_plan() -> None:
    plan = _plan_with_two_frames()
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(
            prompt="manual base",
            image_model_selection_id="ims_projection_envelope",
        ),
        master_seed=7,
    )[0]
    saved_combination = {
        "combination_id": "combination_projection_envelope",
        "compiled_plan_json": combination["compiled_plan_json"],
    }

    projected = project_variation_frames_to_sequence_payload(saved_combination)
    expected_frames = combination["compiled_plan_json"]["frames"]
    assert [item["overrides"]["variation_frame_provenance"]["frame_id"] for item in projected["items"]] == [
        frame["frame_id"] for frame in expected_frames
    ]

    expected_pins = [
        canonical_prompt_program_member_projection(pin)
        for pin in plan.frames[0].shared_revision_pins
    ]
    for item, expected_frame in zip(projected["items"], expected_frames):
        provenance = item["overrides"]["variation_frame_provenance"]
        assert provenance["frame_index"] == expected_frame["frame_index"]
        assert provenance["source_order"] == expected_frame["source_order"]
        assert provenance["pose_frame_checksum"] == expected_frame["pose_frame_checksum"]
        assert provenance["compiled_frame"] == expected_frame
        assert provenance["compiled_frame"]["structured"]["common"] == expected_frame["structured"]["common"]
        assert provenance["compiled_frame"]["structured"]["slots"] == expected_frame["structured"]["slots"]
        assert provenance["compiled_frame"]["slot_overrides"] == expected_frame["slot_overrides"]
        assert provenance["compiled_frame"]["placements"] == expected_frame["placements"]
        assert provenance["shared_revision_pins"] == expected_pins

    assert projected["provenance"]["variation"]["shared_revision_pins"] == expected_pins
    assert [frame["compiled_frame"] for frame in projected["provenance"]["variation"]["frames"]] == expected_frames
    assert [frame["shared_revision_pins"] for frame in projected["provenance"]["variation"]["frames"]] == [expected_pins] * len(expected_frames)


def test_projection_preserves_common_slot_negatives_and_placements() -> None:
    plan = _plan_with_two_frames()
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="manual base", image_model_selection_id="ims_projection_typed"),
        master_seed=7,
    )[0]
    frames = deepcopy(combination["compiled_plan_json"]["frames"])
    for index, frame in enumerate(frames):
        common_negative = {
            "atom_key": f"common-negative-{index}",
            "text": "no blur",
            "category": "extra",
            "channel": "negative",
        }
        slot_negative = {
            "atom_key": f"slot-negative-{index}",
            "text": "no cropped hands",
            "category": "extra",
            "channel": "negative",
        }
        frame["structured"]["common"]["negative_atoms"] = [common_negative]
        frame["structured"]["slots"][0]["negative_atoms"] = [slot_negative]
        frame["common_negative_atoms"] = [common_negative]
        frame["common_negative_prompt"] = "no blur"
        frame["slot_overrides"][0]["negative_atoms"] = [slot_negative]
        frame["slot_overrides"][0]["negative_prompt"] = "no cropped hands"

    projected = project_variation_frames_to_sequence_payload(
        {"combination_id": "combination_projection_typed", "compiled_plan_json": {"frames": frames}}
    )

    for item, raw_frame in zip(projected["items"], frames):
        expected_frame = canonical_compiled_prompt_frame_projection(CompiledPromptFrame.model_validate(raw_frame))
        provenance = item["overrides"]["variation_frame_provenance"]
        assert provenance["compiled_frame"] == expected_frame
        assert provenance["compiled_frame"]["structured"]["common"]["negative_atoms"]
        assert provenance["compiled_frame"]["structured"]["slots"][0]["negative_atoms"]
        assert provenance["compiled_frame"]["slot_overrides"][0]["negative_atoms"]
        assert provenance["compiled_frame"]["placements"] == expected_frame["placements"]
        assert provenance["shared_revision_pins"]
        assert "no blur" in item["negative_prompt"]
        assert "no cropped hands" in item["negative_prompt"]


def test_projection_rejects_variation_frame_aliases() -> None:
    plan = _plan_with_two_frames()
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="manual base", image_model_selection_id="ims_projection_alias_reject"),
        master_seed=7,
    )[0]
    frames = deepcopy(combination["compiled_plan_json"]["frames"])
    frames[0]["common_nodes"] = frames[0]["common_positive_atoms"]

    with pytest.raises(StoryboardPlannerError, match="non-canonical"):
        project_variation_frames_to_sequence_payload(
            {"combination_id": "combination_projection_alias_reject", "compiled_plan_json": {"frames": frames}}
        )


def test_projection_orders_typed_frames_by_server_source_order() -> None:
    plan = _plan_with_two_frames()
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="manual base", image_model_selection_id="ims_projection_order"),
        master_seed=7,
    )[0]
    saved_combination = {"combination_id": "combination_projection_order", "compiled_plan_json": deepcopy(combination["compiled_plan_json"])}
    saved_combination["compiled_plan_json"]["frames"] = list(reversed(saved_combination["compiled_plan_json"]["frames"]))

    projected = project_variation_frames_to_sequence_payload(saved_combination)

    assert [item["overrides"]["variation_frame_provenance"]["frame_id"] for item in projected["items"]] == [
        "frame-left",
        "frame-right",
    ]


def test_projection_rejects_raw_fields_inside_compiled_frame() -> None:
    plan = _plan_with_two_frames()
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="manual base", image_model_selection_id="ims_projection_invalid"),
        master_seed=7,
    )[0]
    saved_combination = {
        "combination_id": "combination_projection_invalid",
        "compiled_plan_json": deepcopy(combination["compiled_plan_json"]),
    }
    saved_combination["compiled_plan_json"]["frames"][0]["raw_graph"] = {"1": {"class_type": "LoadImage"}}

    with pytest.raises(StoryboardPlannerError, match="invalid compiled frame"):
        project_variation_frames_to_sequence_payload(saved_combination)


def test_projection_uses_structured_sections_for_legacy_display_projection() -> None:
    plan = _plan_with_two_frames()
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="manual base", image_model_selection_id="ims_projection_structured"),
        master_seed=7,
    )[0]
    frames = deepcopy(combination["compiled_plan_json"]["frames"])
    for frame in frames:
        for key in (
            "common_positive_atoms",
            "common_negative_atoms",
            "common_positive_prompt",
            "common_negative_prompt",
            "slot_overrides",
            "placements",
        ):
            frame.pop(key, None)

    projected = project_variation_frames_to_sequence_payload(
        {"combination_id": "combination_projection_structured", "compiled_plan_json": {"frames": frames}}
    )

    assert projected["items"][0]["visual_prompt"]
    assert projected["items"][0]["negative_prompt"] == ""
