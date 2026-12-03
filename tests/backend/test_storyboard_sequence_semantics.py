from __future__ import annotations

import copy

import pytest

from generation_studio.scenario import ImageSelectionSnapshot
from generation_studio.sequence import InMemorySequenceStore, SequenceError, SequenceService
from generation_studio.storyboard_planner import (
    STORYBOARD_PLANNER_CONTRACT_VERSION,
    StoryboardPlannerProposal,
    apply_storyboard_planner_proposal,
)


class _SelectionResolver:
    def resolve(self, selection_id: str) -> ImageSelectionSnapshot:
        return ImageSelectionSnapshot(
            image_model_selection_id=selection_id,
            executor_kind="fake",
            provider_id="fake",
            provider_model_id="fake-model",
            settings={"steps": 8},
        )


def _proposal(sequence_id: str, revision: int) -> StoryboardPlannerProposal:
    return StoryboardPlannerProposal.model_validate(
        {
            "proposal_id": "sbp_semantics_01",
            "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
            "storyboard_id": sequence_id,
            "base_revision": revision,
            "requested_scene_count": 1,
            "direction": "window scene",
            "context": {"characterName": "Aoi", "basePositive": "Aoi"},
            "scenes": [
                {
                    "ordinal": 1,
                    "title": "Window",
                    "description": "A quiet window scene",
                    "dynamicTags": ["standing", "window"],
                    "poseAction": "looking outside",
                    "expression": "calm",
                    "compositionCamera": "medium shot",
                    "environmentBackground": "studio",
                    "negativeDelta": ["watermark"],
                    "placement": "center",
                }
            ],
        }
    )


def test_storyboard_typed_envelope_is_run_authority_over_display_projection() -> None:
    store = InMemorySequenceStore()
    captured = []
    service = SequenceService(
        store=store,
        selection_resolver=_SelectionResolver(),
        run_queue_hook=lambda request: captured.append(request) or {"run_id": "run_storyboard_semantics"},
    )
    sequence = service.create(
        {
            "id": "seq_storyboard_semantics",
            "image_model_selection_id": "ims_storyboard_semantics",
            "items": [
                {
                    "item_id": "sqi_storyboard_semantics",
                    "title": "Draft",
                    "description": "Draft",
                    "visual_prompt": "draft",
                }
            ],
        }
    )
    applied = service.apply_storyboard_proposal(
        sequence.id,
        _proposal(sequence.id, sequence.revision),
        revision=sequence.revision,
    )
    envelope = applied.items[0].overrides["storyboard_planner_scene.v1"]
    assert envelope["schema_version"] == "storyboard_planner_scene.v1"
    assert envelope["delta"]["pose_action"] == "looking outside"

    # Simulate a stale display/cache projection without adding a human edit
    # marker. The subsequent Run must recompile the typed delta.
    tampered_item = applied.items[0].model_copy(
        update={
            "title": "DISPLAY_ONLY_TITLE_SENTINEL",
            "visual_prompt": "DISPLAY_ONLY_PROMPT_SENTINEL",
            "negative_prompt": "DISPLAY_ONLY_NEGATIVE_SENTINEL",
        },
        deep=True,
    )
    service.save(applied.model_copy(update={"items": (tampered_item,)}, deep=True))
    generated = service.generate_item(sequence.id, tampered_item.item_id)
    request = captured[0]

    assert "DISPLAY_ONLY_PROMPT_SENTINEL" not in request.prompt
    assert "DISPLAY_ONLY_TITLE_SENTINEL" not in request.scene_title
    assert "looking outside" in request.prompt
    assert "watermark" in request.negative_prompt
    assert generated.items[0].latest_run is not None


def test_human_sequence_update_cannot_replace_server_owned_storyboard_envelope() -> None:
    service = SequenceService(store=InMemorySequenceStore())
    sequence = service.create(
        {
            "id": "seq_storyboard_envelope_guard",
            "image_model_selection_id": "ims_storyboard_envelope_guard",
            "items": [{"item_id": "sqi_storyboard_envelope_guard", "title": "Draft", "visual_prompt": "draft"}],
        }
    )
    applied = service.apply_storyboard_proposal(sequence.id, _proposal(sequence.id, sequence.revision))
    item = applied.items[0].model_dump(mode="python")
    tampered_overrides = copy.deepcopy(item["overrides"])
    tampered_overrides["storyboard_planner_scene.v1"]["delta"]["pose_action"] = "tampered"
    item["overrides"] = tampered_overrides
    with pytest.raises(SequenceError, match="server-owned"):
        service.update(
            applied.id,
            {"revision": applied.revision, "items": [item]},
        )


def test_review_edit_on_new_scene_is_keyed_after_server_item_allocation() -> None:
    service = SequenceService(store=InMemorySequenceStore())
    sequence = service.create(
        {
            "id": "seq_storyboard_new_scene_review",
            "image_model_selection_id": "ims_storyboard_new_scene_review",
            "items": [{"item_id": "sqi_storyboard_new_scene", "title": "Existing", "visual_prompt": "existing"}],
        }
    )
    one_scene = _proposal(sequence.id, sequence.revision)
    second_scene = one_scene.scenes[0].model_copy(
        update={"ordinal": 2, "title": "Assistant second scene"}
    )
    canonical = one_scene.model_copy(
        update={"requested_scene_count": 2, "scenes": (one_scene.scenes[0], second_scene)}
    )
    reviewed_second = second_scene.model_copy(update={"title": "Human second scene"})
    reviewed = canonical.model_copy(update={"scenes": (canonical.scenes[0], reviewed_second)})

    projection = apply_storyboard_planner_proposal(
        sequence,
        reviewed,
        canonical_proposal=canonical,
    )
    new_item = projection.snapshot.items[1]
    assert new_item.title == "Human second scene"
    assert new_item.overrides["storyboard_planner_scene.v1"]["human_edits"]["fields"] == ["title"]
    assert projection.snapshot.provenance["human_edits"][new_item.item_id]["fields"] == ["title"]


def test_sequence_service_drops_server_owned_runtime_injection() -> None:
    captured = []
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=_SelectionResolver(),
        run_queue_hook=lambda request: captured.append(request) or {"run_id": "run_runtime_guard"},
    )
    sequence = service.create(
        {
            "id": "seq_runtime_guard",
            "image_model_selection_id": "ims_runtime_guard",
            "items": [{"item_id": "sqi_runtime_guard", "title": "Scene", "visual_prompt": "safe"}],
        }
    )
    service.generate_item(
        sequence.id,
        sequence.items[0].item_id,
        generation_settings={
            "image_semantics": {"characters": [{"prompt": "INJECTED"}]},
            "variation_frame_provenance": {"frame_id": "INJECTED"},
            "steps": 8,
        },
    )
    request = captured[0]
    assert request.image_semantics.characters == ()
    assert "image_semantics" not in request.generation_settings
    assert "variation_frame_provenance" not in request.generation_settings
    assert request.generation_settings["steps"] == 8
