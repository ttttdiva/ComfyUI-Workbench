from __future__ import annotations

import pytest

from generation_studio.sequence import (
    InMemorySequenceStore,
    SequenceError,
    SequenceService,
    _normalize_variation_envelope,
    _normalize_variation_frame_provenance,
)


class _SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "fake",
            "provider_model_id": "fake-model",
            "settings": {"steps": 8},
        }


def test_sequence_generate_recompiles_saved_variation_structured_semantics() -> None:
    captured = []

    def queue(request):
        captured.append(request)
        return {"run_id": "run_variation_sequence", "status": "queued"}

    slot = {
        "scope": "slot",
        "slot_index": 0,
        "placement": {
            "center": {"x": 0.5, "y": 0.5},
            "region": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
        },
        "renderer_target": "stable_diffusion",
        "renderer_version": "typed-prompt-v1",
        "positive_atoms": [{
            "atom_key": "frame-action",
            "text": "weighted action",
            "category": "character",
            "weight": 1.2,
            "channel": "positive",
        }],
        "negative_atoms": [{
            "atom_key": "frame-negative",
            "text": "blur",
            "category": "negative",
            "weight": 1.0,
            "channel": "negative",
        }],
    }
    full_frame = {
        "frame_id": "pose-frame-1",
        "frame_index": 0,
        "source_order": 1,
        "pose_frame_checksum": "a" * 64,
        "structured": {
            "common": {
                "scope": "common",
                "slot_index": None,
                "placement": None,
                "renderer_target": "stable_diffusion",
                "renderer_version": "typed-prompt-v1",
                "positive_atoms": [],
                "negative_atoms": [],
            },
            "slots": [slot],
            "renderer_target": "stable_diffusion",
            "renderer_version": "typed-prompt-v1",
        },
    }
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=_SelectionRegistry(),
        run_queue_hook=queue,
    )
    sequence = service.create({
        "id": "seq_variation_structured",
        "title": "Variation Sequence",
        "image_model_selection_id": "ims_fake",
        "provenance": {
            "variation": {
                "frames": [{
                    "frame_id": "pose-frame-1",
                    "frame_index": 0,
                    "source_order": 1,
                    "pose_frame_checksum": "a" * 64,
                }],
                "shared_revisions": {
                    "frames": [full_frame],
                    "image_semantics": {},
                },
            }
        },
        "items": [{
            "item_id": "sqi_variation_structured",
            "title": "Frame 1",
            "description": "Frame 1",
            "visual_prompt": "weighted action",
            "overrides": {
                "variation_frame_provenance": {
                    "frame_id": "pose-frame-1",
                    "frame_index": 0,
                },
            },
        }],
    })

    generated = service.generate_item(sequence.id, sequence.items[0].item_id)
    request = captured[0]
    assert request.image_semantics.characters[0].prompt == "(weighted action:1.2)"
    assert request.image_semantics.characters[0].negative_prompt == "blur"
    assert request.image_semantics.characters[0].position is not None
    assert request.generation_settings["variation_frame_provenance"]["frame_id"] == "pose-frame-1"
    assert generated.items[0].latest_run is not None


def test_sequence_rejects_browser_variation_graph_metadata() -> None:
    service = SequenceService(store=InMemorySequenceStore())
    with pytest.raises(SequenceError, match="unsupported"):
        service.create(
            {
                "id": "seq_variation_untrusted",
                "provenance": {
                    "variation": {
                        "schema_version": "variation-sequence.v1",
                        "raw_graph": {"7": {"class_type": "SaveImage"}},
                    }
                },
                "items": [{
                    "item_id": "sqi_variation_untrusted",
                    "title": "Frame",
                    "visual_prompt": "safe display text",
                }],
            }
        )


def test_sequence_rejects_retired_variation_projection_aliases() -> None:
    with pytest.raises(SequenceError, match="unsupported"):
        _normalize_variation_envelope({"shared_component_pins": []})
    with pytest.raises(SequenceError, match="not canonical"):
        _normalize_variation_frame_provenance({"compiled_frame": {"common_nodes": []}})
