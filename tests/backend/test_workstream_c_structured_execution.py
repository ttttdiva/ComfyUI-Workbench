"""Focused Workstream C worker-lineage and Sequence execution checks."""

from __future__ import annotations

from copy import deepcopy

import pytest

from apps.worker.runner import _variation_lineage
from generation_studio.scenario import ImageSelectionSnapshot
from generation_studio.sequence import (
    InMemorySequenceStore,
    SequenceService,
    SequenceSnapshot,
)
from generation_studio.variation_program import (
    CompiledPromptFrame,
    CompiledPromptFrameSlot,
    CompiledPromptSection,
    CompiledPromptStructure,
    canonical_compiled_prompt_frame_projection,
    RenderedPromptAtom,
)


_CHECKSUM = "a" * 64
_COMPONENT_CHECKSUM = "b" * 64
_COMPONENT_ID = "vpc_c_structured01"
_REVISION_ID = "vpcr_c_structured01"


def _placement() -> dict[str, object]:
    # x=0 is a valid normalized region boundary and must not be rejected by
    # worker-side finite-number validation.
    return {
        "center": {"x": 0.0, "y": 0.5},
        "region": {"x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0},
    }


def _atom(text: str, *, atom_key: str, channel: str = "positive") -> dict[str, object]:
    return {
        "atom_key": atom_key,
        "text": text,
        "category": "character" if channel == "positive" else "negative",
        "weight": 1.0,
        "channel": channel,
        "component_id": _COMPONENT_ID,
        "component_revision_id": _REVISION_ID,
        "component_checksum": _COMPONENT_CHECKSUM,
        "stage_id": "character",
        "slot_index": 0,
        "frame_index": 0,
        "rule_id": "",
        "labels": [],
        "suppressed": False,
    }


def _member() -> dict[str, object]:
    return {
        "stage_id": "character",
        "role_id": "character",
        "slot_index": 0,
        "component_id": _COMPONENT_ID,
        "component_revision_id": _REVISION_ID,
        "namespace_path": "characters/aoi",
        "component_checksum": _COMPONENT_CHECKSUM,
        "locked": True,
        "score": 1.0,
    }


def _structured() -> dict[str, object]:
    placement = _placement()
    return {
        "common": {
            "scope": "common",
            "slot_index": None,
            "placement": None,
            "renderer_target": "stable_diffusion",
            "renderer_version": "typed-prompt-v1",
            "positive_atoms": [],
            "negative_atoms": [],
        },
        "slots": [
            {
                "scope": "slot",
                "slot_index": 0,
                "placement": placement,
                "renderer_target": "stable_diffusion",
                "renderer_version": "typed-prompt-v1",
                "positive_atoms": [_atom("aoi", atom_key="aoi")],
                "negative_atoms": [_atom("blur", atom_key="blur", channel="negative")],
            }
        ],
        "renderer_target": "stable_diffusion",
        "renderer_version": "typed-prompt-v1",
    }


def _frame() -> dict[str, object]:
    placement = _placement()
    positive = _atom("walk left", atom_key="walk-left")
    negative = _atom("artifact", atom_key="artifact", channel="negative")
    return {
        "frame_index": 0,
        "source_order": 1,
        "frame_id": "pose_frame_0",
        "pose_frame_checksum": _CHECKSUM,
        "structured": _structured(),
        "common_positive_atoms": [positive],
        "common_negative_atoms": [negative],
        "common_positive_prompt": "walk left",
        "common_negative_prompt": "artifact",
        "slot_overrides": [
            {
                "slot_index": 0,
                "placement": placement,
                "positive_atoms": [positive],
                "negative_atoms": [negative],
                "positive_prompt": "walk left",
                "negative_prompt": "artifact",
            }
        ],
        "placements": [placement],
        "shared_revision_pins": [
            {
                key: _member()[key]
                for key in (
                    "stage_id",
                    "role_id",
                    "slot_index",
                    "component_id",
                    "component_revision_id",
                    "component_checksum",
                    "namespace_path",
                    "locked",
                    "score",
                )
            }
        ],
        "fired_rules": [],
        "visibility_traces": [],
        "backtracking_traces": [],
    }


def _lineage() -> dict[str, object]:
    member = _member()
    member.update({"label": "Aoi", "selection_mode": "fixed"})
    return {
        "schema_version": "2.0",
        "preview_id": "vpre_c_structured01",
        "combination_id": "vcom_c_structured01",
        "program_id": "vpg_c_structured01",
        "program_revision_id": "vpgr_c_structured01",
        "prompt_schema_id": "vps_c_structured01",
        "prompt_schema_revision_id": "vpsr_c_structured01",
        "program_checksum": _CHECKSUM,
        "prompt_schema_checksum": _CHECKSUM,
        "combination_checksum": _CHECKSUM,
        "compiled_plan_checksum": _CHECKSUM,
        "compiler_version": "prompt-program-v2",
        "master_seed": 7,
        "sample_seed": 11,
        "trace_checksum": _CHECKSUM,
        "ordinal": 0,
        "party_size": 1,
        "pose_frame_index": 0,
        "pose_frame_id": "pose_frame_0",
        "pose_frame_checksum": _CHECKSUM,
        "renderer_target": "stable_diffusion",
        "renderer_version": "typed-prompt-v1",
        "placements": [_placement()],
        "structured_prompt": _structured(),
        "rule_traces": [],
        "visibility_traces": [],
        "backtracking_traces": [],
        "frames": [_frame()],
        "shared_revision_pins": [_member()],
        "ordinal": 0,
        "members": [
            {
                **{
                    key: member[key]
                for key in (
                    "stage_id",
                    "role_id",
                    "slot_index",
                    "component_id",
                    "component_revision_id",
                    "component_checksum",
                    "namespace_path",
                    "score",
                )
                },
                "label": "Aoi",
                "selection_mode": "fixed",
            }
        ],
        "pinned_fragments": [],
    }


def test_structured_v2_lineage_is_sanitized_without_quarantine_fields() -> None:
    safe = _variation_lineage({"variation_lineage": _lineage()})

    assert safe is not None
    assert safe["renderer_target"] == "stable_diffusion"
    assert safe["frames"][0]["frame_id"] == "pose_frame_0"
    assert safe["frames"][0]["slot_overrides"][0]["positive_atoms"][0]["text"] == "walk left"
    assert safe["shared_revision_pins"][0]["component_checksum"] == _COMPONENT_CHECKSUM


@pytest.mark.parametrize(
    "mutate",
    [
        lambda value: value.update({"unknown_private_key": True}),
        lambda value: value["frames"][0].update({"raw_graph": {"1": {}}}),
        lambda value: value["frames"][0]["slot_overrides"][0].update({"node_id": "1"}),
    ],
)
def test_structured_v2_lineage_rejects_unknown_fields(mutate) -> None:  # type: ignore[no-untyped-def]
    value = deepcopy(_lineage())
    mutate(value)

    with pytest.raises(ValueError, match="private|unknown"):
        _variation_lineage({"variation_lineage": value})


def test_sequence_recompiles_compiled_frame_and_keeps_variation_provenance_setting() -> None:
    placement = {
        "center": {"x": 0.0, "y": 0.5},
        "region": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
    }
    shared_atom = RenderedPromptAtom(
        atom_key="hero",
        text="hero",
        category="character",
        component_id="vpc_c_structured01",
        component_revision_id="vpcr_c_structured01",
        component_checksum=_COMPONENT_CHECKSUM,
        stage_id="character",
        slot_index=0,
    )
    frame_atom = RenderedPromptAtom(
        atom_key="step",
        text="step left",
        category="character",
        component_id="vpc_c_structured01",
        component_revision_id="vpcr_c_structured01",
        component_checksum=_COMPONENT_CHECKSUM,
        stage_id="pose",
        slot_index=0,
        frame_index=0,
    )
    negative_atom = RenderedPromptAtom(
        atom_key="blur",
        text="blur",
        category="negative",
        channel="negative",
        component_id="vpc_c_structured01",
        component_revision_id="vpcr_c_structured01",
        component_checksum=_COMPONENT_CHECKSUM,
        stage_id="character",
        slot_index=0,
    )
    typed_placement = {
        "center": placement["center"],
        "region": placement["region"],
    }
    section = CompiledPromptSection(
        scope="slot",
        slot_index=0,
        placement=typed_placement,
        renderer_target="stable_diffusion",
        renderer_version="typed-prompt-v1",
        positive_atoms=(shared_atom, frame_atom),
        negative_atoms=(negative_atom,),
    )
    structured = CompiledPromptStructure(
        common=CompiledPromptSection(
            scope="common",
            renderer_target="stable_diffusion",
            renderer_version="typed-prompt-v1",
        ),
        slots=(section,),
        renderer_target="stable_diffusion",
        renderer_version="typed-prompt-v1",
    )
    frame = CompiledPromptFrame(
        frame_index=0,
        source_order=1,
        frame_id="pose_frame_0",
        pose_frame_checksum=_CHECKSUM,
        structured=structured,
        common_positive_atoms=(frame_atom,),
        slot_overrides=(
            CompiledPromptFrameSlot(
                slot_index=0,
                placement=typed_placement,
                positive_atoms=(frame_atom,),
            ),
        ),
        placements=(typed_placement,),
    )
    item_id = "sqi_c_structured01"
    sequence_id = "seq_c_structured01"
    sequence = SequenceSnapshot(
        id=sequence_id,
        image_model_selection_id="ims_c_structured01",
        provenance={"variation": {"frames": [canonical_compiled_prompt_frame_projection(frame)]}},
        items=(
            {
                "item_id": item_id,
                "ordinal": 1,
                "title": "Frame 1",
                "description": "Frame 1",
                "visual_prompt": "frame display projection",
                "dialogue": "(no dialogue)",
                "overrides": {
                    "variation_frame_provenance": {
                        "schema_version": "variation-sequence.v1",
                        "frame_id": frame.frame_id,
                        "frame_index": frame.frame_index,
                        "pose_frame_checksum": _CHECKSUM,
                        "compiled_frame": canonical_compiled_prompt_frame_projection(frame),
                    }
                },
            },
        ),
    )
    captured = []
    selection = ImageSelectionSnapshot(
        image_model_selection_id="ims_c_structured01",
        executor_kind="comfy",
        model_id="imd_c_structured01",
        settings={},
    )

    service = SequenceService(
        store=InMemorySequenceStore(sequences={sequence_id: sequence}),
        selection_resolver={selection.image_model_selection_id: selection},
        run_queue_hook=lambda request: captured.append(request) or {"run_id": "run_c_structured01"},
    )
    saved = service.generate_item(sequence_id, item_id, operation_idempotency_key="sequence-c-structured-01")

    request = saved.items[0].latest_run.request
    assert len(captured) == 1
    assert request.image_semantics.characters[0].prompt == "hero, step left"
    assert request.image_semantics.characters[0].negative_prompt == "blur"
    assert request.image_semantics.characters[0].position.x == 0.0
    assert request.generation_settings["variation_frame_provenance"]["frame_id"] == "pose_frame_0"
    assert "compiled_frame" not in request.generation_settings["variation_frame_provenance"]
