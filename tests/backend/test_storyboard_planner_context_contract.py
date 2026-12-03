"""G follow-up: input-only catalog vs output reusable context contract.

Real local v4 acceptance failed with ``context.character_candidates``
``extra_forbidden``: the planner prompt mentioned ``character_candidates``
even when no Character was supplied, so the model echoed an empty
``character_candidates: []`` into the output ``context``.  These tests pin
the split contract:

* the prompt lists the exact output ``context`` fields and only mentions
  the resolution sentence when a Character was actually supplied;
* an empty input-only echo is repaired (bounded, pins unchanged);
* a non-empty echo, an echo of a supplied input, an unknown field, and
  more echoes than the bound are all rejected (fail closed).
"""

from __future__ import annotations

import json

import pytest
from generation_studio.storyboard_planner import (
    _OUTPUT_CONTEXT_FIELDS,
    PromptStoreStoryboardProvider,
    StoryboardCharacterCandidate,
    StoryboardPlannerRequest,
    StoryboardPlannerValidationError,
    StoryboardReusableCharacterContext,
    _repair_empty_input_only_context_fields,
    validate_storyboard_planner_proposal,
)

from tests.backend.test_storyboard_planner import (
    _FakeSceneRepairPromptStore,
    _pose_materials,
    _proposal,
    _storyboard_scope,
)

_MATERIALS = {
    "location": {
        "candidate_id": "vpc_loc",
        "component_revision_id": "vpcr_loc",
        "label": "room",
    },
    "character": {
        "candidate_id": "vpc_char",
        "component_revision_id": "vpcr_char",
        "label": "hero",
    },
    "outfit": {
        "candidate_id": "vpc_out",
        "component_revision_id": "vpcr_out",
        "label": "coat",
    },
    "emotion": {
        "candidate_id": "vpc_emo",
        "component_revision_id": "vpcr_emo",
        "label": "calm",
    },
}

_CANDIDATE = {
    "character_id": "chr_aoi",
    "name": "Aoi",
    "canonical_tag": "aoi",
    "aliases": ["Aoi"],
    "works": [],
    "identity_component_refs": [],
}

_OUTPUT_FIELD_LIST = (
    "character_name, character_id, character_alias, aliases, base_positive, "
    "base_negative, global_style, invariant_outfit, baseline_emotion, "
    "quality_constraints, identity_component_refs"
)


def _request(proposal, **kwargs) -> StoryboardPlannerRequest:
    return StoryboardPlannerRequest(
        storyboard_id=proposal.storyboard_id,
        base_revision=1,
        direction="story",
        scene_count=3,
        provider_id="llp_storyboard_selected",
        model_id="model_storyboard_selected",
        material_selection=_MATERIALS,
        operation_idempotency_key="ctx-contract-01",
        **kwargs,
    )


class _EchoContextStore(_FakeSceneRepairPromptStore):
    """Return the proposal with a doctored output context (v4 shape)."""

    def __init__(self, proposal, context_patch) -> None:
        super().__init__(proposal)
        self.context_patch = context_patch

    def _positive_for(self, request) -> str:
        payload = self.proposal.model_dump(mode="json")
        payload["context"] = {**payload["context"], **self.context_patch}
        return json.dumps(payload, ensure_ascii=False)


def test_output_context_fields_match_the_model():
    assert tuple(_OUTPUT_CONTEXT_FIELDS) == tuple(StoryboardReusableCharacterContext.model_fields)


def test_prompt_without_character_omits_resolution_sentence():
    request = _request(_proposal("seq_ctx_prompt", 1, count=3))
    text = PromptStoreStoryboardProvider._prompt(request)
    assert "When character_candidates are supplied" not in text
    assert "No character candidates are supplied in this request." in text
    assert f"The output context contains only these fields: {_OUTPUT_FIELD_LIST}." in text
    assert "never put them in the output context" in text
    assert "Do not return character_resolution or character_proposal" in text


def test_prompt_with_candidates_keeps_resolution_sentence():
    request = _request(
        _proposal("seq_ctx_prompt_cand", 1, count=3),
        character_candidates=[StoryboardCharacterCandidate.model_validate(_CANDIDATE)],
    )
    text = PromptStoreStoryboardProvider._prompt(request)
    assert "When character_candidates are supplied" in text
    assert "explicit_character_id always wins" in text
    assert (
        "Put resolution results only in character_resolution, character_proposal, "
        "context.character_id and context.identity_component_refs." in text
    )
    assert f"The output context contains only these fields: {_OUTPUT_FIELD_LIST}." in text
    assert "never put them in the output context" in text
    assert "No character candidates are supplied" not in text


def test_repair_prompt_without_character_lists_output_fields():
    request = _request(_proposal("seq_ctx_repair_prompt", 1, count=3))
    text = PromptStoreStoryboardProvider._scene_repair_prompt(
        request, frozen_base_revision=1, material_digest="a" * 64
    )
    assert "When character_candidates are supplied" not in text
    assert "No character candidates are supplied in this request." in text
    assert f"The output context contains only these fields: {_OUTPUT_FIELD_LIST}." in text


@pytest.mark.asyncio
async def test_empty_character_candidates_echo_is_repaired(caplog):
    """v4 shape: no Character supplied, model echoes ``[]`` into context."""
    proposal = _proposal("seq_ctx_empty_echo", 1, count=3, proposal_id="sbp_ctx_empty")
    store = _EchoContextStore(proposal, {"character_candidates": []})
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("ctx-empty")
    ).plan_scenes(_request(proposal))
    assert "character_candidates" not in result["context"]
    assert "dropped empty input-only context fields: count=1" in caplog.text
    assert "names=character_candidates" in caplog.text
    validated = validate_storyboard_planner_proposal(
        result, storyboard_id="seq_ctx_empty_echo", scene_count=3, base_revision=1
    )
    assert len(validated.scenes) == 3


@pytest.mark.asyncio
async def test_camelcase_empty_candidates_echo_is_repaired():
    proposal = _proposal("seq_ctx_camel_echo", 1, count=3, proposal_id="sbp_ctx_camel")
    store = _EchoContextStore(proposal, {"characterCandidates": []})
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("ctx-camel")
    ).plan_scenes(_request(proposal))
    assert "characterCandidates" not in result["context"]
    validated = validate_storyboard_planner_proposal(
        result, storyboard_id="seq_ctx_camel_echo", scene_count=3, base_revision=1
    )
    assert len(validated.scenes) == 3


@pytest.mark.asyncio
async def test_nonempty_character_candidates_echo_fails_closed():
    """A copied/fabricated catalog must never be silently dropped."""
    proposal = _proposal("seq_ctx_nonempty", 1, count=3, proposal_id="sbp_ctx_nonempty")
    store = _EchoContextStore(proposal, {"character_candidates": [_CANDIDATE]})
    with pytest.raises(StoryboardPlannerValidationError) as caught:
        await PromptStoreStoryboardProvider(
            store, scope=_storyboard_scope("ctx-nonempty")
        ).plan_scenes(_request(proposal))
    assert "non-empty input-only character_candidates" in str(caught.value)
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_echo_of_supplied_candidates_fails_closed():
    """Echoing back an input the request actually supplied is a pin change."""
    proposal = _proposal("seq_ctx_supplied", 1, count=3, proposal_id="sbp_ctx_supplied")
    store = _EchoContextStore(proposal, {"character_candidates": []})
    request = _request(
        proposal,
        character_candidates=[StoryboardCharacterCandidate.model_validate(_CANDIDATE)],
    )
    with pytest.raises(StoryboardPlannerValidationError) as caught:
        await PromptStoreStoryboardProvider(
            store, scope=_storyboard_scope("ctx-supplied")
        ).plan_scenes(request)
    assert "echoed input-only character_candidates" in str(caught.value)


def test_unknown_context_field_still_fails_closed_at_boundary():
    raw = _proposal("seq_ctx_unknown", 3).model_dump(mode="json")
    raw["context"] = {**raw["context"], "mystery_field": 1}
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(raw)


def test_repair_cap_refuses_six_echoes():
    """Bound: at most one repair per input-only field (3); six is refused."""
    request = _request(_proposal("seq_ctx_cap", 1, count=3))
    raw = {
        "context": {
            "character_candidates": [],
            "characterCandidates": [],
            "character_query": "",
            "characterQuery": "",
            "explicit_character_id": None,
            "explicitCharacterId": "",
        }
    }
    assert _repair_empty_input_only_context_fields(raw, request) == 0
    assert len(raw["context"]) == 6
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(
            _proposal("seq_ctx_cap", 3).model_dump(mode="json") | {"context": raw["context"]}
        )


def test_pose_materials_prompt_still_carries_pose_identity():
    request = StoryboardPlannerRequest(
        storyboard_id="seq_ctx_pose",
        base_revision=1,
        direction="a quiet story",
        scene_count=2,
        material_selection=_pose_materials(),
    )
    text = PromptStoreStoryboardProvider._prompt(request)
    assert "vpc_pose" in text
    assert "uses_drawn_pose" in text
    assert "No character candidates are supplied in this request." in text
