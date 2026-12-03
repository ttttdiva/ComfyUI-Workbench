"""Stage C（Storyboard planner）の壊れたJSONの扱い（fakeのみ）。"""

from __future__ import annotations

import json

import pytest
from generation_studio.storyboard_planner import (
    PromptStoreStoryboardProvider,
    StoryboardPlannerRequest,
    StoryboardPlannerValidationError,
    _parse_storyboard_proposal_json,
)

from tests.backend.test_storyboard_planner import (
    _FakeSceneRepairPromptStore,
    _proposal,
    _storyboard_scope,
)


def test_stray_closer_before_array_end_is_dropped():
    # E2E rerun2 のStage C出力と同じ形（各sceneの constraints 末尾に余分な "}"）。
    raw = '{"scenes":[{"ordinal":1,"constraints":["a","b"}]},{"ordinal":2,"constraints":["c"}]}]}'
    parsed = _parse_storyboard_proposal_json(raw)
    assert [scene["constraints"] for scene in parsed["scenes"]] == [["a", "b"], ["c"]]


def test_brackets_inside_strings_are_not_touched():
    parsed = _parse_storyboard_proposal_json('{"s":"}] {[","x":[1}]}')
    assert parsed == {"s": "}] {[", "x": [1]}


@pytest.mark.parametrize("raw", ['{"scenes":[{"ordinal":1,', '{"a": }', '{"a":[1}}', "no json"])
def test_other_breakage_still_fails_closed(raw):
    with pytest.raises(StoryboardPlannerValidationError):
        _parse_storyboard_proposal_json(raw)


class _MalformedFirstStore(_FakeSceneRepairPromptStore):
    def _positive_for(self, request) -> str:
        key = str(getattr(request, "idempotency_key", "") or "")
        if key.endswith("-scene-repair"):
            return super()._positive_for(request)
        return '{"scenes":[{"ordinal":1,"title":"x"'


def _request(proposal):
    materials = {
        "location": {"candidate_id": "vpc_loc", "component_revision_id": "vpcr_loc", "label": "room"},
        "character": {"candidate_id": "vpc_char", "component_revision_id": "vpcr_char", "label": "hero"},
        "outfit": {"candidate_id": "vpc_out", "component_revision_id": "vpcr_out", "label": "coat"},
        "emotion": {"candidate_id": "vpc_emo", "component_revision_id": "vpcr_emo", "label": "calm"},
    }
    return StoryboardPlannerRequest(
        storyboard_id=proposal.storyboard_id, base_revision=1, direction="story", scene_count=3,
        provider_id="llp_storyboard_selected", model_id="model_storyboard_selected",
        material_selection=materials, operation_idempotency_key="json-repair-01",
    )


@pytest.mark.asyncio
async def test_malformed_first_plan_queues_one_repair_job():
    proposal = _proposal("seq_json_repair", 1, count=3, proposal_id="sbp_json_repair")
    store = _MalformedFirstStore(proposal)
    store.repair_scene_count = 3
    result = await PromptStoreStoryboardProvider(store, scope=_storyboard_scope("json-repair")).plan_scenes(_request(proposal))
    assert len(result["scenes"]) == 3
    assert len(store.requests) == 2
    assert store.requests[1].idempotency_key == store.requests[0].idempotency_key + "-scene-repair"
    assert "括弧" in store.requests[1].request


@pytest.mark.asyncio
async def test_malformed_repair_output_fails_closed_without_a_third_job():
    proposal = _proposal("seq_json_repair2", 1, count=3, proposal_id="sbp_json_repair2")
    store = _MalformedFirstStore(proposal)
    store._positive_for = lambda request: '{"scenes":[{"ordinal":1,'
    with pytest.raises(StoryboardPlannerValidationError) as caught:
        await PromptStoreStoryboardProvider(store, scope=_storyboard_scope("json-repair2")).plan_scenes(_request(proposal))
    assert caught.value.code == "invalid_storyboard_proposal"
    assert len(store.requests) == 2
    json.dumps(caught.value.args)


def test_context_prose_list_is_joined_into_text():
    # E2E rerun3 のStage C出力と同じ形（context.quality_constraints が文字列配列）。
    from generation_studio.storyboard_planner import StoryboardReusableCharacterContext

    context = StoryboardReusableCharacterContext.model_validate(
        {"quality_constraints": ["high detail", " soft lighting ", ""], "globalStyle": ["anime", "pastel"]}
    )
    assert context.quality_constraints == "high detail, soft lighting"
    assert context.global_style == "anime, pastel"


def test_context_list_with_non_strings_or_id_fields_still_fails():
    from generation_studio.storyboard_planner import StoryboardReusableCharacterContext

    with pytest.raises(ValueError):
        StoryboardReusableCharacterContext.model_validate({"quality_constraints": ["ok", 3]})
    with pytest.raises(ValueError):
        StoryboardReusableCharacterContext.model_validate({"character_id": ["chr_a", "chr_b"]})


def test_proposal_with_list_quality_constraints_validates():
    from generation_studio.storyboard_planner import validate_storyboard_planner_proposal

    raw = _proposal("seq_ctx_list", 3).model_dump(mode="json")
    raw["context"] = {**dict(raw.get("context") or {}), "quality_constraints": ["high detail", "natural anatomy"]}
    proposal = validate_storyboard_planner_proposal(raw)
    assert proposal.context.quality_constraints == "high detail, natural anatomy"


class _ExtraTopLevelStore(_FakeSceneRepairPromptStore):
    def _positive_for(self, request) -> str:
        payload = self.proposal.model_dump(mode="json")
        payload["notes"] = "SECRET memo"
        return json.dumps(payload, ensure_ascii=False)


@pytest.mark.asyncio
async def test_unknown_top_level_field_from_llm_is_dropped(caplog):
    """run 6: Stage C 出力の最上位に未知フィールドがあり extra_forbidden で計画ごと失敗した。"""
    from generation_studio.storyboard_planner import validate_storyboard_planner_proposal

    proposal = _proposal("seq_extra_top", 1, count=3, proposal_id="sbp_extra_top")
    store = _ExtraTopLevelStore(proposal)
    result = await PromptStoreStoryboardProvider(store, scope=_storyboard_scope("extra-top")).plan_scenes(_request(proposal))
    assert "notes" not in result
    validated = validate_storyboard_planner_proposal(result, storyboard_id="seq_extra_top", scene_count=3, base_revision=1)
    assert len(validated.scenes) == 3
    assert "names=notes" in caplog.text and "SECRET" not in caplog.text


def test_dropping_unknown_fields_keeps_other_errors_fail_closed():
    from generation_studio.storyboard_planner import _drop_unknown_top_level_fields, validate_storyboard_planner_proposal

    raw = _proposal("seq_extra_top2", 3).model_dump(mode="json")
    raw["notes"] = "x"
    raw["base_revision"] = 0
    cleaned = _drop_unknown_top_level_fields(raw)
    assert "notes" not in cleaned
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(cleaned)


class _MalformedItemIdStore(_FakeSceneRepairPromptStore):
    def _positive_for(self, request) -> str:
        payload = self.proposal.model_dump(mode="json")
        for index, scene in enumerate(payload["scenes"]):
            scene["item_id"] = f"scene_{index + 1}"
        return json.dumps(payload, ensure_ascii=False)


@pytest.mark.asyncio
async def test_malformed_scene_item_ids_from_llm_are_dropped(caplog):
    """run 7: Stage C 出力の scene.item_id が sqi_ 形式でなく value_error で計画ごと失敗した。"""
    from generation_studio.storyboard_planner import validate_storyboard_planner_proposal

    proposal = _proposal("seq_bad_item_ids", 1, count=3, proposal_id="sbp_bad_item_ids")
    store = _MalformedItemIdStore(proposal)
    result = await PromptStoreStoryboardProvider(store, scope=_storyboard_scope("bad-item-ids")).plan_scenes(_request(proposal))
    validated = validate_storyboard_planner_proposal(result, storyboard_id="seq_bad_item_ids", scene_count=3, base_revision=1)
    assert [scene.item_id for scene in validated.scenes] == [None, None, None]
    assert "malformed scene item ids: count=3" in caplog.text


def test_scene_item_id_validator_still_rejects_malformed_ids_at_boundary():
    from generation_studio.storyboard_planner import validate_storyboard_planner_proposal

    raw = _proposal("seq_bad_item_ids2", 3).model_dump(mode="json")
    raw["scenes"][0]["item_id"] = "scene_1"
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(raw)
