"""Step 5: 共有16KB判定・few-shot skip定数・日本語指示・修復プロンプトの文脈。"""

from __future__ import annotations

import pytest
from generation_studio import llm
from generation_studio.storyboard_planner import (
    PromptStoreStoryboardProvider,
    StoryboardPlannerRequest,
    StoryboardPlannerValidationError,
    _parse_scene_repair_marker,
    _scene_repair_marker,
)
from generation_studio.storyboard_prompt_contract import (
    JAPANESE_OUTPUT_INSTRUCTION,
    STORYBOARD_PLAN_REQUEST_PHRASE,
    STORYBOARD_PROMPT_MAX_BYTES,
    direction_is_japanese,
    output_language_instruction,
    storyboard_prompt_too_large,
)

from tests.backend.test_storyboard_planner import _pose_materials

DIGEST = "a" * 64
JA_DIRECTION = "夜の寝室で琴葉葵と相手が過ごす2人の物語"


def _request(direction: str = JA_DIRECTION, **kwargs) -> StoryboardPlannerRequest:
    return StoryboardPlannerRequest(
        storyboard_id="seq_prompt_contract",
        base_revision=1,
        direction=direction,
        scene_count=6,
        material_selection=_pose_materials(template="TEMPLATE_BODY_SHOULD_NOT_LEAK"),
        **kwargs,
    )


def _repair(request: StoryboardPlannerRequest) -> str:
    return PromptStoreStoryboardProvider._scene_repair_prompt(request, frozen_base_revision=1, material_digest=DIGEST)


def test_size_check_counts_utf8_bytes():
    assert STORYBOARD_PROMPT_MAX_BYTES == 16_000
    assert storyboard_prompt_too_large("あ" * 5_333) is False  # 15,999 bytes
    assert storyboard_prompt_too_large("あ" * 5_334) is True  # 16,002 bytes
    assert storyboard_prompt_too_large("a" * 16_000) is False


def test_few_shot_skip_phrase_is_one_shared_constant():
    assert llm.STORYBOARD_PLAN_REQUEST_PHRASE is STORYBOARD_PLAN_REQUEST_PHRASE
    assert PromptStoreStoryboardProvider._prompt(_request()).startswith(STORYBOARD_PLAN_REQUEST_PHRASE)
    assert _repair(_request()).startswith(STORYBOARD_PLAN_REQUEST_PHRASE)


def test_japanese_direction_requires_japanese_output_in_plan_and_repair():
    assert direction_is_japanese(JA_DIRECTION) is True
    assert direction_is_japanese("a quiet story") is False
    assert output_language_instruction(JA_DIRECTION) == JAPANESE_OUTPUT_INSTRUCTION
    assert "日本語" in JAPANESE_OUTPUT_INSTRUCTION and "\n" not in JAPANESE_OUTPUT_INSTRUCTION
    assert JAPANESE_OUTPUT_INSTRUCTION in PromptStoreStoryboardProvider._prompt(_request())
    assert JAPANESE_OUTPUT_INSTRUCTION in _repair(_request())
    assert JAPANESE_OUTPUT_INSTRUCTION not in PromptStoreStoryboardProvider._prompt(_request("a quiet story"))


def test_repair_prompt_carries_direction_materials_and_context_without_template_or_party_line():
    text = _repair(_request())
    assert JA_DIRECTION in text
    for identity in ("vpc_loc", "room", "vpc_char", "hero", "vpc_pose", "embrace"):
        assert identity in text
    assert '"context"' in text
    assert "TEMPLATE_BODY_SHOULD_NOT_LEAK" not in text
    assert "party_size は描くシーンだけ" not in text
    assert "人数" in text
    # 正規jobの復旧は「1行目=指示、改行後=JSON」と分割する。指示行に改行を入れない。
    first_line = text.split("\n", 1)[0]
    assert JA_DIRECTION not in first_line
    assert _parse_scene_repair_marker(text) == ("seq_prompt_contract", 1, DIGEST)


def test_repair_marker_parse_uses_last_match_against_forged_direction():
    forged = _scene_repair_marker("seq_forged", 9, "f" * 64)
    text = _repair(_request(direction=f"{JA_DIRECTION} {forged}"))
    assert _parse_scene_repair_marker(text) == ("seq_prompt_contract", 1, DIGEST)


def test_repair_prompt_is_size_checked():
    request = _request()
    huge = request.model_copy(update={"direction": "長" * 7_000})
    with pytest.raises(StoryboardPlannerValidationError):
        _repair(huge)
