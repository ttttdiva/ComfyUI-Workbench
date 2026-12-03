"""Stage A/B の指示文: 日本語指示・素材identityのみ・1行目に改行なし・16KB判定。"""

from __future__ import annotations

import json

import pytest
from generation_studio.storyboard_materials import _candidates_by_role
from generation_studio.storyboard_prompt_contract import (
    JAPANESE_OUTPUT_INSTRUCTION,
    STORYBOARD_PLAN_REQUEST_PHRASE,
    STORYBOARD_STAGE_REQUEST_MARKER,
)
from generation_studio.storyboard_scenario import validate_storyboard_scenario
from generation_studio.storyboard_scenario_prompts import (
    StoryboardScenarioPromptError,
    material_identity_options,
    scenario_prompt,
    scene_selection_prompt,
)

from tests.backend.test_storyboard_materials import _scope
from tests.backend.test_storyboard_scene_selection import REAL_DIRECTION, _real_store

SCENARIO = {
    "title": "夜の寝室",
    "synopsis": "二人の大人が夜を過ごす。",
    "cast": [
        {"id": "aoi", "label": "琴葉葵", "role": "main", "component_id": "vpc_CEUfq2wLI-WaDVNaU9e1IH9R"},
        {"id": "partner", "label": "相手", "role": "partner"},
    ],
    "beats": [
        {"ordinal": i, "summary": f"場面{i}", "location": "夜の寝室", "cast_refs": ["aoi", "partner"], "outfit_state": "着衣"}
        for i in range(1, 9)
    ],
}


async def _options():
    return material_identity_options(await _candidates_by_role(_real_store(), _scope()))


def _payload(text: str) -> dict:
    head, body = text.split("\n", 1)
    # Stage A/B は Storyboard計画(Stage C)の few-shot/契約を受けない専用マーカーで始まる。
    assert head.startswith(STORYBOARD_STAGE_REQUEST_MARKER)
    assert STORYBOARD_PLAN_REQUEST_PHRASE not in text
    return json.loads(body)


@pytest.mark.asyncio
async def test_stage_a_instruction_requires_japanese_body_for_japanese_direction():
    options = await _options()
    text = scenario_prompt(direction=REAL_DIRECTION, scene_count=6, materials=options, context={})
    head = text.split("\n", 1)[0]
    assert JAPANESE_OUTPUT_INSTRUCTION in head
    payload = _payload(text)
    assert payload["direction"] == REAL_DIRECTION
    assert payload["min_beats"] == 6
    labels = {item["label"] for item in payload["materials"]["pose"]}
    assert labels == {"抱き合う", "プレス正常位"}
    assert all(set(item) <= {"component_id", "label", "party_size"} for items in payload["materials"].values() for item in items)
    assert "template_source" not in text and "pose hug" not in text
    english = scenario_prompt(direction="two adults at night", scene_count=6, materials=options, context={})
    assert JAPANESE_OUTPUT_INSTRUCTION not in english


@pytest.mark.asyncio
async def test_stage_b_instruction_lists_beats_and_pose_options_and_japanese_rule():
    options = await _options()
    scenario = validate_storyboard_scenario(json.dumps(SCENARIO, ensure_ascii=False), scene_count=6)
    text = scene_selection_prompt(direction=REAL_DIRECTION, scenario=scenario, scene_count=6, materials=options)
    head = text.split("\n", 1)[0]
    assert JAPANESE_OUTPUT_INSTRUCTION in head
    assert "party_size" in head and "cast_refs" in head and "beat_ref" in head
    payload = _payload(text)
    assert payload["scene_count"] == 6
    assert [beat["ordinal"] for beat in payload["scenario"]["beats"]] == list(range(1, 9))
    assert {item["component_id"] for item in payload["materials"]["pose"]} == {
        "vpc__ndEGwCOgjggYGHkVrpRp-Ab",
        "vpc_UhvWxagVODqTl44Vn1rjBJ7I",
    }


@pytest.mark.asyncio
async def test_stage_prompts_are_size_checked_in_utf8_bytes():
    options = await _options()
    with pytest.raises(StoryboardScenarioPromptError):
        scenario_prompt(direction="長" * 6_000, scene_count=6, materials=options, context={})
