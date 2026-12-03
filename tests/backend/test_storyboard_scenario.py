"""Stage A（シナリオ）schema・検証・保存payloadと新stageのclaim扱い。"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from generation_studio.storyboard_scenario import (
    SCENARIO_STAGES,
    StoryboardScenarioValidationError,
    scenario_digest,
    scenario_state_fields,
    validate_storyboard_scenario,
)


def _raw(beats: int = 6, cast: int = 2) -> dict:
    return {
        "title": "夜の寝室",
        "synopsis": "二人の大人が夜の寝室で距離を縮める。",
        "cast": [{"id": f"c{i}", "label": f"人物{i}", "role": "主役" if i == 1 else "相手", "adult": True} for i in range(1, cast + 1)],
        "beats": [{"ordinal": i, "summary": f"展開{i}", "location": "寝室", "cast_refs": ["c1", "c2"], "outfit_state": "着衣", "emotion": "緊張"} for i in range(1, beats + 1)],
    }


def test_valid_scenario_parses_mapping_and_json_text_with_fence():
    parsed = validate_storyboard_scenario(_raw(), scene_count=6)
    assert len(parsed.beats) == 6 and len(parsed.cast) == 2
    fenced = "```json\n" + json.dumps(_raw(8), ensure_ascii=False) + "\n```"
    parsed2 = validate_storyboard_scenario(fenced, scene_count=6)
    assert [beat.ordinal for beat in parsed2.beats] == list(range(1, 9))


@pytest.mark.parametrize(
    "raw",
    [
        _raw(beats=0),
        _raw(beats=3),
        _raw(cast=0),
        "{not json",
        "これは散文だけの出力でJSONではありません。",
        [],
    ],
)
def test_invalid_scenarios_fail_closed(raw):
    with pytest.raises(StoryboardScenarioValidationError):
        validate_storyboard_scenario(raw, scene_count=6)


def test_duplicate_beat_ordinals_are_renumbered_in_output_order():
    raw = _raw()
    raw["beats"][2]["ordinal"] = 2
    notes: list[str] = []
    parsed = validate_storyboard_scenario(raw, scene_count=6, notes=notes)
    assert [beat.ordinal for beat in parsed.beats] == list(range(1, 7)) and "renumbered_beats" in notes


def test_one_or_two_missing_beats_are_padded_but_not_more():
    notes: list[str] = []
    parsed = validate_storyboard_scenario(_raw(beats=5), scene_count=6, notes=notes)
    assert len(parsed.beats) == 6 and "padded_beats" in notes
    with pytest.raises(StoryboardScenarioValidationError):
        validate_storyboard_scenario(_raw(beats=3), scene_count=6)


def test_digest_is_stable_and_payload_is_bounded():
    a = validate_storyboard_scenario(_raw(), scene_count=6)
    b = validate_storyboard_scenario(json.dumps(_raw(), ensure_ascii=False), scene_count=6)
    assert scenario_digest(a) == scenario_digest(b)
    fields = scenario_state_fields(a)
    assert set(fields) == {"scenario", "scenario_digest"}
    assert fields["scenario_digest"] == scenario_digest(a)
    assert fields["scenario"]["synopsis"] and len(fields["scenario"]["beats"]) == 6
    assert fields["scenario"]["beats"][0]["cast_refs"] == ["c1", "c2"]
    assert len(json.dumps(fields, ensure_ascii=False).encode()) < 60_000


def test_logline_alias_and_adult_cast_and_known_cast_refs():
    raw = _raw()
    raw["logline"] = raw.pop("synopsis")
    assert validate_storyboard_scenario(raw, scene_count=6).synopsis
    raw = _raw()
    raw["cast"][1]["adult"] = False
    with pytest.raises(StoryboardScenarioValidationError):
        validate_storyboard_scenario(raw, scene_count=6)
    raw = _raw()
    raw["beats"][0]["cast_refs"] = ["c1", "c9"]
    with pytest.raises(StoryboardScenarioValidationError):
        validate_storyboard_scenario(raw, scene_count=6)


def test_new_stages_block_resume_while_claim_active():
    from generation_studio.storyboard_automation import _claim_blocks_resume

    future = datetime(2099, 1, 1, tzinfo=UTC).isoformat()
    assert set(SCENARIO_STAGES) == {"scenario_planning", "scene_selecting"}
    for stage in SCENARIO_STAGES:
        assert _claim_blocks_resume({"stage": stage, "claim_expires_at": future}) is True
        assert _claim_blocks_resume({"stage": stage, "claim_expires_at": None}) is False


async def test_coordinator_reconciles_new_stages_only_after_claim_expiry():
    from generation_studio.domain import MembershipRole, ScopeContext
    from generation_studio.storyboard_automation_coordinator import StoryboardAutomationCoordinator

    class _Seq:
        def get(self, _sequence_id):
            return None

    coordinator = StoryboardAutomationCoordinator(scope=ScopeContext(principal_id="prn_storyboard_scen", session_id="ses_storyboard_scen", workspace_id="wsp_storyboard_scen", project_id="prj_storyboard_scen", role=MembershipRole.WORKER), sequence_service=_Seq())
    future = datetime(2099, 1, 1, tzinfo=UTC).isoformat()
    for stage in SCENARIO_STAGES:
        assert await coordinator._needs_reconcile({"stage": stage, "claim_expires_at": future}) is False
        assert await coordinator._needs_reconcile({"stage": stage, "claim_expires_at": None}) is True
