"""Stage A/B の出力ずれの正規化・安全な失敗理由・1回だけの修正依頼（fakeのみ）。"""

from __future__ import annotations

import json
import re

import pytest
from generation_studio.storyboard_automation import (
    StoryboardAutomationError,
    StoryboardAutomationService,
    _safe_error,
)
from generation_studio.storyboard_planner import StoryboardPlanningPending
from generation_studio.storyboard_scenario import (
    StoryboardScenarioValidationError,
    scenario_violation_text,
    validate_storyboard_scenario,
)
from generation_studio.storyboard_scenario_runtime import (
    parse_scene_selection_output,
    scenario_stage_key,
)

from tests.backend.test_storyboard_automation import _service
from tests.backend.test_storyboard_scenario_automation import (
    _Compiler,
    _Planner,
    _scenario,
    _start_payload,
    _Writer,
)
from tests.backend.test_storyboard_scene_selection import _real_scenes, _real_store

REFUSAL = {"title": "夜", "synopsis": "申し訳ありませんが、お引き受けできません。", "cast": [], "beats": []}


def test_refusal_like_empty_scenario_reports_safe_reason_and_counts():
    with pytest.raises(StoryboardScenarioValidationError) as raised:
        validate_storyboard_scenario(json.dumps(REFUSAL, ensure_ascii=False), scene_count=6)
    assert raised.value.reason == "empty_scenario"
    assert raised.value.counts == {"cast": 0, "beats": 0, "required": 6}
    text = scenario_violation_text(raised.value, scene_count=6)
    assert "cast と beats が空" in text and "6個以上" in text and "申し訳" not in text


def test_recoverable_deviations_are_normalized():
    data = _scenario()
    data["unknown"] = True
    data["beats"] = data["beats"][:5]
    for beat in data["beats"]:
        beat["ordinal"] = str(beat["ordinal"])
        beat["extra"] = 1
    data["beats"][1]["summary"] = "長い" * 300
    raw = "以下がシナリオです。\n```json\n" + json.dumps(data, ensure_ascii=False) + "\n```"
    notes: list[str] = []
    scenario = validate_storyboard_scenario(raw, scene_count=6, notes=notes)
    assert [beat.ordinal for beat in scenario.beats] == [1, 2, 3, 4, 5, 6]
    assert len(scenario.beats[1].summary) == 400
    assert {"numeric_strings", "padded_beats", "truncated_text"} <= set(notes)


def test_missing_cast_and_unknown_cast_refs_are_not_guessed():
    data = _scenario()
    data["cast"] = []
    with pytest.raises(StoryboardScenarioValidationError) as raised:
        validate_storyboard_scenario(json.dumps(data, ensure_ascii=False), scene_count=6)
    assert raised.value.reason == "invalid_field" and raised.value.field.startswith("cast")
    data = _scenario()
    data["beats"][0]["cast_refs"] = ["aoi", "誰か"]
    with pytest.raises(StoryboardScenarioValidationError):
        validate_storyboard_scenario(json.dumps(data, ensure_ascii=False), scene_count=6)


def test_cast_refs_by_label_are_mapped_to_ids_and_unordered_ordinals_renumbered():
    data = _scenario()
    data["beats"][0]["cast_refs"] = ["琴葉葵", "相手役"]
    data["beats"][3]["ordinal"] = 1
    notes: list[str] = []
    scenario = validate_storyboard_scenario(json.dumps(data, ensure_ascii=False), scene_count=6, notes=notes)
    assert scenario.beats[0].cast_refs == ("aoi", "partner")
    assert [beat.ordinal for beat in scenario.beats] == [1, 2, 3, 4, 5, 6]
    assert {"mapped_cast_refs", "renumbered_beats"} <= set(notes)


def test_too_few_beats_beyond_the_pad_limit_fails_with_counts():
    data = _scenario()
    data["beats"] = data["beats"][:3]
    with pytest.raises(StoryboardScenarioValidationError) as raised:
        validate_storyboard_scenario(json.dumps(data, ensure_ascii=False), scene_count=6)
    assert raised.value.reason == "too_few_beats" and raised.value.counts["beats"] == 3


def test_invalid_field_reports_field_path_and_check():
    data = _scenario()
    data["cast"][0]["adult"] = False
    with pytest.raises(StoryboardScenarioValidationError) as raised:
        validate_storyboard_scenario(json.dumps(data, ensure_ascii=False), scene_count=6)
    assert raised.value.reason == "invalid_field"
    assert raised.value.field == "cast.0.adult" and raised.value.check == "value_error"


def test_scene_selection_output_normalizes_fences_prose_and_numeric_strings():
    scenes = [{"beat_ref": str(i), "party_size": "2", "pose": "draw", "outfit_state": "着衣", "cast_refs": ["aoi", "partner"]} for i in range(1, 4)]
    raw = "選定結果:\n```json\n" + json.dumps({"scenes": scenes}, ensure_ascii=False) + "\n```"
    rows = parse_scene_selection_output(raw)
    assert [row["ordinal"] for row in rows] == [1, 2, 3]
    assert [row["beat_ref"] for row in rows] == [1, 2, 3] and rows[0]["party_size"] == 2


def test_repair_attempt_uses_a_distinct_idempotency_key():
    first = scenario_stage_key("op-key", "scenario_planning", "p")
    second = scenario_stage_key("op-key", "scenario_planning", "p", attempt=2)
    assert re.fullmatch(r"op-key-scenario-[0-9a-f]{16}", first)
    assert re.fullmatch(r"op-key-scenario-a2[0-9a-f]{14}", second) and len(first) == len(second)


def test_safe_error_records_scenario_reason_field_and_counts_only():
    try:
        try:
            validate_storyboard_scenario(json.dumps(REFUSAL, ensure_ascii=False), scene_count=6)
        except StoryboardScenarioValidationError as cause:
            raise StoryboardAutomationError("storyboard scenario_planning output is invalid") from cause
    except StoryboardAutomationError as exc:
        payload = _safe_error(exc)
    assert payload["cause_reason"] == "empty_scenario"
    assert payload["cause_counts"] == {"cast": 0, "beats": 0, "required": 6}
    assert "申し訳" not in json.dumps(payload, ensure_ascii=False)


class _ScriptedWriter(_Writer):
    """stageごとの出力列（"PENDING" は依存待ち）を順に返す。"""

    def __init__(self, store, script):
        super().__init__(store)
        self.script = {stage: list(values) for stage, values in script.items()}

    async def complete(self, *, stage, prompt, idempotency_key, job_id=None, **_kwargs):
        self.calls.append((stage, prompt, idempotency_key))
        self.job_ids.append(job_id)
        values = self.script.get(stage) or []
        value = values.pop(0) if values else None
        if value == "PENDING":
            raise StoryboardPlanningPending(f"pjob_{stage}_{len(self.calls)}")
        if value is None:
            value = self.scenario if stage == "scenario_planning" else {"scenes": _real_scenes()}
        return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _automation(writer):
    service, sequence_id = _service()
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=_Compiler(), scenario_writer=writer
    )
    return automation, sequence_id


@pytest.mark.asyncio
async def test_stage_a_refusal_is_repaired_once_with_the_specific_violation():
    store = _real_store()
    writer = _ScriptedWriter(store, {"scenario_planning": [REFUSAL]})
    automation, _ = _automation(writer)
    result = await automation.start(await _start_payload(store, "e2e-repair-a-01"))
    assert result["stage"] == "completed", result.get("last_error")
    assert [call[0] for call in writer.calls] == ["scenario_planning", "scenario_planning", "scene_selecting"]
    assert re.fullmatch(r"e2e-repair-a-01-scenario-a2[0-9a-f]{14}", writer.calls[1][2])
    assert writer.calls[0][2] != writer.calls[1][2]
    assert "再出力" not in writer.calls[0][1].split("\n")[0]
    head = writer.calls[1][1].split("\n")[0]
    assert "再出力" in head and "cast と beats が空" in head and "申し訳" not in writer.calls[1][1]
    assert result["scenario_repairs"] == [
        {"stage": "scenario_planning", "attempt": 1, "reason": "empty_scenario", "counts": {"cast": 0, "beats": 0, "required": 6}}
    ]


@pytest.mark.asyncio
async def test_stage_a_still_invalid_after_one_repair_fails_with_safe_reason():
    store = _real_store()
    writer = _ScriptedWriter(store, {"scenario_planning": [REFUSAL, REFUSAL, REFUSAL]})
    automation, _ = _automation(writer)
    failed = await automation.start(await _start_payload(store, "e2e-repair-a-02"))
    assert failed["stage"] == "failed"
    assert [call[0] for call in writer.calls] == ["scenario_planning", "scenario_planning"]
    assert failed["last_error"]["cause_type"] == "storyboardscenariovalidationerror"
    assert failed["last_error"]["cause_reason"] == "empty_scenario"


@pytest.mark.asyncio
async def test_stage_b_invalid_output_is_repaired_once():
    store = _real_store()
    bad = _real_scenes()
    bad[1]["cast_refs"] = ["aoi"]
    writer = _ScriptedWriter(store, {"scene_selecting": [{"scenes": bad}]})
    automation, _ = _automation(writer)
    result = await automation.start(await _start_payload(store, "e2e-repair-b-01"))
    assert result["stage"] == "completed", result.get("last_error")
    assert [call[0] for call in writer.calls] == ["scenario_planning", "scene_selecting", "scene_selecting"]
    assert re.fullmatch(r"e2e-repair-b-01-scenes-a2[0-9a-f]{14}", writer.calls[2][2])
    assert "再出力" in writer.calls[2][1].split("\n")[0]
    assert result["scenario_repairs"][0]["stage"] == "scene_selecting"


@pytest.mark.asyncio
async def test_pending_repair_attempt_resumes_the_same_repair_job():
    store = _real_store()
    writer = _ScriptedWriter(store, {"scenario_planning": [REFUSAL, "PENDING"]})
    automation, sequence_id = _automation(writer)
    waiting = await automation.start(await _start_payload(store, "e2e-repair-a-03"))
    assert waiting["stage"] == "waiting_dependency"
    job = waiting["scenario_job"]
    assert job["stage"] == "scenario_planning" and job["attempt"] == 2 and "cast と beats が空" in job["violation"]
    resumed = await automation.resume(sequence_id)
    assert resumed["stage"] == "completed", resumed.get("last_error")
    # 再開は同じ修正依頼key・保存済みjobで待つ（attempt 1 からやり直さない）。
    assert writer.calls[2][0] == "scenario_planning" and writer.calls[2][2] == writer.calls[1][2]
    assert writer.job_ids[2] == job["job_id"]
    assert "scenario_job" not in resumed
