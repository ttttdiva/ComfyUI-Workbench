"""シナリオ先行 Stage A→B→C を StoryboardAutomationService へ接続した経路（fakeのみ）。"""

from __future__ import annotations

import json
import re

import pytest
from generation_studio.storyboard_automation import StoryboardAutomationService
from generation_studio.storyboard_materials import (
    _candidates_by_role,
    draw_storyboard_materials,
    planner_material_selection_payload,
)
from generation_studio.storyboard_planner import StoryboardPlanningPending
from generation_studio.storyboard_prompt_contract import JAPANESE_OUTPUT_INSTRUCTION

from tests.backend.test_storyboard_automation import _service
from tests.backend.test_storyboard_materials import _scope
from tests.backend.test_storyboard_planner import _proposal
from tests.backend.test_storyboard_scene_selection import REAL_IDS, _real_scenes, _real_store

# runbook（.runtime/handoff/e2e-n6-runbook.md 1-3）の指示文そのまま（全角コロン・体位）。
RUNBOOK_DIRECTION = (
    "成人どうしの二人の6場面の物語。キャラクター：琴葉葵。相手役は同年代の成人男性（名前なし、汎用の人物描写）。"
    "背景：夜の寝室。衣装：琴葉葵_通常服。表情はお任せ。前半は着衣のまま寄り添い、体位：抱き合う。"
    "中盤で衣装がはだけ、終盤は脱衣した姿になる。体位：プレス正常位。"
    "カード本文は日本語で2〜3文とし、前後の場面とのつながりが分かるようにする。"
)
HUG = REAL_IDS["抱き合う"][1]
PRESS = REAL_IDS["プレス正常位"][1]


def _scenario() -> dict:
    return {
        "title": "夜の寝室",
        "synopsis": "成人の二人が夜の寝室で距離を縮めていく。",
        "cast": [
            {"id": "aoi", "label": "琴葉葵", "role": "主役", "adult": True},
            {"id": "partner", "label": "相手役", "role": "相手", "adult": True},
        ],
        "beats": [
            {"ordinal": i, "summary": f"場面{i}の展開", "location": "寝室", "cast_refs": ["aoi", "partner"],
             "outfit_state": "着衣", "emotion": "緊張"}
            for i in range(1, 7)
        ],
    }


class _Writer:
    def __init__(self, store, *, pending_stage=None, scenario=None):
        self.store = store
        self.calls: list[tuple[str, str, str]] = []
        self.pose_calls: list[str | None] = []
        self.pending_stage = pending_stage
        self.job_ids: list[str | None] = []
        self.scenario = _scenario() if scenario is None else scenario

    async def material_candidates(self):
        return await _candidates_by_role(self.store, _scope())

    async def pose_revision(self, selection):
        pose = (selection.get("materials") or {}).get("pose") or {}
        self.pose_calls.append(pose.get("component_id"))

    async def complete(self, *, stage, prompt, idempotency_key, job_id=None, **_kwargs):
        self.calls.append((stage, prompt, idempotency_key))
        self.job_ids.append(job_id)
        if stage == self.pending_stage:
            self.pending_stage = None
            raise StoryboardPlanningPending(f"pjob_{stage}")
        if stage == "scenario_planning":
            return json.dumps(self.scenario, ensure_ascii=False)
        return json.dumps({"scenes": _real_scenes()}, ensure_ascii=False)


class _Planner:
    def __init__(self):
        self.directions: list[str] = []

    async def plan_async(self, sequence, **kwargs):
        self.directions.append(kwargs.get("direction") or "")
        return _proposal(sequence.id, sequence.revision, count=6, proposal_id="sbp_scenario_fixture")


class _Compiler:
    def __init__(self):
        self.calls: list[dict] = []

    async def __call__(self, *, sequence, request, context, **_kwargs):
        pose = request.material_selection.pose
        self.calls.append({
            "item_ids": [item.item_id for item in sequence.items],
            "pose_id": pose.candidate_id if pose else None,
            "story_context": context.get("story_context"),
        })
        from generation_studio.storyboard_automation_compiler import _item_uses_drawn_pose

        # 実compilerと同じ判定（planner envelope の uses_drawn_pose）で pose を使ったかを trace に残す。
        uses_pose = all(_item_uses_drawn_pose(item) for item in sequence.items)
        self.calls[-1]["uses_drawn_pose"] = uses_pose
        trace_materials = [{"role": "character"}] + ([{"role": "pose"}] if pose and uses_pose else [])
        return {"items": [
            {"item_id": item.item_id, "visual_prompt": f"compiled {item.item_id}",
             "negative_prompt": item.negative_prompt, "trace": {"materials": trace_materials}}
            for item in sequence.items
        ]}


async def _start_payload(store, key: str) -> dict:
    # route（_draw_material_selection）と同じく start 時の代表抽選を planner DTO にして渡す。
    selection = await draw_storyboard_materials(
        store, _scope(), story_id="seq_automation_fixture", planner_direction=RUNBOOK_DIRECTION
    )
    return {
        "sequence_id": "seq_automation_fixture",
        "operation_idempotency_key": key,
        "planner_direction": RUNBOOK_DIRECTION,
        "planner_scene_count": 6,
        "material_selection": planner_material_selection_payload(selection),
        "material_selection_seed": 17,
        "review_enabled": False,
        "max_retries": 0,
        "postprocess_enabled": False,
    }


@pytest.mark.asyncio
async def test_runbook_direction_runs_stage_a_b_c_and_compiles_each_scene_with_its_pose():
    store = _real_store()
    service, sequence_id = _service()
    writer, planner, compiler = _Writer(store), _Planner(), _Compiler()
    automation = StoryboardAutomationService(
        service, planner=planner, postprocessor=None, reviewer=None, prompt_compiler=compiler, scenario_writer=writer
    )
    result = await automation.start(await _start_payload(store, "e2e-n6-start-fixture-01"))

    assert result["stage"] == "completed", result.get("error")
    # Stage A → Stage B の順に1回ずつ、別の冪等キーで呼ぶ。
    assert [call[0] for call in writer.calls] == ["scenario_planning", "scene_selecting"]
    # stage と指示文digestを冪等キーに含める（候補が変われば別job、同じなら同じjob）。
    assert re.fullmatch(r"e2e-n6-start-fixture-01-scenario-[0-9a-f]{16}", writer.calls[0][2])
    assert re.fullmatch(r"e2e-n6-start-fixture-01-scenes-[0-9a-f]{16}", writer.calls[1][2])
    for _stage, prompt, _key in writer.calls:
        assert JAPANESE_OUTPUT_INSTRUCTION in prompt
        assert "party_size" in prompt and HUG in prompt and PRESS in prompt
    # state に scenario / digest / 場面ごとの pose 証跡を保存する。
    assert result["scenario"]["title"] == "夜の寝室" and len(result["scenario_digest"]) == 64
    rows = result["scene_selection"]
    assert [row["beat_ref"] for row in rows] == [1, 2, 3, 4, 5, 6]
    assert {row["pose_component_id"] for row in rows} == {HUG, PRESS}
    assert {row["pose_slug"] for row in rows} == {"hug", "press-missionary"}
    # Stage C: 既存plannerへ確定した場面割当てが渡る。
    assert len(planner.directions) == 1
    assert planner.directions[0].startswith(RUNBOOK_DIRECTION[:20]) and "場面割当て（確定）" in planner.directions[0]
    assert "抱き合う" in planner.directions[0] and "脱衣" in planner.directions[0]
    # compiler は場面ごとに1回、その場面のposeで呼ばれる。
    assert len(compiler.calls) == 6
    assert all(len(call["item_ids"]) == 1 for call in compiler.calls)
    assert len({call["item_ids"][0] for call in compiler.calls}) == 6
    assert [call["pose_id"] for call in compiler.calls] == [row["pose_component_id"] for row in rows]
    assert writer.pose_calls == [row["pose_component_id"] for row in rows]
    assert [call["story_context"]["invariant_outfit"].split("outfit state: ")[-1] for call in compiler.calls] == [
        row["outfit_state"]["state"] for row in rows
    ]
    # 追記: 場面ごとにPoseを差し替え uses_drawn_pose=true で compile する（compiler本体は無変更）。
    assert all(call["uses_drawn_pose"] for call in compiler.calls)
    assert all(row["pose_template_applied"] is True for row in rows)
    # Sequence へ保存された item 側の planner delta は書き換えない（compile用コピーだけ）。
    from generation_studio.storyboard_automation_compiler import _item_uses_drawn_pose

    stored = service.get(sequence_id)
    assert len(stored.items) == 6
    assert not any(_item_uses_drawn_pose(item) for item in stored.items)
    assert all(item.visual_prompt == f"compiled {item.item_id}" for item in stored.items)
    # template本文やパスは state に残さない。
    assert "template_source" not in json.dumps(result["scene_materials"], ensure_ascii=False)


@pytest.mark.asyncio
async def test_pending_stage_a_releases_claim_and_resume_continues_without_recalling_stage_a():
    store = _real_store()
    service, sequence_id = _service()
    writer = _Writer(store, pending_stage="scenario_planning")
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=_Compiler(), scenario_writer=writer
    )
    waiting = await automation.start(await _start_payload(store, "e2e-n6-start-fixture-02"))
    assert waiting["stage"] == "waiting_dependency"
    assert waiting["dependency"] == "storyboard_scenario"
    assert waiting["scenario_job"] == {"stage": "scenario_planning", "job_id": "pjob_scenario_planning"}
    assert waiting["claim_released"] is True

    resumed = await automation.resume(sequence_id)
    assert resumed["stage"] == "completed", resumed.get("error")
    assert "scenario_job" not in resumed and len(resumed["scene_selection"]) == 6
    # 同じ冪等キーで再取得（PromptStore job は idempotency_key で再利用される）。
    assert [call[2] for call in writer.calls][:2] == [writer.calls[0][2]] * 2


@pytest.mark.asyncio
async def test_pending_stage_b_resume_keeps_saved_scenario():
    store = _real_store()
    service, sequence_id = _service()
    writer = _Writer(store, pending_stage="scene_selecting")
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=_Compiler(), scenario_writer=writer
    )
    waiting = await automation.start(await _start_payload(store, "e2e-n6-start-fixture-03"))
    assert waiting["stage"] == "waiting_dependency" and waiting["scenario_job"]["stage"] == "scene_selecting"
    assert waiting["scenario"]["title"] == "夜の寝室"
    resumed = await automation.resume(sequence_id)
    assert resumed["stage"] == "completed", resumed.get("error")
    assert [call[0] for call in writer.calls] == ["scenario_planning", "scene_selecting", "scene_selecting"]


@pytest.mark.asyncio
async def test_invalid_scenario_output_fails_closed():
    store = _real_store()
    service, _sequence_id = _service()
    writer = _Writer(store, scenario={"title": "x", "cast": [], "beats": []})
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=_Compiler(), scenario_writer=writer
    )
    failed = await automation.start(await _start_payload(store, "e2e-n6-start-fixture-04"))
    assert failed["stage"] == "failed"
    assert failed["last_error"]["cause_type"] == "storyboardscenariovalidationerror"
    assert "scenario" not in failed and "scene_selection" not in failed
    # 修正依頼で1回だけ再試行し、それでも不正なら fail-closed。
    assert [call[0] for call in writer.calls] == ["scenario_planning", "scenario_planning"]


@pytest.mark.asyncio
async def test_without_writer_the_legacy_single_planner_path_is_unchanged():
    store = _real_store()
    service, _sequence_id = _service()
    planner, compiler = _Planner(), _Compiler()
    automation = StoryboardAutomationService(
        service, planner=planner, postprocessor=None, reviewer=None, prompt_compiler=compiler
    )
    result = await automation.start(await _start_payload(store, "e2e-n6-start-fixture-05"))
    assert result["stage"] == "completed", result.get("error")
    assert planner.directions == [RUNBOOK_DIRECTION]
    assert "scene_selection" not in result and "scenario_mode" not in result
    assert len(compiler.calls) == 1 and len(compiler.calls[0]["item_ids"]) == 6


def _coordinator(prompt_store=None, writer_factory=None):
    from generation_studio.domain import MembershipRole, ScopeContext
    from generation_studio.storyboard_automation_coordinator import StoryboardAutomationCoordinator

    class _Seq:
        def get(self, _sequence_id):
            return None

    scope = ScopeContext(principal_id="prn_scen_auto", session_id="ses_scen_auto", workspace_id="wsp_scen_auto",
                         project_id="prj_scen_auto", role=MembershipRole.WORKER)
    return StoryboardAutomationCoordinator(
        scope=scope, sequence_service=_Seq(), prompt_store=prompt_store, scenario_writer_factory=writer_factory
    ), scope


@pytest.mark.asyncio
@pytest.mark.parametrize(("status", "expected"), [("succeeded", True), ("failed", True), ("running", False)])
async def test_coordinator_resumes_stage_a_b_only_when_prompt_job_finished(status, expected):
    seen = []

    class _Prompts:
        def get_job(self, scope, job_id):
            seen.append((scope.project_id, job_id))
            return {"status": status}

    coordinator, _scope_ctx = _coordinator(_Prompts())
    state = {"stage": "waiting_dependency", "dependency": "storyboard_scenario", "sequence_id": "seq_x",
             "scenario_job": {"stage": "scenario_planning", "job_id": "pjob_a"}, "claim_expires_at": None}
    assert await coordinator._needs_reconcile(state) is expected
    assert seen == [("prj_scen_auto", "pjob_a")]
    missing = {**state, "scenario_job": {}}
    assert await coordinator._needs_reconcile(missing) is False


def test_coordinator_injects_scoped_scenario_writer_into_service():
    calls = []

    def factory(scope, planner):
        calls.append((scope.project_id, planner))
        return "writer-fixture"

    coordinator, scope = _coordinator(writer_factory=factory)
    service = coordinator._service("seq_x", {}, scope)
    assert service.scenario_writer == "writer-fixture"
    assert calls == [("prj_scen_auto", coordinator.planner)]


@pytest.mark.asyncio
async def test_shared_writer_builder_uses_prompt_store_job_and_variation_candidates():
    from types import SimpleNamespace

    from generation_studio.storyboard_planner import (
        PromptStoreStoryboardProvider,
        StoryboardPlanner,
    )
    from generation_studio.storyboard_scenario_runtime import (
        PromptStoreScenarioWriter,
        build_scenario_writer,
    )

    from tests.backend.test_storyboard_planner import _FakeStoryboardPromptStore, _storyboard_scope

    prompts = _FakeStoryboardPromptStore(_proposal("seq_writer", 1))
    prompts.revision.output = SimpleNamespace(structured_content=json.dumps(_scenario(), ensure_ascii=False))
    provider = PromptStoreStoryboardProvider(prompts, scope=_storyboard_scope("writer"))
    store = _real_store()
    # PromptStore経路以外のplanner・未構成storeでは作らない（旧経路のまま）。
    assert build_scenario_writer(object(), store, _scope()) is None
    assert build_scenario_writer(StoryboardPlanner(provider), None, _scope()) is None
    writer = build_scenario_writer(StoryboardPlanner(provider), store, _scope())
    assert isinstance(writer, PromptStoreScenarioWriter)

    candidates = await writer.material_candidates()
    assert {ref.component_id for _rev, ref in candidates[next(r for r in candidates if r.value == "pose")]} == {HUG, PRESS}
    request = SimpleNamespace(planner_direction=RUNBOOK_DIRECTION, planner_provider_id=None, planner_model_id=None,
                              planner_external_egress_approved=False)
    text = await writer.complete(stage="scenario_planning", prompt="Create a whole Storyboard plan as a JSON object. x",
                                 idempotency_key="e2e-n6-start-fixture-06-scenario", request=request,
                                 sequence_id="seq_writer", scene_count=6)
    assert json.loads(text)["title"] == "夜の寝室"
    sent = prompts.requests[-1]
    sent_request = sent[1] if isinstance(sent, tuple) else sent
    assert getattr(sent_request, "idempotency_key", None) == "e2e-n6-start-fixture-06-scenario"


OUTFIT_TAGS = "school blazer, pleated skirt, red ribbon"


class _OutfitCompiler(_Compiler):
    """衣装素材のタグと continuity 衣装を visual_prompt に入れる（実compilerの結合と同じ形）。"""

    async def __call__(self, *, sequence, request, context, **kwargs):
        result = await super().__call__(sequence=sequence, request=request, context=context, **kwargs)
        continuity = (context.get("story_context") or {}).get("invariant_outfit") or ""
        for raw in result["items"]:
            raw["visual_prompt"] = f"1girl, 1boy, {OUTFIT_TAGS}, {continuity}, bedroom"
            raw["trace"]["compiled_prompt"] = raw["visual_prompt"]
            raw["trace"]["materials"].append(
                {"role": "outfit", "positive_segments": [{"rendered_text": OUTFIT_TAGS}]}
            )
        return result


def test_undressed_outfit_state_detection_keeps_disheveled_clothed():
    from generation_studio.storyboard_scenario_runtime import outfit_state_is_undressed

    assert all(outfit_state_is_undressed(text) for text in ("脱衣", "全裸", "裸", "nude", "Undressed", "何も着ていない"))
    assert not any(outfit_state_is_undressed(text) for text in ("着衣", "はだけ", "脱ぎかけ", "下着", "", None))


def test_scene_story_context_drops_outfit_appearance_when_undressed():
    from generation_studio.storyboard_scenario_runtime import scene_story_context

    base = {"invariant_outfit": OUTFIT_TAGS, "base_positive": "aoi"}
    assert scene_story_context(base, "着衣")["invariant_outfit"] == f"{OUTFIT_TAGS}, outfit state: 着衣"
    undressed = scene_story_context(base, "脱衣")
    assert undressed["invariant_outfit"] == "nude, outfit state: 脱衣"
    assert undressed["base_positive"] == "aoi"


@pytest.mark.asyncio
async def test_undressed_scenes_do_not_receive_full_outfit_material_tags():
    store = _real_store()
    service, sequence_id = _service()
    writer, compiler = _Writer(store), _OutfitCompiler()
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=compiler, scenario_writer=writer
    )
    result = await automation.start(await _start_payload(store, "e2e-n6-start-fixture-outfit"))

    assert result["stage"] == "completed", result.get("error")
    rows = result["scene_selection"]
    stored = {item.item_id: item for item in service.get(sequence_id).items}
    items = sorted(stored.values(), key=lambda item: item.ordinal)
    for row, item in zip(rows, items, strict=True):
        state = row["outfit_state"]["state"]
        if state == "脱衣":
            assert "school blazer" not in item.visual_prompt and "red ribbon" not in item.visual_prompt
            assert "nude" in item.visual_prompt and item.visual_prompt.startswith("1girl, 1boy")
            assert row["outfit_minimized"] is True
        else:
            assert OUTFIT_TAGS in item.visual_prompt
            assert row.get("outfit_minimized") is False
    assert [row["outfit_state"]["state"] for row in rows].count("脱衣") == 2
    receipts = {row["item_id"]: row["trace"] for row in result["prompt_compilation"]["items"]}
    undressed = [trace for trace in receipts.values() if "outfit_minimized" in trace]
    assert len(undressed) == 2
    assert all(trace["compiled_prompt"] == stored[item_id].visual_prompt for item_id, trace in receipts.items())
    assert all(trace["outfit_minimized"]["removed_token_count"] == 3 for trace in undressed)
