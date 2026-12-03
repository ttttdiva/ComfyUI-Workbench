"""シナリオ先行経路のレビュー指摘（resume・冪等・16KB・素材の一貫性）の回帰テスト（fakeのみ）。"""

from __future__ import annotations

import pytest
from generation_studio.storyboard_automation import StoryboardAutomationService
from generation_studio.storyboard_automation_runtime import StoryboardScenePromptPending

from tests.backend.test_storyboard_automation import _service
from tests.backend.test_storyboard_scenario_automation import (
    _Compiler,
    _Planner,
    _start_payload,
    _Writer,
)
from tests.backend.test_storyboard_scene_selection import _real_store


class _MixedPendingCompiler(_Compiler):
    """1場面目の formatter は即完了、2場面目は初回 queued（実runtimeと同じ job_id 照合をする）。"""

    def __init__(self):
        super().__init__()
        self.compiled: list[str] = []
        self.first_pass = True

    async def __call__(self, *, sequence, request, context, state=None, **kwargs):
        item = sequence.items[0]
        job_id = f"pjob_scene_{item.ordinal}"
        stored = list(((state or {}).get("prompt_compilation") or {}).get("job_ids") or ())
        if stored and job_id not in stored:
            # storyboard_automation_runtime と同じ: 保存済み job が場面と合わなければ失敗する。
            raise RuntimeError("stored scene prompt jobs do not match the current scene")
        if item.ordinal == 2 and not stored:
            raise StoryboardScenePromptPending([job_id])
        self.compiled.append(item.item_id)
        return await super().__call__(sequence=sequence, request=request, context=context, **kwargs)


@pytest.mark.asyncio
async def test_resume_keeps_scenes_whose_formatter_already_completed():
    store = _real_store()
    service, sequence_id = _service()
    compiler = _MixedPendingCompiler()
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=compiler,
        scenario_writer=_Writer(store),
    )
    waiting = await automation.start(await _start_payload(store, "review-fix-mixed-pending"))
    assert waiting["stage"] == "waiting_dependency" and waiting["dependency"] == "prompt_compiler"
    assert waiting["prompt_compilation"]["job_ids"] == ["pjob_scene_2"]
    assert len(waiting["prompt_compilation"]["scene_items"]) == 5
    first = list(compiler.compiled)
    assert len(first) == 5

    resumed = await automation.resume(sequence_id)
    assert resumed["stage"] == "completed", resumed.get("last_error") or resumed.get("error")
    # 完了済みの5場面は再compileせず、保留だった場面だけを1回compileする。
    assert len(compiler.compiled) == 6 and compiler.compiled[:5] == first
    assert len({item.visual_prompt for item in service.get(sequence_id).items}) == 6


class _ChangingCandidatesWriter(_Writer):
    """resume 前に素材候補が変わる（pose候補が1件消える）writer。"""

    def __init__(self, store, **kwargs):
        super().__init__(store, **kwargs)
        self.candidate_calls = 0

    async def material_candidates(self):
        candidates = dict(await super().material_candidates())
        self.candidate_calls += 1
        if self.candidate_calls > 1:
            role = next(key for key in candidates if getattr(key, "value", key) == "pose")
            candidates[role] = list(candidates[role])[:1]
        return candidates


@pytest.mark.asyncio
@pytest.mark.parametrize("pending_stage", ["scenario_planning", "scene_selecting"])
async def test_stage_resume_waits_on_the_stored_job_instead_of_recreating_it(pending_stage):
    store = _real_store()
    service, sequence_id = _service()
    writer = _ChangingCandidatesWriter(store, pending_stage=pending_stage)
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=_Compiler(),
        scenario_writer=writer,
    )
    waiting = await automation.start(await _start_payload(store, f"review-fix-resume-{pending_stage}"))
    assert waiting["scenario_job"] == {"stage": pending_stage, "job_id": f"pjob_{pending_stage}"}
    retry = len(writer.calls)
    resumed = await automation.resume(sequence_id)
    assert resumed["stage"] != "waiting_dependency"
    assert writer.calls[retry][0] == pending_stage
    # 再開時は保存済み job_id を渡して待つ（候補が変わっても新しいjobを作らない）。
    assert writer.job_ids[retry] == f"pjob_{pending_stage}"
    assert all(job_id is None for index, job_id in enumerate(writer.job_ids) if index != retry)


def _writer_with_stored_job(stored_key: str):
    from types import SimpleNamespace

    from generation_studio.storyboard_planner import PromptStoreStoryboardProvider
    from generation_studio.storyboard_scenario_runtime import PromptStoreScenarioWriter

    from tests.backend.test_storyboard_planner import (
        _FakeStoryboardPromptStore,
        _proposal,
        _storyboard_scope,
    )

    class _Store(_FakeStoryboardPromptStore):
        async def get_job(self, _scope, job_id):
            return SimpleNamespace(job_id=job_id, draft_id=self.draft.draft_id, status="succeeded",
                                   request=SimpleNamespace(idempotency_key=stored_key))

    prompts = _Store(_proposal("seq_writer", 1))
    prompts.revision.output = SimpleNamespace(structured_content='{"title": "stored"}')
    provider = PromptStoreStoryboardProvider(prompts, scope=_storyboard_scope("writer"))

    async def _no_candidates():
        return {}

    request = SimpleNamespace(planner_direction="夜の寝室", planner_provider_id=None, planner_model_id=None,
                              planner_external_egress_approved=False)
    return PromptStoreScenarioWriter(provider, candidates_loader=_no_candidates), prompts, request


@pytest.mark.asyncio
async def test_prompt_store_writer_reuses_stored_job_without_creating_a_new_one():
    from generation_studio.storyboard_scenario_runtime import scenario_stage_key

    key = scenario_stage_key("op-key-01", "scenario_planning", "prompt text")
    writer, prompts, request = _writer_with_stored_job(key)
    text = await writer.complete(stage="scenario_planning", prompt="", idempotency_key="unused",
                                 request=request, sequence_id="seq_writer", scene_count=6,
                                 job_id="pjob_stored", operation_idempotency_key="op-key-01")
    assert text == '{"title": "stored"}'
    assert prompts.requests == []


@pytest.mark.asyncio
async def test_prompt_store_writer_rejects_a_stored_job_of_another_stage():
    from generation_studio.storyboard_scenario import StoryboardScenarioValidationError
    from generation_studio.storyboard_scenario_runtime import scenario_stage_key

    key = scenario_stage_key("op-key-01", "scene_selecting", "prompt text")
    writer, prompts, request = _writer_with_stored_job(key)
    with pytest.raises(StoryboardScenarioValidationError):
        await writer.complete(stage="scenario_planning", prompt="", idempotency_key="unused",
                              request=request, sequence_id="seq_writer", scene_count=6,
                              job_id="pjob_stored", operation_idempotency_key="op-key-01")
    assert prompts.requests == []


def test_stage_keys_bind_stage_and_prompt_digest():
    from generation_studio.storyboard_scenario_runtime import (
        scenario_stage_key,
        scenario_stage_key_prefix,
    )

    a = scenario_stage_key("op", "scenario_planning", "prompt-1")
    assert a.startswith(scenario_stage_key_prefix("op", "scenario_planning"))
    assert a == scenario_stage_key("op", "scenario_planning", "prompt-1")
    assert a != scenario_stage_key("op", "scenario_planning", "prompt-2")
    long_key = scenario_stage_key("x" * 190, "scene_selecting", "p")
    assert len(long_key) <= 200 and long_key.startswith(scenario_stage_key_prefix("x" * 190, "scene_selecting"))


def _large_materials():
    roles = ("location", "character", "outfit", "emotion", "pose")
    materials = {
        role: [
            {"component_id": f"vpc_{role}_{index:02d}_" + "x" * 20, "label": f"日本語の長い素材名{role}{index:02d}です" + "あ" * 12,
             **({"party_size": 2} if role == "pose" else {})}
            for index in range(40)
        ]
        for role in roles
    }
    # direction に書かれたポーズは削らない（末尾に置いても残る）。
    materials["pose"][-1] = {"component_id": "vpc_pose_press", "label": "プレス正常位", "party_size": 2}
    materials["pose"][-2] = {"component_id": "vpc_pose_hug", "label": "抱き合う", "party_size": 2}
    return materials


def test_stage_a_and_b_prompts_fit_16kb_with_40_options_per_role_and_long_summaries():
    import json

    from generation_studio.storyboard_prompt_contract import storyboard_prompt_too_large
    from generation_studio.storyboard_scenario import StoryboardScenario
    from generation_studio.storyboard_scenario_prompts import (
        scenario_prompt,
        scene_selection_prompt,
    )

    from tests.backend.test_storyboard_scenario_automation import RUNBOOK_DIRECTION

    materials = _large_materials()
    assert len(json.dumps(materials, ensure_ascii=False).encode("utf-8")) > 16_000
    stage_a = scenario_prompt(direction=RUNBOOK_DIRECTION, scene_count=12, materials=materials, context={})
    assert not storyboard_prompt_too_large(stage_a)
    assert "80文字以内" in stage_a.split("\n", 1)[0]
    payload_a = json.loads(stage_a.split("\n", 1)[1])
    assert {"抱き合う", "プレス正常位"} <= {item["label"] for item in payload_a["materials"]["pose"]}

    scenario = StoryboardScenario.model_validate({
        "title": "夜の寝室", "synopsis": "あ" * 600,
        "cast": [{"id": "aoi", "label": "琴葉葵", "adult": True}, {"id": "partner", "label": "相手役", "adult": True}],
        "beats": [{"ordinal": index, "summary": "場" * 400, "cast_refs": ["aoi", "partner"]} for index in range(1, 25)],
    })
    stage_b = scene_selection_prompt(direction=RUNBOOK_DIRECTION, scenario=scenario, scene_count=12, materials=materials)
    assert not storyboard_prompt_too_large(stage_b)
    payload_b = json.loads(stage_b.split("\n", 1)[1])
    assert [beat["ordinal"] for beat in payload_b["scenario"]["beats"]] == list(range(1, 25))
    assert {"抱き合う", "プレス正常位"} <= {item["label"] for item in payload_b["materials"]["pose"]}


def test_prompt_that_cannot_fit_raises_a_clear_error():
    from generation_studio.storyboard_scenario_prompts import (
        StoryboardScenarioPromptError,
        scenario_prompt,
    )

    with pytest.raises(StoryboardScenarioPromptError, match="16000 bytes"):
        scenario_prompt(direction="長" * 6_000, scene_count=6, materials=_large_materials(), context={})


async def _multi_revision_candidates():
    from generation_studio.storyboard_materials import StoryboardMaterialRole, _candidates_by_role

    from tests.backend.test_storyboard_materials import _scope

    candidates = dict(await _candidates_by_role(_real_store(), _scope()))
    role = next(key for key in candidates if str(getattr(key, "value", key)) == StoryboardMaterialRole.CHARACTER.value)
    rows = list(candidates[role])
    model, ref = rows[0]
    newer = ref.model_copy(update={"component_revision_id": ref.component_revision_id + "_r2", "revision": ref.revision + 1})
    candidates[role] = [*rows, (model, newer)]
    return candidates, ref, newer


@pytest.mark.asyncio
async def test_stage_b_uses_start_time_selection_for_common_materials():
    from generation_studio.storyboard_scene_selection import select_scene_materials

    from tests.backend.test_storyboard_scenario_automation import RUNBOOK_DIRECTION
    from tests.backend.test_storyboard_scene_selection import _real_scenes

    candidates, old_ref, newer = await _multi_revision_candidates()
    common = {"scene_count": 6, "beat_ordinals": list(range(1, 7)), "cast_ids": ["aoi", "partner"],
              "direction": RUNBOOK_DIRECTION, "story_id": "seq_defaults", "seed": 17}
    rows, _ = select_scene_materials(_real_scenes(), candidates_by_role=candidates, **common)
    assert {row["selection"]["character"]["component_revision_id"] for row in rows} == {newer.component_revision_id}

    # 開始時に（手動で）固定した古いrevisionを全場面で使う。表情も開始時の選択を既定にする。
    defaults = {"character": {"candidate_id": old_ref.component_id, "component_revision_id": old_ref.component_revision_id}}
    expression = next(ref for key, pairs in candidates.items() if str(getattr(key, "value", key)) == "expression"
                      for _model, ref in pairs)
    defaults["emotion"] = {"candidate_id": expression.component_id, "component_revision_id": expression.component_revision_id}
    rows, _selections = select_scene_materials(_real_scenes(), candidates_by_role=candidates, defaults=defaults, **common)
    assert {row["selection"]["character"]["component_revision_id"] for row in rows} == {old_ref.component_revision_id}
    assert {row["selection"]["expression"]["component_revision_id"] for row in rows} == {expression.component_revision_id}

    unknown = {"character": {"candidate_id": "vpc_missing", "component_revision_id": "vpr_missing"}}
    from generation_studio.storyboard_materials import StoryboardMaterialResolutionError

    with pytest.raises(StoryboardMaterialResolutionError):
        select_scene_materials(_real_scenes(), candidates_by_role=candidates, defaults=unknown, **common)


@pytest.mark.asyncio
async def test_automation_passes_start_time_selection_into_stage_b():
    store = _real_store()
    service, _sequence_id = _service()
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=_Compiler(),
        scenario_writer=_Writer(store),
    )
    payload = await _start_payload(store, "review-fix-defaults")
    result = await automation.start(payload)
    assert result["stage"] == "completed", result.get("last_error")
    start_character = payload["material_selection"]["character"]["component_revision_id"]
    start_location = payload["material_selection"]["location"]["component_revision_id"]
    assert {row["selection"]["character"]["component_revision_id"] for row in result["scene_selection"]} == {start_character}
    assert {row["selection"]["background"]["component_revision_id"] for row in result["scene_selection"]} == {start_location}


class _SelectionPlanner(_Planner):
    def __init__(self):
        super().__init__()
        self.selections: list = []

    async def plan_async(self, sequence, **kwargs):
        self.selections.append(kwargs.get("material_selection"))
        return await super().plan_async(sequence, **kwargs)


@pytest.mark.asyncio
async def test_stage_c_planner_does_not_receive_a_single_representative_pose():
    store = _real_store()
    service, _sequence_id = _service()
    planner = _SelectionPlanner()
    automation = StoryboardAutomationService(
        service, planner=planner, postprocessor=None, reviewer=None, prompt_compiler=_Compiler(),
        scenario_writer=_Writer(store),
    )
    payload = await _start_payload(store, "review-fix-stage-c-pose")
    assert payload["material_selection"].get("pose")
    result = await automation.start(payload)
    assert result["stage"] == "completed", result.get("last_error")
    # 場面ごとのポーズは場面割当てが持つ。Stage C には代表poseの template/party_size を渡さない。
    assert len(planner.selections) == 1 and planner.selections[0] is not None
    assert planner.selections[0].pose is None
    assert planner.selections[0].character.candidate_id == payload["material_selection"]["character"]["candidate_id"]


class _ShuffledRowsService(StoryboardAutomationService):
    """Stage B の保存順が場面順と異なっても、compile は ordinal で割当てを引く。"""

    async def _scenario_stages(self, state, request, sequence):
        ready = await super()._scenario_stages(state, request, sequence)
        if ready and isinstance(state.get("scene_selection"), list):
            state["scene_selection"] = list(reversed(state["scene_selection"]))
            state["scene_materials"] = list(reversed(state["scene_materials"]))
        return ready


@pytest.mark.asyncio
async def test_per_scene_compile_matches_assignments_by_ordinal_not_list_position():
    store = _real_store()
    service, _sequence_id = _service()
    compiler = _Compiler()
    automation = _ShuffledRowsService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=compiler,
        scenario_writer=_Writer(store),
    )
    result = await automation.start(await _start_payload(store, "review-fix-ordinal"))
    assert result["stage"] == "completed", result.get("last_error")
    by_ordinal = {row["ordinal"]: row for row in result["scene_selection"]}
    assert len(by_ordinal) == 6
    item_ordinals = {item.item_id: item.ordinal for item in service.get("seq_automation_fixture").items}
    for call in compiler.calls:
        ordinal = item_ordinals[call["item_ids"][0]]
        assert call["pose_id"] == by_ordinal[ordinal]["pose_component_id"]
        assert call["story_context"]["invariant_outfit"].endswith(by_ordinal[ordinal]["outfit_state"]["state"])


@pytest.mark.parametrize(
    "text",
    [
        '前置きです。\n{"title": "夜の寝室", "x": 1}',
        '<think>考え中</think>{"title": "夜の寝室", "x": 1}',
    ],
)
def test_scenario_parse_accepts_prose_or_think_before_the_json_object(text):
    from generation_studio.storyboard_scenario import _parse

    assert _parse(text) == {"title": "夜の寝室", "x": 1}


def test_scenario_parse_still_fails_closed_without_a_json_object():
    from generation_studio.storyboard_scenario import StoryboardScenarioValidationError, _parse

    with pytest.raises(StoryboardScenarioValidationError):
        _parse("JSONはありません")


@pytest.mark.asyncio
async def test_coordinator_resumes_runs_that_waited_for_a_missing_scenario_writer():
    from tests.backend.test_storyboard_scenario_automation import _coordinator

    state = {"stage": "waiting_dependency", "dependency": "storyboard_scenario_writer", "sequence_id": "seq_x",
             "claim_expires_at": None}
    without_writer, _scope = _coordinator()
    assert await without_writer._needs_reconcile(state) is False
    with_writer, _scope = _coordinator(writer_factory=lambda scope, planner: object())
    assert await with_writer._needs_reconcile(state) is True
    active = {**state, "claim_expires_at": "2999-01-01T00:00:00+00:00"}
    assert await with_writer._needs_reconcile(active) is False


@pytest.mark.asyncio
async def test_start_rejects_more_scenes_than_the_planner_supports_with_a_clear_error():
    from generation_studio.storyboard_automation import StoryboardAutomationError

    store = _real_store()
    service, _sequence_id = _service()
    writer = _Writer(store)
    automation = StoryboardAutomationService(
        service, planner=_Planner(), postprocessor=None, reviewer=None, prompt_compiler=_Compiler(),
        scenario_writer=writer,
    )
    payload = await _start_payload(store, "review-fix-scene-count")
    payload["planner_scene_count"] = 13
    with pytest.raises(StoryboardAutomationError, match="at most 12"):
        await automation.start(payload)
    assert writer.calls == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(None, True), ("", True), ("1", True), ("true", True), ("0", False), ("false", False), (" OFF ", False), ("no", False)],
)
def test_scenario_first_flag_defaults_on_and_can_be_disabled(monkeypatch, raw, expected):
    from generation_studio.storyboard_scenario_runtime import (
        SCENARIO_FIRST_ENV,
        scenario_first_enabled,
    )

    if raw is None:
        monkeypatch.delenv(SCENARIO_FIRST_ENV, raising=False)
    else:
        monkeypatch.setenv(SCENARIO_FIRST_ENV, raw)
    assert scenario_first_enabled() is expected


def test_disabled_scenario_first_flag_makes_route_and_worker_builders_return_no_writer(monkeypatch):
    from generation_studio.storyboard_planner import (
        PromptStoreStoryboardProvider,
        StoryboardPlanner,
    )
    from generation_studio.storyboard_scenario_runtime import (
        SCENARIO_FIRST_ENV,
        PromptStoreScenarioWriter,
        build_scenario_writer,
    )

    from tests.backend.test_storyboard_planner import _FakeStoryboardPromptStore, _storyboard_scope
    from tests.backend.test_storyboard_scenario_automation import _proposal, _scope

    provider = PromptStoreStoryboardProvider(_FakeStoryboardPromptStore(_proposal("seq_flag", 1)),
                                             scope=_storyboard_scope("flag"))
    store = _real_store()
    monkeypatch.delenv(SCENARIO_FIRST_ENV, raising=False)
    assert isinstance(build_scenario_writer(StoryboardPlanner(provider), store, _scope()), PromptStoreScenarioWriter)
    monkeypatch.setenv(SCENARIO_FIRST_ENV, "false")
    # writer=None は既存の単一planner経路（test_without_writer_the_legacy_single_planner_path_is_unchanged）。
    assert build_scenario_writer(StoryboardPlanner(provider), store, _scope()) is None
    assert build_scenario_writer(StoryboardPlanner(provider), store, _scope(), enabled=True) is not None


def test_worker_omits_the_scenario_writer_factory_when_scenario_first_is_disabled(monkeypatch):
    from generation_studio.storyboard_scenario_runtime import (
        SCENARIO_FIRST_ENV,
        scenario_writer_factory_or_none,
    )

    def factory(scope, planner):
        return object()

    monkeypatch.setenv(SCENARIO_FIRST_ENV, "0")
    assert scenario_writer_factory_or_none(factory) is None
    monkeypatch.delenv(SCENARIO_FIRST_ENV, raising=False)
    assert scenario_writer_factory_or_none(factory) is factory
