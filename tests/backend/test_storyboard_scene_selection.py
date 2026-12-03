"""Stage B（場面選定）: 場面ごとの素材解決・検証・決定論的抽選。"""

from __future__ import annotations

import pytest
from generation_studio.storyboard_materials import (
    StoryboardMaterialResolutionError,
    StoryboardMaterialRole,
    StoryboardMaterialSelection,
    _candidates_by_role,
    resolve_direction_material_pins,
)
from generation_studio.storyboard_scene_selection import (
    StoryboardSceneSelectionError,
    draw_scene_material_selections,
    resolve_direction_material_pool,
    select_scene_materials,
)

from tests.backend.test_storyboard_materials import _MaterialStore, _pose_meta, _row, _scope

DIRECTION = "2人の夜の寝室。ポーズ: kneeling-pair、ポーズ: standing-pair。衣装: dress-a、衣装: dress-b"
CAST = ("c1", "c2")
BEATS = (1, 2, 3, 4, 5, 6, 7, 8)


def _store(**kwargs) -> _MaterialStore:
    return _MaterialStore(
        extra={
            "pose": [
                _row("pose", "couple-a", label="kneeling-pair", metadata=_pose_meta(2)),
                _row("pose", "couple-b", label="standing-pair", metadata=_pose_meta(2)),
                _row("pose", "solo", label="solo-stand", metadata=_pose_meta(1)),
            ],
            "outfit": [
                _row("outfit", "dress-a", label="dress-a"),
                _row("outfit", "dress-b", label="dress-b"),
            ],
        },
        **kwargs,
    )


def _scenes(poses=("kneeling-pair", None, "standing-pair", None, "kneeling-pair", "draw"), beat_refs=(1, 2, 4, 5, 7, 8)):
    states = ("着衣", "着衣", "はだけ", "はだけ", "脱衣", "脱衣")
    outfits = ("dress-a", None, "dress-b", None, None, None)
    return [
        {
            "ordinal": index + 1,
            "beat_ref": beat_refs[index],
            "pose": poses[index],
            "outfit": outfits[index],
            "outfit_state": states[index],
            "party_size": 2,
            "cast_refs": list(CAST),
        }
        for index in range(6)
    ]


async def _candidates():
    return await _candidates_by_role(_store(), _scope())


async def _select(scenes=None, direction=DIRECTION):
    return select_scene_materials(
        scenes if scenes is not None else _scenes(),
        candidates_by_role=await _candidates(),
        direction=direction,
        story_id="seq_fixture",
        seed=17,
        scene_count=6,
        beat_ordinals=BEATS,
        cast_ids=CAST,
    )


async def test_two_pose_direction_that_409d_resolves_per_scene():
    candidates = await _candidates()
    # 従来のsequence一括解決は2 Poseを contradiction (HTTP 409) にしていた。
    with pytest.raises(StoryboardMaterialResolutionError) as error:
        resolve_direction_material_pins(DIRECTION, candidates)
    assert error.value.role_id in {"pose", "outfit"} and error.value.reason == "contradiction"

    pins, pools, party_size = resolve_direction_material_pool(DIRECTION, candidates)
    assert party_size == 2
    assert {ref.label for ref in pools[StoryboardMaterialRole.POSE]} == {"kneeling-pair", "standing-pair"}
    assert {ref.label for ref in pools[StoryboardMaterialRole.OUTFIT]} == {"dress-a", "dress-b"}
    assert StoryboardMaterialRole.POSE not in pins

    rows, selections = await _select()
    assert len(rows) == 6 and len(selections) == 6
    assert all(isinstance(selection, StoryboardMaterialSelection) for selection in selections)
    pose_labels = [selection.materials[StoryboardMaterialRole.POSE].label for selection in selections]
    assert {"kneeling-pair", "standing-pair"} <= set(pose_labels)
    assert "solo-stand" not in pose_labels
    # 明示Poseは偏らない（2種・6場面なら各2場面以上）。偏ったら指示文の順の連続ブロックへ補正される。
    assert pose_labels[0] == "kneeling-pair"
    assert pose_labels.count("kneeling-pair") >= 2 and pose_labels.count("standing-pair") >= 2
    assert [row["party_size"] for row in rows] == [2] * 6
    assert [row["beat_ref"] for row in rows] == [1, 2, 4, 5, 7, 8]
    assert len({row["outfit_state"]["state"] for row in rows}) == 3
    assert rows[0]["outfit_state"]["component"] == "dress-a"
    assert rows[2]["outfit_state"]["component"] == "dress-b"
    # 人物・場所は全場面で同じ（一貫性）。
    for role in (StoryboardMaterialRole.CHARACTER, StoryboardMaterialRole.BACKGROUND):
        assert len({selection.materials[role].component_id for selection in selections}) == 1
    assert len({selection.story_id for selection in selections}) == 6
    assert set(rows[0]["selection"]) == {role.value for role in StoryboardMaterialRole}
    assert "template_source" not in str(rows) and "pose couple-a" not in str(rows)


async def test_selection_is_deterministic_on_replay():
    first = await _select()
    second = await _select()
    assert first == second


async def test_single_direction_outfit_wins_over_stage_b_and_same_pose_is_allowed():
    scenes = _scenes(poses=("kneeling-pair",) * 6)
    for scene in scenes:
        scene["outfit"] = "dress-b"
    rows, selections = await _select(scenes, direction="2人 ポーズ: kneeling-pair、衣装: dress-a")
    assert [row["pose"] for row in rows] == ["kneeling-pair"] * 6
    assert [selection.materials[StoryboardMaterialRole.OUTFIT].label for selection in selections] == ["dress-a"] * 6


@pytest.mark.parametrize(("role", "marker"), [("background", "背景"), ("expression", "表情")])
async def test_single_direction_material_wins_over_stage_b(role, marker):
    base = _store()
    base.extra[role] = [_row(role, "chosen", label="chosen-item"), _row(role, "other", label="other-item")]
    scenes = _scenes(poses=("kneeling-pair",) * 6)
    for scene in scenes:
        scene[role] = "other-item"
    _, selections = select_scene_materials(
        scenes, candidates_by_role=await _candidates_by_role(base, _scope()),
        direction=f"2人 {marker}: chosen-item", story_id="seq_fixture", seed=17,
        scene_count=6, beat_ordinals=BEATS, cast_ids=CAST,
    )
    assert all(selection.materials[StoryboardMaterialRole(role)].label == "chosen-item" for selection in selections)


async def test_explicit_pose_missing_from_stage_b_is_repaired_deterministically():
    rows, selections = await _select(_scenes(poses=("kneeling-pair",) * 6))
    assert [row["pose"] for row in rows] == ["kneeling-pair"] * 3 + ["standing-pair"] * 3
    assert [row["pose_source"] for row in rows] == ["explicit"] * 3 + ["direction_fallback"] * 3
    assert [selection.materials[StoryboardMaterialRole.POSE].label for selection in selections] == [row["pose"] for row in rows]
    assert (rows, selections) == await _select(_scenes(poses=("kneeling-pair",) * 6))


async def test_more_explicit_poses_than_scenes_still_fails():
    scenes = _scenes()[:1]
    with pytest.raises(StoryboardSceneSelectionError, match="explicit pose"):
        select_scene_materials(
            scenes,
            candidates_by_role=await _candidates(),
            direction=DIRECTION,
            story_id="seq_fixture",
            seed=17,
            scene_count=1,
            beat_ordinals=BEATS,
            cast_ids=CAST,
        )


@pytest.mark.parametrize("beat_refs", [(1, 2, 2, 5, 7, 8), (1, 3, 2, 5, 7, 8), (1, 2, 4, 5, 7, 9)])
async def test_beat_refs_must_be_strictly_ascending_and_known(beat_refs):
    with pytest.raises(StoryboardSceneSelectionError, match="beat_ref"):
        await _select(_scenes(beat_refs=beat_refs))


async def test_scene_count_and_ordinals_must_match():
    with pytest.raises(StoryboardSceneSelectionError):
        await _select(_scenes()[:5])
    scenes = _scenes()
    scenes[1]["ordinal"] = 9
    with pytest.raises(StoryboardSceneSelectionError, match="ordinal"):
        await _select(scenes)


async def test_party_size_and_cast_refs_are_validated():
    scenes = _scenes()
    scenes[0]["pose"] = "solo-stand"
    with pytest.raises(StoryboardMaterialResolutionError) as error:
        await _select(scenes, direction="夜の寝室")
    assert error.value.reason == "party_size"
    scenes = _scenes()
    scenes[1]["cast_refs"] = ["c1"]
    with pytest.raises(StoryboardSceneSelectionError, match="cast_refs"):
        await _select(scenes)
    scenes = _scenes()
    scenes[1]["cast_refs"] = ["c1", "c9"]
    with pytest.raises(StoryboardSceneSelectionError, match="cast_refs"):
        await _select(scenes)


async def test_draw_loads_candidates_once():
    class _Counting(_MaterialStore):
        calls = 0

        async def list_components(self, scope, **kwargs):
            type(self).calls += 1
            return await super().list_components(scope, **kwargs)

    base = _store()
    store = _Counting(extra=base.extra)
    rows, selections = await draw_scene_material_selections(
        store,
        _scope(),
        scenes=_scenes(),
        direction=DIRECTION,
        story_id="seq_fixture",
        seed=17,
        scene_count=6,
        beat_ordinals=BEATS,
        cast_ids=CAST,
    )
    assert _Counting.calls == len(StoryboardMaterialRole)
    assert len(rows) == 6 and len(selections) == 6


# --- 実在素材と同じid/labelを使う2ポーズfixture（本番コードには埋め込まない） ---
REAL_DIRECTION = "2人 夜の寝室 キャラクター: 琴葉葵 ポーズ: 抱き合う、ポーズ: プレス正常位"
REAL_IDS = {
    "琴葉葵": ("character", "vpc_CEUfq2wLI-WaDVNaU9e1IH9R", "kotonoha-aoi"),
    "夜の寝室": ("background", "vpc_yewfRZyC09vDoFXslMISwuWe", "night-bedroom"),
    "琴葉葵_通常服": ("outfit", "vpc_YTAUYJUlsDXK8Q3b0xfnC8mJ", "aoi-casual"),
    "抱き合う": ("pose", "vpc__ndEGwCOgjggYGHkVrpRp-Ab", "hug"),
    "プレス正常位": ("pose", "vpc_UhvWxagVODqTl44Vn1rjBJ7I", "press-missionary"),
}


def _real_row(label: str) -> dict:
    role, component_id, slug = REAL_IDS[label]
    row = _row(
        role,
        slug,
        label=label,
        namespace_path=f"storyboard/{role}/{slug}",
        metadata=_pose_meta(2) if role == "pose" else None,
    )
    row["component_id"] = component_id
    row["latest_revision"]["component_id"] = component_id
    return row


def _real_store() -> _MaterialStore:
    replace: dict[str, list[dict]] = {}
    for label, (role, _cid, _slug) in REAL_IDS.items():
        replace.setdefault(role, []).append(_real_row(label))
    return _MaterialStore(replace=replace)


def _real_scenes():
    poses = ("抱き合う", "抱き合う", None, "プレス正常位", "プレス正常位", "draw")
    states = ("着衣", "着衣", "はだけ", "はだけ", "脱衣", "脱衣")
    return [
        {
            "ordinal": index + 1,
            "beat_ref": index + 1,
            "pose": poses[index],
            "outfit_state": states[index],
            "party_size": 2,
            "cast_refs": ["aoi", "partner"],
        }
        for index in range(6)
    ]


@pytest.mark.asyncio
async def test_realistic_two_pose_direction_no_longer_409s_and_records_pose_evidence():
    store = _real_store()
    candidates = await _candidates_by_role(store, _scope())
    with pytest.raises(StoryboardMaterialResolutionError) as raised:
        resolve_direction_material_pins(REAL_DIRECTION, candidates)
    assert raised.value.reason == "contradiction"

    rows, selections = await draw_scene_material_selections(
        store,
        _scope(),
        scenes=_real_scenes(),
        direction=REAL_DIRECTION,
        story_id="seq_real",
        seed=17,
        scene_count=6,
        beat_ordinals=range(1, 9),
        cast_ids=("aoi", "partner"),
    )
    assert len(rows) == len(selections) == 6
    assert [row["beat_ref"] for row in rows] == [1, 2, 3, 4, 5, 6]
    pose_ids = {row["pose_component_id"] for row in rows}
    assert pose_ids == {"vpc__ndEGwCOgjggYGHkVrpRp-Ab", "vpc_UhvWxagVODqTl44Vn1rjBJ7I"}
    assert {row["pose_slug"] for row in rows} == {"hug", "press-missionary"}
    assert all(row["pose_template_applied"] is False for row in rows)
    assert rows[0]["pose"] == "抱き合う" and rows[0]["pose_component_id"] == "vpc__ndEGwCOgjggYGHkVrpRp-Ab"
    assert rows[3]["pose_slug"] == "press-missionary"
    for row, selection in zip(rows, selections):
        assert row["party_size"] == 2 and row["cast_refs"] == ["aoi", "partner"]
        assert row["selection"]["character"]["component_id"] == "vpc_CEUfq2wLI-WaDVNaU9e1IH9R"
        assert row["selection"]["background"]["component_id"] == "vpc_yewfRZyC09vDoFXslMISwuWe"
        assert row["outfit_state"]["component"] == "琴葉葵_通常服"
        assert selection.materials[StoryboardMaterialRole.POSE].component_id == row["pose_component_id"]
    assert [row["outfit_state"]["state"] for row in rows] == ["着衣", "着衣", "はだけ", "はだけ", "脱衣", "脱衣"]


@pytest.mark.asyncio
async def test_start_draw_accepts_two_pose_direction_instead_of_409():
    """/automation/start の素材抽選（draw_storyboard_materials）が2ポーズ指示で失敗しない。"""

    from generation_studio.storyboard_materials import (
        draw_storyboard_materials,
        resolve_storyboard_direction_pins,
    )

    store = _real_store()
    selection = await draw_storyboard_materials(
        store, _scope(), story_id="seq_real", selection_seed=17, planner_direction=REAL_DIRECTION
    )
    assert selection.materials[StoryboardMaterialRole.POSE].component_id in {
        "vpc__ndEGwCOgjggYGHkVrpRp-Ab",
        "vpc_UhvWxagVODqTl44Vn1rjBJ7I",
    }
    assert selection.materials[StoryboardMaterialRole.CHARACTER].component_id == "vpc_CEUfq2wLI-WaDVNaU9e1IH9R"
    assert selection.materials[StoryboardMaterialRole.BACKGROUND].component_id == "vpc_yewfRZyC09vDoFXslMISwuWe"
    again = await draw_storyboard_materials(
        store, _scope(), story_id="seq_real", selection_seed=17, planner_direction=REAL_DIRECTION
    )
    assert again == selection
    pins, party = await resolve_storyboard_direction_pins(store, _scope(), REAL_DIRECTION)
    assert StoryboardMaterialRole.POSE not in pins and party == 2
    assert pins[StoryboardMaterialRole.CHARACTER].component_id == "vpc_CEUfq2wLI-WaDVNaU9e1IH9R"


@pytest.mark.asyncio
async def test_start_draw_still_rejects_two_characters():
    from generation_studio.storyboard_materials import draw_storyboard_materials

    store = _MaterialStore(extra={"character": [_row("character", "x", label="hero-x"), _row("character", "y", label="hero-y")]})
    with pytest.raises(StoryboardMaterialResolutionError) as raised:
        await draw_storyboard_materials(
            store, _scope(), story_id="s", selection_seed=1, planner_direction="キャラクター: hero-x、キャラクター: hero-y"
        )
    assert raised.value.reason == "contradiction"


async def test_unresolved_llm_labels_fall_back_instead_of_failing_the_run():
    """Stage BのLLMが候補外のlabel（衣装状態の文やfree-textの表情）を書いても既定へ戻す。"""

    scenes = _scenes()
    scenes[1]["outfit"] = "着衣（袖がずれる）"
    scenes[2]["expression"] = "恥じらいの表情"
    scenes[3]["background"] = "どこか知らない場所"
    scenes[5]["pose"] = "存在しないポーズ"
    rows, selections = await _select(scenes)
    assert len(rows) == len(selections) == 6
    assert rows[1]["outfit_state"]["component"] == "dress-a"
    assert rows[5]["pose_source"] in {"draw", "direction_fallback"}
    assert rows[5]["pose"] in {"kneeling-pair", "standing-pair"}
    assert rows[1]["fallback_roles"] == ["outfit"]
    assert rows[2]["fallback_roles"] == ["expression"]
    assert rows[3]["fallback_roles"] == ["background"]
    assert rows[5]["fallback_roles"] == ["pose"]
    assert rows[0]["fallback_roles"] == []
    assert len({row["background"] for row in rows}) == 1


def test_material_resolution_failure_records_only_safe_role_and_reason():
    from generation_studio.storyboard_automation import StoryboardAutomationError, _safe_error

    try:
        try:
            raise StoryboardMaterialResolutionError("pose", "party_size", "secret label text")
        except StoryboardMaterialResolutionError as cause:
            raise StoryboardAutomationError("storyboard scene_selecting output is invalid") from cause
    except StoryboardAutomationError as exc:
        payload = _safe_error(exc)
    assert payload["cause_type"] == "storyboardmaterialresolutionerror"
    assert payload["cause_role"] == "pose" and payload["cause_reason"] == "party_size"
    assert "secret" not in str(payload)


# --- Stage B補正: beatの衣装状態・衣装の段階変化・明示Poseの偏り/順序 ---
RUN_DIRECTION = (
    "2人 夜の寝室 キャラクター: 琴葉葵 前半は着衣のまま寄り添い、ポーズ: 抱き合う。"
    "中盤で衣装がはだけ、終盤は脱衣した姿になる。ポーズ: プレス正常位"
)
FLAT_STATE = "葵：ワンピース・整った状態"


def _run_like_scenes(poses, states=None):
    states = states or (FLAT_STATE,) * 6
    return [
        {
            "ordinal": index + 1,
            "beat_ref": index + 1,
            "pose": poses[index],
            "outfit_state": states[index],
            "party_size": 2,
            "cast_refs": ["aoi", "partner"],
        }
        for index in range(6)
    ]


async def _run_like_select(scenes, *, direction=RUN_DIRECTION, beat_states=None):
    return select_scene_materials(
        scenes,
        candidates_by_role=await _candidates_by_role(_real_store(), _scope()),
        direction=direction,
        story_id="seq_run_like",
        seed=17,
        scene_count=6,
        beat_ordinals=range(1, 7),
        cast_ids=("aoi", "partner"),
        beat_outfit_states=beat_states,
    )


RUN4_POSES = ("抱き合う", "プレス正常位", "抱き合う", "抱き合う", "抱き合う", "抱き合う")


async def test_beat_outfit_states_from_stage_a_override_flat_stage_b_states():
    beats = {1: "着衣", 2: "着衣のまま寄り添う", 3: "衣装がはだける", 4: "はだけた状態", 5: "脱衣", 6: "全裸"}
    rows, _ = await _run_like_select(_run_like_scenes(("抱き合う",) * 3 + ("プレス正常位",) * 3), beat_states=beats)
    assert [row["outfit_state"]["state"] for row in rows] == [FLAT_STATE, FLAT_STATE, "衣装がはだける", "はだけた状態", "脱衣", "全裸"]
    # 段階が同じ（着衣）ならStage Bの詳しい文を残し、食い違えばbeatを正とする。
    assert [row["outfit_state"]["source"] for row in rows] == ["stage_b", "stage_b", "beat", "beat", "beat", "beat"]


async def test_empty_stage_b_outfit_state_uses_the_beat_state():
    scenes = _run_like_scenes(("抱き合う",) * 3 + ("プレス正常位",) * 3, states=("",) * 6)
    rows, _ = await _run_like_select(scenes, beat_states={index: state for index, state in enumerate(("着衣", "着衣", "はだけ", "はだけ", "脱衣", "脱衣"), 1)})
    assert [row["outfit_state"]["state"] for row in rows] == ["着衣", "着衣", "はだけ", "はだけ", "脱衣", "脱衣"]
    with pytest.raises(StoryboardSceneSelectionError, match="outfit_state"):
        await _run_like_select(scenes)


async def test_direction_outfit_progression_is_enforced_when_beats_do_not_carry_it():
    rows, _ = await _run_like_select(_run_like_scenes(("抱き合う",) * 3 + ("プレス正常位",) * 3))
    assert [row["outfit_state"]["state"] for row in rows] == [FLAT_STATE, FLAT_STATE, "はだけ", "はだけ", "脱衣", "脱衣"]
    assert [row["outfit_state"]["source"] for row in rows][2:] == ["progression_fallback"] * 4
    # 逆行（脱衣→着衣）も段階ブロックへ補正される。
    backwards = ("脱衣", "脱衣", "はだけ", "はだけ", "着衣", "着衣")
    rows, _ = await _run_like_select(_run_like_scenes(("抱き合う",) * 3 + ("プレス正常位",) * 3, states=backwards))
    assert [row["outfit_state"]["state"] for row in rows] == ["着衣", "着衣", "はだけ", "はだけ", "脱衣", "脱衣"]
    # 段階を求めない指示文では、Stage Bの状態をそのまま使う。
    rows, _ = await _run_like_select(_run_like_scenes(("抱き合う",) * 3 + ("プレス正常位",) * 3), direction=REAL_DIRECTION)
    assert {row["outfit_state"]["state"] for row in rows} == {FLAT_STATE}


async def test_run4_like_skewed_and_out_of_order_poses_are_repaired_to_direction_order():
    rows, selections = await _run_like_select(_run_like_scenes(RUN4_POSES))
    assert [row["pose"] for row in rows] == ["抱き合う"] * 3 + ["プレス正常位"] * 3
    assert [row["pose_slug"] for row in rows] == ["hug"] * 3 + ["press-missionary"] * 3
    assert [row["pose_source"] for row in rows] == ["explicit", "direction_fallback", "explicit", "direction_fallback", "direction_fallback", "direction_fallback"]
    assert [selection.materials[StoryboardMaterialRole.POSE].component_id for selection in selections] == [row["pose_component_id"] for row in rows]
    assert (rows, selections) == await _run_like_select(_run_like_scenes(RUN4_POSES))


async def test_balanced_poses_keep_stage_b_choice_unless_direction_orders_them():
    alternating = ("抱き合う", "プレス正常位") * 3
    # 順序語のない指示文: 各Poseが2場面以上なら、Stage Bの並びを尊重する。
    rows, _ = await _run_like_select(_run_like_scenes(alternating), direction=REAL_DIRECTION)
    assert [row["pose"] for row in rows] == list(alternating)
    assert {row["pose_source"] for row in rows} == {"explicit"}
    # 順序語（前半・終盤）のある指示文: 指示文の順に戻らず並ぶよう補正する。
    rows, _ = await _run_like_select(_run_like_scenes(alternating))
    assert [row["pose"] for row in rows] == ["抱き合う"] * 3 + ["プレス正常位"] * 3
    # 既に順序どおりで偏りもなければ何も変えない。
    ordered = ("抱き合う", "抱き合う", "プレス正常位", "プレス正常位", "プレス正常位", "プレス正常位")
    rows, _ = await _run_like_select(_run_like_scenes(ordered))
    assert [row["pose"] for row in rows] == list(ordered)
    assert {row["pose_source"] for row in rows} == {"explicit"}


def test_outfit_levels_and_direction_levels():
    from generation_studio.storyboard_scene_selection import direction_outfit_levels, outfit_level

    assert [outfit_level(text) for text in ("着衣", FLAT_STATE, "はだけた状態", "半裸", "脱衣", "全裸")] == [0, 0, 1, 1, 2, 2]
    assert direction_outfit_levels(RUN_DIRECTION) == (0, 1, 2)
    assert direction_outfit_levels("半裸で寄り添う") == (1,)
    assert direction_outfit_levels(REAL_DIRECTION) == ()

