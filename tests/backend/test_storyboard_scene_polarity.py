"""Storyboard の正負条件混入と非人物主役の保持に関する専用テスト。

実受入（docs/STORYBOARD_LOCAL_ACCEPTANCE_20261107.md）で目視不合格になった
合成計画 .runtime/task-9d4192/six-image-acceptance-v2/proposal.json の6場面を
回帰 fixture として使う。対象は payload の正しさであり、画像品質そのものは
ここでは判定しない。

追補（1794005512 / 1794007721）: 登録キャラクター未選択と原文の登場者の
有無は別であり、極性は文字列の否定語から推定せず「宣言」でのみ決める。
混合文・主役維持の否定形の再現ケースと、構造化エントリによる明示極性
宣言の回帰をここに置く。
"""

from __future__ import annotations

import copy

import pytest
from generation_studio.storyboard_planner import (
    PromptStoreStoryboardProvider,
    StoryboardPlannerRequest,
    StoryboardPlannerValidationError,
    StoryboardSceneProposal,
    compile_storyboard_scene,
    validate_storyboard_planner_proposal,
)
from pydantic import ValidationError

# 実 local Qwen が返した合成計画の constraints（全て肯定要件）。
_AFFIRMATIVE_CONSTRAINTS = (
    "赤い紙飛行機が主役、窓辺が起点、明るめの水彩調",
    "離陸の一瞬、上昇の動きを明確に",
    "庭の多層構造（花壇・木・芝）、花びらの舞、滑空の安定感",
    "転の場面、 instability を明確に、傾き・落ちかけの緊張感",
    "転からの回復、小川を明確に方向づけ、滑降の運動感",
    "着地の静けさ、結の場面、水面と影で余韻を演出",
)

# 否定語を含む旧来のプレーン文字列。文字列分類で negative へ送ることは
# 受入不可（1794005512）であり、本文のまま肯定要件として保持される。
_LEGACY_NEGATION_WORDED_CONSTRAINTS = (
    "no people",
    "without text",
    "avoid motion blur",
    "Do not add animals",
    "人物・動物の追加は不要",
    "人物を入れない",
    "人を描かない",
)

# 1794005512 の再現ケース: 混合文と主役維持の否定形。旧分類では全文が
# negative に入り、必要な主役を再び負側へ送っていた。
_MIXED_AND_SUBJECT_PRESERVING_CONSTRAINTS = (
    "赤い紙飛行機、人物なし",
    "赤い紙飛行機を省略しない",
    "no change to the red paper airplane",
)


def test_affirmative_constraints_stay_positive_requirements() -> None:
    scene = StoryboardSceneProposal.model_validate(
        {"title": "t", "description": "d", "constraints": list(_AFFIRMATIVE_CONSTRAINTS)}
    )
    assert scene.constraints == _AFFIRMATIVE_CONSTRAINTS
    assert scene.negative_delta == ()


def test_legacy_plain_strings_are_never_reclassified_by_wording() -> None:
    for entry in _LEGACY_NEGATION_WORDED_CONSTRAINTS:
        scene = StoryboardSceneProposal.model_validate(
            {"title": "t", "description": "d", "constraints": [entry], "negative_delta": []}
        )
        assert scene.constraints == (entry,)
        assert scene.negative_delta == ()
        compiled = compile_storyboard_scene(scene)
        assert entry in compiled["visual_prompt"]
        assert compiled["negative_prompt"] == ""


def test_mixed_and_subject_preserving_negations_stay_positive() -> None:
    for entry in _MIXED_AND_SUBJECT_PRESERVING_CONSTRAINTS:
        compiled = compile_storyboard_scene(_scene(constraints=[entry], negative_delta=[]))
        assert entry in compiled["visual_prompt"]
        assert compiled["negative_prompt"] == ""


def test_explicit_negative_declaration_is_routed_to_negative_delta() -> None:
    scene = StoryboardSceneProposal.model_validate(
        {
            "title": "t",
            "description": "d",
            "constraints": [{"text": "no people", "polarity": "negative"}, "窓辺が起点"],
            "negative_delta": ["no text"],
        }
    )
    assert scene.constraints == ("窓辺が起点",)
    assert scene.negative_delta == ("no text", "no people")
    compiled = compile_storyboard_scene(scene)
    assert "no people" in compiled["negative_prompt"]
    assert "no people" not in compiled["visual_prompt"]
    assert "窓辺が起点" in compiled["visual_prompt"]


def test_explicit_positive_declaration_stays_a_requirement() -> None:
    scene = StoryboardSceneProposal.model_validate(
        {
            "title": "t",
            "description": "d",
            "constraints": [{"text": "赤い紙飛行機が主役", "polarity": "positive"}],
        }
    )
    assert scene.constraints == ("赤い紙飛行機が主役",)
    assert scene.negative_delta == ()


def test_constraint_object_without_declared_polarity_is_rejected() -> None:
    with pytest.raises(ValidationError):
        StoryboardSceneProposal.model_validate(
            {"title": "t", "description": "d", "constraints": [{"text": "no people"}]}
        )
    with pytest.raises(ValidationError):
        StoryboardSceneProposal.model_validate(
            {
                "title": "t",
                "description": "d",
                "constraints": [{"text": "x", "polarity": "sideways"}],
            }
        )


def test_declared_polarity_round_trips_through_the_stored_shape() -> None:
    scene = StoryboardSceneProposal.model_validate(
        {
            "title": "t",
            "description": "d",
            "constraints": [{"text": "no people", "polarity": "negative"}, "窓辺が起点"],
        }
    )
    restored = StoryboardSceneProposal.model_validate(scene.model_dump(mode="json"))
    assert restored.constraints == scene.constraints
    assert restored.negative_delta == scene.negative_delta


def _scene(**overrides: object) -> dict[str, object]:
    scene: dict[str, object] = {
        "ordinal": 1,
        "title": "窓辺の出発",
        "description": "朝の柔らかな光が差し込む部屋の窓辺に、赤い紙飛行機が置かれている。",
        "dynamic_tags": ["morning light", "windowsill", "red paper airplane"],
        "pose_action": "紙飛行機が窓枠の縁に斜めに置かれている",
        "expression": "静けさと期待",
        "composition_camera": "やや低い位置からの水平構図",
        "environment_background": "室内の窓辺、木枠の窓",
        "clothing_reinforcement": [],
        "negative_delta": ["人物・動物の追加は不要"],
        "constraints": ["赤い紙飛行機が主役、窓辺が起点、明るめの水彩調"],
        "placement": "bottom",
    }
    scene.update(overrides)
    return scene


def test_compile_moves_affirmative_constraints_to_visual_prompt() -> None:
    compiled = compile_storyboard_scene(_scene())
    assert "赤い紙飛行機が主役、窓辺が起点、明るめの水彩調" in compiled["visual_prompt"]
    assert "赤い紙飛行機" not in compiled["negative_prompt"]
    # negative_delta は従来どおり negative 側に残る。
    assert compiled["negative_prompt"] == "人物・動物の追加は不要"


def test_compile_keeps_plain_string_constraints_verbatim_in_visual_prompt() -> None:
    # フィールド配置が宣言そのもの: constraints のプレーン文字列は本文の
    # まま visual へ、negative は negative_delta だけから作る。
    compiled = compile_storyboard_scene(
        _scene(constraints=["窓辺が起点"], negative_delta=["no people"])
    )
    assert "窓辺が起点" in compiled["visual_prompt"]
    assert compiled["negative_prompt"] == "no people"


def test_compile_drops_not_applicable_clothing_placeholder_but_keeps_real_tags() -> None:
    compiled = compile_storyboard_scene(
        _scene(
            clothing_reinforcement=[
                {"region": "outfit", "tags": ["該当なし（物のみ）"]},
                {"region": "upper_body", "tags": ["blue jacket"]},
            ]
        )
    )
    assert "該当なし" not in compiled["visual_prompt"]
    assert "upper body: blue jacket" in compiled["visual_prompt"]


# 実受入の合成計画6場面（proposal.json から場面本文をそのまま転記）。
_REAL_SCENES: tuple[dict[str, object], ...] = (
    {
        "ordinal": 1,
        "title": "窓辺の出発",
        "description": "朝の柔らかな光が差し込む部屋の窓辺に、赤い紙飛行機が置かれている。窓は開け放たれ、外の春風が薄くレースのカーテンを揺らしている。飛行機はまだ静かに、旅の始まりを待っている。",
        "dynamic_tags": [
            "morning light",
            "windowsill",
            "red paper airplane",
            "open window",
            "spring breeze",
            "lace curtain",
            "stillness",
        ],
        "pose_action": "紙飛行機が窓枠の縁に斜めに置かれ、翼の先端がわずかに外の空に向かって浮いている",
        "expression": "静けさと期待",
        "composition_camera": "やや低い位置からの水平構図、飛行機を前景中央に、窓の向こうの庭を奥行きに",
        "environment_background": "室内の窓辺、木枠の窓、レースのカーテン、外にうっすら見える庭の緑",
        "clothing_reinforcement": [{"region": "outfit", "tags": ["該当なし（物のみ）"]}],
        "negative_delta": ["人物・動物の追加は不要"],
        "constraints": ["赤い紙飛行機が主役、窓辺が起点、明るめの水彩調"],
        "placement": "bottom",
    },
    {
        "ordinal": 2,
        "title": "窓を離れる瞬間",
        "description": "風が一気に窓を抜け、赤い紙飛行機がふわりと宙に舞い上がる。窓枠を離れ、翼が振動しながら上昇し、窓辺のカーテンがふわりと翻る。一瞬の浮遊感と解放の瞬間。",
        "dynamic_tags": [
            "launch",
            "lift-off",
            "flapping wings",
            "flying away from window",
            "curtain fluttering",
            "motion blur",
            "spring wind",
        ],
        "pose_action": "紙飛行機が窓枠から離れ、機体が斜め上方へ傾き、翼が上下に振られている",
        "expression": "解放と躍動",
        "composition_camera": "窓の内側から外へ抜ける構図、飛行機を画面中央やや右に、窓枠を左に切る、やや見下ろし",
        "environment_background": "窓枠とカーテン、外の庭の木漏れ日、浮かぶ花弁",
        "clothing_reinforcement": [{"region": "outfit", "tags": ["該当なし（物のみ）"]}],
        "negative_delta": ["人物・動物の追加は不要"],
        "constraints": ["離陸の一瞬、上昇の動きを明確に、窓との接離を表現"],
        "placement": "bottom",
    },
    {
        "ordinal": 3,
        "title": "春の庭を越えて",
        "description": "赤い紙飛行機は春の庭の上空を滑空する。満開の桜や花壇のチューリップが風に散り、花びらが飛行機の軌跡alongに舞い上がる。庭の草木の緑と花の色が鮮やかに広がる。",
        "dynamic_tags": [
            "soaring over garden",
            "spring flowers",
            "cherry blossoms",
            "tulips",
            "falling petals",
            "greenery",
            "mid-flight glide",
        ],
        "pose_action": "紙飛行機が庭の上空を水平に滑空し、翼は安定して広げられている",
        "expression": "自由と春の開放感",
        "composition_camera": "やや俯瞰の斜め上構図、飛行機を画面中央に、庭全体を背景に",
        "environment_background": "桜の枝、花壇、芝生、小径、春の花々が満開",
        "clothing_reinforcement": [{"region": "outfit", "tags": ["該当なし（物のみ）"]}],
        "negative_delta": ["人物・動物の追加は不要"],
        "constraints": ["庭の多層構造（花壇・木・芝）、花びらの舞、滑空の安定感"],
        "placement": "bottom",
    },
    {
        "ordinal": 4,
        "title": "風の迷い",
        "description": "庭の向こうから不規則な風が吹き上げ、赤い紙飛行機は大きく傾き、翼の片方が下がる。花びらが乱舞し、機体は一瞬、地面へと落ちかける。旅の途上の揺らぎと不安。",
        "dynamic_tags": [
            "unstable flight",
            "wind gust",
            "tilting airplane",
            "falling sensation",
            "scattered petals",
            "dramatic turn",
            "low altitude",
        ],
        "pose_action": "紙飛行機が右翼を大きく下げ、機体が傾き、鼻先がやや地面方向へ向いている",
        "expression": "一瞬の不安と緊張",
        "composition_camera": "ほぼ水平的な低位置から、傾いた飛行機を画面中央に、庭をぼかして奥に",
        "environment_background": "庭の草木が風に倒れ、散った花びらが巻き上がる",
        "clothing_reinforcement": [{"region": "outfit", "tags": ["該当なし（物のみ）"]}],
        "negative_delta": ["人物・動物の追加は不要"],
        "constraints": ["転の場面、 instability を明確に、傾き・落ちかけの緊張感"],
        "placement": "bottom",
    },
    {
        "ordinal": 5,
        "title": "小川への急降下",
        "description": "紙飛行機は風の転換に拾われ、ぐんと機体を反転させて小川方向へ滑降する。翼がなめらかに機体を修正し、水辺の光が近づいてくる。",
        "dynamic_tags": [
            "recovery",
            "sharp descent",
            "stream approach",
            "wing correction",
            "water shimmer",
            "diving motion",
            "tension release",
        ],
        "pose_action": "紙飛行機が機体を反転・修正し、滑らかな下降軌跡で小川へ向かう",
        "expression": "再起と軌道の修正",
        "composition_camera": "飛行機の後方やや上から前方を捉える追走構図、小川が画面奥に",
        "environment_background": "小川の流れ、水辺の石、草、反射する光",
        "clothing_reinforcement": [{"region": "outfit", "tags": ["該当なし（物のみ）"]}],
        "negative_delta": ["人物・動物の追加は不要"],
        "constraints": ["転からの回復、小川を明確に方向づけ、滑降の運動感"],
        "placement": "bottom",
    },
    {
        "ordinal": 6,
        "title": "小川の石の上に",
        "description": "赤い紙飛行機は小川の中にある平たい石の上に静かに着地する。水音が穏やかに響き、水面には桜の花弁と飛行機の影がゆらめく。旅の静かな結実。",
        "dynamic_tags": [
            "landing on stone",
            "stream water",
            "gentle settle",
            "reflections",
            "petals on water",
            "conclusion",
            "stillness return",
        ],
        "pose_action": "紙飛行機が石の上に静かに伏し、翼は水平に開いたまま、鼻先が水流方向を向く",
        "expression": "静かな達成と安堵",
        "composition_camera": "やや低い水平に近い構図、石と飛行機を前景に、小川の流れを背景にぼかす",
        "environment_background": "小川、平たい石、水面の反射、桜の花弁が漂う水辺",
        "clothing_reinforcement": [{"region": "outfit", "tags": ["該当なし（物のみ）"]}],
        "negative_delta": ["人物・動物の追加は不要"],
        "constraints": ["着地の静けさ、結の場面、水面と影で余韻を演出"],
        "placement": "bottom",
    },
)


def test_compile_real_object_only_proposal_keeps_constraints_out_of_negative() -> None:
    for scene in _REAL_SCENES:
        compiled = compile_storyboard_scene(scene)
        constraint = str(scene["constraints"][0])  # type: ignore[index]
        assert constraint in compiled["visual_prompt"]
        assert constraint not in compiled["negative_prompt"]
        # 衣装プレースホルダーは生成プロンプトへ出さない。
        assert "該当なし" not in compiled["visual_prompt"]
        # negative は negative_delta の除外だけになる。
        assert compiled["negative_prompt"] == "人物・動物の追加は不要"


def _object_only_request() -> StoryboardPlannerRequest:
    return StoryboardPlannerRequest(
        storyboard_id="seq_object_only",
        base_revision=1,
        direction="赤い紙飛行機が窓辺から小川へ飛ぶ物語",
        scene_count=6,
    )


def _character_request() -> StoryboardPlannerRequest:
    return StoryboardPlannerRequest(
        storyboard_id="seq_with_character",
        base_revision=1,
        direction="a quiet story",
        scene_count=2,
        explicit_character_id="char_aoi",
    )


def test_prompt_for_object_only_story_asks_for_reusable_subject_not_a_person() -> None:
    text = PromptStoreStoryboardProvider._prompt(_object_only_request())
    assert "No registered character is selected for this story" in text
    assert "the original request itself decides who or what appears" in text
    assert "Do not invent a person, animal, or character" not in text
    assert "repeat its short English tag in every scene's" in text
    assert "constraints holds affirmative requirements for the scene" in text
    assert "polarity" in text
    assert "Decide concrete appearance details for the character" not in text


def test_prompt_without_registration_respects_the_original_requests_cast() -> None:
    # 登録なしでも原文の主役・登場者（人物・動物・物）は尊重される。
    # 一律の人物/動物禁止になっていないことを各題材で確認する。
    for direction in ("少年が公園を歩く", "猫が眠る", "赤い紙飛行機が窓辺から小川へ飛ぶ物語"):
        request = StoryboardPlannerRequest(
            storyboard_id="seq_unregistered_cast",
            base_revision=1,
            direction=direction,
            scene_count=2,
        )
        text = PromptStoreStoryboardProvider._prompt(request)
        assert "No registered character is selected for this story" in text
        assert "Keep every protagonist and subject the original request names" in text
        assert (
            "do not add any person, animal, or character that the original request does not contain"
            in text
        )
        assert "Do not invent a person, animal, or character" not in text
        assert "If the original request features a person" in text


def test_prompt_for_registered_character_keeps_appearance_instruction() -> None:
    text = PromptStoreStoryboardProvider._prompt(_character_request())
    assert (
        "Decide concrete appearance details for the character (hair color, hair style, facial features)"
        in text
    )
    assert "Preserve all registered character attributes if already provided" in text
    assert "constraints holds affirmative requirements for the scene" in text
    assert "No registered character is selected for this story" not in text


def test_prompt_with_pinned_character_material_uses_character_branch() -> None:
    request = StoryboardPlannerRequest(
        storyboard_id="seq_material_character",
        base_revision=1,
        direction="a quiet story",
        scene_count=2,
        material_selection={
            "location": {
                "candidate_id": "vpc_loc",
                "component_revision_id": "vpcr_loc",
                "label": "room",
                "revision": 1,
            },
            "character": {
                "candidate_id": "vpc_char",
                "component_revision_id": "vpcr_char",
                "label": "hero",
                "revision": 1,
            },
            "outfit": {
                "candidate_id": "vpc_out",
                "component_revision_id": "vpcr_out",
                "label": "coat",
                "revision": 1,
            },
            "emotion": {
                "candidate_id": "vpc_emo",
                "component_revision_id": "vpcr_emo",
                "label": "calm",
                "revision": 1,
            },
        },
    )
    text = PromptStoreStoryboardProvider._prompt(request)
    assert "Decide concrete appearance details for the character" in text
    assert "No registered character is selected for this story" not in text


def test_repair_prompt_carries_the_same_subject_contract() -> None:
    repair = PromptStoreStoryboardProvider._scene_repair_prompt(
        _object_only_request(), frozen_base_revision=1, material_digest="digest"
    )
    assert "No registered character is selected for this story" in repair
    assert "the original request itself decides who or what appears" in repair
    assert "constraints holds affirmative requirements for the scene" in repair

    repair_character = PromptStoreStoryboardProvider._scene_repair_prompt(
        _character_request(), frozen_base_revision=1, material_digest="digest"
    )
    assert "Decide concrete appearance details for the character" in repair_character
    assert "No registered character is selected for this story" not in repair_character


# --- 1794019858: 実 local LLM が 6場面すべて expression=null を返し、
# string 検証で 6エラー＋scenes空エラーになって停止した実不具合。
# 非適用 field は意味を捏造せず空文字で出す契約と、モデル null に対する
# 限定修復経路（上限超過時は未修復のまま fail-closed）の回帰をここに置く。


def _proposal(
    scenes: list[dict[str, object]], *, scene_count: int | None = None
) -> dict[str, object]:
    return {
        "proposal_id": "sbp_null_repair",
        "contract_version": "storyboard-planner.v1",
        "storyboard_id": "seq_object_only",
        "base_revision": 1,
        "requested_scene_count": len(scenes) if scene_count is None else scene_count,
        "direction": "赤い紙飛行機が窓辺から小川へ飛ぶ物語",
        "scenes": scenes,
    }


def _null_expression_scenes() -> list[dict[str, object]]:
    scenes = copy.deepcopy(_REAL_SCENES)
    for scene in scenes:
        scene["expression"] = None
    return scenes  # type: ignore[return-value]


def test_null_expression_in_all_six_scenes_is_repaired_to_empty_string() -> None:
    scenes = _null_expression_scenes()
    proposal = validate_storyboard_planner_proposal(_proposal(scenes))
    assert len(proposal.scenes) == 6
    assert all(scene.expression == "" for scene in proposal.scenes)
    # 主役・極性は修復で変わらない。expression は値を捏造しない。
    compiled = compile_storyboard_scene(proposal.scenes[0].model_dump(mode="json"))
    assert "赤い紙飛行機が主役、窓辺が起点、明るめの水彩調" in compiled["visual_prompt"]
    assert compiled["negative_prompt"] == "人物・動物の追加は不要"
    assert "null" not in compiled["visual_prompt"]
    # 呼び出し側の dict は書き換えない（修復はコピーへ適用する）。
    assert scenes[0]["expression"] is None


def test_null_optional_scene_text_fields_are_repaired() -> None:
    # 1場面あたりの修復上限（3件）以内に収まるよう、2場面に分けて全6 field を覆う。
    first = _scene(pose_action=None, composition_camera=None, environment_background=None)
    second = _scene(ordinal=2, expression=None, speaker=None, dialogue=None)
    proposal = validate_storyboard_planner_proposal(_proposal([first, second], scene_count=2))
    repaired_first, repaired_second = proposal.scenes
    assert repaired_first.pose_action == ""
    assert repaired_first.composition_camera == ""
    assert repaired_first.environment_background == ""
    assert repaired_first.expression == "静けさと期待"
    assert repaired_second.expression == ""
    assert repaired_second.speaker == ""
    assert repaired_second.dialogue == ""
    assert repaired_second.pose_action == "紙飛行機が窓枠の縁に斜めに置かれている"


def test_null_in_required_scene_text_is_not_repaired() -> None:
    for field in ("title", "description"):
        with pytest.raises(StoryboardPlannerValidationError):
            validate_storyboard_planner_proposal(_proposal([_scene(**{field: None})]))


def test_non_string_scene_text_is_not_repaired() -> None:
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(_proposal([_scene(expression=123)]))
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(_proposal([_scene(expression="a\x01b")]))
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(_proposal([_scene(expression="x" * 241)]))


def test_null_placement_is_not_repaired() -> None:
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(_proposal([_scene(placement=None)]))


def test_null_repair_refuses_more_than_three_nulls_in_one_scene() -> None:
    scene = _scene(expression=None, pose_action=None, speaker=None, dialogue=None)
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(_proposal([scene]))


def test_null_repair_refuses_more_than_eighteen_nulls_in_total() -> None:
    scenes = [_scene(ordinal=index + 1, expression=None, speaker=None) for index in range(12)]
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(_proposal(scenes, scene_count=12))


def test_prompt_and_repair_prompt_forbid_null_for_string_fields() -> None:
    text = PromptStoreStoryboardProvider._prompt(_object_only_request())
    assert "never use null for a string field" in text
    assert 'write "" (an empty string), not null' in text
    assert "for example expression when the scene shows no person or animal face" in text
    repair = PromptStoreStoryboardProvider._scene_repair_prompt(
        _object_only_request(), frozen_base_revision=1, material_digest="digest"
    )
    assert "never use null for a string field" in repair
    assert 'write "" (an empty string), not null' in repair
    character_text = PromptStoreStoryboardProvider._prompt(_character_request())
    assert "never use null for a string field" in character_text
