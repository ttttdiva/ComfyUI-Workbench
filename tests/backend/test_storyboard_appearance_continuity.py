"""Storyboard 人物・衣装の連続性外見具体化と全scene伝達の focused tests (Task d98351cf)。"""

from __future__ import annotations

import json
from types import SimpleNamespace
import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.sequence import SequenceItem, SequenceSnapshot
from generation_studio.prompt_shortcodes import ShortcodeDictionary, ShortcodeEntry
from generation_studio.storyboard_automation import StoryboardAutomationRequest
from generation_studio.storyboard_automation_compiler import (
    storyboard_automation_prompt_compiler,
)
from generation_studio.storyboard_planner import (
    validate_storyboard_planner_proposal,
    STORYBOARD_PLANNER_CONTRACT_VERSION,
    PromptStoreStoryboardProvider,
    StoryboardMaterialSelection,
    StoryboardPlannerProposal,
    StoryboardPlannerRequest,
    StoryboardReusableCharacterContext,
    compile_storyboard_scene,
    planner_context_from_sequence,
)
from generation_studio.variation_program import PromptComponentRevision


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_storyboard_appearance",
        session_id="ses_storyboard_appearance",
        workspace_id="wsp_2eae928f43edd976600dc2c9",
        project_id="prj_d9a9570a679a17da296d4584",
        role=MembershipRole.EDITOR,
    )


def _revision(
    role: str,
    revision_id: str,
    component_id: str,
    source: str,
    *,
    negative_source: str = "",
) -> PromptComponentRevision:
    return PromptComponentRevision.model_validate(
        {
            "component_revision_id": revision_id,
            "component_id": component_id,
            "revision": 1,
            "label": f"{role} material",
            "template_source": source,
            "default_category": "default",
            "negative_template_source": negative_source,
            "namespace_path": f"storyboard/{role}",
            "role_id": role,
            "component_kind": "selectable",
            "status": "active",
            "metadata": {"kind": "generic"},
        }
    )


class _RevisionStore:
    def __init__(self, rows: dict[str, object]) -> None:
        self.rows = rows

    async def get_component_revision(self, scope: object, revision_id: str) -> object:
        del scope
        return self.rows[revision_id]


def _material_store() -> _RevisionStore:
    return _RevisionStore(
        {
            "vpcr_loc_cafe": _revision("background", "vpcr_loc_cafe", "vpc_loc_cafe", "quiet sunny cafe"),
            "vpcr_char_male": _revision("character", "vpcr_char_male", "vpc_char_male", "adult male, soft face, medium hair"),
            "vpcr_outfit_vest": _revision("outfit", "vpcr_outfit_vest", "vpc_outfit_vest", "shirt上にニットベスト"),
            "vpcr_emo_gentle": _revision("expression", "vpcr_emo_gentle", "vpc_emo_gentle", "gentle calm expression"),
        }
    )


def _base_context(store: _RevisionStore) -> dict[str, object]:
    return {
        "scope": _scope(),
        "component_revision_store": store,
        "image_model_selection": {
            "image_model_selection_id": "ims_cattower_v11",
            "engine_id": "comfy",
            "family_id": "sdxl",
            "model_id": "mdl_cattower_v11",
            "provider_id": "comfy",
            "provider_family": "stable_diffusion",
            "settings": {"steps": 28, "cfg": 5.0},
        },
    }


def _request_4materials() -> StoryboardAutomationRequest:
    return StoryboardAutomationRequest(
        sequence_id="seq_892244406e4fdd16ec7735aa",
        operation_idempotency_key="continuity-test-run-1",
        seed=42,
        image_model_selection_id="ims_cattower_v11",
        material_selection={
            "location": {
                "candidate_id": "vpc_loc_cafe",
                "component_revision_id": "vpcr_loc_cafe",
                "label": "日当たりのカフェ",
                "revision": 1,
            },
            "character": {
                "candidate_id": "vpc_char_male",
                "component_revision_id": "vpcr_char_male",
                "label": "成人男性",
                "revision": 1,
            },
            "outfit": {
                "candidate_id": "vpc_outfit_vest",
                "component_revision_id": "vpcr_outfit_vest",
                "label": "ニットベストとシャツ",
                "revision": 1,
            },
            "emotion": {
                "candidate_id": "vpc_emo_gentle",
                "component_revision_id": "vpcr_emo_gentle",
                "label": "穏やかな顔",
                "revision": 1,
            },
        },
    )


@pytest.mark.asyncio
async def test_appearance_continuity_applied_consistently_across_all_3_scenes() -> None:
    """4素材 snapshot の同一 revision を保ちつつ、未指定の外見具体情報が全3シーンへ一貫して反映される。"""
    store = _material_store()
    context = _base_context(store)

    concrete_hair = "short dark brown hair, gentle brown eyes"
    concrete_outfit = "navy blue knit vest over crisp white collared shirt"

    story_context = {
        "character_name": "Ken",
        "base_positive": concrete_hair,
        "invariant_outfit": concrete_outfit,
    }

    sequence = SequenceSnapshot(
        id="seq_892244406e4fdd16ec7735aa",
        title="午後のひととき",
        summary="3シーンの日常物語",
        image_model_selection_id="ims_cattower_v11",
        provenance={
            "storyboard_planner": {
                "proposal_id": "sbp_continuity_proof",
                "story_text": "ケンは静かなカフェで温かいお茶を楽しみ、友人に手を振った。",
                "context": story_context,
            }
        },
        items=(
            SequenceItem(
                item_id="sqi_scene_1",
                ordinal=1,
                title="カフェ到着",
                description="ケンがカフェのドアを開けて店内に入る",
                visual_prompt="standing by door, opening entrance, warm indoor sunlight",
                overrides={"storyboard_scene": {"context": story_context}},
            ),
            SequenceItem(
                item_id="sqi_scene_2",
                ordinal=2,
                title="お茶の時間",
                description="席に座って温かいマグカップを両手で持つ",
                visual_prompt="sitting at wooden table, holding ceramic mug, steam rising",
                overrides={"storyboard_scene": {"context": story_context}},
            ),
            SequenceItem(
                item_id="sqi_scene_3",
                ordinal=3,
                title="見送り",
                description="窓際で立ち上がり、ガラス越しに笑顔で手を振る",
                visual_prompt="standing by window, waving hand, bright smile, sunflare",
                overrides={"storyboard_scene": {"context": story_context}},
            ),
        ),
    )

    compiled = await storyboard_automation_prompt_compiler(
        sequence,
        {},
        _request_4materials(),
        context,
    )

    assert len(compiled["items"]) == 3

    for index, item in enumerate(compiled["items"]):
        prompt = item["visual_prompt"]
        assert "short dark brown hair" in prompt, f"scene {index + 1} missing concrete hair"
        assert "navy blue knit vest over crisp white collared shirt" in prompt, f"scene {index + 1} missing concrete outfit"
        assert "quiet sunny cafe" in prompt
        assert "gentle calm expression" in prompt
        trace = item["trace"]
        assert trace["appearance_continuity"]["applied"] is True
        assert trace["appearance_continuity"]["character"] == concrete_hair
        assert trace["appearance_continuity"]["outfit"] == concrete_outfit

    assert "standing by door" in compiled["items"][0]["visual_prompt"]
    assert "sitting at wooden table" in compiled["items"][1]["visual_prompt"]
    assert "standing by window" in compiled["items"][2]["visual_prompt"]


@pytest.mark.asyncio
async def test_registered_character_invariants_are_preserved_over_generic_completions() -> None:
    """登録済み character の固定属性（名前、固有の髪色など）は最優先され、未指定の衣装のみが補完される。"""
    store = _material_store()
    context = _base_context(store)

    registered_hair = "Aoi, iconic deep blue hair, silver ribbon"
    completed_outfit = "tailored dark gray coat over white knit sweater"

    sequence = SequenceSnapshot(
        id="seq_aoi_continuity",
        title="アオイの散歩",
        image_model_selection_id="ims_cattower_v11",
        character={
            "character_id": "chr_aoi_official",
            "name": "Aoi",
            "positive_prompt": registered_hair,
        },
        provenance={
            "storyboard_planner": {
                "context": {
                    "character_id": "chr_aoi_official",
                    "character_name": "Aoi",
                    "base_positive": registered_hair,
                    "invariant_outfit": completed_outfit,
                }
            }
        },
        items=(
            SequenceItem(
                item_id="sqi_aoi_1",
                ordinal=1,
                title="朝の散歩",
                description="アオイが歩く",
                visual_prompt="walking path, morning breeze",
            ),
        ),
    )

    compiled = await storyboard_automation_prompt_compiler(
        sequence,
        {},
        _request_4materials(),
        context,
    )

    item = compiled["items"][0]
    prompt = item["visual_prompt"]

    assert "Aoi, iconic deep blue hair, silver ribbon" in prompt
    assert "tailored dark gray coat over white knit sweater" in prompt
    assert item["trace"]["appearance_continuity"]["character"] == registered_hair
    assert item["trace"]["appearance_continuity"]["outfit"] == completed_outfit


@pytest.mark.asyncio
async def test_legacy_sequence_without_continuity_remains_backward_compatible() -> None:
    """共通 context が未指定の legacy sequence は従来通り正常に動作し、壊れない。"""
    store = _material_store()
    context = _base_context(store)

    sequence = SequenceSnapshot(
        id="seq_legacy_no_context",
        title="旧形式シーケンス",
        image_model_selection_id="ims_cattower_v11",
        items=(
            SequenceItem(
                item_id="sqi_legacy_1",
                ordinal=1,
                title="旧シーン",
                description="何もない旧シーン",
                visual_prompt="simple scene",
            ),
        ),
    )

    compiled = await storyboard_automation_prompt_compiler(
        sequence,
        {},
        _request_4materials(),
        context,
    )

    item = compiled["items"][0]
    assert "simple scene" in item["visual_prompt"]
    assert "quiet sunny cafe" in item["visual_prompt"]
    assert "shirt上にニットベスト" in item["visual_prompt"]
    assert item["trace"]["appearance_continuity"]["applied"] is False


def test_planner_prompt_instructs_appearance_continuity_without_banning_context() -> None:
    """企画 LLM へのプロンプトに外見具体化指示が含まれ、かつ素材固定時でも context の具体化を禁止していない。"""
    request = StoryboardPlannerRequest(
        storyboard_id="seq_test_contract",
        base_revision=1,
        direction="穏やかな日常生活",
        scene_count=3,
        material_selection=StoryboardMaterialSelection.model_validate(
            {
                "location": {"label": "カフェ", "candidate_id": "c1", "component_revision_id": "r1"},
                "character": {"label": "成人男性", "candidate_id": "c2", "component_revision_id": "r2"},
                "outfit": {"label": "ニットベスト", "candidate_id": "c3", "component_revision_id": "r3"},
                "emotion": {"label": "穏やか", "candidate_id": "c4", "component_revision_id": "r4"},
            }
        ),
    )

    prompt_text = PromptStoreStoryboardProvider._prompt(request)

    assert "concrete appearance details" in prompt_text
    assert "base_positive" in prompt_text
    assert "invariant_outfit" in prompt_text
    assert "Do not return character_context" not in prompt_text


def test_reusable_character_context_normalizes_appearance_aliases() -> None:
    """LLM が character_appearance や outfit_appearance などの命名で返しても正規化される。"""
    context = StoryboardReusableCharacterContext.model_validate(
        {
            "character_appearance": "short black hair, dark eyes",
            "outfit_appearance": "navy blazer with gold buttons",
            "characterName": "Ryo",
        }
    )

    assert context.base_positive == "short black hair, dark eyes"
    assert context.invariant_outfit == "navy blazer with gold buttons"
    assert context.character_name == "Ryo"


def test_planner_context_from_sequence_recovers_provenance_continuity() -> None:
    """SequenceSnapshot の provenance に保存された共通 context が再開・再計画時に引き継がれる。"""
    sequence = SequenceSnapshot(
        id="seq_resume_test",
        title="再開テスト",
        image_model_selection_id="ims_cattower_v11",
        provenance={
            "storyboard_planner": {
                "context": {
                    "character_name": "Ken",
                    "base_positive": "short dark brown hair",
                    "invariant_outfit": "navy knit vest",
                }
            }
        },
        items=(
            SequenceItem(
                item_id="sqi_resume_1",
                ordinal=1,
                title="再開シーン",
                description="再開用",
                visual_prompt="resume prompt",
            ),
        ),
    )

    recovered = planner_context_from_sequence(sequence)
    assert recovered.character_name == "Ken"
    assert recovered.base_positive == "short dark brown hair"
    assert recovered.invariant_outfit == "navy knit vest"


# --- Task d98351cf 局所 review 2点対応テスト ---


class _MockPromptStore:
    def __init__(self, output_dict: dict[str, object]) -> None:
        self.output_dict = output_dict
        self.providers = SimpleNamespace(
            capabilities=lambda: [
                SimpleNamespace(
                    provider_id="mock_prov",
                    model_id="mock_model",
                    enabled=True,
                    provider_kind="mock",
                    status="available",
                    default=True,
                )
            ]
        )

    def create_job(self, scope: object, request: object) -> object:
        del scope, request
        return SimpleNamespace(job_id="job_mock_1", draft_id="drf_mock_1", status="succeeded")

    def process_job(self, scope: object, job_id: object, **kwargs: object) -> object:
        del scope, job_id, kwargs
        return SimpleNamespace(job_id="job_mock_1", draft_id="drf_mock_1", status="succeeded")

    def get_draft(self, scope: object, draft_id: object) -> object:
        del scope, draft_id
        return SimpleNamespace(
            draft_id="drf_mock_1",
            current_revision_id="rev_mock_1",
            revisions=[
                SimpleNamespace(
                    revision_id="rev_mock_1",
                    revision=1,
                    output={"structured_content": self.output_dict},
                )
            ],
        )


@pytest.mark.asyncio
async def test_unregistered_explicit_context_invariants_are_preserved_over_contradictory_llm_proposal() -> None:
    """character_id が無くても、ユーザー/既存Sequenceから明示された非空の base_positive/invariant_outfit 等を LLM 返却値で上書きしない。"""
    llm_output = {
        "proposal_id": "sbp_test_unreg",
        "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "storyboard_id": "seq_unregistered_test",
        "base_revision": 1,
        "requested_scene_count": 1,
        "story_text": "テストストーリー",
        "context": {
            "character_name": "Contradictory Name",
            "base_positive": "contradictory blond ponytail",
            "invariant_outfit": "contradictory green hoodie",
            "base_negative": "contradictory negative",
            "global_style": "contradictory style",
        },
        "scenes": [
            {
                "ordinal": 1,
                "title": "シーン1",
                "description": "説明1",
                "dynamic_tags": ["standing"],
                "pose_action": "waiting",
                "expression": "calm",
                "composition_camera": "medium shot",
                "environment_background": "street",
                "clothing_reinforcement": [],
                "negative_delta": [],
                "constraints": [],
            }
        ],
    }

    prompt_store = _MockPromptStore(llm_output)
    provider = PromptStoreStoryboardProvider(prompt_store, scope=_scope(), legacy_fake_fallback=True)

    explicit_context = StoryboardReusableCharacterContext(
        character_name="Explicit Hero",
        base_positive="explicit silver bob cut, sharp gray eyes",
        invariant_outfit="explicit red trench coat over dark turtleneck",
        base_negative="explicit no blur",
        global_style="explicit cinematic film",
        identity_component_refs=(),
    )

    request = StoryboardPlannerRequest(
        storyboard_id="seq_unregistered_test",
        base_revision=1,
        direction="静かな物語",
        scene_count=1,
        context=explicit_context,
        material_selection=StoryboardMaterialSelection.model_validate(
            {
                "location": {"label": "通り", "candidate_id": "c1", "component_revision_id": "r1"},
                "character": {"label": "旅人", "candidate_id": "c2", "component_revision_id": "r2"},
                "outfit": {"label": "コート", "candidate_id": "c3", "component_revision_id": "r3"},
                "emotion": {"label": "冷静", "candidate_id": "c4", "component_revision_id": "r4"},
            }
        ),
    )

    proposal_dict = await provider.plan_scenes(request)
    proposal = validate_storyboard_planner_proposal(proposal_dict, storyboard_id=request.storyboard_id)

    # character_id が None でも、明示された全フィールドが最優先で維持されていること
    assert proposal.context.character_id is None
    assert proposal.context.character_name == "Explicit Hero"
    assert proposal.context.base_positive == "explicit silver bob cut, sharp gray eyes"
    assert proposal.context.invariant_outfit == "explicit red trench coat over dark turtleneck"
    assert proposal.context.base_negative == "explicit no blur"
    assert proposal.context.global_style == "explicit cinematic film"
    assert proposal.context.identity_component_refs == ()


@pytest.mark.asyncio
async def test_unspecified_new_story_retains_llm_appearance_completion() -> None:
    """新 story で request.context の外見が未指定の場合は、企画 LLM が具体化した外見を保持する。"""
    llm_output = {
        "proposal_id": "sbp_test_completion",
        "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "storyboard_id": "seq_new_story_test",
        "base_revision": 1,
        "requested_scene_count": 1,
        "story_text": "未指定からの新ストーリー",
        "context": {
            "character_name": "New Character",
            "base_positive": "short black messy hair, hazel eyes",
            "invariant_outfit": "navy knitted sweater over gray tee",
        },
        "scenes": [
            {
                "ordinal": 1,
                "title": "シーン1",
                "description": "説明1",
                "dynamic_tags": ["walking"],
                "pose_action": "stepping forward",
                "expression": "thoughtful",
                "composition_camera": "close up",
                "environment_background": "park",
                "clothing_reinforcement": [],
                "negative_delta": [],
                "constraints": [],
            }
        ],
    }

    prompt_store = _MockPromptStore(llm_output)
    provider = PromptStoreStoryboardProvider(prompt_store, scope=_scope(), legacy_fake_fallback=True)

    # 外見未指定の request.context
    request = StoryboardPlannerRequest(
        storyboard_id="seq_new_story_test",
        base_revision=1,
        direction="日常",
        scene_count=1,
        context=StoryboardReusableCharacterContext(),
        material_selection=StoryboardMaterialSelection.model_validate(
            {
                "location": {"label": "公園", "candidate_id": "c1", "component_revision_id": "r1"},
                "character": {"label": "青年", "candidate_id": "c2", "component_revision_id": "r2"},
                "outfit": {"label": "セーター", "candidate_id": "c3", "component_revision_id": "r3"},
                "emotion": {"label": "思案", "candidate_id": "c4", "component_revision_id": "r4"},
            }
        ),
    )

    proposal_dict = await provider.plan_scenes(request)
    proposal = validate_storyboard_planner_proposal(proposal_dict, storyboard_id=request.storyboard_id)

    # 未指定だった外見具体情報が LLM 返却値から正しく保持されること
    assert proposal.context.base_positive == "short black messy hair, hazel eyes"
    assert proposal.context.invariant_outfit == "navy knitted sweater over gray tee"
    assert proposal.context.character_name == "New Character"


@pytest.mark.asyncio
async def test_provided_shortcode_dictionary_retains_continuity_across_all_3_scenes() -> None:
    """明示 provided dictionary 経路で base_positive に shortcode がある場合でも、共通 continuity が最終 model prompt に 1 回残る。"""
    store = _material_store()
    context = _base_context(store)

    # 明示 provided dictionary を設定（derive_material_shortcode_dictionary は使用しない）
    context["shortcode_dictionary"] = ShortcodeDictionary(
        dictionary_id="dict_provided_custom",
        revision=1,
        entries={
            "character": ShortcodeEntry(
                key="character",
                default_tags="traveler in wind",
                description="provided character definition",
            ),
            "outfit": ShortcodeEntry(
                key="outfit",
                default_tags="standard uniform",
                description="provided outfit definition",
            ),
        },
    )

    concrete_hair = "short dark brown hair, gentle brown eyes"
    concrete_outfit = "navy blue knit vest over crisp white collared shirt"

    story_context = {
        "character_name": "Ken",
        "base_positive": concrete_hair,
        "invariant_outfit": concrete_outfit,
    }

    # 各シーンの visual_prompt に <character> と <outfit> shortcode を使用
    sequence = SequenceSnapshot(
        id="seq_shortcode_provided_test",
        title="ショートコード3シーン",
        image_model_selection_id="ims_cattower_v11",
        provenance={
            "storyboard_planner": {
                "proposal_id": "sbp_shortcode_proof",
                "story_text": "旅人は風の中で佇んでいた。",
                "context": story_context,
            }
        },
        items=(
            SequenceItem(
                item_id="sqi_sc_1",
                ordinal=1,
                title="出会い",
                description="風の中で出会う",
                visual_prompt="standing on cliff, <character>, <outfit>, sunset glow",
                overrides={"storyboard_scene": {"context": story_context}},
            ),
            SequenceItem(
                item_id="sqi_sc_2",
                ordinal=2,
                title="休息",
                description="焚き火のそばで",
                visual_prompt="sitting by campfire, <character>, <outfit>, evening warmth",
                overrides={"storyboard_scene": {"context": story_context}},
            ),
            SequenceItem(
                item_id="sqi_sc_3",
                ordinal=3,
                title="出発",
                description="次の街へ歩き出す",
                visual_prompt="walking path, <character>, <outfit>, morning dawn",
                overrides={"storyboard_scene": {"context": story_context}},
            ),
        ),
    )

    compiled = await storyboard_automation_prompt_compiler(
        sequence,
        {},
        _request_4materials(),
        context,
    )

    assert len(compiled["items"]) == 3

    # 全3シーンで shortcode の展開結果（"traveler in wind", "standard uniform"）と、
    # 共通 continuity（concrete_hair, concrete_outfit）が両方 1 回ずつ含まれていること
    for index, item in enumerate(compiled["items"]):
        prompt = item["visual_prompt"]
        # shortcode から展開されたタグ
        assert "traveler in wind" in prompt, f"scene {index + 1} missing shortcode character"
        assert "standard uniform" in prompt, f"scene {index + 1} missing shortcode outfit"
        # provided dictionary 経路でも欠落せず残った共通 continuity
        assert "short dark brown hair" in prompt, f"scene {index + 1} missing concrete hair continuity"
        assert "navy blue knit vest over crisp white collared shirt" in prompt, f"scene {index + 1} missing concrete outfit continuity"
        # 1回だけ出現していることの確認（重複がないこと）
        assert prompt.count("short dark brown hair") == 1
        assert prompt.count("navy blue knit vest over crisp white collared shirt") == 1
