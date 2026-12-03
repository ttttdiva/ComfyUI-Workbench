"""Storyboard automation Prompt compiler の focused contract tests。"""

from __future__ import annotations

import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.sequence import SequenceItem, SequenceSnapshot
from generation_studio.storyboard_automation import StoryboardAutomationRequest
from generation_studio.storyboard_automation_compiler import (
    StoryboardPromptCompilerMismatch,
    StoryboardPromptCompilerUnavailable,
    create_storyboard_automation_prompt_compiler,
    storyboard_automation_prompt_compiler,
)
from generation_studio.variation_program import PromptComponentRevision


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_storyboard_compiler",
        session_id="ses_storyboard_compiler",
        workspace_id="wsp_storyboard_compiler",
        project_id="prj_storyboard_compiler",
        role=MembershipRole.OWNER,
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


def _sequence() -> SequenceSnapshot:
    return SequenceSnapshot(
        id="seq_storyboard_compiler",
        title="雨上がりの散歩",
        summary="一般創作 fixture",
        image_model_selection_id="ims_local_storyboard",
        items=(
            SequenceItem(
                item_id="sqi_storyboard_scene_1",
                ordinal=1,
                title="駅前の光",
                description="二人が駅前で再会する",
                visual_prompt="cinematic reunion",
                negative_prompt="blur",
            ),
        ),
    )


def _request() -> StoryboardAutomationRequest:
    return StoryboardAutomationRequest(
        sequence_id="seq_storyboard_compiler",
        operation_idempotency_key="storyboard-compiler-test-1",
        seed=17,
        image_model_selection_id="ims_local_storyboard",
        material_selection={
            "location": {
                "candidate_id": "vpc_background_1",
                "component_revision_id": "vpcr_background_1",
                "label": "駅前",
                "revision": 1,
            },
            "character": {
                "candidate_id": "vpc_character_1",
                "component_revision_id": "vpcr_character_1",
                "label": "成人の旅人",
                "revision": 1,
            },
            "outfit": {
                "candidate_id": "vpc_outfit_1",
                "component_revision_id": "vpcr_outfit_1",
                "label": "青いコート",
                "revision": 1,
            },
            "emotion": {
                "candidate_id": "vpc_expression_1",
                "component_revision_id": "vpcr_expression_1",
                "label": "穏やかな喜び",
                "revision": 1,
            },
        },
        generation_settings={"cfg": 4.0, "lora_1_id": "lora_existing"},
    )


class _RevisionStore:
    def __init__(self, rows: dict[str, object]) -> None:
        self.rows = rows
        self.calls: list[tuple[object, str]] = []

    async def get_component_revision(self, scope: object, revision_id: str) -> object:
        self.calls.append((scope, revision_id))
        return self.rows[revision_id]


def _context(store: _RevisionStore) -> dict[str, object]:
    return {
        "scope": _scope(),
        "component_revision_store": store,
        "image_model_selection": {
            "image_model_selection_id": "ims_local_storyboard",
            "engine_id": "comfy",
            "family_id": "sdxl",
            "model_id": "mdl_local_sdxl",
            "provider_id": "comfy",
            "provider_family": "stable_diffusion",
            "settings": {"steps": 24},
            "loras": [{"id": "lora_existing", "strength": 0.7, "enabled": True}],
        },
        "shortcode_dictionary": {
            "dictionary_id": "storyboard",
            "revision": 3,
            "entries": {
                "accent": {
                    "default_tags": "soft daylight",
                    "model_family_tags": {"sdxl": "cinematic soft daylight"},
                }
            },
        },
    }


def _store() -> _RevisionStore:
    return _RevisionStore(
        {
            "vpcr_background_1": _revision("background", "vpcr_background_1", "vpc_background_1", "station <accent>"),
            "vpcr_character_1": _revision("character", "vpcr_character_1", "vpc_character_1", "adult traveler"),
            "vpcr_outfit_1": _revision("outfit", "vpcr_outfit_1", "vpc_outfit_1", "blue coat"),
            "vpcr_expression_1": _revision("expression", "vpcr_expression_1", "vpc_expression_1", "quiet joy"),
        }
    )


@pytest.mark.asyncio
async def test_compiler_resolves_pinned_materials_and_model_aware_shortcode() -> None:
    store = _store()
    result = await storyboard_automation_prompt_compiler(
        _sequence(),
        {},
        _request(),
        _context(store),
    )

    item = result["items"][0]
    assert result["renderer_target"] == "stable_diffusion"
    assert "cinematic reunion" in item["visual_prompt"]
    assert "cinematic soft daylight" in item["visual_prompt"]
    assert "station" in item["visual_prompt"]
    assert "adult traveler" in item["visual_prompt"]
    assert item["negative_prompt"].startswith("blur")
    assert item["trace"]["compiled_prompt"] == item["visual_prompt"]
    assert item["trace"]["compiled_negative_prompt"] == item["negative_prompt"]
    assert item["trace"]["shortcode"]["dictionary_revision_str"] == "storyboard@rev3"
    assert {row["component_revision_id"] for row in item["trace"]["materials"]} == {
        "vpcr_background_1",
        "vpcr_character_1",
        "vpcr_outfit_1",
        "vpcr_expression_1",
    }
    assert item["trace"]["loras"][0]["resource_id"] == "lora_existing"
    assert len(store.calls) == 4


@pytest.mark.asyncio
async def test_compiler_is_reproducible_for_same_sequence_and_seed() -> None:
    first = await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), _context(_store()))
    second = await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), _context(_store()))

    assert first["items"][0]["visual_prompt"] == second["items"][0]["visual_prompt"]
    assert first["items"][0]["trace"]["trace_checksum"] == second["items"][0]["trace"]["trace_checksum"]


@pytest.mark.asyncio
async def test_compiler_does_not_invent_model_or_lora_when_selection_is_missing() -> None:
    context = _context(_store())
    context.pop("image_model_selection")

    with pytest.raises(StoryboardPromptCompilerUnavailable, match="resolved image model selection"):
        await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), context)


@pytest.mark.asyncio
async def test_compiler_requires_resolved_scope_even_with_preloaded_revisions() -> None:
    context = _context(_store())
    context.pop("component_revision_store")
    context["component_revisions"] = _store().rows
    context.pop("scope")

    with pytest.raises(StoryboardPromptCompilerUnavailable, match="scope is required"):
        await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), context)


@pytest.mark.asyncio
async def test_compiler_rejects_component_revision_outside_scope() -> None:
    store = _store()
    foreign = store.rows["vpcr_background_1"].model_dump(mode="python")
    foreign["workspace_id"] = "wsp_foreign_storyboard"
    store.rows["vpcr_background_1"] = foreign

    with pytest.raises(StoryboardPromptCompilerMismatch, match="outside"):
        await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), _context(store))


@pytest.mark.asyncio
async def test_scope_bound_factory_uses_captured_store_catalog_and_dictionary() -> None:
    store = _store()
    scope = _scope()

    async def resolve_model(selection_id: str, *, scope: object) -> dict[str, object]:
        assert scope == _scope()
        return {
            "image_model_selection_id": selection_id,
            "family_id": "sdxl",
            "provider_family": "stable_diffusion",
            "model_id": "mdl_catalog_sdxl",
        }

    async def dictionary_provider(scope: object) -> dict[str, object]:
        assert scope == _scope()
        return _context(store)["shortcode_dictionary"]  # type: ignore[return-value]

    compiler = create_storyboard_automation_prompt_compiler(
        scope=scope,
        component_revision_store=store,
        image_selection_resolver=resolve_model,
        shortcode_dictionary_provider=dictionary_provider,
    )
    result = await compiler(
        _sequence(),
        {},
        _request(),
        {
            "scope": scope,
            "component_revision_store": object(),
            "image_model_selection": {"image_model_selection_id": "wrong"},
            "shortcode_dictionary": {"dictionary_id": "wrong"},
        },
    )

    assert result["image_model_selection_id"] == "ims_local_storyboard"
    assert result["items"][0]["trace"]["shortcode"]["dictionary_id"] == "storyboard"


def _pose_request() -> StoryboardAutomationRequest:
    base = _request().model_dump(mode="python")
    base["material_selection"]["pose"] = {
        "candidate_id": "vpc_pose_1",
        "component_revision_id": "vpcr_pose_1",
        "label": "embrace",
        "revision": 1,
        "party_size": 2,
        "template": "kneeling embrace from behind",
    }
    return StoryboardAutomationRequest.model_validate(base)


def _pose_store() -> _RevisionStore:
    store = _store()
    store.rows["vpcr_pose_1"] = _revision(
        "pose",
        "vpcr_pose_1",
        "vpc_pose_1",
        "kneeling embrace from behind",
    )
    return store


def _scene_item(item_id: str, ordinal: int, pose_action: str, *, uses_drawn_pose: bool | None) -> dict[str, object]:
    delta: dict[str, object] = {"pose_action": pose_action}
    if uses_drawn_pose is not None:
        delta["uses_drawn_pose"] = uses_drawn_pose
    return {
        "item_id": item_id,
        "ordinal": ordinal,
        "title": f"Scene {ordinal}",
        "description": pose_action,
        "visual_prompt": f"{pose_action}, cinematic reunion",
        "negative_prompt": "blur",
        "overrides": {"storyboard_planner_scene.v1": {"delta": delta}},
    }


@pytest.mark.asyncio
async def test_compiler_adds_pose_template_only_to_drawn_pose_scenes() -> None:
    sequence = {
        "id": "seq_storyboard_compiler",
        "title": "雨上がりの散歩",
        "image_model_selection_id": "ims_local_storyboard",
        "items": [
            _scene_item("sqi_storyboard_scene_1", 1, "walking forward", uses_drawn_pose=True),
            _scene_item("sqi_storyboard_scene_2", 2, "looking back", uses_drawn_pose=False),
        ],
    }
    result = await storyboard_automation_prompt_compiler(
        sequence,
        {},
        _pose_request(),
        _context(_pose_store()),
    )
    first, second = result["items"]
    assert "kneeling embrace from behind" in first["visual_prompt"]
    assert "walking forward" in first["visual_prompt"]
    assert "kneeling embrace from behind" not in second["visual_prompt"]
    assert "looking back" in second["visual_prompt"]
    assert "pose" in {row["role"] for row in first["trace"]["materials"]}
    assert "pose" not in {row["role"] for row in second["trace"]["materials"]}


@pytest.mark.asyncio
async def test_compiler_keeps_legacy_four_role_selection_without_pose() -> None:
    result = await storyboard_automation_prompt_compiler(
        _sequence(),
        {},
        _request(),
        _context(_store()),
    )
    prompt = result["items"][0]["visual_prompt"]
    assert "station" in prompt
    assert "kneeling embrace from behind" not in prompt
    assert {row["role"] for row in result["items"][0]["trace"]["materials"]} == {
        "location",
        "character",
        "outfit",
        "emotion",
    }


@pytest.mark.asyncio
async def test_scope_bound_factory_derives_dictionary_from_selected_revisions() -> None:
    store = _store()
    store.rows["vpcr_background_1"] = _revision(
        "background",
        "vpcr_background_1",
        "vpc_background_1",
        "station",
    )
    compiler = create_storyboard_automation_prompt_compiler(
        scope=_scope(),
        component_revision_store=store,
        image_selection_resolver=lambda selection_id: {
            "image_model_selection_id": selection_id,
            "family_id": "sdxl",
        },
    )

    result = await compiler(_sequence(), {}, _request(), {"scope": _scope()})

    shortcode = result["items"][0]["trace"]["shortcode"]
    assert shortcode["source"] == "variation_component_revisions"
    assert set(shortcode["metadata"]["entry_keys"]) == {
        "location",
        "background",
        "character",
        "outfit",
        "emotion",
        "expression",
    }


@pytest.mark.asyncio
async def test_derived_dictionary_rejects_unknown_nested_shortcode() -> None:
    store = _store()
    store.rows["vpcr_background_1"] = _revision(
        "background",
        "vpcr_background_1",
        "vpc_background_1",
        "station <unconfigured>",
    )
    compiler = create_storyboard_automation_prompt_compiler(
        scope=_scope(),
        component_revision_store=store,
        image_selection_resolver=lambda selection_id: {
            "image_model_selection_id": selection_id,
            "family_id": "sdxl",
        },
    )

    with pytest.raises(StoryboardPromptCompilerUnavailable, match="unresolved"):
        await compiler(_sequence(), {}, _request(), {"scope": _scope()})


@pytest.mark.asyncio
async def test_derived_dictionary_uses_scene_evaluated_values_once_with_dynamic_templates() -> None:
    store = _store()
    store.rows["vpcr_background_1"] = _revision(
        "background",
        "vpcr_background_1",
        "vpc_background_1",
        "station ${lighting:blue}",
        negative_source="no station haze",
    )
    store.rows["vpcr_character_1"] = _revision(
        "character",
        "vpcr_character_1",
        "vpc_character_1",
        "{traveler|walker}",
    )
    store.rows["vpcr_outfit_1"] = _revision(
        "outfit",
        "vpcr_outfit_1",
        "vpc_outfit_1",
        "__storyboard/fragments/coat__",
    )
    store.rows["vpcr_expression_1"] = _revision(
        "expression",
        "vpcr_expression_1",
        "vpc_expression_1",
        "${feeling:joy}",
    )
    fragment = {
        "component_id": "vpc_fragment_coat",
        "component_revision_id": "vpcr_fragment_coat",
        "revision": 1,
        "label": "coat fragment",
        "template_source": "blue coat",
        "default_category": "default",
        "namespace_path": "storyboard/fragments/coat",
        "component_kind": "fragment",
        "status": "active",
        "metadata": {"kind": "generic"},
    }
    scene = _sequence().items[0].model_copy(
        update={
            "visual_prompt": "story scene <location>",
            "negative_prompt": "avoid <location>",
        }
    )
    sequence = _sequence().model_copy(update={"items": (scene,)})
    compiler = create_storyboard_automation_prompt_compiler(
        scope=_scope(),
        component_revision_store=store,
        image_selection_resolver=lambda selection_id: {
            "image_model_selection_id": selection_id,
            "family_id": "sdxl",
        },
    )

    result = await compiler(
        sequence,
        {},
        _request(),
        {"scope": _scope(), "fragment_revisions": [fragment]},
    )

    item = result["items"][0]
    assert item["visual_prompt"].count("station") == 1
    assert "blue coat" in item["visual_prompt"]
    assert "no station haze" in item["negative_prompt"]
    assert "station blue" not in item["negative_prompt"]
    traces = {row["role"]: row for row in item["trace"]["materials"]}
    assert traces["location"]["positive_segments"][0]["evaluation"]["variable_traces"]
    assert traces["character"]["positive_segments"][0]["evaluation"]["choice_traces"]
    assert traces["outfit"]["positive_segments"][0]["evaluation"]["reference_traces"]
    assert item["trace"]["shortcode"]["metadata"]["source_values"]["location"].startswith(
        "station blue"
    )
    assert (
        item["trace"]["shortcode"]["positive_dictionary"]["dictionary_revision"]
        != item["trace"]["shortcode"]["negative_dictionary"]["dictionary_revision"]
    )


@pytest.mark.asyncio
async def test_shortcode_depth_exceeded_is_a_compiler_failure() -> None:
    chain = {
        chr(ord("a") + index): f"<{chr(ord('a') + index + 1)}>"
        for index in range(11)
    }
    chain["l"] = "leaf"
    context = _context(_store())
    context["shortcode_dictionary"] = {
        "entries": {
            key: {"default_tags": value}
            for key, value in chain.items()
        }
    }
    scene = _sequence().items[0].model_copy(update={"visual_prompt": "scene <a>"})
    sequence = _sequence().model_copy(update={"items": (scene,)})

    with pytest.raises(StoryboardPromptCompilerUnavailable, match="unresolved or cyclic"):
        await storyboard_automation_prompt_compiler(
            sequence,
            {},
            _request(),
            context,
        )


@pytest.mark.asyncio
async def test_shortcode_expansion_limit_is_a_compiler_failure() -> None:
    context = _context(_store())
    context["shortcode_dictionary"] = {
        "entries": {
            "a": {"default_tags": "<b>" * 20},
            "b": {"default_tags": "<c>" * 20},
            "c": {"default_tags": "<d>" * 20},
            "d": {"default_tags": "leaf"},
        }
    }
    scene = _sequence().items[0].model_copy(update={"visual_prompt": "scene <a>"})
    sequence = _sequence().model_copy(update={"items": (scene,)})

    with pytest.raises(StoryboardPromptCompilerUnavailable, match="expansion limit"):
        await storyboard_automation_prompt_compiler(
            sequence,
            {},
            _request(),
            context,
        )


def test_factory_can_explicitly_disable_component_dictionary_derivation() -> None:
    with pytest.raises(StoryboardPromptCompilerUnavailable, match="dictionary source"):
        create_storyboard_automation_prompt_compiler(
            scope=_scope(),
            component_revision_store=_store(),
            image_selection_resolver=lambda selection_id: {
                "image_model_selection_id": selection_id,
                "family_id": "sdxl",
            },
            derive_material_shortcode_dictionary=False,
        )


@pytest.mark.asyncio
async def test_revision_uses_scoped_stable_component_role_when_revision_omits_it():
    from generation_studio.storyboard_automation_compiler import _resolve_revision
    original = _revision('background', 'vpcr_background_1', 'vpc_background_1', 'station')
    class Store:
        async def get_component_revision(self, scope, revision_id):
            return original.model_copy(update={'role_id': None, 'namespace_path': ''})
        async def get_component(self, scope, component_id):
            return {'component_id': component_id, 'role_id': 'background',
                    'namespace_path': 'storyboard/background', 'component_kind': 'selectable', 'status': 'active'}
    ref = {'component_id': 'vpc_background_1', 'component_revision_id': 'vpcr_background_1',
           'component_role': 'background', 'revision': 1}
    result = await _resolve_revision(ref, scope=_scope(), context={'component_revision_store': Store()})
    assert result.role_id == 'background'
    with pytest.raises(StoryboardPromptCompilerMismatch, match='role changed'):
        await _resolve_revision({**ref, 'component_role': 'outfit'}, scope=_scope(), context={'component_revision_store': Store()})
@pytest.mark.asyncio
async def test_three_scenes_use_the_same_saved_character_revision() -> None:
    sequence = _sequence()
    original = sequence.items[0]
    sequence = sequence.model_copy(update={'items': tuple(
        original.model_copy(update={'item_id': f'sqi_scene_{index}', 'ordinal': index})
        for index in range(1, 4)
    )})
    request = _request()
    result = await storyboard_automation_prompt_compiler(sequence, {}, request, _context(_store()))
    assert len(result['items']) == 3
    for item in result['items']:
        character = [row for row in item['trace']['materials'] if row['component_id'] == 'vpc_character_1']
        assert len(character) == 1
        assert character[0]['component_revision_id'] == 'vpcr_character_1'



@pytest.mark.asyncio
@pytest.mark.parametrize("renderer", ["stable_diffusion", "novelai"])
@pytest.mark.parametrize("scene_negative", ["", "blurry, low quality"])
async def test_compiler_formatter_preserves_character_fragment_boundary(renderer: str, scene_negative: str) -> None:
    """Formatter がキャラ指定を省略してもローカル合成で保持する境界の検証。

    実ユーザープロンプト・実DB・外部LLM/GPUは一切使わず、
    完全に隔離された synthetic placeholder（unique token、重み、LoRA）のみを使用。
    """
    synth_store = _RevisionStore(
        {
            "vpcr_background_1": _revision(
                "background", "vpcr_background_1", "vpc_background_1", "coastal cliff"
            ),
            "vpcr_synth_char_1": _revision(
                "character",
                "vpcr_synth_char_1",
                "vpc_synth_char_1",
                "(synthetic_braid_wanderer:1.2), emerald eyes",
                negative_source="synthetic_generic_bad_anatomy",
            ),
            "vpcr_outfit_1": _revision(
                "outfit", "vpcr_outfit_1", "vpc_outfit_1", "traveler cloak"
            ),
            "vpcr_expression_1": _revision(
                "expression", "vpcr_expression_1", "vpc_expression_1", "calm expression"
            ),
        }
    )

    req = StoryboardAutomationRequest(
        sequence_id="seq_storyboard_compiler",
        operation_idempotency_key="storyboard-compiler-test-synth-boundary",
        seed=42,
        image_model_selection_id="ims_local_storyboard",
        material_selection={
            "location": {
                "candidate_id": "vpc_background_1",
                "component_revision_id": "vpcr_background_1",
                "label": "海岸断崖",
                "revision": 1,
            },
            "character": {
                "candidate_id": "vpc_synth_char_1",
                "component_revision_id": "vpcr_synth_char_1",
                "label": "合成キャラ",
                "revision": 1,
            },
            "outfit": {
                "candidate_id": "vpc_outfit_1",
                "component_revision_id": "vpcr_outfit_1",
                "label": "旅人の外套",
                "revision": 1,
            },
            "emotion": {
                "candidate_id": "vpc_expression_1",
                "component_revision_id": "vpcr_expression_1",
                "label": "静かな表情",
                "revision": 1,
            },
        },
        generation_settings={"cfg": 4.0, "lora_1_id": "lora_synth_fixture_a"},
    )

    ctx = _context(synth_store)
    ctx["image_model_selection"] = {
        "image_model_selection_id": "ims_local_storyboard",
        "engine_id": "comfy",
        "family_id": "sdxl",
        "model_id": "mdl_local_sdxl",
        "provider_id": "comfy",
        "provider_family": "stable_diffusion",
        "renderer_target": renderer,
        "settings": {"steps": 24},
        "loras": [{"id": "lora_synth_fixture_a", "strength": 0.8, "enabled": True}],
    }

    received_formatter_inputs: list[dict[str, object]] = []

    async def _omitting_formatter_stub(
        *,
        sequence: object,
        item: object,
        request: object,
        positive: str,
        negative: str,
        trace: dict[str, object],
        pending_job_ids: tuple[str, ...] = (),
    ) -> dict[str, object]:
        received_formatter_inputs.append(
            {
                "sequence": sequence, "item": item, "request": request,
                "positive": positive, "negative": negative, "trace": trace,
            }
        )
        return {
            "positive": "dramatic coastal cliff, masterpiece",
            "negative": scene_negative,
            "job_id": "job_synth_formatted_boundary_1",
        }

    ctx["scene_prompt_formatter"] = _omitting_formatter_stub

    sequence = _sequence()
    sequence = sequence.model_copy(update={"items": (sequence.items[0].model_copy(
        update={"negative_prompt": "synthetic_private_base_negative"}),)})
    result = await storyboard_automation_prompt_compiler(
        sequence,
        {},
        req,
        ctx,
    )

    assert len(received_formatter_inputs) == 1
    formatter_input = str(received_formatter_inputs[0])
    assert "cinematic reunion" in formatter_input
    assert renderer in formatter_input
    for protected in ("synthetic_braid_wanderer", "synthetic_generic_bad_anatomy", "synthetic_private_base_negative", "1.2", "lora_synth_fixture_a"):
        assert protected not in formatter_input

    compiled_item = result["items"][0]
    assert "dramatic coastal cliff" in compiled_item["visual_prompt"]
    from generation_studio.storyboard_automation_compiler import rewrite_prompt_emphasis
    assert rewrite_prompt_emphasis("(synthetic_braid_wanderer:1.2)", target=renderer) in compiled_item["visual_prompt"]
    assert "synthetic_generic_bad_anatomy" in compiled_item["negative_prompt"]
    assert compiled_item["negative_prompt"].count("synthetic_private_base_negative") == 1
    assert compiled_item["trace"]["loras"][0]["resource_id"] == "lora_synth_fixture_a"
    assert compiled_item["trace"]["loras"][0]["strength"] == 0.8
    updated = sequence.items[0].model_copy(update={"visual_prompt": compiled_item["visual_prompt"],
                                                   "negative_prompt": compiled_item["negative_prompt"]})
    again = await storyboard_automation_prompt_compiler(
        sequence.model_copy(update={"items": (updated,)}),
        {"prompt_compilation": {"items": [{"item_id": updated.item_id, "trace": compiled_item["trace"]}]}},
        req, ctx)
    assert again["items"][0]["visual_prompt"] == compiled_item["visual_prompt"]
    assert again["items"][0]["negative_prompt"] == compiled_item["negative_prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_enabled,enabled,compatible", [(True, True, True), (False, True, True), (True, False, True), (True, True, False)])
async def test_selected_lora_overlay_is_local(prompt_enabled, enabled, compatible):
    from generation_studio.image_recommendations import ImageRecommendationProjection, RecommendationResourceMismatch
    from types import SimpleNamespace

    resource = "wad_synthetic_lora1"
    projection = ImageRecommendationProjection(available=True, positive_prompt="synthetic_trigger",
        negative_prompt="synthetic_lora_negative", settings={"strength": 1.4})
    received = []
    async def formatter(**kwargs):
        received.append(str(kwargs))
        return {"positive": "synthetic_scene", "negative": ""}
    formatter.lora_lookup = lambda: {resource: SimpleNamespace(recommendation_projection=lambda: projection)}
    ctx = _context(_store())
    ctx["scene_prompt_formatter"] = formatter
    model = ctx["image_model_selection"]
    model["loras"] = []
    model["recommendation_catalog"] = {"selections": [{"image_model_selection_id": "ims_local_storyboard",
        "lora_options": [{"adapter_id": resource}] if compatible else [], "controls": []}]}
    request = _request().model_copy(update={"generation_settings": {"lora_1_id": resource,
        "lora_1_enabled": enabled, "lora_1_strength": 0.35,
        "recommendation_switches": {"loras": {resource: {"prompt_enabled": prompt_enabled, "settings_enabled": True}}}}})
    if not compatible:
        with pytest.raises(RecommendationResourceMismatch):
            await storyboard_automation_prompt_compiler(_sequence(), {}, request, ctx)
        return
    result = await storyboard_automation_prompt_compiler(_sequence(), {}, request, ctx)
    row = result["items"][0]
    expected = int(prompt_enabled and enabled)
    assert row["visual_prompt"].count("synthetic_trigger") == expected
    assert row["negative_prompt"].count("synthetic_lora_negative") == expected
    assert row["trace"]["generation_settings"]["lora_1_strength"] == 0.35
    assert "synthetic_trigger" not in received[0] and "synthetic_lora_negative" not in received[0]


@pytest.mark.asyncio
async def test_synthetic_pinned_material_reaches_sequence_run_request(monkeypatch):
    """固定revisionの本文をローカル合成し、Fake Queueの要求まで確認する。"""
    from types import SimpleNamespace
    from generation_studio import variation_program_postgres as component_store
    from generation_studio.image_recommendations import ImageRecommendationProjection
    from generation_studio.sequence import InMemorySequenceStore, SequenceService
    from generation_studio.storyboard_automation_compiler import rewrite_prompt_emphasis
    from generation_studio.storyboard_planner import StoryboardMaterialSelection

    roles = ("background", "character", "outfit", "expression")
    ids = iter(f"{prefix}_audit_{role}" for role in roles for prefix in ("vpc", "vpcr"))
    monkeypatch.setattr(component_store, "opaque_id", lambda _prefix: next(ids))
    store = component_store.InMemoryPromptProgramStore()
    for role in roles:
        await store.create_component(_scope(), {
            "namespace_path": f"audit/{role}", "component_kind": "selectable",
            "role_id": role, "label": "synthetic", "default_category": "default",
            "template_source": "(audit_synthetic_character:1.2)" if role == "character" else f"audit_{role}",
            "negative_template_source": "audit_synthetic_negative" if role == "character" else "",
            "metadata": {"kind": "generic"},
        })
    catalog = await store.list_component_catalog(_scope())
    assert len(catalog) == 4
    assert all(set(row) == {"component_id", "latest_revision_id", "namespace_path", "component_kind", "role_id", "status", "label"} for row in catalog)

    lora = "wad_audit_synthetic_lora"
    settings = {"lora_1_id": lora, "lora_1_enabled": True, "lora_1_strength": 0.35,
                "recommendation_switches": {"loras": {lora: {"prompt_enabled": True, "settings_enabled": True}}}}
    refs = {target: {"candidate_id": f"vpc_audit_{role}", "component_revision_id": f"vpcr_audit_{role}",
                     "label": "synthetic", "revision": 1}
            for target, role in (("location", "background"), ("character", "character"),
                                 ("outfit", "outfit"), ("emotion", "expression"))}
    request = _request().model_copy(update={"material_selection": StoryboardMaterialSelection.model_validate(refs), "generation_settings": settings})
    formatter_inputs = []

    async def formatter(**kwargs):
        formatter_inputs.append(kwargs)
        return {"positive": "audit_synthetic_scene", "negative": ""}

    recommendation = ImageRecommendationProjection(available=True, positive_prompt="audit_synthetic_trigger")
    formatter.lora_lookup = lambda: {lora: SimpleNamespace(recommendation_projection=lambda: recommendation)}
    context = _context(store)
    context["scene_prompt_formatter"] = formatter
    context["image_model_selection"]["loras"] = []
    context["image_model_selection"]["recommendation_catalog"] = {"selections": [{
        "image_model_selection_id": "ims_local_storyboard", "lora_options": [{"adapter_id": lora}], "controls": []}]}
    compiled = await storyboard_automation_prompt_compiler(_sequence(), {}, request, context)
    item = compiled["items"][0]
    assert "audit_synthetic_character" not in str(formatter_inputs)
    assert "audit_synthetic_negative" not in str(formatter_inputs)
    assert "audit_synthetic_trigger" not in str(formatter_inputs)

    captured = []
    async def fake_queue(run_request):
        captured.append(run_request)
        return {"status": "queued", "run_id": run_request.run_id}

    class FakeSelection:
        def resolve(self, selection_id):
            return {"image_model_selection_id": selection_id, "executor_kind": "fake", "provider_id": "fake", "settings": {}}

    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=FakeSelection(), async_run_queue_hook=fake_queue)
    sequence = _sequence()
    scene = sequence.items[0].model_copy(update={"visual_prompt": item["visual_prompt"], "negative_prompt": item["negative_prompt"]})
    service.create(sequence.model_copy(update={"items": (scene,)}))
    await service.generate_item_async(sequence.id, scene.item_id, generation_settings=settings)
    assert len(captured) == 1
    run = captured[0]
    assert rewrite_prompt_emphasis("(audit_synthetic_character:1.2)", target=compiled["renderer_target"]) in run.prompt
    assert "audit_synthetic_trigger" in run.prompt
    assert "audit_synthetic_negative" in run.negative_prompt
    assert run.generation_settings["lora_1_id"] == lora
    assert run.generation_settings["lora_1_strength"] == 0.35


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False, None])
async def test_model_recommendation_is_local_and_respects_switches(enabled):
    received = []
    async def formatter(**kwargs):
        received.append(str(kwargs))
        return {"positive": "synthetic_scene", "negative": ""}

    ctx = _context(_store())
    ctx["scene_prompt_formatter"] = formatter
    model = ctx["image_model_selection"]
    model["settings"] = {}
    model["recommendation"] = {"resource_id": "imd_synthetic_model", "revision": "synthetic_revision",
        "positive_prompt": "synthetic_model_positive", "negative_prompt": "synthetic_model_negative",
        "settings": {"cfg": 7.0, "steps": 23, "unsupported": 42},
        "default_prompt_enabled": True, "default_settings_enabled": True}
    model["recommendation_catalog"] = {"selections": [{"image_model_selection_id": "ims_local_storyboard",
        "model_id": "imd_synthetic_model", "lora_options": [], "controls": [
            {"control_id": "cfg", "control_type": "number", "minimum": 0, "maximum": 30},
            {"control_id": "steps", "control_type": "integer", "minimum": 1, "maximum": 100}]}]}
    request = _request().model_copy(update={"generation_settings": {"cfg": 4.0,
        "recommendation_switches": {"model": {"prompt_enabled": enabled, "settings_enabled": enabled}}}})
    sequence = _sequence()
    result = await storyboard_automation_prompt_compiler(sequence, {}, request, ctx)
    row = result["items"][0]
    active = enabled is not False
    assert row["visual_prompt"].count("synthetic_model_positive") == int(active)
    assert row["negative_prompt"].count("synthetic_model_negative") == int(active)
    assert row["trace"]["generation_settings"]["cfg"] == 4.0
    assert row["trace"]["generation_settings"].get("steps") == (23 if active else None)
    assert "unsupported" not in row["trace"]["generation_settings"]
    assert row["trace"]["model"]["recommendation"]["revision"] == "synthetic_revision"
    assert "synthetic_model_positive" not in received[0] and "synthetic_model_negative" not in received[0]
    updated = sequence.items[0].model_copy(update={"visual_prompt": row["visual_prompt"],
                                                   "negative_prompt": row["negative_prompt"]})
    again = await storyboard_automation_prompt_compiler(sequence.model_copy(update={"items": (updated,)}),
        {"prompt_compilation": {"items": [{"item_id": updated.item_id, "trace": row["trace"]}]}}, request, ctx)
    assert again["items"][0]["visual_prompt"] == row["visual_prompt"]
    assert again["items"][0]["negative_prompt"] == row["negative_prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("label", "profile_id", "expected", "omitted"),
    [
        ("SDXL", "sdxl", "artist:sample, blue", "A blue scene."),
        ("Anima", "anima", "@sample, blue, A blue scene.", None),
        ("NovelAI", "novelai", "artist:sample, blue, A blue scene.", None),
        ("Flux", "flux", "A blue scene.", "artist:sample"),
        ("Qwen", "qwen", "A blue scene.", "artist:sample"),
        ("MOSS-Image SFT BF16", "moss_image", "@sample, blue, A blue scene.", None),
        ("MOSS Serenity", "moss_serenity", "A blue scene.", "artist:sample"),
        ("unknown", "generic_image", "artist:sample,  blue", "A blue scene."),
    ],
)
async def test_compiler_applies_profile_and_records_provenance(
    label: str, profile_id: str, expected: str, omitted: str | None,
) -> None:
    store = _store()
    store.rows["vpcr_character_1"] = _revision(
        "character", "vpcr_character_1", "vpc_character_1", "artist:sample,  blue"
    ).model_copy(update={"natural_text": "A blue scene."})
    context = _context(store)
    context["prompt_profile_rules_enabled"] = True
    context["image_model_selection"] = {
        "image_model_selection_id": "ims_local_storyboard",
        "base_model_label": label,
        "provider_id": "comfy",
    }
    result = await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), context)
    item = result["items"][0]
    assert expected in item["visual_prompt"]
    if omitted is not None:
        assert omitted not in item["visual_prompt"]
    # 自然文のない部品はタグ本文へフォールバックする。
    assert "blue coat" in item["visual_prompt"]
    model = item["trace"]["model"]
    assert model["prompt_profile_rules_enabled"] is True
    assert model["prompt_profile_id"] == profile_id
    assert model["prompt_profile_version"] == "1"


@pytest.mark.asyncio
async def test_compiler_profile_disabled_preserves_output_and_trace() -> None:
    baseline = await storyboard_automation_prompt_compiler(
        _sequence(), {}, _request(), _context(_store())
    )
    context = _context(_store())
    context["prompt_profile_rules_enabled"] = False
    disabled = await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), context)
    assert disabled == baseline
    model = disabled["items"][0]["trace"]["model"]
    assert not any(key.startswith("prompt_profile_") for key in model)


@pytest.mark.asyncio
async def test_compiler_profile_preserves_weighted_segment_with_parentheses() -> None:
    store = _store()
    revision = _revision("character", "vpcr_character_1", "vpc_character_1", "hello (world)")
    segment = revision.positive_segments[0].model_copy(update={"weight": 1.5})
    store.rows["vpcr_character_1"] = revision.model_copy(update={"positive_segments": (segment,)})
    context = _context(store)
    context["prompt_profile_rules_enabled"] = True
    result = await storyboard_automation_prompt_compiler(_sequence(), {}, _request(), context)
    assert r"(hello \(world\):1.5)" in result["items"][0]["visual_prompt"]
