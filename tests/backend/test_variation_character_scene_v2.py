from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.variation_program_routes import create_variation_program_router
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_semantics import (
    ImageGenerationSemantics,
    ImageStructuredCapabilities,
    ImageToImageSpec,
    ImageVibeReference,
    project_variation_character_semantics,
)
from generation_studio.variation_program import (
    CharacterComponentMetadata,
    PromptComponent,
    PromptComponentRevision,
    PromptComponentRevisionInput,
    PromptInlineAtomNode,
    PromptProgramSolveRequest,
    PromptProgramSolver,
    PromptSchema,
    PromptSchemaRevision,
    PromptSchemaRevisionInput,
    PromptTagTransformRule,
    PoseComponentMetadata,
    PromptTemplateSegmentInput,
    builtin_character_scene_program_revision,
)


def _schema(*, dialect: str = "plain", rules: tuple[PromptTagTransformRule, ...] = ()) -> PromptSchemaRevision:
    return PromptSchemaRevision.from_input(
        schema=PromptSchema(prompt_schema_id="vps_character_test"),
        revision_id="vpsr_character_test",
        revision=1,
        input=PromptSchemaRevisionInput(
            label="Character test schema",
            prompt_dialect=dialect,
            category_order=("pose", "character", "outfit", "expression", "background", "common", "negative"),
            transform_rules=rules,
        ),
    )


def _component(
    component_id: str,
    role: str,
    text: str,
    *,
    negative: str = "",
    metadata: object | None = None,
    provides: tuple[str, ...] = (),
    requires_all: tuple[str, ...] = (),
    weight: float = 1.0,
) -> PromptComponentRevision:
    component = PromptComponent(component_id=component_id, role_id=role, namespace_path=f"{role}s/{component_id}")
    return PromptComponentRevision.from_input(
        component=component,
        revision_id=f"{component_id}_r1",
        revision=1,
        input=PromptComponentRevisionInput(
            label=component_id,
            positive_segments=(PromptTemplateSegmentInput(segment_key="default", category=role, template_source=text, weight=weight),),
            negative_template_source=negative,
            metadata=metadata or CharacterComponentMetadata() if role == "character" else metadata,
            compatibility={"provides": provides, "requires_all": requires_all},
        ),
    )


def _base_components(*, character: PromptComponentRevision | None = None) -> list[PromptComponentRevision]:
    return [
        _component("pose", "pose", "standing", metadata=PoseComponentMetadata(party_size=1)),
        character or _component("hero", "character", "hero", negative="blurry hero"),
        _component("outfit", "outfit", "blue coat", metadata={"kind": "outfit"}),
        _component("expression", "expression", "calm expression", metadata={"kind": "generic"}),
        _component("background", "background", "quiet room", metadata={"kind": "generic"}),
    ]


def test_character_scene_plan_is_structured_and_keeps_slot_negative_provenance() -> None:
    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=_base_components(),
    ).solve()[0]

    assert plan.structured is not None
    assert plan.structured.slots[0].positive_prompt() == plan.slot_prompts[0]
    assert plan.structured.slots[0].negative_prompt() == "blurry hero"
    assert plan.flat_negative_prompt == "blurry hero"
    negative_atom = plan.structured.slots[0].negative_atoms[0]
    assert negative_atom.channel == "negative"
    assert negative_atom.component_revision_id == "hero_r1"
    assert negative_atom.component_checksum
    assert plan.contributions[1].negative_atoms[0].text == "blurry hero"


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("stable_diffusion", "(weighted tag:1.2)"),
        ("novelai", "1.2::weighted tag::"),
    ],
)
def test_typed_renderer_is_provider_aware_and_free_text_is_unchanged(target: str, expected: str) -> None:
    weighted = _component("weighted", "character", "weighted tag", weight=1.2)
    components = _base_components(character=weighted)
    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=components,
    ).solve(PromptProgramSolveRequest(renderer_target=target))[0]
    assert plan.slot_prompts[0].startswith(expected)

    plain = _component("plain", "character", "ordinary text")
    plain_plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=_base_components(character=plain),
    ).solve(PromptProgramSolveRequest(renderer_target=target))[0]
    assert "ordinary text" in plain_plan.slot_prompts[0]


def test_transform_rules_apply_all_conditions_scopes_actions_and_priority() -> None:
    rules = (
        PromptTagTransformRule(
            rule_id="low-suppress",
            priority=1,
            scope="each_slot",
            when_any_labels=("hero",),
            suppress_atom_keys=("default",),
            reason="low rule",
        ),
        PromptTagTransformRule(
            rule_id="high-suppress",
            priority=5,
            scope="each_slot",
            when_all_labels=("hero",),
            when_none_labels=("missing",),
            suppress_atom_keys=("default",),
            reason="high rule",
        ),
        PromptTagTransformRule(
            rule_id="scene-add",
            priority=2,
            scope="scene",
            when_all_labels=("hero",),
            add_atoms=(PromptInlineAtomNode(atom_key="scene-add", text_template="scene light", category="common"),),
            reason="scene addition",
        ),
        PromptTagTransformRule(
            rule_id="slot-add",
            priority=2,
            scope="each_slot",
            when_any_labels=("hero",),
            add_atoms=(PromptInlineAtomNode(atom_key="slot-add", text_template="slot detail", category="character"),),
            reason="slot addition",
        ),
    )
    hero = _component("hero", "character", "hero", provides=("hero",))
    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(rules=rules),
        components=_base_components(character=hero),
    ).solve()[0]

    assert "scene light" in plan.common_prompt
    assert "slot detail" in plan.slot_prompts[0]
    assert "hero" not in plan.slot_prompts[0]
    traces = {(item.rule_id, item.action) for item in plan.fired_rules}
    assert ("scene-add", "add") in traces
    assert ("slot-add", "add") in traces
    assert ("high-suppress", "suppress") in traces
    assert not any(item.rule_id == "low-suppress" and item.action == "suppress" for item in plan.fired_rules)


def test_solver_backtracks_deterministically_within_unlocked_stage() -> None:
    bad = _component("bad", "character", "bad character")
    good = _component("good", "character", "good character", provides=("compatible",))
    outfit = _component("outfit", "outfit", "outfit", metadata={"kind": "outfit"}, requires_all=("compatible",))

    class OrderedSolver(PromptProgramSolver):
        def _candidates(self, stage, context, override, fixed_revision_id=None, *, seed=None):  # type: ignore[no-untyped-def]
            rows = super()._candidates(stage, context, override, fixed_revision_id, seed=seed)
            if stage.role_id == "character":
                return tuple(item for item in (bad, good) if item in rows)
            return rows

    plan = OrderedSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=[_component("pose", "pose", "standing", metadata=PoseComponentMetadata(party_size=1)), bad, good, outfit, _component("expression", "expression", "calm", metadata={"kind": "generic"}), _component("background", "background", "room", metadata={"kind": "generic"})],
    ).solve()[0]
    assert any(item.component_id == "good" and item.role_id == "character" for item in plan.members)
    assert plan.backtracking_traces[0].component_revision_id == "bad_r1"
    assert plan.backtracking_traces[0].stage_id == "character"


def test_projection_preserves_unrelated_semantics_and_uses_deterministic_placement() -> None:
    source = ImageGenerationSemantics(
        image_to_image=ImageToImageSpec(asset_id="ast_source01", strength=0.7),
        vibes=(ImageVibeReference(asset_id="ast_vibe0001"),),
    )
    projected = project_variation_character_semantics(
        source,
        (
            {"slot_index": 0, "positive_prompt": "first", "negative_prompt": "no first"},
            {"slot_index": 1, "positive_prompt": "second", "negative_prompt": "no second"},
        ),
        party_size=2,
    )
    assert [item.prompt for item in projected.characters] == ["first", "second"]
    assert [item.negative_prompt for item in projected.characters] == ["no first", "no second"]
    assert [item.position.x for item in projected.characters] == [0.25, 0.75]
    assert projected.characters[0].region is not None
    assert projected.characters[0].region.width == 0.5
    assert projected.image_to_image == source.image_to_image
    assert projected.vibes == source.vibes
    with pytest.raises(ValueError, match="manual characters"):
        project_variation_character_semantics(
            source.model_copy(update={"characters": ({"prompt": "manual"},)}),
            ({"slot_index": 0, "positive_prompt": "owned"},),
            party_size=1,
        )
    with pytest.raises(ValueError, match="does not support character"):
        project_variation_character_semantics(
            ImageGenerationSemantics(),
            ({"slot_index": 0, "positive_prompt": "owned"},),
            party_size=1,
            capabilities=ImageStructuredCapabilities(),
        )


class _CharacterSceneStore:
    def __init__(self) -> None:
        self.runs: list[dict] = []
        self.bound: dict[str, str] = {}
        self.combination = {
            "combination_id": "vcom_character_scene",
            "party_size": 2,
            "base_positive_prompt": "base scene",
            "base_negative_prompt": "base negative",
            "common_prompt": "common light",
            "common_negative_prompt": "common bad",
            "positive_prompt": "base scene, common light, first, second",
            "negative_prompt": "base negative, common bad, no first, no second",
            "sample_seed": 42,
            "combination_checksum": "a" * 64,
            "compiled_plan_checksum": "b" * 64,
            "members": [{"role_id": "character", "slot_index": 0}, {"role_id": "character", "slot_index": 1}],
            "structured": {
                "common": {"scope": "common", "slot_index": None, "positive_atoms": [], "negative_atoms": []},
                "slots": [
                    {"scope": "slot", "slot_index": 0, "positive_prompt": "first", "negative_prompt": "no first", "positive_atoms": [], "negative_atoms": []},
                    {"scope": "slot", "slot_index": 1, "positive_prompt": "second", "negative_prompt": "no second", "positive_atoms": [], "negative_atoms": []},
                ],
                "renderer_target": "plain",
                "renderer_version": "typed-prompt-v1",
            },
        }

    async def get_preview(self, scope, preview_id):
        return {
            "preview_id": preview_id,
            "program_revision_id": "vpgr_character_scene",
            "prompt_schema_revision_id": "vpsr_character_scene",
            "public_image_request": {
                "prompt": "typed base",
                "recommendation_preset_refs": [{"preset_id": "pst_scene_recommend", "preset_revision": 1}],
                "recommendation_switches": {"model": {"prompt_enabled": True}},
                "image_semantics": {"image_to_image": {"asset_id": "ast_source01", "strength": 0.7}},
            },
            "canonical_image_request": {
                "prompt": "base scene, model overlay",
                "negative_prompt": "base negative, model negative",
                "recommendation_resolution": {
                    "resolved": True,
                    "trace": [{"resource_kind": "model", "resource_id": "ims_scene_recommend", "revision": "r1"}],
                    "preset_refs": [{"preset_id": "pst_scene_recommend", "revision": 1, "revision_id": "psr_scene_recommend", "checksum": "c" * 64}],
                },
                "structured_capabilities": {
                    "multi_character": True,
                    "max_character_prompts": 3,
                    "character_positioning": True,
                    "per_character_negative_prompt": True,
                    "image_to_image": True,
                },
            },
        }

    async def get_program_revision(self, scope, revision_id):
        return {"program_revision_id": revision_id, "program_kind": "character_scene"}

    async def get_combination(self, scope, preview_id, combination_id):
        return self.combination

    async def claim_submit_operation(self, *args, **kwargs):
        return None

    async def get_run_binding(self, scope, **kwargs):
        run_id = self.bound.get(kwargs["combination_id"])
        return {"run_id": run_id} if run_id else None

    async def bind_run(self, scope, *, combination_id, run_id, **kwargs):
        self.bound[combination_id] = run_id


def test_submit_projects_saved_slots_before_enqueue_and_preserves_img2img() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = _CharacterSceneStore()
    captured: list[ImageGenerationSemanticRequest] = []

    async def prepare(payload, current_scope, **kwargs):
        captured.append(payload)
        return {"prompt": payload.prompt, "negative_prompt": payload.negative_prompt}

    async def enqueue(payload, **kwargs):
        store.runs.append(payload)
        return {"run_id": "run_character_scene"}

    async def auth():
        return scope

    app = FastAPI()
    app.include_router(create_variation_program_router(store, auth, prepare_image_request=prepare, enqueue_image_request=enqueue))
    response = TestClient(app).post(
        "/api/v1/variation-program-previews/vpre_character_scene/submit",
        json={"combination_ids": ["vcom_character_scene"], "idempotency_key": "character-submit-1"},
    )
    assert response.status_code == 202, response.text
    assert len(captured) == 1
    semantics = captured[0].image_semantics
    assert [item.prompt for item in semantics.characters] == ["first", "second"]
    assert [item.negative_prompt for item in semantics.characters] == ["no first", "no second"]
    assert semantics.image_to_image is not None
    assert captured[0].prompt == "base scene, model overlay, common light"
    assert captured[0].negative_prompt == "base negative, model negative, common bad"
    assert len(store.runs) == 1
