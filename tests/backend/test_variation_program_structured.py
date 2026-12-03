"""Focused coverage for the structured Variation Character Scene contract."""

from __future__ import annotations

import json

import pytest

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.variation_program_routes import _plan_combinations, _renderer_target_from_snapshot, _trace_checksum
from apps.worker.runner import _variation_lineage
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore

from generation_studio.variation_program import (
    CompiledPromptFrame,
    CompiledPromptFrameSlot,
    GenericComponentMetadata,
    PoseComponentMetadata,
    PoseFrameDefinition,
    PoseSlotOverride,
    PromptCharacterPlacement,
    PromptCompatibility,
    PromptComponent,
    PromptComponentRevision,
    PromptComponentRevisionInput,
    PromptInlineAtomNode,
    PromptProgramSolveError,
    PromptProgramSolver,
    PromptProgramSolveRequest,
    PromptProgramMember,
    PromptProgramMemberView,
    PromptRuleScope,
    PromptSchema,
    PromptSchemaRevision,
    PromptSchemaRevisionInput,
    PromptStageOverride,
    PromptTagTransformRule,
    PromptTemplateSegmentInput,
    VariationProgramError,
    builtin_character_scene_program_revision,
    builtin_direct_compose_program_revision,
    render_typed_prompt_atom,
)


_POSITIVE_FRAME_ALIAS = "common_" + "nodes"
_NEGATIVE_FRAME_ALIAS = "common_" + "negative_nodes"


def test_server_owned_comfy_selection_selects_stable_diffusion_renderer() -> None:
    assert _renderer_target_from_snapshot({"executor_kind": "comfy"}) == "stable_diffusion"


def test_member_view_uses_only_the_canonical_checksum_field() -> None:
    fields = PromptProgramMemberView.model_fields
    assert "component_checksum" in fields
    assert "checksum" not in fields
    base = {
        "stage_id": "character",
        "role_id": "character",
        "component_id": "vpc_member_view",
        "component_revision_id": "vpcr_member_view",
        "namespace_path": "characters/member_view",
        "label": "Member view",
        "component_checksum": "d" * 64,
    }
    member = PromptProgramMemberView.model_validate(base)
    assert member.component_checksum == "d" * 64
    with pytest.raises(ValueError):
        PromptProgramMemberView.model_validate({**base, "component_checksum": None, "checksum": "e" * 64})
    with pytest.raises(ValueError):
        PromptProgramMemberView.model_validate({**base, "checksum": "e" * 64})


def test_trace_checksum_uses_reloaded_compiled_plan_provenance() -> None:
    base = {
        "compiled_plan_json": {
            "structured": {"common": {}, "slots": []},
            "frames": [{"frame_index": 0, "frame_id": "frame-a"}],
            "shared_revision_pins": [{"component_revision_id": "vpcr_a"}],
        }
    }
    changed = {
        "compiled_plan_json": {
            **base["compiled_plan_json"],
            "frames": [{"frame_index": 1, "frame_id": "frame-b"}],
        }
    }
    assert _trace_checksum(base) != _trace_checksum(changed)


def _schema(
    *,
    prompt_dialect: str = "plain",
    transform_rules: tuple[PromptTagTransformRule, ...] = (),
) -> PromptSchemaRevision:
    return PromptSchemaRevision.from_input(
        schema=PromptSchema(prompt_schema_id="vps_structured_test"),
        revision_id="vpsr_structured_test",
        revision=1,
        input=PromptSchemaRevisionInput(
            label="Structured test schema",
            prompt_dialect=prompt_dialect,
            category_order=("pose", "character", "outfit", "expression", "background", "negative", "extra"),
            transform_rules=transform_rules,
        ),
    )


def _component(
    component_id: str,
    role_id: str,
    text: str,
    *,
    negative: str = "",
    metadata: object | None = None,
    provides: tuple[str, ...] = (),
    segments: tuple[PromptTemplateSegmentInput, ...] = (),
) -> PromptComponentRevision:
    stable = PromptComponent(
        component_id=component_id,
        role_id=role_id,
        namespace_path=f"{role_id}s/{component_id}",
    )
    source = PromptComponentRevisionInput(
        label=component_id,
        template_source=text if not segments else "",
        default_category=role_id if not segments else None,
        positive_segments=segments,
        negative_template_source=negative,
        metadata=metadata or GenericComponentMetadata(),
        compatibility={"provides": provides},
    )
    return PromptComponentRevision.from_input(
        component=stable,
        revision_id=f"{component_id}_r1",
        revision=1,
        input=source,
    )


def _direct_request(**overrides: PromptStageOverride) -> PromptProgramSolveRequest:
    stage_overrides = {
        f"character:{index}": PromptStageOverride(mode="fixed", component_revision_id=component.component_revision_id)
        for index, component in enumerate((overrides["character0"], overrides["character1"]))
    }
    stage_overrides.update({name: override for name, override in overrides.items() if name not in {"character0", "character1"}})
    return PromptProgramSolveRequest(
        requested_party_size=2,
        stage_overrides=stage_overrides,
    )


def test_structured_positive_and_negative_sections_derive_flat_prompts_and_fallback_placement() -> None:
    alice = _component("alice", "character", "alice", negative="blurry alice")
    bob = _component("bob", "character", "bob", negative="blurry bob")
    room = _component("room", "background", "room", negative="bad room", metadata=None)
    program = builtin_direct_compose_program_revision()
    plan = PromptProgramSolver(program_revision=program, schema_revision=_schema(), components=[alice, bob, room]).solve(
        _direct_request(character0=alice, character1=bob, background=PromptStageOverride(mode="fixed", component_revision_id=room.component_revision_id))
    )[0]

    assert plan.common_prompt == "room"
    assert plan.slot_prompts == ("alice", "bob")
    assert plan.common_negative_prompt == "bad room"
    assert plan.slot_negative_prompts == ("blurry alice", "blurry bob")
    assert plan.flat_positive_prompt == "room, alice, bob"
    assert plan.flat_negative_prompt == "bad room, blurry alice, blurry bob"
    assert plan.structured is not None
    assert [section.positive_prompt() for section in plan.structured.slots] == ["alice", "bob"]
    assert [section.negative_prompt() for section in plan.structured.slots] == ["blurry alice", "blurry bob"]
    assert [placement.center.x if placement else None for placement in plan.placements] == [0.25, 0.75]
    assert len(plan.placements) == 2
    assert [contribution.slot_index for contribution in plan.contributions if contribution.slot_index is not None] == [0, 1]


def test_pose_frame_and_slot_override_negatives_and_explicit_placement_are_preserved() -> None:
    placement = PromptCharacterPlacement(center={"x": 0.2, "y": 0.4}, region={"x": 0.0, "y": 0.1, "width": 0.4, "height": 0.8})
    pose = _component(
        "pose",
        "pose",
        "standing",
        metadata=PoseComponentMetadata(
            party_size=1,
            frames=(
                PoseFrameDefinition(
                    frame_id="frame-a",
                    negative_nodes=(PromptInlineAtomNode(atom_key="frame-bad", text_template="frame bad", category="negative"),),
                    slot_overrides=(
                        PoseSlotOverride(
                            slot_index=0,
                            negative_nodes=(PromptInlineAtomNode(atom_key="slot-bad", text_template="slot bad", category="negative"),),
                            placement=placement,
                        ),
                    ),
                ),
            ),
        ),
    )
    character = _component("alice", "character", "alice")
    outfit = _component("dress", "outfit", "dress")
    expression = _component("smile", "expression", "smile")
    background = _component("room", "background", "room")
    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=[pose, character, outfit, expression, background],
    ).solve()[0]

    assert plan.pose_frame_index == 0
    assert plan.pose_frame_id == "frame-a"
    assert plan.pose_frame_checksum
    assert plan.common_negative_prompt == "frame bad"
    assert plan.slot_negative_prompts == ("slot bad",)
    assert plan.structured is not None
    assert plan.structured.slots[0].placement == placement


@pytest.mark.asyncio
async def test_solver_materializes_all_pose_frames_and_combination_roundtrip_keeps_typed_frame_data() -> None:
    placement = PromptCharacterPlacement(
        center={"x": 0.25, "y": 0.5},
        region={"x": 0.0, "y": 0.0, "width": 0.5, "height": 1.0},
    )
    pose = _component(
        "pose",
        "pose",
        "walk",
        metadata=PoseComponentMetadata(
            party_size=1,
            frames=(
                PoseFrameDefinition(
                    frame_id="frame-left",
                    nodes=(PromptInlineAtomNode(atom_key="left", text_template="step left", category="pose"),),
                    negative_nodes=(PromptInlineAtomNode(atom_key="left-bad", text_template="blur left", category="negative"),),
                    slot_overrides=(
                        PoseSlotOverride(
                            slot_index=0,
                            nodes=(PromptInlineAtomNode(atom_key="left-face", text_template="look left", category="extra"),),
                            negative_nodes=(PromptInlineAtomNode(atom_key="left-artifact", text_template="left artifact", category="negative"),),
                            placement=placement,
                        ),
                    ),
                ),
                PoseFrameDefinition(
                    frame_id="frame-right",
                    nodes=(PromptInlineAtomNode(atom_key="right", text_template="step right", category="pose"),),
                    negative_nodes=(PromptInlineAtomNode(atom_key="right-bad", text_template="blur right", category="negative"),),
                    slot_overrides=(
                        PoseSlotOverride(
                            slot_index=0,
                            nodes=(PromptInlineAtomNode(atom_key="right-face", text_template="look right", category="extra"),),
                            negative_nodes=(PromptInlineAtomNode(atom_key="right-artifact", text_template="right artifact", category="negative"),),
                            placement=placement,
                        ),
                    ),
                ),
            ),
        ),
    )
    character = _component("alice", "character", "alice")
    outfit = _component("dress", "outfit", "dress")
    expression = _component("smile", "expression", "smile")
    background = _component("room", "background", "room")

    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=[pose, character, outfit, expression, background],
    ).solve(PromptProgramSolveRequest(master_seed=7))[0]

    assert [frame.frame_index for frame in plan.frames] == [0, 1]
    assert [frame.source_order for frame in plan.frames] == [1, 2]
    assert [frame.frame_id for frame in plan.frames] == ["frame-left", "frame-right"]
    assert all(frame.pose_frame_checksum for frame in plan.frames)
    # The frame projection keeps the Pose base plus each frame-local delta;
    # Character/Outfit/Background identities remain in revision pins.
    assert "step left" in [atom.text for atom in plan.frames[0].common_positive_atoms]
    assert "walk" in [atom.text for atom in plan.frames[0].common_positive_atoms]
    assert "step right" in [atom.text for atom in plan.frames[1].common_positive_atoms]
    assert "walk" in [atom.text for atom in plan.frames[1].common_positive_atoms]
    assert [atom.text for atom in plan.frames[0].common_negative_atoms] == ["blur left"]
    assert [atom.text for atom in plan.frames[1].common_negative_atoms] == ["blur right"]
    assert [atom.text for atom in plan.frames[0].slot_overrides[0].positive_atoms] == ["look left"]
    assert [atom.text for atom in plan.frames[1].slot_overrides[0].positive_atoms] == ["look right"]
    assert [atom.text for atom in plan.frames[0].slot_overrides[0].negative_atoms] == ["left artifact"]
    assert [atom.text for atom in plan.frames[1].slot_overrides[0].negative_atoms] == ["right artifact"]
    assert all(
        member.role_id in {"character", "outfit", "background"}
        for member in plan.shared_revision_pins
    )
    assert {member.component_id for member in plan.shared_revision_pins} == {"alice", "dress", "room"}

    combinations = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="manual base"),
        master_seed=7,
    )
    combination = combinations[0]
    reloaded_plan = json.loads(json.dumps(combination["compiled_plan_json"]))
    assert [frame["frame_id"] for frame in combination["frames"]] == ["frame-left", "frame-right"]
    assert [frame["frame_id"] for frame in reloaded_plan["frames"]] == ["frame-left", "frame-right"]
    assert reloaded_plan["frames"][0]["slot_overrides"][0]["positive_atoms"][0]["text"] == "look left"
    assert "nodes" not in reloaded_plan["frames"][0]
    assert _POSITIVE_FRAME_ALIAS not in reloaded_plan["frames"][0]
    assert "negative_nodes" not in reloaded_plan["frames"][0]["slot_overrides"][0]
    assert "checksum" not in reloaded_plan["shared_revision_pins"][0]
    assert "component_checksum" in reloaded_plan["shared_revision_pins"][0]
    assert "structured_prompt" not in combination
    assert reloaded_plan["plan_checksum"] == plan.plan_checksum
    assert combination["combination_checksum"] == plan.plan_checksum
    assert combination["compiled_plan_checksum"] == plan.plan_checksum
    assert not hasattr(plan, "slot_placements")

    member_dump = plan.members[0].model_dump(mode="json")
    slot_dump = plan.frames[0].slot_overrides[0].model_dump(mode="json")
    frame_dump = plan.frames[0].model_dump(mode="json")
    assert "component_checksum" in member_dump
    assert "checksum" not in member_dump
    assert {"positive_atoms", "negative_atoms"} <= set(slot_dump)
    assert {"nodes", "negative_nodes"}.isdisjoint(slot_dump)
    assert {"common_positive_atoms", "common_negative_atoms"} <= set(frame_dump)
    assert {_POSITIVE_FRAME_ALIAS, _NEGATIVE_FRAME_ALIAS}.isdisjoint(frame_dump)
    assert "placements" in plan.model_dump(mode="json")

    with pytest.raises(ValueError):
        PromptProgramMember.model_validate({**reloaded_plan["members"][0], "checksum": "f" * 64})
    with pytest.raises(ValueError):
        CompiledPromptFrameSlot.model_validate({
            **reloaded_plan["frames"][0]["slot_overrides"][0],
            "nodes": reloaded_plan["frames"][0]["slot_overrides"][0]["positive_atoms"],
        })
    with pytest.raises(ValueError):
        CompiledPromptFrameSlot.model_validate({
            **reloaded_plan["frames"][0]["slot_overrides"][0],
            "negative_nodes": reloaded_plan["frames"][0]["slot_overrides"][0]["negative_atoms"],
        })
    with pytest.raises(ValueError):
        CompiledPromptFrame.model_validate({
            **reloaded_plan["frames"][0],
            _POSITIVE_FRAME_ALIAS: reloaded_plan["frames"][0]["common_positive_atoms"],
        })
    with pytest.raises(ValueError):
        CompiledPromptFrame.model_validate({
            **reloaded_plan["frames"][0],
            _NEGATIVE_FRAME_ALIAS: reloaded_plan["frames"][0]["common_negative_atoms"],
        })

    plan_again = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=[pose, character, outfit, expression, background],
    ).solve(PromptProgramSolveRequest(master_seed=7))[0]
    assert plan_again.plan_checksum == plan.plan_checksum
    combination_again = _plan_combinations(
        [plan_again.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="manual base"),
        master_seed=7,
    )[0]
    assert combination_again["sample_seed"] == combination["sample_seed"]

    changed_plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=[
            pose,
            _component("alice", "character", "alice changed"),
            outfit,
            expression,
            background,
        ],
    ).solve(PromptProgramSolveRequest(master_seed=7))[0]
    assert changed_plan.plan_checksum != plan.plan_checksum
    assert {
        member["component_id"] for member in reloaded_plan["shared_revision_pins"]
    } == {"alice", "dress", "room"}

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptProgramStore()
    persisted_combination = {**combination, "combination_id": "vcom_multiframe"}
    await store.save_preview(
        scope,
        {
            "preview_id": "vpre_multiframe",
            "program_revision_id": plan.program_revision_id,
            "prompt_schema_revision_id": plan.prompt_schema_revision_id,
            "combinations": [persisted_combination],
        },
    )
    reloaded_combination = await store.get_combination(scope, "vpre_multiframe", "vcom_multiframe")
    assert [frame["frame_id"] for frame in reloaded_combination["compiled_plan_json"]["frames"]] == ["frame-left", "frame-right"]


@pytest.mark.asyncio
async def test_real_solver_preview_persist_reload_keeps_all_pose_frames() -> None:
    pose = _component(
        "pose",
        "pose",
        "walk",
        metadata=PoseComponentMetadata(
            party_size=1,
            frames=(
                PoseFrameDefinition(frame_id="persist-left", nodes=(PromptInlineAtomNode(atom_key="left", text_template="left", category="pose"),)),
                PoseFrameDefinition(frame_id="persist-right", nodes=(PromptInlineAtomNode(atom_key="right", text_template="right", category="pose"),)),
            ),
        ),
    )
    components = [
        pose,
        _component("alice", "character", "alice"),
        _component("dress", "outfit", "dress"),
        _component("smile", "expression", "smile"),
        _component("room", "background", "room"),
    ]
    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=_schema(),
        components=components,
    ).solve(PromptProgramSolveRequest(master_seed=13))[0]
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptProgramStore()
    combinations = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="base"),
        master_seed=13,
    )
    await store.save_preview(
        scope,
        {
            "preview_id": "vpre_persistframes",
            "program_revision_id": plan.program_revision_id,
            "prompt_schema_revision_id": plan.prompt_schema_revision_id,
            "combinations": combinations,
        },
    )
    reloaded = await store.get_preview(scope, "vpre_persistframes")
    combination_id = reloaded["combinations"][0]["combination_id"]
    combination = await store.get_combination(scope, "vpre_persistframes", combination_id)
    assert [frame["frame_id"] for frame in combination["frames"]] == ["persist-left", "persist-right"]
    assert [frame["frame_index"] for frame in combination["compiled_plan_json"]["frames"]] == [0, 1]


def test_worker_accepts_typed_multiframe_lineage_and_rejects_unknown_fields() -> None:
    atom = {
        "atom_key": "pose-frame-atom",
        "text": "step left",
        "category": "pose",
        "weight": 1.0,
        "channel": "positive",
        "component_id": "vpc_abcdefgh",
        "component_revision_id": "vpcr_abcdefgh",
        "component_checksum": "d" * 64,
        "stage_id": "pose",
        "slot_index": None,
        "frame_index": 0,
        "rule_id": "",
        "labels": [],
        "suppressed": False,
    }
    placement = {
        "center": {"x": 0.0, "y": 0.5},
        "region": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
    }
    section = {
        "scope": "slot",
        "slot_index": 0,
        "placement": placement,
        "renderer_target": "stable_diffusion",
        "renderer_version": "typed-prompt-v1",
        "positive_atoms": [atom],
        "negative_atoms": [],
    }
    member = {
        "stage_id": "character",
        "role_id": "character",
        "slot_index": 0,
        "component_id": "vpc_abcdefgh",
        "component_revision_id": "vpcr_abcdefgh",
        "component_checksum": "e" * 64,
        "namespace_path": "characters/alice",
        "label": "Alice",
        "selection_mode": "fixed",
        "score": 1.0,
    }
    shared_pin = {
        "stage_id": "character",
        "role_id": "character",
        "slot_index": 0,
        "component_id": "vpc_abcdefgh",
        "component_revision_id": "vpcr_abcdefgh",
        "component_checksum": "e" * 64,
        "namespace_path": "characters/alice",
        "locked": True,
        "score": 1.0,
    }
    lineage = {
        "schema_version": "2.0",
        "preview_id": "vpre_abcdefgh",
        "combination_id": "vcom_abcdefgh",
        "program_id": "vpg_abcdefgh",
        "program_revision_id": "vpgr_abcdefgh",
        "prompt_schema_id": "vps_abcdefgh",
        "prompt_schema_revision_id": "vpsr_abcdefgh",
        "program_checksum": "a" * 64,
        "prompt_schema_checksum": "b" * 64,
        "combination_checksum": "c" * 64,
        "compiled_plan_checksum": "f" * 64,
        "compiler_version": "prompt-program-v2",
        "master_seed": 7,
        "sample_seed": 8,
        "trace_checksum": "2" * 64,
        "ordinal": 0,
        "party_size": 1,
        "pose_frame_index": 0,
        "pose_frame_id": "frame-left",
        "pose_frame_checksum": "1" * 64,
        "renderer_target": "stable_diffusion",
        "renderer_version": "typed-prompt-v1",
        "placements": [placement],
        "structured_prompt": {
            "common": {
                "scope": "common",
                "slot_index": None,
                "placement": None,
                "renderer_target": "stable_diffusion",
                "renderer_version": "typed-prompt-v1",
                "positive_atoms": [atom],
                "negative_atoms": [],
            },
            "slots": [section],
            "renderer_target": "stable_diffusion",
            "renderer_version": "typed-prompt-v1",
        },
        "frames": [
            {
                "frame_index": 0,
                "source_order": 1,
                "frame_id": "frame-left",
                "pose_frame_checksum": "1" * 64,
                "structured": {
                    "common": {
                        "scope": "common",
                        "slot_index": None,
                        "placement": None,
                        "renderer_target": "stable_diffusion",
                        "renderer_version": "typed-prompt-v1",
                        "positive_atoms": [atom],
                        "negative_atoms": [],
                    },
                    "slots": [section],
                    "renderer_target": "stable_diffusion",
                    "renderer_version": "typed-prompt-v1",
                },
                "common_positive_atoms": [atom],
                "common_negative_atoms": [],
                "slot_overrides": [{"slot_index": 0, "placement": placement, "positive_atoms": [atom], "negative_atoms": []}],
                "placements": [placement],
                "shared_revision_pins": [shared_pin],
                "fired_rules": [],
                "visibility_traces": [],
                "backtracking_traces": [],
            }
        ],
        "shared_revision_pins": [shared_pin],
        "members": [member],
        "pinned_fragments": [],
    }
    result = _variation_lineage({"variation_lineage": lineage})
    assert result["renderer_target"] == "stable_diffusion"
    assert result["frames"][0]["frame_id"] == "frame-left"
    assert result["frames"][0]["slot_overrides"][0]["positive_atoms"][0]["text"] == "step left"
    with pytest.raises(ValueError, match="private or unknown"):
        _variation_lineage({"variation_lineage": {**lineage, "private": True}})


def test_transform_rules_conditions_scope_priority_weight_and_provenance() -> None:
    rules = (
        PromptTagTransformRule(
            rule_id="scene-high",
            priority=20,
            scope=PromptRuleScope.SCENE,
            when_all_labels=("scene",),
            when_any_labels=("blue", "red"),
            when_none_labels=("blocked",),
            add_atoms=(PromptInlineAtomNode(atom_key="high", text_template="high", category="extra", weight=1.2),),
            add_negative_atoms=(PromptInlineAtomNode(atom_key="high-negative", text_template="bad high", category="negative"),),
            suppress_atom_keys=("default",),
            reason="high-priority scene rule",
        ),
        PromptTagTransformRule(
            rule_id="slot-red",
            priority=10,
            scope=PromptRuleScope.EACH_SLOT,
            when_any_labels=("red",),
            add_atoms=(PromptInlineAtomNode(atom_key="red-extra", text_template="red extra", category="extra"),),
        ),
        PromptTagTransformRule(
            rule_id="blocked",
            priority=30,
            scope=PromptRuleScope.SCENE,
            when_none_labels=("blocked",),
        ),
    )
    pose = _component("pose", "pose", "pose", metadata=PoseComponentMetadata(party_size=2), provides=("scene",))
    alice = _component("alice", "character", "alice", provides=("blue",))
    bob = _component("bob", "character", "bob", provides=("red",))
    outfit = _component("dress", "outfit", "dress")
    expression = _component("smile", "expression", "smile")
    background = _component("room", "background", "background")
    schema = _schema(prompt_dialect="stable_diffusion", transform_rules=rules)
    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=schema,
        components=[pose, alice, bob, outfit, expression, background],
    ).solve(
        PromptProgramSolveRequest(
            master_seed=0,
            context_labels=("scene",),
            stage_overrides={
                "pose": PromptStageOverride(mode="fixed", component_revision_id=pose.component_revision_id),
                "character:0": PromptStageOverride(mode="fixed", component_revision_id=alice.component_revision_id),
                "character:1": PromptStageOverride(mode="fixed", component_revision_id=bob.component_revision_id),
                "outfit:0": PromptStageOverride(mode="fixed", component_revision_id=outfit.component_revision_id),
                "outfit:1": PromptStageOverride(mode="fixed", component_revision_id=outfit.component_revision_id),
                "expression:0": PromptStageOverride(mode="fixed", component_revision_id=expression.component_revision_id),
                "expression:1": PromptStageOverride(mode="fixed", component_revision_id=expression.component_revision_id),
                "background": PromptStageOverride(mode="fixed", component_revision_id=background.component_revision_id),
            },
            renderer_target="stable_diffusion",
        )
    )[0]

    assert "(high:1.2)" in plan.common_prompt
    assert plan.common_negative_prompt == "bad high"
    assert "background" not in plan.common_prompt
    assert "red extra" in plan.slot_prompts[1]
    assert "red extra" not in plan.slot_prompts[0]
    assert [item.rule_id for item in plan.fired_rules] == ["blocked", "scene-high", "slot-red"]
    assert next(item for item in plan.fired_rules if item.rule_id == "slot-red").slot_index == 1
    assert next(item for item in plan.fired_rules if item.rule_id == "scene-high").priority == 20


def test_typed_renderer_is_provider_specific_and_manual_text_is_untouched() -> None:
    atom = PromptInlineAtomNode(atom_key="tag", text_template="tag", category="extra", weight=1.2)
    from generation_studio.variation_program import RenderedPromptAtom, rewrite_prompt_emphasis

    rendered = RenderedPromptAtom(atom_key=atom.atom_key, text=atom.text_template, category=atom.category, weight=atom.weight)
    assert render_typed_prompt_atom(rendered, target="stable_diffusion") == "(tag:1.2)"
    assert render_typed_prompt_atom(rendered, target="novelai") == "1.2::tag::"
    assert render_typed_prompt_atom(RenderedPromptAtom(atom_key="free", text="(manual:1.2)", category="extra"), target="stable_diffusion") == "(manual:1.2)"
    assert render_typed_prompt_atom(rendered, target="plain") == "tag"
    nai = "東北きりたん, 1.5::loli, flat chest::"
    assert rewrite_prompt_emphasis(nai, target="novelai") == nai
    assert rewrite_prompt_emphasis(nai, target="stable_diffusion") == "東北きりたん, (loli:1.5), (flat chest:1.5)"
    assert rewrite_prompt_emphasis(nai, target="plain") == "東北きりたん, loli, flat chest"
    assert (
        render_typed_prompt_atom(
            RenderedPromptAtom(atom_key="free", text=nai, category="positive"),
            target="stable_diffusion",
        )
        == "東北きりたん, (loli:1.5), (flat chest:1.5)"
    )


def test_stage_local_backtracking_retries_character_before_unrelated_pose_and_respects_fixed_choice() -> None:
    program = builtin_character_scene_program_revision()
    schema = _schema()
    pose = _component("pose", "pose", "pose", metadata=PoseComponentMetadata(party_size=1))
    bad = _component("bad", "character", "bad", provides=("bad",))
    good = _component("good", "character", "good", provides=("good",))
    outfit = _component("dress", "outfit", "dress", provides=())
    expression = _component("smile", "expression", "smile")
    background = _component("room", "background", "room")
    # The expression is compatible only after the solver retries the
    # character candidate that provides the required label.
    expression = expression.model_copy(update={"compatibility": PromptCompatibility(requires_all=("good",))})
    components = [pose, bad, good, outfit, expression, background]
    request = PromptProgramSolveRequest(max_search_nodes=100)
    plans = [PromptProgramSolver(program_revision=program, schema_revision=schema, components=components).solve(request.model_copy(update={"master_seed": seed}))[0] for seed in range(12)]
    plan = next(item for item in plans if any(trace.stage_id == "character" for trace in item.backtracking_traces))
    assert next(member for member in plan.members if member.role_id == "character").component_id == "good"
    assert any(trace.stage_id == "character" and not trace.locked for trace in plan.backtracking_traces)

    locked_request = request.model_copy(update={"stage_overrides": {"character:0": PromptStageOverride(mode="fixed", component_revision_id=good.component_revision_id)}})
    locked_plan = PromptProgramSolver(program_revision=program, schema_revision=schema, components=components).solve(locked_request)[0]
    assert next(member for member in locked_plan.members if member.role_id == "character").component_id == "good"
    assert all(member.locked is False or member.component_id == "good" for member in locked_plan.members)


def test_search_budget_is_bounded() -> None:
    program = builtin_character_scene_program_revision()
    schema = _schema()
    pose = _component("pose", "pose", "pose", metadata=PoseComponentMetadata(party_size=1))
    character = _component("character", "character", "character")
    outfit = _component("outfit", "outfit", "outfit")
    expression = _component("expression", "expression", "expression")
    background = _component("background", "background", "background")
    expression = expression.model_copy(update={"compatibility": PromptCompatibility(requires_all=("never",))})
    with pytest.raises(PromptProgramSolveError, match="budget"):
        PromptProgramSolver(program_revision=program, schema_revision=schema, components=[pose, character, outfit, expression, background]).solve(
            PromptProgramSolveRequest(max_search_nodes=1)
        )


def test_multiframe_projection_uses_profile_for_all_channels():
    from generation_studio.prompt_profiles import PROMPT_PROFILES

    frame = PoseFrameDefinition(
        nodes=(PromptInlineAtomNode(atom_key="positive", text_template="artist:alice,red", category="pose"),),
        negative_nodes=(PromptInlineAtomNode(atom_key="negative", text_template="bad,blur", category="negative", weight=1.2),),
        slot_overrides=(PoseSlotOverride(
            slot_index=0,
            nodes=(PromptInlineAtomNode(atom_key="slot", text_template="artist:bob,blue", category="extra"),),
            negative_nodes=(PromptInlineAtomNode(atom_key="slot-negative", text_template="poor,quality", category="negative", weight=1.2),),
        ),),
    )
    pose = _component("profile-pose", "pose", "walking", metadata=PoseComponentMetadata(party_size=1, frames=(frame, frame)))
    pose = pose.model_copy(update={"natural_text": "A person walks."})
    components = [pose, *(_component(name, role, name) for name, role in (("alice", "character"), ("dress", "outfit"), ("smile", "expression"), ("room", "background")))]
    plan = PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(), schema_revision=_schema(),
        components=components, profile=PROMPT_PROFILES["anima"],
    ).solve(PromptProgramSolveRequest(master_seed=7))[0]
    projection = plan.frames[0]
    assert "@alice, red" in projection.common_positive_prompt
    assert "A person walks." in projection.common_positive_prompt
    assert projection.common_negative_prompt == "(bad, blur:1.2)"
    assert projection.slot_overrides[0].positive_prompt == "@bob, blue"
    assert projection.slot_overrides[0].negative_prompt == "(poor, quality:1.2)"
