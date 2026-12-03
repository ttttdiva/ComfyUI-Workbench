"""Focused pure-domain tests for the generic Prompt Program solver."""

from __future__ import annotations

import pytest

from generation_studio.variation_program import (
    CharacterComponentMetadata,
    GenericComponentMetadata,
    OutfitComponentMetadata,
    PromptComponent,
    PromptComponentStatus,
    PromptComponentRevision,
    PromptComponentRevisionInput,
    PromptProgramRevisionInput,
    PromptProgramSolveError,
    PromptProgramSolveRequest,
    PromptProgramSolver,
    PromptProgramStage,
    PromptProgramStageKind,
    PromptSchema,
    PromptSchemaRevision,
    PromptSchemaRevisionInput,
    PromptStageOverride,
    PoseComponentMetadata,
    PROGRAM_KIND_DIRECT_COMPOSE,
    REQUESTED_PARTY_SIZE_SOURCE,
    ROLE_COMPOSITION,
    ROLE_SITUATION,
    builtin_direct_compose_program_input,
    builtin_direct_compose_program_revision,
    builtin_character_scene_program_revision,
    topological_program_stages,
)


def _schema() -> PromptSchemaRevision:
    schema = PromptSchema(prompt_schema_id="vps_test")
    return PromptSchemaRevision.from_input(
        schema=schema,
        revision_id="vpsr_test",
        revision=1,
        input=PromptSchemaRevisionInput(
            label="Synthetic",
            prompt_dialect="plain",
            category_order=("pose", "character", "outfit", "expression", "situation", "composition", "background", "camera", "lighting"),
        ),
    )


def _component(cid: str, role: str, text: str, metadata: object = None) -> PromptComponentRevision:
    stable = PromptComponent(component_id=cid, role_id=role, namespace_path=f"{role}s/{cid}")
    return PromptComponentRevision.from_input(
        component=stable,
        revision_id=f"{cid}_r1",
        revision=1,
        input=PromptComponentRevisionInput(
            label=cid,
            template_source=text,
            default_category=role,
            metadata=metadata or GenericComponentMetadata(),
        ),
    )


def test_builtin_program_is_pose_first_and_data_only_character_addition() -> None:
    program = builtin_character_scene_program_revision()
    stages = topological_program_stages(program)
    assert [stage.stage_id for stage in stages] == ["pose", "character", "outfit", "expression", "background", "camera", "lighting"]

    schema = _schema()
    baseline = [
        _component("pose", "pose", "standing", PoseComponentMetadata(party_size=1)),
        _component("alpha", "character", "alpha", CharacterComponentMetadata()),
        _component("uniform", "outfit", "uniform", OutfitComponentMetadata()),
        _component("smile", "expression", "smile"),
        _component("room", "background", "room"),
    ]
    plan_before = PromptProgramSolver(program_revision=program, schema_revision=schema, components=baseline).solve()[0]
    gamma = _component("gamma", "character", "gamma", CharacterComponentMetadata())
    plan_after = PromptProgramSolver(program_revision=program, schema_revision=schema, components=[*baseline, gamma]).solve()[0]
    assert plan_before.program_revision_id == plan_after.program_revision_id == program.prompt_program_revision_id
    assert plan_before.prompt_schema_revision_id == plan_after.prompt_schema_revision_id == schema.prompt_schema_revision_id


def test_generic_outfit_is_eligible_for_new_character_and_preview_is_deterministic() -> None:
    program = builtin_character_scene_program_revision()
    schema = _schema()
    components = [
        _component("pose", "pose", "standing", PoseComponentMetadata(party_size=1)),
        _component("gamma", "character", "gamma", CharacterComponentMetadata()),
        _component("uniform", "outfit", "uniform", OutfitComponentMetadata()),
        _component("smile", "expression", "smile"),
        _component("room", "background", "room"),
    ]
    solver = PromptProgramSolver(program_revision=program, schema_revision=schema, components=components)
    first = solver.solve(master_seed=123)[0]
    second = solver.solve(master_seed=123)[0]
    assert first.plan_checksum == second.plan_checksum
    assert any(member.role_id == "character" and member.component_id == "gamma" for member in first.members)
    assert any(member.role_id == "outfit" and member.component_id == "uniform" for member in first.members)


def test_candidate_ranking_uses_request_master_seed() -> None:
    program = builtin_character_scene_program_revision()
    schema = _schema()
    components = [
        _component("pose", "pose", "standing", PoseComponentMetadata(party_size=1)),
        *[_component(f"character{i}", "character", f"character {i}", CharacterComponentMetadata()) for i in range(6)],
        _component("uniform", "outfit", "uniform", OutfitComponentMetadata()),
        _component("smile", "expression", "smile"),
        _component("room", "background", "room"),
    ]
    solver = PromptProgramSolver(program_revision=program, schema_revision=schema, components=components)
    first = solver.solve(master_seed=1)[0]
    second = solver.solve(master_seed=2)[0]
    first_character = next(member.component_id for member in first.members if member.role_id == "character")
    second_character = next(member.component_id for member in second.members if member.role_id == "character")
    assert first_character != second_character


def test_prompt_component_rejects_urls_and_model_paths_in_sources() -> None:
    with pytest.raises(ValueError):
        PromptComponentRevisionInput(label="unsafe", template_source="https://example.invalid/model.safetensors", default_category="positive")


def _direct_override(
    component: PromptComponentRevision,
    *,
    mode: str = "fixed",
) -> PromptStageOverride:
    return PromptStageOverride(mode=mode, component_revision_id=component.component_revision_id if mode == "fixed" else None)


def _direct_components(*, party_size: int = 2) -> list[PromptComponentRevision]:
    components: list[PromptComponentRevision] = []
    if party_size:
        components.extend(
            [
                _component(f"alice", "character", "alice", CharacterComponentMetadata()),
                _component(f"bob", "character", "bob", CharacterComponentMetadata()),
            ]
        )
    components.extend(
        [
            _component("pose2", "pose", "two pose", PoseComponentMetadata(party_size=2)),
            _component("pose1", "pose", "one pose", PoseComponentMetadata(party_size=1)),
            _component("uniform", "outfit", "uniform", OutfitComponentMetadata()),
            _component("smile", "expression", "smile"),
            _component("interrupt", ROLE_SITUATION, "interruption"),
            _component("doorway", ROLE_COMPOSITION, "doorway"),
            _component("room", "background", "room"),
            _component("camera", "camera", "camera"),
            _component("light", "lighting", "light"),
        ]
    )
    return components


def test_direct_program_structure_and_requested_party_sentinel() -> None:
    program_input = builtin_direct_compose_program_input()
    assert program_input.program_kind == PROGRAM_KIND_DIRECT_COMPOSE
    assert program_input.required_role_ids == ()
    assert program_input.max_party_size == 3
    stages = topological_program_stages(program_input)
    assert [stage.stage_id for stage in stages] == [
        "pose",
        "character",
        "outfit",
        "expression",
        "situation",
        "composition",
        "background",
        "camera",
        "lighting",
    ]
    foreach = [stage for stage in stages if stage.kind == PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE]
    assert all(stage.slot_count_source_stage_id == REQUESTED_PARTY_SIZE_SOURCE for stage in foreach)
    assert all(not stage.required for stage in stages)


def test_requested_party_sentinel_validation_is_direct_foreach_only() -> None:
    direct = builtin_direct_compose_program_input()
    assert direct.program_kind == PROGRAM_KIND_DIRECT_COMPOSE
    with pytest.raises(ValueError):
        PromptProgramRevisionInput(
            label="invalid",
            program_kind="character_scene",
            stages=(
                PromptProgramStage(
                    stage_id="character",
                    kind=PromptProgramStageKind.FOR_EACH_SLOT_SELECT_ONE,
                    role_id="character",
                    slot_count_source_stage_id=REQUESTED_PARTY_SIZE_SOURCE,
                    required=False,
                    render_order=100,
                ),
            ),
        )
    with pytest.raises(ValueError):
        PromptProgramRevisionInput(
            label="invalid",
            program_kind=PROGRAM_KIND_DIRECT_COMPOSE,
            stages=(
                PromptProgramStage(
                    stage_id="character",
                    kind=PromptProgramStageKind.SELECT_OPTIONAL,
                    role_id="character",
                    required=False,
                    slot_count_source_stage_id=REQUESTED_PARTY_SIZE_SOURCE,
                    render_order=100,
                ),
            ),
        )


def test_direct_party_without_pose_compiles_only_explicit_slots() -> None:
    program = builtin_direct_compose_program_revision()
    schema = _schema()
    components = _direct_components()
    by_id = {item.component_id: item for item in components}
    request = PromptProgramSolveRequest(
        requested_party_size=2,
        stage_overrides={
            "character:0": _direct_override(by_id["alice"]),
            "character:1": _direct_override(by_id["bob"]),
        },
    )
    plan = PromptProgramSolver(program_revision=program, schema_revision=schema, components=components).solve(request)[0]
    assert plan.party_size == 2
    assert plan.pose_frame_index is None
    assert [(member.stage_id, member.slot_index, member.component_revision_id) for member in plan.members] == [
        ("character", 0, by_id["alice"].component_revision_id),
        ("character", 1, by_id["bob"].component_revision_id),
    ]
    assert plan.flat_positive_prompt == "alice, bob"
    assert all(member.role_id not in {"outfit", "expression", "background", "camera", "lighting", ROLE_SITUATION, ROLE_COMPOSITION} for member in plan.members)


def test_direct_fixed_pose_party_size_and_random_rejection() -> None:
    program = builtin_direct_compose_program_revision()
    schema = _schema()
    components = _direct_components()
    by_id = {item.component_id: item for item in components}
    solver = PromptProgramSolver(program_revision=program, schema_revision=schema, components=components)
    compatible = solver.solve(
        PromptProgramSolveRequest(
            requested_party_size=2,
            stage_overrides={"pose": _direct_override(by_id["pose2"])},
        )
    )[0]
    assert compatible.party_size == 2
    assert [member.component_id for member in compatible.members] == ["pose2"]
    with pytest.raises(PromptProgramSolveError):
        solver.solve(
            PromptProgramSolveRequest(
                requested_party_size=2,
                stage_overrides={"pose": _direct_override(by_id["pose1"])},
            )
        )
    with pytest.raises(PromptProgramSolveError):
        solver.solve(
            PromptProgramSolveRequest(
                requested_party_size=2,
                stage_overrides={"character:0": _direct_override(by_id["alice"], mode="random")},
            )
        )


@pytest.mark.parametrize(
    "revision_mutator",
    [
        lambda revision: revision.model_copy(update={"status": PromptComponentStatus.ARCHIVED}),
        lambda revision: revision.model_copy(update={"role_id": "outfit"}),
    ],
)
def test_direct_fixed_reference_fail_closed(revision_mutator) -> None:
    program = builtin_direct_compose_program_revision()
    schema = _schema()
    components = _direct_components()
    alice = next(item for item in components if item.component_id == "alice")
    broken = revision_mutator(alice)
    replaced = [broken if item.component_revision_id == alice.component_revision_id else item for item in components]
    with pytest.raises(PromptProgramSolveError):
        PromptProgramSolver(program_revision=program, schema_revision=schema, components=replaced).solve(
            PromptProgramSolveRequest(
                requested_party_size=1,
                stage_overrides={"character:0": _direct_override(alice)},
            )
        )
    with pytest.raises(PromptProgramSolveError):
        PromptProgramSolver(program_revision=program, schema_revision=schema, components=components).solve(
            PromptProgramSolveRequest(
                requested_party_size=1,
                stage_overrides={"character:0": PromptStageOverride(mode="fixed", component_revision_id="missing")},
            )
        )


def test_direct_common_stage_render_order_and_slot_scope() -> None:
    program = builtin_direct_compose_program_revision()
    schema = _schema()
    components = _direct_components()
    by_id = {item.component_id: item for item in components}
    request = PromptProgramSolveRequest(
        requested_party_size=1,
        stage_overrides={
            "character:0": _direct_override(by_id["alice"]),
            "situation": _direct_override(by_id["interrupt"]),
            "composition": _direct_override(by_id["doorway"]),
        },
    )
    plan = PromptProgramSolver(program_revision=program, schema_revision=schema, components=components).solve(request)[0]
    assert [member.stage_id for member in plan.members] == ["character", "situation", "composition"]
    assert plan.flat_positive_prompt == "interruption, doorway, alice"
