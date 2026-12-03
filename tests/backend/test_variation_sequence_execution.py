from __future__ import annotations

from apps.api.image_generation_contracts import ImageGenerationSemanticRequest
from apps.api.variation_program_routes import _plan_combinations, _renderer_target_from_snapshot
from generation_studio.scenario import ImageSelectionSnapshot
from generation_studio.sequence import InMemorySequenceStore, SequenceService
from generation_studio.storyboard_planner import project_variation_frames_to_sequence_payload
from generation_studio.variation_program import (
    PoseComponentMetadata,
    PoseFrameDefinition,
    PoseSlotOverride,
    PromptCharacterPlacement,
    PromptComponent,
    PromptComponentRevision,
    PromptComponentRevisionInput,
    PromptInlineAtomNode,
    PromptProgramSolveRequest,
    PromptProgramSolver,
    PromptSchema,
    PromptSchemaRevision,
    PromptSchemaRevisionInput,
    PromptTemplateSegmentInput,
    builtin_character_scene_program_revision,
)


def _component(
    component_id: str,
    role_id: str,
    text: str,
    *,
    negative: str = "",
    metadata: object | None = None,
) -> PromptComponentRevision:
    component = PromptComponent(
        component_id=component_id,
        role_id=role_id,
        namespace_path=f"{role_id}s/{component_id}",
    )
    return PromptComponentRevision.from_input(
        component=component,
        revision_id=f"{component_id}_revision_1",
        revision=1,
        input=PromptComponentRevisionInput(
            label=component_id,
            positive_segments=(
                PromptTemplateSegmentInput(
                    segment_key="default",
                    category=role_id,
                    template_source=text,
                ),
            ),
            negative_template_source=negative,
            metadata=metadata or {"kind": "generic"},
        ),
    )


def _plan_with_two_frames():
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
                    nodes=(
                        PromptInlineAtomNode(
                            atom_key="left",
                            text_template="step left",
                            category="pose",
                        ),
                    ),
                    slot_overrides=(
                        PoseSlotOverride(
                            slot_index=0,
                            nodes=(
                                PromptInlineAtomNode(
                                    atom_key="left-detail",
                                    text_template="look left",
                                    category="extra",
                                ),
                            ),
                            placement=placement,
                        ),
                    ),
                ),
                PoseFrameDefinition(
                    frame_id="frame-right",
                    nodes=(
                        PromptInlineAtomNode(
                            atom_key="right",
                            text_template="step right",
                            category="pose",
                        ),
                    ),
                    slot_overrides=(
                        PoseSlotOverride(
                            slot_index=0,
                            nodes=(
                                PromptInlineAtomNode(
                                    atom_key="right-detail",
                                    text_template="look right",
                                    category="extra",
                                ),
                            ),
                            placement=placement,
                        ),
                    ),
                ),
            ),
        ),
    )
    schema = PromptSchemaRevision.from_input(
        schema=PromptSchema(prompt_schema_id="vps_sequence_test"),
        revision_id="vpsr_sequence_test",
        revision=1,
        input=PromptSchemaRevisionInput(
            label="Sequence test schema",
            prompt_dialect="plain",
            category_order=("pose", "character", "outfit", "expression", "background", "extra"),
        ),
    )
    components = [
        pose,
        _component("alice", "character", "alice"),
        _component("dress", "outfit", "dress"),
        _component("smile", "expression", "smile"),
        _component("room", "background", "room"),
    ]
    return PromptProgramSolver(
        program_revision=builtin_character_scene_program_revision(),
        schema_revision=schema,
        components=components,
    ).solve(PromptProgramSolveRequest(master_seed=7))[0]


class _ComfySelectionResolver:
    def resolve(self, selection_id: str) -> ImageSelectionSnapshot:
        return ImageSelectionSnapshot(
            image_model_selection_id=selection_id,
            engine_id="ien_comfy",
            family_id="ifm_sdxl",
            model_id="imd_sdxl",
            executor_kind="comfy",
            provider_id=None,
            provider_model_id="checkpoints/sdxl.safetensors",
            settings={"steps": 8},
        )


def test_server_owned_comfy_selection_derives_stable_diffusion_renderer() -> None:
    assert _renderer_target_from_snapshot(
        {"executor_kind": "comfy", "provider_id": None, "provider_model_id": "checkpoints/sdxl.safetensors"}
    ) == "stable_diffusion"


def test_solver_preview_persist_reload_sequence_run_keeps_frame_semantics() -> None:
    plan = _plan_with_two_frames().model_copy(
        update={
            "fragment_positive_prompt": "FRAGMENT_SENTINEL",
            "fragment_negative_prompt": "FRAGMENT_NEGATIVE_SENTINEL",
        }
    )
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(
            prompt="BASE_SENTINEL, FRAGMENT_SENTINEL",
            negative_prompt="BASE_NEGATIVE_SENTINEL, FRAGMENT_NEGATIVE_SENTINEL",
            image_model_selection_id="ims_comfy_sequence",
        ),
        master_seed=7,
        fragments_compiled_into_base=True,
    )[0]
    projected = project_variation_frames_to_sequence_payload(
        combination,
        title="Variation frames",
    )
    projected["id"] = "seq_variation_roundtrip"
    store = InMemorySequenceStore()
    sequence = SequenceService(
        store=store,
        selection_resolver=_ComfySelectionResolver(),
        run_queue_hook=lambda request: {"run_id": "run_sequence_variation", "status": "queued"},
    ).create(projected)

    captured = []
    service = SequenceService(
        store=store,
        selection_resolver=_ComfySelectionResolver(),
        run_queue_hook=lambda request: captured.append(request) or {"run_id": "run_sequence_variation", "status": "queued"},
    )
    reloaded = service.get(sequence.id)
    assert reloaded is not None
    generated = service.generate_item(reloaded.id, reloaded.items[0].item_id)
    request = captured[0]

    assert len(reloaded.provenance["variation"]["frames"]) == 2
    assert request.image_semantics.characters[0].prompt.startswith("alice")
    assert request.image_semantics.characters[0].negative_prompt == ""
    assert request.image_semantics.characters[0].position.x == 0.25
    assert request.image_semantics.characters[0].region is not None
    assert request.image_semantics.characters[0].region.width == 0.5
    assert "BASE_SENTINEL" in request.prompt
    assert "FRAGMENT_SENTINEL" in request.prompt
    assert request.prompt.count("FRAGMENT_SENTINEL") == 1
    assert "BASE_NEGATIVE_SENTINEL" in request.negative_prompt
    assert "FRAGMENT_NEGATIVE_SENTINEL" in request.negative_prompt
    assert request.negative_prompt.count("FRAGMENT_NEGATIVE_SENTINEL") == 1
    assert "display projection" not in request.prompt
    assert "room" in request.prompt
    assert request.generation_settings["variation_frame_provenance"]["frame_id"] == "frame-left"
    assert request.generation_settings["variation_frame_provenance"]["shared_revision_pins"]
    assert request.image_selection.executor_kind == "comfy"
    wire = request.to_request_dict()
    assert wire["image_semantics"]["characters"][0]["prompt"].startswith("alice")
    assert wire["semantic_image_selection"]["model_id"] == "imd_sdxl"
    assert generated.items[0].latest_run is not None
    assert generated.items[0].latest_run.request.image_semantics == request.image_semantics


def test_sequence_projection_preserves_enabled_profile_provenance() -> None:
    plan = _plan_with_two_frames().model_dump(mode="json")
    request = ImageGenerationSemanticRequest(prompt="base", image_model_selection_id="ims_comfy_sequence")
    off = _plan_combinations([plan], request, master_seed=7)[0]
    off_provenance = project_variation_frames_to_sequence_payload(off)["provenance"]["variation"]
    keys = ("prompt_profile_rules_enabled", "prompt_profile_id", "prompt_profile_version")
    assert all(key not in off_provenance for key in keys)
    assert all(key not in off_provenance["frames"][0] for key in keys)

    expected = dict(prompt_profile_rules_enabled=True, prompt_profile_id="anima", prompt_profile_version="1")
    on = _plan_combinations([{**plan, **expected}], request, master_seed=7)[0]
    provenance = project_variation_frames_to_sequence_payload(on)["provenance"]["variation"]
    assert {key: provenance[key] for key in keys} == expected
    assert {key: provenance["frames"][0][key] for key in keys} == expected


def test_generate_all_keeps_compiled_frame_and_explicit_settings() -> None:
    plan = _plan_with_two_frames()
    combination = _plan_combinations(
        [plan.model_dump(mode="json")],
        ImageGenerationSemanticRequest(prompt="adult traveler", image_model_selection_id="ims_comfy_sequence"),
        master_seed=7,
    )[0]
    projected = project_variation_frames_to_sequence_payload(combination, title="創作の旅")
    projected["id"] = "seq_variation_roundtrip"
    requests = []
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=_ComfySelectionResolver(),
        run_queue_hook=lambda request: requests.append(request) or {"run_id": request.run_id, "status": "queued"},
    )
    sequence = service.create(projected)
    generated = service.generate_all(sequence.id, generation_settings={"steps": 13})
    assert len(requests) == len(sequence.items) == 2
    for item, request in zip(generated.items, requests):
        assert request.selection.family_id == "ifm_sdxl"
        assert request.generation_settings["steps"] == 13
        assert request.image_semantics.characters[0].prompt.startswith("alice")
        assert request.generation_settings["variation_frame_provenance"]["shared_revision_pins"]
        assert item.latest_run.request == request
