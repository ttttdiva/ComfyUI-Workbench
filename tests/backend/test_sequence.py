from __future__ import annotations

import asyncio

import pytest

from generation_studio.sequence import (
    InMemorySequenceStore,
    SequenceService,
    SequenceConflict,
    SequenceError,
    extract_variable_keys,
    merge_inherited_settings,
    normalize_sequence,
    render_variables,
)
from generation_studio.scenario import SceneRunRequest


class SelectionRegistry:
    def resolve(self, selection_id: str):
        return {
            "image_model_selection_id": selection_id,
            "executor_kind": "fake",
            "provider_id": "fake",
            "provider_model_id": "fake-model",
            "settings": {"steps": 8, "nested": {"base": True}},
        }


def _canonical_sequence() -> dict:
    return {
        "id": "seq_canonical_fixture",
        "scenario_id": "scn_canonical_fixture",
        "title": "{{character}} morning",
        "summary": "summary",
        "image_model_selection_id": "ims_fake",
        "items": [
            {"item_id": "sqi_canonical_1", "ordinal": 1, "title": "Wake", "description": "at home", "visual_prompt": "bedroom {{character}}", "negative_prompt": "bad", "dialogue": "hello", "placement": "bottom"},
            {"item_id": "sqi_canonical_2", "ordinal": 2, "title": "Coffee", "description": "kitchen", "visual_prompt": "coffee", "negative_prompt": "", "dialogue": "drink", "placement": "top"},
        ],
    }


def test_canonical_sequence_normalization_preserves_item_ids_and_ordinals():
    first = normalize_sequence(_canonical_sequence())
    second = normalize_sequence(_canonical_sequence())
    assert [item.item_id for item in first.items] == [item.item_id for item in second.items]
    assert all(item.item_id.startswith("sqi_") for item in first.items)
    assert [item.ordinal for item in first.items] == [1, 2]
    assert first.items[0].visual_prompt == "bedroom {{character}}"


def test_legacy_scenario_shape_is_rejected():
    with pytest.raises(SequenceError):
        normalize_sequence({"id": "scn_legacy", "story": {"scenes": []}, "image_model_selection_id": "ims_fake"})


def test_completed_sequence_without_run_receipts_is_not_reported_as_completed():
    normalized = normalize_sequence({
        "id": "seq_missing_receipts",
        "image_model_selection_id": "ims_fake",
        "title": "Missing receipts",
        "status": "completed",
        "items": [{"item_id": "sqi_missing_receipt", "ordinal": 1, "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
    })
    assert normalized.status == "draft"


def test_sequence_normalization_preserves_run_parent_lineage():
    source = {
        "id": "seq_parent_roundtrip",
        "image_model_selection_id": "ims_fake",
        "title": "Parent",
        "items": [{
            "item_id": "sqi_parent_item",
            "ordinal": 1,
            "title": "Scene",
            "description": "scene",
            "visual_prompt": "scene",
            "runs": [{
                "run_id": "run_parent_child",
                "item_id": "sqi_parent_item",
                "ordinal": 1,
                "status": "succeeded",
                "request": {
                    "run_id": "run_parent_child",
                    "scenario_id": "seq_parent_roundtrip",
                    "scene_id": "sqi_parent_item",
                    "scene_ordinal": 1,
                    "image_model_selection_id": "ims_fake",
                    "selection": {"image_model_selection_id": "ims_fake", "engine_id": "ien_fake", "family_id": "ifm_fake", "model_id": "imd_fake", "executor_kind": "fake", "settings": {}},
                    "executor_kind": "fake",
                    "prompt": "scene",
                    "idempotency_key": "parent-roundtrip",
                },
                "outputs": [{"output_version_id": "outv_parent", "run_id": "run_parent_child"}],
                "regeneration_of_run_id": "run_parent",
                "parent_output_version_ids": ["outv_parent_root"],
            }],
        }],
    }
    normalized = normalize_sequence(source)
    assert normalized.items[0].runs[0].parent_output_version_ids == ("outv_parent_root",)


def test_inheritance_order_and_variables_are_deterministic():
    settings = merge_inherited_settings(
        {"steps": 8, "nested": {"model": "default", "keep": True}},
        {"steps": 12, "nested": {"preset": True}},
        {"steps": 16},
        {"nested": {"item": True}},
        {"steps": 20},
    )
    assert settings == {"steps": 20, "nested": {"model": "default", "keep": True, "preset": True, "item": True}}
    assert extract_variable_keys({"prompt": "{{character}} at {{place}}"}) == ("character", "place")
    assert render_variables("{{character}} at {{place}}", {"character": "Aoi", "place": "home"}) == "Aoi at home"


def test_prompt_component_global_binding_swap_is_resolved_for_every_scene_at_compile_time():
    resolver = {
        "vpcr_character_a": {"template_source": "Character A"},
        "vpcr_character_b": {"template_source": "Character B"},
    }
    service = SequenceService(
        store=InMemorySequenceStore(),
        prompt_component_resolver=resolver,
    )
    sequence = service.create(
        {
            "id": "seq_component_global",
            "title": "Component global",
            "image_model_selection_id": "ims_fake",
            "variables": {
                "character": {
                    "component_id": "vpc_character",
                    "component_revision_id": "vpcr_character_a",
                    "role": "character",
                    "slot": 0,
                    "label": "Character A",
                }
            },
            "items": [
                {"item_id": "sqi_component_global_1", "title": "One", "visual_prompt": "{{character}} in scene one"},
                {"item_id": "sqi_component_global_2", "title": "Two", "visual_prompt": "{{character}} in scene two"},
            ],
        }
    )

    first = service.compile_sequence(sequence.id)
    assert [item.visual_prompt for item in first] == ["Character A in scene one", "Character A in scene two"]
    # The source draft retains the identity-only binding; no scene text is
    # rewritten as part of compilation.
    assert sequence.variables["character"]["component_revision_id"] == "vpcr_character_a"
    assert all("{{character}}" in item.visual_prompt for item in sequence.items)

    swapped = service.update(
        sequence.id,
        {
            "revision": sequence.revision,
            "variables": {
                "character": {
                    "component_id": "vpc_character",
                    "component_revision_id": "vpcr_character_b",
                    "role": "character",
                    "slot": 0,
                    "label": "Character B",
                }
            },
        },
    )
    second = service.compile_sequence(swapped.id)
    assert [item.visual_prompt for item in second] == ["Character B in scene one", "Character B in scene two"]
    assert all("{{character}}" in item.visual_prompt for item in swapped.items)


def test_prompt_component_scene_override_survives_global_replacement():
    resolver = {
        "vpcr_character_a": "Character A",
        "vpcr_character_b": "Character B",
        "vpcr_character_c": "Character C",
    }
    service = SequenceService(store=InMemorySequenceStore(), prompt_component_resolver=resolver)
    global_a = {
        "component_id": "vpc_character",
        "component_revision_id": "vpcr_character_a",
        "role": "character",
        "slot": 0,
        "label": "Character A",
    }
    scene_b = {
        "component_id": "vpc_character",
        "component_revision_id": "vpcr_character_b",
        "role": "character",
        "slot": 0,
        "label": "Character B",
    }
    sequence = service.create(
        {
            "id": "seq_component_override",
            "title": "Component override",
            "image_model_selection_id": "ims_fake",
            "variables": {"character": global_a},
            "items": [
                {"item_id": "sqi_component_override_1", "title": "One", "visual_prompt": "{{character}} one"},
                {
                    "item_id": "sqi_component_override_2",
                    "title": "Two",
                    "visual_prompt": "{{character}} two",
                    # The direct ``overrides`` spelling remains accepted for
                    # older Storyboard drafts as well as the explicit field.
                    "overrides": {"character": scene_b},
                },
            ],
        }
    )
    assert [item.visual_prompt for item in service.compile_sequence(sequence.id)] == ["Character A one", "Character B two"]

    swapped = service.update(
        sequence.id,
        {
            "revision": sequence.revision,
            "variables": {
                "character": {
                    **global_a,
                    "component_revision_id": "vpcr_character_c",
                    "label": "Character C",
                }
            },
        },
    )
    compiled = service.compile_sequence(swapped.id)
    assert [item.visual_prompt for item in compiled] == ["Character C one", "Character B two"]
    assert swapped.items[1].overrides["character"]["component_revision_id"] == "vpcr_character_b"


def test_add_delete_duplicate_reorder_keep_ids_and_outputs():
    calls: list[str] = []

    def queue(request):
        calls.append(request.scene_id)
        return {"status": "succeeded", "run_id": f"run_canonical_{len(calls)}", "output_version_id": f"outv_{len(calls)}"}

    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry(), run_queue_hook=queue)
    sequence = service.create(normalize_sequence(_canonical_sequence()))
    first_id, second_id = sequence.items[0].item_id, sequence.items[1].item_id
    sequence = service.generate_item(sequence.id, first_id, variables={"character": "Aoi"})
    old_output = sequence.items[0].outputs[0].output_version_id
    sequence = service.regenerate_item(sequence.id, first_id, variables={"character": "Aoi"})
    assert len(sequence.items[0].runs) == 2
    assert sequence.items[0].outputs[0].output_version_id == old_output
    assert sequence.items[0].runs[-1].regeneration_of_run_id == sequence.items[0].runs[0].run_id
    sequence = service.duplicate_item(sequence.id, second_id)
    assert len(sequence.items) == 3
    assert sequence.items[2].item_id != second_id
    sequence = service.reorder_item(sequence.id, first_id, 2)
    assert sequence.items[2].item_id == first_id
    sequence = service.delete_item(sequence.id, sequence.items[1].item_id)
    assert len(sequence.items) == 2
    assert first_id in {item.item_id for item in sequence.items}


def test_partial_item_update_preserves_server_owned_runs_and_outputs():
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: {"status": "succeeded", "run_id": "run_preserved", "output_version_id": "outv_preserved"},
    )
    sequence = service.create({
        "id": "seq_preserve_receipt",
        "title": "Preserve",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_preserve_item", "title": "Before", "description": "scene", "visual_prompt": "first"}],
    })
    generated = service.generate_item(sequence.id, sequence.items[0].item_id)
    item_id = generated.items[0].item_id
    edited = service.update(sequence.id, {"items": [{"item_id": item_id, "title": "After", "visual_prompt": "changed"}]})
    assert edited.items[0].title == "After"
    assert edited.items[0].latest_run is not None
    assert edited.items[0].latest_run.outputs[0].output_version_id == "outv_preserved"

    stale_payload = edited.items[0].model_dump(mode="python")
    stale_payload["runs"] = []
    stale = service.update(sequence.id, {"items": [stale_payload]})
    assert stale.items[0].latest_run is not None
    assert stale.items[0].latest_run.outputs[0].output_version_id == "outv_preserved"


def test_sequence_update_rejects_stale_revision_before_replacing_item_list():
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry())
    sequence = service.create({
        "id": "seq_revision_conflict",
        "title": "Revision",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_revision_item", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
    })
    changed = service.update(sequence.id, {"title": "Changed", "revision": sequence.revision})
    assert changed.revision == sequence.revision + 1
    with pytest.raises(SequenceConflict, match="sequence changed") as error:
        service.update(sequence.id, {"title": "Stale", "revision": sequence.revision})
    assert getattr(error.value, "code", "") == "sequence_revision_conflict"


def test_quarantined_run_fails_sequence_closed_for_user_review():
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: {"status": "quarantined", "run_id": "run_quarantined"},
    )
    sequence = service.create({
        "id": "seq_quarantined_run",
        "title": "Quarantine",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_quarantined_item", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
    })
    result = service.generate_item(sequence.id, sequence.items[0].item_id)
    assert result.status == "failed"


def test_save_template_and_instantiate_issues_fresh_item_ids():
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry())
    source = service.create(normalize_sequence(_canonical_sequence()))
    template = service.save_as_template(source.id, "Morning")
    result = service.instantiate_template(template.id, variables={"character": "Aoi"}, image_model_selection_id="ims_fake")
    assert result.id != source.id
    assert result.title == "Morning"
    assert {item.item_id for item in result.items}.isdisjoint({item.item_id for item in source.items})
    assert result.items[0].visual_prompt == "bedroom Aoi"


def test_template_branch_strips_lineage_pins_and_runs_but_preserves_reusable_controls():
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: {"status": "succeeded", "run_id": "run_template_source", "output_version_id": "outv_template_source"},
    )
    source = service.create({
        "id": "seq_template_branch",
        "title": "Template source",
        "image_model_selection_id": "ims_fake",
        "common_presets": {"steps": 16},
        "common_overrides": {"guidance": 7},
        "items": [{
            "item_id": "sqi_template_source",
            "title": "Scene",
            "description": "scene",
            "visual_prompt": "scene",
            "presets": {
                "steps": 24,
                "assistantArtifactId": "pdr_template_source",
                "assistantRevisionId": "prv_template_source",
                "assistantRevisionChecksum": "a" * 64,
            },
            "overrides": {
                "adopted_output_version_id": "outv_template_adopted",
                "assistant_artifact_id": "pdr_template_source",
                "assistant_revision_id": "prv_template_source",
                "assistant_revision_checksum": "a" * 64,
                "storyboard_reference_bindings": [{
                    "source_type": "asset",
                    "source_id": "ast_template_reference",
                    "role": "style",
                }],
            },
        }],
    })
    source = service.generate_item(source.id, source.items[0].item_id)
    template = service.save_as_template(source.id, "Reusable")

    for item in template.items:
        assert item.runs == ()
        assert "adopted_output_version_id" not in item.overrides
        assert "assistant_artifact_id" not in item.overrides
        assert "assistant_revision_id" not in item.overrides
        assert "assistant_revision_checksum" not in item.overrides
        assert "assistant_artifact_id" not in item.presets
        assert "assistant_revision_id" not in item.presets
        assert "assistant_revision_checksum" not in item.presets
        assert item.presets["steps"] == 24
        assert item.overrides["storyboard_reference_bindings"][0]["source_id"] == "ast_template_reference"

    instance = service.instantiate_template(template.id, image_model_selection_id="ims_fake")
    item = instance.items[0]
    assert item.runs == ()
    assert "adopted_output_version_id" not in item.overrides
    assert "assistant_artifact_id" not in item.overrides
    assert "assistant_revision_id" not in item.overrides
    assert "assistant_revision_checksum" not in item.overrides
    assert item.presets["steps"] == 24
    assert item.overrides["storyboard_reference_bindings"][0]["source_id"] == "ast_template_reference"
    assert instance.common_presets == source.common_presets
    assert instance.common_overrides == source.common_overrides


def test_sequence_items_above_legacy_story_limit_can_build_run_scene():
    payload = {"id": "seq_many_items", "title": "Many", "image_model_selection_id": "ims_fake", "items": [{"item_id": f"sqi_item_{index}", "title": str(index), "description": "scene", "visual_prompt": "scene", "dialogue": ""} for index in range(1, 14)]}
    sequence = normalize_sequence(payload)
    assert sequence.items[-1].ordinal == 13
    assert sequence.items[-1].as_story_scene().ordinal == 13
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry(), run_queue_hook=lambda request: {"status": "queued", "run_id": request.run_id})
    service.create(sequence)
    generated = service.generate_item(sequence.id, sequence.items[-1].item_id)
    assert generated.items[-1].latest_run is not None
    assert generated.items[-1].latest_run.request.scene_ordinal == 13
    replay = service.generate_item(sequence.id, sequence.items[-1].item_id, operation_idempotency_key="operation-13")
    replay_again = service.generate_item(replay.id, replay.items[-1].item_id, operation_idempotency_key="operation-13")
    assert len(replay_again.items[-1].runs) == 2


def test_async_sequence_queue_uses_callers_event_loop_and_bounds_run_key():
    async def scenario() -> None:
        loops: list[asyncio.AbstractEventLoop] = []

        async def queue(request):
            loops.append(asyncio.get_running_loop())
            await asyncio.sleep(0)
            return {"status": "queued", "run_id": "run_async"}

        service = SequenceService(
            store=InMemorySequenceStore(),
            selection_resolver=SelectionRegistry(),
            async_run_queue_hook=queue,
        )
        sequence = service.create(
            {
                "id": "seq_" + "s" * 150,
                "title": "Async",
                "image_model_selection_id": "ims_fake",
                "items": [
                    {
                        "item_id": "sqi_" + "i" * 156,
                        "title": "Scene",
                        "description": "scene",
                        "visual_prompt": "scene",
                    }
                ],
            }
        )
        result = await service.generate_item_async(
            sequence.id,
            sequence.items[0].item_id,
            operation_idempotency_key="op-" + "x" * 252,
        )
        assert loops == [asyncio.get_running_loop()]
        assert len(result.items[0].latest_run.request.idempotency_key) <= 256

    asyncio.run(scenario())


def test_sequence_rejects_reusing_operation_key_for_changed_content():
    calls: list[str] = []
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: calls.append(request.prompt) or {"status": "queued", "run_id": "run_conflict"},
    )
    sequence = service.create(normalize_sequence({"id": "seq_conflict", "title": "Conflict", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_conflict", "title": "Scene", "description": "first", "visual_prompt": "first"}]}))
    sequence = service.generate_item(sequence.id, sequence.items[0].item_id, operation_idempotency_key="same-operation")
    changed = service.update(sequence.id, {"items": [{**sequence.items[0].model_dump(mode="python"), "visual_prompt": "changed"}]})
    with pytest.raises(SequenceConflict):
        service.generate_item(changed.id, changed.items[0].item_id, operation_idempotency_key="same-operation")
    assert calls == ["first"]


def test_sequence_run_contract_propagates_selection_reference_capacity():
    class OneReferenceRegistry(SelectionRegistry):
        def resolve(self, selection_id: str):
            return {**super().resolve(selection_id), "max_input_assets": 1}

    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=OneReferenceRegistry(),
        run_queue_hook=lambda request: {"status": "queued", "run_id": "run_capacity"},
    )
    sequence = service.create(normalize_sequence({"id": "seq_capacity", "title": "Capacity", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_capacity", "title": "Scene", "description": "scene", "visual_prompt": "scene"}]}))
    generated = service.generate_item(sequence.id, sequence.items[0].item_id, input_asset_ids=("ast_abcdefgh",))
    request = generated.items[0].latest_run.request
    assert request.max_input_assets == 1
    assert request.selection.max_input_assets == 1


def test_legacy_scene_request_without_capacity_keeps_historical_reference_ceiling():
    request = SceneRunRequest.model_validate(
        {
            "run_id": "run_legacy",
            "scenario_id": "seq_legacy",
            "scene_id": "sqi_legacy",
            "scene_ordinal": 1,
            "image_model_selection_id": "ims_abcdefgh",
            "selection": {
                "image_model_selection_id": "ims_abcdefgh",
                "engine_id": "ien_abcdefgh",
                "family_id": "ifm_abcdefgh",
                "model_id": "imd_abcdefgh",
                "executor_kind": "remote_image",
                "settings": {},
            },
            "executor_kind": "remote_image",
            "prompt": "legacy",
            "input_asset_ids": ["ast_abcdefgh"],
            "idempotency_key": "legacy-sequence-01",
        }
    )
    assert request.max_input_assets == 3


def test_storyboard_archive_restore_filters_list_and_preserves_output_history():
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: {
            "run_id": "run_archive",
            "status": "succeeded",
            "output_version_ids": ["outv_archive01"],
            "output_asset_ids": ["ast_archive01"],
        },
    )
    sequence = service.create({
        "id": "seq_archive_storyboard",
        "title": "Archive",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_archive_scene", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
    })
    generated = service.generate_item(sequence.id, sequence.items[0].item_id, revision=sequence.revision)
    archived = service.archive_sequence(sequence.id, revision=generated.revision)
    assert archived.status == "archived"
    assert archived.archived_at is not None
    assert service.list_sequences() == []
    assert [item.id for item in service.list_sequences(include_archived=True)] == [sequence.id]
    refreshed_while_archived = service._commit_items(archived, {archived.items[0].item_id: archived.items[0]})
    assert refreshed_while_archived.status == "archived"
    restored = service.restore_sequence(sequence.id, revision=refreshed_while_archived.revision)
    assert restored.status == "completed"
    assert restored.archived_at is None
    assert [output.output_version_id for output in restored.items[0].outputs] == ["outv_archive01"]


def test_storyboard_duplicate_is_idempotent_and_does_not_copy_run_receipts():
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry())
    source = service.create({
        "id": "seq_duplicate_storyboard",
        "title": "Original",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_duplicate_scene", "title": "Scene", "description": "scene", "visual_prompt": "scene", "overrides": {
            "adopted_output_version_id": "outv_duplicate_source",
            "assistant_artifact_id": "pdr_duplicate_source",
            "assistant_revision_id": "prv_duplicate_source",
            "assistant_revision_checksum": "a" * 64,
        }}],
    })
    duplicate = service.duplicate_sequence(source.id, revision=source.revision, operation_idempotency_key="duplicate-operation-01")
    replay = service.duplicate_sequence(source.id, revision=source.revision, operation_idempotency_key="duplicate-operation-01")
    assert replay.id == duplicate.id
    assert duplicate.id != source.id
    assert duplicate.items[0].item_id != source.items[0].item_id
    assert duplicate.items[0].runs == ()
    assert "adopted_output_version_id" not in duplicate.items[0].overrides
    assert "assistant_artifact_id" not in duplicate.items[0].overrides
    assert duplicate.revision == 1

    duplicated_scene = service.duplicate_item(source.id, source.items[0].item_id, revision=source.revision)
    assert "adopted_output_version_id" not in duplicated_scene.items[1].overrides
    assert "assistant_artifact_id" not in duplicated_scene.items[1].overrides


def test_storyboard_semantic_overrides_validate_and_feed_asset_binding_to_generation():
    requests: list[SceneRunRequest] = []
    checksum = "a" * 64
    service = SequenceService(
        store=InMemorySequenceStore(),
        selection_resolver=SelectionRegistry(),
        run_queue_hook=lambda request: requests.append(request) or {"run_id": "run_binding", "status": "queued"},
    )
    sequence = service.create({
        "id": "seq_semantic_storyboard",
        "title": "Semantic",
        "image_model_selection_id": "ims_fake",
        "items": [{
            "item_id": "sqi_semantic_scene",
            "title": "Scene",
            "description": "scene",
            "visual_prompt": "scene",
            "presets": {"duration_seconds": 4.5, "media_kind": "image"},
            "overrides": {
                "storyboard_reference_bindings": [
                    {"source_type": "asset", "source_id": "ast_reference01", "source_checksum": checksum, "label": "Hero"},
                    {"source_type": "output_version", "source_id": "outv_reference01", "asset_id": "ast_reference02", "source_checksum": checksum},
                ],
                "assistant_artifact_id": "pdr_sceneassistant",
                "assistant_revision_id": "prv_sceneassistant",
                "assistant_revision_checksum": checksum,
            },
        }],
    })
    generated = service.generate_item(sequence.id, sequence.items[0].item_id, revision=sequence.revision)
    assert generated.items[0].presets["duration_seconds"] == 4.5
    assert generated.items[0].presets["media_kind"] == "image"
    assert requests[0].input_asset_ids == ("ast_reference01", "ast_reference02")
    assert requests[0].generation_settings["steps"] == 8
    assert "storyboard_reference_bindings" not in requests[0].generation_settings
    assert "assistant_artifact_id" not in requests[0].generation_settings
    assert "assistant_revision_id" not in requests[0].generation_settings
    assert "assistant_revision_checksum" not in requests[0].generation_settings
    assert "duration_seconds" not in requests[0].generation_settings
    assert "media_kind" not in requests[0].generation_settings
    assert generated.items[0].overrides["assistant_revision_id"] == "prv_sceneassistant"

    with pytest.raises(SequenceError, match="supplied together"):
        service.update(generated.id, {"revision": generated.revision, "items": [{
            **generated.items[0].model_dump(mode="python"),
            "overrides": {"assistant_artifact_id": "pdr_incomplete"},
        }]})


def test_storyboard_adopt_selects_existing_output_without_deleting_versions_and_uses_cas():
    counter = 0

    def queue(request):
        nonlocal counter
        counter += 1
        return {"run_id": f"run_adopt{counter}", "status": "succeeded", "output_version_ids": [f"outv_adopt{counter}"]}

    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=SelectionRegistry(), run_queue_hook=queue)
    sequence = service.create({
        "id": "seq_adopt_storyboard",
        "title": "Adopt",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_adopt_scene", "title": "Scene", "description": "scene", "visual_prompt": "scene"}],
    })
    r1 = service.generate_item(sequence.id, sequence.items[0].item_id, operation_idempotency_key="adopt-run-001")
    r2 = service.regenerate_item(r1.id, r1.items[0].item_id, revision=r1.revision, operation_idempotency_key="adopt-run-002")
    adopted = service.adopt_output(r2.id, r2.items[0].item_id, "outv_adopt1", revision=r2.revision)
    history = service.item_history(adopted.id, adopted.items[0].item_id)
    assert history["adopted_output_version_id"] == "outv_adopt1"
    assert [item["output_version_id"] for item in history["outputs"]] == ["outv_adopt1", "outv_adopt2"]
    with pytest.raises(SequenceConflict, match="reload"):
        service.reorder_item(adopted.id, adopted.items[0].item_id, 0, revision=r2.revision)
    with pytest.raises(SequenceError, match="not in this scene history"):
        service.adopt_output(adopted.id, adopted.items[0].item_id, "outv_unknown01", revision=adopted.revision)


def test_sequence_create_idempotency_derives_stable_ids_and_rejects_changed_body():
    service = SequenceService(store=InMemorySequenceStore())
    payload = {"title": "Idempotent", "image_model_selection_id": "ims_fake", "items": [{"item_id": "sqi_idempotent_scene", "title": "Scene", "visual_prompt": "scene"}]}
    first = service.create(payload, operation_idempotency_key="create-domain-01")
    replay = service.create(payload, operation_idempotency_key="create-domain-01")
    assert replay.id == first.id
    assert replay.items[0].item_id == first.items[0].item_id
    with pytest.raises(SequenceConflict, match="different content"):
        service.create({**payload, "title": "Changed"}, operation_idempotency_key="create-domain-01")


def test_sequence_create_without_id_uses_fresh_identity_for_same_title():
    store = InMemorySequenceStore()
    service = SequenceService(store=store)
    payload = {
        "scenario_id": "scenario_same_title",
        "title": "Storyboard",
        "image_model_selection_id": "ims_fake",
        "items": [{"item_id": "sqi_same_title_scene", "title": "Scene", "description": "same scene", "visual_prompt": "same prompt"}],
    }

    first = service.create(payload)
    second = service.create(payload)

    assert first.id.startswith("seq_")
    assert second.id.startswith("seq_")
    assert first.id != second.id
    assert set(store.sequences) == {first.id, second.id}
    assert service.get(first.id).items[0].visual_prompt == "same prompt"
    assert service.get(second.id).items[0].visual_prompt == "same prompt"

    explicit = service.create({**payload, "id": "seq_explicit_storyboard"})
    assert explicit.id == "seq_explicit_storyboard"
