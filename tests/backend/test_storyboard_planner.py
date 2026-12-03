from __future__ import annotations

import copy
import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.api.sequence_routes import create_sequence_router
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.sequence import (
    InMemorySequenceStore,
    SequenceConflict,
    SequenceRun,
    SequenceService,
)
from generation_studio.storyboard_planner import (
    STORYBOARD_PLANNER_CONTRACT_VERSION,
    StoryboardHistoryConflict,
    StoryboardPlannerError,
    StoryboardPlannerProposal,
    StoryboardPlannerRequest,
    StoryboardPlannerValidationError,
    PromptStoreStoryboardProvider,
    apply_storyboard_planner_proposal,
    compile_storyboard_scene,
    planner_context_from_sequence,
    project_variation_frames_to_sequence_payload,
    storyboard_proposal_checksum,
    validate_storyboard_planner_proposal,
)


def _proposal(sequence_id: str, revision: int, *, count: int = 1, proposal_id: str = "sbp_test") -> StoryboardPlannerProposal:
    return StoryboardPlannerProposal.model_validate(
        {
            "proposal_id": proposal_id,
            "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
            "storyboard_id": sequence_id,
            "base_revision": revision,
            "requested_scene_count": count,
            "direction": "quiet storyboard",
            "context": {
                "characterName": "Aoi",
                "basePositive": "Aoi, blue hair",
                "baseNegative": "text",
                "identityComponentRefs": [
                    {
                        "componentId": "cmp_aoi",
                        "componentRevisionId": "cmpr_aoi_1",
                        "checksum": "a" * 64,
                    }
                ],
            },
            "scenes": [
                {
                    "ordinal": index + 1,
                    "title": f"Planned {index + 1}",
                    "description": f"Dynamic scene {index + 1}",
                    "dynamicTags": ["standing", "window"],
                    "poseAction": "looking outside",
                    "expression": "calm",
                    "compositionCamera": "medium shot",
                    "environmentBackground": "studio",
                    "clothingReinforcement": [{"region": "upper_body", "tags": ["blue jacket"]}] if index == 0 else [],
                    "negativeDelta": ["blur"],
                    "placement": "center",
                }
                for index in range(count)
            ],
        }
    )


def _service(*, item_count: int = 1) -> tuple[SequenceService, object]:
    service = SequenceService(store=InMemorySequenceStore())
    sequence = service.create(
        {
            "id": "seq_storyboard_planner",
            "image_model_selection_id": "ims_storyboard_planner",
            "character": {
                "name": "Aoi",
                "positive_prompt": "Aoi, blue hair",
                "prompt_component_refs": [{"component_id": "cmp_aoi", "component_revision_id": "cmpr_aoi_1"}],
            },
            "provenance": {"variation": {"plan_checksum": "v" * 64}},
            "items": [
                {
                    "item_id": f"sqi_planner_{index + 1}",
                    "title": f"Original {index + 1}",
                    "description": "Original scene",
                    "visual_prompt": "original prompt",
                }
                for index in range(item_count)
            ],
        }
    )
    return service, sequence


def test_typed_planner_compilation_keeps_reusable_context_out_of_scene_delta() -> None:
    service, sequence = _service()
    context = planner_context_from_sequence(sequence)
    assert context.character_name == "Aoi"
    assert context.identity_component_refs[0].component_revision_id == "cmpr_aoi_1"

    proposal = _proposal(sequence.id, sequence.revision)
    compiled = compile_storyboard_scene(proposal.scenes[0])
    assert compiled["visual_prompt"] == "standing, window, looking outside, calm, medium shot, studio, upper body: blue jacket"
    assert compiled["negative_prompt"] == "blur"
    assert "Aoi" not in compiled["visual_prompt"]
    assert "blue hair" not in compiled["visual_prompt"]


def test_story_text_is_backward_compatible_and_persisted_in_planner_provenance() -> None:
    service, sequence = _service()
    legacy = _proposal(sequence.id, sequence.revision)
    assert legacy.story_text == ""
    proposal = legacy.model_copy(update={"story_text": "成人の創作者が展示準備を終えるまでの短い物語。"})
    applied = service.apply_storyboard_proposal(
        sequence.id,
        proposal,
        revision=sequence.revision,
        operation_idempotency_key="storyboard-story-text-01",
    )
    envelope = applied.provenance["storyboard_planner"]
    assert envelope["story_text"] == proposal.story_text
    assert envelope["proposal"]["story_text"] == proposal.story_text


def test_malformed_or_oversized_plan_is_rejected_before_apply() -> None:
    service, sequence = _service()
    raw = _proposal(sequence.id, sequence.revision).model_dump(mode="json")
    raw["requested_scene_count"] = 2
    with pytest.raises(StoryboardPlannerValidationError):
        from generation_studio.storyboard_planner import validate_storyboard_planner_proposal

        validate_storyboard_planner_proposal(raw)

    oversized = _proposal(sequence.id, sequence.revision).model_dump(mode="json")
    oversized["scenes"][0]["dynamic_tags"] = ["x" * 161]
    with pytest.raises(StoryboardPlannerValidationError):
        from generation_studio.storyboard_planner import validate_storyboard_planner_proposal

        validate_storyboard_planner_proposal(oversized)


def test_apply_preserves_variation_namespace_stable_item_id_and_is_idempotent() -> None:
    service, sequence = _service()
    proposal = _proposal(sequence.id, sequence.revision)
    first = service.apply_storyboard_proposal(
        sequence.id,
        proposal,
        revision=sequence.revision,
        operation_idempotency_key="storyboard-apply-01",
    )
    assert first.revision == 2
    assert first.items[0].item_id == sequence.items[0].item_id
    assert first.provenance["variation"] == {"plan_checksum": "v" * 64}
    assert first.provenance["storyboard_planner"]["proposalId"] == proposal.proposal_id

    replay = service.apply_storyboard_proposal(
        sequence.id,
        proposal,
        revision=sequence.revision,
        operation_idempotency_key="storyboard-apply-01",
    )
    assert replay.revision == first.revision
    assert replay.model_dump(mode="json") == first.model_dump(mode="json")


def test_manual_scene_edit_remains_authoritative_on_later_replan() -> None:
    service, sequence = _service()
    edited = service.update(
        sequence.id,
        {
            "revision": sequence.revision,
            "items": [
                {
                    "item_id": sequence.items[0].item_id,
                    "title": "Human title",
                    "description": sequence.items[0].description,
                    "visual_prompt": "human prompt",
                }
            ],
        },
    )
    proposal = _proposal(edited.id, edited.revision)
    applied = service.apply_storyboard_proposal(edited.id, proposal, revision=edited.revision)
    assert applied.items[0].title == "Human title"
    assert applied.items[0].visual_prompt == "human prompt"
    assert applied.provenance["human_edits"][sequence.items[0].item_id]["fields"] == ["title", "visual_prompt"]


def test_apply_refuses_explicit_removal_of_history_bearing_scene() -> None:
    service, sequence = _service(item_count=2)
    historical_run = SequenceRun.model_construct(
        run_id="run_history",
        item_id=sequence.items[1].item_id,
        ordinal=2,
        request=None,
        outputs=(),
        status="succeeded",
    )
    historical = sequence.model_copy(
        update={"items": (sequence.items[0], sequence.items[1].model_copy(update={"runs": (historical_run,)}))},
        deep=True,
    )
    service.save(historical)
    proposal = _proposal(sequence.id, historical.revision, count=1)
    with pytest.raises(StoryboardHistoryConflict):
        service.apply_storyboard_proposal(
            sequence.id,
            proposal,
            revision=historical.revision,
            preserve_unplanned_items=False,
            allow_destructive_removal=True,
        )
    assert service.get(sequence.id).revision == historical.revision


def test_variation_frame_projection_keeps_shared_identity_and_frame_order() -> None:
    saved_plan = {
        "preview_id": "vpre_saved_01",
        "combination_id": "vcom_saved_01",
        "program_revision_id": "vprg_rev_01",
        "program_checksum": "p" * 64,
        "prompt_schema_revision_id": "vsch_rev_01",
        "prompt_schema_checksum": "s" * 64,
        "shared_context": {
            "character_id": "char_aoi",
            "character": {"name": "Aoi", "positive_prompt": "Aoi, blue hair"},
            "common_presets": {"quality": "high"},
            "shared_revisions": {"character": "cmpr_char_01", "outfit": "cmpr_outfit_01", "background": "cmpr_bg_01"},
        },
        "frames": [
            {"frame_id": "pose_f1", "frame_index": 0, "common_positive_atoms": ["walk left"], "slot_overrides": [{"slot_index": 0, "positive_atoms": ["smile"], "negative_atoms": ["blur"]}]},
            {"frame_id": "pose_f2", "frame_index": 1, "common_positive_atoms": ["walk right"], "slot_overrides": [{"slot_index": 0, "positive_atoms": ["surprised"], "negative_atoms": ["duplicate"]}]},
        ],
    }
    payload = project_variation_frames_to_sequence_payload(saved_plan, title="Pose frames")
    assert payload["character"] == {"name": "Aoi", "positive_prompt": "Aoi, blue hair"}
    assert payload["provenance"]["variation"]["shared_revisions"]["outfit"] == "cmpr_outfit_01"
    assert [item["item_id"] for item in payload["items"]] == [
        "sqi_variation_" + hashlib.sha256("vcom_saved_01:pose_f1".encode()).hexdigest()[:32],
        "sqi_variation_" + hashlib.sha256("vcom_saved_01:pose_f2".encode()).hexdigest()[:32],
    ]
    assert payload["items"][0]["visual_prompt"] == "walk left, smile"
    assert payload["items"][1]["visual_prompt"] == "walk right, surprised"
    assert payload["items"][0]["negative_prompt"] == "blur"
    assert "blue hair" not in payload["items"][0]["visual_prompt"]


def test_storyboard_contract_rejects_missing_unsupported_and_mismatched_proposals() -> None:
    sequence_id = "seq_storyboard_contract"

    missing_version = _proposal(sequence_id, 1).model_dump(mode="json")
    missing_version.pop("contract_version")
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(missing_version)

    unsupported_version = _proposal(sequence_id, 1).model_dump(mode="json")
    unsupported_version["contract_version"] = "storyboard-planner.v0"
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(unsupported_version)

    wrong_storyboard = _proposal(sequence_id, 1).model_dump(mode="json")
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(wrong_storyboard, storyboard_id="seq_other")

    wrong_count = _proposal(sequence_id, 1).model_dump(mode="json")
    wrong_count["requested_scene_count"] = 2
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(wrong_count)

    duplicate_ids = _proposal(sequence_id, 1, count=2).model_dump(mode="json")
    duplicate_ids["scenes"][0]["item_id"] = "sqi_contract_1"
    duplicate_ids["scenes"][1]["item_id"] = "sqi_contract_1"
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(duplicate_ids)

    oversized_direction = _proposal(sequence_id, 1).model_dump(mode="json")
    oversized_direction["direction"] = "x" * 2_001
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(oversized_direction)

    oversized_scene_field = _proposal(sequence_id, 1).model_dump(mode="json")
    oversized_scene_field["scenes"][0]["title"] = "x" * 121
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(oversized_scene_field)


def test_apply_projection_maps_proposal_item_ids_before_positional_fallback() -> None:
    service, sequence = _service(item_count=3)
    existing_ids = [item.item_id for item in sequence.items]
    raw = _proposal(sequence.id, sequence.revision, count=2).model_dump(mode="json")
    raw["scenes"][0]["item_id"] = existing_ids[2]
    raw["scenes"][0]["title"] = "Mapped third"
    raw["scenes"][1]["item_id"] = existing_ids[0]
    raw["scenes"][1]["title"] = "Mapped first"
    proposal = StoryboardPlannerProposal.model_validate(raw)

    projection = apply_storyboard_planner_proposal(
        sequence,
        proposal,
        preserve_unplanned_items=False,
        allow_destructive_removal=True,
    )

    assert [item.item_id for item in projection.snapshot.items] == [existing_ids[2], existing_ids[0]]
    assert [item.title for item in projection.snapshot.items] == ["Mapped third", "Mapped first"]
    assert projection.removed_item_ids == (existing_ids[1],)


def test_apply_projection_rejects_non_tail_history_item_omitted_by_proposal() -> None:
    service, sequence = _service(item_count=3)
    existing_ids = [item.item_id for item in sequence.items]
    historical_run = SequenceRun.model_construct(
        run_id="run_history_middle",
        item_id=existing_ids[1],
        ordinal=2,
        request=None,
        outputs=(),
        status="succeeded",
    )
    historical = sequence.model_copy(
        update={
            "items": (
                sequence.items[0],
                sequence.items[1].model_copy(update={"runs": (historical_run,)}),
                sequence.items[2],
            )
        },
        deep=True,
    )
    raw = _proposal(historical.id, historical.revision, count=2).model_dump(mode="json")
    raw["scenes"][0]["item_id"] = existing_ids[0]
    raw["scenes"][1]["item_id"] = existing_ids[2]
    proposal = StoryboardPlannerProposal.model_validate(raw)

    with pytest.raises(StoryboardHistoryConflict):
        apply_storyboard_planner_proposal(
            historical,
            proposal,
            preserve_unplanned_items=False,
            allow_destructive_removal=True,
        )


def test_storyboard_apply_same_key_replays_and_conflicts_on_different_body() -> None:
    service, sequence = _service()
    proposal = _proposal(sequence.id, sequence.revision)
    first = apply_storyboard_planner_proposal(
        sequence,
        proposal,
        operation_idempotency_key="storyboard-same-key-01",
    )
    replay = apply_storyboard_planner_proposal(
        first.snapshot,
        proposal,
        operation_idempotency_key="storyboard-same-key-01",
    )
    assert replay.replayed is True
    assert replay.snapshot.model_dump(mode="json") == first.snapshot.model_dump(mode="json")

    different_raw = proposal.model_dump(mode="json")
    different_raw["direction"] = "different body"
    different = StoryboardPlannerProposal.model_validate(different_raw)
    with pytest.raises(SequenceConflict) as conflict:
        apply_storyboard_planner_proposal(
            first.snapshot,
            different,
            operation_idempotency_key="storyboard-same-key-01",
        )
    assert getattr(conflict.value, "code", None) == "idempotency_conflict"


class _FakePlannerProvider:
    def plan_scenes(self, request):
        return _proposal(request.storyboard_id, request.base_revision, count=request.scene_count, proposal_id="sbp_route").model_dump(mode="json")


class _FakeRoutePlanner:
    def plan(self, sequence, *, direction, scene_count, **_kwargs):
        del direction
        return _proposal(sequence.id, sequence.revision, count=scene_count, proposal_id="sbp_route")


class _ScopedExistingCharacterComponentStore:
    """Scope-aware component fixture for saved Character refs."""

    async def get_component(self, scope, component_id, *, include_revisions=True):
        del include_revisions
        if component_id != "cmp_aoi":
            raise AssertionError(f"unexpected component lookup: {component_id}")
        return {
            "component_id": "cmp_aoi",
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "component_kind": "selectable",
            "role_id": "character",
            "namespace_path": "saved/aoi",
            "status": "active",
            "latest_revision_id": "cmpr_aoi_1",
            "latest_revision": {
                "component_revision_id": "cmpr_aoi_1",
                "checksum": "a" * 64,
            },
        }


def test_route_uses_main_app_state_studio_llm_store_and_plan_apply_cancel_are_sequence_safe() -> None:
    service, sequence = _service()
    app = FastAPI()
    app.state.studio = SimpleNamespace(llm_store=_FakePlannerProvider())
    app.include_router(create_sequence_router(service))
    client = TestClient(app)

    character_update = client.patch(
        f"/api/v1/sequences/{sequence.id}/character",
        json={"revision": sequence.revision, "character_id": "char_route", "character": {"name": "Updated Aoi", "positive_prompt": "updated identity"}},
    )
    assert character_update.status_code == 200, character_update.text
    assert client.get(f"/api/v1/sequences/{sequence.id}/character").json() == {"name": "Updated Aoi", "positive_prompt": "updated identity"}
    sequence = service.get(sequence.id)

    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "window scene", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text
    assert planned.json()["base_revision"] == sequence.revision
    assert service.get(sequence.id).revision == sequence.revision

    proposal_id = planned.json()["proposal_id"]
    cancelled = client.post(f"/api/v1/sequences/{sequence.id}/storyboard/plans/{proposal_id}/cancel")
    assert cancelled.status_code == 200, cancelled.text
    assert cancelled.json()["status"] == "cancelled"
    assert service.get(sequence.id).revision == sequence.revision

    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "window scene", "scene_count": 1},
    )
    proposal_id = planned.json()["proposal_id"]
    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/{proposal_id}/apply",
        json={"expectedProposalChecksum": planned.json()["proposal_checksum"]},
    )
    assert applied.status_code == 200, applied.text
    assert applied.json()["sequence"]["id"] == sequence.id
    assert applied.json()["sequence"]["revision"] == sequence.revision + 1


def _storyboard_scope(suffix: str) -> ScopeContext:
    return ScopeContext(
        principal_id=f"prn_storyboard_{suffix}",
        session_id=f"ses_storyboard_{suffix}",
        workspace_id=f"wsp_storyboard_{suffix}",
        project_id=f"prj_storyboard_{suffix}",
        role=MembershipRole.OWNER,
    )


def _storyboard_auth_scope(request):
    return _storyboard_scope(request.headers.get("x-storyboard-scope", "a"))


def _plan_payload_without_route_metadata(response) -> tuple[dict, str]:
    payload = response.json()
    if isinstance(payload.get("proposal"), dict) and "proposal_id" not in payload:
        payload = payload["proposal"]
    checksum = payload.get("proposal_checksum") or payload.get("proposalChecksum")
    proposal = {
        key: value
        for key, value in payload.items()
        if key not in {"proposal_checksum", "proposalChecksum", "checksum"}
    }
    return proposal, checksum or storyboard_proposal_checksum(proposal)


def test_route_apply_requires_scoped_canonical_cache_and_checksum() -> None:
    service, sequence = _service()
    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=_storyboard_auth_scope,
            storyboard_planner=_FakeRoutePlanner(),
            character_component_store=_ScopedExistingCharacterComponentStore(),
        )
    )
    client = TestClient(app)
    scope_a = {"x-storyboard-scope": "a"}
    scope_b = {"x-storyboard-scope": "b"}
    plan_path = f"/api/v1/sequences/{sequence.id}/storyboard/plan"
    proposal_path = f"/api/v1/sequences/{sequence.id}/storyboard/plans/sbp_route"

    planned = client.post(plan_path, json={"direction": "window scene", "scene_count": 1}, headers=scope_a)
    assert planned.status_code == 201, planned.text
    canonical, checksum = _plan_payload_without_route_metadata(planned)
    assert canonical["proposal_id"] == "sbp_route"

    foreign_get = client.get(proposal_path, headers=scope_b)
    assert foreign_get.status_code == 404, foreign_get.text
    foreign_apply = client.post(
        proposal_path + "/apply",
        json={"proposal": canonical, "expectedProposalChecksum": checksum},
        headers=scope_b,
    )
    assert foreign_apply.status_code == 404, foreign_apply.text

    missing_checksum = client.post(proposal_path + "/apply", headers=scope_a)
    assert missing_checksum.status_code == 409, missing_checksum.text
    assert missing_checksum.json()["detail"]["code"] == "storyboard_proposal_checksum_required"

    tampered = copy.deepcopy(canonical)
    tampered["direction"] = "tampered after review"
    tampered_apply = client.post(
        proposal_path + "/apply",
        json={"proposal": tampered, "expectedProposalChecksum": checksum},
        headers=scope_a,
    )
    assert tampered_apply.status_code == 409, tampered_apply.text
    assert service.get(sequence.id).revision == sequence.revision

    checksum_mismatch = client.post(
        proposal_path + "/apply",
        json={"expectedProposalChecksum": "0" * 64},
        headers=scope_a,
    )
    assert checksum_mismatch.status_code == 409, checksum_mismatch.text
    assert service.get(sequence.id).revision == sequence.revision

    applied = client.post(
        proposal_path + "/apply",
        json={
            "expectedProposalChecksum": checksum,
            "operation_idempotency_key": "storyboard-route-apply-01",
        },
        headers=scope_a,
    )
    assert applied.status_code == 200, applied.text
    assert applied.json()["sequence"]["revision"] == sequence.revision + 1

    planned_again = client.post(plan_path, json={"direction": "second scene", "scene_count": 1}, headers=scope_a)
    assert planned_again.status_code == 201, planned_again.text
    canonical_again, checksum_again = _plan_payload_without_route_metadata(planned_again)
    cancelled = client.post(proposal_path + "/cancel", headers=scope_a)
    assert cancelled.status_code == 200, cancelled.text
    missing_cache = client.post(
        proposal_path + "/apply",
        json={"proposal": canonical_again, "expectedProposalChecksum": checksum_again},
        headers=scope_a,
    )
    assert missing_cache.status_code == 404, missing_cache.text


def test_route_apply_accepts_scene_review_edits_but_keeps_canonical_fence() -> None:
    service, sequence = _service()
    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=_storyboard_auth_scope,
            storyboard_planner=_FakeRoutePlanner(),
            character_component_store=_ScopedExistingCharacterComponentStore(),
        )
    )
    client = TestClient(app)
    scope = {"x-storyboard-scope": "review"}
    plan_path = f"/api/v1/sequences/{sequence.id}/storyboard/plan"
    planned = client.post(plan_path, json={"direction": "window scene", "scene_count": 1}, headers=scope)
    assert planned.status_code == 201, planned.text
    reviewed, checksum = _plan_payload_without_route_metadata(planned)
    reviewed["scenes"][0]["title"] = "Human reviewed title"
    reviewed["scenes"][0]["negative_delta"] = ["watermark"]
    apply = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/sbp_route/apply",
        json={"proposal": reviewed, "expectedProposalChecksum": checksum},
        headers=scope,
    )
    assert apply.status_code == 200, apply.text
    assert apply.json()["proposal_checksum"] == checksum
    assert apply.json()["applied_proposal_checksum"] != checksum
    assert apply.json()["sequence"]["items"][0]["title"] == "Human reviewed title"

    # A later Assistant replan must retain the field that the human changed
    # during review, while still accepting fresh planner output for the other
    # typed scene fields.
    replanned = client.post(plan_path, json={"direction": "second pass", "scene_count": 1}, headers=scope)
    assert replanned.status_code == 201, replanned.text
    _, replan_checksum = _plan_payload_without_route_metadata(replanned)
    reapplied = client.post(
        f"{plan_path.rsplit('/plan', 1)[0]}/plans/sbp_route/apply",
        json={"expectedProposalChecksum": replan_checksum},
        headers=scope,
    )
    assert reapplied.status_code == 200, reapplied.text
    assert reapplied.json()["sequence"]["items"][0]["title"] == "Human reviewed title"


class _FakeVariationProgramStore:
    async def get_preview(self, _scope, preview_id):
        return {"preview_id": preview_id, "combinations": ({"combination_id": "vcom_route_01"},)}

    async def get_combination(self, _scope, _preview_id, combination_id):
        return {
            "combination_id": combination_id,
            "compiled_plan_json": {
                "program_revision_id": "vprg_route_01",
                "program_checksum": "p" * 64,
                "prompt_schema_revision_id": "vsch_route_01",
                "prompt_schema_checksum": "s" * 64,
                "image_model_selection_id": "ims_storyboard_planner",
                "shared_context": {"character": {"name": "Aoi"}, "shared_revisions": {"character": "cmpr_route_01"}},
                "frames": [
                    {"frame_id": "route_f1", "frame_index": 0, "common_positive_atoms": ["step one"]},
                    {"frame_id": "route_f2", "frame_index": 1, "common_positive_atoms": ["step two"]},
                ],
            },
        }


def test_variation_projection_route_reads_server_saved_plan_from_main_state() -> None:
    service, _sequence = _service()
    app = FastAPI()
    app.state.studio = SimpleNamespace(variation_program_store=_FakeVariationProgramStore())
    app.include_router(create_sequence_router(service))
    client = TestClient(app)
    response = client.post(
        "/api/v1/variation-program-previews/vpre_route_01/project-sequence",
        json={"combinationId": "vcom_route_01", "title": "Projected", "operationIdempotencyKey": "variation-route-01"},
    )
    assert response.status_code == 201, response.text
    assert response.json()["frame_count"] == 2
    assert response.json()["sequence"]["character"] == {"name": "Aoi"}
    assert [item["visual_prompt"] for item in response.json()["sequence"]["items"]] == ["step one", "step two"]


def test_route_fails_closed_when_main_state_assistant_store_is_unavailable() -> None:
    class StoreUnavailable:
        pass

    service, sequence = _service()
    app = FastAPI()
    app.state.studio = SimpleNamespace(llm_store=StoreUnavailable())
    app.include_router(create_sequence_router(service))
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "scene", "scene_count": 1},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "assistant_provider_unavailable"


class _FakeStoryboardPromptStore:
    def __init__(self, proposal: StoryboardPlannerProposal) -> None:
        self.requests = []
        self.process_calls = []
        provider_row = SimpleNamespace(
            provider_id="llp_storyboard_selected",
            model_id="model_storyboard_selected",
            public_provider_id="storyboard-selected",
            public_model_id="storyboard-model",
            provider_kind="local_openai",
            local_only=True,
            status="available",
            enabled=True,
            default=True,
        )
        self.providers = SimpleNamespace(capabilities=lambda: (provider_row,))
        self.session_factory = None
        structured = proposal.model_dump(mode="json")
        revision = SimpleNamespace(
            revision_id="prv_storyboard_lineage_01",
            draft_id="pdr_storyboard_lineage_01",
            revision=3,
            output=SimpleNamespace(structured_content=structured),
            canonical_checksum="b" * 64,
            input_checksum="a" * 64,
        )
        self.revision = revision
        self.draft = SimpleNamespace(
            draft_id="pdr_storyboard_lineage_01",
            job_id="pgj_storyboard_lineage_01",
            current_revision_id=revision.revision_id,
            input_checksum="a" * 64,
            revisions=(revision,),
        )
        self.completed = SimpleNamespace(
            job_id="pgj_storyboard_lineage_01",
            draft_id=self.draft.draft_id,
            status="succeeded",
            request_digest="a" * 64,
        )

    async def create_job(self, _scope, request):
        self.requests.append(request)
        return SimpleNamespace(job_id=self.completed.job_id, draft_id=None, status="queued")

    async def process_job(self, _scope, job_id, *, worker_id):
        self.process_calls.append((job_id, worker_id))
        return self.completed

    async def get_draft(self, _scope, draft_id):
        assert draft_id == self.draft.draft_id
        return self.draft


@pytest.mark.asyncio
async def test_prompt_store_storyboard_provider_pins_lineage_selection_and_full_digest(monkeypatch) -> None:
    proposal = _proposal("seq_prompt_store", 7, count=2, proposal_id="sbp_prompt_store")
    store = _FakeStoryboardPromptStore(proposal)
    provider = PromptStoreStoryboardProvider(store, scope=_storyboard_scope("prompt"))
    monkeypatch.setenv("GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER", "llp_wrong_default")
    monkeypatch.setenv("GENERATION_STUDIO_ASSISTANT_LLM_MODEL", "model_wrong_default")
    request = StoryboardPlannerRequest.model_validate(
        {
            "storyboard_id": proposal.storyboard_id,
            "base_revision": proposal.base_revision,
            "direction": "  normalized direction  ",
            "scene_count": proposal.requested_scene_count,
            "context": {
                "characterName": "Aoi",
                "basePositive": "Aoi, blue hair",
                "identityComponentRefs": [
                    {
                        "componentId": "cmp_aoi",
                        "componentRevisionId": "cmpr_aoi_1",
                        "checksum": "c" * 64,
                    }
                ],
            },
            "image_model_selection_id": "ims_storyboard_01",
            "provider_id": "llp_storyboard_selected",
            "model_id": "model_storyboard_selected",
            "operation_idempotency_key": "storyboard-operation-01",
        }
    )

    result = await provider.plan_scenes(request)
    captured = store.requests[-1]
    assert captured.provider_id == "llp_storyboard_selected"
    assert captured.model_id == "model_storyboard_selected"
    assert captured.idempotency_key.startswith("storyboard-plan-")
    prompt_payload = json.loads(captured.request.split("\n", 1)[1])
    assert prompt_payload["contract_version"] == STORYBOARD_PLANNER_CONTRACT_VERSION
    assert prompt_payload["storyboard_id"] == proposal.storyboard_id
    assert prompt_payload["base_revision"] == proposal.base_revision
    assert prompt_payload["direction"] == "normalized direction"
    assert prompt_payload["scene_count"] == proposal.requested_scene_count
    assert prompt_payload["image_model_selection_id"] == "ims_storyboard_01"
    assert prompt_payload["provider_id"] == "llp_storyboard_selected"
    assert prompt_payload["model_id"] == "model_storyboard_selected"
    assert prompt_payload["context"]["character_name"] == "Aoi"
    assert prompt_payload["context"]["identity_component_refs"][0]["component_revision_id"] == "cmpr_aoi_1"

    digest_payload = {
        "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "storyboard_id": request.storyboard_id,
        "base_revision": request.base_revision,
        "direction": request.direction,
        "requested_scene_count": request.scene_count,
        "context": request.context.model_dump(mode="json"),
        "image_model_selection_id": request.image_model_selection_id,
        "provider_id": "llp_storyboard_selected",
        "model_id": "model_storyboard_selected",
        "operation_idempotency_key": request.operation_idempotency_key,
    }
    expected_key = "storyboard-plan-" + hashlib.sha256(
        json.dumps(digest_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:48]
    assert captured.idempotency_key == expected_key

    source = result["source"]
    assert source["provider_id"] == "llp_storyboard_selected"
    assert source["model_id"] == "model_storyboard_selected"
    assert source["prompt_generation_job_id"] == "pgj_storyboard_lineage_01"
    assert source["prompt_draft_id"] == "pdr_storyboard_lineage_01"
    assert source["prompt_revision_id"] == "prv_storyboard_lineage_01"
    assert source["prompt_input_checksum"] == "a" * 64
    assert source["prompt_revision_checksum"] == "b" * 64
    assert source["prompt_revision_number"] == 3
    assert source["assistant_artifact_id"] == "pdr_storyboard_lineage_01"
    assert source["assistant_revision_id"] == "prv_storyboard_lineage_01"
    assert source["assistant_revision_checksum"] == "b" * 64
    assert source["operation_idempotency_key"] == "storyboard-operation-01"

    monkeypatch.delenv("GENERATION_STUDIO_ASSISTANT_LLM_PROVIDER")
    monkeypatch.delenv("GENERATION_STUDIO_ASSISTANT_LLM_MODEL")
    incomplete_selection = request.model_copy(update={"provider_id": "llp_storyboard_selected", "model_id": None})
    with pytest.raises(StoryboardPlannerError):
        await provider.plan_scenes(incomplete_selection)
    assert len(store.requests) == 1


def test_route_wires_app_prompt_store_and_keeps_sequence_read_only_during_plan() -> None:
    service, sequence = _service()
    proposal = _proposal(sequence.id, sequence.revision, proposal_id="sbp_prompt_store_route")
    store = _FakeStoryboardPromptStore(proposal)
    app = FastAPI()
    app.state.studio = SimpleNamespace(llm_store=store)
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=_storyboard_auth_scope,
            character_component_store=_ScopedExistingCharacterComponentStore(),
        )
    )
    client = TestClient(app)
    response = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={
            "direction": "route PromptStore smoke",
            "scene_count": 1,
            "provider_id": "storyboard-selected",
            "model_id": "storyboard-model",
            "operation_idempotency_key": "storyboard-route-operation-01",
        },
        headers={"x-storyboard-scope": "route"},
    )
    assert response.status_code == 201, response.text
    payload = response.json()
    source = payload["source"]
    assert source["provider_id"] == "llp_storyboard_selected"
    assert source["model_id"] == "model_storyboard_selected"
    assert source["prompt_generation_job_id"] == "pgj_storyboard_lineage_01"
    assert source["prompt_draft_id"] == "pdr_storyboard_lineage_01"
    assert source["prompt_revision_id"] == "prv_storyboard_lineage_01"
    assert source["assistant_artifact_id"] == "pdr_storyboard_lineage_01"
    assert source["assistant_revision_id"] == "prv_storyboard_lineage_01"
    assert source["assistant_revision_checksum"] == "b" * 64
    assert source["operation_idempotency_key"] == "storyboard-route-operation-01"
    assert len(store.requests) == 1
    captured = store.requests[0]
    assert captured.provider_id == "llp_storyboard_selected"
    assert captured.model_id == "model_storyboard_selected"
    captured_prompt = json.loads(captured.request.split("\n", 1)[1])
    assert captured_prompt["provider_id"] == "storyboard-selected"
    assert captured_prompt["model_id"] == "storyboard-model"
    assert captured_prompt["direction"] == "route PromptStore smoke"
    digest_payload = {
        "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
        "storyboard_id": sequence.id,
        "base_revision": sequence.revision,
        "direction": "route PromptStore smoke",
        "requested_scene_count": 1,
        "context": planner_context_from_sequence(sequence).model_dump(mode="json"),
        "image_model_selection_id": "ims_storyboard_planner",
        "provider_id": "llp_storyboard_selected",
        "model_id": "model_storyboard_selected",
        "operation_idempotency_key": "storyboard-route-operation-01",
    }
    expected_key = "storyboard-plan-" + hashlib.sha256(
        json.dumps(digest_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:48]
    assert captured.idempotency_key == expected_key
    assert service.get(sequence.id).revision == sequence.revision


@pytest.mark.asyncio
async def test_storyboard_egress_approval_is_explicit_and_forwarded():
    proposal = _proposal('seq_prompt_egress', 1, count=1, proposal_id='sbp_prompt_egress')
    store = _FakeStoryboardPromptStore(proposal)
    provider = PromptStoreStoryboardProvider(store, scope=_storyboard_scope('egress'))
    request = StoryboardPlannerRequest(storyboard_id=proposal.storyboard_id, base_revision=1,
        direction='story', scene_count=1, provider_id='llp_storyboard_selected',
        model_id='model_storyboard_selected')
    await provider.plan_scenes(request)
    assert store.requests[-1].external_egress_approved is False
    await provider.plan_scenes(request.model_copy(update={'external_egress_approved': True}))
    assert store.requests[-1].external_egress_approved is True
    assert store.requests[-1].idempotency_key != store.requests[-2].idempotency_key


@pytest.mark.asyncio
async def test_storyboard_provider_normalizes_server_identity_and_scalar_scene_fields():
    proposal = _proposal('seq_prompt_normalize', 1, count=1, proposal_id='sbp_fixture')
    store = _FakeStoryboardPromptStore(proposal)
    data = proposal.model_dump(mode='json')
    data.pop('proposal_id')
    data.pop('requested_scene_count')
    data['scenes'][0]['negative_delta'] = 'blurry'
    data['scenes'][0]['clothing_reinforcement'] = [{'region': 'legs', 'tag': 'stockings'}]
    store.revision.output.structured_content = data
    provider = PromptStoreStoryboardProvider(store, scope=_storyboard_scope('normalize'))
    request = StoryboardPlannerRequest(storyboard_id=proposal.storyboard_id, base_revision=1,
        direction='story', scene_count=1, provider_id='llp_storyboard_selected', model_id='model_storyboard_selected')
    result = await provider.plan_scenes(request)
    assert result['proposal_id'].startswith('sbp_')
    assert result['requested_scene_count'] == 1
    assert result['scenes'][0]['negative_delta'] == ['blurry']
    assert result['scenes'][0]['clothing_reinforcement'] == [{'region': 'legs', 'tags': ['stockings']}]


@pytest.mark.asyncio
async def test_story_planner_uses_bounded_longer_grok_budget():
    proposal = _proposal('seq_prompt_timeout', 1, count=1, proposal_id='sbp_timeout')
    store = _FakeStoryboardPromptStore(proposal)
    store.providers = SimpleNamespace(capabilities=lambda: (SimpleNamespace(
        provider_id='grok_build_cli', model_id='grok_build_cli_default',
        public_provider_id='llp_grok_build_cli', public_model_id='lmd_grok_build_cli_default',
        provider_kind='cli', enabled=True),))
    provider = PromptStoreStoryboardProvider(store, scope=_storyboard_scope('timeout'))
    request = StoryboardPlannerRequest(storyboard_id=proposal.storyboard_id, base_revision=1,
        direction='story', scene_count=1, provider_id='llp_grok_build_cli',
        model_id='lmd_grok_build_cli_default', external_egress_approved=True)
    await provider.plan_scenes(request)
    assert store.requests[-1].timeout_ms == 300000
    assert provider.wait_seconds > 300


@pytest.mark.asyncio
async def test_story_provider_normalizes_character_context_only_with_selected_material_refs():
    proposal = _proposal('seq_context_normalize', 1, count=1, proposal_id='sbp_context_fixture')
    store = _FakeStoryboardPromptStore(proposal)
    data = proposal.model_dump(mode='json')
    data.pop('context')
    roles = ('location', 'character', 'outfit', 'emotion')
    materials = {role: {'candidate_id': 'vpc_'+role+'_fixture', 'component_revision_id': 'vpcr_'+role+'_fixture', 'label': role, 'revision': 1} for role in roles}
    data['character_context'] = {'label': 'traveler', 'positive_prompt': 'adult traveler', 'baseline_emotion_label': 'curious',
        'invariant_outfit_label': 'coat', 'location_label': 'location',
        'candidate_id': materials['character']['candidate_id'], 'component_revision_id': materials['character']['component_revision_id'],
        'revision': 1, 'identity_component_refs': [dict(role=role, **materials[role]) for role in roles]}
    data['character_resolution'] = {'status': 'missing', 'candidates': [], 'character_proposal': {'positive_prompt': 'invented'}}
    store.revision.output.structured_content = data
    provider = PromptStoreStoryboardProvider(store, scope=_storyboard_scope('context'))
    request = StoryboardPlannerRequest(storyboard_id=proposal.storyboard_id, base_revision=1,
        direction='story', scene_count=1, provider_id='llp_storyboard_selected', model_id='model_storyboard_selected',
        material_selection=materials)
    result = await provider.plan_scenes(request)
    typed = StoryboardPlannerProposal.model_validate(result)
    assert typed.context.character_name == 'traveler'
    assert typed.context.baseline_emotion == 'curious'
    assert typed.context.identity_component_refs == ()
    assert typed.character_resolution is None
    data['character_context']['identity_component_refs'][0]['candidate_id'] = 'vpc_foreign_fixture'
    with pytest.raises(StoryboardPlannerValidationError):
        await provider.plan_scenes(request)


@pytest.mark.asyncio
async def test_planning_recovery_reuses_scoped_completed_job_without_resubmission():
    proposal = _proposal('seq_recovery_story', 1, count=1, proposal_id='sbp_recovery')
    store = _FakeStoryboardPromptStore(proposal)
    scope = _storyboard_scope('recovery')
    request = StoryboardPlannerRequest(storyboard_id=proposal.storyboard_id, base_revision=1,
        direction='story', scene_count=1, provider_id='llp_storyboard_selected', model_id='model_storyboard_selected',
        operation_idempotency_key='planning-recovery-01')
    await PromptStoreStoryboardProvider(store, scope=scope).plan_scenes(request)
    stored_request = store.requests[-1]
    async def get_job(_scope, job_id):
        assert _scope == scope and job_id == store.completed.job_id
        return SimpleNamespace(job_id=job_id, status='succeeded', draft_id=store.draft.draft_id,
            request_digest='a'*64, request=stored_request)
    store.get_job = get_job
    recovered = await PromptStoreStoryboardProvider(store, scope=scope, recovery_job_id=store.completed.job_id).plan_scenes(
        request.model_copy(update={'base_revision': 2}))
    assert len(store.requests) == 1
    assert recovered['base_revision'] == 2
    assert recovered['story_text'] == proposal.story_text
    with pytest.raises(StoryboardPlannerValidationError):
        await PromptStoreStoryboardProvider(store, scope=scope, recovery_job_id=store.completed.job_id).plan_scenes(
            request.model_copy(update={'base_revision': 2, 'direction': 'different'}))


@pytest.mark.asyncio
async def test_durable_planning_handoff_reuses_job_and_preserves_wait_for_other_callers(monkeypatch):
    from datetime import datetime, timedelta, timezone
    from generation_studio.storyboard_planner import StoryboardPlanningPending

    proposal = _proposal('seq_handoff_fixture', 1, count=1, proposal_id='sbp_handoff_fixture')
    store = _FakeStoryboardPromptStore(proposal)
    store.session_factory = object()
    scope = _storyboard_scope('handoff')
    request = StoryboardPlannerRequest(storyboard_id=proposal.storyboard_id, base_revision=1,
        direction='synthetic story', scene_count=1, provider_id='llp_storyboard_selected',
        model_id='model_storyboard_selected', operation_idempotency_key='handoff-fixture')
    deadline = datetime.now(timezone.utc) + timedelta(seconds=5400)
    state = {'deadline': deadline}
    async def save_job(job_id):
        state['job_id'] = job_id
    async def get_job(actual_scope, job_id):
        assert actual_scope == scope and job_id == store.completed.job_id
        return SimpleNamespace(job_id=job_id, status=store.completed.status,
            draft_id=store.completed.draft_id, request=store.requests[0], request_digest='a'*64)
    store.get_job = get_job
    store.completed.status = 'queued'
    async def no_sleep(_seconds):
        raise AssertionError('durable handoff must not sleep')
    import asyncio
    original_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, 'sleep', no_sleep)
    provider = PromptStoreStoryboardProvider(store, scope=scope, on_job_created=save_job, overall_deadline=deadline)
    with pytest.raises(StoryboardPlanningPending):
        await provider.plan_scenes(request)
    assert state == {'deadline': deadline, 'job_id': store.completed.job_id}
    provider.recovery_job_id = state['job_id']
    with pytest.raises(StoryboardPlanningPending):
        await provider.plan_scenes(request)
    assert len(store.requests) == 1 and state['deadline'] == deadline
    store.completed.status = 'succeeded'
    result = await provider.plan_scenes(request)
    assert result['proposal_id'] == proposal.proposal_id and len(store.requests) == 1

    sleeps = []
    async def complete_after_sleep(seconds):
        sleeps.append(seconds)
        store.completed.status = 'succeeded'
        await original_sleep(0)
    monkeypatch.setattr(asyncio, 'sleep', complete_after_sleep)
    store.completed.status = 'queued'
    ordinary = PromptStoreStoryboardProvider(store, scope=scope, recovery_job_id=state['job_id'])
    result = await ordinary.plan_scenes(request)
    assert sleeps == [ordinary.poll_seconds] and result['proposal_id'] == proposal.proposal_id
    assert len(store.requests) == 1


@pytest.mark.asyncio
async def test_planning_wait_yields_without_cancelling_and_keeps_terminal_cancel():
    from datetime import datetime, timedelta, timezone
    from generation_studio.storyboard_planner import StoryboardPlanningPending, StoryboardPlannerError

    class Store:
        def __init__(self):
            self.job = SimpleNamespace(job_id="pgj_pending_fixture", status="queued")
            self.cancelled = 0

        async def get_job(self, _scope, _job_id):
            return self.job

        async def cancel_job(self, _scope, _job_id):
            self.cancelled += 1

    store = Store()
    provider = PromptStoreStoryboardProvider(store, scope=_storyboard_scope("wait"), wait_seconds=0.001, poll_seconds=0.001)
    with pytest.raises(StoryboardPlanningPending) as pending:
        await provider._wait(store.job)
    assert pending.value.job_id == store.job.job_id and store.cancelled == 0
    store.job.status = "cancelled"
    with pytest.raises(StoryboardPlannerError):
        await provider._wait(store.job)
    assert store.cancelled == 0
    store.job.status = "running"
    provider.overall_deadline = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(StoryboardPlannerError):
        await provider._wait(store.job)
    assert store.cancelled == 1


@pytest.mark.asyncio
async def test_recovery_accepts_matching_echoed_request_selections_without_resending():
    proposal = _proposal('seq_echo_recovery', 1, count=1, proposal_id='sbp_echo')
    store = _FakeStoryboardPromptStore(proposal)
    scope = _storyboard_scope('echo')
    materials = {role: {'candidate_id': 'vpc_'+role, 'component_revision_id': 'vpcr_'+role,
                        'label': role, 'revision': 1} for role in ('location', 'character', 'outfit', 'emotion')}
    request = StoryboardPlannerRequest(storyboard_id=proposal.storyboard_id, base_revision=1,
        direction='story', scene_count=1, provider_id='llp_storyboard_selected', model_id='model_storyboard_selected',
        image_model_selection_id='ims_echo', material_selection=materials,
        context={'base_positive': 'same character', 'invariant_outfit': 'same coat'},
        operation_idempotency_key='planning-echo-recovery')
    data = proposal.model_dump(mode='json')
    data['scene_count'] = data.pop('requested_scene_count')
    data['story_text'] = 'A complete story.'
    data['material_selection'] = request.material_selection.model_dump(mode='json')
    data['image_model_selection_id'] = request.image_model_selection_id
    store.revision.output.structured_content = data
    await PromptStoreStoryboardProvider(store, scope=scope).plan_scenes(request)
    stored_request = store.requests[-1]
    async def get_job(actual_scope, job_id):
        assert actual_scope == scope and job_id == store.completed.job_id
        return SimpleNamespace(job_id=job_id, status='succeeded', draft_id=store.draft.draft_id,
            request_digest='a'*64, request=stored_request)
    store.get_job = get_job
    provider = PromptStoreStoryboardProvider(store, scope=scope, recovery_job_id=store.completed.job_id)
    result = await provider.plan_scenes(request.model_copy(update={'base_revision': 2}))
    typed = StoryboardPlannerProposal.model_validate(result)
    assert typed.story_text == data['story_text'] and typed.scenes[0].description == data['scenes'][0]['description']
    assert typed.context.base_positive == 'same character' and typed.context.invariant_outfit == 'same coat'
    assert typed.source.prompt_revision_id == store.revision.revision_id
    assert len(store.requests) == len(store.process_calls) == 1
    data['image_model_selection_id'] = 'ims_other'
    with pytest.raises(StoryboardPlannerValidationError):
        await provider.plan_scenes(request.model_copy(update={'base_revision': 2}))
    data['image_model_selection_id'] = request.image_model_selection_id
    data['material_selection']['outfit']['candidate_id'] = 'vpc_other'
    with pytest.raises(StoryboardPlannerValidationError):
        await provider.plan_scenes(request.model_copy(update={'base_revision': 2}))
    data['material_selection'] = request.material_selection.model_dump(mode='json')
    data['scene_count'] = 2
    with pytest.raises(StoryboardPlannerValidationError):
        validate_storyboard_planner_proposal(await provider.plan_scenes(request.model_copy(update={'base_revision': 2})), scene_count=1)


def test_planner_context_from_material_selection_protects_character_id_and_namespace():
    from generation_studio.storyboard_planner import (
        StoryboardPlanner,
        planner_context_from_character,
        planner_context_from_material_selection,
    )
    from generation_studio.sequence import SequenceItem, SequenceSnapshot

    # 1. PromptLibrary vpc component candidate: character_id must remain None, label in character_name
    materials = {
        "character": {
            "candidate_id": "vpc_char_test",
            "component_revision_id": "vpcr_char_test",
            "label": "Test Hero",
            "revision": 1,
        },
        "location": {"candidate_id": "vpc_loc", "component_revision_id": "vpcr_loc", "label": "Ruins"},
        "outfit": {"candidate_id": "vpc_out", "component_revision_id": "vpcr_out", "label": "Armor"},
        "emotion": {"candidate_id": "vpc_emo", "component_revision_id": "vpcr_emo", "label": "Calm"},
    }
    ctx = planner_context_from_material_selection(materials)
    assert ctx is not None
    assert ctx.character_id is None, "PromptLibrary vpc must not be fabricated as CharacterCatalog character_id"
    assert ctx.character_name == "Test Hero"
    assert ctx.base_positive is None
    assert ctx.base_negative is None
    assert len(ctx.identity_component_refs) == 1
    ref = ctx.identity_component_refs[0]
    assert ref.component_id == "vpc_char_test"
    assert ref.component_revision_id == "vpcr_char_test"
    assert ref.label == "Test Hero"
    assert ref.role == "character"

    # 2. None material selection returns None
    assert planner_context_from_material_selection(None) is None

    # 3. No character role in selection returns None
    assert planner_context_from_material_selection({"location": materials["location"]}) is None

    # 4. Existing typed CharacterCatalog context remains supported via its original API
    catalog_char = {
        "character_id": "chr_typed_catalog_hero",
        "name": "Catalog Hero",
        "positive_prompt": "catalog appearance",
        "prompt_component_refs": [
            {
                "component_id": "vpc_catalog_char",
                "component_revision_id": "vpcr_catalog_char",
                "role": "character",
            }
        ],
    }
    ctx_catalog = planner_context_from_character(catalog_char)
    assert ctx_catalog.character_id == "chr_typed_catalog_hero"
    assert ctx_catalog.character_name == "Catalog Hero"
    assert ctx_catalog.base_positive == "catalog appearance"
    assert len(ctx_catalog.identity_component_refs) == 1
    assert ctx_catalog.identity_component_refs[0].component_id == "vpc_catalog_char"

    # 5. Generic request with no explicit context keeps existing sequence context even with material_selection
    sequence = SequenceSnapshot(
        id="seq_generic_test",
        revision=1,
        image_model_selection_id="ims_local",
        items=(SequenceItem(item_id="sqi_1", ordinal=1, title="title"),),
        character_id="chr_sequence_hero",
        character={
            "name": "Sequence Hero",
            "positive_prompt": "sequence heroic look",
        },
    )
    planner = StoryboardPlanner()
    req_generic = planner.request_for_sequence(
        sequence,
        direction="a generic journey",
        scene_count=1,
        material_selection=materials,
    )
    assert req_generic.context is not None
    assert req_generic.context.character_id == "chr_sequence_hero"
    assert req_generic.context.character_name == "Sequence Hero"
    assert req_generic.context.base_positive == "sequence heroic look"

    # 6. Explicit metadata context overrides sequence context for fixed-character operation
    explicit_ctx = planner_context_from_material_selection(materials)
    req_fixed = planner.request_for_sequence(
        sequence,
        direction="a fixed journey",
        scene_count=1,
        context=explicit_ctx,
        material_selection=materials,
    )
    assert req_fixed.context is not None
    assert req_fixed.context.character_id is None
    assert req_fixed.context.character_name == "Test Hero"
    assert req_fixed.context.base_positive is None
    assert len(req_fixed.context.identity_component_refs) == 1
    assert req_fixed.context.identity_component_refs[0].component_id == "vpc_char_test"


def _pose_materials(*, party_size: int = 2, template: str = "two adults embracing") -> dict[str, dict[str, object]]:
    return {
        "location": {"candidate_id": "vpc_loc", "component_revision_id": "vpcr_loc", "label": "room", "revision": 1},
        "character": {"candidate_id": "vpc_char", "component_revision_id": "vpcr_char", "label": "hero", "revision": 1},
        "outfit": {"candidate_id": "vpc_out", "component_revision_id": "vpcr_out", "label": "coat", "revision": 1},
        "emotion": {"candidate_id": "vpc_emo", "component_revision_id": "vpcr_emo", "label": "calm", "revision": 1},
        "pose": {
            "candidate_id": "vpc_pose",
            "component_revision_id": "vpcr_pose",
            "label": "embrace",
            "revision": 1,
            "party_size": party_size,
            "template": template,
        },
    }


def test_planner_prompt_includes_pose_identity_and_template_not_character_body() -> None:
    request = StoryboardPlannerRequest(
        storyboard_id="seq_pose_prompt",
        base_revision=1,
        direction="a quiet story",
        scene_count=2,
        material_selection=_pose_materials(),
    )
    text = PromptStoreStoryboardProvider._prompt(request)
    assert "vpc_pose" in text
    assert "two adults embracing" in text
    assert "party_size" in text
    assert "uses_drawn_pose" in text
    assert "never mark every scene true" not in text
    assert "fewer than all" not in text
    assert "at least one" not in text
    assert '"template"' not in text.split('"character"')[1].split('"pose"')[0]


def test_drawn_pose_flags_allow_all_true_partial_and_all_false() -> None:
    materials = _pose_materials()
    dumped = _proposal("seq_pose_flags", 1, count=2).model_dump(mode="python")
    dumped["scenes"][0]["uses_drawn_pose"] = True
    dumped["scenes"][1]["uses_drawn_pose"] = True
    typed = validate_storyboard_planner_proposal(dumped, material_selection=materials)
    assert all(scene.uses_drawn_pose is True for scene in typed.scenes)
    dumped["scenes"][0]["uses_drawn_pose"] = False
    dumped["scenes"][1]["uses_drawn_pose"] = False
    typed = validate_storyboard_planner_proposal(dumped, material_selection=materials)
    assert all(scene.uses_drawn_pose is False for scene in typed.scenes)
    dumped["scenes"][0]["uses_drawn_pose"] = True
    dumped["scenes"][1]["uses_drawn_pose"] = False
    typed = validate_storyboard_planner_proposal(dumped, material_selection=materials)
    assert typed.scenes[0].uses_drawn_pose is True
    assert typed.scenes[1].uses_drawn_pose is False


def test_single_scene_with_pose_allows_false_uses_drawn_pose() -> None:
    materials = _pose_materials()
    dumped = _proposal("seq_pose_single", 1, count=1).model_dump(mode="python")
    typed = validate_storyboard_planner_proposal(dumped, material_selection=materials)
    assert typed.scenes[0].uses_drawn_pose is None
    dumped["scenes"][0]["uses_drawn_pose"] = False
    typed = validate_storyboard_planner_proposal(dumped, material_selection=materials)
    assert typed.scenes[0].uses_drawn_pose is False
    dumped["scenes"][0]["uses_drawn_pose"] = True
    typed = validate_storyboard_planner_proposal(dumped, material_selection=materials)
    assert typed.scenes[0].uses_drawn_pose is True


def test_legacy_selection_without_pose_rejects_all_true_flags() -> None:
    materials = {
        "location": {"candidate_id": "vpc_loc", "label": "room"},
        "character": {"candidate_id": "vpc_char", "label": "hero"},
        "outfit": {"candidate_id": "vpc_out", "label": "coat"},
        "emotion": {"candidate_id": "vpc_emo", "label": "calm"},
    }
    dumped = _proposal("seq_pose_legacy", 1, count=2).model_dump(mode="python")
    dumped["scenes"][0]["uses_drawn_pose"] = True
    dumped["scenes"][1]["uses_drawn_pose"] = True
    with pytest.raises(StoryboardPlannerValidationError, match="requires a selected pose"):
        validate_storyboard_planner_proposal(dumped, material_selection=materials)
    dumped = _proposal("seq_pose_legacy", 1, count=2).model_dump(mode="python")
    typed = validate_storyboard_planner_proposal(dumped, material_selection=materials)
    assert all(scene.uses_drawn_pose is None for scene in typed.scenes)


def _positive_request(proposal: StoryboardPlannerProposal) -> StoryboardPlannerRequest:
    return StoryboardPlannerRequest(
        storyboard_id=proposal.storyboard_id,
        base_revision=proposal.base_revision,
        direction="story",
        scene_count=proposal.requested_scene_count,
        provider_id="llp_storyboard_selected",
        model_id="model_storyboard_selected",
    )


@pytest.mark.asyncio
async def test_storyboard_positive_with_think_and_fence_parses_as_proposal() -> None:
    proposal = _proposal("seq_think_fence", 1, count=1, proposal_id="sbp_think_fence")
    body = json.dumps(proposal.model_dump(mode="json"), ensure_ascii=False)
    store = _FakeStoryboardPromptStore(proposal)
    store.revision.output = SimpleNamespace(
        structured_content=None,
        positive=f"<THINK>\ninternal notes\nacross lines\n</think>\n```json\n{body}\n```\n",
    )
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("think-fence")
    ).plan_scenes(_positive_request(proposal))
    assert result["proposal_id"] == "sbp_think_fence"
    assert result["requested_scene_count"] == 1
    assert result["scenes"][0]["title"] == "Planned 1"
    assert result["scenes"][0]["description"] == "Dynamic scene 1"


@pytest.mark.asyncio
async def test_storyboard_positive_with_unclosed_think_parses_as_proposal() -> None:
    proposal = _proposal("seq_unclosed_think", 1, count=1, proposal_id="sbp_unclosed_think")
    body = json.dumps(proposal.model_dump(mode="json"), ensure_ascii=False)
    store = _FakeStoryboardPromptStore(proposal)
    store.revision.output = SimpleNamespace(
        structured_content=None,
        positive=f"<think>\nnotes without a close\n```json\n{body}\n```\n",
    )
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("unclosed-think")
    ).plan_scenes(_positive_request(proposal))
    assert result["proposal_id"] == "sbp_unclosed_think"
    assert result["scenes"][0]["title"] == "Planned 1"


@pytest.mark.asyncio
async def test_storyboard_positive_plain_json_still_parses() -> None:
    proposal = _proposal("seq_plain_json", 1, count=1, proposal_id="sbp_plain_json")
    store = _FakeStoryboardPromptStore(proposal)
    store.revision.output = SimpleNamespace(
        structured_content=None,
        positive=json.dumps(proposal.model_dump(mode="json"), ensure_ascii=False),
    )
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("plain-json")
    ).plan_scenes(_positive_request(proposal))
    assert result["proposal_id"] == "sbp_plain_json"


@pytest.mark.asyncio
async def test_storyboard_structured_content_positive_without_scenes_parses() -> None:
    proposal = _proposal("seq_sc_positive", 1, count=1, proposal_id="sbp_sc_positive")
    body = json.dumps(proposal.model_dump(mode="json"), ensure_ascii=False)
    store = _FakeStoryboardPromptStore(proposal)
    store.revision.output = SimpleNamespace(
        structured_content={"positive": f"<think>\nnotes\n</think>\n```json\n{body}\n```\n"},
        positive="not a storyboard object",
    )
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("sc-positive")
    ).plan_scenes(_positive_request(proposal))
    assert result["proposal_id"] == "sbp_sc_positive"
    assert result["scenes"][0]["title"] == "Planned 1"


@pytest.mark.asyncio
async def test_storyboard_malformed_positive_is_validation_error() -> None:
    proposal = _proposal("seq_bad_positive", 1, count=1, proposal_id="sbp_bad_positive")
    store = _FakeStoryboardPromptStore(proposal)
    store.revision.output = SimpleNamespace(
        structured_content=None,
        positive="<think>no object here</think>\nnot a storyboard",
    )
    with pytest.raises(StoryboardPlannerValidationError) as caught:
        await PromptStoreStoryboardProvider(
            store, scope=_storyboard_scope("bad-positive")
        ).plan_scenes(_positive_request(proposal))
    assert caught.value.code == "invalid_storyboard_proposal"


class _FakeSceneRepairPromptStore:
    def __init__(self, proposal: StoryboardPlannerProposal) -> None:
        self.requests = []
        self.jobs: dict[str, SimpleNamespace] = {}
        self.drafts: dict[str, SimpleNamespace] = {}
        self.repair_scene_count = 0
        self._seq = 0
        provider_row = SimpleNamespace(
            provider_id="llp_storyboard_selected",
            model_id="model_storyboard_selected",
            public_provider_id="storyboard-selected",
            public_model_id="storyboard-model",
            provider_kind="local_openai",
            local_only=True,
            status="available",
            enabled=True,
            default=True,
        )
        self.providers = SimpleNamespace(capabilities=lambda: (provider_row,))
        self.session_factory = None
        self.proposal = proposal

    def _positive_for(self, request) -> str:
        key = str(getattr(request, "idempotency_key", "") or "")
        if key.endswith("-scene-repair") and self.repair_scene_count:
            payload = self.proposal.model_dump(mode="json")
            payload["scenes"] = payload["scenes"][: self.repair_scene_count]
            payload["requested_scene_count"] = self.repair_scene_count
            payload["material_digest"] = "ab" * 32
            return json.dumps(payload, ensure_ascii=False)
        return json.dumps(
            {
                "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
                "storyboard_id": self.proposal.storyboard_id,
                "base_revision": self.proposal.base_revision,
                "requested_scene_count": self.proposal.requested_scene_count,
                "direction": "story",
                "story_text": "outline",
                "scenes": [],
            },
            ensure_ascii=False,
        )

    def succeed(self, job: SimpleNamespace) -> SimpleNamespace:
        draft_id = str(job.job_id).replace("pgj_", "pdr_", 1)
        revision = SimpleNamespace(
            revision_id=str(job.job_id).replace("pgj_", "prv_", 1),
            draft_id=draft_id,
            revision=1,
            output=SimpleNamespace(structured_content=None, positive=self._positive_for(job.request)),
            canonical_checksum="b" * 64,
            input_checksum="a" * 64,
        )
        self.drafts[draft_id] = SimpleNamespace(
            draft_id=draft_id,
            job_id=job.job_id,
            current_revision_id=revision.revision_id,
            input_checksum="a" * 64,
            revisions=(revision,),
        )
        job.status = "succeeded"
        job.draft_id = draft_id
        job.request_digest = "a" * 64
        return job

    async def create_job(self, _scope, request):
        self._seq += 1
        job = SimpleNamespace(
            job_id=f"pgj_scene_repair_{self._seq}",
            draft_id=None,
            status="queued",
            request=request,
            request_digest="a" * 64,
        )
        self.jobs[job.job_id] = job
        self.requests.append(request)
        return job

    async def process_job(self, _scope, job_id, *, worker_id):
        del worker_id
        return self.succeed(self.jobs[job_id])

    async def get_job(self, _scope, job_id):
        return self.jobs[job_id]

    async def get_draft(self, _scope, draft_id):
        return self.drafts[draft_id]


def test_scene_collection_prose_and_objects_stay_applicable() -> None:
    from generation_studio.storyboard_planner import (
        StoryboardSceneProposal,
        _clothing_array,
        _string_array,
    )

    scene = {
        "ordinal": 1,
        "title": "夜の導入",
        "description": "成人の二人が寝室で向き合う。",
        "pose_action": "向き合う",
        "uses_drawn_pose": True,
        "clothing_reinforcement": "薄い布が肩からずれている",
        "negative_delta": "ぼやけた手を避ける",
        "constraints": {"party_size": 2, "camera_stability": "固定"},
    }
    scene["negative_delta"] = _string_array(scene["negative_delta"])
    scene["constraints"] = _string_array(scene["constraints"])
    scene["clothing_reinforcement"] = _clothing_array(scene["clothing_reinforcement"])
    parsed = StoryboardSceneProposal.model_validate(scene)
    assert parsed.uses_drawn_pose is True
    assert parsed.clothing_reinforcement[0].region == "outfit"
    assert parsed.clothing_reinforcement[0].tags == ("薄い布が肩からずれている",)
    # 追記2 Option 3: 人数・castはserver側 scene_selection が所有し、LLM constraintsからは除く。
    assert not any("party_size" in entry for entry in parsed.constraints)
    assert "camera_stability: 固定" in parsed.constraints
    assert parsed.negative_delta == ("ぼやけた手を避ける",)


def test_reserved_party_and_cast_keys_are_stripped_from_scene_collections() -> None:
    from generation_studio.storyboard_planner import _strip_reserved_scene_fields

    scene = {
        "party_size": 2,
        "cast": ["c1", "c2"],
        "character_count": 2,
        "constraints": ["party_size: 2", "cast: c1, c2", "Character_Count=2", "固定カメラ"],
        "negative_delta": ["party_size: 3", "ぼやけた手"],
        "dynamic_tags": ["party size: 2", "寝室"],
    }
    cleaned = _strip_reserved_scene_fields(scene)
    assert "party_size" not in cleaned and "cast" not in cleaned and "character_count" not in cleaned
    assert cleaned["constraints"] == ["固定カメラ"]
    assert cleaned["negative_delta"] == ["ぼやけた手"]
    assert cleaned["dynamic_tags"] == ["寝室"]


@pytest.mark.asyncio
async def test_empty_scenes_queue_one_repair_job_and_reject_second_repair():
    from datetime import datetime, timedelta, timezone
    from generation_studio.storyboard_planner import StoryboardPlanningPending

    proposal = _proposal("seq_scene_repair", 1, count=3, proposal_id="sbp_scene_repair")
    store = _FakeSceneRepairPromptStore(proposal)
    scope = _storyboard_scope("scene-repair")
    materials = {
        "location": {"candidate_id": "vpc_loc", "component_revision_id": "vpcr_loc", "label": "room"},
        "character": {"candidate_id": "vpc_char", "component_revision_id": "vpcr_char", "label": "hero"},
        "outfit": {"candidate_id": "vpc_out", "component_revision_id": "vpcr_out", "label": "coat"},
        "emotion": {"candidate_id": "vpc_emo", "component_revision_id": "vpcr_emo", "label": "calm"},
    }
    request = StoryboardPlannerRequest(
        storyboard_id=proposal.storyboard_id,
        base_revision=1,
        direction="story",
        scene_count=3,
        provider_id="llp_storyboard_selected",
        model_id="model_storyboard_selected",
        material_selection=materials,
        operation_idempotency_key="scene-repair-01",
    )
    saved: dict[str, str] = {}

    async def save_job(job_id: str) -> None:
        saved["job_id"] = job_id

    deadline = datetime.now(timezone.utc) + timedelta(seconds=5400)
    provider = PromptStoreStoryboardProvider(
        store, scope=scope, on_job_created=save_job, overall_deadline=deadline
    )
    with pytest.raises(StoryboardPlanningPending) as pending:
        await provider.plan_scenes(request)
    assert len(store.requests) == 2
    original_request, repair_request = store.requests
    assert original_request.idempotency_key.startswith("storyboard-plan-")
    assert repair_request.idempotency_key == original_request.idempotency_key + "-scene-repair"
    assert "空配列は不可" in repair_request.request
    assert "notes や suggestions にシーンを逃がさない" in repair_request.request
    assert "storyboard_id=" + proposal.storyboard_id in repair_request.request
    assert pending.value.job_id == saved["job_id"] == "pgj_scene_repair_2"
    assert store.jobs[pending.value.job_id].status == "queued"

    store.repair_scene_count = 3
    store.succeed(store.jobs[pending.value.job_id])
    recovered = await PromptStoreStoryboardProvider(
        store, scope=scope, recovery_job_id=pending.value.job_id
    ).plan_scenes(request)
    assert len(recovered["scenes"]) == 3
    assert "material_digest" not in recovered
    assert len(store.requests) == 2

    store.repair_scene_count = 0
    store.succeed(store.jobs[pending.value.job_id])
    with pytest.raises(StoryboardPlannerValidationError):
        await PromptStoreStoryboardProvider(
            store, scope=scope, recovery_job_id=pending.value.job_id
        ).plan_scenes(request)
    assert len(store.requests) == 2



@pytest.mark.asyncio
async def test_camel_case_scene_collections_survive_provider_normalization() -> None:
    proposal = _proposal("seq_camel_collections", 1, count=1, proposal_id="sbp_camel_collections")
    dumped = proposal.model_dump(mode="json")
    scene = dumped["scenes"][0]
    for key in ("negative_delta", "constraints", "clothing_reinforcement"):
        scene.pop(key, None)
    scene["negativeDelta"] = ["blurry hands"]
    scene["sceneConstraints"] = ["keep night lighting"]
    scene["clothingReinforcement"] = [{"region": "top", "tags": ["white blouse"]}]
    store = _FakeStoryboardPromptStore(proposal)
    store.revision.output = SimpleNamespace(structured_content=None, positive=json.dumps(dumped, ensure_ascii=False))
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("camel-collections")
    ).plan_scenes(_positive_request(proposal))
    normalized = result["scenes"][0]
    assert normalized["negative_delta"] == ["blurry hands"]
    assert normalized["constraints"] == ["keep night lighting"]
    assert normalized["clothing_reinforcement"] == [{"region": "top", "tags": ["white blouse"]}]
    for alias in ("negativeDelta", "sceneConstraints", "clothingReinforcement"):
        assert alias not in normalized
    # 別名だけを返す他の綴りも同じ正規キーへ寄せる。
    scene.pop("negativeDelta")
    scene.pop("clothingReinforcement")
    scene["negativeConstraints"] = ["extra fingers"]
    scene["outfitReinforcement"] = [{"region": "outfit", "tags": ["school uniform"]}]
    store.revision.output = SimpleNamespace(structured_content=None, positive=json.dumps(dumped, ensure_ascii=False))
    result = await PromptStoreStoryboardProvider(
        store, scope=_storyboard_scope("camel-collections-2")
    ).plan_scenes(_positive_request(proposal))
    normalized = result["scenes"][0]
    assert normalized["negative_delta"] == ["extra fingers"]
    assert normalized["clothing_reinforcement"] == [{"region": "outfit", "tags": ["school uniform"]}]
