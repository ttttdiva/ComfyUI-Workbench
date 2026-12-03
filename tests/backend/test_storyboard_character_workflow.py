"""Focused synthetic contract tests for automatic Character planning.

These tests exercise only the typed Storyboard planner and the in-memory
Sequence aggregate.  The catalog/provider seams below are deliberately small
fakes: no PostgreSQL, external LLM, ComfyUI, browser, or GPU is involved.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.sequence import InMemorySequenceStore, SequenceConflict, SequenceService
from generation_studio.storyboard_planner import (
    STORYBOARD_PLANNER_CONTRACT_VERSION,
    StoryboardCharacterCandidate,
    StoryboardCharacterProposal,
    StoryboardCharacterResolution,
    StoryboardPlanner,
    StoryboardPlannerProposal,
    StoryboardPlannerRequest,
    StoryboardPlannerUnavailable,
    StoryboardReusableCharacterContext,
    apply_storyboard_proposal_to_service,
    planner_context_from_character,
    planner_context_from_sequence,
)
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore

from apps.api.sequence_routes import create_sequence_router


def _scope(suffix: str = "character") -> ScopeContext:
    return ScopeContext(
        principal_id=f"prn_storyboard_{suffix}",
        session_id=f"ses_storyboard_{suffix}",
        workspace_id=f"wsp_storyboard_{suffix}",
        project_id=f"prj_storyboard_{suffix}",
        role=MembershipRole.OWNER,
    )


def _service(*, sequence_id: str = "seq_character_workflow") -> tuple[SequenceService, object]:
    service = SequenceService(store=InMemorySequenceStore())
    sequence = service.create(
        {
            "id": sequence_id,
            "image_model_selection_id": "ims_storyboard_character",
            "character_id": "char_aoi",
            "character": {
                "name": "Aoi",
                "positive_prompt": "Aoi, blue hair",
                "negative_prompt": "text",
                "prompt_component_refs": [
                    {
                        "component_id": "cmp_aoi",
                        "component_revision_id": "cmpr_aoi_1",
                        "checksum": "a" * 64,
                    }
                ],
            },
            "items": [
                {
                    "item_id": "sqi_character_scene_1",
                    "title": "Original",
                    "description": "Original scene",
                    "visual_prompt": "original scene",
                }
            ],
        }
    )
    return service, sequence


def _candidate(
    character_id: str,
    name: str,
    *,
    canonical_tag: str | None = None,
    aliases: tuple[str, ...] = (),
    component_id: str = "cmp_aoi",
    component_revision_id: str = "cmpr_aoi_1",
) -> StoryboardCharacterCandidate:
    return StoryboardCharacterCandidate.model_validate(
        {
            "character_id": character_id,
            "name": name,
            "canonical_tag": canonical_tag or name.casefold().replace(" ", "_"),
            "aliases": aliases,
            "identity_component_refs": [
                {
                    "component_id": component_id,
                    "component_revision_id": component_revision_id,
                    "checksum": "b" * 64,
                    "role": "character",
                }
            ],
        }
    )


def _seed_saved_component(scope: ScopeContext, *, namespace: str) -> tuple[InMemoryPromptProgramStore, dict]:
    store = InMemoryPromptProgramStore()
    row = asyncio.run(
        store.create_component(
            scope,
            {
                "component_kind": "selectable",
                "role_id": "character",
                "namespace_path": namespace,
                "label": "Saved Aoi",
                "template_source": "saved_aoi",
                "default_category": "positive",
                "positive_segments": [
                    {
                        "segment_key": "default",
                        "category": "positive",
                        "template_source": "saved_aoi",
                    }
                ],
                "metadata": {"kind": "character"},
            },
            idempotency_key=f"seed-{namespace.replace('/', '-')}",
        )
    )
    return store, row


def _component_ref(row: dict) -> dict[str, str]:
    latest = row["latest_revision"]
    return {
        "component_id": row["component_id"],
        "component_revision_id": row["latest_revision_id"],
        "checksum": latest["checksum"],
    }


def _proposal(
    sequence: object,
    *,
    proposal_id: str = "sbp_character_workflow",
    context: StoryboardReusableCharacterContext | dict | None = None,
    resolution: StoryboardCharacterResolution | dict | None = None,
    character_proposal: StoryboardCharacterProposal | dict | None = None,
) -> StoryboardPlannerProposal:
    sequence_id = str(sequence.id)
    revision = int(sequence.revision)
    return StoryboardPlannerProposal.model_validate(
        {
            "proposal_id": proposal_id,
            "contract_version": STORYBOARD_PLANNER_CONTRACT_VERSION,
            "storyboard_id": sequence_id,
            "base_revision": revision,
            "requested_scene_count": 1,
            "direction": "quiet character scene",
            "context": context or {
                "character_id": "char_aoi",
                "character_name": "Aoi",
                "base_positive": "Aoi, blue hair",
                "base_negative": "text",
                "identity_component_refs": [
                    {
                        "component_id": "cmp_aoi",
                        "component_revision_id": "cmpr_aoi_1",
                        "checksum": "a" * 64,
                    }
                ],
            },
            "character_resolution": resolution,
            "character_proposal": character_proposal,
            "scenes": [
                {
                    "ordinal": 1,
                    "title": "Window",
                    "description": "The character looks toward a quiet window.",
                    "dynamic_tags": ["standing", "window"],
                    "pose_action": "looking outside",
                    "expression": "calm",
                    "composition_camera": "medium shot",
                    "environment_background": "studio",
                    "negative_delta": ["watermark"],
                    "placement": "center",
                }
            ],
        }
    )


def test_same_scope_reuse_keeps_character_id_and_identity_component_pins() -> None:
    """A saved Character is projected as reusable identity, not flattened scene text."""

    _service_instance, sequence = _service()
    context = planner_context_from_sequence(sequence)
    assert context.character_id == "char_aoi"
    assert context.character_name == "Aoi"
    assert context.identity_component_refs[0].component_id == "cmp_aoi"
    assert context.identity_component_refs[0].component_revision_id == "cmpr_aoi_1"

    # A context projected from a catalog row retains the same opaque identity
    # pin when the planner is called again in the same scope.
    projected = planner_context_from_character(
        {
            "character_id": "char_aoi",
            "name": "Aoi",
            "positive_prompt": "Aoi, blue hair",
            "prompt_component_refs": [
                {"component_id": "cmp_aoi", "component_revision_id": "cmpr_aoi_1"}
            ],
        }
    )
    assert projected.character_id == context.character_id
    assert projected.identity_component_refs[0].component_id == context.identity_component_refs[0].component_id
    assert projected.identity_component_refs[0].component_revision_id == context.identity_component_refs[0].component_revision_id


def test_missing_proposed_character_is_only_persisted_by_explicit_apply() -> None:
    service, sequence = _service()
    proposed = StoryboardCharacterProposal(
        name="New heroine",
        aliases=("new heroine",),
        canonical_tag="new_heroine",
        positive_prompt="new heroine, silver hair, blue coat",
        negative_prompt="text, watermark",
        global_style="clean anime illustration",
    )
    proposal = _proposal(
        sequence,
        resolution=StoryboardCharacterResolution(
            status="missing",
            query="New heroine",
            proposed_character=proposed,
            reason="No current-scope catalog match",
        ),
        character_proposal=proposed,
    )

    # Planning/proposal validation is review-only; the Sequence is unchanged
    # until Apply receives the explicit character update.
    assert service.get(sequence.id).character_id == "char_aoi"
    applied = apply_storyboard_proposal_to_service(
        service,
        sequence.id,
        proposal,
        revision=sequence.revision,
        character_update={
            "character_id": "char_new_heroine",
            "character": {
                "name": proposed.name,
                "canonical_tag": proposed.canonical_tag,
                "positive_prompt": proposed.positive_prompt,
                "negative_prompt": proposed.negative_prompt,
                "global_style": proposed.global_style,
            },
        },
    )
    assert applied.character_id == "char_new_heroine"
    assert applied.character["positive_prompt"] == "new heroine, silver hair, blue coat"
    assert applied.items[0].visual_prompt == "standing, window, looking outside, calm, medium shot, studio"
    assert "silver hair" not in applied.items[0].visual_prompt


def test_missing_character_apply_creates_one_component_and_replays_without_duplicate_create() -> None:
    service, sequence = _service(sequence_id="seq_character_missing_route")
    # This route starts from an empty reusable Character context; otherwise
    # the existing sequence identity is intentionally treated as an explicit
    # selection and the catalog lookup would resolve that old Character.
    sequence = sequence.model_copy(update={"character_id": None, "character": {}}, deep=True)
    service.save(sequence)
    proposed = StoryboardCharacterProposal(
        name="Brand new heroine",
        canonical_tag="brand_new_heroine",
        positive_prompt="brand new heroine, silver hair, blue coat",
        negative_prompt="text, watermark",
    )

    class Catalog:
        async def list_characters(self, _scope: ScopeContext, **_kwargs):
            return {"items": []}

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(
                sequence,
                context=context,
                resolution=StoryboardCharacterResolution(
                    status="missing",
                    query="Brand new heroine",
                    proposed_character=proposed,
                ),
                character_proposal=proposed,
            )

    def auth(request):
        return _scope(request.headers.get("x-scope", "missing"))

    components = InMemoryPromptProgramStore()
    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
            character_component_store=components,
        )
    )
    client = TestClient(app)
    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        headers={"x-scope": "missing"},
        json={"characterQuery": "Brand new heroine", "direction": "a new scene", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text
    checksum = planned.json()["proposal_checksum"]
    apply_path = f"/api/v1/sequences/{sequence.id}/storyboard/plans/sbp_character_workflow/apply"
    first = client.post(
        apply_path,
        headers={"x-scope": "missing"},
        json={"expectedProposalChecksum": checksum, "operation_idempotency_key": "missing-character-apply-01"},
    )
    assert first.status_code == 200, first.text
    first_ref = first.json()["sequence"]["character"]["prompt_component_refs"][0]
    assert first_ref["component_id"].startswith("vpc_")
    component_rows = asyncio.run(
        components.list_components(
            _scope("missing"),
            role_id="character",
            namespace_prefix="storyboard-character",
            include_revisions=True,
        )
    )
    assert len(component_rows) == 1
    assert component_rows[0]["component_id"] == first_ref["component_id"]

    replay = client.post(
        apply_path,
        headers={"x-scope": "missing"},
        json={"expectedProposalChecksum": checksum, "operation_idempotency_key": "missing-character-apply-01"},
    )
    assert replay.status_code == 200, replay.text
    assert replay.json()["sequence"] == first.json()["sequence"]
    replay_rows = asyncio.run(
        components.list_components(
            _scope("missing"),
            role_id="character",
            namespace_prefix="storyboard-character",
            include_revisions=True,
        )
    )
    assert len(replay_rows) == 1
    assert replay_rows[0]["component_id"] == first_ref["component_id"]


def test_missing_proposed_identity_apply_drops_old_manual_name_positive_and_refs() -> None:
    service, sequence = _service(sequence_id="seq_character_missing_old_manual")
    sequence = sequence.model_copy(update={"character_id": None, "character": {}}, deep=True)
    service.save(sequence)
    proposed = StoryboardCharacterProposal(
        name="New proposed heroine",
        canonical_tag="new_proposed_heroine",
        positive_prompt="new proposed heroine, green coat",
        negative_prompt="text, watermark",
    )

    class Catalog:
        async def list_characters(self, _scope: ScopeContext, **_kwargs):
            return {"items": [], "total": 0}

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(
                sequence,
                context=context,
                resolution=StoryboardCharacterResolution(
                    status="missing",
                    query="New proposed heroine",
                    proposed_character=proposed,
                ),
                character_proposal=proposed,
            )

    def auth(_request):
        return _scope("missing-old-manual")

    components = InMemoryPromptProgramStore()
    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
            character_component_store=components,
        )
    )
    client = TestClient(app)
    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"characterQuery": "New proposed heroine", "direction": "new identity", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text

    # Simulate a stale manual identity becoming the current Sequence snapshot
    # between review and Apply without changing the proposal's CAS revision.
    old_manual = sequence.model_copy(
        update={
            "character_id": "char_old_manual",
            "character": {
                "name": "Old manual heroine",
                "positive_prompt": "old manual identity",
                "prompt_component_refs": [
                    {
                        "component_id": "cmp_old_manual",
                        "component_revision_id": "cmpr_old_manual_1",
                        "checksum": "e" * 64,
                    }
                ],
            },
        },
        deep=True,
    )
    service.save(old_manual)

    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/{planned.json()['proposal_id']}/apply",
        json={
            "expectedProposalChecksum": planned.json()["proposal_checksum"],
            "operation_idempotency_key": "missing-old-manual-apply-01",
        },
    )
    assert applied.status_code == 200, applied.text
    character = applied.json()["sequence"]["character"]
    assert applied.json()["sequence"]["character_id"] is None
    assert character["character_name"] == "New proposed heroine"
    assert character["base_positive"] == "new proposed heroine, green coat"
    assert "Old manual heroine" not in str(character)
    assert "old manual identity" not in str(character)
    assert "cmp_old_manual" not in str(character)


def test_ambiguity_is_explicit_and_foreign_explicit_id_cannot_be_selected() -> None:
    local_one = _candidate("char_aoi", "Aoi")
    local_two = _candidate(
        "char_aoi_alt",
        "Aoi",
        component_id="cmp_aoi_alt",
        component_revision_id="cmpr_aoi_alt_1",
    )
    ambiguous = StoryboardCharacterResolution(
        status="ambiguous",
        query="Aoi",
        candidates=(local_one, local_two),
        reason="Two current-scope candidates match",
    )
    assert ambiguous.status == "ambiguous"
    assert {item.character_id for item in ambiguous.candidates} == {"char_aoi", "char_aoi_alt"}
    with pytest.raises(ValueError, match="at least two"):
        StoryboardCharacterResolution(status="ambiguous", query="Aoi", candidates=(local_one,))

    service, sequence = _service()

    class Catalog:
        async def get_character(self, scope: ScopeContext, character_id: str):
            assert scope.workspace_id == "wsp_storyboard_scope"
            assert character_id == "char_foreign"
            # A server-side catalog lookup that cannot resolve this ID must
            # fail closed; the planner is never given a foreign opaque ID.

        async def list_characters(self, _scope: ScopeContext, **_kwargs):
            return {"items": [local_one.model_dump(mode="json"), local_two.model_dump(mode="json")]}

    class Planner:
        def __init__(self):
            self.calls = []

        def plan(self, sequence, *, direction, scene_count, context, **kwargs):
            self.calls.append(kwargs)
            return _proposal(sequence, context=context)

    def auth(request):
        return _scope(request.headers.get("x-scope", "scope"))

    planner = Planner()
    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=planner,
            character_catalog_store=Catalog(),
        )
    )
    client = TestClient(app)
    foreign = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        headers={"x-scope": "scope"},
        json={"characterId": "char_foreign", "direction": "reuse Aoi", "scene_count": 1},
    )
    assert foreign.status_code == 422
    assert "scope" in foreign.json()["detail"]["message"].lower()
    assert planner.calls == []

    # The ambiguous natural-language branch has no existing explicit
    # Sequence identity; otherwise the saved identity intentionally wins.
    sequence = sequence.model_copy(update={"character_id": None, "character": {}}, deep=True)
    service.save(sequence)
    ambiguous = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        headers={"x-scope": "scope"},
        json={"characterQuery": "Aoi", "direction": "reuse Aoi", "scene_count": 1},
    )
    assert ambiguous.status_code == 409
    assert ambiguous.json()["detail"]["code"] == "character_ambiguous"
    assert {item["character_id"] for item in ambiguous.json()["detail"]["candidates"]} == {
        "char_aoi",
        "char_aoi_alt",
    }


def test_explicit_selection_wins_over_natural_language_query_and_provider_candidate_order() -> None:
    _service_instance, sequence = _service()
    captured: list[StoryboardPlannerRequest] = []

    def provider(request: StoryboardPlannerRequest) -> dict:
        captured.append(request)
        return _proposal(
            sequence,
            context={
                "character_id": request.explicit_character_id,
                "character_name": "Explicit Aoi",
                "base_positive": "Explicit Aoi identity",
            }
        ).model_dump(mode="json")

    planner = StoryboardPlanner(provider=provider)
    explicit = _candidate("char_explicit", "Explicit Aoi", component_id="cmp_explicit", component_revision_id="cmpr_explicit_1")
    inferred = _candidate("char_inferred", "Aoi", component_id="cmp_inferred", component_revision_id="cmpr_inferred_1")
    proposal = planner.plan(
        sequence,
        direction="reuse the selected character",
        scene_count=1,
        character_query="Aoi from the catalog",
        character_candidates=(inferred, explicit),
        explicit_character_id="char_explicit",
    )
    assert captured[0].explicit_character_id == "char_explicit"
    assert captured[0].character_query == "Aoi from the catalog"
    assert [item.character_id for item in captured[0].character_candidates] == ["char_inferred", "char_explicit"]
    assert proposal.context.character_id == "char_explicit"


def test_route_explicit_selection_overrides_provider_character_resolution() -> None:
    service, sequence = _service(sequence_id="seq_character_explicit_route")
    selected = _candidate("char_explicit", "Explicit Aoi", component_id="cmp_explicit", component_revision_id="cmpr_explicit_1")

    class Catalog:
        async def get_character(self, _scope: ScopeContext, character_id: str):
            assert character_id == "char_explicit"
            return selected.model_dump(mode="json")

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            # Deliberately return a conflicting model choice.  The route must
            # retain the explicit UI selection after provider planning.
            return _proposal(
                sequence,
                context={"character_id": "char_provider", "character_name": "Provider choice"},
            )

    def auth(_request):
        return _scope("explicit")

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={
            "characterId": "char_explicit",
            "characterQuery": "Aoi",
            "direction": "reuse the selected Character",
            "scene_count": 1,
        },
    )
    assert response.status_code == 201, response.text
    proposal = response.json()
    assert proposal["character_resolution"]["status"] == "selected"
    assert proposal["character_resolution"]["character_id"] == "char_explicit"
    assert proposal["context"]["character_id"] == "char_explicit"


@pytest.mark.parametrize(
    ("query", "expected_character_id"),
    [
        ("Anna", "char_anna"),
        ('"Ann"', "char_ann"),
        ("remember", "char_remember"),
        ('"Rem"', "char_rem"),
        ("hatsune_miku", "char_miku"),
        ('"初音ミク"', "char_miku"),
    ],
)
def test_character_query_uses_token_boundaries_quotes_aliases_underscore_and_japanese(
    query: str, expected_character_id: str
) -> None:
    service, sequence = _service(sequence_id=f"seq_character_query_{expected_character_id}")
    sequence = sequence.model_copy(update={"character_id": None, "character": {}}, deep=True)
    service.save(sequence)
    candidates = (
        _candidate("char_ann", "Ann"),
        _candidate("char_anna", "Anna"),
        _candidate("char_rem", "Rem"),
        _candidate("char_remember", "remember"),
        _candidate("char_miku", "Miku", canonical_tag="hatsune_miku", aliases=("初音ミク", "Hatsune Miku")),
    )

    class Catalog:
        async def list_characters(self, _scope: ScopeContext, **_kwargs):
            return {"items": [candidate.model_dump(mode="json") for candidate in candidates], "total": len(candidates)}

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return _scope("query-boundary")

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"characterQuery": query, "direction": query, "scene_count": 1},
    )
    assert response.status_code == 201, response.text
    proposal = response.json()
    assert proposal["character_resolution"]["character_id"] == expected_character_id
    assert proposal["context"]["character_id"] == expected_character_id


def test_explicit_sequence_identity_keeps_existing_prompt_and_component_refs_when_catalog_name_differs() -> None:
    service, sequence = _service(sequence_id="seq_character_existing_material")
    scope = _scope("existing-material")
    components, component = _seed_saved_component(scope, namespace="saved/aoi-plan")
    sequence = sequence.model_copy(
        update={
            "character": {
                "name": "Aoi",
                "positive_prompt": "Aoi, blue hair",
                "prompt_component_refs": [_component_ref(component)],
            }
        },
        deep=True,
    )
    service.save(sequence)
    catalog_row = {
        "character_id": "char_aoi",
        "name": "Catalog display name",
        "canonical_tag": "catalog_display_tag",
        "works": [],
    }

    class Catalog:
        async def get_character(self, _scope: ScopeContext, character_id: str):
            assert character_id == "char_aoi"
            return catalog_row

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return scope

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
            character_component_store=components,
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "keep the saved Aoi identity", "scene_count": 1},
    )
    assert response.status_code == 201, response.text
    context = response.json()["context"]
    assert context["character_id"] == "char_aoi"
    assert context["character_name"] == "Aoi"
    assert context["base_positive"] == "Aoi, blue hair"
    assert context["identity_component_refs"][0]["component_id"] == component["component_id"]
    assert context["identity_component_refs"][0]["component_revision_id"] == component["latest_revision_id"]


def test_explicit_sequence_identity_apply_keeps_manual_prompt_and_refs() -> None:
    service, sequence = _service(sequence_id="seq_character_existing_material_apply")
    scope = _scope("existing-material-apply")
    components, component = _seed_saved_component(scope, namespace="saved/aoi-apply")
    sequence = sequence.model_copy(
        update={
            "character": {
                "name": "Aoi",
                "positive_prompt": "Aoi, blue hair",
                "prompt_component_refs": [_component_ref(component)],
            }
        },
        deep=True,
    )
    service.save(sequence)

    class Catalog:
        async def get_character(self, _scope: ScopeContext, character_id: str):
            assert character_id == "char_aoi"
            return {
                "character_id": "char_aoi",
                "name": "Catalog display name",
                "canonical_tag": "catalog_display_tag",
                "works": [],
            }

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return scope

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
            character_component_store=components,
        )
    )
    client = TestClient(app)
    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "keep the saved Aoi identity", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text
    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/{planned.json()['proposal_id']}/apply",
        json={
            "expectedProposalChecksum": planned.json()["proposal_checksum"],
            "operation_idempotency_key": "existing-material-apply-01",
        },
    )
    assert applied.status_code == 200, applied.text
    character = applied.json()["sequence"]["character"]
    assert applied.json()["sequence"]["character_id"] == "char_aoi"
    assert character["name"] == "Aoi"
    assert character["positive_prompt"] == "Aoi, blue hair"
    assert character["prompt_component_refs"][0]["component_id"] == component["component_id"]
    assert character["prompt_component_refs"][0]["component_revision_id"] == component["latest_revision_id"]


def test_refs_only_saved_identity_without_positive_is_not_replaced_by_catalog_candidate() -> None:
    service, sequence = _service(sequence_id="seq_character_refs_only")
    scope = _scope("refs-only")
    components, component = _seed_saved_component(scope, namespace="saved/refs-only")
    old_ref = _component_ref(component)
    newer = asyncio.run(components.append_component_revision(
        scope, component["component_id"], {"template_source": "updated character", "default_category": "positive"}
    ))
    assert newer["latest_revision_id"] != old_ref["component_revision_id"]
    sequence = sequence.model_copy(
        update={
            "character": {
                "name": "Saved Aoi",
                "prompt_component_refs": [
                    old_ref
                ],
            }
        },
        deep=True,
    )
    service.save(sequence)

    class Catalog:
        async def get_character(self, *_args, **_kwargs):
            raise AssertionError("refs-only saved identity must not query another catalog candidate")

        async def list_characters(self, *_args, **_kwargs):
            raise AssertionError("refs-only saved identity must not perform natural lookup")

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return scope

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
            character_component_store=components,
        )
    )
    client = TestClient(app)
    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "keep saved refs", "scene_count": 1},
    )
    assert planned.status_code == 201, planned.text
    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/{planned.json()['proposal_id']}/apply",
        json={"expectedProposalChecksum": planned.json()["proposal_checksum"]},
    )
    assert applied.status_code == 200, applied.text
    character = applied.json()["sequence"]["character"]
    assert applied.json()["sequence"]["character_id"] == "char_aoi"
    assert character["name"] == "Saved Aoi"
    assert "positive_prompt" not in character
    assert character["prompt_component_refs"][0]["component_id"] == component["component_id"]
    assert character["prompt_component_refs"][0]["component_revision_id"] == old_ref["component_revision_id"]

    other = asyncio.run(components.create_component(
        scope,
        {"component_kind": "selectable", "role_id": "character", "namespace_path": "saved/other",
         "label": "Other", "template_source": "other", "default_category": "positive"},
        idempotency_key="seed-saved-other",
    ))
    for revision_id in (other["latest_revision_id"], "vpcr_missing_revision"):
        current = service.get(sequence.id)
        wrong_ref = {**old_ref, "component_revision_id": revision_id}
        service.save(current.model_copy(update={"character": {"prompt_component_refs": [wrong_ref]}}, deep=True))
        rejected = client.post(
            f"/api/v1/sequences/{sequence.id}/storyboard/plan",
            json={"direction": "keep saved refs", "scene_count": 1},
        )
        assert rejected.status_code in (422, 503)


def test_catalog_candidate_retains_historical_component_revision() -> None:
    scope = _scope("catalog-old-pin")
    components, component = _seed_saved_component(scope, namespace="saved/catalog-old")
    old_ref = _component_ref(component)
    asyncio.run(components.append_component_revision(
        scope, component["component_id"], {"template_source": "new tag", "default_category": "positive"}
    ))
    candidate = _candidate("char_old_pin", "Oldpin", component_id=old_ref["component_id"],
                           component_revision_id=old_ref["component_revision_id"])
    # Preserve the actual checksum of the pinned immutable revision.
    candidate = StoryboardCharacterCandidate.model_validate({**candidate.model_dump(mode="json"), "identity_component_refs": [old_ref]})
    service, sequence = _service(sequence_id="seq_catalog_old_pin")
    service.save(sequence.model_copy(update={"character_id": None, "character": {}}, deep=True))

    class Catalog:
        async def list_characters(self, _scope, **_kwargs):
            return {"items": [candidate.model_dump(mode="json")], "total": 1}

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    app = FastAPI()
    app.include_router(create_sequence_router(service, auth_dependency=lambda _request: scope,
        storyboard_planner=Planner(), character_catalog_store=Catalog(), character_component_store=components))
    response = TestClient(app).post(f"/api/v1/sequences/{sequence.id}/storyboard/plan",
                                     json={"direction": "Oldpin", "scene_count": 1})
    assert response.status_code == 201, response.text
    assert response.json()["context"]["identity_component_refs"][0]["component_revision_id"] == old_ref["component_revision_id"]


def test_saved_component_refs_fail_closed_when_component_store_is_missing() -> None:
    service, sequence = _service(sequence_id="seq_character_missing_component_store")

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return _scope("missing-component-store")

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=None,
            character_component_store=None,
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "reuse the saved identity", "scene_count": 1},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "assistant_provider_unavailable"
    assert "cmp_aoi" not in response.text


def test_saved_component_ref_from_foreign_scope_is_rejected_without_leak() -> None:
    service, sequence = _service(sequence_id="seq_character_foreign_component")
    foreign_scope = _scope("foreign-component")
    current_scope = _scope("current-component")
    components, foreign_component = _seed_saved_component(
        foreign_scope,
        namespace="saved/foreign-component",
    )
    sequence = sequence.model_copy(
        update={
            "character": {
                "name": "Aoi",
                "positive_prompt": "Aoi, blue hair",
                "prompt_component_refs": [_component_ref(foreign_component)],
            }
        },
        deep=True,
    )
    service.save(sequence)

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return current_scope

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=None,
            character_component_store=components,
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "reuse the saved identity", "scene_count": 1},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "assistant_provider_unavailable"
    assert foreign_component["component_id"] not in response.text


def test_explicit_different_character_id_replaces_identity_material_on_apply() -> None:
    service, sequence = _service(sequence_id="seq_character_switch_apply")
    scope = _scope("switch-apply")
    components = InMemoryPromptProgramStore()
    component = asyncio.run(
        components.create_component(
            scope,
            {
                "component_kind": "selectable",
                "role_id": "character",
                "namespace_path": "seed/new-character",
                "label": "New catalog character",
                "template_source": "new_catalog_tag",
                "default_category": "positive",
                "positive_segments": [
                    {
                        "segment_key": "default",
                        "category": "positive",
                        "template_source": "new_catalog_tag",
                    }
                ],
                "metadata": {"kind": "character"},
            },
            idempotency_key="seed-switch-component-01",
        )
    )

    class Catalog:
        async def get_character(self, _scope: ScopeContext, character_id: str):
            assert character_id == "char_new"
            return {
                "character_id": "char_new",
                "name": "New catalog character",
                "canonical_tag": "new_catalog_tag",
                "identity_component_refs": [
                    {
                        "component_id": component["component_id"],
                        "component_revision_id": component["latest_revision_id"],
                        "checksum": component["latest_revision"]["checksum"],
                    }
                ],
                "works": [],
            }

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return scope

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
            character_component_store=components,
        )
    )
    client = TestClient(app)
    planned = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={
            "characterId": "char_new",
            "direction": "switch to the selected new character",
            "scene_count": 1,
        },
    )
    assert planned.status_code == 201, planned.text
    applied = client.post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plans/{planned.json()['proposal_id']}/apply",
        json={
            "expectedProposalChecksum": planned.json()["proposal_checksum"],
            "operation_idempotency_key": "different-character-apply-01",
        },
    )
    assert applied.status_code == 200, applied.text
    character = applied.json()["sequence"]["character"]
    assert applied.json()["sequence"]["character_id"] == "char_new"
    assert character["character_name"] == "New catalog character"
    assert character["base_positive"] == "new_catalog_tag"
    new_refs = character.get("prompt_component_refs") or character.get("identity_component_refs") or []
    assert new_refs[0]["component_id"] == component["component_id"]
    assert "Aoi, blue hair" not in str(character)
    assert "cmp_aoi" not in str(character)


def test_plain_character_name_still_uses_automatic_catalog_lookup() -> None:
    service, sequence = _service(sequence_id="seq_character_plain_lookup")
    sequence = sequence.model_copy(update={"character_id": None, "character": {}}, deep=True)
    service.save(sequence)
    candidate = _candidate("char_aoi", "Aoi", canonical_tag="aoi")

    class Catalog:
        async def list_characters(self, _scope: ScopeContext, **_kwargs):
            return {"items": [candidate.model_dump(mode="json")], "total": 1}

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return _scope("plain-lookup")

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "Aoi", "scene_count": 1},
    )
    assert response.status_code == 201, response.text
    proposal = response.json()
    assert proposal["character_resolution"]["status"] == "matched"
    assert proposal["character_resolution"]["character_id"] == "char_aoi"


def test_catalog_pagination_counts_raw_rows_including_invalid_dto() -> None:
    service, sequence = _service(sequence_id="seq_character_raw_pagination")
    service.save(sequence.model_copy(update={"character_id": None, "character": {}}, deep=True))
    first_page = [
        _candidate(f"char_other_{index}", f"Other {index}").model_dump(mode="json")
        for index in range(199)
    ] + [{"name": "invalid without id"}]
    target = _candidate("char_target", "Target Hero").model_dump(mode="json")
    offsets: list[int] = []

    class Catalog:
        async def list_characters(self, scope: ScopeContext, *, offset: int, **_kwargs):
            assert scope.workspace_id == _scope("raw-pages").workspace_id
            offsets.append(offset)
            rows = first_page + [target]
            return {"items": rows[offset : offset + 200], "total": len(rows)}

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=lambda _request: _scope("raw-pages"),
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "Target Hero", "scene_count": 1},
    )
    assert response.status_code == 201, response.text
    assert offsets == [0, 200]
    assert response.json()["character_resolution"]["character_id"] == "char_target"


def test_existing_sequence_character_id_is_authoritative_before_natural_query() -> None:
    service, sequence = _service(sequence_id="seq_character_existing_identity")
    scope = _scope("existing")
    components, component = _seed_saved_component(scope, namespace="saved/existing")
    sequence = sequence.model_copy(
        update={
            "character": {
                "name": "Aoi",
                "positive_prompt": "Aoi, blue hair",
                "prompt_component_refs": [_component_ref(component)],
            }
        },
        deep=True,
    )
    service.save(sequence)
    persisted = _candidate("char_aoi", "Aoi")

    class Catalog:
        async def get_character(self, _scope: ScopeContext, character_id: str):
            assert character_id == "char_aoi"
            return persisted.model_dump(mode="json")

        async def list_characters(self, *_args, **_kwargs):
            raise AssertionError("natural-language directory lookup must not replace persisted Sequence identity")

    class Planner:
        def plan(self, sequence, *, context, **_kwargs):
            return _proposal(sequence, context=context)

    def auth(_request):
        return scope

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=Catalog(),
            character_component_store=components,
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "reuse the existing Aoi", "scene_count": 1},
    )
    assert response.status_code == 201, response.text
    proposal = response.json()
    assert proposal["character_resolution"]["character_id"] == "char_aoi"
    assert proposal["context"]["character_id"] == "char_aoi"


def test_async_catalog_failure_is_retryable_and_does_not_expose_backend_detail() -> None:
    service, sequence = _service(sequence_id="seq_character_catalog_failure")
    sequence = sequence.model_copy(update={"character_id": None, "character": {}}, deep=True)
    service.save(sequence)

    class FailingCatalog:
        async def list_characters(self, _scope: ScopeContext, **_kwargs):
            raise RuntimeError("synthetic catalog database secret")

    class Planner:
        def plan(self, *_args, **_kwargs):
            raise AssertionError("planner must not run after catalog failure")

    def auth(_request):
        return _scope("catalog-failure")

    app = FastAPI()
    app.include_router(
        create_sequence_router(
            service,
            auth_dependency=auth,
            storyboard_planner=Planner(),
            character_catalog_store=FailingCatalog(),
        )
    )
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"characterQuery": "Aoi", "direction": "reuse Aoi", "scene_count": 1},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "assistant_provider_unavailable"
    assert "synthetic catalog database secret" not in response.text


def test_repeated_apply_replays_exact_character_winner_and_conflicts_on_body_change() -> None:
    service, sequence = _service()
    proposal = _proposal(sequence, proposal_id="sbp_character_idempotent")
    key = "storyboard-character-apply-01"
    first = apply_storyboard_proposal_to_service(
        service,
        sequence.id,
        proposal,
        revision=sequence.revision,
        operation_idempotency_key=key,
        character_update={
            "character_id": "char_aoi",
            "character": {"name": "Aoi", "positive_prompt": "winner"},
        },
    )
    replay = apply_storyboard_proposal_to_service(
        service,
        sequence.id,
        proposal,
        revision=first.revision,
        operation_idempotency_key=key,
        character_update={
            "character_id": "char_other",
            "character": {"name": "Should not win", "positive_prompt": "loser"},
        },
    )
    assert replay.model_dump(mode="json") == first.model_dump(mode="json")
    assert replay.character_id == "char_aoi"
    assert replay.character["positive_prompt"] == "winner"

    changed = _proposal(sequence, proposal_id="sbp_character_changed")
    with pytest.raises(SequenceConflict) as error:
        apply_storyboard_proposal_to_service(
            service,
            sequence.id,
            changed,
            revision=first.revision,
            operation_idempotency_key=key,
        )
    assert getattr(error.value, "code", None) == "idempotency_conflict"


def test_provider_failure_is_retryable_and_does_not_mutate_sequence() -> None:
    service, sequence = _service()

    class FailingProvider:
        def plan_scenes(self, _request: StoryboardPlannerRequest):
            error = StoryboardPlannerUnavailable("synthetic Assistant provider unavailable")
            error.code = "assistant_provider_unavailable"
            error.retryable = True
            raise error

    planner = StoryboardPlanner(provider=FailingProvider())
    before = service.get(sequence.id).model_dump(mode="json")
    with pytest.raises(StoryboardPlannerUnavailable, match="provider unavailable"):
        planner.plan(sequence, direction="make a scene", scene_count=1)
    assert service.get(sequence.id).model_dump(mode="json") == before

    app = FastAPI()
    app.include_router(create_sequence_router(service, storyboard_planner=FailingProvider()))
    response = TestClient(app).post(
        f"/api/v1/sequences/{sequence.id}/storyboard/plan",
        json={"direction": "make a scene", "scene_count": 1},
    )
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "assistant_provider_unavailable"


def test_manual_and_scene_paths_keep_character_material_outside_scene_delta() -> None:
    service, sequence = _service()
    manual_context = StoryboardReusableCharacterContext(
        character_id="char_manual",
        character_name="Manual character",
        base_positive="Manual prompt text",
        identity_component_refs=(),
    )
    planner = StoryboardPlanner(provider=lambda request: _proposal(sequence, context=request.context).model_dump(mode="json"))
    request = planner.request_for_sequence(
        sequence,
        direction="manual scene direction",
        scene_count=1,
        context=manual_context,
    )
    assert request.character_query is None
    assert request.character_candidates == ()
    assert request.explicit_character_id is None
    proposal = planner.plan(sequence, direction="manual scene direction", scene_count=1, context=manual_context)
    applied = apply_storyboard_proposal_to_service(service, sequence.id, proposal, revision=sequence.revision)
    assert applied.character["positive_prompt"] == "Aoi, blue hair"
    assert applied.items[0].visual_prompt == "standing, window, looking outside, calm, medium shot, studio"
    assert "Manual prompt text" not in applied.items[0].visual_prompt
