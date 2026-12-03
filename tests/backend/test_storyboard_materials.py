"""Storyboard 素材抽選の契約テスト。"""

from __future__ import annotations

import hashlib

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.storyboard_materials import (
    LEGACY_STORYBOARD_MATERIAL_ROLES,
    StoryboardMaterialRef,
    StoryboardMaterialResolutionError,
    StoryboardMaterialRole,
    StoryboardMaterialSelection,
    StoryboardMaterialUnavailable,
    _candidate_refs,
    choose_storyboard_material,
    draw_storyboard_materials,
    planner_material_selection_payload,
)
from generation_studio.variation_program import _deterministic_rank

from apps.api.storyboard_material_routes import create_storyboard_material_router


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_storyboard_materials",
        session_id="ses_storyboard_materials",
        workspace_id="wsp_storyboard_materials",
        project_id="prj_storyboard_materials",
        role=MembershipRole.OWNER,
    )


def _row(
    role: str,
    suffix: str,
    *,
    scope: ScopeContext | None = None,
    status: str = "active",
    label: str | None = None,
    namespace_path: str | None = None,
    metadata: dict | None = None,
) -> dict:
    current_scope = scope or _scope()
    component_id = f"vpc_{role}_{suffix}"
    revision_id = f"vpcr_{role}_{suffix}_r1"
    namespace = namespace_path or f"storyboard/{role}/{suffix}"
    display = label if label is not None else f"{role} {suffix}"
    meta = metadata if metadata is not None else {"kind": "generic"}
    return {
        "component_id": component_id,
        "workspace_id": current_scope.workspace_id,
        "project_id": current_scope.project_id,
        "component_kind": "selectable",
        "role_id": role,
        "namespace_path": namespace,
        "status": status,
        "latest_revision_id": revision_id,
        "latest_revision": {
            "component_id": component_id,
            "component_revision_id": revision_id,
            "revision": 1,
            "label": display,
            "namespace_path": namespace,
            "role_id": role,
            "component_kind": "selectable",
            "status": status,
            "template_source": f"{role} {suffix}",
            "default_category": role,
            "metadata": meta,
            "compatibility": {},
            "checksum": hashlib.sha256(f"{role}_{suffix}".encode()).hexdigest(),
            "immutable": True,
        },
        "revisions": [],
    }


class _MaterialStore:
    def __init__(
        self,
        *,
        include_foreign: bool = False,
        missing_role: str | None = None,
        extra: dict[str, list[dict]] | None = None,
        replace: dict[str, list[dict]] | None = None,
    ) -> None:
        self.include_foreign = include_foreign
        self.missing_role = missing_role
        self.extra = extra or {}
        self.replace = replace or {}

    async def list_components(self, scope, **kwargs):
        role = kwargs.get("role_id")
        if role == self.missing_role:
            return []
        if role in self.replace:
            rows = list(self.replace[role])
        else:
            rows = [_row(role, "a"), _row(role, "b")] if role else []
            rows.extend(self.extra.get(role, []))
        if self.include_foreign:
            foreign = ScopeContext(
                principal_id=opaque_id("prn"),
                session_id=opaque_id("ses"),
                workspace_id=opaque_id("wsp"),
                project_id=opaque_id("prj"),
                role=MembershipRole.OWNER,
            )
            rows.append(_row(role, "foreign", scope=foreign))
        return rows


def _pose_revision_for(selection: StoryboardMaterialSelection) -> dict:
    pose = selection.materials[StoryboardMaterialRole.POSE]
    suffix = pose.component_id.split("_")[-1]
    return _row("pose", suffix)["latest_revision"]


@pytest.mark.asyncio
async def test_draws_exactly_five_existing_roles_and_keeps_seed_internal() -> None:
    selection = await draw_storyboard_materials(_MaterialStore(), _scope(), story_id="story-1", selection_seed=17)

    assert selection.story_id == "story-1"
    assert selection.selection_seed == 17
    assert set(selection.materials) == set(StoryboardMaterialRole)
    assert {item.role_id for item in selection.materials.values()} == set(StoryboardMaterialRole)
    assert StoryboardMaterialRole.POSE in selection.materials
    assert all(item.component_revision_id and item.revision == 1 for item in selection.materials.values())
    assert all("template_source" not in item.model_dump() for item in selection.materials.values())
    assert all("party_size" not in item.model_dump() for item in selection.materials.values())
    planner_payload = planner_material_selection_payload(selection, pose_revision=_pose_revision_for(selection))
    assert set(planner_payload) == {"location", "character", "outfit", "emotion", "pose"}
    assert planner_payload["location"]["candidate_id"] == selection.materials[StoryboardMaterialRole.BACKGROUND].component_id
    assert "namespace_path" not in planner_payload["location"]
    assert "template" not in planner_payload["character"]
    assert planner_payload["pose"]["candidate_id"] == selection.materials[StoryboardMaterialRole.POSE].component_id
    assert planner_payload["pose"]["party_size"] == 1
    assert planner_payload["pose"]["template"].startswith("pose ")
    assert "template" not in planner_payload["character"]


@pytest.mark.asyncio
async def test_same_story_and_internal_seed_replay_the_same_component_revisions() -> None:
    store = _MaterialStore()
    first = await draw_storyboard_materials(store, _scope(), story_id="story-replay", selection_seed=31)
    replay = await draw_storyboard_materials(store, _scope(), story_id="story-replay", selection_seed=31)

    assert first.materials == replay.materials


@pytest.mark.asyncio
async def test_scope_filter_drops_foreign_component_rows() -> None:
    selection = await draw_storyboard_materials(_MaterialStore(include_foreign=True), _scope(), selection_seed=7)

    assert all(item.component_id.count("foreign") == 0 for item in selection.materials.values())


@pytest.mark.asyncio
async def test_missing_existing_role_is_reported_without_fallback_material() -> None:
    with pytest.raises(StoryboardMaterialUnavailable) as error:
        await draw_storyboard_materials(_MaterialStore(missing_role="outfit"), _scope(), selection_seed=7)

    assert error.value.role_id == "outfit"


@pytest.mark.asyncio
async def test_same_seed_keeps_existing_four_role_winners_after_pose_is_added() -> None:
    store = _MaterialStore()
    scope = _scope()
    selection = await draw_storyboard_materials(store, scope, story_id="story-1", selection_seed=17)
    for role in LEGACY_STORYBOARD_MATERIAL_ROLES:
        rows = await store.list_components(scope, role_id=role.value, component_kind="selectable", status="active")
        candidates = _candidate_refs(rows, role_id=role.value, scope=scope)
        ranked = sorted(
            candidates,
            key=lambda pair: _deterministic_rank(
                pair[0], seed=17, path=f"storyboard-material:story-1:{role.value}"
            ),
        )
        assert selection.materials[role].component_revision_id == ranked[0][1].component_revision_id
    assert StoryboardMaterialRole.POSE in selection.materials


def test_legacy_four_role_selection_is_accepted_without_pose() -> None:
    materials = {
        role: StoryboardMaterialRef(
            role_id=role,
            component_id=f"vpc_{role.value}_legacy",
            component_revision_id=f"vpcr_{role.value}_legacy",
            revision=1,
            label=f"{role.value} legacy",
            namespace_path=f"storyboard/{role.value}/legacy",
        )
        for role in LEGACY_STORYBOARD_MATERIAL_ROLES
    }
    selection = StoryboardMaterialSelection(story_id="story-legacy", selection_seed=3, materials=materials)
    assert StoryboardMaterialRole.POSE not in selection.materials
    payload = planner_material_selection_payload(selection)
    assert set(payload) == {"location", "character", "outfit", "emotion"}


def test_planner_payload_exposes_pose_party_size_from_pinned_revision() -> None:
    materials = {
        role: StoryboardMaterialRef(
            role_id=role,
            component_id=f"vpc_{role.value}_p",
            component_revision_id=f"vpcr_{role.value}_p",
            revision=1,
            label=f"{role.value} p",
            namespace_path=f"storyboard/{role.value}/p",
        )
        for role in StoryboardMaterialRole
    }
    selection = StoryboardMaterialSelection(story_id="story-party", selection_seed=4, materials=materials)
    payload = planner_material_selection_payload(
        selection,
        pose_revision={
            "template_source": "two person kneeling pose",
            "metadata": {"kind": "pose", "party_size": 2},
        },
    )
    assert payload["pose"]["party_size"] == 2
    assert payload["pose"]["template"] == "two person kneeling pose"
    assert "template" not in payload["character"]


def test_http_route_returns_five_refs_and_rejects_seed_input() -> None:
    scope = _scope()
    app = FastAPI()
    app.include_router(create_storyboard_material_router(_MaterialStore(), lambda: scope))

    with TestClient(app) as client:
        response = client.post("/api/v1/storyboard-materials/random", json={"story_id": "story-http"})
        assert response.status_code == 200
        payload = response.json()
        assert payload["story_id"] == "story-http"
        assert set(payload["materials"]) == {"background", "character", "outfit", "expression", "pose"}
        assert all("template_source" not in item for item in payload["materials"].values())
        assert all("template" not in item for item in payload["materials"].values())
        assert all("party_size" not in item for item in payload["materials"].values())

        invalid = client.post(
            "/api/v1/storyboard-materials/random",
            json={"story_id": "story-http", "selection_seed": 1},
        )
        assert invalid.status_code == 422


def test_http_route_reports_missing_role_as_typed_conflict() -> None:
    scope = _scope()
    app = FastAPI()
    app.include_router(create_storyboard_material_router(_MaterialStore(missing_role="expression"), lambda: scope))

    with TestClient(app) as client:
        response = client.post("/api/v1/storyboard-materials/random", json={})

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "storyboard_materials_unavailable"
    assert response.json()["detail"]["role_id"] == "expression"


def _pose_meta(party_size: int) -> dict:
    return {"kind": "pose", "party_size": party_size, "mode": "literal"}


@pytest.mark.asyncio
async def test_direction_without_material_words_draws_all_five_roles() -> None:
    store = _MaterialStore()
    scope = _scope()
    expected = await draw_storyboard_materials(store, scope, story_id="story-plain", selection_seed=17)
    actual = await draw_storyboard_materials(
        store,
        scope,
        story_id="story-plain",
        selection_seed=17,
        planner_direction="穏やかな朝の散歩",
    )
    assert actual == expected
    assert set(actual.materials) == set(StoryboardMaterialRole)


@pytest.mark.asyncio
async def test_pressed_missionary_pins_pose_and_replays_other_roles() -> None:
    store = _MaterialStore(
        extra={
            "pose": [
                _row("pose", "press", label="プレス正常位"),
                _row("pose", "normal", label="正常位"),
            ]
        }
    )
    scope = _scope()
    baseline = await draw_storyboard_materials(store, scope, story_id="story-press", selection_seed=17)
    first = await draw_storyboard_materials(
        store,
        scope,
        story_id="story-press",
        selection_seed=17,
        planner_direction="プレス正常位で始める",
    )
    replay = await draw_storyboard_materials(
        store,
        scope,
        story_id="story-press",
        selection_seed=17,
        planner_direction="プレス正常位で始める",
    )
    assert first == replay
    assert first.materials[StoryboardMaterialRole.POSE].label == "プレス正常位"
    assert first.materials[StoryboardMaterialRole.POSE].component_id == "vpc_pose_press"
    for role in StoryboardMaterialRole:
        if role is StoryboardMaterialRole.POSE:
            continue
        assert first.materials[role] == baseline.materials[role]


@pytest.mark.asyncio
async def test_unresolved_character_marker_fails_without_partial_selection() -> None:
    with pytest.raises(StoryboardMaterialResolutionError) as error:
        await draw_storyboard_materials(
            _MaterialStore(),
            _scope(),
            story_id="story-missing",
            selection_seed=7,
            planner_direction="キャラクター: 存在しない名前",
        )
    assert error.value.role_id == "character"
    assert error.value.reason == "unresolved"


@pytest.mark.asyncio
async def test_two_pose_candidates_in_direction_are_ambiguous() -> None:
    store = _MaterialStore(
        extra={
            "pose": [
                _row("pose", "forest", label="forest"),
                _row("pose", "beach", label="beach"),
            ]
        }
    )
    with pytest.raises(StoryboardMaterialResolutionError) as error:
        await draw_storyboard_materials(
            store,
            _scope(),
            selection_seed=7,
            planner_direction="forest and beach",
        )
    assert error.value.role_id == "pose"
    assert error.value.reason == "ambiguous"


@pytest.mark.asyncio
async def test_party_count_rejects_size_one_pose_pin() -> None:
    store = _MaterialStore(
        extra={"pose": [_row("pose", "one-stand", label="standing-one", metadata=_pose_meta(1))]}
    )
    with pytest.raises(StoryboardMaterialResolutionError) as error:
        await draw_storyboard_materials(
            store,
            _scope(),
            selection_seed=7,
            planner_direction="2人 ポーズ: standing-one",
        )
    assert error.value.role_id == "pose"
    assert error.value.reason == "party_size"


@pytest.mark.asyncio
async def test_party_count_two_draws_only_size_two_poses() -> None:
    size_two = [
        _row("pose", "couple-a", label="kneeling-pair", metadata=_pose_meta(2)),
        _row("pose", "couple-b", label="standing-pair", metadata=_pose_meta(2)),
    ]
    store = _MaterialStore(extra={"pose": size_two})
    scope = _scope()
    selection = await draw_storyboard_materials(
        store,
        scope,
        story_id="story-two",
        selection_seed=17,
        planner_direction="2人で歩く",
    )
    rows = await store.list_components(scope, role_id="pose", component_kind="selectable", status="active")
    candidates = [
        pair
        for pair in _candidate_refs(rows, role_id="pose", scope=scope)
        if pair[1].component_id in {"vpc_pose_couple-a", "vpc_pose_couple-b"}
    ]
    expected = choose_storyboard_material(
        candidates, role_id="pose", story_id="story-two", seed=17, party_size=2
    )
    assert selection.materials[StoryboardMaterialRole.POSE].component_id == expected.component_id
    assert selection.materials[StoryboardMaterialRole.POSE].component_id in {
        "vpc_pose_couple-a",
        "vpc_pose_couple-b",
    }


@pytest.mark.asyncio
async def test_size_two_pose_can_be_pinned_without_writing_count() -> None:
    store = _MaterialStore(
        extra={"pose": [_row("pose", "pair-hug", label="膝つき抱擁", metadata=_pose_meta(2))]}
    )
    selection = await draw_storyboard_materials(
        store,
        _scope(),
        story_id="story-hug",
        selection_seed=9,
        planner_direction="ポーズ: 膝つき抱擁",
    )
    assert selection.materials[StoryboardMaterialRole.POSE].component_id == "vpc_pose_pair-hug"
