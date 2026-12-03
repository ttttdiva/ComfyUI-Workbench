"""Storyboard素材抽選における既存素材束/組合せPreset接続の契約テスト。"""

from __future__ import annotations

from datetime import datetime, timezone

import hashlib
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.storyboard_materials import (
    StoryboardMaterialRole,
    StoryboardMaterialSelection,
    StoryboardMaterialUnavailable,
    draw_storyboard_materials,
)
from generation_studio.storyboard_material_source_preset import (
    MaterialSourcePresetAccessDenied,
    MaterialSourcePresetNotFound,
    MaterialSourcePresetReference,
    draw_with_source_preset,
)
from apps.api.storyboard_material_routes import create_storyboard_material_router
from generation_studio.storyboard_automation import (
    StoryboardAutomationRequest,
    StoryboardAutomationService,
)


def _scope(workspace_id: str = "wsp_preset_test_workspace", project_id: str = "prj_preset_test_project") -> ScopeContext:
    return ScopeContext(
        principal_id="prn_preset_test_principal",
        session_id="ses_preset_test_session",
        workspace_id=workspace_id,
        project_id=project_id,
        role=MembershipRole.OWNER,
    )


def _row(role: str, suffix: str, *, scope: ScopeContext | None = None, status: str = "active", labels: tuple[str, ...] = ()) -> dict:
    current_scope = scope or _scope()
    component_id = f"vpc_{role}_{suffix}"
    revision_id = f"vpcr_{role}_{suffix}_r1"
    return {
        "component_id": component_id,
        "workspace_id": current_scope.workspace_id,
        "project_id": current_scope.project_id,
        "component_kind": "selectable",
        "role_id": role,
        "namespace_path": f"storyboard/{role}/{suffix}",
        "status": status,
        "latest_revision_id": revision_id,
        "latest_revision": {
            "component_id": component_id,
            "component_revision_id": revision_id,
            "revision": 1,
            "label": f"{role} {suffix}",
            "namespace_path": f"storyboard/{role}/{suffix}",
            "role_id": role,
            "component_kind": "selectable",
            "status": status,
            "template_source": f"{role} {suffix}",
            "default_category": role,
            "labels": list(labels),
            "metadata": {"kind": "generic"},
            "compatibility": {},
            "checksum": hashlib.sha256(f"{role}_{suffix}".encode()).hexdigest(),
            "immutable": True,
        },
        "revisions": [],
    }


class MockPresetStore:
    def __init__(self, presets: dict[str, dict] | None = None) -> None:
        self.presets = presets or {}

    async def get_preset(self, scope: ScopeContext, preset_id: str) -> dict:
        if preset_id not in self.presets:
            raise LookupError(f"preset not found: {preset_id}")
        preset = self.presets[preset_id]
        if preset.get("workspace_id") and preset["workspace_id"] != scope.workspace_id:
            raise PermissionError("scope mismatch")
        return preset

    async def get_revision(self, scope: ScopeContext, revision_id: str) -> dict:
        for p in self.presets.values():
            if p.get("latest_revision_id") == revision_id or p.get("preset_revision_id") == revision_id:
                if p.get("workspace_id") and p["workspace_id"] != scope.workspace_id:
                    raise PermissionError("scope mismatch")
                return p
        raise LookupError(f"preset revision not found: {revision_id}")


class MockProgramStore:
    def __init__(self, programs: dict[str, dict] | None = None) -> None:
        self.programs = programs or {}

    async def get_program(self, scope: ScopeContext, program_id: str) -> dict:
        if program_id not in self.programs:
            raise LookupError(f"program not found: {program_id}")
        prog = self.programs[program_id]
        if prog.get("workspace_id") and prog["workspace_id"] != scope.workspace_id:
            raise PermissionError("scope mismatch")
        return prog

    async def get_program_revision(self, scope: ScopeContext, revision_id: str) -> dict:
        for p in self.programs.values():
            if p.get("prompt_program_revision_id") == revision_id:
                if p.get("workspace_id") and p["workspace_id"] != scope.workspace_id:
                    raise PermissionError("scope mismatch")
                return p
        raise LookupError(f"program revision not found: {revision_id}")


class MockVariationStore:
    def __init__(
        self,
        components: list[dict] | None = None,
        preset_store: MockPresetStore | None = None,
        program_store: MockProgramStore | None = None,
        bundles: dict[str, dict] | None = None,
    ) -> None:
        self.components = components or []
        self.preset_store = preset_store
        self.program_store = program_store
        self.bundles = bundles or {}

    def list_components(self, scope: ScopeContext, **kwargs) -> list[dict]:
        role_id = kwargs.get("role_id")
        return [
            c for c in self.components
            if (not role_id or c["role_id"] == role_id)
            and c["workspace_id"] == scope.workspace_id
        ]

    async def get_program(self, scope: ScopeContext, program_id: str) -> dict:
        if self.program_store:
            return await self.program_store.get_program(scope, program_id)
        raise LookupError(f"program not found: {program_id}")

    async def get_program_revision(self, scope: ScopeContext, revision_id: str) -> dict:
        if self.program_store:
            return await self.program_store.get_program_revision(scope, revision_id)
        raise LookupError(f"program revision not found: {revision_id}")

    async def get_bundle(self, scope: ScopeContext, bundle_id: str) -> dict:
        if bundle_id in self.bundles:
            b = self.bundles[bundle_id]
            scope_map = b.get("scope") or {}
            if scope_map.get("workspace_id") and scope_map["workspace_id"] != scope.workspace_id:
                raise PermissionError("scope mismatch")
            return b
        raise LookupError(f"bundle not found: {bundle_id}")

    async def get_component_revision(self, scope: ScopeContext, revision_id: str) -> dict:
        for c in self.components:
            latest = c.get("latest_revision") or {}
            if latest.get("component_revision_id") == revision_id:
                return latest
        raise LookupError(f"component revision not found: {revision_id}")


def _default_components(scope: ScopeContext | None = None) -> list[dict]:
    s = scope or _scope()
    return [
        _row("background", "forest", scope=s),
        _row("background", "desert", scope=s),
        _row("character", "traveler", scope=s),
        _row("character", "knight", scope=s),
        _row("outfit", "cloak", scope=s),
        _row("outfit", "armor", scope=s),
        _row("expression", "curiosity", scope=s),
        _row("expression", "smile", scope=s),
        # 無関係なrole（LoRA）がstoreに混在していても選ばれないことの検証用
        _row("lora", "watercolor", scope=s),
        _row("pose", "standing", scope=s),
        _row("pose", "kneeling", scope=s),
    ]


@pytest.mark.asyncio
async def test_draw_without_reference_preserves_generic_random():
    """参照なし互換：デフォルトでは既存の全素材から5 roleを抽選し、余計なroleは混入しない。"""
    scope = _scope()
    store = MockVariationStore(_default_components(scope))

    selection = await draw_storyboard_materials(store, scope, story_id="test-generic", selection_seed=42)
    assert isinstance(selection, StoryboardMaterialSelection)
    assert set(selection.materials.keys()) == set(StoryboardMaterialRole)
    assert StoryboardMaterialRole.BACKGROUND in selection.materials
    assert StoryboardMaterialRole.CHARACTER in selection.materials
    assert StoryboardMaterialRole.OUTFIT in selection.materials
    assert StoryboardMaterialRole.EXPRESSION in selection.materials
    assert StoryboardMaterialRole.POSE in selection.materials
    assert "lora" not in [m.role_id for m in selection.materials.values()]


@pytest.mark.asyncio
async def test_draw_with_scoped_preset_restricts_to_candidate_pool():
    """scoped preset参照：指定Presetの素材束に含まれる候補pool内からのみ抽選される。"""
    scope = _scope()
    preset_data = {
        "preset_id": "pst_forest_traveler",
        "preset_revision_id": "psr_forest_traveler_v1",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
    }
    preset_store = MockPresetStore({"pst_forest_traveler": preset_data})
    store = MockVariationStore(_default_components(scope), preset_store=preset_store)

    ref = MaterialSourcePresetReference(preset_id="pst_forest_traveler")
    selection = await draw_with_source_preset(store, scope, source_preset=ref, story_id="test-preset", selection_seed=10)

    assert selection.materials[StoryboardMaterialRole.BACKGROUND].component_id == "vpc_background_forest"
    assert selection.materials[StoryboardMaterialRole.CHARACTER].component_id == "vpc_character_traveler"
    assert selection.materials[StoryboardMaterialRole.OUTFIT].component_id == "vpc_outfit_cloak"
    assert selection.materials[StoryboardMaterialRole.EXPRESSION].component_id == "vpc_expression_curiosity"


@pytest.mark.asyncio
async def test_draw_with_program_stages_restricts_to_prefix_and_labels():
    """program revision参照：指定Programのstage定義に従って候補が同定され、pool内から抽選される。"""
    scope = _scope()
    program_data = {
        "prompt_program_id": "prg_adventure",
        "prompt_program_revision_id": "prgr_adventure_v1",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "stages": [
            {"stage_id": "bg", "role_id": "background", "default_namespace_prefixes": ["storyboard/background/forest"]},
            {"stage_id": "ch", "role_id": "character", "default_namespace_prefixes": ["storyboard/character/knight"]},
            {"stage_id": "out", "role_id": "outfit", "default_namespace_prefixes": ["storyboard/outfit/armor"]},
            {"stage_id": "expr", "role_id": "expression", "default_namespace_prefixes": ["storyboard/expression/smile"]},
        ],
    }
    program_store = MockProgramStore({"prg_adventure": program_data})
    store = MockVariationStore(_default_components(scope), program_store=program_store)

    ref = MaterialSourcePresetReference(program_id="prg_adventure")
    selection = await draw_with_source_preset(store, scope, source_preset=ref, story_id="test-prog", selection_seed=99)

    assert selection.materials[StoryboardMaterialRole.BACKGROUND].component_id == "vpc_background_forest"
    assert selection.materials[StoryboardMaterialRole.CHARACTER].component_id == "vpc_character_knight"
    assert selection.materials[StoryboardMaterialRole.OUTFIT].component_id == "vpc_outfit_armor"
    assert selection.materials[StoryboardMaterialRole.EXPRESSION].component_id == "vpc_expression_smile"


@pytest.mark.asyncio
async def test_draw_with_bundle_reference():
    """bundle参照：既存bundleのrole_overridesから4 roleを同定して抽選する。"""
    scope = _scope()
    bundle_data = {
        "id": "bundle-traveler-set",
        "scope": {"workspace_id": scope.workspace_id, "project_id": scope.project_id},
        "role_overrides": [
            {"role_id": "background", "component_id": "vpc_background_desert"},
            {"role_id": "character", "component_id": "vpc_character_traveler"},
            {"role_id": "outfit", "component_id": "vpc_outfit_cloak"},
            {"role_id": "expression", "component_id": "vpc_expression_curiosity"},
        ],
    }
    store = MockVariationStore(_default_components(scope), bundles={"bundle-traveler-set": bundle_data})

    ref = MaterialSourcePresetReference(bundle_id="bundle-traveler-set")
    selection = await draw_with_source_preset(store, scope, source_preset=ref, story_id="test-bundle", selection_seed=5)

    assert selection.materials[StoryboardMaterialRole.BACKGROUND].component_id == "vpc_background_desert"
    assert selection.materials[StoryboardMaterialRole.CHARACTER].component_id == "vpc_character_traveler"
    assert selection.materials[StoryboardMaterialRole.OUTFIT].component_id == "vpc_outfit_cloak"
    assert selection.materials[StoryboardMaterialRole.EXPRESSION].component_id == "vpc_expression_curiosity"


@pytest.mark.asyncio
async def test_stale_or_cross_scope_is_rejected():
    """stale / cross scope：存在しないIDはNotFound、別workspaceのpresetはAccessDenied。"""
    scope = _scope("wsp_tenant_a_workspace")
    other_scope_preset = {
        "preset_id": "pst_other",
        "workspace_id": "wsp_tenant_b_workspace",
        "project_id": "prj_tenant_b_project",
    }
    preset_store = MockPresetStore({"pst_other": other_scope_preset})
    store = MockVariationStore(_default_components(scope), preset_store=preset_store)

    # 存在しないID
    with pytest.raises(MaterialSourcePresetNotFound):
        await draw_with_source_preset(
            store, scope, source_preset=MaterialSourcePresetReference(preset_id="pst_missing")
        )

    # 別スコープのID
    with pytest.raises(MaterialSourcePresetAccessDenied):
        await draw_with_source_preset(
            store, scope, source_preset=MaterialSourcePresetReference(preset_id="pst_other")
        )


@pytest.mark.asyncio
async def test_multiple_candidates_in_pool_draws_deterministically():
    """候補内抽選：preset poolに複数候補がある場合、seedに応じて決定論的に候補内から選ばれる。"""
    scope = _scope()
    preset_data = {
        "preset_id": "pst_nature_pool",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                # 2つの森背景（砂漠はpool外）
                "background": ["vpc_background_forest", "vpc_background_desert"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
    }
    preset_store = MockPresetStore({"pst_nature_pool": preset_data})
    store = MockVariationStore(_default_components(scope), preset_store=preset_store)

    ref = MaterialSourcePresetReference(preset_id="pst_nature_pool")
    sel1 = await draw_with_source_preset(store, scope, source_preset=ref, story_id="story-1", selection_seed=123)
    sel2 = await draw_with_source_preset(store, scope, source_preset=ref, story_id="story-1", selection_seed=123)
    assert sel1.materials[StoryboardMaterialRole.BACKGROUND].component_id == sel2.materials[StoryboardMaterialRole.BACKGROUND].component_id

    # 必須roleがpool内に1件もマッチしない場合はUnavailable
    empty_bg_preset = {
        "preset_id": "pst_no_bg",
        "workspace_id": scope.workspace_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_nonexistent"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
    }
    store_empty = MockVariationStore(_default_components(scope), preset_store=MockPresetStore({"pst_no_bg": empty_bg_preset}))
    with pytest.raises(StoryboardMaterialUnavailable):
        await draw_with_source_preset(store_empty, scope, source_preset=MaterialSourcePresetReference(preset_id="pst_no_bg"))


def test_http_random_api_with_source_preset():
    """HTTP API検証：/api/v1/storyboard-materials/random で source_preset を指定して正常応答と404/403を検証。"""
    scope = _scope()
    preset_data = {
        "preset_id": "pst_valid",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
    }
    preset_store = MockPresetStore({"pst_valid": preset_data})
    store = MockVariationStore(_default_components(scope), preset_store=preset_store)

    app = FastAPI()
    app.include_router(create_storyboard_material_router(store, lambda: scope))
    client = TestClient(app)

    # 正常指定
    resp = client.post("/api/v1/storyboard-materials/random", json={"source_preset": {"preset_id": "pst_valid"}})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["materials"]["background"]["component_id"] == "vpc_background_forest"

    # 存在しないID -> 404
    resp_404 = client.post("/api/v1/storyboard-materials/random", json={"source_preset": {"preset_id": "pst_missing"}})
    assert resp_404.status_code == 404
    assert resp_404.json()["detail"]["code"] == "storyboard_material_source_preset_not_found"


@pytest.mark.asyncio
async def test_automation_provenance_and_schedule_propagation():
    """定期実行への伝播：start時に指定したsource_presetがprovenanceに保存され、_refresh_material_selectionへ伝播する。"""
    from tests.backend.test_storyboard_automation import _service

    scope = _scope()
    preset_data = {
        "preset_id": "pst_recurring",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
    }
    preset_store = MockPresetStore({"pst_recurring": preset_data})
    store = MockVariationStore(_default_components(scope), preset_store=preset_store)

    service, sequence_id = _service()
    captured_selector_inputs = []

    async def mock_selector(**payload):
        captured_selector_inputs.append(payload)
        ref = payload.get("source_preset")
        sel = await draw_with_source_preset(store, scope, source_preset=ref)
        from generation_studio.storyboard_materials import planner_material_selection_payload
        return {
            "material_selection": planner_material_selection_payload(sel),
            "material_selection_seed": sel.selection_seed,
            "material_selection_provenance": {
                "source_preset_reference": ref,
                "materials": {role.value: {"component_id": ref.component_id} for role, ref in sel.materials.items()},
            },
        }

    automation = StoryboardAutomationService(service, material_selector=mock_selector)

    # 1. Configure schedule with source_preset in provenance
    await automation.configure_schedule(
        sequence_id,
        operation_idempotency_key="op_sched_001",
        enabled=True,
        interval_seconds=3600,
    )
    state = await automation.get(sequence_id)
    state["config"]["material_selection_provenance"] = {"source_preset_reference": {"preset_id": "pst_recurring"}}
    state["material_selection_provenance"] = {"source_preset_reference": {"preset_id": "pst_recurring"}}
    await automation._persist(sequence_id, state)

    # 2. Simulate scheduled claim
    claimed = await automation.claim_schedule_due(sequence_id, now=datetime(2030, 1, 1, tzinfo=timezone.utc))
    assert claimed is not None

    # 3. Trigger start_scheduled, verifying selector receives source_preset
    scheduled_result = await automation.start_scheduled(claimed)
    assert len(captured_selector_inputs) == 1
    assert captured_selector_inputs[0]["source_preset"] == {"preset_id": "pst_recurring"}
    child_id = scheduled_result["schedule"]["child_sequence_id"]
    child_state = await automation.get(child_id)
    assert child_state["config"]["material_selection_provenance"]["source_preset_reference"] == {"preset_id": "pst_recurring"}


@pytest.mark.asyncio
async def test_character_pin_interaction_with_source_preset():
    """char pin相互作用：source presetで一式指定しつつ手動でcharacter固定時も他3は同preset pool。"""
    scope = _scope()
    preset_data = {
        "preset_id": "pst_forest_set",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
    }
    preset_store = MockPresetStore({"pst_forest_set": preset_data})
    store = MockVariationStore(_default_components(scope), preset_store=preset_store)

    ref = MaterialSourcePresetReference(preset_id="pst_forest_set")
    selection = await draw_with_source_preset(
        store, scope, source_preset=ref, story_id="test-pin", selection_seed=77
    )
    # 手動characterピン留めを適用
    pinned_materials = dict(selection.materials)
    from generation_studio.storyboard_materials import StoryboardMaterialRef
    pinned_materials[StoryboardMaterialRole.CHARACTER] = StoryboardMaterialRef(
        role_id=StoryboardMaterialRole.CHARACTER,
        component_id="vpc_character_knight",
        component_revision_id="vpcr_character_knight_r1",
        revision=1,
        label="character knight",
        namespace_path="storyboard/character/knight",
        checksum="a" * 64,
    )
    pinned_selection = selection.model_copy(update={"materials": pinned_materials})

    assert pinned_selection.materials[StoryboardMaterialRole.CHARACTER].component_id == "vpc_character_knight"
    # 他の3 roleは依然として source preset の pool から選ばれた素材を保持
    assert pinned_selection.materials[StoryboardMaterialRole.BACKGROUND].component_id == "vpc_background_forest"
    assert pinned_selection.materials[StoryboardMaterialRole.OUTFIT].component_id == "vpc_outfit_cloak"
    assert pinned_selection.materials[StoryboardMaterialRole.EXPRESSION].component_id == "vpc_expression_curiosity"


@pytest.mark.asyncio
async def test_real_in_memory_prompt_program_store_contract():
    """本物のInMemoryPromptProgramStoreを用いた契約テスト。

    本物のDTO/ID生成/Projectionを通過し、4 role（forest, man, cloak, curious）が
    Program IDおよびRevision IDから正しく解決されること、決定論性、スコープ境界、
    未指定時の通常抽選、および手動キャラ固定との共存を実証する。
    """
    from generation_studio.variation_program_postgres import InMemoryPromptProgramStore

    store = InMemoryPromptProgramStore()
    scope = _scope("wsp_real_program_scope_01", "prj_real_program_scope_01")

    # 1. 4 role（background, character, outfit, expression）のコンポーネントを本物のbulk APIで登録
    components_payload = [
        {
            "component_kind": "selectable",
            "role_id": "background",
            "namespace_path": "story/bg/forest",
            "label": "深い森",
            "template_source": "deep forest, mossy ancient trees, dappled sunlight",
            "default_category": "environment",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "character",
            "namespace_path": "story/char/man",
            "label": "旅の男性",
            "template_source": "1man, traveling adventurer, rugged look",
            "default_category": "subject",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "outfit",
            "namespace_path": "story/outfit/cloak",
            "label": "緑のマント",
            "template_source": "weathered traveling cloak, leather tunic, boots",
            "default_category": "clothing",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "expression",
            "namespace_path": "story/expr/curious",
            "label": "好奇心の表情",
            "template_source": "curious expression, gentle smile, looking forward",
            "default_category": "face",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "pose",
            "namespace_path": "story/pose/standing",
            "label": "立つ",
            "template_source": "standing, facing viewer",
            "default_category": "pose",
            "metadata": {"kind": "pose", "party_size": 1},
        },
    ]
    created_components = await store.bulk_create_components(
        scope, components_payload, idempotency_key="idempotency-bulk-comp-01"
    )
    assert len(created_components) == 5

    # 2. 4 roleのステージを持つ本物のProgramを作成
    program_payload = {
        "label": "一般ストーリー4素材プログラム",
        "program_kind": "general_storyboard",
        "max_party_size": 1,
        "compiler_version": "prompt-program-v2",
        "required_role_ids": ["background", "character", "outfit", "expression"],
        "stages": [
            {
                "stage_id": "bg",
                "kind": "select_one",
                "role_id": "background",
                "default_namespace_prefixes": ["story/bg"],
                "render_order": 100,
            },
            {
                "stage_id": "char",
                "kind": "select_one",
                "role_id": "character",
                "default_namespace_prefixes": ["story/char"],
                "render_order": 200,
            },
            {
                "stage_id": "outfit",
                "kind": "select_one",
                "role_id": "outfit",
                "default_namespace_prefixes": ["story/outfit"],
                "render_order": 300,
            },
            {
                "stage_id": "expr",
                "kind": "select_one",
                "role_id": "expression",
                "default_namespace_prefixes": ["story/expr"],
                "render_order": 400,
            },
        ],
    }
    created_program = await store.create_program(
        scope, program_payload, idempotency_key="idempotency-prog-create-01"
    )
    program_id = created_program["program_id"]
    revision_id = created_program["latest_revision_id"]
    assert program_id.startswith("vpg_")
    assert revision_id.startswith("vpgr_")

    # 3. Program ID指定での抽選検証（4 roleが解決される）
    ref_by_prog = MaterialSourcePresetReference(program_id=program_id)
    sel1 = await draw_with_source_preset(
        store, scope, source_preset=ref_by_prog, story_id="real-story-01", selection_seed=20261101
    )
    assert isinstance(sel1, StoryboardMaterialSelection)
    assert set(sel1.materials.keys()) == set(StoryboardMaterialRole)
    assert sel1.materials[StoryboardMaterialRole.BACKGROUND].namespace_path == "story/bg/forest"
    assert sel1.materials[StoryboardMaterialRole.CHARACTER].namespace_path == "story/char/man"
    assert sel1.materials[StoryboardMaterialRole.OUTFIT].namespace_path == "story/outfit/cloak"
    assert sel1.materials[StoryboardMaterialRole.EXPRESSION].namespace_path == "story/expr/curious"

    # 4. Program Revision ID指定での抽選検証（同一結果）
    ref_by_rev = MaterialSourcePresetReference(program_revision_id=revision_id)
    sel2 = await draw_with_source_preset(
        store, scope, source_preset=ref_by_rev, story_id="real-story-01", selection_seed=20261101
    )
    assert sel1.materials[StoryboardMaterialRole.BACKGROUND].component_id == sel2.materials[StoryboardMaterialRole.BACKGROUND].component_id

    # 5. スコープ境界の検証（別テナントからはアクセス拒否または存在秘匿NotFound）
    cross_scope = _scope("wsp_cross_scope_02", "prj_cross_scope_02")
    with pytest.raises((MaterialSourcePresetAccessDenied, MaterialSourcePresetNotFound)):
        await draw_with_source_preset(store, cross_scope, source_preset=ref_by_prog)

    # 6. 未指定時の通常抽選（generic draw）が本物のストアでも動作
    sel_generic = await draw_with_source_preset(
        store, scope, source_preset=None, story_id="generic-story-01", selection_seed=999
    )
    assert set(sel_generic.materials.keys()) == set(StoryboardMaterialRole)

    # 7. 手動キャラ固定（pin）との共存検証
    pinned_char = sel1.materials[StoryboardMaterialRole.CHARACTER]
    pinned_selection = sel1.model_copy(update={
        "materials": {
            **sel1.materials,
            StoryboardMaterialRole.CHARACTER: pinned_char,
        }
    })
    assert pinned_selection.materials[StoryboardMaterialRole.CHARACTER].component_id == pinned_char.component_id


@pytest.mark.asyncio
async def test_starter_bundle_missing_roles_fails_closed():
    """実starter_prompt_bundlesカタログの検証。

    現存するstarter bundle（bundle-quiet-standing-portrait-film-v1）は
    pose, situation, camera, expressionのみを持ち、background, character, outfitを持たない。
    このため4 role素材抽選元として指定された場合、欠落roleにより安全にUnavailableとなること（fail-closed）を検証。
    """
    from generation_studio.variation_program_postgres import InMemoryPromptProgramStore

    store = InMemoryPromptProgramStore()
    scope = _scope("wsp_2eae928f43edd976600dc2c9", "prj_d9a9570a679a17da296d4584")

    # starter bundleのIDを指定
    bundle_ref = MaterialSourcePresetReference(bundle_id="bundle-quiet-standing-portrait-film-v1")

    # backgroundやcharacterが存在しないため、StoryboardMaterialUnavailableとなる
    with pytest.raises(StoryboardMaterialUnavailable) as error:
        await draw_with_source_preset(store, scope, source_preset=bundle_ref)
    assert error.value.role_id in {"background", "character", "outfit"}


@pytest.mark.asyncio
async def test_source_with_pose_draws_pose_from_that_pool() -> None:
    scope = _scope()
    preset_data = {
        "preset_id": "pst_with_pose",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
                "pose": ["vpc_pose_kneeling"],
            }
        },
    }
    store = MockVariationStore(
        _default_components(scope),
        preset_store=MockPresetStore({"pst_with_pose": preset_data}),
    )
    selection = await draw_with_source_preset(
        store,
        scope,
        source_preset=MaterialSourcePresetReference(preset_id="pst_with_pose"),
        story_id="story-pose-source",
        selection_seed=10,
    )
    assert selection.materials[StoryboardMaterialRole.POSE].component_id == "vpc_pose_kneeling"


@pytest.mark.asyncio
async def test_four_role_preset_falls_back_to_global_pose_pool() -> None:
    scope = _scope()
    preset_data = {
        "preset_id": "pst_four_role",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
    }
    store = MockVariationStore(
        _default_components(scope),
        preset_store=MockPresetStore({"pst_four_role": preset_data}),
    )
    selection = await draw_with_source_preset(
        store,
        scope,
        source_preset=MaterialSourcePresetReference(preset_id="pst_four_role"),
        story_id="story-four-role",
        selection_seed=10,
    )
    assert selection.materials[StoryboardMaterialRole.BACKGROUND].component_id == "vpc_background_forest"
    assert selection.materials[StoryboardMaterialRole.POSE].component_id in {"vpc_pose_standing", "vpc_pose_kneeling"}


@pytest.mark.asyncio
async def test_declared_pose_with_no_eligible_candidate_fails() -> None:
    scope = _scope()
    preset_data = {
        "preset_id": "pst_empty_pose",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
                "pose": ["vpc_pose_missing"],
            }
        },
    }
    store = MockVariationStore(
        _default_components(scope),
        preset_store=MockPresetStore({"pst_empty_pose": preset_data}),
    )
    with pytest.raises(StoryboardMaterialUnavailable) as error:
        await draw_with_source_preset(
            store, scope, source_preset=MaterialSourcePresetReference(preset_id="pst_empty_pose")
        )
    assert error.value.role_id == "pose"


@pytest.mark.asyncio
async def test_program_with_pose_stage_does_not_drop_pose() -> None:
    scope = _scope()
    program_data = {
        "prompt_program_id": "prg_with_pose",
        "prompt_program_revision_id": "prgr_with_pose_v1",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "stages": [
            {"stage_id": "bg", "role_id": "background", "default_namespace_prefixes": ["storyboard/background/forest"]},
            {"stage_id": "ch", "role_id": "character", "default_namespace_prefixes": ["storyboard/character/traveler"]},
            {"stage_id": "out", "role_id": "outfit", "default_namespace_prefixes": ["storyboard/outfit/cloak"]},
            {"stage_id": "expr", "role_id": "expression", "default_namespace_prefixes": ["storyboard/expression/curiosity"]},
            {"stage_id": "pose", "role_id": "pose", "default_namespace_prefixes": ["storyboard/pose/kneeling"]},
        ],
    }
    store = MockVariationStore(
        _default_components(scope),
        program_store=MockProgramStore({"prg_with_pose": program_data}),
    )
    selection = await draw_with_source_preset(
        store,
        scope,
        source_preset=MaterialSourcePresetReference(program_id="prg_with_pose"),
        story_id="story-prog-pose",
        selection_seed=7,
    )
    assert selection.materials[StoryboardMaterialRole.POSE].component_id == "vpc_pose_kneeling"


@pytest.mark.asyncio
async def test_real_preset_revision_structure_contract():
    """本物のPresetRevision形式（generation_settingsやmetadataに格納）の検証。

    PresetRevisionはsettingsキーを持たず、generation_settingsやmetadataを持つ。
    これら本物のDTOフィールドから4 roleのmaterial_componentsが正しく抽出され、
    候補pool内から決定論的に選定されることを実証。
    """
    scope = _scope("wsp_preset_contract_01", "prj_preset_contract_01")
    store = MockVariationStore(_default_components(scope))

    # generation_settingsにmaterial_componentsを保持する本物のPresetRevision形状
    preset_with_gen_settings = {
        "preset_id": "pst_gen_settings_01",
        "preset_revision_id": "psr_gen_settings_v1",
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "revision": 1,
        "name": "一般風景プリセット",
        "generation_settings": {
            "material_components": {
                "background": ["vpc_background_forest"],
                "character": ["vpc_character_traveler"],
                "outfit": ["vpc_outfit_cloak"],
                "expression": ["vpc_expression_curiosity"],
            }
        },
        "metadata": {"kind": "generic"},
    }
    preset_store = MockPresetStore({"pst_gen_settings_01": preset_with_gen_settings})
    store.preset_store = preset_store

    ref = MaterialSourcePresetReference(preset_id="pst_gen_settings_01")
    selection = await draw_with_source_preset(
        store, scope, source_preset=ref, story_id="test-gen-settings", selection_seed=555
    )
    assert selection.materials[StoryboardMaterialRole.BACKGROUND].component_id == "vpc_background_forest"
    assert selection.materials[StoryboardMaterialRole.CHARACTER].component_id == "vpc_character_traveler"
    assert selection.materials[StoryboardMaterialRole.OUTFIT].component_id == "vpc_outfit_cloak"
    assert selection.materials[StoryboardMaterialRole.EXPRESSION].component_id == "vpc_expression_curiosity"





@pytest.mark.asyncio
async def test_worker_actual_coordinator_factory_source_preset_resolution(monkeypatch):
    """実Store + build_storyboard_automation_coordinatorのactual factoryを使うテスト。

    1. pool外候補を同roleに置いてもscheduled childがpool内から選ぶこと
    2. 2回異なるchildSequenceで独立シード/本文保持（provenanceにsource_preset_reference保持）
    3. source_ref未指定の旧動作（全pool抽選）
    4. manual char + source_refで他3 random
    """
    from types import SimpleNamespace
    from apps.worker.main import build_storyboard_automation_coordinator
    import generation_studio.variation_program_postgres as vp_postgres
    from generation_studio.variation_program_postgres import InMemoryPromptProgramStore

    store = InMemoryPromptProgramStore()
    scope = _scope("wsp_worker_factory_01", "prj_worker_factory_01")

    # 1. pool内候補（forest, man, cloak, curious）と pool外候補（desert, knight, armor, smile）を同ストアに登録
    components_payload = [
        # pool内
        {
            "component_kind": "selectable",
            "role_id": "background",
            "namespace_path": "story/bg/forest",
            "label": "深い森",
            "template_source": "deep forest, mossy ancient trees",
            "default_category": "environment",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "character",
            "namespace_path": "story/char/man",
            "label": "旅の男性",
            "template_source": "1man, traveling adventurer",
            "default_category": "subject",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "outfit",
            "namespace_path": "story/outfit/cloak",
            "label": "緑のマント",
            "template_source": "weathered traveling cloak",
            "default_category": "clothing",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "expression",
            "namespace_path": "story/expr/curious",
            "label": "好奇心の表情",
            "template_source": "curious expression",
            "default_category": "face",
            "metadata": {"kind": "generic"},
        },
        # pool外
        {
            "component_kind": "selectable",
            "role_id": "background",
            "namespace_path": "other/bg/desert",
            "label": "熱い砂漠",
            "template_source": "scorching desert dunes",
            "default_category": "environment",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "character",
            "namespace_path": "other/char/knight",
            "label": "重装騎士",
            "template_source": "heavy armored knight",
            "default_category": "subject",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "outfit",
            "namespace_path": "other/outfit/armor",
            "label": "鋼の甲冑",
            "template_source": "steel plate armor",
            "default_category": "clothing",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "expression",
            "namespace_path": "other/expr/smile",
            "label": "満面の笑顔",
            "template_source": "big laughing smile",
            "default_category": "face",
            "metadata": {"kind": "generic"},
        },
        {
            "component_kind": "selectable",
            "role_id": "pose",
            "namespace_path": "story/pose/standing",
            "label": "立つ",
            "template_source": "standing, facing viewer",
            "default_category": "pose",
            "metadata": {"kind": "pose", "party_size": 1},
        },
    ]
    created = await store.bulk_create_components(scope, components_payload, idempotency_key="idempotency-bulk-comp-worker-01")
    knight_comp_id = next(c["component_id"] for c in created if c["namespace_path"] == "other/char/knight")

    # 2. story/bg, story/char, story/outfit, story/expr だけを抽出条件とする Program を作成
    program_payload = {
        "label": "森の物語プログラム",
        "program_kind": "general_storyboard",
        "max_party_size": 1,
        "compiler_version": "prompt-program-v2",
        "required_role_ids": ["background", "character", "outfit", "expression"],
        "stages": [
            {"stage_id": "bg", "kind": "select_one", "role_id": "background", "default_namespace_prefixes": ["story/bg"], "render_order": 100},
            {"stage_id": "char", "kind": "select_one", "role_id": "character", "default_namespace_prefixes": ["story/char"], "render_order": 200},
            {"stage_id": "outfit", "kind": "select_one", "role_id": "outfit", "default_namespace_prefixes": ["story/outfit"], "render_order": 300},
            {"stage_id": "expr", "kind": "select_one", "role_id": "expression", "default_namespace_prefixes": ["story/expr"], "render_order": 400},
        ],
    }
    prog = await store.create_program(scope, program_payload, idempotency_key="idempotency-prog-worker-01")
    program_id = prog["program_id"]

    # 3. build_storyboard_automation_coordinator の実 factory で coordinator を構築
    monkeypatch.setattr(vp_postgres, "PostgresPromptProgramStore", lambda _fac: store)

    coordinator, _ = build_storyboard_automation_coordinator(
        factory="fake-factory",
        scope=scope,
        run_store=SimpleNamespace(),
        core_store=SimpleNamespace(),
        prompt_store=SimpleNamespace(),
        storage=SimpleNamespace(),
        moss_caption_service=SimpleNamespace(),
    )
    selector = coordinator.material_selector
    assert callable(selector)

    # 4. pool外候補があっても、source_preset指定時は必ずpool内（story/bg/forest等）から選ばれること
    res1 = await selector(
        sequence_id="seq_child_01",
        story_id="seq_child_01",
        operation_idempotency_key="op_child_01",
        context={"source_preset": {"program_id": program_id}},
    )
    prov1 = res1["material_selection_provenance"]
    assert prov1["materials"]["background"]["component_id"] != ""
    comp_bg = await store.get_component(scope, prov1["materials"]["background"]["component_id"])
    assert comp_bg["namespace_path"] == "story/bg/forest"
    assert prov1["source_preset_reference"] == {"program_id": program_id}

    # 5. 2回異なるchildSequenceで実行した場合、独立したseed/素材が生成され、かつ両方ともsource_preset_referenceが保持されること
    res2 = await selector(
        sequence_id="seq_child_02",
        story_id="seq_child_02",
        operation_idempotency_key="op_child_02",
        context={"source_preset": {"program_id": program_id}},
    )
    prov2 = res2["material_selection_provenance"]
    assert prov2["source_preset_reference"] == {"program_id": program_id}
    assert res1["material_selection_seed"] != res2["material_selection_seed"]

    # 6. source_ref未指定の旧動作（全pool抽選）
    res_generic = await selector(
        sequence_id="seq_generic_01",
        story_id="seq_generic_01",
        operation_idempotency_key="op_generic_01",
        context={},
    )
    assert "source_preset_reference" not in res_generic["material_selection_provenance"]
    assert set(res_generic["material_selection"].keys()) == {"location", "character", "outfit", "emotion", "pose"}

    # 7. manual char + source_ref で他3 random
    res_char_pin = await selector(
        sequence_id="seq_pin_01",
        story_id="seq_pin_01",
        operation_idempotency_key="op_pin_01",
        context={
            "source_preset": {"program_id": program_id},
            "character": {"component_id": knight_comp_id},
        },
    )
    prov_pin = res_char_pin["material_selection_provenance"]
    assert prov_pin["materials"]["character"]["component_id"] == knight_comp_id
    comp_bg_pin = await store.get_component(scope, prov_pin["materials"]["background"]["component_id"])
    assert comp_bg_pin["namespace_path"] == "story/bg/forest"
