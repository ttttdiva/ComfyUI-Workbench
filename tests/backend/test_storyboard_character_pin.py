"""人物固定と既存抽選の境界を検証する。"""
import pytest
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id

from generation_studio.storyboard_character_pin import draw_with_character_pin
from generation_studio.storyboard_materials import StoryboardMaterialRole, draw_storyboard_materials
from generation_studio.variation_program_postgres import PromptProgramNotFound

def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_storyboard_materials",
        session_id="ses_storyboard_materials",
        workspace_id="wsp_storyboard_materials",
        project_id="prj_storyboard_materials",
        role=MembershipRole.OWNER,
    )


def _row(role: str, suffix: str, *, scope: ScopeContext | None = None, status: str = "active") -> dict:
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
            "metadata": {"kind": "generic"},
            "compatibility": {},
            "checksum": (suffix[0] if suffix else "a") * 64,
            "immutable": True,
        },
        "revisions": [],
    }


class _MaterialStore:
    def __init__(self, *, include_foreign: bool = False, missing_role: str | None = None) -> None:
        self.include_foreign = include_foreign
        self.missing_role = missing_role

    async def list_components(self, scope, **kwargs):
        role = kwargs.get("role_id")
        if role == self.missing_role:
            return []
        rows = [_row(role, "a"), _row(role, "b")] if role else []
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


class Store(_MaterialStore):
    async def get_component_revision(self, scope, revision_id):
        for suffix in ('a', 'b'):
            row = _row('character', suffix)
            if row['latest_revision_id'] == revision_id:
                return row['latest_revision']
        raise PromptProgramNotFound('revision not found')

@pytest.mark.asyncio
async def test_pin_preserves_other_draws_and_replay():
    store, scope = Store(), _scope()
    args = dict(story_id='story-1', selection_seed=31)
    baseline = await draw_storyboard_materials(store, scope, **args)
    pinned = await draw_with_character_pin(store, scope, component_revision_id='vpcr_character_b_r1', **args)
    replay = await draw_with_character_pin(store, scope, component_id='vpc_character_b', component_revision_id='vpcr_character_b_r1', **args)
    assert pinned == replay
    assert pinned.materials[StoryboardMaterialRole.CHARACTER].component_id == 'vpc_character_b'
    assert pinned.materials[StoryboardMaterialRole.CHARACTER].component_revision_id == 'vpcr_character_b_r1'
    for role in StoryboardMaterialRole:
        if role != StoryboardMaterialRole.CHARACTER:
            assert pinned.materials[role] == baseline.materials[role]
    # 別storyは通常drawで固定状態が残らない。
    choices = { (await draw_storyboard_materials(store, scope, story_id=f'story-{n}', selection_seed=n)).materials[StoryboardMaterialRole.CHARACTER].component_id for n in range(20) }
    assert choices == {'vpc_character_a', 'vpc_character_b'}

@pytest.mark.asyncio
async def test_foreign_or_mismatched_reference_fails():
    store = Store(include_foreign=True)
    with pytest.raises(PromptProgramNotFound):
        await draw_with_character_pin(store, _scope(), component_id='vpc_character_foreign')
    with pytest.raises(PromptProgramNotFound):
        await draw_with_character_pin(store, _scope(), component_id='vpc_character_a', component_revision_id='vpcr_character_b_r1')

@pytest.mark.asyncio
async def test_catalog_reference_requires_one_scoped_component():
    class Catalog:
        async def get_character(self, scope, character_id):
            if character_id != 'chr_one':
                raise LookupError('character not found')
            return {'works': [{'work_id': 'work_one'}]}
    class CatalogComponents(Store):
        async def list_components(self, scope, **kwargs):
            rows = await super().list_components(scope, **kwargs)
            if kwargs.get('role_id') == 'character':
                rows[0]['namespace_path'] = 'character-catalog/chr_one/work_one'
                rows[0]['latest_revision']['namespace_path'] = rows[0]['namespace_path']
            return rows
    result = await draw_with_character_pin(CatalogComponents(), _scope(), character_catalog_id='chr_one', catalog_store=Catalog(), selection_seed=1)
    assert result.materials[StoryboardMaterialRole.CHARACTER].component_id == 'vpc_character_a'
    with pytest.raises(LookupError):
        await draw_with_character_pin(CatalogComponents(), _scope(), character_catalog_id='chr_foreign', catalog_store=Catalog())


def test_http_pin_and_start_persist_reference_for_resume():
    from types import SimpleNamespace
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from apps.api.storyboard_material_routes import create_storyboard_material_router
    from apps.api.sequence_routes import create_sequence_router
    from tests.backend.test_storyboard_automation import _service

    scope = _scope()
    store = Store(include_foreign=True)
    service, sequence_id = _service()
    app = FastAPI()
    app.state.studio = SimpleNamespace(variation_program_store=store, character_catalog_store=None)
    app.include_router(create_storyboard_material_router(store, lambda: scope))
    from tests.backend.test_storyboard_planner import _proposal
    class Planner:
        async def plan_async(self, sequence, **kwargs):
            return _proposal(sequence.id, sequence.revision, count=3)
    app.include_router(create_sequence_router(service, auth_dependency=lambda _request: scope, storyboard_planner=Planner()))
    client = TestClient(app)
    pin = {'component_id': 'vpc_character_b', 'component_revision_id': 'vpcr_character_b_r1'}
    response = client.post('/api/v1/storyboard-materials/random', json={'character': pin})
    assert response.status_code == 200, response.text
    assert response.json()['materials']['character']['component_revision_id'] == pin['component_revision_id']
    assert client.post('/api/v1/storyboard-materials/random', json={'character': {'component_id': 'vpc_character_foreign'}}).status_code == 404
    assert client.post('/api/v1/storyboard-materials/random', json={'character': {'component_id': 'vpc_character_a', 'component_revision_id': pin['component_revision_id']}}).status_code == 404
    body = {'operation_idempotency_key': 'pin-start-0001', 'planner_direction': '朝の旅', 'planner_scene_count': 3, 'character': pin}
    started = client.post(f'/api/v1/sequences/{sequence_id}/automation/start', json=body)
    assert started.status_code == 202, started.text
    state = started.json()
    assert state['config']['material_selection']['character']['component_revision_id'] == pin['component_revision_id']
    assert state['config']['material_selection_provenance']['character_reference'] == pin
    assert state['config']['planner_context'] is not None
    assert state['config']['planner_context']['character_id'] is None
    assert state['config']['planner_context']['identity_component_refs'][0]['component_id'] == pin['component_id']
    assert state['config']['planner_context']['identity_component_refs'][0]['component_revision_id'] == pin['component_revision_id']
    resumed = client.post(f'/api/v1/sequences/{sequence_id}/automation/resume', json={})
    assert resumed.status_code == 202, resumed.text
    assert resumed.json()['config']['material_selection']['character']['component_revision_id'] == pin['component_revision_id']
    body['character'] = {'component_id': 'vpc_character_a'}
    assert client.post(f'/api/v1/sequences/{sequence_id}/automation/start', json=body).status_code == 409


@pytest.mark.asyncio
async def test_pin_scoped_revision_with_postgres_null_stable_fields():
    class PostgresShape(Store):
        async def get_component_revision(self, scope, revision_id):
            row = dict(await super().get_component_revision(scope, revision_id))
            row.update(role_id=None, namespace_path='', component_kind='selectable', status='active')
            return row
    result = await draw_with_character_pin(PostgresShape(), _scope(), story_id='pin-pg-shape',
        selection_seed=31, component_id='vpc_character_b', component_revision_id='vpcr_character_b_r1')
    assert result.materials[StoryboardMaterialRole.CHARACTER].component_revision_id == 'vpcr_character_b_r1'
    assert result.materials[StoryboardMaterialRole.CHARACTER].namespace_path == 'storyboard/character/b'


@pytest.mark.asyncio
async def test_character_pin_draw_preserves_component_and_guarantees_zero_store_mutations():
    """人物固定抽選がID/revisionを保持し、素材storeの変更メソッドを一切呼び出さないことを検証する。"""
    class SpyMutationStore(Store):
        def __init__(self) -> None:
            super().__init__()
            self.mutation_calls: list[tuple[str, tuple, dict]] = []

        async def create_component(self, *args, **kwargs):
            self.mutation_calls.append(("create_component", args, kwargs))
            raise AssertionError("create_component must not be called during lottery")

        async def update_component(self, *args, **kwargs):
            self.mutation_calls.append(("update_component", args, kwargs))
            raise AssertionError("update_component must not be called during lottery")

        async def create_component_revision(self, *args, **kwargs):
            self.mutation_calls.append(("create_component_revision", args, kwargs))
            raise AssertionError("create_component_revision must not be called during lottery")

        async def update_component_revision(self, *args, **kwargs):
            self.mutation_calls.append(("update_component_revision", args, kwargs))
            raise AssertionError("update_component_revision must not be called during lottery")

        async def replace_component(self, *args, **kwargs):
            self.mutation_calls.append(("replace_component", args, kwargs))
            raise AssertionError("replace_component must not be called during lottery")

    store = SpyMutationStore()
    scope = _scope()
    pinned = await draw_with_character_pin(
        store,
        scope,
        component_id="vpc_character_b",
        component_revision_id="vpcr_character_b_r1",
        story_id="story-zero-mutation",
        selection_seed=42,
    )

    # 1. 指定されたキャラIDとrevisionが厳密に保持されていること
    assert pinned.materials[StoryboardMaterialRole.CHARACTER].component_id == "vpc_character_b"
    assert pinned.materials[StoryboardMaterialRole.CHARACTER].component_revision_id == "vpcr_character_b_r1"
    assert pinned.materials[StoryboardMaterialRole.CHARACTER].revision == 1

    # 2. 他の3 role (background, outfit, expression) が選ばれていること
    assert set(pinned.materials) == set(StoryboardMaterialRole)

    # 3. 素材storeのmutationメソッド呼出が0件であること
    assert store.mutation_calls == []

    # 4. 返却DTOに本文列 (template_source 等) が露出・混入していないこと
    char_ref_dict = pinned.materials[StoryboardMaterialRole.CHARACTER].model_dump()
    assert "template_source" not in char_ref_dict
    assert "negative_template_source" not in char_ref_dict
