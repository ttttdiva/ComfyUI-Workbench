from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

PATH = Path(__file__).resolve().parents[2] / 'scripts' / 'video-native-vae-stage.py'
spec = importlib.util.spec_from_file_location('native_stage_cli', PATH)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)


class Session:
    async def __aenter__(self): return self
    async def __aexit__(self, *_): pass
    def begin(self): return self


def args(**changes):
    values = dict(mode='FL2VA', official_workflow_id='wfv_official01', official_render_id='rpf_official01',
                  official_video_id='vpf_official01', official_hash='a' * 64, stage=False)
    values.update(changes)
    return SimpleNamespace(**values)


def scope():
    return SimpleNamespace(workspace_id='wsp_test', project_id='prj_test', can_admin=lambda: True)


def test_ids_are_stable_scoped_and_mode_specific():
    initial = cli._candidate_ids(scope(), args())
    assert initial == cli._candidate_ids(scope(), args())
    assert initial != cli._candidate_ids(scope(), args(mode='I2VA'))
    assert initial != cli._candidate_ids(SimpleNamespace(workspace_id='other', project_id='prj_test'), args())
    epoch = cli._candidate_ids(scope(), args(candidate_epoch='provider-float-v2'))
    assert epoch != initial
    assert epoch == cli._candidate_ids(scope(), args(candidate_epoch='provider-float-v2'))
    with pytest.raises(ValueError):
        cli._candidate_ids(scope(), args(candidate_epoch='unknown'))


@pytest.mark.asyncio
async def test_plan_is_read_only_and_no_graph_output(monkeypatch):
    plan = {'graph_hash': 'b' * 64, 'api_graph': {'secret': 'never print'}, 'definition': {}}
    monkeypatch.setattr(cli, 'inspect_plan', AsyncMock(return_value=(plan, None, None, 'rpf_new', 'vpf_new', 'key')))
    registry = SimpleNamespace(create_definition=AsyncMock())
    result = await cli.run(Session, registry, scope(), args())
    assert result['status'] == 'READY_TO_STAGE'
    assert 'api_graph' not in str(result) and 'never print' not in str(result)
    registry.create_definition.assert_not_awaited()


@pytest.mark.asyncio
async def test_existing_variant_is_not_registered_again(monkeypatch):
    plan = {'graph_hash': 'b' * 64}
    existing = {'workflow_version_id': 'wfv_existing', 'video_enabled': False}
    monkeypatch.setattr(cli, 'inspect_plan', AsyncMock(return_value=(plan, 'wfv_existing', existing, 'rpf_new', 'vpf_new', 'key')))
    registry = SimpleNamespace(create_definition=AsyncMock())
    result = await cli.run(Session, registry, scope(), args(stage=True))
    assert result['existing'] == existing
    registry.create_definition.assert_not_awaited()


@pytest.mark.asyncio
async def test_stage_registers_then_uses_strict_operator(monkeypatch):
    import generation_studio.h3_native_vae_operator as op
    plan = {'graph_hash': 'b' * 64, 'api_graph': {'node': {}}, 'definition': {'name': 'test'}}
    monkeypatch.setattr(cli, 'inspect_plan', AsyncMock(return_value=(plan, None, None, 'rpf_new', 'vpf_new', 'key')))
    stage = AsyncMock(return_value={'status': 'STAGED_DISABLED_UNVERIFIED', 'selector_id': 'sel_test'})
    monkeypatch.setattr(op, 'stage_native_variant', stage)
    registry = SimpleNamespace(create_definition=AsyncMock(return_value={'compiled_graph_hash': 'b' * 64, 'workflow_version_id': 'wfv_new'}))
    result = await cli.run(Session, registry, scope(), args(stage=True))
    assert result['status'] == 'STAGED_DISABLED_UNVERIFIED'
    assert stage.await_args.kwargs['proven_roles'] == ['first_frame', 'last_frame']
    assert registry.create_definition.await_args.kwargs['idempotency_key'] == 'key'


@pytest.mark.asyncio
async def test_wrong_registry_hash_never_stages(monkeypatch):
    import generation_studio.h3_native_vae_operator as op
    plan = {'graph_hash': 'b' * 64, 'api_graph': {}, 'definition': {}}
    monkeypatch.setattr(cli, 'inspect_plan', AsyncMock(return_value=(plan, None, None, 'rpf_new', 'vpf_new', 'key')))
    stage = AsyncMock()
    monkeypatch.setattr(op, 'stage_native_variant', stage)
    registry = SimpleNamespace(create_definition=AsyncMock(return_value={'compiled_graph_hash': 'wrong'}))
    with pytest.raises(ValueError, match='hash'):
        await cli.run(Session, registry, scope(), args(stage=True))
    stage.assert_not_awaited()

@pytest.mark.asyncio
async def test_postgres_stage_then_read_only_replay(pg_native):
    from generation_studio.models import WorkflowCapability, RenderProfileRecord, VideoProfileRecord
    from generation_studio.workflow import PostgresWorkflowRegistry
    from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph
    factory, current_scope = pg_native
    registry = PostgresWorkflowRegistry(factory)
    official = await registry.create_definition(current_scope, {
        'name': 'Native official', 'output_slots': ['video'],
        'required_models': ['minimax_h3_video_vae_fp16.safetensors'], 'api_graph': h3_native_t2va_graph()},
        idempotency_key='stage-cli-official')
    wid, digest = official['workflow_version_id'], official['compiled_graph_hash']
    async with factory() as session, session.begin():
        session.add(WorkflowCapability(id='wfc_cli_native', workflow_version_id=wid, capability='runtime_smoke',
            available=True, evidence_json={'status': 'verified', 'source_hash': digest, 'compiled_graph_hash': digest}))
        session.add(RenderProfileRecord(id='rpf_cli_native', workspace_id=current_scope.workspace_id,
            project_id=current_scope.project_id, label='Official', workflow_version_id=wid, enabled=True,
            verification='verified', required_models_json=[], required_custom_nodes_json=[], capability_ids_json=['cap_test'], evidence_json={}))
        session.add(VideoProfileRecord(id='vpf_cli_native', workspace_id=current_scope.workspace_id,
            project_id=current_scope.project_id, label='Official', workflow_selector_id='selector', workflow_version_id=wid,
            render_profile_id='rpf_cli_native', supported_binding_roles_json=[], verification='verified', enabled=True))
    request = args(mode='T2VA', official_workflow_id=wid, official_render_id='rpf_cli_native',
                   official_video_id='vpf_cli_native', official_hash=digest)
    plan = await cli.run(factory, registry, current_scope, request)
    assert plan['status'] == 'READY_TO_STAGE'
    request.stage = True
    staged = await cli.run(factory, registry, current_scope, request)
    assert staged['status'] == 'STAGED_DISABLED_UNVERIFIED'
    replay = await cli.run(factory, registry, current_scope, request)
    assert replay['status'] == 'ALREADY_EXISTS'
    assert replay['existing']['workflow_version_id'] == staged['workflow_version_id']
    assert replay['existing']['video_enabled'] is False
    epoch = args(mode='T2VA', official_workflow_id=wid, official_render_id='rpf_cli_native',
                 official_video_id='vpf_cli_native', official_hash=digest, candidate_epoch='provider-float-v2', stage=True)
    fresh = await cli.run(factory, registry, current_scope, epoch)
    assert fresh['status'] == 'STAGED_DISABLED_UNVERIFIED'
    assert fresh['workflow_version_id'] != staged['workflow_version_id']
    assert fresh['variant_graph_hash'] == staged['variant_graph_hash']
    assert (await cli.run(factory, registry, current_scope, epoch))['existing']['workflow_version_id'] == fresh['workflow_version_id']
    assert (await cli.run(factory, registry, current_scope, request))['existing']['workflow_version_id'] == staged['workflow_version_id']
    async with factory() as session, session.begin():
        render = await session.get(RenderProfileRecord, staged['render_profile_id'])
        video = await session.get(VideoProfileRecord, staged['video_profile_id'])
        render.enabled = video.enabled = True
        render.verification = video.verification = 'verified'
        render.capability_ids_json = ['cap_test']
        render.evidence_json = {**render.evidence_json, 'h3_vae_runtime_proof': {'status': 'verified'}}
    promoted = await cli.run(factory, registry, current_scope, request)
    assert promoted['status'] == 'ALREADY_EXISTS'
    assert promoted['existing']['video_enabled'] is True
    async with factory() as session, session.begin():
        video = await session.get(VideoProfileRecord, staged['video_profile_id'])
        video.enabled = False
    with pytest.raises(ValueError, match='profile'):
        await cli.run(factory, registry, current_scope, request)


from tests.h3_contract.test_h3_native_vae_postgres import pg_native
