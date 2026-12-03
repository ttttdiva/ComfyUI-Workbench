"""Native H3 VAE staging against an isolated, retained PostgreSQL cluster."""
from __future__ import annotations

import os
import socket
import subprocess
import uuid
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy import MetaData

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.h3_native_vae_operator import build_native_registration, stage_native_variant
from generation_studio.models import (Base, Principal, Project, Workspace, WorkflowVersion,
    WorkflowCapability, RenderProfileRecord, VideoProfileRecord)
from generation_studio.workflow import PostgresWorkflowRegistry
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph

ROOT = Path(__file__).resolve().parents[2]

@pytest.fixture
async def pg_native(request):
    bindir = Path(os.environ.get('PROGRAMFILES', 'C:/Program Files')) / 'PostgreSQL/16/bin'
    if not (bindir / 'initdb.exe').is_file():
        pytest.skip('PostgreSQL 16 binaries unavailable')
    owned = ROOT / '.runtime' / ('h3_native_vae_pg_' + uuid.uuid4().hex)
    owned.mkdir(parents=True)
    tmp = owned / 'tmp'
    tmp.mkdir()
    env = dict(os.environ, TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp))
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    def run(*args):
        return subprocess.run([str(bindir / (args[0] + '.exe')), *map(str, args[1:])],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, cwd=owned, creationflags=flags)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    run('initdb', '-D', owned / 'data', '-U', 'postgres', '--auth-host=trust', '--auth-local=trust', '--no-locale', '--encoding=UTF8')
    engine = None
    try:
        run('pg_ctl', '-D', owned / 'data', '-o', f'-p {port} -h 127.0.0.1', '-l', owned / 'server.log', '-w', 'start')
        engine = create_async_engine(f'postgresql+asyncpg://postgres@127.0.0.1:{port}/postgres')
        if ('FL2VA' in request.node.name or
                request.node.name.startswith(('test_native_registry_verified_promotion_and_resolve[T2VA',
                                              'test_native_registry_verified_promotion_and_resolve[I2VA'))):
            from tests.video_contract.test_video_truevision_provision_postgres import _migrate
            await _migrate(engine)
        else:
            async with engine.begin() as connection:
                metadata = MetaData()
                for name in ('principals', 'workspaces', 'projects', 'workflow_definitions', 'workflow_versions', 'workflow_capabilities', 'idempotency_keys', 'render_profiles', 'video_profiles', 'video_capabilities'):
                    Base.metadata.tables[name].to_metadata(metadata)
                await connection.run_sync(metadata.create_all)
        factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
        scope = ScopeContext(principal_id='prn_nativepg01', session_id='ses_nativepg01',
            workspace_id='wsp_nativepg01', project_id='prj_nativepg01', role=MembershipRole.OWNER)
        async with factory() as session, session.begin():
            session.add(Principal(id=scope.principal_id, display_name='Native PG QA'))
            session.add(Workspace(id=scope.workspace_id, name='Native PG QA'))
            await session.flush()
            session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name='Native PG QA'))
        yield factory, scope
    finally:
        if engine is not None:
            await engine.dispose()
        if (owned / 'data' / 'postmaster.pid').exists():
            run('pg_ctl', '-D', owned / 'data', 'stop', '-m', 'fast', '-w')


@pytest.mark.asyncio
@pytest.mark.parametrize('roles', [['first_frame'], ['last_frame'], ['first_frame', 'last_frame'], ['unexpected']])
async def test_native_staging_rejects_wrong_roles_without_rows(pg_native, roles):
    factory, scope = pg_native
    registry = PostgresWorkflowRegistry(factory)
    source = await registry.create_definition(scope, {'name': 'Native official', 'output_slots': ['video'],
        'required_models': ['minimax_h3_video_vae_fp16.safetensors'], 'api_graph': h3_native_t2va_graph()},
        idempotency_key='native-official')
    wid = source['workflow_version_id']
    async with factory() as session, session.begin():
        session.add(WorkflowCapability(id='wfc_nativepg01', workflow_version_id=wid, capability='runtime_smoke',
            available=True, evidence_json={'status': 'verified', 'source_hash': source['compiled_graph_hash'],
                                          'compiled_graph_hash': source['compiled_graph_hash']}))
        session.add(RenderProfileRecord(id='rpf_nativepg01', workspace_id=scope.workspace_id,
            project_id=scope.project_id, label='Official', workflow_version_id=wid, enabled=True,
            verification='verified', required_models_json=[], required_custom_nodes_json=[], capability_ids_json=[], evidence_json={}))
        session.add(VideoProfileRecord(id='vpf_nativepg01', workspace_id=scope.workspace_id,
            project_id=scope.project_id, label='Official', workflow_selector_id='selector', workflow_version_id=wid,
            render_profile_id='rpf_nativepg01', supported_binding_roles_json=['first_frame', 'last_frame'],
            verification='verified', enabled=True))
    async with factory() as session:
        official = await session.get(WorkflowVersion, wid)
        plan = build_native_registration(official, official_render_profile_id='rpf_nativepg01', mode='T2VA')
    candidate = await registry.create_definition(scope, {'definition': plan['definition'], 'api_graph': plan['api_graph']},
                                                  idempotency_key='native-candidate')
    async with factory() as session:
        with pytest.raises(ValueError, match='roles'):
            async with session.begin():
                await stage_native_variant(session, scope, official_workflow_id=wid,
                    official_render_id='rpf_nativepg01', official_video_id='vpf_nativepg01',
                    official_hash=source['compiled_graph_hash'], mode='T2VA',
                    workflow_id=candidate['workflow_version_id'], render_id='rpf_candidate01',
                    video_id='vpf_candidate01', proven_roles=roles)
    async with factory() as session:
        assert await session.get(RenderProfileRecord, 'rpf_candidate01') is None
        assert await session.get(VideoProfileRecord, 'vpf_candidate01') is None



@pytest.mark.asyncio
async def test_native_stage_transaction_rollback_and_commit(pg_native):
    factory, scope = pg_native
    registry = PostgresWorkflowRegistry(factory)
    source = await registry.create_definition(scope, {'name': 'Native official', 'output_slots': ['video'],
        'required_models': ['minimax_h3_video_vae_fp16.safetensors'], 'api_graph': h3_native_t2va_graph()},
        idempotency_key='native-official-commit')
    wid = source['workflow_version_id']
    async with factory() as session, session.begin():
        session.add(WorkflowCapability(id='wfc_nativepg01', workflow_version_id=wid, capability='runtime_smoke',
            available=True, evidence_json={'status': 'verified', 'source_hash': source['compiled_graph_hash'],
                                          'compiled_graph_hash': source['compiled_graph_hash']}))
        session.add(RenderProfileRecord(id='rpf_nativepg01', workspace_id=scope.workspace_id,
            project_id=scope.project_id, label='Official', workflow_version_id=wid, enabled=True,
            verification='verified', required_models_json=[], required_custom_nodes_json=[], capability_ids_json=[], evidence_json={}))
        session.add(VideoProfileRecord(id='vpf_nativepg01', workspace_id=scope.workspace_id,
            project_id=scope.project_id, label='Official', workflow_selector_id='selector', workflow_version_id=wid,
            render_profile_id='rpf_nativepg01', supported_binding_roles_json=[], verification='verified', enabled=True))
    async with factory() as session:
        official = await session.get(WorkflowVersion, wid)
        plan = build_native_registration(official, official_render_profile_id='rpf_nativepg01', mode='T2VA')
    candidate = await registry.create_definition(scope, {'definition': plan['definition'], 'api_graph': plan['api_graph']},
                                                  idempotency_key='native-candidate-commit')
    args = dict(official_workflow_id=wid, official_render_id='rpf_nativepg01', official_video_id='vpf_nativepg01',
        official_hash=source['compiled_graph_hash'], mode='T2VA', workflow_id=candidate['workflow_version_id'],
        render_id='rpf_candidate01', video_id='vpf_candidate01', proven_roles=[])
    async with factory() as session:
        with pytest.raises(RuntimeError, match='rollback'):
            async with session.begin():
                await stage_native_variant(session, scope, **args)
                await session.flush()
                raise RuntimeError('rollback')
    async with factory() as session:
        assert await session.get(RenderProfileRecord, args['render_id']) is None
        assert await session.get(VideoProfileRecord, args['video_id']) is None
    async with factory() as session, session.begin():
        result = await stage_native_variant(session, scope, **args)
        assert result['status'] == 'STAGED_DISABLED_UNVERIFIED'
    async with factory() as session:
        render = await session.get(RenderProfileRecord, args['render_id'])
        video = await session.get(VideoProfileRecord, args['video_id'])
        assert render.workflow_version_id == candidate['workflow_version_id']
        assert video.workflow_selector_id == result['selector_id']
        assert render.enabled is False and video.enabled is False
        assert render.verification == video.verification == 'unverified'

@pytest.mark.asyncio
@pytest.mark.parametrize(('mode', 'roles', 'reverse'), [('T2VA', [], False), ('T2VA', [], True),
    ('I2VA', ['first_frame'], False), ('RF2VA', ['reference_picture'], False),
    ('FL2VA', ['first_frame', 'last_frame'], False), ('FL2VA', ['first_frame', 'last_frame'], True)])
async def test_native_registry_verified_promotion_and_resolve(pg_native, monkeypatch, mode, roles, reverse):
    import copy
    import hashlib
    import generation_studio.comfy as comfy
    import generation_studio.h3_vae_runtime_proof as proof_module
    from generation_studio.h3_native_vae_operator import promote_native_variant
    from generation_studio.h3_video_vae import video_vae_filename
    from generation_studio.models import VideoCapabilityRecord
    from generation_studio.video import PostgresVideoWorkflowRegistry
    from generation_studio.video_media import VideoMetadata
    from generation_studio.workflow import _graph_class_types, _graph_model_selectors
    from tests.h3_contract.h3_graph_fixtures import h3_native_rf2va_graph

    factory, scope = pg_native
    registry = PostgresWorkflowRegistry(factory)
    graph = h3_native_rf2va_graph() if mode == 'RF2VA' else h3_native_t2va_graph()
    model_id = comfy.comfy_unet_model_id(graph['1']['inputs']['unet_name'])
    source = await registry.create_definition(scope, {'name': 'Native official', 'output_slots': ['video'],
        'required_models': [video_vae_filename()], 'api_graph': graph}, idempotency_key='official')
    wid = source['workflow_version_id']
    official_smoke = {'status': 'verified', 'source_hash': source['compiled_graph_hash'],
                      'compiled_graph_hash': source['compiled_graph_hash']}
    if mode == 'FL2VA':
        from generation_studio.core import _workflow_selector_id
        from generation_studio.h3_native_fl2va_proof import _pins
        official_smoke['video_mode_evidence'] = {
            'schema_version': 'fl2va-runtime-evidence.v1', 'status': 'verified', 'receipt_status': 'succeeded',
            'receipt_id': 'official-proof', 'selector_id': _workflow_selector_id(wid, 'rpf_nativepg01'),
            'workflow_version_id': wid, 'compiled_graph_hash': source['compiled_graph_hash'],
            'model_id': model_id, 'model_filename': graph['1']['inputs']['unet_name'],
            'model_checksum': hashlib.sha256(b'test unet').hexdigest(), 'node_pins': _pins(graph),
            'first_frame_sha256': hashlib.sha256(b'official first').hexdigest(),
            'last_frame_sha256': hashlib.sha256(b'official last').hexdigest(),
            'output_sha256': hashlib.sha256(b'official output').hexdigest(),
            'output_metadata': {'mime_type': 'video/mp4', 'codec': 'h264', 'width': 1344, 'height': 768,
                                'frame_count': 124, 'fps': 24, 'duration_ms': 5167},
            'gpu_device': 'cuda:0', 'gpu_profile': 'rtx5090-h3-fl2va-short', 'mode': 'FL2VA'}
    async with factory() as session, session.begin():
        session.add(WorkflowCapability(id='wfc_nativepg01', workflow_version_id=wid, capability='runtime_smoke', available=True,
            evidence_json=official_smoke))
        session.add(VideoCapabilityRecord(id='vcp_nativepg01', workspace_id=scope.workspace_id, project_id=scope.project_id,
            name='text_to_video' if mode == 'T2VA' else 'image_to_video', label='Generation', kind='generation',
            enabled=True, verification='verified', workflow_selector_ids_json=['selector'] if reverse else [],
            workflow_version_ids_json=[wid] if reverse else [], render_profile_ids_json=['rpf_nativepg01'] if reverse else [],
            generation_model_ids_json=[model_id] if reverse else [], adapter_ids_json=['wad_nativepg01'] if reverse else []))
        session.add(RenderProfileRecord(id='rpf_nativepg01', workspace_id=scope.workspace_id, project_id=scope.project_id,
            label='Official', workflow_version_id=wid, enabled=True, verification='verified', required_models_json=[],
            required_custom_nodes_json=[], capability_ids_json=[] if reverse else ['vcp_nativepg01'], evidence_json={}))
        session.add(VideoProfileRecord(id='vpf_nativepg01', workspace_id=scope.workspace_id, project_id=scope.project_id,
            label='Official', workflow_selector_id='selector', workflow_version_id=wid, render_profile_id='rpf_nativepg01',
            supported_binding_roles_json=roles, generation_model_ids_json=[model_id], adapter_ids_json=['wad_nativepg01'],
            verification='verified', enabled=True))
    async with factory() as session:
        official = await session.get(WorkflowVersion, wid)
        plan = build_native_registration(official, official_render_profile_id='rpf_nativepg01', mode=mode)
    candidate = await registry.create_definition(scope, {'definition': plan['definition'], 'api_graph': plan['api_graph']}, idempotency_key='candidate')
    candidate_id = candidate['workflow_version_id']
    async with factory() as session, session.begin():
        staged = await stage_native_variant(session, scope, official_workflow_id=wid, official_render_id='rpf_nativepg01',
            official_video_id='vpf_nativepg01', official_hash=source['compiled_graph_hash'], mode=mode,
            workflow_id=candidate_id, render_id='rpf_candidate01', video_id='vpf_candidate01', proven_roles=roles)
    bound = copy.deepcopy(plan['api_graph'])
    bound['6']['inputs']['prompt'] = 'Technical proof.'
    if mode in ('I2VA', 'FL2VA'):
        for role in roles:
            bound['6']['inputs'][role] = ['__studio_h3_load_' + role, 0]
            bound['__studio_h3_load_' + role] = {'class_type': 'LoadImage', 'inputs': {'image': role + '.png'}}
    if mode == 'RF2VA':
        bound['6']['inputs']['ref_images.ref_image_0'] = ['__studio_h3_load_ref_image_0', 0]
        bound['__studio_h3_load_ref_image_0'] = {'class_type': 'LoadImage', 'inputs': {'image': 'reference.png'}}
    node = next(k for k, v in bound.items() if v['class_type'] == 'DaSiWa_EnhancedVideoCombine')
    ref = {'node_id': node, 'filename': 'proof.mp4', 'subfolder': 'codex_validation', 'type': 'output'}
    content = b'\x00\x00\x00\x18ftypisom' + b'\x00' * 20
    digest = hashlib.sha256(content).hexdigest()
    history = {'prompt': [1, 'proof01', bound, {}, [node]], 'status': {'completed': True, 'status_str': 'success'},
        'outputs': {node: {'images': [{k: v for k, v in ref.items() if k != 'node_id'}]}}}
    history['provider_graph_hash'] = comfy._history_provider_graph_hash(history)
    if mode == 'FL2VA':
        import io
        from PIL import Image
        from generation_studio.domain import RunStatus
        from generation_studio.h3_native_fl2va_bootstrap import create_native_fl2va_technical_run, get_native_fl2va_technical_proof
        from generation_studio.repository import PostgresRunStore
        from generation_studio.storage import CasStorage
        run_store = PostgresRunStore(factory)
        storage = CasStorage(ROOT / '.runtime' / ('h3_native_pg_cas_' + uuid.uuid4().hex))
        asset_bindings = []
        inputs = {}
        for role, color in [('first_frame', 'red'), ('last_frame', 'blue')]:
            image = io.BytesIO()
            Image.new('RGB', (16, 16), color).save(image, format='PNG')
            payload = image.getvalue()
            checksum = hashlib.sha256(payload).hexdigest()
            key = storage.object_key(checksum)
            path = storage.root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            asset_id = 'ast_native_' + role
            await run_store.create_asset(scope, {'asset_id': asset_id, 'workspace_id': scope.workspace_id,
                'project_id': scope.project_id, 'checksum': checksum, 'mime_type': 'image/png',
                'byte_size': len(payload), 'width': 16, 'height': 16, 'storage_key': key})
            asset_bindings.append({'role': role, 'source_type': 'asset', 'source_id': asset_id, 'source_checksum': checksum})
            staged_name = role + '_' + checksum[:24] + '.png'
            bound['__studio_h3_load_' + role]['inputs']['image'] = staged_name
            inputs[role] = {'asset_id': asset_id, 'checksum': checksum, 'staged_name': staged_name,
                            'mime_type': 'image/png', 'width': 16, 'height': 16}
        history['provider_graph_hash'] = comfy._history_provider_graph_hash(history)
        async with factory() as session, session.begin():
            technical_run = await create_native_fl2va_technical_run(session, scope, workflow_id=candidate_id,
                render_id='rpf_candidate01', video_id='vpf_candidate01', model_id=model_id,
                asset_bindings=asset_bindings, prompt='Technical proof.', seed=0,
                media_settings={'duration_ms': 5167, 'fps': 24, 'width': 1344, 'height': 768},
                idempotency_key='technical-fl2va', asset_store=run_store, storage=storage)
        technical = await get_native_fl2va_technical_proof(factory, scope, candidate_id,
            run_id=technical_run.run_id, run_key='technical-fl2va')
        claim = await run_store.claim_next(scope, 'worker_test')
        run_id, worker_id, fence, _ = claim
        assert run_id == technical_run.run_id
        await run_store.transition(scope, run_id, RunStatus.RUNNING, worker_id=worker_id, fencing_token=fence)
        initial = technical['initial_runtime_proof']
        pre_submit = {
            'workflow_version_id': candidate_id, 'render_profile_id': 'rpf_candidate01',
            'source_graph_hash': candidate['compiled_graph_hash'], 'provider_graph_hash': history['provider_graph_hash'],
            'model_id': model_id, 'model_sha256': hashlib.sha256(b'test unet').hexdigest(),
            'inputs': inputs, 'gpu_observation': {'gpu_device': 'cuda:0', 'gpu_profile': 'observed-server-config-' + 'a' * 64}}
        bad_roles = copy.deepcopy(pre_submit)
        del bad_roles['inputs']['last_frame']
        with pytest.raises(ValueError, match='roles'):
            await run_store.record_fl2va_pre_submit(scope, run_id, worker_id, fence, bad_roles)
        bad_model = {**pre_submit, 'model_id': 'gmd_wrongmodel01'}
        with pytest.raises(ValueError, match='run inputs'):
            await run_store.record_fl2va_pre_submit(scope, run_id, worker_id, fence, bad_model)
        bad_graph = {**pre_submit, 'source_graph_hash': '0' * 64}
        with pytest.raises(ValueError):
            await run_store.record_fl2va_pre_submit(scope, run_id, worker_id, fence, bad_graph)
        await run_store.record_fl2va_pre_submit(scope, run_id, worker_id, fence, pre_submit)
        # A crash after this commit must never permit a second submit attempt.
        from generation_studio.domain import InvalidTransition
        with pytest.raises(InvalidTransition, match='already exists'):
            await run_store.record_fl2va_pre_submit(scope, run_id, worker_id, fence, pre_submit)
        await registry.record_initial_proof_transport(scope, candidate_id, initial['proof_id'], run_key='technical-fl2va',
            run_id=run_id, graph_hash=history['provider_graph_hash'], state='submitting')
        with pytest.raises(InvalidTransition):
            await run_store.set_fl2va_prompt_id(scope, run_id, worker_id, fence, 'wrong', '0' * 64)
        await run_store.set_fl2va_prompt_id(scope, run_id, worker_id, fence, 'proof01', history['provider_graph_hash'])
        # Reconcile accepted prompt after a crash before Registry submitted is recorded.
        assert (await run_store.get_run(scope, run_id)).prompt_id == 'proof01'
        await registry.record_initial_proof_transport(scope, candidate_id, initial['proof_id'], run_key='technical-fl2va',
            run_id=run_id, graph_hash=history['provider_graph_hash'], state='submitted', prompt_id='proof01')
        await run_store.transition(scope, run_id, RunStatus.OUTPUT_PENDING, worker_id=worker_id, fencing_token=fence)
        from sqlalchemy import select
        from generation_studio.domain import ExecutionManifest
        from generation_studio.models import ExecutionManifest as ExecutionManifestRow
        async with factory() as session:
            manifest_row = await session.scalar(select(ExecutionManifestRow).where(ExecutionManifestRow.run_id == run_id))
            manifest = ExecutionManifest.model_validate(manifest_row.manifest_json)
        output_key = storage.object_key(digest)
        output_path = storage.root / output_key
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(content)
        result = await run_store.ingest_output(scope, run_id, worker_id, fence, manifest, {
            'asset_id': 'ast_native_output01', 'workspace_id': scope.workspace_id, 'project_id': scope.project_id,
            'checksum': digest, 'mime_type': 'video/mp4', 'byte_size': len(content), 'width': 1344, 'height': 768,
            'duration_ms': 5167, 'storage_key': output_key, 'source': 'test_fixture'})
        assert result.status == RunStatus.SUCCEEDED and result.output_version_id
    class Adapter:
        async def capabilities(self):
            return comfy.ComfyCapabilities('test', 'a' * 64, tuple(_graph_class_types(plan['api_graph'])),
                tuple(_graph_model_selectors(plan['api_graph'])), True, {'VAELoader': ('vae_name',)},
                {'VAELoader': {'vae_name': (video_vae_filename('seamless_anime'), 'minimax_h3_audio_vae_fp32.safetensors')}})
        fresh_capabilities = capabilities
        async def history(self, prompt_id): return history
        async def fetch_output(self, reference): return content
    adapter = Adapter()
    if mode == 'FL2VA':
        model_weight = ROOT / '.runtime' / ('h3_native_test_unet_' + uuid.uuid4().hex)
        model_weight.write_bytes(b'test unet')
        monkeypatch.setattr(comfy, 'reconstruct_diffusion_models_search_roots', lambda: [model_weight.parent])
        monkeypatch.setattr(comfy, 'resolve_comfy_diffusion_enum_file', lambda filename, roots: model_weight)
        monkeypatch.setattr(comfy, 'comfy_h3_unet_name_for_model', lambda selected, caps, **kwargs: graph['1']['inputs']['unet_name'] if selected == model_id else None)
    evidence = {'prompt_id': 'proof01', 'source_hash': candidate['compiled_graph_hash'],
        'compiled_graph_hash': candidate['compiled_graph_hash'], 'output_reference': ref, 'output_sha256': digest}
    await registry.verify(scope, candidate_id, evidence, adapter=adapter, idempotency_key='candidate-verify')
    from generation_studio.domain import DomainError, IdempotencyConflict
    with pytest.raises(IdempotencyConflict):
        await registry.verify(scope, candidate_id, {**evidence, 'prompt_id': 'other'}, adapter=adapter,
                              idempotency_key='candidate-verify')
    weight = ROOT / '.runtime' / ('h3_native_test_weight_' + uuid.uuid4().hex)
    weight.write_bytes(b'test weight')
    monkeypatch.setattr(comfy, 'reconstruct_vae_search_roots', lambda: [weight.parent])
    monkeypatch.setattr(comfy, 'resolve_comfy_vae_enum_file', lambda filename, roots: weight)
    monkeypatch.setattr(proof_module, 'SEAMLESS_VAE_SHA256', hashlib.sha256(b'test weight').hexdigest())
    if mode == 'FL2VA':
        import generation_studio.h3_native_fl2va_proof as fl2va_proof
        async def observed(_adapter):
            return {'gpu_device': 'cuda:0', 'gpu_profile': 'observed-server-config-' + 'a' * 64}
        monkeypatch.setattr(fl2va_proof, 'capture_observed_comfy_config', observed)
        monkeypatch.setattr(fl2va_proof, '_probe_native_video_timing', lambda storage, checksum, frames: 5167)
    async def probe(payload):
        return VideoMetadata(checksum=digest, byte_size=len(payload), mime_type='video/mp4', width=1344, height=768,
                             duration_ms=5167, frame_rate=24, video_codec='h264', probe_source='ffprobe')
    if mode in {'T2VA', 'I2VA'}:
        # A generic smoke is not the scoped technical Run/fenced model proof.
        async with factory() as session:
            with pytest.raises(DomainError):
                async with session.begin():
                    await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                        video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=None)
        return
    async with factory() as session:
        with pytest.raises(DomainError, match='definition hash'):
            async with session.begin():
                row = await session.get(WorkflowVersion, candidate_id)
                tampered = copy.deepcopy(row.studio_definition_json)
                tampered['runtime_bindings']['video_vae_id'] = 'official'
                row.studio_definition_json = tampered
                await session.flush()
                await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                    video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=storage if mode == 'FL2VA' else None)
    expected_weight_sha = proof_module.SEAMLESS_VAE_SHA256
    monkeypatch.setattr(proof_module, 'SEAMLESS_VAE_SHA256', '1' * 64)
    async with factory() as session:
        with pytest.raises(ValueError, match='checksum mismatch'):
            async with session.begin():
                await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                    video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=storage if mode == 'FL2VA' else None)
    async with factory() as session:
        assert not (await session.get(RenderProfileRecord, 'rpf_candidate01')).enabled
        assert not (await session.get(VideoProfileRecord, 'vpf_candidate01')).enabled
    monkeypatch.setattr(proof_module, 'SEAMLESS_VAE_SHA256', expected_weight_sha)
    if mode in ('T2VA', 'I2VA'):
        # A mock Registry smoke alone is no longer a technical Run proof.
        # Keep these legacy fixtures fail-closed until a real fenced Run and
        # its CAS evidence are supplied; do not invent a successful receipt.
        async with factory() as session:
            with pytest.raises(ValueError, match='native technical Run missing'):
                async with session.begin():
                    await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                        video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=None)
        async with factory() as session:
            assert not (await session.get(RenderProfileRecord, 'rpf_candidate01')).enabled
            assert not (await session.get(VideoProfileRecord, 'vpf_candidate01')).enabled
        return
    if mode == 'FL2VA':
        from sqlalchemy import select
        from generation_studio.models import Run, RunEvent
        async with factory() as session:
            with pytest.raises(ValueError):
                async with session.begin():
                    linked_run = await session.get(Run, run_id)
                    linked_run.output_version_id = None
                    await session.flush()
                    await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                        video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=storage)
        async with factory() as session:
            with pytest.raises(ValueError):
                async with session.begin():
                    event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run_id,
                        RunEvent.event_type == 'run.h3_fl2va_pre_submit').with_for_update())
                    tampered = copy.deepcopy(event.payload_json)
                    tampered['inputs']['first_frame']['checksum'] = '0' * 64
                    event.payload_json = tampered
                    await session.flush()
                    await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                        video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=storage)
        original_fetch = adapter.fetch_output
        async def wrong_output(_reference): return b'not the verified output'
        adapter.fetch_output = wrong_output
        async with factory() as session:
            with pytest.raises(ValueError, match='checksum mismatch'):
                async with session.begin():
                    await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                        video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=storage)
        adapter.fetch_output = original_fetch
    if reverse:
        async with factory() as session:
            with pytest.raises(ValueError, match='native verified capabilities missing'):
                async with session.begin():
                    capability = await session.get(VideoCapabilityRecord, 'vcp_nativepg01')
                    capability.adapter_ids_json = ['wad_other']
                    await session.flush()
                    await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
                        video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=storage)
        async with factory() as session:
            assert not (await session.get(RenderProfileRecord, 'rpf_candidate01')).enabled
            assert not (await session.get(VideoProfileRecord, 'vpf_candidate01')).enabled
    async with factory() as session, session.begin():
        promoted = await promote_native_variant(session, scope, workflow_id=candidate_id, render_id='rpf_candidate01',
            video_id='vpf_candidate01', adapter=adapter, probe_output=probe, storage=storage if mode == 'FL2VA' else None)
        assert promoted['status'] == 'PROMOTED'
    resolved = await PostgresVideoWorkflowRegistry(factory).resolve_video_selector(scope, staged['selector_id'], workflow_version_id=candidate_id)
    assert resolved.verified and resolved.evidence['video_vae_id'] == 'seamless_anime'
