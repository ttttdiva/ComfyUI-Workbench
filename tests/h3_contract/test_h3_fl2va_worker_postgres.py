"""Real Worker admission and fenced submit against isolated PostgreSQL."""
import hashlib
import io
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image
from sqlalchemy import select

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter, ComfyCapabilities, comfy_unet_model_id
from generation_studio.core import _workflow_selector_id, PostgresCoreStore
from generation_studio.h3_native_fl2va_bootstrap import create_native_fl2va_technical_run, create_native_h3_technical_run
from generation_studio.h3_native_fl2va_proof import _pins
from generation_studio.h3_native_vae_operator import build_native_registration, stage_native_variant
from generation_studio.h3_video_vae import video_vae_filename
from generation_studio.models import WorkflowVersion, WorkflowCapability, RenderProfileRecord, VideoProfileRecord, VideoCapabilityRecord, RunEvent, RunLease
from generation_studio.repository import PostgresRunStore
from generation_studio.storage import CasStorage
from generation_studio.workflow import PostgresWorkflowRegistry
from generation_studio.video import PostgresVideoStore, PostgresVideoWorkflowRegistry
from generation_studio.video_media import VideoMetadata
from generation_studio.domain import MembershipRole
from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph
from tests.h3_contract.test_h3_native_vae_postgres import pg_native, ROOT


@pytest.mark.asyncio
@pytest.mark.parametrize('scenario', ['normal', 'reconcile', 'terminal'])
@pytest.mark.parametrize('mode', ['T2VA', 'I2VA', 'FL2VA'])
async def test_FL2VA_worker_fenced_submission(pg_native, monkeypatch, scenario, mode):
    import generation_studio.comfy as comfy
    import generation_studio.h3_native_fl2va_proof as proof
    import apps.worker.runner as runner_module
    failures = []
    monkeypatch.setattr(runner_module, '_log_comfy_failure', lambda exc, **kwargs: failures.append(repr(exc)))
    factory, scope = pg_native
    registry = PostgresWorkflowRegistry(factory)
    graph = h3_native_t2va_graph()
    selected_name = 'DasiwaMinimaxH3_dasiwaHybridV2_int8.safetensors' if mode in {'T2VA', 'I2VA'} else graph['1']['inputs']['unet_name']
    model_id = comfy_unet_model_id(selected_name)
    source = await registry.create_definition(scope, {'name': 'Native official', 'output_slots': ['video'],
        'required_models': [video_vae_filename()], 'api_graph': graph}, idempotency_key='worker-official')
    wid = source['workflow_version_id']
    smoke = {'status': 'verified', 'source_hash': source['compiled_graph_hash'], 'compiled_graph_hash': source['compiled_graph_hash'],
        'video_mode_evidence': {'schema_version': 'fl2va-runtime-evidence.v1', 'status': 'verified', 'receipt_status': 'succeeded',
        'receipt_id': 'official-proof', 'selector_id': _workflow_selector_id(wid, 'rpf_worker_official'), 'workflow_version_id': wid,
        'compiled_graph_hash': source['compiled_graph_hash'], 'model_id': model_id, 'model_filename': graph['1']['inputs']['unet_name'],
        'model_checksum': hashlib.sha256(b'test unet').hexdigest(), 'node_pins': _pins(graph), 'first_frame_sha256': 'a'*64,
        'last_frame_sha256': 'b'*64, 'output_sha256': 'c'*64, 'output_metadata': {'mime_type': 'video/mp4', 'codec': 'h264',
        'width': 1344, 'height': 768, 'frame_count': 124, 'fps': 24, 'duration_ms': 5167},
        'gpu_device': 'cuda:0', 'gpu_profile': 'rtx5090-h3-fl2va-short', 'mode': 'FL2VA'}}
    async with factory() as session, session.begin():
        session.add(WorkflowCapability(id='wfc_worker_official', workflow_version_id=wid, capability='runtime_smoke', available=True, evidence_json=smoke))
        session.add(VideoCapabilityRecord(id='vcp_worker', workspace_id=scope.workspace_id, project_id=scope.project_id, name='text_to_video' if mode == 'T2VA' else 'image_to_video', label='Generation', kind='generation', enabled=True, verification='verified'))
        session.add(RenderProfileRecord(id='rpf_worker_official', workspace_id=scope.workspace_id, project_id=scope.project_id, label='Official', workflow_version_id=wid, enabled=True, verification='verified', required_models_json=[], required_custom_nodes_json=[], capability_ids_json=['vcp_worker'], evidence_json={}))
        session.add(VideoProfileRecord(id='vpf_worker_official', workspace_id=scope.workspace_id, project_id=scope.project_id, label='Official', workflow_selector_id='selector', workflow_version_id=wid, render_profile_id='rpf_worker_official', supported_binding_roles_json=['first_frame','last_frame'], generation_model_ids_json=[model_id], adapter_ids_json=['wad_workerfixture01'], verification='verified', enabled=True))
    async with factory() as session:
        official = await session.get(WorkflowVersion, wid)
        plan = build_native_registration(official, official_render_profile_id='rpf_worker_official', mode=mode)
    candidate = await registry.create_definition(scope, {'definition': plan['definition'], 'api_graph': plan['api_graph']}, idempotency_key='worker-candidate')
    cid = candidate['workflow_version_id']
    async with factory() as session, session.begin():
        roles = {'T2VA': [], 'I2VA': ['first_frame'], 'FL2VA': ['first_frame', 'last_frame']}[mode]
        await stage_native_variant(session, scope, official_workflow_id=wid, official_render_id='rpf_worker_official', official_video_id='vpf_worker_official', official_hash=source['compiled_graph_hash'], mode=mode, workflow_id=cid, render_id='rpf_worker_candidate', video_id='vpf_worker_candidate', proven_roles=roles)
    store = PostgresRunStore(factory)
    storage = CasStorage(ROOT / '.runtime' / ('h3_worker_pg_cas_' + uuid.uuid4().hex))
    bindings = []
    for role, color in [('first_frame','red'), ('last_frame','blue')]:
        if role not in roles:
            continue
        buf = io.BytesIO(); Image.new('RGB', (16,16), color).save(buf, format='PNG'); payload = buf.getvalue()
        sha = hashlib.sha256(payload).hexdigest(); key = storage.object_key(sha); path = storage.root / key
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(payload)
        aid = 'ast_worker_' + role
        await store.create_asset(scope, {'asset_id': aid, 'workspace_id': scope.workspace_id, 'project_id': scope.project_id, 'checksum': sha, 'mime_type': 'image/png', 'byte_size': len(payload), 'width': 16, 'height': 16, 'storage_key': key})
        bindings.append({'role': role, 'source_type': 'asset', 'source_id': aid, 'source_checksum': sha})
    async with factory() as session, session.begin():
        creator = create_native_fl2va_technical_run if mode == 'FL2VA' else create_native_h3_technical_run
        mode_arg = {} if mode == 'FL2VA' else {'mode': mode}
        run = await creator(session, scope, workflow_id=cid, render_id='rpf_worker_candidate', video_id='vpf_worker_candidate', model_id=model_id, asset_bindings=bindings, prompt='Technical proof.', seed=0, media_settings={'duration_ms': 5167, 'fps': 24, 'width': 1344, 'height': 768, 'poster': {'enabled': False}}, idempotency_key='worker-technical', asset_store=store, storage=storage, **mode_arg)
    class Adapter(FakeComfyAdapter):
        submissions = 0
        async def fresh_capabilities(self):
            from generation_studio.workflow import _graph_class_types, _graph_model_selectors
            return ComfyCapabilities('test', 'a'*64, tuple(_graph_class_types(plan['api_graph'])),
                tuple(_graph_model_selectors(plan['api_graph'])), True, {'VAELoader': ('vae_name',)},
                {'VAELoader': {'vae_name': (video_vae_filename('seamless_anime'), 'minimax_h3_audio_vae_fp32.safetensors')}})
        capabilities = fresh_capabilities
        async def submit(self, graph, manifest):
            self.submissions += 1
            output = next(n for n in graph.values() if n.get('class_type') == 'DaSiWa_EnhancedVideoCombine')
            assert type(output['inputs']['frame_rate']) is float
            self.submitted_graph = graph
            return await super().submit(graph, manifest)
        async def history(self, prompt_id):
            if scenario == 'terminal':
                graph = self.submitted_graph
                node = next(k for k, v in graph.items() if v.get('class_type') == 'DaSiWa_EnhancedVideoCombine')
                history = {'status': {'completed': True, 'status_str': 'success'},
                    'prompt': [1, prompt_id, graph, {}, [node]],
                    'outputs': {node: {'videos': [{'filename': 'proof.mp4', 'subfolder': 'codex_validation', 'type': 'output'}]}}}
                history['provider_graph_hash'] = comfy._history_provider_graph_hash(history)
                return history
            raise RuntimeError('mock transport ends after accepted prompt')
        async def stream_video_output(self, reference, *, max_bytes=None):
            yield b'\x00\x00\x00\x18ftypisom' + b'\x00' * 20
        async def fetch_output(self, reference):
            return b'\x00\x00\x00\x18ftypisom' + b'\x00' * 20
    adapter = Adapter()
    model_path = storage.root / 'worker-test-unet'; model_path.write_bytes(b'test unet')
    monkeypatch.setattr(comfy, 'reconstruct_diffusion_models_search_roots', lambda: (model_path.parent,))
    monkeypatch.setattr(comfy, 'resolve_comfy_diffusion_enum_file', lambda name, roots: model_path)
    monkeypatch.setattr(comfy, 'comfy_h3_unet_name_for_model', lambda selected, caps, **kwargs: selected_name if selected == model_id else None)
    async def gpu(_): return {'gpu_device': 'cuda:0', 'gpu_profile': 'observed-server-config-' + 'a'*64}
    monkeypatch.setattr(proof, 'capture_observed_comfy_config', gpu)
    monkeypatch.setattr(proof, '_probe_native_video_timing', lambda storage, checksum, frames: 5167)
    def probe(payload, declared, reference):
        return VideoMetadata(checksum=hashlib.sha256(payload).hexdigest(), byte_size=len(payload),
            mime_type='video/mp4', width=1344, height=768, duration_ms=5167, frame_rate=24, video_codec='h264', probe_source='ffprobe')
    video_store = PostgresVideoStore(factory, store, workflow_registry=PostgresVideoWorkflowRegistry(factory))
    worker_scope = scope.model_copy(update={'role': MembershipRole.WORKER})
    worker = StudioWorker(store, adapter, storage, worker_scope, WorkerConfig('worker_fl2va', video_probe=probe), workflow_registry=registry, video_store=video_store, core_store=PostgresCoreStore(factory, store))
    async def identity(graph, *args, **kwargs):
        graph['1']['inputs']['unet_name'] = selected_name
        return graph
    monkeypatch.setattr(worker, '_apply_h3_generation_model', identity)
    original_transport = registry.record_initial_proof_transport
    failed = False
    async def transport(*args, **kwargs):
        nonlocal failed
        if scenario == 'reconcile' and kwargs.get('state') == 'submitted' and not failed:
            failed = True
            raise RuntimeError('mock Registry disconnect after durable prompt')
        return await original_transport(*args, **kwargs)
    monkeypatch.setattr(registry, 'record_initial_proof_transport', transport)
    await worker.run_once()
    if scenario == 'reconcile':
        assert failed
        async with factory() as session, session.begin():
            lease = await session.scalar(select(RunLease).where(RunLease.run_id == run.run_id).with_for_update())
            lease.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        assert run.run_id in await store.recover_expired(scope)
        await worker.run_once()
    async with factory() as session:
        events = list((await session.scalars(select(RunEvent).where(RunEvent.run_id == run.run_id))).all())
    event_types = [event.event_type for event in events]
    assert 'run.h3_fl2va_pre_submit' in event_types
    assert 'run.h3_fl2va_submitted' in event_types
    assert adapter.submitted_graph
    assert adapter.submissions == 1
    pre = next(e.payload_json for e in events if e.event_type == 'run.h3_fl2va_pre_submit')
    sent = next(e.payload_json for e in events if e.event_type == 'run.h3_fl2va_submitted')
    assert sent['provider_graph_hash'] == pre['provider_graph_hash']
    coerced = __import__('copy').deepcopy(adapter.submitted_graph)
    output = next(n for n in coerced.values() if n.get('class_type') == 'DaSiWa_EnhancedVideoCombine')
    output['inputs']['frame_rate'] = float(output['inputs']['frame_rate'])
    assert comfy._history_provider_graph_hash({'prompt': [0, 'prompt', coerced]}) == pre['provider_graph_hash']
    assert sent['attempt'] == pre['attempt'] and sent['fencing_token'] == pre['fencing_token']
    assert {v['checksum'] for v in pre['inputs'].values()} == {v['source_checksum'] for v in bindings}
    if scenario == 'terminal':
        completed = await store.get_run(scope, run.run_id)
        assert completed.status.value == 'succeeded', failures
        assert completed.output_version_id and completed.output_asset_ids
        import generation_studio.h3_vae_runtime_proof as vae_proof
        from generation_studio.h3_native_vae_operator import promote_native_variant
        weight_path = storage.root / 'worker-test-vae'; weight_path.write_bytes(b'test vae')
        monkeypatch.setattr(comfy, 'reconstruct_vae_search_roots', lambda: (weight_path.parent,))
        monkeypatch.setattr(comfy, 'resolve_comfy_vae_enum_file', lambda name, roots: weight_path)
        monkeypatch.setattr(vae_proof, 'SEAMLESS_VAE_SHA256', hashlib.sha256(b'test vae').hexdigest())
        output = await adapter.fetch_output(None)
        output_node = next(k for k, v in adapter.submitted_graph.items() if v.get('class_type') == 'DaSiWa_EnhancedVideoCombine')
        evidence = {'prompt_id': completed.prompt_id, 'source_hash': candidate['compiled_graph_hash'],
            'compiled_graph_hash': candidate['compiled_graph_hash'], 'output_sha256': hashlib.sha256(output).hexdigest(),
            'output_reference': {'node_id': output_node, 'filename': 'proof.mp4', 'subfolder': 'codex_validation', 'type': 'output'}}
        if mode == 'T2VA':
            from generation_studio.domain import DomainError
            async with factory() as session, session.begin():
                profile_row = await session.get(VideoProfileRecord, 'vpf_worker_candidate')
                profile_row.generation_model_ids_json = ['gmd_wrongmodel01']
            with pytest.raises(DomainError):
                await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='wrong-profile-model')
            async with factory() as session, session.begin():
                profile_row = await session.get(VideoProfileRecord, 'vpf_worker_candidate')
                profile_row.generation_model_ids_json = [model_id]
            # A fresh inventory may not resolve a different model name even if
            # the selected ID or the captured hash is otherwise plausible.
            monkeypatch.setattr(comfy, 'comfy_h3_unet_name_for_model', lambda selected, caps, **kwargs: 'other.safetensors')
            with pytest.raises(DomainError):
                await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='wrong-winner')
            monkeypatch.setattr(comfy, 'comfy_h3_unet_name_for_model', lambda selected, caps, **kwargs: selected_name if selected == model_id else None)
            async with factory() as session, session.begin():
                event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run.run_id, RunEvent.event_type == 'run.h3_fl2va_pre_submit').with_for_update())
                original_pin = dict(event.payload_json)
                event.payload_json = {**original_pin, 'model_sha256': 'e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a'}
            with pytest.raises(DomainError):
                await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='wrong-hash')
            async with factory() as session, session.begin():
                event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run.run_id, RunEvent.event_type == 'run.h3_fl2va_pre_submit').with_for_update())
                event.payload_json = {**original_pin, 'model_id': 'gmd_wrongmodel01'}
            with pytest.raises(DomainError):
                await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='wrong-model-id')
            async with factory() as session, session.begin():
                event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run.run_id, RunEvent.event_type == 'run.h3_fl2va_pre_submit').with_for_update())
                event.payload_json = {**original_pin, 'model_sha256': None}
            with pytest.raises(DomainError):
                await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='missing-model-pin')
            async with factory() as session, session.begin():
                event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run.run_id, RunEvent.event_type == 'run.h3_fl2va_pre_submit').with_for_update())
                event.payload_json = original_pin
            async with factory() as session, session.begin():
                event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run.run_id, RunEvent.event_type == 'run.h3_fl2va_pre_submit').with_for_update())
                event.payload_json = {**original_pin, 'provider_graph_hash': '0' * 64}
            with pytest.raises(DomainError):
                await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='wrong-event-graph')
            async with factory() as session, session.begin():
                event = await session.scalar(select(RunEvent).where(RunEvent.run_id == run.run_id, RunEvent.event_type == 'run.h3_fl2va_pre_submit').with_for_update())
                event.payload_json = original_pin
                reservation = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == cid, WorkflowCapability.capability == 'runtime_initial_proof').with_for_update())
                original_reservation = dict(reservation.evidence_json)
                reservation.evidence_json = {**original_reservation, 'run_id': 'run_foreign_unavailable'}
            with pytest.raises(DomainError):
                await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='foreign-run')
            async with factory() as session, session.begin():
                reservation = await session.scalar(select(WorkflowCapability).where(WorkflowCapability.workflow_version_id == cid, WorkflowCapability.capability == 'runtime_initial_proof').with_for_update())
                reservation.evidence_json = original_reservation
        await registry.verify(scope, cid, evidence, adapter=adapter, idempotency_key='worker-verify')
        async def probe_output(payload): return probe(payload, {}, None)
        async with factory() as session, session.begin():
            await promote_native_variant(session, scope, workflow_id=cid, render_id='rpf_worker_candidate',
                video_id='vpf_worker_candidate', adapter=adapter, probe_output=probe_output, storage=storage)
        selector = await PostgresVideoWorkflowRegistry(factory).resolve_video_selector(scope,
            _workflow_selector_id(cid, 'rpf_worker_candidate'), workflow_version_id=cid, model_id=model_id, adapter_id='wad_workerfixture01')
        assert selector.verified and selector.evidence['video_vae_id'] == 'seamless_anime'
