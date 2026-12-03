"""Masked initial-validation入口のCPU契約およびProfile永続化・Controller接続。"""
import asyncio
import copy
import hashlib
import importlib.util
import io
import json
import os
from datetime import timedelta
from pathlib import Path

import httpx
import pytest
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation, opaque_id
from generation_studio.h3_production import digest
import generation_studio.h3_production_graphs as graphs
from generation_studio.h3_production_runtime import RuntimeProfiles
from generation_studio.workflow import InMemoryWorkflowRegistry

spec = importlib.util.spec_from_file_location('masked_provision', Path(__file__).parents[2] / 'scripts/provision-h3-masked-initial-validation.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


@pytest.fixture
def inputs(monkeypatch):
    def node(info, class_type, **inputs):
        info.setdefault(class_type, {'output': ['ANY'] * 16})
        return {'class_type': class_type, 'inputs': inputs}
    monkeypatch.setattr(graphs, 'node_from_schema', node)
    monkeypatch.setattr(mod, 'schema_hash', lambda *_: 'c' * 64)
    wsp_id = opaque_id('wsp')
    prj_id = opaque_id('prj')
    settings = dict(model_name='model', text_encoder_name='clip', video_vae_name='video', audio_vae_name='audio', width=512, height=1152, steps=20, frame_count=175, context_length=22, audio_context_length=22)
    profile = dict(profile_id='new_profile', title='candidate', workspace_id=wsp_id, project_id=prj_id, repositories={x:'a'*40 for x in ('comfyui','context_loop','refmod','motion_context')}, artifacts={x:'b'*64 for x in ('h3_model','text_encoder','video_vae','audio_vae')}, frame_lengths=[175], max_frames=175, evidence_id='cpu-candidate')
    snapshot = dict(action='generate', profile={'adapter_revision':'context-loop/0.7'}, native_run_name='test', brief='全文\nprefix', scenes=[dict(scene_id='shot1', title='one', prompt='全文\nshot', frame_count=175, seed=2026102601, context_length=0)], scene_index=1)
    refs = [dict(mime_type=mime, checksum=char*64, strength=1, refmod=None, asset_id=None, filename='studio-'+char*64+ext) for mime,char,ext in [('image/png','a','.png'),('image/png','b','.png'),('video/mp4','c','.mp4'),('video/mp4','d','.mp4')]]
    return dict(graph_settings=settings, profile=profile, snapshot=snapshot), refs


def test_build_preserves_inputs_and_slots(inputs):
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    template = candidate['templates']['generation']
    assert [r.media for r in template.references] == ['image','image','video','video']
    assert template.graph['conditioning']['inputs']['ref_images.ref_image_1'] == ['appearance_reference_2', 0]
    assert template.graph['appearance_reference_2']['inputs']['image'] == refs[1]['filename']
    plan = json.loads(candidate['effective']['plan']['inputs']['plan_json'])
    assert plan['prompt_prefix'] == data['snapshot']['brief']
    shot = plan['shots'][0]
    assert (shot['prompt'], shot['length'], shot['seed'], shot['context_length']) == ('全文\nshot',175,2026102601,0)
    assert template.graph['source_video']['inputs']['file'] == refs[2]['filename']
    single = mod.build_candidate(data, {}, [refs[0], *refs[2:]])
    assert single['templates']['generation'].graph == graphs.build_graphs({}, **data['graph_settings'], include_refmod_creation=False, masked_video_inpaint=True, reference_video_input=False, masked_appearance_file=refs[0]['filename'], masked_extra_appearance_files=(), masked_source_video_file=refs[2]['filename'], masked_mask_video_file=refs[3]['filename'])['generation'].graph


def test_invalid_slots_rejected(inputs):
    data, refs = inputs
    with pytest.raises(ValueError):
        mod.build_candidate(data, {}, list(reversed(refs)))
    data['graph_settings']['frame_count'] = 176
    with pytest.raises(Exception):
        mod.build_candidate(data, {}, refs)


def test_cli_graph_settings_propagate_masked_source_frame_option(inputs):
    data, refs = inputs
    refs = [refs[0], *refs[2:]]
    data['graph_settings'].update(masked_source_input_frame0_reference=True,
                                  masked_source_input_frame0_apply_mask=True)
    candidate = mod.build_candidate(data, {}, refs)
    graph = candidate['templates']['generation'].graph
    assert graph['conditioning']['inputs']['ref_images.ref_image_1'] == ['source_input_frame0_masked', 0]
    assert graph['source_input_frame0_masked']['inputs']['mask'] == ['source_input_mask', 0]
    assert candidate['profile'].generation.compiled_graph_hash == digest(graph)
    assert candidate['effective']['conditioning']['inputs']['ref_images.ref_image_1'] == ['source_input_frame0_masked', 0]


def test_registration_with_real_inmemory_registry(inputs):
    """実73 InMemoryWorkflowRegistry を使用し、owner正常・viewer拒否・compiled_graph_hash を検証。"""
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    registry = InMemoryWorkflowRegistry()
    wsp_id = candidate['profile'].workspace_id
    prj_id = candidate['profile'].project_id

    # 1. Viewer権限では拒絶される (ScopeViolation)
    viewer_scope = ScopeContext(principal_id=opaque_id('prn'), session_id=opaque_id('ses'), workspace_id=wsp_id, project_id=prj_id, role=MembershipRole.VIEWER)
    with pytest.raises(ScopeViolation, match='owner or admin'):
        asyncio.run(mod.register_candidate(candidate, registry, viewer_scope, object(), idempotency_prefix='cand_viewer'))

    # 2. Owner権限では正常に作成され、compiled_graph_hash と version がピン留めされる
    owner_scope = ScopeContext(principal_id=opaque_id('prn'), session_id=opaque_id('ses'), workspace_id=wsp_id, project_id=prj_id, role=MembershipRole.OWNER)
    old = copy.deepcopy(candidate['profile'].model_dump(mode='json'))
    profile, versions = asyncio.run(mod.register_candidate(candidate, registry, owner_scope, object(), idempotency_prefix='cand_owner'))

    assert profile.generation.version_id == versions['generation']['workflow_version_id']
    assert versions['generation']['compiled_graph_hash'] == digest(candidate['templates']['generation'].graph)
    assert versions['assembly']['compiled_graph_hash'] == digest(candidate['templates']['assembly'].graph)
    assert candidate['profile'].model_dump(mode='json') == old


def test_media_descriptor_distinguishes_cpu_candidate_and_binds_assets(monkeypatch):
    """提供metadataはAssetの存在やscopeを証明しない。"""
    payload = b'png fixture bytes'
    monkeypatch.setattr(Path, 'is_file', lambda self: True)
    monkeypatch.setattr(Path, 'open', lambda self, mode: io.BytesIO(payload))
    ref = mod.media('reference.png', 'image/png')
    assert ref['checksum'] == hashlib.sha256(payload).hexdigest()
    assert ref['filename'] == 'studio-' + ref['checksum'] + '.png'
    assert ref['path'] == str(Path('reference.png'))
    assert ref['asset_id'] is None
    assert ref['descriptor_kind'] == 'cpu_file_candidate'

    # specに実Assetメタデータがある場合のバインド
    spec_assets = [
        {'asset_id': 'ast_real_01', 'checksum': ref['checksum'], 'mime_type': 'image/png'},
    ]
    bound = mod.bind_reference_assets([ref], spec_assets)
    assert bound[0]['asset_id'] == 'ast_real_01'
    assert bound[0]['descriptor_kind'] == 'provided_asset_candidate'

    with pytest.raises(ValueError):
        mod.media('reference.jpg', 'image/png')


def test_normal_profile_persistence_and_preserves_existing_config(inputs, tmp_path):
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    config_file = tmp_path / 'h3-production.json'
    wsp = candidate['profile'].workspace_id
    prj = candidate['profile'].project_id
    existing_dummy = candidate['profile'].model_copy(update={'profile_id': 'existing_profile', 'title': 'Existing'}).model_dump(mode='json')
    initial_config = {
        'database': {'user': 'gs', 'password': 'secret_password_do_not_log', 'host': '127.0.0.1'},
        'auth': {'bootstrap_token': 'secret_token_123'},
        'repository_roots': {'comfyui': 'D:/tool/ComfyUI'},
        'artifact_files': {'h3_model': 'D:/models/h3.safetensors'},
        'profiles': [existing_dummy],
    }
    config_file.write_text(json.dumps(initial_config), encoding='utf-8')

    updated = mod.persist_profile_to_config(config_file, candidate['profile'])

    # 既設定保全
    assert updated['database'] == initial_config['database']
    assert updated['auth'] == initial_config['auth']
    assert updated['repository_roots'] == initial_config['repository_roots']
    assert updated['artifact_files'] == initial_config['artifact_files']

    # profile追記
    saved_profiles = updated['profiles']
    assert len(saved_profiles) == 2
    assert saved_profiles[0]['profile_id'] == 'existing_profile'
    assert saved_profiles[1]['profile_id'] == candidate['profile'].profile_id
    assert saved_profiles[1] == candidate['profile'].model_dump(mode='json')

    # RuntimeProfiles でロード検証可能
    reader = RuntimeProfiles(updated)
    loaded = reader.profiles(ScopeContext(principal_id=opaque_id('prn'), session_id=opaque_id('ses'), workspace_id=wsp, project_id=prj, role=MembershipRole.OWNER))
    assert len(loaded) == 2
    assert {p.profile_id for p in loaded} == {'existing_profile', candidate['profile'].profile_id}


def test_persist_profile_rejects_missing_parent_directory(inputs, tmp_path):
    """親フォルダを勝手にmkdirせず、存在しないパスはFileNotFoundErrorで拒絶する。"""
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    non_existent = tmp_path / 'non_existent_folder' / 'h3-production.json'
    with pytest.raises(FileNotFoundError, match='parent directory does not exist'):
        mod.persist_profile_to_config(non_existent, candidate['profile'])


def test_idempotent_replay_same_profile(inputs, tmp_path):
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    config_file = tmp_path / 'h3-production.json'
    config_file.write_text(json.dumps({'profiles': []}), encoding='utf-8')

    # 1回目の書き込み
    mod.persist_profile_to_config(config_file, candidate['profile'])
    first_bytes = config_file.read_bytes()

    # 同ID同内容 replay
    mod.persist_profile_to_config(config_file, candidate['profile'])
    second_bytes = config_file.read_bytes()

    assert first_bytes == second_bytes
    data_on_disk = json.loads(second_bytes.decode('utf-8'))
    assert len(data_on_disk['profiles']) == 1


def test_conflict_different_profile_same_id(inputs, tmp_path):
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    config_file = tmp_path / 'h3-production.json'
    config_file.write_text(json.dumps({'profiles': []}), encoding='utf-8')

    mod.persist_profile_to_config(config_file, candidate['profile'])

    conflicting = candidate['profile'].model_copy(update={'title': 'conflicting title'})
    with pytest.raises(ValueError, match='already exists with different contents'):
        mod.persist_profile_to_config(config_file, conflicting)

    data_on_disk = json.loads(config_file.read_text(encoding='utf-8'))
    assert data_on_disk['profiles'][0]['title'] == candidate['profile'].title


def test_concurrent_modification_conflict(inputs, tmp_path, monkeypatch):
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    config_file = tmp_path / 'h3-production.json'
    config_file.write_text(json.dumps({'profiles': []}), encoding='utf-8')

    original_deepcopy = copy.deepcopy
    def fake_deepcopy(val):
        config_file.write_text(json.dumps({'profiles': [], 'concurrent_change': True}), encoding='utf-8')
        return original_deepcopy(val)

    monkeypatch.setattr(copy, 'deepcopy', fake_deepcopy)
    with pytest.raises(RuntimeError, match='modified concurrently'):
        mod.persist_profile_to_config(config_file, candidate['profile'])


def test_registry_failure_does_not_persist_profile(inputs, tmp_path):
    data, refs = inputs
    candidate = mod.build_candidate(data, {}, refs)
    config_file = tmp_path / 'h3-production.json'
    config_file.write_text(json.dumps({'profiles': []}), encoding='utf-8')

    class FailingRegistry:
        async def create_definition(self, *args, **kwargs):
            raise RuntimeError('simulated registry database failure')

    scope = ScopeContext(principal_id=opaque_id('prn'), session_id=opaque_id('ses'), workspace_id=candidate['profile'].workspace_id, project_id=candidate['profile'].project_id, role=MembershipRole.OWNER)

    with pytest.raises(RuntimeError, match='simulated registry database failure'):
        asyncio.run(mod.provision_candidate(candidate, registry=FailingRegistry(), scope=scope, config_path=config_file))

    data_on_disk = json.loads(config_file.read_text(encoding='utf-8'))
    assert data_on_disk['profiles'] == []


def test_reference_checksum_validation(tmp_path):
    test_file = tmp_path / 'image.png'
    data = b'test png bytes for checksum'
    test_file.write_bytes(data)
    correct_sha = hashlib.sha256(data).hexdigest()

    class FakeAdapter:
        async def stage_image_input(self, filename, data, mime):
            return filename

    bad_ref = {'filename': 'studio-bad.png', 'mime_type': 'image/png', 'checksum': '0' * 64, 'path': test_file}
    with pytest.raises(ValueError, match='reference checksum mismatch'):
        asyncio.run(mod.stage_references(FakeAdapter(), [bad_ref]))

    good_ref = {'filename': f'studio-{correct_sha}.png', 'mime_type': 'image/png', 'checksum': correct_sha, 'path': test_file}
    staged = asyncio.run(mod.stage_references(FakeAdapter(), [good_ref]))
    assert staged == [f'studio-{correct_sha}.png']


def test_staging_with_real_comfy_http_adapter(tmp_path):
    """実 HttpComfyAdapter + MockTransport で ComfyUI /upload/image への multipart staging 契約を検証。"""
    img = tmp_path / 'img.png'; img.write_bytes(b'png bytes')
    vid = tmp_path / 'vid.mp4'; vid.write_bytes(b'mp4 bytes')

    refs = [
        mod.media(img, 'image/png'),
        mod.media(vid, 'video/mp4'),
    ]

    staged_uploads = []
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == '/upload/image'
        body_bytes = request.read()
        for ref in refs:
            if ref['filename'].encode() in body_bytes:
                staged_uploads.append(ref['filename'])
                return httpx.Response(200, json={'name': ref['filename']})
        return httpx.Response(400, json={'error': 'unknown'})

    transport = httpx.MockTransport(handler)
    client = httpx.AsyncClient(base_url='http://127.0.0.1:8188', transport=transport)
    adapter = HttpComfyAdapter('http://127.0.0.1:8188', client=client)

    staged = asyncio.run(mod.stage_references(adapter, refs))
    assert staged == [refs[0]['filename'], refs[1]['filename']]
    assert len(staged_uploads) == 2


def test_output_dir_candidate_idempotency_replay_and_conflict(inputs, tmp_path):
    """output-dir の既存 candidate JSON は同値なら replay、異値なら FileExistsError で保護。"""
    data, _ = inputs
    img1 = tmp_path / 'app.png'; img1.write_bytes(b'app png')
    src = tmp_path / 'src.mp4'; src.write_bytes(b'src mp4')
    mask = tmp_path / 'mask.mp4'; mask.write_bytes(b'mask mp4')

    spec_file = tmp_path / 'spec.json'; spec_file.write_text(json.dumps(data), encoding='utf-8')
    info_file = tmp_path / 'info.json'; info_file.write_text(json.dumps({}), encoding='utf-8')
    out_dir = tmp_path / 'out'; out_dir.mkdir()

    argv = [
        '--spec', str(spec_file),
        '--object-info', str(info_file),
        '--appearance', str(img1),
        '--source', str(src),
        '--mask', str(mask),
        '--output-dir', str(out_dir),
    ]

    # 1回目：正常書き込み
    mod.main(argv)
    target = out_dir / 'masked-initial-validation-candidate.json'
    assert target.is_file()

    # 2回目：同値 replay (上書きせずエラーなし)
    mod.main(argv)

    # 3回目：異値が既に存在する場合、FileExistsError で拒絶
    target.write_text(json.dumps({'conflicting': 'old candidate'}), encoding='utf-8')
    with pytest.raises(FileExistsError, match='already exists with different contents'):
        mod.main(argv)


@pytest.mark.parametrize('explicit_paths', [False, True])
def test_standalone_cli_full_path_with_mock_http(inputs, tmp_path, monkeypatch, explicit_paths):
    """実ASGI認証と別々のoperator/Profile設定でCLIのdefault factoryを通す。"""
    from apps.api.main import create_app, WorkflowDefinitionCreateRequest
    from generation_studio.auth_lifecycle import InMemoryAuthLifecycle, ScopeMembership
    from generation_studio.security import TokenService
    data, _ = inputs
    img1 = tmp_path / 'app.png'; img1.write_bytes(b'app png')
    img2 = tmp_path / 'extra.png'; img2.write_bytes(b'extra png')
    src = tmp_path / 'src.mp4'; src.write_bytes(b'src mp4')
    mask = tmp_path / 'mask.mp4'; mask.write_bytes(b'mask mp4')

    spec_file = tmp_path / 'spec.json'; spec_file.write_text(json.dumps(data), encoding='utf-8')
    info_file = tmp_path / 'info.json'; info_file.write_text(json.dumps({}), encoding='utf-8')
    out_dir = tmp_path / 'out'; out_dir.mkdir()

    operator_file = tmp_path / 'operator.json'
    config_file = tmp_path / 'h3-production.json'
    wsp = data['profile']['workspace_id']
    prj = data['profile']['project_id']
    cfg_data = {
        'bootstrap_token': 'bst_syntheticbootstrap01',
        'api_url': 'http://127.0.0.1:8000',
        'comfy_url': 'http://127.0.0.1:8188',
    }
    operator_file.write_text(json.dumps(cfg_data), encoding='utf-8')
    config_file.write_text(json.dumps({'profiles': []}), encoding='utf-8')
    monkeypatch.setattr(mod, 'DEFAULT_OPERATOR_CONFIG', operator_file)
    monkeypatch.setattr(mod, 'DEFAULT_PRODUCTION_CONFIG', config_file)
    monkeypatch.delenv('GENERATION_STUDIO_H3_PRODUCTION_CONFIG', raising=False)

    principal = opaque_id('prn')
    membership = ScopeMembership(principal, wsp, prj, MembershipRole.EDITOR, policy_version=4)
    lifecycle = InMemoryAuthLifecycle(
        TokenService(pepper='synthetic-pepper', access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=1)),
        membership_resolver=lambda *_: membership,
        default_scope_resolver=lambda _: membership,
    )
    app = create_app(database_url='', auth_lifecycle=lifecycle,
                     bootstrap_authenticator=lambda token: principal if token == 'bst_syntheticbootstrap01' else None)
    asgi = httpx.ASGITransport(app=app)

    registered_definitions = []
    async def handler(request: httpx.Request) -> httpx.Response:
        url_path = request.url.path
        if url_path == '/api/v1/auth/session':
            response = await asgi.handle_async_request(request)
            await response.aread()
            payload = response.json()
            assert response.status_code == 201
            current = await asgi.handle_async_request(httpx.Request('GET', 'http://127.0.0.1:8000/api/v1/auth/session', headers={'Authorization': 'Bearer ' + payload['access_token']}))
            await current.aread()
            assert current.status_code == 200
            assert all(current.json()[key] == payload['session'][key] for key in ('principal_id', 'session_id', 'workspace_id', 'project_id', 'role'))
            assert payload['session']['role'] == 'editor'
            return response
        elif url_path == '/api/v1/workflow-definitions':
            assert request.headers.get('Authorization', '').startswith('Bearer ')
            req_json = json.loads(request.read())
            WorkflowDefinitionCreateRequest.model_validate(req_json)
            assert (req_json['workspace_id'], req_json['project_id']) == (wsp, prj)
            registered_definitions.append(req_json)
            graph = req_json['api_graph']
            return httpx.Response(201, json={
                'workflow_version_id': f"wfv_real_{len(registered_definitions)}",
                'workflow_definition_id': f"wfd_real_{len(registered_definitions)}",
                'compiled_graph_hash': digest(graph),
                'definition_hash': 'def_' + '0' * 60,
            })
        return httpx.Response(404)

    mock_client = httpx.AsyncClient(base_url='http://127.0.0.1:8000', transport=httpx.MockTransport(handler))

    argv = [
        '--spec', str(spec_file),
        '--object-info', str(info_file),
        '--appearance', str(img1),
        '--extra-appearance', str(img2),
        '--source', str(src),
        '--mask', str(mask),
        '--output-dir', str(out_dir),
        '--apply',
    ]
    if explicit_paths:
        argv += ['--operator-config', str(operator_file), '--config', str(config_file)]

    # registry / scope / adapter を一切渡さず、スタンドアロンCLI実経路として実行！
    res = mod.main(argv, http_client=mock_client)
    assert res['status'] == 'PROVISIONED_UNVERIFIED'
    assert len(registered_definitions) == 2

    # config に profile が保存されていること
    disk_config = json.loads(config_file.read_text(encoding='utf-8'))
    assert len(disk_config['profiles']) == 1
    assert disk_config['profiles'][0]['profile_id'] == 'new_profile'
    assert disk_config['profiles'][0]['generation']['version_id'] == 'wfv_real_1'
    assert set(disk_config) == {'profiles'}
    assert json.loads(operator_file.read_text(encoding='utf-8')) == cfg_data
