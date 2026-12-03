"""Server proof: 実 loader winner と Registry の対象 profile を結び付ける。"""
import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from generation_studio import comfy, h3_vae_runtime_proof as proof
from generation_studio.h3_relay import (RECIPE_ID, candidate_runtime_bindings, build_relay_candidate,
    validate_relay_candidate, validate_bound_relay_candidate)
from generation_studio.h3_video_vae import VIDEO_VAE_FILES
from generation_studio.video_media import VideoMetadata


@pytest.fixture
def setup(tmp_path, monkeypatch):
    vae = tmp_path / VIDEO_VAE_FILES['seamless_anime']
    vae.write_bytes(b'weight')
    monkeypatch.setattr(proof, 'SEAMLESS_VAE_SHA256', hashlib.sha256(b'weight').hexdigest())
    monkeypatch.setattr(comfy, 'reconstruct_vae_search_roots', lambda: [tmp_path])
    source = build_relay_candidate(recipe_id=RECIPE_ID, method='h3', seed=0, video_vae_id='seamless_anime').graph
    bound = copy.deepcopy(source)
    source_hash = hashlib.sha256(json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    payload = b'\x00\x00\x00\x18ftypisom' + b'\x00'*20
    ref = {'node_id': '21', 'filename': 'result.mp4', 'subfolder': 'codex_validation', 'type': 'output'}
    history = {'prompt': [1, 'id', bound], 'status': {'completed': True, 'status_str': 'success'},
               'outputs': {'21': {'videos': [{k: v for k, v in ref.items() if k != 'node_id'}]}}}
    history['provider_graph_hash'] = comfy._history_provider_graph_hash(history)
    smoke = {'status':'verified', 'source_hash':source_hash, 'compiled_graph_hash':source_hash,
             'provider_graph_hash':history['provider_graph_hash'], 'output_sha256':hashlib.sha256(payload).hexdigest(),
             'prompt_id':'id', 'output_reference':ref}
    class Adapter:
        async def history(self, _): return history
        async def fetch_output(self, _): return payload
        async def fresh_capabilities(self):
            return SimpleNamespace(available=True, node_input_enums={'VAELoader': {'vae_name':[vae.name]}})
    async def probe_output(data):
        return VideoMetadata(checksum=hashlib.sha256(data).hexdigest(), byte_size=len(data), mime_type='video/mp4',
                             width=1920, height=1088, duration_ms=5167, frame_rate=24,
                             video_codec='h264', probe_source='ffprobe')
    kwargs = dict(mode='T2VA', video_vae_id='seamless_anime', workflow_version_id='workflow',
                  render_profile_id='profile', source_graph=source, smoke=smoke, adapter=Adapter(), final_output_node='21',
                  validate_source=lambda graph: validate_relay_candidate(graph, recipe_id=RECIPE_ID, method='h3', video_vae_id='seamless_anime'),
                  validate_bound=lambda graph: validate_bound_relay_candidate(graph, recipe_id=RECIPE_ID, method='h3', video_vae_id='seamless_anime'),
                  probe_output=probe_output)
    return kwargs, history, vae


@pytest.mark.asyncio
async def test_proof_is_tied_to_registry_and_profile(setup):
    kwargs, _, _ = setup
    result = await proof.verify_h3_vae_runtime_proof(**kwargs)
    check = dict(smoke=kwargs['smoke'], mode='T2VA', video_vae_id='seamless_anime',
                 workflow_version_id='workflow', render_profile_id='profile', source_hash=kwargs['smoke']['source_hash'])
    assert proof.validate_h3_vae_proof(result, **check)
    for key in result:
        assert not proof.validate_h3_vae_proof({**result, key:'false'}, **check)
    assert not proof.validate_h3_vae_proof({**result, 'extra':True}, **check)
    assert not proof.validate_h3_vae_proof(result, **{**check, 'render_profile_id':'other'})
    assert not proof.validate_h3_vae_proof(result, **{**check, 'workflow_version_id':'other'})


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['missing_weight', 'wrong_weight', 'choice', 'source', 'audio', 'tae', 'edge',
    'history_hash', 'status', 'output', 'wrong_node', 'false_smoke', 'other_profile_hash'])
async def test_invalid_evidence_fails_closed(setup, mutation):
    kwargs, history, vae = setup
    if mutation == 'missing_weight': vae.rename(vae.with_suffix('.missing'))
    if mutation == 'wrong_weight': vae.write_bytes(b'wrong')
    if mutation == 'choice': kwargs['video_vae_id'] = 'filename.safetensors'
    if mutation == 'source': kwargs['source_graph']['8']['inputs']['sampler_name'] = 'wrong'
    if mutation == 'audio': history['prompt'][2]['5']['inputs']['vae_name'] = 'wrong'
    if mutation == 'tae': history['prompt'][2]['19']['inputs']['vae_name'] = 'wrong'
    if mutation == 'edge': history['prompt'][2]['foreign'] = {'class_type':'Anything','inputs':{}}
    if mutation == 'history_hash': history['provider_graph_hash'] = '0'*64
    if mutation == 'status': history['status']['completed'] = False
    if mutation == 'output': kwargs['smoke']['output_sha256'] = '0'*64
    if mutation == 'wrong_node': kwargs['smoke']['output_reference']['node_id'] = '14'
    if mutation == 'false_smoke': kwargs['smoke']['status'] = 'verified_by_client'
    if mutation == 'other_profile_hash': kwargs['smoke']['source_hash'] = '0'*64
    if mutation in ('audio', 'tae', 'edge'):
        history['provider_graph_hash'] = comfy._history_provider_graph_hash(history)
        kwargs['smoke']['provider_graph_hash'] = history['provider_graph_hash']
    with pytest.raises((ValueError, KeyError)):
        await proof.verify_h3_vae_runtime_proof(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', [None, 'metadata', 'audio', 'tae', 'edge', 'prefix'])
async def test_typed_relay_wrapper_verifies_fixed_recipe(setup, mutation):
    kwargs, history, _ = setup
    graph = history['prompt'][2]
    graph['14']['inputs']['filename_prefix'] = 'codex_validation/preview'
    graph['21']['inputs']['filename_prefix'] = 'codex_validation/final'
    bindings = candidate_runtime_bindings(recipe_id=RECIPE_ID, method='h3', video_vae_id='seamless_anime')
    if mutation == 'metadata': bindings['candidate_canvas']['scale'] = 3
    if mutation == 'audio': graph['5']['inputs']['vae_name'] = 'wrong'
    if mutation == 'tae': graph['17']['inputs']['vae_name'] = 'wrong'
    if mutation == 'edge': graph['foreign'] = {'class_type':'Anything', 'inputs':{}}
    if mutation == 'prefix': graph['21']['inputs']['filename_prefix'] = 'other/final'
    history['provider_graph_hash'] = comfy._history_provider_graph_hash(history)
    kwargs['smoke']['provider_graph_hash'] = history['provider_graph_hash']
    typed = {key: kwargs[key] for key in ('video_vae_id', 'workflow_version_id', 'render_profile_id', 'source_graph', 'smoke', 'adapter', 'probe_output')}
    typed.update(recipe_id=RECIPE_ID, method='h3', runtime_bindings=bindings)
    if mutation is None:
        assert (await proof.verify_relay_vae_runtime_proof(**typed))['mode'] == 'T2VA'
    else:
        with pytest.raises(ValueError):
            await proof.verify_relay_vae_runtime_proof(**typed)


@pytest.mark.asyncio
@pytest.mark.parametrize('field,value', [('width', 960), ('height', 544), ('duration_ms', 5000),
    ('frame_rate', 30), ('video_codec', 'unknown'), ('video_codec', None), ('probe_source', 'client')])
async def test_probe_must_match_bound_video(setup, field, value):
    from dataclasses import replace
    kwargs, _, _ = setup
    original = kwargs['probe_output']
    async def bad_probe(data):
        return replace(await original(data), **{field: value})
    kwargs['probe_output'] = bad_probe
    with pytest.raises(ValueError):
        await proof.verify_h3_vae_runtime_proof(**kwargs)
