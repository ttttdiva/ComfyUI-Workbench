"""Native candidate smoke checks the full immutable source and bound graphs."""
import copy
import hashlib

import pytest
from generation_studio.comfy import FakeComfyAdapter, _history_provider_graph_hash
from generation_studio.domain import DomainError
from generation_studio.h3_video_vae import build_native_vae_variant, native_graph_hash
from generation_studio.workflow import _verify_runtime_evidence
from tests.h3_contract.h3_graph_fixtures import h3_native_rf2va_graph, h3_native_t2va_graph


@pytest.mark.asyncio
@pytest.mark.parametrize('initial', [False, True])
@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize('mode', ['T2VA', 'I2VA', 'L2VA', 'FL2VA', 'RF2VA'])
@pytest.mark.parametrize('mutation', [None, 'video', 'audio', 'sampler', 'source', 'metadata', 'pin', 'extra', 'roles'])
async def test_native_registry_checks_full_bound_and_source(mode, mutation, initial, dynamic, monkeypatch):
    if dynamic:
        import generation_studio.workflow as workflow
        monkeypatch.setattr(workflow, "_graph_model_selectors", lambda graph: ["dynamic"])
        monkeypatch.setattr(workflow, "_is_dynamic_model_selector", lambda value: True)
    official = h3_native_rf2va_graph() if mode == 'RF2VA' else h3_native_t2va_graph()
    pin = native_graph_hash(official)
    source = build_native_vae_variant(official, official_graph_hash=pin, mode=mode, video_vae_id='seamless_anime')
    source_hash = native_graph_hash(source)
    bound = copy.deepcopy(source)
    inputs = bound['6']['inputs']
    inputs['prompt'] = 'Public technical proof.'
    roles = {'T2VA': [], 'I2VA': ['first_frame'], 'L2VA': ['last_frame'], 'FL2VA': ['first_frame', 'last_frame'], 'RF2VA': []}[mode]
    for role in roles:
        node = '__studio_h3_load_' + role
        inputs[role] = [node, 0]
        bound[node] = {'class_type': 'LoadImage', 'inputs': {'image': role + '.png'}}
    if mode == 'RF2VA':
        inputs['ref_images.ref_image_0'] = ['__studio_h3_load_ref_image_0', 0]
        bound['__studio_h3_load_ref_image_0'] = {'class_type': 'LoadImage', 'inputs': {'image': 'reference.png'}}
    metadata = {'video_vae_id': 'seamless_anime', 'native_h3_mode': mode, 'native_h3_official_workflow_version_id': 'wfv_official', 'native_h3_official_render_profile_id': 'rpf_official', 'native_h3_official_graph_hash': pin}
    if mutation == 'video': bound['4']['inputs']['vae_name'] = 'minimax_h3_video_vae_fp16.safetensors'
    if mutation == 'audio': bound['5']['inputs']['vae_name'] = 'other.safetensors'
    if mutation == 'sampler': bound['8']['inputs']['sampler_name'] = 'wrong'
    if mutation == 'source': source['8']['inputs']['sampler_name'] = 'wrong'
    if mutation == 'metadata': metadata['video_vae_id'] = 'official'
    if mutation == 'pin': metadata['native_h3_official_graph_hash'] = 'invalid'
    if mutation == 'extra': metadata['unexpected'] = True
    if mutation == 'roles':
        if mode == 'RF2VA':
            del inputs['ref_images.ref_image_0']
            del bound['__studio_h3_load_ref_image_0']
        else:
            inputs['first_frame'] = ['malformed', 0]
    node = next(key for key, value in source.items() if value['class_type'] == 'DaSiWa_EnhancedVideoCombine')
    ref = {'node_id': node, 'filename': 'proof.mp4', 'subfolder': 'codex_validation', 'type': 'output'}
    content = b'\x00\x00\x00\x18ftypisom' + b'\x00' * 20
    history = {'prompt': [1, 'proof01', bound, {}, [node]], 'status': {'completed': True, 'status_str': 'success'}, 'outputs': {node: {'images': [{k: v for k, v in ref.items() if k != 'node_id'}]}}}
    history['provider_graph_hash'] = _history_provider_graph_hash(history)
    class Adapter:
        async def history(self, prompt_id): return history
        async def fetch_output(self, reference): return content
        async def capabilities(self): return await FakeComfyAdapter().capabilities()
    item = {'compiled_graph_hash': source_hash, 'studio_definition': {'graph_template': source, 'runtime_bindings': metadata}}
    evidence = {'prompt_id': 'proof01', 'source_hash': source_hash, 'compiled_graph_hash': source_hash, 'output_reference': ref, 'output_sha256': hashlib.sha256(content).hexdigest()}
    proof = {'state': 'submitted', 'prompt_id': 'proof01', 'graph_hash': history['provider_graph_hash']} if initial else None
    if mutation is None:
        assert (await _verify_runtime_evidence(item, evidence, Adapter(), initial_proof=proof))['status'] == 'verified'
    else:
        with pytest.raises(DomainError):
            await _verify_runtime_evidence(item, evidence, Adapter(), initial_proof=proof)
