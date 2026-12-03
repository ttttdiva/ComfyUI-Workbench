"""Registry checks immutable Pika VAE variants against actual bound history."""
import copy
import hashlib
import runpy
from pathlib import Path

import pytest
from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.domain import DomainError
from generation_studio.pika_h3_flex import build_pika_vae_variant, pika_variant_graph_hash
from generation_studio.workflow import WorkflowDefinitionInput, _verify_runtime_evidence

OPS = runpy.run_path(str(Path(__file__).resolve().parents[2] / 'scripts/video-provision-pika.py'))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['T2VA', 'RF2VA'])
@pytest.mark.parametrize('mutation', [None, 'source', 'bound', 'audio', 'metadata_official', 'metadata_unknown', 'metadata_null', 'lora'])
async def test_pika_seamless_evidence_matches_source_and_bound(mode, mutation):
    plan = OPS['build_registration'](mode)
    payload = plan['registration_payload']
    semantic = WorkflowDefinitionInput.model_validate({k: v for k, v in payload.items() if k != 'api_graph'}).model_dump(mode='json')
    family = 'RF2VA' if mode == 'RF2VA' else 'FL2VA'
    source = build_pika_vae_variant(payload['api_graph'], family, video_vae_id='seamless_anime')
    semantic['graph_template'] = source
    semantic['runtime_bindings']['video_vae_id'] = 'seamless_anime'
    bound = copy.deepcopy(source)
    bound['6']['inputs'].update(prompt='Public technical proof.', width=768, height=1152, length=124)
    bound['7']['inputs']['noise_seed'] = 42
    if mode == 'RF2VA':
        bound['6']['inputs']['ref_images.ref_image0'] = ['__studio_h3_load_ref', 0]
        bound['__studio_h3_load_ref'] = {'class_type': 'LoadImage', 'inputs': {'image': 'technical-proof.png'}}
    graph_hash = pika_variant_graph_hash(source, family, video_vae_id='seamless_anime')
    bindings = semantic['runtime_bindings']
    if mutation == 'source': source['4']['inputs']['vae_name'] = 'minimax_h3_video_vae_fp16.safetensors'
    if mutation == 'bound': bound['4']['inputs']['vae_name'] = 'minimax_h3_video_vae_fp16.safetensors'
    if mutation == 'audio': bound['5']['inputs']['vae_name'] = 'minimax_h3_video_vae_fp16.safetensors'
    if mutation == 'metadata_official': bindings['video_vae_id'] = 'official'
    if mutation == 'metadata_unknown': bindings['video_vae_id'] = 'arbitrary.safetensors'
    if mutation == 'metadata_null': bindings['video_vae_id'] = None
    if mutation == 'lora': bound['2']['inputs']['strength_model'] = 0.8
    ref = {'node_id': '16', 'filename': 'proof.mp4', 'subfolder': 'codex_validation', 'type': 'output'}
    content = b'\x00\x00\x00\x18ftypisom' + b'\x00' * 20
    history = {'prompt': [1, 'proof01', bound, {}, ['16']], 'status': {'completed': True, 'status_str': 'success'}, 'outputs': {'16': {'images': [{k: v for k, v in ref.items() if k != 'node_id'}]}}}
    history['provider_graph_hash'] = _history_provider_graph_hash(history)
    class Adapter:
        async def history(self, prompt_id): return history
        async def fetch_output(self, reference): return content
    item = {'compiled_graph_hash': graph_hash, 'studio_definition': semantic}
    evidence = {'prompt_id': 'proof01', 'source_hash': graph_hash, 'compiled_graph_hash': graph_hash, 'output_reference': ref, 'output_sha256': hashlib.sha256(content).hexdigest()}
    if mutation is None:
        assert (await _verify_runtime_evidence(item, evidence, Adapter()))['status'] == 'verified'
    else:
        with pytest.raises(DomainError):
            await _verify_runtime_evidence(item, evidence, Adapter())


@pytest.mark.asyncio
@pytest.mark.parametrize('initial', [False, True])
@pytest.mark.parametrize('dynamic', [False, True])
@pytest.mark.parametrize('metadata', ['seamless_anime', 'official', 'unknown', None])
async def test_equal_hash_and_initial_proof_still_check_pika_metadata(initial, dynamic, metadata, monkeypatch):
    if dynamic:
        import generation_studio.workflow as workflow
        monkeypatch.setattr(workflow, "_graph_model_selectors", lambda graph: ["dynamic"])
        monkeypatch.setattr(workflow, "_is_dynamic_model_selector", lambda value: True)
    plan = OPS['build_registration']('T2VA')
    payload = plan['registration_payload']
    semantic = WorkflowDefinitionInput.model_validate({k: v for k, v in payload.items() if k != 'api_graph'}).model_dump(mode='json')
    source = build_pika_vae_variant(payload['api_graph'], 'FL2VA', video_vae_id='seamless_anime')
    semantic['graph_template'] = source
    semantic['runtime_bindings']['video_vae_id'] = metadata
    graph_hash = pika_variant_graph_hash(source, 'FL2VA', video_vae_id='seamless_anime')
    ref = {'node_id': '16', 'filename': 'proof.mp4', 'subfolder': 'codex_validation', 'type': 'output'}
    content = b'\x00\x00\x00\x18ftypisom' + b'\x00' * 20
    history = {'prompt': [1, 'proof01', source, {}, ['16']], 'status': {'completed': True, 'status_str': 'success'}, 'outputs': {'16': {'images': [{k: v for k, v in ref.items() if k != 'node_id'}]}}}
    history['provider_graph_hash'] = _history_provider_graph_hash(history)
    assert history['provider_graph_hash'] == graph_hash
    class Adapter:
        async def history(self, prompt_id): return history
        async def fetch_output(self, reference): return content
    item = {'compiled_graph_hash': graph_hash, 'studio_definition': semantic}
    evidence = {'prompt_id': 'proof01', 'source_hash': graph_hash, 'compiled_graph_hash': graph_hash, 'output_reference': ref, 'output_sha256': hashlib.sha256(content).hexdigest()}
    proof = {'state': 'submitted', 'prompt_id': 'proof01', 'graph_hash': graph_hash} if initial else None
    if metadata == 'seamless_anime':
        assert (await _verify_runtime_evidence(item, evidence, Adapter(), initial_proof=proof))['status'] == 'verified'
    else:
        with pytest.raises(DomainError):
            await _verify_runtime_evidence(item, evidence, Adapter(), initial_proof=proof)
