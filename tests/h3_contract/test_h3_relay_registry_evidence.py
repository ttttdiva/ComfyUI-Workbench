"""CPU Registry契約: 実history再読と固定Relay graphの許可bindだけを受入れる。"""
from __future__ import annotations

import copy
import hashlib

import pytest
from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.domain import DomainError
from generation_studio.h3_relay import (
    BASE_RECIPE_ID, RECIPE_ID, candidate_workflow_definition,
)
from generation_studio.workflow import _verify_runtime_evidence, canonical_json


def fixture(recipe=RECIPE_ID, method='h3', video_vae_id='official'):
    definition = candidate_workflow_definition(recipe_id=recipe, method=method, video_vae_id=video_vae_id)
    semantic = definition.model_dump(mode='json')
    graph = semantic['graph_template']
    bound = copy.deepcopy(graph)
    bound['6']['inputs']['prompt'] = 'Public technical motion proof.'
    bound['7']['inputs']['noise_seed'] = 42
    if recipe == RECIPE_ID:
        bound['18']['inputs']['seed'] = 42
    nodes = ('14', '21') if recipe == RECIPE_ID else ('14',)
    for node in nodes:
        bound[node]['inputs']['filename_prefix'] = 'codex_validation/proof_' + node
    refs = {node: {'node_id':node, 'filename':f'proof_{node}.mp4',
                  'subfolder':'codex_validation', 'type':'output'} for node in nodes}
    outputs = {node:{'gifs':[{k:v for k,v in ref.items() if k!='node_id'}]}
               for node,ref in refs.items()}
    history = {'prompt':[1,'relayproof01',bound,{},list(nodes)],
               'status':{'completed':True,'status_str':'success'},'outputs':outputs}
    payload = b'\x00\x00\x00\x18ftypisom' + b'\x00'*20
    compiled_hash = hashlib.sha256(canonical_json(graph).encode()).hexdigest()
    item = {'compiled_graph_hash':compiled_hash,'studio_definition':semantic}
    evidence = {'prompt_id':'relayproof01','source_hash':compiled_hash,
                'compiled_graph_hash':compiled_hash,'output_reference':refs[nodes[-1]],
                'output_sha256':hashlib.sha256(payload).hexdigest()}
    class Adapter:
        async def history(self,prompt_id): return history
        async def fetch_output(self,reference): return payload
    return item,evidence,history,bound,Adapter()


@pytest.mark.asyncio
@pytest.mark.parametrize('recipe', [BASE_RECIPE_ID, RECIPE_ID])
@pytest.mark.parametrize('method', ['h3','h3_fast_tail'])
async def test_verified_bound_recipe_can_attach_existing_history(recipe,method):
    item,evidence,history,_,adapter = fixture(recipe,method)
    history['provider_graph_hash'] = _history_provider_graph_hash(history)
    receipt = await _verify_runtime_evidence(item,evidence,adapter)
    assert receipt['status']=='verified' and receipt['dynamic_binding'] is True
    assert receipt['provider_graph_hash'] != receipt['compiled_graph_hash']
    assert receipt['output_reference']['node_id'] == ('21' if recipe==RECIPE_ID else '14')


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', ['one_seed','wrong_width','wrong_length','extra_lora',
    'dmad','sampler','one_audio','same_prefix','unsafe_prefix','metadata','source',
    'history_hash','incomplete','failed','missing_metadata','wrong_method','output_hash',
    'preview_only','missing_final'])
async def test_registry_rejects_nonbinding_changes_and_preview_as_final(mutation):
    item,evidence,history,bound,adapter = fixture()
    if mutation=='one_seed': bound['18']['inputs']['seed'] = 43
    if mutation=='wrong_width': bound['6']['inputs']['width'] = 768
    if mutation=='wrong_length': bound['6']['inputs']['length'] = 141
    if mutation=='extra_lora': bound['foreign'] = {'class_type':'LoraLoaderModelOnly','inputs':{}}
    if mutation=='dmad': bound['15']['inputs']['strength_model'] = 0.5
    if mutation=='sampler': bound['8']['inputs']['sampler_name'] = 'lcm'
    if mutation=='one_audio': bound['14']['inputs'].pop('audio')
    if mutation=='same_prefix': bound['21']['inputs']['filename_prefix'] = bound['14']['inputs']['filename_prefix']
    if mutation=='unsafe_prefix': bound['21']['inputs']['filename_prefix'] = '../escape'
    if mutation=='metadata': item['studio_definition']['runtime_bindings']['candidate_canvas']['scale'] = 3
    if mutation=='source': item['studio_definition']['graph_template']['15']['inputs']['strength_model'] = 0.5
    if mutation=='incomplete': history['status']['completed'] = False
    if mutation=='failed': history['status']['status_str'] = 'error'
    if mutation=='missing_metadata': item['studio_definition']['runtime_bindings'] = {}
    if mutation=='wrong_method': item['studio_definition']['runtime_bindings']['candidate_generation_method'] = 'h3_fast_tail'
    if mutation=='output_hash': evidence['output_sha256'] = '0'*64
    if mutation=='preview_only': evidence['output_reference'] = {'node_id':'14','filename':'proof_14.mp4','subfolder':'codex_validation','type':'output'}
    if mutation=='missing_final': history['outputs'].pop('21')
    history['provider_graph_hash'] = _history_provider_graph_hash(history)
    if mutation=='history_hash': history['provider_graph_hash'] = '0'*64
    with pytest.raises(DomainError):
        await _verify_runtime_evidence(item,evidence,adapter)


@pytest.mark.asyncio
@pytest.mark.parametrize('recipe', [BASE_RECIPE_ID, RECIPE_ID])
@pytest.mark.parametrize('method', ['h3', 'h3_fast_tail'])
@pytest.mark.parametrize('mutation', [None, 'source_vae', 'bound_vae', 'audio_vae', 'metadata_official', 'metadata_unknown', 'metadata_null', 'non_vae'])
async def test_registry_seamless_recipe_requires_matching_source_metadata_and_bound_graph(recipe, method, mutation):
    item, evidence, history, bound, adapter = fixture(recipe, method, 'seamless_anime')
    bindings = item['studio_definition']['runtime_bindings']
    if mutation == 'source_vae': item['studio_definition']['graph_template']['4']['inputs']['vae_name'] = 'minimax_h3_video_vae_fp16.safetensors'
    if mutation == 'bound_vae': bound['4']['inputs']['vae_name'] = 'minimax_h3_video_vae_fp16.safetensors'
    if mutation == 'audio_vae': bound['5']['inputs']['vae_name'] = 'minimax_h3_video_vae_fp16.safetensors'
    if mutation == 'metadata_official': bindings['video_vae_id'] = 'official'
    if mutation == 'metadata_unknown': bindings['video_vae_id'] = 'arbitrary.safetensors'
    if mutation == 'metadata_null': bindings['video_vae_id'] = None
    if mutation == 'non_vae': bound['8']['inputs']['sampler_name'] = 'lcm'
    history['provider_graph_hash'] = _history_provider_graph_hash(history)
    if mutation is None:
        assert (await _verify_runtime_evidence(item, evidence, adapter))['status'] == 'verified'
    else:
        with pytest.raises(DomainError):
            await _verify_runtime_evidence(item, evidence, adapter)
