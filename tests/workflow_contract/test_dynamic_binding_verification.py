import copy
import hashlib

import pytest

from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import DomainError
from generation_studio.workflow import _verify_dynamic_graph, canonical_json


class Adapter:
    async def capabilities(self):
        return ComfyCapabilities(server_version='test', object_info_hash='test', node_input_enums={
            'UNETLoader': {'unet_name': ('model.safetensors',)},
        })


def fixtures():
    template = {
        '1': {'class_type': 'UNETLoader', 'inputs': {'unet_name': '__studio_model__', 'weight_dtype': 'default'}},
        '2': {'class_type': 'LoadImage', 'inputs': {'image': '__studio_reference__'}},
        '3': {'class_type': 'Consumer', 'inputs': {'model': ['1', 0], 'seed': 42}},
    }
    graph = copy.deepcopy(template)
    graph['1']['inputs']['unet_name'] = 'model.safetensors'
    graph['2']['inputs']['image'] = 'reference.png'
    digest = lambda value: hashlib.sha256(canonical_json(value).encode()).hexdigest()
    return {'compiled_graph': template, 'compiled_graph_hash': digest(template)}, graph, digest


@pytest.mark.asyncio
async def test_dynamic_graph_accepts_only_valid_bindings():
    item, graph, digest = fixtures()
    await _verify_dynamic_graph(item, {'prompt': [0, '', graph], 'provider_graph_hash': digest(graph)}, Adapter())


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['fixed', 'node', 'link', 'model', 'image', 'class'])
async def test_dynamic_graph_rejects_other_changes(change):
    item, graph, digest = fixtures()
    if change == 'fixed':
        graph['3']['inputs']['seed'] = 43
    elif change == 'node':
        graph['4'] = copy.deepcopy(graph['3'])
    elif change == 'link':
        graph['3']['inputs']['model'] = ['2', 0]
    elif change == 'model':
        graph['1']['inputs']['unet_name'] = 'other.safetensors'
    elif change == 'image':
        graph['2']['inputs']['image'] = '../reference.png'
    else:
        graph['3']['class_type'] = 'Other'
    with pytest.raises(DomainError):
        await _verify_dynamic_graph(item, {'prompt': [0, '', graph], 'provider_graph_hash': digest(graph)}, Adapter())

@pytest.mark.asyncio
async def test_verify_runtime_evidence_checks_history_graph():
    from generation_studio.workflow import _verify_runtime_evidence

    item, graph, digest = fixtures()
    item['studio_definition'] = {'graph_template': item['compiled_graph']}
    history = {'prompt': [0, '', graph], 'provider_graph_hash': digest(graph),
               'status': {'completed': True, 'status_str': 'success'},
               'outputs': {'3': {'images': [{'filename': 'result.png', 'type': 'output'}]}}}

    class HistoryAdapter(Adapter):
        async def history(self, prompt_id):
            return history

        async def fetch_output(self, reference):
            return b'\x89PNG\r\n\x1a\nexample'

    evidence = {'prompt_id': 'prompt-1', 'source_hash': item['compiled_graph_hash'],
                'compiled_graph_hash': item['compiled_graph_hash']}
    receipt = await _verify_runtime_evidence(item, evidence, HistoryAdapter())
    assert receipt['dynamic_binding'] is True
    graph['3']['inputs']['seed'] = 43
    history['provider_graph_hash'] = digest(graph)
    with pytest.raises(DomainError):
        await _verify_runtime_evidence(item, evidence, HistoryAdapter())


@pytest.mark.parametrize('live_folders, accepted', [(('artist-v1',), True), (('other',), False)])
def test_kaloscope_encoder_model_folder_is_checked_against_live_enum(live_folders, accepted):
    from generation_studio.workflow import WorkflowDefinitionInput
    from generation_studio.workflow import _missing_capabilities

    definition = WorkflowDefinitionInput(name='kaloscope', graph_template={
        '1': {'class_type': 'KaloscopeStyleEncoderLoader', 'inputs': {'model_folder': 'artist-v1', 'device': 'auto'}},
    })
    live = ComfyCapabilities(
        server_version='test', object_info_hash='test', node_classes=('KaloscopeStyleEncoderLoader',),
        node_inputs={'KaloscopeStyleEncoderLoader': ('model_folder', 'device')},
        node_input_enums={'KaloscopeStyleEncoderLoader': {'model_folder': live_folders, 'device': ('auto', 'cpu', 'cuda')}},
    )
    missing = _missing_capabilities(definition, live)
    assert (missing == []) is accepted
    assert ('artist-v1' in missing) is not accepted
