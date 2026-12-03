from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from generation_studio.anima_reference import (
    ANYTEST_ID, ANYTEST_FILENAME, INPAINT_ID, INPAINT_FILENAME, INPAINT_SHA256,
    INPAINT_REQUIRED_INPUTS, AnimaReferenceError,
    inspect_reference, reference_options, default_reference_patch,
    attest_inpaint_reference, add_inpaint_reference_mask,
)


def capabilities(names=(ANYTEST_FILENAME, INPAINT_FILENAME)):
    return SimpleNamespace(
        available=True, node_classes=tuple(INPAINT_REQUIRED_INPUTS),
        node_inputs={name: tuple(fields) for name, fields in INPAINT_REQUIRED_INPUTS.items()},
        node_input_enums={"ModelPatchLoader": {"name": names}},
    )


def attestation(name=INPAINT_FILENAME, **overrides):
    values = dict(model_patch_name=name, sha256=INPAINT_SHA256, cond_in_channels=4, inpaint_masked_input=True)
    values.update(overrides)
    return SimpleNamespace(**values)


def graph():
    return {
        "6": {"class_type": "EmptyLatentImage", "inputs": {"width": 832, "height": 1216, "batch_size": 1}},
        "7": {"class_type": "KSampler", "inputs": {"latent_image": ["6", 0], "model": ["12", 0], "denoise": 1.0}},
        "12": {"class_type": "AnimaLLLiteApply", "inputs": {"image": ["10", 0], "model_patch": ["11", 0]}},
    }


@pytest.mark.parametrize('value', [None, SimpleNamespace(available=False), SimpleNamespace(available='true')])
def test_missing_runtime(value):
    assert inspect_reference(value, INPAINT_ID).reason == 'anima_reference_comfy_unavailable'


@pytest.mark.parametrize('patch', ['unknown', '', 'anima-lllite-inpainting-v2.safetensors', None, []])
def test_opaque_patch_id_only(patch):
    assert inspect_reference(capabilities(), patch).reason == 'anima_reference_unknown_adapter'


def test_inpainting_independent_of_anytest_and_sam():
    caps = capabilities((INPAINT_FILENAME,))
    assert inspect_reference(caps, INPAINT_ID).ready
    assert not inspect_reference(caps, ANYTEST_ID).ready
    assert default_reference_patch(caps) == INPAINT_ID
    assert all('SAM' not in name for name in caps.node_classes)


def test_anytest_does_not_require_inpainting_schema():
    caps = capabilities((ANYTEST_FILENAME,))
    caps.node_classes = ('LoadImage', 'ModelPatchLoader', 'AnimaLLLiteApply')
    caps.node_inputs = {}
    assert inspect_reference(caps, ANYTEST_ID).ready
    assert default_reference_patch(caps) == ANYTEST_ID


@pytest.mark.parametrize('node', tuple(INPAINT_REQUIRED_INPUTS))
def test_missing_each_reference_node(node):
    caps = capabilities()
    caps.node_classes = tuple(value for value in caps.node_classes if value != node)
    assert inspect_reference(caps, INPAINT_ID).reason == 'anima_reference_node_missing'


@pytest.mark.parametrize('node,field', [('AnimaLLLiteApply', 'mask'), ('AnimaLLLiteApply', 'model_patch'), ('SolidMask', 'value'), ('LoadImage', 'image')])
def test_live_input_contract(node, field):
    caps = capabilities()
    caps.node_inputs[node] = tuple(value for value in caps.node_inputs[node] if value != field)
    assert inspect_reference(caps, INPAINT_ID).reason == 'anima_reference_schema_mismatch'


def test_wrong_model_never_substitutes_anytest():
    assert inspect_reference(capabilities((ANYTEST_FILENAME,)), INPAINT_ID).reason == 'anima_reference_model_missing'


def test_nested_windows_enum_uses_exact_canonical_winner():
    caps = capabilities(('Anima\\' + INPAINT_FILENAME,))
    assert attest_inpaint_reference(caps, lambda name: attestation(name)) == 'Anima/' + INPAINT_FILENAME


def test_ambiguous_model_fails():
    caps = capabilities((INPAINT_FILENAME, 'Anima/' + INPAINT_FILENAME))
    assert inspect_reference(caps, INPAINT_ID).reason == 'anima_reference_model_ambiguous'


@pytest.mark.parametrize('prefix', ['../', '/', 'C:/', 'x//', 'x/./', '\\server\\', 'bad\x00/'])
def test_unsafe_enum_is_rejected(prefix):
    assert not inspect_reference(capabilities((prefix + INPAINT_FILENAME,)), INPAINT_ID).ready


def test_catalog_options_are_explicit_and_bounded():
    options = reference_options(capabilities((ANYTEST_FILENAME,)))
    assert {item['option_id'] for item in options} == {ANYTEST_ID, INPAINT_ID}
    assert all(len(item['label']) <= 240 for item in options)
    assert 'experimental' in options[1]['label']
    assert 'missing' in options[1]['label']


@pytest.mark.parametrize('fact,reason', [
    (None, 'anima_reference_file_unreadable'),
    (attestation(model_patch_name=ANYTEST_FILENAME), 'anima_reference_file_identity_mismatch'),
    (attestation(sha256='0'*64), 'anima_reference_hash_mismatch'),
    (attestation(cond_in_channels=3), 'anima_reference_metadata_mismatch'),
    (attestation(inpaint_masked_input=False), 'anima_reference_metadata_mismatch'),
    (attestation(inpaint_masked_input='true'), 'anima_reference_metadata_mismatch'),
])
def test_attestation_failure_reasons(fact, reason):
    with pytest.raises(AnimaReferenceError) as error:
        attest_inpaint_reference(capabilities(), lambda name: fact)
    assert error.value.reason == reason


def test_no_file_access_for_unavailable_schema():
    caps = capabilities()
    caps.node_inputs = {}
    def loader(name):
        pytest.fail('file access before schema check')
    with pytest.raises(AnimaReferenceError):
        attest_inpaint_reference(caps, loader)


def test_file_exception_is_sanitized():
    def loader(name):
        raise OSError('SECRET private path')
    with pytest.raises(AnimaReferenceError) as error:
        attest_inpaint_reference(capabilities(), loader)
    assert 'SECRET' not in str(error.value)


def test_explicit_black_conditioning_mask_only():
    target = graph()
    original = deepcopy(target)
    add_inpaint_reference_mask(target)
    assert target['13'] == {'class_type': 'SolidMask', 'inputs': {'value': 0.0, 'width': 832, 'height': 1216}}
    assert target['12']['inputs']['mask'] == ['13', 0]
    assert target['6'] == original['6'] and target['7'] == original['7']
    assert not {'VAEEncode','SetLatentNoiseMask'} & {node['class_type'] for node in target.values()}


@pytest.mark.parametrize('denoise', [0, 0.65, float('nan'), True, '1'])
def test_fresh_latent_requires_full_denoise(denoise):
    target = graph()
    target['7']['inputs']['denoise'] = denoise
    with pytest.raises(AnimaReferenceError) as error:
        add_inpaint_reference_mask(target)
    assert error.value.reason == 'anima_reference_requires_full_denoise'
    assert '13' not in target


@pytest.mark.parametrize('kind', ['occupied', 'encoded', 'redirected', 'preset_mask', 'missing'])
def test_body_repair_and_foreign_graphs_are_not_repurposed(kind):
    target = graph()
    if kind == 'occupied': target['13'] = {}
    elif kind == 'encoded': target['6']['class_type'] = 'VAEEncode'
    elif kind == 'redirected': target['7']['inputs']['latent_image'] = ['26',0]
    elif kind == 'preset_mask': target['12']['inputs']['mask'] = ['22',0]
    else: del target['6']
    original = deepcopy(target)
    with pytest.raises(AnimaReferenceError):
        add_inpaint_reference_mask(target)
    assert target == original


@pytest.mark.parametrize('width', [True, 0, 4097, '832', 832.0])
def test_invalid_mask_dimensions(width):
    target = graph()
    target['6']['inputs']['width'] = width
    with pytest.raises(AnimaReferenceError):
        add_inpaint_reference_mask(target)
