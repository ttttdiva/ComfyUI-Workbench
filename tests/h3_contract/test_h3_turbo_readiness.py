from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from generation_studio import h3_turbo_readiness as readiness
from generation_studio.h3_turbo import BASE_MODEL_FILENAME, MODEL_FILENAME


def _info():
    return {
        'MiniMaxH3TurboLoRA': {'input': {'required': {
            'model': ['MODEL'], 'lora_name': [[MODEL_FILENAME]],
            'strength': ['FLOAT', {'default': 1.0, 'min': -10.0, 'max': 10.0}], 'low_vram': ['BOOLEAN', {'default': False}],
        }}, 'output': ['MODEL']},
        'MiniMaxH3TurboSampler': {'input': {'required': {}}, 'output': ['SAMPLER']},
        'UNETLoader': {'input': {'required': {'unet_name': [[BASE_MODEL_FILENAME]]}}},
    }


@pytest.fixture
def dependencies(tmp_path, monkeypatch):
    node = tmp_path / 'node'
    lora = tmp_path / 'loras'
    base = tmp_path / 'diffusion_models'
    for directory in (node, lora, base):
        directory.mkdir()
    files = [(node / '__init__.py', 'NODE_SOURCE_SHA256', b'official node fixture'),
             (node / readiness.GRID_FILENAME, 'GRID_SHA256', b'official grid fixture'),
             (lora / MODEL_FILENAME, 'MODEL_SHA256', b'official lora fixture'),
             (base / BASE_MODEL_FILENAME, 'BASE_MODEL_SHA256', b'official base fixture')]
    for path, constant, data in files:
        path.write_bytes(data)
        monkeypatch.setattr(readiness, constant, hashlib.sha256(data).hexdigest())
    return {'node_directory': node, 'object_info': _info(), 'lora_search_roots': [lora], 'diffusion_search_roots': [base]}, files


def test_current_dependency_snapshot_does_not_attest_loaded_code(dependencies):
    args, _ = dependencies
    snapshot = readiness.inspect_h3_turbo_dependencies(**args)
    assert snapshot.loaded_code_verified is False
    assert len(snapshot.object_info_sha256) == 64


@pytest.mark.parametrize('index', range(4))
def test_dependency_hashes_are_checked_against_current_files(dependencies, index):
    args, files = dependencies
    readiness.inspect_h3_turbo_dependencies(**args)
    files[index][0].write_bytes(b'changed')
    with pytest.raises(readiness.H3TurboReadinessError):
        readiness.inspect_h3_turbo_dependencies(**args)


def test_first_lora_loader_winner_cannot_be_shadowed(dependencies, tmp_path):
    args, _ = dependencies
    shadow = tmp_path / 'shadow'
    shadow.mkdir()
    (shadow / MODEL_FILENAME).write_bytes(b'untrusted different lora')
    args['lora_search_roots'].insert(0, shadow)
    with pytest.raises(readiness.H3TurboReadinessError):
        readiness.inspect_h3_turbo_dependencies(**args)


def test_windows_line_endings_verify_upstream_source_without_hiding_file_hash(dependencies, monkeypatch):
    args, files = dependencies
    files[0][0].write_bytes(b"line one\r\nline two\r\n")
    monkeypatch.setattr(readiness, 'NODE_SOURCE_SHA256', hashlib.sha256(b"line one\nline two\n").hexdigest())
    snapshot = readiness.inspect_h3_turbo_dependencies(**args)
    assert snapshot.node_source_sha256 != snapshot.node_source_file_sha256


@pytest.mark.parametrize('change', ['node_missing', 'input_type', 'sampler_output', 'missing_grid', 'unet_enum'])
def test_invalid_live_or_disk_dependencies_fail_closed(dependencies, change):
    args, files = dependencies
    if change == 'node_missing':
        del args['object_info']['MiniMaxH3TurboSampler']
    elif change == 'input_type':
        args['object_info']['MiniMaxH3TurboLoRA']['input']['required']['model'] = ['STRING']
    elif change == 'sampler_output':
        args['object_info']['MiniMaxH3TurboSampler']['output'] = ['MODEL']
    elif change == 'missing_grid':
        files[1][0].unlink()
    else:
        args['object_info']['UNETLoader']['input']['required']['unet_name'] = [[]]
    with pytest.raises(readiness.H3TurboReadinessError):
        readiness.inspect_h3_turbo_dependencies(**args)


def test_public_turbo_schemas_accept_projection_and_reject_incompatible_selection():
    root = Path(__file__).resolve().parents[2] / 'packages' / 'contracts' / 'json-schema'
    profile_schema = json.loads((root / 'video-profile.schema.json').read_text(encoding='utf-8'))
    selection_schema = json.loads((root / 'video-workflow-selection.schema.json').read_text(encoding='utf-8'))
    Draft202012Validator.check_schema(profile_schema)
    Draft202012Validator.check_schema(selection_schema)
    # Test only the new fields without fetching referenced schemas.
    profile_props = profile_schema['properties']
    for name, value in {'generation_method': 'h3_turbo', 'turbo_dependency_status': 'unverified',
                        'unavailable_reason': '未検証', 'turbo_steps': [4, 6, 8],
                        'turbo_default_steps': 6, 'turbo_strength': 1.0, 'turbo_low_vram': False}.items():
        assert Draft202012Validator(profile_props[name]).is_valid(value)
    validator = Draft202012Validator({'allOf': selection_schema['allOf'], 'properties': selection_schema['properties']})
    selection = {'generation_method': 'h3_turbo', 'h3_turbo_settings': {'steps': 6, 'strength': 1.0, 'low_vram': False},
                 'relay_hires': False, 'named_parameters': [{'name': 'steps', 'value': 6}]}
    assert validator.is_valid(selection)
    for mutation in ({'relay_hires': True}, {'h3_turbo_settings': {'steps': 5}},
                     {'named_parameters': [{'name': 'steps', 'value': 5}]},
                     {'named_parameters': [{'name': 'steps', 'value': 4}]},
                     {'local_video_adapter_id': 'wad_local_12345678'}):
        assert not validator.is_valid({**selection, **mutation})
