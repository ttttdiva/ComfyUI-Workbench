from __future__ import annotations

import copy
import hashlib
import hmac
import time
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from generation_studio import h3_turbo_readiness as readiness
from generation_studio.h3_turbo_receipt import (
    H3TurboHmacAuthority,
    H3TurboReceiptError,
    H3TurboRuntimeProvider,
    canonical_h3_turbo_receipt_payload,
    verify_h3_turbo_runtime_receipt,
)


def _digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture
def evidence():
    now = int(time.time())
    key = b'fixture-only-key-' * 3
    process = {'pid': 42, 'started_at': now - 30, 'executable_sha256': _digest('exe'),
               'endpoint_sha256': _digest('endpoint'), 'instance_sha256': _digest('instance')}
    snapshot = readiness.H3TurboDependencySnapshot(
        readiness.NODE_COMMIT, readiness.NODE_SOURCE_SHA256, _digest('node actual bytes'),
        readiness.GRID_SHA256, readiness.MODEL_SHA256, readiness.BASE_MODEL_SHA256, _digest('object info'))
    dependencies = asdict(snapshot)
    del dependencies['loaded_code_verified']
    payload = {'version': 1, 'issuer': 'local-runtime-owner', 'issued_at': now - 1, 'expires_at': now + 250,
               'process': process, 'dependencies': dependencies, 'loaded_code_verified': True,
               'loaded_module_origin_sha256': _digest('module origin'),
               'loaded_module_sha256': snapshot.node_source_file_sha256,
               'loaded_class_names': ['MiniMaxH3TurboLoRA', 'MiniMaxH3TurboSampler']}
    def sign(body):
        return hmac.new(key, canonical_h3_turbo_receipt_payload(body), hashlib.sha256).hexdigest()
    return {'now': now, 'snapshot': snapshot, 'identity': {'process': process, 'observed_at': now},
            'receipt': {'payload': payload, 'signature': sign(payload)},
            'authority': H3TurboHmacAuthority('local-runtime-owner', key), 'sign': sign}


def _verify(ev):
    return verify_h3_turbo_runtime_receipt(receipt=ev['receipt'], authority=ev['authority'],
            process_identity=ev['identity'], snapshot=ev['snapshot'], now=ev['now'])


def test_trusted_runtime_attestation_with_fresh_matching_snapshot(evidence):
    result = _verify(evidence)
    assert result.process == evidence['identity']['process']
    assert result.dependencies['node_source_file_sha256'] == evidence['snapshot'].node_source_file_sha256
    assert len(result.receipt_sha256) == 64
    assert not hasattr(result, 'signature')
    assert evidence['snapshot'].loaded_code_verified is False


@pytest.mark.parametrize('mutation', ['missing', 'signature', 'authority', 'stale', 'future', 'expired',
    'unverified', 'process', 'stale_process', 'node_file', 'grid', 'base', 'object_info',
    'class_missing', 'loaded_origin', 'loaded_module', 'unknown_field', 'forged_snapshot', 'long_lived'])
def test_missing_forged_stale_or_mismatched_proof_is_rejected(evidence, mutation):
    ev = evidence
    payload = ev['receipt']['payload']
    if mutation == 'missing':
        ev['receipt'] = None
    elif mutation == 'signature':
        ev['receipt']['signature'] = 'f' * 64
    elif mutation == 'authority':
        ev['authority'] = None
    elif mutation == 'stale':
        payload['issued_at'] = ev['now'] - 301
    elif mutation == 'future':
        payload['issued_at'] = ev['now'] + 1
    elif mutation == 'expired':
        payload['expires_at'] = ev['now']
    elif mutation == 'long_lived':
        payload['expires_at'] = ev['now'] + 301
    elif mutation == 'unverified':
        payload['loaded_code_verified'] = False
    elif mutation == 'process':
        ev['identity']['process'] = {**ev['identity']['process'], 'pid': 43}
    elif mutation == 'stale_process':
        ev['identity']['observed_at'] -= 301
    elif mutation == 'node_file':
        ev['snapshot'] = replace(ev['snapshot'], node_source_file_sha256=_digest('different'))
    elif mutation == 'grid':
        ev['snapshot'] = replace(ev['snapshot'], grid_sha256=_digest('different'))
    elif mutation == 'base':
        ev['snapshot'] = replace(ev['snapshot'], base_sha256=_digest('different'))
    elif mutation == 'object_info':
        ev['snapshot'] = replace(ev['snapshot'], object_info_sha256=_digest('different'))
    elif mutation == 'class_missing':
        payload['loaded_class_names'].remove('MiniMaxH3TurboSampler')
    elif mutation == 'loaded_origin':
        payload['loaded_module_origin_sha256'] = '0' * 64
    elif mutation == 'loaded_module':
        payload['loaded_module_sha256'] = _digest('different loaded bytes')
    elif mutation == 'unknown_field':
        payload['extra'] = 'untrusted'
    elif mutation == 'forged_snapshot':
        ev['snapshot'] = replace(ev['snapshot'], loaded_code_verified=True)
    if mutation not in ('missing', 'signature'):
        ev['receipt']['signature'] = ev['sign'](payload)
    with pytest.raises(H3TurboReceiptError):
        _verify(ev)


def test_mutating_attestation_cannot_be_approved_by_signature(evidence):
    evidence['receipt']['payload']['loaded_module_origin_sha256'] = _digest('other module origin')
    with pytest.raises(H3TurboReceiptError, match='trusted authority'):
        _verify(evidence)


@pytest.mark.asyncio
async def test_generic_provider_rejects_execution_and_diagnostic_checks_process(evidence, monkeypatch):
    async def identity():
        return copy.deepcopy(evidence['identity'])
    async def receipt():
        return evidence['receipt']
    async def object_info():
        return {'fixture': True}
    monkeypatch.setattr(readiness, 'inspect_h3_turbo_dependencies', lambda **kwargs: evidence['snapshot'])
    provider = H3TurboRuntimeProvider(authority=evidence['authority'], process_identity=identity, receipt=receipt,
              object_info=object_info, node_directory=Path('unused'), lora_search_roots=[], diffusion_search_roots=[])
    with pytest.raises(H3TurboReceiptError, match='execution-bound'):
        await provider.verify()
    assert (await provider._inspect_signed_observations()).issuer == 'local-runtime-owner'

    calls = 0
    async def restarted():
        nonlocal calls
        calls += 1
        result = copy.deepcopy(evidence['identity'])
        if calls == 2:
            result['process']['instance_sha256'] = _digest('new process')
        return result
    provider._identity = restarted
    with pytest.raises(H3TurboReceiptError, match='process changed'):
        await provider._inspect_signed_observations()

@pytest.mark.asyncio
async def test_execution_verifier_uses_scoped_registry_and_signed_runtime(evidence, monkeypatch):
    from types import SimpleNamespace

    from generation_studio.comfy import comfy_unet_model_id
    from generation_studio.h3_turbo import BASE_MODEL_FILENAME
    from generation_studio.h3_turbo_receipt import H3TurboExecutionVerifier
    from generation_studio.h3_video_vae import native_graph_hash
    from generation_studio.video import VideoWorkflowSelection, VideoWorkflowSelector

    graph = {'1': {'class_type': 'Fixture', 'inputs': {}}}
    graph_hash = native_graph_hash(graph)
    model = comfy_unet_model_id(BASE_MODEL_FILENAME)
    pin = {'mode': 'T2VA', 'source_workflow_version_id': 'wfv_source0001',
           'source_render_profile_id': 'rpf_source0001', 'source_video_profile_id': 'vpf_source0001',
           'source_graph_hash': graph_hash, 'workflow_version_id': 'wfv_turbotest01',
           'compiled_graph_hash': graph_hash, 'selector_id': 'wsl_turbotest01',
           'render_profile_id': 'rpf_turbotest01', 'profile_id': 'vpf_turbotest01',
           'model_id': model, 'roles': []}
    selector = VideoWorkflowSelector(selector_id=pin['selector_id'], workflow_version_id=pin['workflow_version_id'],
        render_profile_id=pin['render_profile_id'], model_id=model, adapter_id='wad_turbotest01', verified=True,
        capabilities=('text_to_video',), evidence={'native_h3': True, 'h3_turbo': True, 'h3_mode': 'T2VA',
                                                    'supported_binding_roles': [], 'turbo_registry': pin})
    selection = VideoWorkflowSelection.model_validate({'workflow_selector_id': selector.selector_id,
        'workflow_version_id': selector.workflow_version_id, 'render_profile_id': selector.render_profile_id,
        'generation_model_id': model, 'adapter_id': selector.adapter_id, 'verified': True,
        'generation_method': 'h3_turbo', 'relay_hires': False})
    request = {'video_selector_id': selector.selector_id, 'workflow_version_id': selector.workflow_version_id,
        'model_id': model, 'adapter_id': selector.adapter_id, 'workflow_selection': selection.model_dump(mode='json'),
        'asset_bindings': [], 'generation_method': 'h3_turbo', 'relay_hires': False, 'h3_mode': 'T2VA',
        'h3_turbo_settings': selection.h3_turbo_settings.model_dump(mode='json'),
        'compiled_graph_hash': graph_hash, 'h3_turbo_registry': copy.deepcopy(pin)}
    record = {'workflow_version_id': selector.workflow_version_id, 'compiled_graph_hash': graph_hash, 'compiled_graph': graph}
    scope = object()
    adapter = object()
    class Registry:
        async def resolve_video_selector(self, actual_scope, selector_id, **kwargs):
            assert actual_scope is scope
            assert selector_id == selector.selector_id
            return selector
    async def identity():
        return copy.deepcopy(evidence['identity'])
    async def receipt():
        return evidence['receipt']
    async def object_info():
        return {'fixture': True}
    monkeypatch.setattr(readiness, 'inspect_h3_turbo_dependencies', lambda **kwargs: evidence['snapshot'])
    provider = H3TurboRuntimeProvider(authority=evidence['authority'], process_identity=identity, receipt=receipt,
        object_info=object_info, node_directory=Path('unused'), lora_search_roots=[], diffusion_search_roots=[],
        adapter=adapter)
    verifier = H3TurboExecutionVerifier(registry=Registry(), runtime_provider=provider)
    with pytest.raises(H3TurboReceiptError, match='execution-bound'):
        await verifier.verify_h3_turbo(selector)
    with pytest.raises(H3TurboReceiptError, match='execution-bound'):
        await verifier.verify_h3_turbo_execution(scope, run=SimpleNamespace(request_json=request),
                                                 workflow_record=record, adapter=adapter)
    with pytest.raises(H3TurboReceiptError):
        await verifier.verify_h3_turbo_execution(scope, run=SimpleNamespace(request_json=request),
                                                 workflow_record=record, adapter=object())
    forged = copy.deepcopy(request)
    forged['h3_turbo_registry']['source_graph_hash'] = _digest('forged')
    with pytest.raises(H3TurboReceiptError):
        await verifier.verify_h3_turbo_execution(scope, run=SimpleNamespace(request_json=forged),
                                                 workflow_record=record, adapter=adapter)
    evidence['receipt']['signature'] = 'f' * 64
    with pytest.raises(H3TurboReceiptError):
        await verifier.verify_h3_turbo(selector)


def test_operator_factory_load_is_explicit_and_fail_closed(evidence, monkeypatch):
    import sys
    from types import ModuleType

    from generation_studio.h3_turbo_receipt import load_h3_turbo_verifier_from_environment

    key = 'GENERATION_STUDIO_H3_TURBO_PROVIDER_FACTORY'
    monkeypatch.delenv(key, raising=False)
    class Registry:
        async def resolve_video_selector(self, *args, **kwargs):
            pass
    registry, adapter = Registry(), object()
    assert load_h3_turbo_verifier_from_environment(registry=registry, adapter=adapter) is None
    module = ModuleType('fixture_h3_turbo_provider')
    async def supplier():
        return {}
    def factory(*, adapter):
        return H3TurboRuntimeProvider(authority=evidence['authority'], process_identity=supplier,
            receipt=supplier, object_info=supplier, node_directory=Path('unused'),
            lora_search_roots=[], diffusion_search_roots=[], adapter=adapter)
    module.factory = factory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv(key, 'fixture_h3_turbo_provider:factory')
    assert load_h3_turbo_verifier_from_environment(registry=registry, adapter=adapter) is not None
    module.factory = lambda **kwargs: factory(adapter=object())
    assert load_h3_turbo_verifier_from_environment(registry=registry, adapter=adapter) is None
    monkeypatch.setenv(key, 'bad; input')
    assert load_h3_turbo_verifier_from_environment(registry=registry, adapter=adapter) is None
    monkeypatch.setenv(key, 'missing_module:factory')
    assert load_h3_turbo_verifier_from_environment(registry=registry, adapter=adapter) is None


@pytest.mark.parametrize("mutation", ["missing", "plain", "snapshot_plain"])
def test_signed_proof_must_bind_fixed_alias(evidence, mutation):
    ev = evidence
    deps = ev["receipt"]["payload"]["dependencies"]
    if mutation == "missing": del deps["base_name"]
    elif mutation == "plain": deps["base_name"] = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    else: ev["snapshot"] = replace(ev["snapshot"], base_name="minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    ev["receipt"]["signature"] = ev["sign"](ev["receipt"]["payload"])
    with pytest.raises(H3TurboReceiptError): _verify(ev)
