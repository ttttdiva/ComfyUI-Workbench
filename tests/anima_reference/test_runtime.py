from __future__ import annotations

import hashlib
import io
import json
import struct
from pathlib import Path

import pytest

from generation_studio.anima_reference_runtime import (
    RuntimePreparationError, file_facts, verify_download, download_missing_model,
    capabilities_from_object_info, read_object_info, resolve_ui_root,
)


def model_bytes(metadata=None):
    header = json.dumps({'__metadata__': metadata if metadata is not None else {
        'lllite.cond_in_channels':'4', 'lllite.inpaint_masked_input':'true'
    }}).encode()
    return struct.pack('<Q',len(header)) + header + b'weight fixture'


def run_download(destination, data, **kwargs):
    return download_missing_model(destination,
        opener=lambda *a,**k: io.BytesIO(data),
        expected_sha256=hashlib.sha256(data).hexdigest(), expected_size=len(data), **kwargs)


def test_new_download_is_verified_and_published(tmp_path):
    data=model_bytes()
    target=tmp_path/'model.safetensors'
    result=run_download(target,data)
    assert result['action']=='downloaded' and target.read_bytes()==data
    assert not list(tmp_path.glob('*.part')) and not list(tmp_path.glob('.anima-download-*'))


def test_existing_correct_file_is_reused_without_network(tmp_path):
    data=model_bytes()
    target=tmp_path/'model.safetensors'; target.write_bytes(data)
    def forbidden(*a,**k): pytest.fail('unexpected network')
    result=download_missing_model(target,opener=forbidden,expected_sha256=hashlib.sha256(data).hexdigest(),expected_size=len(data))
    assert result['action']=='reused'


def test_wrong_existing_file_is_never_overwritten(tmp_path):
    target=tmp_path/'model.safetensors'; target.write_bytes(b'old file')
    with pytest.raises(RuntimePreparationError): run_download(target,model_bytes())
    assert target.read_bytes()==b'old file'


@pytest.mark.parametrize('payload', [b'HTML', b'', model_bytes()[:-1], model_bytes()+b'extra'])
def test_failed_download_leaves_no_target_or_parts(tmp_path,payload):
    data=model_bytes(); target=tmp_path/'model.safetensors'
    with pytest.raises(RuntimePreparationError):
        download_missing_model(target,opener=lambda *a,**k:io.BytesIO(payload),expected_sha256=hashlib.sha256(data).hexdigest(),expected_size=len(data))
    assert list(tmp_path.iterdir())==[]


def test_interrupted_download_cleans_temp(tmp_path):
    class Broken(io.BytesIO):
        def read(self,*a): raise OSError('interrupted')
    with pytest.raises(OSError):
        download_missing_model(tmp_path/'model.safetensors',opener=lambda *a,**k:Broken())
    assert list(tmp_path.iterdir())==[]


def test_concurrent_creation_is_not_overwritten(tmp_path,monkeypatch):
    import generation_studio.anima_reference_runtime as runtime
    target=tmp_path/'model.safetensors'
    actual_link=runtime.os.link
    def race(source,destination):
        target.write_bytes(b'concurrent user file')
        actual_link(source,destination)
    monkeypatch.setattr(runtime.os,'link',race)
    with pytest.raises(RuntimePreparationError): run_download(target,model_bytes())
    assert target.read_bytes()==b'concurrent user file'
    assert sorted(p.name for p in tmp_path.iterdir())==['model.safetensors']


@pytest.mark.parametrize('metadata',[{'lllite.cond_in_channels':'3','lllite.inpaint_masked_input':'true'}, {'lllite.cond_in_channels':'4','lllite.inpaint_masked_input':'false'}, {}])
def test_wrong_weight_metadata_rejected(tmp_path,metadata):
    with pytest.raises(RuntimePreparationError): run_download(tmp_path/'model.safetensors',model_bytes(metadata))


@pytest.mark.parametrize('payload', [struct.pack('<Q',2**40), struct.pack('<Q',1000)+b'{}', struct.pack('<Q',2)+b'[]', struct.pack('<Q',3)+b'???'])
def test_invalid_safetensors_headers(tmp_path,payload):
    path=tmp_path/'model.safetensors'; path.write_bytes(payload)
    with pytest.raises(RuntimePreparationError): file_facts(path)


def test_object_info_optional_mask_preserved():
    info={'AnimaLLLiteApply':{'input':{'required':{'model':['MODEL']},'optional':{'mask':['MASK']}}},
          'ModelPatchLoader':{'input':{'required':{'name':[['foo.safetensors']]}}}}
    caps=capabilities_from_object_info(info)
    assert set(caps.node_inputs['AnimaLLLiteApply'])=={'model','mask'}
    assert caps.node_input_enums['ModelPatchLoader']['name']==('foo.safetensors',)


@pytest.mark.parametrize('url',['file:///tmp/object_info','http://user:password@localhost','https://localhost/?token=x','http://localhost/#fragment'])
def test_url_secrets_and_non_http_rejected(url):
    def forbidden(*a,**k): pytest.fail('network should not occur')
    with pytest.raises(RuntimePreparationError): read_object_info(url,opener=forbidden)


def test_object_info_only_endpoint():
    calls=[]
    def opener(url,**kwargs):
        calls.append(url); return io.BytesIO(b'{}')
    assert read_object_info('http://localhost:8188/',opener=opener)=={}
    assert calls==['http://localhost:8188/object_info']


def test_root_supports_portable_or_core(tmp_path):
    core=tmp_path/'ComfyUI'; core.mkdir(); (core/'folder_paths.py').write_text('')
    assert resolve_ui_root(tmp_path)==core and resolve_ui_root(core)==core


def test_non_runtime_root_is_rejected(tmp_path):
    with pytest.raises(RuntimePreparationError): resolve_ui_root(tmp_path)
