from __future__ import annotations

import copy
import hashlib
import hmac
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, replace

import pytest
from generation_studio import h3_turbo_readiness as readiness
from generation_studio import h3_turbo_runtime as runtime
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.h3_turbo import BASE_MODEL_FILENAME, MODEL_FILENAME
from generation_studio.h3_turbo_receipt import (
    H3TurboHmacAuthority,
    H3TurboReceiptError,
    canonical_h3_turbo_receipt_payload,
)


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


@pytest.fixture
def setup_provider(tmp_path, monkeypatch):
    real_inspector = readiness.inspect_h3_turbo_dependencies
    node = tmp_path / "node"
    lora = tmp_path / "lora"
    base = tmp_path / "base"
    for directory in (node, lora, base):
        directory.mkdir()
    for path in (node / "__init__.py", node / readiness.GRID_FILENAME,
                 lora / MODEL_FILENAME, base / BASE_MODEL_FILENAME):
        path.write_bytes(b"fixture")
    now = int(time.time())
    process = {"pid": 42, "started_at": now - 20, "executable_sha256": digest("exe"),
               "endpoint_sha256": digest("endpoint"), "instance_sha256": digest("instance")}
    snapshot = readiness.H3TurboDependencySnapshot(
        readiness.NODE_COMMIT, readiness.NODE_SOURCE_SHA256, digest("source"), readiness.GRID_SHA256,
        readiness.MODEL_SHA256, readiness.BASE_MODEL_SHA256, digest("object_info"))
    dependencies = asdict(snapshot)
    del dependencies["loaded_code_verified"]
    payload = {"version": 1, "issuer": "test-owner", "issued_at": now - 1, "expires_at": now + 120,
               "process": process, "dependencies": dependencies, "loaded_code_verified": True,
               "loaded_module_origin_sha256": runtime._origin_hash(node / "__init__.py"),
               "loaded_module_sha256": snapshot.node_source_file_sha256,
               "loaded_class_names": ["MiniMaxH3TurboLoRA", "MiniMaxH3TurboSampler"]}
    key = b"only-for-this-test-" * 3

    def sign():
        return hmac.new(key, canonical_h3_turbo_receipt_payload(payload), hashlib.sha256).hexdigest()

    envelope = {"payload": payload, "signature": sign()}
    state = {"process": process, "snapshot": snapshot, "receipt": envelope}

    def observe(_adapter):
        return {"process": copy.deepcopy(state["process"]), "observed_at": int(time.time())}

    async def receipt():
        return copy.deepcopy(state["receipt"])

    class Response:
        @staticmethod
        def json():
            return {"fixture": True}

    async def request(*args):
        return Response()

    adapter = HttpComfyAdapter("http://127.0.0.1:8188")
    adapter._request = request
    monkeypatch.setattr(runtime, "observe_windows_comfy", observe)
    monkeypatch.setattr(readiness, "inspect_h3_turbo_dependencies", lambda **kwargs: state["snapshot"])
    provider = runtime.WindowsSignedH3TurboRuntimeProvider(
        adapter=adapter, authority=H3TurboHmacAuthority("test-owner", key), receipt=receipt,
        node_directory=node, lora_search_roots=(lora,), diffusion_search_roots=(base,))
    return provider, state, payload, sign, node, real_inspector


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing protection")
async def test_provider_uses_observation_and_signed_loaded_code(setup_provider):
    provider, state, _, _, _, _ = setup_provider
    result = await provider._inspect_observations()
    assert result.process == state["process"]
    assert result.issuer == "test-owner"


@pytest.mark.asyncio
async def test_provider_never_promotes_diagnostic_evidence_to_readiness(setup_provider):
    provider, _, _, _, _, _ = setup_provider
    with pytest.raises(H3TurboReceiptError, match="execution-bound"):
        await provider.verify()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing protection")
@pytest.mark.parametrize("mutation", ["restarted", "forged", "expired", "dependency", "origin", "old_process"])
async def test_provider_rejects_bad_evidence(setup_provider, mutation):
    provider, state, payload, sign, _, _ = setup_provider
    if mutation == "restarted":
        state["process"] = {**state["process"], "pid": 43}
    elif mutation == "forged":
        state["receipt"]["signature"] = digest("forged signature")
    elif mutation == "expired":
        payload["expires_at"] = int(time.time()) - 1
        state["receipt"]["signature"] = sign()
    elif mutation == "dependency":
        state["snapshot"] = replace(state["snapshot"], grid_sha256=digest("different grid"))
    elif mutation == "origin":
        payload["loaded_module_origin_sha256"] = digest("wrong origin")
        state["receipt"]["signature"] = sign()
    elif mutation == "old_process":
        state["snapshot"] = replace(state["snapshot"], node_source_file_sha256=digest("new disk"))
    with pytest.raises(H3TurboReceiptError):
        await provider._inspect_observations()


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing protection")
def test_windows_lock_rejects_same_size_overwrite_and_replacement(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"old")
    replacement = tmp_path / "replacement.py"
    replacement.write_bytes(b"new")
    original_mtime = path.stat().st_mtime_ns
    with runtime._windows_read_lock(path):
        with pytest.raises(PermissionError):
            path.write_bytes(b"new")
        with pytest.raises(PermissionError):
            os.replace(replacement, path)
    path.write_bytes(b"new")
    os.utime(path, ns=(path.stat().st_atime_ns, original_mtime))
    assert path.stat().st_mtime_ns == original_mtime
    assert runtime._digest_file(path) != hashlib.sha256(b"old").hexdigest()


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing protection")
def test_lock_rejects_preexisting_write_handle(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"source")
    with path.open("r+b"), pytest.raises(H3TurboReceiptError, match="protected"), runtime._windows_read_lock(path):
        pass


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing protection")
async def test_real_dependency_hash_rejects_overwrite_with_restored_mtime(setup_provider, monkeypatch):
    provider, state, payload, sign, node, real_inspector = setup_provider
    fixture_hash = hashlib.sha256(b"fixture").hexdigest()
    for name in ("NODE_SOURCE_SHA256", "GRID_SHA256", "MODEL_SHA256", "BASE_MODEL_SHA256"):
        monkeypatch.setattr(readiness, name, fixture_hash)
    monkeypatch.setattr(readiness, "_validate_object_info", lambda info: digest("object_info"))
    monkeypatch.setattr(readiness, "inspect_h3_turbo_dependencies", real_inspector)
    snapshot = real_inspector(node_directory=node, object_info={}, lora_search_roots=provider._lora,
                              diffusion_search_roots=provider._diffusion)
    payload["dependencies"] = asdict(snapshot)
    del payload["dependencies"]["loaded_code_verified"]
    payload["loaded_module_sha256"] = snapshot.node_source_file_sha256
    state["receipt"]["signature"] = sign()
    await provider._inspect_observations()
    source = node / "__init__.py"
    timestamp = source.stat().st_mtime_ns
    source.write_bytes(b"changed")  # same length as 'fixture'
    os.utime(source, ns=(source.stat().st_atime_ns, timestamp))
    assert source.stat().st_mtime_ns == timestamp
    with pytest.raises(readiness.H3TurboReadinessError):
        await provider._inspect_observations()


@pytest.mark.asyncio
@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing protection")
async def test_rejects_new_earlier_model_winner(setup_provider, monkeypatch, tmp_path):
    provider, _, _, _, _, _ = setup_provider
    earlier = tmp_path / "earlier"
    earlier.mkdir()
    provider._lora = (earlier, *provider._lora)
    original_lock = runtime._windows_read_lock
    first = True

    @contextmanager
    def lock_and_add_shadow(path):
        nonlocal first
        with original_lock(path):
            if first:
                first = False
                (earlier / MODEL_FILENAME).write_bytes(b"shadow")
            yield

    monkeypatch.setattr(runtime, "_windows_read_lock", lock_and_add_shadow)
    with pytest.raises(H3TurboReceiptError, match="winner changed"):
        await provider._inspect_observations()


def test_process_observation_rejects_restart_during_probe(monkeypatch, tmp_path):
    adapter = HttpComfyAdapter("http://127.0.0.1:8188")
    monkeypatch.setattr(runtime, "_windows_listener_pid", lambda port: 42)
    observations = iter([(100, 200, tmp_path / "python.exe"), (100, 201, tmp_path / "python.exe")])
    monkeypatch.setattr(runtime, "_windows_process", lambda pid: next(observations))
    monkeypatch.setattr(runtime, "_digest_file", lambda path: digest("exe"))
    with pytest.raises(H3TurboReceiptError, match="changed"):
        runtime.observe_windows_comfy(adapter)


def test_reject_non_direct_or_non_loopback_adapter():
    for url in ("http://127.0.0.2:8188", "https://127.0.0.1:8188", "http://127.0.0.1:8188/base"):
        with pytest.raises(H3TurboReceiptError):
            runtime._endpoint(HttpComfyAdapter(url, allowed_hosts={"127.0.0.2"}))
