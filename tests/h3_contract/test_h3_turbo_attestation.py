from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from generation_studio import h3_turbo_attestation as hook
from generation_studio import h3_turbo_readiness as readiness
from generation_studio import h3_turbo_runtime as runtime
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.h3_turbo_receipt import H3TurboReceiptError

SOURCE = b'''import functools
import torch
SHIFT_V = 12.0
SHIFT_A = 3.0
_EGRID = None

def decorator(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper

@decorator
def helper(x):
    def nested(y):
        return y + 1
    return nested(x)

class MiniMaxH3TurboLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}}
    def apply_lora(self, x):
        return helper(x)

class MiniMaxH3TurboSampler:
    @torch.no_grad()
    def get_sampler(self):
        return helper(1)

NODE_CLASS_MAPPINGS = {"MiniMaxH3TurboLoRA": MiniMaxH3TurboLoRA, "MiniMaxH3TurboSampler": MiniMaxH3TurboSampler}
'''


def sha(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def live(tmp_path, monkeypatch):
    node = tmp_path / "official"
    lora = tmp_path / "loras"
    base = tmp_path / "base"
    for p in (node, lora, base):
        p.mkdir()
    source = node / "__init__.py"
    source.write_bytes(SOURCE)
    (node / "grid").write_bytes(b"grid")
    (lora / "lora").write_bytes(b"lora")
    (base / "base").write_bytes(b"base")
    spec = importlib.util.spec_from_file_location("synthetic_h3_node", source)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    exec(compile(SOURCE, str(source), "exec", dont_inherit=True), vars(module))  # noqa: S102
    for node_class in module.NODE_CLASS_MAPPINGS.values():
        node_class.RELATIVE_PYTHON_MODULE = "custom_nodes.official"
    nodes = SimpleNamespace(NODE_CLASS_MAPPINGS=dict(module.NODE_CLASS_MAPPINGS))
    paths = {"loras": [str(lora)], "diffusion_models": [str(base)]}
    folders = SimpleNamespace(get_folder_paths=lambda key: list(paths[key]),
        get_full_path=lambda key, name: next((str(Path(p) / name) for p in paths[key] if (Path(p) / name).is_file()), None))
    pins = hook.Pins(sha(SOURCE), sha(b"grid"), sha(b"lora"), sha(b"base"), "grid", "lora", "base")
    expected = torch.tensor([1., 2.])
    def inspect():
        return hook.inspect_runtime(nodes, folders, pins=pins, grid_loader=lambda _: expected.clone())
    return SimpleNamespace(node=node, source=source, lora=lora, base=base, module=module, nodes=nodes,
                           paths=paths, folders=folders, pins=pins, expected=expected, inspect=inspect)


def test_live_pinned_code_roots_and_grid_cache(live):
    assert live.inspect()["grid_cache"] == "empty"
    live.module._EGRID = live.expected.clone()
    assert live.inspect()["grid_cache"] == "verified_cpu"
    live.module._EGRID[0] = 7
    with pytest.raises(hook.AttestationError, match="grid cache"):
        live.inspect()


@pytest.mark.parametrize("mutation", ["nested_code", "closure", "class_code", "mapping", "registration", "module_constant", "source", "lora", "shadow", "duplicate"])
def test_actual_runtime_drift_is_rejected(live, mutation, tmp_path):
    if mutation == "nested_code":
        exec("def helper(x):\n def nested(y): return y + 2\n return nested(x)", vars(live.module))  # noqa: S102
    elif mutation == "closure":
        original = live.module.helper
        def evil(value): return value + 99
        def cell(value):
            return (lambda: value).__closure__[0]
        forged = types.FunctionType(original.__code__, original.__globals__, closure=(cell(evil),))
        forged.__wrapped__ = original.__wrapped__
        live.module.helper = forged
    elif mutation == "class_code":
        live.module.MiniMaxH3TurboSampler.get_sampler = lambda self: None
    elif mutation == "mapping":
        live.nodes.NODE_CLASS_MAPPINGS["MiniMaxH3TurboSampler"] = object
    elif mutation == "registration":
        live.module.MiniMaxH3TurboSampler.RELATIVE_PYTHON_MODULE = "custom_nodes.other"
    elif mutation == "module_constant":
        live.module.SHIFT_A = 5.0
    elif mutation == "source":
        st = live.source.stat()
        live.source.write_bytes(SOURCE.replace(b"return nested(x)", b"return nested(0)"))
        os.utime(live.source, ns=(st.st_atime_ns, st.st_mtime_ns))
    elif mutation == "lora":
        p = live.lora / "lora"
        st = p.stat()
        p.write_bytes(b"evil")
        os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))
    elif mutation == "shadow":
        earlier = tmp_path / "shadow"
        earlier.mkdir()
        (earlier / "lora").write_bytes(b"lora")
        live.paths["loras"].insert(0, str(earlier))
    else:
        live.paths["loras"].append(str(live.lora))
    with pytest.raises(hook.AttestationError):
        live.inspect()


def test_grid_cache_replacement_during_inspection(live):
    live.module._EGRID = live.expected.clone()
    def loader(_):
        live.module._EGRID = live.expected.clone()
        return live.expected.clone()
    with pytest.raises(hook.AttestationError, match="changed"):
        hook.inspect_runtime(live.nodes, live.folders, pins=live.pins, grid_loader=loader)


def test_hashed_model_cannot_be_written_until_inspection_finishes(live, monkeypatch):
    read_hash = hook._read_hash
    attempted = []
    def attempt_during_base(path, *args, **kwargs):
        if Path(path) == live.base / "base":
            with pytest.raises(PermissionError):
                (live.lora / "lora").write_bytes(b"evil")
            attempted.append(True)
        return read_hash(path, *args, **kwargs)
    monkeypatch.setattr(hook, "_read_hash", attempt_during_base)
    live.inspect()
    assert attempted == [True]


@pytest.fixture
def direct_provider(live, monkeypatch):
    now = int(time.time())
    process = {"pid": 123, "started_at": now - 100, "executable_sha256": sha(b"exe"),
               "endpoint_sha256": sha(b"endpoint"), "instance_sha256": sha(b"instance")}
    state = {"process": process, "changes": None}
    monkeypatch.setattr(runtime, "observe_windows_comfy", lambda _: {"process": dict(state["process"]), "observed_at": int(time.time())})
    monkeypatch.setattr(readiness, "NODE_SOURCE_SHA256", live.pins.source)
    monkeypatch.setattr(readiness, "GRID_SHA256", live.pins.grid)
    monkeypatch.setattr(readiness, "MODEL_SHA256", live.pins.lora)
    monkeypatch.setattr(readiness, "BASE_MODEL_SHA256", live.pins.base)
    monkeypatch.setattr(runtime, "BASE_MODEL_FILENAME", live.pins.base_name)
    import httpx
    class Client:
        def __init__(self, **kwargs):
            assert kwargs["trust_env"] is False
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, path, *, json, headers):
            assert path == hook.ROUTE and headers == {"X-73-H3-Probe": "1"}
            facts = live.inspect()
            result = {"version": 1, "nonce": json["nonce"], "pid": 123,
                      "issued_at": int(time.time()), "dependencies": facts}
            if state["changes"]:
                state["changes"](result, state)
            class Response:
                content = b"{}"
                def raise_for_status(self): pass
                def json(self): return result
            return Response()
    monkeypatch.setattr(httpx, "AsyncClient", Client)
    return runtime.LocalH3TurboRuntimeProvider(adapter=HttpComfyAdapter("http://127.0.0.1:8188")), state


@pytest.mark.asyncio
async def test_provider_positive_path_uses_actual_hook(direct_provider):
    provider, _ = direct_provider
    result = await provider.verify()
    assert result.issuer == "local-comfy-observer-v1"
    assert result.dependencies["grid_cache"] == "empty"
    assert len(result.receipt_sha256) == 64


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["restart", "expired", "nonce", "pid", "deps", "base_name", "missing_base_name"])
async def test_provider_rejects_stale_or_unbound_probe(direct_provider, mutation):
    provider, state = direct_provider
    def change(body, state):
        if mutation == "restart": state["process"] = {**state["process"], "instance_sha256": sha(b"new")}
        elif mutation == "expired": body["issued_at"] -= 11
        elif mutation == "nonce": body["nonce"] = "0" * 64
        elif mutation == "pid": body["pid"] = 124
        elif mutation == "base_name": body["dependencies"]["base_name"] = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
        elif mutation == "missing_base_name": del body["dependencies"]["base_name"]
        else: body["dependencies"]["base_sha256"] = sha(b"bad")
    state["changes"] = change
    with pytest.raises(H3TurboReceiptError):
        await provider.verify()


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["none", "restart", "expired"])
async def test_submit_confirmation_rechecks_process_and_expiry(direct_provider, mutation):
    provider, state = direct_provider
    result = await provider.verify()
    evidence = {"runtime_issuer": result.issuer, "runtime_expires_at": result.expires_at,
                "dependency_hashes": dict(result.dependencies)}
    if mutation == "restart":
        state["process"] = {**state["process"], "instance_sha256": sha(b"restart")}
    elif mutation == "expired":
        evidence["runtime_expires_at"] = int(time.time())
    if mutation == "none":
        await provider.confirm_submission(evidence)
    else:
        with pytest.raises(H3TurboReceiptError):
            await provider.confirm_submission(evidence)


@pytest.mark.asyncio
async def test_installed_route_accepts_only_local_nonce_probe(live, monkeypatch):
    from aiohttp import web
    handlers = {}
    class Routes:
        def post(self, path):
            def register(function):
                handlers[path] = function
                return function
            return register
    fake_server = SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=Routes())))
    monkeypatch.setitem(sys.modules, "nodes", live.nodes)
    monkeypatch.setitem(sys.modules, "folder_paths", live.folders)
    monkeypatch.setitem(sys.modules, "server", fake_server)
    monkeypatch.setattr(hook, "Pins", lambda: live.pins)
    hook._install_route()
    class Transport:
        def __init__(self, host): self.host = host
        def get_extra_info(self, _): return (self.host, 1234)
    class Request:
        content_type = "application/json"
        content_length = 77
        def __init__(self):
            self.headers = {"Host": "127.0.0.1:8188", "X-73-H3-Probe": "1"}
            self.transport = Transport("127.0.0.1")
        async def json(self): return {"nonce": "a" * 64}
    request = Request()
    response = await handlers[hook.ROUTE](request)
    assert response.status == 200 and b'"nonce": "' + b'a' * 64 in response.body
    request.headers = {**request.headers, "Origin": "http://127.0.0.1:8188"}
    with pytest.raises(web.HTTPForbidden):
        await handlers[hook.ROUTE](request)
    request.headers = {"Host": "127.0.0.1:8188", "X-73-H3-Probe": "1"}
    request.transport = Transport("192.0.2.1")
    with pytest.raises(web.HTTPForbidden):
        await handlers[hook.ROUTE](request)


def test_base_hash_and_duplicate_winner_are_rejected(live, tmp_path):
    (live.base / "base").write_bytes(b"wrong base bytes")
    with pytest.raises(hook.AttestationError, match="pinned hash mismatch"):
        live.inspect()
    (live.base / "base").write_bytes(b"base")
    shadow = tmp_path / "base_shadow"
    shadow.mkdir()
    (shadow / "base").write_bytes(b"base")
    live.paths["diffusion_models"].append(str(shadow))
    with pytest.raises(hook.AttestationError, match="ambiguous model winner"):
        live.inspect()


@pytest.mark.asyncio
async def test_route_reason_is_allowlisted_and_never_leaks(live, monkeypatch):
    from aiohttp import web
    handlers = {}
    class Routes:
        def post(self, path):
            def register(fn):
                handlers[path] = fn
                return fn
            return register
    monkeypatch.setitem(sys.modules, "nodes", live.nodes)
    monkeypatch.setitem(sys.modules, "folder_paths", live.folders)
    monkeypatch.setitem(sys.modules, "server", SimpleNamespace(PromptServer=SimpleNamespace(instance=SimpleNamespace(routes=Routes()))))
    hook._install_route()
    class Transport:
        def get_extra_info(self, _): return ("127.0.0.1", 123)
    class Request:
        headers = {"Host": "127.0.0.1:8188", "X-73-H3-Probe": "1"}
        transport = Transport()
        content_type = "application/json"
        content_length = 77
        async def json(self): return {"nonce": "a" * 64}
    req = Request()
    def fail(message):
        def run(*args): raise hook.AttestationError(message)
        monkeypatch.setattr(hook, "_run_probe", run)
    fail("ambiguous model winner")
    response = await handlers[hook.ROUTE](req)
    assert response.status == 503 and response.text == '{"reason": "ambiguous_model_winner"}'
    fail("class members changed")
    response = await handlers[hook.ROUTE](req)
    assert response.status == 503 and response.text == '{"reason": "code_integrity_failure"}'
    fail("grid cache differs")
    response = await handlers[hook.ROUTE](req)
    assert response.status == 503 and response.text == '{"reason": "grid_cache_invalid"}'
    fail("C:/private/secret-key-123")
    response = await handlers[hook.ROUTE](req)
    assert response.status == 503 and response.text == '{"reason": "internal_error"}'
    assert "private" not in response.text and "secret" not in response.text
    req.headers = {**req.headers, "Origin": "http://127.0.0.1"}
    with pytest.raises(web.HTTPForbidden): await handlers[hook.ROUTE](req)
    req.headers = {"Host": "127.0.0.1:8188", "X-73-H3-Probe": "1"}
    req.content_length = 129
    with pytest.raises(web.HTTPForbidden): await handlers[hook.ROUTE](req)
    req.content_length = 77
    async def invalid(): return {"nonce": "bad-secret"}
    req.json = invalid
    with pytest.raises(web.HTTPServiceUnavailable) as error: await handlers[hook.ROUTE](req)
    assert "secret" not in error.value.text


def test_official_alias_selects_and_proves_only_that_exact_winner(live, tmp_path):
    from dataclasses import replace
    alias = hook.BASE_NAME
    (live.base / alias).write_bytes(b"base")
    pinned = replace(live.pins, base_name=alias)
    result = hook.inspect_runtime(live.nodes, live.folders, pins=pinned, grid_loader=lambda _: live.expected.clone())
    assert result["base_name"] == alias and result["base_sha256"] == pinned.base
    shadow = tmp_path / "alias_shadow"
    shadow.mkdir()
    (shadow / alias).write_bytes(b"base")
    live.paths["diffusion_models"].append(str(shadow))
    with pytest.raises(hook.AttestationError, match="ambiguous model winner"):
        hook.inspect_runtime(live.nodes, live.folders, pins=pinned)
