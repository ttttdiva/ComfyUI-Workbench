"""Qwen-Image-2.1 ComfyUI adapter runtime 観測の合成試験。実 Comfy/GPU を使わない。"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from generation_studio import h3_turbo_runtime as turbo
from generation_studio import qwen_image21_comfy_profiles as profiles
from generation_studio import qwen_image21_comfy_runtime as runtime
from generation_studio.comfy import HttpComfyAdapter

NORMAL = "qwen21-comfy-normal"
UNET_FILENAME = profiles.QWEN_IMAGE21_COMFY_UNET_FILENAME


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """小さい temp bytes + test 限定 pin。probe 応答と process 観測は fake。"""
    clip_data = b"synthetic qwen21 clip"
    vae_data = b"synthetic qwen21 vae"
    clip_path = tmp_path / "text_encoders" / profiles.QWEN_IMAGE21_COMFY_CLIP_FILENAME
    vae_path = tmp_path / "vae" / profiles.QWEN_IMAGE21_COMFY_VAE_FILENAME
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    vae_path.parent.mkdir(parents=True, exist_ok=True)
    clip_path.write_bytes(clip_data)
    vae_path.write_bytes(vae_data)
    monkeypatch.setattr(
        profiles, "QWEN_IMAGE21_COMFY_CLIP_SHA256", hashlib.sha256(clip_data).hexdigest()
    )
    monkeypatch.setattr(profiles, "QWEN_IMAGE21_COMFY_CLIP_SIZE", len(clip_data))
    monkeypatch.setattr(
        profiles, "QWEN_IMAGE21_COMFY_VAE_SHA256", hashlib.sha256(vae_data).hexdigest()
    )
    monkeypatch.setattr(profiles, "QWEN_IMAGE21_COMFY_VAE_SIZE", len(vae_data))

    roots = {}
    enums = {
        "CLIPLoader": {"clip_name": [profiles.QWEN_IMAGE21_COMFY_CLIP_FILENAME]},
        "VAELoader": {"vae_name": [profiles.QWEN_IMAGE21_COMFY_VAE_FILENAME]},
        "LoraLoaderModelOnly": {"lora_name": [profiles.QWEN_IMAGE21_COMFY_LORA_FILENAME]},
    }
    test_profiles = {}
    for key, canonical in profiles.QWEN_IMAGE21_COMFY_PROFILES.items():
        data = f"synthetic qwen21 {canonical.unet_filename}".encode()
        path = tmp_path / "diffusion_models" / canonical.unet_filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        edits = {"unet_sha256": hashlib.sha256(data).hexdigest(), "unet_size": len(data)}
        if canonical.has_lora:
            lora_path = tmp_path / "loras" / profiles.QWEN_IMAGE21_COMFY_LORA_FILENAME
            lora_path.parent.mkdir(parents=True, exist_ok=True)
            lora_path.write_bytes(b"synthetic qwen21 lora")
            edits["lora_sha256"] = hashlib.sha256(b"synthetic qwen21 lora").hexdigest()
            edits["lora_size"] = len(b"synthetic qwen21 lora")
        test_profiles[key] = replace(canonical, **edits)
        enums.setdefault("UNETLoader", {}).setdefault("unet_name", [])
        if canonical.unet_filename not in enums["UNETLoader"]["unet_name"]:
            enums["UNETLoader"]["unet_name"].append(canonical.unet_filename)
    monkeypatch.setattr(profiles, "QWEN_IMAGE21_COMFY_PROFILES", test_profiles)
    for category in ("diffusion_models", "text_encoders", "vae", "loras"):
        roots[category] = [str(tmp_path / category)]
    caps = {"available": True, "node_input_enums": enums}
    state = {"roots": roots, "calls": 0, "observes": 0, "mode": "ok"}

    def probe_identity():
        now = int(time.time())
        pid, started_at = 42, now - 30
        if state["mode"] == "pid-zero":
            pid = 0
        elif state["mode"] == "pid-negative":
            pid = -1
        elif state["mode"] == "pid-bool":
            pid = True
        elif state["mode"] == "started-zero":
            started_at = 0
        elif state["mode"] == "started-negative":
            started_at = -1
        elif state["mode"] == "started-bool":
            started_at = True
        return pid, started_at

    def observe(adapter):
        state["observes"] += 1
        now = int(time.time())
        pid, started_at = probe_identity()
        if state["mode"] == "restart" and state["observes"] >= 3:
            pid = 43
        return {
            "process": {"pid": pid, "started_at": started_at, "instance_sha256": str(pid)},
            "observed_at": now,
        }

    monkeypatch.setattr(turbo, "observe_windows_comfy", observe)

    class Client:
        def __init__(self, **kw):
            assert kw["trust_env"] is False and kw["follow_redirects"] is False

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, json, headers):
            state["calls"] += 1
            n = state["calls"]
            mode = state["mode"]
            assert url == "/73-internal/qwen-image21-roots"
            assert headers == {"X-73-H3-Probe": "1"}
            body = {
                "nonce": json["nonce"],
                "pid": probe_identity()[0],
                "issued_at": int(time.time()),
                "roots": {k: list(v) for k, v in roots.items()},
            }
            if mode == "nonce":
                body["nonce"] = "wrong"
            if mode == "pid":
                body["pid"] = 43
            if mode == "stale":
                body["issued_at"] -= 100
            if mode == "type":
                body["roots"]["vae"] = "invalid"
            if mode == "relative":
                body["roots"]["vae"] = ["relative"]
            if mode == "changed" and n == 2:
                body["roots"]["vae"].append(str(tmp_path / "extra"))
            if mode == "order" and n == 2:
                body["roots"]["vae"].reverse()
            if mode == "replace" and n == 2:
                body["roots"]["vae"] = [str(tmp_path / "other")]
            if mode == "browser":
                body["browser_payload"] = {"roots": roots}
            if mode == "extra-key":
                body["extra"] = True
            if mode == "missing-category":
                del body["roots"]["loras"]
            return httpx.Response(302 if mode == "redirect" else 200, json=body)

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    return caps, state


def adapter():
    return HttpComfyAdapter("http://127.0.0.1:8188")


@pytest.mark.asyncio
async def test_ready_and_no_absolute_paths(setup, tmp_path):
    caps, state = setup
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        adapter(), caps, profile=NORMAL
    )
    assert result["ready"] and result["runtime_roots_attested"] and state["calls"] == 2
    assert result["root_source"] == "live_comfy_probe"
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "nonce",
        "pid",
        "stale",
        "type",
        "relative",
        "changed",
        "replace",
        "restart",
        "browser",
        "redirect",
        "extra-key",
        "missing-category",
    ],
)
async def test_bad_probe_fails_closed(setup, mode, tmp_path):
    caps, state = setup
    state["mode"] = mode
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        adapter(), caps, profile=NORMAL
    )
    assert not result["ready"] and not result["runtime_roots_attested"]
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "pid-zero",
        "pid-negative",
        "pid-bool",
        "started-zero",
        "started-negative",
        "started-bool",
    ],
)
async def test_nonpositive_or_bool_observer_identity_never_ready(setup, mode, tmp_path):
    caps, state = setup
    state["mode"] = mode
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        adapter(), caps, profile=NORMAL
    )
    assert not result["ready"] and not result["runtime_roots_attested"]
    assert result["root_source"] == "unverified"
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.asyncio
async def test_order_changed(setup, tmp_path):
    caps, state = setup
    state["roots"]["vae"].append(str(tmp_path / "extra"))
    state["mode"] = "order"
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        adapter(), caps, profile=NORMAL
    )
    assert not result["ready"]


@pytest.mark.asyncio
async def test_shadowing(setup, tmp_path):
    from pathlib import Path

    caps, state = setup
    old = Path(state["roots"]["vae"][0])
    other = tmp_path / "other"
    state["roots"]["vae"].append(str(other))
    for f in old.rglob("*"):
        if f.is_file():
            target = other / f.relative_to(old)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(f.read_bytes())
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        adapter(), caps, profile=NORMAL
    )
    assert not result["ready"] and result["components"]["vae"]["reason"] == "ambiguous"


@pytest.mark.asyncio
async def test_facade_prefers_server_injected_real_roots(setup, tmp_path):
    caps, _ = setup
    roots = lambda category: (tmp_path / category,)
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        SimpleNamespace(qwen_image21_comfy_root_resolver=roots), caps, profile=NORMAL
    )
    assert result["ready"] and result["runtime_roots_attested"]
    assert result["root_source"] == "server_injected"


@pytest.mark.asyncio
async def test_facade_rejects_non_callable_injected_resolver(setup):
    caps, _ = setup
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        SimpleNamespace(qwen_image21_comfy_root_resolver="not-callable"), caps, profile=NORMAL
    )
    assert not result["ready"] and not result["runtime_roots_attested"]
    assert result["root_source"] == "unverified"


@pytest.mark.asyncio
async def test_failed_injected_root_lookup_never_claims_attestation(setup):
    caps, _ = setup

    def failed(category):
        raise OSError("private absolute path must not leak")

    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        SimpleNamespace(qwen_image21_comfy_root_resolver=failed), caps, profile=NORMAL
    )
    assert not result["ready"] and not result["runtime_roots_attested"]
    assert result["root_reason"] == "injected_runtime_verification_failed"
    assert "private" not in json.dumps(result)


@pytest.mark.asyncio
async def test_facade_rejects_nonlocal_adapter(setup):
    caps, _ = setup
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(
        HttpComfyAdapter("http://192.0.2.1:8188", allowed_hosts={"192.0.2.1"}),
        caps,
        profile=NORMAL,
    )
    assert not result["ready"] and not result["runtime_roots_attested"]
    assert result["root_source"] == "unverified"


@pytest.mark.asyncio
async def test_facade_rejects_unknown_adapter_without_file_access(setup):
    caps, _ = setup
    result = await runtime.verify_qwen_image21_comfy_adapter_runtime(object(), caps, profile=NORMAL)
    assert not result["ready"] and result["root_reason"] == "unknown"
