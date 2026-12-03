"""Cold H3 artifact verification must stay fail-closed and return promptly."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import threading
import time
from types import SimpleNamespace

import pytest

import generation_studio.h3_production_runtime as runtime
from generation_studio.h3_production import ProductionError
from generation_studio.h3_production_runtime import RuntimeProfiles
from generation_studio.h3_production_service import ProductionService


class _Adapter:
    def __init__(self):
        self.capability_calls = 0

    async def capabilities(self):
        self.capability_calls += 1
        return SimpleNamespace(object_info_hash="a" * 64)


def _fixture(tmp_path, monkeypatch, *, content=b"small test model", expected=None):
    cache = runtime._RuntimeArtifactHashes()
    monkeypatch.setattr(runtime, "_ARTIFACT_HASHES", cache)
    path = tmp_path / "model.safetensors"
    path.write_bytes(content)
    profile = SimpleNamespace(
        repositories={},
        artifacts={"model": expected or hashlib.sha256(content).hexdigest()},
        adapter_revision="context-loop/0.6",
        object_info_hash="a" * 64,
    )
    profiles = RuntimeProfiles({"artifact_files": {"model": str(path)}})
    return cache, path, profile, profiles


async def _wait_idle(cache, path, timeout=3):
    deadline = time.monotonic() + timeout
    resolved = path.resolve()
    while time.monotonic() < deadline:
        key = cache._key(resolved, resolved.stat())
        with cache.changed:
            if key not in cache.pending:
                return
        await asyncio.sleep(0.01)
    raise AssertionError("artifact hash did not leave pending state")


async def _expect_pending(profiles, profile, adapter):
    with pytest.raises(ProductionError) as error:
        await asyncio.wait_for(profiles.verify_readiness(profile, adapter), timeout=0.5)
    assert error.value.code == "runtime_artifact_verification_pending"


@pytest.mark.asyncio
async def test_cold_hash_returns_pending_without_waiting_or_exposing_path(tmp_path, monkeypatch, caplog):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch)
    adapter = _Adapter()
    started, release = threading.Event(), threading.Event()
    original = hashlib.file_digest

    def slow_hash(stream, algorithm):
        started.set()
        assert release.wait(5)
        return original(stream, algorithm)

    monkeypatch.setattr(runtime.hashlib, "file_digest", slow_hash)
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    try:
        start = time.perf_counter()
        await _expect_pending(profiles, profile, adapter)
        assert time.perf_counter() - start < 0.5
        assert await asyncio.to_thread(started.wait, 2)
        assert adapter.capability_calls == 0
        assert not cache.entries
        assert str(path) not in " ".join(record.getMessage() for record in caplog.records)
    finally:
        release.set()
    await _wait_idle(cache, path)
    assert await profiles.verify_readiness(profile, adapter)


@pytest.mark.asyncio
async def test_pending_identity_does_not_wait_and_sync_wait_is_bounded(tmp_path, monkeypatch):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch)
    started, release = threading.Event(), threading.Event()
    calls = []
    original = hashlib.file_digest

    def slow_hash(stream, algorithm):
        calls.append(stream.name)
        started.set()
        assert release.wait(5)
        return original(stream, algorithm)

    monkeypatch.setattr(runtime.hashlib, "file_digest", slow_hash)
    monkeypatch.setattr(runtime, "_ARTIFACT_HASH_WAIT_SECONDS", 0.05)
    try:
        adapter = _Adapter()
        await _expect_pending(profiles, profile, adapter)
        assert await asyncio.to_thread(started.wait, 2)
        start = time.perf_counter()
        await _expect_pending(profiles, profile, adapter)
        assert time.perf_counter() - start < 0.5
        with pytest.raises(TimeoutError):
            cache.sha256(path)
        assert len(calls) == 1
    finally:
        release.set()
    await _wait_idle(cache, path)
    assert await profiles.verify_readiness(profile, adapter)


@pytest.mark.asyncio
async def test_background_read_error_becomes_terminal_for_same_identity(tmp_path, monkeypatch):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch)
    calls = []
    original_hash = hashlib.file_digest

    def unreadable(_stream, _algorithm):
        calls.append(True)
        raise PermissionError("unreadable fixture")

    monkeypatch.setattr(runtime.hashlib, "file_digest", unreadable)
    adapter = _Adapter()
    await _expect_pending(profiles, profile, adapter)
    await _wait_idle(cache, path)

    with pytest.raises(ProductionError) as error:
        await profiles.verify_readiness(profile, adapter)
    assert error.value.code == "runtime_artifact_drift"
    assert len(calls) == 1
    assert not cache.pending

    monkeypatch.setattr(runtime.hashlib, "file_digest", original_hash)
    path.write_bytes(b"repaired bytes")
    current = path.stat()
    os.utime(path, ns=(current.st_atime_ns, current.st_mtime_ns + 1_000_000_000))
    profile.artifacts["model"] = hashlib.sha256(b"repaired bytes").hexdigest()
    await _expect_pending(profiles, profile, adapter)
    await _wait_idle(cache, path)
    await profiles.verify_readiness(profile, adapter)


@pytest.mark.asyncio
async def test_cached_digest_match_is_required_for_ready(tmp_path, monkeypatch):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch)
    assert cache.sha256(path) == profile.artifacts["model"]
    adapter = _Adapter()

    result = await profiles.verify_readiness(profile, adapter)

    assert result.object_info_hash == profile.object_info_hash
    assert adapter.capability_calls == 1


@pytest.mark.asyncio
async def test_cached_digest_mismatch_stays_not_ready(tmp_path, monkeypatch):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch)
    actual = cache.sha256(path)
    profile.artifacts["model"] = "0" * 64 if actual != "0" * 64 else "1" * 64
    adapter = _Adapter()

    with pytest.raises(ProductionError) as error:
        await profiles.verify_readiness(profile, adapter)

    assert error.value.code == "runtime_artifact_drift"
    assert adapter.capability_calls == 0


@pytest.mark.asyncio
async def test_production_readiness_uses_nonblocking_runtime_check():
    class _Profiles:
        def profiles(self, _scope):
            return [SimpleNamespace(public=lambda: {"profile_id": "test"})]

        def get(self, _scope, _profile_id):
            return SimpleNamespace(public=lambda: {"profile_id": "test"})

        async def verify(self, *_args):
            pytest.fail("readiness must use the nonblocking verifier")

        async def verify_readiness(self, *_args):
            raise ProductionError(
                "runtime_artifact_verification_pending",
                "Runtime artifactのSHA-256確認を処理中です。",
                503,
            )

    service = object.__new__(ProductionService)
    service.profiles = _Profiles()
    service.store = SimpleNamespace(get=lambda *_args: None)
    service.adapter = _Adapter()

    async def get_document(*_args):
        return {"profile_id": "test"}

    service.store.get = get_document

    result = await service.readiness(object(), "h3prod_fixture")

    assert result["ready"] is False
    assert result["issues"][0]["code"] == "runtime_artifact_verification_pending"


@pytest.mark.asyncio
async def test_cancelled_readiness_does_not_leave_hash_pending(tmp_path, monkeypatch):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch)
    started, release = threading.Event(), threading.Event()
    original = profiles._verify_repositories

    def blocked_repository_check(value, config=None):
        started.set()
        assert release.wait(5)
        return original(value, config)

    monkeypatch.setattr(profiles, "_verify_repositories", blocked_repository_check)
    task = asyncio.create_task(profiles.verify_readiness(profile, _Adapter()))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    await asyncio.sleep(0.05)
    assert not cache.pending
    assert not cache.entries


@pytest.mark.asyncio
async def test_cancelled_pending_waiter_does_not_cancel_background_hash(tmp_path, monkeypatch):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch)
    started, waiting, release = threading.Event(), threading.Event(), threading.Event()
    original_hash = hashlib.file_digest
    original_wait = cache.changed.wait

    def slow_hash(stream, algorithm):
        started.set()
        assert release.wait(5)
        return original_hash(stream, algorithm)

    def observed_wait(timeout=None):
        waiting.set()
        return original_wait(timeout=timeout)

    monkeypatch.setattr(runtime.hashlib, "file_digest", slow_hash)
    monkeypatch.setattr(cache.changed, "wait", observed_wait)
    try:
        await _expect_pending(profiles, profile, _Adapter())
        assert await asyncio.to_thread(started.wait, 2)
        waiter = asyncio.create_task(asyncio.to_thread(cache.sha256, path))
        assert await asyncio.to_thread(waiting.wait, 2)
        waiter.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiter
    finally:
        release.set()
    await _wait_idle(cache, path)
    assert cache.request_sha256(path) == profile.artifacts["model"]


@pytest.mark.asyncio
async def test_changed_file_identity_invalidates_old_digest_before_ready(tmp_path, monkeypatch):
    cache, path, profile, profiles = _fixture(tmp_path, monkeypatch, content=b"old bytes")
    old_digest = cache.sha256(path)
    assert old_digest == profile.artifacts["model"]
    old_key = cache._key(path.resolve(), path.stat())
    path.write_bytes(b"new bytes")
    current = path.stat()
    os.utime(path, ns=(current.st_atime_ns, current.st_mtime_ns + 1_000_000_000))
    profile.artifacts["model"] = hashlib.sha256(b"new bytes").hexdigest()
    adapter = _Adapter()

    await _expect_pending(profiles, profile, adapter)
    assert old_key not in cache.entries
    assert adapter.capability_calls == 0
    await _wait_idle(cache, path)
    await profiles.verify_readiness(profile, adapter)
    assert cache.entries[cache._key(path.resolve(), path.stat())] == profile.artifacts["model"]
