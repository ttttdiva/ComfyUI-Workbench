from __future__ import annotations

import asyncio
import json
import logging
import math
from pathlib import Path

import httpx
import generation_studio.local_llm_runtime as runtime_module
import pytest

from generation_studio.local_llm_profiles import (
    DARK_SCARLETT_PROFILE,
    DEFAULT_LOCAL_LLM_PROFILE_ID,
    QWEN38_HERETIC_PROFILE,
    QWEN38_OFFICIAL_PROFILE,
    get_local_llm_profile,
)
from generation_studio.llm import LocalOpenAIProviderRouter
from generation_studio.local_llm_runtime import (
    LOCAL_LLM_BASE_URL,
    LOCAL_LLM_CHAT_TEMPLATE_KWARGS,
    LOCAL_LLM_PORT,
    LOCAL_LLM_REASONING_BUDGET,
    LocalLLMAcceptanceStatus,
    LocalLLMRuntimeBusy,
    LocalLLMRuntimeConfig,
    LocalLLMRuntimeManager,
    LocalLLMRuntimePortInUse,
    LocalLLMRuntimeUnavailable,
    _ProcessIdentity,
)


class _Stream:
    def __init__(self, payload: bytes = b"") -> None:
        self._payload = payload

    async def read(self, _size: int) -> bytes:
        payload, self._payload = self._payload, b""
        await asyncio.sleep(0)
        return payload


class _Process:
    def __init__(self, *, output: bytes = b"") -> None:
        self.returncode: int | None = None
        self.stdout = _Stream(output)
        self.stderr = _Stream(output)
        self.terminate_calls = 0
        self.kill_calls = 0
        self._wait_forever = False

    def terminate(self) -> None:
        self.terminate_calls += 1
        if not self._wait_forever:
            self.returncode = 0

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = -9

    async def wait(self) -> int:
        if self._wait_forever:
            while self.returncode is None:
                await asyncio.sleep(0.01)
        return self.returncode or 0


def _config(tmp_path: Path, **kwargs: object) -> LocalLLMRuntimeConfig:
    binary = tmp_path / "llama-server.exe"
    model = tmp_path / QWEN38_HERETIC_PROFILE.gguf_filename
    binary.write_bytes(b"fake")
    model.write_bytes(b"fake")
    return LocalLLMRuntimeConfig(
        profile=QWEN38_HERETIC_PROFILE,
        binary_path=binary,
        model_root=tmp_path,
        model_path=model,
        **kwargs,
    )


def test_profile_lookup_and_config_are_profile_driven() -> None:
    profile = get_local_llm_profile(DEFAULT_LOCAL_LLM_PROFILE_ID)
    config = LocalLLMRuntimeConfig.from_env({})
    assert profile is QWEN38_OFFICIAL_PROFILE
    assert config.profile is profile
    assert config.model_id == profile.id
    assert config.served_alias == profile.served_alias
    assert config.model_filename == profile.gguf_filename
    assert config.context_size == profile.default_context_size
    assert config.profile.minimum_llama_cpp_build == 7990
    assert config.profile.reasoning_tools_minimum_llama_cpp_build == 10227
    command = config.command()
    assert "--jinja" in command
    assert command[command.index("--ctx-size") + 1] == str(profile.default_context_size)
    assert command[command.index("--alias") + 1] == profile.served_alias
    assert command[command.index("--reasoning-budget") + 1] == str(LOCAL_LLM_REASONING_BUDGET) == "1024"
    assert command[command.index("--chat-template-kwargs") + 1] == LOCAL_LLM_CHAT_TEMPLATE_KWARGS
    with pytest.raises((AttributeError, TypeError)):
        config.port = 9000  # type: ignore[misc]


def test_dark_scarlett_profile_resolves_canonical_mmproj_and_command() -> None:
    config = LocalLLMRuntimeConfig(profile=DARK_SCARLETT_PROFILE)
    assert config.model_path == Path(
        r"F:\AI\models\Cold_F\llm\dark-scarlett-27b-v2.0\Dark-Scarlett-27B-v2.0-Q4_K_M.gguf"
    )
    assert config.mmproj_path == Path(
        r"F:\AI\models\Cold_F\llm\dark-scarlett-27b-v2.0\MMPROJ-Dark-Scarlett-27B-v2.0-Q8_0.gguf"
    )
    command = config.command()
    assert command[command.index("--mmproj") + 1] == str(config.mmproj_path)
    assert command[command.index("--n-gpu-layers") + 1] == "999"
    assert command[command.index("--fit") + 1] == "off"


def test_dark_scarlett_profile_gets_bounded_cold_start_window_without_widening_qwen() -> None:
    base = LocalLLMRuntimeConfig(profile=QWEN38_OFFICIAL_PROFILE, startup_timeout_seconds=120.0)

    dark_scarlett = base.for_profile(DARK_SCARLETT_PROFILE)
    assert dark_scarlett.startup_timeout_seconds == 300.0
    assert base.startup_timeout_seconds == 120.0
    assert base.for_profile(QWEN38_OFFICIAL_PROFILE).startup_timeout_seconds == 120.0

    operator_extended = LocalLLMRuntimeConfig(
        profile=DARK_SCARLETT_PROFILE,
        startup_timeout_seconds=420.0,
    )
    assert operator_extended.startup_timeout_seconds == 420.0


def test_dark_initial_profile_keeps_text_roots_and_profile_owned_flags(tmp_path: Path) -> None:
    text_root = tmp_path / "Qwen3.8-27B"
    text_root.mkdir()
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"fake-binary")
    config = LocalLLMRuntimeConfig.from_env(
        {
            "GENERATION_STUDIO_LOCAL_LLM_PROFILE": DARK_SCARLETT_PROFILE.id,
            "GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT": str(text_root),
            "GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE": QWEN38_OFFICIAL_PROFILE.gguf_filename,
            "GENERATION_STUDIO_LOCAL_LLM_SERVER": str(binary),
        },
        repo_root=tmp_path,
    )
    manager = LocalLLMRuntimeManager(config)

    # The real router eagerly projects every selectable profile at worker
    # construction, even when the configured initial profile is multimodal.
    router = LocalOpenAIProviderRouter(runtime_manager=manager)
    assert router.capability.model_id == DARK_SCARLETT_PROFILE.id

    qwen_config = manager.profile_config(QWEN38_OFFICIAL_PROFILE)
    assert qwen_config.model_path == text_root / QWEN38_OFFICIAL_PROFILE.gguf_filename
    assert qwen_config.gpu_layers == "all"
    assert qwen_config.fit is None
    assert "--mmproj" not in qwen_config.command()
    assert "--fit" not in qwen_config.command()
    assert manager.profile_config(DARK_SCARLETT_PROFILE).mmproj_path == config.mmproj_path


def test_text_profile_command_has_no_vlm_flags() -> None:
    config = LocalLLMRuntimeConfig.from_env({})
    command = config.command()
    assert "--mmproj" not in command
    assert "--fit" not in command
    assert command[command.index("--n-gpu-layers") + 1] == "all"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reasoning_budget", LOCAL_LLM_REASONING_BUDGET + 1),
        ("chat_template_kwargs", '{"reasoning_strength":"medium"}'),
    ],
)
def test_runtime_reasoning_policy_is_server_owned(tmp_path: Path, field: str, value: object) -> None:
    """Direct constructor seams cannot widen the managed low-reasoning policy."""

    with pytest.raises(ValueError, match="server-owned"):
        _config(tmp_path, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("reasoning_budget", math.nan),
        ("reasoning_budget", math.inf),
        ("reasoning_budget", True),
        ("reasoning_budget", 1.5),
        ("reasoning_budget", -1),
        ("temperature", math.nan),
        ("temperature", math.inf),
        ("temperature", True),
        ("temperature", "1.0"),
        ("temperature", -0.1),
        ("top_p", math.nan),
        ("top_p", math.inf),
        ("top_p", True),
        ("top_p", "0.9"),
        ("top_p", 0),
        ("top_k", True),
        ("top_k", 64.0),
        ("top_k", "64"),
        ("top_k", 0),
        ("context_size", True),
        ("context_size", 32_768.0),
        ("startup_timeout_seconds", math.nan),
        ("startup_timeout_seconds", math.inf),
        ("startup_timeout_seconds", True),
        ("readiness_poll_seconds", -math.inf),
        ("graceful_shutdown_seconds", "5"),
        ("unload_timeout_seconds", 0),
        ("log_max_bytes", True),
        ("sleep_idle_seconds", 120.0),
        ("parallel", 1.0),
        ("flash_attention", 1),
        ("jinja", 1),
        ("reasoning", 1),
    ],
)
def test_direct_runtime_config_rejects_non_finite_or_wrong_numeric_types(
    tmp_path: Path,
    field: str,
    value: object,
) -> None:
    with pytest.raises(ValueError):
        _config(tmp_path, **{field: value})


def test_profile_path_and_server_owned_endpoint_resolution(tmp_path: Path) -> None:
    binary = tmp_path / "llama-server.exe"
    model_root = tmp_path / "models"
    env = {
        "GENERATION_STUDIO_LOCAL_LLM_SERVER": str(binary),
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT": str(model_root),
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE": QWEN38_OFFICIAL_PROFILE.gguf_filename,
    }
    config = LocalLLMRuntimeConfig.from_env(env, repo_root=tmp_path)
    assert config.binary_path == binary
    assert config.model_path == model_root / QWEN38_OFFICIAL_PROFILE.gguf_filename
    assert config.base_url == LOCAL_LLM_BASE_URL
    assert config.host == "127.0.0.1"
    assert config.port == LOCAL_LLM_PORT
    with pytest.raises(ValueError):
        LocalLLMRuntimeConfig.from_env(
            {"GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE": "other.gguf"},
            repo_root=tmp_path,
        )
    with pytest.raises(ValueError):
        LocalLLMRuntimeConfig.from_env(
            {"GENERATION_STUDIO_LOCAL_LLM_ENDPOINT": "http://0.0.0.0:8091/v1"},
            repo_root=tmp_path,
        )


def test_missing_profile_hash_is_not_verified(tmp_path: Path) -> None:
    config = _config(tmp_path)
    status = LocalLLMAcceptanceStatus.inspect(config)
    assert status.configured is True
    assert status.available is False
    assert status.verified is False
    assert status.status == "configured"
    assert status.reason_code == "runtime_unverified"


@pytest.mark.asyncio
async def test_dark_scarlett_preflight_hashes_model_and_mmproj_through_injected_reader(tmp_path: Path) -> None:
    binary = tmp_path / "llama-server.exe"
    model = tmp_path / DARK_SCARLETT_PROFILE.gguf_filename
    assert DARK_SCARLETT_PROFILE.mmproj_filename is not None
    mmproj = tmp_path / DARK_SCARLETT_PROFILE.mmproj_filename
    binary.write_bytes(b"fake-binary")
    model.write_bytes(b"fake-model")
    mmproj.write_bytes(b"fake-projector")
    config = LocalLLMRuntimeConfig(
        profile=DARK_SCARLETT_PROFILE,
        binary_path=binary,
        model_root=tmp_path,
        model_path=model,
        mmproj_path=mmproj,
    )
    expected = {
        str(model): DARK_SCARLETT_PROFILE.model_sha256,
        str(mmproj): DARK_SCARLETT_PROFILE.mmproj_sha256,
    }
    seen: list[str] = []

    def hash_reader(path: Path) -> str:
        seen.append(str(path))
        return str(expected[str(path)])

    def runner(command: tuple[str, ...], **_kwargs: object) -> dict[str, object]:
        probe = command[-1]
        if probe == "--version":
            return {"stdout": "version: (build 10405)", "stderr": "", "returncode": 0}
        return {"stdout": "Available devices:\n CUDA0: test device\n", "stderr": "", "returncode": 0}

    manager = LocalLLMRuntimeManager(config, hash_reader=hash_reader, command_runner=runner)
    await manager._preflight_before_spawn()
    assert set(seen) == {str(model), str(mmproj)}


@pytest.mark.asyncio
async def test_dark_scarlett_preflight_rejects_projector_hash_mismatch(tmp_path: Path) -> None:
    binary = tmp_path / "llama-server.exe"
    model = tmp_path / DARK_SCARLETT_PROFILE.gguf_filename
    assert DARK_SCARLETT_PROFILE.mmproj_filename is not None
    mmproj = tmp_path / DARK_SCARLETT_PROFILE.mmproj_filename
    binary.write_bytes(b"fake-binary")
    model.write_bytes(b"fake-model")
    mmproj.write_bytes(b"fake-projector")
    config = LocalLLMRuntimeConfig(
        profile=DARK_SCARLETT_PROFILE,
        binary_path=binary,
        model_root=tmp_path,
        model_path=model,
        mmproj_path=mmproj,
    )

    def hash_reader(path: Path) -> str:
        return (DARK_SCARLETT_PROFILE.model_sha256 or "0" * 64) if path == model else "0" * 64

    manager = LocalLLMRuntimeManager(config, hash_reader=hash_reader, command_runner=lambda *_a, **_k: {})
    with pytest.raises(LocalLLMRuntimeUnavailable, match="projector verification"):
        await manager._preflight_before_spawn()


def test_persistent_hash_cache_survives_memory_reset_and_invalidates_changed_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = tmp_path / "model.gguf"
    model.write_bytes(b"first")
    cache = tmp_path / "cache.json"
    original_reader = runtime_module._sha256_file
    calls: list[Path] = []

    def reader(path: Path) -> str:
        calls.append(path)
        return original_reader(path)

    monkeypatch.setattr(runtime_module, "_sha256_file", reader)
    first = runtime_module._cached_model_sha256(model, cache_path=cache)
    assert cache.is_file()
    assert calls == [model]
    runtime_module._MODEL_HASH_CACHE.clear()
    assert runtime_module._cached_model_sha256(model, cache_path=cache) == first
    assert calls == [model]
    model.write_bytes(b"different size")
    assert runtime_module._cached_model_sha256(model, cache_path=cache) != first
    assert calls == [model, model]


@pytest.mark.asyncio
async def test_manager_is_lazy_and_concurrent_start_is_single_child(tmp_path: Path) -> None:
    process = _Process(output=b"model=C:\\models\\Qwen\\private.gguf token=abc\n")
    starts = 0
    probe_calls = 0

    async def factory(*_command: str, **_kwargs: object) -> _Process:
        nonlocal starts
        starts += 1
        await asyncio.sleep(0)
        return process

    async def ready(_base_url: str) -> bool:
        nonlocal probe_calls
        probe_calls += 1
        return True

    manager = LocalLLMRuntimeManager(_config(tmp_path), process_factory=factory, readiness_probe=ready, port_probe=lambda *_: False)
    assert starts == 0
    result = await asyncio.gather(*(manager.ensure_started() for _ in range(8)))
    assert result == [LOCAL_LLM_BASE_URL] * 8
    assert starts == 1
    assert probe_calls == 1
    await asyncio.sleep(0)
    assert "private.gguf" in manager.sanitized_log
    assert "token=<redacted>" in manager.sanitized_log
    assert "C:\\models\\Qwen" not in manager.sanitized_log
    await manager.aclose()
    assert process.terminate_calls == 1


@pytest.mark.asyncio
async def test_manager_rejects_existing_port_without_spawning(tmp_path: Path) -> None:
    starts = 0

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        nonlocal starts
        starts += 1
        return _Process()

    manager = LocalLLMRuntimeManager(_config(tmp_path), process_factory=factory, port_probe=lambda *_: True)
    with pytest.raises(LocalLLMRuntimePortInUse):
        await manager.ensure_started()
    assert starts == 0


@pytest.mark.asyncio
async def test_manager_bounded_readiness_terminates_failed_child(tmp_path: Path) -> None:
    process = _Process()

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    manager = LocalLLMRuntimeManager(
        _config(tmp_path, startup_timeout_seconds=0.03, readiness_poll_seconds=0.01),
        process_factory=factory,
        readiness_probe=lambda *_: False,
        port_probe=lambda *_: False,
    )
    with pytest.raises(LocalLLMRuntimeUnavailable):
        await manager.ensure_started()
    assert process.terminate_calls == 1
    assert manager.process is None


@pytest.mark.asyncio
async def test_close_kills_child_when_graceful_wait_expires(tmp_path: Path) -> None:
    process = _Process()
    process._wait_forever = True

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    manager = LocalLLMRuntimeManager(
        _config(tmp_path, graceful_shutdown_seconds=0.01),
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
    )
    await manager.ensure_started()
    await manager.aclose()
    assert process.terminate_calls == 1
    assert process.kill_calls == 1


@pytest.mark.asyncio
async def test_release_unloads_owned_model_and_stops_server_to_release_vram(tmp_path: Path) -> None:
    process = _Process()
    calls: list[tuple[str, str]] = []

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    async def unload(base_url: str, model_id: str) -> bool:
        calls.append((base_url, model_id))
        return True

    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
        unload_request=unload,
    )
    await manager.ensure_started()
    await manager.release()
    assert calls == [(LOCAL_LLM_BASE_URL, QWEN38_HERETIC_PROFILE.served_alias)]
    assert manager.process is None
    assert process.terminate_calls == 1


@pytest.mark.asyncio
async def test_preflight_accepts_profile_minimum_build_written_to_stderr(tmp_path: Path) -> None:
    calls: list[str] = []

    def runner(command: tuple[str, ...], **_kwargs: object) -> dict[str, object]:
        probe = command[-1]
        calls.append(probe)
        if probe == "--version":
            return {"stdout": "", "stderr": "version: (build 7990)\n", "returncode": 0}
        return {"stdout": "Available devices:\n CUDA0: test device\n", "stderr": "", "returncode": 0}

    manager = LocalLLMRuntimeManager(_config(tmp_path), command_runner=runner)
    await manager._preflight_before_spawn()
    assert calls == ["--version", "--list-devices"]
    assert manager._version_probe_cache is not None
    assert "build 7990" in manager._version_probe_cache


@pytest.mark.asyncio
async def test_preflight_rejects_version_below_profile_gate(tmp_path: Path) -> None:
    def runner(command: tuple[str, ...], **_kwargs: object) -> dict[str, object]:
        assert command[-1] == "--version"
        return {"stdout": "version: (build 7989)", "stderr": "", "returncode": 0}

    manager = LocalLLMRuntimeManager(_config(tmp_path), command_runner=runner)
    with pytest.raises(LocalLLMRuntimeUnavailable, match="binary version"):
        await manager._preflight_before_spawn()
    assert manager._version_probe_cache is None


@pytest.mark.asyncio
async def test_release_unload_failure_is_best_effort(tmp_path: Path) -> None:
    process = _Process()

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    async def unload(_model_id: str) -> bool:
        raise RuntimeError("do not expose this failure")

    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
        unload_request=unload,
    )
    await manager.ensure_started()
    await manager.release_request()
    assert manager.process is None
    assert not manager.is_running
    assert process.terminate_calls == 1


@pytest.mark.asyncio
async def test_provider_leases_keep_server_until_final_release(tmp_path: Path) -> None:
    process = _Process()

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
    )
    await manager.ensure_ready()
    await manager.ensure_ready()
    await manager.release()
    assert manager.process is process
    assert process.terminate_calls == 0
    await manager.release()
    assert manager.process is None
    assert process.terminate_calls == 1


@pytest.mark.asyncio
async def test_shared_manager_switches_normal_heretic_normal_without_worker_restart(tmp_path: Path) -> None:
    """A single manager can honor sequential model selections on one worker."""

    binary = tmp_path / "llama-server.exe"
    normal_model = tmp_path / QWEN38_OFFICIAL_PROFILE.gguf_filename
    heretic_model = tmp_path / QWEN38_HERETIC_PROFILE.gguf_filename
    binary.write_bytes(b"fake")
    normal_model.write_bytes(b"fake-normal")
    heretic_model.write_bytes(b"fake-heretic")
    config = LocalLLMRuntimeConfig(
        profile=QWEN38_OFFICIAL_PROFILE,
        binary_path=binary,
        model_root=tmp_path,
        model_path=normal_model,
    )
    processes: list[_Process] = []
    commands: list[tuple[str, ...]] = []

    async def factory(*command: str, **_kwargs: object) -> _Process:
        process = _Process()
        processes.append(process)
        commands.append(command)
        return process

    manager = LocalLLMRuntimeManager(
        config,
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
    )

    await manager.ensure_ready(QWEN38_OFFICIAL_PROFILE.id)
    await manager.release()
    await manager.ensure_ready(QWEN38_HERETIC_PROFILE.id)
    await manager.release()
    await manager.ensure_ready(QWEN38_OFFICIAL_PROFILE.id)
    await manager.release()

    assert len(processes) == 3
    assert [command[command.index("--alias") + 1] for command in commands] == [
        QWEN38_OFFICIAL_PROFILE.served_alias,
        QWEN38_HERETIC_PROFILE.served_alias,
        QWEN38_OFFICIAL_PROFILE.served_alias,
    ]
    assert all(process.terminate_calls == 1 for process in processes)
    assert manager.profile is QWEN38_OFFICIAL_PROFILE


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["ensure_ready", "ensure_started"])
async def test_shared_manager_waits_for_different_profile_lease(tmp_path: Path, method: str) -> None:
    normal_model = tmp_path / QWEN38_OFFICIAL_PROFILE.gguf_filename
    normal_model.write_bytes(b"fake-normal")
    processes: list[_Process] = []

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        process = _Process()
        processes.append(process)
        return process

    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
        unload_request=lambda *_: True,
    )
    await manager.ensure_ready(QWEN38_HERETIC_PROFILE.id)
    with pytest.raises(LocalLLMRuntimeBusy, match="active leases"):
        await manager.switch_profile(QWEN38_OFFICIAL_PROFILE.id)
    waiting = asyncio.create_task(getattr(manager, method)(QWEN38_OFFICIAL_PROFILE.id))
    await asyncio.sleep(0.01)
    assert not waiting.done()
    assert len(processes) == 1
    await manager.release()
    assert await asyncio.wait_for(waiting, timeout=1) == LOCAL_LLM_BASE_URL
    assert len(processes) == 2
    assert processes[0].terminate_calls == 1
    await manager.release()


@pytest.mark.asyncio
async def test_cancelled_start_can_be_retried(tmp_path: Path) -> None:
    processes: list[_Process] = []
    probing = asyncio.Event()
    ready = False

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        process = _Process()
        processes.append(process)
        return process

    async def probe(*_args: object) -> bool:
        probing.set()
        return ready

    manager = LocalLLMRuntimeManager(
        _config(tmp_path, readiness_poll_seconds=0.01),
        process_factory=factory,
        readiness_probe=probe,
        port_probe=lambda *_: False,
        unload_request=lambda *_: True,
    )
    async def first_attempt() -> None:
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(manager.ensure_ready(), timeout=0.1)

    attempt = asyncio.create_task(first_attempt())
    await asyncio.wait_for(probing.wait(), timeout=1)
    await attempt
    assert processes[0].terminate_calls == 1
    assert manager.process is None
    ready = True
    assert await asyncio.wait_for(manager.ensure_ready(), timeout=1) == LOCAL_LLM_BASE_URL
    assert len(processes) == 2
    await manager.release()


@pytest.mark.asyncio
async def test_runtime_lifecycle_logs_do_not_expose_model_path(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return _Process()

    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
        unload_request=lambda *_: True,
    )
    with caplog.at_level(logging.INFO, logger="generation_studio.local_llm_runtime"):
        await manager.ensure_ready()
        await manager.release()
    messages = [record.getMessage().lower() for record in caplog.records]
    assert any("spawn" in message for message in messages)
    assert any("ready" in message for message in messages)
    assert any("release" in message or "stop" in message for message in messages)
    assert str(tmp_path) not in caplog.text


@pytest.mark.asyncio
async def test_stale_dead_marker_is_removed_when_fixed_port_is_unbound(tmp_path: Path) -> None:
    process = _Process()

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    marker = tmp_path / "runtime-marker.json"
    marker.write_text(json.dumps({"schema": 1, "pid": 4_000_000_000, "command": []}), encoding="utf-8")
    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        marker_path=marker,
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
    )
    await manager.ensure_started()
    assert not marker.exists()
    await manager.aclose()


@pytest.mark.asyncio
async def test_foreign_marker_never_kills_and_fails_when_port_is_bound(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    process = _Process()

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    marker = tmp_path / "runtime-marker.json"
    marker.write_text(json.dumps({"schema": 1, "pid": 1234, "create_time": 1.0, "executable": "C:/foreign.exe", "command": ["C:/foreign.exe"], "model_path": "C:/foreign.gguf", "host": "127.0.0.1", "port": LOCAL_LLM_PORT}), encoding="utf-8")
    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        marker_path=marker,
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: True,
    )
    monkeypatch.setattr("generation_studio.local_llm_runtime._read_process_identity", lambda _pid: type("Identity", (), {"pid": 1234, "create_time": 1.0, "executable": "C:/foreign.exe", "command": ("C:/foreign.exe",)})())
    with pytest.raises(LocalLLMRuntimePortInUse):
        await manager.ensure_started()
    assert marker.exists()
    assert process.terminate_calls == 0


@pytest.mark.asyncio
async def test_release_cancellation_still_stops_child_and_removes_marker(tmp_path: Path) -> None:
    process = _Process()
    unload_started = asyncio.Event()
    unload_never_finishes = asyncio.Event()

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    async def unload(*_args: object) -> None:
        unload_started.set()
        await unload_never_finishes.wait()

    marker = tmp_path / "runtime-marker.json"
    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        marker_path=marker,
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
        unload_request=unload,
    )
    await manager.ensure_ready()
    identity = _ProcessIdentity(42_4242, 123.0, str(manager.config.binary_path), manager.command)
    manager._owned_identity = identity
    manager._write_marker(identity)
    assert marker.exists()

    task = asyncio.create_task(manager.release())
    await unload_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert manager.process is None
    assert manager._active_requests == 0
    assert not manager.is_running
    assert process.terminate_calls == 1
    assert not marker.exists()


@pytest.mark.asyncio
async def test_default_release_posts_documented_unload_payload(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, str]]] = []
    options: dict[str, object] = {}

    class _Response:
        status_code = 200

        @staticmethod
        def json() -> dict[str, bool]:
            return {"success": True}

    class _Client:
        def __init__(self, **kwargs: object) -> None:
            options.update(kwargs)

        async def __aenter__(self) -> "_Client":
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def post(self, url: str, *, json: dict[str, str]) -> _Response:
            calls.append((url, json))
            return _Response()

    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    process = _Process()

    async def factory(*_args: str, **_kwargs: object) -> _Process:
        return process

    manager = LocalLLMRuntimeManager(
        _config(tmp_path),
        process_factory=factory,
        readiness_probe=lambda *_: True,
        port_probe=lambda *_: False,
    )
    await manager.ensure_started()
    await manager.release()
    assert calls == [("http://127.0.0.1:8091/models/unload", {"model": QWEN38_HERETIC_PROFILE.served_alias})]
    assert options["follow_redirects"] is False
    assert options["trust_env"] is False
    assert options["timeout"] == manager.config.unload_timeout_seconds
    assert manager.process is None
    assert process.terminate_calls == 1
