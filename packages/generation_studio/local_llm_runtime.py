"""Managed, worker-owned llama.cpp runtime for local model profiles.

Model identity and model metadata live exclusively in
``local_llm_profiles.py``.  This module owns only server-owned path resolution,
llama.cpp build/argument gates, and bounded child-process lifecycle.  The
runtime is lazy (no child is created by the constructor), binds to the fixed
loopback endpoint, and exposes test seams for process and readiness probes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import signal
import tempfile
import threading
import time
from typing import Any, Protocol
from urllib.parse import urlsplit

from .local_llm_profiles import (
    DARK_SCARLETT_PROFILE,
    DEFAULT_LOCAL_LLM_PROFILE_ID,
    LocalLLMProfile,
    QWEN38_HERETIC_PROFILE,
    QWEN38_OFFICIAL_PROFILE,
    get_local_llm_profile,
    resolve_profile_model_path,
)


LOCAL_LLM_BASE_URL = "http://127.0.0.1:8091/v1"
LOCAL_LLM_HOST = "127.0.0.1"
LOCAL_LLM_PORT = 8091
ENV_PREFIX = "GENERATION_STUDIO_LOCAL_LLM_"
# This is a generic managed-runtime location.  Model identity, filename, and
# all acceptance metadata are supplied by the selected profile.
LOCAL_LLM_BINARY_RELATIVE = Path("runtime/generation-studio/bin/llama.cpp/llama-server.exe")
LOCAL_LLM_MARKER_RELATIVE = Path("runtime/generation-studio/runtime/local-llm-runtime.json")
# A low, server-owned thinking budget keeps the typed Canvas planner from
# consuming its entire completion on hidden reasoning.  The same runtime is
# used by ordinary Prompt Assistant requests; those retain their per-request
# ``reasoning_effort`` and output contracts, while this conservative process
# ceiling prevents unbounded local work.  No browser/env input can override it.
LOCAL_LLM_PROBE_TIMEOUT_SECONDS = 30.0
LOCAL_LLM_REASONING_BUDGET = 1_024
LOCAL_LLM_CHAT_TEMPLATE_KWARGS = '{"reasoning_strength":"low"}'
# Dark Scarlett's 27B VLM can remain alive with /health=503 beyond the text
# profile's 120-second startup default while its GGUF and projector initialize.
# Keep the longer bound profile-local and within the existing 600-second cap.
DARK_SCARLETT_STARTUP_TIMEOUT_FLOOR_SECONDS = 300.0

# The llama-server child is deliberately not given the worker's environment.
# In particular, credentials, database URLs, auth material, and service
# bootstrap values must never cross the process boundary.  These are the only
# optional CUDA/runtime variables which are useful to the server executable.
_CHILD_ENV_NAMES = (
    "SystemRoot",
    "SYSTEMROOT",
    "WINDIR",
    "CUDA_PATH",
    "CUDA_PATH_V13_3",
    "CUDA_PATH_V13_2",
    "CUDA_PATH_V13_1",
    "CUDA_PATH_V13_0",
    "CUDA_PATH_V12_8",
    "CUDA_PATH_V12_7",
    "CUDA_PATH_V12_6",
    "CUDA_PATH_V12_5",
    "CUDA_PATH_V12_4",
    "CUDA_PATH_V12_3",
    "CUDA_PATH_V12_2",
    "CUDA_PATH_V12_1",
    "CUDA_PATH_V12_0",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "CUDA_MODULE_LOADING",
)


class LocalLLMRuntimeError(RuntimeError):
    """Base class for bounded, safe local runtime errors."""


class LocalLLMRuntimeUnavailable(LocalLLMRuntimeError):
    """The managed child could not be started or did not become ready."""


class LocalLLMRuntimePortInUse(LocalLLMRuntimeError):
    """The fixed loopback port is already owned by another process."""


class LocalLLMRuntimeBusy(LocalLLMRuntimeError):
    """A different local model cannot replace one with active leases."""


class _Process(Protocol):
    returncode: int | None
    stdout: Any
    stderr: Any

    def terminate(self) -> Any: ...

    def kill(self) -> Any: ...

    async def wait(self) -> Any: ...


ProcessFactory = Callable[..., Awaitable[_Process]]
Probe = Callable[..., Awaitable[bool] | bool]
UnloadRequest = Callable[..., Awaitable[Any] | Any]
HashReader = Callable[..., Any]
CommandRunner = Callable[..., Any]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_binary_path() -> Path:
    return _repo_root() / LOCAL_LLM_BINARY_RELATIVE


def _env_value(env: Mapping[str, str], *names: str) -> str | None:
    for name in names:
        value = env.get(ENV_PREFIX + name)
        if value is not None and value.strip():
            return value.strip()
    return None


def _parse_bool(value: str, name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean")


def _parse_int(value: str | None, default: int, name: str, *, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    try:
        parsed = int(value, 10)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} is outside the safe range")
    return parsed


def _parse_float(value: str | None, default: float, name: str, *, minimum: float, maximum: float) -> float:
    if value is None:
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if parsed != parsed or parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} is outside the safe range")
    return parsed


def _require_runtime_int(value: object, name: str, *, minimum: int, maximum: int) -> int:
    """Validate one server-owned integer without Python's bool coercion."""

    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise ValueError(f"{name} is outside the safe range")
    return value


def _require_runtime_float(
    value: object,
    name: str,
    *,
    minimum: float,
    maximum: float,
    minimum_inclusive: bool = True,
) -> float:
    """Validate one server-owned finite float without bool/string coercion."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"{name} must be finite")
    if (parsed < minimum or (not minimum_inclusive and parsed == minimum)) or parsed > maximum:
        raise ValueError(f"{name} is outside the safe range")
    return parsed


def _canonical_base_url(value: str) -> str:
    """Accept only the one server-owned HTTP loopback endpoint."""

    parsed = urlsplit(value.strip())
    if (
        parsed.scheme.lower() != "http"
        or parsed.hostname != LOCAL_LLM_HOST
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.port != LOCAL_LLM_PORT
        or parsed.path.rstrip("/") != "/v1"
    ):
        raise ValueError("local LLM endpoint must be http://127.0.0.1:8091/v1")
    return LOCAL_LLM_BASE_URL


def _coerce_path(value: str | Path) -> Path:
    return Path(value).expanduser()


def _canonical_path(value: str | Path) -> str:
    """Return a comparison-safe absolute path without touching the filesystem."""

    path = _coerce_path(value)
    try:
        path = path.resolve(strict=False)
    except OSError:
        path = Path(os.path.abspath(str(path)))
    # ``normcase`` is important on Windows where the same path can be supplied
    # with a different drive-letter/case spelling.  It is a no-op on POSIX.
    return os.path.normcase(str(path))


def _same_path(left: str | Path, right: str | Path) -> bool:
    return _canonical_path(left) == _canonical_path(right)


def _require_exact_path(value: str | Path, expected: str | Path, name: str) -> Path:
    candidate = _coerce_path(value)
    if not _same_path(candidate, expected):
        raise ValueError(f"{name} must match the server-owned canonical path")
    # Return the canonical server-owned value rather than retaining a spelling
    # supplied by the environment (including ``..`` or a UNC alias).
    return _coerce_path(expected)


def _path_is_under(path: Path, root: Path) -> bool:
    try:
        _coerce_path(path).resolve(strict=False).relative_to(_coerce_path(root).resolve(strict=False))
    except (OSError, ValueError):
        return False
    return True


def _version_build(value: str) -> int | None:
    matches = re.findall(r"build\s+([0-9]+)", value, flags=re.IGNORECASE)
    if not matches:
        return None
    try:
        return max(int(item) for item in matches)
    except ValueError:
        return None


def _version_is_accepted(value: str, minimum_build: int) -> bool:
    build = _version_build(value)
    return build is not None and build >= minimum_build


def _devices_are_accepted(value: str) -> bool:
    # Profiles do not encode a particular GPU model.  Accept only an explicit
    # CUDA device listing, never an arbitrary host log or a missing probe.
    return bool(re.search(r"\bCUDA\d*\s*:", value, re.IGNORECASE))


@dataclass(frozen=True, slots=True)
class LocalLLMAcceptanceStatus:
    """Secret/path-free static capability status for API projection.

    A profile without verification metadata is intentionally never marked
    ``verified`` merely because an arbitrary GGUF exists.  Runtime version,
    device, and readiness gates are checked by the manager before spawning.
    """

    configured: bool
    available: bool
    verified: bool
    status: str
    reason_code: str

    @property
    def verification(self) -> str:
        return "verified" if self.verified else "blocked"

    @property
    def reason(self) -> str:
        return self.reason_code

    @classmethod
    def inspect(cls, config: "LocalLLMRuntimeConfig") -> "LocalLLMAcceptanceStatus":
        model_path = _coerce_path(config.model_path)
        binary_path = _coerce_path(config.binary_path)
        if not model_path.is_file():
            return cls(False, False, False, "unavailable", "model_missing")
        if model_path.name != config.model_filename:
            return cls(False, False, False, "unavailable", "model_filename_mismatch")
        mmproj_path = getattr(config, "mmproj_path", None)
        mmproj_filename = getattr(config.profile, "mmproj_filename", None)
        if mmproj_filename is not None:
            if mmproj_path is None:
                return cls(False, False, False, "unavailable", "projector_missing")
            mmproj_path = _coerce_path(mmproj_path)
            if mmproj_path.name != mmproj_filename:
                return cls(False, False, False, "unavailable", "projector_filename_mismatch")
            if not mmproj_path.is_file():
                return cls(False, False, False, "unavailable", "projector_missing")
        if not binary_path.is_file():
            return cls(False, False, False, "unavailable", "binary_missing")
        verification = getattr(config.profile, "verification", {})
        has_verification = isinstance(verification, Mapping) and bool(verification.get("sha256"))
        # Static assets are configured, but no live version/readiness probe has
        # run yet.  ``available`` therefore remains false until preflight.
        return cls(True, False, False, "configured", "runtime_unverified" if not has_verification else "verification_pending")


def _child_environment(binary_path: Path) -> dict[str, str]:
    """Construct a minimal, non-secret environment for llama-server.

    ``create_subprocess_exec`` inherits the parent environment unless ``env``
    is supplied.  The worker process contains credentials and database/auth
    bootstrap values, so inheriting it would turn a model-server crash or
    plugin into a secret disclosure boundary.  Keep only Windows system
    identity, explicitly named CUDA settings, and a tightly filtered DLL PATH.
    """

    parent = os.environ
    child: dict[str, str] = {}
    for name in _CHILD_ENV_NAMES:
        value = parent.get(name)
        if value:
            child[name] = value

    system_root = child.get("SystemRoot") or child.get("SYSTEMROOT") or child.get("WINDIR")
    trusted_roots: list[Path] = [binary_path.parent]
    if system_root:
        trusted_roots.extend(
            Path(system_root) / suffix
            for suffix in ("System32", "", "System32\\Wbem", "System32\\WindowsPowerShell\\v1.0")
        )

    # CUDA installers expose their root via CUDA_PATH*.  Include the bin
    # directories only when the value is an absolute local path; UNC and
    # relative values are not needed by the server and must not become a DLL
    # search escape hatch.
    cuda_bins: list[Path] = []
    for name in _CHILD_ENV_NAMES:
        if not name.startswith("CUDA_PATH"):
            continue
        raw = child.get(name)
        if not raw:
            continue
        root = _coerce_path(raw)
        if not root.is_absolute() or str(raw).startswith("\\\\"):
            child.pop(name, None)
            continue
        cuda_bins.append(root / "bin")
    trusted_roots.extend(cuda_bins)

    # Keep PATH deterministic and limited to the executable's directory,
    # Windows system directories, and CUDA/NVIDIA directories from the
    # operator's existing PATH.  Arbitrary PATH entries could otherwise make
    # a same-named DLL/executable win before the server-owned one.
    path_entries: list[str] = [str(binary_path.parent)]
    parent_path = parent.get("PATH", "")
    for raw_entry in parent_path.split(os.pathsep):
        entry = raw_entry.strip().strip('"')
        if not entry:
            continue
        path = _coerce_path(entry)
        lower = entry.lower().replace("/", "\\")
        allowed = any(_path_is_under(path, root) for root in trusted_roots)
        allowed = allowed or "\\cuda\\" in f"{lower}\\" or "\\nvidia\\" in f"{lower}\\"
        if allowed and entry not in path_entries:
            path_entries.append(entry)
    if system_root:
        for suffix in ("System32", "", "System32\\Wbem", "System32\\WindowsPowerShell\\v1.0"):
            entry = str(Path(system_root) / suffix)
            if entry not in path_entries:
                path_entries.append(entry)
    for path in cuda_bins:
        entry = str(path)
        if entry not in path_entries:
            path_entries.append(entry)
    child["PATH"] = os.pathsep.join(path_entries)
    return child


@dataclass(frozen=True, slots=True)
class _ProcessIdentity:
    pid: int
    create_time: float
    executable: str
    command: tuple[str, ...]


def _read_process_identity(pid: int) -> _ProcessIdentity | None:
    """Read executable, command line, and creation time for a PID.

    psutil is optional in the project runtime, but is present in the desktop
    distribution and provides the only reliable Windows creation-time check.
    On POSIX, ``/proc`` gives equivalent evidence.  If any piece is
    unavailable we fail closed and decline to signal the process.
    """

    if pid <= 0:
        return None
    if os.name == "nt":
        # Do not fall through to /proc on Windows.  The ctypes path is
        # dependency-free and also retrieves the creation time needed to
        # prevent PID-reuse cleanup.
        windows_identity = _read_windows_process_identity(pid)
        if windows_identity is not None:
            return windows_identity
        # A missing/denied Windows query is fail-closed; never guess from PID.
        return None
    try:
        import psutil  # type: ignore[import-not-found]

        process = psutil.Process(pid)
        executable = process.exe()
        command = tuple(process.cmdline())
        create_time = float(process.create_time())
        if not executable or not command or not math.isfinite(create_time):
            return None
        return _ProcessIdentity(pid, create_time, executable, command)
    except Exception:
        pass

    # Lightweight POSIX fallback for installations without psutil.
    proc = Path("/proc") / str(pid)
    try:
        executable = os.readlink(proc / "exe")
        command = tuple(item for item in (proc / "cmdline").read_bytes().decode(errors="replace").split("\0") if item)
        stat_fields = (proc / "stat").read_text(encoding="utf-8").split()
        # Linux starttime is clock ticks since boot.  Convert to seconds; the
        # unit is stable for a running host and sufficient for PID reuse.
        clock_ticks = int(stat_fields[21])
        hz = float(os.sysconf("SC_CLK_TCK"))
        create_time = clock_ticks / hz
        if not command or not math.isfinite(create_time):
            return None
        return _ProcessIdentity(pid, create_time, executable, command)
    except Exception:
        return None


def _identity_matches(expected: Mapping[str, Any], observed: _ProcessIdentity, command: Sequence[str]) -> bool:
    try:
        marker_pid = int(expected["pid"])
        marker_time = float(expected["create_time"])
        marker_executable = str(expected["executable"])
        marker_command = tuple(str(item) for item in expected["command"])
        marker_model = str(expected["model_path"])
        marker_port = int(expected["port"])
        marker_host = str(expected["host"])
    except (KeyError, TypeError, ValueError):
        return False
    if marker_pid != observed.pid or marker_port != LOCAL_LLM_PORT or marker_host != LOCAL_LLM_HOST:
        return False
    if not math.isclose(marker_time, observed.create_time, rel_tol=0.0, abs_tol=0.05):
        return False
    if not _same_path(marker_executable, observed.executable) or not _same_path(marker_executable, command[0]):
        return False
    if marker_command != tuple(command) or tuple(observed.command) != tuple(command):
        return False
    try:
        model_arg = command[command.index("--model") + 1]
    except (ValueError, IndexError):
        return False
    if not _same_path(marker_model, model_arg):
        return False
    marker_mmproj = expected.get("mmproj_path")
    if marker_mmproj is None:
        return True
    try:
        mmproj_arg = command[command.index("--mmproj") + 1]
    except (ValueError, IndexError):
        return False
    return _same_path(str(marker_mmproj), mmproj_arg)


def _read_windows_process_identity(pid: int) -> _ProcessIdentity | None:
    """Read a Windows process identity without spawning a helper process.

    ``psutil`` is intentionally optional: the packaged worker must not gain a
    third-party dependency just to recover an orphaned local model server.  A
    small ctypes implementation uses the documented limited-query APIs plus
    ``NtQueryInformationProcess(ProcessCommandLineInformation)`` for the exact
    argv.  Every handle is closed and every failure returns ``None`` (never an
    unverified process identity).
    """

    if os.name != "nt":
        return None
    import ctypes
    from ctypes import wintypes

    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    PROCESS_TERMINATE = 0x0001
    SYNCHRONIZE = 0x00100000
    STATUS_INFO_LENGTH_MISMATCH = 0xC0000004
    FILETIME_EPOCH = 11_644_473_600

    class _FileTime(ctypes.Structure):
        _fields_ = [("dwLowDateTime", wintypes.DWORD), ("dwHighDateTime", wintypes.DWORD)]

    class _UnicodeString(ctypes.Structure):
        _fields_ = [
            ("Length", wintypes.USHORT),
            ("MaximumLength", wintypes.USHORT),
            ("Buffer", ctypes.c_void_p),
        ]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    ntdll = ctypes.WinDLL("ntdll", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    OpenProcess = kernel32.OpenProcess
    OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    OpenProcess.restype = wintypes.HANDLE
    CloseHandle = kernel32.CloseHandle
    CloseHandle.argtypes = [wintypes.HANDLE]
    CloseHandle.restype = wintypes.BOOL
    QueryFullProcessImageNameW = kernel32.QueryFullProcessImageNameW
    QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
    QueryFullProcessImageNameW.restype = wintypes.BOOL
    GetProcessTimes = kernel32.GetProcessTimes
    GetProcessTimes.argtypes = [wintypes.HANDLE, ctypes.POINTER(_FileTime), ctypes.POINTER(_FileTime), ctypes.POINTER(_FileTime), ctypes.POINTER(_FileTime)]
    GetProcessTimes.restype = wintypes.BOOL
    NtQueryInformationProcess = ntdll.NtQueryInformationProcess
    NtQueryInformationProcess.argtypes = [wintypes.HANDLE, wintypes.ULONG, ctypes.c_void_p, wintypes.ULONG, ctypes.POINTER(wintypes.ULONG)]
    NtQueryInformationProcess.restype = ctypes.c_long
    ReadProcessMemory = kernel32.ReadProcessMemory
    ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
    ReadProcessMemory.restype = wintypes.BOOL
    CommandLineToArgvW = shell32.CommandLineToArgvW
    CommandLineToArgvW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    CommandLineToArgvW.restype = ctypes.POINTER(wintypes.LPWSTR)
    LocalFree = kernel32.LocalFree
    LocalFree.argtypes = [wintypes.HLOCAL]
    LocalFree.restype = wintypes.HLOCAL

    handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, pid)
    if not handle:
        # Query-only is enough for executable/time on some protected hosts,
        # but command-line retrieval needs VM_READ.  Retrying query-only still
        # lets us fail closed when the command line is unavailable below.
        handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return None
    try:
        exe_buffer = ctypes.create_unicode_buffer(32_768)
        exe_size = wintypes.DWORD(len(exe_buffer))
        if not QueryFullProcessImageNameW(handle, 0, exe_buffer, ctypes.byref(exe_size)):
            return None
        executable = exe_buffer.value
        creation = _FileTime()
        exit_time = _FileTime()
        kernel_time = _FileTime()
        user_time = _FileTime()
        if not GetProcessTimes(handle, ctypes.byref(creation), ctypes.byref(exit_time), ctypes.byref(kernel_time), ctypes.byref(user_time)):
            return None
        ticks = (int(creation.dwHighDateTime) << 32) | int(creation.dwLowDateTime)
        create_time = ticks / 10_000_000 - FILETIME_EPOCH
        if not math.isfinite(create_time):
            return None

        # ProcessCommandLineInformation is information class 60 on supported
        # Windows versions.  The returned UNICODE_STRING may point inside the
        # output buffer or into the target process; handle both forms.
        command_line: str | None = None
        for buffer_size in (4_096, 16_384, 65_536):
            raw_buffer = ctypes.create_string_buffer(buffer_size)
            returned = wintypes.ULONG(0)
            status = int(NtQueryInformationProcess(handle, 60, raw_buffer, buffer_size, ctypes.byref(returned))) & 0xFFFFFFFF
            if status == STATUS_INFO_LENGTH_MISMATCH:
                continue
            if status != 0:
                break
            value = ctypes.cast(raw_buffer, ctypes.POINTER(_UnicodeString)).contents
            length = int(value.Length)
            pointer = int(value.Buffer or 0)
            if length <= 0 or length % 2 or not pointer:
                break
            base = ctypes.addressof(raw_buffer)
            if base <= pointer < base + buffer_size and pointer + length <= base + buffer_size:
                data = ctypes.string_at(pointer, length)
            else:
                local = ctypes.create_string_buffer(length)
                read = ctypes.c_size_t(0)
                if not ReadProcessMemory(handle, ctypes.c_void_p(pointer), local, length, ctypes.byref(read)) or int(read.value) != length:
                    break
                data = bytes(local.raw[:length])
            command_line = data.decode("utf-16-le", errors="strict")
            break
        if not command_line:
            return None

        argc = ctypes.c_int(0)
        argv = CommandLineToArgvW(command_line, ctypes.byref(argc))
        if not argv or argc.value <= 0:
            return None
        try:
            command = tuple(argv[index] for index in range(argc.value))
        finally:
            LocalFree(argv)
        if not command:
            return None
        return _ProcessIdentity(pid, create_time, executable, command)
    except (OSError, ValueError, UnicodeError, ctypes.ArgumentError):
        return None
    finally:
        CloseHandle(handle)


@dataclass(frozen=True, slots=True)
class LocalLLMRuntimeConfig:
    """Immutable server-owned settings resolved from one model profile."""

    profile: LocalLLMProfile | str | None = None
    base_url: str = LOCAL_LLM_BASE_URL
    host: str = LOCAL_LLM_HOST
    port: int = LOCAL_LLM_PORT
    binary_path: Path = field(default_factory=_default_binary_path)
    model_root: Path | None = None
    model_filename: str | None = None
    model_path: Path | None = None
    mmproj_filename: str | None = None
    mmproj_path: Path | None = None
    model_id: str | None = None
    served_alias: str | None = None
    startup_timeout_seconds: float = 120.0
    readiness_poll_seconds: float = 0.10
    graceful_shutdown_seconds: float = 5.0
    unload_timeout_seconds: float = 2.0
    log_max_bytes: int = 1_048_576
    sleep_idle_seconds: int = 120
    gpu_layers: str = "all"
    fit: str | None = None
    context_size: int | None = None
    parallel: int = 1
    flash_attention: bool = True
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    jinja: bool | None = None
    reasoning: bool | None = None
    reasoning_budget: int = LOCAL_LLM_REASONING_BUDGET
    chat_template_kwargs: str = LOCAL_LLM_CHAT_TEMPLATE_KWARGS
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    # Text profiles share the configured local model root.  Keep it separate
    # from a profile-owned VLM root so a worker starting on Dark Scarlett can
    # still build a complete router for the existing Qwen text profiles.
    text_model_root: Path | None = None

    def __post_init__(self) -> None:
        selected = self.profile
        if selected is None:
            selected = get_local_llm_profile(DEFAULT_LOCAL_LLM_PROFILE_ID)
        elif isinstance(selected, str):
            selected = get_local_llm_profile(selected)
        if not isinstance(selected, LocalLLMProfile):
            raise ValueError("local LLM profile is not recognized")
        if selected.runtime != "llama_cpp":
            raise ValueError("local LLM profile runtime is not supported")
        object.__setattr__(self, "profile", selected)

        object.__setattr__(self, "base_url", _canonical_base_url(self.base_url))
        if type(self.host) is not str or self.host != LOCAL_LLM_HOST:
            raise ValueError("local LLM host is server-owned")
        if type(self.port) is not int or self.port != LOCAL_LLM_PORT:
            raise ValueError("local LLM host/port are server-owned")

        filename = selected.gguf_filename
        if self.model_filename is not None and self.model_filename != filename:
            raise ValueError("model filename must match the selected local profile")
        object.__setattr__(self, "model_filename", filename)
        model_id = selected.id
        if self.model_id is not None and self.model_id != model_id:
            raise ValueError("model ID must match the selected local profile")
        object.__setattr__(self, "model_id", model_id)
        alias = selected.served_alias
        if self.served_alias is not None and self.served_alias != alias:
            raise ValueError("served alias must match the selected local profile")
        object.__setattr__(self, "served_alias", alias)

        binary = _coerce_path(self.binary_path)
        path = _coerce_path(self.model_path) if self.model_path is not None else None
        root = _coerce_path(self.model_root) if self.model_root is not None else None
        if path is None:
            path = (root / filename) if root is not None else resolve_profile_model_path(selected)
        if path.name != filename:
            raise ValueError("model path filename must match the selected local profile")
        if root is None:
            root = path.parent
        text_model_root = _coerce_path(self.text_model_root) if self.text_model_root is not None else None
        if text_model_root is None:
            text_model_root = (
                root
                if self.model_root is not None or selected.default_model_root is None
                else _repo_root()
            )
        projector_filename = selected.mmproj_filename
        if self.mmproj_filename is not None and self.mmproj_filename != projector_filename:
            raise ValueError("projector filename must match the selected local profile")
        mmproj_path = _coerce_path(self.mmproj_path) if self.mmproj_path is not None else None
        if projector_filename is None:
            if mmproj_path is not None:
                raise ValueError("text-only local LLM profiles cannot configure a projector")
        else:
            if mmproj_path is None:
                # Explicit model paths and injected model roots are test/config
                # seams; keep the projector next to that model.  The default
                # path comes from the profile-owned canonical artifact root.
                mmproj_path = path.parent / projector_filename
            if mmproj_path.name != projector_filename:
                raise ValueError("projector path filename must match the selected local profile")
        object.__setattr__(self, "mmproj_filename", projector_filename)
        object.__setattr__(self, "mmproj_path", mmproj_path)
        object.__setattr__(self, "binary_path", binary)
        object.__setattr__(self, "model_root", root)
        object.__setattr__(self, "model_path", path)
        object.__setattr__(self, "text_model_root", text_model_root)

        required_args = tuple(str(arg) for arg in selected.required_args)
        if "--jinja" not in required_args:
            raise ValueError("local LLM profile must require --jinja")
        if self.jinja is not None and type(self.jinja) is not bool:
            raise ValueError("local LLM jinja setting is invalid")
        if self.jinja is False:
            raise ValueError("profile-required --jinja cannot be disabled")
        object.__setattr__(self, "jinja", True)
        if type(self.flash_attention) is not bool or not self.flash_attention:
            raise ValueError("local LLM flash attention is server-owned")
        if self.reasoning is not None and type(self.reasoning) is not bool:
            raise ValueError("local LLM reasoning setting is invalid")
        reasoning = selected.reasoning if self.reasoning is None else self.reasoning
        if selected.reasoning and not reasoning:
            raise ValueError("profile-required reasoning cannot be disabled")
        object.__setattr__(self, "reasoning", reasoning)
        if self.cache_type_k != "q8_0" or self.cache_type_v != "q8_0":
            raise ValueError("local LLM KV cache types are server-owned at q8_0")
        if type(self.chat_template_kwargs) is not str or len(self.chat_template_kwargs) > 4096:
            raise ValueError("local LLM chat template settings are invalid")
        # The managed runtime is a server-owned process boundary.  In
        # particular, the Canvas planner's low-reasoning contract must not be
        # widened by a direct constructor/fake seam (environment parsing never
        # exposes these fields, but callers can still instantiate this frozen
        # dataclass directly in tests or embedding code).
        if self.chat_template_kwargs != LOCAL_LLM_CHAT_TEMPLATE_KWARGS:
            raise ValueError("local LLM chat template settings are server-owned")
        startup_timeout = _require_runtime_float(
            self.startup_timeout_seconds,
            "local LLM startup timeout",
            minimum=0,
            maximum=600,
            minimum_inclusive=False,
        )
        if selected.id == DARK_SCARLETT_PROFILE.id:
            # The verified 27B vision profile can remain at HTTP 503 while its
            # GGUF and projector initialize. Its observed 120-second startup
            # window elapsed before readiness, so give this profile a bounded
            # five-minute cold-start window. Explicit longer operator values
            # remain in effect; text profiles keep their configured timeout.
            startup_timeout = max(startup_timeout, DARK_SCARLETT_STARTUP_TIMEOUT_FLOOR_SECONDS)
        readiness_poll = _require_runtime_float(
            self.readiness_poll_seconds,
            "local LLM readiness poll",
            minimum=0,
            maximum=10,
            minimum_inclusive=False,
        )
        graceful_shutdown = _require_runtime_float(
            self.graceful_shutdown_seconds,
            "local LLM shutdown timeout",
            minimum=0,
            maximum=60,
            minimum_inclusive=False,
        )
        unload_timeout = _require_runtime_float(
            self.unload_timeout_seconds,
            "local LLM unload timeout",
            minimum=0,
            maximum=30,
            minimum_inclusive=False,
        )
        log_max_bytes = _require_runtime_int(
            self.log_max_bytes,
            "local LLM log bound",
            minimum=256,
            maximum=16 * 1024 * 1024,
        )
        sleep_idle_seconds = _require_runtime_int(
            self.sleep_idle_seconds,
            "local LLM idle timeout",
            minimum=0,
            maximum=86_400,
        )
        profile_gpu_layers = selected.n_gpu_layers
        if type(self.gpu_layers) is not str or self.gpu_layers not in {"all", profile_gpu_layers}:
            raise ValueError("local LLM GPU layers are server-owned by the selected profile")
        object.__setattr__(self, "gpu_layers", profile_gpu_layers)
        profile_fit = selected.fit
        if self.fit is not None and self.fit != profile_fit:
            raise ValueError("local LLM fit setting must match the selected profile")
        object.__setattr__(self, "fit", profile_fit)
        context = _require_runtime_int(
            selected.default_context_size if self.context_size is None else self.context_size,
            "local LLM context size",
            minimum=1,
            maximum=selected.native_context_size,
        )
        object.__setattr__(self, "context_size", context)
        if type(self.parallel) is not int or self.parallel != 1:
            raise ValueError("local LLM parallelism is server-owned at one")
        reasoning_budget = _require_runtime_int(
            self.reasoning_budget,
            "local LLM reasoning budget",
            minimum=0,
            maximum=131_072,
        )
        if reasoning_budget != LOCAL_LLM_REASONING_BUDGET:
            raise ValueError("local LLM reasoning budget is server-owned")
        temperature = _require_runtime_float(
            self.temperature,
            "local LLM temperature",
            minimum=0,
            maximum=4,
        )
        top_p = _require_runtime_float(
            self.top_p,
            "local LLM top-p",
            minimum=0,
            maximum=1,
            minimum_inclusive=False,
        )
        top_k = _require_runtime_int(
            self.top_k,
            "local LLM top-k",
            minimum=1,
            maximum=100_000,
        )
        object.__setattr__(self, "startup_timeout_seconds", startup_timeout)
        object.__setattr__(self, "readiness_poll_seconds", readiness_poll)
        object.__setattr__(self, "graceful_shutdown_seconds", graceful_shutdown)
        object.__setattr__(self, "unload_timeout_seconds", unload_timeout)
        object.__setattr__(self, "log_max_bytes", log_max_bytes)
        object.__setattr__(self, "sleep_idle_seconds", sleep_idle_seconds)
        object.__setattr__(self, "reasoning_budget", reasoning_budget)
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "top_p", top_p)
        object.__setattr__(self, "top_k", top_k)

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None, *, repo_root: Path | None = None) -> "LocalLLMRuntimeConfig":
        """Resolve a profile and server-owned paths from the process env."""

        env: Mapping[str, str] = os.environ if environ is None else environ
        root = _coerce_path(repo_root) if repo_root is not None else _repo_root()
        profile_id = _env_value(env, "PROFILE", "PROFILE_ID", "MODEL_ID") or DEFAULT_LOCAL_LLM_PROFILE_ID
        profile = get_local_llm_profile(profile_id)
        endpoint = _env_value(env, "ENDPOINT", "BASE_URL") or LOCAL_LLM_BASE_URL
        binary_raw = _env_value(env, "SERVER", "LLAMA_SERVER_PATH", "LLAMA_SERVER")
        canonical_binary = root / LOCAL_LLM_BINARY_RELATIVE
        binary = _coerce_path(binary_raw) if binary_raw else canonical_binary
        if not binary.is_absolute():
            binary = root / binary
        model_filename = _env_value(env, "MODEL_FILE", "MODEL_FILENAME")
        if model_filename is not None and model_filename != profile.gguf_filename:
            if profile.default_model_root is None:
                raise ValueError("MODEL_FILE must match the selected profile")
            # This profile owns its canonical F: artifact path and filename;
            # launcher text-model filename settings must not block selecting
            # it through the server-owned local profile catalog.
            model_filename = None
        model_path = resolve_profile_model_path(profile, env)
        if not model_path.is_absolute():
            model_path = root / model_path
        model_root = model_path.parent
        configured_model_location = _env_value(env, "MODEL_PATH", "MODEL_ROOT", "LOCAL_MODEL_ROOT")
        text_model_root = root
        if configured_model_location:
            configured_path = _coerce_path(configured_model_location)
            if configured_path.suffix.lower() == ".gguf":
                if configured_path.name in {
                    QWEN38_OFFICIAL_PROFILE.gguf_filename,
                    QWEN38_HERETIC_PROFILE.gguf_filename,
                }:
                    text_model_root = configured_path.parent
            else:
                if not configured_path.is_absolute():
                    configured_path = root / configured_path
                # If a future launcher points the shared model variable at the
                # profile-specific Dark Scarlett directory, don't use that
                # directory as the fallback root for text-only models.
                if configured_path.name.casefold() != DARK_SCARLETT_PROFILE.model_directory.casefold():
                    text_model_root = configured_path
        host = LOCAL_LLM_HOST
        port = LOCAL_LLM_PORT
        startup_timeout = _parse_float(
            _env_value(env, "STARTUP_TIMEOUT_SECONDS", "HEALTH_TIMEOUT_SECONDS", "TIMEOUT_SECONDS"),
            120.0,
            "STARTUP_TIMEOUT_SECONDS",
            minimum=0.1,
            maximum=600,
        )
        poll = _parse_float(_env_value(env, "READINESS_POLL_SECONDS", "POLL_SECONDS"), 0.10, "READINESS_POLL_SECONDS", minimum=0.01, maximum=10)
        shutdown = _parse_float(_env_value(env, "GRACEFUL_SHUTDOWN_SECONDS", "SHUTDOWN_TIMEOUT_SECONDS"), 5.0, "GRACEFUL_SHUTDOWN_SECONDS", minimum=0.1, maximum=60)
        unload_timeout = _parse_float(_env_value(env, "UNLOAD_TIMEOUT_SECONDS"), 2.0, "UNLOAD_TIMEOUT_SECONDS", minimum=0.05, maximum=30)
        log_max = _parse_int(_env_value(env, "LOG_MAX_BYTES"), 1_048_576, "LOG_MAX_BYTES", minimum=256, maximum=16 * 1024 * 1024)
        idle = _parse_int(_env_value(env, "SLEEP_IDLE_SECONDS", "IDLE_SECONDS", "IDLE_UNLOAD_SECONDS"), 120, "SLEEP_IDLE_SECONDS", minimum=0, maximum=86_400)
        lazy = _env_value(env, "LAZY_START")
        if lazy is not None and not _parse_bool(lazy, "LAZY_START"):
            raise ValueError("local LLM runtime must use lazy start")
        return cls(
            base_url=_canonical_base_url(endpoint),
            host=host,
            port=port,
            binary_path=binary,
            model_root=model_root,
            model_filename=model_filename,
            model_path=model_path,
            profile=profile,
            model_id=profile.id,
            served_alias=profile.served_alias,
            startup_timeout_seconds=startup_timeout,
            readiness_poll_seconds=poll,
            graceful_shutdown_seconds=shutdown,
            unload_timeout_seconds=unload_timeout,
            log_max_bytes=log_max,
            sleep_idle_seconds=idle,
            text_model_root=text_model_root,
        )

    @property
    def endpoint(self) -> str:
        return self.base_url

    @property
    def server_path(self) -> Path:
        return self.binary_path

    @property
    def llama_server_path(self) -> Path:
        return self.binary_path

    @property
    def executable_path(self) -> Path:
        return self.binary_path

    @property
    def projector_path(self) -> Path | None:
        """Compatibility spelling for the canonical ``--mmproj`` path."""

        return self.mmproj_path

    @property
    def projector_filename(self) -> str | None:
        return self.mmproj_filename

    @property
    def readiness_timeout_seconds(self) -> float:
        return self.startup_timeout_seconds

    @property
    def idle_seconds(self) -> int:
        return self.sleep_idle_seconds

    def command(self) -> tuple[str, ...]:
        """Build the fixed llama-server command without starting a process."""

        command: list[str] = [
            str(self.binary_path),
            "--model",
            str(self.model_path),
        ]
        if self.mmproj_path is not None:
            command.extend(("--mmproj", str(self.mmproj_path)))
        command.extend([
            "--host",
            LOCAL_LLM_HOST,
            "--port",
            str(LOCAL_LLM_PORT),
            "--alias",
            self.served_alias,
            "--n-gpu-layers",
            self.gpu_layers,
        ])
        if self.fit is not None:
            command.extend(("--fit", self.fit))
        command.extend([
            "--ctx-size",
            str(self.context_size),
            "--parallel",
            str(self.parallel),
            "--flash-attn",
            "on",
            "--cache-type-k",
            self.cache_type_k,
            "--cache-type-v",
            self.cache_type_v,
            *self.profile.required_args,
            "--reasoning",
            "on",
            "--reasoning-budget",
            str(self.reasoning_budget),
            "--chat-template-kwargs",
            self.chat_template_kwargs,
            "--temp",
            str(self.temperature),
            "--top-p",
            str(self.top_p),
            "--top-k",
            str(self.top_k),
            "--sleep-idle-seconds",
            str(self.sleep_idle_seconds),
        ])
        return tuple(command)

    def for_profile(
        self,
        profile: LocalLLMProfile | str,
        *,
        model_root: Path | None = None,
        model_path: Path | None = None,
    ) -> "LocalLLMRuntimeConfig":
        """Return this server-owned config bound to another catalog profile.

        Runtime policy, endpoint, binary, and lifecycle bounds stay fixed.  A
        profile switch changes only the canonical model identity and GGUF
        path.  The optional path arguments are worker/configuration inputs;
        they are never taken from a request or browser value.
        """

        selected = get_local_llm_profile(profile) if isinstance(profile, str) else profile
        try:
            canonical = get_local_llm_profile(selected.id)
        except (AttributeError, KeyError):
            raise ValueError("unknown local LLM profile") from None
        if canonical != selected:
            raise ValueError("local LLM profile is not server-owned")
        if model_path is not None:
            path = _coerce_path(model_path)
            root = _coerce_path(model_root) if model_root is not None else path.parent
        elif model_root is not None:
            root = _coerce_path(model_root)
            path = root / canonical.gguf_filename
        elif canonical.default_model_root is not None:
            path = resolve_profile_model_path(canonical, {})
            root = path.parent
        elif self.text_model_root is not None:
            root = _coerce_path(self.text_model_root)
            path = root / canonical.gguf_filename
        else:
            root = _coerce_path(self.model_root)
            path = root / canonical.gguf_filename
        mmproj = path.parent / canonical.mmproj_filename if canonical.mmproj_filename is not None else None
        return replace(
            self,
            profile=canonical,
            model_root=root,
            model_filename=canonical.gguf_filename,
            model_path=path,
            mmproj_filename=canonical.mmproj_filename,
            mmproj_path=mmproj,
            gpu_layers=canonical.n_gpu_layers,
            fit=canonical.fit,
            model_id=canonical.id,
            served_alias=canonical.served_alias,
        )

    # Descriptive alias used by catalog/router adapters.
    with_profile = for_profile


_MODEL_HASH_CACHE: dict[tuple[str, int, int], str] = {}
_MODEL_HASH_CACHE_LOCK = threading.Lock()
logger = logging.getLogger(__name__)


def _sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    """Hash one file with bounded memory; kept as a test-injectable seam."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _cached_model_sha256(path: Path, *, hash_reader: Callable[..., Any] | None = None, cache_path: Path | None = None) -> str:
    """Return the model digest, caching only ``(path,size,mtime_ns)``."""

    stat = path.stat()
    key = (_canonical_path(path), int(stat.st_size), int(stat.st_mtime_ns))
    with _MODEL_HASH_CACHE_LOCK:
        cached = _MODEL_HASH_CACHE.get(key)
    if cached is not None:
        logger.info("model hash cache hit=memory")
        return cached
    entries = []
    if cache_path is not None:
        try:
            value = json.loads(cache_path.read_text(encoding="utf-8"))
            if isinstance(value, list):
                entries = [item for item in value[-256:] if isinstance(item, dict)]
            for item in entries:
                if (item.get("path"), item.get("size"), item.get("mtime_ns")) == key and re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))):
                    with _MODEL_HASH_CACHE_LOCK:
                        _MODEL_HASH_CACHE[key] = item["sha256"]
                    logger.info("model hash cache hit=persistent")
                    return item["sha256"]
        except (OSError, ValueError, TypeError):
            pass
    reader = hash_reader or _sha256_file
    logger.info("model hash cache hit=none")
    try:
        value = reader(path)
    except TypeError:
        # A tiny test seam may accept an open stream rather than a path.
        with path.open("rb") as handle:
            value = reader(handle)
    if inspect.isawaitable(value):
        raise TypeError("model hash reader must be synchronous")
    digest = str(value).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("model hash reader returned an invalid digest")
    # Detect a replacement while the full-byte read was in flight.  Never
    # cache a digest whose stat no longer describes the bytes read.
    after = path.stat()
    after_key = (_canonical_path(path), int(after.st_size), int(after.st_mtime_ns))
    if after_key != key:
        raise OSError("model changed during hash")
    with _MODEL_HASH_CACHE_LOCK:
        _MODEL_HASH_CACHE[key] = digest
    if cache_path is not None:
        entries = [item for item in entries if item.get("path") != key[0]]
        entries.append({"path": key[0], "size": key[1], "mtime_ns": key[2], "sha256": digest})
        temp_name = None
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=cache_path.parent, delete=False) as handle:
                temp_name = handle.name
                json.dump(entries[-256:], handle)
            os.replace(temp_name, cache_path)
        except OSError:
            pass
        finally:
            if temp_name:
                with contextlib.suppress(OSError):
                    Path(temp_name).unlink()
    return digest


class _BoundedLog:
    def __init__(self, maximum: int, replacements: Sequence[tuple[str, str]]) -> None:
        self.maximum = maximum
        self.replacements = tuple(replacements)
        self._data = bytearray()

    def append(self, value: str | bytes | bytearray) -> None:
        if isinstance(value, (bytes, bytearray)):
            text = bytes(value).decode("utf-8", errors="replace")
        else:
            text = value
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        for source, replacement in self.replacements:
            if source:
                text = text.replace(source, replacement)
        # A child can print a path that is not the configured model path
        # (for example a loader diagnostic or a failed alternate probe).
        # Never expose arbitrary absolute directories in the bounded log;
        # retain only the final filename for useful diagnostics.
        text = re.sub(r"(?i)(?:[A-Z]:[\\/])(?:[^\s,;\\/]+[\\/])+", "<path>/", text)
        text = re.sub(r"(?<!https:)(?<!http:)(?<![A-Za-z0-9])/(?:[^\s,;/]+/)+", "<path>/", text)
        text = re.sub(r"(?i)(api[_-]?key|token|password|secret)\s*[:=]\s*[^\s,;]+", r"\1=<redacted>", text)
        encoded = text.encode("utf-8", errors="replace")
        self._data.extend(encoded)
        if len(self._data) > self.maximum:
            del self._data[: len(self._data) - self.maximum]

    def text(self) -> str:
        return bytes(self._data).decode("utf-8", errors="replace")


class LocalLLMRuntimeManager:
    """Lazily spawn and own one llama-server child on the fixed loopback port."""

    def __init__(
        self,
        config: LocalLLMRuntimeConfig | None = None,
        *,
        process_factory: ProcessFactory | None = None,
        subprocess_factory: ProcessFactory | None = None,
        readiness_probe: Probe | None = None,
        health_probe: Probe | None = None,
        port_probe: Probe | None = None,
        unload_request: UnloadRequest | None = None,
        unload_hook: UnloadRequest | None = None,
        marker_path: Path | None = None,
        hash_reader: HashReader | None = None,
        hash_cache_path: Path | None = None,
        command_runner: CommandRunner | None = None,
        probe_runner: CommandRunner | None = None,
        profile_configs: Mapping[str, LocalLLMRuntimeConfig] | None = None,
    ) -> None:
        if process_factory is not None and subprocess_factory is not None:
            raise TypeError("provide only one process factory")
        if readiness_probe is not None and health_probe is not None:
            raise TypeError("provide only one readiness probe")
        if unload_request is not None and unload_hook is not None:
            raise TypeError("provide only one unload hook")
        self.config = config or LocalLLMRuntimeConfig.from_env()
        self._custom_process_factory = process_factory is not None or subprocess_factory is not None
        self._process_factory = process_factory or subprocess_factory or asyncio.create_subprocess_exec
        if command_runner is not None and probe_runner is not None:
            raise TypeError("provide only one command runner")
        self._hash_reader = hash_reader
        self._hash_cache_path = (Path(hash_cache_path) if hash_cache_path is not None else
            None if hash_reader is not None or self._custom_process_factory else
            _repo_root() / "runtime/generation-studio/runtime/local-llm-model-hash-cache.json")
        self._command_runner = command_runner or probe_runner
        self._version_probe_cache: str | None = None
        self._readiness_probe = readiness_probe or health_probe
        self._port_probe = port_probe
        self._unload_request = unload_request or unload_hook
        self._marker_path_override = _coerce_path(marker_path) if marker_path is not None else None
        self._profile_configs: dict[str, LocalLLMRuntimeConfig] = {}
        for profile_id, profile_config in (profile_configs or {}).items():
            if not isinstance(profile_id, str) or not isinstance(profile_config, LocalLLMRuntimeConfig):
                raise ValueError("local LLM profile configs are invalid")
            canonical_profile = get_local_llm_profile(profile_id)
            if profile_config.profile != canonical_profile:
                raise ValueError("local LLM profile config does not match its profile ID")
            self._profile_configs[profile_id] = profile_config
        self._profile_configs.setdefault(self.config.profile.id, self.config)
        self._process: _Process | None = None
        self._ready = False
        self._start_lock = asyncio.Lock()
        self._lease_condition = asyncio.Condition(self._start_lock)
        self._stream_tasks: set[asyncio.Task[Any]] = set()
        self._owned_identity: _ProcessIdentity | None = None
        # ``ensure_ready`` is the provider-facing acquire operation.  Keeping
        # a reference count lets overlapping local generations share one
        # server while guaranteeing the final release tears it down (and
        # therefore releases VRAM) instead of relying on /models/unload.
        self._active_requests = 0
        self._log = _BoundedLog(
            self.config.log_max_bytes,
            (
                (str(self.config.model_path), "<model>"),
                (str(self.config.model_root), "<model-root>"),
                (str(self.config.binary_path), "<binary>"),
            ),
        )

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        repo_root: Path | None = None,
        **kwargs: Any,
    ) -> "LocalLLMRuntimeManager":
        return cls(LocalLLMRuntimeConfig.from_env(environ, repo_root=repo_root), **kwargs)

    @property
    def process(self) -> _Process | None:
        return self._process

    @property
    def command(self) -> tuple[str, ...]:
        return self.config.command()

    @property
    def sanitized_log(self) -> str:
        return self._log.text()

    @property
    def log(self) -> str:
        return self.sanitized_log

    @property
    def is_running(self) -> bool:
        process = self._process
        return process is not None and getattr(process, "returncode", None) is None

    @property
    def marker_path(self) -> Path:
        """The repo-local crash/restart identity marker."""

        return self._marker_path_override or (_repo_root() / LOCAL_LLM_MARKER_RELATIVE)

    @property
    def profile(self) -> LocalLLMProfile:
        """The profile currently bound to this shared runtime manager."""

        return self.config.profile

    def profile_config(self, profile: LocalLLMProfile | str) -> LocalLLMRuntimeConfig:
        """Resolve a worker-owned config for one catalog profile."""

        selected = get_local_llm_profile(profile) if isinstance(profile, str) else profile
        try:
            canonical = get_local_llm_profile(selected.id)
        except (AttributeError, KeyError):
            raise ValueError("unknown local LLM profile") from None
        if canonical != selected:
            raise ValueError("local LLM profile is not server-owned")
        configured = self._profile_configs.get(canonical.id)
        if configured is not None:
            return configured
        configured = self.config.for_profile(canonical)
        self._profile_configs[canonical.id] = configured
        return configured

    def _marker_payload(self, identity: _ProcessIdentity) -> dict[str, Any]:
        command = self.config.command()
        return {
            "schema": 1,
            "pid": identity.pid,
            "create_time": identity.create_time,
            "executable": _canonical_path(identity.executable),
            "command": list(command),
            "model_path": _canonical_path(self.config.model_path),
            "mmproj_path": (
                _canonical_path(self.config.mmproj_path)
                if self.config.mmproj_path is not None
                else None
            ),
            "model_id": self.config.model_id,
            "host": LOCAL_LLM_HOST,
            "port": LOCAL_LLM_PORT,
        }

    def _write_marker(self, identity: _ProcessIdentity) -> None:
        path = self.marker_path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self._marker_payload(identity)
        # Write and replace in the same directory so a crash cannot leave a
        # partially written JSON document for the next worker startup.
        fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
                json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(temporary)

    def _read_marker(self) -> Mapping[str, Any] | None:
        try:
            value = json.loads(self.marker_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, UnicodeError, json.JSONDecodeError):
            return None
        return value if isinstance(value, Mapping) and value.get("schema") == 1 else None

    def _remove_marker(self, expected: Mapping[str, Any] | None = None) -> None:
        path = self.marker_path
        if expected is not None:
            current = self._read_marker()
            if current is None or dict(current) != dict(expected):
                return
        with contextlib.suppress(FileNotFoundError, OSError):
            path.unlink()

    def _process_identity_for_child(self, process: _Process) -> _ProcessIdentity | None:
        pid = getattr(process, "pid", None)
        if not isinstance(pid, int) or pid <= 0:
            return None
        return _read_process_identity(pid)

    async def _terminate_exact_marker_process(self, marker: Mapping[str, Any], observed: _ProcessIdentity) -> bool:
        """Terminate only the process whose full marker identity still matches."""

        pid = observed.pid

        def terminate() -> bool:
            current = _read_process_identity(pid)
            if current is None or not _identity_matches(marker, current, self.config.command()):
                return False
            try:
                import psutil  # type: ignore[import-not-found]

                process = psutil.Process(pid)
                process.terminate()
                try:
                    process.wait(timeout=self.config.graceful_shutdown_seconds)
                except psutil.TimeoutExpired:
                    current = _read_process_identity(pid)
                    if current is not None and _identity_matches(marker, current, self.config.command()):
                        process.kill()
                        process.wait(timeout=self.config.graceful_shutdown_seconds)
                return True
            except ImportError:
                # POSIX fallback.  ``os.kill`` on Windows is still scoped to
                # the PID after the creation-time/exe/cmdline revalidation.
                if os.name == "nt":
                    import ctypes
                    from ctypes import wintypes

                    PROCESS_TERMINATE = 0x0001
                    SYNCHRONIZE = 0x00100000
                    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                    OpenProcess = kernel32.OpenProcess
                    OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
                    OpenProcess.restype = wintypes.HANDLE
                    TerminateProcess = kernel32.TerminateProcess
                    TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
                    TerminateProcess.restype = wintypes.BOOL
                    WaitForSingleObject = kernel32.WaitForSingleObject
                    WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
                    WaitForSingleObject.restype = wintypes.DWORD
                    CloseHandle = kernel32.CloseHandle
                    handle = OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, False, pid)
                    if not handle:
                        return False
                    try:
                        if not TerminateProcess(handle, 1):
                            return False
                        WaitForSingleObject(handle, int(self.config.graceful_shutdown_seconds * 1000))
                        return True
                    finally:
                        CloseHandle(handle)
                os.kill(pid, signal.SIGTERM)
                return True
            except (OSError, ProcessLookupError):
                return False

        return await asyncio.to_thread(terminate)

    async def _cleanup_marker_before_spawn(self) -> None:
        marker = self._read_marker()
        if marker is None:
            # A malformed/stale file cannot authorize a signal.  It is safe to
            # discard the marker itself; no process is ever touched here.
            with contextlib.suppress(FileNotFoundError, OSError):
                self.marker_path.unlink()
            return
        try:
            pid = int(marker["pid"])
        except (KeyError, TypeError, ValueError):
            # A malformed marker can never authorize a signal.  If another
            # process currently owns the fixed port, preserve fail-closed
            # behavior; otherwise remove only the marker and proceed.
            if await self._port_is_in_use():
                raise LocalLLMRuntimePortInUse("local LLM marker is invalid while the fixed port is occupied")
            self._remove_marker(marker)
            return
        observed = _read_process_identity(pid)
        if observed is None:
            # Dead/permission-denied PID: never guess or signal.  A bound port
            # still indicates a live/foreign listener and must fail closed;
            # an unbound port permits stale-marker cleanup and restart.
            if await self._port_is_in_use():
                raise LocalLLMRuntimePortInUse("local LLM marker PID is unavailable while the fixed port is occupied")
            self._remove_marker(marker)
            return
        if not _identity_matches(marker, observed, self.config.command()):
            # A PID-reuse/foreign marker is never signalled.  If the fixed port
            # is unbound this is merely stale metadata; when occupied, fail
            # closed rather than risk killing the listener.
            if await self._port_is_in_use():
                raise LocalLLMRuntimePortInUse("local LLM marker belongs to another process")
            self._remove_marker(marker)
            return
        await self._terminate_exact_marker_process(marker, observed)
        # Remove only the exact marker we just validated.  If another process
        # raced to replace it, leave that marker untouched.
        self._remove_marker(marker)

    @staticmethod
    def _probe_text(value: Any) -> str:
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return str(value or "")

    async def _run_bounded_command(self, *args: str) -> tuple[str, str, int]:
        """Run one fixed binary probe with a minimal environment and bounds."""

        command = (str(self.config.binary_path), *args)
        runner = self._command_runner
        if runner is not None:
            # Keep the seam permissive for small fakes used by unit tests.
            try:
                result = runner(command, env=_child_environment(self.config.binary_path), timeout=LOCAL_LLM_PROBE_TIMEOUT_SECONDS)
            except TypeError:
                try:
                    result = runner(*command, env=_child_environment(self.config.binary_path), timeout=LOCAL_LLM_PROBE_TIMEOUT_SECONDS)
                except TypeError:
                    result = runner(command)
            if inspect.isawaitable(result):
                result = await asyncio.wait_for(result, timeout=LOCAL_LLM_PROBE_TIMEOUT_SECONDS)
            if isinstance(result, Mapping):
                stdout = result.get("stdout", "")
                stderr = result.get("stderr", "")
                code = result.get("returncode", result.get("code", 0))
            elif isinstance(result, (tuple, list)):
                stdout = result[0] if result else ""
                stderr = result[1] if len(result) > 1 else ""
                code = result[2] if len(result) > 2 else 0
            else:
                stdout, stderr, code = result, "", 0
            return self._probe_text(stdout)[:65_536], self._probe_text(stderr)[:65_536], int(code or 0)

        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=_child_environment(self.config.binary_path),
        )
        try:
            stdout_raw, stderr_raw = await asyncio.wait_for(process.communicate(), timeout=LOCAL_LLM_PROBE_TIMEOUT_SECONDS)
        except (asyncio.TimeoutError, OSError):
            with contextlib.suppress(Exception):
                process.kill()
            with contextlib.suppress(Exception):
                await process.wait()
            raise LocalLLMRuntimeUnavailable("local LLM runtime probe timed out")
        return self._probe_text(stdout_raw)[:65_536], self._probe_text(stderr_raw)[:65_536], int(process.returncode or 0)

    async def _verify_runtime_binary_assets(self) -> None:
        # The profile owns optional verification metadata.  The initial
        # profile intentionally has none, so an arbitrary binary is never
        # promoted to ``verified`` by this check; existence and build probes
        # remain the availability gates.
        if not self.config.binary_path.is_file():
            raise LocalLLMRuntimeUnavailable("local LLM server binary is unavailable")

    def _legacy_test_fixture(self) -> bool:
        """Compatibility seam for pre-acceptance lifecycle unit fakes.

        Production always uses the strict path.  Lifecycle unit tests inject
        tiny temporary files and a process factory; those fakes intentionally
        have no host metadata and cannot represent an accepted runtime.
        """

        if not self._custom_process_factory:
            return False
        # Multimodal profiles must always pass their projector/hash/build
        # gates even when a test injects a tiny fake child process.  The
        # legacy shortcut exists only for the pre-acceptance text fixtures.
        if self.config.mmproj_path is not None:
            return False
        binary = self.config.binary_path
        model = _coerce_path(self.config.model_path)
        return (
            binary.is_file()
            and model.is_file()
            and binary.stat().st_size < 1_000_000
            and model.stat().st_size < 1_000_000
        )

    async def _preflight_before_spawn(self) -> None:
        if self._legacy_test_fixture():
            return
        status = LocalLLMAcceptanceStatus.inspect(self.config)
        if not status.configured:
            raise LocalLLMRuntimeUnavailable("local LLM acceptance is unavailable")
        verification = getattr(self.config.profile, "verification", {})
        expected_hashes: list[tuple[str, Path | None, object]] = []
        if isinstance(verification, Mapping):
            expected_hashes.append(("model", _coerce_path(self.config.model_path), verification.get("sha256")))
            if self.config.mmproj_path is not None:
                expected_hashes.append(("projector", _coerce_path(self.config.mmproj_path), verification.get("mmproj_sha256")))
        for artifact_name, artifact_path, expected_hash in expected_hashes:
            if not expected_hash:
                continue
            if artifact_path is None:
                raise LocalLLMRuntimeUnavailable(f"local LLM {artifact_name} verification failed")
            try:
                hash_started = time.monotonic()
                logger.info("preflight hash started profile=%s artifact=%s", self.config.profile.id, artifact_name)
                digest = await asyncio.to_thread(
                    _cached_model_sha256,
                    artifact_path,
                    hash_reader=self._hash_reader,
                    cache_path=self._hash_cache_path,
                )
                logger.info("preflight hash finished profile=%s artifact=%s elapsed=%.2fs", self.config.profile.id, artifact_name, time.monotonic() - hash_started)
            except (OSError, ValueError, TypeError):
                raise LocalLLMRuntimeUnavailable(f"local LLM {artifact_name} verification failed") from None
            if digest != str(expected_hash).lower():
                raise LocalLLMRuntimeUnavailable(f"local LLM {artifact_name} verification failed")
        await self._verify_runtime_binary_assets()

        if self._version_probe_cache is None:
            stdout, stderr, code = await self._run_bounded_command("--version")
            accepted_version = next(
                (
                    stream
                    for stream in (stdout, stderr)
                    if _version_is_accepted(stream, self.config.profile.minimum_llama_cpp_build)
                ),
                None,
            )
            if code != 0 or accepted_version is None:
                raise LocalLLMRuntimeUnavailable("local LLM binary version is unavailable")
            # Cache only the accepted, already-bounded stream; never expose
            # either raw probe.
            self._version_probe_cache = accepted_version
        # Free VRAM is intentionally not cached: another ComfyUI workload may
        # consume memory between leases.  The manager lifetime cache applies
        # only to the immutable version probe above.
        stdout, stderr, code = await self._run_bounded_command("--list-devices")
        if code != 0 or not any(_devices_are_accepted(stream) for stream in (stdout, stderr)):
            raise LocalLLMRuntimeUnavailable("local LLM CUDA device is unavailable")

    async def _ensure_started_locked(self) -> str:
        """Start once, wait for bounded readiness, and return the base URL."""

        if self._process is not None and self._ready and self._alive(self._process):
            return self.config.base_url
        if self._process is not None:
            await self._stop_owned_process(self._process)
            self._process = None
            self._ready = False
            self._owned_identity = None
        await self._cleanup_marker_before_spawn()
        if await self._port_is_in_use():
            raise LocalLLMRuntimePortInUse("local LLM loopback port is already in use")
        if not self.config.binary_path.is_file():
            raise LocalLLMRuntimeUnavailable("local LLM server binary is unavailable")
        if not self.config.model_path.is_file():
            raise LocalLLMRuntimeUnavailable("local LLM model is unavailable")
        started = time.monotonic()
        logger.info("preflight started profile=%s", self.config.profile.id)
        try:
            await self._preflight_before_spawn()
        except Exception as exc:
            logger.warning("preflight failed profile=%s error=%s elapsed=%.2fs", self.config.profile.id, type(exc).__name__, time.monotonic() - started)
            raise
        logger.info("preflight finished profile=%s elapsed=%.2fs", self.config.profile.id, time.monotonic() - started)
        try:
            process = await self._spawn()
        except (FileNotFoundError, OSError) as exc:
            raise LocalLLMRuntimeUnavailable("local LLM server could not be started") from exc
        self._process = process
        logger.info("spawn profile=%s pid=%s", self.config.profile.id, getattr(process, "pid", None))
        self._ready = False
        identity = self._process_identity_for_child(process)
        if getattr(process, "pid", None) is not None and identity is None:
            await self._stop_owned_process(process)
            self._process = None
            raise LocalLLMRuntimeUnavailable("local LLM process identity could not be verified")
        if identity is not None:
            try:
                self._write_marker(identity)
            except (OSError, ValueError, TypeError) as exc:
                await self._stop_owned_process(process)
                self._process = None
                raise LocalLLMRuntimeUnavailable("local LLM runtime identity marker could not be written") from exc
            self._owned_identity = identity
        self._start_stream_readers(process)
        try:
            await self._wait_ready(process)
        except asyncio.CancelledError:
            await self._stop_owned_process(process)
            if identity is not None:
                self._remove_marker(self._marker_payload(identity))
            self._process = None
            self._owned_identity = None
            raise
        except Exception as exc:
            await self._stop_owned_process(process)
            logger.warning("readiness failed profile=%s error=%s elapsed=%.2fs log_tail=%s", self.config.profile.id, type(exc).__name__, time.monotonic() - started, "\n".join(self._log.text().splitlines()[-20:]))
            if identity is not None:
                self._remove_marker(self._marker_payload(identity))
            self._process = None
            self._ready = False
            self._owned_identity = None
            raise
        self._ready = True
        logger.info("ready profile=%s elapsed=%.2fs", self.config.profile.id, time.monotonic() - started)
        return self.config.base_url

    async def _stop_for_profile_switch_locked(self) -> None:
        """Stop the owned child while the manager lock is held.

        ``release`` normally reaches this lifecycle through a request lease.
        Profile switching has no lease to decrement, but it must use the same
        unload/identity/marker cleanup rules before changing ``self.config``.
        The current config is intentionally retained until every cleanup step
        has completed because marker payloads and the unload alias belong to
        the old process.
        """

        process = self._process
        if process is None:
            self._ready = False
            self._owned_identity = None
            return
        cancellation: asyncio.CancelledError | None = None
        try:
            if self._ready and self._alive(process):
                if self._unload_request is not None:
                    result = self._call_unload_hook()
                    if inspect.isawaitable(result):
                        await result
                else:
                    await self._default_unload_request()
        except asyncio.CancelledError as exc:
            cancellation = exc
        except Exception:
            # Unload is a best-effort optimization.  Process teardown below is
            # authoritative and must run even when the HTTP hook fails.
            pass
        self._process = None
        self._ready = False
        identity = self._owned_identity
        self._owned_identity = None
        cleanup = asyncio.create_task(self._stop_owned_process(process))
        cleanup_error: BaseException | None = None
        while not cleanup.done():
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError as exc:
                cancellation = cancellation or exc
                continue
            except BaseException as exc:
                cleanup_error = exc
                break
        if cleanup_error is None:
            with contextlib.suppress(BaseException):
                await asyncio.shield(cleanup)
        if identity is not None:
            self._remove_marker(self._marker_payload(identity))
        if cancellation is not None:
            raise cancellation
        if cleanup_error is not None:
            raise cleanup_error

    async def _switch_profile_locked(self, profile: LocalLLMProfile | str | None) -> None:
        """Bind one profile before a start, rejecting unsafe live switches."""

        if profile is None:
            return
        selected = get_local_llm_profile(profile) if isinstance(profile, str) else profile
        target = self.profile_config(selected)
        if target.profile == self.config.profile:
            return
        if self._active_requests > 0:
            raise LocalLLMRuntimeBusy("local LLM runtime has active leases for another model")
        logger.info("profile switch from=%s to=%s", self.config.profile.id, target.profile.id)
        await self._stop_for_profile_switch_locked()
        self.config = target
        # Build acceptance is profile-dependent.  A normal Qwen probe must not
        # authorize the Heretic profile, even when the same binary is reused.
        self._version_probe_cache = None
        self._log = _BoundedLog(
            self.config.log_max_bytes,
            (
                (str(self.config.model_path), "<model>"),
                (str(self.config.model_root), "<model-root>"),
                (str(self.config.binary_path), "<binary>"),
            ),
        )

    async def switch_profile(self, profile: LocalLLMProfile | str) -> LocalLLMRuntimeConfig:
        """Switch a shared manager to a server-owned profile without worker restart.

        The manager must be idle.  The next ``ensure_ready(profile)`` starts
        the selected model lazily; no model download or fallback is attempted.
        """

        async with self._start_lock:
            await self._switch_profile_locked(profile)
            return self.config

    async def ensure_started(self, profile: LocalLLMProfile | str | None = None) -> str:
        async with self._lease_condition:
            await self._wait_for_profile_locked(profile)
            await self._switch_profile_locked(profile)
            return await self._ensure_started_locked()

    async def ensure_ready(self, profile: LocalLLMProfile | str | None = None) -> str:
        # Provider-facing acquire.  The paired ``release`` decrements the
        # count and stops the child when this is the final in-flight request.
        async with self._lease_condition:
            await self._wait_for_profile_locked(profile)
            await self._switch_profile_locked(profile)
            endpoint = await self._ensure_started_locked()
            self._active_requests += 1
            return endpoint

    async def _wait_for_profile_locked(self, profile: LocalLLMProfile | str | None) -> None:
        if profile is None:
            return
        selected = get_local_llm_profile(profile) if isinstance(profile, str) else profile
        while self._active_requests and self.config.profile != selected:
            await self._lease_condition.wait()

    async def release(self) -> None:
        """Release one provider lease and stop the child after the final one.

        llama.cpp b10405 documents ``POST /models/unload`` with a JSON
        ``{"model": "<alias>"}`` payload.  It is attempted as a best-effort
        fast path, but the final release always terminates the server child so
        VRAM is deterministically returned and no orphan keeps :8091 occupied.
        Overlapping provider calls hold independent leases; only the final
        release tears down the owned process.
        """

        async with self._lease_condition:
            if self._active_requests > 0:
                self._active_requests -= 1
            logger.info("release profile=%s active=%d", self.config.profile.id, self._active_requests)
            if self._active_requests == 0:
                self._lease_condition.notify_all()
            # Direct callers of ensure_started do not hold a lease.  Their
            # release still means "stop this owned runtime" for compatibility.
            if self._active_requests > 0:
                return
            process = self._process
            if process is None:
                return
            cancellation: asyncio.CancelledError | None = None
            try:
                if self._ready and self._alive(process):
                    if self._unload_request is not None:
                        result = self._call_unload_hook()
                        if inspect.isawaitable(result):
                            await result
                    else:
                        await self._default_unload_request()
            except asyncio.CancelledError as exc:
                # Cancellation during the optional unload request must not
                # bypass the authoritative process teardown below.  Keep the
                # exception and re-raise it only after the child/marker are
                # definitely cleaned up.
                cancellation = exc
            except Exception:
                # Unload is deliberately best-effort.  Regardless of its
                # result, process teardown below is the authoritative VRAM
                # release and never leaks HTTP body/hook details.
                pass
            self._process = None
            self._ready = False
            identity = self._owned_identity
            self._owned_identity = None
            cleanup = asyncio.create_task(self._stop_owned_process(process))
            cleanup_error: BaseException | None = None
            while not cleanup.done():
                try:
                    await asyncio.shield(cleanup)
                except asyncio.CancelledError as exc:
                    # A second cancellation can arrive while teardown is in
                    # flight.  Continue shielding the child cleanup task and
                    # preserve the first cancellation for propagation.
                    cancellation = cancellation or exc
                    continue
                except BaseException as exc:
                    cleanup_error = exc
                    break
            if cleanup_error is None:
                with contextlib.suppress(BaseException):
                    await asyncio.shield(cleanup)
            if identity is not None:
                self._remove_marker(self._marker_payload(identity))
            if cancellation is not None:
                raise cancellation
            if cleanup_error is not None:
                raise cleanup_error

    def _call_unload_hook(self) -> Any:
        assert self._unload_request is not None
        try:
            return self._unload_request(self.config.base_url, self.config.model_id)
        except TypeError:
            try:
                return self._unload_request(self.config.model_id)
            except TypeError:
                return self._unload_request()

    async def release_request(self) -> None:
        await self.release()

    async def aclose(self) -> None:
        """Gracefully stop the child owned by this manager, then kill if needed."""

        async with self._start_lock:
            process = self._process
            self._process = None
            self._ready = False
            self._active_requests = 0
            if process is not None:
                await self._stop_owned_process(process)
            if self._owned_identity is not None:
                self._remove_marker(self._marker_payload(self._owned_identity))
            self._owned_identity = None
            tasks = tuple(self._stream_tasks)
            self._stream_tasks.clear()
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

    async def close(self) -> None:
        await self.aclose()

    async def _spawn(self) -> _Process:
        command = self.config.command()
        kwargs = {
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "env": _child_environment(self.config.binary_path),
        }
        try:
            result = self._process_factory(*command, **kwargs)
        except TypeError:
            # Keep the seam friendly to tiny fakes that accept one command
            # sequence rather than mirroring ``create_subprocess_exec``.
            try:
                result = self._process_factory(command, **kwargs)
            except TypeError:
                result = self._process_factory(command)
        return await result if inspect.isawaitable(result) else result

    async def _wait_ready(self, process: _Process) -> None:
        deadline = asyncio.get_running_loop().time() + self.config.startup_timeout_seconds
        while True:
            if not self._alive(process):
                raise LocalLLMRuntimeUnavailable("local LLM server exited before readiness")
            try:
                if await self._probe_ready():
                    return
            except asyncio.CancelledError:
                raise
            except Exception:
                # Probe errors are intentionally not copied to public errors or
                # logs; readiness is retried until the bounded deadline.
                pass
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                raise LocalLLMRuntimeUnavailable("local LLM server readiness timed out")
            await asyncio.sleep(min(self.config.readiness_poll_seconds, remaining))

    async def _probe_ready(self) -> bool:
        if self._readiness_probe is not None:
            return bool(await self._call_probe(self._readiness_probe, self.config.base_url))
        return await self._default_readiness_probe()

    async def _port_is_in_use(self) -> bool:
        if self._port_probe is not None:
            return bool(await self._call_probe(self._port_probe, self.config.host, self.config.port))
        return await self._default_port_probe()

    @staticmethod
    async def _call_probe(probe: Probe, *args: Any) -> Any:
        try:
            result = probe(*args)
        except TypeError:
            # A zero-argument fake probe is convenient in unit tests.
            result = probe()
        return await result if inspect.isawaitable(result) else result

    async def _default_port_probe(self) -> bool:
        try:
            reader, writer = await asyncio.wait_for(asyncio.open_connection(self.config.host, self.config.port), timeout=0.25)
        except (OSError, asyncio.TimeoutError):
            return False
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()
        del reader
        return True

    async def _default_readiness_probe(self) -> bool:
        # httpx is already a project dependency.  ``trust_env=False`` prevents
        # proxy variables from turning a loopback health check into egress.
        import httpx

        timeout = min(2.0, max(0.1, self.config.readiness_poll_seconds * 4))
        health_url = f"http://{LOCAL_LLM_HOST}:{LOCAL_LLM_PORT}/health"
        models_url = self.config.base_url + "/models"
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False) as client:
            response = await client.get(health_url)
            if response.status_code == 200:
                return True
            if response.status_code != 404:
                return False
            response = await client.get(models_url)
            return response.status_code == 200

    async def _default_unload_request(self) -> bool:
        import httpx

        unload_url = f"http://{LOCAL_LLM_HOST}:{LOCAL_LLM_PORT}/models/unload"
        async with httpx.AsyncClient(
            timeout=self.config.unload_timeout_seconds,
            follow_redirects=False,
            trust_env=False,
        ) as client:
            response = await client.post(unload_url, json={"model": self.config.model_id})
            if response.status_code != 200:
                return False
            try:
                payload = response.json()
            except Exception:
                return False
            return isinstance(payload, Mapping) and payload.get("success") is True

    @staticmethod
    def _alive(process: _Process) -> bool:
        return getattr(process, "returncode", None) is None

    def _start_stream_readers(self, process: _Process) -> None:
        for stream in (getattr(process, "stdout", None), getattr(process, "stderr", None)):
            if stream is None or not hasattr(stream, "read"):
                continue
            task = asyncio.create_task(self._read_stream(stream))
            self._stream_tasks.add(task)
            task.add_done_callback(self._stream_tasks.discard)

    async def _read_stream(self, stream: Any) -> None:
        try:
            while True:
                chunk = await stream.read(4096)
                if not chunk:
                    return
                self._log.append(chunk)
        except asyncio.CancelledError:
            raise
        except Exception:
            return

    async def _stop_owned_process(self, process: _Process) -> None:
        logger.info("stop profile=%s pid=%s", self.config.profile.id, getattr(process, "pid", None))
        if self._alive(process):
            try:
                result = process.terminate()
                if inspect.isawaitable(result):
                    await result
            except (OSError, ProcessLookupError):
                pass
            try:
                await asyncio.wait_for(process.wait(), timeout=self.config.graceful_shutdown_seconds)
            except (asyncio.TimeoutError, OSError, ProcessLookupError):
                try:
                    result = process.kill()
                    if inspect.isawaitable(result):
                        await result
                except (OSError, ProcessLookupError):
                    pass
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(process.wait(), timeout=self.config.graceful_shutdown_seconds)
__all__ = [
    "DARK_SCARLETT_STARTUP_TIMEOUT_FLOOR_SECONDS",
    "ENV_PREFIX",
    "LOCAL_LLM_BASE_URL",
    "LOCAL_LLM_BINARY_RELATIVE",
    "LOCAL_LLM_CHAT_TEMPLATE_KWARGS",
    "LOCAL_LLM_MARKER_RELATIVE",
    "LOCAL_LLM_HOST",
    "LOCAL_LLM_PORT",
    "LOCAL_LLM_REASONING_BUDGET",
    "LocalLLMAcceptanceStatus",
    "LocalLLMRuntimeConfig",
    "LocalLLMRuntimeBusy",
    "LocalLLMRuntimeError",
    "LocalLLMRuntimeManager",
    "LocalLLMRuntimePortInUse",
    "LocalLLMRuntimeUnavailable",
]
