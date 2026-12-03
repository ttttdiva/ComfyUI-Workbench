"""Thin subprocess adapter for the Manual Image Censor (71) engine.

Detector ownership stays in 71. This module only resolves the engine root,
invokes ``python -m censor.integrate`` over stdin/stdout JSON, and returns a
mask PNG or a coded failure. Absolute paths and stderr never leave this adapter.
"""

from __future__ import annotations

import atexit
import base64
import binascii
import hashlib
import json
import os
import re
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AUTO_CENSOR_TIMEOUT_SECONDS = 120
_ABS_DRIVE = re.compile(r"(?i)[a-z]:[\\/]")
_ABS_UNIX = re.compile(r"(^|[\s\"'=])/(?:Users|home|tmp|var|opt|mnt|media|Volumes|private)/")
_STACK_MARKERS = ("Traceback (most recent call last)", 'File "', "File '/")
_CHILD_ENV_ALLOWLIST = (
    "PATH",
    "SYSTEMROOT",
    "WINDIR",
    "PATHEXT",
    "COMSPEC",
    "TEMP",
    "TMP",
    "APPDATA",
    "LOCALAPPDATA",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "PYTHONPATH",
    "PYTHONIOENCODING",
    "PYTHONUTF8",
    "CENSOR_MODEL_ROOT",
    "CUDA_VISIBLE_DEVICES",
    "NUMBER_OF_PROCESSORS",
)
_SENSITIVE_ENV_RE = re.compile(r"(TOKEN|SECRET|KEY|PASSWORD|API)", re.IGNORECASE)


class AutoCensorError(Exception):
    """Coded failure from the auto-censor adapter or engine contract."""

    def __init__(self, code: str, message: str = "auto censor failed") -> None:
        self.code = str(code or "engine_error")
        self.message = _sanitize_text(message) or "auto censor failed"
        super().__init__(self.message)


@dataclass(frozen=True)
class AutoCensorPreset:
    id: str
    name: str
    schema_version: int
    available: bool = True
    reason: str = "ok"


@dataclass(frozen=True)
class AutoCensorStatus:
    available: bool
    reason: str
    presets: tuple[AutoCensorPreset, ...]


def _workbench_root() -> Path:
    # packages/generation_studio/auto_censor.py → packages → repo root
    return Path(__file__).resolve().parents[2]


def resolve_engine_root() -> Path | None:
    configured = (os.environ.get("CENSOR_ENGINE_ROOT") or "").strip()
    if configured:
        return Path(configured)
    candidate = _workbench_root().parent / "71_ManualImageCensor"
    return candidate


def _python_executable(root: Path) -> Path | None:
    windows = root / "venv" / "Scripts" / "python.exe"
    if windows.is_file():
        return windows
    posix = root / "venv" / "bin" / "python"
    if posix.is_file():
        return posix
    return None


def _engine_launch() -> tuple[Path, Path] | None:
    root = resolve_engine_root()
    if root is None:
        return None
    if not (root / "src" / "censor" / "integrate.py").is_file():
        return None
    python = _python_executable(root)
    if python is None:
        return None
    return root, python


def _looks_like_abs_path(text: str) -> bool:
    cleaned = text.replace("\\", "/")
    return (
        bool(_ABS_DRIVE.search(cleaned))
        or (cleaned.startswith("/") and len(cleaned) > 1)
        or bool(_ABS_UNIX.search(cleaned))
    )


def _sanitize_text(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    if any(marker in text for marker in _STACK_MARKERS):
        return "engine_error"
    if _looks_like_abs_path(text):
        return "engine_error"
    return text[:240]


def _sanitize_json(value: Any, *, key: str | None = None) -> Any:
    if isinstance(value, dict):
        return {str(item_key): _sanitize_json(item, key=str(item_key)) for item_key, item in value.items()}
    if isinstance(value, list):
        return [_sanitize_json(item) for item in value]
    if isinstance(value, str):
        # The mask is payload, not a message. Truncating it cuts the PNG off.
        if key == "mask_png_base64":
            return value
        return _sanitize_text(value)
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return None


def _child_environ() -> dict[str, str]:
    env: dict[str, str] = {}
    for key in _CHILD_ENV_ALLOWLIST:
        if _SENSITIVE_ENV_RE.search(key):
            continue
        value = os.environ.get(key)
        if value is not None and value != "":
            env[key] = value
    env["PYTHONPATH"] = "src"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    return env


def _readline_with_timeout(stream: Any, timeout: float) -> bytes:
    box: list[bytes] = []
    error: list[BaseException] = []

    def _read() -> None:
        try:
            box.append(stream.readline())
        except OSError as exc:
            error.append(exc)

    worker = threading.Thread(target=_read, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise subprocess.TimeoutExpired(cmd="censor.integrate", timeout=timeout)
    if error:
        raise error[0]
    return box[0] if box else b""


class _IntegrateClient:
    """One long-lived ``python -m censor.integrate`` child; requests are serialized."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._root: Path | None = None
        self._python: Path | None = None

    def close(self) -> None:
        with self._lock:
            self._terminate()

    def request(self, payload: dict[str, Any], *, timeout: float = AUTO_CENSOR_TIMEOUT_SECONDS) -> dict[str, Any]:
        with self._lock:
            return self._request_locked(payload, timeout=timeout)

    def _terminate(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.poll() is None:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass

    def _ensure_process(self) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._terminate()
        launch = _engine_launch()
        if launch is None:
            raise AutoCensorError("engine_unavailable", "Manual Image Censor engine is unavailable")
        root, python = launch
        try:
            proc = subprocess.Popen(
                [str(python), "-m", "censor.integrate"],
                cwd=str(root),
                env=_child_environ(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            raise AutoCensorError("engine_unavailable", "Manual Image Censor engine is unavailable") from exc
        self._proc = proc
        self._root = root
        self._python = python
        return proc

    def _request_locked(self, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        proc = self._ensure_process()
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            assert proc.stdin is not None
            assert proc.stdout is not None
            proc.stdin.write(line.encode("utf-8"))
            proc.stdin.flush()
            raw = _readline_with_timeout(proc.stdout, timeout)
        except subprocess.TimeoutExpired as exc:
            self._terminate()
            raise AutoCensorError("engine_error", "auto censor timed out") from exc
        except OSError as exc:
            self._terminate()
            raise AutoCensorError("engine_unavailable", "Manual Image Censor engine is unavailable") from exc

        if proc.poll() is not None:
            self._proc = None

        if not raw.strip():
            raise AutoCensorError("engine_error", "auto censor returned an empty response")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AutoCensorError("engine_error", "auto censor returned invalid JSON") from exc
        if not isinstance(parsed, dict):
            raise AutoCensorError("engine_error", "auto censor returned invalid JSON")
        return _sanitize_json(parsed)


_client: _IntegrateClient | None = None


def _integrate_client() -> _IntegrateClient:
    global _client
    if _client is None:
        _client = _IntegrateClient()
    return _client


def _shutdown_integrate_client() -> None:
    global _client
    if _client is not None:
        _client.close()
        _client = None


atexit.register(_shutdown_integrate_client)


def _run_engine(payload: dict[str, Any], *, timeout: float = AUTO_CENSOR_TIMEOUT_SECONDS) -> dict[str, Any]:
    if _engine_launch() is None:
        raise AutoCensorError("engine_unavailable", "Manual Image Censor engine is unavailable")
    return _integrate_client().request(payload, timeout=timeout)


def _preset_from_item(item: Any, *, top_available: bool) -> AutoCensorPreset | None:
    if not isinstance(item, dict):
        return None
    preset_id = item.get("id")
    name = item.get("name")
    schema_version = item.get("schema_version", 1)
    if not isinstance(preset_id, str) or not preset_id.strip():
        return None
    if not isinstance(name, str) or not name.strip():
        return None
    try:
        version = int(schema_version)
    except (TypeError, ValueError):
        version = 1
    if "available" in item:
        available = item.get("available") is True
        raw_reason = item.get("reason")
        reason = _sanitize_text(raw_reason) if isinstance(raw_reason, str) else ("ok" if available else "engine_unavailable")
    else:
        available = top_available
        reason = "ok" if available else "engine_unavailable"
    if not reason:
        reason = "ok" if available else "engine_unavailable"
    return AutoCensorPreset(
        id=preset_id.strip()[:64],
        name=name.strip()[:120],
        schema_version=version,
        available=available,
        reason=reason,
    )


def engine_status() -> AutoCensorStatus:
    """Probe 71 via capabilities. Missing engine → available=false, never raises."""

    if _engine_launch() is None:
        return AutoCensorStatus(available=False, reason="engine_unavailable", presets=())
    try:
        payload = _run_engine({"schema_version": 1, "action": "capabilities"})
    except AutoCensorError as exc:
        return AutoCensorStatus(available=False, reason=exc.code or "engine_unavailable", presets=())

    if payload.get("ok") is not True:
        return AutoCensorStatus(available=False, reason="engine_unavailable", presets=())

    top_available = payload.get("available") is True
    presets: list[AutoCensorPreset] = []
    for item in payload.get("presets") or []:
        preset = _preset_from_item(item, top_available=top_available)
        if preset is not None:
            presets.append(preset)
    presets.sort(key=lambda item: item.id)

    usable = [preset for preset in presets if preset.available]
    if top_available and usable:
        return AutoCensorStatus(available=True, reason="ok", presets=tuple(presets))

    if presets and all(not preset.available for preset in presets):
        reason = presets[0].reason or "engine_unavailable"
        return AutoCensorStatus(available=False, reason=reason, presets=tuple(presets))

    return AutoCensorStatus(available=False, reason="engine_unavailable", presets=tuple(presets))


def detect_mask(image_bytes: bytes, preset_id: str = "default") -> bytes:
    """Return a same-size L-mode PNG mask. Raises AutoCensorError on failure."""

    if not isinstance(image_bytes, (bytes, bytearray)) or not image_bytes:
        raise AutoCensorError("engine_error", "image bytes are required")
    payload_bytes = bytes(image_bytes)
    digest = hashlib.sha256(payload_bytes).hexdigest()
    preset = (preset_id or "default").strip() or "default"
    response = _run_engine(
        {
            "schema_version": 1,
            "image_base64": base64.b64encode(payload_bytes).decode("ascii"),
            "image_sha256": digest,
            "preset_id": preset,
        }
    )
    if response.get("ok") is not True:
        error = response.get("error") if isinstance(response.get("error"), dict) else {}
        code = error.get("code") if isinstance(error.get("code"), str) else "engine_error"
        message = error.get("message") if isinstance(error.get("message"), str) else "auto censor failed"
        raise AutoCensorError(code, message)
    mask_b64 = response.get("mask_png_base64")
    if not isinstance(mask_b64, str) or not mask_b64:
        raise AutoCensorError("engine_error", "auto censor returned no mask")
    try:
        mask_bytes = base64.b64decode(mask_b64, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise AutoCensorError("engine_error", "auto censor returned an invalid mask") from exc
    if not mask_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        raise AutoCensorError("engine_error", "auto censor returned an invalid mask")
    return mask_bytes
