from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


pytestmark = pytest.mark.skipif(os.name != "nt", reason="the supervisor is a Windows PowerShell launcher")


def _powershell() -> str:
    return shutil.which("pwsh") or shutil.which("powershell") or "powershell.exe"


def _ps_quote(value: Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _isolated_launcher(tmp_path: Path) -> tuple[Path, Path]:
    script_dir = tmp_path / "scripts"
    runtime_dir = tmp_path / "runtime" / "generation-studio"
    script_dir.mkdir(parents=True)
    runtime_dir.mkdir(parents=True)
    script = script_dir / "generation-studio.ps1"
    shutil.copyfile(ROOT / "scripts" / "generation-studio.ps1", script)
    return script, runtime_dir


def _identity(pid: int) -> dict[str, object]:
    return {
        "pid": pid,
        "parent_pid": 1,
        "creation_date": "isolated-test-process",
        "executable": "isolated-test.exe",
        "command_line": "isolated-test -Action supervise",
    }


def _state(control_pid: int, *, mode: str = "interactive", components: dict | None = None) -> dict:
    return {
        "schema_version": "1",
        "launcher_id": "isolated-watch-control-test",
        "launcher_mode": mode,
        "started_at": "2026-01-01T00:00:00Z",
        "control": {
            "pid": control_pid,
            "root_pid": control_pid,
            "root_identity": _identity(control_pid),
            "tree_identities": [],
            "owned": True,
            "status": "running",
            "mode": "supervise",
            "marker": "-Action supervise",
            "executable": "isolated-test.exe",
        },
        "components": components or {
            "postgres": None,
            "comfy": None,
            "iib": None,
            "api": None,
            "worker": None,
            "caddy": None,
        },
        "ports": {},
    }


def _write_state(path: Path, state: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    os.replace(temporary, path)


def _watchdog(script: Path, tmp_path: Path, control_pid: int) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            _powershell(),
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Action",
            "watch-control",
            "-ControlPid",
            str(control_pid),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=15,
        check=False,
    )


def _hold_operation_lock(runtime_dir: Path) -> subprocess.Popen[str]:
    lock_path = runtime_dir / "launcher.lock"
    ready_path = runtime_dir / "lock.ready"
    command = (
        f"$lockPath={_ps_quote(lock_path)}; "
        f"$readyPath={_ps_quote(ready_path)}; "
        "$handle=[IO.File]::Open($lockPath,[IO.FileMode]::OpenOrCreate,"
        "[IO.FileAccess]::ReadWrite,[IO.FileShare]::None); "
        "Set-Content -LiteralPath $readyPath -Value ready -Encoding ASCII; "
        "while ($true) { Start-Sleep -Milliseconds 100 }"
    )
    helper = subprocess.Popen(
        [_powershell(), "-NoProfile", "-Command", command],
        cwd=runtime_dir.parent.parent,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        text=True,
    )
    for _ in range(50):
        if ready_path.exists():
            return helper
        if helper.poll() is not None:
            raise AssertionError("isolated operation-lock holder exited before locking")
        time.sleep(0.1)
    helper.terminate()
    helper.wait(timeout=5)
    raise AssertionError("isolated operation-lock holder did not become ready")


def test_watch_control_detach_race_does_not_leave_stop_request(tmp_path: Path) -> None:
    script, runtime_dir = _isolated_launcher(tmp_path)
    state_path = runtime_dir / "runtime.json"
    stop_request = runtime_dir / "stop.request"
    control_pid = 2147483646
    _write_state(state_path, _state(control_pid))
    lock_holder = _hold_operation_lock(runtime_dir)
    watchdog = subprocess.Popen(
        [
            _powershell(),
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-Action",
            "watch-control",
            "-ControlPid",
            str(control_pid),
        ],
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        time.sleep(0.8)
        assert watchdog.poll() is None
        assert not stop_request.exists(), "watchdog must not request stop before lock/state validation"

        detached = _state(control_pid, mode="detached")
        detached["control"] = None
        _write_state(state_path, detached)
        lock_holder.terminate()
        lock_holder.wait(timeout=5)

        stdout, stderr = watchdog.communicate(timeout=15)
        assert watchdog.returncode == 0, stdout + stderr
        final = json.loads(state_path.read_text(encoding="utf-8"))
        assert final["launcher_mode"] == "detached"
        assert final["control"] is None
        assert not stop_request.exists()
    finally:
        if lock_holder.poll() is None:
            lock_holder.terminate()
            lock_holder.wait(timeout=5)
        if watchdog.poll() is None:
            watchdog.terminate()
            watchdog.wait(timeout=5)


def test_watch_control_unexpected_exit_uses_stop_all_without_external_process(tmp_path: Path) -> None:
    script, runtime_dir = _isolated_launcher(tmp_path)
    state_path = runtime_dir / "runtime.json"
    stop_request = runtime_dir / "stop.request"
    external = subprocess.Popen(
        [_powershell(), "-NoProfile", "-Command", "Start-Sleep -Seconds 60"],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        text=True,
    )
    try:
        components = _state(2147483646)["components"]
        components["comfy"] = {"owned": False, "status": "external", "pid": external.pid}
        _write_state(state_path, _state(2147483646, components=components))

        result = _watchdog(script, tmp_path, 2147483646)
        assert result.returncode == 0, result.stdout + result.stderr
        assert not state_path.exists(), "unexpected supervisor exit must complete Stop-All"
        assert not stop_request.exists()
        assert external.poll() is None, "external/unowned process must remain untouched"
    finally:
        if external.poll() is None:
            external.terminate()
            external.wait(timeout=5)
