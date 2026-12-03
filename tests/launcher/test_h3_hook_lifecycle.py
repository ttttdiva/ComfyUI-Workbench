"""隔離 fixture で正式 launcher の H3 hook 関数を検証する。"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).with_name("h3_hook")


def _prerequisite_error(platform: str, shell: str | None) -> str | None:
    if platform != "nt":
        return "H3 hook lifecycle fixtures require Windows"
    if shell is None:
        return "H3 hook lifecycle fixtures require PowerShell 7 (pwsh)"
    return None


@pytest.mark.parametrize(
    ("platform", "shell", "expected"),
    [("posix", None, "require Windows"), ("nt", None, "require PowerShell 7"), ("nt", "pwsh-path", None)],
)
def test_h3_hook_prerequisites(platform: str, shell: str | None, expected: str | None) -> None:
    reason = _prerequisite_error(platform, shell)
    assert (reason is None) if expected is None else (reason is not None and expected in reason)


@pytest.mark.parametrize(("script", "count"), [("lifecycle.ps1", 19), ("pre-replace.ps1", 4), ("pin-regression.ps1", 8), ("alias-lifecycle.ps1", 16), ("old-recovery.ps1", 24)])
def test_h3_hook_isolated(script: str, count: int) -> None:
    shell = shutil.which("pwsh") if os.name == "nt" else None
    reason = _prerequisite_error(os.name, shell)
    if reason:
        pytest.skip(reason)
    assert shell is not None
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPTS / script)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert sum(line.startswith("PASS ") for line in result.stdout.splitlines()) == count, result.stdout
