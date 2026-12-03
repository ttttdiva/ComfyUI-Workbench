"""Mock the owned supervisor alias check without starting or stopping services."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "generation-studio.ps1"


def _extract(source: str, name: str) -> str:
    marker = f"function {name}"
    start = source.find(marker)
    assert start >= 0, name
    next_function = source.find("\nfunction ", start + len(marker))
    assert next_function > start, name
    body = source[start:next_function]
    assert "Stop-Process" not in body
    assert "taskkill" not in body.lower()
    return body


def test_control_alias_accepts_only_matching_pid_time_command_and_image() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    functions = "\n".join(
        _extract(source, name)
        for name in (
            "Test-ProcessIdentityAfterReparent",
            "Get-RuntimeProperty",
            "Get-ControlProcess",
            "Stop-ControlProcess",
        )
    )
    assert "Test-ProcessIdentityAfterReparent" in _extract(source, "Stop-ControlProcess")
    assert functions.index("Test-ProcessIdentityAfterReparent $current $identity") < functions.index(
        "Stop-OwnedProcessTree"
    )
    harness = r"""
$ErrorActionPreference = 'Stop'
__FUNCTIONS__
$script:Fake = $null
$script:StopCalls = 0
function Get-CimInstance {
    param($ClassName, $Filter, $ErrorAction)
    return $script:Fake
}
function Stop-OwnedProcessTree {
    param($RootPid, $RootIdentity, $Component, [switch]$AllowAnyDescendant, [int]$TimeoutSeconds = 20)
    $script:StopCalls++
}
function New-Fixture {
    $process = [pscustomobject]@{
        ProcessId = 4242
        ParentProcessId = 99
        CreationDate = '20261021010000.000000+540'
        ExecutablePath = 'C:\Program Files\PowerShell\7\pwsh.exe'
        CommandLine = 'pwsh.exe -NoProfile -File D:\Dev\73_ComfyUI-Workbench\scripts\generation-studio.ps1 -Action supervise'
    }
    $identity = [ordered]@{
        pid = 4242
        parent_pid = 7
        creation_date = '20261021010000.000000+540'
        executable = 'C:\Program Files\PowerShell\7\pwsh.exe'
        command_line = $process.CommandLine
    }
    $control = [ordered]@{
        owned = $true
        pid = 4242
        root_pid = 4242
        marker = 'D:\Dev\73_ComfyUI-Workbench\scripts\generation-studio.ps1'
        executable = 'C:\Users\example\AppData\Local\Microsoft\WindowsApps\pwsh.exe'
        root_identity = $identity
    }
    return @{ process = $process; control = $control }
}
function Invoke-Case([string]$Name) {
    $fixture = New-Fixture
    $process = $fixture.process
    $control = $fixture.control
    switch ($Name) {
        'different_pid' { $control.root_identity.pid = 1111 }
        'different_time' { $control.root_identity.creation_date = '20261021020000.000000+540' }
        'different_exe' { $process.ExecutablePath = 'C:\Windows\System32\cmd.exe' }
        'different_command' { $process.CommandLine = 'pwsh.exe -NoProfile -File D:\Dev\73_ComfyUI-Workbench\scripts\generation-studio.ps1 -Action status' }
        'alias_recorded_as_image' { $control.root_identity.executable = [string]$control.executable }
        'empty_image_falls_back_to_control_path' { $control.root_identity.executable = '' }
    }
    $script:Fake = $process
    $script:StopCalls = 0
    $got = Get-ControlProcess $control
    $stopFailed = $false
    try { Stop-ControlProcess $control } catch { $stopFailed = $true }
    [pscustomobject]@{
        name = $Name
        get = [bool]$got
        stop_failed = [bool]$stopFailed
        stop_calls = [int]$script:StopCalls
    }
}
@(
    'alias_match',
    'different_pid',
    'different_time',
    'different_exe',
    'different_command',
    'alias_recorded_as_image',
    'empty_image_falls_back_to_control_path'
) | ForEach-Object { Invoke-Case $_ } | ConvertTo-Json -Compress
"""
    harness = harness.replace("__FUNCTIONS__", functions)
    with tempfile.NamedTemporaryFile("w", suffix=".ps1", encoding="utf-8", delete=False) as handle:
        handle.write(harness)
        script_path = Path(handle.name)
    try:
        completed = subprocess.run(
            ["pwsh", "-NoProfile", "-NonInteractive", "-File", str(script_path)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    finally:
        script_path.unlink(missing_ok=True)
    assert completed.returncode == 0, completed.stderr
    rows = json.loads(completed.stdout)
    observed = {row["name"]: row for row in rows}
    assert observed["alias_match"] == {
        "name": "alias_match",
        "get": True,
        "stop_failed": False,
        "stop_calls": 1,
    }
    for name in (
        "different_pid",
        "different_time",
        "different_exe",
        "different_command",
        "alias_recorded_as_image",
        "empty_image_falls_back_to_control_path",
    ):
        assert observed[name]["get"] is False
        assert observed[name]["stop_failed"] is True
        assert observed[name]["stop_calls"] == 0
