from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def test_root_wrappers_delegate_to_single_orchestrator() -> None:
    for name, action in (("setup.bat", "setup"), ("run.bat", "start"), ("stop.bat", "stop")):
        content = read(name).lower()
        assert "scripts\\generation-studio.ps1" in content
        assert f"-action {action}" in content


def test_caddy_is_only_public_https_boundary() -> None:
    caddy = read("infra/caddy/Caddyfile")
    assert "https://:6003" in caddy
    assert "https://{$GENERATION_STUDIO_SITE_HOST}:6003" in caddy
    assert "protocols h1 h2" in caddy
    assert 'header Alt-Svc "clear"' in caddy
    assert "reverse_proxy 127.0.0.1:8000" in caddy
    assert "try_files {path} /index.html" in caddy
    # Personal workstation paths must be runtime environment placeholders,
    # never embedded in the tracked Caddyfile.
    assert "D:\\" not in caddy
    assert "C:\\Users\\" not in caddy


def test_orchestrator_has_ownership_and_loopback_guards() -> None:
    launcher = read("scripts/generation-studio.ps1")
    for marker in ("apps.api.main", "apps/worker/main.py", "infra/caddy/Caddyfile"):
        assert marker in launcher
    for port in ("55432", "8188", "8000", "6003"):
        assert port in launcher
    assert "Get-CimInstance Win32_Process" in launcher
    assert "Get-NetTCPConnection" in launcher
    assert "GENERATION_STUDIO_BOOTSTRAP_TOKEN" in launcher
    assert "GENERATION_STUDIO_COMFY_ROOT" in launcher
    assert "AI_GATEWAY_API_KEY" in launcher
    assert "VITE_USE_FAKE_API" not in launcher
    assert "taskkill" not in launcher.lower()


def test_runtime_json_writer_replaces_existing_files_atomically() -> None:
    launcher = read("scripts/generation-studio.ps1")
    writer = launcher.split("function Write-JsonAtomic", 1)[1].split("function Protect-LocalFile", 1)[0]
    assert "[IO.File]::Replace($temporary, $Path, $backup, $false)" in writer
    assert "[IO.File]::Move($temporary, $Path)" in writer
    assert "Remove-Item -LiteralPath $temporary -Force -ErrorAction SilentlyContinue" in writer
    assert "Move-Item -LiteralPath $temporary -Destination $Path -Force" not in writer


def test_postgres_status_uses_listener_even_when_state_is_owned() -> None:
    launcher = read("scripts/generation-studio.ps1")
    status = launcher.split("function Show-Status", 1)[1].split("$lock = $null", 1)[0]
    assert re.search(
        r"\$live\s*=\s*if\s*\(\$name\s*-eq\s*'postgres'\s*-and\s*\$config\)\s*"
        r"\{\s*Test-Listening\s*\(\[int\]\$config\.database\.port\)\s*'127\.0\.0\.1'\s*\}"
        r"\s*elseif\s*\(\$component\s*-and\s*\$component\.owned\)",
        status,
    )


def test_postgres_start_waits_for_delayed_identity_and_cleans_exact_cluster() -> None:
    launcher = read("scripts/generation-studio.ps1")
    ensure = launcher.split("function Ensure-Postgres", 1)[1].split("function Invoke-Migrations", 1)[0]
    wait = launcher.split("function Wait-PostgresIdentity", 1)[1].split("function Stop-StartedPostgresCluster", 1)[0]
    cleanup = launcher.split("function Stop-StartedPostgresCluster", 1)[1].split("function Wait-PostgresReady", 1)[0]

    # pg_ctl returns before Windows has published postmaster.pid/process/listener
    # state.  Startup must use one bounded poll seam instead of an immediate
    # identity read, so a delayed postmaster is accepted deterministically.
    assert "Resolve-RuntimePath" in wait
    assert "Get-PostgresPostmasterPid" in wait
    assert "Get-CimInstance Win32_Process" in wait
    assert "Get-PostgresListener" in wait
    assert "Test-PostgresProcessForCluster" in wait
    assert "Start-Sleep -Milliseconds 200" in wait
    assert "TimeoutSeconds" in wait
    assert ensure.index("Invoke-Checked $pgCtl") < ensure.index("Wait-PostgresIdentity $Config")

    # A timeout/failure may only stop the exact runtime cluster after identity
    # checks.  No process-name or port-wide kill is an acceptable fallback.
    assert "Stop-StartedPostgresCluster $clusterRoot $port $ownedIdentity" in ensure
    assert "Resolve-RuntimePath $ClusterRoot" in cleanup
    assert "Invoke-Checked $pgCtl @('-D', $root, '-m', 'fast', 'stop')" in cleanup
    assert "PostgreSQL cleanup refused an unverified listener" in cleanup
    assert "PostgreSQL cleanup refused an unrelated listener" in cleanup
    assert "Stop-Process" not in cleanup
    assert "Start-Sleep -Milliseconds 200" in cleanup
    assert "TimeoutSeconds" in cleanup


def test_comfy_start_is_background_and_does_not_gate_studio() -> None:
    launcher = read("scripts/generation-studio.ps1")
    ensure_comfy = launcher.split("function Ensure-Comfy", 1)[1].split("function Test-IibConfiguredEnabled", 1)[0]
    assert "run_nvidia_gpu.bat" in ensure_comfy
    assert "run_cpu.bat" in ensure_comfy
    assert "@('run_nvidia_gpu.bat', 'run_cpu.bat')" in ensure_comfy
    assert "Start-BackgroundProcess" in ensure_comfy
    assert re.search(
        r"\$comfyEnvironment\s*=\s*@\{\s*BROWSER\s*=\s*'cmd\.exe /d /c exit 0 %s'\s*\}",
        ensure_comfy,
    )
    assert "Start-BackgroundProcess $cmd @('/d', '/c', $launcher, '<', 'NUL') $comfyEnvironment" in ensure_comfy
    assert "using the portable CPU launcher fallback" in ensure_comfy
    assert "launcher_variant" in ensure_comfy
    assert "8188 TCP listener is not a Studio startup gate" in launcher
    assert "Wait-Listening" not in ensure_comfy
    assert "Invoke-WebRequest" not in ensure_comfy
    assert "owned launcher was terminated" not in ensure_comfy
    # The Studio browser is still opened by Start-All after Caddy is ready;
    # it may select the explicitly configured loopback API URL, while the
    # public Caddy URL remains available and ComfyUI's own launch is suppressed.
    assert "Start-Process $browserUrl" in launcher
    assert "public_url = $publicUrl; browser_url = $browserUrl" in launcher


def test_comfy_stop_walks_the_owned_process_tree() -> None:
    launcher = read("scripts/generation-studio.ps1")
    stop_component = launcher.split("function Stop-Component", 1)[1].split("function Stop-All", 1)[0]
    assert "Stop-OwnedProcessTree $rootPid $rootIdentity $Component ($Name -eq 'comfy')" in stop_component
    assert "Get-LiveKnownProcessIds" in launcher
    assert "tree_identities" in launcher
    assert "Keep the cmd root as pid" in launcher
    assert "let Python be orphaned" in launcher
    assert "Acquire-Lock -WaitSeconds 180" in launcher
    assert "Test-ProcessIdentity" in stop_component
    assert "owned process tree descendants did not stop" in launcher
    assert "throw 'one or more owned services could not be stopped'" in launcher


def test_process_tree_helpers_return_arrays_without_generic_list_wrapping() -> None:
    launcher = read("scripts/generation-studio.ps1")
    for function_name, next_function in (
        ("Get-ProcessTreeIdentities", "Get-KnownProcessIdentity"),
        ("Get-LiveKnownProcessIds", "Stop-OwnedProcessTree"),
        ("Get-DescendantProcessIds", "Test-ManagedDescendant"),
    ):
        body = launcher.split(f"function {function_name}", 1)[1].split(
            f"function {next_function}", 1
        )[0]
        assert ".ToArray()" in body
        assert "return @($" not in body


def test_uvicorn_is_locked_runtime_dependency() -> None:
    pyproject = read("pyproject.toml")
    lock = read("uv.lock")
    assert '"uvicorn[standard]>=0.30,<1"' in pyproject
    assert 'name = "uvicorn"' in lock


def test_iib_companion_is_owned_loopback_and_caddy_fails_closed() -> None:
    launcher = read("scripts/generation-studio.ps1")
    caddy = read("infra/caddy/Caddyfile")
    assert "82_Infinite-Image-Browsing" in launcher
    assert "iib_host = '127.0.0.1'; iib_port = 7860" in launcher
    assert "IIB_SECRET_KEY" in launcher
    assert "GENERATION_STUDIO_IIB_SECRET_KEY" in launcher
    assert "TWELVELABS_API_KEY = ''" in launcher
    assert "Start-Managed 'iib'" in launcher
    assert "'port_in_use'" in launcher
    assert "GENERATION_STUDIO_IIB_UPSTREAM" in launcher
    assert "else { '127.0.0.1:1' }" in launcher
    assert "@iib path /iib /iib/*" in caddy
    assert "reverse_proxy {$GENERATION_STUDIO_IIB_UPSTREAM}" in caddy
    assert "handle @iib" in caddy


def test_iib_defaults_disabled_and_disabled_ensure_does_not_spawn() -> None:
    launcher = read("scripts/generation-studio.ps1")
    assert re.findall(r"(?m)^\s*iib_enabled\s*=\s*\$(true|false)\s*$", launcher) == ["false", "false"]
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for the IIB launcher behavior contract")
    command = r"""
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path 'scripts/generation-studio.ps1').Path, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw 'launcher parse failed' }
function Get-RuntimeProperty($Object, [string]$Name, $Default) {
    if ($null -eq $Object -or $null -eq $Object.PSObject.Properties[$Name]) { return $Default }
    return $Object.$Name
}
function Set-RuntimeProperty($Object, [string]$Name, $Value) { $Object | Add-Member -NotePropertyName $Name -NotePropertyValue $Value -Force }
function Save-State($State) { $script:saved = $true }
function Start-Managed { throw 'unexpected spawn' }
foreach ($name in @('Test-IibConfiguredEnabled', 'Ensure-Iib')) {
    $node = @($ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true))[0]
    if ($null -eq $node) { throw 'function missing' }
    Invoke-Expression $node.Extent.Text
}
foreach ($config in @([pscustomobject]@{}, [pscustomobject]@{ iib_enabled = $false })) {
    $script:saved = $false
    $state = [pscustomobject]@{ components = [pscustomobject]@{} }
    Ensure-Iib $config $state
    if (-not $script:saved -or $state.components.iib.status -ne 'disabled' -or $state.components.iib.owned) { throw 'disabled state incorrect' }
}
if (-not (Test-IibConfiguredEnabled ([pscustomobject]@{ iib_enabled = $true }))) { throw 'opt-in rejected' }
"""
    completed = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=str(ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=30, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    assert completed.returncode == 0, completed.stderr


def test_iib_console_visibility_follows_noninteractive_mode() -> None:
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for the IIB launcher behavior contract")

    command = r"""
$sourcePath = (Resolve-Path -LiteralPath 'scripts/generation-studio.ps1').Path
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($sourcePath, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -gt 0) { throw 'launcher parse failed' }
function Get-RuntimeProperty($Object, [string]$Name, $Default) {
    if ($null -eq $Object) { return $Default }
    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property -or $null -eq $property.Value) { return $Default }
    return $property.Value
}
function Set-RuntimeProperty($Object, [string]$Name, $Value) {
    if ($null -eq $Object) { throw 'missing object' }
    $property = $Object.PSObject.Properties[$Name]
    if ($null -eq $property) { $null = $Object | Add-Member -MemberType NoteProperty -Name $Name -Value $Value }
    else { $Object.$Name = $Value }
}
function Test-IibConfiguredEnabled($Config) { return $true }
function Get-ManagedProcess($Component) { }
function Test-Listening([int]$Port, [string]$HostName) { return $false }
function Get-IibExistingExtraPaths($Config) { return @() }
function Assert-StartNotCanceled { }
function Save-State($State) { }
function Test-Path { return $true }
function Invoke-WebRequest { return [pscustomobject]@{ StatusCode = 200 } }
function Stop-Component { }
function Start-Managed([string]$Name, [string]$FilePath, [string[]]$Arguments, [hashtable]$Environment, [string]$Marker, [string]$WorkingDirectory, [switch]$VisibleConsole) {
    $script:ObservedVisibleConsole = [bool]$VisibleConsole
    return [pscustomobject]@{ owned = $true; status = 'starting'; pid = 1 }
}
$functionAst = @($ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq 'Ensure-Iib' }, $true))[0]
if ($null -eq $functionAst) { throw 'Ensure-Iib not found' }
Invoke-Expression $functionAst.Extent.Text
$config = [pscustomobject]@{ iib_host = '127.0.0.1'; iib_port = 7860; iib_base = '/iib'; iib_root = 'C:\Windows'; iib_secret_key = 'synthetic-test-only' }
$results = foreach ($mode in @($true, $false)) {
    $script:NonInteractive = $mode
    $state = [pscustomobject]@{ components = [pscustomobject]@{} }
    $null = Ensure-Iib $config $state
    [pscustomobject]@{ NonInteractive = $mode; VisibleConsole = $script:ObservedVisibleConsole }
}
$results | ConvertTo-Json -Compress
"""
    startupinfo = None
    creationflags = 0
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        creationflags = subprocess.CREATE_NO_WINDOW
    completed = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        startupinfo=startupinfo,
        creationflags=creationflags,
    )
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout.strip()) == [
        {"NonInteractive": True, "VisibleConsole": False},
        {"NonInteractive": False, "VisibleConsole": True},
    ]


def test_worker_max_poll_window_is_worker_only_and_attempt_limit_covers_it() -> None:
    launcher = read("scripts/generation-studio.ps1")
    worker_match = re.search(
        r"(?ms)^function Ensure-Worker\([^\r\n]+\)\s*(.*?)(?=^function )",
        launcher,
    )
    child_match = re.search(
        r"(?ms)^function Get-ChildEnvironment\([^\r\n]+\)\s*(.*?)(?=^function )",
        launcher,
    )
    assert worker_match is not None
    assert child_match is not None
    assert "GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS" in worker_match.group(1)
    assert "GENERATION_STUDIO_WORKER_MAX_POLL_ATTEMPTS" in worker_match.group(1)
    assert "Worker poll limits passed to the owned worker" in worker_match.group(1)
    assert "GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS" not in child_match.group(1)
    assert "GENERATION_STUDIO_WORKER_MAX_POLL_ATTEMPTS" not in child_match.group(1)

    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for the worker poll launcher contract")

    command = r"""
$sourcePath = (Resolve-Path -LiteralPath 'scripts/generation-studio.ps1').Path
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($sourcePath, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -gt 0) { throw 'launcher parse failed' }
foreach ($name in @('Get-NonSecretSetting', 'Get-WorkerPollSettings')) {
    $node = @($ast.Find({ param($item) $item -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $item.Name -eq $name }, $true))[0]
    if ($null -eq $node) { throw 'worker poll helper not found' }
    Invoke-Expression $node.Extent.Text
}
$envName = 'GENERATION_STUDIO_WORKER_MAX_POLL_SECONDS'
$previous = [Environment]::GetEnvironmentVariable($envName, 'Process')
try {
    [Environment]::SetEnvironmentVariable($envName, $null, 'Process')
    $default = Get-WorkerPollSettings ([pscustomobject]@{})
    $configured = Get-WorkerPollSettings ([pscustomobject]@{ worker_max_poll_seconds = 5400 })
    [Environment]::SetEnvironmentVariable($envName, '7200', 'Process')
    $environment = Get-WorkerPollSettings ([pscustomobject]@{ worker_max_poll_seconds = 1800 })
    [Environment]::SetEnvironmentVariable($envName, $null, 'Process')
    $invalidRejected = foreach ($value in @('0', '-1', 'NaN', 'Infinity', 'invalid')) {
        try { $null = Get-WorkerPollSettings ([pscustomobject]@{ worker_max_poll_seconds = $value }); $false }
        catch { $true }
    }
} finally {
    [Environment]::SetEnvironmentVariable($envName, $previous, 'Process')
}
[pscustomobject]@{ default = $default; configured = $configured; environment = $environment; invalid_rejected = @($invalidRejected) } | ConvertTo-Json -Compress
"""
    startupinfo = None
    creationflags = 0
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        creationflags = subprocess.CREATE_NO_WINDOW
    completed = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        startupinfo=startupinfo,
        creationflags=creationflags,
    )
    assert completed.returncode == 0, completed.stderr
    result = json.loads(completed.stdout.strip())
    assert result == {
        "default": {"max_poll_seconds": "1800", "max_poll_attempts": "7200"},
        "configured": {"max_poll_seconds": "5400", "max_poll_attempts": "21600"},
        "environment": {"max_poll_seconds": "7200", "max_poll_attempts": "28800"},
        "invalid_rejected": [True, True, True, True, True],
    }


def test_generated_projection_hands_off_to_backup_orchestrator_without_owning_upload() -> None:
    launcher = read("scripts/generation-studio.ps1")
    runner = read("apps/worker/runner.py")
    projector = read("packages/generation_studio/generated_output_projection.py")
    assert "generated_export_root = $GeneratedExportDefaultRoot" in launcher
    assert "58_BackupOrchestrator" in launcher
    assert "hf_assets.config.json" in launcher
    assert "GENERATION_STUDIO_HF_BACKUP_EVENT_DIR" in launcher
    assert "GENERATION_STUDIO_HF_BACKUP_DESTINATION" in launcher
    assert "GENERATION_STUDIO_HF_BACKUP_ADAPTER" in launcher
    assert "hf_asset_backup_orchestrator_root" in launcher
    assert "hf_asset_backup_orchestrator_python" in launcher
    assert "hf_asset_backup_orchestrator_entrypoint" in launcher
    assert "GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ROOT" in launcher
    assert "GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_PYTHON" in launcher
    assert "GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ENTRYPOINT" in launcher
    assert "Test-BackupOrchestratorRuntime" in launcher
    assert "emit-output-backup-event.ps1" in launcher
    assert "await self._project_generated_output(cas_object)" in runner
    assert "project_generated_output" in projector
    assert "emit_backup_event" in projector
    assert '"hf-assets", "run"' in projector
    assert "CREATE_NO_WINDOW" in projector
    assert "subprocess.Popen" in projector
    assert "huggingface_hub" not in projector
    assert "HF_ASSET_BACKUP_TOKEN" not in projector


def test_backup_event_and_cli_dispatch_readiness_are_independent() -> None:
    launcher = read("scripts/generation-studio.ps1")
    worker = launcher.split("function Ensure-Worker", 1)[1].split("function Ensure-Caddy", 1)[0]
    assert "$backupConfigPath = Join-Path $backupOrchestratorRootFull" in worker
    assert "Join-Path $backupOrchestratorRootFull '.backup_state\\hf_asset_events\\inbox'" in worker
    assert "$eventReady = $backupEnabled" in worker
    assert "$dispatchReady = $eventReady -and" in worker
    assert "GENERATION_STUDIO_HF_BACKUP_EVENT_DIR'] = if ($eventReady)" in worker
    assert "GENERATION_STUDIO_HF_BACKUP_DESTINATION'] = if ($eventReady)" in worker
    assert "GENERATION_STUDIO_HF_BACKUP_ADAPTER'] = if ($eventReady)" in worker
    assert "GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ROOT'] = if ($dispatchReady)" in worker
    assert "GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_PYTHON'] = if ($dispatchReady)" in worker
    assert "GENERATION_STUDIO_HF_BACKUP_ORCHESTRATOR_ENTRYPOINT'] = if ($dispatchReady)" in worker
    assert "$backupReady" not in worker


def test_backup_adapter_dispatches_only_after_atomic_event_and_without_secrets() -> None:
    adapter = read("scripts/emit-output-backup-event.ps1")
    assert "[System.IO.File]::Move($temporaryPath, $targetPath)" in adapter
    assert "Start-BackupOrchestratorRun" in adapter
    assert "hf-assets run" in adapter
    assert "-WindowStyle Hidden" in adapter
    assert "-RedirectStandardOutput 'NUL'" in adapter
    assert "-RedirectStandardError '\\\\.\\NUL'" in adapter
    assert "SkipDispatch" in adapter
    assert "BackupOrchestratorRoot" in adapter
    assert "BackupOrchestratorPython" in adapter
    assert "BackupOrchestratorEntrypoint" in adapter
    assert "HF_TOKEN" not in adapter


def test_manual_adapter_without_three_dispatch_paths_remains_event_only(tmp_path: Path) -> None:
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for the Windows adapter contract")
    output = tmp_path / "output" / "result.png"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"synthetic image")
    inbox = tmp_path / "inbox"
    completed = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "scripts" / "emit-output-backup-event.ps1"),
            "-OutputPath",
            str(output),
            "-AllowedSourceRoot",
            str(output.parent),
            "-EventInbox",
            str(inbox),
            "-Destination",
            "private-assets",
            "-StabilitySeconds",
            "0",
        ],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "backup_cli_started : False" in re.sub(r"\x1b\[[0-9;]*m", "", completed.stdout)
    assert len(list(inbox.glob("*.json"))) == 1


@pytest.mark.parametrize("shape", ["object_missing", "object_existing", "ordered_missing", "ordered_existing"])
def test_postgres_start_failure_preserves_exception_and_records_state(shape: str) -> None:
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for the PostgreSQL launcher behavior contract")

    command = r"""
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path 'scripts/generation-studio.ps1').Path, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -gt 0) { throw 'launcher parse failed' }
$node = @($ast.Find({ param($item) $item -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $item.Name -eq 'Ensure-Postgres' }, $true))[0]
if ($null -eq $node) { throw 'Ensure-Postgres not found' }
Invoke-Expression $node.Extent.Text
function Resolve-RuntimePath($Path, $Label) { return 'C:\Windows' }
function Test-Path { return $true }
function Test-Listening { return $false }
function Get-CommandPath { return 'C:\Windows\pg_ctl.exe' }
function Get-PostgresPostmasterPid { return 0 }
function Get-PostgresListener { return $null }
function Quote-ProcessArgument($Value) { return $Value }
function Invoke-Checked { }
function Wait-PostgresIdentity { throw $script:original }
function Stop-StartedPostgresCluster { $script:cleanupCount++ }
function Save-State($State) { $script:savedStatus = $State.components.postgres.status; $script:savedCode = $State.components.postgres.failure_code }
$script:LogRoot = 'C:\Windows'
$script:cleanupCount = 0
$script:savedStatus = ''
$script:savedCode = ''
$script:original = [System.InvalidOperationException]::new('synthetic startup bind failure')
$component = switch ($env:TEST_PG_SHAPE) {
    'object_missing' { [pscustomobject]@{ owned = $true; status = 'starting' } }
    'object_existing' { [pscustomobject]@{ owned = $true; status = 'starting'; failure_code = 'old' } }
    'ordered_missing' { ,([ordered]@{ owned = $true; status = 'starting' }) }
    'ordered_existing' { ,([ordered]@{ owned = $true; status = 'starting'; failure_code = 'old' }) }
}
$state = [pscustomobject]@{ components = [pscustomobject]@{ postgres = $component } }
$config = [pscustomobject]@{ database = [pscustomobject]@{ port = 12345; host = '127.0.0.1'; cluster_root = 'synthetic' } }
$caught = $null
try { Ensure-Postgres $config $state } catch { $caught = $_.Exception }
if (-not [object]::ReferenceEquals($caught, $script:original)) { throw "original exception was replaced: $caught" }
if ($component.status -ne 'failed' -or $component.failure_code -ne 'startup_failed') { throw 'failure state was not recorded' }
if ($script:savedStatus -ne 'failed' -or $script:savedCode -ne 'startup_failed') { throw 'failure state was not saved' }
if ($script:cleanupCount -ne 1) { throw 'cleanup was not called exactly once' }
Write-Output 'original exception preserved; failure state saved'
"""
    startupinfo = None
    creationflags = 0
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        creationflags = subprocess.CREATE_NO_WINDOW
    completed = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=str(ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=30, check=False, startupinfo=startupinfo, creationflags=creationflags,
        env={**os.environ, "TEST_PG_SHAPE": shape},
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "original exception preserved; failure state saved"


def _run_stop_tree_scenario(scenario: str) -> subprocess.CompletedProcess[str]:
    """Stop-OwnedProcessTree を WMI/Stop-Process の擬似実装で実行する。"""
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for the stop tree behavior contract")
    command = r"""
$tokens = $null; $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile((Resolve-Path 'scripts/generation-studio.ps1').Path, [ref]$tokens, [ref]$errors)
if ($errors.Count) { throw 'launcher parse failed' }
foreach ($name in @('Get-ProcessIdentity', 'Test-ProcessIdentity', 'Test-ProcessIdentityAfterReparent', 'Test-ProcessTerminating', 'Test-ProcessPidReused', 'Get-KnownProcessIdentity', 'Get-LiveKnownProcessIds', 'Stop-OwnedProcessTree')) {
    $node = @($ast.Find({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name }, $true))[0]
    if ($null -eq $node) { throw "function missing: $name" }
    Invoke-Expression $node.Extent.Text
}
$scenario = '__SCENARIO__'
$exe = 'C:\portable\python.exe'
$script:procs = @{
    100 = @{ ProcessId = 100; ParentProcessId = 1; CreationDate = 'c100'; ExecutablePath = $exe; CommandLine = 'python main.py' }
    101 = @{ ProcessId = 101; ParentProcessId = 100; CreationDate = 'c101'; ExecutablePath = 'C:\Windows\conhost.exe'; CommandLine = 'conhost 0x4' }
}
$script:killed = @{}
$script:polls = @{}
function Stop-Process([int]$Id, [switch]$Force, $ErrorAction) { $script:killed[$Id] = $true }
function Start-Sleep([int]$Milliseconds) { }
function Test-ManagedDescendant($Process, $Component) { return $true }
function Get-DescendantProcessIds([int]$RootPid) {
    $child = Get-CimInstance Win32_Process -Filter 'ProcessId=101'
    if ($RootPid -eq 100 -and $null -ne $child -and [int]$child.ParentProcessId -eq 100) { return ,@(101) }
    return ,@()
}
function Get-CimInstance {
    param([Parameter(Position = 0)][string]$ClassName, [string]$Filter)
    $id = [int]($Filter -replace '[^0-9]', '')
    if (-not $script:procs.ContainsKey($id)) { return $null }
    $p = $script:procs[$id]
    # 元の process が終了し、同じ PID を無関係な process が再利用している。
    $reusedProcess = [pscustomobject]@{ ProcessId = $id; ParentProcessId = 999; CreationDate = 'other'; ExecutablePath = 'C:\other.exe'; CommandLine = 'other' }
    if ($scenario -eq 'reused_root_before_stop' -and $id -eq 100) { return $reusedProcess }
    if ($scenario -eq 'reused_child_before_stop' -and $id -eq 101) { return $reusedProcess }
    if (-not $script:killed.ContainsKey($id)) { return [pscustomobject]$p }
    $script:polls[$id] = 1 + [int]$script:polls[$id]
    if ($scenario -eq 'reused_after_kill' -and $id -eq 100) { return $reusedProcess }
    if ($scenario -eq 'tampered' -and $id -eq 100) {
        return [pscustomobject]@{ ProcessId = 100; ParentProcessId = 1; CreationDate = 'c100'; ExecutablePath = 'C:\other.exe'; CommandLine = 'other' }
    }
    # 終了処理中は WMI が実行パスとコマンドラインを空で返す。
    if ($scenario -eq 'stuck' -or $script:polls[$id] -le 5) {
        return [pscustomobject]@{ ProcessId = $id; ParentProcessId = $p.ParentProcessId; CreationDate = $p.CreationDate; ExecutablePath = ''; CommandLine = '' }
    }
    return $null
}
$rootIdentity = Get-ProcessIdentity ([pscustomobject]$script:procs[100])
$component = [pscustomobject]@{ marker = ''; tree_identities = @((Get-ProcessIdentity ([pscustomobject]$script:procs[101]))) }
try {
    Stop-OwnedProcessTree 100 $rootIdentity $component -AllowAnyDescendant -TimeoutSeconds 2
    'stopped killed=' + ((@($script:killed.Keys) | Sort-Object) -join ',')
} catch {
    'error:' + $_.Exception.Message
}
""".replace("__SCENARIO__", scenario)
    return subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=str(ROOT), stdin=subprocess.DEVNULL, capture_output=True, text=True,
        timeout=60, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )


def test_stop_tree_waits_for_terminating_process_with_blank_wmi_fields() -> None:
    # 大容量メモリを解放中の process は WMI 上で実行パスとコマンドラインが空になる。
    # 同じ PID・作成時刻なら同一 process の終了中として待ち、停止成功とする。
    completed = _run_stop_tree_scenario("terminating")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "stopped killed=100,101"


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        # 作成時刻が異なる同じ PID は元 process の終了後の再利用。停止済みとして扱い、
        # 再利用先の無関係な process は kill せず、記録どおりの子 process だけを止める。
        ("reused_root_before_stop", "stopped killed=101"),
        ("reused_child_before_stop", "stopped killed=100"),
        ("reused_after_kill", "stopped killed=100,101"),
    ],
)
def test_stop_tree_treats_reused_pid_as_exited_without_killing_it(scenario: str, expected: str) -> None:
    completed = _run_stop_tree_scenario(scenario)
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == expected


def test_stop_tree_still_rejects_identity_change_with_same_creation_time() -> None:
    completed = _run_stop_tree_scenario("tampered")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "error:owned process tree root identity changed before stop"


def test_stop_tree_reports_root_that_never_finishes_terminating() -> None:
    completed = _run_stop_tree_scenario("stuck")
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "error:owned process tree root did not stop"


def test_worker_diagnostic_preserves_start_result_and_failure_contract() -> None:
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for the launcher output contract")
    # 実関数だけを抽出し、起動・保存・DBへの副作用を合成依存に置換する。
    command = r"""
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
$tokens=$null;$errors=$null
$ast=[System.Management.Automation.Language.Parser]::ParseFile((Join-Path (Get-Location) 'scripts/generation-studio.ps1'),[ref]$tokens,[ref]$errors)
foreach($name in @('Start-All','Start-ControlProcess','Set-RuntimeProperty','Get-RuntimeProperty')){
 $f=$ast.Find({param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $name},$true)
 Invoke-Expression $f.Extent.Text
}
foreach($name in @('Assert-H3HookStartAllowed','Assert-QwenHookStartAllowed','Ensure-Directories','Assert-StartNotCanceled','Ensure-Postgres','Invoke-Migrations','Invoke-Checked','Ensure-Comfy','Ensure-Iib','Ensure-Api','Ensure-DirectApi','Ensure-Caddy')){
 Set-Item ('Function:'+ $name) {}
}
function Get-ChildEnvironment { @{} }
function New-Config { [pscustomobject]@{site_host='example.invalid';caddy_port=443} }
function Get-PythonPath { 'fake-python' };function Get-PnpmPath { 'fake-pnpm' };function Get-CaddyPath { 'fake-caddy' }
function Ensure-FrontendBuild { 'fake-dist' };function Load-State { $null }
function New-State { [pscustomobject]@{started_at=$null;launcher_mode='starting';components=[pscustomobject]@{worker=$null}} }
function Save-State { param($State) $script:saved=$State }
function Get-DirectEntryUrl { 'https://example.invalid/' }
$RepoRoot='C:/fake';$GeneratedExportDefaultRoot='C:/fake';$BackupOrchestratorDefaultRoot='C:/fake'
function Get-WorkerPollSettings { [pscustomobject]@{max_poll_seconds=10;max_poll_attempts=1} }
function Start-Managed { [pscustomobject]@{status='starting';owned=$true} }
function Get-ManagedProcess { $true }
$workerAst=$ast.Find({param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Ensure-Worker'},$true)
Invoke-Expression $workerAst.Extent.Text
$NonInteractive=$true;$NoBrowser=$true
foreach($case in @('candidate-new','candidate-existing')){
 $script:saved=$null
 if($case -eq 'candidate-existing'){function New-State { [pscustomobject]@{started_at=$null;launcher_mode='starting';components=[pscustomobject]@{worker=[pscustomobject]@{status='running';owned=$true}}} }}
 $r=Start-All
 $out=[ordered]@{case=$case;count=@($r).Count;type=$r.GetType().Name;failure=$null;mode=$script:saved.launcher_mode}
 try { $null=Start-ControlProcess $r.config $r.state;$out.mode=$script:saved.launcher_mode } catch { $out.failure=$_.FullyQualifiedErrorId }
 if($out.count -ne 1 -or $null -ne $out.failure -or $out.mode -ne 'noninteractive'){throw 'candidate failed'}
 $out|ConvertTo-Json -Compress
}
function New-State { [pscustomobject]@{started_at=$null;launcher_mode='starting';components=[pscustomobject]@{worker=$null}} }
function Start-Managed { throw 'synthetic_worker_start_failure' }
$caught=$false
try { $null=Start-All } catch { if($_.Exception.Message -ne 'synthetic_worker_start_failure'){throw};$caught=$true }
if(-not $caught){throw 'worker failure swallowed'}
Write-Output '{"case":"candidate-worker-failure","propagated":true}'

"""
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-Command", command],
        cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    records = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    assert [item["case"] for item in records] == [
        "candidate-new", "candidate-existing", "candidate-worker-failure"
    ]
    assert all(item["count"] == 1 and item["mode"] == "noninteractive" for item in records[:2])
    assert records[2]["propagated"] is True
