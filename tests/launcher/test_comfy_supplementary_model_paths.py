"""ComfyUI 補助モデルパスの隔離 launcher 境界を検証する。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHELLS = [path for name in ("pwsh", "powershell") if (path := shutil.which(name))]


def _ps_literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _definitions() -> str:
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    return source.split("\n$lock = $null", 1)[0]


@pytest.fixture
def isolated_runtime() -> Path:
    base = ROOT / ".runtime" / "73_03_ltx_launcher"
    base.mkdir(parents=True, exist_ok=True)
    runtime = base / f"pytest-{uuid.uuid4().hex}"
    runtime.mkdir()
    try:
        yield runtime
    finally:
        shutil.rmtree(runtime, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def _run_powershell(runtime: Path, body: str, shell: str) -> subprocess.CompletedProcess[str]:
    # marker の RepoRoot は実 WT ではなく当該 isolated_runtime 配下の専用合成 repo。
    # 実 Qwen/H3 guard はこの repo 配下の marker だけを見る（marker 無し＝従来と同じ通過）。
    # 実 helper の明示 path は凍結製品 file を参照し、guard/import を stub 化しない。
    repo = runtime / "synthetic-repo"
    repo.mkdir(exist_ok=True)
    script_path = runtime / "launcher-fixture.ps1"
    script_path.write_text(
        _definitions()
        + "\n$RepoRoot = "
        + _ps_literal(repo)
        + "\n$script:QwenHookHelperPath = "
        + _ps_literal(ROOT / "scripts" / "qwen-image21-comfy-hook.ps1")
        + "\n$RuntimeRoot = "
        + _ps_literal(runtime)
        + "\n$LogRoot = Join-Path $RuntimeRoot 'logs'"
        + "\n$ComfySupplementaryPathsPath = Join-Path $RuntimeRoot 'owned-extra-model-paths.yaml'"
        + "\n"
        + body,
        encoding="utf-8-sig",
    )
    environment = dict(os.environ)
    environment["TEMP"] = str(runtime)
    environment["TMP"] = str(runtime)
    return subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(script_path)],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )


def _run_full_restart_action(runtime: Path, scenario: str) -> subprocess.CompletedProcess[str]:
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    # marker の RepoRoot は当該 isolated_runtime 配下の専用合成 repo（各 case 専用）。
    # 実 helper の明示 path は凍結製品 file を参照し、guard/import を stub 化しない。
    repo = runtime / "synthetic-repo"
    repo.mkdir(exist_ok=True)
    stubs = f"""
$script:QwenHookHelperPath = {_ps_literal(ROOT / "scripts" / "qwen-image21-comfy-hook.ps1")}
$RepoRoot = {_ps_literal(repo)}
$script:events = [Collections.Generic.List[string]]::new()
$script:scenario = '{scenario}'
$script:phase = 'initial'
$script:config = [pscustomobject]@{{
    launcher_id = 'fixture-owner'; comfy_root = 'C:\\portable'; comfy_host = '127.0.0.1'; comfy_port = 8188
    comfy_extra_model_paths = [pscustomobject]@{{ checkpoints = 'C:\\models' }}
}}
$script:state = [pscustomobject]@{{
    launcher_id = 'fixture-owner'
    components = [pscustomobject]@{{
        comfy = [pscustomobject]@{{
            owned = $true; status = 'running'; pid = 73103; root_pid = 73103; marker = 'C:\\portable'
            root_identity = [pscustomobject]@{{ pid = 73103; creation_date = 'fixture'; executable = 'C:\\portable\\python_embeded\\python.exe'; command_line = 'python -s ComfyUI\\main.py' }}
        }}
        api = 'keep-api'; worker = 'keep-worker'; postgres = 'keep-postgres'; iib = 'keep-iib'; caddy = 'keep-caddy'
    }}
}}
function Acquire-Lock {{ return [IO.MemoryStream]::new() }}
function Import-RootEnvironment {{}}
function Assert-StartNotCanceled {{}}
function Get-Config {{ return $script:config }}
function Load-State {{ return $script:state }}
function Get-PythonPath {{ return 'C:\\test\\python.exe' }}
function Get-ManagedProcess {{ param($Component); if ($script:scenario -eq 'identity' -or ($script:scenario -eq 'post-dead' -and $script:phase -eq 'post')) {{ return $null }}; return 'owned-process' }}
function New-ComfySupplementaryPathsConfig($Config) {{
    $script:events.Add('prevalidate')
    if ($script:scenario -eq 'invalid-config') {{ throw 'invalid fixture config' }}
    return 'C:\\owned-extra-model-paths.yaml'
}}
function Assert-ComfyRestartIdle($Config, $PythonPath) {{
    $script:events.Add('active-run-check')
    if ($script:scenario -eq 'active') {{ throw 'active Run' }}
    $script:events.Add('comfy-queue-check')
    if ($script:scenario -eq 'comfy-busy') {{ throw 'Comfy queue busy' }}
}}
function Stop-Component($Name, $Component) {{ $script:events.Add('stop:comfy') }}
function Save-State($State) {{ $script:events.Add('save') }}
function Ensure-Comfy($Config, $State) {{
    $script:events.Add('ensure-comfy')
    $script:phase = 'post'
    if ($script:scenario -eq 'post-failed') {{
        $State.components.comfy = [pscustomobject]@{{ owned = $false; status = 'failed'; pid = 0; root_pid = 0; marker = 'C:\\portable' }}
        return
    }}
    $State.components.comfy = [pscustomobject]@{{
        owned = $true; status = 'starting'; pid = 73104; root_pid = 73104; marker = 'C:\\portable'
        disable_comfy_compiler = $false
        root_identity = [pscustomobject]@{{ pid = 73104; creation_date = 'restarted'; executable = 'C:\\portable\\python_embeded\\python.exe'; command_line = 'python -s ComfyUI\\main.py' }}
    }}
}}
function Write-ControlSurface($Config, $State, $FailureReason) {{ $script:events.Add('status') }}
"""
    source = source.replace("\n$lock = $null", stubs + "\n$lock = $null", 1)
    receipt = """
[ordered]@{ events = @($script:events.ToArray()); comfy = $script:state.components.comfy; exit = $exitCode } | ConvertTo-Json -Compress
exit $exitCode
"""
    source = source.replace("\nexit $exitCode", "\n" + receipt, 1)
    script_path = runtime / "full-restart-fixture.ps1"
    script_path.write_text(source, encoding="utf-8-sig")
    environment = dict(os.environ)
    environment["TEMP"] = str(runtime)
    environment["TMP"] = str(runtime)
    return subprocess.run(
        [SHELLS[0], "-NoProfile", "-NonInteractive", "-File", str(script_path), "-Action", "restart-comfy"],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=30,
    )


def _fake_ensure_body(
    runtime: Path,
    *,
    variant: str = "gpu",
    config: bool = True,
    compiler_setting: bool | None = None,
    external_models: bool = False,
    identity: str = "owned",
    cancel: bool = False,
) -> str:
    launcher = "run_cpu.bat" if variant == "cpu" else "run_nvidia_gpu.bat"
    compiler_property = (
        "; comfy_disable_compiler = $" + str(compiler_setting).lower()
        if compiler_setting is not None
        else ""
    )
    external_models_property = "; comfy_models_directory = $modelDirectory" if external_models else ""
    config_block = (
        "$mapping = [pscustomobject]@{ checkpoints = @($modelDirectory) }\n"
        "$config = [pscustomobject]@{ comfy_root = $portable; comfy_port = 8188; comfy_extra_model_paths = $mapping"
        + compiler_property
        + external_models_property
        + " }\n"
        if config
        else "$config = [pscustomobject]@{ comfy_root = $portable; comfy_port = 8188"
        + compiler_property
        + external_models_property
        + " }\n"
    )
    identity_block = (
        "$script:processExecutable = $python\n"
        "$script:processCommand = \"$python -s ComfyUI\\main.py\"\n"
        if identity == "owned"
        else "$script:processExecutable = Join-Path $fixture 'outside.exe'\n"
        "$script:processCommand = 'outside.exe --unrelated'\n"
    )
    return f"""
$fixture = {_ps_literal(runtime)}
$portable = Join-Path $fixture 'portable'
$modelDirectory = Join-Path $fixture 'models'
$python = Join-Path $portable 'python_embeded\\python.exe'
$launcher = Join-Path $portable '{launcher}'
$comfyMain = Join-Path $portable 'ComfyUI\\main.py'
$cmd = Join-Path $portable 'cmd.exe'
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $python), (Split-Path -Parent $comfyMain), $modelDirectory | Out-Null
Set-Content -LiteralPath $python -Value '' -Encoding ASCII
Set-Content -LiteralPath $launcher -Value '@echo off' -Encoding ASCII
Set-Content -LiteralPath $comfyMain -Value '' -Encoding ASCII
Set-Content -LiteralPath $cmd -Value '' -Encoding ASCII
$script:direct = ${str(config or external_models).lower()}
$script:fixtureCmd = $cmd
$script:processExecutable = $cmd
$script:processCommand = "cmd.exe /d /c $launcher"
{identity_block}
$script:stopRequested = ${str(cancel).lower()}
$script:cleanupCount = 0
$script:captureFile = ''
$script:captureArguments = @()
$script:captureEnvironment = @{{}}
function Test-StopRequested {{ return $script:stopRequested }}
function Assert-StartNotCanceled {{ if (Test-StopRequested) {{ throw 'startup was canceled by stop.bat' }} }}
function Get-NetTCPConnection {{ param([string]$State, [int]$LocalPort, [string]$ErrorAction); return @() }}
function Get-ManagedProcess {{ param($Component); return $null }}
function Get-CommandPath {{ param([string[]]$Names); return $script:fixtureCmd }}
function Get-ProcessIdentityById {{ param([int]$ProcessId); return [pscustomobject]@{{ pid = $ProcessId; creation_date = 'fixture'; executable = $script:processExecutable; command_line = $script:processCommand }} }}
function Get-ProcessTreeIdentities {{ param([int]$RootPid); return @() }}
function Get-CimInstance {{
    param([string]$ClassName, [string]$Filter, [string]$ErrorAction)
    return [pscustomobject]@{{ CommandLine = $script:processCommand; ExecutablePath = $script:processExecutable; ParentProcessId = 1 }}
}}
function Stop-ProcessTreeForCancellation {{ param([int]$RootPid, $RootIdentity); $script:cleanupCount += 1 }}
function Save-State {{ param($State) }}
function Start-BackgroundProcess {{
    param([string]$FilePath, [string[]]$Arguments, [hashtable]$Environment, [string]$WorkingDirectory, [string]$StdoutPath, [string]$StderrPath)
    $script:captureFile = $FilePath
    $script:captureArguments = @($Arguments)
    $script:captureEnvironment = $Environment
    return [pscustomobject]@{{ Id = 73103 }}
}}
{config_block}
$state = [pscustomobject]@{{ components = [pscustomobject]@{{ comfy = $null }} }}
$thrown = $false
try {{ Ensure-Comfy $config $state }} catch {{ $thrown = $true }}
Write-Output ("THROWN=" + $thrown)
Write-Output ("CAPTURE_FILE=" + $script:captureFile)
Write-Output ("CAPTURE_ARGS=" + ($script:captureArguments -join '|'))
Write-Output ("CAPTURE_ENV_KEYS=" + (($script:captureEnvironment.Keys | Sort-Object) -join '|'))
Write-Output ("YAML_EXISTS=" + [IO.File]::Exists($ComfySupplementaryPathsPath))
Write-Output ("CLEANUP_COUNT=" + $script:cleanupCount)
Write-Output ("STATE_OWNED=" + [string]$state.components.comfy.owned)
Write-Output ("STATE_STATUS=" + [string]$state.components.comfy.status)
Write-Output ("STATE_FAILURE_CODE=" + [string](Get-RuntimeProperty $state.components.comfy 'failure_code' ''))
if ([IO.File]::Exists($ComfySupplementaryPathsPath)) {{
    Write-Output ("YAML=" + ([IO.File]::ReadAllText($ComfySupplementaryPathsPath) -replace "`r?`n", '|'))
}}
"""


def _fake_restart_body(runtime: Path, scenario: str) -> str:
    return f"""
$script:events = [Collections.Generic.List[string]]::new()
$script:scenario = '{scenario}'
$script:phase = 'initial'
$script:config = [pscustomobject]@{{
    launcher_id = 'fixture-owner'; comfy_root = 'C:\\portable'; comfy_host = '127.0.0.1'; comfy_port = 8188
    comfy_disable_compiler = ($script:scenario -in @('compiler-enabled', 'post-compiler-missing'))
    comfy_extra_model_paths = [pscustomobject]@{{ checkpoints = 'C:\\models' }}
}}
$script:state = [pscustomobject]@{{
    launcher_id = 'fixture-owner'
    components = [pscustomobject]@{{
        comfy = [pscustomobject]@{{
            owned = $true; status = 'running'; pid = 73103; root_pid = 73103; marker = 'C:\\portable'
            root_identity = [pscustomobject]@{{ pid = 73103; creation_date = 'fixture'; executable = 'C:\\portable\\python_embeded\\python.exe'; command_line = 'python -s ComfyUI\\main.py' }}
        }}
        api = 'keep-api'; worker = 'keep-worker'; postgres = 'keep-postgres'; iib = 'keep-iib'; caddy = 'keep-caddy'
    }}
}}
if ($script:scenario -eq 'foreign') {{ $script:state.components.comfy.owned = $false }}
if ($script:scenario -eq 'identity') {{ $script:state.components.comfy.root_identity.pid = 73104 }}
function Assert-StartNotCanceled {{}}
function Get-Config {{ return $script:config }}
function Load-State {{ return $script:state }}
function Get-PythonPath {{ return 'C:\\test\\python.exe' }}
function Get-ManagedProcess {{ param($Component); if ($script:scenario -eq 'identity' -or ($script:scenario -eq 'post-dead' -and $script:phase -eq 'post')) {{ return $null }}; return 'owned-process' }}
function New-ComfySupplementaryPathsConfig($Config) {{
    $script:events.Add('prevalidate')
    if ($script:scenario -eq 'invalid-config') {{ throw 'invalid fixture config' }}
    return 'C:\\owned-extra-model-paths.yaml'
}}
function Assert-ComfyRestartIdle($Config, $PythonPath) {{
    $script:events.Add('active-run-check')
    if ($script:scenario -eq 'active') {{ throw 'active Run' }}
    $script:events.Add('comfy-queue-check')
    if ($script:scenario -eq 'comfy-busy') {{ throw 'Comfy queue busy' }}
}}
function Stop-Component($Name, $Component) {{
    if ($Name -ne 'comfy') {{ throw 'unexpected stop target' }}
    $script:events.Add('stop:comfy')
}}
function Save-State($State) {{ $script:events.Add('save') }}
function Ensure-Comfy($Config, $State) {{
    if ($null -eq $Config.comfy_extra_model_paths) {{ throw 'supplementary config was dropped' }}
    $script:events.Add('ensure-comfy')
    $script:phase = 'post'
    if ($script:scenario -eq 'post-failed') {{
        $State.components.comfy = [pscustomobject]@{{ owned = $false; status = 'failed'; pid = 0; root_pid = 0; marker = 'C:\\portable' }}
        return
    }}
    $commandLine = 'python -s ComfyUI\\main.py'
    if ([bool]$Config.comfy_disable_compiler -and $script:scenario -ne 'post-compiler-missing') {{
        $commandLine += ' --disable-comfy-compiler'
    }}
    $State.components.comfy = [pscustomobject]@{{
        owned = $true; status = 'starting'; pid = 73104; root_pid = 73104; marker = 'C:\\portable'
        disable_comfy_compiler = [bool]$Config.comfy_disable_compiler
        root_identity = [pscustomobject]@{{ pid = 73104; creation_date = 'restarted'; executable = 'C:\\portable\\python_embeded\\python.exe'; command_line = $commandLine }}
    }}
}}
function Write-ControlSurface($Config, $State, $FailureReason) {{ $script:events.Add('status') }}
$success = $true
$script:errorMessage = ''
try {{ Restart-Comfy }} catch {{ $success = $false; $script:errorMessage = $_.Exception.Message }}
[ordered]@{{
    success = $success
    error = [string]$script:errorMessage
    events = @($script:events.ToArray())
    comfy = $script:state.components.comfy
    api = $script:state.components.api
    worker = $script:state.components.worker
}} | ConvertTo-Json -Compress
"""


def _markers(result: subprocess.CompletedProcess[str]) -> dict[str, str]:
    markers: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            markers[key] = value
    return markers


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
def test_script_keeps_opaque_default_and_adds_owned_python_contract() -> None:
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    comfy = source.split("function Ensure-Comfy", 1)[1].split("function Test-IibConfiguredEnabled", 1)[0]
    assert "comfy_extra_model_paths" in source
    assert "comfy-extra-model-paths.yaml" in source
    assert "python_embeded\\python.exe" in comfy
    assert "PYTHONIOENCODING = 'utf-8'" in comfy
    assert "PYTHONUTF8 = '1'" in comfy
    assert "--windows-standalone-build" in comfy
    assert "--enable-manager" in comfy
    assert "--extra-model-paths-config" in comfy
    assert "Start-BackgroundProcess $cmd @('/d', '/c', $launcher, '<', 'NUL') $comfyEnvironment" in comfy
    assert "Stop-ProcessTreeForCancellation ([int]$started.Id) $identity" in comfy
    assert "Test-StopRequested" in comfy


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
@pytest.mark.parametrize("variant", ["gpu", "cpu"])
def test_owned_yaml_and_python_args_use_fake_portable(isolated_runtime: Path, variant: str) -> None:
    result = _run_powershell(isolated_runtime, _fake_ensure_body(isolated_runtime, variant=variant), SHELLS[0])
    assert result.returncode == 0, result.stdout + result.stderr
    markers = _markers(result)
    assert markers["THROWN"] == "False"
    assert markers["CAPTURE_FILE"].endswith("python_embeded\\python.exe")
    args = markers["CAPTURE_ARGS"].split("|")
    assert args[:2] == ["-s", "ComfyUI\\main.py"]
    if variant == "cpu":
        assert "--cpu" in args
    else:
        assert "--cpu" not in args
    assert args[-2] == "--extra-model-paths-config"
    assert args[-1].endswith("owned-extra-model-paths.yaml")
    assert markers["CAPTURE_ENV_KEYS"] == "BROWSER|PYTHONIOENCODING|PYTHONUTF8"
    assert markers["YAML_EXISTS"] == "True"
    assert "workbench_owned_checkpoints_1:" in markers["YAML"]
    assert "checkpoints: '.'" in markers["YAML"]
    assert "run_nvidia_gpu.bat" not in markers["YAML"]
    assert markers["CLEANUP_COUNT"] == "0"


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
def test_comfy_compiler_flag_defaults_off_and_is_opt_in_only_for_owned_python(isolated_runtime: Path) -> None:
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    config_source = source.split("function New-Config", 1)[1]
    migration = config_source.split("        $add = @{", 1)[1].split("\n        }", 1)[0]
    fresh = config_source.split("    $config = [ordered]@{", 1)[1].split("\n    }", 1)[0]
    assert "comfy_disable_compiler = $false" in migration
    assert "comfy_disable_compiler = $false" in fresh
    assert "Get-RuntimeProperty $Config 'comfy_disable_compiler' $false" in source

    def ensure(compiler_setting: bool | None, *, configured_paths: bool = True) -> dict[str, str]:
        result = _run_powershell(
            isolated_runtime,
            _fake_ensure_body(
                isolated_runtime,
                config=configured_paths,
                compiler_setting=compiler_setting,
            ),
            SHELLS[0],
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return _markers(result)

    for setting in (None, False):
        markers = ensure(setting)
        assert "--disable-comfy-compiler" not in markers["CAPTURE_ARGS"].split("|")

    enabled = ensure(True)
    args = enabled["CAPTURE_ARGS"].split("|")
    assert args.count("--disable-comfy-compiler") == 1
    assert enabled["CAPTURE_FILE"].endswith("python_embeded\\python.exe")

    batch_opt_in = ensure(True, configured_paths=False)
    assert batch_opt_in["CAPTURE_FILE"] == ""
    assert batch_opt_in["STATE_FAILURE_CODE"] == "compiler_flag_requires_direct_python"


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
@pytest.mark.parametrize("configured_paths", [True, False])
def test_external_models_directory_is_forwarded_to_portable_python(isolated_runtime: Path, configured_paths: bool) -> None:
    result = _run_powershell(isolated_runtime, _fake_ensure_body(
        isolated_runtime, config=configured_paths, external_models=True), SHELLS[0])
    assert result.returncode == 0, result.stdout + result.stderr
    markers = _markers(result)
    assert markers["THROWN"] == "False"
    assert markers["CAPTURE_FILE"].endswith("python_embeded\\python.exe")
    args = markers["CAPTURE_ARGS"].split("|")
    assert args[-2:] == ["--models-directory", str(isolated_runtime / "models")]
    assert ("--extra-model-paths-config" in args) is configured_paths


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
def test_unconfigured_path_keeps_opaque_bat_and_does_not_create_yaml(isolated_runtime: Path) -> None:
    result = _run_powershell(isolated_runtime, _fake_ensure_body(isolated_runtime, config=False), SHELLS[0])
    assert result.returncode == 0, result.stdout + result.stderr
    markers = _markers(result)
    assert markers["THROWN"] == "False"
    assert markers["CAPTURE_FILE"].endswith("cmd.exe")
    assert markers["CAPTURE_ARGS"].endswith("run_nvidia_gpu.bat|<|NUL")
    assert markers["CAPTURE_ENV_KEYS"] == "BROWSER"
    assert markers["YAML_EXISTS"] == "False"


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
def test_identity_failure_cleans_fake_tree_and_cancel_reuses_cleanup(isolated_runtime: Path) -> None:
    identity_result = _run_powershell(
        isolated_runtime,
        _fake_ensure_body(isolated_runtime, identity="foreign"),
        SHELLS[0],
    )
    assert identity_result.returncode == 0, identity_result.stdout + identity_result.stderr
    identity_markers = _markers(identity_result)
    assert identity_markers["CLEANUP_COUNT"] == "1"
    assert identity_markers["STATE_OWNED"] == "False"
    assert identity_markers["STATE_STATUS"] == "failed"

    cancel_result = _run_powershell(
        isolated_runtime,
        _fake_ensure_body(isolated_runtime, cancel=True),
        SHELLS[0],
    )
    assert cancel_result.returncode == 0, cancel_result.stdout + cancel_result.stderr
    cancel_markers = _markers(cancel_result)
    assert cancel_markers["THROWN"] == "True"
    assert cancel_markers["CLEANUP_COUNT"] == "1"


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
def test_invalid_directory_reference_is_fail_closed(isolated_runtime: Path) -> None:
    body = f"""
$missing = Join-Path {_ps_literal(isolated_runtime)} 'does-not-exist'
$bad = [pscustomobject]@{{ comfy_extra_model_paths = [pscustomobject]@{{ checkpoints = $missing }} }}
$rejected = $false
try {{ New-ComfySupplementaryPathsConfig $bad | Out-Null }} catch {{ $rejected = $true }}
if (-not $rejected) {{ throw 'invalid directory reference was accepted' }}
Write-Output 'REJECTED=True'
"""
    result = _run_powershell(isolated_runtime, body, SHELLS[0])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "REJECTED=True" in result.stdout


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
def test_restart_comfy_dispatch_uses_lock_and_preserves_other_services() -> None:
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    restart = source.split("function Restart-Comfy", 1)[1].split("function Restart-Worker", 1)[0]
    assert "Assert-ComfyRestartIdle $config $python" in restart
    assert "New-ComfySupplementaryPathsConfig $config" in restart
    assert "Stop-Component 'comfy' $comfy" in restart
    assert "Ensure-Comfy $config $state" in restart
    assert "ComfyUI再起動後のowned live stateを確認できません" in restart
    assert "Ensure-Api" not in restart
    assert "Ensure-Worker" not in restart
    dispatch = source.split("} elseif ($Action -eq 'restart-comfy')", 1)[1].split("} elseif ($Action -eq 'api-start-existing')", 1)[0]
    assert "Acquire-Lock" in dispatch
    assert "Import-RootEnvironment" in dispatch
    assert "Restart-Comfy" in dispatch


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
@pytest.mark.parametrize(
    "scenario",
    [
        "success", "active", "comfy-busy", "foreign", "identity", "invalid-config",
        "post-failed", "post-dead", "compiler-enabled", "post-compiler-missing",
    ],
)
def test_restart_comfy_fake_boundaries_do_not_touch_other_services(
    isolated_runtime: Path, scenario: str,
) -> None:
    result = _run_powershell(isolated_runtime, _fake_restart_body(isolated_runtime, scenario), SHELLS[0])
    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout.strip())
    assert payload["api"] == "keep-api"
    assert payload["worker"] == "keep-worker"
    expected = {
        "success": True,
        "active": False,
        "comfy-busy": False,
        "foreign": False,
        "identity": False,
        "invalid-config": False,
        "post-failed": False,
        "post-dead": False,
        "compiler-enabled": True,
        "post-compiler-missing": False,
    }
    expected_events = {
        "success": ["prevalidate", "active-run-check", "comfy-queue-check", "stop:comfy", "save", "ensure-comfy", "save", "status"],
        "active": ["prevalidate", "active-run-check"],
        "comfy-busy": ["prevalidate", "active-run-check", "comfy-queue-check"],
        "foreign": [],
        "identity": [],
        "invalid-config": ["prevalidate"],
        "post-failed": ["prevalidate", "active-run-check", "comfy-queue-check", "stop:comfy", "save", "ensure-comfy", "save"],
        "post-dead": ["prevalidate", "active-run-check", "comfy-queue-check", "stop:comfy", "save", "ensure-comfy", "save"],
        "compiler-enabled": ["prevalidate", "active-run-check", "comfy-queue-check", "stop:comfy", "save", "ensure-comfy", "save", "status"],
        "post-compiler-missing": ["prevalidate", "active-run-check", "comfy-queue-check", "stop:comfy", "save", "ensure-comfy", "save"],
    }
    assert payload["success"] == expected[scenario], f"{payload['error']} {payload['comfy']!r}"
    assert payload["events"] == expected_events[scenario]
    if scenario in {"success", "compiler-enabled"}:
        assert payload["comfy"]["owned"] is True
        assert payload["comfy"]["status"] == "starting"
        assert payload["comfy"]["disable_comfy_compiler"] is (scenario == "compiler-enabled")
        assert ("--disable-comfy-compiler" in payload["comfy"]["root_identity"]["command_line"]) is (
            scenario == "compiler-enabled"
        )
    else:
        assert isinstance(payload["comfy"], dict)


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
@pytest.mark.parametrize("scenario,expected_exit", [("success", 0), ("invalid-config", 1), ("post-failed", 1), ("post-dead", 1)])
def test_restart_comfy_full_action_reports_invalid_or_failed_restart(
    isolated_runtime: Path, scenario: str, expected_exit: int,
) -> None:
    result = _run_full_restart_action(isolated_runtime, scenario)
    assert result.returncode == expected_exit, result.stdout + result.stderr
    receipt = json.loads(result.stdout.strip())
    if scenario == "success":
        assert receipt["comfy"]["owned"] is True
    else:
        assert receipt["events"]


@pytest.mark.skipif(not SHELLS, reason="PowerShell is required for the launcher fixture")
@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize(
    "payload,expected_ok,error_fragment",
    [
        ('{"queue_running":[],"queue_pending":[]}', True, ""),
        ('{"running":[],"pending":[]}', True, ""),
        ('{"queue_running":[{"prompt_id":"fixture"}],"queue_pending":[]}', False, "busy"),
        ('{"queue_running":[]}', False, "invalid"),
        ('{"queue_running":[],"queue_pending":"bad"}', False, "invalid"),
        ('{"queue_running":{},"queue_pending":[]}', False, "invalid"),
    ],
)
def test_comfy_queue_probe_accepts_empty_lists_and_rejects_malformed_shapes(
    isolated_runtime: Path, shell: str, payload: str, expected_ok: bool, error_fragment: str,
) -> None:
    body = f"""
$script:queuePayload = ConvertFrom-Json {_ps_literal(payload)}
function Invoke-RestMethod {{
    param([string]$Uri, [string]$Method, [int]$TimeoutSec, [string]$ErrorAction)
    return $script:queuePayload
}}
$config = [pscustomobject]@{{ comfy_host = '127.0.0.1'; comfy_port = 8188 }}
$ok = $false
$message = ''
try {{ Assert-ComfyQueueIdle $config; $ok = $true }} catch {{ $message = $_.Exception.Message }}
Write-Output ("OK=" + $ok)
Write-Output ("ERROR=" + $message)
"""
    result = _run_powershell(isolated_runtime, body, shell)
    assert result.returncode == 0, result.stdout + result.stderr
    markers = _markers(result)
    assert markers["OK"] == str(expected_ok)
    if error_fragment:
        assert error_fragment in markers["ERROR"].lower()
    else:
        assert markers["ERROR"] == ""
