from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def read_launcher() -> str:
    return (ROOT / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8")


def test_local_direct_has_an_independent_action_and_is_default_off() -> None:
    launcher = read_launcher()
    assert "'local-start'" in launcher
    assert "'local-stop'" in launcher
    assert "local_direct_enabled = $false" in launcher
    assert "local_api_port = 18073" in launcher
    assert "local_tls_certfile = ''" in launcher
    assert "local_tls_keyfile = ''" in launcher

    action = launcher.split("} elseif ($Action -eq 'local-start')", 1)[1].split(
        "} elseif ($Action -eq 'local-stop')", 1
    )[0]
    assert "Start-LocalApi" in action
    assert "Start-All" not in action
    assert "Ensure-Postgres" not in action
    assert "Invoke-Migrations" not in action
    assert "auth_bootstrap" not in action
    assert "Ensure-Worker" not in action
    assert "Ensure-Comfy" not in action


def test_normal_start_no_longer_routes_through_the_local_cookie_listener() -> None:
    # The credential-free direct entry replaced the local cookie exception.
    # Start-All never starts local_api or opens the loopback cookie flow.
    launcher = read_launcher()
    start = launcher.split("function Start-All", 1)[1].split("function Show-Status", 1)[0]
    assert "Ensure-LocalApi" not in start
    assert "openLocalDirect" not in start
    assert "Assert-LocalDirectStartupConfig" not in start
    assert "$browserUrl = Get-DirectEntryUrl $config" in start
    assert "Start-Process $browserUrl" in start
    assert "$publicUrl = \"https://$($config.site_host):$($config.caddy_port)\"" in start



def test_local_direct_preflight_fails_closed_for_missing_tls_mapping_or_partial_binding() -> None:
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for synthetic local-direct preflight coverage")
    command = r'''
$sourcePath = (Resolve-Path -LiteralPath 'scripts/generation-studio.ps1').Path
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($sourcePath, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -gt 0) { throw 'launcher parse failed' }
foreach ($name in @('Get-NonSecretSetting', 'Get-LocalApiPort', 'Get-LocalApiTlsPath', 'Get-LocalIdentity', 'Get-TrustedLocalAuthBinding', 'Get-LocalAuthBinding', 'Get-LocalApiArguments', 'Assert-LocalDirectStartupConfig')) {
    $functionAst = @($ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true))[0]
    if ($null -eq $functionAst) { throw "missing $name" }
    Invoke-Expression $functionAst.Extent.Text
}
foreach ($name in @('GENERATION_STUDIO_LOCAL_TLS_CERTFILE', 'GENERATION_STUDIO_LOCAL_TLS_KEYFILE', 'GENERATION_STUDIO_LOCAL_PRINCIPAL_ID', 'GENERATION_STUDIO_LOCAL_WORKSPACE_ID', 'GENERATION_STUDIO_LOCAL_PROJECT_ID')) {
    [Environment]::SetEnvironmentVariable($name, $null, 'Process')
}
$valid = [pscustomobject]@{
    local_api_port = 18073
    local_tls_certfile = $sourcePath
    local_tls_keyfile = $sourcePath
    local_principal_id = 'prn_local_auth_test01'
    local_workspace_id = 'wsp_local_auth_test01'
    local_project_id = 'prj_local_auth_test01'
    local_auth_service = ''
    local_auth_audience = ''
}
$validAccepted = $true
try { Assert-LocalDirectStartupConfig $valid } catch { $validAccepted = $false }
$missingCert = $valid | Select-Object *
$missingCert.local_tls_certfile = 'C:\synthetic-missing\cert.pem'
$missingCertRejected = $false
try { Assert-LocalDirectStartupConfig $missingCert } catch { $missingCertRejected = $true }
$missingMapping = $valid | Select-Object *
$missingMapping.local_project_id = ''
$missingMappingRejected = $false
try { Assert-LocalDirectStartupConfig $missingMapping } catch { $missingMappingRejected = $true }
$partialBinding = $valid | Select-Object *
$partialBinding.local_auth_service = 'synthetic73'
$partialBindingRejected = $false
try { Assert-LocalDirectStartupConfig $partialBinding } catch { $partialBindingRejected = $true }
[pscustomobject]@{ valid_accepted = $validAccepted; missing_cert_rejected = $missingCertRejected; missing_mapping_rejected = $missingMappingRejected; partial_binding_rejected = $partialBindingRejected } | ConvertTo-Json -Compress
'''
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
    assert json.loads(completed.stdout.strip()) == {
        "valid_accepted": True,
        "missing_cert_rejected": True,
        "missing_mapping_rejected": True,
        "partial_binding_rejected": True,
    }


def test_local_api_is_loopback_tls_only_and_uses_existing_scope_ids() -> None:
    launcher = read_launcher()
    local = launcher.split("function Ensure-LocalApi", 1)[1].split(
        "function Ensure-Worker", 1
    )[0]
    assert "'127.0.0.1'" in local
    assert "Wait-Listening" in local
    assert "New-OpaqueId" not in local
    assert "GENERATION_STUDIO_BOOTSTRAP_TOKEN" not in local
    assert "GENERATION_STUDIO_AOITALK" not in local

    arguments = launcher.split("function Get-LocalApiArguments", 1)[1].split(
        "function Get-LocalApiEnvironment", 1
    )[0]
    assert "apps.api.local_main:app" in arguments
    assert "'--no-proxy-headers'" in arguments
    assert "'--ssl-certfile'" in arguments
    assert "'--ssl-keyfile'" in arguments

    environment = launcher.split("function Get-LocalApiEnvironment", 1)[1].split(
        "function Get-ChildEnvironment", 1
    )[0]
    assert "Get-DatabaseUrl $Config -ConfigOnly" in environment
    assert "GENERATION_STUDIO_COMFY_URL = \"http://$($Config.comfy_host):$([int]$Config.comfy_port)\"" in environment
    assert "GENERATION_STUDIO_COMFY_ALLOWED_HOSTS = \"$($Config.comfy_host),localhost\"" in environment
    assert "GENERATION_STUDIO_COMFY_ROOT = [string]$Config.comfy_root" in environment
    assert "GENERATION_STUDIO_CAS_ROOT = [string]$Config.cas_root" in environment
    assert "GENERATION_STUDIO_IMAGE_PROVIDER_ID" in environment
    assert "GENERATION_STUDIO_IMAGE_MODEL_ID" in environment
    assert "GENERATION_STUDIO_BOOTSTRAP_TOKEN" not in environment
    assert "OPENAI_API_KEY" not in environment
    assert "GENERATION_STUDIO_TOKEN_PEPPER" in environment
    assert "PYTHONPATH = [IO.Path]::GetFullPath((Join-Path $RepoRoot 'packages'))" in environment
    assert "GENERATION_STUDIO_LOCAL_PRINCIPAL_ID" in environment
    assert "GENERATION_STUDIO_LOCAL_WORKSPACE_ID" in environment
    assert "GENERATION_STUDIO_LOCAL_PROJECT_ID" in environment
    assert "GENERATION_STUDIO_LOCAL_AUTH_SERVICE" in environment
    assert "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE" in environment
    assert "function Get-TrustedLocalAuthBinding" in launcher
    assert "Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_AUTH_SERVICE'" not in environment
    assert "Get-NonSecretSetting $Config 'GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE'" not in environment
    assert "GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP = 'false'" in environment
    assert "GENERATION_STUDIO_LOCAL_API_PORT = [string](Get-LocalApiPort $Config)" in environment
    assert "GENERATION_STUDIO_PROCESS_ENTRYPOINT = 'local'" in environment
    assert "GENERATION_STUDIO_LOCAL_FRONTEND_ROOT" in environment

    for alias in (
        "GENERATION_STUDIO_LOCAL_AUTH_ENABLED",
        "GENERATION_STUDIO_LOCAL_ENABLED",
        "GENERATION_STUDIO_LOCAL_PORT",
        "GENERATION_STUDIO_LOCAL_FRONTEND_DIST",
    ):
        assert alias not in environment


def test_local_component_uses_existing_owner_lifecycle() -> None:
    launcher = read_launcher()
    assert "Start-Managed 'local_api'" in launcher
    assert "Stop-Component 'local_api'" in launcher
    assert "($Name -eq 'local_api')" in launcher.split("function Stop-Component", 1)[1].split("function Stop-All", 1)[0]
    assert "foreach ($name in @('caddy', 'worker', 'api', 'direct_api', 'local_api'" in launcher
    assert "local_api = $null" in launcher
    stop = launcher.split("function Stop-LocalApi", 1)[1].split("function Start-All", 1)[0]
    assert "@('postgres', 'comfy', 'iib', 'api', 'direct_api', 'worker', 'caddy')" in stop


def test_local_start_reads_existing_config_without_materializing_bootstrap_values() -> None:
    launcher = read_launcher()
    start = launcher.split("function Start-LocalApi", 1)[1].split("function Stop-LocalApi", 1)[0]
    assert "Get-Config" in start
    assert "New-Config" not in start
    assert "Write-JsonAtomic" not in start
    assert "New-RandomHex" not in start
    assert "Get-ChildEnvironment" not in start


def test_isolated_environment_drops_unlisted_secrets_and_preserves_public_default() -> None:
    launcher = read_launcher()
    start_managed = launcher.split("function Start-Managed", 1)[1].split("function Get-ManagedProcess", 1)[0]
    assert "[switch]$IsolatedEnvironment" in start_managed
    assert "ProcessStartInfo" in start_managed
    assert "Environment.Clear()" in start_managed
    assert "EnvironmentVariables.Clear()" in start_managed
    assert "UseShellExecute = $false" in start_managed
    assert "CreateNoWindow = $true" in start_managed
    assert "isolated_process_runner.py" in start_managed
    assert "add_OutputDataReceived" not in start_managed
    assert "BeginOutputReadLine" not in start_managed
    assert "-IsolatedEnvironment" in launcher.split("function Ensure-LocalApi", 1)[1].split("function Ensure-Worker", 1)[0]
    assert "-IsolatedEnvironment" not in launcher.split("function Ensure-Api", 1)[1].split("function Ensure-LocalApi", 1)[0]
    assert "-IsolatedEnvironment" not in launcher.split("function Ensure-Worker", 1)[1].split("function Ensure-Caddy", 1)[0]

    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for isolated environment synthetic coverage")
    command = r'''
$sourcePath = (Resolve-Path -LiteralPath 'scripts/generation-studio.ps1').Path
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($sourcePath, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -gt 0) { throw 'launcher parse failed' }
$script:ProviderEnvironmentNames = @('OPENAI_API_KEY')
$script:AoiTalkEnvironmentNames = @(
    'GENERATION_STUDIO_AOITALK_AUTH_ENABLED',
    'GENERATION_STUDIO_AOITALK_AUTH_ISSUER',
    'GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID',
    'GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE',
    'GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI',
    'GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE',
    'GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE',
    'GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH'
)
foreach ($name in @('Get-SanitizedChildEnvironment', 'Get-IsolatedProcessEnvironment')) {
    $functionAst = @($ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true))[0]
    if ($null -eq $functionAst) { throw "missing $name" }
    Invoke-Expression $functionAst.Extent.Text
}
[Environment]::SetEnvironmentVariable('OPENAI_API_KEY', 'synthetic-secret', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_AOITALK_AUTH_ENABLED', 'true', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE', 'C:\owner-only\client-secret.txt', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_UNLISTED_SECRET', 'synthetic-secret', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_LOCAL_AUTH_SERVICE', 'parent-service', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE', 'parent-audience', 'Process')
[Environment]::SetEnvironmentVariable('PYTHONPATH', 'synthetic-pythonpath', 'Process')
[Environment]::SetEnvironmentVariable('PYTHONHOME', 'synthetic-pythonhome', 'Process')
[Environment]::SetEnvironmentVariable('VIRTUAL_ENV', 'synthetic-venv', 'Process')
$explicit = @{ GENERATION_STUDIO_LOCAL_DIRECT_ENABLED = 'true'; GENERATION_STUDIO_PROCESS_ENTRYPOINT = 'local'; PYTHONPATH = 'C:\repo\packages'; GENERATION_STUDIO_LOCAL_AUTH_SERVICE = 'receiver73'; GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE = 'urn:aoi:local'; GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE = 'C:\owner-only\client-secret.txt' }
$isolated = Get-IsolatedProcessEnvironment $explicit
$public = Get-SanitizedChildEnvironment @{}
[pscustomobject]@{
    isolated_openai = $isolated.ContainsKey('OPENAI_API_KEY')
    isolated_unlisted = $isolated.ContainsKey('GENERATION_STUDIO_UNLISTED_SECRET')
    isolated_pythonpath = $isolated['PYTHONPATH']
    isolated_pythonhome = $isolated.ContainsKey('PYTHONHOME')
    isolated_virtual_env = $isolated.ContainsKey('VIRTUAL_ENV')
    isolated_aoitalk = $isolated.ContainsKey('GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE')
    isolated_marker = $isolated['GENERATION_STUDIO_PROCESS_ENTRYPOINT']
    isolated_auth_service = $isolated['GENERATION_STUDIO_LOCAL_AUTH_SERVICE']
    isolated_auth_audience = $isolated['GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE']
    parent_auth_service = [Environment]::GetEnvironmentVariable('GENERATION_STUDIO_LOCAL_AUTH_SERVICE', 'Process')
    parent_auth_audience = [Environment]::GetEnvironmentVariable('GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE', 'Process')
    public_openai = $public['OPENAI_API_KEY']
} | ConvertTo-Json -Compress
'''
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
    assert json.loads(completed.stdout.strip()) == {
        "isolated_openai": False,
        "isolated_unlisted": False,
        "isolated_pythonpath": "C:\\repo\\packages",
        "isolated_pythonhome": False,
        "isolated_virtual_env": False,
        "isolated_aoitalk": False,
        "isolated_marker": "local",
        "isolated_auth_service": "receiver73",
        "isolated_auth_audience": "urn:aoi:local",
        "parent_auth_service": "parent-service",
        "parent_auth_audience": "parent-audience",
        "public_openai": "",
    }


def test_isolated_process_runner_redirects_synthetic_output_without_powershell_callbacks(tmp_path: Path) -> None:
    runner = ROOT / "scripts" / "isolated_process_runner.py"
    stdout_path = tmp_path / "child.stdout.log"
    stderr_path = tmp_path / "child.stderr.log"
    child_code = "import sys; print('synthetic stdout'); print('synthetic stderr', file=sys.stderr); raise SystemExit(23)"
    startupinfo = None
    creationflags = 0
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
        creationflags = subprocess.CREATE_NO_WINDOW
    completed = subprocess.run(
        [
            sys.executable,
            str(runner),
            str(stdout_path),
            str(stderr_path),
            "--",
            sys.executable,
            "-c",
            child_code,
        ],
        cwd=str(ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        startupinfo=startupinfo,
        creationflags=creationflags,
    )
    assert completed.returncode == 23
    assert completed.stdout == ""
    assert completed.stderr == ""
    assert stdout_path.read_text(encoding="utf-8") == "synthetic stdout\n"
    assert stderr_path.read_text(encoding="utf-8") == "synthetic stderr\n"


def test_local_auth_binding_comes_only_from_trusted_config_in_the_isolated_child() -> None:
    shell = shutil.which("pwsh") or shutil.which("powershell")
    if shell is None:
        pytest.skip("PowerShell is required for local auth environment synthetic coverage")
    command = r'''
$sourcePath = (Resolve-Path -LiteralPath 'scripts/generation-studio.ps1').Path
$tokens = $null
$parseErrors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($sourcePath, [ref]$tokens, [ref]$parseErrors)
if ($parseErrors.Count -gt 0) { throw 'launcher parse failed' }
$script:RepoRoot = (Resolve-Path -LiteralPath '.').Path
foreach ($name in @('Resolve-RepoPath', 'Get-DatabaseUrl', 'Get-NonSecretSetting', 'Get-LocalApiPort', 'Get-LocalIdentity', 'Get-TrustedLocalAuthBinding', 'Get-LocalAuthBinding', 'Get-LocalApiEnvironment', 'Get-IsolatedProcessEnvironment')) {
    $functionAst = @($ast.Find({ param($node) $node -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $node.Name -eq $name }, $true))[0]
    if ($null -eq $functionAst) { throw "missing $name" }
    Invoke-Expression $functionAst.Extent.Text
}
$config = [pscustomobject]@{
    database = [pscustomobject]@{ host = '127.0.0.1'; port = 55432; name = 'generation_studio'; user = 'generation_studio'; password = 'synthetic-password' }
    token_pepper = 'synthetic-pepper'
    comfy_host = '127.0.0.1'
    comfy_port = 18188
    comfy_root = 'C:\synthetic-comfy'
    cas_root = 'C:\synthetic-cas'
    image_provider_id = 'synthetic-provider'
    image_model_id = 'synthetic-image-model'
    local_api_port = 18073
    local_frontend_root = (Join-Path $script:RepoRoot 'apps\web\dist')
    local_principal_id = 'prn_local_cookie01'
    local_workspace_id = 'wsp_local_cookie01'
    local_project_id = 'prj_local_cookie01'
    local_auth_service = ''
    local_auth_audience = ''
}
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_LOCAL_AUTH_SERVICE', 'parent-service', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE', 'parent-audience', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_COMFY_URL', 'http://192.0.2.55:8188', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_COMFY_ALLOWED_HOSTS', '*', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_COMFY_ROOT', 'C:\parent-untrusted-comfy', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_BOOTSTRAP_TOKEN', 'parent-bootstrap', 'Process')
[Environment]::SetEnvironmentVariable('OPENAI_API_KEY', 'parent-secret', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_AOITALK_AUTH_ENABLED', 'true', 'Process')
[Environment]::SetEnvironmentVariable('GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE', 'C:\owner-only\client-secret.txt', 'Process')
$defaultMap = Get-LocalApiEnvironment $config
$pairConfig = $config | Select-Object *
$pairConfig.local_auth_service = 'receiver73'
$pairConfig.local_auth_audience = 'urn:aoi:local'
$pairMap = Get-LocalApiEnvironment $pairConfig
$isolated = Get-IsolatedProcessEnvironment $pairMap
[pscustomobject]@{
    default_auth_service = $defaultMap.ContainsKey('GENERATION_STUDIO_LOCAL_AUTH_SERVICE')
    default_auth_audience = $defaultMap.ContainsKey('GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE')
    pair_auth_service = $pairMap['GENERATION_STUDIO_LOCAL_AUTH_SERVICE']
    pair_auth_audience = $pairMap['GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE']
    pair_comfy_url = $pairMap['GENERATION_STUDIO_COMFY_URL']
    pair_comfy_allowed_hosts = $pairMap['GENERATION_STUDIO_COMFY_ALLOWED_HOSTS']
    pair_comfy_root = $pairMap['GENERATION_STUDIO_COMFY_ROOT']
    pair_cas_root = $pairMap['GENERATION_STUDIO_CAS_ROOT']
    pair_image_provider = $pairMap['GENERATION_STUDIO_IMAGE_PROVIDER_ID']
    pair_image_model = $pairMap['GENERATION_STUDIO_IMAGE_MODEL_ID']
    isolated_auth_service = $isolated['GENERATION_STUDIO_LOCAL_AUTH_SERVICE']
    isolated_auth_audience = $isolated['GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE']
    inherited_bootstrap = $isolated.ContainsKey('GENERATION_STUDIO_BOOTSTRAP_TOKEN')
    inherited_provider = $isolated.ContainsKey('OPENAI_API_KEY')
    inherited_aoitalk = $isolated.ContainsKey('GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE')
} | ConvertTo-Json -Compress
'''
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
    assert json.loads(completed.stdout.strip()) == {
        "default_auth_service": False,
        "default_auth_audience": False,
        "pair_auth_service": "receiver73",
        "pair_auth_audience": "urn:aoi:local",
        "pair_comfy_url": "http://127.0.0.1:18188",
        "pair_comfy_allowed_hosts": "127.0.0.1,localhost",
        "pair_comfy_root": "C:\\synthetic-comfy",
        "pair_cas_root": "C:\\synthetic-cas",
        "pair_image_provider": "synthetic-provider",
        "pair_image_model": "synthetic-image-model",
        "isolated_auth_service": "receiver73",
        "isolated_auth_audience": "urn:aoi:local",
        "inherited_bootstrap": False,
        "inherited_provider": False,
        "inherited_aoitalk": False,
    }
