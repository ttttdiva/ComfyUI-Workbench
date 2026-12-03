"""既存PostgreSQLに対するAPI単独復旧のlauncher契約を検証する。"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHELLS = [path for name in ("pwsh", "powershell") if (path := shutil.which(name))]


STUBS = r'''
$script:Events = [Collections.Generic.List[string]]::new()
$script:PostgresIdentityCalls = 0
$script:Config = [pscustomobject]@{
    launcher_id = 'test-owner'
    api_host = '127.0.0.1'; api_port = 8000
    database = [pscustomobject]@{ host = '127.0.0.1'; port = 56432; name = 'generation_studio'; user = 'generation_studio'; cluster_root = (Join-Path $RuntimeRoot 'runtime-postgres') }
}
$script:State = [pscustomobject]@{
    launcher_id = 'test-owner'; launcher_mode = 'backup-db'
    components = [pscustomobject]@{
        postgres = [pscustomobject]@{ owned = $true; port = 56432; cluster_root = (Join-Path $RuntimeRoot 'runtime-postgres') }
        api = [pscustomobject]@{ owned = $false; status = 'failed' }
        worker = [pscustomobject]@{ owned = $false; status = 'failed' }
        comfy = [pscustomobject]@{ owned = $false; status = 'failed' }
        iib = [pscustomobject]@{ owned = $false; status = 'failed' }
        caddy = [pscustomobject]@{ owned = $false; status = 'failed' }
    }
    ports = [pscustomobject]@{ postgres = 56432; api = 8000 }
}
switch ($env:API_RECOVERY_SCENARIO) {
    'wrong-owner' { $script:State.launcher_id = 'foreign-owner' }
    'wrong-mode' { $script:State.launcher_mode = 'interactive' }
    'duplicate' { $script:State.launcher_mode = 'api-recovery' }
    'missing-postgres' { $script:State.components.postgres = $null }
    'bad-api-host' { $script:Config.api_host = '0.0.0.0' }
    'bad-db-host' { $script:Config.database.host = 'localhost' }
    'bad-db-name' { $script:Config.database.name = 'other_database' }
    'bad-db-user' { $script:Config.database.user = 'other_user' }
    'bad-db-port' { $script:Config.database.port = 5432; $script:State.components.postgres.port = 5432 }
    'cluster-drift' { $script:State.components.postgres.cluster_root = 'other-postgres' }
    'port-drift' { $script:State.components.postgres.port = 56123 }
    'nonbool-owned' { $script:State.components.postgres.owned = 'true' }
}
function Import-RootEnvironment { $script:Events.Add('import-env') }
function Ensure-Directories { }
function Get-Config { return $script:Config }
function Load-State { return $script:State }
function Acquire-Lock {
    $value = [pscustomobject]@{}
    Add-Member -InputObject $value -MemberType ScriptMethod -Name Dispose -Value { $script:Events.Add('lock-dispose') }
    return $value
}
function Assert-BackupWritersStopped($Config, $State) {
    $script:Events.Add('writer-check')
    if ($env:API_RECOVERY_SCENARIO -in @('duplicate', 'live-writer')) { throw 'writer exists' }
}
function Get-PythonPath { return 'C:/test/python.exe' }
function Ensure-Postgres($Config, $State, [switch]$ExistingOnly) {
    if (-not $ExistingOnly) { throw 'existing-only was not requested' }
    $script:Events.Add('postgres-existing')
}
function Assert-StartNotCanceled { }
function Save-State($State) { $script:Events.Add('save') }
function Assert-RecoveryPostgresIdentity($Config, $State) {
    $script:Events.Add('postgres-identity')
    $script:PostgresIdentityCalls += 1
    if ($env:API_RECOVERY_SCENARIO -eq 'postgres-identity-drift-after-api' -and $script:PostgresIdentityCalls -ge 3) { throw 'postgres identity changed' }
}
function Assert-RecoveryApiIdentity($Config, $State) {
    $script:Events.Add('api-identity')
    if ($env:API_RECOVERY_SCENARIO -eq 'api-identity-drift') { throw 'api identity changed' }
}
function Ensure-Api($Config, $PythonPath, $State, [switch]$ExistingApiOnly) {
    if (-not $ExistingApiOnly) { throw 'existing-api-only was not requested' }
    $script:Events.Add('api-existing')
    if ($env:API_RECOVERY_SCENARIO -eq 'foreign-listener') { throw 'api listener is foreign' }
    $State.components.api = [pscustomobject]@{ owned = $true; status = 'running'; pid = 201; marker = 'apps.api.main' }
}
function Ensure-DirectApi($Config, $PythonPath, $State, [switch]$ExistingApiOnly) {
    if (-not $ExistingApiOnly) { throw 'existing-api-only was not requested for the direct API' }
    $script:Events.Add('direct-api-existing')
}
function Invoke-Migrations { throw 'migration must never run' }
function Ensure-Worker { throw 'worker must never run' }
function Ensure-Comfy { throw 'ComfyUI must never run' }
function Ensure-Iib { throw 'IIB must never run' }
function Ensure-Caddy { throw 'Caddy must never run' }
function Start-All { throw 'full start must never run' }
'''


def run_action(tmp_path: Path, shell: str, scenario: str):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    runtime = tmp_path / "runtime" / "generation-studio"
    runtime.mkdir(parents=True)
    (runtime / "config.json").write_text("{}", encoding="utf-8")
    source = (ROOT / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8-sig")
    source = source.replace("\n$lock = $null", STUBS + "\n$lock = $null", 1)
    source = source.replace(
        "\nexit $exitCode",
        "\n[ordered]@{ events = $script:Events.ToArray(); state = $script:State; exit_code = $exitCode } | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $RepoRoot 'receipt.json') -Encoding UTF8\nexit $exitCode",
        1,
    )
    script = scripts / "generation-studio.ps1"
    script.write_text(source, encoding="utf-8-sig")
    env = dict(os.environ)
    env["API_RECOVERY_SCENARIO"] = scenario
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-Action", "api-start-existing", "-NonInteractive"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    receipt_path = tmp_path / "receipt.json"
    assert receipt_path.exists(), result.stdout + result.stderr
    return result, json.loads(receipt_path.read_text(encoding="utf-8-sig"))


def run_missing_cluster_probe(tmp_path: Path, shell: str):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = (ROOT / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8-sig")
    stubs = r'''
$script:Outcome = ''
$script:CommandLookups = 0
$script:Config = [pscustomobject]@{
    database = [pscustomobject]@{
        host = '127.0.0.1'; port = 56432; cluster_root = (Join-Path $RuntimeRoot 'missing-postgres')
        name = 'generation_studio'; user = 'generation_studio'; password = 'test'; admin_user = 'postgres'; admin_password = 'test'
    }
}
$script:State = [pscustomobject]@{ components = [pscustomobject]@{ postgres = [pscustomobject]@{ owned = $true; port = 56432; cluster_root = (Join-Path $RuntimeRoot 'missing-postgres') } } }
function Get-Config { return $script:Config }
function Load-State { return $script:State }
function Get-CommandPath { $script:CommandLookups += 1; throw 'unexpected command lookup' }
function Save-State { throw 'state must not be written' }
function Show-Status {
    try { Ensure-Postgres $script:Config $script:State -ExistingOnly; $script:Outcome = 'unexpected-success' }
    catch { $script:Outcome = $_.Exception.Message }
}
'''
    source = source.replace("\n$lock = $null", stubs + "\n$lock = $null", 1)
    source = source.replace(
        "\nexit $exitCode",
        "\n[ordered]@{ outcome = $script:Outcome; command_lookups = $script:CommandLookups } | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath (Join-Path $RepoRoot 'receipt.json') -Encoding UTF8\nexit $exitCode",
        1,
    )
    script = scripts / "generation-studio.ps1"
    script.write_text(source, encoding="utf-8-sig")
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-Action", "status"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    receipt = json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8-sig"))
    return result, receipt


def run_api_environment_probe(tmp_path: Path, shell: str):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    source = (ROOT / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8-sig")
    stubs = r'''
$script:Captured = @{}
$script:Config = [pscustomobject]@{
    api_host = '127.0.0.1'; api_port = 8000
    database = [pscustomobject]@{ host = '127.0.0.1'; port = 56432; name = 'generation_studio'; user = 'generation_studio'; password = 'config-marker' }
    iib_host = '127.0.0.1'; iib_port = 7860; iib_base = '/iib'; iib_secret_key = 'test'
}
$script:State = [pscustomobject]@{ components = [pscustomobject]@{ api = $null; iib = $null } }
function Test-Listening { return $false }
function Get-ManagedProcess { return $null }
function Get-ChildEnvironment($Config, [bool]$IncludeProviderCredentials = $false) {
    return @{ GENERATION_STUDIO_DATABASE_URL = 'inherited-dsn'; GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP = 'inherited' }
}
function Start-Managed([string]$Name, [string]$FilePath, [string[]]$Arguments, [hashtable]$Environment, [string]$Marker, [string]$WorkingDirectory, [switch]$VisibleConsole) {
    $script:Captured = $Environment
    return [ordered]@{
        pid = 101; root_pid = 101; owned = $true; status = 'starting'; marker = $Marker
        executable = 'C:/test/python.exe'
        root_identity = [pscustomobject]@{ pid = 101; parent_pid = 1; creation_date = 'created'; executable = 'C:/test/python.exe'; command_line = 'python -m apps.api.main' }
        tree_identities = @([pscustomobject]@{ pid = 101; parent_pid = 1; creation_date = 'created'; executable = 'C:/test/python.exe'; command_line = 'python -m apps.api.main' })
    }
}
function Save-State { }
function Assert-StartNotCanceled { }
function Invoke-WebRequest { return [pscustomobject]@{ StatusCode = 200 } }
function Show-Status {
    Ensure-Api $script:Config 'C:/test/python.exe' $script:State -ExistingApiOnly
    [ordered]@{
        dsn_uses_inherited = ([string]$script:Captured['GENERATION_STUDIO_DATABASE_URL'] -eq 'inherited-dsn')
        dsn_uses_config = ([string]$script:Captured['GENERATION_STUDIO_DATABASE_URL'] -match '@127\.0\.0\.1:56432/generation_studio$')
        provisioning_flag = [string]$script:Captured['GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP']
    } | ConvertTo-Json -Compress | Set-Content -LiteralPath (Join-Path $RepoRoot 'receipt.json') -Encoding UTF8
}
'''
    source = source.replace("\n$lock = $null", stubs + "\n$lock = $null", 1)
    script = scripts / "generation-studio.ps1"
    script.write_text(source, encoding="utf-8-sig")
    result = subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(script), "-Action", "status"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    receipt = json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8-sig"))
    return result, receipt


def test_api_start_existing_static_contract() -> None:
    launcher = (ROOT / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8")
    action = launcher.split("function Start-ApiExisting", 1)[1].split("function Restart-Apps", 1)[0]
    ensure_api = launcher.split("function Ensure-Api", 1)[1].split("function Ensure-Worker", 1)[0]
    assert "Ensure-Postgres $config $state -ExistingOnly" in action
    assert "Ensure-Api $config $python $state -ExistingApiOnly" in action
    assert action.count("Assert-RecoveryPostgresIdentity $config $state") >= 3
    assert "Assert-RecoveryApiIdentity $config $state" in action
    assert "requires API 127.0.0.1:8000" in action
    assert "canonical dedicated database identity" in action
    assert "requires a dedicated loopback database port" in action
    assert "state does not match runtime config" in action
    assert "-isnot [bool]" in action
    assert "Get-DatabaseUrl $Config -ConfigOnly" in ensure_api
    assert "Invoke-Migrations" not in action
    assert "auth_bootstrap" not in action
    assert "Ensure-Worker" not in action
    assert "Ensure-Comfy" not in action
    assert "Ensure-Iib" not in action
    assert "Ensure-Caddy" not in action
    assert "launcher_mode' 'api-recovery'" in action
    assert "GENERATION_STUDIO_PROVISION_BUILTINS_ON_STARTUP" in launcher


@pytest.mark.parametrize("shell", SHELLS)
def test_api_start_existing_runs_only_existing_db_and_api(tmp_path: Path, shell: str) -> None:
    result, receipt = run_action(tmp_path, shell, "success")
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt["events"] == [
        "import-env", "writer-check", "postgres-existing", "postgres-identity", "save",
        "postgres-identity", "api-existing", "api-identity", "direct-api-existing", "postgres-identity", "save", "lock-dispose",
    ]
    assert receipt["state"]["launcher_mode"] == "api-recovery"
    assert receipt["state"]["components"]["api"]["pid"] == 201


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("scenario", [
    "wrong-owner", "wrong-mode", "duplicate", "live-writer", "missing-postgres", "foreign-listener",
    "bad-api-host", "bad-db-host", "bad-db-name", "bad-db-user", "bad-db-port", "cluster-drift", "port-drift", "nonbool-owned",
    "postgres-identity-drift-after-api", "api-identity-drift",
])
def test_api_start_existing_rejects_untrusted_or_conflicting_state(tmp_path: Path, shell: str, scenario: str) -> None:
    result, receipt = run_action(tmp_path, shell, scenario)
    assert result.returncode == 1
    assert receipt["events"][-1] == "lock-dispose"
    assert "migration must never run" not in result.stdout + result.stderr
    assert "writer exists" not in result.stdout + result.stderr


@pytest.mark.parametrize("shell", SHELLS)
def test_existing_only_postgres_recovery_rejects_missing_cluster_before_command_probe(tmp_path: Path, shell: str) -> None:
    result, receipt = run_missing_cluster_probe(tmp_path, shell)
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt["command_lookups"] == 0
    assert "requires an existing PostgreSQL cluster" in receipt["outcome"]


@pytest.mark.parametrize("shell", SHELLS)
def test_existing_api_uses_config_dsn_and_explicit_provisioning_flag(tmp_path: Path, shell: str) -> None:
    result, receipt = run_api_environment_probe(tmp_path, shell)
    assert result.returncode == 0, result.stdout + result.stderr
    assert receipt == {
        "dsn_uses_inherited": False,
        "dsn_uses_config": True,
        "provisioning_flag": "false",
    }
