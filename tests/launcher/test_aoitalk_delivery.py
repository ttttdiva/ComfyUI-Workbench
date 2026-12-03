"""Synthetic launcher tests for the AoiTalk root-to-public-API boundary."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHELLS = [path for name in ("pwsh", "powershell") if (path := shutil.which(name))]
AOITALK_NAMES = (
    "GENERATION_STUDIO_AOITALK_AUTH_ENABLED",
    "GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED",
    "GENERATION_STUDIO_AOITALK_AUTH_ISSUER",
    "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID",
    "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE",
    "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI",
    "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE",
    "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE",
    "GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH",
)


def ps_literal(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def definitions() -> str:
    return (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig").split("\n$lock = $null", 1)[0]


def hidden_process_options() -> dict[str, object]:
    """Keep PowerShell helpers out of the visible Windows desktop."""
    if os.name != "nt":
        return {}
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = subprocess.SW_HIDE
    return {"startupinfo": startupinfo, "creationflags": subprocess.CREATE_NO_WINDOW}


def run_script(tmp_path: Path, shell: str, body: str) -> subprocess.CompletedProcess[str]:
    script = tmp_path / "test-launcher.ps1"
    script.write_text(definitions() + "\n$RepoRoot = " + ps_literal(tmp_path) + "\n" + body, encoding="utf-8-sig")
    env = dict(os.environ)
    for name in AOITALK_NAMES:
        env[name] = "ambient-value-must-not-be-used"
    env["TEMP"] = env["TMP"] = str(tmp_path)
    return subprocess.run(
        [shell, "-NoProfile", "-NonInteractive", "-File", str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        **hidden_process_options(),
    )


def valid_env(entry_path: str = "/") -> str:
    return "\n".join(
        (
            "GENERATION_STUDIO_AOITALK_AUTH_ENABLED=true",
            "GENERATION_STUDIO_AOITALK_AUTH_ISSUER=https://provider.example",
            "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID=synthetic-client",
            "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE=C:\\owner-only\\client-secret.txt",
            "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI=https://studio.example/api/v1/auth/aoitalk/callback",
            "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE=urn:synthetic:studio",
            'GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE=C:\\owner-only\\identities.json',
            f"GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH={entry_path}",
        )
    ) + "\n"


def complete_python_env() -> dict[str, str]:
    return {
        "GENERATION_STUDIO_AOITALK_AUTH_ENABLED": "true",
        "GENERATION_STUDIO_AOITALK_AUTH_ISSUER": "https://provider.example",
        "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID": "synthetic-client",
        "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET": "synthetic-client-secret",
        "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI": "https://studio.example/api/v1/auth/aoitalk/callback",
        "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE": "urn:synthetic:studio",
        "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON": '{"https://provider.example":{"subject-1":"prn_synthetic01"}}',
        "GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH": "/",
    }


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("GENERATION_STUDIO_AOITALK_AUTH_ISSUER", "http://provider.example"),
        ("GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI", "https://studio.example/not-callback"),
        ("GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH", "/?invalid"),
        (
            "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON",
            '[{"iss":"https://provider.example","sub":"subject-1"}]',
        ),
    ),
)
def test_canonical_python_config_rejects_semantically_invalid_complete_input(name: str, value: str) -> None:
    sys.path.insert(0, str(ROOT / "packages"))
    from generation_studio.aoitalk_auth_receiver import AoiTalkAuthConfig

    values = complete_python_env()
    values[name] = value
    with pytest.raises(ValueError):
        AoiTalkAuthConfig.from_env(values)


def test_only_public_api_ensures_aoi_opt_in() -> None:
    launcher = (ROOT / "scripts" / "generation-studio.ps1").read_text(encoding="utf-8-sig")
    api = launcher.split("function Ensure-Api", 1)[1].split("function Ensure-LocalApi", 1)[0]
    worker = launcher.split("function Ensure-Worker", 1)[1].split("function Ensure-Caddy", 1)[0]
    assert "Get-ChildEnvironment $Config $true $true" in api
    assert "Get-ChildEnvironment $Config $true $true" not in worker
    assert "Get-ChildEnvironment $Config $true" in worker


def test_absent_root_aoi_is_disabled_and_custom_nonprovider_key_still_imports(tmp_path: Path) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    (tmp_path / ".env").write_text("GENERATION_STUDIO_SYNTHETIC_ROOT_MARKER=from-root\n", encoding="utf-8")
    result = run_script(
        tmp_path,
        shell,
        r'''
$env:GENERATION_STUDIO_AOITALK_AUTH_ENABLED = 'true'
$env:GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET = 'ambient-secret'
Import-RootEnvironment
$public = Get-AoiTalkPublicEnvironment
$ok = $env:GENERATION_STUDIO_SYNTHETIC_ROOT_MARKER -eq 'from-root'
$ok = $ok -and $public['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -eq 'false'
foreach ($name in $AoiTalkEnvironmentNames) {
    if ($name -ne 'GENERATION_STUDIO_AOITALK_AUTH_ENABLED' -and $public[$name]) { throw 'absent root AOI value was delivered' }
}
if (-not $ok) { throw 'absent root AOI did not fail closed' }
Write-Output 'ABSENT_OK'
''',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ABSENT_OK"
    assert "ambient-secret" not in result.stdout + result.stderr


def test_reimport_clears_previous_aoi_snapshot_and_parent_contamination(tmp_path: Path) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    (tmp_path / ".env").write_text(valid_env("/first"), encoding="utf-8")
    result = run_script(
        tmp_path,
        shell,
        r'''
Import-RootEnvironment
$first = Get-AoiTalkPublicEnvironment
if ($first['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'true') { throw 'valid AOI was not enabled' }
[IO.File]::WriteAllText((Join-Path $RepoRoot '.env'), "GENERATION_STUDIO_SYNTHETIC_ROOT_MARKER=second`n")
$env:GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET = 'parent-secret-after-reimport'
Import-RootEnvironment
$second = Get-AoiTalkPublicEnvironment
if ($second['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'false') { throw 'reimport did not disable AOI' }
foreach ($name in $AoiTalkEnvironmentNames) {
    if ($name -ne 'GENERATION_STUDIO_AOITALK_AUTH_ENABLED' -and $second[$name]) { throw 'previous AOI snapshot survived reimport' }
}
Write-Output 'REIMPORT_OK'
''',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "REIMPORT_OK"
    assert "parent-secret-after-reimport" not in result.stdout + result.stderr


def test_malformed_reimport_atomically_resets_previous_aoi_snapshot(tmp_path: Path) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    (tmp_path / ".env").write_text(valid_env(), encoding="utf-8")
    result = run_script(
        tmp_path,
        shell,
        r'''
Import-RootEnvironment
$first = Get-AoiTalkPublicEnvironment
if ($first['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'true') { throw 'valid AOI was not enabled' }
[IO.File]::WriteAllText((Join-Path $RepoRoot '.env'), "GENERATION_STUDIO_AOITALK_AUTH_ENABLED=true`nGENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET=malformed-secret`ninvalid-syntax`n")
$failed = $false
try { Import-RootEnvironment } catch {
    $failed = $true
    if ($_.Exception.Message -match 'malformed-secret|synthetic-client-secret') { throw 'malformed import echoed an AOI value' }
}
if (-not $failed) { throw 'malformed root import unexpectedly succeeded' }
$second = Get-AoiTalkPublicEnvironment
if ($second['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'false' -or $second['GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET']) { throw 'malformed import retained prior AOI snapshot' }
if ([Environment]::GetEnvironmentVariable('GENERATION_STUDIO_AOITALK_AUTH_ENABLED', 'Process') -ne 'false') { throw 'malformed import did not reset process AOI state' }
Write-Output 'MALFORMED_RESET_OK'
''',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "MALFORMED_RESET_OK"
    assert "malformed-secret" not in result.stdout + result.stderr
    assert "synthetic-client-secret" not in result.stdout + result.stderr


def test_partial_enabled_aoi_fails_closed_without_parent_fill(tmp_path: Path) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    (tmp_path / ".env").write_text(
        "GENERATION_STUDIO_AOITALK_AUTH_ENABLED=true\n"
        "GENERATION_STUDIO_AOITALK_AUTH_ISSUER=https://provider.example\n"
        "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID=synthetic-client\n",
        encoding="utf-8",
    )
    result = run_script(
        tmp_path,
        shell,
        r'''
$env:GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET = 'parent-secret'
$env:GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI = 'https://parent.example/api/v1/auth/aoitalk/callback'
$env:GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE = 'urn:parent:audience'
$env:GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON = '{"https://provider.example":{"parent":"prn_parent01"}}'
Import-RootEnvironment
$failed = $false
try { $null = Get-AoiTalkPublicEnvironment } catch {
    $failed = $_.Exception.Message -eq 'AoiTalk auth configuration is invalid; adapter remains disabled'
    if ($_.Exception.Message -match 'parent-secret|parent:audience|prn_parent01') { throw 'invalid AOI error echoed a value' }
}
if (-not $failed) { throw 'partial AOI unexpectedly delivered or used parent values' }
$safe = Get-SanitizedChildEnvironment @{}
if ($safe['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'false' -or $safe['GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET']) { throw 'partial AOI leaked to generic child' }
Write-Output 'PARTIAL_OK'
''',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "PARTIAL_OK"
    assert "parent-secret" not in result.stdout + result.stderr


def test_disabled_and_public_api_maps_have_explicit_aoi_delivery_boundary(tmp_path: Path) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    (tmp_path / ".env").write_text(valid_env(), encoding="utf-8")
    result = run_script(
        tmp_path,
        shell,
        r'''
Import-RootEnvironment
$config = [pscustomobject]@{
    database = [pscustomobject]@{ user = 'generation_studio'; password = 'synthetic'; host = '127.0.0.1'; port = 55432; name = 'generation_studio' }
    comfy_host = '127.0.0.1'; comfy_port = 8188; comfy_root = 'C:\synthetic'; cas_root = 'C:\synthetic'
    token_pepper = 'synthetic-pepper'; bootstrap_token = 'synthetic-bootstrap'; principal_id = 'prn_synthetic01'
    workspace_id = 'wsp_synthetic01'; project_id = 'prj_synthetic01'; worker_id = 'wrk_synthetic01'
    worker_principal_id = 'prn_synthetic02'; worker_session_id = 'ses_synthetic01'; worker_workspace_id = 'wsp_synthetic01'; worker_project_id = 'prj_synthetic01'
}
$public = Get-AoiTalkPublicEnvironment
$worker = Get-ChildEnvironment $config $false
$api = Get-ChildEnvironment $config $false $true
if ($public['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'true' -or $public['GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE'] -ne 'C:\owner-only\client-secret.txt') { throw 'public AOI file references are incomplete' }
if ($worker['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'false' -or $worker['GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE']) { throw 'worker received AOI file references' }
if ($api['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'true' -or $api['GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE'] -ne 'C:\owner-only\client-secret.txt') { throw 'public API opt-in did not receive file references' }
Write-Output 'DELIVERY_OK'
''',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "DELIVERY_OK"
    assert "synthetic-client-secret" not in result.stdout + result.stderr


def test_public_api_delivery_defers_semantic_validation_to_canonical_python_config(tmp_path: Path) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    content = valid_env("/?invalid").replace(
        "GENERATION_STUDIO_AOITALK_AUTH_ISSUER=https://provider.example",
        "GENERATION_STUDIO_AOITALK_AUTH_ISSUER=http://provider.example",
    )
    (tmp_path / ".env").write_text(content, encoding="utf-8")
    result = run_script(
        tmp_path,
        shell,
        r'''
Import-RootEnvironment
$public = Get-AoiTalkPublicEnvironment
if ($public['GENERATION_STUDIO_AOITALK_AUTH_ENABLED'] -ne 'true') { throw 'complete semantic input was rejected by launcher preflight' }
if ([string]::IsNullOrWhiteSpace($public['GENERATION_STUDIO_AOITALK_AUTH_ISSUER'])) { throw 'issuer was not delivered to public API map' }
Write-Output 'SEMANTIC_DEFER_OK'
''',
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "SEMANTIC_DEFER_OK"


def test_unknown_aoi_prefix_is_blank_or_ignored_across_child_maps(tmp_path: Path) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    result = run_script(
        tmp_path,
        shell,
        r'''
$unknown = 'GENERATION_STUDIO_AOITALK_AUTH_UNKNOWN_SENTINEL'
[Environment]::SetEnvironmentVariable($unknown, 'ambient-unknown', 'Process')
$sanitized = Get-SanitizedChildEnvironment @{
    GENERATION_STUDIO_AOITALK_AUTH_UNKNOWN_SENTINEL = 'explicit-unknown'
    GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE = 'C:\owner-only\client-secret.txt'
}
$isolated = Get-IsolatedProcessEnvironment @{
    GENERATION_STUDIO_AOITALK_AUTH_UNKNOWN_SENTINEL = 'explicit-unknown'
    GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE = 'C:\owner-only\client-secret.txt'
}
$public = Get-AoiTalkPublicEnvironment
[pscustomobject]@{
    sanitized_unknown_blank = $sanitized.ContainsKey($unknown) -and [string]::IsNullOrEmpty($sanitized[$unknown])
    sanitized_known_allowed = $sanitized['GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE'] -eq 'C:\owner-only\client-secret.txt'
    isolated_unknown_absent = -not $isolated.ContainsKey($unknown)
    isolated_known_absent = -not $isolated.ContainsKey('GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE')
    public_unknown_absent = -not $public.ContainsKey($unknown)
} | ConvertTo-Json -Compress
''',
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip()) == {
        "sanitized_unknown_blank": True,
        "sanitized_known_allowed": True,
        "isolated_unknown_absent": True,
        "isolated_known_absent": True,
        "public_unknown_absent": True,
    }
    assert "ambient-unknown" not in result.stdout + result.stderr
    assert "explicit-unknown" not in result.stdout + result.stderr


@pytest.mark.parametrize("consumer_value", ["true", "false", ""])
def test_consumer_exchange_follows_root_only_to_public_api(tmp_path: Path, consumer_value: str) -> None:
    shell = SHELLS[0] if SHELLS else None
    if shell is None:
        pytest.skip("PowerShell is required for launcher synthetic coverage")
    flag = "GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED"
    content = valid_env()
    if consumer_value:
        content += f"{flag}={consumer_value}\n"
    (tmp_path / ".env").write_text(content, encoding="utf-8")
    body = r"""
$flag = 'GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED'
Import-RootEnvironment
$public = Get-AoiTalkPublicEnvironment
$disabled = New-AoiTalkDisabledEnvironment
if ($public[$flag] -ne __EXPECTED__) { throw 'public consumer flag differs from root' }
if ($disabled[$flag]) { throw 'isolated receiver inherited consumer exchange' }
[IO.File]::WriteAllText((Join-Path $RepoRoot '.env'), 'GENERATION_STUDIO_SYNTHETIC_ROOT_MARKER=next' + [Environment]::NewLine)
$env:GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED = 'true'
Import-RootEnvironment
$again = Get-AoiTalkPublicEnvironment
if ($again[$flag] -or [Environment]::GetEnvironmentVariable($flag, 'Process')) {
    throw 'previous or ambient consumer opt-in survived root reset'
}
Write-Output 'CONSUMER_DELIVERY_OK'
"""
    result = run_script(tmp_path, shell, body.replace("__EXPECTED__", ps_literal(consumer_value)))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CONSUMER_DELIVERY_OK"
