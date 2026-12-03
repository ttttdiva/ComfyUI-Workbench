"""Execute the real batch/PowerShell entry path with external services stubbed."""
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
VARIABLES = (
    "NOVELAI_PERSISTENT_API_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY",
    "DEEPINFRA_API_KEY", "MINIMAX_H3_V2_API_KEY", "AI_GATEWAY_API_KEY",
    "BFL_API_KEY", "FAL_KEY", "COMFY_API_KEY",
    "GENERATION_STUDIO_AOITALK_AUTH_ENABLED",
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
    """Keep PowerShell/cmd helpers out of the visible Windows desktop."""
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
    env.update({key: "ignored-shell-value" for key in VARIABLES})
    env["TEMP"] = env["TMP"] = str(tmp_path)
    return subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(script)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
                          encoding="utf-8", errors="replace", timeout=30,
                          **hidden_process_options())


@pytest.mark.parametrize("shell", SHELLS)
def test_literal_env_quotes_comments_bom_and_shell_precedence(tmp_path, shell):
    (tmp_path / ".env").write_text(
        '# UTF-8 configuration\nNOVELAI_PERSISTENT_API_TOKEN="pst-file-value" # note\n'
        "export OPENAI_API_KEY='literal$(&do-not-execute)=value#part'\n"
        "GEMINI_API_KEY=unquoted=value # ignored comment\nDEEPINFRA_API_KEY=\n"
        "BFL_API_KEY='bfl-file-value'\n",
        encoding="utf-8-sig",
    )
    result = run_script(tmp_path, shell, '''
Import-RootEnvironment
$ok = $env:NOVELAI_PERSISTENT_API_TOKEN -eq 'pst-file-value'
$ok = $ok -and $env:OPENAI_API_KEY -eq 'literal$(&do-not-execute)=value#part'
$ok = $ok -and $env:GEMINI_API_KEY -eq 'unquoted=value'
$ok = $ok -and [string]::IsNullOrEmpty($env:DEEPINFRA_API_KEY)
$ok = $ok -and [string]::IsNullOrEmpty($env:MINIMAX_H3_V2_API_KEY)
$ok = $ok -and [string]::IsNullOrEmpty($env:AI_GATEWAY_API_KEY)
$ok = $ok -and $env:BFL_API_KEY -eq 'bfl-file-value'
if (-not $ok) { throw 'literal environment parsing failed' }
Write-Output 'ENV_OK'
''')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ENV_OK"
    assert "pst-file-value" not in result.stdout + result.stderr


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("env_content", [None, "OPENAI_API_KEY=\n", "BFL_API_KEY=\n"])
def test_missing_or_omitted_provider_key_disables_provider_shell_fallback(tmp_path, shell, env_content):
    if env_content is not None:
        (tmp_path / ".env").write_text(env_content, encoding="utf-8")
    result = run_script(tmp_path, shell, '''
Import-RootEnvironment
foreach ($name in $ProviderEnvironmentNames) {
    if ([Environment]::GetEnvironmentVariable($name)) { throw 'unexpected shell fallback' }
}
if (-not [string]::IsNullOrEmpty([Environment]::GetEnvironmentVariable('BFL_API_KEY'))) { throw 'BFL shell fallback survived' }
Write-Output 'EMPTY_OK'
''')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "EMPTY_OK"


@pytest.mark.parametrize("shell", SHELLS)
@pytest.mark.parametrize("content", [
    'OPENAI_API_KEY="private-unclosed-value',
    'OPENAI_API_KEY=private-one\nOPENAI_API_KEY=private-two',
    'VITE_OPENAI_API_KEY=private-frontend-value',
    'private-invalid-syntax',
])
def test_malformed_env_errors_do_not_echo_values(tmp_path, shell, content):
    (tmp_path / ".env").write_text(content, encoding="utf-8")
    result = run_script(tmp_path, shell, "Import-RootEnvironment\n")
    assert result.returncode != 0
    for word in content.replace('"', '').replace('=', '\n').splitlines():
        if word.startswith('private-'):
            assert word not in result.stdout + result.stderr


@pytest.mark.parametrize("shell", SHELLS)
def test_child_boundary_only_explicit_server_children_receive_values(tmp_path, shell):
    (tmp_path / ".env").write_text(
        "NOVELAI_PERSISTENT_API_TOKEN=pst-child-only\nBFL_API_KEY=bfl-child-only\n",
        encoding="utf-8",
    )
    result = run_script(tmp_path, shell, '''
Import-RootEnvironment
$filtered = Get-SanitizedChildEnvironment @{}
if (-not $filtered.ContainsKey('BFL_API_KEY')) { throw 'BFL provider was omitted from child sanitization' }
if (-not [string]::IsNullOrEmpty($filtered['BFL_API_KEY'])) { throw 'BFL provider leaked to non-server child' }
foreach ($name in $ProviderEnvironmentNames) {
    if ($filtered[$name]) { throw 'provider value passed to non-server child' }
}
$worker = Get-SanitizedChildEnvironment @{
    NOVELAI_PERSISTENT_API_TOKEN = $env:NOVELAI_PERSISTENT_API_TOKEN
    BFL_API_KEY = $env:BFL_API_KEY
}
if ($worker['NOVELAI_PERSISTENT_API_TOKEN'] -ne 'pst-child-only') { throw 'server inheritance failed' }
if ($worker['BFL_API_KEY'] -ne 'bfl-child-only') { throw 'BFL server inheritance failed' }
Write-Output 'CHILD_OK'
''')
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "CHILD_OK"


@pytest.mark.skipif(os.name != "nt", reason="the official entry point is a Windows batch file")
def test_run_bat_loads_env_once_and_real_worker_adapter_receives_it(tmp_path):
    # Copy the exact wrapper and launcher into an isolated in-repo fixture.
    # Only service orchestration is stubbed; the loader, dispatch and worker
    # adapter execute unchanged. No production DB, ComfyUI or provider is called.
    (tmp_path / "scripts").mkdir()
    shutil.copyfile(ROOT / "run.bat", tmp_path / "run.bat")
    (tmp_path / ".env").write_text("NOVELAI_PERSISTENT_API_TOKEN=pst-batch-test-token\n", encoding="utf-8")
    receipt = tmp_path / "worker-receipt.json"
    probe = tmp_path / "worker-probe.py"
    probe.write_text('''import asyncio, json
from pathlib import Path
from apps.worker.main import _build_image_provider_registry
registry, provider = _build_image_provider_registry()
value = asyncio.run(provider._resolve_token())
assert value == "pst-batch-test-token"
Path("worker-receipt.json").write_text(json.dumps({"configured": provider.configured}), encoding="utf-8")
''', encoding="utf-8")
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    stubs = f'''
function Acquire-Lock {{ return [IO.MemoryStream]::new() }}
function Start-All {{
    # Changing the file proves no subsequent worker-side reload occurs.
    [IO.File]::WriteAllText((Join-Path $RepoRoot '.env'), 'NOVELAI_PERSISTENT_API_TOKEN=pst-must-not-reload')
    $env:PYTHONPATH = {ps_literal(str(ROOT) + os.pathsep + str(ROOT / 'packages'))}
    & {ps_literal(sys.executable)} {ps_literal(probe)}
    if ($LASTEXITCODE -ne 0) {{ throw 'worker environment probe failed' }}
    return [pscustomobject]@{{ config = $null; state = $null }}
}}
function Start-ControlProcess {{ param($Config, $State) }}
function Write-ControlSurface {{ param($Config, $State) }}
function Load-State {{ return $null }}
'''
    source = source.replace("\n$lock = $null", stubs + "\n$lock = $null", 1)
    (tmp_path / "scripts/generation-studio.ps1").write_text(source, encoding="utf-8-sig")
    env = dict(os.environ)
    for name in VARIABLES:
        env.pop(name, None)
    env["TEMP"] = env["TMP"] = str(tmp_path)
    result = subprocess.run(["cmd.exe", "/d", "/c", str(tmp_path / "run.bat"), "-NoBrowser", "-NonInteractive"],
                            cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
                            encoding="utf-8", errors="replace", timeout=45,
                            **hidden_process_options())
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(receipt.read_text(encoding="utf-8")) == {"configured": True}
    assert "pst-batch-test-token" not in result.stdout + result.stderr
