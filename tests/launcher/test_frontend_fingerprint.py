"""共通packageだけの変更も正式launcherのproduction buildへ反映する。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SHELLS = [path] if (path := shutil.which("pwsh") or shutil.which("powershell")) else []


def run_script(tmp_path: Path, shell: str, body: str):
    source = (ROOT / "scripts/generation-studio.ps1").read_text(encoding="utf-8-sig")
    definitions = source.split("\n$lock = $null", 1)[0]
    script = tmp_path / "test-fingerprint.ps1"
    repo_literal = "'" + str(tmp_path).replace("'", "''") + "'"
    script.write_text(definitions + "\n$RepoRoot = " + repo_literal + "\n" + body,
                      encoding="utf-8-sig")
    env = dict(os.environ, TEMP=str(tmp_path), TMP=str(tmp_path))
    # pwshのmodule探索先をWindows PowerShellへ持ち込まない。
    env.pop("PSModulePath", None)
    return subprocess.run([shell, "-NoProfile", "-NonInteractive", "-File", str(script)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
                          encoding="utf-8", errors="replace", timeout=30)


INPUTS = (
    "packages/agent-chat/src/index.ts",
    "packages/agent-chat/styles.css",
    "packages/agent-chat/contract.schema.json",
    "packages/agent-chat/package.json",
    "packages/agent-chat/tsconfig.json",
    "package.json",
    "pnpm-lock.yaml",
    "pnpm-workspace.yaml",
    "tsconfig.json",
)


@pytest.mark.parametrize("shell", SHELLS)
def test_shared_inputs_rebuild_and_unchanged_or_generated_files_skip(tmp_path, shell):
    for name in (*INPUTS, "apps/web/src/App.tsx", "apps/web/dist/index.html",
                 "apps/web/tsconfig.tsbuildinfo", "packages/agent-chat/dist/index.js",
                 "packages/agent-chat/node_modules/cache"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("initial", encoding="utf-8")

    names = json.dumps(INPUTS)
    result = run_script(tmp_path, shell, """
$FingerprintPath = Join-Path $RepoRoot 'fingerprint.json'
$script:builds = 0
function Invoke-Checked { $script:builds++ }
$null = Ensure-FrontendBuild 'pnpm'
if ($script:builds -ne 1) { throw 'initial build missing' }
$null = Ensure-FrontendBuild 'pnpm'
if ($script:builds -ne 1) { throw 'unchanged input rebuilt' }
foreach ($relative in ('""" + names.replace("'", "''") + """' | ConvertFrom-Json)) {
    [IO.File]::AppendAllText((Join-Path $RepoRoot $relative), 'changed')
    $before = $script:builds
    $null = Ensure-FrontendBuild 'pnpm'
    if ($script:builds -ne ($before + 1)) { throw "shared input did not rebuild: $relative" }
    $null = Ensure-FrontendBuild 'pnpm'
    if ($script:builds -ne ($before + 1)) { throw 'unchanged shared input rebuilt' }
}
$before = $script:builds
foreach ($relative in @('apps/web/tsconfig.tsbuildinfo', 'packages/agent-chat/dist/index.js', 'packages/agent-chat/node_modules/cache', 'apps/web/dist/index.html')) {
    [IO.File]::AppendAllText((Join-Path $RepoRoot $relative), 'generated')
}
$null = Ensure-FrontendBuild 'pnpm'
if ($script:builds -ne $before) { throw 'generated output changed fingerprint' }
Write-Output 'FINGERPRINT_OK'
""")
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "FINGERPRINT_OK"
