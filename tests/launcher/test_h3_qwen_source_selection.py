"""H3 legacy/DD002 と Qwen canonical/E3FD の選択分離の回帰テスト。

Task82330925 統合準備（2026-11-09）で導入した分離を固定する。
- 旧H3更新の source は不変 legacy payload（DD002）のみ。
- Qwen の source は canonical（E3FD）のみ。
- 両 payload と API module の raw hash は fresh checkout 後も維持される。
- Qwen の ProductionPlan 相互 case は実固定 pin（E3FD/DD002）で検証する。
  既存 Qwen lifecycle は合成 old/new の builder seam を使うため、実 pin の
  相互 case はこの新 source test 内にだけ置く。
"""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = ROOT / "scripts" / "generation-studio.ps1"
QWEN_HELPER = ROOT / "scripts" / "qwen-image21-comfy-hook.ps1"
CANONICAL = ROOT / "packages" / "generation_studio" / "h3_turbo_attestation.py"
LEGACY = ROOT / "packages" / "generation_studio" / "h3_turbo_attestation_legacy.py"
API_MODULE = ROOT / "packages" / "generation_studio" / "qwen_image21_comfy_api.py"
GITATTRIBUTES = ROOT / ".gitattributes"

DD002 = "dd002e4ec0aea5c05e3456f6a30b11cb0657d0d5f1337e3fdd65f86fd722c6a0"
E3FD = "e3fd1d124fafe6d853330c71040b2dc997cd891f874ecb00e13259a59ffcad35"
API_PIN = "b0481fe5158bef7509f1c68244de82abd9d289b34663003a960a65a58cc46e0d"
DD002_UPPER = DD002.upper()
E3FD_UPPER = E3FD.upper()
F9CB_UPPER = "F9CB9CA8D3E36CCB691C402139E09D119599130C0B496A664704F8B59AD535D1"


def _raw_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _function_body(source: str, name: str) -> str:
    start = source.index(f"function {name}")
    nxt = source.find("\nfunction ", start + 1)
    return source[start:] if nxt < 0 else source[start:nxt]


def test_payload_raw_pins() -> None:
    assert CANONICAL.stat().st_size == 20730
    assert _raw_sha256(CANONICAL) == E3FD
    assert LEGACY.stat().st_size == 19565
    assert _raw_sha256(LEGACY) == DD002
    assert API_MODULE.stat().st_size == 14748
    assert _raw_sha256(API_MODULE) == API_PIN
    for path in (CANONICAL, LEGACY, API_MODULE):
        assert b"\r" not in path.read_bytes(), f"{path.name} is not pure LF"


def test_gitattributes_rules() -> None:
    text = GITATTRIBUTES.read_text(encoding="utf-8")
    assert "/packages/generation_studio/h3_turbo_attestation.py text eol=lf" in text
    assert "/packages/generation_studio/h3_turbo_attestation_legacy.py text eol=lf" in text
    assert "/packages/generation_studio/qwen_image21_comfy_api.py text eol=lf" in text
    assert text.count("h3_turbo_attestation_legacy.py text eol=lf") == 1
    assert text.count("qwen_image21_comfy_api.py text eol=lf") == 1


def test_git_check_attr() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git が必要です")
    # check-attr は属性を1つずつ問う。複数属性を同時に問うと
    # 出力行が欠落する版があるため、単独指定で確認する。
    for path in (CANONICAL, LEGACY, API_MODULE):
        rel = path.relative_to(ROOT).as_posix()
        for attr, expected in (("text", "set"), ("eol", "lf")):
            result = subprocess.run(
                [git, "-C", str(ROOT), "check-attr", attr, rel],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            assert f"{rel}: {attr}: {expected}" in result.stdout, result.stdout


def test_h3_sources_point_to_legacy() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    for name in ("Initialize-H3HookUpdate", "Initialize-H3AliasUpdate", "Recover-ComfyH3Old"):
        body = _function_body(source, name)
        assert "h3_turbo_attestation_legacy.py" in body, name
        assert DD002_UPPER in body, name
        assert "packages/generation_studio/h3_turbo_attestation.py" not in body, name
    # F9CB は旧H3更新と旧復旧の遷移元。alias 更新は固定 Hash 4件のみで F9CB を持たない。
    for name in ("Initialize-H3HookUpdate", "Recover-ComfyH3Old"):
        assert F9CB_UPPER in _function_body(source, name), name
    # 旧H3更新の installed 許容は F9CB/DD002 のみ。E3FD は含まれないため
    # 既設 E3FD を旧H3更新が勝手に downgrade できない。
    assert E3FD_UPPER not in _function_body(source, "Initialize-H3HookUpdate")
    assert E3FD_UPPER not in _function_body(source, "Recover-ComfyH3Old")


def test_qwen_source_stays_canonical_e3fd() -> None:
    helper = QWEN_HELPER.read_text(encoding="utf-8")
    assert "packages/generation_studio/h3_turbo_attestation.py" in helper
    assert "h3_turbo_attestation_legacy.py" not in helper
    assert E3FD_UPPER in helper
    assert DD002_UPPER in helper
    assert "73_official_alias_attestation/alias_support/h3_turbo_attestation.py" in helper


def _git(git: str, *args: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [git, *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def test_fresh_checkout_preserves_raw_bytes(tmp_path: Path) -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git が必要です")
    origin = tmp_path / "origin"
    origin.mkdir()
    for rel in (
        "packages/generation_studio/h3_turbo_attestation.py",
        "packages/generation_studio/h3_turbo_attestation_legacy.py",
        "packages/generation_studio/qwen_image21_comfy_api.py",
        ".gitattributes",
    ):
        target = origin / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if rel == ".gitattributes":
            # 作業コピーの混在改行を LF へ正規化してから commit する。
            target.write_bytes(GITATTRIBUTES.read_bytes().replace(b"\r\n", b"\n"))
        else:
            shutil.copyfile(ROOT / rel, target)
    result = _git(git, "init", "-q", str(origin))
    assert result.returncode == 0, result.stdout + result.stderr
    for key, value in (
        ("core.autocrlf", "true"),
        ("user.name", "test"),
        ("user.email", "test@example.invalid"),
    ):
        result = _git(git, "-C", str(origin), "config", key, value)
        assert result.returncode == 0, result.stdout + result.stderr
    result = _git(git, "-C", str(origin), "add", "-A")
    assert result.returncode == 0, result.stdout + result.stderr
    result = _git(git, "-C", str(origin), "commit", "-q", "-m", "snapshot")
    assert result.returncode == 0, result.stdout + result.stderr
    clone = tmp_path / "clone"
    result = _git(git, "-c", "core.autocrlf=true", "clone", "-q", str(origin), str(clone))
    assert result.returncode == 0, result.stdout + result.stderr
    for rel, size, sha in (
        ("packages/generation_studio/h3_turbo_attestation.py", 20730, E3FD),
        ("packages/generation_studio/h3_turbo_attestation_legacy.py", 19565, DD002),
        ("packages/generation_studio/qwen_image21_comfy_api.py", 14748, API_PIN),
    ):
        checked = clone / rel
        assert checked.stat().st_size == size, rel
        assert _raw_sha256(checked) == sha, rel
        assert b"\r" not in checked.read_bytes(), rel


_PWSH_INIT_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$case = $args[0]; $candidate = $args[1]; $base = $args[2]; $legacyReal = $args[3]; $canonReal = $args[4]
$tokens=$null; $errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($candidate,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw 'parse failure' }
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Initialize-H3HookUpdate'},$true)
if (!$node) { throw 'function missing' }
. ([scriptblock]::Create($node.Extent.Text.Replace('function Initialize-H3HookUpdate','function script:Initialize-H3HookUpdate')))
$script:RepoRoot=Join-Path $base 'repo'; $comfy=Join-Path $base 'comfy'
$srcDir=Join-Path $script:RepoRoot 'packages/generation_studio'
$dstDir=Join-Path $comfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation'
New-Item -ItemType Directory -Force -Path $srcDir,$dstDir | Out-Null
$src=Join-Path $srcDir 'h3_turbo_attestation_legacy.py'
$dst=Join-Path $dstDir '__init__.py'
if ($case -ne 'missing') { Copy-Item -LiteralPath $legacyReal -Destination $src }
if ($case -eq 'altered') { [IO.File]::AppendAllText($src,'x') }
if ($case -eq 'e3fd-installed') { Copy-Item -LiteralPath $canonReal -Destination $dst } else { Copy-Item -LiteralPath $legacyReal -Destination $dst }
$failed=$false; $msg=''
try { $plan = Initialize-H3HookUpdate @{comfy_root=$comfy} } catch { $failed=$true; $msg=$_.Exception.Message }
if ($case -eq 'normal') {
  if ($failed) { throw "normal unexpectedly failed: $msg" }
  if ($plan.NewHash -cne 'DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0') { throw 'normal wrong NewHash' }
  if ($plan.Source -notlike '*h3_turbo_attestation_legacy.py') { throw 'normal wrong Source' }
  Write-Output 'PASS normal'
} else {
  if (-not $failed) { throw "$case unexpectedly succeeded" }
  Write-Output "PASS $case rejected: $msg"
}
"""


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        ("normal", ""),
        ("missing", ""),
        ("altered", "source hash"),
        ("e3fd-installed", "installed hash"),
    ],
)
def test_initialize_h3_hook_update_live_cases(tmp_path: Path, case: str, fragment: str) -> None:
    shell = shutil.which("pwsh") if os.name == "nt" else None
    if shell is None:
        pytest.skip("Windows と PowerShell 7 が必要です")
    # -Command は後続引数をスクリプトへ連結するため使わない。
    # 既存 launcher テストと同じく -File でスクリプトを渡す。
    script = tmp_path / f"init-case-{case}.ps1"
    script.write_text(_PWSH_INIT_SCRIPT, encoding="utf-8")
    base = tmp_path / case
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(script),
            case,
            str(LAUNCHER),
            str(base),
            str(LEGACY),
            str(CANONICAL),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert f"PASS {case}" in result.stdout, result.stdout
    if fragment:
        assert fragment in result.stdout, result.stdout


_QWEN_PWSH_PLAN_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
$case = $args[0]; $helper = $args[1]; $base = $args[2]; $legacyReal = $args[3]; $canonReal = $args[4]
. $helper
$repo = Join-Path $base 'repo'; $comfy = Join-Path $base 'comfy'
$srcDir = Join-Path $repo 'packages/generation_studio'
$legacyDst = Join-Path $srcDir 'h3_turbo_attestation_legacy.py'
$canonDst = Join-Path $srcDir 'h3_turbo_attestation.py'
New-Item -ItemType Directory -Force -Path $srcDir | Out-Null
# legacy は常に存在させる。canonical 欠落／改変時に fallback として使われてはならない。
Copy-Item -LiteralPath $legacyReal -Destination $legacyDst
if ($case -ne 'missing') { Copy-Item -LiteralPath $canonReal -Destination $canonDst }
if ($case -eq 'altered') { [IO.File]::AppendAllText($canonDst, 'x') }
$targets = @(
  (Join-Path $comfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'),
  (Join-Path $comfy 'ComfyUI/custom_nodes/73_official_alias_attestation/alias_support/h3_turbo_attestation.py')
)
foreach ($t in $targets) { New-Item -ItemType Directory -Force -Path (Split-Path -Parent $t) | Out-Null; Copy-Item -LiteralPath $legacyReal -Destination $t }
$marker = Join-Path $repo '.runtime/qwen-image21-hook-maintenance/in-progress.marker'
$backupRoot = Join-Path $comfy 'ComfyUI/backup/73-qwen-image21-hook-lifecycle-20261107'
$backups = @((Join-Path $backupRoot 'h3-old.py'), (Join-Path $backupRoot 'alias-old.py'))
function Get-State {
  $h = @($targets | ForEach-Object { (Get-FileHash -LiteralPath $_ -Algorithm SHA256).Hash })
  $be = @($backups | ForEach-Object { Test-Path -LiteralPath $_ })
  return @{ Targets = ($h -join ','); MarkerExists = (Test-Path -LiteralPath $marker); BackupsExist = ($be -join ',') }
}
$before = Get-State
$failed = $false; $msg = ''
try { $plan = New-QwenHookProductionPlan $repo $comfy } catch { $failed = $true; $msg = $_.Exception.Message }
$after = Get-State
if ($before.Targets -ne $after.Targets) { throw 'targets changed' }
if ($before.MarkerExists -ne $after.MarkerExists) { throw 'marker changed' }
if ($before.BackupsExist -ne $after.BackupsExist) { throw 'backups changed' }
if ($case -eq 'normal') {
  if ($failed) { throw "normal unexpectedly failed: $msg" }
  if ($plan.Mode -ne 'update') { throw 'normal wrong Mode' }
  if ($plan.NewHash -cne 'E3FD1D124FAFE6D853330C71040B2DC997CD891F874ECB00E13259A59FFCAD35') { throw 'normal wrong NewHash' }
  if ([IO.Path]::GetFileName($plan.Source) -cne 'h3_turbo_attestation.py') { throw 'normal wrong Source name' }
  if ((Get-FileHash -LiteralPath $plan.Source -Algorithm SHA256).Hash -cne 'E3FD1D124FAFE6D853330C71040B2DC997CD891F874ECB00E13259A59FFCAD35') { throw 'normal Source is not canonical E3FD' }
  if (@($plan.InstalledHashes) -join ',' -cne 'DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0,DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0') { throw 'normal wrong InstalledHashes' }
  if ((Get-QwenHookPlanState $plan) -ne 'Update') { throw 'normal wrong PlanState' }
  Write-Output 'PASS normal'
} else {
  if (-not $failed) { throw "$case unexpectedly succeeded" }
  Write-Output "PASS $case rejected: $msg"
}
"""


@pytest.mark.parametrize(
    ("case", "fragment"),
    [
        ("normal", ""),
        ("missing", ""),
        ("altered", "source hash"),
    ],
)
def test_qwen_production_plan_mutual_cases(tmp_path: Path, case: str, fragment: str) -> None:
    # 実固定 pin の相互 case。既存 Qwen lifecycle は合成 seam のため、
    # ここでは実 helper（New-QwenHookProductionPlan）と実 payload bytes を使う。
    # hash 変更 seam や guard は使わない。実 Comfy／プロセス起動は不要で、
    # 全部この試行の tmp_path 内の synthetic RepoRoot/ComfyRoot だけを使う。
    shell = shutil.which("pwsh") if os.name == "nt" else None
    if shell is None:
        pytest.skip("Windows と PowerShell 7 が必要です")
    script = tmp_path / f"qwen-plan-case-{case}.ps1"
    script.write_text(_QWEN_PWSH_PLAN_SCRIPT, encoding="utf-8")
    base = tmp_path / f"qwen-{case}"
    result = subprocess.run(
        [
            shell,
            "-NoProfile",
            "-NonInteractive",
            "-File",
            str(script),
            case,
            str(QWEN_HELPER),
            str(base),
            str(LEGACY),
            str(CANONICAL),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    assert f"PASS {case}" in result.stdout, result.stdout
    if fragment:
        assert fragment in result.stdout, result.stdout
