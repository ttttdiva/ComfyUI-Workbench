$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$repo = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$candidate = Join-Path $repo 'scripts/generation-studio.ps1'
$FixtureRoot = Join-Path $repo ('.runtime/launcher-h3-regression-' + [guid]::NewGuid().ToString('N'))
if (Test-Path -LiteralPath $FixtureRoot) { throw 'fixture already exists' }
New-Item -ItemType Directory -Path $FixtureRoot -ErrorAction Stop | Out-Null
$actualSource = Join-Path $repo 'packages/generation_studio/h3_turbo_attestation_legacy.py'
$tokens=$null; $errors=$null
$ast=[Management.Automation.Language.Parser]::ParseFile($candidate,[ref]$tokens,[ref]$errors)
if ($errors.Count) { throw 'parse failure' }
$node=$ast.Find({param($n) $n -is [Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Initialize-H3HookUpdate'},$true)
if (!$node) { throw 'function missing' }
$definition=$node.Extent.Text.Replace('function Initialize-H3HookUpdate','function script:Initialize-H3HookUpdate')
$match=[regex]::Match($definition, "\`$newHash = '([^']+)'")
if (!$match.Success) { throw 'pin missing' }
$pin=$match.Groups[1].Value
if ($pin -cnotmatch '^[0-9A-F]{64}$') { throw 'pin not 64 uppercase hex' }
if ((Microsoft.PowerShell.Utility\Get-FileHash $actualSource -Algorithm SHA256).Hash -cne $pin) { throw 'formal source != pin' }
$old='F9CB9CA8D3E36CCB691C402139E09D119599130C0B496A664704F8B59AD535D1'
$fixture=Join-Path $FixtureRoot ('fixture-pin-' + [guid]::NewGuid().ToString('N'))
$script:RepoRoot=Join-Path $fixture 'repo'; $comfy=Join-Path $fixture 'synthetic-root'
$src=Join-Path $RepoRoot 'packages/generation_studio/h3_turbo_attestation_legacy.py'
$dst=Join-Path $comfy 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'
New-Item -ItemType Directory -Force -Path (Split-Path $src),(Split-Path $dst) | Out-Null
Copy-Item -LiteralPath $actualSource -Destination $src
$script:fixtureDestination=$dst; $script:simulateOld=$false
function Get-FileHash {
 param([string]$LiteralPath,[string]$Algorithm)
 if ($script:simulateOld -and $LiteralPath -eq $script:fixtureDestination) { return [pscustomobject]@{Hash=$old} }
 Microsoft.PowerShell.Utility\Get-FileHash -LiteralPath $LiteralPath -Algorithm $Algorithm -ErrorAction Stop
}
function Set-Function([string]$text) { . ([scriptblock]::Create($text)) }
function Check([string]$name,[bool]$reject,[string]$expected='') {
 $failure=''; $plan=$null
 try { $plan=Initialize-H3HookUpdate @{comfy_root=$comfy} } catch { $failure=$_.Exception.Message }
 if ($reject -and (!$failure -or ($expected -and $failure -notlike "*$expected*"))) { throw "${name}: unexpected result $failure" }
 if (!$reject -and ($failure -or $plan.NewHash -cne $pin)) { throw "${name}: unexpected result $failure" }
 Write-Output "PASS $name"
}
Set-Function $definition
[IO.File]::WriteAllText($dst,'synthetic old installed'); $script:simulateOld=$true
Check 'exact final source and simulated old installed accepted' $false
$script:simulateOld=$false; Copy-Item $src $dst -Force
Check 'completed new installed idempotent accepted' $false
[IO.File]::WriteAllText($dst,'unrecognized installed')
Check 'unrecognized installed rejected' $true 'installed hash'
Copy-Item $src $dst -Force
[IO.File]::AppendAllText($src,'corruption')
Check 'corrupted source rejected' $true 'source hash'
Copy-Item $actualSource $src -Force
foreach ($bad in @(('A'*64),'NOT-A-VALID-HASH')) {
 Set-Function ($definition.Replace($pin,$bad))
 Check "invalid pin $bad rejected" $true 'source hash'
}
Set-Function $definition
$backup=Join-Path $comfy 'ComfyUI/backup/73-h3-hook-lifecycle-20261105/hook-old.py'
New-Item -ItemType Directory -Force (Split-Path $backup) | Out-Null
[IO.File]::WriteAllText($backup,'bad backup')
Check 'unrecognized backup rejected' $true 'backup hash'
$marker=Join-Path $RepoRoot '.runtime/ph3-hook-lifecycle-maintenance/in-progress.marker'
New-Item -ItemType Directory -Force (Split-Path $marker) | Out-Null
[IO.File]::WriteAllText($marker,'pending')
Check 'existing marker rejected' $true 'H3'
Write-Output "FIXTURE $fixture"
