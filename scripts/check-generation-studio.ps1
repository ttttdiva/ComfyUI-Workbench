<##
.SYNOPSIS
  Run safe, presence-gated Foundation contract, Python, image-driver, and frontend checks.

.DESCRIPTION
  Every command is selected from a resolved executable and only run when its
  input files/scripts exist. A sanitized JSON receipt is written to
  .runtime/validation by default. No .env, token, cookie, database, runtime, or output
  content is read or copied into the receipt.
##>
[CmdletBinding()]
param(
  [Alias('ArtifactsDir')]
  [string]$ReceiptPath = '',
  [switch]$SkipPythonTests
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$RepoRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))

function Resolve-RepoPath([string]$Path, [string]$Label) {
  $candidate = [IO.Path]::GetFullPath($Path)
  $root = $RepoRoot.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
  $prefix = $root + [IO.Path]::DirectorySeparatorChar
  if (($candidate -ne $root) -and (-not $candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase))) {
    throw "$Label must resolve under the Workbench repository"
  }
  return $candidate
}

if ([string]::IsNullOrWhiteSpace($ReceiptPath)) {
  # The default is deliberately ignored runtime state, not a tracked
  # artifacts receipt. Use -ReceiptPath when a snapshot is explicitly needed.
  $ReceiptPath = Join-Path $RepoRoot '.runtime/validation/check-generation-studio.json'
}
$receiptPath = Resolve-RepoPath $ReceiptPath 'receipt path'
$artifactRoot = Split-Path -Parent $receiptPath
New-Item -ItemType Directory -Force -Path $artifactRoot | Out-Null

$results = New-Object System.Collections.Generic.List[object]

function Sanitize-Detail([string]$Detail) {
  # Keep command diagnostics useful while removing checkout/absolute paths and
  # database URLs before writing them to disk.  Preserve backslashes because
  # test output may contain Python bytes literals such as ``b"\x00"``.
  $safeDetail = $Detail.Replace($RepoRoot, '<repo>')
  $safeDetail = $safeDetail.Replace($RepoRoot.Replace('\', '/'), '<repo>')
  $safeDetail = [regex]::Replace($safeDetail, '(?i)([A-Za-z]:[\\/][^\r\n" ]+|\\\\[^\r\n" ]+)', '<absolute-path>')
  $safeDetail = [regex]::Replace($safeDetail, '(?i)postgres(?:ql)?(?:\+\w+)?://[^\s"'']+', '<database-url>')
  return $safeDetail
}

function Add-Result([string]$Label, [string]$Status, [int]$ExitCode, [string]$Detail) {
  $safeDetail = Sanitize-Detail $Detail
  $safeLabel = [regex]::Replace($Label, '[^A-Za-z0-9_.-]', '_')
  $fullLogPath = Join-Path $artifactRoot ("invoke-{0}-{1}-{2}.log" -f $safeLabel, [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ'), ([Guid]::NewGuid().ToString('N').Substring(0, 8)))
  try {
    $safeDetail | Set-Content -LiteralPath $fullLogPath -Encoding UTF8
  } catch {
    $fullLogPath = $null
  }
  $results.Add([ordered]@{
    label = $Label
    status = $Status
    exit_code = $ExitCode
    detail = $safeDetail.Substring(0, [Math]::Min($safeDetail.Length, 4000))
    full_log = if ($null -eq $fullLogPath) { $null } else { $fullLogPath.Substring($RepoRoot.Length).TrimStart([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar).Replace('\', '/') }
  })
}

function Invoke-Checked([string]$Label, [string]$FilePath, [string[]]$Arguments, [string]$WorkingDirectory = $RepoRoot, [switch]$DetectSkipped, [switch]$ClearStudioDatabaseUrl) {
  if (-not (Test-Path -LiteralPath $FilePath -PathType Leaf)) {
    Add-Result $Label 'BLOCKED' 0 'required executable or file is missing'
    return
  }
  $previousErrorActionPreference = $ErrorActionPreference
  $hadStudioDatabaseUrl = Test-Path Env:GENERATION_STUDIO_DATABASE_URL
  $previousStudioDatabaseUrl = $env:GENERATION_STUDIO_DATABASE_URL
  try {
    # Contract/unit suites construct their own in-memory or explicit database
    # doubles.  A live migration URL supplied for the final Alembic gate must
    # never silently redirect those tests into the running Studio database.
    if ($ClearStudioDatabaseUrl) {
      Remove-Item Env:GENERATION_STUDIO_DATABASE_URL -ErrorAction SilentlyContinue
    }
    Push-Location $WorkingDirectory
    # Native tools such as Vite legitimately write warnings to stderr while
    # returning exit code 0.  With the script-wide Stop preference Windows
    # PowerShell promotes that stderr record to a terminating
    # NativeCommandError, producing a false FAIL.  Exit code remains the
    # authoritative result; captured stderr is still sanitized in the receipt.
    $ErrorActionPreference = 'Continue'
    $output = (& $FilePath @Arguments 2>&1 | Out-String)
    $ErrorActionPreference = $previousErrorActionPreference
    $code = if ($null -eq $LASTEXITCODE) { 0 } else { [int]$LASTEXITCODE }
    $status = if ($code -eq 0) { 'PASS' } elseif ($code -eq 2) { 'BLOCKED' } else { 'FAIL' }
    if ($DetectSkipped -and ($output -match '(?i)\b[0-9]+\s+skipped\b')) {
      # A missing backend/runtime fixture must not be hidden behind pytest's
      # successful exit code when the core contract gate is evaluated.
      $status = 'BLOCKED'
    }
    Add-Result $Label $status $code $output
  } catch {
    Add-Result $Label 'FAIL' 1 $_.Exception.Message
  } finally {
    $ErrorActionPreference = $previousErrorActionPreference
    if ($ClearStudioDatabaseUrl -and $hadStudioDatabaseUrl) {
      $env:GENERATION_STUDIO_DATABASE_URL = $previousStudioDatabaseUrl
    } elseif ($ClearStudioDatabaseUrl) {
      Remove-Item Env:GENERATION_STUDIO_DATABASE_URL -ErrorAction SilentlyContinue
    }
    Pop-Location
  }
}

$pnpm = Get-Command pnpm -ErrorAction SilentlyContinue
# The remote-image provider crosses a language boundary at this package.  Run
# its build and unit/CLI tests here so a green frontend/backend gate cannot hide
# a broken Node stdio driver.  No provider credential is loaded by this check.
$imageDriverPackage = Join-Path $RepoRoot 'packages/vercel-image-driver/package.json'
if ((-not (Test-Path -LiteralPath $imageDriverPackage -PathType Leaf)) -or ($null -eq $pnpm)) {
  $reason = if (-not (Test-Path -LiteralPath $imageDriverPackage -PathType Leaf)) { 'packages/vercel-image-driver/package.json is missing' } else { 'pnpm command is not installed' }
  Add-Result 'image-driver' 'BLOCKED' 0 $reason
} else {
  Invoke-Checked 'image-driver' ([IO.Path]::GetFullPath($pnpm.Source)) @('--filter', '@generation-studio/vercel-image-driver', 'test') $RepoRoot
}

$venvPython = Join-Path $RepoRoot '.venv/Scripts/python.exe'
$pythonPath = if (Test-Path -LiteralPath $venvPython -PathType Leaf) {
  [IO.Path]::GetFullPath($venvPython)
} else {
  $python = Get-Command python -ErrorAction SilentlyContinue
  if ($null -ne $python) { [IO.Path]::GetFullPath($python.Source) } else { $null }
}
if ($null -eq $pythonPath) {
  Add-Result 'python' 'BLOCKED' 0 'python command is not installed'
} else {
  $validator = Join-Path $RepoRoot 'packages/contracts/validate.py'
  Invoke-Checked 'contracts' $pythonPath @($validator) -ClearStudioDatabaseUrl

  $testFiles = @(Get-ChildItem -LiteralPath (Join-Path $RepoRoot 'tests') -Recurse -File -Filter 'test_*.py' -ErrorAction SilentlyContinue)
  if ($SkipPythonTests) {
    Add-Result 'python-tests' 'BLOCKED' 0 'explicit -SkipPythonTests'
  } elseif ($testFiles.Count -eq 0) {
    Add-Result 'python-tests' 'BLOCKED' 0 'no test_*.py files found'
  } else {
    Invoke-Checked 'python-tests' $pythonPath @('-m', 'pytest', 'tests', '-q') -ClearStudioDatabaseUrl
  }
  $coreContractTests = Join-Path $RepoRoot 'tests/core_contract'
  $coreContractFiles = @(Get-ChildItem -LiteralPath $coreContractTests -File -Filter 'test_*.py' -ErrorAction SilentlyContinue)
  if ($SkipPythonTests) {
    Add-Result 'core-contract-tests' 'BLOCKED' 0 'explicit -SkipPythonTests'
  } elseif (-not (Test-Path -LiteralPath $coreContractTests -PathType Container) -or $coreContractFiles.Count -eq 0) {
    Add-Result 'core-contract-tests' 'BLOCKED' 0 'tests/core_contract fixture is missing'
  } else {
    # Core ImageのPostgreSQL契約は、既存runtime/config/credentialを一切解決
    # せず、runner自身が使い捨てclusterを作ってmigration・seed・pytestを
    # 直列に実行する。runnerのreceipt/logは受入証跡として保持する。
    $coreRunner = Join-Path $RepoRoot 'scripts/run-core-contract-pg.py'
    # ReceiptPathのartifact rootを共有する。既定実行は.local/validationへ、
    # 受入実行がartifacts/receiptsを指定した場合はその配下へ保存する。
    $coreArtifactDir = Join-Path $artifactRoot 'core-contract'
    if (-not (Test-Path -LiteralPath $coreRunner -PathType Leaf)) {
      Add-Result 'core-contract-tests' 'BLOCKED' 0 'scripts/run-core-contract-pg.py is missing'
    } else {
      Invoke-Checked 'core-contract-tests' $pythonPath @($coreRunner, '--artifact-dir', $coreArtifactDir, '--pytest-target', 'tests/core_contract') -DetectSkipped -ClearStudioDatabaseUrl
    }
    # 末尾でruntime/configへ向けてAlembicを再実行しない。migrationは専用
    # runner内で実施済みなので、同じcore結果からGateラベルを反映する。
    $coreResultRecords = @($results | Where-Object { $_.label -eq 'core-contract-tests' })
    if ($coreResultRecords.Count -eq 0) {
      Add-Result 'postgres-migration' 'BLOCKED' 0 'core disposable runner result is unavailable'
    } else {
      $coreResult = $coreResultRecords[-1]
      # runner全体の結果ではなく、stdoutに出たAlembic stageの状態を
      # migration labelへ反映する。pytest失敗でもmigration PASSは保持する。
      $migrationMatch = [regex]::Match([string]$coreResult.detail, '(?i)\bmigration\s+(PASS|FAIL|BLOCKED)\b')
      $migrationStatus = if ($migrationMatch.Success) {
        $migrationMatch.Groups[1].Value.ToUpperInvariant()
      } else {
        'BLOCKED'
      }
      $migrationCode = if ($migrationStatus -eq 'PASS') { 0 } elseif ($migrationStatus -eq 'BLOCKED') { 2 } else { 1 }
      Add-Result 'postgres-migration' $migrationStatus $migrationCode 'alembic upgrade headはcore disposable PostgreSQL runner内で実行。詳細はcore fixture receipt/logを参照'
    }
  }
  $llmContractTests = Join-Path $RepoRoot 'tests/llm_contract'
  $llmContractFiles = @(Get-ChildItem -LiteralPath $llmContractTests -File -Filter 'test_*.py' -ErrorAction SilentlyContinue)
  if ($SkipPythonTests) {
    Add-Result 'llm-contract-tests' 'BLOCKED' 0 'explicit -SkipPythonTests'
  } elseif (-not (Test-Path -LiteralPath $llmContractTests -PathType Container) -or $llmContractFiles.Count -eq 0) {
    Add-Result 'llm-contract-tests' 'BLOCKED' 0 'tests/llm_contract fixture is missing'
  } else {
    Invoke-Checked 'llm-contract-tests' $pythonPath @('-m', 'pytest', 'tests/llm_contract', '-q') -DetectSkipped -ClearStudioDatabaseUrl
  }
  $h3ContractTests = Join-Path $RepoRoot 'tests/h3_contract'
  $h3ContractFiles = @(Get-ChildItem -LiteralPath $h3ContractTests -File -Filter 'test_*.py' -ErrorAction SilentlyContinue)
  if ($SkipPythonTests) {
    Add-Result 'h3-contract-tests' 'BLOCKED' 0 'explicit -SkipPythonTests'
  } elseif (-not (Test-Path -LiteralPath $h3ContractTests -PathType Container) -or $h3ContractFiles.Count -eq 0) {
    Add-Result 'h3-contract-tests' 'BLOCKED' 0 'tests/h3_contract fixture is missing'
  } else {
    Invoke-Checked 'h3-contract-tests' $pythonPath @('-m', 'pytest', 'tests/h3_contract', '-q') -DetectSkipped -ClearStudioDatabaseUrl
  }
  $reviewContractTests = Join-Path $RepoRoot 'tests/review_contract'
  $reviewContractFiles = @(Get-ChildItem -LiteralPath $reviewContractTests -File -Filter 'test_*.py' -ErrorAction SilentlyContinue)
  if ($SkipPythonTests) {
    Add-Result 'review-contract-tests' 'BLOCKED' 0 'explicit -SkipPythonTests'
  } elseif (-not (Test-Path -LiteralPath $reviewContractTests -PathType Container) -or $reviewContractFiles.Count -eq 0) {
    Add-Result 'review-contract-tests' 'BLOCKED' 0 'tests/review_contract fixture is missing'
  } else {
    Invoke-Checked 'review-contract-tests' $pythonPath @('-m', 'pytest', 'tests/review_contract', '-q') -DetectSkipped -ClearStudioDatabaseUrl
  }
  $imageGenerationTest = Join-Path $RepoRoot 'tests/backend/test_remote_image_generation.py'
  if ($SkipPythonTests) {
    Add-Result 'image-generation-tests' 'BLOCKED' 0 'explicit -SkipPythonTests'
  } elseif (-not (Test-Path -LiteralPath $imageGenerationTest -PathType Leaf)) {
    Add-Result 'image-generation-tests' 'BLOCKED' 0 'tests/backend/test_remote_image_generation.py is missing'
  } else {
    Invoke-Checked 'image-generation-tests' $pythonPath @('-m', 'pytest', 'tests/backend/test_remote_image_generation.py', '-q') -ClearStudioDatabaseUrl
  }
}

$webPackage = Join-Path $RepoRoot 'apps/web/package.json'
if ((-not (Test-Path -LiteralPath $webPackage -PathType Leaf)) -or ($null -eq $pnpm)) {
  $reason = if (-not (Test-Path -LiteralPath $webPackage -PathType Leaf)) { 'apps/web/package.json is missing' } else { 'pnpm command is not installed' }
  Add-Result 'frontend' 'BLOCKED' 0 $reason
} else {
  try {
    $package = Get-Content -LiteralPath $webPackage -Raw -Encoding UTF8 | ConvertFrom-Json
    $scriptNames = @($package.scripts.PSObject.Properties | Select-Object -ExpandProperty Name)
    foreach ($scriptName in @('typecheck', 'build', 'lint', 'test')) {
      if ($scriptNames -contains $scriptName) {
        Invoke-Checked "frontend-$scriptName" ([IO.Path]::GetFullPath($pnpm.Source)) @('--filter', '@generation-studio/web', 'run', $scriptName) $RepoRoot
      } else {
        Add-Result "frontend-$scriptName" 'BLOCKED' 0 "package.json script '$scriptName' is missing"
      }
    }
  } catch {
    Add-Result 'frontend' 'FAIL' 1 $_.Exception.Message
  }
}

$overall = if (@($results | Where-Object { $_.status -eq 'FAIL' }).Count -gt 0) {
  'FAIL'
} elseif (@($results | Where-Object { $_.status -eq 'BLOCKED' }).Count -gt 0) {
  'BLOCKED'
} else {
  'PASS'
}
$receipt = [ordered]@{
  schema_version = '1.0'
  check = 'generation-studio-foundation'
  executed_at = [DateTime]::UtcNow.ToString('o')
  result = $overall
  checks = $results.ToArray()
}
$receipt | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $receiptPath -Encoding UTF8
$receiptDisplay = $receiptPath.Substring($RepoRoot.Length).TrimStart([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar).Replace('\', '/')
Write-Output ("generation-studio checks {0}; receipt {1}" -f $overall, $receiptDisplay)
if ($overall -ne 'PASS') { exit 1 }
