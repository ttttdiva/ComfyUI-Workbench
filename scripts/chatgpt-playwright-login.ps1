<##
.SYNOPSIS
    Workbench専用ChatGPT Playwright profileの初回ログイン画面を通常Chromeで開く。

.DESCRIPTION
    初回認証だけは通常のChrome UIで利用者が完了する。AoiTalkのprofileやcookieを
    参照・コピーせず、任意の実行ファイルや任意URLも受け付けない。ログイン後に
    このChromeを閉じると、Studio workerのPlaywright laneが同じ専用profileを再利用する。
##>

[CmdletBinding()]
param()

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$localAppData = [Environment]::GetFolderPath("LocalApplicationData")
if ([string]::IsNullOrWhiteSpace($localAppData)) {
    throw "LOCALAPPDATAが解決できません。"
}

$trustedRoot = [IO.Path]::GetFullPath((Join-Path $localAppData "ComfyUI-Workbench"))
$profileDir = [IO.Path]::GetFullPath((Join-Path $trustedRoot "generation-studio\chatgpt-web-profile"))
$separator = [IO.Path]::DirectorySeparatorChar
if (-not $profileDir.StartsWith($trustedRoot.TrimEnd("\", "/") + $separator, [StringComparison]::OrdinalIgnoreCase)) {
    throw "ChatGPT profileがWorkbench所有root外です。"
}
if ($profileDir -match "(?i)AoiTalk") {
    throw "AoiTalk profileは使用できません。"
}

if (Test-Path -LiteralPath $profileDir) {
    $profileItem = Get-Item -LiteralPath $profileDir -Force
    if (($profileItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "ChatGPT profileはsymlink/reparse pointにできません。"
    }
} else {
    New-Item -ItemType Directory -Force -Path $profileDir | Out-Null
}

$chromeCandidates = @(
    (Join-Path $env:ProgramFiles "Google\Chrome\Application\chrome.exe"),
    (Join-Path ${env:ProgramFiles(x86)} "Google\Chrome\Application\chrome.exe"),
    (Join-Path $env:LOCALAPPDATA "Google\Chrome\Application\chrome.exe"),
    (Join-Path $env:ProgramFiles "Microsoft\Edge\Application\msedge.exe"),
    (Join-Path ${env:ProgramFiles(x86)} "Microsoft\Edge\Application\msedge.exe"),
    (Join-Path $env:LOCALAPPDATA "Microsoft\Edge\Application\msedge.exe")
) | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Leaf) }

$chromePath = $chromeCandidates | Select-Object -First 1
if ([string]::IsNullOrWhiteSpace($chromePath)) {
    throw "固定候補のChrome/Edge実行ファイルが見つかりません。"
}

$process = Start-Process -FilePath $chromePath -ArgumentList @(
    "--user-data-dir=$profileDir",
    "https://chatgpt.com/auth/login"
) -PassThru

[pscustomobject]@{
    status = "login_window_opened"
    process_id = $process.Id
    browser = [IO.Path]::GetFileName($chromePath)
    profile_dir = $profileDir
} | ConvertTo-Json -Compress
