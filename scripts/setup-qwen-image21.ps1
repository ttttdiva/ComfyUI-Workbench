# Qwen-Image-2.1専用環境。共有するCUDAライブラリは読み取り専用。
[CmdletBinding()]
param([string]$TorchSitePackages = 'D:\tool\ComfyUI_windows_portable\python_embeded\Lib\site-packages')
$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
$Runtime = Join-Path $Root '.runtime\qwen-image21'
$Python = Join-Path $Runtime 'venv\Scripts\python.exe'
$ExpectedDiffusersCommit = '80c7ed262aeffbeb43ef13ae04baeb9b84515a69'
$env:UV_CACHE_DIR = Join-Path $Runtime 'uv-cache'
$env:UV_HTTP_TIMEOUT = '600'
$env:PYTHONIOENCODING = 'utf-8'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:DO_NOT_TRACK = '1'

function Get-DiffusersDirectUrlCommitId {
    param(
        [Parameter(Mandatory = $true)]
        [string]$SitePackages
    )
    if (-not (Test-Path -LiteralPath $SitePackages)) {
        return $null
    }
    $distInfo = Get-ChildItem -LiteralPath $SitePackages -Directory -Filter 'diffusers-*.dist-info' -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $distInfo) {
        return $null
    }
    $directUrlPath = Join-Path $distInfo.FullName 'direct_url.json'
    if (-not (Test-Path -LiteralPath $directUrlPath)) {
        return $null
    }
    try {
        $raw = Get-Content -LiteralPath $directUrlPath -Raw -ErrorAction Stop
        $parsed = $raw | ConvertFrom-Json -ErrorAction Stop
        $commitId = [string]$parsed.vcs_info.commit_id
        if ([string]::IsNullOrWhiteSpace($commitId)) {
            return $null
        }
        return $commitId.Trim()
    } catch {
        return $null
    }
}

if (-not (Test-Path $Python)) {
    uv venv (Join-Path $Runtime 'venv') --python (Join-Path $Root '.venv\Scripts\python.exe')
    if ($LASTEXITCODE -ne 0) { throw '専用Python環境の作成に失敗しました。' }
}

$QwenSitePackages = Join-Path $Runtime 'venv\Lib\site-packages'
# 再利用は import 可否ではなく、direct_url.json の commit_id が期待値と一致する場合のみ。
$InstalledCommit = Get-DiffusersDirectUrlCommitId -SitePackages $QwenSitePackages
$ReuseExisting = ($InstalledCommit -eq $ExpectedDiffusersCommit)
if ($ReuseExisting) {
    Write-Host "既存Qwen環境を再利用します（diffusers commit=$InstalledCommit、再取得なし）。"
} else {
    if ($null -eq $InstalledCommit) {
        Write-Host 'diffusers の direct_url.json が無い、または不正のため再導入します。'
    } else {
        Write-Host "diffusers commit 不一致のため再導入します: installed=$InstalledCommit expected=$ExpectedDiffusersCommit"
    }
}

if (-not $ReuseExisting) {
    $SharedTorch = Test-Path (Join-Path $TorchSitePackages 'torch\__init__.py')
    if ($SharedTorch) {
        # 専用site-packagesを優先し、既存CUDA版torchを再取得しない。
        [IO.File]::WriteAllText((Join-Path $Runtime 'venv\Lib\site-packages\qwen-shared-torch.pth'), $TorchSitePackages + "`n", [Text.UTF8Encoding]::new($false))
        & $Python -c "import torch; assert torch.cuda.is_available(); print('共有PyTorch（読み取り専用）:', torch.__version__)"
        if ($LASTEXITCODE -ne 0) { throw '共有PyTorchのCUDA確認に失敗しました。' }
    } else {
        uv pip install --python $Python --index-url https://download.pytorch.org/whl/cu128 'torch==2.9.1' 'torchvision==0.24.1'
        if ($LASTEXITCODE -ne 0) { throw 'CUDA版PyTorchの導入に失敗しました。' }
    }
    uv pip install --python $Python "diffusers @ git+https://github.com/huggingface/diffusers.git@$ExpectedDiffusersCommit" 'transformers>=5.17,<6' 'pillow>=11,<13' 'safetensors>=0.6' 'sentencepiece>=0.2' 'psutil>=5.9' 'pyyaml>=6'
    if ($LASTEXITCODE -ne 0) { throw 'Qwen-Image-2.1依存の導入に失敗しました。' }
    # accelerateのtorch依存は上で実CUDA確認済み。別のtorchを導入しない。
    uv pip install --python $Python --no-deps 'accelerate>=1.10,<2'
    if ($LASTEXITCODE -ne 0) { throw 'accelerateの導入に失敗しました。' }
}
# peftはtorchを別版で引き込むため --no-deps。共有CUDA torchを置き換えない。
$TorchBefore = & $Python -c "import torch; print(torch.__version__, int(torch.cuda.is_available()))"
if ($LASTEXITCODE -ne 0) { throw 'PEFT導入前のtorch確認に失敗しました。' }
uv pip install --python $Python --no-deps 'peft>=0.17,<1'
if ($LASTEXITCODE -ne 0) { throw 'peftの導入に失敗しました。' }
# importに必要な軽量依存だけ足す（torchは触らない）。
& $Python -c "import peft" 2>$null
if ($LASTEXITCODE -ne 0) {
    uv pip install --python $Python 'packaging' 'numpy' 'pyyaml' 'tqdm' 'psutil' 'safetensors' 'huggingface-hub'
    if ($LASTEXITCODE -ne 0) { throw 'peft用の軽量依存の導入に失敗しました。' }
    & $Python -c "import peft"
    if ($LASTEXITCODE -ne 0) { throw 'peftのimportに失敗しました。' }
}
$TorchAfter = & $Python -c "import torch; print(torch.__version__, int(torch.cuda.is_available()))"
if ($LASTEXITCODE -ne 0) { throw 'PEFT導入後のtorch確認に失敗しました。' }
if ($TorchBefore -ne $TorchAfter) {
    throw "PEFT導入でtorchが変化しました: before=[$TorchBefore] after=[$TorchAfter]"
}
if (-not ($TorchAfter -match ' 1$')) {
    throw 'PEFT導入後にCUDAが利用できません。'
}

# receipt の revision は自己申告せず、インストール後の direct_url.json から読む。
$VerifiedCommit = Get-DiffusersDirectUrlCommitId -SitePackages $QwenSitePackages
if ($VerifiedCommit -ne $ExpectedDiffusersCommit) {
    throw "diffusers_revision 不一致: installed=[$VerifiedCommit] expected=[$ExpectedDiffusersCommit]"
}

& $Python -c @"
import json, sys, torch, diffusers, transformers, peft
from pathlib import Path
from diffusers import QwenImage21Pipeline

assert torch.cuda.is_available(), 'CUDA unavailable'

mixin_ok = False
try:
    from diffusers.loaders import QwenImageLoraLoaderMixin as _M
    mixin_ok = isinstance(_M, type)
except Exception:
    try:
        from diffusers.loaders.lora_pipeline import QwenImageLoraLoaderMixin as _M
        mixin_ok = isinstance(_M, type)
    except Exception:
        mixin_ok = False

receipt = {
    'pipeline': 'QwenImage21Pipeline',
    'diffusers_revision': sys.argv[2],
    'torch': torch.__version__,
    'diffusers': diffusers.__version__,
    'transformers': transformers.__version__,
    'cuda': True,
    'peft': peft.__version__,
    'qwen_image_lora_loader_mixin': mixin_ok,
    'load_lora_weights': hasattr(QwenImage21Pipeline, 'load_lora_weights'),
    'set_adapters': hasattr(QwenImage21Pipeline, 'set_adapters'),
}
Path(sys.argv[1]).write_text(json.dumps(receipt), encoding='utf-8')
print('QwenImage21Pipeline / peft / CUDA 確認完了')
print(json.dumps(receipt, ensure_ascii=False))
"@ (Join-Path $Runtime 'runtime-receipt.json') $VerifiedCommit
if ($LASTEXITCODE -ne 0) { throw 'QwenImage21PipelineのimportまたはCUDA確認に失敗しました。' }
uv pip freeze --python $Python | Set-Content -Encoding utf8 (Join-Path $Runtime 'requirements-installed.txt')
