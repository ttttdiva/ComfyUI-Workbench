# Qwen Image 2.1 hook 更新の純粋な事前検証。呼出側が lock と所有状態を保証する。
# このファイル自体は launcher を起動せず、ファイルを変更しない。

function Assert-QwenHookRegularFile([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw 'Qwen hook の対象は通常ファイルでなければなりません'
    }
    $parent = $item.Directory
    while ($null -ne $parent) {
        if ($parent.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw 'Qwen hook のパスに reparse point があります'
        }
        $parent = $parent.Parent
    }
}

function Assert-QwenHookNoReparseAncestor([string]$Path) {
    # 存在する path 自体と全祖先の reparse point を拒否する。存在しない
    # 要素は飛ばし、存在する最も近い祖先まで確認する。marker/backup/stage
    # など未作成の path にも使う。
    $current = [IO.Path]::GetFullPath($Path)
    while ($null -ne $current -and $current -ne '') {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force -ErrorAction Stop
            if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw 'Qwen hook のパスに reparse point があります'
            }
        }
        $parent = [IO.Path]::GetDirectoryName($current)
        if ($null -eq $parent -or $parent -eq $current) { break }
        $current = $parent
    }
}

function Get-QwenHookFileHash([string]$Path) {
    Assert-QwenHookRegularFile $Path
    return (Get-FileHash -LiteralPath $Path -Algorithm SHA256 -ErrorAction Stop).Hash
}

function Get-QwenHookPlanState($Plan) {
    Assert-QwenHookNoReparseAncestor $Plan.Marker
    foreach ($stage in $Plan.Stages) { Assert-QwenHookNoReparseAncestor $stage }
    foreach ($backup in $Plan.Backups) { Assert-QwenHookNoReparseAncestor $backup }
    if (Test-Path -LiteralPath $Plan.Marker) { throw 'Qwen hook 更新 marker が存在します' }
    foreach ($stage in $Plan.Stages) {
        if (Test-Path -LiteralPath $stage) { throw 'Qwen hook stage が存在します' }
    }
    if ((Get-QwenHookFileHash $Plan.Source) -ne $Plan.NewHash) { throw 'Qwen hook source hash が不正です' }
    if (@($Plan.Targets).Count -ne 2 -or @($Plan.Backups).Count -ne 2 -or @($Plan.Stages).Count -ne 2) {
        throw 'Qwen hook 対象数が不正です'
    }
    $hashes = @($Plan.Targets | ForEach-Object { Get-QwenHookFileHash $_ })
    foreach ($backup in $Plan.Backups) {
        if (Test-Path -LiteralPath $backup) {
            if ((Get-QwenHookFileHash $backup) -ne $Plan.OldHash) { throw 'Qwen hook backup hash が不正です' }
        }
    }
    if (@($hashes | Where-Object { $_ -ne $Plan.NewHash }).Count -eq 0) { return 'NoOp' }
    if (@($hashes | Where-Object { $_ -ne $Plan.OldHash }).Count -eq 0) { return 'Update' }
    throw 'Qwen hook の対象 hash が不明または不一致です'
}

function New-QwenHookFixedLayout([string]$RepositoryRoot, [string]$ComfyRoot) {
    # 固定2fileの path/hash/marker を1か所で決める。外部 path は受け付けない。
    # NODE_SOURCE_SHA/SOURCE_SHA は上流 pin のため更新しない。
    $repo = [IO.Path]::GetFullPath($RepositoryRoot)
    $root = [IO.Path]::GetFullPath($ComfyRoot)
    $backupRoot = Join-Path $root 'ComfyUI/backup/73-qwen-image21-hook-lifecycle-20261107'
    $markerRoot = Join-Path $repo '.runtime/qwen-image21-hook-maintenance'
    $targets = @(
        (Join-Path $root 'ComfyUI/custom_nodes/73_h3_turbo_attestation/__init__.py'),
        (Join-Path $root 'ComfyUI/custom_nodes/73_official_alias_attestation/alias_support/h3_turbo_attestation.py')
    )
    # 固定pinのみ。合成hashはここでは読まない（製品pin固定）。
    # 合成計画は fixture（tests/launcher/qwen_image21_hook/lifecycle.ps1 の
    # Initialize-QwenHookLiveHarness）側の builder seam だけが用意する。
    $oldHash = 'DD002E4EC0AEA5C05E3456F6A30B11CB0657D0D5F1337E3FDD65F86FD722C6A0'
    $newHash = 'E3FD1D124FAFE6D853330C71040B2DC997CD891F874ECB00E13259A59FFCAD35'
    return [pscustomobject]@{
        RepositoryRoot=$repo; ComfyRoot=$root
        Source=(Join-Path $repo 'packages/generation_studio/h3_turbo_attestation.py')
        Targets=$targets
        Backups=@((Join-Path $backupRoot 'h3-old.py'), (Join-Path $backupRoot 'alias-old.py'))
        Stages=@($targets | ForEach-Object { Join-Path (Split-Path -Parent $_) '.__73_qwen_image21_hook_stage' })
        BackupRoot=$backupRoot; MarkerRoot=$markerRoot
        Marker=(Join-Path $markerRoot 'in-progress.marker')
        MarkerText='Qwen hook maintenance incomplete; inspect state and backup before recovery'
        OldHash=$oldHash
        NewHash=$newHash
    }
}

function New-QwenHookProductionPlan([string]$RepositoryRoot, [string]$ComfyRoot) {
    # 固定2fileの更新計画。生成時に全状態を fail closed で検証する。
    $layout = New-QwenHookFixedLayout $RepositoryRoot $ComfyRoot
    Assert-QwenHookNoReparseAncestor $layout.Marker
    foreach ($stage in $layout.Stages) { Assert-QwenHookNoReparseAncestor $stage }
    foreach ($backup in $layout.Backups) { Assert-QwenHookNoReparseAncestor $backup }
    if (Test-Path -LiteralPath $layout.Marker) { throw 'Qwen 更新の前回結果が未確定です。marker と backup、実際の状態を確認し正規復旧してください' }
    foreach ($stage in $layout.Stages) {
        if (Test-Path -LiteralPath $stage) { throw 'Qwen hook stage が存在します' }
    }
    if ((Get-QwenHookFileHash $layout.Source) -ne $layout.NewHash) { throw 'Qwen hook source hash が固定値と一致しません' }
    $installedHashes = @()
    foreach ($target in $layout.Targets) {
        $hash = Get-QwenHookFileHash $target
        if ($hash -notin @($layout.OldHash, $layout.NewHash)) { throw 'Qwen hook installed hash が旧新いずれとも一致しません' }
        $installedHashes += $hash
    }
    foreach ($backup in $layout.Backups) {
        if (Test-Path -LiteralPath $backup) {
            if ((Get-QwenHookFileHash $backup) -ne $layout.OldHash) { throw 'Qwen hook backup hash が旧固定値と一致しません' }
        }
    }
    return [pscustomobject]@{
        Mode='update'; RepositoryRoot=$layout.RepositoryRoot; ComfyRoot=$layout.ComfyRoot
        Source=$layout.Source; Targets=$layout.Targets; Backups=$layout.Backups; Stages=$layout.Stages
        BackupRoot=$layout.BackupRoot; MarkerRoot=$layout.MarkerRoot; Marker=$layout.Marker; MarkerText=$layout.MarkerText
        OldHash=$layout.OldHash; NewHash=$layout.NewHash; InstalledHashes=$installedHashes
    }
}

function Get-QwenHookRecoveryState($Plan) {
    # 明示回復の純粋な事前検証。marker が必須。backup は対象ごとに判定し、
    # 新 hash の対象だけ対応する旧 backup を必須とする。対象は old/new の
    # 混在を許す（中断時の部分更新を旧版へ戻す）。未知 hash・stage 残存は拒否する。
    if (@($Plan.Targets).Count -ne 2 -or @($Plan.Backups).Count -ne 2 -or @($Plan.Stages).Count -ne 2) {
        throw 'Qwen hook 対象数が不正です'
    }
    if ($Plan.Mode -ne 'old-recovery') { throw 'Qwen hook 復旧 plan ではありません' }
    if (-not (Test-Path -LiteralPath $Plan.Marker -PathType Leaf)) { throw 'Qwen hook 復旧 marker がありません' }
    Assert-QwenHookRegularFile $Plan.Marker
    Assert-QwenHookNoReparseAncestor $Plan.Marker
    foreach ($backup in $Plan.Backups) { Assert-QwenHookNoReparseAncestor $backup }
    foreach ($stage in $Plan.Stages) { Assert-QwenHookNoReparseAncestor $stage }
    $expected = [Text.Encoding]::UTF8.GetBytes([string]$Plan.MarkerText)
    $actual = [IO.File]::ReadAllBytes($Plan.Marker)
    if ($actual.Length -ne $expected.Length -or [Convert]::ToBase64String($actual) -cne [Convert]::ToBase64String($expected)) { throw 'Qwen hook 復旧 marker 内容が不正です' }
    if ((Get-QwenHookFileHash $Plan.Source) -ne $Plan.NewHash) { throw 'Qwen hook source hash が不正です' }
    foreach ($stage in $Plan.Stages) {
        if (Test-Path -LiteralPath $stage) { throw 'Qwen hook stage が存在します' }
    }
    # backup は対象ごとに判定する。新 hash の対象は対応する旧 backup が必須。
    # 旧 hash の対象は backup が無くても回復できる（対象自体が旧版のため）。
    # 既存 backup は OldHash でなければならない。
    for ($i = 0; $i -lt 2; $i++) {
        $targetHash = Get-QwenHookFileHash $Plan.Targets[$i]
        if ($targetHash -eq $Plan.NewHash) {
            if (-not (Test-Path -LiteralPath $Plan.Backups[$i] -PathType Leaf)) { throw 'Qwen hook 復旧 backup がありません' }
            if ((Get-QwenHookFileHash $Plan.Backups[$i]) -ne $Plan.OldHash) { throw 'Qwen hook 復旧 backup hash が不正です' }
        } elseif ($targetHash -eq $Plan.OldHash) {
            if ((Test-Path -LiteralPath $Plan.Backups[$i] -PathType Leaf) -and (Get-QwenHookFileHash $Plan.Backups[$i]) -ne $Plan.OldHash) { throw 'Qwen hook 復旧 backup hash が不正です' }
        } else {
            throw 'Qwen hook の対象 hash が不明です'
        }
    }
    foreach ($target in $Plan.Targets) {
        $hash = Get-QwenHookFileHash $target
        if ($hash -notin @($Plan.OldHash, $Plan.NewHash)) { throw 'Qwen hook の対象 hash が不明です' }
    }
    return 'Recover'
}

function Get-QwenHookRecoveryCompletionState($Plan) {
    # 回復後の完了判定。開始時の old/new 混在許容とは分け、両 target が
    # OldHash に戻っていることを必須にする。未知 hash・不正 backup・
    # 不明 stage・marker 不正は拒否する。
    if (@($Plan.Targets).Count -ne 2 -or @($Plan.Backups).Count -ne 2 -or @($Plan.Stages).Count -ne 2) {
        throw 'Qwen hook 対象数が不正です'
    }
    if ($Plan.Mode -ne 'old-recovery') { throw 'Qwen hook 復旧 plan ではありません' }
    if (-not (Test-Path -LiteralPath $Plan.Marker -PathType Leaf)) { throw 'Qwen hook 復旧 marker がありません' }
    Assert-QwenHookRegularFile $Plan.Marker
    Assert-QwenHookNoReparseAncestor $Plan.Marker
    foreach ($backup in $Plan.Backups) { Assert-QwenHookNoReparseAncestor $backup }
    foreach ($stage in $Plan.Stages) { Assert-QwenHookNoReparseAncestor $stage }
    $expected = [Text.Encoding]::UTF8.GetBytes([string]$Plan.MarkerText)
    $actual = [IO.File]::ReadAllBytes($Plan.Marker)
    if ($actual.Length -ne $expected.Length -or [Convert]::ToBase64String($actual) -cne [Convert]::ToBase64String($expected)) { throw 'Qwen hook 復旧 marker 内容が不正です' }
    if ((Get-QwenHookFileHash $Plan.Source) -ne $Plan.NewHash) { throw 'Qwen hook source hash が不正です' }
    foreach ($stage in $Plan.Stages) {
        if (Test-Path -LiteralPath $stage) { throw 'Qwen hook stage が存在します' }
    }
    # backup は対象ごとに判定する。両 target が OldHash の場合、対応する
    # backup が無くても完了とみなす（対象自体が旧版のため）。既存 backup は
    # OldHash でなければならない。
    for ($i = 0; $i -lt 2; $i++) {
        $targetHash = Get-QwenHookFileHash $Plan.Targets[$i]
        if ($targetHash -ne $Plan.OldHash) { throw 'Qwen hook 復旧が完了していません。対象が旧 hash ではありません' }
        if ((Test-Path -LiteralPath $Plan.Backups[$i] -PathType Leaf) -and (Get-QwenHookFileHash $Plan.Backups[$i]) -ne $Plan.OldHash) { throw 'Qwen hook 復旧 backup hash が不正です' }
    }
    return 'Recovered'
}

function New-QwenHookRecoveryPlan([string]$RepositoryRoot, [string]$ComfyRoot) {
    # 明示回復の計画。marker が必須。backup は対象ごとに判定する。生成時に全状態を fail closed で検証する。
    $layout = New-QwenHookFixedLayout $RepositoryRoot $ComfyRoot
    $plan = [pscustomobject]@{
        Mode='old-recovery'; RepositoryRoot=$layout.RepositoryRoot; ComfyRoot=$layout.ComfyRoot
        Source=$layout.Source; Targets=$layout.Targets; Backups=$layout.Backups; Stages=$layout.Stages
        BackupRoot=$layout.BackupRoot; MarkerRoot=$layout.MarkerRoot; Marker=$layout.Marker; MarkerText=$layout.MarkerText
        OldHash=$layout.OldHash; NewHash=$layout.NewHash
    }
    if ((Get-QwenHookRecoveryState $plan) -ne 'Recover') { throw 'Qwen hook 復旧対象ではありません' }
    return $plan
}
