from pathlib import Path
import json
import os
import shutil
import subprocess

import pytest

LAUNCHER = Path(__file__).resolve().parents[2] / 'scripts' / 'generation-studio.ps1'


def test_direct_restart_rejects_unverified_processes_and_connections():
    shell = shutil.which('powershell') or shutil.which('pwsh')
    if not shell:
        pytest.skip('PowerShell unavailable')
    source = LAUNCHER.read_text(encoding='utf-8-sig')
    function = 'function Assert-DirectApiRestartSafe' + source.split('function Assert-DirectApiRestartSafe', 1)[1].split('\nfunction ', 1)[0]
    harness = r'''
$scenario=$env:DIRECT_SCENARIO
$DirectApiPort=8001; $DirectApiHost='127.0.0.1'
$identity=[pscustomobject]@{pid=10; creation_date='created'}
$childIdentity=[pscustomobject]@{pid=11; creation_date='child'}
$component=[pscustomobject]@{owned=$true; root_pid=10; pid=10; root_identity=$identity; marker='apps.api.direct_main'; executable='python'; tree_identities=@($identity,$childIdentity)}
$config=[pscustomobject]@{launcher_id='owner'}
$state=[pscustomobject]@{launcher_id='owner'; launcher_mode='noninteractive'}
function Get-RuntimeProperty($o,$n,$d) { if ($null -eq $o -or $null -eq $o.$n) { return $d }; return $o.$n }
function Get-ManagedProcess { if ($scenario -ne 'root') { return 'live' } }
function Get-DescendantProcessIds { if ($scenario -eq 'unknown') { return 12 }; return 11 }
function Get-CimInstance { param($ClassName,$Filter,$ErrorAction) return [pscustomobject]@{pid=[int]($Filter -replace 'ProcessId=','')} }
function Test-ProcessIdentity($p,$i) { return $scenario -ne 'reused' -and $p.pid -eq $i.pid }
function Get-NetTCPConnection { param($LocalPort,$ErrorAction) $pidValue=if ($scenario -eq 'foreign-listener') { 99 } else { 11 }; [pscustomobject]@{State='Listen'; LocalAddress='127.0.0.1'; OwningProcess=$pidValue}; if ($scenario -eq 'connection') { [pscustomobject]@{State='Established'; LocalAddress='127.0.0.1'; OwningProcess=11} } }
switch ($scenario) { 'owner' {$state.launcher_id='other'} 'mode' {$state.launcher_mode='backup-db'} 'unowned' {$component.owned=$false} 'marker' {$component.marker='other'} }
try { Assert-DirectApiRestartSafe $config $state $component; $accepted=$true } catch { $accepted=$false }
@{accepted=$accepted} | ConvertTo-Json -Compress
'''
    for scenario in ('ok', 'owner', 'mode', 'unowned', 'marker', 'root', 'unknown', 'reused', 'foreign-listener', 'connection'):
        result = subprocess.run([shell, '-NoProfile', '-NonInteractive', '-Command', '-'], input=function+'\n'+harness, text=True, capture_output=True, encoding='utf-8', errors='replace', timeout=15, env=dict(os.environ, DIRECT_SCENARIO=scenario), creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip().splitlines()[-1]) == {'accepted': scenario == 'ok'}, (scenario, result.stdout, result.stderr)


def test_direct_restart_controller_is_narrow_and_saves_after_stop():
    source = LAUNCHER.read_text(encoding='utf-8-sig')
    action = source.split('function Restart-DirectApi', 1)[1].split('\nfunction ', 1)[0]
    assert action.index('Assert-DirectApiRestartSafe') < action.index("Stop-Component 'direct_api'") < action.index("Set-RuntimeProperty $components 'direct_api' $null") < action.index('Save-State') < action.index('Ensure-DirectApi')
    assert 'Assert-WorkerQueueIdle' not in action
    assert 'Ensure-Worker' not in action
    assert 'Ensure-Comfy' not in action


def test_direct_restart_does_not_start_after_failed_preflight_or_stop():
    shell = shutil.which('powershell') or shutil.which('pwsh')
    if not shell:
        pytest.skip('PowerShell unavailable')
    source = LAUNCHER.read_text(encoding='utf-8-sig')
    function = 'function Restart-DirectApi' + source.split('function Restart-DirectApi', 1)[1].split('\nfunction ', 1)[0]
    harness = r'''
$script:events=[System.Collections.Generic.List[string]]::new()
$state=[pscustomobject]@{components=[pscustomobject]@{direct_api='old'; worker='unchanged'}}
function Assert-StartNotCanceled {}
function Get-Config { return 'config' }
function Load-State { return $state }
function Get-RuntimeProperty($o,$n,$d) { return $o.$n }
function Get-PythonPath { return 'python' }
function Assert-DirectApiRestartSafe { $script:events.Add('check'); if ($env:DIRECT_FAIL -eq 'check') { throw 'failed' } }
function Stop-Component { $script:events.Add('stop'); if ($env:DIRECT_FAIL -eq 'stop') { throw 'failed' } }
function Set-RuntimeProperty($o,$n,$v) { $o.$n=$v }
function Save-State { $script:events.Add('save') }
function Ensure-DirectApi { $script:events.Add('ensure') }
try { Restart-DirectApi } catch {}
@{events=@($script:events.ToArray()); worker=$state.components.worker} | ConvertTo-Json -Compress
'''
    for failure, expected in [('check', ['check']), ('stop', ['check', 'stop']), ('none', ['check', 'stop', 'save', 'ensure', 'save'])]:
        result = subprocess.run([shell, '-NoProfile', '-NonInteractive', '-Command', '-'], input=function+'\n'+harness, text=True, capture_output=True, encoding='utf-8', errors='replace', timeout=15, env=dict(os.environ, DIRECT_FAIL=failure), creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout.strip().splitlines()[-1]) == {'events': expected, 'worker': 'unchanged'}
