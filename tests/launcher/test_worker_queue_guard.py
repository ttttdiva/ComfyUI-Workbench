from __future__ import annotations

import ast
import sqlite3
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / 'scripts/generation-studio.ps1').read_text(encoding='utf-8-sig')
FUNCTION = SOURCE.split('function Assert-WorkerQueueIdle(', 1)[1].split('\nfunction ', 1)[0]
PROBE = FUNCTION.split("$probe = @'\n", 1)[1].split("\n'@", 1)[0]
LEGACY_PROBE = FUNCTION.split("$legacyProbe = @'\n", 1)[1].split("\n'@", 1)[0]
LEGACY_SQL = next(
    node.args[0].value for node in ast.walk(ast.parse(LEGACY_PROBE))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    and node.func.attr == 'fetchval'
)
ASSIGNMENTS = {
    node.targets[0].id: ast.literal_eval(node.value)
    for node in ast.parse(PROBE).body
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
}
SCOPE = ('wsp_workspace1', 'prj_project01')


@pytest.fixture
def db():
    connection = sqlite3.connect(':memory:')
    connection.executescript('''
        CREATE TABLE runs (id TEXT, workspace_id TEXT, project_id TEXT, status TEXT,
            prompt_id TEXT, provider_generation_id TEXT, provider_generation_state TEXT,
            provider_execution_receipt TEXT, provider_next_reconcile_at TEXT,
            output_pending BOOLEAN DEFAULT 0, output_version_id TEXT,
            created_at TEXT DEFAULT '2026-01-01', updated_at TEXT DEFAULT '2026-01-01', attempt INTEGER DEFAULT 1);
        CREATE TABLE run_leases (run_id TEXT, lease_expires_at TEXT);
        CREATE TABLE run_attempts (run_id TEXT);
        CREATE TABLE llm_prompt_generation_jobs (workspace_id TEXT, project_id TEXT, status TEXT,
            lease_expires_at TEXT, lease_owner TEXT, claimed_by TEXT, heartbeat_at TEXT,
            fencing_token INTEGER DEFAULT 0, recovered_from TEXT, recovering BOOLEAN DEFAULT 0,
            recovery_count INTEGER DEFAULT 0, last_recovered_at TEXT, provider_generation_id TEXT,
            muse_native_state TEXT, output_json TEXT);
    ''')
    yield connection
    connection.close()


def protected(db):
    return sum(db.execute(ASSIGNMENTS[key], {'1': SCOPE[0], '2': SCOPE[1]}).fetchone()[0]
               for key in ('SQL', 'PROMPT_SQL'))


@pytest.mark.parametrize(('field', 'value'), [
    ('status', 'running'), ('status', 'claimed'), ('status', 'output_pending'),
    ('prompt_id', 'accepted'), ('provider_generation_id', 'accepted'),
    ('provider_generation_state', 'submit_uncertain'), ('provider_execution_receipt', '{}'),
    ('provider_next_reconcile_at', '2026-01-01'), ('output_pending', 1),
    ('output_version_id', 'out'), ('updated_at', '2026-01-02'),
])
def test_run_execution_evidence_blocks(db, field, value):
    db.execute('INSERT INTO runs (id, workspace_id, project_id, status) VALUES (?, ?, ?, ?)',
               ('run', *SCOPE, 'queued'))
    db.execute(f'UPDATE runs SET {field} = ?', (value,))
    assert protected(db) == 1


@pytest.mark.parametrize('evidence', ['lease', 'attempt', 'active_lease'])
def test_run_claim_evidence_blocks(db, evidence):
    db.execute('INSERT INTO runs (id, workspace_id, project_id, status) VALUES (?, ?, ?, ?)',
               ('run', *SCOPE, 'succeeded' if evidence == 'active_lease' else 'queued'))
    if evidence == 'attempt':
        db.execute('INSERT INTO run_attempts VALUES (?)', ('run',))
    else:
        db.execute('INSERT INTO run_leases VALUES (?, ?)', ('run', '2999-01-01' if evidence == 'active_lease' else '2000-01-01'))
    assert protected(db) == 1


def test_new_queued_and_unrelated_scope_do_not_block(db):
    db.execute('INSERT INTO runs (id, workspace_id, project_id, status, attempt) VALUES (?, ?, ?, ?, ?)',
               ('new', *SCOPE, 'queued', 1))
    db.execute('INSERT INTO runs (id, workspace_id, project_id, status) VALUES (?, ?, ?, ?)',
               ('other', SCOPE[0], 'prj_other000', 'running'))
    db.execute('INSERT INTO llm_prompt_generation_jobs (workspace_id, project_id, status) VALUES (?, ?, ?)',
               (SCOPE[0], 'prj_other000', 'running'))
    assert protected(db) == 0


@pytest.mark.parametrize(('field', 'value'), [
    ('status', 'running'), ('status', 'recovering'), ('lease_owner', 'worker'),
    ('fencing_token', 1), ('provider_generation_id', 'accepted'), ('muse_native_state', '{}'),
    ('output_json', '{}'), ('recovery_count', 1),
])
def test_prompt_active_or_execution_evidence_blocks(db, field, value):
    db.execute('INSERT INTO llm_prompt_generation_jobs (workspace_id, project_id, status) VALUES (?, ?, ?)',
               (*SCOPE, 'queued'))
    db.execute(f'UPDATE llm_prompt_generation_jobs SET {field} = ?', (value,))
    assert protected(db) == 1


@pytest.mark.parametrize(('workspace', 'project'), [('', 'prj_project01'), ('wsp_workspace1', ''),
                                                   ('bad', 'prj_project01'), ('wsp_workspace1', 'bad')])
def test_invalid_scope_fails_before_probe(workspace, project):
    script = f'''
$ErrorActionPreference = 'Stop'
function Get-RuntimeProperty($value, $name, $fallback) {{ if ($value.$name) {{ return $value.$name }}; return $fallback }}
function Invoke-Checked {{ throw 'probe reached' }}
function Assert-WorkerQueueIdle({FUNCTION}
try {{ Assert-WorkerQueueIdle ([pscustomobject]@{{ worker_workspace_id='{workspace}'; worker_project_id='{project}' }}) 'python' -ForWorkerRestart; exit 2 }}
catch {{ if ($_.Exception.Message -match 'scope is invalid') {{ exit 0 }}; exit 3 }}
'''
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
                            capture_output=True, timeout=30, check=False,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0


@pytest.mark.parametrize('status', ['queued', 'claimed', 'running', 'output_pending'])
def test_legacy_global_sql_blocks_active_run_in_other_scope(db, status):
    db.execute('INSERT INTO runs (id, workspace_id, project_id, status) VALUES (?, ?, ?, ?)',
               ('other', 'wsp_other000', 'prj_other000', status))
    assert db.execute(LEGACY_SQL).fetchone()[0] == 1
    assert protected(db) == 0


def test_only_restart_worker_opts_in_and_comfy_uses_default():
    restart = SOURCE.split('function Restart-Worker(', 1)[1].split('\nfunction ', 1)[0]
    comfy = SOURCE.split('function Assert-ComfyRestartIdle(', 1)[1].split('\nfunction ', 1)[0]
    assert 'Assert-WorkerQueueIdle $config $python -ForWorkerRestart' in restart
    assert 'Assert-WorkerQueueIdle $Config $PythonPath\n' in comfy
    assert SOURCE.count('-ForWorkerRestart') == 1


def test_default_mode_uses_legacy_probe_without_scope():
    script = f'''
$ErrorActionPreference = 'Stop'
function Get-ChildEnvironment($config, $unused) {{ return @{{}} }}
function Invoke-Checked($python, $arguments, $environment, $timeout, $cancel) {{
    if ($arguments[1] -notmatch "SELECT count\\(\\*\\) FROM runs WHERE status IN") {{ throw 'wrong probe' }}
}}
function Assert-WorkerQueueIdle({FUNCTION}
Assert-WorkerQueueIdle ([pscustomobject]@{{}}) 'python'
'''
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
                            capture_output=True, timeout=30, check=False,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode == 0, result.stderr.decode(errors='replace')
