import ctypes
import ast
from pathlib import Path
from types import SimpleNamespace
import pytest


def load():
    source = Path(__file__).resolve().parents[2] / 'packages/generation_studio/backup_contract.py'
    tree = ast.parse(source.read_text(encoding='utf-8-sig'))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in {'_pid_is_live', '_windows_pid_is_live'}]
    assert len(functions) == 2
    namespace = {'Any': object}
    import os
    namespace['os'] = os
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    # Separate globals per test so replacing os does not alter process-wide os.name.
    class Module:
        def __getattr__(self, name): return namespace[name]
        def __setattr__(self, name, value): namespace[name] = value
    return Module()


class Function:
    def __init__(self, result):
        self.result = result
        self.calls = []
    def __call__(self, *args):
        self.calls.append(args)
        return self.result


def setup_win(monkeypatch, *, handle=123, result=258, error=0):
    module = load()
    def forbidden(*args):
        pytest.fail('os.kill must not be called on Windows')
    module.os = SimpleNamespace(name='nt', kill=forbidden)
    api = SimpleNamespace(OpenProcess=Function(handle), WaitForSingleObject=Function(result), CloseHandle=Function(1))
    monkeypatch.setattr(ctypes, 'WinDLL', lambda *a, **k: api, raising=False)
    monkeypatch.setattr(ctypes, 'get_last_error', lambda: error, raising=False)
    monkeypatch.setattr(ctypes, 'WinError', lambda code: OSError(code, 'synthetic Windows error'), raising=False)
    return module, api


@pytest.mark.parametrize('result,expected', [(258, True), (0, False)])
def test_windows_wait(monkeypatch, result, expected):
    module, api = setup_win(monkeypatch, result=result)
    assert module._pid_is_live(42) is expected
    assert api.OpenProcess.calls == [(0x00100000, False, 42)]
    assert api.WaitForSingleObject.calls == [(123, 0)]
    assert api.CloseHandle.calls == [(123,)]


@pytest.mark.parametrize('error,expected', [(5, True), (87, False)])
def test_windows_open_error(monkeypatch, error, expected):
    module, api = setup_win(monkeypatch, handle=0, error=error)
    assert module._pid_is_live(42) is expected
    assert not api.WaitForSingleObject.calls and not api.CloseHandle.calls


@pytest.mark.parametrize('handle,result,error', [(0, 258, 8), (123, 0xFFFFFFFF, 6)])
def test_windows_unknown_error(monkeypatch, handle, result, error):
    module, api = setup_win(monkeypatch, handle=handle, result=result, error=error)
    with pytest.raises(OSError) as exc:
        module._pid_is_live(42)
    assert exc.value.errno == error
    assert api.CloseHandle.calls == ([(123,)] if handle else [])


@pytest.mark.parametrize('pid', [None, 'invalid', 0, -1, 2**32])
def test_invalid_pid(monkeypatch, pid):
    module, api = setup_win(monkeypatch)
    assert module._pid_is_live(pid) is False
    assert not api.OpenProcess.calls


@pytest.mark.parametrize('error,expected', [(None, True), (PermissionError(), True), (ProcessLookupError(), False)])
def test_posix_unchanged(error, expected):
    module = load()
    calls = []
    def kill(*args):
        calls.append(args)
        if error: raise error
    module.os = SimpleNamespace(name='posix', kill=kill)
    assert module._pid_is_live(42) is expected
    assert calls == [(42, 0)]
