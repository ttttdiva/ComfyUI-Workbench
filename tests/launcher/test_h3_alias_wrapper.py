"""公式 alias wrapper の namespace と登録数を合成 Comfy で検証する。"""
import importlib
import importlib.util
import shutil
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_alias_wrapper_registers_once_without_turbo_route(monkeypatch):
    routes = []

    class Routes:
        def post(self, path):
            def register(fn):
                routes.append(path)
                return fn
            return register

    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(instance=types.SimpleNamespace(routes=Routes()))
    monkeypatch.setitem(sys.modules, "server", server)
    monkeypatch.setitem(sys.modules, "nodes", types.ModuleType("nodes"))
    monkeypatch.setitem(sys.modules, "folder_paths", types.ModuleType("folder_paths"))
    runtime = ROOT / ".runtime"
    runtime.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="h3-alias-wrapper-", dir=runtime) as temp:
        package = Path(temp) / "73_official_alias_attestation"
        support = package / "alias_support"
        support.mkdir(parents=True)
        src = ROOT / "packages" / "generation_studio"
        shutil.copyfile(src / "h3_alias_package" / "wrapper.py", package / "__init__.py")
        shutil.copyfile(src / "h3_alias_package" / "support_init.py", support / "__init__.py")
        for name in ("h3_turbo_attestation.py", "h3_official_alias_attestation.py"):
            shutil.copyfile(src / name, support / name)
        assert (support / "__init__.py").read_bytes() == b""
        old_bytecode = sys.dont_write_bytecode
        sys.dont_write_bytecode = True
        try:
            for _ in range(2):
                spec = importlib.util.spec_from_file_location("custom_nodes.test_alias", package / "__init__.py")
                assert spec and spec.loader
                wrapper = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(wrapper)
                assert wrapper.NODE_CLASS_MAPPINGS == {}
            helper = importlib.import_module("_73_official_alias_support.h3_turbo_attestation")
            assert helper.__name__ == "_73_official_alias_support.h3_turbo_attestation"
            assert routes == ["/73-internal/h3-official-alias-attestation"]
        finally:
            sys.dont_write_bytecode = old_bytecode
            for name in list(sys.modules):
                if name == "_73_official_alias_support" or name.startswith("_73_official_alias_support."):
                    del sys.modules[name]
