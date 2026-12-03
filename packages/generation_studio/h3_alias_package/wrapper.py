"""Comfy custom-node wrapper. Install only after lifecycle authorization."""
from importlib import import_module, util
from pathlib import Path
import sys

_name = "_73_official_alias_support"
_package = Path(__file__).resolve().parent / "alias_support"
_existing = sys.modules.get(_name)
if _existing is not None:
    if Path(getattr(_existing, "__file__", "")).resolve() != _package / "__init__.py":
        raise RuntimeError("official alias support package identity mismatch")
else:
    _spec = util.spec_from_file_location(_name, _package / "__init__.py", submodule_search_locations=[str(_package)])
    if _spec is None or _spec.loader is None:
        raise RuntimeError("official alias support package is unavailable")
    _module = util.module_from_spec(_spec)
    sys.modules[_name] = _module
    _spec.loader.exec_module(_module)
_hook = import_module(_name + ".h3_official_alias_attestation")
if not getattr(_hook, "_73_wrapper_registered", False):
    _hook._install_route()
    _hook._73_wrapper_registered = True
NODE_CLASS_MAPPINGS = {}
