"""In-process H3 Turbo attestation hook, installed as a Comfy custom node.

No standalone listener, request-controlled paths, GPU operations or credentials.
This file is copied verbatim as custom_nodes/73_h3_turbo_attestation/__init__.py.
"""
from __future__ import annotations

import asyncio
import ctypes
import hashlib
import json
import os
import re
import sys
import threading
import time
import types
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

SOURCE_SHA = "a22f222f11dfc337552371f7f288bf5928cb1fa80a6afb3f24075a8315d02f06"
GRID_SHA = "30eb3c2cc7fb6b470d9717ff840d359313ac27cd64b705e32da1baa10f72d6a8"
LORA_SHA = "5f3a626cd72c93a8b9318d6760c510bc5092d2ab13aaba1f932c5bab07a416d3"
BASE_SHA = "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"
GRID_NAME = "h3_silu_temb_grid.safetensors"
LORA_NAME = "minimax_h3_turbo_v4_step600_ema.safetensors"
BASE_NAME = "minimax_h3_fl2va_pruned_int8_convrot.official-comfyorg-e889202c.safetensors"
CLASS_NAMES = ("MiniMaxH3TurboLoRA", "MiniMaxH3TurboSampler")
ROUTE = "/73-internal/h3-turbo-attestation"
PH3_ROOTS_ROUTE = "/73-internal/ph3-image-roots"
PH3_CATEGORIES = ("diffusion_models", "text_encoders", "vae")
QWEN_IMAGE21_ROOTS_ROUTE = "/73-internal/qwen-image21-roots"
QWEN_IMAGE21_CATEGORIES = ("diffusion_models", "text_encoders", "vae", "loras")
_LOCK = threading.Lock()
_DEADLINE = threading.local()


# Static messages only; unrecognized exceptions are never reflected.
_SAFE_REASONS = {
    "ambiguous model winner": "ambiguous_model_winner",
    "ambiguous loader roots": "ambiguous_loader_roots",
    "missing loader roots": "missing_loader_roots",
    "loader winner mismatch": "loader_winner_mismatch",
    "pinned hash mismatch": "pinned_hash_mismatch",
    "inspection busy": "inspection_busy",
    "inspection deadline exceeded": "inspection_deadline",
    "loaded module missing": "loaded_module_missing",
    "module origin invalid": "module_origin_invalid",
    "grid cache is not CPU tensor": "grid_cache_invalid",
    "grid cache differs": "grid_cache_invalid",
    "grid cache changed": "grid_cache_invalid",
    "function type": "code_integrity_failure",
    "function code changed": "code_integrity_failure",
    "function defaults changed": "code_integrity_failure",
    "function wrapper changed": "code_integrity_failure",
    "wrapper closure changed": "code_integrity_failure",
    "wrapper target changed": "code_integrity_failure",
    "wrapper context changed": "code_integrity_failure",
    "wrapper closure value changed": "code_integrity_failure",
    "function globals changed": "code_integrity_failure",
    "class bases changed": "code_integrity_failure",
    "class members changed": "code_integrity_failure",
    "descriptor changed": "code_integrity_failure",
    "class value changed": "code_integrity_failure",
    "live node mapping changed": "code_integrity_failure",
    "node registration origin changed": "code_integrity_failure",
    "import binding changed": "code_integrity_failure",
    "module constants changed": "code_integrity_failure",
}


class AttestationError(ValueError):
    pass


@dataclass(frozen=True)
class Pins:
    source: str = SOURCE_SHA
    grid: str = GRID_SHA
    lora: str = LORA_SHA
    base: str = BASE_SHA
    grid_name: str = GRID_NAME
    lora_name: str = LORA_NAME
    base_name: str = BASE_NAME


def _identity(st):
    # Windows path stat and handle fstat can report different ctime precision.
    # Content is hashed every inspection; creation time is not a change token.
    return (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def _read_hash(path, expected, *, source=False):
    path = Path(path)
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = hashlib.sha256()
        chunks = []
        while chunk := stream.read(1024 * 1024):
            if time.monotonic() > getattr(_DEADLINE, "value", float("inf")):
                raise AttestationError("inspection deadline exceeded")
            digest.update(chunk)
            if source:
                chunks.append(chunk)
                if sum(map(len, chunks)) > 1024 * 1024:
                    raise AttestationError("source size")
        after = os.fstat(stream.fileno())
    if _identity(before) != _identity(after) or _identity(after) != _identity(path.stat()):
        raise AttestationError("file changed")
    data = b"".join(chunks) if source else None
    if source:
        if b"\r" in data.replace(b"\r\n", b""):
            raise AttestationError("source encoding")
        canonical = hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()
    else:
        canonical = digest.hexdigest()
    if canonical != expected:
        raise AttestationError("pinned hash mismatch")
    return digest.hexdigest(), data, _identity(after)


def _code(code):
    # Code equality includes constants recursively, exception tables, line info,
    # names and bytecode. Filename is the only non-semantic build location.
    consts = tuple(_code(c) if isinstance(c, types.CodeType) else c for c in code.co_consts)
    return code.replace(co_filename="<pinned>", co_consts=consts)


def _function(actual, expected, module_globals):
    if not isinstance(actual, types.FunctionType) or not isinstance(expected, types.FunctionType):
        raise AttestationError("function type")
    if _code(actual.__code__) != _code(expected.__code__):
        raise AttestationError("function code changed")
    if actual.__defaults__ != expected.__defaults__ or actual.__kwdefaults__ != expected.__kwdefaults__:
        raise AttestationError("function defaults changed")
    aw, ew = getattr(actual, "__wrapped__", None), getattr(expected, "__wrapped__", None)
    if (aw is None) != (ew is None):
        raise AttestationError("function wrapper changed")
    if aw is not None:
        ac, ec = actual.__closure__ or (), expected.__closure__ or ()
        if len(ac) != len(ec) or actual.__code__.co_freevars != expected.__code__.co_freevars:
            raise AttestationError("wrapper closure changed")
        for left, right in zip(ac, ec):
            av, ev = left.cell_contents, right.cell_contents
            if ev is ew:
                if av is not aw:
                    raise AttestationError("wrapper target changed")
            elif isinstance(ev, types.MethodType):
                if (not isinstance(av, types.MethodType) or av.__func__ is not ev.__func__
                        or type(av.__self__) is not type(ev.__self__)
                        or vars(av.__self__) != vars(ev.__self__)):
                    raise AttestationError("wrapper context changed")
            elif type(av) is not type(ev) or av != ev:
                raise AttestationError("wrapper closure value changed")
        _function(aw, ew, module_globals)
    elif expected.__globals__.get("__name__") == module_globals.get("__name__") and actual.__globals__ is not module_globals:
        raise AttestationError("function globals changed")


def _class(actual, expected, module_globals):
    if not isinstance(actual, type) or actual.__bases__ != expected.__bases__:
        raise AttestationError("class bases changed")
    a, e = vars(actual), vars(expected)
    keys = set(e) - {"__dict__", "__weakref__"}
    actual_keys = set(a) - {"__dict__", "__weakref__"}
    # Comfy's supported custom-node loader adds this registration metadata.
    if expected.__name__ in CLASS_NAMES and "RELATIVE_PYTHON_MODULE" in actual_keys:
        if a["RELATIVE_PYTHON_MODULE"] != "custom_nodes." + Path(module_globals["__file__"]).parent.name:
            raise AttestationError("node registration origin changed")
        actual_keys.remove("RELATIVE_PYTHON_MODULE")
    if actual_keys != keys:
        raise AttestationError("class members changed")
    for key in keys:
        av, ev = a[key], e[key]
        if isinstance(ev, (classmethod, staticmethod)):
            if type(av) is not type(ev):
                raise AttestationError("descriptor changed")
            _function(av.__func__, ev.__func__, module_globals)
        elif isinstance(ev, types.FunctionType):
            _function(av, ev, module_globals)
        elif av != ev:
            raise AttestationError("class value changed")


def _check_module(module, mapping, source):
    # Exec only source that has already passed the hard-coded official hash.
    # This creates fresh functions in the same Python process/version; it does
    # not consult pyc or invoke any model, sampler or GPU method.
    fresh = {"__name__": module.__name__, "__file__": module.__file__, "__package__": module.__package__}
    exec(compile(source, module.__file__, "exec", dont_inherit=True, optimize=sys.flags.optimize), fresh)  # noqa: S102
    actual = vars(module)
    for name, expected in fresh.items():
        if isinstance(expected, types.FunctionType) and expected.__module__ == module.__name__:
            _function(actual.get(name), expected, actual)
        elif isinstance(expected, type) and expected.__module__ == module.__name__:
            _class(actual.get(name), expected, actual)
        elif ((isinstance(expected, types.ModuleType) or
               (isinstance(expected, types.FunctionType) and expected.__module__ != module.__name__))
              and actual.get(name) is not expected):
            raise AttestationError("import binding changed")
    for name in CLASS_NAMES:
        if mapping.get(name) is not actual.get(name) or module.NODE_CLASS_MAPPINGS.get(name) is not actual.get(name):
            raise AttestationError("live node mapping changed")
    for name in ("SHIFT_V", "SHIFT_A"):
        if name in fresh and (type(actual.get(name)) is not type(fresh[name]) or actual[name] != fresh[name]):
            raise AttestationError("module constants changed")


def _winner(folder_paths, category, name):
    roots = folder_paths.get_folder_paths(category)
    if not isinstance(roots, (list, tuple)) or not roots:
        raise AttestationError("missing loader roots")
    paths = [Path(root).resolve() for root in roots]
    if len(set(map(os.path.normcase, map(str, paths)))) != len(paths):
        raise AttestationError("ambiguous loader roots")
    candidates = [(root / name).resolve() for root in paths if (root / name).is_file()]
    if len(candidates) != 1:
        raise AttestationError("ambiguous model winner")
    selected = folder_paths.get_full_path(category, name)
    if not selected or Path(selected).resolve(strict=True) != candidates[0]:
        raise AttestationError("loader winner mismatch")
    return tuple(map(str, paths)), candidates[0]


@contextmanager
def _read_lock(path):
    """Windows read share blocks new write/delete opens during inspection."""
    if os.name != "nt":
        raise AttestationError("Windows file sharing protection required")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p,
                                   ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise AttestationError("dependency cannot be protected")
    try:
        yield
    finally:
        kernel.CloseHandle(handle)


def inspect_runtime(nodes, folder_paths, *, pins=None, grid_loader=None):
    """Inspect live objects and loader state. Test seams are never request input."""
    pins = pins or Pins()
    mapping = nodes.NODE_CLASS_MAPPINGS
    cls = mapping.get(CLASS_NAMES[0])
    module = sys.modules.get(getattr(cls, "__module__", ""))
    if module is None or not getattr(module, "__file__", None):
        raise AttestationError("loaded module missing")
    source_path = Path(module.__file__).resolve(strict=True)
    if source_path.name != "__init__.py":
        raise AttestationError("module origin invalid")
    grid = source_path.parent / pins.grid_name
    lora_roots, lora = _winner(folder_paths, "loras", pins.lora_name)
    base_roots, base = _winner(folder_paths, "diffusion_models", pins.base_name)
    with ExitStack() as stack:
        for path in (source_path, grid, lora, base):
            stack.enter_context(_read_lock(path))
        if (_winner(folder_paths, "loras", pins.lora_name) != (lora_roots, lora)
                or _winner(folder_paths, "diffusion_models", pins.base_name) != (base_roots, base)):
            raise AttestationError("runtime winner changed before locking")
        source_sha, source, source_id = _read_hash(source_path, pins.source, source=True)
        _check_module(module, mapping, source)
        grid_sha, _, grid_id = _read_hash(grid, pins.grid)
        lora_sha, _, lora_id = _read_hash(lora, pins.lora)
        base_sha, _, base_id = _read_hash(base, pins.base)
        cache = getattr(module, "_EGRID", None)
        if cache is not None:
            # Reject GPU tensors rather than moving them to CPU or touching the GPU.
            import torch
            if not isinstance(cache, torch.Tensor) or cache.device.type != "cpu":
                raise AttestationError("grid cache is not CPU tensor")
            if grid_loader is None:
                from safetensors.torch import load_file
                grid_loader = lambda path: load_file(str(path), device="cpu")["silu_t_emb_grid"]
            expected = grid_loader(grid)
            if (not isinstance(expected, torch.Tensor) or expected.device.type != "cpu"
                    or cache.dtype != expected.dtype or cache.shape != expected.shape or not torch.equal(cache, expected)):
                raise AttestationError("grid cache differs")
        # Repeat checks after expensive work while ordinary writes remain blocked.
        _check_module(module, mapping, source)
        if (nodes.NODE_CLASS_MAPPINGS is not mapping
                or _winner(folder_paths, "loras", pins.lora_name) != (lora_roots, lora)
                or _winner(folder_paths, "diffusion_models", pins.base_name) != (base_roots, base)
                or any(_identity(p.stat()) != st for p, st in ((source_path, source_id), (grid, grid_id),
                                                               (lora, lora_id), (base, base_id)))
                or getattr(module, "_EGRID", None) is not cache):
            raise AttestationError("runtime changed during inspection")
        if cache is not None and not torch.equal(cache, expected):
            raise AttestationError("grid cache changed")
        roots_hash = hashlib.sha256(json.dumps([lora_roots, base_roots], separators=(",", ":")).encode()).hexdigest()
        return {"node_source_file_sha256": source_sha, "node_source_sha256": pins.source,
                "grid_sha256": grid_sha, "lora_sha256": lora_sha, "base_sha256": base_sha, "base_name": pins.base_name,
                "loader_roots_sha256": roots_hash, "grid_cache": "empty" if cache is None else "verified_cpu"}


def _run_probe(nonce, nodes, folder_paths):
    if not _LOCK.acquire(blocking=False):
        raise AttestationError("inspection busy")
    try:
        _DEADLINE.value = time.monotonic() + 540
        facts = inspect_runtime(nodes, folder_paths)
        return {"version": 1, "nonce": nonce, "pid": os.getpid(), "issued_at": int(time.time()), "dependencies": facts}
    finally:
        _DEADLINE.value = float("inf")
        _LOCK.release()


def _collect_roots(nonce, folder_paths, categories):
    """Capture the ordered roots from the in-process loader, never request paths."""
    roots = {}
    for category in categories:
        values = folder_paths.get_folder_paths(category)
        if (not isinstance(values, (list, tuple)) or not values or len(values) > 1024
                or any(type(value) is not str or not value or len(value) > 32768
                       or not os.path.isabs(value) or "\x00" in value for value in values)):
            raise AttestationError("invalid loader roots")
        roots[category] = list(values)
    return {"nonce": nonce, "pid": os.getpid(), "issued_at": int(time.time()), "roots": roots}


def _ph3_roots(nonce, folder_paths):
    return _collect_roots(nonce, folder_paths, PH3_CATEGORIES)


def _qwen_image21_roots(nonce, folder_paths):
    return _collect_roots(nonce, folder_paths, QWEN_IMAGE21_CATEGORIES)


def _probe_guard(request):
    """Return true only for the local nonce probe: loopback peer, Host, headers."""
    peer = request.transport.get_extra_info("peername") if request.transport else None
    host = request.headers.get("Host", "")
    return (
        bool(peer)
        and peer[0] == "127.0.0.1"
        and re.fullmatch(r"127\.0\.0\.1(?::[0-9]{1,5})?", host) is not None
        and "Origin" not in request.headers
        and request.headers.get("X-73-H3-Probe") == "1"
        and request.content_type == "application/json"
        and request.content_length is not None
        and request.content_length <= 128
    )


async def _read_probe_nonce(request):
    """Read exactly one nonce from the probe body; reject duplicate keys and extras."""
    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    body = json.loads(await request.read(), object_pairs_hook=unique_pairs)
    if (
        not isinstance(body, dict)
        or set(body) != {"nonce"}
        or type(body["nonce"]) is not str
        or not re.fullmatch(r"[0-9a-f]{64}", body["nonce"])
    ):
        raise ValueError("invalid request")
    return body["nonce"]


def _install_route():
    import folder_paths
    import nodes
    from aiohttp import web
    from server import PromptServer

    @PromptServer.instance.routes.post(PH3_ROOTS_ROUTE)
    async def ph3_roots_probe(request):
        if not _probe_guard(request):
            raise web.HTTPForbidden()
        try:
            nonce = await _read_probe_nonce(request)
            return web.json_response(
                _ph3_roots(nonce, folder_paths), headers={"Cache-Control": "no-store"}
            )
        except (ValueError, TypeError, KeyError, OSError):
            raise web.HTTPServiceUnavailable() from None

    @PromptServer.instance.routes.post(QWEN_IMAGE21_ROOTS_ROUTE)
    async def qwen_image21_roots_probe(request):
        if not _probe_guard(request):
            raise web.HTTPForbidden()
        try:
            nonce = await _read_probe_nonce(request)
            return web.json_response(
                _qwen_image21_roots(nonce, folder_paths), headers={"Cache-Control": "no-store"}
            )
        except (ValueError, TypeError, KeyError, OSError):
            raise web.HTTPServiceUnavailable() from None

    @PromptServer.instance.routes.post(ROUTE)
    async def probe(request):
        peer = request.transport.get_extra_info("peername") if request.transport else None
        host = request.headers.get("Host", "")
        if (not peer or peer[0] != "127.0.0.1" or not re.fullmatch(r"127\.0\.0\.1(?::[0-9]{1,5})?", host)
                or "Origin" in request.headers or request.headers.get("X-73-H3-Probe") != "1"
                or request.content_type != "application/json" or request.content_length is None
                or request.content_length > 128):
            raise web.HTTPForbidden()
        try:
            body = await request.json()
            if not isinstance(body, dict) or set(body) != {"nonce"} or not re.fullmatch(r"[0-9a-f]{64}", body["nonce"]):
                raise ValueError("invalid request")
            result = await asyncio.to_thread(_run_probe, body["nonce"], nodes, folder_paths)
            return web.json_response(result, headers={"Cache-Control": "no-store"})
        except AttestationError as exc:
            # Only fixed strings owned by this module are translated. Never send
            # exception text, filesystem paths, keys or attacker-controlled data.
            reason = _SAFE_REASONS.get(str(exc), "internal_error")
            return web.json_response({"reason": reason}, status=503, headers={"Cache-Control": "no-store"})
        except (ValueError, TypeError, KeyError, OSError):
            raise web.HTTPServiceUnavailable() from None


# The file is importable by CPU tests without ComfyUI. Installed custom node is
# loaded by Comfy under its custom-node module name, and registers its route.
if __name__.startswith("custom_nodes") or Path(__file__).parent.name == "73_h3_turbo_attestation":
    _install_route()
NODE_CLASS_MAPPINGS = {}
