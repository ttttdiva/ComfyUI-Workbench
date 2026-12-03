"""P-H3 の実 loader 解決・固定モデル検証。絶対パスは process 外へ返さない。

API/worker は同じ Comfy instance の server-owned root resolver を渡せる。
既定 resolver は launcher の root と extra_model_paths.yaml から標準探索順を
再構築する。任意 client path / client checksum / client root は受け取らない。
本検証は提出直前の証拠であり、Comfy が後で開くファイルをロックするものではない。
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from .ph3_image_profiles import PH3_IMAGE_ASSETS, PH3_IMAGE_REVISION

_CATEGORIES = {"unet": "diffusion_models", "encoder": "text_encoders", "upsampler": "text_encoders", "vae": "vae"}
_DEFAULT_FOLDERS = {"diffusion_models": ("unet", "diffusion_models"), "text_encoders": ("text_encoders", "clip"), "vae": ("vae",)}
_ALIASES = {"unet": "diffusion_models", "clip": "text_encoders"}
RootResolver = Callable[[str], Sequence[Path]]


class _Unverified(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    # Windows の stat と fstat は ctime の意味が異なる版がある。
    return _identity(left)[:-1] == _identity(right)[:-1]


def _path_id(path: Path) -> str:
    return hashlib.sha256(os.path.normcase(str(path)).encode("utf-8")).hexdigest()


def _change_time(stream: Any, info: os.stat_result) -> int:
    """Windows Path.stat の作成日時ではなく、handle の実 ChangeTime を使う。"""
    if os.name != "nt":
        return info.st_ctime_ns
    import ctypes
    import msvcrt
    from ctypes import wintypes
    class FileBasicInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_longlong) for name in
                    ("CreationTime", "LastAccessTime", "LastWriteTime", "ChangeTime")] + [("FileAttributes", wintypes.DWORD)]
    api = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    api.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    api.restype = wintypes.BOOL
    result = FileBasicInfo()
    if not api(wintypes.HANDLE(msvcrt.get_osfhandle(stream.fileno())), 0,
               ctypes.byref(result), ctypes.sizeof(result)):
        raise ctypes.WinError(ctypes.get_last_error())
    return result.ChangeTime


def _stable_file_identity(path: Path) -> tuple[int, ...]:
    before = path.stat()
    if not stat.S_ISREG(before.st_mode):
        raise _Unverified("unknown")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        changed = _change_time(stream, opened)
        if not _same_file(before, opened):
            raise _Unverified("changed")
        if _identity(os.fstat(stream.fileno())) != _identity(opened) or _change_time(stream, opened) != changed:
            raise _Unverified("changed")
    if _identity(path.stat()) != _identity(before):
        raise _Unverified("changed")
    return (*_identity(before), changed)


class Ph3ImageHashCache:
    """同一実体/size/mtime/変更日時のみ再利用する bounded process-local cache。"""
    def __init__(self, max_entries: int = 16):
        self.max_entries = max(1, max_entries)
        self._entries: OrderedDict[tuple[Any, ...], str] = OrderedDict()
        self._lock = threading.RLock()

    def sha256(self, path: Path) -> str:
        with self._lock:
            before = path.stat()
            if not stat.S_ISREG(before.st_mode):
                raise _Unverified("unknown")
            with path.open("rb") as stream:
                opened = os.fstat(stream.fileno())
                changed = _change_time(stream, opened)
                if not _same_file(before, opened):
                    raise _Unverified("changed")
                key = (os.path.normcase(str(path)), *_identity(before), changed)
                cached = self._entries.get(key)
                digest = cached if cached is not None else hashlib.file_digest(stream, "sha256").hexdigest()
                if (_identity(os.fstat(stream.fileno())) != _identity(opened)
                        or _change_time(stream, opened) != changed):
                    raise _Unverified("changed")
            if _identity(path.stat()) != _identity(before):
                raise _Unverified("changed")
            for prior in [item for item in self._entries if item[0] == key[0] and item != key]:
                self._entries.pop(prior, None)
            self._entries[key] = digest
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
            return digest


_HASH_CACHE = Ph3ImageHashCache()


def resolve_ph3_image_search_roots(
    category: str, *, environ: Mapping[str, str] | None = None,
    extra_model_paths_configs: Sequence[Path] = (),
    output_directory: Path | None = None,
    base_directory: Path | None = None,
    models_directory: Path | None = None,
) -> tuple[Path, ...]:
    """server-owned 起動設定だけで Comfy の標準→YAML→output 探索順を再構築。

    追加 config と output override は実 Comfy 起動引数からサーバーが注入する。
    API request/selection から渡してはならない。欠測した追加 config は黙認しない。
    """
    if category not in _DEFAULT_FOLDERS:
        raise _Unverified("unknown")
    from .comfy import _add_comfy_folder_path, _existing_directory, _resolve_comfy_ui_dir
    env = os.environ if environ is None else environ
    raw = next((str(env.get(key) or "").strip() for key in ("GENERATION_STUDIO_COMFY_ROOT", "COMFYUI_PORTABLE_ROOT") if str(env.get(key) or "").strip()), "")
    root = _existing_directory(raw) if raw and Path(raw).is_absolute() else None
    ui = _resolve_comfy_ui_dir(root) if root is not None else None
    if root is None or ui is None:
        raise _Unverified("unknown")
    if isinstance(extra_model_paths_configs, (str, bytes)) or not isinstance(extra_model_paths_configs, Sequence):
        raise _Unverified("unknown")
    base = ui if base_directory is None else Path(base_directory)
    configured_models = str(env.get("GENERATION_STUDIO_COMFY_MODELS_DIRECTORY") or "").strip()
    models = Path(models_directory or configured_models) if models_directory is not None or configured_models else base / "models"
    if not base.is_absolute() or not models.is_absolute():
        raise _Unverified("unknown")
    paths = [models / folder for folder in _DEFAULT_FOLDERS[category]]
    initial = ui / "extra_model_paths.yaml"
    configs = []
    if initial.exists():
        configs.append(initial)
    elif initial.is_symlink():
        raise _Unverified("unknown")
    for raw_config in extra_model_paths_configs:
        if not isinstance(raw_config, (str, Path)):
            raise _Unverified("unknown")
        config = Path(raw_config)
        if not config.is_absolute() or not config.is_file():
            raise _Unverified("unknown")
        configs.append(config)
    for config in configs:
        _append_ph3_config_paths(paths, category, config)
    output = base / "output" if output_directory is None else Path(output_directory)
    if not output.is_absolute():
        raise _Unverified("unknown")
    output_folder = "clip" if category == "text_encoders" else category
    _add_comfy_folder_path(paths, output / output_folder, is_default=False)
    return tuple(paths)


def _append_ph3_config_paths(paths: list[Path], category: str, config: Path) -> None:
    from .comfy import _add_comfy_folder_path
    import yaml
    before = _stable_file_identity(config)
    if not 0 < before[2] <= 256 * 1024:
        raise _Unverified("unknown")
    try:
        document = yaml.safe_load(config.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeError, ValueError, RecursionError) as exc:
        raise _Unverified("unknown") from exc
    if not isinstance(document, Mapping):
        raise _Unverified("unknown")
    for section in document.values():
        if section is None:
            continue
        if not isinstance(section, Mapping):
            raise _Unverified("unknown")
        base = None
        if "base_path" in section:
            raw_base = section["base_path"]
            if not isinstance(raw_base, str):
                raise _Unverified("unknown")
            # Comfy utils.extra_config は base_path だけ環境変数/~を展開する。
            base = os.path.expandvars(os.path.expanduser(raw_base))
            if not os.path.isabs(base):
                base = os.path.abspath(os.path.join(str(config.parent), base))
        default = section.get("is_default", False)
        if not isinstance(default, bool):
            raise _Unverified("unknown")
        for key, value in section.items():
            if key in {"base_path", "is_default"}:
                continue
            if not isinstance(key, str) or not isinstance(value, str):
                raise _Unverified("unknown")
            if _ALIASES.get(key, key) != category:
                continue
            # folder 値は strip/expandvars/expanduser せず、そのまま結合する。
            for folder in value.split("\n"):
                if len(folder) == 0:
                    continue
                full = os.path.join(base, folder) if base else folder
                if not base and not os.path.isabs(full):
                    full = os.path.abspath(os.path.join(str(config.parent), folder))
                _add_comfy_folder_path(paths, Path(os.path.normpath(full)), is_default=default)
    if _stable_file_identity(config) != before:
        raise _Unverified("changed")


def _enum_name(capabilities: Any, component: str) -> str:
    node, field, pin_path, _, _ = PH3_IMAGE_ASSETS[component]
    enums = capabilities.get("node_input_enums", {}) if isinstance(capabilities, Mapping) else getattr(capabilities, "node_input_enums", {})
    fields = enums.get(node, {}) if isinstance(enums, Mapping) else {}
    values = fields.get(field, ()) if isinstance(fields, Mapping) else ()
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise _Unverified("unknown")
    basename = pin_path.rsplit("/", 1)[-1]
    names = set()
    for value in values:
        if not isinstance(value, str):
            continue
        normalized = value.replace("\\", "/")
        if normalized.rsplit("/", 1)[-1] != basename:
            continue
        if (":" in normalized or any(ord(char) < 32 or ord(char) == 127 for char in normalized)
                or any(part in ("", ".", "..") for part in normalized.split("/"))):
            raise _Unverified("unknown")
        names.add(normalized)
    if not names:
        raise _Unverified("missing")
    if len(names) != 1:
        raise _Unverified("ambiguous")
    return names.pop()


def _roots(resolver: RootResolver, category: str) -> tuple[Path, ...]:
    values = resolver(category)
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or not values:
        raise _Unverified("unknown")
    roots = tuple(Path(value) for value in values)
    if any(not root.is_absolute() for root in roots):
        raise _Unverified("unknown")
    return roots


def _candidates(roots: tuple[Path, ...], name: str) -> tuple[tuple[int, Path, tuple[int, ...]], ...]:
    result = []
    seen = set()
    for index, root in enumerate(roots):
        candidate = root.joinpath(*name.split("/"))
        try:
            info = candidate.stat()
        except FileNotFoundError:
            # 壊れた symlink は missing と同一視しない。
            if candidate.is_symlink():
                raise _Unverified("unknown")
            continue
        if not stat.S_ISREG(info.st_mode):
            raise _Unverified("unknown")
        resolved = candidate.resolve(strict=True)
        if not resolved.is_relative_to(root.resolve(strict=True)):
            raise _Unverified("unknown")
        identity = (os.path.normcase(str(resolved)), info.st_dev, info.st_ino)
        if identity not in seen:
            seen.add(identity)
            result.append((index, resolved, _stable_file_identity(candidate)))
    return tuple(result)


def verify_ph3_image_runtime(capabilities: Any, *, root_resolver: RootResolver | None = None,
                             hash_cache: Ph3ImageHashCache | None = None,
                             environ: Mapping[str, str] | None = None) -> dict[str, Any]:
    """4 component の実 winner・size・SHA と探索集合を検証する safe receipt。

    ``root_resolver`` と ``environ`` は server 内部の依存注入専用。HTTP request
    から渡さない。巨大モデル初回 hash は asyncio.to_thread などで呼び出す。
    ready=False は enqueue/submit を拒否する。ready=True も GPU 実生成証明ではない。
    """
    resolver = root_resolver or (lambda category: resolve_ph3_image_search_roots(category, environ=environ))
    cache = hash_cache if hash_cache is not None else _HASH_CACHE
    rows: dict[str, dict[str, Any]] = {}
    snapshots = {}
    available = capabilities.get("available", False) if isinstance(capabilities, Mapping) else getattr(capabilities, "available", False)
    for component, (node, field, _, size, expected) in PH3_IMAGE_ASSETS.items():
        row: dict[str, Any] = {"status": "unverified", "reason": "unknown", "loader": node, "input": field}
        rows[component] = row
        try:
            if available is not True:
                raise _Unverified("unknown")
            name = _enum_name(capabilities, component)
            category = _CATEGORIES[component]
            roots = _roots(resolver, category)
            candidates = _candidates(roots, name)
            if not candidates:
                raise _Unverified("missing")
            row.update(candidate_count=len(candidates), winner_root_index=candidates[0][0])
            if len(candidates) != 1:
                raise _Unverified("ambiguous")
            index, path, identity = candidates[0]
            if identity[2] != size:
                raise _Unverified("size_mismatch")
            digest = cache.sha256(path)
            if _roots(resolver, category) != roots or _candidates(roots, name) != candidates:
                raise _Unverified("changed")
            if digest != expected:
                raise _Unverified("sha256_mismatch")
            row.update(status="verified", reason=None, filename=name, size_bytes=size, sha256=digest,
                       winner_path_sha256=_path_id(path),
                       search_roots_sha256=hashlib.sha256(json.dumps([str(root) for root in roots], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest())
            snapshots[component] = (category, name, roots, candidates)
        except _Unverified as exc:
            row["reason"] = exc.reason
        except FileNotFoundError:
            row["reason"] = "changed"
        except (OSError, RuntimeError, ValueError, TypeError):
            # path/config/exception text は返さない。
            row["reason"] = "unknown"
    # 後続 component の大容量 hash 中に先行 component が変化しても成功させない。
    for component, (category, name, roots, candidates) in snapshots.items():
        try:
            stable = (_roots(resolver, category) == roots and _candidates(roots, name) == candidates
                      and _enum_name(capabilities, component) == name)
        except (OSError, RuntimeError, ValueError, TypeError):
            stable = False
        if not stable:
            rows[component] = {"status": "unverified", "reason": "changed", "loader": rows[component]["loader"], "input": rows[component]["input"]}
    return {"ready": all(row["status"] == "verified" for row in rows.values()),
            "revision": PH3_IMAGE_REVISION, "components": rows}


def _ph3_startup_root_resolver(argv: Any, *, environ: Mapping[str, str] | None = None) -> RootResolver:
    """同じ loopback Comfy が返した argv を限定構文で検証する。client 用ではない。"""
    from functools import partial
    from .comfy import _existing_directory, _resolve_comfy_ui_dir
    if (not isinstance(argv, list) or not 1 <= len(argv) <= 128
            or any(not isinstance(arg, str) or not arg or any(ord(c) < 32 for c in arg) for arg in argv)):
        raise _Unverified("unknown")
    env = dict(os.environ if environ is None else environ)
    raw = next((str(env.get(key) or "").strip() for key in ("GENERATION_STUDIO_COMFY_ROOT", "COMFYUI_PORTABLE_ROOT") if str(env.get(key) or "").strip()), "")
    root = _existing_directory(raw) if raw and Path(raw).is_absolute() else None
    ui = _resolve_comfy_ui_dir(root) if root is not None else None
    if ui is None:
        raise _Unverified("unknown")
    entry = Path(argv[0])
    if entry.is_absolute():
        if entry.resolve() != (ui / "main.py").resolve():
            raise _Unverified("unknown")
    elif argv[0].replace("\\", "/") not in {"main.py", "ComfyUI/main.py"}:
        raise _Unverified("unknown")
    # 相対 main.py は既知launcher表記だけ。モデルrootに影響する任意相対値は拒否。
    flags = {"--windows-standalone-build", "--enable-manager", "--disable-comfy-compiler",
             "--disable-auto-launch", "--auto-launch", "--disable-all-custom-nodes"}
    fields = {"--base-directory": "base_directory", "--models-directory": "models_directory", "--output-directory": "output_directory"}
    options, configs, seen = {}, [], set()
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg in flags:
            if arg in seen:
                raise _Unverified("unknown")
            seen.add(arg)
            index += 1
            continue
        if arg == "--extra-model-paths-config":
            index += 1
            start = index
            while index < len(argv) and not argv[index].startswith("--"):
                value = Path(argv[index])
                if not value.is_absolute():
                    raise _Unverified("unknown")
                configs.append(value)
                index += 1
            if index == start:
                raise _Unverified("unknown")
            continue
        if arg in fields:
            if arg in seen or index + 1 >= len(argv):
                raise _Unverified("unknown")
            seen.add(arg)
            value = Path(argv[index + 1])
            if not value.is_absolute():
                raise _Unverified("unknown")
            options[fields[arg]] = value
            index += 2
            continue
        # 未知オプションの値数やpath影響を推測しない。
        raise _Unverified("unknown")
    return partial(resolve_ph3_image_search_roots, environ=env, extra_model_paths_configs=tuple(configs), **options)


async def verify_ph3_image_adapter_runtime(adapter: Any, capabilities: Any, *,
                                          environ: Mapping[str, str] | None = None,
                                          hash_cache: Ph3ImageHashCache | None = None) -> dict[str, Any]:
    """実 adapter に対応した server-owned resolver だけで検証する async facade。

    注入 resolver は実 instance の全 folder_paths を観測する server 能力であり、
    browser payload を受けない。argv 再構築だけでは custom node の root 追加を
    証明できないため診断に留め、runtime_roots_unattested として enqueue を拒否。
    """
    import asyncio

    def unknown(reason: str = "unknown") -> dict[str, Any]:
        value = verify_ph3_image_runtime({"available": False}, root_resolver=lambda _: ())
        value.update(root_source="unverified", root_reason=reason, runtime_roots_attested=False)
        return value

    try:
        injected = getattr(adapter, "ph3_image_root_resolver", None)
        if injected is not None:
            if not callable(injected):
                return unknown()
            result = await asyncio.to_thread(verify_ph3_image_runtime, capabilities, root_resolver=injected,
                                             hash_cache=hash_cache, environ=environ)
            # Callable が存在するだけでは root 取得の成功を証明しない。
            # 全 component の実検証が成功したときだけ証明表示を立てる。
            result.update(root_source="server_injected", runtime_roots_attested=result.get("ready") is True)
            if result.get("ready") is not True:
                result["root_reason"] = "injected_runtime_verification_failed"
            return result
        # Direct adapter and listener identity are checked by the existing Turbo observer.
        from .h3_turbo_runtime import _endpoint, observe_windows_comfy
        import httpx
        import secrets
        import time

        _endpoint(adapter)
        categories = ("diffusion_models", "text_encoders", "vae")

        async def snapshot():
            before = await asyncio.to_thread(observe_windows_comfy, adapter)
            nonce = secrets.token_hex(32)
            started = time.monotonic()
            async with httpx.AsyncClient(base_url=adapter.base_url, timeout=10.0,
                                         trust_env=False, follow_redirects=False) as client:
                response = await client.post("/73-internal/ph3-image-roots", json={"nonce": nonce},
                                             headers={"X-73-H3-Probe": "1"})
                if response.status_code != 200 or len(response.content) > 1048576:
                    raise ValueError("probe failed")
                body = response.json()
            after = await asyncio.to_thread(observe_windows_comfy, adapter)
            now = int(time.time())
            if (not isinstance(before, dict) or not isinstance(after, dict)
                    or not isinstance(before.get("process"), dict)
                    or before["process"] != after.get("process")
                    or type(before.get("observed_at")) is not int
                    or type(after.get("observed_at")) is not int
                    or not 0 <= now - before["observed_at"] <= 15
                    or not 0 <= now - after["observed_at"] <= 5
                    or time.monotonic() - started > 10):
                raise ValueError("process changed")
            process = after["process"]
            if (not isinstance(body, dict) or set(body) != {"nonce", "pid", "issued_at", "roots"}
                    or body["nonce"] != nonce or type(body["pid"]) is not int
                    or type(process.get("pid")) is not int or body["pid"] != process["pid"]
                    or type(body["issued_at"]) is not int
                    or type(process.get("started_at")) is not int
                    or not 0 <= now - body["issued_at"] <= 10
                    or body["issued_at"] < process["started_at"]):
                raise ValueError("probe identity mismatch")
            roots = body["roots"]
            if not isinstance(roots, dict) or set(roots) != set(categories):
                raise ValueError("invalid roots")
            for category in categories:
                paths = roots[category]
                if (not isinstance(paths, list) or not paths
                        or any(not isinstance(x, str) or not x or "\x00" in x
                               or not Path(x).is_absolute() for x in paths)):
                    raise ValueError("invalid roots")
            return roots, process

        before_roots, before_process = await snapshot()
        resolver = lambda category: tuple(Path(p) for p in before_roots[category])
        result = await asyncio.to_thread(verify_ph3_image_runtime, capabilities, root_resolver=resolver,
                                         hash_cache=hash_cache, environ=environ)
        after_roots, after_process = await snapshot()
        if before_roots != after_roots or before_process != after_process:
            return unknown("changed")
        result.update(root_source="live_comfy_probe", runtime_roots_attested=result.get("ready") is True)
        if result.get("ready") is not True:
            result["root_reason"] = "runtime_verification_failed"
        return result
    except Exception:
        # Never include absolute roots, transport errors or server response in receipts.
        return unknown()
