"""Windows identity and server-owned signed or direct H3 Turbo runtime probes."""
from __future__ import annotations

import asyncio
import ctypes
import hashlib
import os
import socket
import struct
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from . import h3_turbo_readiness as readiness
from .comfy import HttpComfyAdapter, resolve_comfy_diffusion_enum_file, resolve_comfy_lora_enum_file
from .h3_turbo import BASE_MODEL_FILENAME, MODEL_FILENAME
from .h3_turbo_receipt import H3TurboReceiptError, H3TurboRuntimeProvider


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _origin_hash(path: Path) -> str:
    return hashlib.sha256(os.path.normcase(str(path.resolve(strict=True))).encode("utf-8")).hexdigest()


def _endpoint(adapter: Any) -> tuple[str, int]:
    # A custom httpx transport, DNS, proxy or remote endpoint would break the
    # connection between the TCP owner observation and the request destination.
    if type(adapter) is not HttpComfyAdapter or adapter._client is not None:
        raise H3TurboReceiptError("a direct HTTP Comfy adapter is required")
    url = urlsplit(adapter.base_url)
    if (url.scheme != "http" or url.hostname != "127.0.0.1" or url.username or url.password
            or url.path not in ("", "/") or url.query or url.fragment):
        raise H3TurboReceiptError("a direct IPv4 loopback Comfy origin is required")
    try:
        port = url.port or 80
    except ValueError as exc:
        raise H3TurboReceiptError("invalid Comfy port") from exc
    return "http://127.0.0.1:" + str(port), port


def _windows_listener_pid(port: int) -> int:
    """Return the unique local listener owner, rejecting ambiguous bindings."""
    if os.name != "nt":
        raise H3TurboReceiptError("Windows runtime observation is required")
    iphlp = ctypes.WinDLL("iphlpapi", use_last_error=True)
    get_table = iphlp.GetExtendedTcpTable
    get_table.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong), ctypes.c_bool,
                          ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    get_table.restype = ctypes.c_ulong
    size = ctypes.c_ulong(0)
    if get_table(None, ctypes.byref(size), False, socket.AF_INET, 3, 0) != 122:
        raise H3TurboReceiptError("TCP listener table unavailable")
    # The table can grow between the two calls; fail closed instead of using a
    # truncated snapshot.  The caller will retry on a later readiness check.
    buffer = ctypes.create_string_buffer(size.value)
    if get_table(buffer, ctypes.byref(size), False, socket.AF_INET, 3, 0) != 0:
        raise H3TurboReceiptError("TCP listener table changed")
    count = struct.unpack_from("<I", buffer.raw)[0]
    if 4 + count * 24 > size.value:
        raise H3TurboReceiptError("invalid TCP listener table")
    owners = set()
    for index in range(count):
        state, address, local_port, _, _, pid = struct.unpack_from("<6I", buffer.raw, 4 + index * 24)
        host = socket.inet_ntoa(struct.pack("<I", address))
        if state == 2 and socket.ntohs(local_port & 0xffff) == port and host in ("0.0.0.0", "127.0.0.1"):
            owners.add(pid)
    if len(owners) != 1 or 0 in owners:
        raise H3TurboReceiptError("Comfy listener owner is missing or ambiguous")
    return owners.pop()


def _windows_process(pid: int) -> tuple[int, int, Path]:
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_bool, ctypes.c_ulong]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.GetProcessTimes.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 4
    kernel.QueryFullProcessImageNameW.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_wchar_p,
                                                 ctypes.POINTER(ctypes.c_ulong)]
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        raise H3TurboReceiptError("Comfy process cannot be observed")
    try:
        created, exited, kernel_time, user_time = (ctypes.c_uint64() for _ in range(4))
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(v) for v in (created, exited, kernel_time, user_time))):
            raise H3TurboReceiptError("Comfy process creation time unavailable")
        length = ctypes.c_ulong(32768)
        name = ctypes.create_unicode_buffer(length.value)
        if not kernel.QueryFullProcessImageNameW(handle, 0, name, ctypes.byref(length)):
            raise H3TurboReceiptError("Comfy executable unavailable")
        if exited.value:
            raise H3TurboReceiptError("Comfy process exited")
        unix_time = created.value // 10_000_000 - 11_644_473_600
        return unix_time, created.value, Path(name.value)
    finally:
        kernel.CloseHandle(handle)


def observe_windows_comfy(adapter: HttpComfyAdapter) -> dict[str, Any]:
    """Fresh OS observation; no command line or credentials are read."""
    endpoint, port = _endpoint(adapter)
    pid = _windows_listener_pid(port)
    started, creation_ticks, executable = _windows_process(pid)
    try:
        executable_hash = _digest_file(executable)
    except OSError as exc:
        raise H3TurboReceiptError("Comfy executable cannot be hashed") from exc
    if _windows_listener_pid(port) != pid or _windows_process(pid)[:2] != (started, creation_ticks):
        raise H3TurboReceiptError("Comfy process changed during observation")
    instance = f"{pid}:{creation_ticks}:{os.path.normcase(str(executable.resolve()))}"
    process = {"pid": pid, "started_at": started, "executable_sha256": executable_hash,
               "endpoint_sha256": hashlib.sha256(endpoint.encode("ascii")).hexdigest(),
               "instance_sha256": hashlib.sha256(instance.encode("utf-8")).hexdigest()}
    return {"process": process, "observed_at": int(time.time())}


@contextmanager
def _windows_read_lock(path: Path):
    """Restrict ordinary write/delete opens; existing mapped views are not blocked."""
    if os.name != "nt":
        raise H3TurboReceiptError("Windows file sharing protection is required")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p,
                                   ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = kernel.CreateFileW(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise H3TurboReceiptError("dependency cannot be protected from replacement")
    try:
        yield
    finally:
        kernel.CloseHandle(handle)


class WindowsSignedH3TurboRuntimeProvider(H3TurboRuntimeProvider):
    """Optional signed-provider implementation with real Windows observations.

    Construction is restricted to trusted server bootstrap.  ``receipt`` and
    ``authority`` are an independently provisioned owner, never request data.
    The owner must also prove actual Comfy search roots and grid-cache state;
    the existing receipt format cannot express or independently check those
    facts.  The owner must protect or revalidate them all the way through the
    actual execution, not merely when the receipt was issued.  This class's
    temporary locks protect hashing only.  Until such an owner exists this
    provider must not be installed.
    """
    def __init__(self, *, adapter: HttpComfyAdapter, authority: Any, receipt: Any,
                 node_directory: Path, lora_search_roots: tuple[Path, ...],
                 diffusion_search_roots: tuple[Path, ...]):
        _endpoint(adapter)
        if not lora_search_roots or not diffusion_search_roots:
            raise H3TurboReceiptError("explicit Comfy model search roots required")
        self._node = Path(node_directory)
        self._lora = tuple(Path(p) for p in lora_search_roots)
        self._diffusion = tuple(Path(p) for p in diffusion_search_roots)

        async def identity():
            return await asyncio.to_thread(observe_windows_comfy, adapter)

        async def object_info():
            response = await adapter._request("GET", "/object_info")
            result = response.json()
            if not isinstance(result, dict):
                raise H3TurboReceiptError("invalid Comfy object_info")
            return result

        super().__init__(authority=authority, process_identity=identity, receipt=receipt,
                         object_info=object_info, node_directory=self._node,
                         lora_search_roots=self._lora, diffusion_search_roots=self._diffusion, adapter=adapter)

    def _paths(self) -> tuple[Path, ...]:
        lora = resolve_comfy_lora_enum_file(MODEL_FILENAME, self._lora)
        base = resolve_comfy_diffusion_enum_file(BASE_MODEL_FILENAME, self._diffusion)
        if lora is None or base is None:
            raise H3TurboReceiptError("Comfy model winner unavailable")
        return (self._node / "__init__.py", self._node / readiness.GRID_FILENAME, lora, base)

    async def verify(self):
        # The generic signed receipt does not bind execution-time model roots or
        # grid cache. A lock acquired here cannot rule out existing writable
        # mapped views and ends before Comfy opens the model. Never promote
        # these observations into readiness without the missing runtime hook.
        raise H3TurboReceiptError("execution-bound Comfy runtime attestation is unavailable")

    async def _inspect_observations(self):
        """Diagnostic-only checks; the result is not admission or readiness."""
        paths = self._paths()
        try:
            resolved = tuple(path.resolve(strict=True) for path in paths)
            with ExitStack() as stack:
                for path in resolved:
                    stack.enter_context(_windows_read_lock(path))
                # Re-resolve after locking, including first-winner search order.
                if tuple(path.resolve(strict=True) for path in self._paths()) != resolved:
                    raise H3TurboReceiptError("dependency winner changed")
                result = await super()._inspect_signed_observations()
                if tuple(path.resolve(strict=True) for path in self._paths()) != resolved:
                    raise H3TurboReceiptError("dependency winner changed")
                # Unlike the generic receipt verifier, bind origin to this exact
                # node path.  Do not reveal the path in the result.
                envelope = await self._receipt()
                if (not isinstance(envelope, dict) or not isinstance(envelope.get("payload"), dict)
                        or envelope["payload"].get("loaded_module_origin_sha256") != _origin_hash(resolved[0])):
                    raise H3TurboReceiptError("loaded module origin mismatch")
                # Prevent a second receipt from being substituted between checks.
                from .h3_turbo_receipt import canonical_h3_turbo_receipt_payload
                if hashlib.sha256(canonical_h3_turbo_receipt_payload(envelope["payload"])).hexdigest() != result.receipt_sha256:
                    raise H3TurboReceiptError("runtime receipt changed")
                return result
        except OSError as exc:
            raise H3TurboReceiptError("dependency observation failed") from exc


class LocalH3TurboRuntimeProvider(H3TurboRuntimeProvider):
    """Fresh direct in-process probe tied to the executing loopback listener.

    No browser field, persisted credential, or externally signed receipt is used.
    This does not change the independently signed verifier above.
    """
    def __init__(self, *, adapter: HttpComfyAdapter):
        _endpoint(adapter)
        self._adapter = adapter

    async def verify(self):
        import secrets

        import httpx

        from .h3_turbo_receipt import H3TurboVerifiedRuntimeReceipt

        before = await asyncio.to_thread(observe_windows_comfy, self._adapter)
        nonce = secrets.token_hex(32)
        started = time.monotonic()
        try:
            async with httpx.AsyncClient(base_url=self._adapter.base_url, timeout=600.0,
                                         trust_env=False, follow_redirects=False) as client:
                response = await client.post("/73-internal/h3-turbo-attestation", json={"nonce": nonce},
                                             headers={"X-73-H3-Probe": "1"})
                response.raise_for_status()
                if len(response.content) > 4096:
                    raise H3TurboReceiptError("runtime probe response too large")
                body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise H3TurboReceiptError("runtime probe failed") from exc
        after = await asyncio.to_thread(observe_windows_comfy, self._adapter)
        now = int(time.time())
        if (not isinstance(before, dict) or not isinstance(after, dict)
                or before.get("process") != after.get("process")
                or not 0 <= now - before.get("observed_at", 0) <= 610
                or not 0 <= now - after.get("observed_at", 0) <= 5
                or time.monotonic() - started > 600):
            raise H3TurboReceiptError("runtime process changed or observation expired")
        process = after["process"]
        keys = {"node_source_file_sha256", "node_source_sha256", "grid_sha256", "lora_sha256",
                "base_sha256", "base_name", "loader_roots_sha256", "grid_cache"}
        if (not isinstance(body, dict) or set(body) != {"version", "nonce", "pid", "issued_at", "dependencies"}
                or type(body["version"]) is not int or body["version"] != 1 or body["nonce"] != nonce
                or type(body["pid"]) is not int or body["pid"] != process["pid"]
                or type(body["issued_at"]) is not int or not 0 <= now - body["issued_at"] <= 10
                or body["issued_at"] < process["started_at"]):
            raise H3TurboReceiptError("runtime probe identity or freshness mismatch")
        deps = body["dependencies"]
        if (not isinstance(deps, dict) or set(deps) != keys
                or deps["node_source_sha256"] != readiness.NODE_SOURCE_SHA256
                or deps["grid_sha256"] != readiness.GRID_SHA256
                or deps["lora_sha256"] != readiness.MODEL_SHA256
                or deps["base_sha256"] != readiness.BASE_MODEL_SHA256
                or deps["base_name"] != BASE_MODEL_FILENAME
                or deps["grid_cache"] not in ("empty", "verified_cpu")
                or any(not isinstance(deps[k], str) or len(deps[k]) != 64
                       or any(c not in "0123456789abcdef" for c in deps[k])
                       for k in ("node_source_file_sha256", "loader_roots_sha256"))):
            raise H3TurboReceiptError("runtime probe dependency mismatch")
        from .h3_turbo_receipt import canonical_h3_turbo_receipt_payload
        digest = hashlib.sha256(canonical_h3_turbo_receipt_payload({"process": process, **body})).hexdigest()
        deps = {**deps, "process_instance_sha256": process["instance_sha256"]}
        return H3TurboVerifiedRuntimeReceipt("local-comfy-observer-v1", body["issued_at"],
                                             body["issued_at"] + 10, dict(process), dict(deps), digest)


    async def confirm_submission(self, evidence: Any) -> None:
        """Recheck expiry and listener identity immediately before the POST."""
        if not isinstance(evidence, dict) or evidence.get("runtime_issuer") != "local-comfy-observer-v1":
            raise H3TurboReceiptError("local runtime evidence missing")
        deadline = evidence.get("runtime_expires_at")
        deps = evidence.get("dependency_hashes")
        if type(deadline) is not int or not isinstance(deps, dict):
            raise H3TurboReceiptError("local runtime evidence malformed")
        observed = await asyncio.to_thread(observe_windows_comfy, self._adapter)
        now = int(time.time())
        if (now >= deadline or not isinstance(observed, dict)
                or not 0 <= now - observed.get("observed_at", 0) <= 5
                or not isinstance(observed.get("process"), dict)
                or observed["process"].get("instance_sha256") != deps.get("process_instance_sha256")):
            raise H3TurboReceiptError("local runtime expired or process changed before submission")


def create_local_h3_turbo_runtime_provider(*, adapter: HttpComfyAdapter) -> LocalH3TurboRuntimeProvider:
    """Explicit server bootstrap factory for the installed local Comfy hook."""
    return LocalH3TurboRuntimeProvider(adapter=adapter)
