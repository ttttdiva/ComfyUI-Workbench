"""Async client for the existing loopback shared-runtime lease protocol.

This module owns only its client identity and leases; it never launches a broker.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import math
import os
import uuid
from urllib.parse import urlsplit

import httpx


class SharedRuntimeError(Exception):
    def __init__(self, message: str = "Shared runtime protocol error") -> None:
        super().__init__(message)


class SharedRuntimeUnavailable(SharedRuntimeError):
    def __init__(self) -> None:
        super().__init__("Shared runtime is unavailable")


class SharedRuntimeConflict(SharedRuntimeError):
    def __init__(self) -> None:
        super().__init__("Shared runtime request conflicts with broker state")


class SharedRuntimeUncertain(SharedRuntimeError):
    def __init__(self) -> None:
        super().__init__("Shared runtime operation outcome is uncertain")


@dataclass(frozen=True)
class SharedRuntimeLease:
    ticket_id: str
    broker_id: str
    profile_id: str
    base_url: str
    model: str
    runtime: str


def _uuid(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("Invalid identifier")
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError):
        raise ValueError("Invalid identifier") from None
    if str(parsed) != value:
        raise ValueError("Invalid identifier")
    return value


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512 or value != value.strip():
        raise ValueError("Invalid protocol value")
    return value


def _endpoint(value: object) -> str:
    value = _text(value)
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise ValueError("Invalid inference endpoint") from None
    if (url.scheme != "http" or url.hostname not in {"127.0.0.1", "::1"}
            or port is None or port == 0 or port == 47641 or url.username is not None or url.password is not None
            or url.path not in {"/v1", "/v1/"} or url.query or url.fragment):
        raise ValueError("Invalid inference endpoint")
    return value.rstrip("/")


class SharedLocalRuntimeClient:
    def __init__(self, origin: str = "http://127.0.0.1:47641", *, http_client=None, client_id=None, pid=None):
        if origin not in {"http://127.0.0.1:47641", "http://127.0.0.1:47641/"}:
            raise ValueError("Invalid shared runtime origin")
        self.origin = origin.rstrip("/")
        self.client_id = _uuid(client_id) if client_id is not None else str(uuid.uuid4())
        self.pid = os.getpid() if pid is None else pid
        if isinstance(self.pid, bool) or not isinstance(self.pid, int) or self.pid <= 0:
            raise ValueError("Invalid client process")
        self._http = http_client if http_client is not None else httpx.AsyncClient(trust_env=False, follow_redirects=False)
        self._owns_http = http_client is None
        self._broker = None
        self._leases: dict[str, SharedRuntimeLease] = {}
        self._owned_requests: dict[str, SharedRuntimeLease] = {}
        self._retired: dict[str, SharedRuntimeLease] = {}
        self._pending: dict[str, str] = {}
        self._cancel_pending: dict[str, str] = {}
        self._release_pending: dict[str, SharedRuntimeLease] = {}
        self._requests: set[str] = set()
        self._abandoned: set[str] = set()
        self._discovery_lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._acquire_tasks: set[asyncio.Task] = set()
        self._maintenance_task = None
        self._closed = False
        self._http_closed = False

    async def _request(self, path: str, data=None, *, timeout: float = 5):
        try:
            response = await self._http.request("GET" if data is None else "POST", self.origin + path,
                                                json=data, timeout=timeout, follow_redirects=False)
            if response.status_code == 409:
                raise SharedRuntimeConflict()
            if response.status_code < 200 or response.status_code >= 300:
                raise SharedRuntimeUnavailable()
            if len(response.content) > 1024 * 1024:
                raise SharedRuntimeError()
            payload = response.json()
            if not isinstance(payload, dict):
                raise SharedRuntimeError()
            return payload
        except SharedRuntimeError:
            raise
        except (httpx.HTTPError, OSError, ValueError, TypeError):
            raise SharedRuntimeUnavailable() from None

    async def _discover(self, timeout: float = 5):
        async with self._discovery_lock:
            return await self._discover_locked(timeout)

    async def _discover_locked(self, timeout: float = 5):
        result = await self._request("/v1/capabilities", timeout=timeout)
        try:
            if result.get("service") != "aoitalk-shared-local-runtime" or type(result.get("protocol_version")) is not int or result.get("protocol_version") != 1:
                raise ValueError()
            broker = _uuid(result.get("broker_id"))
        except ValueError:
            raise SharedRuntimeError() from None
        if self._broker is not None and self._broker != broker:
            self._retired.update({k: v for k, v in self._leases.items() if v.broker_id != broker})
            self._leases = {k: v for k, v in self._leases.items() if v.broker_id == broker}
            self._release_pending = {k: v for k, v in self._release_pending.items() if v.broker_id == broker}
            self._owned_requests = {k: v for k, v in self._owned_requests.items() if v.broker_id == broker}
            self._cancel_pending = {k: v for k, v in self._cancel_pending.items() if v == broker}
        self._broker = broker
        return broker

    async def status(self) -> dict:
        """Read broker status without launching or changing any runtime."""
        if self._closed:
            raise SharedRuntimeUnavailable()
        return await self._request("/v1/status")

    def _maintain(self):
        self._wake.set()
        if self._maintenance_task is None or self._maintenance_task.done():
            self._maintenance_task = asyncio.create_task(self._maintenance())

    async def _cancel(self, request_id: str, broker: str):
        reply = await self._request("/v1/cancel", {"client_id": self.client_id, "client_pid": self.pid,
                            "broker_id": broker, "request_id": request_id})
        if reply.get("cancelled") is not True:
            raise SharedRuntimeUncertain()
        lease = self._owned_requests.get(request_id)
        if lease is not None and lease.broker_id == broker:
            self._owned_requests.pop(request_id, None)
            self._leases.pop(lease.ticket_id, None)
            self._release_pending.pop(lease.ticket_id, None)
        if self._cancel_pending.get(request_id) == broker:
            self._cancel_pending.pop(request_id, None)

    def _queue_cancel(self, request_id: str, broker: str):
        self._abandoned.add(request_id)
        self._cancel_pending[request_id] = broker
        self._maintain()

    async def _acquire_wire(self, profile: str, request_id: str, broker: str, timeout: float):
        data = {"client_id": self.client_id, "client_pid": self.pid, "broker_id": broker,
                "request_id": request_id, "profile_id": profile, "kind": "generation"}
        try:
            reply = await self._request("/v1/acquire", data, timeout=timeout)
            try:
                lease = SharedRuntimeLease(ticket_id=_uuid(reply.get("ticket")), broker_id=_uuid(reply.get("broker_id")),
                                           profile_id=_text(reply.get("profile_id")), base_url=_endpoint(reply.get("base_url")),
                                           model=_text(reply.get("model")), runtime=_text(reply.get("runtime")))
                if lease.broker_id != broker or lease.profile_id != profile or lease.runtime not in {"llama_cpp", "freetoken", "strata"}:
                    raise ValueError()
            except ValueError:
                raise SharedRuntimeError() from None
            if self._closed or request_id in self._abandoned or self._broker != broker:
                self._queue_cancel(request_id, broker)
                raise SharedRuntimeUncertain()
            self._leases[lease.ticket_id] = lease
            self._owned_requests[request_id] = lease
            self._maintain()
            return lease
        except BaseException:
            self._queue_cancel(request_id, broker)
            raise
        finally:
            self._pending.pop(request_id, None)

    async def acquire(self, profile_id, *, timeout_seconds, request_id=None) -> SharedRuntimeLease:
        if self._closed:
            raise SharedRuntimeUnavailable()
        try:
            profile = _text(profile_id)
            request_id = _uuid(request_id) if request_id is not None else str(uuid.uuid4())
            if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
                raise ValueError()
        except ValueError:
            raise ValueError("Invalid acquisition arguments") from None
        if request_id in self._requests:
            raise SharedRuntimeConflict()
        self._requests.add(request_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_seconds
        try:
            async with asyncio.timeout_at(deadline):
                broker = await self._discover(timeout=timeout_seconds)
                if self._closed:
                    raise SharedRuntimeUnavailable()
                self._pending[request_id] = broker
                task = asyncio.create_task(self._acquire_wire(profile, request_id, broker, max(0.001, deadline - loop.time())))
                self._acquire_tasks.add(task)
                task.add_done_callback(self._acquire_finished)
                return await asyncio.shield(task)
        except (TimeoutError, asyncio.CancelledError) as exc:
            lease = self._owned_requests.get(request_id)
            broker = self._pending.get(request_id) or (lease.broker_id if lease else None)
            if broker is not None:
                self._queue_cancel(request_id, broker)
            if isinstance(exc, asyncio.CancelledError):
                raise
            if broker is not None:
                raise SharedRuntimeUncertain() from None
            raise SharedRuntimeUnavailable() from None
        except SharedRuntimeUnavailable:
            if request_id in self._pending or request_id in self._abandoned:
                raise SharedRuntimeUncertain() from None
            raise

    def _acquire_finished(self, task):
        self._acquire_tasks.discard(task)
        if not task.cancelled():
            task.exception()  # Consume late failures after caller cancellation.

    async def release(self, lease: SharedRuntimeLease) -> None:
        if not isinstance(lease, SharedRuntimeLease) or self._leases.get(lease.ticket_id) is not lease:
            raise SharedRuntimeConflict()
        self._release_pending[lease.ticket_id] = lease
        self._maintain()
        try:
            await self._release_wire(lease)
        except SharedRuntimeError:
            raise SharedRuntimeUncertain() from None

    async def _release_wire(self, lease):
        reply = await self._request("/v1/release", {"client_id": self.client_id, "broker_id": lease.broker_id,
                            "ticket": lease.ticket_id})
        if type(reply.get("released")) is not bool:
            raise SharedRuntimeUncertain()
        self._leases.pop(lease.ticket_id, None)
        self._release_pending.pop(lease.ticket_id, None)
        self._owned_requests = {k: v for k, v in self._owned_requests.items() if v is not lease}

    async def verify(self, lease: SharedRuntimeLease) -> bool:
        if isinstance(lease, SharedRuntimeLease) and self._retired.get(lease.ticket_id) is lease:
            return False
        if not isinstance(lease, SharedRuntimeLease) or self._leases.get(lease.ticket_id) is not lease:
            raise SharedRuntimeConflict()
        broker = await self._discover()
        if broker != lease.broker_id:
            return False
        try:
            reply = await self._request("/v1/heartbeat", {"client_id": self.client_id, "broker_id": broker,
                                "tickets": [lease.ticket_id]})
            if reply.get("ok") is not True:
                raise SharedRuntimeUncertain()
        except SharedRuntimeConflict:
            self._retired[lease.ticket_id] = lease
            self._leases.pop(lease.ticket_id, None)
            self._release_pending.pop(lease.ticket_id, None)
            self._owned_requests = {k: v for k, v in self._owned_requests.items() if v is not lease}
            return False
        return True

    async def _maintenance(self):
        while self._leases or self._cancel_pending or self._release_pending or self._pending:
            self._wake.clear()
            # Retry unconfirmed ownership work immediately, then heartbeat at a safe interval.
            try:
                broker = await self._discover()
                for request_id, old_broker in list(self._cancel_pending.items()):
                    if old_broker != broker:
                        self._cancel_pending.pop(request_id, None)
                    else:
                        try:
                            await self._cancel(request_id, old_broker)
                        except SharedRuntimeError:
                            pass
                for lease in list(self._release_pending.values()):
                    try:
                        await self._release_wire(lease)
                    except SharedRuntimeError:
                        pass
                leases = [v for v in self._leases.values() if v.broker_id == broker and v.ticket_id not in self._release_pending]
                if leases:
                    try:
                        await self._request("/v1/heartbeat", {"client_id": self.client_id, "broker_id": broker,
                                            "tickets": [v.ticket_id for v in leases]})
                    except SharedRuntimeConflict:
                        for lease in leases:
                            try:
                                await self.verify(lease)
                            except SharedRuntimeError:
                                pass
            except SharedRuntimeError:
                pass
            if not (self._leases or self._cancel_pending or self._release_pending or self._pending):
                break
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=10)
            except TimeoutError:
                pass
        if self._closed and self._owns_http and not self._http_closed:
            self._http_closed = True
            await self._http.aclose()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for request_id, broker in list(self._pending.items()):
            self._queue_cancel(request_id, broker)
        for lease in list(self._leases.values()):
            self._release_pending[lease.ticket_id] = lease
        self._maintain()
        # Drain promptly without discarding ownership when cleanup is unavailable.
        # The shielded maintenance task keeps retrying after this bounded wait.
        try:
            await asyncio.wait_for(asyncio.shield(self._maintenance_task), timeout=5)
        except TimeoutError:
            pass
