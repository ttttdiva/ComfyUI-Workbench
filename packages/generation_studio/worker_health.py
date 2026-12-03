"""Durable worker heartbeat seam used by the API health projection.

The API process must not infer worker liveness from its own process state or
from a legacy ``independent`` flag.  Health is deliberately pool-level:
``ok`` means at least one worker has a recent durable heartbeat, not that
every configured worker is healthy.  A deployment supplies a store backed by
the worker heartbeat table/service; tests use :class:`InMemoryWorkerHeartbeatStore`.
The unavailable implementation deliberately returns ``None`` so production
health is fail-closed until a real worker heartbeat is observed.
"""

from __future__ import annotations

from datetime import datetime, timezone
import inspect
from dataclasses import dataclass
from collections.abc import Awaitable
from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class WorkerHeartbeatStore(Protocol):
    """Minimal cross-process heartbeat persistence protocol."""

    def latest_heartbeat(self) -> datetime | Awaitable[datetime | None] | None: ...

    def record_heartbeat(
        self,
        worker_id: str,
        observed_at: datetime | None = None,
    ) -> Any | Awaitable[Any]: ...


@dataclass
class InMemoryWorkerHeartbeatStore:
    """Explicit fake store for API tests; never selected by production wiring."""

    heartbeat_at: datetime | None = None
    worker_id: str | None = None

    def latest_heartbeat(self) -> datetime | None:
        return self.heartbeat_at

    def record_heartbeat(self, worker_id: str, observed_at: datetime | None = None) -> None:
        self.worker_id = worker_id
        self.heartbeat_at = (observed_at or datetime.now(timezone.utc)).astimezone(timezone.utc)


class UnavailableWorkerHeartbeatStore:
    """Fail-closed production default until durable storage is wired."""

    def latest_heartbeat(self) -> None:
        return None

    def record_heartbeat(self, worker_id: str, observed_at: datetime | None = None) -> None:
        raise RuntimeError("worker heartbeat persistence is not configured")


@dataclass(frozen=True)
class WorkerHealth:
    status: str
    latest_heartbeat: datetime | None
    age_seconds: float | None


async def read_worker_health(
    store: WorkerHeartbeatStore | Any,
    *,
    max_age_seconds: float = 45.0,
    now: datetime | None = None,
) -> WorkerHealth:
    """Return ``ok`` only for a recent durable heartbeat.

    Missing, malformed, future-naive, or stale values are intentionally
    ``unknown``/``degraded`` rather than optimistic.  The caller decides how
    to map these states into its public health response.
    """

    if max_age_seconds <= 0:
        raise ValueError("max_age_seconds must be positive")
    latest = getattr(store, "latest_heartbeat", None)
    if latest is None:
        return WorkerHealth("unknown", None, None)
    try:
        value = latest()
        if inspect.isawaitable(value):
            value = await value
    except Exception:
        return WorkerHealth("unknown", None, None)
    if not isinstance(value, datetime):
        return WorkerHealth("unknown", None, None)
    if value.tzinfo is None:
        return WorkerHealth("unknown", None, None)
    observed = value.astimezone(timezone.utc)
    reference = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    age = (reference - observed).total_seconds()
    # A future timestamp is not accepted as proof of liveness: accepting it
    # could keep a dead pool green until the remote clock catches up.
    if age < 0 or age > max_age_seconds:
        return WorkerHealth("degraded", observed, age)
    return WorkerHealth("ok", observed, max(0.0, age))


__all__ = [
    "InMemoryWorkerHeartbeatStore",
    "UnavailableWorkerHeartbeatStore",
    "WorkerHeartbeatStore",
    "WorkerHealth",
    "read_worker_health",
]
