"""PostgreSQL worker heartbeat store.

The API health endpoint and independent worker processes share this small
durable table.  It intentionally exposes only the latest timestamp and never
stores credentials, host paths, provider payloads, or request bodies.
"""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from .models import WorkerHeartbeatRecord


# ``worker_heartbeats.worker_id`` is VARCHAR(64).  The ``wrk_`` prefix uses
# four characters, leaving at most sixty opaque characters.
_WORKER_ID = re.compile(r"^wrk_[A-Za-z0-9_-]{8,60}$")


def _utc(value: datetime | None = None) -> datetime:
    result = value or datetime.now(timezone.utc)
    if result.tzinfo is None:
        raise ValueError("worker heartbeat timestamp must be timezone-aware")
    return result.astimezone(timezone.utc)


class PostgresWorkerHeartbeatStore:
    """Durable implementation of :class:`WorkerHeartbeatStore`."""

    def __init__(self, session_factory: Any):
        self.session_factory = session_factory

    async def latest_heartbeat(self) -> datetime | None:
        async with self.session_factory() as session:
            value = await session.scalar(
                select(WorkerHeartbeatRecord.observed_at)
                .order_by(WorkerHeartbeatRecord.observed_at.desc())
                .limit(1)
            )
            return value.astimezone(timezone.utc) if isinstance(value, datetime) and value.tzinfo else value

    async def record_heartbeat(
        self,
        worker_id: str,
        observed_at: datetime | None = None,
    ) -> datetime:
        if not isinstance(worker_id, str) or not _WORKER_ID.fullmatch(worker_id):
            raise ValueError("worker heartbeat worker_id must be an opaque wrk_ ID")
        observed = _utc(observed_at)
        statement = pg_insert(WorkerHeartbeatRecord).values(
            worker_id=worker_id,
            observed_at=observed,
            generation=0,
        )
        # Keep a monotonic timestamp if two API/worker processes race or a
        # host clock moves backwards.  The row remains one record per worker.
        statement = statement.on_conflict_do_update(
            index_elements=[WorkerHeartbeatRecord.worker_id],
            set_={
                "observed_at": func.greatest(
                    WorkerHeartbeatRecord.observed_at,
                    statement.excluded.observed_at,
                ),
                "generation": WorkerHeartbeatRecord.generation + 1,
            },
        )
        async with self.session_factory() as session:
            try:
                await session.execute(statement)
                await session.commit()
            except Exception:
                await session.rollback()
                raise
        return observed


__all__ = ["PostgresWorkerHeartbeatStore"]
