from __future__ import annotations

from datetime import datetime, timedelta, timezone
import asyncio
import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from apps.api.main import create_app
from apps.worker.main import WorkerConfigurationError, _worker_id
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.worker_health import InMemoryWorkerHeartbeatStore, read_worker_health
from generation_studio.worker_health_postgres import PostgresWorkerHeartbeatStore
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_health_is_fail_closed_without_a_recent_worker_heartbeat() -> None:
    store = InMemoryWorkerHeartbeatStore()
    app = create_app(scope=_scope(), worker_health_store=store)
    with TestClient(app) as client:
        missing = client.get("/api/v1/health").json()
        assert missing["status"] == "degraded"
        assert missing["dependencies"]["worker"] == "unknown"

        now = datetime.now(timezone.utc)
        store.record_heartbeat("wrk_testworker", now)
        fresh = client.get("/api/v1/health").json()
        assert fresh["dependencies"]["worker"] == "ok"

        store.record_heartbeat("wrk_testworker", now - timedelta(seconds=120))
        stale = client.get("/api/v1/health").json()
        assert stale["dependencies"]["worker"] == "degraded"


def test_worker_health_rejects_naive_or_malformed_heartbeat() -> None:
    class BadStore:
        def latest_heartbeat(self):
            return datetime.now()  # no timezone

    result = __import__("asyncio").run(read_worker_health(BadStore()))
    assert result.status == "unknown"

    future = InMemoryWorkerHeartbeatStore(
        heartbeat_at=datetime.now(timezone.utc) + timedelta(seconds=1),
        worker_id="wrk_testworker",
    )
    assert asyncio.run(read_worker_health(future)).status == "degraded"


def test_postgres_heartbeat_store_uses_durable_upsert() -> None:
    class FakeSession:
        def __init__(self) -> None:
            self.committed = False
            self.rolled_back = False
            self.statement = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def execute(self, statement):
            self.statement = statement

        async def scalar(self, _statement):
            return datetime(2026, 8, 8, tzinfo=timezone.utc)

        async def commit(self):
            self.committed = True

        async def rollback(self):
            self.rolled_back = True

    session = FakeSession()
    store = PostgresWorkerHeartbeatStore(lambda: session)
    observed = asyncio.run(store.record_heartbeat("wrk_testworker", datetime(2026, 8, 8, tzinfo=timezone.utc)))
    assert observed.tzinfo is not None
    assert session.committed is True
    assert session.statement is not None
    assert asyncio.run(store.latest_heartbeat()).year == 2026


def test_worker_id_bound_matches_store_config_and_environment(monkeypatch) -> None:
    too_long = "wrk_" + "a" * 61
    with pytest.raises(ValueError, match="at most 64"):
        WorkerConfig(too_long)

    store = PostgresWorkerHeartbeatStore(lambda: None)
    with pytest.raises(ValueError, match="opaque wrk_ ID"):
        asyncio.run(store.record_heartbeat(too_long))

    monkeypatch.setenv("TEST_WORKER_ID", too_long)
    with pytest.raises(WorkerConfigurationError, match="bounded opaque worker ID"):
        _worker_id("TEST_WORKER_ID")

    maximum = "wrk_" + "a" * 60
    monkeypatch.setenv("TEST_WORKER_ID", maximum)
    assert _worker_id("TEST_WORKER_ID") == maximum


def test_worker_periodically_records_durable_heartbeat(tmp_path) -> None:
    class Store:
        def __init__(self) -> None:
            self.calls = []

        async def record_heartbeat(self, worker_id, observed_at=None):
            self.calls.append((worker_id, observed_at))

    scope = _scope().model_copy(update={"role": MembershipRole.WORKER})
    heartbeat = Store()
    worker = StudioWorker(
        InMemoryRunQueue(),
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        scope,
        WorkerConfig("wrk_testworker", worker_heartbeat_seconds=60),
        heartbeat_store=heartbeat,
    )
    assert asyncio.run(worker.heartbeat_once()) == "wrk_testworker"
    assert heartbeat.calls and heartbeat.calls[0][0] == "wrk_testworker"
    assert asyncio.run(worker.heartbeat_once()) is None


def test_heartbeat_failure_is_sanitized_and_does_not_stop_jobs(tmp_path, caplog) -> None:
    class FailingHeartbeat:
        async def record_heartbeat(self, _worker_id, observed_at=None):
            raise RuntimeError("postgresql://secret-host/runtime-token")

    class OneTurnWorker(StudioWorker):
        run_calls = 0

        async def run_once(self):
            self.run_calls += 1
            await self.stop()
            return None

    worker = OneTurnWorker(
        InMemoryRunQueue(),
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        _scope().model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("wrk_testworker", worker_heartbeat_seconds=60),
        heartbeat_store=FailingHeartbeat(),
    )
    asyncio.run(worker.run_forever())
    assert worker.run_calls == 1
    assert worker.worker_heartbeat_failures == 1
    assert "worker heartbeat write failed" in caplog.text
    assert "secret-host" not in caplog.text


def test_worker_heartbeat_migration_is_after_identity_strategy() -> None:
    path = Path("db/migrations/versions/0013_worker_heartbeat.py")
    spec = importlib.util.spec_from_file_location("worker_heartbeat_migration", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.revision == "0013_worker_heartbeat"
    assert module.down_revision == "0012_identity_strategy"
    source = path.read_text(encoding="utf-8")
    assert "VARCHAR(64)" in source
    assert "{8,60}" in source
