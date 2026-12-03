"""H3 Production pre-submit verification must retain its canonical Run lease."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

import generation_studio.h3_production_execution as h3_execution
from generation_studio.domain import RunStatus
from apps.worker.runner import StudioWorker


@pytest.mark.asyncio
async def test_h3_production_preparation_heartbeats_while_profile_is_verified(monkeypatch):
    worker = object.__new__(StudioWorker)
    worker.store = SimpleNamespace(lease_seconds=0.06)
    current = SimpleNamespace(cancel_requested=False, status=RunStatus.RUNNING)
    worker._get = _async_value(current)
    heartbeat_leases = []

    async def heartbeat(lease):
        heartbeat_leases.append(lease)
        return lease

    worker._heartbeat = heartbeat
    run = SimpleNamespace(run_id="run_h3_production_lease_test")
    expected_graph = {"bound": True}
    expected_manifest = object()
    calls = []

    async def slow_prepare(*args):
        calls.append(args)
        await asyncio.sleep(0.22)
        return expected_graph, expected_manifest

    monkeypatch.setattr(h3_execution, "prepare_execution", slow_prepare)

    prepared, renewed_lease = await worker._prepare_h3_production_with_lease(
        run, "lease-token", {"template": True}, object(), object()
    )

    assert prepared == (expected_graph, expected_manifest)
    assert renewed_lease == "lease-token"
    assert calls and calls[0][0] is worker
    assert len(heartbeat_leases) >= 3


def _async_value(value):
    async def resolve(*_args, **_kwargs):
        return value

    return resolve
