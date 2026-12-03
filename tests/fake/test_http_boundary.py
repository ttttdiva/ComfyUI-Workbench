from __future__ import annotations

import asyncio

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from tests.fake_comfy.server import FakeComfyServer


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


@pytest.mark.asyncio
async def test_http_submit_history_output_and_worker_ingest(tmp_path) -> None:
    scope = _scope()
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        adapter = HttpComfyAdapter(fake.url)
        queue = InMemoryRunQueue()
        await queue.create_run(scope, {"prompt": "fake"}, idempotency_key="http-boundary-1")
        worker = StudioWorker(queue, adapter, CasStorage(tmp_path), scope, WorkerConfig("http-worker"))
        run_id = await worker.run_once()
        assert run_id is not None
        run = await queue.get_run(scope, run_id)
        assert run.status.value == "succeeded"
        assert run.prompt_id is not None
        assert run.output_version_id is not None


@pytest.mark.asyncio
async def test_http_image_worker_response_cap_quarantines_without_buffering_to_cas(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(scope, {"prompt": "bounded image"}, idempotency_key="http-image-cap-1")
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        worker = StudioWorker(
            queue,
            HttpComfyAdapter(fake.url, max_output_bytes=8),
            CasStorage(tmp_path),
            scope,
            WorkerConfig("http-image-cap-worker", max_output_bytes=8),
        )
        assert await worker.run_once() == created.run.run_id
        run = await queue.get_run(scope, created.run.run_id)
        assert run.status.value == "quarantined"
        assert not queue._assets


@pytest.mark.asyncio
async def test_http_cancel_is_normalized_to_canonical_status() -> None:
    scope = _scope()
    # Keep the fake request in flight long enough for cancellation even when
    # the repository-wide suite is CPU-saturated.  The old 50 ms window could
    # complete before the cancel request and made this boundary test flaky.
    async with FakeComfyServer(delay_seconds=0.5) as fake:
        adapter = HttpComfyAdapter(fake.url)
        zero = "0" * 64
        from generation_studio.domain import ExecutionManifest

        manifest = ExecutionManifest(
            run_id=opaque_id("run"),
            scope=scope,
            workflow_definition_id=opaque_id("wfd"),
            workflow_version_id=opaque_id("wfv"),
            workflow_hash=zero,
            compiled_graph_hash=zero,
            compiler_version="test",
        )
        submitted = await adapter.submit({"__studio_fake": True}, manifest)
        await asyncio.sleep(0)
        await adapter.cancel(submitted.prompt_id)
        assert (await adapter.progress(submitted.prompt_id)).state == "cancelled"
