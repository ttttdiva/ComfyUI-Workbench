from __future__ import annotations

import asyncio
import time
from io import BytesIO

import pytest
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_postprocess import AutoMosaicSettings, process_generated_image
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from PIL import Image

from apps.worker import runner as worker_runner
from apps.worker.runner import StudioWorker, WorkerConfig


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _source() -> bytes:
    output = BytesIO()
    Image.new("RGBA", (32, 16), (12, 34, 56, 255)).save(output, format="PNG")
    return output.getvalue()


@pytest.mark.asyncio
async def test_long_auto_mosaic_heartbeat_survives_output_pending(monkeypatch, tmp_path) -> None:
    owner_scope = _scope()
    worker_scope = owner_scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        owner_scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "comfy",
            "image_selection": {
                "image_model_selection_id": opaque_id("ims"),
                "engine_id": opaque_id("ien"),
                "family_id": opaque_id("ifm"),
                "model_id": opaque_id("imd"),
                "settings": {"auto_mosaic_enabled": True},
            },
        },
        idempotency_key="image-postprocess-longlease-01",
    )
    lease = await queue.claim_next(worker_scope, "wrk_image_postprocess")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    run = await queue.get_run(worker_scope, created.run.run_id)
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        CasStorage(tmp_path),
        worker_scope,
        WorkerConfig("wrk_image_postprocess"),
    )
    worker._remote_heartbeat_interval = lambda: 0.01
    real_process = process_generated_image

    def empty_mask() -> bytes:
        output = BytesIO()
        Image.new("L", (32, 16), 0).save(output, format="PNG")
        return output.getvalue()

    def slow_process(content: bytes, *, mime_type: str, settings: AutoMosaicSettings):
        time.sleep(0.2)
        return real_process(content, mime_type=mime_type, settings=settings, detector=lambda *_: empty_mask())

    monkeypatch.setattr(worker_runner, "process_generated_image", slow_process)
    refreshed_lease, result = await asyncio.wait_for(
        worker._postprocess_generated_image(run, lease, _source(), "image/png"),
        timeout=2,
    )
    assert refreshed_lease.run_id == run.run_id
    assert result is not None
    assert refreshed_lease.expires_at > lease.expires_at

    cas = worker.storage.ingest(
        result.content,
        mime_type=result.mime_type,
        width=result.width,
        height=result.height,
        metadata={"source": "comfy"},
        provenance=result.provenance,
    )
    completed = await worker._ingest_output(
        refreshed_lease,
        worker._manifest(run),
        {
            "asset_id": cas.asset_id,
            "workspace_id": worker.scope.workspace_id,
            "project_id": worker.scope.project_id,
            "checksum": cas.checksum,
            "mime_type": cas.mime_type,
            "byte_size": cas.byte_size,
            "width": cas.width,
            "height": cas.height,
            "storage_key": cas.storage_key,
            "state": cas.state.value,
            "source": "comfy",
            "metadata": {"source": "comfy", "image_postprocess": dict(result.provenance)},
            "provenance": {"checksum": "exact"},
            "output_provenance": {"image_postprocess": dict(result.provenance)},
        },
    )
    assert completed.status.value == "succeeded"
    assert completed.output_version_id is not None
