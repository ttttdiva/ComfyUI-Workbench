"""Worker-level durable lifecycle evidence for MiniMax H3 V2 remote video.

These tests deliberately use the worker-owned fake provider.  They exercise
the same submit/query/download/CAS boundary as production without claiming a
live MiniMax account, quota, or provider response schema.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import (
    FencingError,
    MembershipRole,
    RunStatus,
    ScopeContext,
    opaque_id,
)
from generation_studio.minimax_h3_v2 import (
    MiniMaxH3V2QueryResponse,
    MiniMaxH3V2OutputLocator,
    MiniMaxH3V2Task,
    MiniMaxH3V2TransportError,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.remote_video import (
    FakeMiniMaxH3V2Provider,
    RemoteVideoDownloadedVideo,
)
from generation_studio.storage import CasStorage
from generation_studio.video_media import FAKE_VIDEO_BYTES


def _scope(role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=role,
    )


def _request(*, idempotency_key: str, input_asset_ids: tuple[str, ...] = ()) -> dict[str, object]:
    return {
        "purpose": "h3_base",
        "output_kind": "video",
        "executor_kind": "remote_video",
        "provider_id": "minimax_api_v2",
        "model_id": "minimax_h3_v2",
        "runtime_kind": "minimax_api_v2",
        "h3_application_id": opaque_id("h3a"),
        "h3_revision_id": opaque_id("h3r"),
        "h3_plan_id": opaque_id("h3p"),
        "prompt": "A quiet cinematic test shot",
        "input_asset_ids": list(input_asset_ids),
        "idempotency_key_hint": idempotency_key,
        "minimax_v2_request": {
            "model": "MiniMax-H3",
            "content": [{"type": "text", "text": "A quiet cinematic test shot"}],
            "resolution": "2K",
            "duration": 5,
            "ratio": "16:9",
        },
    }


def _probe(_data: bytes, _declared: dict[str, object], _reference: object) -> dict[str, object]:
    """Return facts that are independent of the fixture's optional poster."""

    return {
        "mime_type": "video/mp4",
        "width": 640,
        "height": 360,
        "duration_ms": 1500,
        "frame_rate": 24.0,
        "video_codec": "h264",
        "has_audio": False,
    }


def _worker(
    queue: InMemoryRunQueue,
    storage: CasStorage,
    scope: ScopeContext,
    provider: FakeMiniMaxH3V2Provider,
    *,
    worker_id: str,
) -> StudioWorker:
    return StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig(
            worker_id,
            poll_seconds=0.0,
            max_poll_seconds=5.0,
            video_probe=_probe,
        ),
        remote_video_provider=provider,
    )


@pytest.mark.asyncio
async def test_remote_video_worker_submits_once_and_publishes_cas_manifest_gallery_boundary(tmp_path: Path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    request = _request(idempotency_key="remote-video-worker-0001")
    created = await queue.create_run(scope, request, idempotency_key="remote-video-worker-0001")
    provider = FakeMiniMaxH3V2Provider(
        statuses=("processing", "succeeded"),
        video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"),
    )

    worker = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id="remote-video-worker")
    assert await worker.run_once() == created.run.run_id

    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status is RunStatus.SUCCEEDED
    assert completed.executor_kind == "remote_video"
    assert completed.provider_generation_id == provider.task_id
    assert completed.provider_generation_state == "succeeded"
    assert completed.output_version_id is not None
    assert provider.submit_count == 1
    assert provider.query_count == 2
    assert provider.download_count == 1
    assert len(queue._assets) == 1
    assert len(queue._manifests) == 1
    assert len(queue._output_versions) == 1
    manifest = next(iter(queue._manifests.values()))
    assert manifest.executor_kind == "remote_video"
    assert manifest.workflow_definition_id is None
    assert manifest.workflow_version_id is None
    assert manifest.provider_id == "minimax_api_v2"
    assert manifest.model_id == "minimax_h3_v2"


@pytest.mark.asyncio
async def test_remote_video_worker_accepts_official_queued_running_succeeded_sequence(tmp_path: Path) -> None:
    """The official wire status aliases must reconcile before output adoption."""

    class OfficialSequence(FakeMiniMaxH3V2Provider):
        async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:  # type: ignore[no-untyped-def]
            response = await super().query(task_id)
            payload = response.task.model_dump(mode="python")
            # The V2 provider's terminal envelope identifies the generation
            # task explicitly.  Preserve those fields on the fake so this
            # worker-level test exercises the same adoption fence as live wire
            # responses while still using deterministic bytes for CAS.
            payload.update(model="MiniMax-H3", task_type="generation", modality="video")
            if response.normalized_status.value == "succeeded":
                payload["content"] = {"url": "https://cdn.example.test/minimax-output.mp4"}
            return MiniMaxH3V2QueryResponse(task=MiniMaxH3V2Task.model_validate(payload))

    scope = _scope()
    queue = InMemoryRunQueue()
    request = _request(idempotency_key="remote-video-official-sequence-0001")
    created = await queue.create_run(scope, request, idempotency_key="remote-video-official-sequence-0001")
    provider = OfficialSequence(
        statuses=("queued", "running", "succeeded"),
        output=MiniMaxH3V2OutputLocator.from_url("https://cdn.example.test/minimax-output.mp4"),
        video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"),
    )

    worker = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id="remote-video-official")
    assert await worker.run_once() == created.run.run_id

    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status is RunStatus.SUCCEEDED
    assert completed.provider_generation_state == "succeeded"
    assert provider.submit_count == 1
    assert provider.query_count == 3
    assert provider.download_count == 1
    # Signed/raw output URLs are not copied into durable Run state.
    assert "cdn.example.test" not in repr(completed)


@pytest.mark.asyncio
async def test_bound_task_restart_is_query_only_even_when_inputs_are_unavailable(tmp_path: Path) -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    missing_asset = opaque_id("ast")
    created = await queue.create_run(
        scope,
        _request(idempotency_key="remote-video-restart-0001", input_asset_ids=(missing_asset,)),
        idempotency_key="remote-video-restart-0001",
    )
    dead_lease = await queue.claim_next(worker_scope, "dead-remote-video")
    assert dead_lease is not None
    await queue.start(worker_scope, dead_lease)
    await queue.mark_provider_submitting(worker_scope, dead_lease)

    provider = FakeMiniMaxH3V2Provider(
        task_id="restart-task-0001",
        statuses=("processing", "succeeded"),
        video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"),
    )
    await queue.bind_provider_generation(worker_scope, dead_lease, provider.task_id)

    # A process restart releases the stale lease and schedules query-only
    # reconciliation.  Request reconstruction would fail because the input
    # asset intentionally does not exist in CAS.
    # Move the persisted lease behind the current clock (rather than passing
    # a future synthetic ``now`` that would also schedule a future reconcile).
    queue._runs[created.run.run_id].lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    assert created.run.run_id in await queue.recover_expired()
    fresh = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id="fresh-remote-video")
    assert await fresh.run_once() == created.run.run_id

    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status is RunStatus.SUCCEEDED
    assert provider.submit_count == 0
    assert provider.query_count == 2
    assert provider.download_count == 1


@pytest.mark.asyncio
async def test_submit_uncertainty_is_quarantined_and_retry_cannot_repost(tmp_path: Path) -> None:
    class SubmitRaises(FakeMiniMaxH3V2Provider):
        async def submit(self, request):  # type: ignore[no-untyped-def]
            self.submit_count += 1
            raise RuntimeError("provider connection closed after POST")

    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        _request(idempotency_key="remote-video-uncertain-0001"),
        idempotency_key="remote-video-uncertain-0001",
    )
    provider = SubmitRaises(video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"))
    worker = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id="uncertain-worker")

    assert await worker.run_once() == created.run.run_id
    uncertain = await queue.get_run(scope, created.run.run_id)
    assert uncertain.status is RunStatus.QUARANTINED
    assert uncertain.provider_generation_id is None
    assert uncertain.provider_generation_state == "submit_uncertain"
    assert uncertain.quarantine_reason == "remote_generation_uncertain"
    with pytest.raises(Exception):
        await queue.retry(scope, created.run.run_id)
    assert provider.submit_count == 1


@pytest.mark.asyncio
async def test_transient_query_failure_reconciles_without_second_submit(tmp_path: Path) -> None:
    class QueryFlaky(FakeMiniMaxH3V2Provider):
        first = True

        async def query(self, task_id: str):  # type: ignore[no-untyped-def]
            if self.first:
                self.first = False
                raise MiniMaxH3V2TransportError("temporary provider outage", retryable=True)
            return await super().query(task_id)

    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        _request(idempotency_key="remote-video-transient-0001"),
        idempotency_key="remote-video-transient-0001",
    )
    provider = QueryFlaky(
        statuses=("succeeded",),
        video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"),
    )
    worker = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id="transient-worker")
    assert await worker.run_once() == created.run.run_id
    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status is RunStatus.SUCCEEDED
    assert provider.submit_count == 1
    assert provider.query_count == 1
    assert provider.download_count == 1


@pytest.mark.asyncio
async def test_malformed_terminal_output_fails_closed(tmp_path: Path) -> None:
    class MissingOutput(FakeMiniMaxH3V2Provider):
        async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:
            self.query_count += 1
            return MiniMaxH3V2QueryResponse(
                task=MiniMaxH3V2Task(id=self.task_id, status="succeeded")
            )

    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        _request(idempotency_key="remote-video-malformed-0001"),
        idempotency_key="remote-video-malformed-0001",
    )
    provider = MissingOutput(video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"))
    worker = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id="malformed-worker")
    assert await worker.run_once() == created.run.run_id
    malformed = await queue.get_run(scope, created.run.run_id)
    assert malformed.status is RunStatus.QUARANTINED
    assert malformed.output_version_id is None
    assert provider.submit_count == 1
    assert provider.download_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("model", "Other-Model"),
        ("task_type", "image_generation"),
        ("modality", "image"),
    ),
)
async def test_terminal_task_metadata_mismatch_fails_closed(tmp_path: Path, field: str, value: str) -> None:
    class WrongMetadata(FakeMiniMaxH3V2Provider):
        async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:  # type: ignore[no-untyped-def]
            response = await super().query(task_id)
            payload = response.task.model_dump(mode="python")
            payload.update(model="MiniMax-H3", task_type="generation", modality="video")
            payload[field] = value
            return MiniMaxH3V2QueryResponse(task=MiniMaxH3V2Task.model_validate(payload))

    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        _request(idempotency_key=f"remote-video-metadata-mismatch-{field}"),
        idempotency_key=f"remote-video-metadata-mismatch-{field}",
    )
    provider = WrongMetadata(
        statuses=("succeeded",),
        video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"),
    )
    worker = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id=f"metadata-{field}")

    assert await worker.run_once() == created.run.run_id
    malformed = await queue.get_run(scope, created.run.run_id)
    assert malformed.status is RunStatus.QUARANTINED
    assert malformed.output_version_id is None
    assert provider.submit_count == 1
    assert provider.query_count == 1
    assert provider.download_count == 0


@pytest.mark.asyncio
async def test_query_task_id_mismatch_is_quarantined_before_output_ingest(tmp_path: Path) -> None:
    class WrongTaskID(FakeMiniMaxH3V2Provider):
        async def query(self, task_id: str) -> MiniMaxH3V2QueryResponse:  # type: ignore[no-untyped-def]
            response = await super().query(task_id)
            payload = response.task.model_dump(mode="python")
            payload.update(
                id="different-bound-task-0001",
                model="MiniMax-H3",
                task_type="generation",
                modality="video",
            )
            return MiniMaxH3V2QueryResponse(task=MiniMaxH3V2Task.model_validate(payload))

    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        _request(idempotency_key="remote-video-task-id-mismatch-0001"),
        idempotency_key="remote-video-task-id-mismatch-0001",
    )
    provider = WrongTaskID(video=RemoteVideoDownloadedVideo(FAKE_VIDEO_BYTES, "video/mp4"))
    worker = _worker(queue, CasStorage(tmp_path), scope, provider, worker_id="task-id-mismatch")

    assert await worker.run_once() == created.run.run_id
    malformed = await queue.get_run(scope, created.run.run_id)
    assert malformed.status is RunStatus.QUARANTINED
    assert malformed.quarantine_reason == "remote_provider_malformed"
    assert malformed.output_version_id is None
    assert provider.submit_count == 1
    assert provider.query_count == 1
    assert provider.download_count == 0


@pytest.mark.asyncio
async def test_stale_provider_fence_cannot_overwrite_observation() -> None:
    scope = _scope()
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(
        scope,
        _request(idempotency_key="remote-video-fence-0001"),
        idempotency_key="remote-video-fence-0001",
    )
    lease = await queue.claim_next(worker_scope, "fence-worker")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_provider_submitting(worker_scope, lease)
    await queue.bind_provider_generation(worker_scope, lease, "fence-task-0001")
    await queue.recover_expired(now=lease.expires_at + timedelta(seconds=1))
    with pytest.raises(FencingError):
        await queue.record_provider_observation(
            worker_scope,
            lease,
            "succeeded",
            provider_generation_id="fence-task-0001",
        )
