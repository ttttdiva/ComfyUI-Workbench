"""実provider/GPUを使わない、既存Run queueとworker境界の回帰。"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from generation_studio.domain import MembershipRole, RunStatus, ScopeContext
from generation_studio.fal_previs_provider import (
    PrevisProviderError,
    ProviderEstimate,
    ProviderQueueHandle,
    ProviderResult,
    ProviderStatus,
    ProviderSubmission,
)
from generation_studio.previs_video import (
    CostQuote,
    PrevisSettings,
    digest,
    stage_run_request,
)
from generation_studio.previs_video_worker import (
    PrevisExecutionError,
    _Cancelled,
    _Execution,
    previs_manifest,
    private_previs_output,
    run_previs_video_task,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.video_media import VideoProbePolicy, fake_video_fixture


def scope():
    return ScopeContext(principal_id="prn_previs_worker001", session_id="ses_previs_worker001",
        workspace_id="wsp_previs_worker001", project_id="prj_previs_worker001", role=MembershipRole.OWNER)


def request():
    settings = PrevisSettings().model_dump(mode="json")
    snapshot = {"direction_prompt": "被写体を追う", "actual_prompt": "被写体を追う", "previs_settings": settings}
    now = datetime.now(UTC)
    quote = CostQuote(provider_id="fal", model_id="minimax/h3-max-turbo/text-to-video", currency="USD",
        estimated_cost_micros=100, maximum_cost_micros=200, source="official",
        quoted_at=(now - timedelta(seconds=1)).isoformat(), expires_at=(now + timedelta(minutes=10)).isoformat()).model_dump(mode="json")
    stage = {"session_id": "pvp_previs_worker001", "stage_id": "pvs_previs_worker001", "stage": "previs",
        "request_snapshot": snapshot, "request_digest": digest(snapshot), "dependency_digest": digest(snapshot)}
    approval = {"provider_id": quote["provider_id"], "model_id": quote["model_id"], "stage": "previs",
        "stage_id": stage["stage_id"], "request_digest": stage["request_digest"], "external_asset_ids": [],
        "external_egress_approved": True, "billing_approved": True, "max_cost_micros": 200,
        "currency": "USD", "quote_id": quote["quote_id"], "quote": quote,
        "approved_at": now.isoformat(), "principal_id": scope().principal_id}
    approval["approval_digest"] = digest(approval)
    stage["approval"] = approval
    return stage_run_request(stage)


def handle():
    base = "https://queue.fal.run/minimax/h3-max-turbo/requests/request_1234"
    return ProviderQueueHandle("fal", "minimax/h3-max-turbo/text-to-video", "request_1234",
                               base + "/status", base, base + "/cancel")


class FakeProvider:
    provider_id = "fal"
    model_id = "minimax/h3-max-turbo/text-to-video"

    def __init__(self):
        self.submits = self.queries = self.results = self.downloads = 0
        self.submit_error = self.download_error = None
        self.query_state = "completed"
        self.cost = 100
        self.fixture = fake_video_fixture(duration_ms=5000, has_audio=False)

    def estimate(self, request):
        return ProviderEstimate("estimated", min_cost_micros=self.cost, max_cost_micros=self.cost)

    async def submit(self, request, **kwargs):
        self.submits += 1
        if self.submit_error:
            raise self.submit_error
        return ProviderSubmission(handle(), "IN_QUEUE", request.request_checksum)

    async def query(self, receipt):
        assert receipt == handle()
        self.queries += 1
        return ProviderStatus(receipt, self.query_state, "COMPLETED")

    async def result(self, receipt):
        self.results += 1
        return ProviderResult(receipt, "succeeded", video_url="https://provider.example/private-result")

    async def download(self, result, *, policy):
        self.downloads += 1
        if self.download_error:
            raise self.download_error
        return SimpleNamespace(data=self.fixture.data, mime_type="video/mp4")

    async def cancel(self, receipt):
        return SimpleNamespace(remote_stopped=False)


class Harness:
    """StudioWorkerのI/O seamだけを薄く模倣。Run遷移/lease/CASは実装を使う。"""
    def __init__(self, tmp_path, provider):
        self.scope = scope()
        self.store = InMemoryRunQueue(lease_seconds=2)
        self.storage = CasStorage(tmp_path / "cas")
        self.config = SimpleNamespace(max_poll_seconds=2, max_poll_attempts=3, poll_seconds=0.01,
            max_output_bytes=1024 * 1024, video_probe_policy=VideoProbePolicy())
        self.previs_video_provider_registry = {(provider.provider_id, provider.model_id): provider}
        self.previs_video_download_policies = {(provider.provider_id, provider.model_id): object()}
        self.previs_work_root = tmp_path / ".runtime" / "worker"
        self.previs_depth_config = self.previs_depth_runner = None
        self.validations = 0
        self.published = []
        self.previs_video_service = SimpleNamespace(validate_execution=self.validate,
                                                    record_stage_output=AsyncMock())

    async def validate(self, scope, run):
        self.validations += 1
        return deepcopy(run.request_json["previs_video"])

    def _remote_heartbeat_interval(self):
        return 0.02

    async def _get(self, run_id):
        return await self.store.get_run(self.scope, run_id)

    async def _heartbeat(self, lease):
        return await self.store.heartbeat(self.scope, lease)

    async def _cancel(self, lease):
        return await self.store.cancel_with_lease(self.scope, lease)

    async def _fail(self, lease, reason, *, quarantine=False):
        return await self.store.fail(self.scope, lease, reason, quarantine=quarantine)

    async def _mark_provider_submitting(self, lease, **kwargs):
        return await self.store.mark_provider_submitting(self.scope, lease, **kwargs)

    async def _mark_provider_submit_uncertain(self, lease):
        return await self.store.mark_provider_submit_uncertain(self.scope, lease)

    async def _provider_lifecycle_call(self, name, lease, *args, **kwargs):
        return await getattr(self.store, name)(self.scope, lease, *args, **kwargs)

    async def _record_provider_observation(self, lease, state, **kwargs):
        return await self.store.record_provider_observation(self.scope, lease, state, **kwargs)

    async def _defer_provider_reconcile(self, lease, deadline, **kwargs):
        return await self.store.defer_provider_reconcile(self.scope, lease, deadline, **kwargs)

    async def _mark_output_pending(self, lease):
        return await self.store.mark_output_pending(self.scope, lease)

    async def _ingest_output(self, lease, manifest, asset):
        return await self.store.ingest_output(self.scope, lease, manifest, asset)

    async def _record_gallery_item_for_output(self, run, cas, completed):
        if not private_previs_output(run):
            self.published.append(run.run_id)

    async def start(self):
        await self.store.create_run(self.scope, request(), idempotency_key="previs-worker-fake1")
        lease = await self.store.claim_next(self.scope, "wrk_previs_worker001")
        run = await self.store.start(self.scope, lease)
        return lease, run, previs_manifest(run, self.scope, "man_previs_worker001")


@pytest.fixture
def media_stub(monkeypatch):
    async def finalize(self, data, **kwargs):
        fixture = fake_video_fixture(duration_ms=5000, has_audio=False)
        return data, fixture.metadata, {"fake_contract_test": True}
    monkeypatch.setattr(_Execution, "finalize_media", finalize)


@pytest.mark.asyncio
async def test_previs_single_submit_cas_output_private_and_manifest(tmp_path, media_stub):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    assert manifest.model_dump() == previs_manifest(run, worker.scope, manifest.manifest_id).model_dump()
    await run_previs_video_task(worker, lease, run, manifest)
    result = await worker._get(run.run_id)
    assert result.status == RunStatus.SUCCEEDED
    assert result.output_version_id and result.output_asset_ids
    assert provider.submits == provider.queries == provider.results == provider.downloads == 1
    assert worker.validations >= 3 and worker.published == []
    assert result.provider_execution_receipt == handle().durable_projection()
    assert "private-result" not in str(result.model_dump())


@pytest.mark.asyncio
async def test_known_id_restart_is_query_only_even_when_service_or_inputs_unavailable(tmp_path, media_stub):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    await worker.store.mark_provider_submitting(worker.scope, lease)
    await worker.store.bind_provider_generation(worker.scope, lease, handle().request_id,
        provider_execution_receipt=handle().durable_projection())
    worker.previs_video_service.validate_execution = AsyncMock(side_effect=RuntimeError("expired quote"))
    await run_previs_video_task(worker, lease, await worker._get(run.run_id), manifest)
    assert (await worker._get(run.run_id)).status == RunStatus.SUCCEEDED
    assert provider.submits == 0 and worker.validations == 0


@pytest.mark.asyncio
async def test_submit_timeout_is_unknown_and_never_reposted(tmp_path):
    provider = FakeProvider()
    provider.submit_error = PrevisProviderError("provider_transport_failed", acceptance_unknown=True)
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    await run_previs_video_task(worker, lease, run, manifest)
    current = await worker._get(run.run_id)
    assert current.provider_generation_state == "submit_uncertain"
    assert current.status == RunStatus.QUARANTINED
    assert provider.submits == 1 and provider.queries == 0
    assert await worker.store.claim_next(worker.scope, "wrk_previs_worker002") is None


@pytest.mark.asyncio
async def test_budget_recheck_blocks_submit(tmp_path):
    provider = FakeProvider()
    provider.cost = 201
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    await run_previs_video_task(worker, lease, run, manifest)
    current = await worker._get(run.run_id)
    assert current.quarantine_reason == "previs_budget_exceeded" and provider.submits == 0


@pytest.mark.asyncio
async def test_download_resume_retains_receipt_and_never_resubmits(tmp_path, media_stub):
    provider = FakeProvider()
    provider.download_error = OSError("read failure")
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    await run_previs_video_task(worker, lease, run, manifest)
    failed = await worker._get(run.run_id)
    assert failed.status == RunStatus.FAILED
    assert failed.quarantine_reason == "previs_result_download_failed"
    assert failed.provider_generation_state == "succeeded"
    receipt = failed.provider_execution_receipt
    await worker.store.resume_provider_result(worker.scope, run.run_id)
    next_lease = await worker.store.claim_provider_reconcile_next(worker.scope, "wrk_previs_worker002")
    assert next_lease is not None
    provider.download_error = None
    await run_previs_video_task(worker, next_lease, await worker._get(run.run_id), manifest)
    recovered = await worker._get(run.run_id)
    assert recovered.status == RunStatus.SUCCEEDED
    assert recovered.provider_execution_receipt == receipt
    assert provider.submits == provider.queries == 1 and provider.results == 2


@pytest.mark.asyncio
async def test_cas_failure_is_recoverable_without_paid_regeneration(tmp_path, media_stub):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    original = worker.storage.ingest
    worker.storage.ingest = lambda *args, **kwargs: (_ for _ in ()).throw(OSError("disk unavailable"))
    await run_previs_video_task(worker, lease, run, manifest)
    assert (await worker._get(run.run_id)).quarantine_reason == "previs_result_ingest_failed"
    worker.storage.ingest = original
    await worker.store.resume_provider_result(worker.scope, run.run_id)
    lease = await worker.store.claim_provider_reconcile_next(worker.scope, "wrk_previs_worker002")
    await run_previs_video_task(worker, lease, await worker._get(run.run_id), manifest)
    assert (await worker._get(run.run_id)).status == RunStatus.SUCCEEDED
    assert provider.submits == 1


@pytest.mark.asyncio
async def test_manifest_mismatch_never_submits(tmp_path):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    forged = manifest.model_copy(update={"prompt": "別のprompt"})
    await run_previs_video_task(worker, lease, run, forged)
    assert (await worker._get(run.run_id)).quarantine_reason == "previs_manifest_mismatch"
    assert provider.submits == 0


@pytest.mark.parametrize("stage,policy,private", [("previs", "private_intermediate", True),
    ("depth", "private_intermediate", True), ("final", "generated_output", False),
    ("previs", "generated_output", True), ("final", "private_intermediate", True)])
def test_publication_gate_uses_immutable_stage(stage, policy, private):
    run = SimpleNamespace(purpose="video_previs", request_json={"previs_video": {"stage": stage, "output_policy": policy}})
    assert private_previs_output(run) is private


@pytest.mark.asyncio
async def test_media_validation_uses_decode_and_rejects_missing_generated_audio(tmp_path, monkeypatch):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    execution = _Execution(worker, lease, run, manifest)
    metadata = {"mime_type": "video/mp4", "width": 640, "height": 360, "duration_ms": 5000,
        "frame_rate": 24.0, "video_codec": "h264", "has_audio": False}
    execution.media = AsyncMock(return_value=metadata)
    with pytest.raises(PrevisExecutionError, match="generated_audio_missing"):
        await execution.finalize_media(provider.fixture.data, requested_duration=5, audio_policy="generated")
    assert list(worker.previs_work_root.iterdir()) == []


@pytest.mark.asyncio
async def test_actual_ffmpeg_rejects_fake_container(tmp_path):
    import shutil
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg未配置。実decode検証はWindows受入で実施する。")
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    await run_previs_video_task(worker, lease, run, manifest)
    result = await worker._get(run.run_id)
    assert result.status == RunStatus.QUARANTINED
    assert not result.output_asset_ids
    assert result.quarantine_reason == "previs_media_validation_failed"


@pytest.mark.asyncio
async def test_real_studio_worker_dispatch_and_private_gallery_gate(tmp_path, monkeypatch):
    # Windows統合テスト。VM source subsetではこのtestだけ除外する。
    from apps.worker.runner import StudioWorker, WorkerConfig
    provider = FakeProvider()
    queue = InMemoryRunQueue()
    service = SimpleNamespace(validate_execution=AsyncMock(side_effect=lambda scope, run: deepcopy(run.request_json["previs_video"])),
                              record_stage_output=AsyncMock())
    worker = StudioWorker(queue, SimpleNamespace(), CasStorage(tmp_path / "cas"), scope(),
        config=WorkerConfig("wrk_previs_worker001"), previs_video_service=service,
        previs_video_provider_registry={(provider.provider_id, provider.model_id): provider},
        previs_video_download_policies={(provider.provider_id, provider.model_id): object()},
        previs_work_root=tmp_path / ".runtime" / "previs")
    projected = AsyncMock()
    worker._project_generated_output = projected
    worker._run_remote_video_once = AsyncMock(side_effect=AssertionError("legacy MiniMaxへdispatchした"))
    worker._run_local_media_once = AsyncMock(side_effect=AssertionError("image transformへdispatchした"))
    async def media(self, data, **kwargs):
        return data, provider.fixture.metadata, {"fake_contract_test": True}
    monkeypatch.setattr(_Execution, "finalize_media", media)
    created = await queue.create_run(scope(), request(), idempotency_key="studio-previs-dispatch")
    await worker.run_once()
    completed = await queue.get_run(scope(), created.run.run_id)
    assert completed.status == RunStatus.SUCCEEDED
    projected.assert_not_awaited()


@pytest.mark.asyncio
async def test_cancel_during_provider_query_keeps_external_stop_unconfirmed(tmp_path, media_stub):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    query_started = asyncio.Event()
    async def blocked(receipt):
        query_started.set()
        await asyncio.Event().wait()
    provider.query = blocked
    task = asyncio.create_task(run_previs_video_task(worker, lease, run, manifest))
    await asyncio.wait_for(query_started.wait(), 1)
    await worker.store.cancel(worker.scope, run.run_id)
    await asyncio.wait_for(task, 1)
    current = await worker._get(run.run_id)
    assert current.status == RunStatus.CANCELLED
    assert current.provider_generation_state == "submitted"
    assert not current.output_asset_ids and provider.submits == 1


@pytest.mark.asyncio
async def test_stale_worker_cannot_download_or_publish_after_fence_loss(tmp_path, media_stub):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    query_started = asyncio.Event()
    async def blocked(receipt):
        query_started.set()
        await asyncio.Event().wait()
    provider.query = blocked
    task = asyncio.create_task(run_previs_video_task(worker, lease, run, manifest))
    await asyncio.wait_for(query_started.wait(), 1)
    future = datetime.now(UTC) + timedelta(minutes=1)
    await worker.store.recover_expired(now=future)
    await worker.store.claim_provider_reconcile_next(worker.scope, "wrk_previs_worker002", now=future)
    await asyncio.wait_for(task, 1)
    assert provider.downloads == 0
    assert not (await worker._get(run.run_id)).output_asset_ids


@pytest.mark.asyncio
async def test_local_thread_observes_cancel_and_is_drained(tmp_path):
    import threading
    import time
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    execution = _Execution(worker, lease, run, manifest)
    started, stopped = threading.Event(), threading.Event()
    def local():
        started.set()
        while not execution.stop.is_set():
            time.sleep(0.005)
        stopped.set()
        raise RuntimeError("cancelled owned runner")
    task = asyncio.create_task(execution.call(lambda: asyncio.to_thread(local), local=True))
    await asyncio.to_thread(started.wait, 1)
    await worker.store.cancel(worker.scope, run.run_id)
    with pytest.raises(_Cancelled):
        await asyncio.wait_for(task, 1)
    assert stopped.is_set()
    assert (await worker._get(run.run_id)).status == RunStatus.CANCELLED


@pytest.mark.asyncio
async def test_poll_budget_defers_known_id_instead_of_regenerating(tmp_path):
    provider = FakeProvider()
    provider.query_state = "queued"
    worker = Harness(tmp_path, provider)
    worker.config.max_poll_attempts = 1
    lease, run, manifest = await worker.start()
    await run_previs_video_task(worker, lease, run, manifest)
    current = await worker._get(run.run_id)
    assert current.status == RunStatus.RUNNING
    assert current.provider_generation_id == handle().request_id
    assert current.provider_next_reconcile_at is not None
    assert provider.submits == provider.queries == 1


@pytest.mark.asyncio
async def test_depth_runs_from_pinned_cas_and_registers_private_asset(tmp_path):
    from generation_studio.previs_video import canonical_depth_settings
    from generation_studio.video_depth import DepthResult, DepthRunnerConfig
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    fixture = provider.fixture
    cas = worker.storage.ingest(fixture.data, mime_type="video/mp4", width=640, height=360, duration_ms=5000)
    asset = {name: getattr(cas, name) for name in ("asset_id", "checksum", "mime_type", "byte_size", "width", "height", "duration_ms", "storage_key")}
    asset.update(workspace_id=worker.scope.workspace_id, project_id=worker.scope.project_id, state="ready", source="upload")
    await worker.store.create_asset(worker.scope, asset)
    pin = {"source_type": "asset", "source_id": cas.asset_id, "asset_id": cas.asset_id,
           "checksum": cas.checksum, "mime_type": "video/mp4", "width": 640, "height": 360, "duration_ms": 5000}
    settings = canonical_depth_settings()
    settings["execution_identity"] = {
        "upstream_commit": settings["source_revision"], "source_sha256": "b" * 64,
        "runner_sha256": "c" * 64, "python_sha256": "d" * 64,
        "runtime": {name: "1.0.0" for name in ("python", "torch", "torchvision", "numpy", "opencv-python", "einops", "xformers", "tqdm", "easydict")},
        "device": "cpu", "weights_sha256": settings["weights_sha256"], "weights_revision": settings["weights_revision"],
    }
    snapshot = {"source": pin, "depth_settings": settings}
    stage = {"session_id": "pvp_previs_worker001", "stage_id": "pvs_previs_worker002", "stage": "depth",
        "request_snapshot": snapshot, "request_digest": digest(snapshot), "dependency_digest": digest(snapshot)}
    value = stage_run_request(stage)
    created = await worker.store.create_run(worker.scope, value, idempotency_key="previs-depth-worker1")
    lease = await worker.store.claim_next(worker.scope, "wrk_previs_worker001")
    run = await worker.store.start(worker.scope, lease)
    config = DepthRunnerConfig(repo_root=tmp_path)
    worker.previs_depth_config = config
    output_dir = config.owned_root / "fake-test-owned"
    def depth_runner(source, **kwargs):
        assert source.read_bytes() == fixture.data
        assert kwargs["expected_source_checksum"] == cas.checksum
        assert kwargs["expected_execution_identity"] == settings["execution_identity"]
        assert kwargs["settings"].normalization == "whole_clip_minmax"
        output_dir.mkdir(parents=True)
        (output_dir / ".depth-owned").touch()
        output = output_dir / "depth.mp4"
        output.write_bytes(fixture.data)
        metadata = fixture.metadata.to_storage_metadata()
        metadata.pop("poster", None)
        return DepthResult(output, cas.checksum, metadata, {"fixture_only": True}, "cache", output_dir)
    worker.previs_depth_runner = depth_runner
    manifest = previs_manifest(run, worker.scope, "man_previs_worker002")
    await run_previs_video_task(worker, lease, run, manifest)
    result = await worker._get(created.run.run_id)
    assert result.status == RunStatus.SUCCEEDED, result.quarantine_reason
    assert result.output_version_id and worker.published == []
    assert provider.submits == provider.queries == 0
    assert not output_dir.exists()
    assert list(worker.previs_work_root.iterdir()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("audio_policy,expected_audio", [("mute", False), ("generated", True), ("source", True)])
async def test_cpu_ffmpeg_audio_modes_decode_without_double_audio(tmp_path, audio_policy, expected_audio):
    import hashlib
    import shutil
    import subprocess
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg未配置。実音声処理はWindows受入で実施する。")
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    execution = _Execution(worker, lease, run, manifest)
    source = tmp_path / "cpu-audio-fixture.mp4"
    await asyncio.to_thread(subprocess.run, [ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=320x240:r=24:d=1",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-map", "0:v", "-map", "1:a",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(source)],
        check=True, capture_output=True, timeout=30)
    data = source.read_bytes()
    execution.snapshot["source"] = {"checksum": hashlib.sha256(data).hexdigest()}
    execution.read_pin = AsyncMock(return_value=(data, None))
    payload, metadata, facts = await execution.finalize_media(data, requested_duration=1, audio_policy=audio_policy)
    assert metadata.has_audio is expected_audio
    assert metadata.width == 320 and metadata.height == 240
    assert metadata.frame_rate == 24 and abs(metadata.duration_ms - 1000) <= 50
    assert metadata.checksum == hashlib.sha256(payload).hexdigest()
    assert facts["audio_policy"] == audio_policy and facts["full_decode_validated"] is True
    assert list(worker.previs_work_root.iterdir()) == []
    source.unlink()


@pytest.mark.asyncio
async def test_final_uploads_only_approved_depth_and_character_never_source(tmp_path):
    import hashlib

    from generation_studio.comfy_seedance_provider import UploadedReference
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    execution = _Execution(worker, lease, run, manifest)
    depth = {"asset_id": "ast_previs_depth0001", "checksum": hashlib.sha256(b"depth").hexdigest()}
    character = {"asset_id": "ast_previs_character0001", "checksum": hashlib.sha256(b"character").hexdigest()}
    execution.stage = "final"
    execution.snapshot = {"depth": depth, "character": character,
        "source": {"asset_id": "ast_private_source001"}, "actual_prompt": "アニメ化",
        "final_settings": {"duration": 5, "resolution": "720p", "aspect_ratio": "16:9", "audio_policy": "mute"}}
    checked = {"approval": {"external_asset_ids": [depth["asset_id"], character["asset_id"]]}}
    execution.validate = AsyncMock(return_value=checked)
    async def read(pin, kind):
        if pin == depth:
            return b"depth", SimpleNamespace(mime_type="video/mp4", width=1280, height=720, duration_ms=5000)
        assert pin == character
        return b"character", SimpleNamespace(mime_type="image/png", width=512, height=512, duration_ms=None)
    execution.read_pin = read
    uploads = []
    async def upload(data, **kwargs):
        uploads.append(kwargs["asset_id"])
        return UploadedReference(asset_id=kwargs["asset_id"], checksum=kwargs["checksum"],
            mime_type=kwargs["mime_type"], byte_size=len(data), download_url="https://example.com/provider-reference",
            expires_at=(datetime.now(UTC) + timedelta(minutes=10)).isoformat(),
            width=kwargs["width"], height=kwargs["height"], duration=kwargs["duration"])
    execution.provider = SimpleNamespace(upload=upload)
    prepared = await execution.request()
    assert uploads == checked["approval"]["external_asset_ids"]
    assert prepared.depth_reference.asset_id == depth["asset_id"]
    assert prepared.character_references[0].asset_id == character["asset_id"]
    assert prepared.generate_audio is False
    assert execution.validate.await_count == 3


@pytest.mark.asyncio
async def test_unapproved_asset_is_rejected_before_upload(tmp_path):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, run, manifest = await worker.start()
    execution = _Execution(worker, lease, run, manifest)
    execution.stage = "final"
    execution.snapshot = {"depth": {"asset_id": "ast_previs_depth0001", "checksum": "a" * 64},
        "character": {}, "final_settings": {"audio_policy": "mute"}}
    execution.validate = AsyncMock(return_value={"approval": {"external_asset_ids": []}})
    execution.read_pin = AsyncMock(return_value=(b"bytes", None))
    execution.provider = SimpleNamespace(upload=AsyncMock())
    with pytest.raises(PrevisExecutionError, match="previs_upload_not_approved"):
        await execution.request()
    execution.provider.upload.assert_not_awaited()


@pytest.mark.asyncio
async def test_output_result_metadata_is_run_bound_despite_asset_dedup(tmp_path, media_stub):
    provider = FakeProvider()
    worker = Harness(tmp_path, provider)
    lease, first, manifest = await worker.start()
    await run_previs_video_task(worker, lease, first, manifest)
    first = await worker._get(first.run_id)
    value = request()
    envelope = value["previs_video"]
    envelope["stage_id"] = "pvs_previs_worker003"
    approval = envelope["approval"]
    approval["stage_id"] = envelope["stage_id"]
    approval["approval_digest"] = digest({key: val for key, val in approval.items() if key != "approval_digest"})
    created = await worker.store.create_run(worker.scope, value, idempotency_key="previs-worker-dedup2")
    lease = await worker.store.claim_next(worker.scope, "wrk_previs_worker001")
    second = await worker.store.start(worker.scope, lease)
    provider.result = AsyncMock(return_value=ProviderResult(handle(), "succeeded",
        video_url="https://provider.example/private-result", expanded_prompt="second expanded", actual_cost_micros=42))
    await run_previs_video_task(worker, lease, second, previs_manifest(second, worker.scope, "man_previs_worker003"))
    second = await worker._get(created.run.run_id)
    assert second.status == RunStatus.SUCCEEDED
    assert first.output_asset_ids == second.output_asset_ids
    assert first.output_version_id != second.output_version_id
    asset = await worker.store.resolve_h3_media_metadata(worker.scope, source_type="asset", source_id=second.output_asset_ids[0])
    assert asset.metadata["previs_video_result"]["run_id"] == first.run_id
    output = worker.store._output_versions[second.output_version_id]
    result = output.provenance_json["previs_video_result"]
    assert result == {"run_id": second.run_id, "expanded_prompt": "second expanded", "actual_cost_micros": 42, "currency": "USD"}
    assert output.provenance_json["previs_video"]["run_id"] == second.run_id
    assert "private-result" not in str(output.provenance_json)
