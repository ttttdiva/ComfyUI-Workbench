from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import generation_studio.comfy as comfy_module
import pytest
from generation_studio.comfy import FakeComfyAdapter, HttpComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.video_media import FAKE_VIDEO_BYTES, FAKE_VIDEO_POSTER_BYTES

import apps.worker.runner as worker_runner
import tests.fake_comfy.server as fake_comfy_server
from apps.worker.runner import StudioWorker, WorkerConfig
from tests.fake_comfy import FakeComfyServer


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


@pytest.mark.asyncio
async def test_worker_ffprobe_fallback_enriches_missing_comfy_video_metadata(tmp_path, monkeypatch) -> None:
    """A Comfy history entry may omit duration/audio facts; ffprobe fills them server-side."""

    worker = StudioWorker(
        InMemoryRunQueue(),
        HttpComfyAdapter("http://127.0.0.1:9", max_output_bytes=1024 * 1024),
        CasStorage(tmp_path),
        _scope(),
        WorkerConfig("ffprobe-fallback-test", max_output_bytes=1024 * 1024),
    )
    probe = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 640,
                "height": 360,
                "avg_frame_rate": "24/1",
                "duration": "1.5",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "sample_rate": "32000",
            },
        ],
        "format": {"duration": "1.5"},
    }
    monkeypatch.setattr(worker_runner.shutil, "which", lambda _name: "ffprobe")
    monkeypatch.setattr(
        worker_runner.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(probe).encode("utf-8"),
            stderr=b"",
        ),
    )

    metadata = await worker._probe_video_with_ffprobe(
        FAKE_VIDEO_BYTES,
        {"mime_type": "video/mp4"},
    )

    assert metadata.probe_source == "ffprobe"
    assert metadata.width == 640
    assert metadata.height == 360
    assert metadata.duration_ms == 1500
    assert metadata.frame_rate == 24.0
    assert metadata.video_codec == "h264"
    assert metadata.has_audio is True
    assert metadata.audio is not None
    assert metadata.audio.codec == "aac"
    assert metadata.audio.channels == 2
    assert metadata.audio.sample_rate_hz == 32000
    assert metadata.audio.duration_ms is None


@pytest.mark.asyncio
async def test_worker_ffprobe_binds_sibling_poster_bytes_when_history_omits_poster_metadata(tmp_path, monkeypatch) -> None:
    """Native Comfy first-frame output becomes a typed poster asset."""

    worker = StudioWorker(
        InMemoryRunQueue(),
        HttpComfyAdapter("http://127.0.0.1:9", max_output_bytes=1024 * 1024),
        CasStorage(tmp_path),
        _scope(),
        WorkerConfig("ffprobe-poster-fallback-test", max_output_bytes=1024 * 1024),
    )
    probe = {
        "streams": [
            {"codec_type": "video", "codec_name": "h264", "width": 640, "height": 360, "avg_frame_rate": "24/1", "duration": "1.5"},
            {"codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "32000", "duration": "1.5"},
        ],
        "format": {"duration": "1.5"},
    }
    monkeypatch.setattr(worker_runner.shutil, "which", lambda _name: "ffprobe")
    monkeypatch.setattr(
        worker_runner.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=json.dumps(probe).encode("utf-8"), stderr=b""),
    )

    poster = FAKE_VIDEO_POSTER_BYTES
    metadata = await worker._probe_video_with_ffprobe(
        FAKE_VIDEO_BYTES,
        {"mime_type": "video/mp4"},
        poster_bytes=poster,
    )

    assert metadata.poster_checksum is not None
    assert metadata.poster_checksum == hashlib.sha256(poster).hexdigest()
    assert metadata.poster_byte_size == len(poster)
    assert metadata.poster_mime_type == "image/png"


class _AudioFactsOmittedFakeAdapter(FakeComfyAdapter):
    """Fake Comfy adapter whose video history omits audio facts entirely."""

    async def history(self, prompt_id):
        history = await super().history(prompt_id)
        outputs = history.get("outputs", {})
        for node in outputs.values():
            if not isinstance(node, dict):
                continue
            for entries in node.values():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if isinstance(entry, dict):
                        entry.pop("has_audio", None)
        return history


@pytest.mark.asyncio
async def test_video_worker_runs_ffprobe_when_history_omits_audio_facts(tmp_path, monkeypatch) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        {
            "output_kind": "video",
            "purpose": "h3_base",
            "h3_application_id": "h3a_audiofacts0001",
            "h3_revision_id": "h3r_audiofacts0001",
            "h3_plan_id": "h3p_audiofacts0001",
        },
        idempotency_key="video-worker-audio-facts-0001",
    )
    probe = {
        "streams": [
            {
                "codec_type": "video",
                "codec_name": "h264",
                "width": 640,
                "height": 360,
                "avg_frame_rate": "24/1",
                "duration": "1.5",
            },
            {
                "codec_type": "audio",
                "codec_name": "aac",
                "channels": 2,
                "sample_rate": "32000",
                "duration": "1.5",
            },
        ],
        "format": {"duration": "1.5"},
    }
    calls = []
    monkeypatch.setattr(worker_runner.shutil, "which", lambda _name: "ffprobe")

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout=json.dumps(probe).encode("utf-8"), stderr=b"")

    monkeypatch.setattr(worker_runner.subprocess, "run", fake_run)
    adapter = _AudioFactsOmittedFakeAdapter(auto_complete=True, output=FAKE_VIDEO_BYTES)
    worker = StudioWorker(
        queue,
        adapter,
        CasStorage(tmp_path),
        scope,
        WorkerConfig("ffprobe-run-once-test", max_output_bytes=1024 * 1024),
    )

    assert await worker.run_once() == created.run.run_id
    completed = await queue.get_run(scope, created.run.run_id)
    assert completed.status.value == "succeeded"
    assert len(calls) == 1
    asset = next(iter(queue._assets.values()))
    assert asset.metadata["video_probe"]["probe_source"] == "ffprobe"
    assert asset.metadata["video_probe"]["has_audio"] is True
    assert asset.metadata["video_probe"]["audio"]["codec"] == "aac"
    assert asset.metadata["video_probe"]["audio"]["channels"] == 2
    assert asset.metadata["video_probe"]["audio"]["sample_rate_hz"] == 32000


@pytest.mark.asyncio
@pytest.mark.parametrize("windows_history", [False, True])
async def test_http_video_worker_streams_probe_ingests_poster_and_reloads(tmp_path, monkeypatch, windows_history) -> None:
    if windows_history:
        original_history = fake_comfy_server._record_history

        def windows_record_history(record):
            history = original_history(record)
            for node in history.get(record.prompt_id, {}).get("outputs", {}).values():
                for entries in node.values():
                    for entry in entries:
                        entry["subfolder"] = entry["subfolder"].replace("/", "\\")
                        if "poster" in entry:
                            entry["poster"]["subfolder"] = entry["poster"]["subfolder"].replace("/", "\\")
            return history

        monkeypatch.setattr(fake_comfy_server, "_record_history", windows_record_history)
    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        {
            "output_kind": "video",
            "purpose": "h3_base",
            "h3_application_id": "h3a_videoapp0001",
            "h3_revision_id": "h3r_videorev0001",
            "h3_plan_id": "h3p_videoplan0001",
        },
        idempotency_key="video-worker-e2e-0001",
    )
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        adapter = HttpComfyAdapter(fake.url, max_output_bytes=1024 * 1024)
        storage = CasStorage(tmp_path)
        worker = StudioWorker(
            queue,
            adapter,
            storage,
            scope,
            WorkerConfig("video-http-worker", max_output_bytes=1024 * 1024),
        )
        assert await worker.run_once() == created.run.run_id
        completed = await queue.get_run(scope, created.run.run_id)
        assert completed.status.value == "succeeded"
        assert completed.output_version_id is not None
        assert len(queue._assets) == 1
        asset = next(iter(queue._assets.values()))
        assert asset.mime_type == "video/mp4"
        assert asset.duration_ms == 1500
        assert asset.metadata["media_kind"] == "video"
        assert asset.metadata["poster_asset_id"] is not None
        assert asset.metadata["poster_storage_key"] is not None
        assert storage.verify(asset.storage_key, asset.checksum)

        # A fresh worker instance can reload the durable queue state and sees
        # the immutable output version; it does not depend on Comfy history as
        # the product source of truth.
        reloaded = StudioWorker(
            queue,
            adapter,
            storage,
            scope,
            WorkerConfig("video-http-worker-restarted", max_output_bytes=1024 * 1024),
        )
        assert await reloaded.run_once() is None
        assert (await queue.get_run(scope, created.run.run_id)).output_version_id == completed.output_version_id


@pytest.mark.asyncio
@pytest.mark.parametrize("unsafe_subfolder,expected_status", [
    (r"safe\..\outside", "failed"), (r"C:\outside", "failed"), ("%2e%2e/outside", "failed"),
    (None, "quarantined"),
])
async def test_http_video_worker_rejects_bad_history_and_retry_regenerates(tmp_path, monkeypatch, unsafe_subfolder, expected_status) -> None:
    original_history = fake_comfy_server._record_history
    normalise_history = comfy_module._normalise_history_outputs
    unsafe_history = True

    def adapter_history(history):
        # Reproduce the released adapter's missing Windows translation once;
        # after retry the corrected adapter must ingest a newly generated output.
        if unsafe_history and unsafe_subfolder is None:
            return dict(history)
        return normalise_history(history)

    monkeypatch.setattr(comfy_module, "_normalise_history_outputs", adapter_history)

    def provider_history(record):
        history = original_history(record)
        for node in history.get(record.prompt_id, {}).get("outputs", {}).values():
            for entries in node.values():
                for entry in entries:
                    entry["subfolder"] = unsafe_subfolder if unsafe_history and unsafe_subfolder is not None else entry["subfolder"].replace("/", "\\")
                    if "poster" in entry:
                        entry["poster"]["subfolder"] = entry["poster"]["subfolder"].replace("/", "\\")
        return history

    monkeypatch.setattr(fake_comfy_server, "_record_history", provider_history)
    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        {
            "output_kind": "video",
            "purpose": "h3_base",
            "h3_application_id": "h3a_windowsretry0001",
            "h3_revision_id": "h3r_windowsretry0001",
            "h3_plan_id": "h3p_windowsretry0001",
        },
        idempotency_key="windows-history-retry-0001",
    )
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        storage = CasStorage(tmp_path)
        worker = StudioWorker(queue, HttpComfyAdapter(fake.url), storage, scope, WorkerConfig("windows-history-retry"))
        assert await worker.run_once() == created.run.run_id
        failed = await queue.get_run(scope, created.run.run_id)
        # Unsafe provider history is rejected during progress, before output
        # pending.  The released Windows bug instead failed at video parsing.
        assert failed.status.value == expected_status
        assert failed.prompt_id is not None
        assert not queue._assets
        assert failed.output_version_id is None

        unsafe_history = False
        retried = await queue.retry(scope, created.run.run_id)
        assert retried.prompt_id is None
        assert await worker.run_once() == created.run.run_id
        completed = await queue.get_run(scope, created.run.run_id)
        assert completed.status.value == "succeeded"
        assert completed.prompt_id != failed.prompt_id
        assert completed.attempt == failed.attempt + 1
        assert completed.output_version_id is not None
        asset = next(iter(queue._assets.values()))
        assert storage.verify(asset.storage_key, asset.checksum)


@pytest.mark.asyncio
async def test_http_video_worker_response_cap_quarantines_without_completing(tmp_path) -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    created = await queue.create_run(
        scope,
        {
            "output_kind": "video",
            "purpose": "h3_base",
            "h3_application_id": "h3a_videoapp0002",
            "h3_revision_id": "h3r_videorev0002",
            "h3_plan_id": "h3p_videoplan0002",
        },
        idempotency_key="video-worker-cap-0001",
    )
    async with FakeComfyServer(delay_seconds=0.0) as fake:
        worker = StudioWorker(
            queue,
            HttpComfyAdapter(fake.url, max_output_bytes=8),
            CasStorage(tmp_path),
            scope,
            WorkerConfig("video-cap-worker", max_output_bytes=8),
        )
        assert await worker.run_once() == created.run.run_id
        run = await queue.get_run(scope, created.run.run_id)
        assert run.status.value == "quarantined"
        assert not queue._assets
