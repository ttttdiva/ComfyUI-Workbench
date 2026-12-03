"""Local Comfy video poster fallback and quarantine-boundary regressions."""

from __future__ import annotations

import copy
import hashlib
import inspect
from pathlib import Path
from typing import Any

import pytest
from generation_studio import video_postprocess
from generation_studio.comfy import comfy_unet_model_id
from generation_studio.domain import MembershipRole, RunStatus
from generation_studio.storage import CasStorage
from generation_studio.video import PostgresVideoStore
from generation_studio.video_media import VideoProbePolicy
from generation_studio.video_postprocess import VideoPostProcessRuntime, resolve_ffmpeg_path, resolve_ffprobe_path
from PIL import Image

from apps.worker.runner import StudioWorker, WorkerConfig
from tests.backend.test_video_h3_lora import fixture
from tests.video.test_video_worker_integrations import (
    _GalleryCoreStore,
    _RealCpuVideoAdapter,
    _Registry,
    _build_real_cpu_mp4,
)


class _NoPosterHistoryAdapter(_RealCpuVideoAdapter):
    """Real CPU video transport whose history omits poster decoration."""

    async def history(self, prompt_id: str) -> dict[str, Any]:
        history = await super().history(prompt_id)
        for node_output in history.get("outputs", {}).values():
            if not isinstance(node_output, dict):
                continue
            for entries in node_output.values():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if isinstance(entry, dict) and str(entry.get("filename", "")).endswith(".mp4"):
                        entry.pop("poster", None)
                        video_metadata = entry.get("video_metadata")
                        if isinstance(video_metadata, dict):
                            video_metadata.pop("poster", None)
        return history


def test_quarantine_transition_materializes_updated_at_before_flush() -> None:
    source = inspect.getsource(PostgresVideoStore._quarantine_run_transition)
    touch = source.index("PostgresRunRepository._touch_run(row)")
    flush = source.index("await session.flush()")
    assert touch < flush
    assert '"poster_missing"' in source


@pytest.mark.asyncio
async def test_local_video_missing_history_poster_uses_cpu_first_frame_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_bytes, source_poster = _build_real_cpu_mp4(tmp_path)
    original_checksum = hashlib.sha256(video_bytes).hexdigest()
    state = fixture(native=True)
    unet_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    state.selector = state.selector.model_copy(
        update={"model_id": comfy_unet_model_id(unet_name), "workflow_version_id": "wfv_h3_video_poster_fallback"}
    )
    state.registry.register(state.selector, workspace_id=state.scope.workspace_id, project_id=state.scope.project_id or "")
    body = copy.deepcopy(state.body)
    body["workflow_selection"] = state.selector.as_selection().model_dump(mode="json")
    body["idempotency_key"] = "local-video-poster-fallback-plan"
    body["media_settings"]["poster"]["enabled"] = True
    body["media_settings"].pop("postprocess", None)
    plan = await state.store.create_plan(state.scope, body, idempotency_key=body["idempotency_key"])
    preview = await state.store.preview_plan(state.scope, plan.video_plan_id)
    application = await state.store.apply_preview(
        state.scope,
        preview.video_preview_id,
        idempotency_key="local-video-poster-fallback-apply",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await state.store.run_application(
        state.scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key="local-video-poster-fallback-run",
    )

    adapter = _NoPosterHistoryAdapter(video_bytes, source_poster, unet_name=unet_name)
    storage = CasStorage(tmp_path / "cas")
    core_store = _GalleryCoreStore(state.queue)
    runtime = VideoPostProcessRuntime(
        ffmpeg=resolve_ffmpeg_path(),
        ffprobe=resolve_ffprobe_path(),
        work_root=tmp_path / "postprocess-work",
    )
    monkeypatch.setattr(
        video_postprocess.VideoPostProcessRuntime,
        "from_environment",
        classmethod(lambda cls, **_kwargs: runtime),
    )
    worker_scope = state.scope.model_copy(update={"role": MembershipRole.WORKER})
    worker = StudioWorker(
        state.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig(
            "wrk_local_video_poster_fallback",
            output_kind="video",
            max_output_bytes=256 * 1024 * 1024,
            video_probe_policy=VideoProbePolicy(require_poster=True),
        ),
        video_store=state.store,
        workflow_registry=_Registry(),
        core_store=core_store,
    )

    assert await worker.run_once() == job.run_id
    completed = await state.queue.get_run(worker_scope, job.run_id)
    assert completed.status == RunStatus.SUCCEEDED, completed.quarantine_reason
    assert completed.output_version_id is not None
    asset = next(
        item for item in state.queue._assets.values()
        if item.asset_id in completed.output_asset_ids and item.mime_type == "video/mp4"
    )
    assert asset.checksum == original_checksum
    postprocess = asset.metadata["video_postprocess"]
    assert postprocess["input_checksum"] == original_checksum
    assert postprocess["output_checksum"] == original_checksum
    assert postprocess["processing_history"] == []
    assert postprocess["poster"]["source"] == "local_video_postprocess"
    assert postprocess["poster"]["mode"] == "first_frame"
    assert asset.metadata["poster_source"] == "local_video_postprocess"
    poster_checksum = asset.metadata["video_probe"]["poster"]["checksum"]
    poster_storage_key = asset.metadata["poster_storage_key"]
    assert storage.verify(poster_storage_key, poster_checksum)
    with storage.open(poster_storage_key) as handle, Image.open(handle) as poster_image:
        assert poster_image.size == (32, 24)

    reloaded = StudioWorker(
        state.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig("wrk_local_video_poster_reload", output_kind="video"),
        video_store=state.store,
        workflow_registry=_Registry(),
        core_store=core_store,
    )
    assert await reloaded.run_once() is None
    reloaded_job = await state.store.get_job(state.scope, job.video_job_id)
    assert reloaded_job.status == "succeeded"
    assert len(reloaded_job.outputs) == 1
    assert reloaded_job.outputs[0].checksum == original_checksum
    assert reloaded_job.outputs[0].poster.enabled is True
    assert reloaded_job.outputs[0].poster.mode == "first_frame"
    assert reloaded_job.outputs[0].poster.asset_id is not None
    gallery = await core_store.list_gallery(state.scope)
    assert len(gallery) == 1
    assert gallery[0].checksum == original_checksum


@pytest.mark.asyncio
async def test_provider_poster_timestamp_mode_survives_reload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_bytes, source_poster = _build_real_cpu_mp4(tmp_path)
    state = fixture(native=True)
    unet_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    state.selector = state.selector.model_copy(
        update={"model_id": comfy_unet_model_id(unet_name), "workflow_version_id": "wfv_provider_timestamp_poster"}
    )
    state.registry.register(state.selector, workspace_id=state.scope.workspace_id, project_id=state.scope.project_id or "")
    body = copy.deepcopy(state.body)
    body["workflow_selection"] = state.selector.as_selection().model_dump(mode="json")
    body["idempotency_key"] = "provider-timestamp-poster-plan"
    body["media_settings"]["poster"] = {"enabled": True, "mode": "timestamp", "timestamp_ms": 900}
    plan = await state.store.create_plan(state.scope, body, idempotency_key=body["idempotency_key"])
    preview = await state.store.preview_plan(state.scope, plan.video_plan_id)
    application = await state.store.apply_preview(
        state.scope,
        preview.video_preview_id,
        idempotency_key="provider-timestamp-poster-apply",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await state.store.run_application(
        state.scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key="provider-timestamp-poster-run",
    )
    adapter = _RealCpuVideoAdapter(video_bytes, source_poster, unet_name=unet_name)
    storage = CasStorage(tmp_path / "cas")
    core_store = _GalleryCoreStore(state.queue)
    runtime = VideoPostProcessRuntime(
        ffmpeg=resolve_ffmpeg_path(),
        ffprobe=resolve_ffprobe_path(),
        work_root=tmp_path / "postprocess-work",
    )
    monkeypatch.setattr(
        video_postprocess.VideoPostProcessRuntime,
        "from_environment",
        classmethod(lambda cls, **_kwargs: runtime),
    )
    worker_scope = state.scope.model_copy(update={"role": MembershipRole.WORKER})
    worker = StudioWorker(
        state.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig(
            "wrk_provider_timestamp_poster",
            output_kind="video",
            max_output_bytes=256 * 1024 * 1024,
            video_probe_policy=VideoProbePolicy(require_poster=True),
        ),
        video_store=state.store,
        workflow_registry=_Registry(),
        core_store=core_store,
    )
    assert await worker.run_once() == job.run_id
    completed = await state.queue.get_run(worker_scope, job.run_id)
    assert completed.status == RunStatus.SUCCEEDED

    reloaded = StudioWorker(
        state.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig("wrk_provider_timestamp_poster_reload", output_kind="video"),
        video_store=state.store,
        workflow_registry=_Registry(),
        core_store=core_store,
    )
    assert await reloaded.run_once() is None
    reloaded_job = await state.store.get_job(state.scope, job.video_job_id)
    assert reloaded_job.status == "succeeded"
    assert reloaded_job.outputs[0].poster.mode == "timestamp"
    assert reloaded_job.outputs[0].poster.timestamp_ms == 900
    assert reloaded_job.outputs[0].poster.asset_id is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("poster_mode", ["timestamp", "source_asset"])
async def test_local_video_missing_poster_does_not_fake_first_frame_for_other_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, poster_mode: str,
) -> None:
    video_bytes, source_poster = _build_real_cpu_mp4(tmp_path)
    state = fixture(native=True)
    unet_name = "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    state.selector = state.selector.model_copy(
        update={"model_id": comfy_unet_model_id(unet_name), "workflow_version_id": f"wfv_poster_mode_{poster_mode}"}
    )
    state.registry.register(state.selector, workspace_id=state.scope.workspace_id, project_id=state.scope.project_id or "")
    body = copy.deepcopy(state.body)
    body["workflow_selection"] = state.selector.as_selection().model_dump(mode="json")
    body["idempotency_key"] = f"local-video-poster-{poster_mode}-plan"
    body["media_settings"]["poster"] = {
        "enabled": True,
        "mode": poster_mode,
        "timestamp_ms": 0 if poster_mode == "timestamp" else None,
        "asset_id": "ast_poster_source_12345678" if poster_mode == "source_asset" else None,
        "source_checksum": "a" * 64 if poster_mode == "source_asset" else None,
    }
    body["media_settings"].pop("postprocess", None)
    plan = await state.store.create_plan(state.scope, body, idempotency_key=body["idempotency_key"])
    preview = await state.store.preview_plan(state.scope, plan.video_plan_id)
    application = await state.store.apply_preview(
        state.scope,
        preview.video_preview_id,
        idempotency_key=f"local-video-poster-{poster_mode}-apply",
        expected_preview_checksum=preview.preview_checksum,
    )
    job = await state.store.run_application(
        state.scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key=f"local-video-poster-{poster_mode}-run",
    )
    adapter = _NoPosterHistoryAdapter(video_bytes, source_poster, unet_name=unet_name)
    storage = CasStorage(tmp_path / "cas")
    core_store = _GalleryCoreStore(state.queue)
    runtime = VideoPostProcessRuntime(
        ffmpeg=resolve_ffmpeg_path(),
        ffprobe=resolve_ffprobe_path(),
        work_root=tmp_path / "postprocess-work",
    )
    monkeypatch.setattr(
        video_postprocess.VideoPostProcessRuntime,
        "from_environment",
        classmethod(lambda cls, **_kwargs: runtime),
    )
    worker_scope = state.scope.model_copy(update={"role": MembershipRole.WORKER})
    worker = StudioWorker(
        state.queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig(
            f"wrk_local_video_poster_{poster_mode}",
            output_kind="video",
            max_output_bytes=256 * 1024 * 1024,
            video_probe_policy=VideoProbePolicy(require_poster=True),
        ),
        video_store=state.store,
        workflow_registry=_Registry(),
        core_store=core_store,
    )

    async def unexpected_fallback(*_args: Any, **_kwargs: Any):
        raise AssertionError("non-first-frame poster mode must not use first-frame fallback")

    monkeypatch.setattr(worker, "_postprocess_video_with_lease", unexpected_fallback)
    assert await worker.run_once() == job.run_id
    completed = await state.queue.get_run(worker_scope, job.run_id)
    assert completed.status == RunStatus.QUARANTINED
    assert completed.quarantine_reason == "VideoMetadataError"
    assert not any(item.mime_type == "video/mp4" for item in state.queue._assets.values())
