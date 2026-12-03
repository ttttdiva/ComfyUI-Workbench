"""C05 VideoMediaSettings後処理のPlan→Run境界回帰。"""

from __future__ import annotations

import copy

import pytest
from generation_studio import video as video_module
from generation_studio.video import VideoMediaSettings, VideoPostProcessSettings
from pydantic import ValidationError
from tests.backend.test_video_h3_lora import fixture


def postprocess_settings() -> dict[str, object]:
    return {"frame_interpolation": True, "target_fps": 48, "upscale": True, "scale": 2}


def test_postprocess_is_optional_and_legacy_serializer_omits_none() -> None:
    base = VideoMediaSettings(duration_ms=1000, fps=24)
    assert "postprocess" not in base.model_dump(mode="json")
    enabled = VideoMediaSettings(duration_ms=1000, fps=24, postprocess=postprocess_settings())
    assert enabled.model_dump(mode="json")["postprocess"] == postprocess_settings()
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(frame_interpolation=True, target_fps="48")


@pytest.mark.asyncio
async def test_postprocess_survives_plan_preview_apply_run_reload_and_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(video_module, "resolve_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(video_module, "resolve_ffprobe_path", lambda: "ffprobe")
    f = fixture(native=False)
    body = copy.deepcopy(f.body)
    body["media_settings"]["postprocess"] = postprocess_settings()
    plan = await f.store.create_plan(f.scope, body)
    assert plan.media_settings.postprocess is not None
    preview = await f.store.preview_plan(f.scope, plan.video_plan_id)
    assert preview.media_settings.postprocess == plan.media_settings.postprocess
    application = await f.store.apply_preview(
        f.scope,
        preview.video_preview_id,
        idempotency_key="c05-postprocess-apply",
        expected_preview_checksum=preview.preview_checksum,
    )
    assert application.media_settings.postprocess == plan.media_settings.postprocess
    job = await f.store.run_application(
        f.scope,
        application.video_application_id,
        proposal_checksum=application.proposal_checksum,
        idempotency_key="c05-postprocess-run",
    )
    request = f.queue._runs[job.run_id].request_json
    assert request["media_settings"]["postprocess"] == postprocess_settings()
    reloaded = await f.store.get_plan(f.scope, plan.video_plan_id)
    assert reloaded.media_settings.postprocess == plan.media_settings.postprocess


@pytest.mark.asyncio
async def test_enabled_postprocess_rejects_remote_selector_and_missing_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    f = fixture(native=False)
    body = copy.deepcopy(f.body)
    body["media_settings"]["postprocess"] = {"upscale": True, "scale": 2, "frame_interpolation": False, "target_fps": None}
    monkeypatch.setattr(video_module, "resolve_ffmpeg_path", lambda: "ffmpeg")
    monkeypatch.setattr(video_module, "resolve_ffprobe_path", lambda: "ffprobe")
    assert isinstance(f.selector.evidence, dict)
    f.selector.evidence["runtime_kind"] = "remote_api"
    with pytest.raises(video_module.VideoWorkflowUnavailable, match="local"):
        await f.store.create_plan(f.scope, body)

    f = fixture(native=False)
    body = copy.deepcopy(f.body)
    body["media_settings"]["postprocess"] = {"upscale": True, "scale": 2, "frame_interpolation": False, "target_fps": None}
    monkeypatch.setattr(video_module, "resolve_ffmpeg_path", lambda: None)
    with pytest.raises(video_module.VideoWorkflowUnavailable, match="FFmpeg"):
        await f.store.create_plan(f.scope, body)
