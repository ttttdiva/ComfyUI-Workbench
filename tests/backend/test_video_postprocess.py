from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest
from generation_studio.video_postprocess import (
    VideoPostProcessRuntime,
    VideoPostProcessSettings,
    VideoPostProcessTimeout,
    _run_command,
    parse_ffprobe_metadata,
    postprocess_video,
    resolve_ffmpeg_path,
    resolve_ffprobe_path,
)
from pydantic import ValidationError


def test_video_postprocess_settings_are_off_and_bounded() -> None:
    settings = VideoPostProcessSettings()
    assert settings.frame_interpolation is False
    assert settings.upscale is False
    assert settings.target_fps is None
    assert settings.scale is None

    assert VideoPostProcessSettings(interpolate=True, fps=48, upscale_enabled=True, scale=2).frame_interpolation
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(frame_interpolation=True)
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(upscale=True)
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(target_fps=float("nan"))
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(target_fps=True)
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(target_fps="48")
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(scale=float("inf"))
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(scale=False)
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(scale="2")
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(target_fps=121)
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(scale=4.1)
    with pytest.raises(ValidationError):
        VideoPostProcessSettings(unexpected=True)


def test_parse_ffprobe_metadata_is_pure_and_ignores_attached_picture() -> None:
    payload = {
        "streams": [
            {"codec_type": "video", "width": 1, "height": 1, "duration": "0.1", "avg_frame_rate": "1/1", "disposition": {"attached_pic": 1}},
            {"codec_type": "video", "width": 32, "height": 24, "duration": "0.5", "avg_frame_rate": "8/1"},
            {"codec_type": "audio", "codec_name": "aac"},
        ],
        "format": {"duration": "0.5"},
    }
    metadata = parse_ffprobe_metadata(json.dumps(payload))
    assert metadata.dimensions == (32, 24)
    assert metadata.fps == 8
    assert metadata.duration_ms == 500
    assert metadata.has_audio is True


def _test_runtime() -> tuple[VideoPostProcessRuntime, Path]:
    ffmpeg = resolve_ffmpeg_path()
    ffprobe = resolve_ffprobe_path()
    if not ffmpeg or not ffprobe:
        pytest.skip("FFmpeg/ffprobe未導入")
    root = Path(__file__).resolve().parents[2] / ".runtime" / "73_03_postprocess" / f"test-{uuid4().hex}"
    root.mkdir(parents=True)
    return VideoPostProcessRuntime(ffmpeg=ffmpeg, ffprobe=ffprobe, work_root=root), root


def _make_small_mp4(target: Path, ffmpeg: str) -> bytes:
    subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=32x24:rate=8:duration=2",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=32000:duration=2",
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(target),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )
    return target.read_bytes()


@pytest.mark.asyncio
async def test_postprocess_cpu_ffmpeg_four_on_off_combinations_keep_audio_and_duration() -> None:
    runtime, root = _test_runtime()
    duration_tolerance_seconds = 0.15
    try:
        assert runtime.ffmpeg is not None
        source = root / "source.mp4"
        payload = _make_small_mp4(source, str(runtime.ffmpeg))
        source.unlink()
        input_checksum = hashlib.sha256(payload).hexdigest()
        source_metadata = None
        combinations = (
            ("off_off", VideoPostProcessSettings(), (32, 24), 8, ()),
            ("interpolation_only", VideoPostProcessSettings(frame_interpolation=True, target_fps=16), (32, 24), 16, ("frame_interpolation",)),
            ("upscale_only", VideoPostProcessSettings(upscale=True, scale=2), (64, 48), 8, ("upscale",)),
            ("interpolation_and_upscale", VideoPostProcessSettings(frame_interpolation=True, target_fps=16, upscale=True, scale=2), (64, 48), 16, ("frame_interpolation", "upscale")),
        )
        for name, settings, dimensions, fps, operations in combinations:
            result = await postprocess_video(payload, settings, runtime=runtime)
            source_metadata = source_metadata or result.input_metadata
            assert result.input_checksum == input_checksum, name
            assert result.output_checksum == hashlib.sha256(result.output_bytes).hexdigest(), name
            assert result.input_metadata == source_metadata, name
            assert result.output_metadata.dimensions == dimensions, name
            assert result.output_metadata.fps == pytest.approx(fps, abs=0.1), name
            assert result.output_metadata.has_audio is True, name
            assert abs(result.output_metadata.duration_seconds - source_metadata.duration_seconds) <= duration_tolerance_seconds, name
            assert tuple(item["operation"] for item in result.history) == operations, name
            assert not any(root.iterdir()), name
            if not operations:
                assert result.output_bytes == payload
            else:
                assert result.output_bytes != payload
            if "frame_interpolation" in operations:
                assert result.history[0]["algorithm"] == "ffmpeg_minterpolate"
                assert "minterpolate" in result.history[0]["filter"]
            if "upscale" in operations:
                upscale_entry = result.history[-1]
                assert upscale_entry["algorithm"] == "ffmpeg_scale_lanczos"
                assert "flags=lanczos" in upscale_entry["filter"]
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("interrupt", ["timeout", "cancel"])
async def test_run_command_timeout_and_cancel_stop_only_owned_child(interrupt: str) -> None:
    root = Path(__file__).resolve().parents[2] / ".runtime" / "73_03_postprocess" / f"test-{uuid4().hex}"
    root.mkdir(parents=True)
    try:
        runtime = VideoPostProcessRuntime(work_root=root, timeout_seconds=0.2 if interrupt == "timeout" else 10)
        command = [
            sys.executable,
            "-c",
            "import pathlib,time; pathlib.Path('started').write_text('yes', encoding='utf-8'); time.sleep(2); pathlib.Path('late-marker').write_text('alive', encoding='utf-8')",
        ]
        task = asyncio.create_task(_run_command(command, cwd=root, runtime=runtime, max_stdout_bytes=1024))
        if interrupt == "timeout":
            with pytest.raises(VideoPostProcessTimeout):
                await task
        else:
            for _ in range(20):
                if (root / "started").exists():
                    break
                await asyncio.sleep(0.05)
            assert (root / "started").exists()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        await asyncio.sleep(0.3)
        assert not (root / "late-marker").exists()
        (root / "started").unlink(missing_ok=True)
        assert not any(root.iterdir())
    finally:
        shutil.rmtree(root, ignore_errors=True)


@pytest.mark.asyncio
async def test_postprocess_poster_is_derived_from_processed_dimensions() -> None:
    runtime, root = _test_runtime()
    try:
        assert runtime.ffmpeg is not None
        source = root / "source.mp4"
        payload = _make_small_mp4(source, str(runtime.ffmpeg))
        source.unlink()
        result = await postprocess_video(
            payload,
            VideoPostProcessSettings(upscale=True, scale=2),
            runtime=runtime,
            poster_enabled=True,
        )
        assert result.poster_bytes is not None
        assert result.poster_bytes.startswith(b"\x89PNG\r\n\x1a\n")
        assert result.poster_metadata == {
            "mime_type": "image/png",
            "width": 64,
            "height": 48,
            "checksum": hashlib.sha256(result.poster_bytes).hexdigest(),
            "byte_size": len(result.poster_bytes),
        }
        assert not any(root.iterdir())
    finally:
        shutil.rmtree(root, ignore_errors=True)
