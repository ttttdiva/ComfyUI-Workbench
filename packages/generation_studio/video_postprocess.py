"""生成済み動画のCPUベース後処理を行う小さな境界。

このモジュールは、生成器・Run/Queue・DB・GPUを所有しません。呼び出し元が
所有する動画bytesを一時ファイルへ置き、サーバー設定で解決したFFmpegと
ffprobeを固定引数で実行するだけです。

* フレーム補間はFFmpeg ``minterpolate``、upscaleはFFmpeg ``scale`` の
  ``flags=lanczos`` を使う。いずれもモデル推論やAI upscaleではない。
* 二つの操作は独立したON/OFFで、設定既定値は両方OFF（互換維持の暫定値）。
* 入力・出力ともffprobeでduration/fps/dimensionsを実測し、checksumと
  実行した処理履歴を結果へ返す。
* 子processはshellを介さず、timeout/cancel時はこの呼出しが起動した
  process/groupだけを終了する。

Browser/APIの値から実行ファイル、cwd、FFmpeg filter、環境変数を選ばせる
契約ではありません。``VideoPostProcessRuntime`` はworker側のserver設定を
組み立てるための型であり、request向け設定は ``VideoPostProcessSettings``
だけです。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    field_validator,
    model_validator,
)


class VideoPostProcessError(ValueError):
    """動画後処理の検証・実行に失敗した。"""


class VideoPostProcessUnavailable(VideoPostProcessError):
    """server-owned FFmpeg/ffprobeが利用できない。"""


class VideoPostProcessTimeout(VideoPostProcessError):
    """FFmpeg/ffprobeがserver設定のtimeoutを超えた。"""


class VideoPostProcessSettings(BaseModel):
    """ブラウザから保存可能な、後処理の意図だけを表す設定。

    ``target_fps`` と ``scale`` には有限値・上限を設ける。設定に実行ファイル
    やpath、任意のFFmpeg filterを含めないため、extraは拒否する。既定値は
    両操作OFFで、既存の生成動画bytesをそのまま返す。

    ``fps``/``interpolate``/``upscale_enabled`` は保存済みの軽い命名差を読む
    ための入力aliasであり、出力時の正本名は ``target_fps`` などのfield名。
    """

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        allow_inf_nan=False,
        populate_by_name=True,
    )

    frame_interpolation: StrictBool = Field(
        default=False,
        validation_alias=AliasChoices("frame_interpolation", "interpolate", "interpolate_frames"),
    )
    target_fps: StrictFloat | None = Field(
        default=None,
        gt=0,
        le=120,
        allow_inf_nan=False,
        validation_alias=AliasChoices("target_fps", "fps", "bounded_fps", "interpolation_fps"),
    )
    upscale: StrictBool = Field(
        default=False,
        validation_alias=AliasChoices("upscale", "upscale_enabled"),
    )
    scale: StrictFloat | None = Field(
        default=None,
        gt=1,
        le=4,
        allow_inf_nan=False,
        validation_alias=AliasChoices("scale", "upscale_scale"),
    )

    @field_validator("target_fps", "scale")
    @classmethod
    def finite_numeric_values(cls, value: StrictFloat | None) -> StrictFloat | None:
        if value is not None and not math.isfinite(value):
            raise ValueError("video postprocess numeric values must be finite")
        return value

    @model_validator(mode="after")
    def require_enabled_parameters(self) -> VideoPostProcessSettings:
        if self.frame_interpolation and self.target_fps is None:
            raise ValueError("target_fps is required when frame interpolation is enabled")
        if self.upscale and self.scale is None:
            raise ValueError("scale is required when upscale is enabled")
        return self

    @property
    def interpolation_enabled(self) -> bool:
        """互換性のための読み取り専用alias。"""

        return self.frame_interpolation

    @property
    def fps(self) -> float | None:
        """互換性のための読み取り専用alias。"""

        return self.target_fps

    @property
    def upscale_enabled(self) -> bool:
        """互換性のための読み取り専用alias。"""

        return self.upscale


class VideoProbeMetadata(BaseModel):
    """ffprobeが実測した動画streamの最小metadata。"""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    duration_seconds: float = Field(gt=0, allow_inf_nan=False)
    frame_rate: float = Field(gt=0, le=120, allow_inf_nan=False)
    width: int = Field(gt=0, le=16384)
    height: int = Field(gt=0, le=16384)
    has_audio: bool

    @property
    def fps(self) -> float:
        """``frame_rate``の短い読み取り専用alias。"""

        return self.frame_rate

    @property
    def duration_ms(self) -> int:
        return round(self.duration_seconds * 1000)

    @property
    def dimensions(self) -> tuple[int, int]:
        return (self.width, self.height)


class VideoPostProcessResult(BaseModel):
    """後処理結果と、入力/出力を照合できる実測値。"""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    output_bytes: bytes
    input_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    output_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    input_metadata: VideoProbeMetadata
    output_metadata: VideoProbeMetadata
    processing_history: tuple[dict[str, Any], ...] = ()
    poster_bytes: bytes | None = None
    poster_metadata: dict[str, Any] | None = None

    @property
    def input_sha256(self) -> str:
        return self.input_checksum

    @property
    def output_sha256(self) -> str:
        return self.output_checksum

    @property
    def history(self) -> tuple[dict[str, Any], ...]:
        """処理した操作だけを順序どおり返す。disabled操作は記録しない。"""

        return self.processing_history

    @property
    def video_bytes(self) -> bytes:
        return self.output_bytes


@dataclass(frozen=True, slots=True)
class VideoPostProcessRuntime:
    """workerが用意するserver-owned実行設定。

    ``ffmpeg``/``ffprobe``はrequestから受け取らず、環境設定またはPATHから
    worker起動時に解決する。``work_root``は動画bytesを置く一時dirの親で、
    通常はrepo内の``.runtime/73_03_postprocess``を使う。
    """

    ffmpeg: str | Path | None = None
    ffprobe: str | Path | None = None
    work_root: Path | None = None
    timeout_seconds: float = 120.0
    max_input_bytes: int = 256 * 1024 * 1024
    max_output_bytes: int = 256 * 1024 * 1024
    max_probe_output_bytes: int = 4 * 1024 * 1024

    @classmethod
    def from_environment(
        cls,
        *,
        environ: Mapping[str, str] | None = None,
        work_root: str | Path | None = None,
    ) -> VideoPostProcessRuntime:
        """READMEで定めたserver設定だけからruntimeを作る。"""

        values = os.environ if environ is None else environ
        return cls(
            ffmpeg=resolve_ffmpeg_path(values),
            ffprobe=resolve_ffprobe_path(values),
            work_root=Path(work_root).resolve() if work_root is not None else None,
        )

    def validate(self) -> None:
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 600:
            raise ValueError("video postprocess timeout must be between 0 and 600 seconds")
        if type(self.max_input_bytes) is not int or not 1 <= self.max_input_bytes <= 2 * 1024**30:
            raise ValueError("video postprocess input cap is invalid")
        if type(self.max_output_bytes) is not int or not 1 <= self.max_output_bytes <= 2 * 1024**30:
            raise ValueError("video postprocess output cap is invalid")
        if type(self.max_probe_output_bytes) is not int or not 1 <= self.max_probe_output_bytes <= 32 * 1024**2:
            raise ValueError("video postprocess probe cap is invalid")


def _resolve_server_executable(
    configured: str | None,
    *,
    env_name: str,
    environ: Mapping[str, str],
) -> str | None:
    raw = configured or str(environ.get(env_name, "")).strip()
    if raw:
        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            resolved = shutil.which(raw)
            candidate = Path(resolved) if resolved else candidate
        try:
            candidate = candidate.resolve(strict=False)
        except OSError:
            return None
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        return None
    resolved = shutil.which(env_name.removeprefix("GENERATION_STUDIO_").lower())
    return str(Path(resolved).resolve()) if resolved else None


def resolve_ffmpeg_path(environ: Mapping[str, str] | None = None) -> str | None:
    """server-owned FFmpegの解決結果を返す。requestの値は参照しない。"""

    values = os.environ if environ is None else environ
    return _resolve_server_executable(None, env_name="GENERATION_STUDIO_FFMPEG", environ=values)


def resolve_ffprobe_path(environ: Mapping[str, str] | None = None) -> str | None:
    """server-owned ffprobeの解決結果を返す。requestの値は参照しない。"""

    values = os.environ if environ is None else environ
    return _resolve_server_executable(None, env_name="GENERATION_STUDIO_FFPROBE", environ=values)


def _configured_executable(value: str | Path | None, fallback: str | None, label: str) -> str:
    selected = value if value is not None else fallback
    if selected is None:
        raise VideoPostProcessUnavailable(f"{label} is unavailable")
    path = Path(str(selected)).expanduser()
    if not path.is_absolute():
        found = shutil.which(str(path))
        if found:
            path = Path(found)
    try:
        path = path.resolve(strict=False)
    except OSError as exc:
        raise VideoPostProcessUnavailable(f"{label} is unavailable") from exc
    if not path.is_file() or not os.access(path, os.X_OK):
        raise VideoPostProcessUnavailable(f"{label} is unavailable")
    return str(path)


def _default_work_root() -> Path:
    # source checkout: repo/packages/generation_studio/video_postprocess.py
    return Path(__file__).resolve().parents[2] / ".runtime" / "73_03_postprocess"


def _safe_child_environment() -> dict[str, str]:
    """FFmpegへPATH/DLLに必要な値だけを渡し、provider secretを渡さない。"""

    allowed = {
        "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC",
        "TEMP", "TMP", "USERPROFILE", "HOME", "PROGRAMFILES", "PROGRAMFILES(X86)",
        "PROGRAMW6432", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH",
    }
    return {key: value for key, value in os.environ.items() if key.upper() in allowed}


def _fraction(value: Any) -> float | None:
    if isinstance(value, str) and "/" in value:
        left, right = value.split("/", 1)
        try:
            numerator = float(left)
            denominator = float(right)
        except (TypeError, ValueError):
            return None
        if denominator == 0:
            return None
        value = numerator / denominator
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) and parsed > 0 else None


def parse_ffprobe_metadata(payload: Mapping[str, Any] | str | bytes) -> VideoProbeMetadata:
    """ffprobe JSONを検証済みの純関数metadataへ変換する。"""

    if isinstance(payload, (str, bytes)):
        try:
            parsed = json.loads(payload)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise VideoPostProcessError("ffprobe returned invalid JSON") from exc
    else:
        parsed = payload
    if not isinstance(parsed, Mapping):
        raise VideoPostProcessError("ffprobe metadata is not an object")
    streams = parsed.get("streams")
    if not isinstance(streams, list):
        raise VideoPostProcessError("ffprobe returned no streams")
    video_stream = next(
        (
            stream
            for stream in streams
            if isinstance(stream, Mapping)
            and stream.get("codec_type") == "video"
            and not bool(
                (stream.get("disposition") or {}).get("attached_pic")
                if isinstance(stream.get("disposition") or {}, Mapping)
                else False
            )
        ),
        None,
    )
    if not isinstance(video_stream, Mapping):
        raise VideoPostProcessError("ffprobe returned no video stream")
    format_value = parsed.get("format")
    format_row: Mapping[str, Any] = format_value if isinstance(format_value, Mapping) else {}
    duration = _fraction(video_stream.get("duration")) or _fraction(format_row.get("duration"))
    fps = _fraction(video_stream.get("avg_frame_rate")) or _fraction(video_stream.get("r_frame_rate"))
    width = video_stream.get("width")
    height = video_stream.get("height")
    if duration is None or fps is None or type(width) is not int or type(height) is not int:
        raise VideoPostProcessError("ffprobe video duration, fps, or dimensions are missing")
    if not 0 < duration <= 24 * 60 * 60 or not 0 < fps <= 120:
        raise VideoPostProcessError("ffprobe video metadata is outside the safe bounds")
    if not 0 < width <= 16384 or not 0 < height <= 16384:
        raise VideoPostProcessError("ffprobe video dimensions are outside the safe bounds")
    has_audio = any(
        isinstance(stream, Mapping) and stream.get("codec_type") == "audio"
        for stream in streams
    )
    return VideoProbeMetadata(
        duration_seconds=duration,
        frame_rate=fps,
        width=width,
        height=height,
        has_audio=has_audio,
    )


async def _stop_child(process: asyncio.subprocess.Process) -> None:
    """この呼出しが起動した子processだけを停止する。"""

    pid = process.pid
    process_group: int | None = None
    if isinstance(pid, int) and pid > 0 and sys.platform != "win32":
        try:
            process_group = os.getpgid(pid)
        except (OSError, ProcessLookupError):
            process_group = None

    if isinstance(pid, int) and pid > 0 and sys.platform == "win32":
        # FFmpegが自分の子を作った場合だけ、自分のPIDを根にしたtreeを終了する。
        killer: asyncio.subprocess.Process | None = None
        try:
            killer = await asyncio.create_subprocess_exec(
                "taskkill.exe", "/PID", str(pid), "/T", "/F",
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (TimeoutError, OSError, ProcessLookupError):
            killer = None
        # Stop the direct child immediately; taskkill is still awaited below
        # so descendants of this PID receive the same cleanup without making
        # the timeout path wait for taskkill before touching the owner process.
        try:
            if process.returncode is None:
                process.kill()
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except (TimeoutError, OSError, ProcessLookupError):
            pass
        if killer is not None:
            try:
                await asyncio.wait_for(killer.wait(), timeout=2.0)
            except (TimeoutError, OSError, ProcessLookupError):
                pass
    elif process_group is not None and sys.platform != "win32":
        try:
            os.killpg(process_group, signal.SIGTERM)
        except (OSError, ProcessLookupError):
            pass

    try:
        if process.returncode is None:
            process.terminate()
        await asyncio.wait_for(process.wait(), timeout=2.0)
        return
    except (TimeoutError, OSError, ProcessLookupError):
        pass

    try:
        if process.returncode is None:
            process.kill()
        if process_group is not None and sys.platform != "win32":
            try:
                os.killpg(process_group, signal.SIGKILL)
            except (OSError, ProcessLookupError):
                pass
        await asyncio.wait_for(process.wait(), timeout=2.0)
    except (TimeoutError, OSError, ProcessLookupError):
        pass


async def _run_command(
    command: list[str],
    *,
    cwd: Path,
    runtime: VideoPostProcessRuntime,
    max_stdout_bytes: int,
) -> bytes:
    """固定argvの外部実行。shell=False相当のexecのみを使う。"""

    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=str(cwd),
        env=_safe_child_environment(),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        # stderrを蓄積すると、壊れた入力や未知のbinaryが大量出力した
        # 場合にworker側のmemory capを迂回する。診断本文は結果契約に含めない。
        stderr=asyncio.subprocess.DEVNULL,
        **(
            {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
            if os.name == "nt"
            else {"start_new_session": True}
        ),
    )
    stdout_stream = process.stdout
    if stdout_stream is None:
        await asyncio.shield(_stop_child(process))
        raise VideoPostProcessError("video postprocess command has no stdout stream")

    async def read_bounded() -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await stdout_stream.read(min(64 * 1024, max_stdout_bytes - total + 1))
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > max_stdout_bytes:
                raise VideoPostProcessError("video postprocess command output exceeded the cap")
            chunks.append(chunk)

    stdout_task = asyncio.create_task(read_bounded())
    wait_task = asyncio.create_task(process.wait())
    try:
        stdout, returncode = await asyncio.wait_for(
            asyncio.gather(stdout_task, wait_task),
            timeout=runtime.timeout_seconds,
        )
    except TimeoutError as exc:
        await asyncio.shield(_stop_child(process))
        raise VideoPostProcessTimeout("video postprocess command timed out") from exc
    except asyncio.CancelledError:
        await asyncio.shield(_stop_child(process))
        raise
    except VideoPostProcessError:
        await asyncio.shield(_stop_child(process))
        raise
    except Exception:
        await asyncio.shield(_stop_child(process))
        raise
    finally:
        for task in (stdout_task, wait_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(stdout_task, wait_task, return_exceptions=True)
    if returncode != 0:
        raise VideoPostProcessError("video postprocess command failed")
    return stdout


async def _probe_file(
    path: Path,
    executable: str,
    *,
    cwd: Path,
    runtime: VideoPostProcessRuntime,
) -> VideoProbeMetadata:
    raw = await _run_command(
        [executable, "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        cwd=cwd,
        runtime=runtime,
        max_stdout_bytes=runtime.max_probe_output_bytes,
    )
    return parse_ffprobe_metadata(raw)


def _ffmpeg_filters(
    settings: VideoPostProcessSettings,
    *,
    duration_seconds: float | None = None,
) -> tuple[str, ...]:
    filters: list[str] = []
    if settings.frame_interpolation:
        assert settings.target_fps is not None
        if duration_seconds is None:
            raise ValueError("input duration is required for frame interpolation")
        # minterpolate can lose the first/last source interval.  Clone-pad both
        # ends, then trim to the measured source duration so the derived video
        # keeps the same visible duration while using only the source frames.
        filters.append(
            "tpad=start_mode=clone:start_duration=1:stop_mode=clone:stop_duration=1,"
            f"minterpolate=fps={settings.target_fps:.15g},"
            f"trim=duration={duration_seconds:.9f},setpts=PTS-STARTPTS"
        )
    if settings.upscale:
        assert settings.scale is not None
        scale = f"{settings.scale:.15g}"
        # yuv420p/libx264では奇数寸法を避ける。整数scaleでは通常のiw*scale
        # と同じ結果になるが、奇数入力でも出力が有効な偶数になる。
        filters.append(f"scale=ceil(iw*{scale}/2)*2:ceil(ih*{scale}/2)*2:flags=lanczos")
    return tuple(filters)


def _scaled_dimension(value: int, scale: float) -> int:
    """FFmpeg scale式と同じ偶数丸めを先に計算する。"""

    return math.ceil(value * scale / 2) * 2


def _processing_history(
    settings: VideoPostProcessSettings,
    input_metadata: VideoProbeMetadata,
    output_metadata: VideoProbeMetadata,
    filters: tuple[str, ...],
) -> tuple[dict[str, Any], ...]:
    history: list[dict[str, Any]] = []
    index = 0
    if settings.frame_interpolation:
        assert settings.target_fps is not None
        history.append(
            {
                "step": index,
                "operation": "frame_interpolation",
                "algorithm": "ffmpeg_minterpolate",
                "target_fps": settings.target_fps,
                "input_fps": input_metadata.frame_rate,
                "output_fps": output_metadata.frame_rate,
                "filter": filters[index],
            }
        )
        index += 1
    if settings.upscale:
        assert settings.scale is not None
        history.append(
            {
                "step": index,
                "operation": "upscale",
                "algorithm": "ffmpeg_scale_lanczos",
                "scale": settings.scale,
                "input_dimensions": [input_metadata.width, input_metadata.height],
                "output_dimensions": [output_metadata.width, output_metadata.height],
                "filter": filters[index],
            }
        )
    return tuple(history)


async def postprocess_video(
    video_bytes: bytes | bytearray | memoryview,
    settings: VideoPostProcessSettings | Mapping[str, Any] | None = None,
    *,
    runtime: VideoPostProcessRuntime | None = None,
    poster_enabled: bool = False,
) -> VideoPostProcessResult:
    """生成済みvideo bytesへ任意のFFmpeg後処理を適用する。

    ``settings``を省略または全OFFにすると、動画bytesは一切変えずに入力を
    ffprobe測定し、空の処理履歴を返す。実行ファイルはruntime/server設定
    からのみ解決し、request由来のpath・shell・filterは受け付けない。
    ``poster_enabled``を明示した場合だけ、処理済みtargetからPNG posterを
    派生し、bytesと寸法/checksum metadataを返す。poster pathは返さない。
    """

    if not isinstance(video_bytes, (bytes, bytearray, memoryview)):
        raise TypeError("video_bytes must be bytes-like")
    payload = bytes(video_bytes)
    if not payload:
        raise VideoPostProcessError("video bytes are empty")
    config = settings if isinstance(settings, VideoPostProcessSettings) else VideoPostProcessSettings.model_validate(settings or {})
    selected_runtime = runtime or VideoPostProcessRuntime.from_environment()
    selected_runtime.validate()
    if len(payload) > selected_runtime.max_input_bytes:
        raise VideoPostProcessError("video input exceeds the configured byte cap")

    ffprobe = _configured_executable(
        selected_runtime.ffprobe,
        resolve_ffprobe_path(),
        "ffprobe",
    )
    if type(poster_enabled) is not bool:
        raise TypeError("poster_enabled must be a bool")
    ffmpeg: str | None = None
    if config.frame_interpolation or config.upscale or poster_enabled:
        ffmpeg = _configured_executable(
            selected_runtime.ffmpeg,
            resolve_ffmpeg_path(),
            "ffmpeg",
        )

    root = (selected_runtime.work_root or _default_work_root()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    input_checksum = hashlib.sha256(payload).hexdigest()
    with tempfile.TemporaryDirectory(prefix="postprocess-", dir=root) as temporary:
        directory = Path(temporary)
        source = directory / "input.mp4"
        target = directory / "output.mp4"
        await asyncio.to_thread(source.write_bytes, payload)
        input_metadata = await _probe_file(source, ffprobe, cwd=directory, runtime=selected_runtime)
        filters = _ffmpeg_filters(config, duration_seconds=input_metadata.duration_seconds)

        if filters:
            assert ffmpeg is not None
            if config.upscale:
                assert config.scale is not None
                target_width = _scaled_dimension(input_metadata.width, config.scale)
                target_height = _scaled_dimension(input_metadata.height, config.scale)
                if target_width > 16384 or target_height > 16384:
                    raise VideoPostProcessError("upscaled video dimensions exceed the safe bounds")
            command = [
                ffmpeg,
                "-nostdin",
                "-hide_banner",
                "-v",
                "error",
                "-xerror",
                "-y",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-vf",
                ",".join(filters),
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                # Audioは再encodeせず、入力streamを保持する。
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(target),
            ]
            await _run_command(
                command,
                cwd=directory,
                runtime=selected_runtime,
                max_stdout_bytes=1,
            )
            try:
                output_size = target.stat().st_size
            except OSError as exc:
                raise VideoPostProcessError("FFmpeg did not produce an output video") from exc
            if output_size <= 0 or output_size > selected_runtime.max_output_bytes:
                raise VideoPostProcessError("video output exceeds the configured byte cap")
            output_bytes = await asyncio.to_thread(target.read_bytes)
            output_metadata = await _probe_file(target, ffprobe, cwd=directory, runtime=selected_runtime)
            if output_metadata.has_audio != input_metadata.has_audio:
                raise VideoPostProcessError("FFmpeg did not preserve the input audio stream state")
        else:
            # 既存出力保持の暫定default。ffprobe実測だけを行い、別bytesを生成しない。
            output_bytes = payload
            output_metadata = input_metadata

        output_checksum = hashlib.sha256(output_bytes).hexdigest()
        history = _processing_history(config, input_metadata, output_metadata, filters)
        poster_bytes: bytes | None = None
        poster_metadata: dict[str, Any] | None = None
        if poster_enabled:
            assert ffmpeg is not None
            poster_source = target if filters else source
            poster_path = directory / "poster.png"
            await _run_command(
                [
                    ffmpeg,
                    "-nostdin",
                    "-hide_banner",
                    "-v",
                    "error",
                    "-xerror",
                    "-y",
                    "-i",
                    str(poster_source),
                    "-map",
                    "0:v:0",
                    "-frames:v",
                    "1",
                    "-an",
                    "-sn",
                    "-dn",
                    "-f",
                    "image2",
                    "-c:v",
                    "png",
                    str(poster_path),
                ],
                cwd=directory,
                runtime=selected_runtime,
                max_stdout_bytes=1,
            )
            try:
                poster_size = poster_path.stat().st_size
            except OSError as exc:
                raise VideoPostProcessError("FFmpeg did not produce a poster") from exc
            if poster_size <= 0 or poster_size > selected_runtime.max_output_bytes:
                raise VideoPostProcessError("video poster exceeds the configured byte cap")
            poster_bytes = await asyncio.to_thread(poster_path.read_bytes)
            poster_metadata = {
                "mime_type": "image/png",
                "width": output_metadata.width,
                "height": output_metadata.height,
                "checksum": hashlib.sha256(poster_bytes).hexdigest(),
                "byte_size": len(poster_bytes),
            }
        return VideoPostProcessResult(
            output_bytes=output_bytes,
            input_checksum=input_checksum,
            output_checksum=output_checksum,
            input_metadata=input_metadata,
            output_metadata=output_metadata,
            processing_history=history,
            poster_bytes=poster_bytes,
            poster_metadata=poster_metadata,
        )


async def process_video(
    video_bytes: bytes | bytearray | memoryview,
    settings: VideoPostProcessSettings | Mapping[str, Any] | None = None,
    *,
    runtime: VideoPostProcessRuntime | None = None,
) -> VideoPostProcessResult:
    """``postprocess_video``の短いintegration seam alias。"""

    return await postprocess_video(video_bytes, settings, runtime=runtime)


__all__ = [
    "VideoPostProcessError",
    "VideoPostProcessResult",
    "VideoPostProcessRuntime",
    "VideoPostProcessSettings",
    "VideoPostProcessTimeout",
    "VideoPostProcessUnavailable",
    "VideoProbeMetadata",
    "parse_ffprobe_metadata",
    "postprocess_video",
    "process_video",
    "resolve_ffmpeg_path",
    "resolve_ffprobe_path",
]
