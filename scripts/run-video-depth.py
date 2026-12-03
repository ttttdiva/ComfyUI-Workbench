"""73管理の隔離Video Depth Anything Small runner。自動download/fallbackは行わない。"""
from __future__ import annotations

import argparse
import importlib.abc
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import traceback
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

# package __init__はAPI依存をimportするため、-S中はstdlib moduleをfileから直接読み込む。
REPO_ROOT = Path(__file__).resolve().parents[1]
_DEPTH_MODULE_NAME = "packages.generation_studio.video_depth"
_depth_module = sys.modules.get(_DEPTH_MODULE_NAME)
if _depth_module is None:
    _depth_spec = importlib.util.spec_from_file_location(
        _DEPTH_MODULE_NAME, REPO_ROOT / "packages" / "generation_studio" / "video_depth.py")
    _depth_module = importlib.util.module_from_spec(_depth_spec)
    sys.modules[_DEPTH_MODULE_NAME] = _depth_module  # dataclassのmodule lookupに必要。
    _depth_spec.loader.exec_module(_depth_module)
RUNNER_SCHEMA = _depth_module.RUNNER_SCHEMA
VDA_WEIGHTS_SHA256 = _depth_module.VDA_WEIGHTS_SHA256
DepthRunnerConfig = _depth_module.DepthRunnerConfig
DepthSettings = _depth_module.DepthSettings
VideoDepthError = _depth_module.VideoDepthError
_run_process = _depth_module._run_process
decode_video = _depth_module.decode_video
hash_file = _depth_module.hash_file
normalize_depths = _depth_module.normalize_depths
probe_video = _depth_module.probe_video
source_identity = _depth_module.source_identity
reference_fit_plan = _depth_module.reference_fit_plan
write_reference_grayscale = _depth_module.write_reference_grayscale
resolve_frame_sync_mode = _depth_module.resolve_frame_sync_mode
frame_sync_args = _depth_module.frame_sync_args



@contextmanager
def _gpu_lock(root: Path):
    """専用runner同士の競合をOS lockで防ぐ。終了/強制取消時にもOSが解放する。"""
    lock = (root / ".gpu-lock").open("a+b")
    acquired = False
    try:
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except OSError as exc:
            raise VideoDepthError("gpu_busy", "別のDepth runnerがGPU処理中です。") from exc
        yield
    finally:
        if acquired:
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()


class _NoCpuXformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname == "xformers" or fullname.startswith("xformers."):
            raise ImportError("CPU runnerではupstreamのtorch attention fallbackを利用します。")
        return None


def _cuda_available(torch: Any, minimum_mb: int) -> None:
    if not torch.cuda.is_available():
        raise VideoDepthError("cuda_unavailable", "CUDAを利用できません。")
    executable = shutil.which("nvidia-smi")
    if not executable:
        raise VideoDepthError("gpu_probe_unavailable", "GPU使用状況を確認できません。")
    try:
        process = subprocess.run([executable, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10, check=True)
        rows = [row.strip() for row in process.stdout.splitlines() if row.strip()]
        if any(not row.isdigit() for row in rows):
            raise VideoDepthError("gpu_probe_unavailable", "GPU使用状況を確認できません。")
        if any(int(row) != os.getpid() for row in rows):
            raise VideoDepthError("gpu_busy", "他のGPU processが動作中です。")
        free, _total = torch.cuda.mem_get_info()
        if free < minimum_mb * 1024 ** 2:
            raise VideoDepthError("gpu_memory_low", "GPU空きmemoryが不足しています。")
    except (OSError, subprocess.SubprocessError) as exc:
        raise VideoDepthError("gpu_probe_unavailable", "GPU使用状況を確認できません。") from exc


def _runtime_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for name in ("torch", "torchvision", "numpy", "opencv-python", "einops", "easydict", "xformers", "tqdm"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not_installed"
    return versions


def encode_grayscale(depth_raw: Path, output_path: Path, media: dict[str, Any],
                     config: DepthRunnerConfig, work_dir: Path) -> None:
    fps = str(media["fps_numerator"]) + "/" + str(media["fps_denominator"])
    sync_args = frame_sync_args(resolve_frame_sync_mode(config))
    _run_process([str(config.ffmpeg), "-v", "error", "-xerror", "-nostdin",
                      "-filter_threads", str(config.cpu_threads), "-f", "rawvideo",
                      "-pix_fmt", "gray", "-video_size", f'{media["width"]}x{media["height"]}',
                      "-framerate", fps, "-i", str(depth_raw), "-map", "0:v:0", "-an",
                      "-c:v", "libx264", "-threads", str(config.cpu_threads), "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                      *sync_args, "-map_metadata", "-1", "-movflags", "+faststart",
                      "-y", str(output_path)], work_dir=work_dir, timeout=min(config.timeout_seconds, 300))


def execute(request: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    if request.get("schema") != RUNNER_SCHEMA:
        raise VideoDepthError("invalid_request", "runner要求schemaが無効です。")
    if not (work_dir / ".depth-owned").is_file() or not work_dir.is_relative_to(REPO_ROOT / ".runtime"):
        raise VideoDepthError("unsafe_work_dir", "runnerの一時領域が無効です。")
    output_path = Path(request["output_path"]).resolve()
    if output_path.parent != work_dir or output_path.name != "depth.mp4" or output_path.exists():
        raise VideoDepthError("unsafe_output", "出力先が所有領域外または既存です。")
    source_path = Path(request["source_path"]).resolve()
    weights = Path(request["weights"]).resolve()
    source_root = Path(request["source_root"]).resolve()
    if hash_file(weights) != VDA_WEIGHTS_SHA256 or hash_file(source_path) != request["source_checksum"]:
        raise VideoDepthError("checksum_mismatch", "入力checksumが一致しません。")
    if source_identity(source_root) != request["identity"]:
        raise VideoDepthError("source_changed", "sourceの内容が処理開始時と一致しません。")
    if _runtime_versions() != request["expected_runtime"]:
        raise VideoDepthError("runtime_changed", "専用Python依存関係が処理開始時と一致しません。")
    settings = DepthSettings.from_mapping(request["settings"])
    config = DepthRunnerConfig(
        repo_root=REPO_ROOT, python=Path(sys.executable), source=source_root, weights=weights,
        ffmpeg=request["ffmpeg"], ffprobe=request["ffprobe"], device=request["device"],
        timeout_seconds=request["timeout_seconds"], cpu_threads=request.get("cpu_threads", 4), minimum_free_gpu_mb=request["minimum_free_gpu_mb"],
        max_frames=request["max_frames"], max_decoded_bytes=request["max_decoded_bytes"],
        frame_sync_mode=request.get("frame_sync_mode"),
    )
    config.validate()
    if config.device == "cpu":
        # upstreamはxformers無しの通常attentionを正式に持つ。外部sourceは変更しない。
        sys.meta_path.insert(0, _NoCpuXformers())
    try:
        import numpy as np
        import torch
        sys.path.insert(0, str(source_root))
        from video_depth_anything.video_depth import VideoDepthAnything
    except (ImportError, OSError, RuntimeError) as exc:
        raise VideoDepthError("dependencies_missing", "専用Pythonの推論依存関係を確認してください。",
                              private_diagnostic={"exception_type": type(exc).__name__,
                                                  "traceback_tail": traceback.format_exc(limit=12)[-8192:]}) from exc
    if config.device == "cuda":
        _cuda_available(torch, config.minimum_free_gpu_mb)
    else:
        torch.set_num_threads(max(1, min(config.cpu_threads, os.cpu_count() or 1)))
        torch.set_num_interop_threads(1)
        import cv2
        cv2.setNumThreads(config.cpu_threads)
    media = probe_video(source_path, config, work_dir)
    ratio = max(media["height"], media["width"]) / min(media["height"], media["width"])
    effective_input_size = round(int(settings.input_size * 1.777 / ratio) / 14) * 14 if ratio > 1.78 else settings.input_size
    if effective_input_size < 14:
        raise VideoDepthError("unsupported_geometry", "極端なaspect比はモデルで処理できません。")
    fit = reference_fit_plan(media["width"], media["height"], settings.reference_fit)
    reference_media = {**media, "width": fit["width"], "height": fit["height"]}
    raw = work_dir / "input.rgb"
    depth_raw = work_dir / "depth.gray"
    decode_video(source_path, raw, media, config, work_dir)
    frames = np.memmap(raw, dtype=np.uint8, mode="r", shape=(media["frame_count"], media["height"], media["width"], 3))
    fp32 = settings.fp32 or config.device == "cpu"
    try:
        model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384], metric=False)
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
        model = model.to(config.device).eval()
        with torch.inference_mode():
            depths, returned_fps = model.infer_video_depth(
                frames, media["frame_rate"], input_size=settings.input_size,
                device=config.device, fp32=fp32,
            )
        if tuple(depths.shape) != (media["frame_count"], media["height"], media["width"]):
            raise VideoDepthError("inference_shape_mismatch", "Depth frame数・寸法が元動画と一致しません。")
        if returned_fps != media["frame_rate"]:
            raise VideoDepthError("inference_timing_mismatch", "推論がfpsを変更しました。")
        gray, normalization = normalize_depths(depths, invert=settings.invert)
        write_reference_grayscale(gray, depth_raw, fit, invert=settings.invert)
        del gray, depths, model
    finally:
        del frames
        raw.unlink(missing_ok=True)
    try:
        encode_grayscale(depth_raw, output_path, reference_media, config, work_dir)
    finally:
        depth_raw.unlink(missing_ok=True)
    actual = probe_video(output_path, config, work_dir)
    if any(actual[key] != reference_media[key] for key in ("width", "height", "frame_count", "fps_numerator", "fps_denominator")) or actual["has_audio"]:
        raise VideoDepthError("output_timing_mismatch", "出力の時間対応を確認できません。")
    if hash_file(source_path) != request["source_checksum"]:
        raise VideoDepthError("source_changed", "元動画が処理中に変更されました。")
    return {
        "schema": RUNNER_SCHEMA, "status": "completed", "inference_completed": True,
        "inference_backend": "video_depth_anything_temporal", "source_checksum": request["source_checksum"],
        "cache_key": request["cache_key"], "output_checksum": hash_file(output_path),
        "source_media": media, "output_media": actual, "normalization": normalization,
        "runtime": {**_runtime_versions(), "device": config.device, "effective_fp32": fp32,
                    "cpu_xformers_disabled": config.device == "cpu",
                    "cpu_thread_limit": config.cpu_threads, "torch_intraop_threads": torch.get_num_threads(),
                    "torch_interop_threads": torch.get_num_interop_threads(),
                    "frame_sync_mode": config.frame_sync_mode or resolve_frame_sync_mode(config)},
        "preprocessing": {"decode": "ffmpeg_rgb24", "rotation_baked_degrees": media["rotation_degrees"],
                          "timestamp_origin": "source_first_frame_to_zero", "fps_conversion": "none",
                          "geometry_conversion": "rotation_then_explicit_reference_fit",
                          "output_size": "reference_fit_plan", "reference_fit": fit,
                          "model_resize": "upstream_aspect_preserving_lower_bound_multiple_14",
                          "model_effective_input_size": effective_input_size,
                          "model_window_frames": 32, "model_overlap_frames": 10,
                          "model_padding": "upstream_internal_only_trimmed_to_original_frame_count",
                          "encode": "h264_crf18_yuv420p_grayscale_no_audio"},
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--parent-watchdog", action="store_true")
    args = parser.parse_args()
    request_path = args.request.resolve()
    work_dir = request_path.parent
    # 子ffmpegは外側runnerの所有process groupへ残し、親取消時に同時停止できるようにする。
    os.environ["GENERATION_STUDIO_VIDEO_DEPTH_CHILD"] = "1"
    result_path = work_dir / "result.json"
    owner_guard = None
    try:
        if request_path.name != "request.json" or not work_dir.is_relative_to(REPO_ROOT / ".runtime"):
            return 2
        if not args.parent_watchdog:
            raise VideoDepthError("process_ownership_unavailable", "Depthは所有保護付きworkerから起動してください。")
        owner_guard = _depth_module.activate_parent_ownership()
        # -Sで保留したvenv/.pthの初期化も、所有保護が成立した後だけ行う。
        import site
        site.main()
        request = json.loads(request_path.read_text(encoding="utf-8"))
        with _gpu_lock(work_dir.parent) if request.get("device") == "cuda" else nullcontext():
            result = execute(request, work_dir)
        result_path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        return 0
    except VideoDepthError as exc:
        result_path.write_text(json.dumps({"schema": RUNNER_SCHEMA, "status": "failed", "error_code": exc.code,
                                           "private_diagnostic": exc.private_diagnostic}), encoding="utf-8")
        return 1
    except Exception as exc:  # noqa: BLE001 - runner入口で非公開診断を保存し、失敗を明示する。
        # この診断は.localだけに保持し、API/manifest/公開logへ転記しない。
        result_path.write_text(json.dumps({"schema": RUNNER_SCHEMA, "status": "failed", "error_code": "inference_failed",
                                           "private_diagnostic": {"exception_type": type(exc).__name__,
                                                                  "traceback_tail": traceback.format_exc(limit=12)[-8192:]}}), encoding="utf-8")
        return 1
    finally:
        if owner_guard is not None:
            owner_guard.close()


if __name__ == "__main__":
    raise SystemExit(main())
