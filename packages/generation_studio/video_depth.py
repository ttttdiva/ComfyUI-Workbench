"""動画Depthの隔離runner。CAS/Runへの保存は呼出し元が所有する。

このmoduleはtorchをimportせず、StudioのPythonと推論環境を分離する。
入力の速度変更・尺の水増し・フレーム別の正規化は行わない。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

VDA_COMMIT = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
VDA_WEIGHTS_REVISION = "256875362cff76724b920335dfb4b29dd611f66e"
VDA_WEIGHTS_SHA256 = "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609"
VDA_MODEL_ID = "depth-anything/Video-Depth-Anything-Small"
RUNNER_SCHEMA = "generation-studio.video-depth.v1"
FRAME_SYNC_MODES = ("fps_mode", "vsync")
SEEDANCE_REFERENCE_MIN_PIXELS = 409600
SEEDANCE_REFERENCE_MAX_PIXELS = 927408
CancelCheck = Callable[[], bool]


class VideoDepthError(RuntimeError):
    def __init__(self, code: str, message: str, *, private_diagnostic: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        # 非公開runtime診断専用。API/manifest/logへ自動serializeしない。
        self.private_diagnostic = dict(private_diagnostic or {})
        self.private_diagnostic_path: Path | None = None


class VideoDepthCancelled(VideoDepthError):
    def __init__(self):
        super().__init__("cancelled", "Depth処理を取り消しました。")


def _digest_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _frame_sync_mode_from_options(options: str) -> str:
    if re.search(r"(?m)^\s*-fps_mode(?:\b|\[)", options):
        return "fps_mode"
    if re.search(r"(?m)^\s*-vsync(?:\b|\[)", options):
        return "vsync"
    raise VideoDepthError("ffmpeg_unsupported", "このffmpegは一定fps出力の制御に未対応です。ffmpeg/ffprobeを明示指定してください。")


def frame_sync_args(mode: str) -> tuple[str, str]:
    if mode == "fps_mode":
        return ("-fps_mode", "passthrough")
    if mode == "vsync":
        return ("-vsync", "0")
    raise VideoDepthError("ffmpeg_unsupported", "Depthのframe sync modeが無効です。")


@dataclass(frozen=True)
class DepthSettings:
    input_size: int = 518
    invert: bool = False
    fp32: bool = False
    normalization: str = "whole_clip_minmax"
    timing_policy: str = "native_cfr_reject_vfr"
    reference_fit: str = "seedance_reference"

    def __post_init__(self) -> None:
        if type(self.input_size) is not int or not 196 <= self.input_size <= 1036 or self.input_size % 14:
            raise VideoDepthError("invalid_settings", "Depth input_sizeは196〜1036の14の倍数です。")
        if type(self.invert) is not bool or type(self.fp32) is not bool:
            raise VideoDepthError("invalid_settings", "Depthのinvertとfp32にはbooleanが必要です。")
        if self.normalization != "whole_clip_minmax":
            raise VideoDepthError("invalid_settings", "Depth正規化はクリップ全体のmin-maxのみ対応します。")
        if self.reference_fit not in {"native", "seedance_reference"}:
            raise VideoDepthError("invalid_settings", "Depth参照sizeの適合方針が無効です。")
        if self.timing_policy != "native_cfr_reject_vfr":
            raise VideoDepthError("invalid_settings", "このrunnerは元動画と同じCFRだけを扱います。")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> DepthSettings:
        data = dict(value or {})
        allowed = {"input_size", "invert", "fp32", "normalization", "timing_policy", "reference_fit"}
        if set(data) - allowed:
            raise VideoDepthError("invalid_settings", "未対応のDepth設定です。")
        return cls(**data)


@dataclass(frozen=True)
class DepthRunnerConfig:
    repo_root: Path
    python: Path | None = None
    source: Path | None = None
    weights: Path | None = None
    ffmpeg: str | None = None
    ffprobe: str | None = None
    frame_sync_mode: str | None = None
    device: str = "cuda"
    cpu_threads: int = 4
    timeout_seconds: float = 1800
    minimum_free_gpu_mb: int = 7500
    max_frames: int = 1800
    max_decoded_bytes: int = 2 * 1024 ** 3

    @classmethod
    def from_environment(cls, repo_root: Path, env: Mapping[str, str] | None = None) -> DepthRunnerConfig:
        values = os.environ if env is None else env
        def path(name: str) -> Path | None:
            raw = values.get("GENERATION_STUDIO_VIDEO_DEPTH_" + name, "").strip()
            return Path(raw).expanduser().resolve() if raw else None
        try:
            cpu_threads = int(values.get("GENERATION_STUDIO_VIDEO_DEPTH_CPU_THREADS", "4"))
        except (TypeError, ValueError) as exc:
            raise VideoDepthError("invalid_settings", "DepthのCPU thread数は1〜16の整数が必要です。") from exc
        return cls(
            repo_root=Path(repo_root).resolve(), python=path("PYTHON"), source=path("SOURCE"),
            weights=path("WEIGHTS"),
            ffmpeg=values.get("GENERATION_STUDIO_FFMPEG") or shutil.which("ffmpeg"),
            ffprobe=values.get("GENERATION_STUDIO_FFPROBE") or shutil.which("ffprobe"),
            device=values.get("GENERATION_STUDIO_VIDEO_DEPTH_DEVICE", "cuda"),
            cpu_threads=cpu_threads,
        )

    @property
    def runner(self) -> Path:
        return self.repo_root / "scripts" / "run-video-depth.py"

    @property
    def owned_root(self) -> Path:
        return self.repo_root / "runtime" / "generation-studio" / "video-depth"

    def validate(self) -> None:
        if self.device not in {"cuda", "cpu"}:
            raise VideoDepthError("invalid_device", "Depth deviceはcudaまたはcpuを明示してください。")
        if type(self.cpu_threads) is not int or not 1 <= self.cpu_threads <= 16:
            raise VideoDepthError("invalid_settings", "DepthのCPU thread数は1〜16の整数が必要です。")
        if self.frame_sync_mode is not None and self.frame_sync_mode not in FRAME_SYNC_MODES:
            raise VideoDepthError("invalid_settings", "Depthのframe sync modeが無効です。")
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise VideoDepthError("invalid_settings", "Depthのtimeoutが無効です。")
        if self.max_frames < 1 or self.max_decoded_bytes < 1 or self.minimum_free_gpu_mb < 1:
            raise VideoDepthError("invalid_settings", "Depthの資源上限が無効です。")
        for path, code, label in ((self.python, "python_missing", "専用Python"),
                                  (self.weights, "weights_missing", "Small重み"),
                                  (self.runner, "runner_missing", "Depth runner")):
            if path is None or not path.is_absolute() or not path.is_file():
                raise VideoDepthError(code, label + "が配置されていません。")
        if self.source is None or not self.source.is_absolute() or not (self.source / "video_depth_anything" / "video_depth.py").is_file():
            raise VideoDepthError("source_missing", "Video Depth Anything公式sourceが配置されていません。")
        for executable, label in ((self.ffmpeg, "ffmpeg"), (self.ffprobe, "ffprobe")):
            if not executable or not (Path(executable).is_file() or shutil.which(executable)):
                raise VideoDepthError(label + "_missing", label + "が利用できません。")


@dataclass(frozen=True)
class DepthResult:
    output_path: Path
    checksum: str
    media_metadata: dict[str, Any]
    provenance: dict[str, Any]
    cache_key: str
    work_dir: Path

    @property
    def sha256(self) -> str:
        return self.checksum


def depth_capability(config: DepthRunnerConfig) -> dict[str, Any]:
    """配置・固定revision・依存版を確認。実推論/GPU検証済みとは表示しない。"""
    try:
        config.validate()
        identity = depth_execution_identity(config)
    except VideoDepthError as exc:
        return {"available": False, "reason_code": exc.code, "reason": str(exc),
                "model": VDA_MODEL_ID, "verification": "configuration_only"}
    return {"available": True, "reason_code": None, "reason": None, "model": VDA_MODEL_ID,
            "verification": "configured_dependencies_and_pins", "device": config.device,
            "execution_identity": identity, "inference_verified": False}


def _safe_env(work_dir: Path, *, cpu_threads: int = 4) -> dict[str, str]:
    # providerの秘密値やPython injection用の環境変数を推論子processへ渡さない。
    allowed = {"PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
               "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "ALLUSERSPROFILE",
               "PROCESSOR_ARCHITECTURE", "LD_LIBRARY_PATH", "CUDA_PATH",
               "CUDA_VISIBLE_DEVICES", "NUMBER_OF_PROCESSORS"}
    # Windowsのos.environはキーを大文字化する。SystemRootの欠落はDLL/乱数初期化を壊す。
    env = {key: val for key, val in os.environ.items() if key.upper() in allowed}
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENCV_FOR_THREADS_NUM"):
        env[variable] = str(cpu_threads)
    env.update({"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "TMP": str(work_dir), "TEMP": str(work_dir), "TMPDIR": str(work_dir),
                "TORCH_HOME": str(work_dir / "torch"), "XDG_CACHE_HOME": str(work_dir / "cache"),
                "MPLCONFIGDIR": str(work_dir / "matplotlib"),
                "TORCHINDUCTOR_CACHE_DIR": str(work_dir / "torchinductor"),
                "TRITON_CACHE_DIR": str(work_dir / "triton"),
                "NUMBA_CACHE_DIR": str(work_dir / "numba")})
    return env


def _stop_owned_process(process: subprocess.Popen[Any], *, owns_group: bool = True) -> None:
    """この呼出しで起動したprocess treeだけを停止する。GPU上の他ジョブは触らない。"""
    if process.poll() is not None:
        return
    if os.name == "nt":
        # /Tは専用runnerの子ffmpegだけに適用。名前指定や全Pythonの停止は禁止。
        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    elif not owns_group:
        process.terminate()
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name != "nt" and owns_group:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.wait(timeout=5)


def _private_process_diagnostic(command: list[str], returncode: int, output: Path, error: Path) -> dict[str, Any]:
    def tail(path: Path) -> str:
        try:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 8192))
                return stream.read(8192).decode("utf-8", errors="replace")
        except OSError:
            return ""
    return {"exit_code": returncode, "exit_code_hex": f"0x{returncode & 0xffffffff:08x}",
            "executable_name": Path(command[0]).name, "stderr_tail": tail(error),
            "stdout_tail": tail(output)}


def _process_failure(diagnostic: Mapping[str, Any]) -> VideoDepthError:
    code = int(diagnostic["exit_code"]) & 0xffffffff
    if code in {0xC0000135, 0xC0000142, 0xC0000005, 0xC0000409, 0xC000001D}:
        return VideoDepthError("native_process_failed", "Depth関連processのnative依存関係または初期化が失敗しました。非公開の診断記録を確認してください。",
                               private_diagnostic=diagnostic)
    return VideoDepthError("process_failed", "Depth関連processが失敗しました。",
                           private_diagnostic=diagnostic)


def _save_private_diagnostic(error: BaseException, config: DepthRunnerConfig, work_dir: Path) -> None:
    diagnostic = getattr(error, "private_diagnostic", None)
    if not isinstance(diagnostic, Mapping) or not diagnostic:
        return
    directory = config.owned_root / "diagnostics"
    if not directory.resolve().is_relative_to(config.owned_root.resolve()):
        return
    allowed = {"exit_code", "exit_code_hex", "executable_name", "stderr_tail", "stdout_tail", "exception_type", "traceback_tail"}
    bounded = {key: str(value)[-8192:] if isinstance(value, str) else value
               for key, value in diagnostic.items() if key in allowed and isinstance(value, (str, int))}
    try:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ("depth-failure-" + uuid.uuid4().hex + ".json")
        path.write_text(json.dumps({"schema": RUNNER_SCHEMA + ".private-diagnostic", "error_code": getattr(error, "code", "unexpected_failure"),
                                    "diagnostic": bounded}, ensure_ascii=False), encoding="utf-8")
        if isinstance(error, VideoDepthError):
            error.private_diagnostic_path = path
        # 所有する小さな診断だけを20件保持。素材、CAS、他のlogには触らない。
        owned = sorted((item for item in directory.glob("depth-failure-*.json")
                        if re.fullmatch(r"depth-failure-[0-9a-f]{32}\.json", item.name) and not item.is_symlink()),
                       key=lambda item: item.stat().st_mtime, reverse=True)
        for old in owned[20:]:
            old.unlink(missing_ok=True)
    except OSError:
        pass  # 診断保存の失敗で元の処理失敗を隠さない。


def _windows_job_api():
    import ctypes
    from ctypes import wintypes

    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.OpenJobObjectW.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR)
    api.OpenJobObjectW.restype = wintypes.HANDLE
    api.SetInformationJobObject.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    api.SetInformationJobObject.restype = wintypes.BOOL
    api.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    api.AssignProcessToJobObject.restype = wintypes.BOOL
    api.IsProcessInJob.argtypes = (wintypes.HANDLE, wintypes.HANDLE, ctypes.POINTER(wintypes.BOOL))
    api.IsProcessInJob.restype = wintypes.BOOL
    api.GetCurrentProcess.argtypes = ()
    api.GetCurrentProcess.restype = wintypes.HANDLE
    api.CloseHandle.argtypes = (wintypes.HANDLE,)
    api.CloseHandle.restype = wintypes.BOOL
    return api


def _ownership_error(operation: str) -> VideoDepthError:
    import ctypes

    return VideoDepthError("process_ownership_unavailable", "専用Depth processの所有保護を設定できないため、推論を開始しません。",
                           private_diagnostic={"exception_type": "WindowsJobError",
                                               "stderr_tail": f"{operation}: WinError {ctypes.get_last_error()}"})


class _WindowsDepthJob:
    """親HANDLEの消失で専用treeだけを停止。既存jobの制限やbreakawayは変更しない。"""

    def __init__(self) -> None:
        import ctypes
        from ctypes import wintypes

        class BasicLimits(ctypes.Structure):
            _fields_ = [("ProcessUserTimeLimit", ctypes.c_longlong), ("JobUserTimeLimit", ctypes.c_longlong),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IoCounters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ("ReadOperationCount", "WriteOperationCount",
                        "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class ExtendedLimits(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", IoCounters),
                        ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        self.api = _windows_job_api()
        self.name = "Local\\GenerationStudioVideoDepth-" + uuid.uuid4().hex
        self.handle = self.api.CreateJobObjectW(None, self.name)
        if not self.handle:
            raise _ownership_error("CreateJobObject")
        limits = ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            error = _ownership_error("SetInformationJobObject")
            self.close()
            raise error

    def assign(self, process: subprocess.Popen[Any]) -> None:
        if not self.api.AssignProcessToJobObject(self.handle, int(process._handle)):
            raise _ownership_error("AssignProcessToJobObject")

    def close(self) -> None:
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def _join_windows_depth_job(name: str) -> None:
    """redirectorの子が親の登録より先に生まれた場合も、実runner自身を同じjobへ登録する。"""
    import ctypes
    from ctypes import wintypes

    if not isinstance(name, str) or not re.fullmatch(r"Local\\GenerationStudioVideoDepth-[0-9a-f]{32}", name):
        raise VideoDepthError("process_ownership_unavailable", "Depth所有jobの識別情報が不正です。")
    api = _windows_job_api()
    handle = api.OpenJobObjectW(0x0001 | 0x0004, False, name)  # ASSIGN_PROCESS | QUERY
    if not handle:
        raise _ownership_error("OpenJobObject")
    try:
        current = api.GetCurrentProcess()
        member = wintypes.BOOL()
        if not api.IsProcessInJob(current, handle, ctypes.byref(member)):
            raise _ownership_error("IsProcessInJob")
        if not member.value and not api.AssignProcessToJobObject(handle, current):
            raise _ownership_error("AssignActualRunnerToJob")
    finally:
        # runnerがHANDLEを保持すると親死亡時にjobが生存するため、必ず即時に閉じる。
        api.CloseHandle(handle)


class ParentOwnershipGuard:
    def __init__(self, watchdog: subprocess.Popen[Any] | None = None) -> None:
        self.watchdog = watchdog

    def close(self, *, abort: bool = False) -> None:
        if self.watchdog is not None:
            if abort and self.watchdog.poll() is None:
                self.watchdog.kill()
                self.watchdog.wait(timeout=2)
            if self.watchdog.stdout is not None:
                self.watchdog.stdout.close()
            # 正常終了後のnative/atexit処理中も保護を残す。親のpipe閉鎖でwatcher自体も終了する。
            self.watchdog = None


def activate_parent_ownership() -> ParentOwnershipGuard:
    """重いimport前に制御pipeを確認。PID/PPIDでは親identityを推測しない。"""
    import sys
    import threading

    line = sys.stdin.buffer.readline(4097)
    try:
        packet = json.loads(line) if line and len(line) <= 4096 else {}
    except (TypeError, ValueError) as exc:
        raise VideoDepthError("process_ownership_unavailable", "Depthの親processを確認できません。") from exc
    if not isinstance(packet, dict) or packet.get("protocol") != "depth-owner-v1":
        raise VideoDepthError("process_ownership_unavailable", "Depthの親processが終了したか、所有契約がありません。")
    if os.name == "nt":
        _join_windows_depth_job(packet.get("job_name", ""))
        return ParentOwnershipGuard()
    group_id = packet.get("process_group_id")
    if type(group_id) is not int or group_id <= 1 or os.getpgrp() != group_id:
        raise VideoDepthError("process_ownership_unavailable", "専用Depth process groupを確認できません。")
    # 独立processなので推論中のGILやnative model callに親死亡検出を阻害されない。
    watcher = (
        "import os,select,signal,sys\n"
        "group=int(sys.argv[1])\n"
        "if os.getpgrp()!=group:sys.exit(73)\n"
        "signal.signal(signal.SIGTERM,signal.SIG_IGN)\n"
        "if select.select([sys.stdin],[],[],0)[0]:os.killpg(group,signal.SIGKILL)\n"
        "sys.stdout.buffer.write(b'R');sys.stdout.buffer.flush()\n"
        "while sys.stdin.buffer.read(1):pass\n"
        "os.killpg(group,signal.SIGKILL)\n"
    )
    process = subprocess.Popen([sys.executable, "-I", "-S", "-B", "-c", watcher, str(group_id)],
                               stdin=sys.stdin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                               close_fds=True)
    guard = ParentOwnershipGuard(process)
    ready = threading.Event()
    response: list[bytes] = []

    def read_ready() -> None:
        response.append(process.stdout.read(1))
        ready.set()

    threading.Thread(target=read_ready, daemon=True).start()
    if not ready.wait(5) or response != [b"R"] or process.poll() is not None:
        guard.close(abort=True)
        raise VideoDepthError("process_ownership_unavailable", "Depth親監視processを開始できません。")
    return guard


def _run_process(command: list[str], *, work_dir: Path, timeout: float,
                 cancel_check: CancelCheck | None = None, stdout_path: Path | None = None,
                 env: Mapping[str, str] | None = None, parent_watchdog: bool = False) -> bytes:
    """巨大なpipe待ちを避け、timeout/取消は所有processだけに適用する。"""
    if cancel_check and cancel_check():
        raise VideoDepthCancelled()
    if not parent_watchdog and os.environ.get("GENERATION_STUDIO_VIDEO_DEPTH_CHILD") != "1":
        import sys
        # 親側のffprobe/再decodeもguarded wrapperへ通す。推論runner内は既存所有treeを継承する。
        command = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()),
                   "--owned-command", json.dumps(command)]
        parent_watchdog = True
    unique = uuid.uuid4().hex
    output = stdout_path or work_dir / (unique + ".stdout")
    error = work_dir / (unique + ".stderr")
    start = time.monotonic()
    process: subprocess.Popen[Any] | None = None
    job = _WindowsDepthJob() if parent_watchdog and os.name == "nt" else None
    try:
        with output.open("wb") as out, error.open("wb") as err:
            owns_group = parent_watchdog or os.environ.get("GENERATION_STUDIO_VIDEO_DEPTH_CHILD") != "1"
            options: dict[str, Any] = {"start_new_session": owns_group} if os.name != "nt" else {
                "creationflags": subprocess.CREATE_NEW_PROCESS_GROUP if owns_group else 0}
            process = subprocess.Popen(command, cwd=work_dir, env=dict(env or _safe_env(work_dir)),
                                       stdin=subprocess.PIPE if parent_watchdog else subprocess.DEVNULL,
                                       stdout=out, stderr=err, close_fds=True, **options)
            try:
                if parent_watchdog:
                    packet: dict[str, Any] = {"protocol": "depth-owner-v1"}
                    if job is not None:
                        job.assign(process)
                        packet["job_name"] = job.name
                    else:
                        packet["process_group_id"] = process.pid
                    # pipeの書込HANDLEは実workerだけが保持し、子へ継承しない。
                    process.stdin.write(json.dumps(packet).encode() + b"\n")
                    process.stdin.flush()
                while process.poll() is None:
                    if cancel_check and cancel_check():
                        raise VideoDepthCancelled()
                    if stdout_path is None and output.stat().st_size > 32 * 1024 * 1024:
                        raise VideoDepthError("probe_too_large", "processの出力が上限を超えました。")
                    if time.monotonic() - start > timeout:
                        raise VideoDepthError("timeout", "Depth処理が制限時間を超えました。")
                    time.sleep(0.05)
            except BaseException:
                _stop_owned_process(process, owns_group=owns_group)
                raise
        if process.returncode != 0:
            # 生stderrは公開しない。呼出し元が非公開runtime診断だけを保持する。
            raise _process_failure(_private_process_diagnostic(command, process.returncode, output, error))
        if stdout_path is None:
            if output.stat().st_size > 32 * 1024 * 1024:
                raise VideoDepthError("probe_too_large", "メディア検証結果が上限を超えました。")
            return output.read_bytes()
        return b""
    finally:
        if process is not None and process.stdin is not None:
            try:
                process.stdin.close()
            except OSError:
                pass
        if job is not None:
            job.close()
        if stdout_path is None:
            output.unlink(missing_ok=True)
        error.unlink(missing_ok=True)


def _fraction(value: Any, code: str = "invalid_timing") -> Fraction:
    try:
        result = Fraction(str(value))
    except (ValueError, ZeroDivisionError, TypeError) as exc:
        raise VideoDepthError(code, "動画の時間情報を確認できません。") from exc
    return result


def parse_probe(payload: Mapping[str, Any], *, max_frames: int = 1800) -> dict[str, Any]:
    streams = payload.get("streams", [])
    video = [stream for stream in streams if stream.get("codec_type") == "video"
             and not stream.get("disposition", {}).get("attached_pic")]
    if len(video) != 1:
        raise VideoDepthError("unsupported_streams", "動画streamは1本にしてください。")
    stream = video[0]
    width, height = stream.get("width"), stream.get("height")
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise VideoDepthError("invalid_dimensions", "動画の寸法を確認できません。")
    if width % 2 or height % 2:
        raise VideoDepthError("conversion_required", "H.264参照動画には偶数寸法が必要です。元素材を保持して明示変換してください。")
    sar = stream.get("sample_aspect_ratio", "1:1")
    if sar not in {None, "N/A", "1:1", "0:1"}:
        raise VideoDepthError("conversion_required", "非正方形pixelの動画は明示変換が必要です。")
    rotation = stream.get("tags", {}).get("rotate", 0)
    for side in stream.get("side_data_list", []):
        if "rotation" in side:
            rotation = side["rotation"]
    try:
        rotation_float = float(rotation)
        if not math.isfinite(rotation_float) or rotation_float % 90:
            raise ValueError()
        rotation = int(rotation_float) % 360
    except (ValueError, TypeError) as exc:
        raise VideoDepthError("unsupported_rotation", "90度単位以外の回転には明示変換が必要です。") from exc
    fps = _fraction(stream.get("avg_frame_rate"))
    if not 0 < fps <= 120:
        raise VideoDepthError("invalid_timing", "動画のfpsは0超〜120以下が必要です。")
    time_base = _fraction(stream.get("time_base"))
    if not 0 < time_base <= 1 / fps:
        raise VideoDepthError("invalid_timing", "動画のtime_baseが無効です。")
    frames = [frame for frame in payload.get("frames", []) if frame.get("media_type", "video") == "video"
              and frame.get("stream_index", stream.get("index")) == stream.get("index")]
    if not frames or len(frames) > max_frames:
        raise VideoDepthError("frame_limit", "動画のframe数が処理上限外です。")
    stamps = [_fraction(frame.get("best_effort_timestamp_time")) for frame in frames]
    step = 1 / fps
    tolerance = max(Fraction(1, 1000000), time_base * Fraction(11, 10))
    for index, stamp in enumerate(stamps):
        if index and stamp <= stamps[index - 1]:
            raise VideoDepthError("invalid_timing", "動画timestampが単調増加ではありません。")
        if abs((stamp - stamps[0]) - index * step) > tolerance:
            raise VideoDepthError("vfr_requires_conversion", "可変fpsは未対応です。速度を保つCFR派生素材を明示作成してください。")
    duration = len(stamps) * step
    final_duration = frames[-1].get("duration_time", frames[-1].get("pkt_duration_time"))
    if final_duration not in {None, "N/A"} and abs(_fraction(final_duration) - step) > tolerance:
        raise VideoDepthError("timing_mismatch", "末尾frameの実時間がCFR周期と一致しません。水増しは行いません。")
    if final_duration in {None, "N/A"} and stream.get("duration") in {None, "N/A"}:
        raise VideoDepthError("invalid_timing", "動画末尾の実時間を確認できません。")
    if (stream.get("duration") not in {None, "N/A"}
            and abs(_fraction(stream["duration"]) - duration) > tolerance):
        raise VideoDepthError("timing_mismatch", "動画末尾の時間情報とframe数が一致しません。水増しは行いません。")
    audio = [{key: item.get(key) for key in ("codec_name", "channels", "sample_rate", "duration")}
             for item in streams if item.get("codec_type") == "audio"]
    return {"video_stream_index": stream.get("index", 0), "coded_width": width, "coded_height": height,
            "width": height if rotation in {90, 270} else width,
            "height": width if rotation in {90, 270} else height,
            "rotation_degrees": rotation, "sample_aspect_ratio": sar or "1:1",
            "fps_numerator": fps.numerator, "fps_denominator": fps.denominator,
            "frame_rate": float(fps), "frame_count": len(stamps),
            "duration_ms": round(float(duration) * 1000),
            "duration_seconds": float(duration), "video_codec": stream.get("codec_name"),
            "source_start_seconds": float(stamps[0]), "time_base": str(time_base),
            "frame_timestamps_seconds": [str(value) for value in stamps],
            "has_audio": bool(audio), "audio_tracks": audio,
            "timing_policy": "native_cfr_reject_vfr"}


def probe_video(path: Path, config: DepthRunnerConfig, work_dir: Path,
                cancel_check: CancelCheck | None = None) -> dict[str, Any]:
    data = _run_process([str(config.ffprobe), "-v", "error", "-threads", str(config.cpu_threads), "-show_streams", "-show_frames",
                         "-show_entries", "stream=index,codec_type,codec_name,width,height,avg_frame_rate,r_frame_rate,time_base,duration,sample_aspect_ratio,channels,sample_rate:stream_tags=rotate:stream_side_data=rotation:stream_disposition=attached_pic:frame=media_type,stream_index,best_effort_timestamp_time,pkt_duration_time,duration_time",
                         "-of", "json", str(path)], work_dir=work_dir,
                        timeout=min(config.timeout_seconds, 120), cancel_check=cancel_check)
    try:
        return parse_probe(json.loads(data), max_frames=config.max_frames)
    except (json.JSONDecodeError, TypeError) as exc:
        raise VideoDepthError("invalid_probe", "ffprobeの出力を検証できません。") from exc


def _rotation_filter(rotation: int) -> str:
    # ffprobe display-matrix rotationは反時計回り。decode側のautorotateは無効。
    return {0: "null", 90: "transpose=cclock", 180: "hflip,vflip", 270: "transpose=clock"}[rotation]


def decode_video(path: Path, raw_path: Path, media: Mapping[str, Any], config: DepthRunnerConfig,
                 work_dir: Path, cancel_check: CancelCheck | None = None) -> None:
    expected = media["width"] * media["height"] * 3 * media["frame_count"]
    if expected > config.max_decoded_bytes:
        raise VideoDepthError("memory_limit", "動画の展開sizeが上限を超えます。区間または寸法を明示変換してください。")
    sync_args = frame_sync_args(resolve_frame_sync_mode(config))
    _run_process([str(config.ffmpeg), "-v", "error", "-xerror", "-nostdin",
                  "-filter_threads", str(config.cpu_threads), "-noautorotate",
                  "-threads", str(config.cpu_threads), "-i", str(path), "-map", f'0:{media["video_stream_index"]}', "-an", "-sn", "-dn",
                  "-vf", _rotation_filter(media["rotation_degrees"]), *sync_args,
                  "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "-y", str(raw_path)],
                 work_dir=work_dir, timeout=min(config.timeout_seconds, 300), cancel_check=cancel_check)
    if not raw_path.is_file() or raw_path.stat().st_size != expected:
        raise VideoDepthError("decode_mismatch", "実decodeのframe数または寸法がprobeと一致しません。")


def normalize_depths(depths: Any, *, invert: bool = False) -> tuple[Any, dict[str, Any]]:
    """numpyは推論環境/テストでのみimport。クリップ全体で同じ明度scaleを使う。"""
    import numpy as np
    array = np.asarray(depths)
    if array.ndim != 3 or not array.size or not np.isfinite(array).all():
        raise VideoDepthError("invalid_inference", "Depth推論結果に非有限値または不正なshapeがあります。")
    low, high = float(array.min()), float(array.max())
    if not math.isfinite(low) or not math.isfinite(high):
        raise VideoDepthError("invalid_inference", "Depthの数値範囲が無効です。")
    if high - low <= max(1e-12, abs(high) * 1e-12):
        raise VideoDepthError("degenerate_inference", "Depth推論結果が一定で、正規化できません。")
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = (array.astype(np.float32) - low) / (high - low)
    if not np.isfinite(normalized).all():
        raise VideoDepthError("invalid_inference", "Depthの正規化で非有限値を検出しました。")
    output = np.rint(np.clip(normalized, 0, 1) * 255).astype(np.uint8)
    if invert:
        output = 255 - output
    means = output.mean(axis=(1, 2)) / 255.0
    flicker = float(np.abs(np.diff(means)).mean()) if len(means) > 1 else 0.0
    return output, {"method": "whole_clip_minmax", "minimum": low, "maximum": high,
                    "invert": invert, "near": "black" if invert else "white",
                    "far": "white" if invert else "black", "kind": "relative_inverse_depth",
                    "quantization": "uint8_round", "frame_mean_luma_delta_mean": flicker,
                    "temporal_review": "metric_only_visual_review_required"}


def reference_fit_plan(width: int, height: int, mode: str = "seedance_reference") -> dict[str, Any]:
    """単一scaleと端数letterbox。縦横を独立に伸縮させない。

    両軸に同じaffine scaleを適用し、ceilした偶数canvasへ中央配置する。
    各軸の余白合計は2pixel未満。既にprovider範囲内なら再sampleしない。
    """
    if type(width) is not int or type(height) is not int or min(width, height) <= 0 or width % 2 or height % 2:
        raise VideoDepthError("invalid_dimensions", "参照動画には正の偶数寸法が必要です。")
    if mode not in {"native", "seedance_reference"}:
        raise VideoDepthError("invalid_settings", "Depth参照sizeの適合方針が無効です。")
    pixels = width * height
    scale = 1.0
    canvas_width, canvas_height = width, height
    minimum, maximum = SEEDANCE_REFERENCE_MIN_PIXELS, SEEDANCE_REFERENCE_MAX_PIXELS
    def canvas(value: float) -> tuple[int, int]:
        return max(2, 2 * math.ceil(width * value / 2)), max(2, 2 * math.ceil(height * value / 2))
    if mode == "seedance_reference" and not minimum <= pixels <= maximum:
        if pixels < minimum:
            scale = math.sqrt(minimum / pixels)
            canvas_width, canvas_height = canvas(scale)
        else:
            low, high = 0.0, 1.0
            for _ in range(80):
                middle = (low + high) / 2
                target_width, target_height = canvas(middle)
                if target_width * target_height <= maximum:
                    low = middle
                else:
                    high = middle
            scale = low
            canvas_width, canvas_height = canvas(scale)
        if not minimum <= canvas_width * canvas_height <= maximum:
            raise VideoDepthError("reference_fit_unavailable", "縦横比を維持して参照動画の画素制約へ適合できません。")
    scaled_width, scaled_height = width * scale, height * scale
    padding_x = max(0.0, (canvas_width - scaled_width) / 2)
    padding_y = max(0.0, (canvas_height - scaled_height) / 2)
    return {"mode": mode, "applied": scale != 1.0,
            "source_width": width, "source_height": height,
            "width": canvas_width, "height": canvas_height, "uniform_scale": scale,
            "scaled_width": scaled_width, "scaled_height": scaled_height,
            "padding_pixels": {"left": padding_x, "right": padding_x, "top": padding_y, "bottom": padding_y},
            "algorithm": "uniform_affine_linear_centered_even_canvas" if scale != 1.0 else "none",
            "pixel_center_mapping": "scale*(source_center+0.5)-0.5+padding",
            "border": "far_depth", "fps_conversion": "none", "frame_count_change": 0,
            "pixel_bounds": [minimum, maximum] if mode == "seedance_reference" else None}


def write_reference_grayscale(gray: Any, path: Path, plan: Mapping[str, Any], *, invert: bool = False) -> None:
    """正規化後の各frameに同じ幾何変換を適用。参照動画用派生byteだけを書き込む。"""
    if not plan["applied"]:
        gray.tofile(path)
        return
    import cv2
    import numpy as np
    scale = plan["uniform_scale"]
    padding = plan["padding_pixels"]
    transform = np.array([[scale, 0, padding["left"] + (scale - 1) / 2],
                          [0, scale, padding["top"] + (scale - 1) / 2]], dtype=np.float64)
    with path.open("wb") as stream:
        for frame in gray:
            fitted = cv2.warpAffine(frame, transform, (plan["width"], plan["height"]),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=255 if invert else 0)
            stream.write(fitted.tobytes())


def source_identity(source: Path) -> dict[str, str]:
    files = sorted({*source.rglob("*.py"), source / "LICENSE", source / "requirements.txt"})
    if not files or any(not file.is_file() or file.is_symlink() for file in files):
        raise VideoDepthError("invalid_source", "公式sourceの内容を検証できません。")
    digest = _digest_json({file.relative_to(source).as_posix(): hash_file(file) for file in files
                           if ".git" not in file.relative_to(source).parts})
    # 実byteのfingerprintと公式commitのclean checkoutを別々に確認する。
    git = shutil.which("git")
    if not git:
        raise VideoDepthError("git_missing", "Depth sourceの固定revision確認にgitが必要です。")
    env = {key: value for key, value in os.environ.items()
           if key.upper() in {"PATH", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT"}}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    try:
        revision = subprocess.run([git, "-C", str(source), "rev-parse", "HEAD"],
                                  capture_output=True, timeout=10, check=True, env=env).stdout.decode().strip()
        changed = subprocess.run([git, "-C", str(source), "status", "--porcelain", "--untracked-files=all"],
                                 capture_output=True, timeout=10, check=True, env=env).stdout.decode().strip()
    except (OSError, subprocess.SubprocessError, UnicodeError) as exc:
        raise VideoDepthError("source_revision_unverified", "Depth sourceの固定revisionを確認できません。") from exc
    if revision != VDA_COMMIT or changed:
        raise VideoDepthError("source_revision_mismatch", "Depth sourceは確認済み公式commitの未変更checkoutが必要です。")
    return {"upstream_commit": revision, "source_sha256": digest}


def media_tool_identity(config: DepthRunnerConfig) -> dict[str, str]:
    """設定済みffmpegの実機能をread-only確認。古いPATH上の同名binaryを見逃さない。"""
    env = _safe_env(config.owned_root, cpu_threads=config.cpu_threads)
    outputs: dict[str, str] = {}
    identities: dict[str, str] = {}
    commands = {
        "ffmpeg_version": [str(config.ffmpeg), "-version"],
        "ffprobe_version": [str(config.ffprobe), "-version"],
        "ffmpeg_options": [str(config.ffmpeg), "-hide_banner", "-h", "full"],
        "ffmpeg_encoders": [str(config.ffmpeg), "-hide_banner", "-encoders"],
    }
    try:
        for name, command in commands.items():
            process = subprocess.run(command, cwd=config.repo_root, env=env, capture_output=True,
                                     timeout=20, check=True)
            outputs[name] = (process.stdout + process.stderr).decode("utf-8", errors="replace")
            if len(outputs[name]) > 4 * 1024 * 1024:
                raise VideoDepthError("ffmpeg_probe_invalid", "ffmpeg機能確認の出力が不正です。")
    except (OSError, subprocess.SubprocessError) as exc:
        raise VideoDepthError("ffmpeg_unavailable", "設定されたffmpeg/ffprobeを実行できません。") from exc
    frame_sync_mode = _frame_sync_mode_from_options(outputs["ffmpeg_options"])
    if not re.search(r"\blibx264\b", outputs["ffmpeg_encoders"]):
        raise VideoDepthError("ffmpeg_encoder_missing", "このffmpegには必要なlibx264 encoderがありません。")
    for name, output in outputs.items():
        # build path等を返さずhashだけにし、binary更新もDepthの再利用条件へ含める。
        identities[name + "_sha256"] = hashlib.sha256(output.encode()).hexdigest()
    identities["frame_sync_mode"] = frame_sync_mode
    for name, executable in (("ffmpeg", config.ffmpeg), ("ffprobe", config.ffprobe)):
        resolved = Path(str(executable))
        if not resolved.is_file():
            resolved = Path(shutil.which(str(executable)) or str(executable))
        if not resolved.is_file():
            raise VideoDepthError("ffmpeg_unavailable", "ffmpeg/ffprobeの実行fileを確認できません。")
        identities[name + "_binary_sha256"] = hash_file(resolved.resolve())
    return identities


def resolve_frame_sync_mode(config: DepthRunnerConfig) -> str:
    """Resolve and pin the option spelling supported by the current FFmpeg."""

    detected = media_tool_identity(config)["frame_sync_mode"]
    if config.frame_sync_mode is not None and config.frame_sync_mode != detected:
        raise VideoDepthError("ffmpeg_sync_mode_changed", "FFmpegのframe sync modeが固定済み実行環境と一致しません。")
    return detected


def depth_execution_identity(config: DepthRunnerConfig) -> dict[str, Any]:
    """再利用判定に使うserver-only実行identity。モデル推論/GPU利用はしない。"""
    config.validate()
    if hash_file(config.weights) != VDA_WEIGHTS_SHA256:  # type: ignore[arg-type]
        raise VideoDepthError("weights_checksum_mismatch", "Small重みのSHA-256が公式固定版と一致しません。")
    media_identity = media_tool_identity(config)
    if config.frame_sync_mode is not None and config.frame_sync_mode != media_identity["frame_sync_mode"]:
        raise VideoDepthError("ffmpeg_sync_mode_changed", "FFmpegのframe sync modeが固定済み実行環境と一致しません。")
    names = ["torch", "torchvision", "numpy", "opencv-python", "einops", "easydict", "xformers", "tqdm"]
    script = (
        "import importlib.metadata as m,json,sys\n"
        "v={'python':sys.version.split()[0]}\n"
        f"for n in {names!r}:\n"
        " try:v[n]=m.version(n)\n"
        " except m.PackageNotFoundError:v[n]='not_installed'\n"
        "print(json.dumps(v))\n"
    )
    try:
        process = subprocess.run([str(config.python), "-I", "-B", "-c", script],
                                 cwd=config.repo_root, env=_safe_env(config.owned_root, cpu_threads=config.cpu_threads),
                                 capture_output=True, timeout=20, check=True)
        runtime = json.loads(process.stdout)
        if not isinstance(runtime, dict) or any(not isinstance(item, str) for item in runtime.values()):
            raise ValueError()
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise VideoDepthError("python_unavailable", "Depth専用Pythonの実行情報を確認できません。") from exc
    required = ("torch", "torchvision", "numpy", "opencv-python", "einops", "easydict", "tqdm")
    if any(runtime.get(name) in {None, "not_installed"} for name in required):
        raise VideoDepthError("dependencies_missing", "Depth専用Pythonの推論依存関係が不足しています。")
    return {**source_identity(config.source),  # type: ignore[arg-type]
            "runner_sha256": _digest_json({"entry": hash_file(config.runner),
                                           "module": hash_file(Path(__file__)),
                                           "media_tools": media_identity, "cpu_threads": config.cpu_threads}),
            "python_sha256": hash_file(config.python),  # type: ignore[arg-type]
            "runtime": runtime, "device": config.device,
            "weights_sha256": VDA_WEIGHTS_SHA256, "weights_revision": VDA_WEIGHTS_REVISION}


def depth_cache_key(source_checksum: str, settings: DepthSettings, identity: Mapping[str, Any],
                    runner_sha256: str, *, device: str) -> str:
    if len(source_checksum) != 64 or any(ch not in "0123456789abcdef" for ch in source_checksum):
        raise VideoDepthError("invalid_checksum", "元動画checksumが無効です。")
    return _digest_json({"schema": RUNNER_SCHEMA, "source_checksum": source_checksum,
                         "settings": asdict(settings), "source": dict(identity),
                         "weights_sha256": VDA_WEIGHTS_SHA256,
                         "runner_sha256": runner_sha256, "device": device})


def _owned_directory(config: DepthRunnerConfig, supplied: Path | None) -> Path:
    root = config.owned_root.resolve()
    if not root.is_relative_to(config.repo_root.resolve()):
        raise VideoDepthError("unsafe_work_dir", "Depth一時領域をrepo外へ移動できません。")
    root.mkdir(parents=True, exist_ok=True)
    path = (supplied if supplied else root / uuid.uuid4().hex).resolve()
    if path == root or not path.is_relative_to(root):
        raise VideoDepthError("unsafe_work_dir", "Depth一時領域は73の.local内の専用配下に限定します。")
    path.mkdir(parents=True, exist_ok=False)
    (path / ".depth-owned").write_text(RUNNER_SCHEMA, encoding="utf-8")
    return path


def cleanup_depth_result(result: DepthResult, config: DepthRunnerConfig) -> None:
    path = result.work_dir.resolve()
    if path != config.owned_root.resolve() and path.is_relative_to(config.owned_root.resolve()) and (path / ".depth-owned").is_file():
        shutil.rmtree(path)


def run_video_depth(source_path: Path, *, config: DepthRunnerConfig,
                    settings: DepthSettings | Mapping[str, Any] | None = None,
                    work_dir: Path | None = None, cancel_check: CancelCheck | None = None,
                    resource_guard: Callable[[], str | None] | None = None,
                    expected_source_checksum: str | None = None,
                    expected_execution_identity: Mapping[str, Any] | None = None) -> DepthResult:
    """成功結果を返しても公開しない。呼出し元がprivate intermediate CAS保存後にcleanupする。"""
    config.validate()
    settings = settings if isinstance(settings, DepthSettings) else DepthSettings.from_mapping(settings)
    source_path = Path(source_path).resolve()
    if not source_path.is_file():
        raise VideoDepthError("input_missing", "元動画を読み込めません。")
    if cancel_check and cancel_check():
        raise VideoDepthCancelled()
    if resource_guard:
        reason = resource_guard()
        if reason:
            raise VideoDepthError("resource_busy", "既存の資源管理によりDepth処理を待機しています。")
    execution_identity = depth_execution_identity(config)
    if expected_execution_identity is not None and dict(expected_execution_identity) != execution_identity:
        raise VideoDepthError("execution_identity_changed", "Depthの実行環境が固定済み設定から変更されました。新しい工程を作成してください。")
    identity = {name: execution_identity[name] for name in ("upstream_commit", "source_sha256")}
    runner_hash = execution_identity["runner_sha256"]
    checksum = hash_file(source_path)
    if expected_source_checksum is not None and checksum != expected_source_checksum:
        raise VideoDepthError("source_checksum_mismatch", "元Assetのchecksumと動画byteが一致しません。")
    key = depth_cache_key(checksum, settings, execution_identity, runner_hash, device=config.device)
    owned = _owned_directory(config, work_dir)
    output = owned / "depth.mp4"
    try:
        request = {"schema": RUNNER_SCHEMA, "source_path": str(source_path), "source_checksum": checksum,
                   "output_path": str(output), "result_path": str(owned / "result.json"),
                   "source_root": str(config.source), "weights": str(config.weights),
                   "ffmpeg": config.ffmpeg, "ffprobe": config.ffprobe, "device": config.device,
                   "settings": asdict(settings), "minimum_free_gpu_mb": config.minimum_free_gpu_mb,
                   "max_frames": config.max_frames, "max_decoded_bytes": config.max_decoded_bytes,
                   "timeout_seconds": config.timeout_seconds, "cpu_threads": config.cpu_threads, "identity": identity, "cache_key": key,
                   "frame_sync_mode": resolve_frame_sync_mode(config),
                   "expected_runtime": execution_identity["runtime"]}
        request_path = owned / "request.json"
        request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        process_error = None
        try:
            _run_process([str(config.python), "-I", "-S", "-B", str(config.runner), "--parent-watchdog", "--request", str(request_path)],
                         work_dir=owned, timeout=config.timeout_seconds, cancel_check=cancel_check,
                         env=_safe_env(owned, cpu_threads=config.cpu_threads), parent_watchdog=True)
        except VideoDepthError as exc:
            if exc.code != "process_failed":
                raise
            process_error = exc
        result_path = owned / "result.json"
        if not result_path.is_file():
            raise process_error or VideoDepthError("missing_result", "Depth runnerの完了記録がありません。")
        receipt = json.loads(result_path.read_text(encoding="utf-8"))
        if receipt.get("status") != "completed" or process_error:
            code = receipt.get("error_code", "inference_failed")
            messages = {"gpu_busy": "別のGPU処理が動作中のためDepthを開始できません。",
                        "gpu_memory_low": "GPU空きmemoryが不足しています。既存ジョブは停止しません。",
                        "cuda_unavailable": "専用PythonからCUDAを利用できません。CPUを明示選択できます。",
                        "dependencies_missing": "Depth専用Pythonの推論依存関係が不足しています。",
                        "gpu_probe_unavailable": "GPU使用状況を確認できないため開始を保留しました。",
                        "vfr_requires_conversion": "可変fpsは未対応です。速度を保つCFR派生素材を明示作成してください。",
                        "conversion_required": "非正方形pixelまたは奇数寸法には明示変換が必要です。",
                        "timing_mismatch": "元動画の末尾時間とframe数が一致しません。水増しは行いません。",
                        "memory_limit": "元動画の展開sizeがDepth処理上限を超えます。",
                        "degenerate_inference": "推論結果が一定で、有効なDepth動画を作成できません。",
                        "invalid_inference": "推論結果に非有限値または不正なshapeがあります。"}
            safe_code = code if isinstance(code, str) and code.replace("_", "").isalnum() and len(code) < 80 else "inference_failed"
            private = receipt.get("private_diagnostic") or (process_error.private_diagnostic if process_error else {})
            raise VideoDepthError(safe_code, messages.get(safe_code, "Depth推論に失敗しました。"),
                                  private_diagnostic=private if isinstance(private, Mapping) else {})
        if receipt.get("inference_backend") != "video_depth_anything_temporal" or receipt.get("inference_completed") is not True:
            raise VideoDepthError("inference_unverified", "実Depth推論の完了を確認できません。")
        if receipt.get("cache_key") != key or receipt.get("source_checksum") != checksum:
            raise VideoDepthError("receipt_mismatch", "Depth結果と要求の識別情報が一致しません。")
        if not output.is_file() or hash_file(output) != receipt.get("output_checksum"):
            raise VideoDepthError("output_checksum_mismatch", "Depth成果物のchecksumを確認できません。")
        if hash_file(source_path) != checksum:
            raise VideoDepthError("source_changed", "処理中に元動画が変更されました。")
        media = probe_video(output, config, owned, cancel_check)
        source_media = receipt["source_media"]
        fit = reference_fit_plan(source_media["width"], source_media["height"], settings.reference_fit)
        if receipt.get("preprocessing", {}).get("reference_fit") != fit:
            raise VideoDepthError("reference_fit_mismatch", "Depthの参照size変換が固定済み設定と一致しません。")
        if (any(media[name] != source_media[name] for name in ("frame_count", "fps_numerator", "fps_denominator"))
                or media["width"] != fit["width"] or media["height"] != fit["height"] or media["has_audio"]):
            raise VideoDepthError("output_timing_mismatch", "Depthの寸法・時間対応・無音条件が一致しません。")
        # 子runnerとは別に全frameを再decodeし、container/MIMEだけで成功判定しない。
        validation_raw = owned / "validation.rgb"
        decode_video(output, validation_raw, media, config, owned, cancel_check)
        validation_raw.unlink()
        metadata = {"media_kind": "video", "mime_type": "video/mp4", "checksum": receipt["output_checksum"],
                    "byte_size": output.stat().st_size, "width": media["width"], "height": media["height"],
                    "duration_ms": media["duration_ms"], "frame_rate": media["frame_rate"],
                    "video_codec": media["video_codec"], "has_audio": False, "probe_source": "ffprobe"}
        provenance = {"schema": RUNNER_SCHEMA, "model": VDA_MODEL_ID, **identity,
                      "weights_revision": VDA_WEIGHTS_REVISION, "weights_sha256": VDA_WEIGHTS_SHA256,
                      "weights_license": "Apache-2.0", "runner_sha256": runner_hash,
                      "source_checksum": checksum, "settings": asdict(settings), "cache_key": key,
                      "execution_identity": execution_identity,
                      "source_media": source_media, "output_media": media,
                      "normalization": receipt["normalization"], "runtime": receipt["runtime"],
                      "inference_backend": receipt["inference_backend"], "inference_completed": True,
                      "audio_policy": "depth_silent_source_audio_retained_in_original",
                      "preprocessing": receipt["preprocessing"], "private_intermediate": True}
        return DepthResult(output, receipt["output_checksum"], metadata, provenance, key, owned)
    except BaseException as exc:
        _save_private_diagnostic(exc, config, owned)
        shutil.rmtree(owned)
        raise


def _owned_command_main() -> int:
    """親workerから直接呼ぶ映像検証process用。モデルやsite-packagesは読み込まない。"""
    import sys

    guard = activate_parent_ownership()
    try:
        command = json.loads(sys.argv[2])
        if not isinstance(command, list) or not command or any(not isinstance(item, str) for item in command):
            raise VideoDepthError("process_ownership_unavailable", "所有付きcommandが不正です。")
        return subprocess.run(command, stdin=subprocess.DEVNULL, check=False, close_fds=True).returncode
    finally:
        guard.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3 or sys.argv[1] != "--owned-command":
        raise SystemExit(2)
    raise SystemExit(_owned_command_main())
