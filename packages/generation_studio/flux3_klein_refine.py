"""CPU-side crop/edit/composite contract for the FLUX.3 Image Klein lane.

The ComfyUI Impact FaceDetailer graph is not assumed to be compatible with
Klein.  This module therefore keeps detection and the official Edit call at a
small adapter boundary.  A detector supplies a box and, when available, a
segmenter mask.  A box by itself is only used to choose the crop: the
composite mask is a conservative ellipse in that case and is never the box
itself.

The callbacks are deliberately dependency-free.  ``SubprocessFlux3KleinDetector``
is the CPU-only boundary for a separately owned portable Python/ImpactSubpack
bridge; the worker decides when a read-only readiness check permits injecting
it.  CPU tests use synthetic callbacks and mock subprocess output, and never
load Ultralytics or a diffusion model.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import math
import os
import queue
import subprocess
import threading
import time
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageChops, ImageDraw, ImageFilter

type Flux3KleinDetectionKind = Literal["face", "hand"]
type Flux3KleinMask = bytes | Image.Image
# This alias is intentionally a string because the dataclass is declared
# below; callbacks may still use it in annotations without importing a
# private adapter type.
type Flux3KleinDetectionSource = "Flux3KleinDetection | Mapping[str, Any]"
type Flux3KleinDetectorResult = Iterable[Flux3KleinDetectionSource] | None
type Flux3KleinDetector = Callable[
    [bytes, Flux3KleinDetectionKind],
    Flux3KleinDetectorResult | Awaitable[Flux3KleinDetectorResult],
]
type Flux3KleinEditCallback = Callable[
    ["Flux3KleinEditRequest"], bytes | bytearray | Awaitable[bytes | bytearray]
]

_MIME_BY_FORMAT = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
    "GIF": "image/gif",
}
_DEFAULT_FACE_PROMPT = "Refine facial details while preserving identity, pose, lighting, and the crop composition."
_DEFAULT_HAND_PROMPT = "Refine hand and finger details while preserving identity, pose, lighting, and the crop composition."
_REFINE_SCHEMA = "flux3-klein-refine/v1"
FLUX3_KLEIN_FACE_MODEL_NAME = "face_yolov8m.pt"
FLUX3_KLEIN_HAND_MODEL_NAME = "hand_yolov8s.pt"
FLUX3_KLEIN_DETECTOR_MAX_INPUT_BYTES = 64 * 1024 * 1024
FLUX3_KLEIN_DETECTOR_MAX_OUTPUT_BYTES = 8 * 1024 * 1024
FLUX3_KLEIN_DETECTOR_MAX_DETECTIONS = 128
FLUX3_KLEIN_DETECTOR_MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024
FLUX3_KLEIN_DETECTOR_SCHEMA = "flux3-klein-detector/v1"
FLUX3_KLEIN_DETECTOR_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "flux3-klein-detect.py"


class Flux3KleinRefineError(ValueError):
    """Raised for a malformed source, setting, or callback contract."""

    def __init__(self, message: str, *, code: str = "invalid_contract") -> None:
        super().__init__(message)
        self.code = code


class Flux3KleinDetectorProcessError(Flux3KleinRefineError):
    """Raised when the optional CPU detector subprocess violates its contract."""

    def __init__(self, message: str, *, code: str = "detector_process_failed") -> None:
        super().__init__(message, code=code)


@dataclass(frozen=True)
class Flux3KleinRefineSettings:
    """Opt-in settings for the CPU-safe crop/Edit/composite helper.

    Both switches are false by default.  ``crop_padding_px`` is context sent
    to the Edit callback; only the detection box is allowed to affect the
    final composite.  ``feather_px`` softens the segmenter/ellipse boundary.
    """

    face_enabled: bool = False
    hand_enabled: bool = False
    crop_padding_px: int = 24
    feather_px: int = 8
    min_confidence: float = 0.0
    max_detections: int = 32
    face_prompt: str = _DEFAULT_FACE_PROMPT
    hand_prompt: str = _DEFAULT_HAND_PROMPT

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any] | Flux3KleinRefineSettings | None,
    ) -> Flux3KleinRefineSettings:
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise Flux3KleinRefineError("FLUX3 Klein refine settings must be an object")

        def boolean(name: str, *aliases: str) -> bool:
            raw = next((value[key] for key in (name, *aliases) if key in value), False)
            if not isinstance(raw, bool):
                raise Flux3KleinRefineError(f"FLUX3 Klein refine setting {name} must be boolean")
            return raw

        def integer(name: str, default: int, minimum: int, maximum: int) -> int:
            raw = value.get(name, default)
            if type(raw) is not int or not minimum <= raw <= maximum:
                raise Flux3KleinRefineError(f"FLUX3 Klein refine setting {name} is invalid")
            return raw

        def number(name: str, default: float, minimum: float, maximum: float) -> float:
            raw = value.get(name, default)
            if isinstance(raw, bool) or not isinstance(raw, Real):
                raise Flux3KleinRefineError(f"FLUX3 Klein refine setting {name} is invalid")
            result = float(raw)
            if not math.isfinite(result) or not minimum <= result <= maximum:
                raise Flux3KleinRefineError(f"FLUX3 Klein refine setting {name} is invalid")
            return result

        def prompt(name: str, default: str) -> str:
            raw = value.get(name, default)
            if not isinstance(raw, str) or not raw.strip() or len(raw) > 2_000:
                raise Flux3KleinRefineError(f"FLUX3 Klein refine setting {name} is invalid")
            if any(ord(char) < 32 and char not in "\t\n\r" for char in raw):
                raise Flux3KleinRefineError(f"FLUX3 Klein refine setting {name} is invalid")
            return raw

        return cls(
            face_enabled=boolean("face_enabled", "face_detailer_enabled"),
            hand_enabled=boolean("hand_enabled", "hand_detailer_enabled"),
            crop_padding_px=integer("crop_padding_px", 24, 0, 512),
            feather_px=integer("feather_px", 8, 0, 128),
            min_confidence=number("min_confidence", 0.0, 0.0, 1.0),
            max_detections=integer("max_detections", 32, 1, 128),
            face_prompt=prompt("face_prompt", _DEFAULT_FACE_PROMPT),
            hand_prompt=prompt("hand_prompt", _DEFAULT_HAND_PROMPT),
        )

    @property
    def active(self) -> bool:
        return self.face_enabled or self.hand_enabled

    @property
    def enabled_kinds(self) -> tuple[Flux3KleinDetectionKind, ...]:
        return tuple(
            kind
            for kind, enabled in (("face", self.face_enabled), ("hand", self.hand_enabled))
            if enabled
        )


@dataclass(frozen=True)
class Flux3KleinDetection:
    """One detector result in source-image pixel coordinates.

    ``bbox`` selects the crop and constrains the composite.  It is never
    converted into a rectangular hard mask.  ``mask`` is an optional full-size
    segmenter mask; when absent, the helper uses a conservative soft ellipse.
    """

    kind: Flux3KleinDetectionKind
    bbox: tuple[float, float, float, float]
    mask: Flux3KleinMask | None = None
    confidence: float = 1.0
    detection_id: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"face", "hand"}:
            raise Flux3KleinRefineError("FLUX3 Klein detection kind is invalid")
        if not isinstance(self.bbox, Sequence) or isinstance(self.bbox, (str, bytes)) or len(self.bbox) != 4:
            raise Flux3KleinRefineError("FLUX3 Klein detection bbox must contain four numbers")
        coordinates: list[float] = []
        for coordinate in self.bbox:
            if isinstance(coordinate, bool) or not isinstance(coordinate, Real):
                raise Flux3KleinRefineError("FLUX3 Klein detection bbox must contain finite numbers")
            number = float(coordinate)
            if not math.isfinite(number):
                raise Flux3KleinRefineError("FLUX3 Klein detection bbox must contain finite numbers")
            coordinates.append(number)
        if coordinates[0] >= coordinates[2] or coordinates[1] >= coordinates[3]:
            raise Flux3KleinRefineError("FLUX3 Klein detection bbox is empty")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, Real):
            raise Flux3KleinRefineError("FLUX3 Klein detection confidence is invalid")
        confidence = float(self.confidence)
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise Flux3KleinRefineError("FLUX3 Klein detection confidence is invalid")
        if self.mask is not None and not isinstance(self.mask, (bytes, bytearray, Image.Image)):
            raise Flux3KleinRefineError("FLUX3 Klein detection mask is invalid")
        if self.detection_id is not None and (
            not isinstance(self.detection_id, str) or not self.detection_id.strip()
        ):
            raise Flux3KleinRefineError("FLUX3 Klein detection ID is invalid")
        object.__setattr__(self, "bbox", tuple(coordinates))
        object.__setattr__(self, "confidence", confidence)


def _windows_no_window_flag() -> int:
    """Return the hidden-process flag without importing platform state at module load."""

    return getattr(subprocess, "CREATE_NO_WINDOW", 0)


def default_flux3_klein_detector_command(
    portable_root: str | Path | None = None,
) -> tuple[str, str]:
    """Resolve the portable Python plus the repo-owned CPU bridge script.

    The model paths remain an explicit backend input because this machine's
    verified central model root is separate from the portable ComfyUI root.
    """

    configured_root = portable_root or os.environ.get("GENERATION_STUDIO_COMFY_ROOT") or os.environ.get(
        "COMFYUI_PORTABLE_ROOT"
    )
    if not configured_root:
        raise Flux3KleinDetectorProcessError(
            "ComfyUI portable root is not configured",
            code="detector_runtime_unavailable",
        )
    root = Path(configured_root).resolve()
    portable_python = root / "python_embeded" / "python.exe"
    if not portable_python.is_file():
        raise Flux3KleinDetectorProcessError(
            "portable Python executable is unavailable",
            code="detector_runtime_unavailable",
        )
    if not FLUX3_KLEIN_DETECTOR_SCRIPT.is_file():
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector bridge script is unavailable",
            code="detector_runtime_unavailable",
        )
    return str(portable_python), str(FLUX3_KLEIN_DETECTOR_SCRIPT)


def _source_dimensions(data: bytes) -> tuple[int, int]:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            return image.size
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector input image is too large",
            code="image_input_too_large",
        ) from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector input image is invalid",
            code="detector_input_invalid",
        ) from exc


def _bounded_process(
    command: Sequence[str],
    input_bytes: bytes,
    *,
    timeout_seconds: float,
    max_output_bytes: int,
) -> tuple[int, bytes]:
    """Run a hidden child while reading no more than max_output_bytes + 1."""

    try:
        process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
            creationflags=_windows_no_window_flag(),
        )
    except OSError as exc:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector process could not start",
            code="detector_process_start_failed",
        ) from exc
    if process.stdin is None or process.stdout is None:
        process.kill()
        process.wait()
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector process pipes are unavailable",
            code="detector_process_pipe_failed",
        )

    output_queue: queue.Queue[tuple[bytes | None, BaseException | None]] = queue.Queue(maxsize=1)

    def write_input() -> None:
        try:
            process.stdin.write(input_bytes)
            process.stdin.close()
            output_queue.put((None, None))
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - child termination race
            try:
                process.stdin.close()
            except OSError:
                pass
            output_queue.put((None, exc))

    reader_queue: queue.Queue[tuple[bytes | None, BaseException | None]] = queue.Queue(maxsize=1)

    def read_output() -> None:
        try:
            chunks: list[bytes] = []
            total = 0
            while total <= max_output_bytes:
                chunk = process.stdout.read(min(64 * 1024, max_output_bytes + 1 - total))
                if not chunk:
                    break
                chunks.append(chunk)
                total += len(chunk)
                if total > max_output_bytes:
                    break
            reader_queue.put((b"".join(chunks), None))
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - pipe failure race
            reader_queue.put((None, exc))

    writer = threading.Thread(target=write_input, name="flux3-detector-stdin", daemon=True)
    reader = threading.Thread(target=read_output, name="flux3-detector-stdout", daemon=True)
    writer.start()
    reader.start()
    deadline = time.monotonic() + timeout_seconds
    output: bytes | None = None
    writer_error: BaseException | None = None
    reader_error: BaseException | None = None
    timed_out = False
    exceeded = False
    while output is None and reader_error is None:
        try:
            output, reader_error = reader_queue.get(timeout=0.05)
        except queue.Empty:
            output = None
        if output is not None and len(output) > max_output_bytes:
            exceeded = True
            break
        if process.poll() is not None and output is None and reader_error is None:
            try:
                output, reader_error = reader_queue.get(timeout=0.5)
            except queue.Empty:
                reader_error = RuntimeError("detector stdout did not close")
            break
        if time.monotonic() >= deadline:
            timed_out = True
            break

    if timed_out or exceeded or reader_error is not None:
        try:
            process.kill()
        except OSError:
            pass
    try:
        remaining = max(0.0, deadline - time.monotonic())
        return_code = process.wait(timeout=1.0 if (timed_out or exceeded) else remaining)
    except subprocess.TimeoutExpired as exc:
        try:
            process.kill()
            process.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            pass
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector process timed out",
            code="detector_timeout",
        ) from exc
    writer.join(timeout=1.0)
    if output_queue.empty() is False:
        _unused_output, writer_error = output_queue.get_nowait()
    reader.join(timeout=1.0)
    if timed_out:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector process timed out",
            code="detector_timeout",
        )
    if exceeded:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output exceeds the bounded limit",
            code="detector_output_too_large",
        )
    if writer_error is not None:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector stdin failed",
            code="detector_stdin_failed",
        ) from writer_error
    if reader_error is not None or output is None:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector stdout failed",
            code="detector_stdout_failed",
        ) from reader_error
    return return_code, output


def _bridge_detections(
    stdout: bytes,
    *,
    kind: Flux3KleinDetectionKind,
    max_output_bytes: int,
    expected_size: tuple[int, int],
) -> tuple[Flux3KleinDetection, ...]:
    if len(stdout) > max_output_bytes:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output exceeds the bounded limit",
            code="detector_output_too_large",
        )
    stripped = stdout.rstrip(b"\r\n")
    trailing = stdout[len(stripped) :]
    if trailing not in {b"", b"\n", b"\r\n"} or b"\n" in stripped or b"\r" in stripped:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output newline format is invalid",
            code="detector_output_newline_invalid",
        )
    try:
        envelope = json.loads(stripped.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output is not valid JSON",
            code="detector_output_invalid",
        ) from exc
    if not isinstance(envelope, Mapping):
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output has an invalid envelope",
            code="detector_schema_invalid",
        )
    if envelope.get("schema") != FLUX3_KLEIN_DETECTOR_SCHEMA:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output schema is invalid",
            code="detector_schema_invalid",
        )
    if envelope.get("kind") != kind:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output kind is invalid",
            code="detector_kind_mismatch",
        )
    width = envelope.get("width")
    height = envelope.get("height")
    if (
        type(width) is not int
        or type(height) is not int
        or width != expected_size[0]
        or height != expected_size[1]
    ):
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output dimensions do not match the input",
            code="detector_dimensions_mismatch",
        )
    detections = envelope.get("detections")
    if not isinstance(detections, list) or len(detections) > FLUX3_KLEIN_DETECTOR_MAX_DETECTIONS:
        raise Flux3KleinDetectorProcessError(
            "FLUX3 Klein detector output has too many detections",
            code="detector_result_too_many",
        )
    result: list[Flux3KleinDetection] = []
    for item in detections:
        if not isinstance(item, Mapping):
            raise Flux3KleinDetectorProcessError(
                "FLUX3 Klein detector output has an invalid detection",
                code="detector_result_invalid",
            )
        if item.get("kind") != kind:
            raise Flux3KleinDetectorProcessError(
                "FLUX3 Klein detector output has a mismatched kind",
                code="detector_kind_mismatch",
            )
        payload = dict(item)
        mask_base64 = payload.pop("mask_png_base64", None)
        if mask_base64 is not None:
            if not isinstance(mask_base64, str):
                raise Flux3KleinDetectorProcessError(
                    "FLUX3 Klein detector mask is invalid",
                    code="detector_mask_invalid",
                )
            try:
                payload["mask"] = base64.b64decode(mask_base64, validate=True)
            except (ValueError, TypeError) as exc:
                raise Flux3KleinDetectorProcessError(
                    "FLUX3 Klein detector mask is invalid",
                    code="detector_mask_invalid",
                ) from exc
        try:
            detection = Flux3KleinDetection(**payload)
        except (TypeError, ValueError) as exc:
            raise Flux3KleinDetectorProcessError(
                "FLUX3 Klein detector output has an invalid detection",
                code="detector_result_invalid",
            ) from exc
        if detection.kind != kind:
            raise Flux3KleinDetectorProcessError(
                "FLUX3 Klein detector output has a mismatched kind",
                code="detector_kind_mismatch",
            )
        result.append(detection)
    return tuple(result)


class SubprocessFlux3KleinDetector:
    """CPU-only bridge for a separately owned Ultralytics detector process.

    The bridge does not import or load Ultralytics itself.  The configured
    command receives raw image bytes on stdin and returns a bounded JSON
    envelope on stdout.  The command is invoked without a shell and with
    ``--device cpu`` appended, so a future worker can point it at the
    portable Python/ImpactSubpack environment after a read-only readiness
    check.  Both model paths are explicit absolute ``.pt`` paths; there is no
    basename fallback.  The bridge is intentionally synchronous; the async
    refine helper moves it to a worker thread.
    """

    def __init__(
        self,
        command: Sequence[str] | None = None,
        *,
        model_by_kind: Mapping[Flux3KleinDetectionKind, str] | None = None,
        portable_root: str | Path | None = None,
        timeout_seconds: float = 120.0,
        max_input_bytes: int = FLUX3_KLEIN_DETECTOR_MAX_INPUT_BYTES,
        max_output_bytes: int = FLUX3_KLEIN_DETECTOR_MAX_OUTPUT_BYTES,
    ) -> None:
        if command is None:
            command = default_flux3_klein_detector_command(portable_root)
        if (
            not isinstance(command, Sequence)
            or isinstance(command, (str, bytes))
            or not command
            or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in command)
        ):
            raise Flux3KleinDetectorProcessError("FLUX3 Klein detector command is invalid")
        if any("cuda" in arg.casefold() or "mps" in arg.casefold() for arg in command):
            raise Flux3KleinDetectorProcessError("FLUX3 Klein detector command must be CPU-only")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, Real):
            raise Flux3KleinDetectorProcessError("FLUX3 Klein detector timeout is invalid")
        timeout = float(timeout_seconds)
        if not math.isfinite(timeout) or not 0.1 <= timeout <= 300.0:
            raise Flux3KleinDetectorProcessError("FLUX3 Klein detector timeout is invalid")
        for name, limit in (("max_input_bytes", max_input_bytes), ("max_output_bytes", max_output_bytes)):
            if type(limit) is not int or limit < 1:
                raise Flux3KleinDetectorProcessError(f"FLUX3 Klein detector {name} is invalid")
        if model_by_kind is None or set(model_by_kind) != {"face", "hand"}:
            raise Flux3KleinDetectorProcessError(
                "detector requires absolute face and hand model paths",
                code="detector_model_unavailable",
            )
        models: dict[str, str] = {}
        for kind in ("face", "hand"):
            model = model_by_kind[kind]
            if (
                not isinstance(model, str)
                or not model
                or "\x00" in model
                or not Path(model).is_absolute()
                or Path(model).suffix.casefold() != ".pt"
            ):
                raise Flux3KleinDetectorProcessError(
                    "detector model path must be an absolute .pt path",
                    code="detector_model_unavailable",
                )
            models[kind] = model
        for kind, model in models.items():
            try:
                resolved = Path(model).resolve(strict=True)
                model_size = resolved.stat().st_size
            except (OSError, RuntimeError) as exc:
                raise Flux3KleinDetectorProcessError(
                    f"{kind} detector model is unavailable",
                    code="detector_model_unavailable",
                ) from exc
            if (
                not resolved.is_file()
                or model_size < 1
                or model_size > FLUX3_KLEIN_DETECTOR_MAX_MODEL_BYTES
            ):
                raise Flux3KleinDetectorProcessError(
                    f"{kind} detector model size is invalid",
                    code="detector_model_unavailable",
                )
            models[kind] = str(resolved)
        self.command = tuple(command)
        self.model_by_kind = models
        self.timeout_seconds = timeout
        self.max_input_bytes = max_input_bytes
        self.max_output_bytes = max_output_bytes

    def __call__(self, source_bytes: bytes, kind: Flux3KleinDetectionKind) -> tuple[Flux3KleinDetection, ...]:
        if kind not in {"face", "hand"}:
            raise Flux3KleinDetectorProcessError("FLUX3 Klein detector kind is invalid")
        if not isinstance(source_bytes, (bytes, bytearray)) or not source_bytes:
            raise Flux3KleinDetectorProcessError("FLUX3 Klein detector input is empty")
        if len(source_bytes) > self.max_input_bytes:
            raise Flux3KleinDetectorProcessError("FLUX3 Klein detector input exceeds the bounded limit")
        model_path = Path(self.model_by_kind[kind])
        try:
            model_path = model_path.resolve(strict=True)
            model_size = model_path.stat().st_size
        except (OSError, RuntimeError) as exc:
            raise Flux3KleinDetectorProcessError(
                f"{kind} detector model is unavailable",
                code="detector_model_unavailable",
            ) from exc
        if (
            not model_path.is_file()
            or model_path.suffix.casefold() != ".pt"
            or model_size < 1
            or model_size > FLUX3_KLEIN_DETECTOR_MAX_MODEL_BYTES
        ):
            raise Flux3KleinDetectorProcessError(
                f"{kind} detector model is invalid",
                code="detector_model_unavailable",
            )
        command = [
            *self.command,
            "--kind",
            kind,
            "--model",
            str(model_path),
            "--device",
            "cpu",
        ]
        expected_size = _source_dimensions(bytes(source_bytes))
        return_code, stdout = _bounded_process(
            command,
            bytes(source_bytes),
            timeout_seconds=self.timeout_seconds,
            max_output_bytes=self.max_output_bytes,
        )
        if return_code == 2:
            raise Flux3KleinDetectorProcessError(
                "FLUX3 Klein detector contract failed",
                code="detector_contract_failed",
            )
        if return_code != 0:
            raise Flux3KleinDetectorProcessError(
                "FLUX3 Klein detector process returned an error",
                code="detector_process_failed",
            )
        return _bridge_detections(
            stdout,
            kind=kind,
            max_output_bytes=self.max_output_bytes,
            expected_size=expected_size,
        )


@dataclass(frozen=True)
class Flux3KleinEditRequest:
    """Payload given to the official FLUX3 Edit adapter.

    ``crop_bytes`` is the only image sent to the callback.  ``mask_png`` is a
    same-size soft mask for adapters that can use it; it is also the exact mask
    used by this module after the callback returns.  The callback may return a
    different-sized image; the compositor normalizes it to the crop dimensions.
    """

    kind: Flux3KleinDetectionKind
    bbox: tuple[float, float, float, float]
    crop_box: tuple[int, int, int, int]
    crop_bytes: bytes
    mask_png: bytes
    prompt: str
    confidence: float
    detection_id: str | None = None


@dataclass(frozen=True)
class Flux3KleinRefineResult:
    """Stable output and bounded provenance for one refine attempt."""

    content: bytes
    mime_type: str
    width: int
    height: int
    applied_count: int = 0
    applied_kinds: tuple[Flux3KleinDetectionKind, ...] = ()
    skipped: tuple[str, ...] = ()
    mask_sources: tuple[str, ...] = ()
    provenance: Mapping[str, Any] | None = None

    @property
    def output_bytes(self) -> bytes:
        return self.content

    @property
    def changed(self) -> bool:
        return self.applied_count > 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": _REFINE_SCHEMA,
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "changed": self.changed,
            "applied_count": self.applied_count,
            "applied_kinds": list(self.applied_kinds),
            "skipped": list(self.skipped),
            "mask_sources": list(self.mask_sources),
            "provenance": dict(self.provenance or {}),
        }


def _decode_image(data: bytes | bytearray, *, label: str) -> tuple[Image.Image, str]:
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise Flux3KleinRefineError(f"FLUX3 Klein {label} bytes are empty")
    try:
        with Image.open(io.BytesIO(bytes(data))) as image:
            image.load()
            width, height = image.size
            if width < 1 or height < 1:
                raise ValueError
            mime_type = _MIME_BY_FORMAT.get(image.format or "", "application/octet-stream")
            return image.convert("RGBA").copy(), mime_type
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise Flux3KleinRefineError(
            f"FLUX3 Klein {label} image is too large",
            code="image_input_too_large",
        ) from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise Flux3KleinRefineError(f"FLUX3 Klein {label} image is invalid") from exc


def _encode_png(image: Image.Image) -> bytes:
    output = io.BytesIO()
    image.save(output, format="PNG", optimize=False)
    return output.getvalue()


def _mask_image(mask: Flux3KleinMask, *, expected_size: tuple[int, int]) -> Image.Image:
    if isinstance(mask, Image.Image):
        image = mask.copy()
    else:
        try:
            with Image.open(io.BytesIO(bytes(mask))) as decoded:
                decoded.load()
                image = decoded.copy()
        except (OSError, ValueError, SyntaxError) as exc:
            raise Flux3KleinRefineError("FLUX3 Klein segmenter mask is invalid") from exc
    if image.size != expected_size:
        raise Flux3KleinRefineError("FLUX3 Klein segmenter mask dimensions do not match the source")
    return image.convert("L")


def _clip_bbox(
    bbox: Sequence[float],
    *,
    image_size: tuple[int, int],
    padding: int = 0,
) -> tuple[int, int, int, int] | None:
    if not isinstance(bbox, Sequence) or isinstance(bbox, (str, bytes)) or len(bbox) != 4:
        raise Flux3KleinRefineError("FLUX3 Klein detection bbox must contain four numbers")
    width, height = image_size
    try:
        values = tuple(float(value) for value in bbox)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Flux3KleinRefineError("FLUX3 Klein detection bbox must contain finite numbers") from exc
    if not all(math.isfinite(value) for value in values):
        raise Flux3KleinRefineError("FLUX3 Klein detection bbox must contain finite numbers")
    x0, y0, x1, y1 = values
    if x0 >= x1 or y0 >= y1:
        raise Flux3KleinRefineError("FLUX3 Klein detection bbox is empty")
    left = max(0, math.floor(x0 - padding))
    top = max(0, math.floor(y0 - padding))
    right = min(width, math.ceil(x1 + padding))
    bottom = min(height, math.ceil(y1 + padding))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def build_flux3_klein_soft_mask(
    image_size: tuple[int, int],
    bbox: Sequence[float],
    *,
    segmenter_mask: Flux3KleinMask | None = None,
    feather_px: int = 8,
) -> tuple[Image.Image, Literal["segmenter", "ellipse"]]:
    """Build a bounded soft mask and report whether segmentation was used.

    A segmentation mask is clipped to the detector box.  Without one, a
    conservative ellipse inset from the box is used.  In either case the
    returned mask is zero outside the box, so the box remains a crop/guard and
    never becomes a hard compositing mask.
    """

    if (
        not isinstance(image_size, Sequence)
        or len(image_size) != 2
        or type(image_size[0]) is not int
        or type(image_size[1]) is not int
        or image_size[0] < 1
        or image_size[1] < 1
    ):
        raise Flux3KleinRefineError("FLUX3 Klein image dimensions are invalid")
    if type(feather_px) is not int or not 0 <= feather_px <= 128:
        raise Flux3KleinRefineError("FLUX3 Klein feather size is invalid")
    clipped = _clip_bbox(bbox, image_size=image_size)
    if clipped is None:
        return Image.new("L", image_size, 0), "ellipse"
    left, top, right, bottom = clipped
    guard = Image.new("L", image_size, 0)
    ImageDraw.Draw(guard).rectangle((left, top, right - 1, bottom - 1), fill=255)

    if segmenter_mask is not None:
        mask = _mask_image(segmenter_mask, expected_size=image_size)
        source = "segmenter"
    else:
        mask = Image.new("L", image_size, 0)
        width = max(1, right - left)
        height = max(1, bottom - top)
        inset_x = max(1, round(width * 0.12))
        inset_y = max(1, round(height * 0.12))
        ellipse_box = (
            left + min(inset_x, max(0, width // 2 - 1)),
            top + min(inset_y, max(0, height // 2 - 1)),
            right - 1 - min(inset_x, max(0, width // 2 - 1)),
            bottom - 1 - min(inset_y, max(0, height // 2 - 1)),
        )
        ImageDraw.Draw(mask).ellipse(ellipse_box, fill=255)
        source = "ellipse"

    masked = ImageChops.multiply(mask, guard)
    if feather_px:
        masked = masked.filter(ImageFilter.GaussianBlur(radius=float(feather_px)))
        masked = ImageChops.multiply(masked, guard)
    return masked, source


def _coerce_detection(
    value: Flux3KleinDetectionSource,
    *,
    expected_kind: Flux3KleinDetectionKind,
) -> Flux3KleinDetection:
    if isinstance(value, Flux3KleinDetection):
        detection = value
    elif isinstance(value, Mapping):
        bbox = value.get("bbox", value.get("bbox_xyxy"))
        detection = Flux3KleinDetection(
            kind=value.get("kind", expected_kind),
            bbox=bbox,
            mask=value.get("mask", value.get("mask_png")),
            confidence=value.get("confidence", value.get("score", 1.0)),
            detection_id=value.get("detection_id", value.get("id")),
        )
    else:
        raise Flux3KleinRefineError("FLUX3 Klein detector returned an invalid detection")
    if detection.kind != expected_kind:
        raise Flux3KleinRefineError("FLUX3 Klein detector returned a mismatched detection kind")
    return detection


def _detections(
    raw: Flux3KleinDetectorResult,
    *,
    kind: Flux3KleinDetectionKind,
    settings: Flux3KleinRefineSettings,
) -> list[Flux3KleinDetection]:
    if raw is None:
        return []
    if isinstance(raw, (str, bytes, bytearray, Mapping)):
        raise Flux3KleinRefineError("FLUX3 Klein detector must return a sequence")
    try:
        values = list(raw)
    except TypeError as exc:
        raise Flux3KleinRefineError("FLUX3 Klein detector must return a sequence") from exc
    result: list[Flux3KleinDetection] = []
    for value in values:
        detection = _coerce_detection(value, expected_kind=kind)
        if detection.confidence < settings.min_confidence:
            continue
        result.append(detection)
        if len(result) >= settings.max_detections:
            break
    return result


def _request_for_detection(
    current: Image.Image,
    detection: Flux3KleinDetection,
    *,
    settings: Flux3KleinRefineSettings,
) -> tuple[Flux3KleinEditRequest, Image.Image, Image.Image, str]:
    image_size = current.size
    crop_box = _clip_bbox(
        detection.bbox,
        image_size=image_size,
        padding=settings.crop_padding_px,
    )
    if crop_box is None:
        raise Flux3KleinRefineError("FLUX3 Klein detection bbox is outside the source")
    soft_mask, mask_source = build_flux3_klein_soft_mask(
        image_size,
        detection.bbox,
        segmenter_mask=detection.mask,
        feather_px=settings.feather_px,
    )
    crop = current.crop(crop_box)
    crop_mask = soft_mask.crop(crop_box)
    if crop_mask.getbbox() is None:
        raise Flux3KleinRefineError("FLUX3 Klein detection mask is empty")
    crop_bytes = _encode_png(crop)
    mask_png = _encode_png(crop_mask)
    prompt = settings.face_prompt if detection.kind == "face" else settings.hand_prompt
    request = Flux3KleinEditRequest(
        kind=detection.kind,
        bbox=detection.bbox,
        crop_box=crop_box,
        crop_bytes=crop_bytes,
        mask_png=mask_png,
        prompt=prompt,
        confidence=detection.confidence,
        detection_id=detection.detection_id,
    )
    return request, crop, crop_mask, mask_source


def _composite_edit(
    current: Image.Image,
    crop: Image.Image,
    crop_mask: Image.Image,
    edit_bytes: bytes | bytearray,
    crop_box: tuple[int, int, int, int],
) -> Image.Image:
    edited, _mime_type = _decode_image(edit_bytes, label="Edit result")
    if edited.size != crop.size:
        edited = edited.resize(crop.size, Image.Resampling.LANCZOS)
    composite = Image.composite(edited, crop, crop_mask)
    result = current.copy()
    result.paste(composite, (crop_box[0], crop_box[1]))
    return result


def _result(
    content: bytes,
    *,
    mime_type: str,
    size: tuple[int, int],
    applied_kinds: Sequence[Flux3KleinDetectionKind] = (),
    skipped: Sequence[str] = (),
    mask_sources: Sequence[str] = (),
    settings: Flux3KleinRefineSettings,
) -> Flux3KleinRefineResult:
    kinds = tuple(applied_kinds)
    skipped_values = tuple(str(value)[:160] for value in skipped)
    masks = tuple(str(value) for value in mask_sources)
    provenance = {
        "schema": _REFINE_SCHEMA,
        "face_enabled": settings.face_enabled,
        "hand_enabled": settings.hand_enabled,
        "crop_padding_px": settings.crop_padding_px,
        "feather_px": settings.feather_px,
        "detected_or_attempted": len(kinds) + len(skipped_values),
        "applied_count": len(kinds),
        "mask_sources": list(masks),
    }
    return Flux3KleinRefineResult(
        content=content,
        mime_type=mime_type,
        width=size[0],
        height=size[1],
        applied_count=len(kinds),
        applied_kinds=kinds,
        skipped=skipped_values,
        mask_sources=masks,
        provenance=provenance,
    )


def _source_result(
    source_bytes: bytes,
    source_mime: str,
    source: Image.Image,
    settings: Flux3KleinRefineSettings,
    *,
    skipped: Sequence[str] = (),
) -> Flux3KleinRefineResult:
    return _result(
        source_bytes,
        mime_type=source_mime,
        size=source.size,
        skipped=skipped,
        settings=settings,
    )


def refine_flux3_klein_image(
    source_bytes: bytes,
    *,
    settings: Mapping[str, Any] | Flux3KleinRefineSettings | None = None,
    detector: Flux3KleinDetector | None = None,
    edit_callback: Flux3KleinEditCallback | None = None,
) -> Flux3KleinRefineResult:
    """Run the synchronous CPU contract using detector and Edit callbacks.

    Detection callbacks are called in deterministic ``face`` then ``hand``
    order and receive the original source bytes.  Edit callbacks receive one
    cropped request at a time; edits are composited sequentially. A disabled
    switch or zero detections keeps the source bytes unchanged. An enabled
    pass with a missing callback, invalid detector payload, or invalid Edit
    output raises a typed error so a worker cannot publish an apparently
    successful no-op. Use :func:`refine_flux3_klein_image_async` when the
    official Edit client is asynchronous.
    """

    config = Flux3KleinRefineSettings.from_mapping(settings)
    source_data = bytes(source_bytes) if isinstance(source_bytes, (bytes, bytearray)) else source_bytes
    source, source_mime = _decode_image(source_data, label="source")
    if not config.active:
        return _source_result(source_data, source_mime, source, config)
    if detector is None or edit_callback is None:
        raise Flux3KleinRefineError(
            "FLUX3 Klein refine callback is unavailable",
            code="callback_unavailable",
        )

    detections: list[Flux3KleinDetection] = []
    skipped: list[str] = []
    for kind in config.enabled_kinds:
        try:
            raw = detector(source_data, kind)
            if inspect.isawaitable(raw):
                raise Flux3KleinRefineError("asynchronous callback requires refine_flux3_klein_image_async")
            detections.extend(_detections(raw, kind=kind, settings=config))
        except Flux3KleinRefineError:
            raise
        except Exception as exc:
            raise Flux3KleinRefineError(
                f"FLUX3 Klein {kind} detector failed",
                code="detector_failed",
            ) from exc

    current = source.copy()
    applied_kinds: list[Flux3KleinDetectionKind] = []
    mask_sources: list[str] = []
    for detection in detections:
        try:
            request, crop, crop_mask, mask_source = _request_for_detection(
                current,
                detection,
                settings=config,
            )
            edit_bytes = edit_callback(request)
            if inspect.isawaitable(edit_bytes):
                raise Flux3KleinRefineError("asynchronous callback requires refine_flux3_klein_image_async")
            edited = _composite_edit(current, crop, crop_mask, edit_bytes, request.crop_box)
            if edited.tobytes() != current.tobytes():
                current = edited
                applied_kinds.append(detection.kind)
                mask_sources.append(mask_source)
        except Flux3KleinRefineError:
            raise
        except Exception as exc:
            raise Flux3KleinRefineError(
                f"FLUX3 Klein {detection.kind} Edit failed",
                code="edit_failed",
            ) from exc

    if current.tobytes() == source.tobytes():
        return _source_result(source_data, source_mime, source, config, skipped=skipped)
    return _result(
        _encode_png(current),
        mime_type="image/png",
        size=current.size,
        applied_kinds=applied_kinds,
        skipped=skipped,
        mask_sources=mask_sources,
        settings=config,
    )


async def _invoke_async_callback(callback: Callable[..., Any], *args: Any) -> Any:
    # Calling an async function in the worker thread only creates its
    # coroutine; the body runs when awaited below on the event loop. A sync
    # detector/Edit implementation executes entirely in the worker thread.
    result = await asyncio.to_thread(callback, *args)
    if inspect.isawaitable(result):
        return await result
    return result


async def refine_flux3_klein_image_async(
    source_bytes: bytes,
    *,
    settings: Mapping[str, Any] | Flux3KleinRefineSettings | None = None,
    detector: Flux3KleinDetector | None = None,
    edit_callback: Flux3KleinEditCallback | None = None,
) -> Flux3KleinRefineResult:
    """Async variant for a worker-owned official Edit adapter."""

    config = Flux3KleinRefineSettings.from_mapping(settings)
    source_data = bytes(source_bytes) if isinstance(source_bytes, (bytes, bytearray)) else source_bytes
    source, source_mime = _decode_image(source_data, label="source")
    if not config.active:
        return _source_result(source_data, source_mime, source, config)
    if detector is None or edit_callback is None:
        raise Flux3KleinRefineError(
            "FLUX3 Klein refine callback is unavailable",
            code="callback_unavailable",
        )

    detections: list[Flux3KleinDetection] = []
    skipped: list[str] = []
    for kind in config.enabled_kinds:
        try:
            raw = await _invoke_async_callback(detector, source_data, kind)
            detections.extend(_detections(raw, kind=kind, settings=config))
        except Flux3KleinRefineError:
            raise
        except Exception as exc:
            raise Flux3KleinRefineError(
                f"FLUX3 Klein {kind} detector failed",
                code="detector_failed",
            ) from exc

    current = source.copy()
    applied_kinds: list[Flux3KleinDetectionKind] = []
    mask_sources: list[str] = []
    for detection in detections:
        try:
            request, crop, crop_mask, mask_source = _request_for_detection(
                current,
                detection,
                settings=config,
            )
            edit_bytes = await _invoke_async_callback(edit_callback, request)
            edited = _composite_edit(current, crop, crop_mask, edit_bytes, request.crop_box)
            if edited.tobytes() != current.tobytes():
                current = edited
                applied_kinds.append(detection.kind)
                mask_sources.append(mask_source)
        except Flux3KleinRefineError:
            raise
        except Exception as exc:
            raise Flux3KleinRefineError(
                f"FLUX3 Klein {detection.kind} Edit failed",
                code="edit_failed",
            ) from exc

    if current.tobytes() == source.tobytes():
        return _source_result(source_data, source_mime, source, config, skipped=skipped)
    return _result(
        _encode_png(current),
        mime_type="image/png",
        size=current.size,
        applied_kinds=applied_kinds,
        skipped=skipped,
        mask_sources=mask_sources,
        settings=config,
    )


def refine_flux3_klein_bytes(
    source_bytes: bytes,
    *,
    settings: Mapping[str, Any] | Flux3KleinRefineSettings | None = None,
    detector: Flux3KleinDetector | None = None,
    edit_callback: Flux3KleinEditCallback | None = None,
) -> bytes:
    """Return only the content bytes for a synchronous worker caller."""

    return refine_flux3_klein_image(
        source_bytes,
        settings=settings,
        detector=detector,
        edit_callback=edit_callback,
    ).content


async def refine_flux3_klein_bytes_async(
    source_bytes: bytes,
    *,
    settings: Mapping[str, Any] | Flux3KleinRefineSettings | None = None,
    detector: Flux3KleinDetector | None = None,
    edit_callback: Flux3KleinEditCallback | None = None,
) -> bytes:
    """Return only the content bytes for an async worker caller."""

    result = await refine_flux3_klein_image_async(
        source_bytes,
        settings=settings,
        detector=detector,
        edit_callback=edit_callback,
    )
    return result.content


__all__ = [
    "FLUX3_KLEIN_DETECTOR_MAX_INPUT_BYTES",
    "FLUX3_KLEIN_DETECTOR_MAX_OUTPUT_BYTES",
    "FLUX3_KLEIN_DETECTOR_SCRIPT",
    "FLUX3_KLEIN_FACE_MODEL_NAME",
    "FLUX3_KLEIN_HAND_MODEL_NAME",
    "Flux3KleinDetection",
    "Flux3KleinDetectionKind",
    "Flux3KleinDetector",
    "Flux3KleinDetectorProcessError",
    "Flux3KleinEditCallback",
    "Flux3KleinEditRequest",
    "Flux3KleinRefineError",
    "Flux3KleinRefineResult",
    "Flux3KleinRefineSettings",
    "SubprocessFlux3KleinDetector",
    "build_flux3_klein_soft_mask",
    "default_flux3_klein_detector_command",
    "refine_flux3_klein_bytes",
    "refine_flux3_klein_bytes_async",
    "refine_flux3_klein_image",
    "refine_flux3_klein_image_async",
]
