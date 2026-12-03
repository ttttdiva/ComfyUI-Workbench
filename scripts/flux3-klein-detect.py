#!/usr/bin/env python
"""CPU-only Ultralytics bridge for the FLUX.3 Klein refine contract.

The caller sends one encoded image to stdin and receives one bounded JSON
envelope on stdout.  The model path must be an existing local ``.pt`` file;
this bridge never downloads, installs, updates, or resolves a model by name.
The bbox models intentionally return boxes only.  The Klein compositor uses
its conservative ellipse soft mask when a segmenter mask is absent.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import math
import os
import sys
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from PIL import Image

DETECTOR_SCHEMA = "flux3-klein-detector/v1"
MAX_INPUT_BYTES = 64 * 1024 * 1024
MAX_OUTPUT_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_DIMENSION = 16_384
MAX_DETECTIONS = 128
MODEL_MAX_BYTES = 2 * 1024 * 1024 * 1024
_LOGGER = logging.getLogger("flux3_klein_detect")


class DetectorContractError(ValueError):
    """Raised when the local detector boundary is malformed or unavailable."""

    def __init__(self, message: str, *, code: str = "detector_contract_invalid") -> None:
        super().__init__(message)
        self.code = code


def _configure_ultralytics_environment() -> None:
    """Keep Ultralytics settings local and disable install/online side effects."""

    repo_root = Path(__file__).resolve().parents[1]
    os.environ["YOLO_CONFIG_DIR"] = str(repo_root / ".runtime" / "flux3-klein-detector")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_VERBOSE"] = "false"


def validate_model_path(model_path: str | Path) -> Path:
    """Validate an absolute local YOLO model before importing or loading YOLO."""

    candidate = Path(model_path)
    if not candidate.is_absolute():
        raise DetectorContractError("model path must be absolute")
    if candidate.suffix.casefold() != ".pt":
        raise DetectorContractError("model path must use the .pt extension")
    try:
        resolved = candidate.resolve(strict=True)
        stat = resolved.stat()
    except (OSError, RuntimeError) as exc:
        raise DetectorContractError("model file is unavailable") from exc
    if not resolved.is_file() or stat.st_size < 1 or stat.st_size > MODEL_MAX_BYTES:
        raise DetectorContractError("model file size is outside the supported range")
    return resolved


def _decode_image(data: bytes) -> Image.Image:
    if not isinstance(data, bytes) or not data:
        raise DetectorContractError("stdin image is empty")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                if (
                    width < 1
                    or height < 1
                    or max(width, height) > MAX_IMAGE_DIMENSION
                    or width * height > MAX_IMAGE_PIXELS
                    or getattr(image, "n_frames", 1) != 1
                ):
                    raise DetectorContractError("stdin image dimensions are unsupported")
                image.load()
                return image.convert("RGB").copy()
    except DetectorContractError:
        raise
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise DetectorContractError("stdin image is too large", code="image_input_too_large") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise DetectorContractError("stdin image is invalid", code="image_input_invalid") from exc


def read_stdin_image(stream: Any = None) -> bytes:
    """Read a bounded raw image payload without treating it as text."""

    source = stream or sys.stdin.buffer
    data = source.read(MAX_INPUT_BYTES + 1)
    if not isinstance(data, bytes) or len(data) > MAX_INPUT_BYTES:
        raise DetectorContractError("stdin image exceeds the bounded limit")
    return data


def _row_values(value: Any) -> list[float]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise DetectorContractError("detector bbox row is invalid")
    try:
        numbers = [float(item) for item in value]
    except (TypeError, ValueError, OverflowError) as exc:
        raise DetectorContractError("detector bbox row is invalid") from exc
    if len(numbers) != 4 or not all(math.isfinite(item) for item in numbers):
        raise DetectorContractError("detector bbox row is invalid")
    if numbers[0] >= numbers[2] or numbers[1] >= numbers[3]:
        raise DetectorContractError("detector bbox row is empty")
    return numbers


def _scalar(value: Any) -> float:
    if hasattr(value, "item"):
        value = value.item()
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise DetectorContractError("detector confidence is invalid") from exc
    if not math.isfinite(result) or not 0.0 <= result <= 1.0:
        raise DetectorContractError("detector confidence is invalid")
    return result


def _result_rows(result: Any, *, kind: str) -> list[dict[str, Any]]:
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return []
    xyxy = getattr(boxes, "xyxy", None)
    confidences = getattr(boxes, "conf", None)
    if xyxy is None or confidences is None:
        raise DetectorContractError("detector result is missing bbox/confidence tensors")
    if hasattr(xyxy, "tolist"):
        xyxy = xyxy.tolist()
    if hasattr(confidences, "tolist"):
        confidences = confidences.tolist()
    if not isinstance(xyxy, Sequence) or not isinstance(confidences, Sequence):
        raise DetectorContractError("detector result tensors are invalid")
    if len(xyxy) != len(confidences):
        raise DetectorContractError("detector bbox/confidence lengths disagree")
    rows: list[dict[str, Any]] = []
    for index, (box, confidence) in enumerate(zip(xyxy, confidences, strict=True)):
        rows.append(
            {
                "kind": kind,
                "bbox": _row_values(box),
                "confidence": _scalar(confidence),
                "detection_id": f"{kind}-{index}",
            }
        )
        if len(rows) >= MAX_DETECTIONS:
            break
    return rows


def detect_image_bytes(
    image_bytes: bytes,
    *,
    kind: str,
    model_path: str | Path,
    device: str = "cpu",
    yolo_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Validate, load, and run one local CPU detector.

    ``yolo_factory`` is a test seam.  Leaving it as ``None`` imports
    ``ultralytics.YOLO`` only after the model path and input image pass all
    local validation checks.
    """

    if kind not in {"face", "hand"}:
        raise DetectorContractError("detector kind is invalid")
    if device != "cpu":
        raise DetectorContractError("detector device must be cpu")
    validated_model = validate_model_path(model_path)
    image = _decode_image(image_bytes)
    if yolo_factory is None:
        _configure_ultralytics_environment()
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise DetectorContractError("ultralytics is unavailable in the portable environment") from exc
        yolo_factory = YOLO
    try:
        model = yolo_factory(str(validated_model))
        predictions = model.predict(source=image, device="cpu", verbose=False)
    except DetectorContractError:
        raise
    except Exception as exc:
        raise DetectorContractError("CPU detector inference failed") from exc
    if predictions is None:
        predictions = []
    if not isinstance(predictions, Sequence):
        raise DetectorContractError("detector result is not a sequence")
    detections: list[dict[str, Any]] = []
    for result in predictions:
        detections.extend(_result_rows(result, kind=kind))
        if len(detections) >= MAX_DETECTIONS:
            detections = detections[:MAX_DETECTIONS]
            break
    return {
        "schema": DETECTOR_SCHEMA,
        "kind": kind,
        "width": image.width,
        "height": image.height,
        "detections": detections,
    }


def encode_result(payload: Mapping[str, Any]) -> bytes:
    """Serialize the detector envelope and enforce the stdout bound."""

    try:
        encoded = json.dumps(
            dict(payload),
            ensure_ascii=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise DetectorContractError("detector result cannot be serialized") from exc
    if b"\n" in encoded or b"\r" in encoded:
        raise DetectorContractError("detector result contains an invalid newline")
    if len(encoded) + 1 > MAX_OUTPUT_BYTES:
        raise DetectorContractError("detector result exceeds the bounded limit")
    return encoded + b"\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("face", "hand"), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        # Keep any CUDA runtime from becoming visible to the child detector;
        # the CLI still validates and passes device=cpu explicitly.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        payload = detect_image_bytes(
            read_stdin_image(),
            kind=args.kind,
            model_path=args.model,
            device=args.device,
        )
        sys.stdout.buffer.write(encode_result(payload))
        sys.stdout.buffer.flush()
        return 0
    except DetectorContractError as exc:
        _LOGGER.error("detector_contract_failed code=%s", exc.code)
        return 2
    except Exception as exc:  # noqa: BLE001 - sanitize unexpected runtime errors to a bounded code
        _LOGGER.error("detector_failed code=%s", type(exc).__name__)
        return 1


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.ERROR)
    raise SystemExit(main())
