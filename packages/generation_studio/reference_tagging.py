"""Local, optional CL Tagger v2 analysis for scoped reference assets.

This service deliberately owns no queue, persisted analysis store, image upload
route, generation setting, or external inference provider. It consumes bytes
that the API has already resolved from the scoped CAS Asset registry.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

TAGGER_ID = "cl-tagger-v2-v2_01a"
TAGGER_DISPLAY_NAME = "CL Tagger v2 v2_01a"
MODEL_REPOSITORY = "cella110n/cl_tagger_v2"
MODEL_VARIANT = "v2_01a"
MODEL_LICENSE_ID = "cl-tagger-v2-model-license-v1.0"
MODEL_LICENSE_URL = "https://huggingface.co/cella110n/cl_tagger_v2/blob/main/LICENSE.md"
MODEL_CARD_URL = "https://huggingface.co/cella110n/cl_tagger_v2"
DEFAULT_THRESHOLD = 0.55
IMAGE_SIZE = 384
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
MODEL_VISION_ENCODER_REPOSITORY = "google/siglip2-so400m-patch14-384"
MAX_IMAGE_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_RETURNED_TAGS = 2_000
MAX_CONCURRENT_ANALYSES = 1
MAX_QUEUED_ANALYSES = 1
CONFIG_FILENAME = "reference-image-tagger.json"
REQUIRED_BUNDLE_FILES = (
    "model.onnx",
    "model.onnx.data",
    "model_vocabulary.json",
    "model_tag_metrics.npz",
    "model_metadata.json",
    "model_ood_ref.npz",
)
_REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_METADATA_SIZE_KEYS = frozenset(
    {
        "image_size",
        "input_size",
        "resolution",
        "image_resolution",
        "resize_size",
        "resize",
        "size",
    }
)
_METADATA_INTERPOLATION_KEYS = frozenset(
    {
        "interpolation",
        "interpolation_method",
        "resample",
        "resampling",
        "resample_method",
        "resize_interpolation",
        "resize_mode",
        "resize",
    }
)
_METADATA_MEAN_KEYS = frozenset({"mean", "image_mean", "pixel_mean"})
_METADATA_STD_KEYS = frozenset({"std", "standard_deviation", "image_std", "pixel_std"})
_METADATA_CHANNEL_KEYS = frozenset({"channels", "num_channels", "channel_count"})


class ReferenceTaggerError(RuntimeError):
    """A safe, stable error that can be projected by the HTTP boundary."""

    def __init__(self, code: str, message: str, *, status_code: int = 503) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code


@dataclass(frozen=True)
class TagDefinition:
    index: int
    name: str
    group: str


def default_config_path(repository_root: Path) -> Path:
    override = os.environ.get("GENERATION_STUDIO_REFERENCE_TAGGER_CONFIG", "").strip()
    if override:
        return Path(override).expanduser().resolve(strict=False)
    return repository_root.resolve() / "runtime" / "generation-studio" / CONFIG_FILENAME


def _sha256_file(path: Path) -> str | None:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while chunk := handle.read(4 * 1024 * 1024):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def preprocess_reference_image(image_bytes: bytes) -> np.ndarray:
    """Apply the fixed CL preprocessing contract to in-memory source bytes."""

    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ReferenceTaggerError("invalid_image", "image bytes are empty", status_code=422)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ReferenceTaggerError(
            "image_too_large", "image exceeds the analysis size limit", status_code=413
        )

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.format not in {"PNG", "JPEG", "WEBP"}:
                raise ReferenceTaggerError(
                    "unsupported_image",
                    "only PNG, JPEG, and WebP images are supported",
                    status_code=415,
                )
            width, height = source.size
            if width < 1 or height < 1 or width * height > MAX_IMAGE_PIXELS:
                raise ReferenceTaggerError(
                    "image_dimensions_invalid",
                    "image dimensions exceed the analysis limit",
                    status_code=422,
                )
            source.load()
            oriented = ImageOps.exif_transpose(source)
            rgb = oriented.convert("RGB")
            resized = rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC)
            pixels = np.asarray(resized, dtype=np.float32) / np.float32(255.0)
    except ReferenceTaggerError:
        raise
    except Exception as exc:
        raise ReferenceTaggerError(
            "invalid_image", "image could not be decoded", status_code=422
        ) from exc

    pixels = pixels.transpose(2, 0, 1)
    mean = np.asarray(IMAGE_MEAN, dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(IMAGE_STD, dtype=np.float32).reshape(3, 1, 1)
    normalized = (pixels - mean) / std
    if normalized.shape != (3, IMAGE_SIZE, IMAGE_SIZE) or not np.isfinite(normalized).all():
        raise ReferenceTaggerError(
            "invalid_image",
            "image preprocessing did not satisfy the model input contract",
            status_code=422,
        )
    return normalized.astype(np.float32, copy=False)


def _metadata_values(
    payload: Any,
    keys: frozenset[str],
    *,
    depth: int = 0,
    include_resize_strings: bool = False,
) -> list[Any]:
    if depth > 4 or not isinstance(payload, Mapping):
        return []
    values: list[Any] = []
    for raw_key, value in payload.items():
        key = raw_key.casefold() if isinstance(raw_key, str) else ""
        if key in keys and not (
            key == "resize" and isinstance(value, str) != include_resize_strings
        ):
            values.append(value)
        if isinstance(value, Mapping):
            values.extend(
                _metadata_values(
                    value,
                    keys,
                    depth=depth + 1,
                    include_resize_strings=include_resize_strings,
                )
            )
    return values


def _metadata_size_is_expected(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value == IMAGE_SIZE
    if isinstance(value, (list, tuple)):
        if len(value) == 2:
            values = value
        elif len(value) == 3 and value[0] == 3:
            values = value[1:]
        elif len(value) == 3 and value[-1] == 3:
            values = value[:2]
        else:
            return False
        return all(
            isinstance(item, int) and not isinstance(item, bool) and item == IMAGE_SIZE
            for item in values
        )
    if isinstance(value, Mapping):
        width = value.get("width", value.get("w"))
        height = value.get("height", value.get("h"))
        return (
            isinstance(width, int)
            and not isinstance(width, bool)
            and isinstance(height, int)
            and not isinstance(height, bool)
            and width == IMAGE_SIZE
            and height == IMAGE_SIZE
        )
    return False


def _metadata_triplet_is_expected(value: Any) -> bool:
    if isinstance(value, Mapping):
        value = [value.get(key) for key in ("r", "g", "b")]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        value = [value, value, value]
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return False
    try:
        return all(
            not isinstance(item, bool)
            and math.isfinite(float(item))
            and math.isclose(float(item), 0.5, rel_tol=0.0, abs_tol=1e-9)
            for item in value
        )
    except (TypeError, ValueError, OverflowError):
        return False


def _metadata_interpolation_is_expected(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    normalized = value.strip().casefold().replace("_", "").replace("-", "")
    return normalized in {"bicubic", "image.resampling.bicubic", "image.bicubic"}


def validate_model_metadata(path: Path) -> int:
    """Validate the official three-field metadata and any explicit preprocessing values."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReferenceTaggerError(
            "model_bundle_invalid", "model preprocessing metadata is unavailable or invalid"
        ) from exc
    if not isinstance(payload, Mapping):
        raise ReferenceTaggerError(
            "model_bundle_invalid", "model preprocessing metadata is invalid"
        )

    backbone = payload.get("vision_encoder_repo")
    is_naflex = payload.get("is_naflex")
    tag_count = payload.get("num_tags")
    size_values = _metadata_values(payload, _METADATA_SIZE_KEYS)
    interpolation_values = _metadata_values(
        payload, _METADATA_INTERPOLATION_KEYS, include_resize_strings=True
    )
    mean_values = _metadata_values(payload, _METADATA_MEAN_KEYS)
    std_values = _metadata_values(payload, _METADATA_STD_KEYS)
    channel_values = _metadata_values(payload, _METADATA_CHANNEL_KEYS)
    if (
        backbone != MODEL_VISION_ENCODER_REPOSITORY
        or is_naflex is not False
        or isinstance(tag_count, bool)
        or not isinstance(tag_count, int)
        or tag_count <= 0
        or tag_count > 1_000_000
        or not all(_metadata_size_is_expected(value) for value in size_values)
        or not all(_metadata_interpolation_is_expected(value) for value in interpolation_values)
        or not all(_metadata_triplet_is_expected(value) for value in mean_values)
        or not all(_metadata_triplet_is_expected(value) for value in std_values)
        or any(value != 3 for value in channel_values)
    ):
        raise ReferenceTaggerError(
            "model_bundle_invalid",
            "model metadata does not match the fixed encoder, tag count, and preprocessing contract",
        )

    return tag_count


def normalize_group(value: Any) -> str:
    """Map the published vocabulary group into the shared semantic labels."""

    if not isinstance(value, str):
        return "other"
    raw = " ".join(value.strip().casefold().replace("_", " ").split())
    aliases = {
        "general tags": "general",
        "characters": "character",
        "character tags": "character",
        "ratings": "rating",
        "copyrights": "copyright",
        "metadata": "meta",
        "quality tags": "quality",
    }
    raw = aliases.get(raw, raw)
    return (
        raw
        if raw in {"general", "character", "rating", "copyright", "meta", "quality"}
        else "other"
    )


def load_vocabulary(path: Path, *, expected_count: int) -> tuple[TagDefinition, ...]:
    """Load and validate the published reciprocal vocabulary mappings."""

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ReferenceTaggerError(
            "model_bundle_invalid", "tag vocabulary is unavailable or invalid"
        ) from exc
    if not isinstance(payload, Mapping):
        raise ReferenceTaggerError("model_bundle_invalid", "tag vocabulary is invalid")
    forward = payload.get("tag_to_idx")
    reverse = payload.get("idx_to_tag")
    category_map = payload.get("tag_to_category")
    categories = payload.get("categories")
    if (
        not isinstance(forward, Mapping)
        or not isinstance(reverse, Mapping)
        or not isinstance(category_map, Mapping)
        or not isinstance(categories, Mapping)
    ):
        raise ReferenceTaggerError("model_bundle_invalid", "tag vocabulary is incomplete")
    try:
        if any(
            not isinstance(name, str) or isinstance(index, bool) or not isinstance(index, int)
            for name, index in forward.items()
        ):
            raise ValueError("invalid forward vocabulary entry")
        by_index = {index: name for name, index in forward.items()}
        reverse_map: dict[int, Any] = {}
        for index, name in reverse.items():
            if isinstance(index, bool) or not isinstance(index, (str, int)):
                raise TypeError("invalid reverse vocabulary index")
            reverse_map[int(index)] = name
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReferenceTaggerError(
            "model_bundle_invalid", "tag vocabulary indices are invalid"
        ) from exc
    if (
        len(by_index) != expected_count
        or set(by_index) != set(range(expected_count))
        or set(reverse_map) != set(by_index)
        or len(reverse_map) != expected_count
        or len(category_map) != expected_count
        or set(category_map) != set(by_index.values())
    ):
        raise ReferenceTaggerError(
            "model_bundle_invalid", "tag vocabulary length does not match official metadata"
        )
    if any(not isinstance(name, str) or not name.strip() for name in by_index.values()):
        raise ReferenceTaggerError("model_bundle_invalid", "tag vocabulary contains an empty label")
    if any(reverse_map[index] != by_index[index] for index in by_index):
        raise ReferenceTaggerError("model_bundle_invalid", "tag vocabulary mappings disagree")
    category_membership: dict[str, str] = {}
    category_names: set[str] = set()
    for raw_group, names in categories.items():
        group = normalize_group(raw_group)
        if (
            group == "other"
            or group in category_names
            or not isinstance(names, list)
            or any(not isinstance(name, str) for name in names)
        ):
            raise ReferenceTaggerError("model_bundle_invalid", "tag categories are invalid")
        category_names.add(group)
        for name in names:
            if name in category_membership:
                raise ReferenceTaggerError(
                    "model_bundle_invalid", "tag appears in multiple category lists"
                )
            category_membership[name] = group
    if category_names != {"general", "character", "copyright", "meta", "rating", "quality"} or set(
        category_membership
    ) != set(by_index.values()):
        raise ReferenceTaggerError("model_bundle_invalid", "tag category lists are incomplete")
    tags: list[TagDefinition] = []
    for index in range(expected_count):
        name = by_index[index]
        group = normalize_group(category_map.get(name))
        if group not in category_names or category_membership.get(name) != group:
            raise ReferenceTaggerError(
                "model_bundle_invalid", "tag category mapping is inconsistent"
            )
        tags.append(TagDefinition(index=index, name=name, group=group))
    return tuple(tags)


def stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float32)
    result = np.empty_like(values, dtype=np.float32)
    positive = values >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    negative = np.exp(values[~positive])
    result[~positive] = negative / (1.0 + negative)
    if not np.isfinite(result).all():
        raise ReferenceTaggerError("inference_failed", "model returned invalid scores")
    return result


def _valid_batch_dimension(value: Any) -> bool:
    return (
        value is None
        or (type(value) is int and value == 1)
        or (isinstance(value, str) and bool(value.strip()))
    )


def _fixed_dimension_matches(value: Any, expected: int) -> bool:
    return type(value) is int and value == expected


def select_predictions(
    probabilities: Sequence[float],
    tags: Sequence[TagDefinition],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    include_group_labels: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]], bool]:
    """Return deterministic, thresholded Danbooru predictions and optional groups."""

    if (
        isinstance(threshold, bool)
        or not math.isfinite(float(threshold))
        or not 0.0 <= float(threshold) <= 1.0
    ):
        raise ReferenceTaggerError(
            "invalid_threshold", "threshold must be between 0 and 1", status_code=422
        )
    if len(probabilities) != len(tags):
        raise ReferenceTaggerError("inference_failed", "model output does not match its vocabulary")
    candidates: list[tuple[int, str, str, float]] = []
    for tag, raw_score in zip(tags, probabilities, strict=True):
        score = float(raw_score)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ReferenceTaggerError("inference_failed", "model returned an invalid score")
        if score >= threshold:
            candidates.append((tag.index, tag.name, tag.group, score))
    candidates.sort(key=lambda item: (-item[3], item[0]))
    truncated = len(candidates) > MAX_RETURNED_TAGS
    candidates = candidates[:MAX_RETURNED_TAGS]
    predictions: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for _index, name, group, score in candidates:
        item: dict[str, Any] = {"tag": name, "confidence": float(score)}
        if include_group_labels:
            item["group"] = group
            grouped.setdefault(group, []).append({"tag": name, "confidence": float(score)})
        predictions.append(item)
    return predictions, grouped if include_group_labels else {}, truncated


class ReferenceImageTaggerService:
    """Lazy CPU-only loader for the one user-selected v2_01a model."""

    def __init__(
        self,
        repository_root: Path,
        *,
        config_path: Path | None = None,
        runtime_loader: Any | None = None,
    ) -> None:
        self.repository_root = repository_root.resolve()
        self.config_path = config_path or default_config_path(self.repository_root)
        self.runtime_loader = runtime_loader
        self._lock = threading.Lock()
        # The ONNX session is intentionally process-local and CPU-only. Keep
        # one active analysis and one bounded waiter so an async API burst
        # cannot create an unbounded threadpool backlog.
        self._analysis_gate = threading.BoundedSemaphore(MAX_CONCURRENT_ANALYSES)
        self._analysis_queue = threading.BoundedSemaphore(
            MAX_CONCURRENT_ANALYSES + MAX_QUEUED_ANALYSES
        )
        self._loaded: (
            tuple[
                Any,
                tuple[TagDefinition, ...],
                str,
                tuple[tuple[str, str], ...],
                str,
            ]
            | None
        ) = None

    def _read_config(self) -> dict[str, Any] | None:
        try:
            payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError, json.JSONDecodeError):
            return {"_invalid": True}
        return dict(payload) if isinstance(payload, Mapping) else {"_invalid": True}

    def _validated_bundle(
        self, *, verify_hashes: bool = False
    ) -> tuple[dict[str, Any], Path] | None:
        config = self._read_config()
        if config is None or config.get("_invalid"):
            return None
        revision = config.get("resolvedRevision")
        bundle_value = config.get("bundlePath")
        files = config.get("files")
        license_record = config.get("license")
        if (
            config.get("schemaVersion") != 1
            or config.get("taggerId") != TAGGER_ID
            or config.get("repository") != MODEL_REPOSITORY
            or config.get("variant") != MODEL_VARIANT
            or not isinstance(revision, str)
            or _REVISION_RE.fullmatch(revision) is None
            or not isinstance(bundle_value, str)
            or not isinstance(files, Mapping)
            or not isinstance(license_record, Mapping)
            or license_record.get("id") != MODEL_LICENSE_ID
            or not isinstance(license_record.get("acceptedAt"), str)
        ):
            return None
        try:
            bundle = Path(bundle_value).resolve(strict=True)
        except (OSError, RuntimeError):
            return None
        parts = [part.casefold() for part in bundle.parts]
        if (
            len(parts) < 4
            or parts[-1] != MODEL_VARIANT
            or parts[-2] != revision
            or parts[-3] != "snapshots"
            or parts[-4] != "models--cella110n--cl_tagger_v2"
        ):
            return None
        for name in (*REQUIRED_BUNDLE_FILES, "LICENSE.md"):
            if name == "LICENSE.md":
                file_path = bundle.parent / name
            else:
                file_path = bundle / name
            entry = files.get(name)
            if not isinstance(entry, Mapping):
                return None
            expected_size = entry.get("size")
            expected_sha256 = entry.get("sha256")
            if (
                isinstance(expected_size, bool)
                or not isinstance(expected_size, int)
                or expected_size <= 0
            ):
                return None
            if (
                not isinstance(expected_sha256, str)
                or _SHA256_RE.fullmatch(expected_sha256.casefold()) is None
            ):
                return None
            try:
                if not file_path.is_file() or file_path.stat().st_size != expected_size:
                    return None
            except OSError:
                return None
            if name == "model_metadata.json":
                try:
                    validate_model_metadata(file_path)
                except ReferenceTaggerError:
                    return None
            if verify_hashes:
                digest = _sha256_file(file_path)
                if digest is None:
                    return None
                if digest != expected_sha256.casefold():
                    return None
        return config, bundle

    def capabilities(self) -> dict[str, Any]:
        validated = self._validated_bundle()
        if validated is None:
            config = self._read_config()
            if config is None:
                reason = "model_bundle_missing"
            elif config.get("state") == "provisioning":
                reason = "model_provisioning_incomplete"
            else:
                reason = "model_bundle_invalid"
            revision = None
            installed = False
        else:
            config, _bundle = validated
            reason = None
            revision = config["resolvedRevision"]
            installed = True
        runtime_available = (
            self.runtime_loader is not None or importlib.util.find_spec("onnxruntime") is not None
        )
        if installed and not runtime_available:
            reason = "onnxruntime_not_installed"
        return {
            "taggerId": TAGGER_ID,
            "displayName": TAGGER_DISPLAY_NAME,
            "repository": MODEL_REPOSITORY,
            "variant": MODEL_VARIANT,
            "provisional": True,
            "resolvedRevision": revision,
            "defaultThreshold": DEFAULT_THRESHOLD,
            "thresholdRange": {"minimum": 0.0, "maximum": 1.0},
            "supportedProvider": "cpu",
            "supportsCharacterTags": True,
            "supportsRatingTags": True,
            "supportsGroupLabels": True,
            "installed": installed,
            "runtimeAvailable": runtime_available,
            "available": installed and runtime_available,
            "unavailableReason": reason,
            "license": {
                "id": MODEL_LICENSE_ID,
                "url": MODEL_LICENSE_URL,
                "modelCardUrl": MODEL_CARD_URL,
                "acceptanceRequiredForEachAnalysis": True,
                "attribution": "cella110n",
                "usageNotice": (
                    "Tagger outputs are advisory labels. Do not use them as factual or legal claims "
                    "against third parties or to assert rights over the model or its outputs."
                ),
                "disclaimer": "The licensor accepts no responsibility for uses of model outputs.",
            },
        }

    def _load_runtime(self) -> tuple[Any, tuple[TagDefinition, ...], str]:
        with self._lock:
            # Check the small manifest and bundle metadata before deciding
            # whether a runtime load is needed. Hash the multi-gigabyte model
            # data only when creating a new ONNX session, not on each image.
            validated = self._validated_bundle()
            if validated is None:
                self._loaded = None
                raise ReferenceTaggerError(
                    "model_bundle_unavailable", "the selected model bundle is not installed"
                )
            config, bundle = validated
            file_signature = tuple(
                sorted(
                    (name, str(entry.get("sha256", "")).casefold())
                    for name, entry in config["files"].items()
                    if isinstance(entry, Mapping)
                )
            )
            bundle_path = str(bundle)
            if (
                self._loaded is not None
                and self._loaded[2] == config["resolvedRevision"]
                and self._loaded[3] == file_signature
                and self._loaded[4] == bundle_path
            ):
                return self._loaded[:3]
            self._loaded = None
            validated = self._validated_bundle(verify_hashes=True)
            if validated is None:
                raise ReferenceTaggerError(
                    "model_bundle_unavailable", "the selected model bundle is not installed"
                )
            config, bundle = validated
            file_signature = tuple(
                sorted(
                    (name, str(entry.get("sha256", "")).casefold())
                    for name, entry in config["files"].items()
                    if isinstance(entry, Mapping)
                )
            )
            bundle_path = str(bundle)
            try:
                tag_count = validate_model_metadata(bundle / "model_metadata.json")
                tags = load_vocabulary(bundle / "model_vocabulary.json", expected_count=tag_count)
                if self.runtime_loader is None:
                    ort = importlib.import_module("onnxruntime")
                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 1
                    options.inter_op_num_threads = 1
                    session = ort.InferenceSession(
                        str(bundle / "model.onnx"),
                        sess_options=options,
                        providers=["CPUExecutionProvider"],
                    )
                else:
                    session = self.runtime_loader(bundle)
                self._validate_session(session, len(tags))
            except ReferenceTaggerError:
                raise
            except Exception as exc:
                raise ReferenceTaggerError(
                    "model_load_failed", "the selected CPU model could not be loaded"
                ) from exc
            self._loaded = (
                session,
                tags,
                str(config["resolvedRevision"]),
                file_signature,
                bundle_path,
            )
            return self._loaded[:3]

    @staticmethod
    def _validate_session(session: Any, tag_count: int) -> None:
        inputs = list(session.get_inputs())
        outputs = list(session.get_outputs())
        if (
            len(inputs) != 1
            or getattr(inputs[0], "name", None) != "pixel_values"
            or getattr(inputs[0], "type", None) != "tensor(float)"
        ):
            raise ReferenceTaggerError("model_bundle_invalid", "model input contract is invalid")
        shape = getattr(inputs[0], "shape", None)
        if (
            not isinstance(shape, (list, tuple))
            or len(shape) != 4
            or not _valid_batch_dimension(shape[0])
            or any(
                not _fixed_dimension_matches(actual, expected)
                for actual, expected in zip(shape[1:], (3, IMAGE_SIZE, IMAGE_SIZE), strict=True)
            )
        ):
            raise ReferenceTaggerError("model_bundle_invalid", "model input dimensions are invalid")
        if (
            len(outputs) != 1
            or getattr(outputs[0], "name", None) != "logits"
            or getattr(outputs[0], "type", None) != "tensor(float)"
        ):
            raise ReferenceTaggerError("model_bundle_invalid", "model output contract is invalid")
        output_shape = getattr(outputs[0], "shape", None)
        if (
            not isinstance(output_shape, (list, tuple))
            or len(output_shape) != 2
            or not _valid_batch_dimension(output_shape[0])
        ):
            raise ReferenceTaggerError(
                "model_bundle_invalid", "model output dimensions are invalid"
            )
        if not _fixed_dimension_matches(output_shape[1], tag_count):
            raise ReferenceTaggerError(
                "model_bundle_invalid", "model output does not match its vocabulary"
            )

    def _analyze_image_bytes(
        self,
        image_bytes: bytes,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        include_group_labels: bool = True,
    ) -> dict[str, Any]:
        pixels = preprocess_reference_image(image_bytes)
        session, tags, revision = self._load_runtime()
        try:
            logits = session.run(
                ["logits"],
                {"pixel_values": pixels[np.newaxis, ...]},
            )
        except Exception as exc:
            raise ReferenceTaggerError("inference_failed", "CPU tag analysis failed") from exc
        if not logits:
            raise ReferenceTaggerError("inference_failed", "model returned no scores")
        values = np.asarray(logits[0], dtype=np.float32)
        if (
            values.ndim != 2
            or values.shape[0] != 1
            or values.shape[1] != len(tags)
            or not np.isfinite(values).all()
        ):
            raise ReferenceTaggerError(
                "inference_failed", "model returned scores with an invalid shape"
            )
        probabilities = stable_sigmoid(values[0])
        predictions, groups, truncated = select_predictions(
            probabilities,
            tags,
            threshold=threshold,
            include_group_labels=include_group_labels,
        )
        return {
            "model": {
                "taggerId": TAGGER_ID,
                "variant": MODEL_VARIANT,
                "resolvedRevision": revision,
                "provider": "cpu",
            },
            "threshold": float(threshold),
            "tags": predictions,
            "groups": groups if include_group_labels else None,
            "truncated": truncated,
        }

    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        include_group_labels: bool = True,
    ) -> dict[str, Any]:
        """Run one bounded analysis from either sync or threadpool callers."""

        if not self._analysis_queue.acquire(blocking=False):
            raise ReferenceTaggerError(
                "reference_tagger_busy",
                "the reference tag analysis queue is full",
                status_code=429,
            )
        try:
            self._analysis_gate.acquire()
            try:
                return self._analyze_image_bytes(
                    image_bytes,
                    threshold=threshold,
                    include_group_labels=include_group_labels,
                )
            finally:
                self._analysis_gate.release()
        finally:
            self._analysis_queue.release()

    async def analyze_image_bytes_async(
        self,
        image_bytes: bytes,
        *,
        threshold: float = DEFAULT_THRESHOLD,
        include_group_labels: bool = True,
    ) -> dict[str, Any]:
        """Async-safe entrypoint; sync work stays off the event loop."""

        return await asyncio.to_thread(
            self.analyze_image_bytes,
            image_bytes,
            threshold=threshold,
            include_group_labels=include_group_labels,
        )


__all__ = [
    "DEFAULT_THRESHOLD",
    "MAX_CONCURRENT_ANALYSES",
    "MAX_IMAGE_BYTES",
    "MAX_QUEUED_ANALYSES",
    "MODEL_LICENSE_ID",
    "MODEL_LICENSE_URL",
    "MODEL_REPOSITORY",
    "MODEL_VARIANT",
    "TAGGER_ID",
    "ReferenceImageTaggerService",
    "ReferenceTaggerError",
    "load_vocabulary",
    "normalize_group",
    "preprocess_reference_image",
    "select_predictions",
    "stable_sigmoid",
    "validate_model_metadata",
]
