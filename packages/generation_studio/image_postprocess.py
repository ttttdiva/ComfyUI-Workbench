"""通常画像生成のserver-owned後処理。

検出器は ``71_ManualImageCensor`` が所有する。73側は入力画像を71へ渡し、
返されたmaskを既存の ``image_tools`` のmosaic実装へ渡すだけに留める。
後処理が有効なRunでは、後処理が完了するまで元画像をCASへ公開しない。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError

from .auto_censor import AutoCensorError, detect_mask
from .image_tools import (
    ImageToolSnapshot,
    apply_image_tool,
    normalize_mask_bytes,
)

AUTO_MOSAIC_FAILURE_CODE = "auto_mosaic_detection_failed"
AUTO_MOSAIC_APPLY_FAILURE_CODE = "auto_mosaic_apply_failed"
AUTO_MOSAIC_NO_MASK = "no_mask"
AUTO_MOSAIC_DISABLED = "disabled"
AUTO_MOSAIC_APPLIED = "applied"
_PRESET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
_NO_MASK_CODES = frozenset(
    {
        "no_detection",
        "no_detections",
        "no_mask",
        "empty_mask",
        "nothing_detected",
        "not_detected",
    }
)


class ImagePostprocessError(Exception):
    """A bounded, secret-free failure from generated-image postprocessing."""

    def __init__(self, code: str, message: str = "image postprocess failed") -> None:
        self.code = code if code in {AUTO_MOSAIC_FAILURE_CODE, AUTO_MOSAIC_APPLY_FAILURE_CODE} else AUTO_MOSAIC_FAILURE_CODE
        self.lease: Any | None = None
        super().__init__(message)


@dataclass(frozen=True)
class AutoMosaicSettings:
    """Immutable worker-facing settings for the optional auto-mosaic stage."""

    enabled: bool = False
    preset_id: str = "default"
    block_size: int = 16


@dataclass(frozen=True)
class ImagePostprocessResult:
    """Generated image bytes plus durable-safe stage facts."""

    content: bytes
    mime_type: str
    width: int | None
    height: int | None
    status: Literal["disabled", "no_mask", "applied"]
    original_checksum: str
    output_checksum: str
    step_order: tuple[str, ...]
    provenance: Mapping[str, Any]

    @property
    def changed(self) -> bool:
        return self.original_checksum != self.output_checksum


def _settings_envelope(request_json: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Find the explicit auto-mosaic envelope without inheriting other stages."""

    candidates: list[Any] = []
    if "auto_mosaic_enabled" in request_json:
        candidates.append({"enabled": request_json["auto_mosaic_enabled"]})
    for key in ("auto_mosaic", "auto_mosaic_settings"):
        if key in request_json:
            candidates.append(request_json[key])
    postprocess = request_json.get("image_postprocess")
    if isinstance(postprocess, Mapping) and "auto_mosaic" in postprocess:
        candidates.append(postprocess["auto_mosaic"])
    selection = request_json.get("image_selection")
    if isinstance(selection, Mapping):
        settings = selection.get("settings")
        if isinstance(settings, Mapping):
            if "auto_mosaic_enabled" in settings:
                candidates.append({"enabled": settings["auto_mosaic_enabled"]})
            for key in ("auto_mosaic", "auto_mosaic_settings"):
                if key in settings:
                    candidates.append(settings[key])
    generation_settings = request_json.get("generation_settings")
    if isinstance(generation_settings, Mapping):
        if "auto_mosaic_enabled" in generation_settings:
            candidates.append({"enabled": generation_settings["auto_mosaic_enabled"]})
        for key in ("auto_mosaic", "auto_mosaic_settings"):
            if key in generation_settings:
                candidates.append(generation_settings[key])

    # A flat boolean is the canonical compact form.  The first explicit
    # top-level value wins over compatibility envelopes below it.
    if not candidates:
        return None
    value = candidates[0]
    if isinstance(value, bool):
        return {"enabled": value}
    if not isinstance(value, Mapping):
        raise TypeError("auto_mosaic settings must be a boolean or object")
    return value


def resolve_auto_mosaic_settings(request_json: Mapping[str, Any] | None) -> AutoMosaicSettings:
    """Resolve only the explicit auto-mosaic control.

    Detailer, Hires, upscale, and other generation controls are intentionally
    ignored.  Missing settings are therefore always equivalent to disabled.
    """

    if not isinstance(request_json, Mapping):
        return AutoMosaicSettings()
    envelope = _settings_envelope(request_json)
    if envelope is None:
        return AutoMosaicSettings()

    raw_enabled = envelope.get("enabled", False)
    if not isinstance(raw_enabled, bool):
        raise TypeError("auto_mosaic.enabled must be a boolean")
    raw_preset = envelope.get("preset_id", envelope.get("preset", "default"))
    if not isinstance(raw_preset, str) or not _PRESET_ID.fullmatch(raw_preset.strip()):
        raise ValueError("auto_mosaic.preset_id is invalid")
    raw_block = envelope.get("block_size", envelope.get("mosaic_block_size", 16))
    if isinstance(raw_block, bool) or not isinstance(raw_block, int) or not 2 <= raw_block <= 256:
        raise ValueError("auto_mosaic.block_size is invalid")
    return AutoMosaicSettings(
        enabled=raw_enabled,
        preset_id=raw_preset.strip(),
        block_size=raw_block,
    )


def _source_dimensions(content: bytes) -> tuple[int, int]:
    try:
        with Image.open(BytesIO(content)) as opened:
            opened.load()
            if opened.width <= 0 or opened.height <= 0:
                raise ValueError("image dimensions are invalid")
            return opened.width, opened.height
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE, "auto mosaic source is invalid") from exc


def _mask_has_selection(mask_bytes: bytes, expected_size: tuple[int, int]) -> bool:
    try:
        with Image.open(BytesIO(mask_bytes)) as opened:
            opened.load()
            if opened.size != expected_size:
                raise ValueError("auto mosaic mask dimensions do not match the image")
            return opened.convert("L").getbbox() is not None
    except ImagePostprocessError:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE, "auto mosaic mask is invalid") from exc


def _empty_result(
    content: bytes,
    mime_type: str,
    *,
    status: Literal["disabled", "no_mask"],
    original_checksum: str,
    dimensions: tuple[int, int] | None = None,
    preset_id: str | None = None,
    block_size: int | None = None,
) -> ImagePostprocessResult:
    if dimensions is None and status == AUTO_MOSAIC_DISABLED:
        width = height = None
    elif dimensions is None:
        width, height = _source_dimensions(content)
    else:
        width, height = dimensions
        if (
            isinstance(width, bool)
            or isinstance(height, bool)
            or not isinstance(width, int)
            or not isinstance(height, int)
            or width <= 0
            or height <= 0
        ):
            raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE, "auto mosaic dimensions are invalid")
    details: dict[str, Any] = {
        "operation": "auto_mosaic",
        "status": status,
        "source_checksum": original_checksum,
        "output_checksum": original_checksum,
        "step_order": [],
    }
    if preset_id is not None:
        details["detector"] = "71_ManualImageCensor"
        details["preset_id"] = preset_id
    if block_size is not None:
        details["block_size"] = block_size
    step_order = ("generate", "auto_mosaic") if preset_id is not None else ()
    details["step_order"] = list(step_order)
    return ImagePostprocessResult(
        content=content,
        mime_type=mime_type,
        width=width,
        height=height,
        status=status,
        original_checksum=original_checksum,
        output_checksum=original_checksum,
        step_order=step_order,
        provenance={"image_postprocess": details},
    )


def process_generated_image(
    content: bytes,
    *,
    mime_type: str = "image/png",
    dimensions: tuple[int, int] | None = None,
    settings: AutoMosaicSettings | None = None,
    detector: Callable[[bytes, str], bytes | None] | None = None,
) -> ImagePostprocessResult:
    """Run the optional auto-mosaic stage before CAS publication.

    ``detector`` is injectable for focused worker tests; production defaults
    to the existing 71 subprocess adapter.  Detection failures never return
    the original bytes as a successful result.
    """

    if not isinstance(content, (bytes, bytearray)) or not content:
        raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE, "generated image is empty")
    payload = bytes(content)
    source_checksum = hashlib.sha256(payload).hexdigest()
    resolved = settings or AutoMosaicSettings()
    if not resolved.enabled:
        return _empty_result(
            payload,
            mime_type,
            status=AUTO_MOSAIC_DISABLED,
            original_checksum=source_checksum,
            dimensions=dimensions,
        )

    detect = detector or detect_mask
    try:
        mask_bytes = detect(payload, resolved.preset_id)
        if mask_bytes is None:
            return _empty_result(
                payload,
                mime_type,
                status=AUTO_MOSAIC_NO_MASK,
                original_checksum=source_checksum,
                preset_id=resolved.preset_id,
                block_size=resolved.block_size,
            )
        normalized_mask, _mask_width, _mask_height = normalize_mask_bytes(mask_bytes)
        source_size = _source_dimensions(payload)
        if not _mask_has_selection(normalized_mask, source_size):
            return _empty_result(
                payload,
                mime_type,
                status=AUTO_MOSAIC_NO_MASK,
                original_checksum=source_checksum,
                preset_id=resolved.preset_id,
                block_size=resolved.block_size,
            )
    except AutoCensorError as exc:
        if str(getattr(exc, "code", "")).strip().lower() in _NO_MASK_CODES:
            return _empty_result(
                payload,
                mime_type,
                status=AUTO_MOSAIC_NO_MASK,
                original_checksum=source_checksum,
                preset_id=resolved.preset_id,
                block_size=resolved.block_size,
            )
        raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE) from exc
    except ImagePostprocessError:
        raise
    except Exception as exc:  # detector contract or malformed mask
        raise ImagePostprocessError(AUTO_MOSAIC_FAILURE_CODE) from exc

    try:
        source_id = f"ast_auto_mosaic_{source_checksum[:24]}"
        snapshot = ImageToolSnapshot(
            operation="mosaic",
            source_type="asset",
            source_id=source_id,
            source_asset_id=source_id,
            source_checksum=source_checksum,
            parameters={"block_size": resolved.block_size},
        )
        result = apply_image_tool(payload, snapshot, mask_bytes=normalized_mask)
    except Exception as exc:
        raise ImagePostprocessError(AUTO_MOSAIC_APPLY_FAILURE_CODE) from exc

    output_checksum = hashlib.sha256(result.content).hexdigest()
    details = {
        "operation": "auto_mosaic",
        "status": AUTO_MOSAIC_APPLIED,
        "detector": "71_ManualImageCensor",
        "preset_id": resolved.preset_id,
        "block_size": resolved.block_size,
        "source_checksum": source_checksum,
        "output_checksum": output_checksum,
        "step_order": ["generate", "auto_mosaic"],
    }
    return ImagePostprocessResult(
        content=result.content,
        mime_type=result.mime_type,
        width=result.width,
        height=result.height,
        status=AUTO_MOSAIC_APPLIED,
        original_checksum=source_checksum,
        output_checksum=output_checksum,
        step_order=("generate", "auto_mosaic"),
        provenance={"image_postprocess": details},
    )


def public_scalar_provenance(result: ImagePostprocessResult) -> dict[str, str]:
    """Return the bounded scalar projection accepted by ``AssetMetadata``.

    Detailed postprocess facts remain available through the structured
    ``result.provenance`` value for OutputVersion provenance.  CAS Asset
    provenance accepts only scalar enum/string values, so this projection
    keeps the status, checksums, and ordered steps without nesting objects.
    Disabled processing returns an empty mapping to preserve legacy metadata.
    """

    if result.status == AUTO_MOSAIC_DISABLED:
        return {}
    details = result.provenance.get("image_postprocess") if isinstance(result.provenance, Mapping) else None
    details = details if isinstance(details, Mapping) else {}
    scalar: dict[str, str] = {
        "image_postprocess_status": result.status,
        "image_postprocess_source_checksum": result.original_checksum,
        "image_postprocess_output_checksum": result.output_checksum,
        "image_postprocess_step_order": json.dumps(
            list(result.step_order), ensure_ascii=True, separators=(",", ":")
        ),
    }
    for key in ("operation", "detector", "preset_id", "block_size"):
        value = details.get(key)
        if isinstance(value, (str, int, bool)):
            scalar[f"image_postprocess_{key}"] = str(value)
    return scalar


__all__ = [
    "AUTO_MOSAIC_APPLIED",
    "AUTO_MOSAIC_APPLY_FAILURE_CODE",
    "AUTO_MOSAIC_DISABLED",
    "AUTO_MOSAIC_FAILURE_CODE",
    "AUTO_MOSAIC_NO_MASK",
    "AutoMosaicSettings",
    "ImagePostprocessError",
    "ImagePostprocessResult",
    "process_generated_image",
    "public_scalar_provenance",
    "resolve_auto_mosaic_settings",
]
