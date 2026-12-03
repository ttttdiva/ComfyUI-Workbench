"""Local deterministic image post-processing for Generation Studio."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Literal

from PIL import Image, ImageFilter, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .image_metadata import extract_image_metadata
from .image_tools_advanced import (
    ADVANCED_IMAGE_TOOL_OPERATIONS,
    apply_advanced_image_tool,
    validate_advanced_parameters,
)
from .security import reject_secret_or_path

IMAGE_TOOL_OPERATIONS = frozenset(
    {
        "mosaic", "blur", "blackout", "restore_parent", "crop", "rotate", "flip", "resize",
        "focus_composite",
        "semantic_mask", "sdpose_extract",
        *ADVANCED_IMAGE_TOOL_OPERATIONS,
    }
)
FOCUS_MAX_FEATHER = 256
FOCUS_MAX_MASK_EXPAND = 256
IMAGE_TOOL_MAX_SOURCE_BYTES = 128 * 1024 * 1024
IMAGE_TOOL_MAX_MASK_BYTES = 32 * 1024 * 1024
IMAGE_TOOL_MAX_PIXELS = 100_000_000
_IMAGE_ID = re.compile(r"^(?:ast|out|outv)_[A-Za-z0-9_-]{8,160}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ImageToolSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    operation: Literal[
        "mosaic", "blur", "blackout", "restore_parent", "crop", "rotate", "flip", "resize",
        "background_remove", "adjust", "auto_color", "denoise", "deblur", "jpeg_artifact",
        "upscale", "convert", "metadata_strip", "watermark_text", "watermark_image",
        "focus_composite",
        "semantic_mask", "sdpose_extract",
    ]
    source_type: Literal["asset", "output_version"]
    source_id: str
    source_asset_id: str
    source_checksum: str
    source_output_version_id: str | None = None
    source_output_id: str | None = None
    mask_asset_id: str | None = None
    mask_checksum: str | None = None
    parent_asset_id: str | None = None
    parent_checksum: str | None = None
    parent_output_version_id: str | None = None
    parent_output_id: str | None = None
    overlay_asset_id: str | None = None
    overlay_checksum: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator(
        "source_id", "source_asset_id", "source_output_version_id", "source_output_id",
        "mask_asset_id", "parent_asset_id", "parent_output_version_id", "parent_output_id",
        "overlay_asset_id",
    )
    @classmethod
    def opaque_ids(cls, value: str | None) -> str | None:
        if value is not None and not _IMAGE_ID.fullmatch(value):
            raise ValueError("image tool identifiers must be server-issued opaque ids")
        return value

    @field_validator("source_checksum", "mask_checksum", "parent_checksum", "overlay_checksum")
    @classmethod
    def checksums(cls, value: str | None) -> str | None:
        if value is not None and not _HEX64.fullmatch(value):
            raise ValueError("image tool checksums must be SHA-256")
        return value

    @model_validator(mode="after")
    def validate_snapshot(self) -> "ImageToolSnapshot":
        if self.source_type == "asset":
            if self.source_id != self.source_asset_id:
                raise ValueError("asset source identity is inconsistent")
            if self.source_output_version_id is not None or self.source_output_id is not None:
                raise ValueError("asset source must not carry output lineage")
        elif self.source_output_version_id != self.source_id or self.source_output_id is None:
            raise ValueError("output source lineage is incomplete")

        if (self.mask_asset_id is None) != (self.mask_checksum is None):
            raise ValueError("mask identity and checksum must be supplied together")
        if (self.overlay_asset_id is None) != (self.overlay_checksum is None):
            raise ValueError("overlay identity and checksum must be supplied together")
        if self.overlay_asset_id is not None and self.operation not in {"watermark_image", "focus_composite"}:
            raise ValueError("overlay asset is only valid for watermark_image and focus_composite")

        if self.operation == "restore_parent":
            if self.source_type != "output_version":
                raise ValueError("restore_parent requires an OutputVersion source")
            required = (
                self.parent_asset_id, self.parent_checksum, self.parent_output_version_id,
                self.parent_output_id, self.mask_asset_id,
            )
            if any(value is None for value in required):
                raise ValueError("restore_parent requires parent lineage and a mask")
        elif any(value is not None for value in (
            self.parent_asset_id, self.parent_checksum,
            self.parent_output_version_id, self.parent_output_id,
        )):
            raise ValueError("parent lineage is only valid for restore_parent")

        params = dict(self.parameters)
        reject_secret_or_path(params, "image_tool_parameters")
        if self.operation == "semantic_mask":
            target = params.get("target")
            if set(params) != {"target"} or not isinstance(target, str) or not 1 <= len(target.strip()) <= 100 or any(ch in target for ch in "\n\r:"):
                raise ValueError("領域認識の対象は100文字以内の単一対象名で指定してください")
            if self.mask_asset_id or self.overlay_asset_id:
                raise ValueError("領域認識は元画像から新しいマスクを作成します")
        if self.operation == "sdpose_extract" and (params or self.mask_asset_id or self.overlay_asset_id):
            raise ValueError("SDPose骨格抽出には元画像だけを指定してください")
        if self.operation == "mosaic":
            size = params.get("block_size", 16)
            if isinstance(size, bool) or not isinstance(size, int) or not 2 <= size <= 256:
                raise ValueError("mosaic block_size must be between 2 and 256")
        elif self.operation == "blur":
            radius = params.get("radius", 12.0)
            if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not 0.1 <= float(radius) <= 128:
                raise ValueError("blur radius is outside the supported range")
        elif self.operation == "crop":
            x, y = params.get("x"), params.get("y")
            width, height = params.get("width"), params.get("height")
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (x, y, width, height)):
                raise ValueError("crop coordinates must be integers")
            if x < 0 or y < 0 or width < 1 or height < 1 or width * height > IMAGE_TOOL_MAX_PIXELS:
                raise ValueError("crop rectangle is invalid")
            if self.mask_asset_id is not None:
                raise ValueError("crop does not accept a mask")
        elif self.operation == "rotate":
            if params.get("degrees") not in {90, 180, 270}:
                raise ValueError("rotate degrees must be 90, 180, or 270")
            if self.mask_asset_id is not None:
                raise ValueError("rotate does not accept a mask")
        elif self.operation == "flip":
            if params.get("axis") not in {"horizontal", "vertical"}:
                raise ValueError("flip axis must be horizontal or vertical")
            if self.mask_asset_id is not None:
                raise ValueError("flip does not accept a mask")
        elif self.operation == "resize":
            width, height = params.get("width"), params.get("height")
            if (
                isinstance(width, bool) or isinstance(height, bool)
                or not isinstance(width, int) or not isinstance(height, int)
                or width < 1 or height < 1 or width * height > IMAGE_TOOL_MAX_PIXELS
            ):
                raise ValueError("resize dimensions are invalid")
            if self.mask_asset_id is not None:
                raise ValueError("resize does not accept a mask")
        elif self.operation == "focus_composite":
            # The overlay is the inpainted crop (a canonical Output asset); the
            # mask is the full-size source mask.  Only the masked area inside
            # ``box`` changes, so the source outside the selection is exact.
            if self.overlay_asset_id is None or self.mask_asset_id is None:
                raise ValueError("focus_composite requires the inpainted patch and the source mask")
            box = params.get("box")
            if not isinstance(box, Mapping) or set(box) != {"x", "y", "width", "height"}:
                raise ValueError("focus_composite box must contain x, y, width, height")
            values = [box[key] for key in ("x", "y", "width", "height")]
            if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
                raise ValueError("focus_composite box must use integers")
            if values[0] < 0 or values[1] < 0 or values[2] < 1 or values[3] < 1 or values[2] * values[3] > IMAGE_TOOL_MAX_PIXELS:
                raise ValueError("focus_composite box is invalid")
            for key, limit in (("feather", FOCUS_MAX_FEATHER), ("mask_expand", FOCUS_MAX_MASK_EXPAND)):
                value = params.get(key, 0)
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= limit:
                    raise ValueError(f"focus_composite {key} must be between 0 and {limit}")
            unknown = set(params) - {"box", "feather", "mask_expand"}
            if unknown:
                raise ValueError("focus_composite has unsupported parameters")
        elif self.operation in ADVANCED_IMAGE_TOOL_OPERATIONS:
            validate_advanced_parameters(
                self.operation,
                params,
                has_mask=self.mask_asset_id is not None,
                has_overlay=self.overlay_asset_id is not None,
            )
        return self


@dataclass(frozen=True)
class ImageToolResult:
    content: bytes
    mime_type: str
    width: int
    height: int


def _load_image(content: bytes, *, label: str) -> Image.Image:
    if len(content) > IMAGE_TOOL_MAX_SOURCE_BYTES:
        raise ValueError(f"{label} exceeds the image tool byte limit")
    try:
        with Image.open(BytesIO(content)) as opened:
            opened.load()
            if opened.width <= 0 or opened.height <= 0:
                raise ValueError(f"{label} dimensions are invalid")
            if opened.width * opened.height > IMAGE_TOOL_MAX_PIXELS:
                raise ValueError(f"{label} exceeds the image tool pixel limit")
            return opened.convert("RGBA")
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"{label} is not a supported image") from exc


def normalize_mask_bytes(content: bytes) -> tuple[bytes, int, int]:
    if len(content) > IMAGE_TOOL_MAX_MASK_BYTES:
        raise ValueError("mask exceeds the byte limit")
    # Studio masks use white=selected / black=unselected.  Ignore alpha as the
    # primary signal: the shared ImageMaskEditor exports an opaque black/white
    # PNG, while transparent canvases still keep unpainted RGB at black.
    image = _load_image(content, label="mask").convert("L")
    out = BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue(), image.width, image.height


def _mask_image(mask_bytes: bytes | None, size: tuple[int, int]) -> Image.Image | None:
    if mask_bytes is None:
        return None
    mask = _load_image(mask_bytes, label="mask").convert("L")
    if mask.size != size:
        raise ValueError("mask dimensions must match the source image")
    return mask


def soften_mask(mask: Image.Image, expand: int, feather: int) -> Image.Image:
    """Grow the white selection by ``expand`` px and blur its edge by ``feather`` px."""

    result = mask.convert("L").point(lambda value: 255 if value >= 128 else 0)
    if expand > 0:
        # MaxFilter needs an odd kernel; apply in bounded steps for large values.
        remaining = expand
        while remaining > 0:
            step = min(remaining, 25)
            result = result.filter(ImageFilter.MaxFilter(step * 2 + 1))
            remaining -= step
    if feather > 0:
        result = result.filter(ImageFilter.GaussianBlur(feather / 2))
    return result


@dataclass(frozen=True)
class FocusRegion:
    """Crop box on the source and the generation size for the enlarged crop."""

    x: int
    y: int
    width: int
    height: int
    target_width: int
    target_height: int

    def box(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


def _round_to(value: float, multiple: int) -> int:
    return max(multiple, round(value / multiple) * multiple)


def plan_focus_region(
    mask: Image.Image,
    *,
    context_margin: float = 0.25,
    target_pixels: int = 1_048_576,
    mask_expand: int = 8,
    multiple: int = 64,
    min_side: int = 64,
    scale_factor: float | None = None,
) -> FocusRegion:
    """Plan the selection crop and its generation size.

    An explicit ``scale_factor`` multiplies the expanded crop dimensions and
    takes precedence over ``target_pixels``. Otherwise the legacy target-pixel
    scaling is used. The generation size is rounded to ``multiple``; the
    composite later resizes the patch back to the exact crop box.
    """

    if not 0 <= context_margin <= 2:
        raise ValueError("context margin must be between 0 and 2")
    if not 65_536 <= target_pixels <= 4_194_304:
        raise ValueError("target resolution must be between 0.06 and 4 megapixels")
    if scale_factor is not None:
        import math

        if isinstance(scale_factor, bool) or not isinstance(scale_factor, (int, float)) or not math.isfinite(scale_factor) or not 0.25 <= scale_factor <= 8:
            raise ValueError("scale factor must be a finite number between 0.25 and 8")
    selection = soften_mask(mask, max(0, mask_expand), 0)
    bbox = selection.getbbox()
    if bbox is None:
        raise ValueError("the mask does not select any area")
    left, top, right, bottom = bbox
    selection_width, selection_height = right - left, bottom - top
    margin = round(max(selection_width, selection_height) * context_margin)
    left = max(0, left - margin)
    top = max(0, top - margin)
    right = min(mask.width, right + margin)
    bottom = min(mask.height, bottom + margin)
    # Keep a usable minimum context on tiny selections.
    for axis in ("x", "y"):
        size = (right - left) if axis == "x" else (bottom - top)
        limit = mask.width if axis == "x" else mask.height
        if size < min(min_side, limit):
            grow = min(min_side, limit) - size
            if axis == "x":
                left = max(0, left - (grow + 1) // 2)
                right = min(limit, left + min(min_side, limit))
                left = max(0, right - min(min_side, limit))
            else:
                top = max(0, top - (grow + 1) // 2)
                bottom = min(limit, top + min(min_side, limit))
                top = max(0, bottom - min(min_side, limit))
    width, height = right - left, bottom - top
    scale = min(8.0, max(0.25, (target_pixels / float(width * height)) ** 0.5)) if scale_factor is None else scale_factor
    target_width = _round_to(width * scale, multiple)
    target_height = _round_to(height * scale, multiple)
    if scale_factor is not None and (
        not 65_536 <= width * height * scale * scale <= 4_194_304
        or not 65_536 <= target_width * target_height <= 4_194_304
    ):
        raise ValueError("scaled target resolution must be between 0.06 and 4 megapixels")
    return FocusRegion(
        x=left,
        y=top,
        width=width,
        height=height,
        target_width=target_width,
        target_height=target_height,
    )


def prepare_focus_inpaint(
    source_bytes: bytes,
    mask_bytes: bytes,
    *,
    context_margin: float = 0.25,
    target_pixels: int = 1_048_576,
    mask_expand: int = 8,
    scale_factor: float | None = None,
) -> tuple[FocusRegion, bytes, bytes]:
    """Return the region plus PNG bytes of the enlarged crop and its mask.

    The source is never modified; the crop and crop mask become new input
    Assets for an ordinary inpaint Run.
    """

    source = _load_image(source_bytes, label="source")
    mask = _mask_image(mask_bytes, source.size)
    assert mask is not None
    region = plan_focus_region(mask, context_margin=context_margin, target_pixels=target_pixels, mask_expand=mask_expand, scale_factor=scale_factor)
    crop_box = (region.x, region.y, region.x + region.width, region.y + region.height)
    size = (region.target_width, region.target_height)
    crop = source.crop(crop_box).resize(size, Image.Resampling.LANCZOS)
    crop_mask = soften_mask(mask, max(0, mask_expand), 0).crop(crop_box).resize(size, Image.Resampling.NEAREST)
    crop_out, mask_out = BytesIO(), BytesIO()
    crop.save(crop_out, format="PNG", optimize=True)
    crop_mask.save(mask_out, format="PNG", optimize=True)
    return region, crop_out.getvalue(), mask_out.getvalue()


def _apply_mask(source: Image.Image, processed: Image.Image, mask: Image.Image | None) -> Image.Image:
    return processed if mask is None else Image.composite(processed, source, mask)


def apply_image_tool(
    source_bytes: bytes,
    snapshot: ImageToolSnapshot,
    *,
    mask_bytes: bytes | None = None,
    parent_bytes: bytes | None = None,
    overlay_bytes: bytes | None = None,
    operator_profiles_json: str | None = None,
) -> ImageToolResult:
    source = _load_image(source_bytes, label="source")
    mask = _mask_image(mask_bytes, source.size)
    params = snapshot.parameters

    if snapshot.operation == "mosaic":
        block = int(params.get("block_size", 16))
        small = source.resize(
            (max(1, source.width // block), max(1, source.height // block)),
            Image.Resampling.BOX,
        )
        result = _apply_mask(source, small.resize(source.size, Image.Resampling.NEAREST), mask)
    elif snapshot.operation == "blur":
        processed = source.filter(ImageFilter.GaussianBlur(float(params.get("radius", 12.0))))
        result = _apply_mask(source, processed, mask)
    elif snapshot.operation == "blackout":
        result = _apply_mask(source, Image.new("RGBA", source.size, (0, 0, 0, 255)), mask)
    elif snapshot.operation == "restore_parent":
        if parent_bytes is None or mask is None:
            raise ValueError("restore_parent requires parent bytes and a mask")
        parent = _load_image(parent_bytes, label="parent")
        if parent.size != source.size:
            raise ValueError("parent dimensions must match the source image")
        result = Image.composite(parent, source, mask)
    elif snapshot.operation == "crop":
        x, y = int(params["x"]), int(params["y"])
        width, height = int(params["width"]), int(params["height"])
        if x + width > source.width or y + height > source.height:
            raise ValueError("crop rectangle exceeds the source image")
        result = source.crop((x, y, x + width, y + height))
    elif snapshot.operation == "rotate":
        result = source.rotate(-int(params["degrees"]), expand=True)
    elif snapshot.operation == "flip":
        result = ImageOps.mirror(source) if params["axis"] == "horizontal" else ImageOps.flip(source)
    elif snapshot.operation == "resize":
        result = source.resize((int(params["width"]), int(params["height"])), Image.Resampling.LANCZOS)
    elif snapshot.operation == "focus_composite":
        if overlay_bytes is None or mask is None:
            raise ValueError("focus_composite requires the inpainted patch and the source mask")
        box = params["box"]
        x, y, width, height = int(box["x"]), int(box["y"]), int(box["width"]), int(box["height"])
        if x + width > source.width or y + height > source.height:
            raise ValueError("focus_composite box exceeds the source image")
        patch = _load_image(overlay_bytes, label="patch").resize((width, height), Image.Resampling.LANCZOS)
        region_mask = soften_mask(mask, int(params.get("mask_expand", 0)), int(params.get("feather", 0))).crop((x, y, x + width, y + height))
        region = source.crop((x, y, x + width, y + height))
        result = source.copy()
        result.paste(Image.composite(patch, region, region_mask), (x, y))
    elif snapshot.operation in ADVANCED_IMAGE_TOOL_OPERATIONS:
        payload, mime_type, width, height = apply_advanced_image_tool(
            source_bytes,
            snapshot.operation,
            params,
            mask_bytes=mask_bytes,
            overlay_bytes=overlay_bytes,
            operator_profiles_json=operator_profiles_json,
        )
        return ImageToolResult(payload, mime_type, width, height)
    else:  # pragma: no cover
        raise ValueError("unsupported image tool operation")

    out = BytesIO()
    result.save(out, format="PNG", optimize=True)
    return ImageToolResult(out.getvalue(), "image/png", result.width, result.height)


def render_image_tool_preview(
    source_bytes: bytes,
    snapshot: ImageToolSnapshot,
    *,
    mask_bytes: bytes | None = None,
    overlay_bytes: bytes | None = None,
    max_edge: int = 1024,
    max_pixels: int = 16_000_000,
) -> ImageToolResult:
    """Render a bounded, ephemeral preview of a builtin operation.

    The operation runs at the canonical resolution so pixel parameters (crop,
    font size, block size) keep their meaning; only the returned preview is
    downscaled. Nothing is persisted. External/AI profiles are rejected: the
    only builtin-resolved profiles are allowed here.
    """

    with Image.open(BytesIO(source_bytes)) as probe:
        if probe.width * probe.height > max_pixels:
            raise ValueError("source is too large for a live preview")
    profile_id = snapshot.parameters.get("profile_id")
    if isinstance(profile_id, str):
        from .image_tool_runtime import resolve_profile

        profile = resolve_profile(snapshot.operation, profile_id)
        if profile is None or not profile.builtin:
            raise ValueError("external profiles cannot be previewed")
    result = apply_image_tool(source_bytes, snapshot, mask_bytes=mask_bytes, overlay_bytes=overlay_bytes)
    with Image.open(BytesIO(result.content)) as opened:
        opened.load()
        rendered = opened.convert("RGBA")
    if max(rendered.size) > max_edge:
        rendered.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    out = BytesIO()
    rendered.save(out, format="PNG")
    return ImageToolResult(out.getvalue(), "image/png", result.width, result.height)


_A1111_KEYS = {
    "steps": "steps", "sampler": "sampler", "cfg scale": "cfg_scale", "seed": "seed",
    "model": "model", "model hash": "model_hash", "size": "size", "clip skip": "clip_skip",
}
_METADATA_TEXT_LIMIT = 32_000
_MODEL_IDENTITY_PATTERNS = {
    "provider_id": re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$"),
    "model_id": re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}$"),
    "image_model_selection_id": re.compile(r"^(?:ims|imd|ien)_[A-Za-z0-9_-]{8,160}$"),
    "engine_id": re.compile(r"^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$"),
    "family_id": re.compile(r"^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$"),
    "catalog_model_id": re.compile(r"^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$"),
}
_STUDIO_INSPECT_KEYS = frozenset(
    {
        "prompt",
        "original_prompt",
        "expanded_prompt",
        "negative_prompt",
        "actual_prompt",
        "actual_negative_prompt",
        "draft_positive_prompt",
        "draft_negative_prompt",
        "seed",
        "actual_seed",
        "requested_seed",
        "seed_provenance",
        "steps",
        "denoise",
        "sampler",
        "sampler_name",
        "cfg_scale",
        "cfg",
        "guidance",
        "scale",
        "scheduler",
        "model",
        "model_hash",
        "model_selection_id",
        "model_identity",
        "prompt_upsampling_enabled",
        "prompt_upsampler_model",
        "face_refine_enabled",
        "hand_refine_enabled",
        "history_projection",
        "workflow_key",
        "workflow_version_id",
        "lora_ids",
        "size",
        "width",
        "height",
        "clip_skip",
        "size_preset_id",
        "aspect_ratio",
        "resolution",
        "grounding",
        "safety_tolerance",
        "version",
        "quality",
        "output_format",
        "loras",
        "image_save",
        "workflow",
    }
)


def _bounded_text(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.replace("\x00", "").strip()
    return value[:_METADATA_TEXT_LIMIT] if value else None


def _studio_text(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > 100_000 or "\x00" in value:
        return None
    return value


def _parse_a1111(parameters: str) -> dict[str, Any]:
    lines = [line.strip() for line in parameters.splitlines() if line.strip()]
    if not lines:
        return {}
    result: dict[str, Any] = {"source_format": "a1111"}
    settings_index = next((i for i, line in enumerate(lines) if line.startswith("Steps:")), None)
    prompt_lines = lines if settings_index is None else lines[:settings_index]
    negative_index = next((i for i, line in enumerate(prompt_lines) if line.startswith("Negative prompt:")), None)
    if negative_index is None:
        result["prompt"] = _bounded_text("\n".join(prompt_lines))
    else:
        result["prompt"] = _bounded_text("\n".join(prompt_lines[:negative_index]))
        first = prompt_lines[negative_index].removeprefix("Negative prompt:").strip()
        result["negative_prompt"] = _bounded_text("\n".join([first, *prompt_lines[negative_index + 1 :]]).strip())
    if settings_index is not None:
        for part in ", ".join(lines[settings_index:]).split(","):
            if ":" not in part:
                continue
            key, value = part.split(":", 1)
            mapped = _A1111_KEYS.get(key.strip().lower())
            if mapped:
                result[mapped] = _bounded_text(value)
    return {key: value for key, value in result.items() if value is not None}


def _parse_json_text(value: Any) -> Any:
    if not isinstance(value, str) or len(value) > 2_000_000:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError, RecursionError):
        return None


def _exif_user_comment(opened: Image.Image) -> str | None:
    """Read an A1111-style EXIF UserComment (JPEG/WebP generation params)."""

    try:
        raw = opened.getexif().get_ifd(0x8769).get(0x9286)
    except Exception:  # noqa: BLE001 - malformed EXIF is simply absent metadata
        return None
    if isinstance(raw, str):
        return _bounded_text(raw)
    if not isinstance(raw, bytes) or len(raw) < 8:
        return None
    prefix, body = raw[:8], raw[8:]
    try:
        if prefix == b"UNICODE\0":
            text = body.decode("utf-16" if body.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-16-be")
        elif prefix == b"ASCII\0\0\0":
            text = body.decode("ascii")
        else:
            return None
    except UnicodeDecodeError:
        return None
    return _bounded_text(text)


def _novelai_v4_characters(comment: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Allowlisted V4 character captions: prompt, negative and center only."""

    def captions(key: str) -> list[Any]:
        block = comment.get(key)
        caption = block.get("caption") if isinstance(block, Mapping) else None
        values = caption.get("char_captions") if isinstance(caption, Mapping) else None
        return list(values[:32]) if isinstance(values, list) else []

    positives = captions("v4_prompt")
    negatives = captions("v4_negative_prompt")
    characters: list[dict[str, Any]] = []
    for index, item in enumerate(positives):
        if not isinstance(item, Mapping):
            continue
        text = _bounded_text(item.get("char_caption"))
        if not text:
            continue
        entry: dict[str, Any] = {"prompt": text}
        negative = negatives[index] if index < len(negatives) and isinstance(negatives[index], Mapping) else None
        negative_text = _bounded_text(negative.get("char_caption")) if negative else None
        if negative_text:
            entry["negative_prompt"] = negative_text
        centers = item.get("centers")
        if isinstance(centers, list) and centers and isinstance(centers[0], Mapping):
            x, y = centers[0].get("x"), centers[0].get("y")
            if all(isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= 1 for value in (x, y)):
                entry["position"] = {"x": float(x), "y": float(y)}
        characters.append(entry)
    return characters


def _safe_studio_projection(value: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in _STUDIO_INSPECT_KEYS:
        item = value.get(key)
        if key in {
            "prompt",
            "original_prompt",
            "expanded_prompt",
            "negative_prompt",
            "actual_prompt",
            "actual_negative_prompt",
            "draft_positive_prompt",
            "draft_negative_prompt",
            "model",
            "model_hash",
            "sampler",
            "sampler_name",
            "scheduler",
            "seed_provenance",
            "model_selection_id",
            "prompt_upsampler_model",
            "workflow_key",
            "workflow_version_id",
            "size_preset_id",
            "aspect_ratio",
            "resolution",
            "version",
            "output_format",
        }:
            text = (
                _studio_text(item)
                if key
                in {
                    "prompt",
                    "original_prompt",
                    "expanded_prompt",
                    "negative_prompt",
                    "actual_prompt",
                    "actual_negative_prompt",
                    "draft_positive_prompt",
                    "draft_negative_prompt",
                }
                else _bounded_text(item)
            )
            if text is not None:
                result[key] = text
        elif key == "quality":
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                result[key] = item
            else:
                text = _bounded_text(item)
                if text is not None:
                    try:
                        reject_secret_or_path({key: text}, "image_metadata.studio.setting")
                    except ValueError:
                        continue
                    result[key] = text
        elif key in {
            "prompt_upsampling_enabled",
            "face_refine_enabled",
            "hand_refine_enabled",
            "history_projection",
            "grounding",
        }:
            if isinstance(item, bool):
                result[key] = item
        elif key in {
            "seed",
            "actual_seed",
            "requested_seed",
            "steps",
            "cfg_scale",
            "cfg",
            "guidance",
            "scale",
            "denoise",
            "safety_tolerance",
            "width",
            "height",
            "clip_skip",
        }:
            if isinstance(item, (int, float)) and not isinstance(item, bool):
                result[key] = item
        elif key in {"lora_ids"} and isinstance(item, list):
            identifiers = [
                candidate
                for candidate in item[:32]
                if isinstance(candidate, str) and _bounded_text(candidate)
            ]
            if identifiers:
                result[key] = identifiers
        elif key == "loras" and isinstance(item, list):
            loras: list[dict[str, Any]] = []
            for candidate in item[:32]:
                if not isinstance(candidate, Mapping):
                    continue
                adapter_id = _bounded_text(
                    candidate.get("adapter_id")
                    or candidate.get("name")
                    or candidate.get("model")
                )
                strength = candidate.get("strength", candidate.get("weight"))
                if adapter_id and isinstance(strength, (int, float)) and not isinstance(strength, bool):
                    loras.append({"adapter_id": adapter_id, "strength": strength})
            if loras:
                result[key] = loras
        elif key == "size":
            if isinstance(item, Mapping):
                width = item.get("width")
                height = item.get("height")
                if (
                    isinstance(width, int)
                    and not isinstance(width, bool)
                    and isinstance(height, int)
                    and not isinstance(height, bool)
                ):
                    result[key] = {"width": width, "height": height}
            else:
                text = _bounded_text(item)
                if text is not None:
                    try:
                        reject_secret_or_path({key: text}, "image_metadata.studio.setting")
                    except ValueError:
                        continue
                    result[key] = text
        elif key == "image_save" and isinstance(item, Mapping):
            safe_save: dict[str, Any] = {}
            for save_key in ("format", "quality", "jpeg_background"):
                save_value = item.get(save_key)
                if save_key == "quality" and isinstance(save_value, int) and not isinstance(save_value, bool):
                    safe_save[save_key] = save_value
                elif save_key != "quality":
                    text = _bounded_text(save_value)
                    if text:
                        safe_save[save_key] = text
            if safe_save:
                result[key] = safe_save
        elif key == "model_identity" and isinstance(item, Mapping):
            safe_identity: dict[str, str] = {}
            for identity_key, pattern in _MODEL_IDENTITY_PATTERNS.items():
                candidate = item.get(identity_key)
                if (
                    not isinstance(candidate, str)
                    or len(candidate) > 160
                    or not pattern.fullmatch(candidate)
                    or ".." in candidate
                    or "//" in candidate
                    or candidate.endswith("/")
                ):
                    continue
                try:
                    reject_secret_or_path({identity_key: candidate}, "image_metadata.studio.model_identity")
                except ValueError:
                    continue
                safe_identity[identity_key] = candidate
            if safe_identity:
                result[key] = safe_identity
        elif key == "workflow" and isinstance(item, Mapping):
            safe_workflow: dict[str, str] = {}
            for workflow_key in (
                "workflow_definition_id",
                "workflow_version_id",
                "workflow_hash",
                "compiled_graph_hash",
                "workflow_key",
            ):
                text = _bounded_text(item.get(workflow_key))
                if text:
                    safe_workflow[workflow_key] = text
            if safe_workflow:
                result[key] = safe_workflow
    return result


def inspect_image_metadata(content: bytes) -> dict[str, Any]:
    if len(content) > IMAGE_TOOL_MAX_SOURCE_BYTES:
        raise ValueError("source exceeds the image tool byte limit")
    try:
        opened_context = Image.open(BytesIO(content))
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise ValueError("source is not a supported image") from exc
    with opened_context as opened:
        try:
            opened.load()
        except (Image.DecompressionBombError, OSError) as exc:
            raise ValueError("source image could not be decoded") from exc
        if opened.width * opened.height > IMAGE_TOOL_MAX_PIXELS:
            raise ValueError("source exceeds the image tool pixel limit")
        info = dict(opened.info or {})
        bundle = extract_image_metadata(opened)
        result: dict[str, Any] = {
            "format": str(opened.format or "").upper() or None,
            "width": opened.width,
            "height": opened.height,
        }
        parameters = bundle.a1111_parameters or _bounded_text(info.get("parameters")) or _exif_user_comment(opened)
        if parameters:
            result.update(_parse_a1111(parameters))

        prompt_json = _parse_json_text(bundle.comfy.get("prompt") or info.get("prompt"))
        workflow_json = _parse_json_text(bundle.comfy.get("workflow") or info.get("workflow"))
        if prompt_json is not None or workflow_json is not None:
            result.setdefault("source_format", "comfyui")
            result["has_comfy_prompt"] = prompt_json is not None
            result["has_comfy_workflow"] = workflow_json is not None

        comment = _parse_json_text(
            bundle.novelai.get("Comment")
            or info.get("Comment")
            or info.get("comment")
        )
        if isinstance(comment, Mapping):
            result.setdefault("source_format", "novelai")
            for source_key, dest in (
                ("prompt", "prompt"), ("uc", "negative_prompt"), ("negative_prompt", "negative_prompt"),
                ("seed", "seed"), ("steps", "steps"), ("sampler", "sampler"),
                ("scale", "cfg_scale"), ("model", "model"),
            ):
                if source_key in comment and dest not in result:
                    value = comment[source_key]
                    result[dest] = value if isinstance(value, (int, float, bool)) else _bounded_text(value)
            char_prompts = comment.get("characterPrompts") or comment.get("character_prompts")
            if isinstance(char_prompts, list):
                values = []
                for item in char_prompts[:32]:
                    if isinstance(item, Mapping):
                        text = _bounded_text(item.get("prompt") or item.get("text"))
                        if text:
                            values.append(text)
                if values:
                    result["character_prompts"] = values
            characters = _novelai_v4_characters(comment)
            if characters:
                result["characters"] = characters
                result.setdefault("character_prompts", [item["prompt"] for item in characters])

        software = _bounded_text(
            bundle.novelai.get("Source")
            or bundle.novelai.get("Software")
            or info.get("Software")
            or info.get("software")
        )
        if software:
            result["software"] = software
        studio = _safe_studio_projection(bundle.studio)
        if studio:
            result["studio"] = studio
            for key, value in studio.items():
                if key not in {"format", "width", "height"}:
                    result[key] = value
        return {key: value for key, value in result.items() if value is not None}
