"""Advanced deterministic Image Tools operations used by Phase 2."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from io import BytesIO
from typing import Any

from PIL import (
    Image,
    ImageChops,
    ImageDraw,
    ImageEnhance,
    ImageFilter,
    ImageFont,
    ImageOps,
    UnidentifiedImageError,
)
from PIL.PngImagePlugin import PngInfo

from .image_metadata import (
    ImageMetadataBundle,
    MetadataWritePlan,
    embed_jpeg_metadata,
    extract_image_metadata,
    plan_metadata_write,
)
from .image_tool_fonts import font_available, load_font
from .image_tool_runtime import resolve_profile, run_external_profile

ADVANCED_IMAGE_TOOL_OPERATIONS = frozenset({
    "background_remove",
    "adjust",
    "auto_color",
    "denoise",
    "deblur",
    "jpeg_artifact",
    "upscale",
    "convert",
    "metadata_strip",
    "watermark_text",
    "watermark_image",
})


def _finite_number(value: Any, minimum: float, maximum: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if value < minimum or value > maximum:
        raise ValueError(f"{name} is outside the supported range")
    return value


def validate_advanced_parameters(
    operation: str,
    params: Mapping[str, Any],
    *,
    has_mask: bool,
    has_overlay: bool,
) -> None:
    if operation == "background_remove":
        profile_id = params.get("profile_id", "solid_color")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("background removal profile is invalid")
        if profile_id == "solid_color":
            mode = params.get("mode", "corner")
            if mode not in {"corner", "custom"}:
                raise ValueError("background removal mode is invalid")
            for key in ("red", "green", "blue"):
                value = params.get(key, 255)
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
                    raise ValueError("background color values must be 0..255")
            _finite_number(params.get("tolerance", 24), 0, 255, "background tolerance")
            _finite_number(params.get("feather", 1.5), 0, 64, "background feather")
    elif operation == "adjust":
        for key in ("brightness", "contrast", "saturation", "sharpness"):
            _finite_number(params.get(key, 1.0), 0, 4, key)
        _finite_number(params.get("gamma", 1.0), 0.1, 5, "gamma")
    elif operation == "auto_color":
        _finite_number(params.get("cutoff", 0.5), 0, 20, "autocontrast cutoff")
    elif operation == "denoise":
        profile_id = params.get("profile_id", "local_median")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("denoise profile is invalid")
        size = params.get("size", 3)
        if isinstance(size, bool) or not isinstance(size, int) or size not in {3, 5, 7, 9}:
            raise ValueError("median size must be 3, 5, 7, or 9")
    elif operation == "deblur":
        profile_id = params.get("profile_id", "local_unsharp")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("deblur profile is invalid")
        _finite_number(params.get("radius", 2.0), 0.1, 16, "unsharp radius")
        percent = params.get("percent", 150)
        threshold = params.get("threshold", 3)
        if isinstance(percent, bool) or not isinstance(percent, int) or not 1 <= percent <= 500:
            raise ValueError("unsharp percent is invalid")
        if isinstance(threshold, bool) or not isinstance(threshold, int) or not 0 <= threshold <= 255:
            raise ValueError("unsharp threshold is invalid")
    elif operation == "jpeg_artifact":
        profile_id = params.get("profile_id", "local_jpeg_cleanup")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("JPEG cleanup profile is invalid")
        _finite_number(params.get("strength", 1.0), 0, 3, "JPEG cleanup strength")
    elif operation == "upscale":
        profile_id = params.get("profile_id", "local_lanczos")
        if not isinstance(profile_id, str) or not profile_id:
            raise ValueError("upscale profile is invalid")
        scale = params.get("scale", 2)
        if isinstance(scale, bool) or not isinstance(scale, int) or scale not in {2, 3, 4}:
            raise ValueError("upscale scale must be 2, 3, or 4")
    elif operation in {"convert", "metadata_strip"}:
        format_name = str(params.get("format", "png")).lower()
        if format_name not in {"png", "jpeg", "webp", "tiff"}:
            raise ValueError("output format is unsupported")
        strip = params.get("strip_metadata", True)
        if strip not in {True, False}:
            raise ValueError("strip_metadata must be boolean")
        if operation == "metadata_strip" and strip is not True:
            raise ValueError("metadata_strip always removes metadata")
        if strip is False and format_name not in METADATA_PRESERVING_FORMATS:
            raise ValueError("generation metadata cannot be preserved in this output format")
        quality = params.get("quality", 92)
        if isinstance(quality, bool) or not isinstance(quality, int) or not 1 <= quality <= 100:
            raise ValueError("output quality is invalid")
    elif operation == "watermark_text":
        text = params.get("text")
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError("watermark text is invalid")
        for key in ("x", "y"):
            _finite_number(params.get(key, 0.02), 0, 1, key)
        size = params.get("font_size", 32)
        if isinstance(size, bool) or not isinstance(size, int) or not 8 <= size <= 512:
            raise ValueError("watermark font size is invalid")
        opacity = params.get("opacity", 180)
        if isinstance(opacity, bool) or not isinstance(opacity, int) or not 0 <= opacity <= 255:
            raise ValueError("watermark opacity is invalid")
        for key in ("tile", "balloon"):
            if params.get(key, False) not in {True, False}:
                raise ValueError(f"text overlay {key} must be boolean")
        font_id = params.get("font_id", "default")
        if not isinstance(font_id, str) or not font_available(font_id):
            raise ValueError("text overlay font is unavailable")
        _color(params.get("color", "white"), "text color")
        _color(params.get("outline_color", "#000000"), "outline color")
        _color(params.get("balloon_color", "#ffffff"), "balloon color")
        outline = params.get("outline_width", 0)
        if isinstance(outline, bool) or not isinstance(outline, int) or not 0 <= outline <= 32:
            raise ValueError("text outline width is invalid")
        _finite_number(params.get("rotation", 0), -180, 180, "text rotation")
        _finite_number(params.get("line_spacing", 1.2), 0.8, 3, "line spacing")
        if params.get("align", "left") not in {"left", "center", "right"}:
            raise ValueError("text alignment is invalid")
        if params.get("tile", False) and params.get("balloon", False):
            raise ValueError("a speech balloon cannot be tiled")
    elif operation == "watermark_image":
        if not has_overlay:
            raise ValueError("image watermark requires an overlay asset")
        _finite_number(params.get("x", 0.02), 0, 1, "x")
        _finite_number(params.get("y", 0.02), 0, 1, "y")
        _finite_number(params.get("scale", 0.25), 0.01, 2, "watermark scale")
        _finite_number(params.get("rotation", 0), -180, 180, "overlay rotation")
        opacity = params.get("opacity", 180)
        if isinstance(opacity, bool) or not isinstance(opacity, int) or not 0 <= opacity <= 255:
            raise ValueError("watermark opacity is invalid")
    if has_mask and operation not in {"background_remove", "adjust", "auto_color", "denoise", "deblur", "jpeg_artifact"}:
        raise ValueError(f"{operation} does not accept a mask")


def _load_rgba(content: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(content)) as opened:
            opened.load()
            return opened.convert("RGBA")
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError) as exc:
        raise ValueError("advanced image tool input is invalid") from exc


def _apply_mask(source: Image.Image, processed: Image.Image, mask: Image.Image | None) -> Image.Image:
    return processed if mask is None else Image.composite(processed, source, mask.convert("L"))


def _solid_background_remove(source: Image.Image, params: Mapping[str, Any]) -> Image.Image:
    rgb = source.convert("RGB")
    mode = params.get("mode", "corner")
    if mode == "custom":
        background = (
            int(params.get("red", 255)),
            int(params.get("green", 255)),
            int(params.get("blue", 255)),
        )
    else:
        samples = [
            rgb.getpixel((0, 0)),
            rgb.getpixel((max(0, rgb.width - 1), 0)),
            rgb.getpixel((0, max(0, rgb.height - 1))),
            rgb.getpixel((max(0, rgb.width - 1), max(0, rgb.height - 1))),
        ]
        background = tuple(int(sum(sample[index] for sample in samples) / len(samples)) for index in range(3))
    diff = ImageChops.difference(rgb, Image.new("RGB", rgb.size, background))
    channels = diff.split()
    magnitude = ImageChops.lighter(ImageChops.lighter(channels[0], channels[1]), channels[2])
    tolerance = int(float(params.get("tolerance", 24)))
    alpha = magnitude.point(lambda value: 0 if value <= tolerance else 255, mode="L")
    feather = float(params.get("feather", 1.5))
    if feather > 0:
        alpha = alpha.filter(ImageFilter.GaussianBlur(feather))
    result = source.copy()
    result.putalpha(alpha)
    return result


# Generation fields that may be re-embedded when an export keeps metadata.
# This mirrors the Metadata Inspector projection: raw provider chunks such as
# ComfyUI prompt/workflow graphs (which may carry filesystem paths) and
# arbitrary text chunks are never copied.
METADATA_PRESERVING_FORMATS = frozenset({"png", "jpeg", "webp"})
_A1111_SETTINGS = (
    ("steps", "Steps"), ("sampler", "Sampler"), ("cfg_scale", "CFG scale"), ("seed", "Seed"),
    ("size", "Size"), ("model_hash", "Model hash"), ("model", "Model"), ("clip_skip", "Clip skip"),
)


def _settings_value(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    text = str(value).replace("\n", " ").replace(",", " ").strip()
    if not text or len(text) > 256 or "/" in text or "\\" in text:
        return None
    return text


def safe_generation_parameters(metadata: Mapping[str, Any]) -> str | None:
    """Rebuild an A1111-style ``parameters`` text from the safe projection."""

    prompt = metadata.get("prompt") if isinstance(metadata.get("prompt"), str) else ""
    negative = metadata.get("negative_prompt") if isinstance(metadata.get("negative_prompt"), str) else ""
    settings = []
    for key, label in _A1111_SETTINGS:
        value = _settings_value(metadata.get(key))
        if value is not None:
            settings.append(f"{label}: {value}")
    if not prompt.strip() and not negative.strip() and not settings:
        return None
    lines = [prompt.strip()]
    if negative.strip():
        lines.append("Negative prompt: " + negative.strip())
    if settings:
        lines.append(", ".join(settings))
    return "\n".join(lines)[:64_000]


def _exif_user_comment(text: str) -> bytes:
    exif = Image.Exif()
    exif.get_ifd(0x8769)[0x9286] = b"UNICODE\0" + text.encode("utf-16-be")
    return exif.tobytes()


def _encode(
    result: Image.Image,
    params: Mapping[str, Any],
    *,
    default_format: str = "png",
    preserved_parameters: str | None = None,
    metadata_plan: MetadataWritePlan | None = None,
    preserved_metadata: ImageMetadataBundle | None = None,
    metadata_source_checksum: str | None = None,
) -> tuple[bytes, str]:
    format_name = str(params.get("format", default_format)).lower()
    quality = int(params.get("quality", 92))
    strip_metadata = params.get("strip_metadata", True) is not False
    keep = None if strip_metadata else preserved_parameters
    output = BytesIO()
    if format_name == "jpeg":
        background = Image.new("RGB", result.size, (255, 255, 255))
        if result.mode == "RGBA":
            background.paste(result, mask=result.getchannel("A"))
        else:
            background.paste(result.convert("RGB"))
        jpeg_kwargs: dict[str, Any] = {"format": "JPEG", "quality": quality, "optimize": True}
        if metadata_plan and metadata_plan.icc_profile:
            jpeg_kwargs["icc_profile"] = metadata_plan.icc_profile
        if metadata_plan is None and keep:
            jpeg_kwargs["exif"] = _exif_user_comment(keep)
        background.save(output, **jpeg_kwargs)
        encoded = output.getvalue()
        if (
            metadata_plan is not None
            and not strip_metadata
            and preserved_metadata is not None
            and metadata_source_checksum
        ):
            encoded = embed_jpeg_metadata(
                encoded,
                preserved_metadata,
                source_checksum=metadata_source_checksum,
            )
        return encoded, "image/jpeg"
    if format_name == "webp":
        webp_kwargs: dict[str, Any] = {"format": "WEBP", "quality": quality, "method": 6}
        if metadata_plan is not None:
            if metadata_plan.exif_bytes:
                webp_kwargs["exif"] = metadata_plan.exif_bytes
            if metadata_plan.xmp:
                webp_kwargs["xmp"] = metadata_plan.xmp
        elif keep:
            webp_kwargs["exif"] = _exif_user_comment(keep)
        if metadata_plan and metadata_plan.icc_profile:
            webp_kwargs["icc_profile"] = metadata_plan.icc_profile
        result.save(output, **webp_kwargs)
        return output.getvalue(), "image/webp"
    if format_name == "tiff":
        tiff_kwargs: dict[str, Any] = {"format": "TIFF", "compression": "tiff_deflate"}
        if metadata_plan and metadata_plan.icc_profile:
            tiff_kwargs["icc_profile"] = metadata_plan.icc_profile
        result.save(output, **tiff_kwargs)
        return output.getvalue(), "image/tiff"
    save_kwargs: dict[str, Any] = {"format": "PNG", "optimize": True}
    if metadata_plan is not None:
        if metadata_plan.pnginfo is not None:
            save_kwargs["pnginfo"] = metadata_plan.pnginfo
        if metadata_plan.exif_bytes:
            save_kwargs["exif"] = metadata_plan.exif_bytes
        if metadata_plan.icc_profile:
            save_kwargs["icc_profile"] = metadata_plan.icc_profile
    elif keep:
        info = PngInfo()
        info.add_itxt("parameters", keep)
        save_kwargs["pnginfo"] = info
    result.save(output, **save_kwargs)
    return output.getvalue(), "image/png"


_NAMED_COLORS = {"white": (255, 255, 255), "black": (0, 0, 0)}


def _color(value: Any, name: str) -> tuple[int, int, int]:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _NAMED_COLORS:
            return _NAMED_COLORS[lowered]
        if len(lowered) == 7 and lowered.startswith("#"):
            try:
                return tuple(int(lowered[index:index + 2], 16) for index in (1, 3, 5))  # type: ignore[return-value]
            except ValueError:
                pass
    raise ValueError(f"{name} must be #RRGGBB")


def _text_layer(source_size: tuple[int, int], params: Mapping[str, Any]) -> Image.Image:
    """Render one text block (optionally ballooned) on a transparent layer."""

    size = int(params.get("font_size", 32))
    font = load_font(str(params.get("font_id", "default")), size)
    text = str(params["text"]).replace("\r\n", "\n")
    opacity = int(params.get("opacity", 180))
    fill = (*_color(params.get("color", "white"), "text color"), opacity)
    outline_width = int(params.get("outline_width", 0))
    outline = (*_color(params.get("outline_color", "#000000"), "outline color"), opacity)
    align = str(params.get("align", "left"))
    spacing = max(0, int(size * (float(params.get("line_spacing", 1.2)) - 1.0)))
    probe = ImageDraw.Draw(Image.new("RGBA", (1, 1)))
    box = probe.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align=align, stroke_width=outline_width)
    text_width, text_height = max(1, int(round(box[2] - box[0]))), max(1, int(round(box[3] - box[1])))
    balloon = bool(params.get("balloon", False))
    pad = max(8, size // 2) if balloon else 0
    tail = max(12, size) if balloon else 0
    block = Image.new("RGBA", (text_width + pad * 2 + 4, text_height + pad * 2 + tail + 4), (0, 0, 0, 0))
    draw = ImageDraw.Draw(block)
    if balloon:
        body = (2, 2, block.width - 3, block.height - tail - 3)
        # Speech balloons are opaque panels; opacity only applies to the text.
        balloon_fill = (*_color(params.get("balloon_color", "#ffffff"), "balloon color"), 255)
        border = (*_color(params.get("outline_color", "#000000"), "outline color"), 255)
        draw.rounded_rectangle(body, radius=max(8, min(body[2], body[3]) // 3), fill=balloon_fill, outline=border, width=max(2, size // 12))
        tip_x = block.width // 3
        draw.polygon(
            [(tip_x - tail // 2, body[3] - 2), (tip_x + tail // 2, body[3] - 2), (tip_x - tail // 3, block.height - 2)],
            fill=balloon_fill,
            outline=border,
        )
        draw.line([(tip_x - tail // 2 + 2, body[3] - 1), (tip_x + tail // 2 - 2, body[3] - 1)], fill=balloon_fill, width=max(2, size // 12) + 1)
    draw.multiline_text(
        (pad + 2 - int(box[0]), pad + 2 - int(box[1])),
        text,
        font=font,
        fill=fill,
        spacing=spacing,
        align=align,
        stroke_width=outline_width,
        stroke_fill=outline if outline_width else None,
    )
    rotation = float(params.get("rotation", 0))
    if abs(rotation) > 1e-6:
        block = block.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True)
    return block


def _place(block: Image.Image, source_size: tuple[int, int], params: Mapping[str, Any]) -> tuple[int, int]:
    x = int(float(params.get("x", 0.02)) * max(0, source_size[0] - block.width))
    y = int(float(params.get("y", 0.02)) * max(0, source_size[1] - block.height))
    return x, y


def apply_advanced_image_tool(
    source_bytes: bytes,
    operation: str,
    params: Mapping[str, Any],
    *,
    mask_bytes: bytes | None = None,
    overlay_bytes: bytes | None = None,
    operator_profiles_json: str | None = None,
) -> tuple[bytes, str, int, int]:
    profile_id = params.get("profile_id") if isinstance(params.get("profile_id"), str) else None
    profile = resolve_profile(operation, profile_id, operator_profiles_json) if profile_id else None
    if profile_id is not None and profile is None:
        raise ValueError("image tool profile is unknown")
    if profile is not None and not profile.builtin:
        if not profile.available:
            # Never substitute a builtin for an unavailable AI profile.
            raise ValueError("image tool profile is unavailable")
        payload = run_external_profile(profile, source_bytes, params)
        source = _load_rgba(source_bytes)
        result = _load_rgba(payload)
        if operation == "upscale":
            scale = int(params.get("scale", 2))
            target = (source.width * scale, source.height * scale)
            if result.size != target:
                result = result.resize(target, Image.Resampling.LANCZOS)
        elif result.size != source.size:
            raise ValueError("external image tool output dimensions changed")
        if mask_bytes is not None and operation != "upscale":
            result = _apply_mask(source, result, _load_rgba(mask_bytes).convert("L"))
        encoded, mime = _encode(result, {"format": "png"})
        return encoded, mime, result.width, result.height

    source = _load_rgba(source_bytes)
    mask = _load_rgba(mask_bytes).convert("L") if mask_bytes is not None else None

    if operation == "background_remove":
        if profile_id not in {None, "solid_color"}:
            raise ValueError("background removal profile is unavailable")
        processed = _solid_background_remove(source, params)
        result = _apply_mask(source, processed, mask)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation == "adjust":
        alpha = source.getchannel("A")
        rgb = source.convert("RGB")
        rgb = ImageEnhance.Brightness(rgb).enhance(float(params.get("brightness", 1.0)))
        rgb = ImageEnhance.Contrast(rgb).enhance(float(params.get("contrast", 1.0)))
        rgb = ImageEnhance.Color(rgb).enhance(float(params.get("saturation", 1.0)))
        rgb = ImageEnhance.Sharpness(rgb).enhance(float(params.get("sharpness", 1.0)))
        gamma = float(params.get("gamma", 1.0))
        if abs(gamma - 1.0) > 1e-6:
            inverse = 1.0 / gamma
            lut = [max(0, min(255, round(((value / 255.0) ** inverse) * 255))) for value in range(256)]
            rgb = rgb.point(lut * 3)
        processed = rgb.convert("RGBA")
        processed.putalpha(alpha)
        result = _apply_mask(source, processed, mask)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation == "auto_color":
        alpha = source.getchannel("A")
        processed = ImageOps.autocontrast(source.convert("RGB"), cutoff=float(params.get("cutoff", 0.5))).convert("RGBA")
        processed.putalpha(alpha)
        result = _apply_mask(source, processed, mask)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation == "denoise":
        if profile_id not in {None, "local_median"}:
            raise ValueError("denoise profile is unavailable")
        processed = source.filter(ImageFilter.MedianFilter(int(params.get("size", 3))))
        result = _apply_mask(source, processed, mask)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation == "deblur":
        if profile_id not in {None, "local_unsharp"}:
            raise ValueError("deblur profile is unavailable")
        processed = source.filter(ImageFilter.UnsharpMask(
            radius=float(params.get("radius", 2.0)),
            percent=int(params.get("percent", 150)),
            threshold=int(params.get("threshold", 3)),
        ))
        result = _apply_mask(source, processed, mask)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation == "jpeg_artifact":
        if profile_id not in {None, "local_jpeg_cleanup"}:
            raise ValueError("JPEG cleanup profile is unavailable")
        strength = float(params.get("strength", 1.0))
        size = 3 if strength < 1.5 else 5
        processed = source.filter(ImageFilter.MedianFilter(size)).filter(
            ImageFilter.UnsharpMask(radius=1.5, percent=100 + int(40 * strength), threshold=4)
        )
        result = _apply_mask(source, processed, mask)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation == "upscale":
        if profile_id not in {None, "local_lanczos"}:
            raise ValueError("upscale profile is unavailable")
        scale = int(params.get("scale", 2))
        result = source.resize((source.width * scale, source.height * scale), Image.Resampling.LANCZOS)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation in {"convert", "metadata_strip"}:
        result = source
        encode_params = dict(params)
        encode_params["strip_metadata"] = operation == "metadata_strip" or params.get("strip_metadata", True) is not False
        metadata = None
        metadata_plan = None
        metadata_checksum = hashlib.sha256(source_bytes).hexdigest()
        with Image.open(BytesIO(source_bytes)) as opened:
            opened.load()
            metadata = extract_image_metadata(opened)
        metadata_plan = plan_metadata_write(
            metadata,
            target=str(encode_params.get("format", "png")).lower(),
            source_checksum=metadata_checksum,
            preserve=not encode_params["strip_metadata"],
        )
        encoded, mime = _encode(
            result,
            encode_params,
            metadata_plan=metadata_plan,
            preserved_metadata=metadata,
            metadata_source_checksum=metadata_checksum,
        )
    elif operation == "watermark_text":
        result = source.copy()
        layer = Image.new("RGBA", source.size, (0, 0, 0, 0))
        block = _text_layer(source.size, params)
        size = int(params.get("font_size", 32))
        if bool(params.get("tile", False)):
            step_x, step_y = block.width + size * 2, block.height + size * 2
            offset_x = int(float(params.get("x", 0.02)) * step_x)
            offset_y = int(float(params.get("y", 0.02)) * step_y)
            for ty in range(offset_y - step_y, source.height + step_y, step_y):
                for tx in range(offset_x - step_x, source.width + step_x, step_x):
                    layer.paste(block, (tx, ty), block)
        else:
            x, y = _place(block, source.size, params)
            layer.paste(block, (x, y), block)
        result = Image.alpha_composite(result, layer)
        encoded, mime = _encode(result, {"format": "png"})
    elif operation == "watermark_image":
        if overlay_bytes is None:
            raise ValueError("watermark image bytes are required")
        overlay = _load_rgba(overlay_bytes)
        scale = float(params.get("scale", 0.25))
        target_width = max(1, int(source.width * scale))
        target_height = max(1, int(overlay.height * target_width / max(1, overlay.width)))
        overlay = overlay.resize((target_width, target_height), Image.Resampling.LANCZOS)
        opacity = int(params.get("opacity", 180))
        alpha = overlay.getchannel("A").point(lambda value: int(value * opacity / 255))
        overlay.putalpha(alpha)
        rotation = float(params.get("rotation", 0))
        if abs(rotation) > 1e-6:
            overlay = overlay.rotate(rotation, resample=Image.Resampling.BICUBIC, expand=True)
        x, y = _place(overlay, source.size, params)
        result = source.copy()
        layer = Image.new("RGBA", source.size, (0, 0, 0, 0))
        layer.paste(overlay, (x, y), overlay)
        result = Image.alpha_composite(result, layer)
        encoded, mime = _encode(result, {"format": "png"})
    else:
        raise ValueError("unsupported advanced image tool operation")

    return encoded, mime, result.width, result.height
