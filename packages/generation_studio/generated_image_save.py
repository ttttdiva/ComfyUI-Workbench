"""生成画像の保存形式と、生成後の安全な再符号化。"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from io import BytesIO
from typing import Any, Literal

from PIL import Image, ImageColor, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

from .image_metadata import ImageMetadataBundle, extract_image_metadata, plan_metadata_write
from .image_postprocess import ImagePostprocessError
from .image_save_settings import ImageSaveSettings
from .security import reject_prompt_source, reject_secret_or_path

IMAGE_SAVE_FAILURE_CODE = "image_save_failed"
_IMAGE_SAVE_CHECKSUM = re.compile(r"^[a-f0-9]{64}$")
_OPAQUE_SELECTION_ID = re.compile(r"^(?:ims|imd|ien)_[A-Za-z0-9_-]{8,160}$")
_CATALOG_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._~-]{0,127}$")
_PROVIDER_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$")
_PROVIDER_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}$")
_LORA_ID = re.compile(r"^wad_[A-Za-z0-9_-]{8,160}$")
_WORKFLOW_ID = re.compile(r"^(?:wfd|wfv)_[A-Za-z0-9_-]{8,160}$")


class GeneratedImageSaveError(ImagePostprocessError):
    """Bounded failure raised when an explicit output format cannot be saved."""

    def __init__(self, message: str = "generated image save failed") -> None:
        super().__init__("auto_mosaic_detection_failed", message)
        self.code = IMAGE_SAVE_FAILURE_CODE


@dataclass(frozen=True)
class GeneratedImageSaveResult:
    content: bytes
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]
    width: int
    height: int
    output_checksum: str
    provenance: Mapping[str, Any]


def normalize_image_save_settings(value: Any) -> ImageSaveSettings | None:
    """Validate a persisted image-save envelope without coercing values."""

    if value is None:
        return None
    if isinstance(value, ImageSaveSettings):
        return value
    try:
        return ImageSaveSettings.model_validate(value)
    except (TypeError, ValueError) as exc:
        raise GeneratedImageSaveError("image_save settings are invalid") from exc


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return value if isinstance(value, Mapping) else {}


def _safe_text(
    value: Any,
    *,
    limit: int = 100_000,
    allow_empty: bool = False,
    prompt_source: bool = False,
) -> str | None:
    if not isinstance(value, str) or (not value and not allow_empty) or len(value) > limit:
        return None
    try:
        reject_secret_or_path({"value": value}, "generated_image_save")
        if prompt_source:
            reject_prompt_source(value, "generated_image_save.prompt")
    except ValueError:
        return None
    return value


def _safe_identifier(value: Any, pattern: re.Pattern[str]) -> str | None:
    return value if isinstance(value, str) and pattern.fullmatch(value) else None


def _safe_model_identifier(value: Any, pattern: re.Pattern[str]) -> str | None:
    if not isinstance(value, str) or len(value) > 160 or not pattern.fullmatch(value):
        return None
    if ".." in value or "//" in value or value.endswith("/"):
        return None
    try:
        reject_secret_or_path({"model_identifier": value}, "generated_image_save.model_identity")
    except ValueError:
        return None
    return value


def _safe_graph_text(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > 2_000_000:
        return None
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError, RecursionError):
        return None
    stripped = _strip_comfy_runtime_fingerprints(parsed)
    if stripped is not parsed:
        return json.dumps(stripped, ensure_ascii=False, separators=(",", ":"))
    return value


def _strip_comfy_runtime_fingerprints(graph: Any) -> Any:
    """ComfyUI が API prompt の node へ付ける ``is_changed`` を除く。

    ``is_changed`` は実行キャッシュ判定用の fingerprint で、custom node によっては
    モデルの絶対パス・mtime・size を含む（Kaloscope の encoder loader など）。graph の
    再現には使われないため、画像 metadata へは残さない。該当が無ければ同じ object を返す。
    """

    if not isinstance(graph, Mapping):
        return graph
    if not any(isinstance(node, Mapping) and "is_changed" in node for node in graph.values()):
        return graph
    return {
        key: ({name: value for name, value in node.items() if name != "is_changed"} if isinstance(node, Mapping) else node)
        for key, node in graph.items()
    }


def _safe_metadata_bundle(
    bundle: ImageMetadataBundle,
    *,
    fail_on_graph: bool = False,
) -> ImageMetadataBundle:
    """Drop only unsafe graph fields while retaining ordinary AI metadata."""

    def sanitize_fields(values: Mapping[str, Any], *, include_graph: bool = True) -> dict[str, str]:
        result: dict[str, str] = {}
        for raw_key, raw_value in values.items():
            key = str(raw_key)
            if not include_graph and key.casefold() in {"xmp", "xml:com.adobe.xmp"}:
                # XMP is carried by ImageMetadataBundle.xmp and has its own
                # XML-aware safety/round-trip path. It is not plain text.
                continue
            if key in {"prompt", "workflow"}:
                if not include_graph:
                    continue
                graph = _safe_graph_text(raw_value)
                if graph is None:
                    if fail_on_graph:
                        raise GeneratedImageSaveError("generation workflow metadata is invalid")
                    continue
                result[key] = graph
                continue
            if not isinstance(raw_value, str):
                continue
            try:
                reject_secret_or_path({key: raw_value}, "generated_image_save.metadata")
            except ValueError:
                continue
            result[key] = raw_value
        return result

    studio = getattr(bundle, "studio", {})
    studio = dict(studio) if isinstance(studio, Mapping) else {}
    try:
        reject_secret_or_path(studio, "generated_image_save.studio")
    except ValueError as exc:
        raise GeneratedImageSaveError("generation metadata projection is unsafe") from exc

    prompt_fields = {
        "prompt",
        "negative_prompt",
        "actual_prompt",
        "actual_negative_prompt",
        "draft_positive_prompt",
        "draft_negative_prompt",
        "original_prompt",
        "expanded_prompt",
    }

    def validate_prompt_fields(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, child in value.items():
                if str(key) in prompt_fields and isinstance(child, str):
                    try:
                        reject_prompt_source(child, f"generated_image_save.studio.{key}")
                    except ValueError as exc:
                        raise GeneratedImageSaveError("generation metadata projection is unsafe") from exc
                else:
                    validate_prompt_fields(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                validate_prompt_fields(child)

    validate_prompt_fields(studio)
    return replace(
        bundle,
        text=sanitize_fields(bundle.text, include_graph=False),
        comfy=sanitize_fields(bundle.comfy),
        novelai=sanitize_fields(bundle.novelai),
        studio=studio,
    )


def _orientation(bundle: ImageMetadataBundle) -> int | None:
    raw = getattr(bundle, "exif_bytes", None)
    if not isinstance(raw, bytes) or not raw:
        return None
    try:
        exif = Image.Exif()
        exif.load(raw)
        value = exif.get(274)
        return value if isinstance(value, int) and 1 <= value <= 8 else None
    except (KeyError, OSError, TypeError, ValueError, UnicodeError):
        return None


def _normalized_exif(bundle: ImageMetadataBundle) -> ImageMetadataBundle:
    raw = getattr(bundle, "exif_bytes", None)
    if not isinstance(raw, bytes) or not raw or _orientation(bundle) in (None, 1):
        return bundle
    try:
        exif = Image.Exif()
        exif.load(raw)
        exif[274] = 1
        return replace(bundle, exif_bytes=exif.tobytes())
    except (OSError, TypeError, ValueError, UnicodeError):
        return bundle


def _exif_matches(expected_bytes: bytes, image: Image.Image) -> bool:
    try:
        expected = Image.Exif()
        expected.load(expected_bytes)
        actual = image.getexif()
        pointer_tags = {0x8769, 0x8825}
        if any(
            actual.get(tag) != value
            for tag, value in expected.items()
            if tag not in pointer_tags
        ):
            return False
        for ifd_tag in (0x8769, 0x8825):
            expected_ifd = expected.get_ifd(ifd_tag)
            actual_ifd = actual.get_ifd(ifd_tag)
            if any(actual_ifd.get(tag) != value for tag, value in expected_ifd.items()):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _apply_source_orientation(image: Image.Image, bundle: ImageMetadataBundle) -> Image.Image:
    orientation = _orientation(bundle)
    if orientation in (None, 1):
        return image
    try:
        image.info["exif"] = bundle.exif_bytes
        return ImageOps.exif_transpose(image)
    except (OSError, TypeError, ValueError) as exc:
        raise GeneratedImageSaveError("image orientation could not be normalized") from exc


def _reject_animated_webp_source(content: bytes) -> None:
    """Keep GIF/animated WebP and other multi-frame inputs on their own path."""

    try:
        with Image.open(BytesIO(content)) as opened:
            if bool(getattr(opened, "is_animated", False)) or int(getattr(opened, "n_frames", 1)) > 1:
                raise GeneratedImageSaveError("animated images cannot be saved as WebP")
    except GeneratedImageSaveError:
        raise
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError, TypeError) as exc:
        raise GeneratedImageSaveError("generated image could not be decoded") from exc


def _rgba_background(image: Image.Image, background: str) -> Image.Image:
    try:
        color = ImageColor.getrgb(background)
    except (TypeError, ValueError) as exc:
        raise GeneratedImageSaveError("jpeg_background is invalid") from exc
    rgba = image.convert("RGBA")
    canvas = Image.new("RGB", rgba.size, color)
    canvas.paste(rgba, mask=rgba.getchannel("A"))
    return canvas


def build_generation_studio_projection(
    request: Mapping[str, Any] | None,
    *,
    manifest: Mapping[str, Any] | None = None,
    generation_facts: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the bounded generation projection embedded in output metadata."""

    source = dict(_mapping(request))
    pinned = dict(_mapping(manifest))
    selection = dict(_mapping(pinned.get("image_selection") or source.get("image_selection")))
    settings: dict[str, Any] = {}
    prompt_pin = _mapping(source.get("prompt_pin"))
    for candidate in (
        source.get("generation_settings"),
        selection.get("settings"),
        prompt_pin.get("settings"),
        _mapping(pinned.get("image_selection")).get("settings"),
    ):
        if isinstance(candidate, Mapping):
            settings.update(candidate)

    projection: dict[str, Any] = {}
    actual_prompt = pinned.get("prompt") if isinstance(pinned.get("prompt"), str) else source.get("prompt")
    actual_negative = pinned.get("negative_prompt") if isinstance(pinned.get("negative_prompt"), str) else source.get("negative_prompt")
    resolution = _mapping(source.get("recommendation_resolution"))
    draft_prompt = _safe_text(resolution.get("draft_positive_prompt"), allow_empty=True, prompt_source=True)
    if draft_prompt is None:
        draft_prompt = _safe_text(source.get("draft_positive_prompt"), allow_empty=True, prompt_source=True)
    draft_negative = _safe_text(resolution.get("draft_negative_prompt"), allow_empty=True, prompt_source=True)
    if draft_negative is None:
        draft_negative = _safe_text(source.get("draft_negative_prompt"), allow_empty=True, prompt_source=True)
    safe_actual_prompt = _safe_text(actual_prompt, allow_empty=True, prompt_source=True)
    safe_actual_negative = _safe_text(actual_negative, allow_empty=True, prompt_source=True)
    if draft_prompt is None:
        draft_prompt = safe_actual_prompt
    if draft_negative is None:
        draft_negative = safe_actual_negative
    if draft_prompt is not None:
        projection["prompt"] = draft_prompt
    if draft_negative is not None:
        projection["negative_prompt"] = draft_negative
    if safe_actual_prompt is not None:
        projection["actual_prompt"] = safe_actual_prompt
    if safe_actual_negative is not None:
        projection["actual_negative_prompt"] = safe_actual_negative

    facts = _mapping(generation_facts)
    actual_seed = facts.get("actual_seed")
    if isinstance(actual_seed, int) and not isinstance(actual_seed, bool) and 0 <= actual_seed <= 2**63 - 1:
        projection["seed"] = actual_seed
        projection["actual_seed"] = actual_seed
        projection["seed_provenance"] = (
            facts.get("seed_provenance")
            if facts.get("seed_provenance") in {"provider_reported", "comfy_output_png_graph"}
            else "provider_reported"
        )
    else:
        requested_seed = settings.get("seed", source.get("seed"))
        if isinstance(requested_seed, int) and not isinstance(requested_seed, bool) and 0 <= requested_seed <= 2**63 - 1:
            projection["seed"] = requested_seed
            projection["seed_provenance"] = "requested"

    model_selection_id = _safe_identifier(
        selection.get("image_model_selection_id") or source.get("image_model_selection_id"),
        _OPAQUE_SELECTION_ID,
    )
    if model_selection_id is not None:
        projection["model_selection_id"] = model_selection_id

    model_identity: dict[str, str] = {}
    for key, candidate, pattern in (
        ("provider_id", pinned.get("provider_id") or source.get("provider_id"), _PROVIDER_ID),
        ("model_id", pinned.get("model_id") or source.get("model_id"), _PROVIDER_MODEL_ID),
        ("image_model_selection_id", model_selection_id, _OPAQUE_SELECTION_ID),
        ("engine_id", selection.get("engine_id"), _CATALOG_ID),
        ("family_id", selection.get("family_id"), _CATALOG_ID),
        ("catalog_model_id", selection.get("model_id"), _CATALOG_ID),
    ):
        safe_value = _safe_model_identifier(candidate, pattern)
        if safe_value is not None:
            model_identity[key] = safe_value
    if model_identity:
        projection["model_identity"] = model_identity

    lora_rows: list[dict[str, Any]] = []
    rows = selection.get("lora_selections")
    if isinstance(rows, (list, tuple)):
        for item in rows:
            raw = _mapping(item)
            adapter_id = _safe_identifier(raw.get("adapter_id"), _LORA_ID)
            if adapter_id is None:
                continue
            row: dict[str, Any] = {"adapter_id": adapter_id}
            strength = raw.get("strength")
            if isinstance(strength, (int, float)) and not isinstance(strength, bool) and -2 <= float(strength) <= 2:
                row["strength"] = strength
            if isinstance(raw.get("enabled"), bool) and raw["enabled"] is False:
                row["enabled"] = False
            lora_rows.append(row)
    for index in range(1, 5):
        value = _safe_identifier(settings.get(f"lora_{index}_id"), _LORA_ID)
        if value is not None:
            row = {"adapter_id": value}
            strength = settings.get(f"lora_{index}_strength")
            if isinstance(strength, (int, float)) and not isinstance(strength, bool) and -2 <= float(strength) <= 2:
                row["strength"] = strength
            if isinstance(settings.get(f"lora_{index}_enabled"), bool) and settings[f"lora_{index}_enabled"] is False:
                row["enabled"] = False
            lora_rows.append(row)
    if lora_rows:
        projection["loras"] = list({row["adapter_id"]: row for row in lora_rows}.values())

    for key, value in settings.items():
        if key in {"image_save", "seed", "actual_seed", "seed_provenance"}:
            continue
        if isinstance(value, (str, int, float, bool)):
            if isinstance(value, float) and not (-float("inf") < value < float("inf")):
                continue
            try:
                reject_secret_or_path({key: value}, "generated_image_save.settings")
            except ValueError:
                continue
            projection[key] = value

    # Some provider controls are top-level request fields rather than members
    # of generation_settings (notably aspect_ratio). Preserve those beside
    # the provider-neutral settings when they were not already pinned above.
    for key in (
        "aspect_ratio",
        "resolution",
        "grounding",
        "safety_tolerance",
        "version",
        "quality",
        "output_format",
        "size_preset_id",
        "denoise",
    ):
        value = source.get(key)
        if key in projection or not isinstance(value, (str, int, float, bool)):
            continue
        if isinstance(value, float) and not (-float("inf") < value < float("inf")):
            continue
        try:
            reject_secret_or_path({key: value}, "generated_image_save.settings")
        except ValueError:
            continue
        projection[key] = value

    image_save_value = pinned.get("image_save") or source.get("image_save") or settings.get("image_save")
    if image_save_value is not None:
        try:
            projection["image_save"] = ImageSaveSettings.model_validate(image_save_value).model_dump(mode="json")
        except (TypeError, ValueError):
            pass

    raw_switches = source.get("recommendation_switches")
    if isinstance(raw_switches, Mapping):
        model_switch = _mapping(raw_switches.get("model"))
        lora_switches = _mapping(raw_switches.get("loras"))
        switches = {
            "model": {
                key: value
                for key, value in (("settings_enabled", model_switch.get("settings_enabled")), ("prompt_enabled", model_switch.get("prompt_enabled")))
                if isinstance(value, bool)
            },
            "loras": {
                str(resource_id): {
                    key: value
                    for key, value in (("settings_enabled", _mapping(item).get("settings_enabled")), ("prompt_enabled", _mapping(item).get("prompt_enabled")))
                    if isinstance(value, bool)
                }
                for resource_id, item in lora_switches.items()
                if _LORA_ID.fullmatch(str(resource_id)) and isinstance(item, Mapping)
            },
        }
        projection["recommendation_switches"] = switches

    preset_refs = source.get("recommendation_preset_refs") or selection.get("recommendation_preset_refs")
    if isinstance(preset_refs, (list, tuple)):
        safe_refs: list[dict[str, Any]] = []
        for item in preset_refs:
            raw = _mapping(item)
            preset_id = raw.get("preset_id")
            revision_id = raw.get("revision_id") or raw.get("preset_revision_id")
            checksum = raw.get("checksum")
            if (
                isinstance(preset_id, str) and re.fullmatch(r"^pst_[A-Za-z0-9_-]{8,160}$", preset_id)
                and isinstance(revision_id, str) and re.fullmatch(r"^psr_[A-Za-z0-9_-]{8,160}$", revision_id)
                and isinstance(checksum, str) and _IMAGE_SAVE_CHECKSUM.fullmatch(checksum)
            ):
                row = {"preset_id": preset_id, "revision_id": revision_id, "checksum": checksum}
                if isinstance(raw.get("revision"), int) and raw["revision"] >= 1:
                    row["revision"] = raw["revision"]
                safe_refs.append(row)
        if safe_refs:
            projection["recommendation_preset_refs"] = safe_refs

    for key in ("steps", "sampler", "sampler_name", "cfg", "cfg_scale", "guidance", "scale", "scheduler"):
        value = settings.get(key)
        if value is not None:
            projection[key] = value

    width = settings.get("width", source.get("width", pinned.get("image_width")))
    height = settings.get("height", source.get("height", pinned.get("image_height")))
    if (
        isinstance(width, int)
        and not isinstance(width, bool)
        and isinstance(height, int)
        and not isinstance(height, bool)
        and 1 <= width <= 16_384
        and 1 <= height <= 16_384
    ):
        projection["width"] = width
        projection["height"] = height
        projection["size"] = {"width": width, "height": height}

    workflow: dict[str, str] = {}
    for key in ("workflow_definition_id", "workflow_version_id"):
        value = _safe_identifier(pinned.get(key) or source.get(key), _WORKFLOW_ID)
        if value is not None:
            workflow[key] = value
    for key in ("workflow_hash", "compiled_graph_hash"):
        value = pinned.get(key) or source.get(key)
        if isinstance(value, str) and _IMAGE_SAVE_CHECKSUM.fullmatch(value):
            workflow[key] = value
    workflow_key = _safe_text(source.get("workflow_key"), limit=160)
    if workflow_key is not None:
        workflow["workflow_key"] = workflow_key
    if workflow:
        projection["workflow"] = workflow

    reject_secret_or_path(projection, "generated_image_save.studio")
    return projection


def capture_image_metadata(content: bytes) -> ImageMetadataBundle:
    """Extract source metadata before any mosaic or format conversion."""

    try:
        with Image.open(BytesIO(content)) as image:
            image.load()
            return _safe_metadata_bundle(extract_image_metadata(image), fail_on_graph=True)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise GeneratedImageSaveError("generated image metadata could not be read") from exc


def save_generated_image(
    content: bytes,
    *,
    mime_type: str,
    settings: ImageSaveSettings | Mapping[str, Any],
    source_metadata: ImageMetadataBundle | None = None,
    studio_projection: Mapping[str, Any] | None = None,
    source_checksum: str | None = None,
    source_content: bytes | None = None,
) -> GeneratedImageSaveResult:
    """Convert generated bytes to the requested format and re-embed safe metadata."""

    resolved = normalize_image_save_settings(settings)
    if resolved is None:
        raise GeneratedImageSaveError("image_save settings are missing")
    if not isinstance(content, (bytes, bytearray)) or not content:
        raise GeneratedImageSaveError("generated image is empty")
    source_payload = bytes(content)
    if resolved.format == "webp":
        _reject_animated_webp_source(source_payload)
    checksum = source_checksum or hashlib.sha256(source_content or source_payload).hexdigest()
    if not _IMAGE_SAVE_CHECKSUM.fullmatch(checksum):
        raise GeneratedImageSaveError("generated image source checksum is invalid")
    if source_content is not None and hashlib.sha256(source_content).hexdigest() != checksum:
        raise GeneratedImageSaveError("generated image source checksum mismatch")
    metadata = _safe_metadata_bundle(
        source_metadata or capture_image_metadata(source_payload),
        fail_on_graph=True,
    )
    if studio_projection:
        projection = dict(studio_projection)
        reject_secret_or_path(projection, "generated_image_save.studio")
        try:
            metadata = replace(metadata, studio=projection)
        except TypeError as exc:
            raise GeneratedImageSaveError("image metadata projection is unavailable") from exc
    normalized_metadata = _normalized_exif(metadata)
    try:
        with Image.open(BytesIO(source_payload)) as opened:
            opened.load()
            image = _apply_source_orientation(opened.copy(), metadata)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise GeneratedImageSaveError("generated image could not be decoded") from exc

    target = resolved.format
    expected_alpha = None
    if target == "webp" and ("A" in image.getbands() or "transparency" in image.info):
        expected_alpha = image.convert("RGBA").getchannel("A").tobytes()
    plan = plan_metadata_write(
        normalized_metadata,
        target=target,
        source_checksum=checksum,
        preserve=True,
    )
    unsafe_graph_warning = any(
        any(key in warning.casefold() for key in ("prompt", "workflow"))
        and any(marker in warning.casefold() for marker in ("unsafe", "omitted", "preserv", "exceeded", "limit"))
        for warning in plan.warnings
    )
    if unsafe_graph_warning:
        raise GeneratedImageSaveError("generation workflow metadata could not be safely preserved")
    if target == "webp":
        if normalized_metadata.exif_bytes and not plan.exif_bytes:
            raise GeneratedImageSaveError("WebP EXIF metadata could not be planned for preservation")
        if normalized_metadata.xmp and not plan.xmp:
            raise GeneratedImageSaveError("WebP XMP metadata could not be planned for preservation")
        if any("xmp metadata exceeded the preservation limit" in warning.casefold() for warning in plan.warnings):
            raise GeneratedImageSaveError("WebP XMP metadata exceeds the preservation limit")
        if any("exif exceeded the webp preservation limit" in warning.casefold() for warning in plan.warnings):
            raise GeneratedImageSaveError("WebP EXIF metadata exceeds the preservation limit")
    output = BytesIO()
    save_kwargs: dict[str, Any] = {}
    if plan.icc_profile:
        save_kwargs["icc_profile"] = plan.icc_profile
    if plan.exif_bytes:
        save_kwargs["exif"] = plan.exif_bytes
    try:
        if target == "jpeg":
            work = _rgba_background(image, resolved.jpeg_background) if image.mode in {"RGBA", "LA", "P"} or "transparency" in image.info else image.convert("RGB")
            work.save(output, format="JPEG", quality=resolved.quality, subsampling=0, optimize=False, **save_kwargs)
        elif target == "webp":
            if plan.xmp:
                save_kwargs["xmp"] = plan.xmp
            work = image
            work.save(
                output,
                format="WEBP",
                lossless=False,
                quality=resolved.quality,
                method=6,
                alpha_quality=100,
                exact=True,
                **save_kwargs,
            )
        else:
            save_kwargs["pnginfo"] = plan.pnginfo
            save_kwargs["optimize"] = False
            work = image
            work.save(output, format="PNG", **save_kwargs)
    except (OSError, ValueError, TypeError) as exc:
        raise GeneratedImageSaveError("generated image could not be encoded") from exc

    encoded = output.getvalue()
    if target == "jpeg":
        try:
            from .image_metadata import embed_jpeg_metadata

            encoded = embed_jpeg_metadata(
                content=encoded,
                bundle=normalized_metadata,
                source_checksum=checksum,
            )
        except (AttributeError, OSError, TypeError, ValueError) as exc:
            raise GeneratedImageSaveError("JPEG metadata could not be embedded") from exc
    restored_metadata: ImageMetadataBundle
    try:
        with Image.open(BytesIO(encoded)) as verified:
            if target == "webp" and verified.format != "WEBP":
                raise GeneratedImageSaveError("encoded WebP format could not be verified")
            verified.load()
            width, height = verified.size
            if target == "webp":
                if plan.icc_profile and verified.info.get("icc_profile") != plan.icc_profile:
                    raise GeneratedImageSaveError("WebP ICC profile could not be preserved")
                if plan.exif_bytes and not verified.info.get("exif"):
                    raise GeneratedImageSaveError("WebP EXIF metadata could not be preserved")
                if plan.xmp and not verified.info.get("xmp"):
                    raise GeneratedImageSaveError("WebP XMP metadata could not be preserved")
                if (
                    expected_alpha is not None
                    and verified.convert("RGBA").getchannel("A").tobytes() != expected_alpha
                ):
                    raise GeneratedImageSaveError("WebP alpha channel could not be preserved exactly")
            restored_metadata = extract_image_metadata(verified)
    except (Image.DecompressionBombError, UnidentifiedImageError, OSError, ValueError) as exc:
        raise GeneratedImageSaveError("encoded image could not be verified") from exc

    if target == "webp":
        if normalized_metadata.xmp and restored_metadata.xmp != normalized_metadata.xmp:
            raise GeneratedImageSaveError("WebP XMP metadata round-trip failed")
        if normalized_metadata.icc_profile and restored_metadata.icc_profile != normalized_metadata.icc_profile:
            raise GeneratedImageSaveError("WebP ICC metadata round-trip failed")
        for expected, actual, label in (
            (normalized_metadata.text, restored_metadata.text, "text"),
            (normalized_metadata.comfy, restored_metadata.comfy, "ComfyUI"),
            (normalized_metadata.novelai, restored_metadata.novelai, "NovelAI"),
        ):
            if any(actual.get(key) != value for key, value in expected.items()):
                raise GeneratedImageSaveError(f"WebP {label} metadata round-trip failed")
        if normalized_metadata.a1111_parameters and restored_metadata.a1111_parameters != normalized_metadata.a1111_parameters:
            raise GeneratedImageSaveError("WebP Automatic1111 metadata round-trip failed")
        expected_studio = (
            normalized_metadata.studio
            if isinstance(normalized_metadata.studio, Mapping)
            else {}
        )
        if any(restored_metadata.studio.get(key) != value for key, value in expected_studio.items()):
            raise GeneratedImageSaveError("WebP Generation Studio metadata round-trip failed")
        if plan.exif_bytes:
            with Image.open(BytesIO(encoded)) as verified_exif:
                if not _exif_matches(plan.exif_bytes, verified_exif):
                    raise GeneratedImageSaveError("WebP EXIF metadata round-trip failed")
    output_checksum = hashlib.sha256(encoded).hexdigest()
    return GeneratedImageSaveResult(
        content=encoded,
        mime_type={"jpeg": "image/jpeg", "webp": "image/webp", "png": "image/png"}[target],
        width=width,
        height=height,
        output_checksum=output_checksum,
        provenance={
            "image_save": {
                "format": target,
                "quality": resolved.quality,
                "jpeg_background": resolved.jpeg_background,
                "source_checksum": checksum,
                "output_checksum": output_checksum,
                "input_byte_size": len(source_payload),
                "output_byte_size": len(encoded),
                "output_smaller": len(encoded) < len(source_payload),
                "metadata_detected": list(normalized_metadata.detected),
                "metadata_embedded": list(plan.embedded),
            }
        },
    )


def public_image_save_provenance(result: Any) -> dict[str, str]:
    """Return bounded scalar save facts suitable for Asset metadata."""

    provenance = getattr(result, "provenance", {})
    details = provenance.get("image_save") if isinstance(provenance, Mapping) else None
    if not isinstance(details, Mapping):
        return {}
    scalar: dict[str, str] = {}
    for key in (
        "format",
        "quality",
        "jpeg_background",
        "source_checksum",
        "output_checksum",
        "input_byte_size",
        "output_byte_size",
    ):
        value = details.get(key)
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            scalar[f"image_save_{key}"] = str(value)
    smaller = details.get("output_smaller")
    if isinstance(smaller, bool):
        scalar["image_save_output_smaller"] = "true" if smaller else "false"
    return scalar


def apply_image_save(*args: Any, **kwargs: Any) -> GeneratedImageSaveResult:
    """Compatibility seam for worker and focused CPU callers."""

    return save_generated_image(*args, **kwargs)


__all__ = [
    "IMAGE_SAVE_FAILURE_CODE",
    "GeneratedImageSaveError",
    "GeneratedImageSaveResult",
    "ImageSaveSettings",
    "apply_image_save",
    "build_generation_studio_projection",
    "capture_image_metadata",
    "normalize_image_save_settings",
    "public_image_save_provenance",
    "save_generated_image",
]
