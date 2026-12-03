"""Image Transform の永続化非依存契約。

Stage 1で固定した入力Asset・変換設定・digest・派生系譜を保ちつつ、
Stage 2ではPillowベースのlocal_media変換エンジンを同じ契約へ接続する。
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import PurePath
from typing import Literal

from PIL import Image, ImageColor, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .image_metadata import (
    embed_jpeg_metadata,
    extract_image_metadata,
    plan_metadata_write,
)

IMAGE_TRANSFORM_INPUT_MIME_TYPES = (
    "image/png",
    "image/jpeg",
    "image/webp",
)
IMAGE_TRANSFORM_EXECUTOR_KIND = "local_media"
IMAGE_TRANSFORM_PURPOSE = "image_transform"


class ImageTransformOutputFormat(StrEnum):
    SAME = "same"
    PNG = "png"
    WEBP = "webp"
    JPEG = "jpeg"


class ImageTransformMetadataPolicy(StrEnum):
    PRESERVE = "preserve"
    DROP = "drop"


class ImageTransformSpec(BaseModel):
    """ユーザーが選ぶ意味論的な画像変換設定。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    output_format: ImageTransformOutputFormat = ImageTransformOutputFormat.SAME
    resize_percent: int = Field(default=100, ge=10, le=100)
    quality: int = Field(default=90, ge=0, le=100)
    webp_lossless: bool = False
    optimize_file_size: bool = False
    metadata_policy: ImageTransformMetadataPolicy = ImageTransformMetadataPolicy.PRESERVE
    jpeg_background: str = Field(default="#ffffff", pattern=r"^#[0-9A-Fa-f]{6}$")

    @field_validator("resize_percent", "quality", mode="before")
    @classmethod
    def integers_only(cls, value: object) -> object:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("image transform numeric settings must be integers")
        return value

    @field_validator("webp_lossless", "optimize_file_size", mode="before")
    @classmethod
    def booleans_only(cls, value: object) -> object:
        if not isinstance(value, bool):
            raise ValueError("image transform flags must be booleans")
        return value

    @model_validator(mode="after")
    def option_combinations_are_typed(self) -> "ImageTransformSpec":
        if self.webp_lossless and self.output_format not in {
            ImageTransformOutputFormat.SAME,
            ImageTransformOutputFormat.WEBP,
        }:
            raise ValueError("webp_lossless requires webp or same output")
        return self


class ImageTransformSourceSnapshot(BaseModel):
    """Preview/Run作成時にサーバーが解決する入力Assetの固定情報。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: str = Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")
    checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: str
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    label: str | None = Field(default=None, max_length=160)

    @field_validator("mime_type")
    @classmethod
    def supported_mime(cls, value: str) -> str:
        normalized = value.strip().lower()
        if normalized not in IMAGE_TRANSFORM_INPUT_MIME_TYPES:
            raise ValueError("image transform source MIME type is unsupported")
        return normalized

    @field_validator("label")
    @classmethod
    def safe_label(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned or any(ord(char) < 0x20 or ord(char) == 0x7F for char in cleaned):
            raise ValueError("image transform source label is invalid")
        return cleaned


class ImageTransformPreparedRequest(BaseModel):
    """Stage 2 がそのままRun request_jsonへ固定できるserver-owned envelope。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    purpose: Literal["image_transform"] = IMAGE_TRANSFORM_PURPOSE
    executor_kind: Literal["local_media"] = IMAGE_TRANSFORM_EXECUTOR_KIND
    output_kind: Literal["image"] = "image"
    input_asset_ids: tuple[str, ...]
    source: ImageTransformSourceSnapshot
    spec: ImageTransformSpec
    resolved_output_format: Literal["png", "webp", "jpeg"]
    output_mime_type: Literal["image/png", "image/webp", "image/jpeg"]
    spec_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def immutable_links_match(self) -> "ImageTransformPreparedRequest":
        if self.input_asset_ids != (self.source.asset_id,):
            raise ValueError("image transform run must contain exactly one source asset")
        if self.spec_digest != image_transform_spec_digest(self.spec):
            raise ValueError("image transform spec digest mismatch")
        expected_format = resolve_image_transform_output_format(
            self.source.mime_type,
            self.spec.output_format,
        )
        if self.resolved_output_format != expected_format:
            raise ValueError("image transform resolved format mismatch")
        expected_mime = image_transform_output_mime_type(expected_format)
        if self.output_mime_type != expected_mime:
            raise ValueError("image transform output MIME type mismatch")
        if self.spec.webp_lossless and expected_format != "webp":
            raise ValueError("webp_lossless requires a WebP result")
        return self


class ImageTransformLineage(BaseModel):
    """source -> derived の監査用最小系譜。storage pathやraw metadataは含めない。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    source_asset_id: str = Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")
    source_checksum: str = Field(pattern=r"^[0-9a-f]{64}$")
    spec_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    derived_asset_id: str | None = Field(
        default=None,
        pattern=r"^ast_[A-Za-z0-9_-]{8,160}$",
    )
    derived_checksum: str | None = Field(
        default=None,
        pattern=r"^[0-9a-f]{64}$",
    )

    @model_validator(mode="after")
    def derived_pair_is_atomic(self) -> "ImageTransformLineage":
        if (self.derived_asset_id is None) != (self.derived_checksum is None):
            raise ValueError("derived asset id and checksum must be recorded together")
        return self


class ImageTransformCapability(BaseModel):
    """Image Transformの公開capability。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    preview_available: Literal[True] = True
    submit_available: Literal[True] = True
    executor_kind: Literal["local_media"] = IMAGE_TRANSFORM_EXECUTOR_KIND
    supported_input_mime_types: tuple[str, ...] = IMAGE_TRANSFORM_INPUT_MIME_TYPES
    supported_output_formats: tuple[ImageTransformOutputFormat, ...] = tuple(
        ImageTransformOutputFormat
    )
    min_resize_percent: int = 10
    max_resize_percent: int = 100
    metadata_policies: tuple[ImageTransformMetadataPolicy, ...] = tuple(
        ImageTransformMetadataPolicy
    )


class ImageTransformPreview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    capability: ImageTransformCapability
    request: ImageTransformPreparedRequest
    warnings: tuple[str, ...] = ()


def image_transform_spec_digest(spec: ImageTransformSpec) -> str:
    payload = json.dumps(
        spec.model_dump(mode="json"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_image_transform_output_format(
    source_mime_type: str,
    output_format: ImageTransformOutputFormat,
) -> Literal["png", "webp", "jpeg"]:
    if output_format != ImageTransformOutputFormat.SAME:
        return output_format.value  # type: ignore[return-value]
    normalized = source_mime_type.strip().lower()
    mapping = {
        "image/png": "png",
        "image/webp": "webp",
        "image/jpeg": "jpeg",
    }
    try:
        return mapping[normalized]  # type: ignore[return-value]
    except KeyError as exc:
        raise ValueError("image transform source MIME type is unsupported") from exc


def image_transform_output_mime_type(
    output_format: Literal["png", "webp", "jpeg"],
) -> Literal["image/png", "image/webp", "image/jpeg"]:
    return {
        "png": "image/png",
        "webp": "image/webp",
        "jpeg": "image/jpeg",
    }[output_format]  # type: ignore[return-value]


def prepare_image_transform_request(
    source: ImageTransformSourceSnapshot,
    spec: ImageTransformSpec,
) -> ImageTransformPreparedRequest:
    resolved = resolve_image_transform_output_format(
        source.mime_type,
        spec.output_format,
    )
    return ImageTransformPreparedRequest(
        input_asset_ids=(source.asset_id,),
        source=source,
        spec=spec,
        resolved_output_format=resolved,
        output_mime_type=image_transform_output_mime_type(resolved),
        spec_digest=image_transform_spec_digest(spec),
    )


def image_transform_preview_warnings(
    prepared: ImageTransformPreparedRequest,
) -> tuple[str, ...]:
    warnings: list[str] = []
    if prepared.resolved_output_format == "jpeg":
        warnings.append(
            "JPEG does not support transparency; Stage 2 will composite alpha "
            "against jpeg_background before encoding."
        )
    if prepared.spec.metadata_policy == ImageTransformMetadataPolicy.DROP:
        warnings.append("Embedded image metadata will be removed.")
    return tuple(warnings)


class ImageTransformError(ValueError):
    """変換入力/encodingの安全な失敗。raw metadataやpathはmessageへ入れない。"""


@dataclass(frozen=True)
class ImageTransformSidecar:
    role: str
    payload: bytes
    mime_type: str
    label_suffix: str


@dataclass(frozen=True)
class ImageTransformResult:
    payload: bytes
    mime_type: str
    width: int
    height: int
    label: str
    detected_metadata: tuple[str, ...]
    embedded_metadata: tuple[str, ...]
    sidecars: tuple[ImageTransformSidecar, ...]
    warnings: tuple[str, ...]


def image_transform_output_label(
    source_label: str | None,
    output_format: Literal["png", "webp", "jpeg"],
) -> str:
    extension = {"png": "png", "webp": "webp", "jpeg": "jpg"}[output_format]
    stem = "image"
    if source_label:
        safe = PurePath(source_label).name.strip()
        if safe:
            candidate = safe.rsplit(".", 1)[0].strip()
            stem = candidate or "image"
    suffix = f"-transformed.{extension}"
    max_stem = max(1, 160 - len(suffix))
    return f"{stem[:max_stem]}{suffix}"


def _source_format_matches(image: Image.Image, mime_type: str) -> bool:
    expected = {
        "image/png": "PNG",
        "image/jpeg": "JPEG",
        "image/webp": "WEBP",
    }.get(mime_type.lower())
    return expected is not None and str(image.format or "").upper() == expected


def _has_alpha(image: Image.Image) -> bool:
    return "A" in image.getbands() or (
        image.mode == "P" and "transparency" in image.info
    )


def _normalized_work_image(
    image: Image.Image,
    *,
    target: Literal["png", "webp", "jpeg"],
    jpeg_background: str,
) -> Image.Image:
    if target == "jpeg":
        if _has_alpha(image):
            rgba = image.convert("RGBA")
            background = Image.new(
                "RGB",
                rgba.size,
                ImageColor.getrgb(jpeg_background),
            )
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return image.convert("RGB")
    if _has_alpha(image):
        return image.convert("RGBA")
    return image.convert("RGB")


def transform_image_bytes(
    payload: bytes,
    *,
    expected_mime_type: str,
    source_checksum: str,
    source_label: str | None,
    spec: ImageTransformSpec,
) -> ImageTransformResult:
    """1枚を同期変換する。workerはasyncio.to_thread経由で呼び出す。"""

    if not isinstance(payload, bytes) or not payload:
        raise ImageTransformError("image transform source payload is empty")
    if hashlib.sha256(payload).hexdigest() != source_checksum:
        raise ImageTransformError("image transform source checksum mismatch")

    try:
        with Image.open(io.BytesIO(payload)) as opened:
            if not _source_format_matches(opened, expected_mime_type):
                raise ImageTransformError("image transform source format mismatch")
            if int(getattr(opened, "n_frames", 1) or 1) != 1:
                raise ImageTransformError("animated images are not supported by image transform")
            opened.load()
            metadata = extract_image_metadata(opened)
            image = opened.copy()
    except ImageTransformError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageTransformError("image transform source image is invalid") from exc

    if spec.resize_percent != 100:
        width = max(1, round(image.width * spec.resize_percent / 100))
        height = max(1, round(image.height * spec.resize_percent / 100))
        image = image.resize((width, height), Image.Resampling.LANCZOS)

    target = resolve_image_transform_output_format(
        expected_mime_type,
        spec.output_format,
    )
    work_image = _normalized_work_image(
        image,
        target=target,
        jpeg_background=spec.jpeg_background,
    )
    metadata_plan = plan_metadata_write(
        metadata,
        target=target,
        source_checksum=source_checksum,
        preserve=spec.metadata_policy == ImageTransformMetadataPolicy.PRESERVE,
    )
    transform_warnings = list(metadata_plan.warnings)
    novelai_comment = metadata.novelai.get("Comment")
    has_novelai_signature = (
        isinstance(novelai_comment, str)
        and '"signed_hash"' in novelai_comment
    )
    if has_novelai_signature and (
        spec.resize_percent != 100
        or target == "jpeg"
        or (target == "webp" and not spec.webp_lossless)
    ):
        transform_warnings.append(
            "NovelAI signed metadata was preserved, but pixel-changing "
            "transformation may invalidate its signature."
        )

    output = io.BytesIO()
    save_kwargs: dict[str, object] = {}
    if metadata_plan.icc_profile:
        save_kwargs["icc_profile"] = metadata_plan.icc_profile

    try:
        if target == "png":
            if metadata_plan.pnginfo is not None:
                save_kwargs["pnginfo"] = metadata_plan.pnginfo
            if metadata_plan.exif_bytes:
                save_kwargs["exif"] = metadata_plan.exif_bytes
            save_kwargs["optimize"] = spec.optimize_file_size
            save_kwargs["compress_level"] = 9 if spec.optimize_file_size else 6
            work_image.save(output, format="PNG", **save_kwargs)
        elif target == "webp":
            if metadata_plan.exif_bytes:
                save_kwargs["exif"] = metadata_plan.exif_bytes
            if metadata_plan.xmp:
                save_kwargs["xmp"] = metadata_plan.xmp
            save_kwargs.update(
                {
                    "quality": spec.quality,
                    "lossless": spec.webp_lossless,
                    "method": 6 if spec.optimize_file_size else 4,
                }
            )
            work_image.save(output, format="WEBP", **save_kwargs)
        else:
            save_kwargs.update(
                {
                    "quality": spec.quality,
                    "optimize": spec.optimize_file_size,
                    "progressive": spec.optimize_file_size,
                }
            )
            work_image.save(output, format="JPEG", **save_kwargs)
    except (OSError, ValueError) as exc:
        raise ImageTransformError("image transform encoding failed") from exc

    result_payload = output.getvalue()
    if not result_payload:
        raise ImageTransformError("image transform produced an empty output")
    if target == "jpeg" and spec.metadata_policy == ImageTransformMetadataPolicy.PRESERVE:
        try:
            result_payload = embed_jpeg_metadata(
                result_payload,
                metadata,
                source_checksum=source_checksum,
            )
        except (OSError, ValueError) as exc:
            raise ImageTransformError("image transform metadata encoding failed") from exc

    sidecars = tuple(
        ImageTransformSidecar(
            role=item.role,
            payload=item.payload,
            mime_type=item.mime_type,
            label_suffix=item.label_suffix,
        )
        for item in metadata_plan.sidecars
    )
    return ImageTransformResult(
        payload=result_payload,
        mime_type=image_transform_output_mime_type(target),
        width=work_image.width,
        height=work_image.height,
        label=image_transform_output_label(source_label, target),
        detected_metadata=metadata_plan.detected,
        embedded_metadata=metadata_plan.embedded,
        sidecars=sidecars,
        warnings=tuple(dict.fromkeys(transform_warnings)),
    )


__all__ = [
    "IMAGE_TRANSFORM_EXECUTOR_KIND",
    "IMAGE_TRANSFORM_INPUT_MIME_TYPES",
    "IMAGE_TRANSFORM_PURPOSE",
    "ImageTransformCapability",
    "ImageTransformError",
    "ImageTransformLineage",
    "ImageTransformResult",
    "ImageTransformSidecar",
    "ImageTransformMetadataPolicy",
    "ImageTransformOutputFormat",
    "ImageTransformPreparedRequest",
    "ImageTransformPreview",
    "ImageTransformSourceSnapshot",
    "ImageTransformSpec",
    "image_transform_output_label",
    "image_transform_output_mime_type",
    "image_transform_preview_warnings",
    "image_transform_spec_digest",
    "transform_image_bytes",
    "prepare_image_transform_request",
    "resolve_image_transform_output_format",
]
