"""Shared checksum-bound image metadata helpers for Canvas boundaries.

Canvas source and mask resolution is used by both the API process and the
worker projection path.  Keep the byte, MIME, raster, and decompression
checks in one small utility so a worker recovery cannot accept a weaker image
shape witness than the API branch creation path.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import re
import warnings
from typing import Any

from PIL import Image, UnidentifiedImageError

from .image_provider import IMAGE_INPUT_MAX_BYTES, IMAGE_OUTPUT_MAX_BYTES
from .storage import StorageError


_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_OPAQUE = re.compile(r"^[a-z][a-z0-9]{1,15}_[A-Za-z0-9_-]{8,160}$")


CANVAS_SOURCE_MAX_DIMENSION = 8_192
CANVAS_SOURCE_MAX_PIXELS = 16_777_216
CANVAS_SOURCE_IMAGE_FORMATS = {
    "image/png": "PNG",
    "image/jpeg": "JPEG",
    "image/webp": "WEBP",
}


def probe_canvas_source_dimensions(
    storage: Any,
    *,
    storage_key: str,
    checksum: str,
    mime_type: str,
    max_bytes: int = IMAGE_INPUT_MAX_BYTES,
) -> tuple[int, int]:
    """Read bounded CAS image metadata for a Canvas source or mask.

    The caller must already have resolved the scoped Asset/output binding and
    its expected checksum.  This helper then verifies the exact CAS bytes,
    MIME/container agreement, raster bounds, and full decode before returning
    dimensions.  It never mutates the CAS or durable metadata.
    Source/mask callers keep the 8MiB input default. Only a server-owned
    output boundary opts into the 16MiB provider output limit.
    """

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 0 < max_bytes <= IMAGE_OUTPUT_MAX_BYTES:
        raise ValueError("Canvas image byte limit is invalid")
    expected_format = CANVAS_SOURCE_IMAGE_FORMATS.get(str(mime_type).lower())
    if expected_format is None:
        raise ValueError("Canvas source image MIME is unsupported")
    opener = getattr(storage, "open", None)
    if not callable(opener):
        raise ValueError("Canvas source image storage is unavailable")
    key_builder = getattr(storage, "object_key", None)
    if callable(key_builder) and key_builder(checksum) != storage_key:
        raise ValueError("Canvas source image storage key is invalid")
    try:
        with opener(storage_key) as handle:
            data = handle.read(max_bytes + 1)
    except (OSError, StorageError) as exc:
        raise ValueError("Canvas source image bytes are unavailable") from exc
    if len(data) > max_bytes:
        raise ValueError("Canvas source image exceeds the input byte limit")
    # Hash the exact bounded bytes that will be decoded.  A separate verify
    # read would both duplicate I/O and leave a TOCTOU gap before decoding.
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Canvas source image checksum verification failed")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as probe:
                if probe.format != expected_format:
                    raise ValueError("Canvas source image MIME does not match its bytes")
                width, height = probe.size
                if (
                    isinstance(width, bool)
                    or isinstance(height, bool)
                    or not isinstance(width, int)
                    or not isinstance(height, int)
                    or width < 1
                    or height < 1
                    or width > CANVAS_SOURCE_MAX_DIMENSION
                    or height > CANVAS_SOURCE_MAX_DIMENSION
                    or width * height > CANVAS_SOURCE_MAX_PIXELS
                ):
                    raise ValueError("Canvas source image dimensions exceed the safety limit")
                probe.verify()
            # ``Image.open`` only reads the header.  Decode a second handle so
            # a truncated raster cannot pass on a plausible container header.
            with Image.open(io.BytesIO(data)) as decoded:
                if decoded.format != expected_format:
                    raise ValueError("Canvas source image MIME does not match its bytes")
                decoded.load()
                loaded_width, loaded_height = decoded.size
                if (
                    loaded_width != width
                    or loaded_height != height
                    or loaded_width > CANVAS_SOURCE_MAX_DIMENSION
                    or loaded_height > CANVAS_SOURCE_MAX_DIMENSION
                    or loaded_width * loaded_height > CANVAS_SOURCE_MAX_PIXELS
                ):
                    raise ValueError("Canvas source image dimensions exceed the safety limit")
    except (
        OSError,
        UnidentifiedImageError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError("Canvas source image could not be decoded") from exc
    return width, height


async def resolve_canvas_image_source(
    scope: Any,
    binding: Any,
    *,
    run_store: Any,
    storage: Any,
    include_dimensions: bool = False,
    max_bytes: int = IMAGE_INPUT_MAX_BYTES,
) -> dict[str, Any]:
    """Resolve one scoped image Asset/output binding for worker Canvas use.

    The worker has the same durable RunStore and CAS as the API, but it does
    not have the API's broader source registry.  This narrow adapter keeps the
    strict branch resolver useful after a worker restart: IDs, scope, state,
    MIME, checksum, and (when requested) CAS dimensions all come from the
    existing scoped stores.  It performs no durable writes.
    """

    source_type = str(getattr(binding, "source_type", ""))
    source_id = str(getattr(binding, "source_id", ""))
    expected_checksum = getattr(binding, "source_checksum", None)
    if source_type not in {"asset", "output_version"} or not _OPAQUE.fullmatch(source_id):
        raise ValueError("Canvas image source binding is invalid")

    async def call(method: Any, *args: Any, **kwargs: Any) -> Any:
        if not callable(method):
            raise ValueError("Canvas image source resolver is unavailable")
        try:
            value = method(*args, **kwargs)
        except TypeError:
            if kwargs:
                value = method(*args)
            else:
                raise
        return await value if inspect.isawaitable(value) else value

    def field(value: Any, name: str, default: Any = None) -> Any:
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    def require_scope(value: Any) -> None:
        for name in ("workspace_id", "project_id"):
            actual = field(value, name)
            expected = getattr(scope, name, None)
            if actual is not None and expected is not None and str(actual) != str(expected):
                raise ValueError("Canvas image source is outside the current scope")

    def require_dimension(value: Any, label: str) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Canvas image source {label} is invalid")
        return value

    if source_type == "asset":
        resolved = await call(getattr(run_store, "resolve_asset_metadata", None), scope, source_id)
        if resolved is None:
            raise ValueError("Canvas image source asset is unavailable")
        if field(resolved, "asset_id") != source_id:
            raise ValueError("Canvas image source resolved to another asset")
        require_scope(resolved)
        state = field(resolved, "state")
        state = getattr(state, "value", state)
        if str(state or "").lower() != "ready":
            raise ValueError("Canvas image source asset is not ready")
        mime_type = str(field(resolved, "mime_type") or "").strip().lower()
        if not mime_type.startswith("image/"):
            raise ValueError("Canvas image source asset is not an image")
        checksum = field(resolved, "checksum") or field(resolved, "source_checksum")
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise ValueError("Canvas image source checksum is unavailable")
        if expected_checksum is not None and checksum != expected_checksum:
            raise ValueError("Canvas image source checksum is stale")
        public: dict[str, Any] = {
            "asset_id": source_id,
            "workspace_id": field(resolved, "workspace_id"),
            "project_id": field(resolved, "project_id"),
            "checksum": checksum,
            "mime_type": mime_type,
            "media": "image",
            "state": "ready",
        }
    else:
        resolver = getattr(run_store, "resolve_output_version_reference", None)
        if not callable(resolver):
            resolver = getattr(run_store, "resolve_output_version_source", None)
        resolved = await call(resolver, scope, source_id, expected_checksum=expected_checksum)
        if resolved is None:
            raise ValueError("Canvas image source output version is unavailable")
        if field(resolved, "output_version_id", field(resolved, "id")) != source_id:
            raise ValueError("Canvas image source resolved to another output version")
        require_scope(resolved)
        asset_id = field(resolved, "asset_id")
        if not isinstance(asset_id, str) or not _OPAQUE.fullmatch(asset_id) or not asset_id.startswith("ast_"):
            raise ValueError("Canvas image source asset lineage is unavailable")
        checksum = field(resolved, "checksum") or field(resolved, "source_checksum")
        if not isinstance(checksum, str) or not _SHA256.fullmatch(checksum):
            raise ValueError("Canvas image source checksum is unavailable")
        if expected_checksum is not None and checksum != expected_checksum:
            raise ValueError("Canvas image source checksum is stale")
        media = str(field(resolved, "media") or "").strip().lower()
        mime_type = str(field(resolved, "mime_type") or "").strip().lower()
        if media != "image" or not mime_type.startswith("image/"):
            raise ValueError("Canvas image source output is not an image")
        public = {
            "output_version_id": source_id,
            "asset_id": asset_id,
            "run_id": field(resolved, "run_id"),
            "workspace_id": field(resolved, "workspace_id"),
            "project_id": field(resolved, "project_id"),
            "checksum": checksum,
            "mime_type": mime_type,
            "media": media,
        }

    if not include_dimensions:
        return public

    asset_id = str(public.get("asset_id") or "")
    asset_metadata = resolved
    if source_type == "output_version":
        asset_metadata = await call(getattr(run_store, "resolve_asset_metadata", None), scope, asset_id)
        if asset_metadata is None or field(asset_metadata, "asset_id") != asset_id:
            raise ValueError("Canvas image source asset is unavailable")
        require_scope(asset_metadata)
    storage_key = field(asset_metadata, "storage_key")
    if not isinstance(storage_key, str) or not storage_key:
        raise ValueError("Canvas image source storage is unavailable")
    checksum = str(public["checksum"])
    width = require_dimension(field(asset_metadata, "width"), "width")
    height = require_dimension(field(asset_metadata, "height"), "height")
    probed_width, probed_height = probe_canvas_source_dimensions(
        storage,
        storage_key=storage_key,
        checksum=checksum,
        mime_type=str(public["mime_type"]),
        max_bytes=max_bytes,
    )
    if width is not None and width != probed_width or height is not None and height != probed_height:
        raise ValueError("Canvas image source dimensions do not match the CAS image")
    public["width"] = probed_width
    public["height"] = probed_height
    return public


__all__ = [
    "CANVAS_SOURCE_IMAGE_FORMATS",
    "CANVAS_SOURCE_MAX_DIMENSION",
    "CANVAS_SOURCE_MAX_PIXELS",
    "probe_canvas_source_dimensions",
    "resolve_canvas_image_source",
]
