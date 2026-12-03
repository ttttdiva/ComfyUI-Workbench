"""Worker-side NovelAI image-generation adapter.

Only the worker imports this module in production.  The API-facing image
contract remains the provider-neutral types in :mod:`image_provider`; this
adapter resolves a worker-owned persistent token immediately before the
request and never serializes it into a manifest, receipt, or response.

NovelAI's public API can return either a JSON object containing base64 images
or a ZIP archive containing image files.  The adapter intentionally accepts
exactly one image so a future server-side change cannot silently discard
additional paid outputs.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
from contextlib import contextmanager
import inspect
import io
import json
import math
import os
import re
import secrets
import warnings
import zipfile
import zlib
from collections.abc import Awaitable, Callable, Iterator, Mapping
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any

import httpx
from PIL import Image, ImageOps

from .image_semantics import IMAGE_MAX_TOTAL_INPUT_ASSETS
from .image_provider import (
    IMAGE_OUTPUT_MAX_BYTES,
    IMAGE_PROMPT_MAX_LENGTH,
    IMAGE_TIMEOUT_MAX_MS,
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
    ImageInput,
)

NOVELAI_PROVIDER_ID = "novelai"
NOVELAI_MODEL_ID = "novelai-diffusion-v4.5-full"
# Stable internal aliases.  ``NOVELAI_MODEL_ID`` is the canonical V4.5 default.
NOVELAI_V4_5_MODEL_ID = NOVELAI_MODEL_ID
NOVELAI_V5_CURATED_MODEL_ID = "novelai-diffusion-v5-curated"
NOVELAI_V5_FULL_MODEL_ID = "novelai-diffusion-v5-full"
NOVELAI_V5_MODEL_IDS = frozenset({NOVELAI_V5_CURATED_MODEL_ID, NOVELAI_V5_FULL_MODEL_ID})
NOVELAI_IMAGE_URL = "https://image.novelai.net/ai/generate-image"
NOVELAI_ENCODE_VIBE_URL = "https://image.novelai.net/ai/encode-vibe"
# Naming aliases mirror the existing Vercel adapter's public constants.
DEFAULT_NOVELAI_PROVIDER_ID = NOVELAI_PROVIDER_ID
DEFAULT_NOVELAI_MODEL_ID = NOVELAI_MODEL_ID
NOVELAI_ENDPOINT = NOVELAI_IMAGE_URL
NOVELAI_API_MODEL_ENV_NAME = "GENERATION_STUDIO_NOVELAI_API_MODEL_ID"
# Practical model ID candidate from the current NovelAI API surface.  It is
# not externally smoke-verified in this deployment; keep it as a worker-side
# default while allowing an explicit environment override.  The endpoint still
# fails closed when the persistent token is unavailable.
# External IDs are accepted only through the explicit canonical pair map below.
NOVELAI_DEFAULT_API_MODEL_ID = "nai-diffusion-4-5-full"
NOVELAI_V5_CURATED_API_MODEL_ID = "nai-diffusion-5-curated"
NOVELAI_V5_FULL_API_MODEL_ID = "nai-diffusion-5-full"
NOVELAI_V5_API_MODEL_IDS = frozenset({NOVELAI_V5_CURATED_API_MODEL_ID, NOVELAI_V5_FULL_API_MODEL_ID})
NOVELAI_MODEL_ENV_NAME = "GENERATION_STUDIO_NOVELAI_MODEL_ID"

# The base generation contract has exactly three canonical/external pairs.
# Keep both directions derived from this explicit map so resolution cannot
# silently treat an unlisted external model as V4.5.
NOVELAI_CANONICAL_TO_API_MODEL: dict[str, str] = {
    NOVELAI_V4_5_MODEL_ID: NOVELAI_DEFAULT_API_MODEL_ID,
    NOVELAI_V5_CURATED_MODEL_ID: NOVELAI_V5_CURATED_API_MODEL_ID,
    NOVELAI_V5_FULL_MODEL_ID: NOVELAI_V5_FULL_API_MODEL_ID,
}
NOVELAI_API_TO_CANONICAL_MODEL: dict[str, str] = {
    api_model_id: model_id
    for model_id, api_model_id in NOVELAI_CANONICAL_TO_API_MODEL.items()
}
NOVELAI_SUPPORTED_MODEL_IDS = frozenset(NOVELAI_CANONICAL_TO_API_MODEL)

NOVELAI_V4_5_FULL_INPAINT_API_MODEL_ID = "nai-diffusion-4-5-full-inpainting"
NOVELAI_V4_5_CURATED_INPAINT_API_MODEL_ID = "nai-diffusion-4-5-curated-inpainting"
NOVELAI_V5_FULL_INPAINT_API_MODEL_ID = "nai-diffusion-5-full-inpainting"

NOVELAI_SAMPLERS = frozenset(
    {
        "k_euler_ancestral",
        "k_euler",
        "k_dpmpp_2m",
        "k_dpmpp_2s_ancestral",
        "k_dpmpp_sde",
        "k_dpmpp_2m_sde",
        "ddim",
    }
)
NOVELAI_NOISE_SCHEDULES = frozenset(
    {"native", "karras", "exponential", "polyexponential"}
)
NOVELAI_SMEA_MODES = frozenset({"none", "SMEA", "SMEA+DYN"})

# V5's public UI uses the v4 parameter schema and the following page-sized
# defaults.  These values are deliberately server-owned and are selected only
# when an explicit V5 model/API-model is configured; the V4.5 defaults below
# remain unchanged for existing runs.
NOVELAI_V5_PARAMS_VERSION = 4
NOVELAI_V5_DEFAULT_WIDTH = 832
NOVELAI_V5_DEFAULT_HEIGHT = 1216
NOVELAI_V5_DEFAULT_STEPS = 23
NOVELAI_V5_DEFAULT_SCALE = 7.0
NOVELAI_V5_DEFAULT_SAMPLER = "k_euler_ancestral"
NOVELAI_V5_DEFAULT_NOISE_SCHEDULE = "karras"

# Opus-plan defaults.  These are worker-owned settings rather than request
# fields so the API cannot increase cost or response fan-out per request.
NOVELAI_DEFAULT_WIDTH = 1024
NOVELAI_DEFAULT_HEIGHT = 1024
NOVELAI_DEFAULT_N_SAMPLES = 1
NOVELAI_DEFAULT_STEPS = 28
NOVELAI_DEFAULT_QUALITY_TOGGLE = True
NOVELAI_DEFAULT_SCALE = 5.0
NOVELAI_DEFAULT_TIMEOUT_SECONDS = 120.0
NOVELAI_MAX_RESPONSE_BYTES = 32 * 1024 * 1024
# NovelAI accepts the three Opus/Normal free-size presets below.  Other sizes
# consume Anlas and therefore require an explicit ``metered`` confirmation in
# the immutable worker request.  The upper bounds are a server safety policy,
# not a claim that every subscription/model combination is free at this size.
NOVELAI_MIN_DIMENSION = 64
NOVELAI_MAX_DIMENSION = 2048
NOVELAI_MAX_PIXELS = 4_000_000
NOVELAI_FREE_PRESET_SIZES: tuple[tuple[int, int], ...] = (
    (1024, 1024),
    (1216, 832),
    (832, 1216),
)
# V5 の公式参照用 aspect-ratio buckets（順序は公式Web版に合わせる）。
NOVELAI_V5_PRECISE_REFERENCE_BUCKETS: tuple[tuple[int, int], ...] = (
    (256, 4096), (256, 4032), (256, 3968), (256, 3904), (256, 3840),
    (256, 3776), (256, 3712), (256, 3648), (256, 3584), (256, 3520),
    (256, 3456), (256, 3392), (256, 3328), (320, 3264), (320, 3200),
    (320, 3136), (320, 3072), (320, 3008), (320, 2944), (320, 2880),
    (320, 2816), (320, 2752), (384, 2688), (384, 2624), (384, 2560),
    (384, 2496), (384, 2432), (384, 2368), (448, 2304), (448, 2240),
    (448, 2176), (448, 2112), (512, 2048), (512, 1984), (512, 1920),
    (512, 1856), (576, 1792), (576, 1728), (576, 1664), (640, 1600),
    (640, 1536), (704, 1472), (704, 1408), (768, 1344), (768, 1280),
    (832, 1216), (896, 1152), (960, 1088), (1024, 1024), (1088, 960),
    (1152, 896), (1216, 832), (1280, 768), (1344, 768), (1408, 704),
    (1472, 704), (1536, 640), (1600, 640), (1664, 576), (1728, 576),
    (1792, 576), (1856, 512), (1920, 512), (1984, 512), (2048, 512),
    (2112, 448), (2176, 448), (2240, 448), (2304, 448), (2368, 384),
    (2432, 384), (2496, 384), (2560, 384), (2624, 384), (2688, 384),
    (2752, 320), (2816, 320), (2880, 320), (2944, 320), (3008, 320),
    (3072, 320), (3136, 320), (3200, 320), (3264, 320), (3328, 256),
    (3392, 256), (3456, 256), (3520, 256), (3584, 256), (3648, 256),
    (3712, 256), (3776, 256), (3840, 256), (3904, 256), (3968, 256),
    (4032, 256), (4096, 256),
)

# Precise Reference uses one of NovelAI's three large canvases regardless of
# the generation canvas size.  The orientation is selected from the source
# image (portrait/square/landscape), then the source is fitted with opaque
# black padding and encoded as a PNG.  These are provider contract values,
# not client-configurable controls.
NOVELAI_PRECISE_REFERENCE_CANVASES: tuple[tuple[int, int], ...] = (
    (1024, 1536),  # portrait
    (1472, 1472),  # square
    (1536, 1024),  # landscape
)

_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/-]{0,159}")
_SAMPLER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_NOISE_SCHEDULE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_CORRELATION_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
_SAFE_TOKEN_RE = re.compile(r"^[^\x00-\x1f\x7f-\x9f\s]{8,4096}$")
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
# Input bytes are capped by ``ImageInput`` at 8 MiB, but a compressed image
# can still expand into a much larger raster.  Keep this decode policy local
# to the NovelAI adapter instead of changing Pillow's process-global
# ``Image.MAX_IMAGE_PIXELS`` setting.  The limits apply to every source image
# conversion path (img2img, inpaint mask, Vibe input, and Precise Reference).
NOVELAI_SOURCE_MAX_DIMENSION = 8_192
NOVELAI_SOURCE_MAX_PIXELS = 16_777_216


def _validate_source_image_bounds(image: Image.Image) -> None:
    """Reject oversized source rasters before and after Pillow decoding."""

    width, height = image.size
    if (
        isinstance(width, bool)
        or isinstance(height, bool)
        or not isinstance(width, int)
        or not isinstance(height, int)
        or width < 1
        or height < 1
    ):
        raise ValueError("NovelAI source image dimensions are invalid")
    if width > NOVELAI_SOURCE_MAX_DIMENSION or height > NOVELAI_SOURCE_MAX_DIMENSION:
        raise ValueError("NovelAI source image dimensions exceed the safety limit")
    if width * height > NOVELAI_SOURCE_MAX_PIXELS:
        raise ValueError("NovelAI source image pixels exceed the safety limit")


@contextmanager
def _bounded_source_image(data: bytes) -> Iterator[Image.Image]:
    """Open one image with a local, fully-loaded decompression guard.

    Pillow image objects are lazy: ``Image.open`` only parses the header and
    the actual raster allocation happens at ``load`` (or a later conversion).
    Validate the advertised dimensions before loading, then validate again
    after ``load``.  Turning Pillow's decompression warning into an exception
    keeps the provider's existing sanitized error boundary deterministic while
    avoiding any mutation of the process-global Pillow limit.
    """

    opened: Image.Image | None = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            opened = Image.open(io.BytesIO(data))
            _validate_source_image_bounds(opened)
            opened.load()
            _validate_source_image_bounds(opened)
            yield opened
    finally:
        if opened is not None:
            opened.close()


def _parse_bool(raw: str, name: str) -> bool:
    value = raw.strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} is invalid")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, str(default)).strip()
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is invalid") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, str(default)).strip()
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is invalid") from exc


def _validate_dimensions(width: int, height: int, *, metered: bool = False) -> tuple[int, int]:
    """Apply the NovelAI canvas and billing policy before HTTP transport."""

    for name, value in (("width", width), ("height", height)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"NovelAI {name} is invalid")
        if value < NOVELAI_MIN_DIMENSION or value > NOVELAI_MAX_DIMENSION or value % 64:
            raise ValueError(f"NovelAI {name} is invalid")
    if width * height > NOVELAI_MAX_PIXELS:
        raise ValueError("NovelAI image dimensions exceed the pixel limit")
    if (width, height) not in NOVELAI_FREE_PRESET_SIZES and not metered:
        raise ValueError("NovelAI custom dimensions require metered confirmation")
    return width, height


def _image_mime(data: bytes) -> str:
    """Return an image MIME only when the payload has a known magic header."""

    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    # Never infer image/png from a filename or provider content type.  The
    # worker persists every accepted result into CAS, so arbitrary bytes must
    # fail before the MIME-only image boundary is reached.
    raise ImageGenerationProviderError("novelai response has an invalid image")


def _canonical_model_for_api_model(api_model_id: str) -> str | None:
    """Map an explicitly supported external ID to its canonical alias."""

    return NOVELAI_API_TO_CANONICAL_MODEL.get(api_model_id)


def _api_model_for_canonical_model(model_id: str) -> str | None:
    return NOVELAI_CANONICAL_TO_API_MODEL.get(model_id)


def _novelai_inpaint_model(api_model_id: str) -> str:
    """Resolve the documented inpaint profile for a selected base model."""

    if api_model_id == NOVELAI_V5_FULL_API_MODEL_ID:
        return NOVELAI_V5_FULL_INPAINT_API_MODEL_ID
    if api_model_id == NOVELAI_V5_CURATED_API_MODEL_ID:
        # NovelAI V5 Curated currently uses the documented V4.5 Curated
        # inpainting fallback rather than assuming a V5 Curated profile.
        return NOVELAI_V4_5_CURATED_INPAINT_API_MODEL_ID
    if api_model_id == NOVELAI_DEFAULT_API_MODEL_ID:
        return NOVELAI_V4_5_FULL_INPAINT_API_MODEL_ID
    raise ImageGenerationProviderError(
        "the selected NovelAI model does not support inpainting"
    )


class NovelAIImageConfig:
    """Validated, server-owned NovelAI request settings."""

    __slots__ = (
        "api_model_id",
        "height",
        "model_id",
        "n_samples",
        "noise_schedule",
        "params_version",
        "provider_id",
        "quality_toggle",
        "sampler",
        "scale",
        "steps",
        "timeout_seconds",
        "width",
    )

    def __init__(
        self,
        *,
        provider_id: str = NOVELAI_PROVIDER_ID,
        model_id: str | None = None,
        api_model_id: str | None = None,
        width: int | None = None,
        height: int | None = None,
        n_samples: int | None = None,
        steps: int | None = None,
        quality_toggle: bool | None = None,
        scale: float | None = None,
        params_version: int | None = None,
        sampler: str | None = None,
        noise_schedule: str | None = None,
        timeout_seconds: float = NOVELAI_DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if provider_id != NOVELAI_PROVIDER_ID:
            raise ValueError("provider_id is not the canonical NovelAI provider")
        canonical_model_id = str(model_id).strip() if model_id is not None else None
        if canonical_model_id is not None and canonical_model_id not in NOVELAI_CANONICAL_TO_API_MODEL:
            raise ValueError("model_id is not a supported NovelAI model")
        if api_model_id is not None:
            api_model_id = str(api_model_id).strip()
            if (
                not api_model_id
                or not _MODEL_RE.fullmatch(api_model_id)
                or ".." in api_model_id
                or "//" in api_model_id
            ):
                raise ValueError("NovelAI API model ID is invalid")
            if api_model_id not in NOVELAI_API_TO_CANONICAL_MODEL:
                raise ValueError("NovelAI API model ID is not supported")

        if canonical_model_id is None and api_model_id is None:
            canonical_model_id = NOVELAI_MODEL_ID
            api_model_id = NOVELAI_DEFAULT_API_MODEL_ID
        elif canonical_model_id is None:
            canonical_model_id = _canonical_model_for_api_model(api_model_id)
            assert canonical_model_id is not None
        elif api_model_id is None:
            api_model_id = _api_model_for_canonical_model(canonical_model_id)
            assert api_model_id is not None
        elif _api_model_for_canonical_model(canonical_model_id) != api_model_id:
            raise ValueError("NovelAI model/API model selection is inconsistent")

        model_id = canonical_model_id
        is_v5 = model_id in NOVELAI_V5_MODEL_IDS
        if is_v5:
            width = NOVELAI_V5_DEFAULT_WIDTH if width is None else width
            height = NOVELAI_V5_DEFAULT_HEIGHT if height is None else height
            n_samples = NOVELAI_DEFAULT_N_SAMPLES if n_samples is None else n_samples
            steps = NOVELAI_V5_DEFAULT_STEPS if steps is None else steps
            quality_toggle = NOVELAI_DEFAULT_QUALITY_TOGGLE if quality_toggle is None else quality_toggle
            scale = NOVELAI_V5_DEFAULT_SCALE if scale is None else scale
            params_version = NOVELAI_V5_PARAMS_VERSION if params_version is None else params_version
            sampler = NOVELAI_V5_DEFAULT_SAMPLER if sampler is None else sampler
            noise_schedule = NOVELAI_V5_DEFAULT_NOISE_SCHEDULE if noise_schedule is None else noise_schedule
            if params_version != NOVELAI_V5_PARAMS_VERSION:
                raise ValueError("NovelAI V5 params_version must be 4")
        else:
            width = NOVELAI_DEFAULT_WIDTH if width is None else width
            height = NOVELAI_DEFAULT_HEIGHT if height is None else height
            n_samples = NOVELAI_DEFAULT_N_SAMPLES if n_samples is None else n_samples
            steps = NOVELAI_DEFAULT_STEPS if steps is None else steps
            quality_toggle = NOVELAI_DEFAULT_QUALITY_TOGGLE if quality_toggle is None else quality_toggle
            scale = NOVELAI_DEFAULT_SCALE if scale is None else scale
            # V4.5 keeps the historical wire body.  A caller cannot smuggle
            # V5-only controls into that profile by setting these fields.
            if params_version is not None or sampler is not None or noise_schedule is not None:
                raise ValueError("NovelAI V5 profile controls require a V5 model")
        assert width is not None and height is not None and n_samples is not None and steps is not None and quality_toggle is not None and scale is not None
        # Configuration is worker-owned.  Permit a custom fallback canvas here
        # so deployments can pin it, but the request path still requires the
        # immutable metered confirmation before such a canvas is submitted.
        _validate_dimensions(width, height, metered=True)
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples != NOVELAI_DEFAULT_N_SAMPLES:
            # This adapter deliberately has a one-image output boundary.  A
            # multi-sample response is rejected instead of silently dropping
            # paid outputs.
            raise ValueError("NovelAI n_samples must be 1")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1 or steps > NOVELAI_DEFAULT_STEPS:
            raise ValueError("NovelAI steps is invalid")
        if not isinstance(quality_toggle, bool):
            raise TypeError("NovelAI quality_toggle is invalid")
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(float(scale)) or scale <= 0 or scale > 50:
            raise ValueError("NovelAI scale is invalid")
        if is_v5:
            if not isinstance(params_version, int) or isinstance(params_version, bool):
                raise ValueError("NovelAI params_version is invalid")
            if not isinstance(sampler, str) or not _SAMPLER_RE.fullmatch(sampler):
                raise ValueError("NovelAI sampler is invalid")
            if not isinstance(noise_schedule, str) or not _NOISE_SCHEDULE_RE.fullmatch(noise_schedule):
                raise ValueError("NovelAI noise schedule is invalid")
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)) or not math.isfinite(float(timeout_seconds)):
            raise ValueError("NovelAI timeout is invalid")
        timeout_ms = float(timeout_seconds) * 1000
        if timeout_ms < 1 or timeout_ms > IMAGE_TIMEOUT_MAX_MS:
            raise ValueError("NovelAI timeout must be between 1ms and 10 minutes")
        self.provider_id = provider_id
        self.model_id = model_id
        self.api_model_id = api_model_id
        self.width = width
        self.height = height
        self.n_samples = n_samples
        self.steps = steps
        self.quality_toggle = quality_toggle
        self.scale = float(scale)
        self.params_version = params_version
        self.sampler = sampler
        self.noise_schedule = noise_schedule
        self.timeout_seconds = float(timeout_seconds)

    @classmethod
    def from_env(cls) -> NovelAIImageConfig:
        raw_canonical_model = os.environ.get(NOVELAI_MODEL_ENV_NAME)
        raw_canonical_model = raw_canonical_model.strip() if raw_canonical_model is not None else None
        raw_canonical_model = raw_canonical_model or None
        raw_model = os.environ.get(NOVELAI_API_MODEL_ENV_NAME)
        raw_model = raw_model.strip() if raw_model is not None else None
        raw_model = raw_model or None
        v5_env = raw_canonical_model in NOVELAI_V5_MODEL_IDS or raw_model in NOVELAI_V5_API_MODEL_IDS
        width_default = NOVELAI_V5_DEFAULT_WIDTH if v5_env else NOVELAI_DEFAULT_WIDTH
        height_default = NOVELAI_V5_DEFAULT_HEIGHT if v5_env else NOVELAI_DEFAULT_HEIGHT
        steps_default = NOVELAI_V5_DEFAULT_STEPS if v5_env else NOVELAI_DEFAULT_STEPS
        scale_default = NOVELAI_V5_DEFAULT_SCALE if v5_env else NOVELAI_DEFAULT_SCALE
        quality_raw = os.environ.get("GENERATION_STUDIO_NOVELAI_QUALITY_TOGGLE")
        quality = _parse_bool(quality_raw, "GENERATION_STUDIO_NOVELAI_QUALITY_TOGGLE") if quality_raw is not None else NOVELAI_DEFAULT_QUALITY_TOGGLE
        return cls(
            model_id=raw_canonical_model,
            api_model_id=raw_model,
            width=_env_int("GENERATION_STUDIO_NOVELAI_WIDTH", width_default),
            height=_env_int("GENERATION_STUDIO_NOVELAI_HEIGHT", height_default),
            n_samples=_env_int("GENERATION_STUDIO_NOVELAI_N_SAMPLES", NOVELAI_DEFAULT_N_SAMPLES),
            steps=_env_int("GENERATION_STUDIO_NOVELAI_STEPS", steps_default),
            quality_toggle=quality,
            scale=_env_float("GENERATION_STUDIO_NOVELAI_SCALE", scale_default),
            timeout_seconds=_env_float("GENERATION_STUDIO_NOVELAI_TIMEOUT_SECONDS", NOVELAI_DEFAULT_TIMEOUT_SECONDS),
        )


TokenResolver = Callable[[], str | None | Awaitable[str | None]]


class NovelAIImageProvider:
    """Fixed-host async HTTP adapter for NovelAI image generation."""

    def __init__(
        self,
        config: NovelAIImageConfig | None = None,
        token_resolver: TokenResolver | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if config is not None and not isinstance(config, NovelAIImageConfig):
            raise TypeError("config must be a NovelAIImageConfig")
        self.config = config or NovelAIImageConfig.from_env()
        self._token_resolver = token_resolver
        self._transport = transport

    @property
    def provider_id(self) -> str:
        return self.config.provider_id

    @property
    def model_id(self) -> str:
        # This is the internal canonical ID used by manifests and queue rows;
        # the real API model string remains config.api_model_id and is never
        # guessed from the canonical ID.
        return self.config.model_id

    @property
    def api_model_id(self) -> str | None:
        """Return the non-secret external model string for manifest pinning."""

        return self.config.api_model_id

    @property
    def configured(self) -> bool:
        return bool(self.config.api_model_id and (self._token_resolver is not None or os.environ.get("NOVELAI_PERSISTENT_API_TOKEN", "").strip()))

    @classmethod
    def from_env(
        cls,
        *,
        token_resolver: TokenResolver | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> NovelAIImageProvider:
        return cls(NovelAIImageConfig.from_env(), token_resolver, transport=transport)

    async def _resolve_token(self) -> str:
        resolver = self._token_resolver
        try:
            value = resolver() if resolver is not None else os.environ.get("NOVELAI_PERSISTENT_API_TOKEN", "").strip()
            if inspect.isawaitable(value):
                value = await value
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - resolver errors are intentionally sanitized
            # Resolver/provider failures must never echo the token or transport
            # exception (which may contain environment/path details).
            raise ImageGenerationProviderError("novelai credential is unavailable") from None
        # Persistent tokens are documented with the ``pst-`` prefix.  This
        # also prevents accidentally treating a browser cookie or unrelated
        # provider key as a NovelAI credential.
        if not isinstance(value, str) or not value.startswith("pst-") or not _SAFE_TOKEN_RE.fullmatch(value):
            raise ImageGenerationProviderError("novelai credential is unavailable")
        return value

    @staticmethod
    def _resolved_input(
        request: ImageGenerationProviderRequest,
        asset_id: str,
    ) -> ImageInput:
        match = next(
            (item for item in request.input_images if item.asset_id == asset_id),
            None,
        )
        if match is None:
            raise ImageGenerationProviderError(
                "a required NovelAI image input is missing"
            )
        return match

    @staticmethod
    def _png_base64(
        image_input: ImageInput,
        *,
        width: int,
        height: int,
    ) -> str:
        try:
            with _bounded_source_image(image_input.data) as opened:
                image = ImageOps.exif_transpose(opened)
                # Preserve true alpha PNGs.  Do not flatten transparent
                # provider inputs into RGB, even when resizing is required.
                has_alpha = "A" in image.getbands()
                image = image.convert("RGBA" if has_alpha else "RGB")
                if image.size != (width, height):
                    image = image.resize((width, height), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            MemoryError,
        ):
            raise ImageGenerationProviderError(
                "NovelAI image input is invalid"
            ) from None
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _precise_reference_canvas(size: tuple[int, int]) -> tuple[int, int]:
        """Choose the closest official Precise Reference canvas."""

        source_width, source_height = size
        if source_width < 1 or source_height < 1:
            raise ValueError("image dimensions must be positive")
        source_ratio = source_width / float(source_height)
        # Compare ratios in log space so portrait and landscape have the
        # same scale of error and an extreme source does not dominate merely
        # because its width is numerically larger than its height.
        return min(
            NOVELAI_PRECISE_REFERENCE_CANVASES,
            key=lambda canvas: abs(
                math.log(source_ratio / (canvas[0] / float(canvas[1])))
            ),
        )

    @classmethod
    def _precise_reference_base64(cls, image_input: ImageInput) -> str:
        """Fit a reference image to NovelAI's large canvas and PNG encode it.

        The source aspect ratio is preserved.  Transparent inputs are
        composited over black so the padding and image payload have the same
        deterministic opaque RGB contract for every worker invocation.
        """

        try:
            with _bounded_source_image(image_input.data) as opened:
                image = ImageOps.exif_transpose(opened)
                if image.width < 1 or image.height < 1:
                    raise ValueError("empty image")
                canvas_width, canvas_height = cls._precise_reference_canvas(
                    (image.width, image.height)
                )
                scale = min(
                    canvas_width / float(image.width),
                    canvas_height / float(image.height),
                )
                fitted_size = (
                    max(1, min(canvas_width, round(image.width * scale))),
                    max(1, min(canvas_height, round(image.height * scale))),
                )
                rgba = image.convert("RGBA")
                if fitted_size != rgba.size:
                    rgba = rgba.resize(fitted_size, Image.Resampling.LANCZOS)
                canvas = Image.new("RGB", (canvas_width, canvas_height), (0, 0, 0))
                # Alpha-composite against black instead of preserving alpha;
                # NovelAI's reference preprocessor expects a regular image,
                # and this makes the black letterbox bytes explicit.
                canvas.paste(
                    rgba,
                    (
                        (canvas_width - fitted_size[0]) // 2,
                        (canvas_height - fitted_size[1]) // 2,
                    ),
                    rgba,
                )
                buffer = io.BytesIO()
                canvas.save(buffer, format="PNG")
        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            MemoryError,
        ):
            raise ImageGenerationProviderError(
                "NovelAI image reference is invalid"
            ) from None
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _v5_precise_reference_base64(image_input: ImageInput) -> str:
        """公式 V5 バケットに cover resize し、中央を crop する。"""
        try:
            with _bounded_source_image(image_input.data) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGBA")
                width, height = image.size
                target_width, target_height = min(
                    NOVELAI_V5_PRECISE_REFERENCE_BUCKETS,
                    key=lambda bucket: abs(math.log(width / height) - math.log(bucket[0] / bucket[1])),
                )
                scale = max(target_width / width, target_height / height)
                resized_width = max(math.floor(width * scale + 0.5), target_width)
                resized_height = max(math.floor(height * scale + 0.5), target_height)
                if image.size != (resized_width, resized_height):
                    image = image.resize((resized_width, resized_height), Image.Resampling.LANCZOS)
                left = (resized_width - target_width) // 2
                top = (resized_height - target_height) // 2
                image = image.crop((left, top, left + target_width, top + target_height))
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning, MemoryError):
            raise ImageGenerationProviderError("NovelAI image reference is invalid") from None
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _mask_base64(
        image_input: ImageInput,
        *,
        width: int,
        height: int,
    ) -> str:
        try:
            with _bounded_source_image(image_input.data) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGBA")
                if image.size != (width, height):
                    image = image.resize((width, height), Image.Resampling.NEAREST)

                alpha = image.getchannel("A")
                if alpha.getextrema() == (255, 255):
                    mask = ImageOps.grayscale(image)
                else:
                    mask = alpha
                mask = mask.point(lambda value: 255 if value > 0 else 0, mode="L")

                rgb = Image.merge("RGB", (mask, mask, mask))
                result = Image.new("RGBA", (width, height))
                result.paste(rgb, (0, 0))
                result.putalpha(mask)

                buffer = io.BytesIO()
                result.save(buffer, format="PNG")
        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            MemoryError,
        ):
            raise ImageGenerationProviderError(
                "NovelAI inpaint mask is invalid"
            ) from None
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    def _request_body(self, request: ImageGenerationProviderRequest) -> dict[str, Any]:
        if not request.prompt or len(request.prompt) > IMAGE_PROMPT_MAX_LENGTH:
            raise ImageGenerationProviderError("novelai prompt is invalid")
        if request.aspect_ratio and request.aspect_ratio != "1:1":
            raise ImageGenerationProviderError("novelai aspect ratio is unsupported")

        api_model_id = self.config.api_model_id
        if not api_model_id:
            raise ImageGenerationProviderError("novelai image provider is unconfigured")

        width = request.width if request.width is not None else self.config.width
        height = request.height if request.height is not None else self.config.height
        try:
            _validate_dimensions(width, height, metered=request.metered)
        except ValueError as exc:
            raise ImageGenerationProviderError(str(exc)) from None

        settings = dict(request.generation_settings)

        def integer_setting(name: str, default: int, minimum: int, maximum: int) -> int:
            value = settings.get(name, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < minimum
                or value > maximum
            ):
                raise ImageGenerationProviderError(f"NovelAI {name} is invalid")
            return value

        def number_setting(name: str, default: float, minimum: float, maximum: float) -> float:
            value = settings.get(name, default)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) < minimum
                or float(value) > maximum
            ):
                raise ImageGenerationProviderError(f"NovelAI {name} is invalid")
            return float(value)

        def bool_setting(name: str, default: bool) -> bool:
            value = settings.get(name, default)
            if not isinstance(value, bool):
                raise ImageGenerationProviderError(f"NovelAI {name} is invalid")
            return value

        steps = integer_setting("steps", self.config.steps, 1, NOVELAI_DEFAULT_STEPS)
        scale = number_setting("scale", self.config.scale, 0.0, 50.0)
        quality_toggle = bool_setting("quality_toggle", self.config.quality_toggle)
        cfg_rescale = number_setting("cfg_rescale", 0.0, 0.0, 1.0)
        decrisper = bool_setting("decrisper", False)

        sampler = settings.get("sampler", self.config.sampler or "k_euler_ancestral")
        if not isinstance(sampler, str) or sampler not in NOVELAI_SAMPLERS:
            raise ImageGenerationProviderError("NovelAI sampler is invalid")
        if self.config.model_id in NOVELAI_V5_MODEL_IDS:
            if "noise_schedule" in settings:
                # V5 does not expose this as a client control. Keep a second
                # fail-closed check at the final HTTP boundary so a malformed
                # or hand-edited Run cannot override the server profile.
                raise ImageGenerationProviderError(
                    "NovelAI V5 noise_schedule is server-owned"
                )
            noise_schedule = (
                self.config.noise_schedule or NOVELAI_V5_DEFAULT_NOISE_SCHEDULE
            )
        else:
            # V4.5 deliberately retains its explicit Noise Schedule selector.
            noise_schedule = settings.get(
                "noise_schedule", self.config.noise_schedule or "karras"
            )
        if not isinstance(noise_schedule, str) or noise_schedule not in NOVELAI_NOISE_SCHEDULES:
            raise ImageGenerationProviderError("NovelAI noise schedule is invalid")
        smea = settings.get("smea", "none")
        if not isinstance(smea, str) or smea not in NOVELAI_SMEA_MODES:
            raise ImageGenerationProviderError("NovelAI SMEA mode is invalid")
        if sampler == "ddim" and smea != "none":
            raise ImageGenerationProviderError("NovelAI DDIM does not support SMEA")

        semantics = request.image_semantics
        if semantics.inpaint is not None and semantics.inpaint.strength is not None:
            raise ImageGenerationProviderError("NovelAI inpaint strength is unsupported")
        expected_asset_ids = set(semantics.referenced_asset_ids())
        actual_asset_ids = tuple(item.asset_id for item in request.input_images)
        if len(actual_asset_ids) != len(set(actual_asset_ids)):
            raise ImageGenerationProviderError(
                "NovelAI image inputs must be unique"
            )
        actual_asset_id_set = set(actual_asset_ids)
        # A missing typed semantic input is a regular manifest/semantic
        # mismatch, not a generic reference.  Check this before classifying
        # any extras so existing Img2Img/Inpaint/Vibe diagnostics remain
        # stable and fail closed on V5/custom profiles.
        if not expected_asset_ids.issubset(actual_asset_id_set):
            raise ImageGenerationProviderError(
                "NovelAI image inputs do not match the semantic request"
            )
        generic_inputs = [
            item
            for item in request.input_images
            if item.asset_id not in expected_asset_ids
        ]
        if generic_inputs and semantics.precise_references:
            raise ImageGenerationProviderError("typed and generic Precise References cannot be mixed")
        if generic_inputs or semantics.precise_references:
            # V4.5/V5 の正規モデル・API ID の組合せのみ許可する。
            if NOVELAI_CANONICAL_TO_API_MODEL.get(self.config.model_id) != api_model_id:
                raise ImageGenerationProviderError(
                    "novelai image references are unsupported"
                )
            if (
                semantics.image_to_image is not None
                or semantics.inpaint is not None
                or semantics.vibes
            ):
                raise ImageGenerationProviderError(
                    "generic NovelAI references cannot be mixed with image edits or Vibe Transfer"
                )
            is_v5_reference = self.config.model_id in NOVELAI_V5_MODEL_IDS
            reference_limit = IMAGE_MAX_TOTAL_INPUT_ASSETS if is_v5_reference else 3
            if len(generic_inputs) + len(semantics.precise_references) > reference_limit:
                raise ImageGenerationProviderError(
                    f"NovelAI Precise Reference accepts up to {reference_limit} images"
                )
            if not is_v5_reference and any(
                ref.mode == "costume" or ref.strength > 1 or ref.prefer_same_outfit is not None
                for ref in semantics.precise_references
            ):
                raise ImageGenerationProviderError("V4.5 Precise Reference does not support V5 outfit controls or strength above 1")
            if not request.metered:
                raise ImageGenerationProviderError(
                    "novelai image references are unsupported without metered "
                    "generation confirmation"
                )
        elif actual_asset_id_set != expected_asset_ids:
            raise ImageGenerationProviderError(
                "NovelAI image inputs do not match the semantic request"
            )

        use_coords = any(item.position is not None for item in semantics.characters)

        def default_center(index: int, count: int) -> dict[str, float]:
            return {"x": float(index + 1) / float(count + 1), "y": 0.5}

        positive_char_captions: list[dict[str, Any]] = []
        negative_char_captions: list[dict[str, Any]] = []
        for index, character in enumerate(semantics.characters):
            center = (
                {"x": character.position.x, "y": character.position.y}
                if character.position is not None
                else default_center(index, len(semantics.characters))
            )
            # NovelAI consumes action tags as part of each character's raw
            # caption.  Keep the user-authored tag text and order intact;
            # Workbench does not infer or complete a tag body.
            char_caption = character.prompt
            if character.action_tags:
                char_caption = f"{char_caption}, {', '.join(character.action_tags)}"
            positive_char_captions.append(
                {"char_caption": char_caption, "centers": [center]}
            )
            negative_char_captions.append(
                {"char_caption": character.negative_prompt, "centers": [center]}
            )

        parameters: dict[str, Any] = {
            "prompt": request.prompt,
            "v4_prompt": {
                "caption": {
                    "base_caption": request.prompt,
                    "char_captions": positive_char_captions,
                },
                "use_coords": use_coords,
                "use_order": semantics.preserve_character_order,
            },
            "v4_negative_prompt": {
                "caption": {
                    "base_caption": request.negative_prompt,
                    "char_captions": negative_char_captions,
                },
                "use_coords": use_coords,
                "use_order": semantics.preserve_character_order,
            },
            "width": width,
            "height": height,
            "n_samples": self.config.n_samples,
            "steps": steps,
            "qualityToggle": quality_toggle,
            "scale": scale,
        }

        if generic_inputs or semantics.precise_references:
            references = semantics.precise_references
            images = ([self._resolved_input(request, ref.asset_id) for ref in references]
                      if references else generic_inputs)
            v5_reference = self.config.model_id in NOVELAI_V5_MODEL_IDS
            modes = {"character": "character", "style": "style", "character_and_style": "character&style", "costume": "costume"}

            def reference_caption(ref: Any) -> str:
                if v5_reference:
                    if ref.mode == "character" and ref.prefer_same_outfit is True:
                        return "character_mainoutfit"
                    if ref.mode == "character_and_style" and ref.prefer_same_outfit is False:
                        return "character&style_anyoutfit"
                return modes[ref.mode]

            encode_reference = self._v5_precise_reference_base64 if v5_reference else self._precise_reference_base64
            parameters["director_reference_images"] = [encode_reference(image) for image in images]
            parameters["director_reference_descriptions"] = [
                {
                    "caption": {"base_caption": reference_caption(ref) if references else "character&style", "char_captions": []},
                    **({"legacy_uc": False} if v5_reference else {}),
                }
                for ref in (references if references else images)
            ]
            # Although the official schema permits 0..1, community reports indicate
            # values other than 1.0 cause HTTP 400 for Precise Reference.
            parameters["director_reference_information_extracted"] = [1.0 for _ in images]
            parameters["director_reference_strength_values"] = [ref.strength for ref in references] if references else [1.0 for _ in images]
            parameters["director_reference_secondary_strength_values"] = ([0.0 for _ in images] if v5_reference else [ref.fidelity for ref in references] if references else [1.0 for _ in images])

        action = "generate"
        outbound_model_id = api_model_id

        if semantics.image_to_image is not None:
            source = self._resolved_input(request, semantics.image_to_image.asset_id)
            action = "img2img"
            parameters["image"] = self._png_base64(source, width=width, height=height)
            parameters["strength"] = semantics.image_to_image.strength
            parameters["noise"] = semantics.image_to_image.noise
        elif semantics.inpaint is not None:
            source = self._resolved_input(request, semantics.inpaint.asset_id)
            mask = self._resolved_input(request, semantics.inpaint.mask_asset_id)
            action = "infill"
            outbound_model_id = _novelai_inpaint_model(api_model_id)
            parameters["image"] = self._png_base64(source, width=width, height=height)
            parameters["mask"] = self._mask_base64(mask, width=width, height=height)
            parameters["add_original_image"] = semantics.inpaint.add_original_image

        if semantics.vibes:
            if self.config.model_id in NOVELAI_V5_MODEL_IDS:
                raise ImageGenerationProviderError(
                    "NovelAI V5 does not currently support Vibe Transfer"
                )
            parameters["reference_image_multiple"] = []
            parameters["reference_information_extracted_multiple"] = []
            parameters["reference_strength_multiple"] = []
            for vibe in semantics.vibes:
                image = self._resolved_input(request, vibe.asset_id)
                parameters["reference_image_multiple"].append(
                    self._png_base64(image, width=width, height=height)
                )
                parameters["reference_information_extracted_multiple"].append(
                    vibe.information_extracted
                )
                parameters["reference_strength_multiple"].append(vibe.strength)

        # V5 Curated inpaint uses the V4.5 Curated fallback profile, so wire
        # settings are selected from the actual outbound model ID.
        outbound_is_v5 = outbound_model_id.startswith("nai-diffusion-5-")
        if outbound_is_v5:
            parameters["params_version"] = NOVELAI_V5_PARAMS_VERSION
            parameters["sampler"] = sampler
            parameters["noise_schedule"] = noise_schedule
            parameters["negative_prompt"] = request.negative_prompt
        else:
            # Preserve historical plain V4.5 payload shape unless a caller
            # explicitly changed a sampling control.
            if "sampler" in settings:
                parameters["sampler"] = sampler
            if "noise_schedule" in settings:
                parameters["noise_schedule"] = noise_schedule

        if request.seed is not None:
            parameters["seed"] = request.seed
        if cfg_rescale:
            parameters["cfg_rescale"] = cfg_rescale
        if decrisper:
            parameters["dynamic_thresholding"] = True
        if smea != "none":
            parameters["sm"] = True
            parameters["sm_dyn"] = smea == "SMEA+DYN"
        return {
            "action": action,
            "input": request.prompt,
            "model": outbound_model_id,
            "parameters": parameters,
        }

    @staticmethod
    async def _read_limited(response: httpx.Response, limit: int = NOVELAI_MAX_RESPONSE_BYTES) -> bytes:
        data = bytearray()
        async for chunk in response.aiter_bytes():
            if len(data) + len(chunk) > limit:
                raise ImageGenerationProviderError("novelai response is too large")
            data.extend(chunk)
        return bytes(data)

    async def _encode_vibe(
        self,
        client: httpx.AsyncClient,
        token: str,
        image: str,
        information_extracted: float,
    ) -> str:
        """Encode one raw reference image through NovelAI's Vibe endpoint.

        ``reference_image_multiple`` accepts processed Vibe encodings, not the
        original PNG bytes. The encoded binary is kept in memory for this
        single generation and is never written to a Run, manifest, receipt, or
        log.
        """

        headers = {
            "Accept": "application/binary, application/octet-stream",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            "x-correlation-id": "".join(secrets.choice(_CORRELATION_ALPHABET) for _ in range(6)),
            "x-initiated-at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        try:
            async with client.stream(
                "POST",
                NOVELAI_ENCODE_VIBE_URL,
                headers=headers,
                json={
                    "image": image,
                    "model": self.config.api_model_id,
                    "information_extracted": information_extracted,
                },
            ) as response:
                status = response.status_code
                if status in {401, 403}:
                    raise ImageGenerationProviderError("novelai authentication failed")
                if status == 429:
                    raise ImageGenerationProviderError("novelai rate limited")
                if 500 <= status <= 599:
                    raise ImageGenerationProviderError("novelai vibe encoding service unavailable")
                if 300 <= status <= 399:
                    raise ImageGenerationProviderError("novelai vibe encoding redirect rejected")
                if status < 200 or status >= 300:
                    raise ImageGenerationProviderError("novelai vibe encoding request rejected")
                encoded = await self._read_limited(response)
        except asyncio.CancelledError:
            raise
        except ImageGenerationProviderError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            raise ImageGenerationProviderError("novelai vibe encoding timed out") from None
        except (httpx.TransportError, OSError):
            raise ImageGenerationProviderError("novelai vibe encoding transport failed") from None
        if not encoded or encoded.lstrip().startswith((b"{", b"[")):
            raise ImageGenerationProviderError("novelai vibe encoding response is invalid")
        return base64.b64encode(encoded).decode("ascii")

    @staticmethod
    def _parse_json_image(payload: bytes) -> ImageGenerationProviderResult:
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            raise ImageGenerationProviderError("novelai response is invalid") from None
        if not isinstance(decoded, Mapping):
            raise ImageGenerationProviderError("novelai response is invalid")
        images = decoded.get("images")
        if not isinstance(images, list) or len(images) != 1 or not isinstance(images[0], Mapping):
            raise ImageGenerationProviderError("novelai response has an invalid image")
        encoded = images[0].get("image")
        if not isinstance(encoded, str) or not encoded or len(encoded) > ((IMAGE_OUTPUT_MAX_BYTES * 4 // 3) + 16):
            raise ImageGenerationProviderError("novelai response has an invalid image")
        try:
            image_bytes = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error):
            raise ImageGenerationProviderError("novelai response has an invalid image") from None
        if not image_bytes or len(image_bytes) > IMAGE_OUTPUT_MAX_BYTES:
            raise ImageGenerationProviderError("novelai response has an invalid image")
        return NovelAIImageProvider._image_result(image_bytes)

    @staticmethod
    def _image_result(image_bytes: bytes) -> ImageGenerationProviderResult:
        """Validate one output raster and project its decoded dimensions."""

        mime_type = _image_mime(image_bytes)
        try:
            with _bounded_source_image(image_bytes) as image:
                width, height = image.size
        except (
            EOFError,
            OSError,
            OverflowError,
            SyntaxError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            MemoryError,
        ):
            raise ImageGenerationProviderError(
                "novelai response has an invalid image"
            ) from None
        return ImageGenerationProviderResult(
            image_bytes=image_bytes,
            mime_type=mime_type,
            width=width,
            height=height,
        )

    @staticmethod
    def _parse_zip_image(payload: bytes) -> ImageGenerationProviderResult:
        try:
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                infos = [info for info in archive.infolist() if not info.is_dir()]
                image_infos = []
                for info in infos:
                    name = info.filename.replace("\\", "/")
                    path = PurePosixPath(name)
                    # Reject traversal, absolute paths, symlinks, and unknown
                    # entries before reading any member data.
                    if path.is_absolute() or ".." in path.parts or len(path.parts) != 1:
                        raise ImageGenerationProviderError("novelai ZIP response is invalid")
                    if info.flag_bits & 0x1 or info.file_size > IMAGE_OUTPUT_MAX_BYTES or info.file_size < 1:
                        raise ImageGenerationProviderError("novelai ZIP response is invalid")
                    if path.suffix.lower() in _IMAGE_SUFFIXES:
                        image_infos.append(info)
                    elif info.file_size:
                        raise ImageGenerationProviderError("novelai ZIP response is invalid")
                if len(image_infos) != 1:
                    raise ImageGenerationProviderError("novelai ZIP response has an invalid image")
                try:
                    image = archive.read(image_infos[0])
                except (
                    EOFError,
                    NotImplementedError,
                    OSError,
                    RuntimeError,
                    ValueError,
                    zipfile.BadZipFile,
                    zlib.error,
                ):
                    raise ImageGenerationProviderError(
                        "novelai ZIP response has an invalid image"
                    ) from None
        except ImageGenerationProviderError:
            raise
        except (zipfile.BadZipFile, KeyError, OSError, RuntimeError, ValueError):
            raise ImageGenerationProviderError("novelai response is invalid") from None
        if not image or len(image) > IMAGE_OUTPUT_MAX_BYTES:
            raise ImageGenerationProviderError("novelai ZIP response has an invalid image")
        try:
            return NovelAIImageProvider._image_result(image)
        except ImageGenerationProviderError:
            raise ImageGenerationProviderError(
                "novelai ZIP response has an invalid image"
            ) from None

    @classmethod
    def _parse_response(cls, payload: bytes, content_type: str) -> ImageGenerationProviderResult:
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type == "application/json" or payload.lstrip().startswith((b"{", b"[")):
            return cls._parse_json_image(payload)
        if media_type in {"application/zip", "application/x-zip-compressed", "application/octet-stream"} or payload.startswith(b"PK\x03\x04"):
            return cls._parse_zip_image(payload)
        raise ImageGenerationProviderError("novelai response has an unsupported format")

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        if not isinstance(request, ImageGenerationProviderRequest):
            raise TypeError("request must be an ImageGenerationProviderRequest")
        body = self._request_body(request)
        token = await self._resolve_token()
        timeout = httpx.Timeout(self.config.timeout_seconds)
        headers = {
            "Accept": "application/json, application/zip",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
            # NovelAI documents this six-character correlation header for
            # image requests. It is non-secret and lets an operator match a
            # sanitized 500 response to provider support logs without
            # exposing the prompt, token, or raw response in Studio logs.
            "x-correlation-id": "".join(secrets.choice(_CORRELATION_ALPHABET) for _ in range(6)),
            "x-initiated-at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }
        try:
            async with httpx.AsyncClient(
                transport=self._transport,
                timeout=timeout,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                if request.image_semantics.vibes:
                    parameters = body.get("parameters")
                    if not isinstance(parameters, dict):
                        raise ImageGenerationProviderError("novelai request parameters are invalid")
                    raw_references = parameters.get("reference_image_multiple")
                    if not isinstance(raw_references, list) or len(raw_references) != len(request.image_semantics.vibes):
                        raise ImageGenerationProviderError("novelai Vibe references are invalid")
                    parameters["reference_image_multiple"] = [
                        await self._encode_vibe(client, token, raw_reference, vibe.information_extracted)
                        for raw_reference, vibe in zip(raw_references, request.image_semantics.vibes)
                    ]
                async with client.stream("POST", NOVELAI_IMAGE_URL, headers=headers, json=body) as response:
                    status = response.status_code
                    if status in {401, 403}:
                        raise ImageGenerationProviderError("novelai authentication failed")
                    if status == 429:
                        # Do not retry paid/rate-limited requests implicitly.
                        raise ImageGenerationProviderError("novelai rate limited")
                    if 500 <= status <= 599:
                        raise ImageGenerationProviderError("novelai service unavailable")
                    if 300 <= status <= 399:
                        raise ImageGenerationProviderError("novelai redirect rejected")
                    if status < 200 or status >= 300:
                        raise ImageGenerationProviderError("novelai request rejected")
                    declared_length = response.headers.get("content-length")
                    if declared_length:
                        try:
                            if int(declared_length) > NOVELAI_MAX_RESPONSE_BYTES:
                                raise ImageGenerationProviderError("novelai response is too large")
                        except ValueError:
                            # Ignore a malformed optional header; the bounded
                            # streaming read below remains authoritative.
                            pass
                    payload = await self._read_limited(response)
                    return self._parse_response(payload, response.headers.get("content-type", ""))
        except asyncio.CancelledError:
            # Exiting the AsyncClient context closes the underlying stream and
            # socket; preserve cancellation so the worker can fence the run.
            raise
        except ImageGenerationProviderError:
            raise
        except (TimeoutError, httpx.TimeoutException):
            raise ImageGenerationProviderError("novelai request timed out") from None
        except (httpx.TransportError, OSError):
            raise ImageGenerationProviderError("novelai transport failed") from None

    async def cancel(self, generation_id: str | None) -> None:
        # NovelAI has no per-request cancellation endpoint.  Worker task
        # cancellation closes the HTTP stream, so this hook is intentionally a
        # safe no-op rather than an unauthenticated secondary request.
        del generation_id


# Concise aliases for worker integrations and tests.
NovelAiImageProvider = NovelAIImageProvider
NovelAiImageConfig = NovelAIImageConfig
NovelAIProvider = NovelAIImageProvider
NovelAIConfig = NovelAIImageConfig

__all__ = [
    "DEFAULT_NOVELAI_MODEL_ID",
    "DEFAULT_NOVELAI_PROVIDER_ID",
    "NOVELAI_API_MODEL_ENV_NAME",
    "NOVELAI_API_TO_CANONICAL_MODEL",
    "NOVELAI_CANONICAL_TO_API_MODEL",
    "NOVELAI_DEFAULT_API_MODEL_ID",
    "NOVELAI_DEFAULT_HEIGHT",
    "NOVELAI_DEFAULT_N_SAMPLES",
    "NOVELAI_DEFAULT_QUALITY_TOGGLE",
    "NOVELAI_DEFAULT_SCALE",
    "NOVELAI_DEFAULT_STEPS",
    "NOVELAI_DEFAULT_TIMEOUT_SECONDS",
    "NOVELAI_DEFAULT_WIDTH",
    "NOVELAI_ENDPOINT",
    "NOVELAI_ENCODE_VIBE_URL",
    "NOVELAI_IMAGE_URL",
    "NOVELAI_NOISE_SCHEDULES",
    "NOVELAI_SAMPLERS",
    "NOVELAI_SMEA_MODES",
    "NOVELAI_V4_5_CURATED_INPAINT_API_MODEL_ID",
    "NOVELAI_V4_5_FULL_INPAINT_API_MODEL_ID",
    "NOVELAI_FREE_PRESET_SIZES",
    "NOVELAI_MAX_DIMENSION",
    "NOVELAI_MAX_PIXELS",
    "NOVELAI_MIN_DIMENSION",
    "NOVELAI_PRECISE_REFERENCE_CANVASES",
    "NOVELAI_SOURCE_MAX_DIMENSION",
    "NOVELAI_SOURCE_MAX_PIXELS",
    "NOVELAI_MODEL_ID",
    "NOVELAI_MODEL_ENV_NAME",
    "NOVELAI_PROVIDER_ID",
    "NOVELAI_SUPPORTED_MODEL_IDS",
    "NOVELAI_V4_5_MODEL_ID",
    "NOVELAI_V5_API_MODEL_IDS",
    "NOVELAI_V5_CURATED_API_MODEL_ID",
    "NOVELAI_V5_CURATED_MODEL_ID",
    "NOVELAI_V5_DEFAULT_HEIGHT",
    "NOVELAI_V5_DEFAULT_NOISE_SCHEDULE",
    "NOVELAI_V5_DEFAULT_SAMPLER",
    "NOVELAI_V5_DEFAULT_SCALE",
    "NOVELAI_V5_DEFAULT_STEPS",
    "NOVELAI_V5_DEFAULT_WIDTH",
    "NOVELAI_V5_FULL_API_MODEL_ID",
    "NOVELAI_V5_FULL_INPAINT_API_MODEL_ID",
    "NOVELAI_V5_FULL_MODEL_ID",
    "NOVELAI_V5_MODEL_IDS",
    "NOVELAI_V5_PARAMS_VERSION",
    "NovelAIConfig",
    "NovelAIImageConfig",
    "NovelAIImageProvider",
    "NovelAIProvider",
    "NovelAiImageConfig",
    "NovelAiImageProvider",
]
