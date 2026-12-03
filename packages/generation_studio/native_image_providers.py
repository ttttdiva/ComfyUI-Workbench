"""Worker-only, one-shot OpenAI/Gemini image adapters; no persistence or retries."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import math
import re
import warnings
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

import httpx
from PIL import Image, ImageChops, ImageOps

from .image_provider import (
    IMAGE_INPUT_MAX_BYTES,
    IMAGE_INPUT_TOTAL_MAX_BYTES,
    IMAGE_OUTPUT_MAX_BYTES,
    IMAGE_TIMEOUT_MAX_MS,
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageGenerationProviderResult,
    ImageInput,
)
from .image_semantics import ImageGenerationSemantics

_MIB = 1024 * 1024
_RESPONSE_CAP = 24 * _MIB
_GEMINI_REQUEST_CAP = 20 * _MIB
_MASK_CAP = 4 * _MIB
_MAX_SOURCES = 3
_MAX_DIMENSION = 8192
_MAX_PIXELS = 16_777_216
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_TOKEN_RE = re.compile(r"^[\x21-\x7e]{8,4096}$")
_INPUT_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_OPENAI_SIZES = {
    "1024x1024": (1024, 1024),
    "1536x1024": (1536, 1024),
    "1024x1536": (1024, 1536),
}
_OPENAI_ASPECTS = {"1:1": "1024x1024", "3:2": "1536x1024", "2:3": "1024x1536"}
# Documented Gemini 3.1 Flash Image 1K sizes, not the legacy 2.5 sizes.
_GEMINI_1K = {
    "1:1": (1024, 1024), "1:4": (512, 2048), "1:8": (384, 3072),
    "2:3": (848, 1264), "3:2": (1264, 848), "3:4": (896, 1200),
    "4:1": (2048, 512), "4:3": (1200, 896), "4:5": (928, 1152),
    "5:4": (1152, 928), "8:1": (3072, 384), "9:16": (768, 1376),
    "16:9": (1376, 768), "21:9": (1584, 672),
}


class _Rejected(Exception):
    """Internal, constant-message validation failure."""


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise _Rejected(code) from None


def _dimensions(image: Image.Image) -> tuple[int, int]:
    width, height = image.size
    _require(
        0 < width <= _MAX_DIMENSION and 0 < height <= _MAX_DIMENSION
        and width * height <= _MAX_PIXELS,
        "image_raster_limit_exceeded",
    )
    return width, height


@contextmanager
def _decoded_image(data: bytes, mime: str, cap: int) -> Iterator[Image.Image]:
    _require(isinstance(data, bytes) and 0 < len(data) <= cap, "image_byte_limit_exceeded")
    _require(mime in _INPUT_FORMATS, "unsupported_image_mime")
    if mime == "image/png":
        _require(data.startswith(_PNG_SIGNATURE), "invalid_png_signature")
    # No process-global Image.MAX_IMAGE_PIXELS override; load only bounded rasters.
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as probe:
            _require(probe.format == _INPUT_FORMATS[mime], "image_mime_mismatch")
            _dimensions(probe)
            _require(getattr(probe, "n_frames", 1) == 1, "animated_image_unsupported")
            probe.verify()
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            _dimensions(image)
            yield image


def _input_png(image: ImageInput) -> tuple[bytes, tuple[int, int]]:
    with _decoded_image(image.data, image.mime_type, IMAGE_INPUT_MAX_BYTES) as decoded:
        size = _dimensions(decoded)
        if image.mime_type == "image/png":
            return image.data, size
        # JPEG/WebP are normalized before transport; never relabel their bytes as PNG.
        with decoded.convert("RGBA") as rgba, io.BytesIO() as output:
            rgba.save(output, format="PNG")
            data = output.getvalue()
        _require(len(data) <= IMAGE_INPUT_MAX_BYTES, "normalized_input_too_large")
        return data, size


def _openai_mask(image: ImageInput, source_size: tuple[int, int]) -> bytes:
    _require(image.mime_type == "image/png", "mask_must_be_png")
    with _decoded_image(image.data, "image/png", _MASK_CAP) as decoded:
        _require(decoded.size == source_size, "mask_dimensions_mismatch")
        # Studio masks are opaque grayscale coverage: white means editable.
        # Reject already-alpha masks and colored masks rather than guessing polarity.
        with decoded.convert("RGBA") as rgba:
            red, green, blue, alpha = rgba.split()
            try:
                _require(alpha.getextrema() == (255, 255), "mask_must_be_opaque")
                with ImageChops.difference(red, green) as rg, ImageChops.difference(red, blue) as rb:
                    _require(rg.getbbox() is None and rb.getbbox() is None, "mask_must_be_grayscale")
                _require(red.getextrema()[1] == 255, "mask_has_no_editable_pixels")
                with ImageOps.invert(red) as inverted:
                    rgba.putalpha(inverted)  # white 255 -> alpha 0; black 0 -> alpha 255
                with io.BytesIO() as output:
                    rgba.save(output, format="PNG")
                    data = output.getvalue()
            finally:
                red.close()
                green.close()
                blue.close()
                alpha.close()
    _require(len(data) <= _MASK_CAP, "converted_mask_too_large")
    return data


def _validated_request(request: ImageGenerationProviderRequest) -> ImageGenerationProviderRequest:
    _require(isinstance(request, ImageGenerationProviderRequest), "invalid_image_request")
    # Revalidate model_copy/model_construct snapshots and nested mutable mappings.
    request = ImageGenerationProviderRequest.model_validate(request.model_dump(mode="python"))
    _require(request.metered is True, "metered_confirmation_required")
    _require(bool(request.prompt.strip()), "image_prompt_required")
    _require(request.negative_prompt == "" and request.seed is None, "unsupported_prompt_control")
    semantics = ImageGenerationSemantics.model_validate(request.image_semantics.model_dump(mode="python"))
    _require(
        not semantics.characters and not semantics.vibes and not semantics.precise_references
        and semantics.preserve_character_order is True,
        "unsupported_image_semantics",
    )
    # This DTO denotes diffusion strength/noise. Neither native API implements it.
    # Natural-language edits use ordered input_images plus prompt instead.
    _require(semantics.image_to_image is None, "diffusion_img2img_unsupported")
    _require(semantics.inpaint is None or semantics.inpaint.strength is None, "inpaint_strength_unsupported")
    inputs = request.input_images
    _require(len(inputs) <= _MAX_SOURCES + 1, "too_many_image_inputs")
    _require(sum(len(item.data) for item in inputs) <= IMAGE_INPUT_TOTAL_MAX_BYTES, "input_total_too_large")
    ids = [item.asset_id for item in inputs]
    _require(len(ids) == len(set(ids)), "duplicate_input_asset")
    for item in inputs:
        _require(hashlib.sha256(item.data).hexdigest() == item.checksum, "input_checksum_mismatch")
    _require(set(semantics.referenced_asset_ids()).issubset(ids), "semantic_asset_missing")
    return request


def _settings(request: ImageGenerationProviderRequest, allowed: set[str]) -> dict[str, Any]:
    settings = dict(request.generation_settings)
    _require(not (set(settings) - allowed), "unsupported_generation_control")
    _require(settings.get("output_format", "png") == "png", "output_must_be_png")
    return settings


def _json_bytes(value: Mapping[str, Any], cap: int) -> bytes:
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    _require(len(data) <= cap, "encoded_request_too_large")
    return data


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, "duplicate_response_key")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    del value
    raise _Rejected("invalid_response_json") from None


def _png_result(encoded: Any, expected_size: tuple[int, int]) -> ImageGenerationProviderResult:
    _require(isinstance(encoded, str) and bool(encoded), "image_data_missing")
    _require(len(encoded) <= 4 * ((IMAGE_OUTPUT_MAX_BYTES + 2) // 3), "encoded_output_too_large")
    data = base64.b64decode(encoded, validate=True)
    with _decoded_image(data, "image/png", IMAGE_OUTPUT_MAX_BYTES) as image:
        _require(image.size == expected_size, "output_dimensions_mismatch")
        width, height = image.size
    # Preserve original verified bytes, including provider provenance metadata.
    return ImageGenerationProviderResult(
        image_bytes=data, mime_type="image/png", width=width, height=height,
        provider_generation_id=None,
    )


def _check_client(client: httpx.AsyncClient) -> None:
    # Injection is trusted transport DI. Supply TLS verification, no explicit
    # proxy, and a retries=0 transport (or MockTransport); never a shared browser client.
    _require(isinstance(client, httpx.AsyncClient) and not client.is_closed, "invalid_http_client")
    _require(client.trust_env is False, "http_client_must_disable_environment")
    _require(client.auth is None and not client.params and not client.cookies, "http_client_defaults_forbidden")
    _require(not any(client.event_hooks.values()), "http_client_hooks_forbidden")
    allowed_headers = {"accept", "accept-encoding", "connection", "user-agent"}
    _require(set(client.headers.keys()).issubset(allowed_headers), "http_client_headers_forbidden")


class _NativeImageTransport:
    """No stored token, no secret-bearing repr, and no ownership of injected clients."""

    __slots__ = ("_token_resolver", "_client", "_timeout_seconds")

    def __init__(
        self,
        token_resolver: Callable[[], str | None],
        *,
        client: httpx.AsyncClient | None = None,
        timeout_seconds: float = 180.0,
    ) -> None:
        if not callable(token_resolver):
            raise ValueError("token_resolver must be callable") from None
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or not 0 < timeout_seconds <= IMAGE_TIMEOUT_MAX_MS / 1000
        ):
            raise ValueError("invalid image provider timeout") from None
        try:
            if client is not None:
                _check_client(client)
        except Exception:
            raise ValueError("injected image HTTP client is not isolated") from None
        self._token_resolver = token_resolver
        self._client = client
        self._timeout_seconds = float(timeout_seconds)

    def __repr__(self) -> str:
        return f"<{type(self).__name__}>"

    def _token(self) -> str:
        try:
            token = self._token_resolver()
        except Exception:
            raise _Rejected("credential_unavailable") from None
        _require(isinstance(token, str) and _TOKEN_RE.fullmatch(token) is not None, "credential_unavailable")
        return token

    @property
    def status(self) -> bool:
        """Worker-only credential presence/shape probe; not proof of live authentication."""
        try:
            self._token()
            return self._client is None or not self._client.is_closed
        except Exception:
            return False

    async def _post(
        self,
        url: str,
        *,
        auth_header: str,
        bearer: bool = False,
        content: bytes | None = None,
        data: dict[str, str] | None = None,
        files: list[tuple[str, tuple[str, bytes, str]]] | None = None,
    ) -> dict[str, Any]:
        token = self._token()  # Resolve only after local request validation.
        headers = {
            "Accept": "application/json", "Accept-Encoding": "identity",
            auth_header: f"Bearer {token}" if bearer else token,
        }
        if content is not None:
            headers["Content-Type"] = "application/json"
        timeout = httpx.Timeout(self._timeout_seconds, connect=10.0, pool=10.0)

        async def read(client: httpx.AsyncClient) -> dict[str, Any]:
            _check_client(client)
            async with client.stream(
                "POST", url, headers=headers, content=content, data=data, files=files,
                auth=None, follow_redirects=False, timeout=timeout,
            ) as response:
                _require(200 <= response.status_code < 300, "provider_http_rejected")
                _require(
                    response.headers.get("content-type", "").split(";", 1)[0].strip().lower() == "application/json",
                    "provider_response_not_json",
                )
                # Identity encoding prevents a compressed response from expanding
                # past the cap inside an HTTP decompressor before we count bytes.
                _require(response.headers.get("content-encoding", "identity").lower() in {"", "identity"}, "compressed_response_rejected")
                declared = response.headers.get("content-length")
                if declared is not None:
                    _require(declared.isascii() and declared.isdecimal() and len(declared) <= 10, "invalid_response_length")
                    _require(int(declared) <= _RESPONSE_CAP, "provider_response_too_large")
                body = bytearray()
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    _require(len(body) + len(chunk) <= _RESPONSE_CAP, "provider_response_too_large")
                    body.extend(chunk)
                if declared is not None:
                    _require(len(body) == int(declared), "response_length_mismatch")
                value = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_json_constant)
                _require(isinstance(value, dict), "invalid_response_json")
                _require(value.get("error") is None, "provider_returned_error")
                return value

        async def once() -> dict[str, Any]:
            if self._client is not None:
                return await read(self._client)
            async with httpx.AsyncClient(
                trust_env=False, follow_redirects=False, timeout=timeout,
                transport=httpx.AsyncHTTPTransport(retries=0, trust_env=False),
            ) as client:
                return await read(client)

        try:
            # Wall-clock deadline in addition to connect/read/write/pool timeouts.
            return await asyncio.wait_for(once(), timeout=self._timeout_seconds)
        except asyncio.CancelledError:
            raise
        except _Rejected:
            raise
        except Exception:
            raise _Rejected("provider_transport_or_response_failed") from None
        finally:
            headers.clear()
            token = ""

    async def cancel(self, generation_id: str | None) -> None:
        """No remote cancellation for these synchronous, non-stored requests.

        The caller cancels its generate Task to close the response stream.
        Do not invent a cancellation endpoint or cancel other concurrent jobs.
        An accepted external POST may still complete and incur cost.
        """
        del generation_id
        return None


class OpenAIImageProvider(_NativeImageTransport):
    __slots__ = ()
    provider_id = "openai"
    model_id = "gpt-image-2"

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        try:
            request = _validated_request(request)
            settings = _settings(request, {"quality", "size", "output_format"})
            quality = settings.get("quality", "medium")
            _require(quality in {"low", "medium", "high"}, "unsupported_image_quality")
            sizes: list[str] = []
            if "size" in settings:
                _require(settings["size"] in _OPENAI_SIZES, "unsupported_image_size")
                sizes.append(settings["size"])
            if request.width is not None:
                sizes.append(f"{request.width}x{request.height}")
            if request.aspect_ratio is not None:
                _require(request.aspect_ratio in _OPENAI_ASPECTS, "unsupported_aspect_ratio")
                sizes.append(_OPENAI_ASPECTS[request.aspect_ratio])
            size = sizes[0] if sizes else "1024x1024"
            _require(size in _OPENAI_SIZES and all(value == size for value in sizes), "conflicting_image_dimensions")

            inpaint = request.image_semantics.inpaint
            mask_id = inpaint.mask_asset_id if inpaint is not None else None
            sources = [image for image in request.input_images if image.asset_id != mask_id]
            _require(len(sources) <= _MAX_SOURCES, "too_many_reference_images")
            mask_bytes = None
            if inpaint is not None:
                _require(inpaint.add_original_image is True, "inpaint_requires_original")
                _require(bool(sources) and sources[0].asset_id == inpaint.asset_id, "inpaint_source_must_be_first")
            normalized = [_input_png(image) for image in sources]
            if inpaint is not None:
                mask = next(image for image in request.input_images if image.asset_id == mask_id)
                mask_bytes = _openai_mask(mask, normalized[0][1])
            _require(sum(len(item[0]) for item in normalized) + len(mask_bytes or b"") <= IMAGE_INPUT_TOTAL_MAX_BYTES, "input_total_too_large")
            fields = {
                "model": self.model_id, "prompt": request.prompt,
                "size": size, "quality": quality, "output_format": "png",
            }
            if not sources:
                _require(not request.input_images, "source_image_required")
                response = await self._post(
                    "https://api.openai.com/v1/images/generations",
                    auth_header="Authorization", bearer=True,
                    content=_json_bytes({**fields, "n": 1}, _GEMINI_REQUEST_CAP),
                )
            else:
                uploads = [
                    ("image[]", (f"source_{index}.png", image[0], "image/png"))
                    for index, image in enumerate(normalized)
                ]
                if mask_bytes is not None:
                    uploads.append(("mask", ("mask.png", mask_bytes, "image/png")))
                response = await self._post(
                    "https://api.openai.com/v1/images/edits",
                    auth_header="Authorization", bearer=True,
                    data={**fields, "n": "1"}, files=uploads,
                )
            _require(response.get("refusal") in {None, ""}, "provider_refused")
            _require(response.get("output_format", "png") == "png", "output_mime_mismatch")
            _require(response.get("size", size) == size, "output_dimensions_mismatch")
            outputs = response.get("data")
            _require(isinstance(outputs, list) and len(outputs) == 1 and isinstance(outputs[0], dict), "expected_one_image")
            _require(outputs[0].get("refusal") in {None, ""}, "provider_refused")
            return _png_result(outputs[0].get("b64_json"), _OPENAI_SIZES[size])
        except asyncio.CancelledError:
            raise
        except _Rejected as exc:
            raise ImageGenerationProviderError(str(exc)) from None
        except Exception:
            raise ImageGenerationProviderError("openai_image_generation_failed") from None


class GeminiImageProvider(_NativeImageTransport):
    __slots__ = ()
    provider_id = "google"
    model_id = "gemini-3.1-flash-image"

    async def generate(self, request: ImageGenerationProviderRequest) -> ImageGenerationProviderResult:
        try:
            request = _validated_request(request)
            _require(request.image_semantics.inpaint is None, "gemini_mask_unsupported")
            settings = _settings(request, {"image_size", "output_format"})
            _require(settings.get("image_size", "1K") == "1K", "only_1k_output_supported")
            aspect = request.aspect_ratio or "1:1"
            _require(aspect in _GEMINI_1K, "unsupported_aspect_ratio")
            expected_size = _GEMINI_1K[aspect]
            if request.width is not None:
                _require((request.width, request.height) == expected_size, "conflicting_image_dimensions")
            _require(len(request.input_images) <= _MAX_SOURCES, "too_many_reference_images")
            normalized = [_input_png(image) for image in request.input_images]
            _require(sum(len(item[0]) for item in normalized) <= IMAGE_INPUT_TOTAL_MAX_BYTES, "input_total_too_large")
            parts = [
                {"type": "image", "mime_type": "image/png", "data": base64.b64encode(image[0]).decode("ascii")}
                for image in normalized
            ]
            parts.append({"type": "text", "text": request.prompt})
            body = _json_bytes({
                "model": self.model_id, "input": parts, "store": False,
                "response_format": {
                    "type": "image", "mime_type": "image/png",
                    "aspect_ratio": aspect, "image_size": "1K",
                },
            }, _GEMINI_REQUEST_CAP)
            response = await self._post(
                "https://generativelanguage.googleapis.com/v1beta/interactions",
                auth_header="x-goog-api-key", content=body,
            )
            _require(response.get("status") == "completed", "interaction_not_completed")
            _require(response.get("refusal") in {None, ""}, "provider_refused")
            steps = response.get("steps")
            _require(isinstance(steps, list) and bool(steps), "model_output_missing")
            images: list[dict[str, Any]] = []
            for step in steps:
                _require(isinstance(step, dict), "invalid_interaction_step")
                kind = step.get("type")
                if kind in {"thought", "user_input"}:
                    continue  # Never consume input or thought images as output.
                _require(kind == "model_output", "unexpected_interaction_step")
                content = step.get("content")
                _require(isinstance(content, list), "invalid_model_output")
                for part in content:
                    _require(isinstance(part, dict), "invalid_model_output")
                    _require(part.get("type") == "image", "non_image_model_output")
                    _require(part.get("thought", False) is False, "thought_image_rejected")
                    _require(part.get("refusal") in {None, ""}, "provider_refused")
                    _require(part.get("mime_type") == "image/png", "output_mime_mismatch")
                    images.append(part)
            _require(len(images) == 1, "expected_one_image")
            return _png_result(images[0].get("data"), expected_size)
        except asyncio.CancelledError:
            raise
        except _Rejected as exc:
            raise ImageGenerationProviderError(str(exc)) from None
        except Exception:
            raise ImageGenerationProviderError("gemini_image_generation_failed") from None


__all__ = ["OpenAIImageProvider", "GeminiImageProvider"]
