from __future__ import annotations

import asyncio

import base64
import io
import json
import warnings
import zipfile
import zlib

import httpx
import pytest
from PIL import Image

from generation_studio.image_provider import (
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageInput,
)
from generation_studio.novelai_image_provider import (
    NOVELAI_API_TO_CANONICAL_MODEL,
    NOVELAI_CANONICAL_TO_API_MODEL,
    NOVELAI_DEFAULT_API_MODEL_ID,
    NOVELAI_ENCODE_VIBE_URL,
    NOVELAI_IMAGE_URL,
    NOVELAI_MODEL_ID,
    NOVELAI_V5_CURATED_API_MODEL_ID,
    NOVELAI_V5_CURATED_MODEL_ID,
    NOVELAI_V5_FULL_API_MODEL_ID,
    NOVELAI_V5_FULL_MODEL_ID,
    NOVELAI_SOURCE_MAX_DIMENSION,
    NOVELAI_SOURCE_MAX_PIXELS,
    NovelAIImageConfig,
    NovelAIImageProvider,
)

PNG_FIXTURE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _image_input(asset_id: str = "ast_abcdefgh", data: bytes = PNG_FIXTURE) -> ImageInput:
    """Build a small, valid PNG input for semantic provider tests."""

    return ImageInput(
        asset_id=asset_id,
        checksum="a" * 64,
        mime_type="image/png",
        data=data,
    )


def _sized_png(
    width: int,
    height: int,
    color: tuple[int, int, int, int] = (255, 0, 0, 255),
) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGBA", (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _decode_entry(entry: str, image_input: ImageInput) -> str:
    """Invoke one of the three provider-side source-image decoders."""

    if entry == "png":
        return NovelAIImageProvider._png_base64(
            image_input,
            width=2,
            height=2,
        )
    if entry == "reference":
        return NovelAIImageProvider._precise_reference_base64(image_input)
    if entry == "mask":
        return NovelAIImageProvider._mask_base64(
            image_input,
            width=2,
            height=2,
        )
    raise AssertionError(f"unknown decode entry: {entry}")


def test_novelai_model_pairs_are_bidirectional_and_strict() -> None:
    assert len(NOVELAI_CANONICAL_TO_API_MODEL) == 3
    assert NOVELAI_API_TO_CANONICAL_MODEL == {
        api_model_id: canonical_model_id
        for canonical_model_id, api_model_id in NOVELAI_CANONICAL_TO_API_MODEL.items()
    }

    default = NovelAIImageConfig()
    assert default.model_id == NOVELAI_MODEL_ID
    assert default.api_model_id == NOVELAI_DEFAULT_API_MODEL_ID

    external_only = NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID)
    assert external_only.model_id == NOVELAI_V5_FULL_MODEL_ID
    assert external_only.api_model_id == NOVELAI_V5_FULL_API_MODEL_ID

    canonical_only = NovelAIImageConfig(model_id=NOVELAI_V5_FULL_MODEL_ID)
    assert canonical_only.api_model_id == NOVELAI_V5_FULL_API_MODEL_ID

    matching = NovelAIImageConfig(
        model_id=NOVELAI_V5_FULL_MODEL_ID,
        api_model_id=NOVELAI_V5_FULL_API_MODEL_ID,
    )
    assert matching.model_id == NOVELAI_V5_FULL_MODEL_ID

    with pytest.raises(ValueError, match="not supported"):
        NovelAIImageConfig(api_model_id="nai-diffusion-6-full")
    with pytest.raises(ValueError, match="supported NovelAI model"):
        NovelAIImageConfig(model_id="novelai-diffusion-v6-full")
    with pytest.raises(ValueError, match="inconsistent"):
        NovelAIImageConfig(
            model_id=NOVELAI_V5_FULL_MODEL_ID,
            api_model_id=NOVELAI_V5_CURATED_API_MODEL_ID,
        )


@pytest.mark.parametrize("entry", ["png", "reference", "mask"])
def test_novelai_bounded_decode_accepts_normal_images(entry: str) -> None:
    encoded = _decode_entry(entry, _image_input(data=_sized_png(2, 2)))
    assert encoded
    assert base64.b64decode(encoded).startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("entry", ["png", "reference", "mask"])
def test_novelai_bounded_decode_rejects_oversized_source_dimension(entry: str) -> None:
    source = _image_input(
        data=_sized_png(NOVELAI_SOURCE_MAX_DIMENSION + 1, 1)
    )
    with pytest.raises(ImageGenerationProviderError, match="is invalid"):
        _decode_entry(entry, source)


def test_novelai_bounded_decode_rejects_oversized_source_pixel_count() -> None:
    side = int(NOVELAI_SOURCE_MAX_PIXELS**0.5) + 1
    assert side <= NOVELAI_SOURCE_MAX_DIMENSION
    # A 1-bit solid image keeps the compressed fixture tiny while advertising
    # a raster just over the 4096x4096 safety policy.
    buffer = io.BytesIO()
    Image.new("1", (side, side), 0).save(buffer, format="PNG")
    source = _image_input(data=buffer.getvalue())
    for entry in ("png", "reference", "mask"):
        with pytest.raises(ImageGenerationProviderError, match="is invalid"):
            _decode_entry(entry, source)


def test_novelai_bounded_decode_turns_decompression_warning_into_provider_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_open = Image.open

    def warning_open(*args: object, **kwargs: object) -> Image.Image:
        warnings.warn(
            "synthetic decompression warning",
            Image.DecompressionBombWarning,
            stacklevel=2,
        )
        return original_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", warning_open)
    source = _image_input(data=_sized_png(2, 2))
    for entry, message in (
        ("png", "image input is invalid"),
        ("reference", "image reference is invalid"),
        ("mask", "inpaint mask is invalid"),
    ):
        with pytest.raises(ImageGenerationProviderError, match=message):
            _decode_entry(entry, source)


@pytest.mark.parametrize(
    "raised",
    [
        OSError("synthetic open failure"),
        ValueError("synthetic decode failure"),
        Image.DecompressionBombError("synthetic bomb failure"),
        MemoryError("synthetic allocation failure"),
    ],
    ids=["oserror", "valueerror", "bomb-error", "memory-error"],
)
def test_novelai_bounded_decode_sanitizes_decode_errors(
    monkeypatch: pytest.MonkeyPatch,
    raised: BaseException,
) -> None:
    def raising_open(*args: object, **kwargs: object) -> Image.Image:
        del args, kwargs
        raise raised

    monkeypatch.setattr(Image, "open", raising_open)
    source = _image_input(data=_sized_png(2, 2))
    for entry, message in (
        ("png", "image input is invalid"),
        ("reference", "image reference is invalid"),
        ("mask", "inpaint mask is invalid"),
    ):
        with pytest.raises(ImageGenerationProviderError, match=message):
            _decode_entry(entry, source)


@pytest.mark.parametrize(
    "raised",
    [
        EOFError("synthetic truncated output"),
        OverflowError("synthetic output overflow"),
        SyntaxError("synthetic malformed output"),
    ],
    ids=["eof-error", "overflow-error", "syntax-error"],
)
def test_novelai_output_decode_sanitizes_malformed_decode_errors(
    monkeypatch: pytest.MonkeyPatch,
    raised: BaseException,
) -> None:
    def raising_open(*args: object, **kwargs: object) -> Image.Image:
        del args, kwargs
        raise raised

    monkeypatch.setattr(Image, "open", raising_open)
    with pytest.raises(ImageGenerationProviderError, match="novelai response has an invalid image"):
        NovelAIImageProvider._image_result(PNG_FIXTURE)


@pytest.mark.asyncio
async def test_novelai_json_request_uses_fixed_host_and_opus_defaults() -> None:
    png = _sized_png(3, 2)
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(png).decode("ascii"), "index": 0, "seed": 7}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    result = await provider.generate(ImageGenerationProviderRequest(prompt="a safe prompt"))

    assert result.image_bytes == png
    assert (result.width, result.height) == (3, 2)
    assert seen["url"] == NOVELAI_IMAGE_URL
    headers = seen["headers"]
    assert isinstance(headers, dict)
    assert headers["authorization"] == "Bearer pst-test-token-123456"
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["action"] == "generate"
    assert body["input"] == "a safe prompt"
    assert body["model"] == "nai-diffusion-4-5-full"
    assert body["parameters"] == {
        "prompt": "a safe prompt",
        "v4_prompt": {
            "caption": {"base_caption": "a safe prompt", "char_captions": []},
            "use_coords": False,
            "use_order": True,
        },
        "v4_negative_prompt": {
            "caption": {"base_caption": "", "char_captions": []},
            "use_coords": False,
            "use_order": True,
        },
        "width": 1024,
        "height": 1024,
        "n_samples": 1,
        "steps": 28,
        "qualityToggle": True,
        "scale": 5.0,
    }
    assert provider.provider_id == "novelai"
    assert provider.model_id == NOVELAI_MODEL_ID


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("canonical_model_id", "api_model_id"),
    [
        (NOVELAI_V5_CURATED_MODEL_ID, NOVELAI_V5_CURATED_API_MODEL_ID),
        (NOVELAI_V5_FULL_MODEL_ID, NOVELAI_V5_FULL_API_MODEL_ID),
    ],
)
async def test_novelai_v5_profile_uses_typed_ui_defaults_and_secret_safe_wire(
    api_model_id: str, canonical_model_id: str
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["headers"] = dict(request.headers)
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")} ]},
        )

    token = "pst-v5-secret-token-123456"
    provider = NovelAIImageProvider(
        NovelAIImageConfig(model_id=canonical_model_id),
        lambda: token,
        transport=httpx.MockTransport(handler),
    )
    result = await provider.generate(
        ImageGenerationProviderRequest(
            prompt="a manga page",
            negative_prompt="watermark, blurry",
            seed=4242,
        )
    )

    assert result.image_bytes == PNG_FIXTURE
    assert provider.model_id == canonical_model_id
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["model"] == api_model_id
    assert body["parameters"] == {
        "prompt": "a manga page",
        "v4_prompt": {
            "caption": {"base_caption": "a manga page", "char_captions": []},
            "use_coords": False,
            "use_order": True,
        },
        "v4_negative_prompt": {
            "caption": {"base_caption": "watermark, blurry", "char_captions": []},
            "use_coords": False,
            "use_order": True,
        },
        "width": 832,
        "height": 1216,
        "n_samples": 1,
        "steps": 23,
        "qualityToggle": True,
        "scale": 7.0,
        "params_version": 4,
        "sampler": "k_euler_ancestral",
        "noise_schedule": "karras",
        "negative_prompt": "watermark, blurry",
        "seed": 4242,
    }
    assert token not in json.dumps(body)
    assert seen["headers"]["authorization"] == f"Bearer {token}"
    correlation_id = seen["headers"]["x-correlation-id"]
    assert isinstance(correlation_id, str) and len(correlation_id) == 6 and correlation_id.isalnum()
    assert seen["headers"]["x-initiated-at"].endswith("Z")


def test_novelai_v5_is_explicit_and_v4_5_remains_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENERATION_STUDIO_NOVELAI_MODEL_ID", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", raising=False)
    default = NovelAIImageConfig.from_env()
    assert default.model_id == NOVELAI_MODEL_ID
    assert default.api_model_id == "nai-diffusion-4-5-full"
    assert default.width == 1024
    assert default.steps == 28

    v5 = NovelAIImageConfig(api_model_id=NOVELAI_V5_CURATED_API_MODEL_ID)
    assert v5.model_id == NOVELAI_V5_CURATED_MODEL_ID
    assert v5.params_version == 4
    assert (v5.width, v5.height, v5.steps, v5.scale) == (832, 1216, 23, 7.0)


def test_novelai_v5_request_controls_are_strictly_typed() -> None:
    with pytest.raises(ValueError, match="negative_prompt contains unsafe"):
        ImageGenerationProviderRequest(prompt="page", negative_prompt="bad\x00text")
    with pytest.raises(ValueError, match="seed must be an integer"):
        ImageGenerationProviderRequest(prompt="page", seed="42")  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_novelai_zip_response_accepts_one_image() -> None:
    png = _sized_png(3, 2)
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("0.png", png)

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(201, headers={"content-type": "application/zip"}, content=payload.getvalue())
        ),
    )
    result = await provider.generate(ImageGenerationProviderRequest(prompt="zip"))
    assert result.image_bytes == png
    assert (result.width, result.height) == (3, 2)


@pytest.mark.parametrize("response_format", ["json", "zip"])
def test_novelai_accepted_response_decodes_raster_once(
    monkeypatch: pytest.MonkeyPatch,
    response_format: str,
) -> None:
    png = _sized_png(3, 2)
    if response_format == "json":
        payload = json.dumps(
            {"images": [{"image": base64.b64encode(png).decode("ascii")}]}
        ).encode("utf-8")
        content_type = "application/json"
    else:
        archive_payload = io.BytesIO()
        with zipfile.ZipFile(archive_payload, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("0.png", png)
        payload = archive_payload.getvalue()
        content_type = "application/zip"

    original_open = Image.open
    open_calls = 0

    def counting_open(*args: object, **kwargs: object) -> Image.Image:
        nonlocal open_calls
        open_calls += 1
        return original_open(*args, **kwargs)

    monkeypatch.setattr(Image, "open", counting_open)
    result = NovelAIImageProvider._parse_response(payload, content_type)

    assert (result.width, result.height) == (3, 2)
    assert open_calls == 1


@pytest.mark.asyncio
async def test_novelai_rejects_references_and_statuses_without_body_echo() -> None:
    sentinel = "provider-body-secret-should-not-escape"
    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(lambda request: httpx.Response(429, text=sentinel)),
    )
    with pytest.raises(ImageGenerationProviderError, match="rate limited") as raised:
        await provider.generate(ImageGenerationProviderRequest(prompt="rate"))
    assert sentinel not in str(raised.value)
    with pytest.raises(ImageGenerationProviderError, match="metered generation confirmation"):
        await provider.generate(
            ImageGenerationProviderRequest(
                prompt="reference",
                input_images=(
                    {
                        "asset_id": "ast_abcdefgh",
                        "checksum": "0" * 64,
                        "mime_type": "image/png",
                        "data": b"x",
                    },
                ),
            )
        )


@pytest.mark.asyncio
async def test_novelai_v45_precise_reference_wires_aligned_arrays_and_large_canvas_padding(
) -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(
            model_id="novelai-diffusion-v4.5-full",
            api_model_id="nai-diffusion-4-5-full",
        ),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="two references",
            input_images=(
                _image_input("ast_portrait01", _sized_png(1, 2)),
                _image_input("ast_square01", _sized_png(2, 2)),
                _image_input("ast_landscape01", _sized_png(2, 1)),
            ),
            metered=True,
        )
    )

    body = seen["body"]
    assert isinstance(body, dict)
    params = body["parameters"]
    assert len(params["director_reference_images"]) == 3
    assert [
        item["caption"]["base_caption"]
        for item in params["director_reference_descriptions"]
    ] == [
        "character&style",
        "character&style",
        "character&style",
    ]
    assert params["director_reference_information_extracted"] == [1.0, 1.0, 1.0]
    assert params["director_reference_strength_values"] == [1.0, 1.0, 1.0]
    assert params["director_reference_secondary_strength_values"] == [1.0, 1.0, 1.0]

    decoded = [
        Image.open(io.BytesIO(base64.b64decode(value)))
        for value in params["director_reference_images"]
    ]
    try:
        assert [image.size for image in decoded] == [(1024, 1536), (1472, 1472), (1536, 1024)]
        # The fitted 1x2 source leaves black side bars on the portrait canvas.
        assert decoded[0].getpixel((0, 0))[:3] == (0, 0, 0)
        assert decoded[0].getpixel((512, 0))[:3] == (255, 0, 0)
    finally:
        for image in decoded:
            image.close()


@pytest.mark.asyncio
async def test_novelai_precise_reference_cannot_mix_typed_edits() -> None:
    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    with pytest.raises(ImageGenerationProviderError, match="cannot be mixed"):
        await provider.generate(
            ImageGenerationProviderRequest(
                prompt="edit and reference",
                image_semantics={
                    "image_to_image": {"asset_id": "ast_abcdefgh"},
                },
                input_images=(_image_input(), _image_input("ast_ijklmnop")),
                metered=True,
            )
        )


@pytest.mark.asyncio
async def test_novelai_rejects_unknown_json_image_magic() -> None:
    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                201,
                headers={"content-type": "application/json"},
                json={"images": [{"image": base64.b64encode(b"not-an-image").decode("ascii")} ]},
            )
        ),
    )
    with pytest.raises(ImageGenerationProviderError, match="invalid image"):
        await provider.generate(ImageGenerationProviderRequest(prompt="invalid-json-image"))


@pytest.mark.asyncio
async def test_novelai_rejects_unknown_zip_image_magic() -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("0.png", b"not-an-image")
    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(201, headers={"content-type": "application/zip"}, content=payload.getvalue())
        ),
    )
    with pytest.raises(ImageGenerationProviderError, match="invalid image"):
        await provider.generate(ImageGenerationProviderRequest(prompt="invalid-zip-image"))


@pytest.mark.parametrize(
    "raised",
    [
        EOFError("synthetic truncated ZIP member"),
        zlib.error("synthetic deflate failure"),
    ],
    ids=["eof-error", "zlib-error"],
)
def test_novelai_zip_read_sanitizes_malformed_member_errors(
    monkeypatch: pytest.MonkeyPatch,
    raised: BaseException,
) -> None:
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("0.png", PNG_FIXTURE)

    def raising_read(
        _archive: zipfile.ZipFile,
        _member: object,
        _pwd: object = None,
    ) -> bytes:
        raise raised

    monkeypatch.setattr(zipfile.ZipFile, "read", raising_read)
    with pytest.raises(
        ImageGenerationProviderError,
        match=r"^novelai ZIP response has an invalid image$",
    ):
        NovelAIImageProvider._parse_zip_image(payload.getvalue())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "message"),
    [
        (401, "authentication failed"),
        (403, "authentication failed"),
        (429, "rate limited"),
        (500, "service unavailable"),
        (503, "service unavailable"),
    ],
)
async def test_novelai_sanitizes_provider_statuses(status: int, message: str) -> None:
    sentinel = "raw-status-secret-must-not-escape"
    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(lambda request: httpx.Response(status, text=sentinel)),
    )
    with pytest.raises(ImageGenerationProviderError, match=message) as raised:
        await provider.generate(ImageGenerationProviderRequest(prompt="status"))
    assert sentinel not in str(raised.value)


@pytest.mark.asyncio
async def test_novelai_sanitizes_timeout_and_malformed_response() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("network-secret-must-not-escape", request=request)

    timeout_provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(ImageGenerationProviderError, match="timed out") as timeout_error:
        await timeout_provider.generate(ImageGenerationProviderRequest(prompt="timeout"))
    assert "network-secret-must-not-escape" not in str(timeout_error.value)

    malformed_provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(201, headers={"content-type": "application/json"}, content=b"{malformed")
        ),
    )
    with pytest.raises(ImageGenerationProviderError, match="response is invalid"):
        await malformed_provider.generate(ImageGenerationProviderRequest(prompt="malformed"))


@pytest.mark.asyncio
async def test_novelai_v5_compiles_character_prompts_and_positions() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={
                "images": [
                    {"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}
                ]
            },
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )

    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="two friends in a café",
            negative_prompt="watermark",
            image_semantics={
                "characters": [
                    {
                        "prompt": "girl, red hair",
                        "negative_prompt": "blue hair",
                        "position": {"x": 0.25, "y": 0.55},
                    },
                    {
                        "prompt": "girl, blue hair",
                        "negative_prompt": "red hair",
                        "position": {"x": 0.75, "y": 0.55},
                    },
                ],
                "preserve_character_order": True,
                "vibes": [],
            },
        )
    )

    body = seen["body"]
    assert isinstance(body, dict)
    positive = body["parameters"]["v4_prompt"]
    negative = body["parameters"]["v4_negative_prompt"]
    assert positive["use_coords"] is True
    assert positive["use_order"] is True
    assert positive["caption"]["char_captions"] == [
        {
            "char_caption": "girl, red hair",
            "centers": [{"x": 0.25, "y": 0.55}],
        },
        {
            "char_caption": "girl, blue hair",
            "centers": [{"x": 0.75, "y": 0.55}],
        },
    ]
    assert negative["caption"]["char_captions"][0]["char_caption"] == "blue hair"


@pytest.mark.asyncio
async def test_novelai_v5_img2img_wires_source_strength_and_noise() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="redraw this",
            image_semantics={
                "characters": [],
                "image_to_image": {
                    "asset_id": "ast_abcdefgh",
                    "strength": 0.42,
                    "noise": 0.17,
                },
                "inpaint": None,
                "vibes": [],
            },
            input_images=(_image_input(),),
        )
    )
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["action"] == "img2img"
    assert body["model"] == NOVELAI_V5_FULL_API_MODEL_ID
    assert isinstance(body["parameters"]["image"], str) and body["parameters"]["image"]
    assert body["parameters"]["strength"] == 0.42
    assert body["parameters"]["noise"] == 0.17


@pytest.mark.asyncio
async def test_novelai_rejects_inpaint_strength_before_request() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("unexpected provider request")
    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456", transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenerationProviderError, match="inpaint strength is unsupported"):
        await provider.generate(ImageGenerationProviderRequest(
            prompt="repair the panel",
            image_semantics={"inpaint": {"asset_id": "ast_abcdefgh", "mask_asset_id": "ast_ijklmnop", "strength": 0.42}},
            input_images=(_image_input(), _image_input("ast_ijklmnop")),
        ))


@pytest.mark.asyncio
async def test_novelai_v5_full_inpaint_uses_native_profile_and_mask() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="repair the panel",
            image_semantics={
                "inpaint": {
                    "asset_id": "ast_abcdefgh",
                    "mask_asset_id": "ast_ijklmnop",
                    "add_original_image": False,
                },
            },
            input_images=(_image_input(), _image_input("ast_ijklmnop")),
        )
    )
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["action"] == "infill"
    assert body["model"] == "nai-diffusion-5-full-inpainting"
    assert isinstance(body["parameters"]["image"], str) and body["parameters"]["image"]
    assert isinstance(body["parameters"]["mask"], str) and body["parameters"]["mask"]
    assert body["parameters"]["add_original_image"] is False


@pytest.mark.asyncio
async def test_novelai_v5_curated_inpaint_uses_v45_curated_fallback() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_CURATED_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="curated inpaint",
            image_semantics={
                "inpaint": {
                    "asset_id": "ast_abcdefgh",
                    "mask_asset_id": "ast_ijklmnop",
                    "add_original_image": True,
                },
            },
            input_images=(_image_input(), _image_input("ast_ijklmnop")),
        )
    )
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["action"] == "infill"
    assert body["model"] == "nai-diffusion-4-5-curated-inpainting"
    # The fallback is a V4.5 wire profile; do not stamp V5-only params.
    assert "params_version" not in body["parameters"]
    assert body["parameters"]["add_original_image"] is True


@pytest.mark.asyncio
async def test_novelai_v5_rejects_vibe_transfer_before_network() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenerationProviderError, match="does not currently support Vibe Transfer"):
        await provider.generate(
            ImageGenerationProviderRequest(
                prompt="vibe",
                image_semantics={
                    "vibes": [{"asset_id": "ast_abcdefgh", "information_extracted": 0.8, "strength": 0.5}],
                },
                input_images=(_image_input(),),
            )
        )
    assert called is False


@pytest.mark.asyncio
async def test_novelai_v45_vibe_transfer_wires_parallel_arrays() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen.setdefault("urls", []).append(url)
        if url == NOVELAI_ENCODE_VIBE_URL:
            seen.setdefault("encode_bodies", []).append(json.loads(request.content))
            return httpx.Response(
                200,
                headers={"content-type": "application/binary"},
                content=b"encoded-vibe",
            )
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="vibe transfer",
            image_semantics={
                "vibes": [
                    {"asset_id": "ast_abcdefgh", "information_extracted": 0.8, "strength": 0.35},
                    {"asset_id": "ast_ijklmnop", "information_extracted": 0.6, "strength": 0.55},
                ],
            },
            input_images=(_image_input(), _image_input("ast_ijklmnop")),
        )
    )
    body = seen["body"]
    assert isinstance(body, dict)
    params = body["parameters"]
    assert len(params["reference_image_multiple"]) == 2
    assert params["reference_image_multiple"] == [
        base64.b64encode(b"encoded-vibe").decode("ascii"),
        base64.b64encode(b"encoded-vibe").decode("ascii"),
    ]
    assert params["reference_information_extracted_multiple"] == [0.8, 0.6]
    assert params["reference_strength_multiple"] == [0.35, 0.55]
    assert seen["urls"] == [NOVELAI_ENCODE_VIBE_URL, NOVELAI_ENCODE_VIBE_URL, NOVELAI_IMAGE_URL]
    encode_bodies = seen["encode_bodies"]
    assert isinstance(encode_bodies, list)
    assert [item["model"] for item in encode_bodies] == ["nai-diffusion-4-5-full", "nai-diffusion-4-5-full"]
    assert [item["information_extracted"] for item in encode_bodies] == [0.8, 0.6]


@pytest.mark.asyncio
async def test_novelai_scalar_sampling_controls_and_smea_wire() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="settings",
            generation_settings={
                "sampler": "k_dpmpp_2m",
                "cfg_rescale": 0.42,
                "decrisper": True,
                "smea": "SMEA+DYN",
            },
        )
    )
    body = seen["body"]
    assert isinstance(body, dict)
    params = body["parameters"]
    assert params["sampler"] == "k_dpmpp_2m"
    assert params["cfg_rescale"] == 0.42
    assert params["dynamic_thresholding"] is True
    assert params["sm"] is True
    assert params["sm_dyn"] is True


@pytest.mark.asyncio
async def test_novelai_rejects_ddim_with_smea() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenerationProviderError, match="DDIM does not support SMEA"):
        await provider.generate(
            ImageGenerationProviderRequest(
                prompt="bad settings",
                generation_settings={"sampler": "ddim", "smea": "SMEA"},
            )
        )
    assert called is False


@pytest.mark.asyncio
async def test_novelai_v5_rejects_client_noise_schedule_override() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return httpx.Response(500)

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(ImageGenerationProviderError, match="noise_schedule is server-owned"):
        await provider.generate(
            ImageGenerationProviderRequest(
                prompt="server owned schedule",
                generation_settings={"noise_schedule": "exponential"},
            )
        )
    assert called is False


@pytest.mark.asyncio
async def test_novelai_rejects_semantic_asset_mismatch() -> None:
    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id=NOVELAI_V5_FULL_API_MODEL_ID),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(lambda request: httpx.Response(500)),
    )
    with pytest.raises(ImageGenerationProviderError, match="do not match the semantic request"):
        await provider.generate(
            ImageGenerationProviderRequest(
                prompt="mismatch",
                image_semantics={"image_to_image": {"asset_id": "ast_abcdefgh"}},
                input_images=(_image_input("ast_ijklmnop"),),
            )
        )


def test_novelai_reads_canonical_environment_token(monkeypatch) -> None:
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-env-token-123456")
    provider = NovelAIImageProvider.from_env()
    assert provider.configured is True
    assert asyncio.run(provider._resolve_token()) == "pst-env-token-123456"
    monkeypatch.delenv("NOVELAI_PERSISTENT_API_TOKEN")
    assert provider.configured is False


@pytest.mark.asyncio
async def test_novelai_story_sequence_mock_acceptance_and_output_version(tmp_path) -> None:
    """既存Sequence/ImageGeneration共通入口から選択されたNovelAI adapterへ
    model-aware正prompt/settingsが到達し、mockレスポンス画像を既存Run/OutputVersion契約へ返す。
    """
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.image_provider import ImageProviderRegistry
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.storage import CasStorage
    from generation_studio.storyboard_automation_media import build_generation_request, describe_selection
    from apps.worker.runner import StudioWorker, WorkerConfig

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)

    # 1. 外部API受入状態の表示検証: NovelAI は未契約でも "unverified" と別表示
    selection_dict = {
        "image_model_selection_id": "ims_novelai_v45_001",
        "family_id": "novelai_diffusion",
        "transport": "remote_api",
        "provider_family": "novelai",
        "available": True,
        "issues": [],
    }
    described = describe_selection(selection_dict)
    assert described["available"] is True
    assert described["external_api_acceptance"] == "unverified"

    # 2. 共通入口からの生成リクエスト生成 (4素材からの正promptとsettings)
    common_request = build_generation_request(
        selection_id="ims_novelai_v45_001",
        prompt="beautiful port town, traveler wandering, blue sky",
        negative_prompt="low quality, bad anatomy",
        idempotency_key="novelai-acceptance-01",
        seed=12345,
        generation_settings={
            "width": 1024,
            "height": 1024,
            "steps": 28,
            "scale": 5.0,
            "sampler": "k_euler_ancestral",
            "quality_toggle": True,
        },
    )
    assert common_request["image_model_selection_id"] == "ims_novelai_v45_001"
    assert common_request["seed"] == 12345

    # 3. HTTP Mock Transport と NovelAIImageProvider
    seen_requests: list[dict[str, Any]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        headers = dict(request.headers)
        seen_requests.append({"body": body, "headers": headers, "url": str(request.url)})
        image_b64 = base64.b64encode(PNG_FIXTURE).decode("ascii")
        return httpx.Response(200, json={"images": [{"image": image_b64}]})

    mock_transport = httpx.MockTransport(mock_handler)
    fake_token = "pst-mock-novelai-token-123456"
    provider_v45 = NovelAIImageProvider(
        NovelAIImageConfig(
            model_id=NOVELAI_MODEL_ID,
            api_model_id=NOVELAI_DEFAULT_API_MODEL_ID,
        ),
        token_resolver=lambda: fake_token,
        transport=mock_transport,
    )
    assert provider_v45.configured is True
    assert provider_v45.provider_id == "novelai"
    assert provider_v45.model_id == NOVELAI_MODEL_ID
    assert provider_v45.api_model_id == NOVELAI_DEFAULT_API_MODEL_ID

    registry = ImageProviderRegistry([provider_v45])

    # 4. Run のキューイング (共通契約)
    created = await queue.create_run(
        scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": "novelai",
            "model_id": NOVELAI_MODEL_ID,
            "novelai_api_model_id": NOVELAI_DEFAULT_API_MODEL_ID,
            "prompt": common_request["prompt"],
            "negative_prompt": common_request["negative_prompt"],
            "seed": common_request["seed"],
            "input_asset_ids": [],
            "generation_settings": common_request["generation_settings"],
            "image_selection": {
                "image_model_selection_id": "ims_novelai_v45_001",
                "engine_id": "ien_novelai_0001",
                "family_id": "ifm_novelai_0001",
                "model_id": "imd_novelai_v45_001",
                "max_input_assets": 0,
                "max_reference_assets": 0,
                "settings": common_request["generation_settings"],
            },
            "width": 1024,
            "height": 1024,
            "accept_metered_generation": False,
        },
        idempotency_key=common_request["idempotency_key"],
        enqueue=True,
    )
    run_id = created.run.run_id if hasattr(created, "run") else created.run_id

    # 5. Worker の実行
    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-novelai-acceptance"),
        image_provider=provider_v45,
        image_provider_registry=registry,
    )
    executed_run_id = await worker.run_once()
    assert executed_run_id == run_id

    # 6. mock 送信ペイロードの検証 (model-aware 正prompt/settings の到達確認)
    assert len(seen_requests) == 1
    sent = seen_requests[0]
    assert sent["url"] == NOVELAI_IMAGE_URL
    assert sent["headers"]["authorization"] == f"Bearer {fake_token}"
    assert sent["body"]["model"] == NOVELAI_DEFAULT_API_MODEL_ID
    assert sent["body"]["input"] == "beautiful port town, traveler wandering, blue sky"
    params = sent["body"]["parameters"]
    assert params["width"] == 1024
    assert params["height"] == 1024
    assert params["steps"] == 28
    assert params["scale"] == 5.0
    assert params["sampler"] == "k_euler_ancestral"
    assert params["qualityToggle"] is True
    assert params["seed"] == 12345

    # 7. Run / OutputVersion 契約の検証
    completed_run = await queue.get_run(scope, run_id)
    assert completed_run.status.value == "succeeded"
    assert completed_run.output_version_id is not None
    assert len(completed_run.output_asset_ids) == 1

    # OutputVersion と CAS 画像の検証
    output_version = queue._output_versions[completed_run.output_version_id]
    assert output_version.asset_id == completed_run.output_asset_ids[0]
    asset = await queue.resolve_asset_metadata(scope, output_version.asset_id)
    assert asset.mime_type == "image/png"
    assert asset.checksum == output_version.checksum
    with storage.open(asset.storage_key) as f:
        stored_bytes = f.read()
    assert stored_bytes.startswith(b"\x89PNG")


@pytest.mark.asyncio
async def test_novelai_v5_full_mock_acceptance_with_model_aware_settings(tmp_path) -> None:
    """NovelAI V5 Full profile が選択された場合に V5 固有の settings が到達し OutputVersion が返る。"""
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.image_provider import ImageProviderRegistry
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.storage import CasStorage
    from apps.worker.runner import StudioWorker, WorkerConfig

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)

    seen_requests: list[dict[str, Any]] = []

    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.read().decode("utf-8"))
        seen_requests.append(body)
        image_b64 = base64.b64encode(PNG_FIXTURE).decode("ascii")
        return httpx.Response(200, json={"images": [{"image": image_b64}]})

    mock_transport = httpx.MockTransport(mock_handler)
    fake_token = "pst-mock-v5-token-987654"
    provider_v5 = NovelAIImageProvider(
        NovelAIImageConfig(
            model_id=NOVELAI_V5_FULL_MODEL_ID,
            api_model_id=NOVELAI_V5_FULL_API_MODEL_ID,
        ),
        token_resolver=lambda: fake_token,
        transport=mock_transport,
    )
    registry = ImageProviderRegistry([provider_v5])

    v5_settings = {
        "width": 832,
        "height": 1216,
        "steps": 23,
        "scale": 7.0,
        "sampler": "k_euler_ancestral",
    }
    created = await queue.create_run(
        scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": "novelai",
            "model_id": NOVELAI_V5_FULL_MODEL_ID,
            "novelai_api_model_id": NOVELAI_V5_FULL_API_MODEL_ID,
            "prompt": "manga panel, heroine standing, dramatic lighting",
            "negative_prompt": "blurry",
            "seed": 99999,
            "input_asset_ids": [],
            "generation_settings": v5_settings,
            "image_selection": {
                "image_model_selection_id": "ims_novelai_v5_001",
                "engine_id": "ien_novelai_0001",
                "family_id": "ifm_novelai_0001",
                "model_id": "imd_novelai_v5_001",
                "max_input_assets": 0,
                "max_reference_assets": 0,
                "settings": v5_settings,
            },
            "width": 832,
            "height": 1216,
            "accept_metered_generation": False,
        },
        idempotency_key="novelai-v5-acceptance-01",
        enqueue=True,
    )
    run_id = created.run.run_id if hasattr(created, "run") else created.run_id

    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-novelai-v5"),
        image_provider=provider_v5,
        image_provider_registry=registry,
    )
    executed_id = await worker.run_once()
    assert executed_id == run_id

    assert len(seen_requests) == 1
    v5_body = seen_requests[0]
    assert v5_body["model"] == NOVELAI_V5_FULL_API_MODEL_ID
    assert v5_body["input"] == "manga panel, heroine standing, dramatic lighting"
    params = v5_body["parameters"]
    assert params["width"] == 832
    assert params["height"] == 1216
    assert params["steps"] == 23
    assert params["scale"] == 7.0
    assert params["params_version"] == 4
    assert params["sampler"] == "k_euler_ancestral"
    assert params["noise_schedule"] == "karras"

    done_run = await queue.get_run(scope, run_id)
    assert done_run.status.value == "succeeded"
    assert done_run.output_version_id is not None
    assert len(done_run.output_asset_ids) == 1


@pytest.mark.asyncio
async def test_novelai_unconfigured_token_fails_closed_without_fake_success(tmp_path, monkeypatch) -> None:
    """未設定（token なし）時は available/成功と偽表示されず、Run は失敗（quarantined/failed）となる。"""
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.image_provider import ImageProviderRegistry
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.storage import CasStorage
    from apps.worker.runner import StudioWorker, WorkerConfig

    monkeypatch.delenv("NOVELAI_PERSISTENT_API_TOKEN", raising=False)

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path)

    provider_unconfigured = NovelAIImageProvider(
        NovelAIImageConfig(
            model_id=NOVELAI_MODEL_ID,
            api_model_id=NOVELAI_DEFAULT_API_MODEL_ID,
        ),
        token_resolver=None,
        transport=httpx.MockTransport(lambda req: httpx.Response(200)),
    )
    assert provider_unconfigured.configured is False

    registry = ImageProviderRegistry([provider_unconfigured])
    created = await queue.create_run(
        scope,
        {
            "purpose": "image_generation",
            "output_kind": "image",
            "executor_kind": "remote_image",
            "provider_id": "novelai",
            "model_id": NOVELAI_MODEL_ID,
            "novelai_api_model_id": NOVELAI_DEFAULT_API_MODEL_ID,
            "prompt": "test prompt",
            "generation_settings": {},
            "image_selection": {
                "image_model_selection_id": "ims_novelai_v45_001",
                "engine_id": "ien_novelai_0001",
                "family_id": "ifm_novelai_0001",
                "model_id": "imd_novelai_v45_001",
                "max_input_assets": 0,
                "max_reference_assets": 0,
                "settings": {},
            },
            "width": 1024,
            "height": 1024,
            "accept_metered_generation": False,
        },
        idempotency_key="novelai-unconfigured-01",
        enqueue=True,
    )
    run_id = created.run.run_id if hasattr(created, "run") else created.run_id

    worker = StudioWorker(
        queue,
        FakeComfyAdapter(),
        storage,
        worker_scope,
        WorkerConfig("worker-unconfigured"),
        image_provider=provider_unconfigured,
        image_provider_registry=registry,
    )
    executed_id = await worker.run_once()
    assert executed_id == run_id

    run = await queue.get_run(scope, run_id)
    assert run.status.value in {"failed", "quarantined"}
    assert run.output_version_id is None
    assert len(run.output_asset_ids) == 0


@pytest.mark.asyncio
async def test_novelai_error_and_timeout_fails_run_without_empty_success_image(tmp_path) -> None:
    """プロバイダーエラーや timeout 時に成功空画像を作らず failed/quarantined となる。"""
    from generation_studio.comfy import FakeComfyAdapter
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.image_provider import ImageProviderRegistry
    from generation_studio.queue import InMemoryRunQueue
    from generation_studio.storage import CasStorage
    from apps.worker.runner import StudioWorker, WorkerConfig

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})

    for error_status in (500, "timeout"):
        queue = InMemoryRunQueue()
        storage = CasStorage(tmp_path / f"cas_{error_status}")

        def mock_error_handler(request: httpx.Request) -> httpx.Response:
            if error_status == "timeout":
                raise httpx.ReadTimeout("simulated timeout")
            return httpx.Response(500, json={"message": "server error"})

        provider = NovelAIImageProvider(
            NovelAIImageConfig(
                model_id=NOVELAI_MODEL_ID,
                api_model_id=NOVELAI_DEFAULT_API_MODEL_ID,
            ),
            token_resolver=lambda: "pst-fake-token-123456",
            transport=httpx.MockTransport(mock_error_handler),
        )
        registry = ImageProviderRegistry([provider])

        created = await queue.create_run(
            scope,
            {
                "purpose": "image_generation",
                "output_kind": "image",
                "executor_kind": "remote_image",
                "provider_id": "novelai",
                "model_id": NOVELAI_MODEL_ID,
                "novelai_api_model_id": NOVELAI_DEFAULT_API_MODEL_ID,
                "prompt": "test error prompt",
                "generation_settings": {},
                "image_selection": {
                    "image_model_selection_id": "ims_novelai_v45_001",
                    "engine_id": "ien_novelai_0001",
                    "family_id": "ifm_novelai_0001",
                    "model_id": "imd_novelai_v45_001",
                    "max_input_assets": 0,
                    "max_reference_assets": 0,
                    "settings": {},
                },
                "width": 1024,
                "height": 1024,
                "accept_metered_generation": False,
            },
            idempotency_key=f"novelai-err-{error_status}",
            enqueue=True,
        )
        run_id = created.run.run_id if hasattr(created, "run") else created.run_id

        worker = StudioWorker(
            queue,
            FakeComfyAdapter(),
            storage,
            worker_scope,
            WorkerConfig(f"worker-error-{error_status}"),
            image_provider=provider,
            image_provider_registry=registry,
        )
        executed_id = await worker.run_once()
        assert executed_id == run_id

        run = await queue.get_run(scope, run_id)
        assert run.status.value in {"failed", "quarantined"}
        assert run.output_version_id is None
        assert len(run.output_asset_ids) == 0

@pytest.mark.asyncio
async def test_novelai_typed_precise_reference_wire_order_and_defaults() -> None:
    seen = {}
    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(201, headers={"content-type": "application/json"}, json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]})
    provider = NovelAIImageProvider(NovelAIImageConfig(model_id="novelai-diffusion-v4.5-full", api_model_id="nai-diffusion-4-5-full"), lambda: "pst-test-token-123456", transport=httpx.MockTransport(handler))
    await provider.generate(ImageGenerationProviderRequest(prompt="typed", metered=True, input_images=(_image_input("ast_portrait01"), _image_input("ast_square01")), image_semantics={"precise_references": [{"asset_id": "ast_square01", "mode": "style", "strength": 0.25, "fidelity": 0.75}, {"asset_id": "ast_portrait01"}]}))
    params = seen["parameters"]
    assert [item["caption"]["base_caption"] for item in params["director_reference_descriptions"]] == ["style", "character&style"]
    assert params["director_reference_strength_values"] == [0.25, 1.0]
    assert params["director_reference_secondary_strength_values"] == [0.75, 1.0]
    assert params["director_reference_information_extracted"] == [1.0, 1.0]


def test_novelai_typed_precise_reference_validation() -> None:
    from generation_studio.image_semantics import ImageGenerationSemantics
    from pydantic import ValidationError
    refs = [{"asset_id": f"ast_reference{i}"} for i in range(19)]
    with pytest.raises(ValidationError):
        ImageGenerationSemantics(precise_references=refs)
    for other in ({"vibes": [{"asset_id": "ast_other123"}]}, {"image_to_image": {"asset_id": "ast_other123"}}, {"inpaint": {"asset_id": "ast_other123", "mask_asset_id": "ast_mask1234"}}):
        with pytest.raises(ValidationError, match="cannot be mixed"):
            ImageGenerationSemantics.model_validate({"precise_references": refs[:1], **other})


@pytest.mark.asyncio
@pytest.mark.parametrize("model", [NOVELAI_V5_FULL_API_MODEL_ID, NOVELAI_V5_CURATED_API_MODEL_ID])
async def test_novelai_v5_precise_reference_wire_modes_buckets_and_strength(model) -> None:
    seen = {}
    def handler(request):
        seen.update(json.loads(request.content))
        return httpx.Response(201, headers={"content-type": "application/json"}, json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]})
    provider = NovelAIImageProvider(NovelAIImageConfig(api_model_id=model), lambda: "pst-test-token-123456", transport=httpx.MockTransport(handler))
    refs = [
        {"mode": "character", "prefer_same_outfit": True},
        {"mode": "character", "prefer_same_outfit": False},
        {"mode": "character_and_style", "prefer_same_outfit": True},
        {"mode": "character_and_style", "prefer_same_outfit": False},
        {"mode": "style"},
        {"mode": "costume"},
    ]
    refs = [dict(ref, asset_id=f"ast_reference{i}", strength=2.5) for i, ref in enumerate(refs)]
    inputs = tuple(_image_input(ref["asset_id"], _sized_png(100, 150)) for ref in refs)
    with pytest.raises(ImageGenerationProviderError, match="metered"):
        await provider.generate(ImageGenerationProviderRequest(prompt="test", input_images=inputs, image_semantics={"precise_references": refs}))
    assert not seen
    await provider.generate(ImageGenerationProviderRequest(prompt="test", metered=True, input_images=inputs, image_semantics={"precise_references": refs}))
    assert seen["model"] == model
    params = seen["parameters"]
    assert [item["caption"]["base_caption"] for item in params["director_reference_descriptions"]] == ["character_mainoutfit", "character", "character&style", "character&style_anyoutfit", "style", "costume"]
    assert all(item["legacy_uc"] is False for item in params["director_reference_descriptions"])
    assert params["director_reference_strength_values"] == [2.5] * len(refs)
    assert params["director_reference_secondary_strength_values"] == [0.0] * len(refs)
    assert params["director_reference_information_extracted"] == [1.0] * len(refs)
    with Image.open(io.BytesIO(base64.b64decode(params["director_reference_images"][0]))) as img:
        assert img.size == (832, 1216)
        assert img.getpixel((0, 0)) == (255, 0, 0, 255)


@pytest.mark.asyncio
async def test_novelai_v45_rejects_v5_reference_controls_and_four_refs() -> None:
    provider = NovelAIImageProvider(NovelAIImageConfig(api_model_id=NOVELAI_DEFAULT_API_MODEL_ID), lambda: "pst-test-token-123456", transport=httpx.MockTransport(lambda _: pytest.fail("unexpected network call")))
    for ref in ({"mode": "costume"}, {"strength": 2}, {"prefer_same_outfit": True}):
        with pytest.raises(ImageGenerationProviderError, match="V4.5"):
            await provider.generate(ImageGenerationProviderRequest(prompt="test", metered=True, input_images=(_image_input(),), image_semantics={"precise_references": [dict(ref, asset_id="ast_abcdefgh")]}))
    with pytest.raises(ImageGenerationProviderError, match="up to 3 images"):
        await provider.generate(ImageGenerationProviderRequest(prompt="test", metered=True, input_images=tuple(_image_input(f"ast_reference{i}") for i in range(4))))
