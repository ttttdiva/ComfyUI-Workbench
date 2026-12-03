from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import logging
from email import policy
from email.parser import BytesParser
from typing import Any

import httpx
import pytest
from PIL import Image

from generation_studio.image_provider import (
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    ImageInput,
)
from generation_studio.image_semantics import ImageGenerationSemantics, ImageInpaintSpec
from generation_studio.native_image_providers import (
    _RESPONSE_CAP,
    GeminiImageProvider,
    OpenAIImageProvider,
)


def _png(size: tuple[int, int] = (1024, 1024), color: tuple[int, int, int, int] = (32, 64, 96, 255)) -> bytes:
    output = io.BytesIO()
    Image.new("RGBA", size, color).save(output, format="PNG")
    return output.getvalue()


def _input(asset_id: str, data: bytes | None = None) -> ImageInput:
    value = _png((2, 2)) if data is None else data
    return ImageInput(
        asset_id=asset_id,
        checksum=hashlib.sha256(value).hexdigest(),
        mime_type="image/png",
        data=value,
    )


def _request(
    *images: ImageInput,
    semantics: ImageGenerationSemantics | None = None,
    aspect_ratio: str | None = None,
    settings: dict[str, str | int | float | bool] | None = None,
) -> ImageGenerationProviderRequest:
    return ImageGenerationProviderRequest(
        prompt="a quiet test image",
        input_images=images,
        image_semantics=semantics or ImageGenerationSemantics(),
        aspect_ratio=aspect_ratio,
        generation_settings=settings or {},
        metered=True,
    )


def _json_response(payload: dict[str, Any], *, status_code: int = 200) -> httpx.Response:
    return httpx.Response(
        status_code,
        headers={"content-type": "application/json"},
        content=json.dumps(payload).encode("utf-8"),
    )


def _openai_payload(image: bytes | None = None, *, count: int = 1, refusal: str | None = None) -> dict[str, Any]:
    data = []
    for _ in range(count):
        item: dict[str, Any] = {"b64_json": base64.b64encode(image or _png()).decode("ascii")}
        if refusal is not None:
            item["refusal"] = refusal
        data.append(item)
    return {"data": data, "size": "1024x1024", "output_format": "png"}


def _gemini_payload(
    image: bytes | None = None,
    *,
    status: str = "completed",
    contents: list[dict[str, Any]] | None = None,
    steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if steps is None:
        parts = contents or [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(image or _png()).decode("ascii")}]
        steps = [{"type": "model_output", "content": parts}]
    return {"status": status, "steps": steps}


def _client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        trust_env=False,
        follow_redirects=False,
    )


@pytest.mark.asyncio
async def test_openai_text_generation_uses_gpt_image_2_json_contract() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        seen["body"] = json.loads(request.content)
        return _json_response(_openai_payload())

    client = _client(handler)
    try:
        provider = OpenAIImageProvider(lambda: "openai-test-secret", client=client)
        result = await provider.generate(_request())
    finally:
        await client.aclose()

    request = seen["request"]
    body = seen["body"]
    assert str(request.url) == "https://api.openai.com/v1/images/generations"
    assert request.headers["authorization"] == "Bearer openai-test-secret"
    assert body == {
        "model": "gpt-image-2",
        "prompt": "a quiet test image",
        "size": "1024x1024",
        "quality": "medium",
        "output_format": "png",
        "n": 1,
    }
    assert "input_fidelity" not in body
    assert "response_format" not in body
    assert result.mime_type == "image/png"
    assert result.width == result.height == 1024
    assert result.image_bytes.startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.asyncio
async def test_native_provider_rejects_inpaint_strength_before_request() -> None:
    source, mask = _input("ast_source_1"), _input("ast_masked_1")
    semantics = ImageGenerationSemantics(inpaint=ImageInpaintSpec(asset_id=source.asset_id, mask_asset_id=mask.asset_id, strength=0.42))
    handler = lambda request: pytest.fail("unexpected provider request")
    client = _client(handler)
    try:
        with pytest.raises(ImageGenerationProviderError, match="inpaint_strength_unsupported"):
            await OpenAIImageProvider(lambda: "test-token", client=client).generate(_request(source, mask, semantics=semantics))
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_openai_edit_uses_image_array_and_excludes_mask_from_sources() -> None:
    source = _input("ast_source_1")
    mask_data = _png((2, 2), (255, 255, 255, 255))
    mask = _input("ast_masked_1", mask_data)
    semantics = ImageGenerationSemantics(
        inpaint=ImageInpaintSpec(asset_id=source.asset_id, mask_asset_id=mask.asset_id),
    )
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return _json_response(_openai_payload())

    client = _client(handler)
    try:
        provider = OpenAIImageProvider(lambda: "openai-test-secret", client=client)
        result = await provider.generate(_request(source, mask, semantics=semantics))
    finally:
        await client.aclose()

    request = seen["request"]
    assert str(request.url) == "https://api.openai.com/v1/images/edits"
    content_type = request.headers["content-type"]
    message = BytesParser(policy=policy.default).parsebytes(
        b"Content-Type: " + content_type.encode("ascii") + b"\r\nMIME-Version: 1.0\r\n\r\n" + request.content
    )
    parts = list(message.iter_attachments())
    image_parts = [part for part in parts if part.get_param("name", header="content-disposition") == "image[]"]
    mask_parts = [part for part in parts if part.get_filename() == "mask.png"]
    assert len(image_parts) == 1
    assert len(mask_parts) == 1
    mask_part = mask_parts[0].get_payload(decode=True)
    assert isinstance(mask_part, bytes)
    with Image.open(io.BytesIO(mask_part)) as encoded_mask:
        assert encoded_mask.mode == "RGBA"
        assert encoded_mask.getchannel("A").getextrema() == (0, 0)
    assert result.mime_type == "image/png"


@pytest.mark.asyncio
async def test_gemini_request_uses_stable_interactions_contract_and_model_output() -> None:
    source = _input("ast_reference_1")
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        seen["body"] = json.loads(request.content)
        return _json_response(_gemini_payload())

    client = _client(handler)
    try:
        provider = GeminiImageProvider(lambda: "gemini-test-secret", client=client)
        result = await provider.generate(_request(source))
    finally:
        await client.aclose()

    request = seen["request"]
    body = seen["body"]
    assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/interactions"
    assert request.headers["x-goog-api-key"] == "gemini-test-secret"
    assert body["model"] == "gemini-3.1-flash-image"
    assert body["store"] is False
    assert body["response_format"] == {
        "type": "image",
        "mime_type": "image/png",
        "aspect_ratio": "1:1",
        "image_size": "1K",
    }
    assert [part["type"] for part in body["input"]] == ["image", "text"]
    assert body["input"][-1] == {"type": "text", "text": "a quiet test image"}
    assert result.width == result.height == 1024


@pytest.mark.asyncio
async def test_native_provider_does_not_retry_a_paid_request() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(503, headers={"content-type": "application/json"}, content=b"service unavailable")

    client = _client(handler)
    try:
        provider = OpenAIImageProvider(lambda: "openai-test-secret", client=client)
        with pytest.raises(ImageGenerationProviderError, match="provider_http_rejected"):
            await provider.generate(_request())
    finally:
        await client.aclose()
    assert calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_openai_payload(count=2), id="multiple"),
        pytest.param(_openai_payload(refusal="blocked"), id="refusal"),
        pytest.param({"data": [{"text": "not an image"}]}, id="text-only"),
    ],
)
async def test_openai_rejects_non_single_image_results(payload: dict[str, Any]) -> None:
    client = _client(lambda request: _json_response(payload))
    try:
        provider = OpenAIImageProvider(lambda: "openai-test-secret", client=client)
        with pytest.raises(ImageGenerationProviderError):
            await provider.generate(_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_gemini_payload(status="in_progress"), id="nonterminal"),
        pytest.param(_gemini_payload(steps=[{"type": "model_output", "content": [{"type": "text", "text": "no image"}]}]), id="text-only"),
        pytest.param(_gemini_payload(steps=[{"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "data": base64.b64encode(_png()).decode("ascii")}, {"type": "image", "mime_type": "image/png", "data": base64.b64encode(_png()).decode("ascii")}]}]), id="multiple"),
        pytest.param(_gemini_payload(steps=[{"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "thought": True, "data": base64.b64encode(_png()).decode("ascii")}]}]), id="thought-image"),
        pytest.param(_gemini_payload(steps=[{"type": "model_output", "content": [{"type": "image", "mime_type": "image/png", "refusal": "blocked", "data": base64.b64encode(_png()).decode("ascii")}]}]), id="refusal"),
    ],
)
async def test_gemini_rejects_nonterminal_or_non_single_model_output(payload: dict[str, Any]) -> None:
    client = _client(lambda request: _json_response(payload))
    try:
        provider = GeminiImageProvider(lambda: "gemini-test-secret", client=client)
        with pytest.raises(ImageGenerationProviderError):
            await provider.generate(_request())
    finally:
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "response",
    [
        pytest.param(httpx.Response(302, headers={"location": "https://secret.example/redirect"}, content=b"secret-key"), id="redirect"),
        pytest.param(httpx.Response(200, headers={"content-type": "application/json", "content-length": str(_RESPONSE_CAP + 1)}, content=b"{}"), id="oversize"),
        pytest.param(httpx.Response(200, headers={"content-type": "application/json"}, content=b"{malformed"), id="malformed-json"),
        pytest.param(_json_response({"data": [{"b64_json": base64.b64encode(b"not-png").decode("ascii")}]}), id="invalid-png"),
    ],
)
async def test_openai_failures_are_sanitized_and_do_not_expose_raw_provider_data(
    response: httpx.Response,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "raw-provider-secret-123456"

    def handler(request: httpx.Request) -> httpx.Response:
        del request
        return response

    client = _client(handler)
    try:
        provider = OpenAIImageProvider(lambda: secret, client=client)
        with caplog.at_level(logging.DEBUG), pytest.raises(ImageGenerationProviderError) as caught:
            await provider.generate(_request())
    finally:
        await client.aclose()
    assert secret not in str(caught.value)
    assert secret not in repr(caught.value)
    assert secret not in repr(provider)
    assert secret not in caplog.text


@pytest.mark.asyncio
async def test_checksum_mismatch_is_rejected_before_http_or_credential_resolution() -> None:
    called = False

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal called
        called = True
        return _json_response(_openai_payload())

    source = _input("ast_bad_checksum")
    source = source.model_copy(update={"checksum": "a" * 64})
    client = _client(handler)
    try:
        provider = OpenAIImageProvider(lambda: "secret-provider-token")
        with pytest.raises(ImageGenerationProviderError, match="input_checksum_mismatch"):
            await provider.generate(_request(source))
    finally:
        await client.aclose()
    assert called is False


class _BlockingStream(httpx.AsyncByteStream):
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.closed = asyncio.Event()
        self.release = asyncio.Event()

    async def __aiter__(self):
        self.started.set()
        await self.release.wait()
        yield b"{}"

    async def aclose(self) -> None:
        self.closed.set()


class _BlockingTransport(httpx.AsyncBaseTransport):
    def __init__(self, stream: _BlockingStream) -> None:
        self.stream = stream
        self.requests = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.requests += 1
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            stream=self.stream,
            request=request,
        )


@pytest.mark.asyncio
async def test_cancelled_generate_closes_stream_and_cancel_is_targeted() -> None:
    stream = _BlockingStream()
    transport = _BlockingTransport(stream)
    client = httpx.AsyncClient(transport=transport, trust_env=False, follow_redirects=False)
    try:
        provider = OpenAIImageProvider(lambda: "openai-test-secret", client=client)
        task = asyncio.create_task(provider.generate(_request()))
        await asyncio.wait_for(stream.started.wait(), timeout=2)
        await provider.cancel("generation-123")
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.wait_for(stream.closed.wait(), timeout=2)
    finally:
        await client.aclose()
    assert transport.requests == 1
