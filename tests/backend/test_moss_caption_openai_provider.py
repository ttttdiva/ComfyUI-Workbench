"""OpenAI-compatible multimodal adapter contract using an injected mock transport only."""

from __future__ import annotations

import base64
import io
import json
import struct
import zlib

import httpx
import pytest
from PIL import Image

from generation_studio.moss_caption import (
    MossCaptionError,
    MossCaptionProfile,
    OpenAICompatibleMossCaptionProvider,
    parse_moss_caption_response,
)
from packages.openai_compatible import OpenAICompatibleClient, OpenAICompatibleConfig


def _profile() -> MossCaptionProfile:
    return MossCaptionProfile(
        profile_id="fixture-verified-profile",
        label="Fixture verified profile",
        model_id="fixture-pinned-model-id",
        model_revision="fixture-pinned-model-revision",
        artifact_sha256="a" * 64,
        projector_sha256="b" * 64,
        runtime_id="fixture-runtime",
        license_evidence="fixture-license-reviewed",
        smoke_test_evidence="fixture-smoke-reviewed",
        image_input=True,
    )


def _png(width: int, height: int) -> bytes:
    image = Image.new("RGB", (width, height), (25, 60, 90))
    target = io.BytesIO()
    image.save(target, format="PNG")
    return target.getvalue()


def _png_header_only(width: int, height: int) -> bytes:
    signature = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    def chunk(chunk_type: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", zlib.crc32(chunk_type + data))

    # A minimal but structurally valid PNG lets Pillow inspect dimensions;
    # the adapter must reject it before trying to decode the intentionally
    # incomplete pixel stream.
    return signature + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\x00")) + chunk(b"IEND", b"")


@pytest.mark.asyncio
async def test_adapter_sends_pinned_model_data_url_and_strict_triplet_schema_via_mock_transport():
    seen: dict[str, object] = {}
    response_content = json.dumps(
        {
            "long": "Detailed fixture caption\nwith OCR preserved.",
            "medium": "Fixture image with Japanese text 日本語",
            "short": "fixture, text",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        # MockTransport handles the only request path in this test.  No socket
        # or live provider endpoint is involved.
        seen["url"] = str(request.url)
        body = json.loads(request.content)
        seen["body"] = body
        return httpx.Response(
            200,
            json={
                "id": "mock-response",
                "model": "fixture-pinned-model-id",
                "choices": [{"message": {"role": "assistant", "content": response_content}}],
            },
            request=request,
        )

    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url="http://127.0.0.1:9000/v1",
            allowed_hosts=["127.0.0.1"],
            allow_loopback_http=True,
            max_attempts=1,
        ),
        transport=httpx.MockTransport(handler),
    )
    provider = OpenAICompatibleMossCaptionProvider(client, _profile())
    raw = await provider.caption(
        _png(1600, 800),
        "image/png",
        prompt="fixture prompt revision",
        model_revision="fixture-pinned-model-revision",
    )
    captions = parse_moss_caption_response(raw)

    self_body = seen["body"]
    assert isinstance(self_body, dict)
    assert self_body["model"] == "fixture-pinned-model-id"
    assert str(seen["url"]).endswith("/v1/chat/completions")
    response_format = self_body["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["required"] == ["long", "medium", "short"]
    message = self_body["messages"][1]
    image_url = message["content"][1]["image_url"]["url"]
    assert image_url.startswith("data:image/jpeg;base64,")
    mime, encoded = image_url.split(";base64,", 1)
    assert mime == "data:image/jpeg"
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as resized:
        assert resized.size == (1536, 768)
    assert captions.long == "Detailed fixture caption\nwith OCR preserved."
    assert captions.medium.endswith("日本語")


@pytest.mark.asyncio
async def test_adapter_rejects_revision_mismatch_before_transport_call():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={}, request=request)

    client = OpenAICompatibleClient(
        OpenAICompatibleConfig(
            base_url="http://127.0.0.1:9000/v1",
            allowed_hosts=["127.0.0.1"],
            allow_loopback_http=True,
            max_attempts=1,
        ),
        transport=httpx.MockTransport(handler),
    )
    provider = OpenAICompatibleMossCaptionProvider(client, _profile())
    with pytest.raises(MossCaptionError, match="caption_profile_revision_mismatch"):
        await provider.caption(
            _png(16, 16),
            "image/png",
            prompt="fixture",
            model_revision="another-revision",
        )
    assert calls == 0


def test_adapter_rejects_large_image_dimensions_before_decoding_pixels():
    with pytest.raises(MossCaptionError, match="source_image_too_large"):
        OpenAICompatibleMossCaptionProvider._prepare_image(
            _png_header_only(5000, 5000),
            "image/png",
        )
