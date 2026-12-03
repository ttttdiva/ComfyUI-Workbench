from __future__ import annotations

import base64
import json
import sys
from pathlib import Path

import httpx
import pytest

from generation_studio.image_provider import (
    ImageGenerationProviderError,
    ImageGenerationProviderRequest,
    VercelAiGatewayConfig,
    VercelAiGatewayImageProvider,
)
from generation_studio.novelai_image_provider import (
    NOVELAI_DEFAULT_API_MODEL_ID,
    NOVELAI_FREE_PRESET_SIZES,
    NovelAIImageConfig,
    NovelAIImageProvider,
)


PNG_FIXTURE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_novelai_worker_default_model_is_the_documented_candidate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GENERATION_STUDIO_NOVELAI_API_MODEL_ID", raising=False)
    assert NovelAIImageConfig.from_env().api_model_id == NOVELAI_DEFAULT_API_MODEL_ID


def _provider(seen: dict[str, object]) -> NovelAIImageProvider:
    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    return NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("width,height", NOVELAI_FREE_PRESET_SIZES)
async def test_novelai_free_size_presets_are_sent_exactly(width: int, height: int) -> None:
    seen: dict[str, object] = {}
    provider = _provider(seen)

    await provider.generate(ImageGenerationProviderRequest(prompt="preset", width=width, height=height))

    body = seen["body"]
    assert isinstance(body, dict)
    params = body["parameters"]
    assert isinstance(params, dict)
    assert params["width"] == width
    assert params["height"] == height
    assert params["steps"] == 28
    assert params["n_samples"] == 1


@pytest.mark.asyncio
async def test_novelai_metered_size_requires_confirmation() -> None:
    seen: dict[str, object] = {}
    provider = _provider(seen)

    with pytest.raises(ImageGenerationProviderError, match="metered confirmation"):
        await provider.generate(ImageGenerationProviderRequest(prompt="custom", width=960, height=960))
    assert "body" not in seen

    await provider.generate(ImageGenerationProviderRequest(prompt="custom", width=960, height=960, metered=True))
    body = seen["body"]
    assert isinstance(body, dict)
    assert body["parameters"]["width"] == 960
    assert body["parameters"]["height"] == 960


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("width", "height", "message"),
    [
        (65, 64, "width is invalid"),
        (2112, 64, "width is invalid"),
        (2048, 1984, "pixel limit"),
    ],
)
async def test_novelai_rejects_invalid_dimensions(width: int, height: int, message: str) -> None:
    provider = _provider({})
    with pytest.raises(ImageGenerationProviderError, match=message):
        await provider.generate(ImageGenerationProviderRequest(prompt="invalid", width=width, height=height, metered=True))


def test_provider_request_rejects_coercible_dimension_types() -> None:
    with pytest.raises(ValueError):
        ImageGenerationProviderRequest(prompt="invalid", width=True, height=1024)
    with pytest.raises(ValueError):
        ImageGenerationProviderRequest(prompt="invalid", width="1024", height=1024)


@pytest.mark.asyncio
async def test_novelai_rejects_reference_images_before_http() -> None:
    seen: dict[str, object] = {}
    provider = _provider(seen)
    with pytest.raises(ImageGenerationProviderError, match="references are unsupported"):
        await provider.generate(
            ImageGenerationProviderRequest(
                prompt="reference",
                input_images=(
                    {
                        "asset_id": "ast_abcdefgh",
                        "checksum": "0" * 64,
                        "mime_type": "image/png",
                        "data": PNG_FIXTURE,
                    },
                ),
            )
        )
    assert "body" not in seen


@pytest.mark.asyncio
async def test_vercel_provider_ignores_canvas_controls_for_backward_compatibility(tmp_path: Path) -> None:
    captured = tmp_path / "wire.json"
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import base64, json, pathlib, sys\n"
        f"pathlib.Path({str(captured)!r}).write_text(json.dumps(json.load(sys.stdin)), encoding='utf-8')\n"
        "print(json.dumps({'ok': True, 'image': {'base64': base64.b64encode(b'node-image').decode('ascii'), 'mime': 'image/png'}}))\n",
        encoding="utf-8",
    )
    provider = VercelAiGatewayImageProvider(
        VercelAiGatewayConfig(driver_path=str(driver), node_executable=sys.executable),
    )
    result = await provider.generate(
        ImageGenerationProviderRequest(prompt="vercel", width=960, height=960, metered=True)
    )
    assert result.image_bytes == b"node-image"
    wire = json.loads(captured.read_text(encoding="utf-8"))
    assert "width" not in wire
    assert "height" not in wire
    assert "metered" not in wire
