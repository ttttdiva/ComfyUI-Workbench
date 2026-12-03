from __future__ import annotations

import pytest
import httpx

from generation_studio.minimax_h3_v2 import (
    MiniMaxH3V2Client,
    MiniMaxH3V2InputError,
    build_video_v2_request,
)


def _request(**overrides):
    values = {
        "model": "MiniMax-H3",
        "content": [{"type": "text", "text": "a short prompt"}],
        "resolution": "2K",
        "duration": 4,
        "ratio": "16:9",
    }
    values.update(overrides)
    return values


@pytest.mark.parametrize("duration", [3, 16, 4.5])
def test_duration_is_integer_4_to_15(duration):
    with pytest.raises((MiniMaxH3V2InputError, ValueError)):
        from generation_studio.minimax_h3_v2 import MiniMaxH3V2Request

        MiniMaxH3V2Request.model_validate(_request(duration=duration))


def test_resolution_ratio_and_text_limits():
    from generation_studio.minimax_h3_v2 import MiniMaxH3V2Request

    with pytest.raises(ValueError):
        MiniMaxH3V2Request.model_validate(_request(resolution="1080p"))
    with pytest.raises(ValueError):
        MiniMaxH3V2Request.model_validate(_request(ratio="adaptive"))
    with pytest.raises(ValueError):
        MiniMaxH3V2Request.model_validate(_request(content=[{"type": "text", "text": "x" * 7001}]))


def test_reference_limits_exclusivity_and_audio_requirement():
    from generation_studio.minimax_h3_v2 import MiniMaxH3V2Request

    refs = [{"type": "image_url", "image_url": {"url": "https://example.test/a"}, "role": "reference_image"}] * 10
    with pytest.raises(ValueError):
        MiniMaxH3V2Request.model_validate(_request(content=[{"type": "text", "text": "x"}, *refs]))
    with pytest.raises(ValueError):
        MiniMaxH3V2Request.model_validate(
            _request(content=[{"type": "text", "text": "x"}, {"type": "audio_url", "audio_url": "https://example.test/a", "role": "reference_audio"}])
        )
    with pytest.raises(ValueError):
        MiniMaxH3V2Request.model_validate(
            _request(
                content=[
                    {"type": "text", "text": "x"},
                    {"type": "image_url", "image_url": "https://example.test/a", "role": "first_frame"},
                    {"type": "video_url", "video_url": "https://example.test/v", "role": "reference_video"},
                ]
            )
        )


def test_builder_uses_official_wire_shape_and_defaults():
    request = build_video_v2_request(prompt="hello", duration=5)
    assert request.model == "MiniMax-H3"
    assert request.ratio == "16:9"
    assert request.content[0].type == "text"
    frame = build_video_v2_request(
        prompt="hello", images=({"url": "https://example.test/a", "role": "first_frame"},)
    )
    assert frame.ratio == "adaptive"


@pytest.mark.asyncio
async def test_transport_posts_and_queries_v2_endpoints():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "POST":
            return httpx.Response(200, json={"task_id": "task_123"})
        return httpx.Response(200, json={"task": {"id": "task_123", "status": "succeeded", "model": "MiniMax-H3"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport, base_url="https://api.example") as http:
        client = MiniMaxH3V2Client("https://api.example", "secret-key", client=http)
        submitted = await client.submit(build_video_v2_request(prompt="hello", duration=4))
        queried = await client.query(submitted.task_id)
    assert submitted.task_id == "task_123"
    assert queried.task.status == "succeeded"
    assert requests[0].url.path == "/v2/video_generation"
    assert requests[1].url.path == "/v2/query/video_generation/task_123"
