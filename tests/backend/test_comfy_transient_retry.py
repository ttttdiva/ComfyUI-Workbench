from __future__ import annotations

import httpx
import pytest
from generation_studio.comfy import ComfyAdapterError, HttpComfyAdapter


@pytest.mark.asyncio
async def test_comfy_timeout_is_retryable_without_transport_details() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("private transport detail", request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://127.0.0.1:8188",
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError) as caught:
            await adapter.history("prompt-test")

    error = caught.value
    assert error.retryable is True
    assert error.status_code is None
    assert error.transport_kind == "timeout"
    assert "private transport detail" not in str(error)
    assert "127.0.0.1" not in str(error)


@pytest.mark.asyncio
async def test_comfy_selected_server_error_is_retryable_but_client_error_is_not() -> None:
    responses = [503, 400]

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(responses.pop(0), request=request, json={"error": "opaque"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://127.0.0.1:8188",
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError) as server_error:
            await adapter.history("prompt-test")
        with pytest.raises(ComfyAdapterError) as client_error:
            await adapter.history("prompt-test")

    assert server_error.value.retryable is True
    assert server_error.value.status_code == 503
    assert client_error.value.retryable is False
    assert client_error.value.status_code == 400


@pytest.mark.asyncio
async def test_comfy_malformed_history_is_not_retryable() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, request=request, json=[])

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler),
        base_url="http://127.0.0.1:8188",
    ) as client:
        adapter = HttpComfyAdapter("http://127.0.0.1:8188", client=client)
        with pytest.raises(ComfyAdapterError) as caught:
            await adapter.history("prompt-test")

    assert caught.value.retryable is False
    assert caught.value.status_code is None
