from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import packages.openai_compatible.client as transport_module

from packages.openai_compatible import (
    OpenAICompatibleClient,
    OpenAICompatibleConfig,
    ProviderHTTPError,
    ResponseTooLarge,
    TransportCancelled,
    build_json_schema_response_format,
    post_json_async,
)


def _config(**kwargs):
    values = {
        "base_url": "https://api.deepinfra.com/v1",
        "api_key": "test-secret",
        "allowed_hosts": ["api.deepinfra.com"],
        "max_attempts": 1,
    }
    values.update(kwargs)
    return OpenAICompatibleConfig(**values)


@pytest.mark.asyncio
async def test_chat_completion_uses_bounded_httpx_policy_and_normalises_result():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["request"] = request
        return httpx.Response(
            200,
            headers={"x-request-id": "req-123"},
            json={
                "id": "chat-1",
                "model": "deepseek",
                "choices": [{"message": {"role": "assistant", "content": "{\"ok\":true}"}}],
            },
            request=request,
        )

    client = OpenAICompatibleClient(_config(), transport=httpx.MockTransport(handler))
    result = await client.chat_completions(
        [{"role": "user", "content": "hello"}],
        "deepseek",
        response_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}},
    )
    assert result.content == '{"ok":true}'
    assert result.body["model"] == "deepseek"
    assert result.model == "deepseek"
    assert result.request_id == "req-123"
    assert seen["request"].url.path.endswith("/chat/completions")
    assert seen["request"].headers["Authorization"] == "Bearer test-secret"
    assert json.loads(seen["request"].content)["response_format"]["type"] == "json_schema"


@pytest.mark.asyncio
async def test_chat_completion_local_recovery_accepts_reasoning_only_without_exposing_trace():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "qwen",
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "reasoning_content": "trace {\"positive\":\"typed\"}",
                        }
                    }
                ],
            },
            request=request,
        )

    client = OpenAICompatibleClient(_config(), transport=httpx.MockTransport(handler))
    result = await client.chat_completions(
        [{"role": "user", "content": "hello"}],
        "qwen",
        response_schema={"type": "object", "properties": {"positive": {"type": "string"}}},
        allow_json_object_recovery=True,
    )
    assert result.content == ""
    assert result.body["choices"][0]["message"]["reasoning_content"].startswith("trace")


@pytest.mark.asyncio
async def test_chat_completion_accepts_tool_call_turn_without_assistant_text():
    expected = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "caption_reference_image", "arguments": '{"source_ordinal":1}'},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "response_format" not in body
        assert body["tools"][0]["function"]["name"] == "caption_reference_image"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {"role": "assistant", "content": None, "tool_calls": [expected]},
                    }
                ]
            },
            request=request,
        )

    client = OpenAICompatibleClient(_config(), transport=httpx.MockTransport(handler))
    result = await client.chat_completions(
        [{"role": "user", "content": "analyze this image"}],
        "deepseek",
        extra_body={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "caption_reference_image",
                        "parameters": {"type": "object", "properties": {}, "required": []},
                    },
                }
            ],
            "tool_choice": "auto",
        },
    )
    assert result.content == ""
    assert result.body["choices"][0]["message"]["tool_calls"] == [expected]


def test_url_policy_requires_https_or_opted_in_loopback_http():
    with pytest.raises(ValueError):
        _config(base_url="http://example.com/v1", allowed_hosts=["example.com"])
    local = _config(
        base_url="http://127.0.0.1:1234/v1",
        allowed_hosts=["127.0.0.1"],
        allow_loopback_http=True,
    )
    assert local.base_url.startswith("http://127.0.0.1")
    with pytest.raises(ValueError):
        _config(base_url="https://evil.example/v1", allowed_hosts=["api.deepinfra.com"])


@pytest.mark.asyncio
async def test_http_error_is_bounded_and_redacts_api_key():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="invalid test-secret credential", request=request)

    client = OpenAICompatibleClient(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(ProviderHTTPError) as caught:
        await client.chat_completions([], "deepseek")
    assert caught.value.status_code == 401
    assert "test-secret" not in str(caught.value)
    assert "test-secret" not in caught.value.body


@pytest.mark.asyncio
async def test_per_request_auth_override_redacts_header_and_body_request_ids():
    override = "override-secret"

    def header_handler(request: httpx.Request) -> httpx.Response:
        auth_values = [value for key, value in request.headers.items() if key.lower() == "authorization"]
        assert auth_values == [f"Bearer {override}"]
        return httpx.Response(
            401,
            headers={"x-request-id": f"request-{override}"},
            json={"error": "unauthorized"},
            request=request,
        )

    client = OpenAICompatibleClient(_config(), transport=httpx.MockTransport(header_handler))
    with pytest.raises(ProviderHTTPError) as caught:
        await client.chat_completions(
            [],
            "deepseek",
            headers={"authorization": f"Bearer {override}"},
        )
    assert override not in (caught.value.request_id or "")
    assert "[REDACTED]" in (caught.value.request_id or "")

    def body_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"id": f"body-{override}"}, request=request)

    body_client = OpenAICompatibleClient(_config(), transport=httpx.MockTransport(body_handler))
    with pytest.raises(ProviderHTTPError) as body_caught:
        await body_client.chat_completions(
            [],
            "deepseek",
            headers={"Authorization": f"Bearer {override}"},
        )
    assert override not in (body_caught.value.request_id or "")
    assert "[REDACTED]" in (body_caught.value.request_id or "")


@pytest.mark.asyncio
async def test_post_json_async_redacts_effective_auth_from_request_id(monkeypatch: pytest.MonkeyPatch):
    override = "bridge-override-secret"
    response: httpx.Response | None = None

    class _Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def build_request(self, method: str, url: str, *, headers, content):
            return httpx.Request(method, url, headers=headers, content=content)

        async def send(self, _request: httpx.Request, *, stream: bool = True):
            assert stream is True
            return response

    request = httpx.Request("POST", "https://api.deepinfra.com/v1/chat/completions")
    response = httpx.Response(
        401,
        json={"id": f"bridge-{override}"},
        request=request,
    )
    monkeypatch.setattr(transport_module.httpx, "AsyncClient", _Client)
    with pytest.raises(ProviderHTTPError) as caught:
        await post_json_async(
            "https://api.deepinfra.com/v1/chat/completions",
            {"Authorization": f"Bearer {override}"},
            {},
            max_attempts=1,
            allowed_hosts=["api.deepinfra.com"],
            allow_loopback_http=False,
        )
    assert override not in (caught.value.request_id or "")
    assert "[REDACTED]" in (caught.value.request_id or "")


@pytest.mark.asyncio
async def test_post_json_async_rejects_duplicate_case_insensitive_authorization_before_network():
    sentinel = "duplicate-case-secret"
    with pytest.raises(ValueError, match="duplicate authorization headers") as caught:
        await post_json_async(
            "https://api.deepinfra.com/v1/chat/completions",
            {
                "Authorization": f"Bearer {sentinel}",
                "authorization": f"Bearer {sentinel}-second",
            },
            {},
            max_attempts=1,
            allowed_hosts=["api.deepinfra.com"],
            allow_loopback_http=False,
        )
    assert sentinel not in str(caught.value)


@pytest.mark.asyncio
async def test_response_bound_and_cancel_event():
    def huge_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"x" * 128, request=request)

    client = OpenAICompatibleClient(_config(max_response_bytes=32), transport=httpx.MockTransport(huge_handler))
    with pytest.raises(ResponseTooLarge):
        await client.chat_completions([], "deepseek")

    cancel = asyncio.Event()
    cancel.set()
    with pytest.raises(TransportCancelled):
        await client.chat_completions([], "deepseek", cancel_event=cancel)


def test_schema_helper_defensively_copies_and_validates_name():
    schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}}
    value = build_json_schema_response_format(schema, "demo_response")
    value["json_schema"]["schema"]["properties"]["ok"]["type"] = "string"
    assert schema["properties"]["ok"]["type"] == "boolean"
    with pytest.raises(ValueError):
        build_json_schema_response_format(schema, "bad name")
