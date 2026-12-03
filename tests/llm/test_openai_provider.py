from __future__ import annotations

import asyncio
import json
from typing import Any

import generation_studio.openai_provider as openai_provider_module
import pytest
from generation_studio.llm import (
    CanvasAgentToolSource,
    OPENAI_MODEL_IDS,
    PromptAssetLoader,
    PromptRequest,
    ProviderRefused,
    ProviderUnavailable,
)
from generation_studio.openai_provider import OPENAI_RESPONSES_ENDPOINT, OpenAIResponsesProvider


def _request(model: str = "gpt-5.6-sol", **updates: object) -> PromptRequest:
    values: dict[str, object] = {
        "provider_id": "openai",
        "model_id": model,
        "request": "a safe studio portrait",
        "purpose": "image_prompt",
        "external_egress_approved": True,
        "reasoning_effort": "medium",
        "idempotency_key": "openai-provider-test-01",
    }
    values.update(updates)
    return PromptRequest.model_validate(values)


class _Transport:
    def __init__(self, body: Any, *, status: int = 200, delay: float = 0.0) -> None:
        self.body = body
        self.status = status
        self.delay = delay
        self.calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    async def post_json(self, url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: float, **_: Any) -> tuple[int, Any]:
        self.calls.append((url, payload, headers))
        if self.delay:
            await asyncio.sleep(self.delay)
        return self.status, self.body


class _StreamingResponse:
    status_code = 200
    is_redirect = False

    async def __aenter__(self) -> "_StreamingResponse":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    async def aiter_bytes(self):
        yield b"1234"
        yield b"56789"


class _StreamingClient:
    instances: list["_StreamingClient"] = []

    def __init__(self, **kwargs: object) -> None:
        self.kwargs = kwargs
        self.calls: list[tuple[str, str, dict[str, object]]] = []
        self.instances.append(self)

    async def __aenter__(self) -> "_StreamingClient":
        return self

    async def __aexit__(self, *_: object) -> None:
        return None

    def stream(self, method: str, url: str, **kwargs: object) -> _StreamingResponse:
        self.calls.append((method, url, kwargs))
        return _StreamingResponse()


def _assets():
    return PromptAssetLoader().load("image", purpose="image_prompt")


@pytest.mark.asyncio
async def test_openai_responses_uses_bearer_structured_schema_and_reasoning() -> None:
    body = {"output_text": json.dumps({"positive": "typed", "negative": "", "notes": [], "suggestions": []})}
    transport = _Transport(body)
    provider = OpenAIResponsesProvider(api_key_resolver=lambda: "openai-test-secret", transport=transport)
    result = await provider.generate(_request(), _assets())
    assert result.positive == "typed"
    url, payload, headers = transport.calls[0]
    assert url == OPENAI_RESPONSES_ENDPOINT
    assert headers["Authorization"] == "Bearer openai-test-secret"
    assert payload["model"] == "gpt-5.6-sol"
    assert payload["reasoning"] == {"effort": "medium"}
    assert payload["text"]["format"]["type"] == "json_schema"
    assert payload["text"]["format"]["strict"] is True
    schema = payload["text"]["format"]["schema"]
    assert set(schema["properties"]) == {"positive", "negative", "notes", "suggestions"}
    assert payload["store"] is False
    assert "openai-test-secret" not in repr(provider)


@pytest.mark.asyncio
async def test_openai_responses_rejects_non2xx_malformed_timeout_and_cancel() -> None:
    assets = _assets()
    with pytest.raises(ProviderUnavailable, match="rejected"):
        await OpenAIResponsesProvider(api_key_resolver=lambda: "key", transport=_Transport({}, status=429)).generate(_request(), assets)
    with pytest.raises(ProviderUnavailable, match="invalid typed"):
        await OpenAIResponsesProvider(api_key_resolver=lambda: "key", transport=_Transport({"output_text": "not-json"})).generate(_request(), assets)
    with pytest.raises(ProviderUnavailable, match="credentials"):
        await OpenAIResponsesProvider(api_key_resolver=lambda: None, transport=_Transport({})).generate(_request(), assets)

    with pytest.raises(ProviderUnavailable, match="timed out"):
        await OpenAIResponsesProvider(api_key_resolver=lambda: "key", transport=_Transport({}, delay=1), timeout_seconds=0.05).generate(_request(), assets)

    cancel = asyncio.Event()
    task = asyncio.create_task(OpenAIResponsesProvider(api_key_resolver=lambda: "key", transport=_Transport({}, delay=1)).generate(_request(), assets, cancel))
    await asyncio.sleep(0.01)
    cancel.set()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {
            "status": "incomplete",
            "output_text": json.dumps({"positive": "partial", "negative": "", "notes": [], "suggestions": []}),
        },
        {
            "status": "failed",
            "output_text": json.dumps({"positive": "partial", "negative": "", "notes": [], "suggestions": []}),
        },
    ],
)
async def test_openai_responses_rejects_incomplete_or_refusal_outputs(body: dict[str, Any]) -> None:
    provider = OpenAIResponsesProvider(api_key_resolver=lambda: "key", transport=_Transport(body))
    with pytest.raises(ProviderUnavailable, match="invalid typed"):
        await provider.generate(_request(), _assets())


@pytest.mark.asyncio
async def test_openai_responses_maps_refusal_parts_to_provider_refused() -> None:
    body = {
        "status": "completed",
        "output": [{"type": "message", "content": [{"type": "refusal", "refusal": "not available"}]}],
    }
    provider = OpenAIResponsesProvider(api_key_resolver=lambda: "key", transport=_Transport(body))
    with pytest.raises(ProviderRefused, match="refused"):
        await provider.generate(_request(), _assets())


@pytest.mark.asyncio
async def test_openai_responses_bounds_stream_before_materializing_body(monkeypatch: pytest.MonkeyPatch) -> None:
    _StreamingClient.instances.clear()
    monkeypatch.setattr(openai_provider_module.httpx, "AsyncClient", _StreamingClient)
    provider = OpenAIResponsesProvider(api_key_resolver=lambda: "key", max_output_bytes=8)
    with pytest.raises(ProviderUnavailable, match="response exceeded"):
        await provider.generate(_request(), _assets())
    assert _StreamingClient.instances
    client = _StreamingClient.instances[0]
    assert client.kwargs == {"timeout": 120.0, "follow_redirects": False, "trust_env": False}
    assert client.calls and client.calls[0][0:2] == ("POST", OPENAI_RESPONSES_ENDPOINT)


def test_openai_catalog_is_fixed_and_no_arbitrary_model() -> None:
    provider = OpenAIResponsesProvider()
    assert tuple(provider.capabilities[i].model_id for i in range(len(provider.capabilities))) == OPENAI_MODEL_IDS
    with pytest.raises(ValueError):
        OpenAIResponsesProvider(models=["attacker-model"])


@pytest.mark.asyncio
async def test_openai_canvas_uses_typed_edit_schema_and_recent_semantic_context() -> None:
    transport = _Transport({"output_text": json.dumps({"summary": "Keep lighting, soften expression", "updates": [{"instruction": "Soft smile"}]})})
    provider = OpenAIResponsesProvider(api_key_resolver=lambda: "synthetic-test-credential", transport=transport)
    request = _request(
        media="canvas", purpose="canvas_plan", canvas_id="cvs_openai_synthetic",
        canvas_revision_id="cvr_openai_synthetic", canvas_revision_checksum="a" * 64,
        canvas_selected_node_ids=["cvn_openai_synthetic"],
        canvas_context={"revision_id": "cvr_openai_synthetic", "revision_checksum": "a" * 64,
            "selected_node_ids": ["cvn_openai_synthetic"], "model": {
                "selected": [{"kind": "image", "title": "Synthetic character", "instruction": "Keep lighting"}],
                "recent_turns": [{"role": "user", "content": "Use warm lighting"}]}})
    result = await provider.generate(request, PromptAssetLoader().load("canvas", purpose="canvas_plan"))
    assert result.structured_content["updates"][0]["instruction"] == "Soft smile"
    payload = transport.calls[0][1]
    assert payload["text"]["format"]["name"] == "studio_canvas_agent_output"
    assert set(payload["text"]["format"]["schema"]["properties"]) == {"summary", "updates"}
    messages = json.dumps(payload["input"])
    assert "Use warm lighting" in messages and "Synthetic character" in messages
    assert "cvn_openai_synthetic" not in messages
    assert "canvas" in provider.capability_for(request.model_id).media


@pytest.mark.asyncio
async def test_openai_responses_canvas_native_tool_call_round_trips_output_items() -> None:
    class QueueTransport:
        def __init__(self) -> None:
            self.responses = [
                {
                    "status": "completed",
                    "output": [
                        {"id": "rs_1", "type": "reasoning", "summary": []},
                        {
                            "id": "fc_1",
                            "call_id": "call_1",
                            "type": "function_call",
                            "name": "tag_reference_image",
                            "arguments": json.dumps({"source_ordinal": 1, "families": ["character"]}),
                        },
                    ],
                },
                {
                    "status": "completed",
                    "output_text": json.dumps(
                        {
                            "summary": "The pinned image has one confident character tag.",
                            "updates": [{"instruction": "Preserve the character identity."}],
                        }
                    ),
                },
            ]
            self.calls: list[dict[str, Any]] = []

        async def post_json(self, _url: str, payload: dict[str, Any], **_kwargs: Any) -> tuple[int, Any]:
            self.calls.append(payload)
            return 200, self.responses.pop(0)

    transport = QueueTransport()
    provider = OpenAIResponsesProvider(api_key_resolver=lambda: "synthetic-tool-key", transport=transport)
    request = _request(
        media="canvas",
        purpose="canvas_plan",
        canvas_id="cvs_openai_tool_loop",
        canvas_revision_id="cvr_openai_tool_loop",
        canvas_revision_checksum="a" * 64,
        canvas_selected_node_ids=("cvn_openai_tool_loop",),
        canvas_context={
            "revision_id": "cvr_openai_tool_loop",
            "revision_checksum": "a" * 64,
            "selected_node_ids": ["cvn_openai_tool_loop"],
            "references": [{"node_id": "cvn_openai_tool_loop", "source_id": "outv_secret_0001", "checksum": "b" * 64}],
            "model": {"selected": [{"kind": "image", "title": "Reference image"}], "recent_turns": []},
        },
        canvas_tools_enabled=True,
        canvas_tool_sources=(CanvasAgentToolSource(source_type="output_version", source_id="outv_openai_0001", checksum="b" * 64),),
        canvas_tagger_license_acknowledged=True,
        request="Analyze this image for the character.",
        idempotency_key="openai-canvas-tool-loop-01",
    )
    calls: list[tuple[str, dict[str, Any]]] = []

    async def executor(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, arguments))
        return {"status": "ok", "tags": [{"tag": "long_hair", "confidence": 0.93}]}

    result = await provider.generate_with_canvas_tools(
        request,
        PromptAssetLoader().load("canvas", purpose="canvas_plan"),
        None,
        executor,
    )
    assert calls == [("tag_reference_image", {"source_ordinal": 1, "families": ["character"]})]
    assert len(transport.calls) == 2
    first = transport.calls[0]
    assert first["store"] is False
    assert first["tools"][0]["type"] == "function"
    assert first["tools"][0]["name"] == "caption_reference_image"
    assert "cvn_openai_tool_loop" not in json.dumps(first["input"])
    assert "outv_secret_0001" not in json.dumps(first["input"])
    continuation = transport.calls[1]["input"]
    assert any(item.get("id") == "rs_1" for item in continuation if isinstance(item, dict))
    assert any(item.get("type") == "function_call_output" and item.get("call_id") == "call_1" for item in continuation if isinstance(item, dict))
    assert "long_hair (0.93)" in result.positive
