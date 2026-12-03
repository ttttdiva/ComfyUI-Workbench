from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from generation_studio.grok_llm_provider import GROK_GATEWAY_HOST, GrokGatewayProvider
from generation_studio.llm import (
    GROK_ENDPOINT,
    GROK_MODEL_ID,
    GROK_PROVIDER_ID,
    GROK_PUBLIC_MODEL_ID,
    GROK_PUBLIC_PROVIDER_ID,
    PromptAssetLoader,
    PromptRequest,
    ProviderUnavailable,
)


def _request(**updates: object) -> PromptRequest:
    values: dict[str, object] = {
        "provider_id": GROK_PROVIDER_ID,
        "model_id": GROK_MODEL_ID,
        "request": "a studio portrait",
        "purpose": "image_prompt",
        "external_egress_approved": True,
        "idempotency_key": "grok-provider-test-01",
    }
    values.update(updates)
    return PromptRequest.model_validate(values)


class _Transport:
    def __init__(self, body: Any | None = None) -> None:
        self.body = body or {"positive": "typed", "negative": "", "notes": [], "suggestions": []}
        self.urls: list[str] = []
        self.headers: list[dict[str, str]] = []

    async def post_json(self, url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: float, **_: Any) -> tuple[int, Any]:
        self.urls.append(url)
        self.headers.append(headers)
        return 200, {"choices": [{"message": {"content": json.dumps(self.body)}}]}


def test_grok_catalog_ids_are_public_aliases_not_a_new_credential_row() -> None:
    provider = GrokGatewayProvider()
    assert provider.capability.provider_id == GROK_PROVIDER_ID
    assert provider.capability.public_provider_id == GROK_PUBLIC_PROVIDER_ID
    assert provider.capability.public_model_id == GROK_PUBLIC_MODEL_ID
    assert provider.capability.supports_cost_budget is False
    assert provider.capability.requires_external_egress is True
    assert GROK_GATEWAY_HOST in provider.capability.provenance["host"]
    assert GROK_ENDPOINT.endswith("/chat/completions")


@pytest.mark.asyncio
async def test_grok_requires_existing_gateway_key_and_egress(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    with pytest.raises(ProviderUnavailable, match="credentials"):
        await GrokGatewayProvider(transport=_Transport()).generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"))
    with pytest.raises(ProviderUnavailable, match="egress"):
        await GrokGatewayProvider(api_key_resolver=lambda: "gateway-test-key", transport=_Transport()).generate(
            _request(external_egress_approved=False),
            PromptAssetLoader().load("image", purpose="image_prompt"),
        )


@pytest.mark.asyncio
async def test_grok_uses_ai_gateway_key_without_echoing_it() -> None:
    sentinel = "gateway-test-secret"
    transport = _Transport()
    provider = GrokGatewayProvider(api_key_resolver=lambda: sentinel, transport=transport)
    output = await provider.generate(_request(), PromptAssetLoader().load("image", purpose="image_prompt"))
    assert output.positive == "typed"
    assert transport.urls == [GROK_ENDPOINT]
    assert transport.headers[0]["Authorization"] == f"Bearer {sentinel}"
    assert sentinel not in repr(provider)


def test_grok_missing_key_is_unavailable_not_a_hang(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AI_GATEWAY_API_KEY", raising=False)
    provider = GrokGatewayProvider()
    with pytest.raises(ProviderUnavailable, match="credentials"):
        asyncio.run(provider._auth_headers())
