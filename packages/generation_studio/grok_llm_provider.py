"""Grok Prompt Assistant adapter via Vercel AI Gateway.

Uses the existing worker-only ``AI_GATEWAY_API_KEY``.  This is a typed prompt
planner, not the image Grok Imagine path.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from .llm import (
    GROK_ENDPOINT,
    GROK_MODEL_ID,
    GROK_PROVIDER_ID,
    GROK_PUBLIC_MODEL_ID,
    GROK_PUBLIC_PROVIDER_ID,
    OpenAICompatibleProvider,
    PromptRequest,
    ProviderCapability,
    ProviderUnavailable,
)

GROK_GATEWAY_HOST = "ai-gateway.vercel.sh"


class GrokGatewayProvider(OpenAICompatibleProvider):
    """OpenAI-compatible Chat Completions adapter for Grok on AI Gateway."""

    def __init__(
        self,
        *,
        api_key_resolver: Callable[[], str | None | Awaitable[str | None]] | None = None,
        timeout_seconds: float = 120.0,
        max_input_chars: int = 16_000,
        max_output_bytes: int = 256_000,
        transport: Any | None = None,
        extra_body: Mapping[str, Any] | None = None,
    ) -> None:
        self._api_key_resolver = api_key_resolver
        super().__init__(
            capability=ProviderCapability(
                provider_id=GROK_PROVIDER_ID,
                model_id=GROK_MODEL_ID,
                label="Grok 4",
                provider_label="Grok / AI Gateway",
                public_provider_id=GROK_PUBLIC_PROVIDER_ID,
                public_model_id=GROK_PUBLIC_MODEL_ID,
                provider_kind="remote_api",
                requires_credential=True,
                requires_external_egress=True,
                managed_runtime=False,
                supports_cost_budget=False,
                status="needs_api_key",
                default=False,
                reasoning_effort=("none", "low", "medium", "high"),
                default_reasoning_effort="low",
                media=("image", "video", "improve", "canvas"),
                local_only=False,
                supports_cancel=True,
                max_input_chars=max_input_chars,
                provenance={
                    "endpoint": "ai-gateway",
                    "auth_scope": "worker_only",
                    "catalog": "server",
                    "host": GROK_GATEWAY_HOST,
                },
            ),
            endpoint=GROK_ENDPOINT,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            transport=transport,
            extra_body=extra_body or {"temperature": 0.4},
            allow_json_recovery=True,
        )

    async def _preflight(self, request: PromptRequest, compiled: Any) -> None:
        if request.provider_id != GROK_PROVIDER_ID:
            raise ProviderUnavailable("Grok request has an invalid provider policy")
        if not request.external_egress_approved:
            raise ProviderUnavailable("Grok requires external egress approval")
        await super()._preflight(request, compiled)

    async def _auth_headers(self) -> Mapping[str, str]:
        try:
            key = self._api_key_resolver() if self._api_key_resolver is not None else os.environ.get("AI_GATEWAY_API_KEY", "").strip()
            if inspect.isawaitable(key):
                key = await key
        except Exception:
            raise ProviderUnavailable("Grok credentials are unavailable") from None
        if not isinstance(key, str) or not key.strip():
            raise ProviderUnavailable("Grok credentials are unavailable")
        return {"Authorization": f"Bearer {key.strip()}"}
