from __future__ import annotations

import json

import pytest
from generation_studio.deepinfra_catalog import (
    DEEPINFRA_TARGET_MODEL_ID,
    DeepInfraCatalogCache,
    DeepInfraCatalogClient,
)
from generation_studio.llm import (
    DeepInfraProvider,
    InMemoryPromptStore,
    PromptAssetLoader,
    PromptExecution,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderRegistry,
)

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
PRICING = {"input_tokens": 0.2, "output_tokens": 0.6}


class OfflineTransport:
    def __init__(self, *, post_result: tuple[int, object] | None = None, timeout: bool = False) -> None:
        self.post_result = post_result or (
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "positive": "typed fixture prompt",
                                    "negative": "typed fixture negative",
                                    "notes": ["fixture note"],
                                    "suggestions": ["fixture suggestion"],
                                }
                            ),
                            "reasoning_content": "private fixture reasoning",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 17,
                    "completion_tokens": 9,
                    "total_tokens": 26,
                    "completion_tokens_details": {"reasoning_tokens": 4},
                },
            },
        )
        self.timeout = timeout
        self.payloads: list[dict] = []
        self.get_calls = 0

    async def get_json(self, url: str, **_: object) -> object:
        self.get_calls += 1
        if url.endswith("/models/list"):
            return [
                {
                    "model_name": MODEL,
                    "type": "text-generation",
                    "tags": ["reasoning", "structured-output", "json"],
                    "max_tokens": 1_048_576,
                    "pricing": PRICING,
                    "deprecated": None,
                }
            ]
        return {
            "data": [
                {
                    "id": MODEL,
                    "context_length": 1_048_576,
                    "max_tokens": 1_048_576,
                    "pricing": PRICING,
                    "tags": ["reasoning", "structured-output", "json"],
                }
            ]
        }

    async def post_json(self, _url: str, payload: dict, **_: object) -> tuple[int, object]:
        self.payloads.append(payload)
        if self.timeout:
            raise TimeoutError
        return self.post_result


class PaidProviderSpy:
    capability = ProviderCapability(
        provider_id="openai",
        model_id="paid-fixture-model",
        label="Paid fixture provider",
        provider_label="OpenAI fixture",
        provider_kind="remote_api",
        requires_credential=True,
        requires_external_egress=True,
        media=("image",),
        local_only=False,
    )

    def __init__(self) -> None:
        self.calls = 0

    def capabilities(self) -> tuple[ProviderCapability, ...]:
        return (self.capability,)

    async def generate(self, *_: object, **__: object) -> PromptOutput:
        self.calls += 1
        raise AssertionError("a failed DeepInfra job must not call another paid provider")


def make_provider(transport: OfflineTransport) -> DeepInfraProvider:
    catalog = DeepInfraCatalogCache(
        DeepInfraCatalogClient(transport=transport, api_key_resolver=lambda: "offline-fixture-key")
    )
    return DeepInfraProvider(
        api_key_resolver=lambda: "offline-fixture-key",
        catalog=catalog,
        transport=transport,
    )


def make_request() -> PromptRequest:
    return PromptRequest(
        provider_id="deepinfra",
        model_id=MODEL,
        purpose="image_prompt",
        request="offline fixture intent",
        idempotency_key="deepinfra-offline-acceptance-001",
        external_egress_approved=True,
        max_cost_micros=1_000_000_000,
        reasoning_effort="high",
    )


@pytest.mark.asyncio
async def test_dynamic_model_reasoning_and_usage_boundary_are_offline() -> None:
    transport = OfflineTransport()
    provider = make_provider(transport)
    await provider.refresh_catalog()

    output = await provider.generate(
        make_request(),
        PromptAssetLoader().load("image", purpose="image_prompt"),
    )

    payload = transport.payloads[-1]
    assert payload["model"] == DEEPINFRA_TARGET_MODEL_ID == MODEL
    assert payload["reasoning_effort"] == "high"
    assert output.positive == "typed fixture prompt"
    assert "private fixture reasoning" not in output.model_dump_json()
    # Studio's execution/history contract intentionally has no raw response,
    # usage, or reasoning-trace fields.
    assert not {"usage", "prompt_tokens", "completion_tokens"}.intersection(PromptExecution.model_fields)
    assert "usage" not in output.model_dump(mode="json")


@pytest.mark.parametrize(
    ("status", "timeout", "diagnostic", "http_status"),
    [
        (401, False, "http_error", 401),
        (429, False, "http_error", 429),
        (200, True, "transport_timeout", None),
    ],
)
@pytest.mark.asyncio
async def test_upstream_failure_is_terminal_without_paid_provider_fallback(
    status: int,
    timeout: bool,
    diagnostic: str,
    http_status: int | None,
) -> None:
    transport = OfflineTransport(
        post_result=(status, {"error": {"message": "offline fixture error"}}),
        timeout=timeout,
    )
    provider = make_provider(transport)
    await provider.refresh_catalog()
    paid_spy = PaidProviderSpy()
    registry = ProviderRegistry(deepinfra=provider, openai=paid_spy, include_fake=True)
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptStore(providers=registry)
    job = await store.create_job(scope, make_request())
    completed = await store.process_job(scope, job.job_id)

    assert completed.status == "failed"
    assert transport.get_calls == 2
    assert len(transport.payloads) == 1
    assert transport.payloads[0]["model"] == MODEL
    assert paid_spy.calls == 0
    assert completed.error_code == "provider_unavailable"
    failure = completed.diagnostic
    assert failure is not None
    assert failure.kind == diagnostic
    assert failure.http_status == http_status
