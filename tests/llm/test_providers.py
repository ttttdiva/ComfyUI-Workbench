from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from generation_studio.llm import (
    DEEPINFRA_DEFAULT_MAX_COST_MICROS,
    DEEPINFRA_DEFAULT_MAX_TOKENS,
    DEEPINFRA_MODEL_ID,
    OPENAI_MODEL_IDS,
    OPENAI_PROVIDER_ID,
    CODEX_CLI_PROVIDER_ID,
    DeepInfraProvider,
    FAKE_MODEL_ID,
    InMemoryPromptStore,
    LOCAL_OPENAI_MODEL_ID,
    LocalOpenAIProvider,
    OllamaProvider,
    PromptAssetLoader,
    PromptRequest,
    ProviderRegistry,
    ProviderUnavailable,
)
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import _fake_content


def _request(*, provider: str, model: str, media: str = "image", purpose: str | None = "image_prompt") -> PromptRequest:
    values: dict[str, Any] = {
        "provider_id": provider,
        "model_id": model,
        "media": media,
        "purpose": purpose,
        "request": "a safe studio portrait",
        "idempotency_key": "provider-test-0001",
    }
    if provider == "deepinfra":
        values.update(external_egress_approved=True, max_cost_micros=DEEPINFRA_DEFAULT_MAX_COST_MICROS)
    return PromptRequest(
        **values,
    )


def _assets(media: str = "image", purpose: str = "image_prompt"):
    return PromptAssetLoader().load(media, purpose=purpose)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


class _Transport:
    def __init__(self, body: Any | None = None, *, delay: float = 0.0, raw_size: int | None = None) -> None:
        self.body = body or {"positive": "typed prompt", "negative": "", "notes": [], "suggestions": []}
        self.delay = delay
        self.raw_size = raw_size
        self.urls: list[str] = []
        self.headers: list[dict[str, str]] = []
        self.payloads: list[dict[str, Any]] = []

    async def post_json(self, url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: float, **_: Any) -> tuple[int, Any]:
        self.urls.append(url)
        self.headers.append(headers)
        self.payloads.append(payload)
        if self.delay:
            await asyncio.sleep(self.delay)
        body: Any = {"choices": [{"message": {"content": json.dumps(self.body)}}]}
        if self.raw_size is not None:
            body = b"x" * self.raw_size
        return 200, body


class _RawTransport:
    def __init__(self, body: Any) -> None:
        self.body = body
        self.payloads: list[dict[str, Any]] = []

    async def post_json(self, _url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: float, **_: Any) -> tuple[int, Any]:
        self.payloads.append(payload)
        return 200, self.body


def test_registry_catalog_is_server_owned_and_ollama_is_not_default() -> None:
    registry = ProviderRegistry(include_fake=True)
    rows = {(row.provider_id, row.model_id) for row in registry.capabilities()}
    assert ("fake", "fake-v1") in rows
    assert ("deepinfra", DEEPINFRA_MODEL_ID) in rows
    assert ("local_openai", LOCAL_OPENAI_MODEL_ID) in rows
    assert all((OPENAI_PROVIDER_ID, model) in rows for model in OPENAI_MODEL_IDS)
    assert (CODEX_CLI_PROVIDER_ID, "default") in rows
    assert any(provider == "grok" for provider, _ in rows)
    assert not any(provider == "ollama" for provider, _ in rows)
    with pytest.raises(ProviderUnavailable):
        registry.resolve("deepinfra", "not-the-server-model")


@pytest.mark.asyncio
async def test_deepinfra_uses_ephemeral_worker_key_and_typed_output() -> None:
    sentinel = "deepinfra-test-secret"
    transport = _Transport()
    provider = DeepInfraProvider(api_key_resolver=lambda: sentinel, transport=transport)
    output = await provider.generate(_request(provider="deepinfra", model=DEEPINFRA_MODEL_ID), _assets())
    assert output.positive == "typed prompt"
    assert transport.headers[0]["Authorization"] == f"Bearer {sentinel}"
    assert sentinel not in repr(provider)
    assert sentinel not in str(provider.capability.model_dump())


@pytest.mark.asyncio
async def test_local_runtime_manager_owns_endpoint_and_never_receives_model_path() -> None:
    class Runtime:
        async def ensure_started(self) -> str:
            return "http://127.0.0.1:8123/v1"

    transport = _Transport()
    provider = LocalOpenAIProvider(runtime_manager=Runtime(), transport=transport)
    await provider.generate(_request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID), _assets())
    assert transport.urls == ["http://127.0.0.1:8123/v1/chat/completions"]
    assert all("gguf" not in str(headers).lower() for headers in transport.headers)
    assert "command" not in str(provider.capability.model_dump()).lower()


@pytest.mark.asyncio
async def test_local_qwen_recovers_one_json_object_from_content_or_reasoning_only() -> None:
    # local runtime may return prose in content and place the final object in the
    # llama.cpp reasoning_content channel even when response_format is strict.
    response = {
        "choices": [
            {
                "message": {
                    "content": "I will prepare the requested studio prompt.",
                    "reasoning_content": (
                        "internal trace omitted {\"positive\":\"cinematic portrait\","
                        "\"negative\":\"watermark\",\"notes\":[],\"suggestions\":[]}"
                    ),
                }
            }
        ]
    }
    transport = _RawTransport(response)
    provider = LocalOpenAIProvider(transport=transport)
    output = await provider.generate(
        _request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID),
        _assets(),
    )
    assert output.positive == "cinematic portrait"
    assert "reasoning_content" not in output.model_dump(mode="json")
    payload = transport.payloads[0]
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert "JSON object" in payload["messages"][0]["content"]
    assert "JSON object" in payload["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_local_json_recovery_never_reinterprets_plaintext_and_deepinfra_stays_strict() -> None:
    body = {"choices": [{"message": {"content": "positive: cinematic portrait"}}]}
    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await LocalOpenAIProvider(transport=_RawTransport(body)).generate(
            _request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID),
            _assets(),
        )
    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await DeepInfraProvider(
            api_key_resolver=lambda: "deepinfra-test-secret",
            transport=_RawTransport(body),
        ).generate(
            _request(provider="deepinfra", model=DEEPINFRA_MODEL_ID),
            _assets(),
        )


@pytest.mark.asyncio
async def test_local_truncated_finish_reason_is_rejected_without_retry() -> None:
    transport = _RawTransport(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "content": json.dumps(
                            {
                                "positive": "truncated",
                                "negative": "",
                                "notes": [],
                                "suggestions": [],
                            }
                        )
                    },
                }
            ]
        }
    )
    provider = LocalOpenAIProvider(transport=transport)
    with pytest.raises(ProviderUnavailable, match="invalid typed response|truncated"):
        await provider.generate(
            _request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID),
            _assets(),
        )
    # The injected transport is single-shot and the production local config
    # uses the same one-attempt policy; a length-truncated response is never
    # silently retried or repaired.
    assert len(transport.payloads) == 1


@pytest.mark.asyncio
async def test_h3_schema_is_strict_recursive_and_typed_output_is_validated() -> None:
    content = _fake_content("base", "T2VA", "a safe director brief", ()).model_dump(mode="json")
    transport = _Transport(body=content)
    provider = LocalOpenAIProvider(transport=transport)
    request = _request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID, media="video", purpose="h3_base").model_copy(update={"h3_mode": "T2VA"})
    output = await provider.generate(request, _assets("video", "h3_base"))
    assert output.structured_content and output.structured_content["kind"] == "h3_base"
    schema = transport.payloads[0]["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    for nested in schema.get("$defs", {}).values():
        if nested.get("type") == "object":
            assert nested["additionalProperties"] is False
            assert set(nested["required"]) == set(nested["properties"])


@pytest.mark.asyncio
async def test_provider_cancel_and_response_size_are_mapped_without_raw_errors() -> None:
    cancel = asyncio.Event()
    provider = LocalOpenAIProvider(transport=_Transport(delay=2.0))
    task = asyncio.create_task(provider.generate(_request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID), _assets(), cancel))
    await asyncio.sleep(0.01)
    cancel.set()
    with pytest.raises(asyncio.CancelledError):
        await task

    oversized = LocalOpenAIProvider(transport=_Transport(raw_size=1000), max_output_bytes=100)
    with pytest.raises(ProviderUnavailable, match="size limit"):
        await oversized.generate(_request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID), _assets())


def test_legacy_ollama_requires_explicit_compatibility_injection() -> None:
    provider = OllamaProvider()
    assert not any(row.provider_id == "ollama" for row in ProviderRegistry().capabilities())
    assert any(row.provider_id == "ollama" for row in ProviderRegistry(ollama=provider).capabilities())


def test_prompt_request_cloud_policy_is_required_and_round_trips() -> None:
    registry = ProviderRegistry(include_fake=True)
    with pytest.raises(ProviderUnavailable, match="external egress"):
        registry.validate_request(PromptRequest(provider_id="deepinfra", model_id=DEEPINFRA_MODEL_ID, purpose="image_prompt", request="a safe studio portrait", idempotency_key="policy-test-0001"))
    with pytest.raises(ProviderUnavailable, match="positive"):
        registry.validate_request(PromptRequest(provider_id="deepinfra", model_id=DEEPINFRA_MODEL_ID, purpose="image_prompt", request="a safe studio portrait", external_egress_approved=True, idempotency_key="policy-test-0002"))
    with pytest.raises(ProviderUnavailable, match="not allowed"):
        registry.validate_request(PromptRequest(provider_id="fake", model_id=FAKE_MODEL_ID, purpose="image_prompt", request="a safe studio portrait", external_egress_approved=True, idempotency_key="policy-test-0003"))
    request = _request(provider="deepinfra", model=DEEPINFRA_MODEL_ID)
    hydrated = PromptRequest.model_validate(request.model_dump(mode="json"))
    assert hydrated.external_egress_approved is True
    assert hydrated.max_cost_micros == DEEPINFRA_DEFAULT_MAX_COST_MICROS


@pytest.mark.asyncio
async def test_local_natural_intent_message_contract_enumerates_exact_output_fields() -> None:
    transport = _Transport()
    provider = LocalOpenAIProvider(transport=transport)
    request = _request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID)
    await provider.generate(request, _assets())
    for message in (transport.payloads[0]["messages"][0], transport.payloads[0]["messages"][-1]):
        contract = message["content"]
        assert "top-level keys exactly {positive, negative, notes, suggestions}" in contract
        assert "positive and negative are non-empty strings" in contract
        assert "notes and suggestions are arrays containing at least one non-empty string" in contract
        assert "Do not add any other key" in contract
    schema = transport.payloads[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["positive"]["minLength"] == 1
    assert schema["properties"]["negative"]["minLength"] == 1
    for field in ("notes", "suggestions"):
        assert schema["properties"][field]["minItems"] == 1
        assert schema["properties"][field]["items"]["minLength"] == 1
    examples = [message for message in transport.payloads[0]["messages"] if message["role"] == "assistant"]
    assert examples
    example = json.loads(examples[0]["content"])
    assert example["notes"] and all(isinstance(item, str) and item for item in example["notes"])
    assert example["suggestions"] and all(isinstance(item, str) and item for item in example["suggestions"])


@pytest.mark.asyncio
async def test_deepinfra_budget_gate_is_before_transport_and_max_tokens_is_fixed() -> None:
    sufficient_transport = _Transport()
    sufficient = DeepInfraProvider(api_key_resolver=lambda: "deepinfra-test-secret", transport=sufficient_transport)
    request = _request(provider="deepinfra", model=DEEPINFRA_MODEL_ID)
    await sufficient.generate(request, _assets())
    assert sufficient_transport.payloads[0]["max_tokens"] == DEEPINFRA_DEFAULT_MAX_TOKENS

    underbudget_transport = _RawTransport({})
    underbudget = DeepInfraProvider(
        api_key_resolver=lambda: "deepinfra-test-secret",
        transport=underbudget_transport,
        extra_body={"max_tokens": 1},
    )
    with pytest.raises(ProviderUnavailable, match="approved cost budget"):
        await underbudget.generate(request.model_copy(update={"max_cost_micros": 1}), _assets())
    assert underbudget_transport.payloads == []


@pytest.mark.asyncio
async def test_registry_dynamic_readiness_blocks_new_but_exact_replay_survives() -> None:
    ready = True
    provider = DeepInfraProvider(api_key_resolver=lambda: "deepinfra-test-secret", transport=_Transport())
    registry = ProviderRegistry(
        deepinfra=provider,
        availability_callback=lambda provider_id: ready if provider_id == "deepinfra" else True,
    )
    store = InMemoryPromptStore(providers=registry)
    scope = _scope()
    request = _request(provider="deepinfra", model=DEEPINFRA_MODEL_ID)
    first = await store.create_job(scope, request)
    ready = False
    replay = await store.create_job(scope, request)
    assert replay.job_id == first.job_id
    with pytest.raises(ProviderUnavailable, match="unavailable"):
        await store.create_job(scope, request.model_copy(update={"idempotency_key": "policy-new-job-01"}))


def test_deepinfra_capability_allows_video_prompt_planning_with_cloud_policy() -> None:
    provider = DeepInfraProvider(api_key_resolver=lambda: "deepinfra-test-secret", transport=_Transport())
    capability = provider.capability_for(DEEPINFRA_MODEL_ID)
    assert "video" in capability.media
    request = _request(provider="deepinfra", model=DEEPINFRA_MODEL_ID, media="video", purpose="video_prompt")
    registry = ProviderRegistry(deepinfra=provider)
    assert "video" in registry.validate_request(request).media


@pytest.mark.asyncio
async def test_reuse_requires_fresh_deepinfra_consent_and_budget() -> None:
    provider = DeepInfraProvider(api_key_resolver=lambda: "deepinfra-test-secret", transport=_Transport())
    store = InMemoryPromptStore(providers=ProviderRegistry(deepinfra=provider))
    scope = _scope()
    original = _request(provider="deepinfra", model=DEEPINFRA_MODEL_ID)
    created = await store.create_job(scope, original)
    completed = await store.process_job(scope, created.job_id)
    assert completed.status == "succeeded"
    revision = store.drafts[completed.draft_id].revisions[-1]
    before = len(store.jobs)

    with pytest.raises(ProviderUnavailable, match="external egress approval"):
        await store.reuse_revision(
            scope,
            revision.revision_id,
            idempotency_key="reuse-cloud-no-consent-01",
        )
    assert len(store.jobs) == before

    renewed = await store.reuse_revision(
        scope,
        revision.revision_id,
        idempotency_key="reuse-cloud-renewed-01",
        external_egress_approved=True,
        max_cost_micros=DEEPINFRA_DEFAULT_MAX_COST_MICROS,
    )
    assert renewed.request.external_egress_approved is True
    assert renewed.request.max_cost_micros == DEEPINFRA_DEFAULT_MAX_COST_MICROS


@pytest.mark.asyncio
async def test_reuse_local_and_fake_defaults_keep_egress_disabled() -> None:
    store = InMemoryPromptStore()
    scope = _scope()
    original = PromptRequest(
        purpose="image_prompt",
        provider_id="fake",
        model_id=FAKE_MODEL_ID,
        request="a safe studio portrait",
        idempotency_key="reuse-fake-source-01",
    )
    created = await store.create_job(scope, original)
    completed = await store.process_job(scope, created.job_id)
    revision = store.drafts[completed.draft_id].revisions[-1]
    reused = await store.reuse_revision(scope, revision.revision_id, idempotency_key="reuse-fake-new-01")
    assert reused.request.external_egress_approved is False
    assert reused.request.max_cost_micros is None
