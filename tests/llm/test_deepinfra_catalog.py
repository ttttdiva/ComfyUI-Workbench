from __future__ import annotations

import json

import pytest
from generation_studio.deepinfra_catalog import (
    DEEPINFRA_TARGET_MODEL_ID,
    DeepInfraCatalogCache,
    DeepInfraCatalogClient,
    DeepInfraCatalogError,
    deepinfra_public_model_id,
    parse_models_list,
    parse_v1_models,
)
from generation_studio.llm import (
    DEEPINFRA_CURRENT_MODEL_ID,
    DeepInfraProvider,
    PromptAssetLoader,
    PromptRequest,
    ProviderRegistry,
    ProviderUnavailable,
)


class _CatalogTransport:
    def __init__(self, *, rows: list[dict], metadata: dict | None = None) -> None:
        self.rows = rows
        self.metadata = metadata or {}
        self.get_calls = 0
        self.post_payloads: list[dict] = []
        self.fail = False

    async def get_json(self, url: str, **_: object) -> object:
        self.get_calls += 1
        if self.fail:
            raise DeepInfraCatalogError("catalog_timeout")
        if url.endswith("/models/list"):
            return self.rows
        return {"data": self.metadata.get("data", self.rows)}

    async def post_json(self, _url: str, payload: dict, **_: object) -> tuple[int, object]:
        self.post_payloads.append(payload)
        body = {
            "positive": "typed prompt",
            "negative": "",
            "notes": ["note"],
            "suggestions": ["suggestion"],
        }
        return 200, {"choices": [{"message": {"content": json.dumps(body)}}]}


def _scope_record(model_id: str = DEEPINFRA_TARGET_MODEL_ID) -> dict:
    return {
        "model_name": model_id,
        "type": "text-generation",
        "tags": ["reasoning", "structured-output", "json"],
        "max_tokens": 1_048_576,
        "deprecated": None,
        "replaced_by": None,
    }


def test_catalog_parses_both_endpoint_shapes_and_excludes_non_llm_rows() -> None:
    rows = parse_models_list(
        [
            _scope_record(),
            {"model_name": "org/image-generator", "type": "image-generation", "tags": ["image"]},
            {"model_name": "org/embedder", "type": "embedding", "tags": ["embedding"]},
        ]
    )
    assert [row.model_id for row in rows] == [DEEPINFRA_TARGET_MODEL_ID]

    v1 = parse_v1_models(
        {
            "data": [
                {
                    "id": DEEPINFRA_TARGET_MODEL_ID,
                    "metadata": {
                        "context_length": 1_048_576,
                        "max_tokens": 1_048_576,
                        "pricing": {"input_tokens": 0.2, "output_tokens": 0.6},
                        "tags": ["chat", "reasoning"],
                    },
                }
            ]
        }
    )
    assert v1[0].context_length == 1_048_576
    assert v1[0].pricing["input_tokens"] == 0.2


@pytest.mark.asyncio
async def test_cache_ttl_explicit_refresh_stale_and_failure_cooldown() -> None:
    transport = _CatalogTransport(
        rows=[_scope_record()],
        metadata={
            "data": [
                {
                    "id": DEEPINFRA_TARGET_MODEL_ID,
                    "context_length": 1_048_576,
                    "max_tokens": 1_048_576,
                    "pricing": {"input_tokens": 0.2, "output_tokens": 0.6},
                    "tags": ["reasoning", "structured-output", "json"],
                }
            ]
        },
    )
    cache = DeepInfraCatalogCache(
        DeepInfraCatalogClient(transport=transport, api_key_resolver=lambda: "test-key"),
        ttl_seconds=60,
        failure_cooldown_seconds=60,
    )
    fresh = await cache.get()
    assert fresh.status == "fresh"
    assert transport.get_calls == 2

    # A fresh TTL hit does not fetch. A forced refresh bypasses TTL.
    assert (await cache.get()).status == "fresh"
    assert transport.get_calls == 2
    await cache.refresh()
    assert transport.get_calls == 4

    transport.fail = True
    stale = await cache.refresh()
    assert stale.status == "stale"
    assert stale.error_code == "catalog_timeout"
    calls_after_failure = transport.get_calls
    assert (await cache.get()).status == "stale"
    assert transport.get_calls == calls_after_failure
    await cache.refresh()
    assert transport.get_calls == calls_after_failure + 2


@pytest.mark.asyncio
async def test_dynamic_selection_resolves_exact_model_and_payload_and_no_reasoning_guess() -> None:
    target = _scope_record()
    target["tags"] = ["structured-output", "json"]
    transport = _CatalogTransport(
        rows=[target],
        metadata={
            "data": [
                {
                    "id": DEEPINFRA_TARGET_MODEL_ID,
                    "context_length": 1_048_576,
                    "max_tokens": 1_048_576,
                    "pricing": {"input_tokens": 0.2, "output_tokens": 0.6},
                    "tags": ["chat", "vlm", "vision"],
                }
            ]
        },
    )
    cache = DeepInfraCatalogCache(
        DeepInfraCatalogClient(transport=transport, api_key_resolver=lambda: "test-key")
    )
    provider = DeepInfraProvider(
        api_key_resolver=lambda: "test-key",
        catalog=cache,
        transport=transport,
    )
    await provider.refresh_catalog()
    registry = ProviderRegistry(deepinfra=provider)
    public_id = deepinfra_public_model_id(DEEPINFRA_TARGET_MODEL_ID)
    assert registry.resolve_public_model_id("deepinfra", public_id) == DEEPINFRA_TARGET_MODEL_ID

    request = PromptRequest(
        provider_id="deepinfra",
        model_id=DEEPINFRA_TARGET_MODEL_ID,
        purpose="image_prompt",
        request="a safe studio portrait",
        idempotency_key="deepinfra-dynamic-001",
        external_egress_approved=True,
        max_cost_micros=1_000_000,
    )
    await provider.generate(request, PromptAssetLoader().load("image", purpose="image_prompt"))
    payload = transport.post_payloads[-1]
    assert payload["model"] == DEEPINFRA_TARGET_MODEL_ID
    assert payload["max_tokens"] == 4_096
    assert "reasoning_effort" not in payload


@pytest.mark.asyncio
async def test_new_worker_registry_lazy_refreshes_before_dynamic_job_transport() -> None:
    transport = _CatalogTransport(
        rows=[_scope_record()],
        metadata={
            "data": [
                {
                    "id": DEEPINFRA_TARGET_MODEL_ID,
                    "context_length": 1_048_576,
                    "max_tokens": 1_048_576,
                    "pricing": {"input_tokens": 0.2, "output_tokens": 0.6},
                    "tags": ["reasoning", "structured-output", "json"],
                }
            ]
        },
    )
    cache = DeepInfraCatalogCache(
        DeepInfraCatalogClient(transport=transport, api_key_resolver=lambda: "test-key")
    )
    provider = DeepInfraProvider(
        api_key_resolver=lambda: "test-key",
        catalog=cache,
        transport=transport,
    )
    registry = ProviderRegistry(deepinfra=provider, include_fake=True)
    # A fresh worker has not fetched the catalog yet. Its resolver admits only
    # the server-owned DeepInfra adapter; generate() performs the async TTL
    # refresh before any paid transport call.
    assert registry.resolve("deepinfra", DEEPINFRA_TARGET_MODEL_ID) is provider
    request = PromptRequest(
        provider_id="deepinfra",
        model_id=DEEPINFRA_TARGET_MODEL_ID,
        purpose="image_prompt",
        request="a safe studio portrait",
        idempotency_key="deepinfra-worker-lazy-001",
        external_egress_approved=True,
        max_cost_micros=1_000_000,
    )
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
    from generation_studio.llm import InMemoryPromptStore

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    store = InMemoryPromptStore(providers=registry)
    job = await store.create_job(scope, request)
    completed = await store.process_job(scope, job.job_id)
    assert completed.status == "succeeded"
    assert transport.post_payloads[-1]["model"] == DEEPINFRA_TARGET_MODEL_ID


@pytest.mark.asyncio
async def test_removed_model_is_tombstoned_and_unknown_price_fails_closed() -> None:
    future_model = "org/future-text-model"
    first_rows = [_scope_record(), {"model_name": future_model, "type": "text-generation", "tags": ["chat"]}]
    transport = _CatalogTransport(rows=first_rows)
    cache = DeepInfraCatalogCache(
        DeepInfraCatalogClient(transport=transport, api_key_resolver=lambda: "test-key")
    )
    provider = DeepInfraProvider(catalog=cache, transport=transport, api_key_resolver=lambda: "test-key")
    await provider.refresh_catalog()
    assert any(row.model_id == future_model and row.enabled for row in provider.capabilities())

    transport.rows = [_scope_record()]
    transport.metadata = {"data": [_scope_record()]}
    await provider.refresh_catalog(force=True)
    tombstone = next(row for row in provider.capabilities() if row.model_id == future_model)
    assert tombstone.enabled is False
    assert tombstone.status == "unavailable"

    # The target has no pricing in this fixture; unknown future pricing must
    # stop before any paid transport call.
    target_request = PromptRequest(
        provider_id="deepinfra",
        model_id=DEEPINFRA_CURRENT_MODEL_ID,
        purpose="image_prompt",
        request="a safe studio portrait",
        idempotency_key="deepinfra-unknown-price-001",
        external_egress_approved=True,
        max_cost_micros=1_000_000,
    )
    with pytest.raises(ProviderUnavailable, match="pricing|cost budget"):
        await provider.generate(target_request, PromptAssetLoader().load("image", purpose="image_prompt"))
    assert not transport.post_payloads
