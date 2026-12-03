from __future__ import annotations

from typing import Any

import pytest

from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import (
    DEEPINFRA_DEFAULT_MAX_COST_MICROS,
    DEEPINFRA_MODEL_ID,
    GROK_MODEL_ID,
    GROK_PROVIDER_ID,
    InMemoryPromptStore,
    OPENAI_PROVIDER_ID,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderRefused,
    ProviderRegistry,
    ProviderUnavailable,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _capability(*, provider_id: str, model_id: str, **updates: Any) -> ProviderCapability:
    values: dict[str, Any] = {
        "provider_id": provider_id,
        "model_id": model_id,
        "label": provider_id,
        "provider_label": provider_id,
        "public_provider_id": f"llp_{provider_id}",
        "public_model_id": f"lmd_{model_id[:12]}",
        "provider_kind": "remote_api",
        "requires_credential": True,
        "requires_external_egress": True,
        "managed_runtime": False,
        "supports_cost_budget": provider_id == "deepinfra",
        "status": "available",
        "enabled": True,
        "media": ("image", "video", "improve", "canvas"),
    }
    values.update(updates)
    return ProviderCapability.model_validate(values)


class _StubProvider:
    def __init__(self, capability: ProviderCapability, *, error: Exception | None = None, positive: str = "ok") -> None:
        self.capability = capability
        self.error = error
        self.positive = positive
        self.calls = 0

    async def generate(self, request: PromptRequest, assets: Any, cancel: Any = None) -> PromptOutput:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return PromptOutput(positive=self.positive, negative="", notes=[], suggestions=[])


def _store(openai: _StubProvider, grok: _StubProvider, deepinfra: _StubProvider | None = None) -> InMemoryPromptStore:
    return InMemoryPromptStore(
        providers=ProviderRegistry(
            openai=openai,
            grok=grok,
            deepinfra=deepinfra,
            availability_callback=lambda _provider_id: True,
        )
    )


@pytest.mark.asyncio
async def test_refusal_fallback_switches_to_grok_and_records_used_provider() -> None:
    openai = _StubProvider(
        _capability(provider_id=OPENAI_PROVIDER_ID, model_id="gpt-5.6-sol", supports_cost_budget=False, media=("image", "improve", "canvas")),
        error=ProviderRefused("provider refused the request"),
    )
    grok = _StubProvider(_capability(provider_id=GROK_PROVIDER_ID, model_id=GROK_MODEL_ID, supports_cost_budget=False), positive="from grok")
    store = _store(openai, grok)
    scope = _scope()
    created = await store.create_job(
        scope,
        PromptRequest.model_validate({
            "provider_id": OPENAI_PROVIDER_ID,
            "model_id": "gpt-5.6-sol",
            "request": "an erotic studio portrait",
            "purpose": "image_prompt",
            "external_egress_approved": True,
            "idempotency_key": "refusal-fallback-grok-01",
        }),
    )
    completed = await store.process_job(scope, created.job_id)
    assert completed.status == "succeeded"
    revision = store.drafts[completed.draft_id].revisions[-1]
    assert revision.provider_id == GROK_PROVIDER_ID
    assert revision.model_id == GROK_MODEL_ID
    assert openai.calls == 1
    assert grok.calls == 1
    assert any("switched after refusal" in note for note in revision.output.notes)


@pytest.mark.asyncio
async def test_refusal_fallback_off_keeps_original_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_LLM_REFUSAL_FALLBACK", "0")
    openai = _StubProvider(
        _capability(provider_id=OPENAI_PROVIDER_ID, model_id="gpt-5.6-sol", supports_cost_budget=False, media=("image", "improve", "canvas")),
        error=ProviderRefused("provider refused the request"),
    )
    grok = _StubProvider(_capability(provider_id=GROK_PROVIDER_ID, model_id=GROK_MODEL_ID, supports_cost_budget=False), positive="from grok")
    store = _store(openai, grok)
    scope = _scope()
    created = await store.create_job(
        scope,
        PromptRequest.model_validate({
            "provider_id": OPENAI_PROVIDER_ID,
            "model_id": "gpt-5.6-sol",
            "request": "an erotic studio portrait",
            "purpose": "image_prompt",
            "external_egress_approved": True,
            "idempotency_key": "refusal-fallback-off-01",
        }),
    )
    completed = await store.process_job(scope, created.job_id)
    assert completed.status == "failed"
    assert completed.error_code == "provider_refused"
    assert grok.calls == 0


@pytest.mark.asyncio
async def test_unavailable_does_not_fallback_and_budget_is_not_invented() -> None:
    openai = _StubProvider(
        _capability(provider_id=OPENAI_PROVIDER_ID, model_id="gpt-5.6-sol", supports_cost_budget=False, media=("image", "improve", "canvas")),
        error=ProviderUnavailable("provider is unavailable"),
    )
    grok = _StubProvider(_capability(provider_id=GROK_PROVIDER_ID, model_id=GROK_MODEL_ID, supports_cost_budget=False), positive="from grok")
    deepinfra = _StubProvider(
        _capability(provider_id="deepinfra", model_id=DEEPINFRA_MODEL_ID, supports_cost_budget=True),
        positive="from deepinfra",
    )
    store = _store(openai, grok, deepinfra)
    scope = _scope()
    created = await store.create_job(
        scope,
        PromptRequest.model_validate({
            "provider_id": OPENAI_PROVIDER_ID,
            "model_id": "gpt-5.6-sol",
            "request": "a studio portrait",
            "purpose": "image_prompt",
            "external_egress_approved": True,
            "idempotency_key": "refusal-fallback-unavailable-01",
        }),
    )
    completed = await store.process_job(scope, created.job_id)
    assert completed.status == "failed"
    assert completed.error_code == "provider_unavailable"
    assert grok.calls == 0
    assert deepinfra.calls == 0
    assert DEEPINFRA_DEFAULT_MAX_COST_MICROS > 0
