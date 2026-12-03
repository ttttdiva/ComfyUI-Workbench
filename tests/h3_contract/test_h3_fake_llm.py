from __future__ import annotations

import pytest

from packages.contracts.validate import validate_h3_prompt_semantics
from tests.fake_llm import FakeLlmServer, HttpFakeLlmProviderAdapter
from tests.llm_contract.test_llm_e2e import request, version_refs


def _request(purpose: str, *, key: str, provider: str = "llp_aaaaaaaaaaaa", model: str = "lmd_aaaaaaaaaaaa") -> dict:
    return request(
        provider_id=provider,
        model_id=model,
        media="video",
        purpose=purpose,
        intent="Create a safe cinematic scene with synchronized sound.",
        context_refs=[],
        required_capabilities=["structured_output", "system_instruction", "few_shot", "output_format", purpose],
        version_refs=version_refs(purpose),
        idempotency_key=key,
    )


@pytest.mark.asyncio
async def test_h3_fake_uses_separate_versioned_base_and_reference_payloads() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        base_job = await adapter.submit(_request("h3_base", key="h3-base-evidence-01"))
        base = await adapter.wait(base_job["generation_id"])
        reference_job = await adapter.submit(_request("h3_reference", key="h3-ref-evidence-01"))
        reference = await adapter.wait(reference_job["generation_id"])

        assert validate_h3_prompt_semantics(base) == []
        assert validate_h3_prompt_semantics(reference) == []
        base_evidence = await adapter.evidence(base_job["generation_id"])
        reference_evidence = await adapter.evidence(reference_job["generation_id"])
        assert base_evidence["system_instruction_profile"] == "h3_base"
        assert base_evidence["few_shot_profile"] == "h3_base"
        assert reference_evidence["system_instruction_profile"] == "h3_reference"
        assert reference_evidence["few_shot_profile"] == "h3_reference"
        assert base_evidence["exact_output_format"] == reference_evidence["exact_output_format"] == "plain_text"


@pytest.mark.asyncio
async def test_h3_fake_provider_swap_preserves_typed_output_contract() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        first = await adapter.submit(_request("h3_base", key="h3-provider-a-01"))
        second = await adapter.submit(_request(
            "h3_base", key="h3-provider-b-01", provider="llp_bbbbbbbbbbbb", model="lmd_bbbbbbbbbbbb",
        ))
        assert validate_h3_prompt_semantics(await adapter.wait(first["generation_id"])) == []
        assert validate_h3_prompt_semantics(await adapter.wait(second["generation_id"])) == []
        evidence = await adapter.evidence(second["generation_id"])
        assert (evidence["provider_id"], evidence["model_id"]) == ("llp_bbbbbbbbbbbb", "lmd_bbbbbbbbbbbb")
