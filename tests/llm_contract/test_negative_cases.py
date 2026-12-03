from __future__ import annotations

import pytest
from aiohttp import ClientSession
from jsonschema import Draft202012Validator

from packages.contracts.validate import (
    validate_assistant_capability_semantics,
    validate_prompt_generation_job_semantics,
    validate_workflow_proposal_semantics,
)
from tests.fake_llm import FakeLlmServer, HttpFakeLlmProviderAdapter, MalformedProviderOutput, ProviderAdapterError, ProviderTimeout
from tests.fake_llm.harness import AssistantHarness
from tests.llm_contract.test_llm_e2e import request, schema


@pytest.mark.asyncio
async def test_unknown_capability_provider_and_model_are_rejected() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        harness = AssistantHarness(adapter)
        with pytest.raises(ValueError, match="unknown"):
            await harness.generate(request(required_capabilities=["structured_output", "not_registered"]))
        with pytest.raises(ValueError, match="unknown"):
            await harness.generate(request(provider_id="llp_cccccccccccc", model_id="lmd_cccccccccccc"))
        bad_versions = request(idempotency_key="llm-unknown-version-01")
        bad_versions["version_refs"]["system_instruction"]["system_instruction_version_id"] = "siv_bbbbbbbbbbbb"
        with pytest.raises(ProviderAdapterError, match="allowlisted"):
            await harness.generate(bad_versions)
        bad_checksum = request(idempotency_key="llm-bad-version-checksum-01")
        bad_checksum["version_refs"]["few_shot_set"]["checksum"] = "f" * 64
        with pytest.raises(ProviderAdapterError, match="checksum"):
            await harness.generate(bad_checksum)


@pytest.mark.asyncio
@pytest.mark.parametrize("patch", [
    {"raw_graph": {"1": {"class_type": "SaveImage"}}},
    {"filesystem_path": "C:/private/model.safetensors"},
    {"secret": "do-not-send"},
    {"intent": "../private/prompt.txt"},
])
async def test_raw_graph_absolute_path_and_secret_are_rejected(patch: dict) -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        bad = request(idempotency_key="llm-forbidden-negative-01")
        bad.update(patch)
        harness = AssistantHarness(adapter)
        with pytest.raises(ValueError, match="forbidden"):
            await harness.generate(bad)


@pytest.mark.asyncio
async def test_cross_scope_is_rejected_before_provider_egress() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        harness = AssistantHarness(adapter)
        with pytest.raises(PermissionError, match="cross-scope"):
            await harness.generate(request(project_id="prj_bbbbbbbbbbbb"))
        assert server.state.generations == {}


@pytest.mark.asyncio
async def test_malformed_output_timeout_and_target_cancel() -> None:
    async with FakeLlmServer(delay_seconds=0.01) as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        malformed = await adapter.submit(request(idempotency_key="llm-malformed-01", fake_scenario="malformed"))
        with pytest.raises(MalformedProviderOutput):
            await adapter.wait(malformed["generation_id"])

        timed = await adapter.submit(request(idempotency_key="llm-timeout-01", fake_scenario="timeout", delay_seconds=0.01))
        with pytest.raises(ProviderTimeout):
            await adapter.wait(timed["generation_id"], timeout_seconds=0.03)
        assert (await adapter.get(timed["generation_id"]))["status"] == "cancelled"

        delayed = await adapter.submit(request(idempotency_key="llm-cancel-01", delay_seconds=1.0))
        cancelled = await adapter.cancel(delayed["generation_id"])
        assert cancelled["status"] == "cancelled"


@pytest.mark.asyncio
async def test_fake_http_rejects_unknown_public_payload_without_fallback() -> None:
    async with FakeLlmServer() as server, ClientSession() as client:
        payload = HttpFakeLlmProviderAdapter._provider_payload(request())
        payload["required_capabilities"] = ["mystery_tool"]
        response = await client.post(server.url + "/v1/generations", json=payload)
        assert response.status == 400
        assert server.state.generations == {}


@pytest.mark.asyncio
async def test_media_purpose_mismatch_and_idempotency_payload_conflict_are_rejected() -> None:
    async with FakeLlmServer(delay_seconds=0.2) as server, ClientSession() as client:
        mismatched = HttpFakeLlmProviderAdapter._provider_payload(
            request(media="video", purpose="image_prompt", idempotency_key="llm-purpose-mismatch-01")
        )
        response = await client.post(server.url + "/v1/generations", json=mismatched)
        assert response.status == 400

        first = HttpFakeLlmProviderAdapter._provider_payload(request(idempotency_key="llm-conflict-01"))
        assert (await client.post(server.url + "/v1/generations", json=first)).status == 202
        different = {**first, "intent": "different payload"}
        conflict = await client.post(server.url + "/v1/generations", json=different)
        assert conflict.status == 409
        assert (await conflict.json())["error"]["code"] == "idempotency_conflict"


def test_wrong_opaque_prefixes_and_unknown_fields_fail_shapes() -> None:
    version = {
        "system_instruction": {"system_instruction_version_id": "fsv_aaaaaaaaaaaa", "version": 1, "checksum": "0" * 64},
        "few_shot_set": {"few_shot_set_version_id": "fsv_aaaaaaaaaaaa", "version": 1, "checksum": "1" * 64},
        "output_format": {"output_format_version_id": "ofv_aaaaaaaaaaaa", "version": 1, "checksum": "2" * 64, "purpose": "image_prompt"},
    }
    assert list(Draft202012Validator(schema("assistant-version-refs.schema.json")).iter_errors(version))
    capability = {
        "provider_id": "llp_aaaaaaaaaaaa", "server_issued": True, "label": "fake", "kind": "fake", "enabled": True,
        "models": [{"model_id": "lmd_aaaaaaaaaaaa", "server_issued": True, "verification": "fake", "label": "fake", "capabilities": ["unknown"], "enabled": True}],
        "evidence": {"verification": "fake", "source": "runtime"},
    }
    assert list(Draft202012Validator(schema("assistant-capability.schema.json")).iter_errors(capability))


@pytest.mark.asyncio
async def test_capability_version_refs_require_labels_and_exact_purpose_coverage() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        capability = (await adapter.capabilities())[0]
    assert validate_assistant_capability_semantics(capability) == []
    unlabeled = {**capability, "version_refs": [dict(value) for value in capability["version_refs"]]}
    unlabeled["version_refs"][0] = {
        **unlabeled["version_refs"][0],
        "system_instruction": {key: value for key, value in unlabeled["version_refs"][0]["system_instruction"].items() if key != "label"},
    }
    assert list(Draft202012Validator(schema("assistant-capability.schema.json")).iter_errors(unlabeled))
    incomplete = {**capability, "version_refs": capability["version_refs"][:-1]}
    assert validate_assistant_capability_semantics(incomplete)


def test_workflow_proposal_semantics_reject_run_before_confirm_and_duplicate_diff() -> None:
    proposal = {
        "workflow_proposal_id": "wfp_aaaaaaaaaaaa", "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
        "prompt_revision_id": "prv_aaaaaaaaaaaa", "workflow_selector_id": "wsl_aaaaaaaaaaaa", "operation": "generate",
        "status": "validated", "semantic_diff": [
            {"field": "seed", "name": "seed", "before": 1, "after": 2},
            {"field": "seed", "name": "seed", "before": 2, "after": 3},
        ], "proposal_checksum": "0" * 64, "confirmed_by": None, "confirmed_at": None, "rejection_reason": None,
        "compose_plan_id": "cmp_aaaaaaaaaaaa", "batch_id": None, "run_ids": ["run_aaaaaaaaaaaa"],
        "created_at": "2026-08-08T00:00:00Z", "updated_at": "2026-08-08T00:00:00Z",
    }
    errors = validate_workflow_proposal_semantics(proposal)
    assert any("before confirm" in error for error in errors)
    assert any("duplicate semantic diff" in error for error in errors)


def test_succeeded_job_without_typed_draft_result_is_semantically_rejected() -> None:
    assert validate_prompt_generation_job_semantics({"status": "succeeded", "prompt_draft_id": None, "error": None})
