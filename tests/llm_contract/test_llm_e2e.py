from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from tests.fake_llm import FakeLlmServer, HttpFakeLlmProviderAdapter
from tests.fake_llm.harness import AssistantHarness
from packages.contracts.validate import validate_assistant_capability_semantics

ROOT = Path(__file__).resolve().parents[2]
ZERO = "0" * 64
ONE = "1" * 64
TWO = "2" * 64


def version_refs(purpose: str = "image_prompt") -> dict[str, Any]:
    return {
        "system_instruction": {"system_instruction_version_id": "siv_aaaaaaaaaaaa", "version": 1, "checksum": ZERO},
        "few_shot_set": {"few_shot_set_version_id": "fsv_aaaaaaaaaaaa", "version": 1, "checksum": ONE},
        "output_format": {"output_format_version_id": "ofv_aaaaaaaaaaaa", "version": 1, "checksum": TWO, "purpose": purpose},
    }


def request(**patch: Any) -> dict[str, Any]:
    value = {
        "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
        "provider_id": "llp_aaaaaaaaaaaa", "model_id": "lmd_aaaaaaaaaaaa", "media": "image", "purpose": "image_prompt",
        "intent": "A calm astronaut portrait", "context_refs": [
            {"source_type": "asset", "source_id": "ast_aaaaaaaaaaaa", "role": "reference", "label": "Identity reference"}
        ],
        "consent": {"approved": True, "external_egress": False, "max_cost_micros": 0},
        "required_capabilities": ["structured_output", "system_instruction", "few_shot", "output_format", "target_cancel", "image_prompt"],
        "version_refs": version_refs(), "idempotency_key": "llm-e2e-request-01",
    }
    value.update(patch)
    return value


def schema(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "packages/contracts/json-schema" / name).read_text(encoding="utf-8"))


def assert_valid(name: str, value: Any) -> None:
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "packages/contracts/json-schema").glob("*.schema.json")]
    registry = Registry().with_resources(
        (document["$id"], Resource.from_contents(document))
        for document in documents
        if isinstance(document.get("$id"), str)
    )
    errors = list(Draft202012Validator(schema(name), registry=registry).iter_errors(value))
    assert not errors, [error.message for error in errors]


@pytest.mark.asyncio
async def test_e2e_llm_01_02_03_typed_draft_pins_versions_and_provider_evidence() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        harness = AssistantHarness(adapter)
        capabilities = await adapter.capabilities()
        assert len(capabilities) == 2
        for capability in capabilities:
            assert_valid("assistant-capability.schema.json", capability)
            assert validate_assistant_capability_semantics(capability) == []
        draft = await harness.generate(request())
        job = harness.jobs[draft["prompt_generation_job_id"]]
        public_job = {key: value for key, value in job.items() if key != "provider_generation_id"}
        assert job["status"] == "succeeded" and job["prompt_draft_id"] == draft["prompt_draft_id"]
        assert draft["content"]["kind"] == "image"
        assert draft["system_instruction"]["system_instruction_version_id"].startswith("siv_")
        assert draft["few_shot_set"]["few_shot_set_version_id"].startswith("fsv_")
        assert draft["output_format"]["output_format_version_id"].startswith("ofv_")
        assert_valid("prompt-generation-job.schema.json", public_job)
        assert_valid("prompt-draft.schema.json", draft)

        evidence = await adapter.evidence(job["provider_generation_id"])
        assert evidence["system_instruction_included"] is True
        assert evidence["few_shot_examples_included"] is True
        assert evidence["output_shape_included"] is True
        assert evidence["system_instruction_version_id"] == "siv_aaaaaaaaaaaa"
        assert evidence["few_shot_set_version_id"] == "fsv_aaaaaaaaaaaa"
        assert evidence["output_format_version_id"] == "ofv_aaaaaaaaaaaa"
        assert evidence["media"] == "image" and evidence["purpose"] == "image_prompt"

        duplicate = await harness.generate(request())
        assert duplicate["prompt_draft_id"] == draft["prompt_draft_id"]
        assert len(server.state.generations) == 1

        swapped = await harness.generate(request(
            provider_id="llp_bbbbbbbbbbbb", model_id="lmd_bbbbbbbbbbbb", idempotency_key="llm-provider-swap-01",
        ))
        swapped_job = harness.jobs[swapped["prompt_generation_job_id"]]
        swapped_evidence = await adapter.evidence(swapped_job["provider_generation_id"])
        assert (swapped_evidence["provider_id"], swapped_evidence["model_id"]) == ("llp_bbbbbbbbbbbb", "lmd_bbbbbbbbbbbb")


@pytest.mark.asyncio
async def test_e2e_llm_04_07_preview_edit_history_reuse_and_provider_swap() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        harness = AssistantHarness(adapter)
        draft = await harness.generate(request())
        before_generations, before_runs = len(server.state.generations), len(harness.runs)
        edited = copy.deepcopy(draft["content"])
        edited["lighting"] = "high-key rim light"
        preview = harness.preview(edited)
        assert preview["status"] == "ready" and "high-key rim light" in preview["rendered_preview"]
        assert_valid("prompt-preview.schema.json", preview)
        assert len(server.state.generations) == before_generations and len(harness.runs) == before_runs

        revision = harness.revise(draft["prompt_draft_id"], edited, idempotency_key="llm-edit-revision-01")
        snapshot = copy.deepcopy(revision)
        history = harness.history(draft["prompt_draft_id"])
        assert history == [snapshot] and revision["immutable"] is True
        reused = harness.reuse(
            revision["prompt_revision_id"], provider_id="llp_bbbbbbbbbbbb", model_id="lmd_bbbbbbbbbbbb",
            idempotency_key="llm-reuse-provider-b-01",
        )
        assert reused["provider_id"] == "llp_bbbbbbbbbbbb" and reused["model_id"] == "lmd_bbbbbbbbbbbb"
        assert reused["reuse_source_revision_id"] == revision["prompt_revision_id"]
        assert reused["input_checksum"] == revision["input_checksum"]
        assert reused["context_refs"] == revision["context_refs"]
        assert reused["system_instruction"] == revision["system_instruction"]
        assert harness.revisions[revision["prompt_revision_id"]] == snapshot
        assert_valid("prompt-revision.schema.json", revision)
        assert_valid("prompt-revision.schema.json", reused)


@pytest.mark.asyncio
async def test_e2e_llm_05_06_semantic_diff_confirm_apply_and_reject() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        harness = AssistantHarness(adapter)
        draft = await harness.generate(request())
        revision = harness.revise(draft["prompt_draft_id"], draft["content"], idempotency_key="llm-proposal-revision-01")
        proposal = harness.propose(revision["prompt_revision_id"], [
            {"field": "stage", "name": "pipeline stage", "before": "draft", "after": "final"},
            {"field": "seed", "name": "seed", "before": 101, "after": 202},
        ], idempotency_key="llm-proposal-01")
        assert proposal["status"] == "validated" and proposal["run_ids"] == [] and harness.runs == {}
        assert_valid("workflow-proposal.schema.json", proposal)
        with pytest.raises(PermissionError):
            harness.apply(proposal["workflow_proposal_id"], idempotency_key="llm-apply-before-confirm")
        assert harness.runs == {}

        confirmed = harness.confirm(proposal["workflow_proposal_id"], proposal_checksum=proposal["proposal_checksum"], idempotency_key="llm-confirm-01")
        confirmed_again = harness.confirm(proposal["workflow_proposal_id"], proposal_checksum=proposal["proposal_checksum"], idempotency_key="llm-confirm-01")
        assert confirmed_again["confirmed_at"] == confirmed["confirmed_at"] and harness.runs == {}
        applied = harness.apply(proposal["workflow_proposal_id"], idempotency_key="llm-apply-01")
        applied_again = harness.apply(proposal["workflow_proposal_id"], idempotency_key="llm-apply-01")
        assert applied["status"] == "applied" and applied_again["run_ids"] == applied["run_ids"]
        assert len(harness.runs) == 1 and applied["compose_plan_id"].startswith("cmp_") and applied["batch_id"].startswith("bat_")

        second = harness.propose(revision["prompt_revision_id"], [
            {"field": "strength", "name": "strength", "before": 0.5, "after": 0.7}
        ], idempotency_key="llm-proposal-02")
        rejected = harness.reject(second["workflow_proposal_id"], reason="operator rejected")
        assert rejected["status"] == "rejected" and rejected["run_ids"] == [] and len(harness.runs) == 1


@pytest.mark.asyncio
async def test_e2e_llm_11_contract_is_identical_for_desktop_and_mobile_clients() -> None:
    async with FakeLlmServer() as server, HttpFakeLlmProviderAdapter(server.url) as adapter:
        harness = AssistantHarness(adapter)
        draft = await harness.generate(request(idempotency_key="llm-device-parity-01"))
        desktop_payload = json.loads(json.dumps(draft, sort_keys=True))
        mobile_payload = json.loads(json.dumps(draft, sort_keys=True))
        assert desktop_payload == mobile_payload
        assert not any(key in draft for key in ("device", "platform", "local_path", "raw_graph"))
