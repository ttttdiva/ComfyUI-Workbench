from __future__ import annotations

import asyncio
import hashlib

import pytest

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.h3 import (
    H3_BASE_GUIDE_SHA256,
    H3Store,
    h3_prompt_knowledge_content,
    h3_prompt_knowledge_lineage,
)
from generation_studio.llm import (
    InMemoryPromptStore,
    PromptCompiler,
    PromptGuideLineage,
    PromptRequest,
    ProviderUnavailable,
)

SCOPE = ScopeContext(
    principal_id="prn_h3_guide_0001",
    session_id="ses_h3_guide_0001",
    workspace_id="wsp_h3_guide_0001",
    project_id="prj_h3_guide_0001",
    role=MembershipRole.EDITOR,
)


def run(coro):
    return asyncio.run(coro)


def test_bundled_h3_guides_match_the_pinned_official_hashes() -> None:
    for kind, expected in (
        ("base", H3_BASE_GUIDE_SHA256),
        ("reference", "1e574f356716ad55612247ffb7bbccbcdb484ad96599d63c7dca1af186b1fab7"),
    ):
        content = h3_prompt_knowledge_content(kind)
        assert hashlib.sha256(content.encode("utf-8")).hexdigest() == expected
        lineage = PromptGuideLineage.model_validate(h3_prompt_knowledge_lineage(kind))
        assert lineage.guide_checksum == expected
        assert lineage.generic_only is True


def test_h3_create_job_pins_official_lineage_without_a_prompt_knowledge_store() -> None:
    prompt_store = InMemoryPromptStore()
    h3 = H3Store(prompt_store)

    job = run(
        h3.create_job(
            SCOPE,
            natural_request="A baker opens a quiet street bakery before sunrise.",
            purpose="h3_base",
            provider_id="fake",
            model_id="fake-v1",
            mode="T2VA",
            idempotency_key="h3-bundled-guide-01",
        )
    )
    prompt_job = prompt_store.jobs[job.prompt_generation_job_id]
    lineage = PromptGuideLineage.model_validate(h3_prompt_knowledge_lineage("base"))
    assert prompt_job.request.knowledge_profile_id == lineage.profile_id
    assert prompt_job.request.guide_id == lineage.guide_id
    assert prompt_job.request.guide_revision_id == lineage.guide_revision_id
    assert prompt_job.request.guide_checksum == lineage.guide_checksum


def test_prompt_store_compiles_bundled_h3_guide_without_mutable_knowledge_store() -> None:
    store = InMemoryPromptStore()
    request = PromptRequest(
        media="video",
        purpose="h3_base",
        h3_mode="T2VA",
        request="A baker opens a quiet street bakery before sunrise.",
        idempotency_key="h3-bundled-guide-02",
    )
    resolved, lineage = run(store._resolve_knowledge(SCOPE, request))
    assert lineage is not None
    assets = store.assets.load("video", purpose="h3_base")
    hydrated, hydrated_lineage = run(store._knowledge_assets(SCOPE, resolved, assets, pinned_lineage=lineage))
    assert hydrated_lineage == lineage
    assert hydrated.guide_content is not None
    assert "Do not add a timestamp to the first shot" in hydrated.guide_content
    compiled = PromptCompiler.compile(resolved, hydrated)
    assert compiled.guide_lineage == lineage
    assert compiled.guide_content == hydrated.guide_content


def test_non_official_h3_lineage_is_not_silently_replaced() -> None:
    store = InMemoryPromptStore()
    lineage = h3_prompt_knowledge_lineage("base")
    request = PromptRequest(
        media="video",
        purpose="h3_base",
        h3_mode="T2VA",
        request="A baker opens a quiet street bakery before sunrise.",
        knowledge_profile_id=lineage["profile_id"],
        guide_id=lineage["guide_id"],
        guide_revision_id=lineage["guide_revision_id"],
        guide_checksum="a" * 64,
        idempotency_key="h3-bundled-guide-03",
    )
    with pytest.raises(ProviderUnavailable):
        run(store.create_job(SCOPE, request))
    assert store.jobs == {}


def test_h3_planner_consent_is_pinned_on_generic_request():
    from generation_studio.codex_cli_provider import CodexCLIProvider
    from generation_studio.llm import ProviderRegistry

    prompts = InMemoryPromptStore(providers=ProviderRegistry(codex_cli=CodexCLIProvider(executable_resolver=lambda: __file__)))
    h3 = H3Store(prompts)
    with pytest.raises(ProviderUnavailable):
        run(h3.create_job(SCOPE, natural_request="A calm moving scene.", purpose="h3_reference",
                          provider_id="codex_cli", model_id="default", idempotency_key="h3-codex-no-consent"))
    job = run(h3.create_job(SCOPE, natural_request="A calm moving scene.", purpose="h3_reference",
                            provider_id="codex_cli", model_id="default", idempotency_key="h3-codex-consent-01",
                            workflow_controls={"planner_external_egress_approved": True}))
    assert prompts.jobs[job.prompt_generation_job_id].request.external_egress_approved is True
    assert job.workflow_controls.planner_external_egress_approved is True


def test_standalone_generated_plan_revision_keeps_validation_checksum():
    prompts = InMemoryPromptStore()
    h3 = H3Store(prompts)
    job = run(h3.create_job(SCOPE, natural_request="A calm scene.", purpose="h3_base",
                            mode="T2VA", provider_id="fake", model_id="fake-v1",
                            idempotency_key="h3-standalone-checksum"))
    worker_scope = SCOPE.model_copy(update={"role": MembershipRole.WORKER})
    finished = run(h3.process_job(worker_scope, job.job_id))
    assert finished.status == "succeeded"
    plan = run(h3.get_plan(SCOPE, job.plan_id))
    assert plan.prompt_draft_id and plan.prompt_draft_revision_id
    preview = run(h3.preview(SCOPE, plan.plan_id, idempotency_key="h3-checksum-preview"))
    validation = run(h3.validate_preview(SCOPE, preview.preview_id, idempotency_key="h3-checksum-validation"))
    assert validation.valid
    revision = run(h3.create_revision(SCOPE, plan.plan_id, plan.content.model_dump(mode="json"),
                                      idempotency_key="h3-checksum-revision", preview_id=preview.preview_id))
    assert revision.plan_checksum == validation.validated_plan_checksum
