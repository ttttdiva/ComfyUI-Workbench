from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import InMemoryPromptStore, PromptRequest, ProviderUnavailable
from generation_studio.prompt_knowledge import (
    InMemoryPromptKnowledgeStore,
    PromptGuideRevision,
    PromptKnowledgeConflict,
    PromptKnowledgeNotFound,
)


SCOPE = ScopeContext(
    principal_id="prn_knowledge_0001",
    session_id="ses_knowledge_0001",
    workspace_id="wsp_knowledge_0001",
    project_id="prj_knowledge_0001",
    role=MembershipRole.EDITOR,
)
ROOT = Path(__file__).resolve().parents[1]


def run(coro):
    return asyncio.run(coro)


async def _store(*, generic_only: bool = False):
    store = InMemoryPromptKnowledgeStore()
    profile = await store.create_profile(SCOPE, label="Studio knowledge", generic_only=generic_only)
    return store, profile


def test_profile_creation_has_immutable_revision_and_checksum() -> None:
    store, profile = run(_store())
    history = run(store.get_profile_history(SCOPE, profile.profile_id))
    assert profile.current_revision_id == history[0].profile_revision_id
    assert profile.current_checksum == history[0].checksum
    assert history[0].immutable is True


def test_guide_id_stays_stable_when_revision_changes() -> None:
    store, profile = run(_store())
    guide = run(store.create_guide(SCOPE, profile.profile_id, content="Keep a clear subject", model_id="lmd_fake_local"))
    updated = run(store.revise_guide(SCOPE, guide.guide_id, content="Keep a clear subject and silhouette", expected_checksum=guide.current_checksum))
    assert updated.guide_id == guide.guide_id
    assert updated.current_revision_id != guide.current_revision_id
    assert updated.current_checksum != guide.current_checksum


def test_guide_membership_advances_profile_revision_and_checksum() -> None:
    store, profile = run(_store())
    guide = run(store.create_guide(SCOPE, profile.profile_id, content="member", model_id="lmd_fake_local"))
    updated = run(store.get_profile(SCOPE, profile.profile_id))
    history = run(store.get_profile_history(SCOPE, profile.profile_id))
    assert guide.guide_id in updated.guide_ids
    assert updated.current_revision_id == history[-1].profile_revision_id
    assert updated.current_checksum == history[-1].checksum
    assert history[-1].revision == 2


def test_model_specific_and_generic_guides_resolve_deterministically() -> None:
    store, profile = run(_store())
    generic = run(store.create_guide(SCOPE, profile.profile_id, content="Use a concise safe prompt", generic_only=True))
    model = run(store.create_guide(SCOPE, profile.profile_id, content="Use the model's native composition controls", model_id="lmd_fake_local"))
    assert run(store.resolve_guide(SCOPE, profile.profile_id, model_id="lmd_fake_local")).guide_id == model.guide_id
    assert run(store.resolve_guide(SCOPE, profile.profile_id, model_id="lmd_unknown", generic_only=True)).guide_id == generic.guide_id


def test_generic_only_rejects_model_specific_guide() -> None:
    store, profile = run(_store(generic_only=True))
    with pytest.raises(PromptKnowledgeConflict):
        run(store.create_guide(SCOPE, profile.profile_id, content="not generic", model_id="lmd_fake_local"))


def test_secret_and_path_like_guide_payloads_are_rejected() -> None:
    store, profile = run(_store())
    with pytest.raises(ValueError):
        run(store.create_guide(SCOPE, profile.profile_id, content="C:\\Users\\operator\\guide.md", generic_only=True))
    with pytest.raises(ValueError):
        run(store.create_guide(SCOPE, profile.profile_id, content="safe", generic_only=True, provenance={"api_key": "do-not-store"}))


def test_revision_cas_rejects_stale_checksum() -> None:
    store, profile = run(_store())
    guide = run(store.create_guide(SCOPE, profile.profile_id, content="v1", generic_only=True))
    run(store.revise_guide(SCOPE, guide.guide_id, content="v2", expected_checksum=guide.current_checksum))
    with pytest.raises(PromptKnowledgeConflict):
        run(store.revise_guide(SCOPE, guide.guide_id, content="v3", expected_checksum=guide.current_checksum))


def test_cross_scope_profile_and_revision_access_is_rejected() -> None:
    store, profile = run(_store())
    other = SCOPE.model_copy(update={"project_id": "prj_other_0001"})
    with pytest.raises(Exception):
        run(store.get_profile(other, profile.profile_id))


def test_client_supplied_guide_checksum_spoof_is_rejected_before_queue() -> None:
    store, profile = run(_store())
    run(store.create_guide(SCOPE, profile.profile_id, content="server guide", model_id="fake-v1"))
    llm = InMemoryPromptStore(knowledge_store=store)
    request = PromptRequest(media="image", purpose="image_prompt", request="safe", idempotency_key="knowledge-spoof-01", knowledge_profile_id=profile.profile_id, guide_checksum="a" * 64)
    with pytest.raises(ProviderUnavailable):
        run(llm.create_job(SCOPE, request))
    assert llm.jobs == {}


def test_llm_job_and_revision_keep_guide_lineage_and_checksum() -> None:
    store, profile = run(_store())
    guide = run(store.create_guide(SCOPE, profile.profile_id, content="server guide", model_id="fake-v1"))
    llm = InMemoryPromptStore(knowledge_store=store)
    request = PromptRequest(media="image", purpose="image_prompt", request="safe", idempotency_key="knowledge-lineage-01", knowledge_profile_id=profile.profile_id)
    job = run(llm.create_job(SCOPE, request))
    assert job.guide_id == guide.guide_id and job.guide_checksum == guide.current_checksum
    run(store.revise_guide(SCOPE, guide.guide_id, content="changed after queue", expected_checksum=guide.current_checksum))
    completed = run(llm.process_job(SCOPE, job.job_id))
    draft = run(llm.get_draft(SCOPE, completed.draft_id))
    revision = draft.revisions[-1]
    assert revision.guide_revision_id == job.guide_revision_id
    assert revision.guide_checksum == job.guide_checksum


def test_guide_revision_schema_is_secret_free_and_checksum_shaped() -> None:
    store, profile = run(_store())
    guide = run(store.create_guide(SCOPE, profile.profile_id, content="server guide", model_id="lmd_fake_local"))
    revision = run(store.get_guide_revision(SCOPE, guide.current_revision_id))
    schema = json.loads((ROOT / "packages/contracts/json-schema/prompt-guide-revision.schema.json").read_text(encoding="utf-8-sig"))
    errors = list(Draft202012Validator(schema).iter_errors(revision.model_dump(mode="json")))
    assert not errors, [error.message for error in errors]
    assert revision.checksum == guide.current_checksum
    assert "api_key" not in json.dumps(revision.model_dump(mode="json"))
