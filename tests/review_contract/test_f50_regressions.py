from __future__ import annotations

import asyncio
import inspect
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import _assistant_stable_id, create_app
from generation_studio.comfy import ComfyCapabilities
from generation_studio.core import InMemoryCoreStore, PostgresCoreStore
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.llm import (
    InMemoryPromptStore,
    InvalidProposal,
    PostgresPromptStore,
    PromptOutput,
    PromptRequest,
)
from generation_studio.queue import InMemoryRunQueue


ROOT = Path(__file__).resolve().parents[2]


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


async def _prompt_fixture() -> tuple[InMemoryPromptStore, ScopeContext, Any]:
    scope = _scope()
    store = InMemoryPromptStore(
        verified_workflow_ids={"wfv_aaaaaaaaaaaa"},
        verified_profile_ids={"rpf_aaaaaaaaaaaa"},
    )
    job = await store.create_job(
        scope,
        PromptRequest(
            media="image",
            purpose="image_prompt",
            request="durable snapshot fixture",
            idempotency_key="f50-prompt-fixture-01",
        ),
    )
    completed = await store.process_job(scope, job.job_id)
    assert completed.status == "succeeded" and completed.draft_id is not None
    return store, scope, await store.get_draft(scope, completed.draft_id)


async def _core_fixture(*, verified_profile: bool, patterns: int = 1) -> tuple[InMemoryCoreStore, ScopeContext, dict[str, Any]]:
    scope = _scope()
    store = InMemoryCoreStore(InMemoryRunQueue())
    refs = [
        {"asset_id": f"ast_{index:012d}", "role": role, "weight": 1.0}
        for index, role in enumerate(("face", "body", "style"), 1)
    ]
    pack = await store.create_identity_pack(scope, {"label": "fixture", "references": refs})
    identity = await store.create_identity_version(scope, pack.pack_id, {"references": refs})
    identity = await store.publish_identity_version(scope, pack.pack_id, identity.version_id)
    pattern_ids: list[str] = []
    for index in range(patterns):
        pattern = await store.create_pattern(scope, {"label": f"pattern-{index}"})
        version = await store.create_pattern_version(scope, pattern.pattern_id, {"pose": "standing"})
        await store.promote_pattern_good(scope, pattern.pattern_id, version.version_id)
        pattern_ids.append(version.version_id)
    capabilities = ComfyCapabilities("fake", "fixture", available=verified_profile)
    profile = await store.create_render_profile(
        scope,
        {"label": "profile", "workflow_version_id": "wfv_aaaaaaaaaaaa", "capability_ids": []},
        capabilities,
    )
    return store, scope, {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "identity_version_id": identity.version_id,
        "pattern_version_ids": pattern_ids,
        "render_profile_id": profile.profile_id,
        "seeds": [101, 202],
    }


def test_postgres_confirm_contract_keeps_core_aggregate_and_proposal_in_one_transaction() -> None:
    prompt_source = inspect.getsource(PostgresPromptStore.confirm_proposal)
    core_source = inspect.getsource(PostgresCoreStore.preview_and_create_batch_in_session)
    app_source = inspect.getsource(create_app)
    assert "session=session" in prompt_source
    assert "await session.commit()" in prompt_source
    assert prompt_source.index("session=session") < prompt_source.index("await session.commit()")
    assert "preview_and_create_batch_in_session" in app_source
    assert "Core confirmation requires the proposal transaction" in app_source
    assert "await session.flush()" in core_source
    assert "await session.commit()" not in core_source


@pytest.mark.asyncio
async def test_confirm_fault_rolls_back_state_and_same_key_replays_once() -> None:
    store, scope, draft = await _prompt_fixture()
    calls = 0

    async def callback(*_: Any, **__: Any) -> dict[str, str]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("aggregate fault")
        return {
            "compose_id": "cmp_aaaaaaaaaaaa",
            "batch_id": "bat_aaaaaaaaaaaa",
            "run_id": "run_aaaaaaaaaaaa",
        }

    store.confirm_callback = callback
    proposal = await store.create_proposal(
        scope,
        draft.draft_id,
        workflow_version_id="wfv_aaaaaaaaaaaa",
        render_profile_id="rpf_aaaaaaaaaaaa",
    )
    with pytest.raises(RuntimeError, match="aggregate fault"):
        await store.confirm_proposal(scope, proposal.proposal_id, "f50-confirm-replay-01")
    assert (await store.get_proposal(scope, proposal.proposal_id)).status == "preview"
    confirmed = await store.confirm_proposal(scope, proposal.proposal_id, "f50-confirm-replay-01")
    replayed = await store.confirm_proposal(scope, proposal.proposal_id, "f50-confirm-replay-01")
    assert confirmed == replayed
    assert calls == 2


def test_postgres_restart_contract_overrides_all_hydration_entrypoints() -> None:
    required = {"get_draft", "list_revisions", "reuse_revision", "list_proposals", "get_proposal"}
    assert required <= set(PostgresPromptStore.__dict__), "restart reads must not inherit process-local cache lookups"
    for name in required:
        source = inspect.getsource(PostgresPromptStore.__dict__[name])
        assert "load_scope" in source or "select(" in source or "self.get_draft" in source or "self.get_proposal" in source
    assert "validate_assistant_context" in PostgresCoreStore.__dict__
    core_context_source = inspect.getsource(PostgresCoreStore.__dict__["validate_assistant_context"])
    assert "_hydrate" in core_context_source


def test_postgres_cross_process_cancel_and_version_asset_upsert_contracts() -> None:
    cancel_source = inspect.getsource(PostgresPromptStore.cancel_job)
    assert "provider_generation_id" in cancel_source
    assert ".cancel(" in cancel_source or "cancel_event" in cancel_source
    write_source = inspect.getsource(PostgresPromptStore)
    assert "on_conflict_do_nothing" in write_source
    for model_name in ("SystemInstructionRecord", "FewShotSetRecord", "OutputFormatRecord", "LLMProviderRecord"):
        assert model_name in write_source


@pytest.mark.asyncio
async def test_revision_snapshot_uses_stored_version_ids_and_checksum_snapshot() -> None:
    store, _scope_value, draft = await _prompt_fixture()
    revision = draft.revisions[-1]
    expected = dict(revision.asset_checksums)

    class ChangedAssetLoader:
        def load(self, *_: Any, **__: Any) -> Any:
            raise AssertionError("revision serialization must not reread mutable/current prompt assets")

    store.assets = ChangedAssetLoader()  # type: ignore[assignment]
    payload = revision.model_dump(mode="json")
    assert payload["system_instruction_version_id"] == revision.system_instruction_version_id
    assert payload["few_shot_set_version_id"] == revision.few_shot_set_version_id
    assert payload["output_format_version_id"] == revision.output_format_version_id
    assert expected == revision.asset_checksums
    assert revision.canonical_checksum
    assert revision.canonical_json


@pytest.mark.asyncio
async def test_manual_unverified_profile_is_rejected_and_aggregate_fault_rolls_back() -> None:
    blocked_store, blocked_scope, blocked_payload = await _core_fixture(verified_profile=False)
    with pytest.raises(Exception, match="verified|profile|selector"):
        await blocked_store.preview_compose(blocked_scope, blocked_payload)

    store, scope, payload = await _core_fixture(verified_profile=True, patterns=1)
    before = set(store.compose_plans)
    with pytest.raises(Exception, match="3 patterns|matrix"):
        await store.preview_and_create_batch(scope, payload, idempotency_key="f50-aggregate-fault-01")
    assert set(store.compose_plans) == before, "failed aggregate creation must not leave an orphan ComposePlan"
    assert not store.batches


@pytest.mark.asyncio
async def test_proposal_registry_and_current_revision_guards() -> None:
    store, scope, draft = await _prompt_fixture()
    original_revision_id = draft.current_revision_id
    assert original_revision_id is not None
    await store.edit_draft(
        scope,
        draft.draft_id,
        PromptOutput(positive="new immutable revision", negative="watermark"),
        idempotency_key="f50-edit-current-01",
    )
    common = {
        "workflow_version_id": "wfv_aaaaaaaaaaaa",
        "render_profile_id": "rpf_aaaaaaaaaaaa",
    }
    with pytest.raises(InvalidProposal, match="current"):
        await store.create_proposal(scope, draft.draft_id, prompt_revision_id=original_revision_id, **common)
    selector_id = _assistant_stable_id("wsl", "wfv_aaaaaaaaaaaa:rpf_aaaaaaaaaaaa")
    with TestClient(create_app(scope=scope, llm_store=store)) as client:
        stale = client.post(
            "/api/v1/workflow-proposals",
            json={
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "prompt_draft_id": draft.draft_id,
                "prompt_revision_id": original_revision_id,
                "workflow_selector_id": selector_id,
                "operation": "generate",
                "semantic_diff": [{"field": "seed", "name": "seed", "before": 1, "after": 2}],
                "idempotency_key": "f50-stale-revision-01",
            },
        )
    assert stale.status_code == 409, stale.text
    with pytest.raises(InvalidProposal, match="named|registry|input|unknown"):
        await store.create_proposal(scope, draft.draft_id, named_inputs={"__unknown_input__": 1}, **common)
    with pytest.raises(InvalidProposal, match="reference|registry|unknown"):
        await store.create_proposal(scope, draft.draft_id, reference_bindings={"__unknown_ref__": "ast_aaaaaaaaaaaa"}, **common)
    with pytest.raises(InvalidProposal, match="operation|unsupported"):
        await store.create_proposal(scope, draft.draft_id, operation="raw_graph", **common)


def test_0005_lineage_foreign_keys_are_present_in_offline_sql() -> None:
    migrations = list((ROOT / "db/migrations/versions").glob("0005_*.py"))
    assert len(migrations) == 1, "one 0005 atomic confirm/lineage migration is required"
    migration = migrations[0]
    source = migration.read_text(encoding="utf-8")
    assert "0004_llm_durability" in source
    for table in ("llm_prompt_drafts", "llm_prompt_revisions", "llm_workflow_proposals"):
        assert table in source
    assert "FOREIGN KEY" in source.upper() or "create_foreign_key" in source

    env = dict(os.environ)
    env["GENERATION_STUDIO_DATABASE_URL"] = "postgresql+asyncpg://studio:placeholder@127.0.0.1:5432/studio"
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", "upgrade", "head", "--sql"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    sql = (result.stdout + result.stderr).upper()
    assert "0005" in sql and migration.stem.upper() in sql
    assert "FOREIGN KEY" in sql
