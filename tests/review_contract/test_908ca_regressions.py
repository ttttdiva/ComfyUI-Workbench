from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.creative_prompt import ImageCreativePrompt
from generation_studio.core import DomainError, PostgresCoreStore
from generation_studio.queue import InMemoryRunQueue
from tests.review_contract.test_3e390_regressions import RegistrySession
from tests.review_contract.test_f50_regressions import _prompt_fixture, _scope


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.asyncio
async def test_semantic_diff_slot_names_are_always_checked_against_db_registry() -> None:
    """An empty binding map must not bypass semantic-diff slot validation."""

    scope = _scope()
    capability_id = "cap_aaaaaaaaaaaa"
    workflow = SimpleNamespace(
        id="wfv_aaaaaaaaaaaa",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        definition_id=None,
        studio_definition_json={
            "inputs": [
                {"name": "db_seed", "kind": "seed", "required": False},
                {"name": "db_reference", "kind": "image", "required": False},
            ],
            "capabilities": [capability_id],
        },
    )
    profile = SimpleNamespace(
        id="rpf_aaaaaaaaaaaa",
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        workflow_version_id=workflow.id,
        capability_ids_json=[capability_id],
        enabled=True,
        verification="verified",
    )
    sessions: list[RegistrySession] = []

    def factory() -> RegistrySession:
        session = RegistrySession(workflow, profile)
        sessions.append(session)
        return session

    store = PostgresCoreStore(factory, InMemoryRunQueue())
    common: dict[str, Any] = {
        "workflow_version_id": workflow.id,
        "render_profile_id": profile.id,
        "operation": "generate",
        "named_inputs": {},
        "reference_bindings": {},
    }

    # Generic semantic fields are part of the operation contract and do not
    # need to be declared as workflow slots.
    await store.validate_workflow_proposal(
        scope,
        {
            **common,
            "semantic_diff": [
                {"field": "stage", "name": "compose", "before": None, "after": "queued"},
                {"field": "variation", "name": "prompt", "before": None, "after": "cinematic"},
                {"field": "strength", "name": "strength", "before": 0.5, "after": 0.6},
                {"field": "denoise", "name": "denoise", "before": 0.4, "after": 0.5},
                {"field": "seed", "name": "seed", "before": 1, "after": 2},
            ],
        },
    )

    for field, name in (("named_input", "static_seed"), ("reference_binding", "static_reference")):
        with pytest.raises(DomainError, match="semantic|named|reference|slot|workflow"):
            await store.validate_workflow_proposal(
                scope,
                {
                    **common,
                    "semantic_diff": [{"field": field, "name": name, "before": None, "after": 1}],
                },
            )

    # Registry-declared slots remain valid even when the value is represented
    # only by a semantic diff and no binding object accompanies the proposal.
    await store.validate_workflow_proposal(
        scope,
        {
            **common,
            "semantic_diff": [
                {"field": "named_input", "name": "db_seed", "before": 1, "after": 2},
                {
                    "field": "reference_binding",
                    "name": "db_reference",
                    "before": None,
                    "after": "ast_aaaaaaaaaaaa",
                },
            ],
        },
    )
    assert sessions and any("workflow_versions" in query for session in sessions for query in session.queries)


def test_revision_snapshot_backfill_gate_and_0006_offline_contract() -> None:
    store, scope, draft = asyncio.run(_prompt_fixture())
    current = draft.revisions[-1]
    # Fresh revisions are born with immutable, schema-complete provenance.
    canonical = current.canonical_json
    assert canonical is not None
    prompt_fields = ("media", "positive", "negative", "subject", "composition", "lighting", "constraints")
    ImageCreativePrompt.model_validate({key: canonical[key] for key in prompt_fields if key in canonical})
    assert current.system_instruction_version_id and current.few_shot_set_version_id
    assert current.output_format_version_id and set(current.asset_checksums) == {"system", "few_shot", "output_format"}
    assert current.input_checksum and len(current.input_checksum) == 64

    # A deterministically backfilled legacy row has the exact same public
    # contract as a new row; migration-only history never leaks nullable refs.
    bundle = store.assets.load(
        draft.input.media,
        purpose=draft.input.purpose,
        system_version=current.system_instruction_version,
        few_shot_version=current.few_shot_version,
        output_version=current.output_format_version,
    )
    backfilled = current.model_copy(
        update={
            "system_instruction_version_id": bundle.system_instruction_id,
            "few_shot_set_version_id": bundle.few_shot_set_id,
            "output_format_version_id": bundle.output_format_id,
            "asset_checksums": bundle.checksums,
        }
    )
    assert backfilled.canonical_checksum == current.canonical_checksum
    assert backfilled.canonical_json is not None
    ImageCreativePrompt.model_validate({key: backfilled.canonical_json[key] for key in prompt_fields if key in backfilled.canonical_json})

    # An unresolved historical row is still projected through the canonical
    # artifact route without reviving the removed PromptDraft response shape.
    unresolved_data = current.model_dump(mode="python")
    unresolved_data.update(
        {
            "system_instruction_version_id": None,
            "few_shot_set_version_id": None,
            "output_format_version_id": None,
            "asset_checksums": {},
            "input_checksum": None,
        }
    )
    unresolved = type(current).model_validate(unresolved_data)
    assert unresolved.snapshot_status == "blocked"
    unresolved_draft = draft.model_copy(update={"revisions": (unresolved,), "current_revision_id": unresolved.revision_id})
    store.drafts[draft.draft_id] = unresolved_draft
    store.revisions[unresolved.revision_id] = unresolved
    with TestClient(create_app(scope=scope, llm_store=store), raise_server_exceptions=False) as client:
        response = client.get(f"/api/v1/assistant/artifacts/{draft.draft_id}")
    assert response.status_code == 200, response.text
    projected = response.json()
    assert projected["artifact_id"] == draft.draft_id
    assert projected["current_revision"]["canonical_prompt"]["media"] == "image"
    assert "kind" not in projected["current_revision"]["canonical_prompt"]

    migrations = sorted((ROOT / "db" / "migrations" / "versions").glob("0006*.py"))
    assert len(migrations) == 1, "one canonical 0006 revision-snapshot migration is required"
    migration_source = migrations[0].read_text(encoding="utf-8")
    for token in (
        "repair_required",
        "llm_system_instructions",
        "llm_few_shot_sets",
        "llm_output_formats",
        "asset_checksums_json",
        "input_checksum",
        "CHECK",
        "FOREIGN KEY",
    ):
        assert token.lower() in migration_source.lower()
    # The 0005a bridge widens Alembic's version column before this historical
    # 0006 revision is recorded; keep the long, descriptive 0006 ID stable.
    version_bridge = (ROOT / "db" / "migrations" / "versions" / "0005a_alembic_version_width.py").read_text(
        encoding="utf-8"
    )
    assert "0005_atomic_confirm_and_lineage" in version_bridge
    assert "0005a_alembic_version_width" in migration_source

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
    assert result.returncode == 0, result.stderr
    offline_sql = result.stdout.lower()
    assert "0005_atomic_confirm_and_lineage ->" in offline_sql
    assert "repair_required" in offline_sql and "llm_prompt_revisions" in offline_sql
    assert "foreign key" in offline_sql and "check" in offline_sql
