from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext, opaque_id
from generation_studio.h3 import H3BaseContent, PostgresH3Store, render_h3_plain
from generation_studio.llm import InMemoryPromptStore


ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 8, 8, tzinfo=timezone.utc)
ZERO = "0" * 64
ONE = "1" * 64


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def _content() -> dict[str, Any]:
    return {
        "kind": "h3_base",
        "mode": "T2VA",
        "integrated_multimodal_description": (
            "[Shot 1] Live-action, cinematic, a medium shot frames a baker while the camera pushes in at slow speed."
        ),
        "overall_soundscape": "Natural room ambience and soft footsteps.",
        "non_diegetic_music": "Sparse piano notes at a slow tempo.",
    }


class _Result:
    def __init__(self, rows: list[Any]):
        self.rows = rows

    def scalars(self) -> "_Result":
        return self

    def all(self) -> list[Any]:
        return list(self.rows)


class _Session:
    def __init__(self, rows_by_table: dict[str, list[Any]]):
        self.rows_by_table = rows_by_table

    async def __aenter__(self) -> "_Session":
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def execute(self, statement: Any) -> _Result:
        entity = statement.column_descriptions[0]["entity"]
        return _Result(self.rows_by_table.get(entity.__tablename__, []))

    async def get(self, _model: Any, _key: Any) -> None:
        return None

    def add(self, _value: Any) -> None:
        return None

    async def commit(self) -> None:
        return None


class _SessionFactory:
    def __init__(self, rows_by_table: dict[str, list[Any]]):
        self.rows_by_table = rows_by_table

    def __call__(self) -> _Session:
        return _Session(self.rows_by_table)


def _restart_rows() -> dict[str, list[Any]]:
    content = _content()
    exact = render_h3_plain(H3BaseContent.model_validate(content))
    common = {"workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa", "created_at": NOW}
    plan = SimpleNamespace(
        id="h3p_aaaaaaaaaaaa", kind="base", purpose="h3_base", provider_id="fake", model_id="fake-v1",
        guide_revision_id="h3g_aaaaaaaaaaaa", natural_request="Create a safe bakery scene.", asset_bindings_json=[],
        content_json=content, current_revision_id="h3r_aaaaaaaaaaaa", generic_job_id="pgj_aaaaaaaaaaaa",
        prompt_draft_id=None, status="validated", plan_checksum=ONE, updated_at=NOW, **common,
    )
    job = SimpleNamespace(
        id="h3j_aaaaaaaaaaaa", principal_id="prn_aaaaaaaaaaaa", kind="base", purpose="h3_base", mode="T2VA",
        natural_request="Create a safe bakery scene.", provider_id="fake", model_id="fake-v1",
        generic_job_id="pgj_aaaaaaaaaaaa", plan_id=plan.id, status="succeeded", error_code=None,
        reuse_source_revision_id=None, idempotency_key="h3-restart-job-001", updated_at=NOW, **common,
    )
    preview = SimpleNamespace(
        id="h3v_aaaaaaaaaaaa", plan_id=plan.id, kind="base", exact_output=exact, internal_plan_checksum=ONE,
        guide_revision_id=plan.guide_revision_id, validation_state="valid", idempotency_key="h3-restart-preview-001", **common,
    )
    validation = SimpleNamespace(
        id="h3c_aaaaaaaaaaaa", preview_id=preview.id, valid=True, errors_json=[], guide_revision_id=plan.guide_revision_id,
        validator_version="h3-semantic-1", validated_plan_checksum=ONE, idempotency_key="h3-restart-validation-001",
        validated_at=NOW, **common,
    )
    revision = SimpleNamespace(
        id="h3r_aaaaaaaaaaaa", plan_id=plan.id, preview_id=preview.id, revision=1, content_json=content,
        exact_output=exact, output_checksum=ZERO, plan_checksum=ONE, provider_id="fake", model_id="fake-v1",
        guide_revision_id=plan.guide_revision_id, parent_revision_id=None, reuse_source_revision_id=None,
        idempotency_key="h3-restart-revision-001", **common,
    )
    application = SimpleNamespace(
        id="h3a_aaaaaaaaaaaa", principal_id="prn_aaaaaaaaaaaa", revision_id=revision.id,
        workflow_selector_id="wsl_aaaaaaaaaaaa", workflow_proposal_id="wfp_aaaaaaaaaaaa", proposal_checksum=ZERO,
        semantic_diff_json={"keep": [], "change": ["prompt", "reference_binding"]},
        named_inputs_json={"prompt": exact}, reference_bindings_json={}, status="confirmed", run_id="run_aaaaaaaaaaaa",
        idempotency_key="h3-restart-apply-001", confirmed_at=NOW, **common,
    )
    return {
        "h3_plan_jobs": [job], "h3_plans": [plan], "h3_previews": [preview], "h3_validations": [validation],
        "h3_revisions": [revision], "h3_applications": [application],
    }


def test_postgres_h3_restart_hydrates_http_reads_and_tuple_idempotency() -> None:
    scope = _scope()
    store = PostgresH3Store(
        _SessionFactory(_restart_rows()),
        InMemoryPromptStore(),
        verified_selectors={"wsl_aaaaaaaaaaaa": ("wfv_aaaaaaaaaaaa", "rpf_aaaaaaaaaaaa")},
    )
    app = create_app(scope=scope, llm_store=store.prompt_store, h3_store=store)
    with TestClient(app) as client:
        assert client.get("/api/v1/h3/jobs/h3j_aaaaaaaaaaaa").status_code == 200
        assert client.get("/api/v1/h3/plans/h3p_aaaaaaaaaaaa").status_code == 200
        history = client.get("/api/v1/h3/history").json()
        assert [item["h3_revision_id"] for item in history["items"]] == ["h3r_aaaaaaaaaaaa"]

    expected_keys = {
        (scope.principal_id, scope.workspace_id, scope.project_id, "h3-restart-job-001"),
        (scope.principal_id, scope.workspace_id, scope.project_id, "h3-restart-preview-001"),
        (scope.principal_id, scope.workspace_id, scope.project_id, "h3-restart-validation-001"),
        (scope.principal_id, scope.workspace_id, scope.project_id, "h3-restart-revision-001"),
        (scope.principal_id, scope.workspace_id, scope.project_id, "h3-restart-apply-001"),
    }
    actual_keys = set(store._idempotency) | set(store._preview_idempotency) | set(store._validation_idempotency) | set(store._revision_idempotency) | set(store._application_idempotency)
    assert expected_keys <= actual_keys


def test_h3_idempotency_deduplicates_identical_payload_and_rejects_changed_payload() -> None:
    scope = _scope()
    store = PostgresH3Store(_SessionFactory(_restart_rows()), InMemoryPromptStore())

    async def exercise() -> None:
        await store.load_scope(scope)
        first = await store.validate_preview(
            scope, "h3v_aaaaaaaaaaaa", idempotency_key="h3-new-validation-001",
            content=_content(), expected_plan_checksum=ONE,
        )
        replay = await store.validate_preview(
            scope, "h3v_aaaaaaaaaaaa", idempotency_key="h3-new-validation-001",
            content=_content(), expected_plan_checksum=ONE,
        )
        assert replay.validation_id == first.validation_id
        changed = _content()
        changed["overall_soundscape"] = "A distinctly changed ambience remains audible."
        with pytest.raises(IdempotencyConflict):
            await store.validate_preview(
                scope, "h3v_aaaaaaaaaaaa", idempotency_key="h3-new-validation-001",
                content=changed, expected_plan_checksum=first.validated_plan_checksum,
            )

    asyncio.run(exercise())


def test_h3_migration_and_models_persist_restart_idempotency_and_validation_checksum() -> None:
    migration = (ROOT / "db/migrations/versions/0007_h3_assistant.py").read_text(encoding="utf-8")
    models = (ROOT / "packages/generation_studio/models.py").read_text(encoding="utf-8")
    assert "validated_plan_checksum VARCHAR(64) NOT NULL" in migration
    assert migration.count("idempotency_key VARCHAR(256)") >= 5
    assert "UNIQUE (principal_id, workspace_id, project_id, idempotency_key)" in migration
    assert "UNIQUE (workspace_id, project_id, revision_id, idempotency_key)" in migration
    assert "validated_plan_checksum: Mapped[str]" in models
    assert models.count("idempotency_key: Mapped[str | None]") >= 3
