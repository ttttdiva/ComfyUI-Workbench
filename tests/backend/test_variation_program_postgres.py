from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import column

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.variation_program_postgres import (
    InMemoryPromptProgramStore,
    PromptProgramIdempotencyConflict,
    PromptProgramRevisionConflict,
    PromptProgramStoreUnavailable,
    PostgresPromptProgramStore,
    production_prompt_program_store,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_variation_v2_db",
        session_id="ses_variation_v2_db",
        workspace_id="wsp_variation_v2_db",
        project_id="prj_variation_v2_db",
        role=MembershipRole.OWNER,
    )


def _field(value, name: str):
    return getattr(value, name, value[name] if isinstance(value, dict) else None)


def _component_payload(path: str = "characters/alpha") -> dict:
    return {
        "component_kind": "selectable",
        "role_id": "character",
        "namespace_path": path,
        "label": "Alpha",
        "template_source": "alpha character",
        "default_category": "subject",
        "metadata": {"kind": "character"},
    }


@pytest.mark.asyncio
async def test_inmemory_component_revision_is_append_only_and_idempotent() -> None:
    store = InMemoryPromptProgramStore()
    scope = _scope()
    created = await store.create_component(scope, _component_payload(), idempotency_key="v2-component-01")
    replay = await store.create_component(scope, _component_payload(), idempotency_key="v2-component-01")
    assert _field(replay, "component_id") == _field(created, "component_id")
    latest = _field(created, "latest_revision")
    revision_id = _field(latest, "component_revision_id")
    appended = await store.append_component_revision(
        scope,
        _field(created, "component_id"),
        {**_component_payload(), "label": "Alpha v2", "template_source": "alpha character updated"},
        expected_latest_revision_id=revision_id,
        idempotency_key="v2-component-revision-01",
    )
    assert len(_field(appended, "revisions")) == 2
    with pytest.raises(PromptProgramRevisionConflict):
        await store.append_component_revision(
            scope,
            _field(created, "component_id"),
            _component_payload(),
            expected_latest_revision_id=revision_id,
            idempotency_key="v2-component-revision-stale",
        )
    with pytest.raises(PromptProgramIdempotencyConflict):
        await store.create_component(scope, {**_component_payload(), "label": "different"}, idempotency_key="v2-component-01")


@pytest.mark.asyncio
async def test_inmemory_component_stats_uses_core_evaluation_lineage() -> None:
    core_store = SimpleNamespace(evaluations={})
    run_store = SimpleNamespace(_output_versions={})
    store = InMemoryPromptProgramStore(core_store=core_store, run_store=run_store)
    scope = _scope()
    preview = await store.save_preview(
        scope,
        {
            "schema_version": "2.0",
            "prompt_program_revision_id": "vpgr_stats_01",
            "prompt_schema_revision_id": "vpsr_stats_01",
            "compiler_version": "prompt-program-v2",
            "requested_count": 1,
            "combinations": [{
                "combination_id": "vcom_stats_01",
                "ordinal": 0,
                "positive_prompt": "stats",
                "combination_checksum": "a" * 64,
                "members": [{"component_id": "vpc_stats_01"}, {"component_id": "vpc_stats_01"}],
            }],
        },
        idempotency_key="v2-stats-preview-01",
    )
    await store.claim_submit_operation(scope, preview_id=preview["preview_id"], combination_ids=["vcom_stats_01"], operation_idempotency_key="v2-stats-submit-01")
    await store.bind_run(
        scope,
        preview_id=preview["preview_id"],
        combination_id="vcom_stats_01",
        run_id="run_stats_01",
        operation_idempotency_key="v2-stats-submit-01",
        derived_run_idempotency_key="v2-stats-derived-01",
    )
    run_store._output_versions.update({
        "outv_stats_01": SimpleNamespace(output_version_id="outv_stats_01", run_id="run_stats_01", workspace_id=scope.workspace_id, project_id=scope.project_id),
        "outv_stats_02": SimpleNamespace(output_version_id="outv_stats_02", run_id="run_stats_01", workspace_id=scope.workspace_id, project_id=scope.project_id),
    })
    core_store.evaluations.update({
        "eva_direct": SimpleNamespace(evaluation_id="eva_direct", source_type="output_version", source_id="run_stats_01", workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id=scope.principal_id, decision="Reject", created_at=datetime(2026, 9, 11, 0, 0, tzinfo=timezone.utc)),
        "eva_old": SimpleNamespace(evaluation_id="eva_old", source_type="output_version", source_id="outv_stats_01", workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id=scope.principal_id, decision="Reject", created_at=datetime(2026, 9, 11, 0, 1, tzinfo=timezone.utc)),
        "eva_new": SimpleNamespace(evaluation_id="eva_new", source_type="output_version", source_id="outv_stats_02", workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id=scope.principal_id, decision="Favorite", created_at=datetime(2026, 9, 11, 0, 2, tzinfo=timezone.utc)),
        "eva_other_principal": SimpleNamespace(evaluation_id="eva_other_principal", source_type="output_version", source_id="outv_stats_02", workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id="prn_other_principal", decision="Winner", created_at=datetime(2026, 9, 11, 0, 3, tzinfo=timezone.utc)),
    })

    neutral_preview = await store.save_preview(
        scope,
        {
            "schema_version": "2.0",
            "prompt_program_revision_id": "vpgr_stats_01",
            "prompt_schema_revision_id": "vpsr_stats_01",
            "compiler_version": "prompt-program-v2",
            "requested_count": 1,
            "combinations": [{
                "combination_id": "vcom_stats_02",
                "ordinal": 0,
                "positive_prompt": "neutral",
                "combination_checksum": "b" * 64,
                "members": [{"component_id": "vpc_stats_neutral"}],
            }],
        },
        idempotency_key="v2-stats-preview-02",
    )
    await store.claim_submit_operation(scope, preview_id=neutral_preview["preview_id"], combination_ids=["vcom_stats_02"], operation_idempotency_key="v2-stats-submit-02")
    await store.bind_run(
        scope,
        preview_id=neutral_preview["preview_id"],
        combination_id="vcom_stats_02",
        run_id="run_stats_no_output",
        operation_idempotency_key="v2-stats-submit-02",
        derived_run_idempotency_key="v2-stats-derived-02",
    )

    stats = await store.component_stats(scope, ["vpc_stats_01", "vpc_stats_neutral"])

    assert stats["vpc_stats_01"] == {"use_count": 1, "recent_count": 1, "feedback_mean": 0.8}
    assert stats["vpc_stats_neutral"] == {"use_count": 1, "recent_count": 1, "feedback_mean": 0.0}


class _StatsRecord:
    def __init__(self, *columns: str) -> None:
        for name in columns:
            setattr(self, name, column(name))


class _StatsSessionContext:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, _exc_type, _exc_value, _traceback):
        return False


@pytest.mark.asyncio
async def test_postgres_component_stats_joins_output_versions_to_evaluations() -> None:
    scope = _scope()
    records = {
        "VariationCombinationComponentMemberRecord": _StatsRecord("combination_id", "workspace_id", "project_id"),
        "VariationRunBindingRecord": _StatsRecord("principal_id", "workspace_id", "project_id", "created_at"),
        "OutputVersion": _StatsRecord("run_id", "workspace_id", "project_id"),
        "EvaluationRecord": _StatsRecord("source_type", "source_id", "workspace_id", "project_id", "evaluator_principal_id"),
    }
    binding = SimpleNamespace(
        id="vbind_stats_01",
        combination_id="vcom_stats_01",
        run_id="run_stats_01",
        principal_id=scope.principal_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        created_at=datetime(2026, 9, 11, 0, 0, tzinfo=timezone.utc),
    )
    member = SimpleNamespace(
        component_id="vpc_stats_01",
        combination_id=binding.combination_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
    )
    outputs = [
        SimpleNamespace(id="outv_stats_01", run_id=binding.run_id, workspace_id=scope.workspace_id, project_id=scope.project_id),
        SimpleNamespace(id="outv_stats_02", run_id=binding.run_id, workspace_id=scope.workspace_id, project_id=scope.project_id),
    ]
    evaluations = [
        SimpleNamespace(id="eva_old", source_type="output_version", source_id="outv_stats_01", workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id=scope.principal_id, decision="Reject", created_at=datetime(2026, 9, 11, 0, 1, tzinfo=timezone.utc)),
        SimpleNamespace(id="eva_new", source_type="output_version", source_id="outv_stats_02", workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id=scope.principal_id, decision="Favorite", created_at=datetime(2026, 9, 11, 0, 2, tzinfo=timezone.utc)),
        SimpleNamespace(id="eva_direct", source_type="output_version", source_id=binding.run_id, workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id=scope.principal_id, decision="Reject", created_at=datetime(2026, 9, 11, 0, 3, tzinfo=timezone.utc)),
        SimpleNamespace(id="eva_other_principal", source_type="output_version", source_id="outv_stats_02", workspace_id=scope.workspace_id, project_id=scope.project_id, evaluator_principal_id="prn_other_principal", decision="Winner", created_at=datetime(2026, 9, 11, 0, 4, tzinfo=timezone.utc)),
    ]
    rows = {
        id(records["VariationRunBindingRecord"]): [binding],
        id(records["VariationCombinationComponentMemberRecord"]): [member],
        id(records["OutputVersion"]): outputs,
        # The fake session applies the SQL predicates just as PostgreSQL does;
        # direct run IDs and another principal therefore never reach the
        # component-stats projection.
        id(records["EvaluationRecord"]): evaluations[:2],
    }
    store = PostgresPromptProgramStore(lambda: _StatsSessionContext())
    store._record = lambda name, _table_name=None: records.get(name)

    async def all_rows(_session, record, *_predicates, order_by=None):
        del order_by
        return rows[id(record)]

    store._all = all_rows

    stats = await store.component_stats(scope, ["vpc_stats_01"])

    assert stats["vpc_stats_01"] == {"use_count": 1, "recent_count": 1, "feedback_mean": 0.8}


@pytest.mark.asyncio
async def test_inmemory_program_schema_preview_snapshot_and_run_binding() -> None:
    store = InMemoryPromptProgramStore()
    scope = _scope()
    program = await store.create_program(scope, {"label": "Scene", "program_kind": "character_scene", "stages": [{"stage_id": "pose", "kind": "select_one", "role_id": "pose", "render_order": 100}]}, idempotency_key="v2-program-01")
    schema = await store.create_schema(scope, {"label": "Plain", "prompt_dialect": "plain", "category_order": ["subject"]}, idempotency_key="v2-schema-01")
    preview = await store.save_preview(
        scope,
        {
            "schema_version": "2.0",
            "prompt_program_revision_id": _field(_field(program, "latest_revision"), "program_revision_id"),
            "prompt_schema_revision_id": _field(_field(schema, "latest_revision"), "schema_revision_id"),
            "compiler_version": "prompt-program-v2",
            "requested_count": 1,
            "combinations": [{"combination_id": "vcom_preview_01", "ordinal": 0, "positive_prompt": "alpha", "combination_checksum": "a" * 64}],
        },
        idempotency_key="v2-preview-01",
    )
    preview_id = _field(preview, "preview_id")
    combination = await store.get_combination(scope, preview_id, "vcom_preview_01")
    assert _field(combination, "positive_prompt") == "alpha"
    await store.claim_submit_operation(scope, preview_id=preview_id, combination_ids=["vcom_preview_01"], operation_idempotency_key="v2-submit-01")
    binding = await store.bind_run(scope, preview_id=preview_id, combination_id="vcom_preview_01", run_id="run_v2_preview_01", operation_idempotency_key="v2-submit-01", derived_run_idempotency_key="v2-derived-01")
    assert _field(binding, "run_id") == "run_v2_preview_01"
    assert (await store.get_run_binding(scope, combination_id="vcom_preview_01", operation_idempotency_key="v2-submit-01")) is not None


def test_production_store_requires_explicit_postgres_or_fake_runtime() -> None:
    with pytest.raises(PromptProgramStoreUnavailable):
        production_prompt_program_store()
    assert isinstance(production_prompt_program_store(fake_runtime=True), InMemoryPromptProgramStore)
    with pytest.raises(PromptProgramStoreUnavailable):
        PostgresPromptProgramStore(None)
