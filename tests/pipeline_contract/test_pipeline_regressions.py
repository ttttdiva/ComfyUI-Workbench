from __future__ import annotations

import ast
import asyncio
import json
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from packages.contracts.validate import (
    validate_pipeline_crop_semantics,
    validate_pipeline_settings_semantics,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.pipeline import InMemoryPipelineStore, PostgresPipelineStore
from tests.pipeline_contract.test_pipeline_contract import _schema_errors


ROOT = Path(__file__).resolve().parents[2]


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_aaaaaaaaaaaa",
        session_id="ses_aaaaaaaaaaaa",
        workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa",
        role=MembershipRole.OWNER,
    )


def _ast(source: str) -> ast.Module:
    return ast.parse(textwrap.dedent(source))


def _reachable_method_sources(cls: type, root_name: str, *, max_depth: int = 3) -> str:
    """Collect a bounded self-method call graph for transitive adapter checks."""

    queue: list[tuple[str, int]] = [(root_name, 0)]
    seen: set[str] = set()
    sources: list[str] = []
    while queue:
        name, depth = queue.pop(0)
        if name in seen or name not in cls.__dict__:
            continue
        seen.add(name)
        source = inspect.getsource(cls.__dict__[name])
        sources.append(source)
        if depth >= max_depth:
            continue
        for node in ast.walk(_ast(source)):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                    queue.append((node.func.attr, depth + 1))
    return "\n".join(sources)


def test_pipeline_crop_is_typed_and_rejects_out_of_bounds_coordinates() -> None:
    valid = {"x": 0.1, "y": 0.2, "width": 0.6, "height": 0.7}
    assert _schema_errors("pipeline-crop.schema.json", valid) == []
    assert validate_pipeline_crop_semantics(valid) == []

    # JSON Schema expresses normalized individual fields; semantic validation
    # must also reject a rectangle whose right/bottom edge leaves the unit square.
    overflow = {**valid, "x": 0.6, "width": 0.5}
    assert _schema_errors("pipeline-crop.schema.json", overflow) == []
    assert validate_pipeline_crop_semantics(overflow)

    for invalid in (
        {**valid, "x": -0.01},
        {**valid, "y": 1.01},
        {**valid, "width": 0},
        {**valid, "height": 1.01},
        {**valid, "width": "0.5"},
    ):
        assert _schema_errors("pipeline-crop.schema.json", invalid)
        assert validate_pipeline_crop_semantics(invalid)


def test_pipeline_settings_references_crop_without_reopening_raw_payloads() -> None:
    settings = {
        "crop": {"x": 0, "y": 0, "width": 1, "height": 1},
        "denoise": 0.25,
        "skip_optional_stages": [],
        "pin_intermediate": [1],
    }
    assert _schema_errors("pipeline-settings.schema.json", settings) == []
    assert validate_pipeline_settings_semantics(settings) == []
    run_schema = json.loads((ROOT / "packages/contracts/json-schema/pipeline-run.schema.json").read_text(encoding="utf-8"))
    assert run_schema["properties"]["settings"]["$ref"].endswith("pipeline-settings.schema.json")
    unsafe = {**settings, "crop": {"x": 0.9, "y": 0, "width": 0.2, "height": 1}}
    assert validate_pipeline_settings_semantics(unsafe)


def test_postgres_claim_has_real_skip_locked_row_lock_and_atomic_fence() -> None:
    store_type = PostgresPipelineStore
    assert store_type.__dict__.get("claim_stage") is not None
    source = inspect.getsource(store_type.__dict__["claim_stage"])
    helper_source = inspect.getsource(store_type.__dict__.get("_locked_stage_transition", store_type.__dict__["claim_stage"]))
    source = f"{source}\n{helper_source}"
    tree = _ast(source)
    skip_locked_calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        attribute = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if attribute == "with_for_update":
            skip_locked_calls.extend(
                isinstance(keyword.value, ast.Constant) and keyword.value.value is True
                for keyword in node.keywords
                if keyword.arg == "skip_locked"
            )
    assert "_locked_stage_transition" in source, "claim_stage must delegate to the durable lock/transition helper"
    assert any(skip_locked_calls), "Postgres claim must acquire a real SELECT ... FOR UPDATE SKIP LOCKED row lock"
    assert "session.commit" in source, "the locked transition must commit the row mutation in the same transaction"
    assert ".where(" in source or "where(" in source, "Postgres claim must scope its atomic CAS to the selected row"
    for field in ("fencing_token", "lease_owner", "lease_expires_at", "status"):
        assert f"row.{field}" in source or f"row.{field}".replace(".", "[") in source, (
            f"locked claim must guard/mutate the current DB {field}, not a stale process snapshot"
        )


def test_postgres_reads_reload_fresh_database_state_across_processes() -> None:
    store_type = PostgresPipelineStore
    load_source = inspect.getsource(store_type.__dict__["load_scope"])
    load_tree = _ast(load_source)
    assert "session_factory" in load_source and "session.scalars" in load_source
    assert not any(
        isinstance(node, ast.If) and "_hydrated_scopes" in ast.unparse(node.test)
        for node in ast.walk(load_tree)
    ), "load_scope must not skip the database query after first hydration"
    for method_name in ("get_pipeline", "get_run", "get_stage", "get_lineage", "list_pipelines", "list_runs"):
        method_source = inspect.getsource(store_type.__dict__[method_name])
        assert "load_scope" in method_source, f"{method_name} must reload the current DB snapshot"

    async def scenario() -> None:
        store = object.__new__(store_type)
        InMemoryPipelineStore.__init__(store)
        scope = _scope()
        run_id = "prun_aaaaaaaaaaaa"
        scope_key = (scope.principal_id, scope.session_id, scope.workspace_id, scope.project_id)
        store.runs[(scope_key, run_id)] = SimpleNamespace(
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
        )
        calls: list[ScopeContext] = []

        async def reload(current_scope: ScopeContext) -> None:
            calls.append(current_scope)

        store.load_scope = reload
        await store.get_run(scope, run_id)
        await store.get_run(scope, run_id)
        assert len(calls) == 2

    asyncio.run(scenario())


def test_worker_recovery_and_postgres_adapter_do_not_use_fake_deterministic_path() -> None:
    from apps.worker.runner import StudioWorker

    recover_source = inspect.getsource(StudioWorker.recover)
    assert "recover_expired_leases" in recover_source
    assert "pipeline_store" in recover_source and "recover_pipeline" in recover_source
    loop_source = inspect.getsource(StudioWorker.run_forever)
    assert loop_source.find("self.recover") < loop_source.find("self.run_pipeline_once"), (
        "the worker loop must recover expired Pipeline leases before claiming new work"
    )

    # Production methods must not delegate to InMemoryPipelineStore.process_next /
    # complete_stage through the generic _mutate fake execution path.
    for method_name in ("claim_stage", "complete_stage", "process_next"):
        method_source = inspect.getsource(PostgresPipelineStore.__dict__[method_name])
        assert "_mutate" not in method_source, f"PostgresPipelineStore.{method_name} must not run the fake deterministic adapter"
        assert "super()" not in method_source
    complete_path = _reachable_method_sources(PostgresPipelineStore, "complete_stage")
    assert "getattr(InMemoryPipelineStore" not in complete_path
    assert any(token in complete_path.lower() for token in ("executor", "adapter")), (
        "Postgres complete_stage must invoke a production executor/adapter rather than synthesize fake outputs"
    )
    assert any(token in complete_path for token in (".execute(", "execute_stage", "run_stage", "submit(")), (
        "Postgres complete_stage must call the production stage executor"
    )
    assert PostgresPipelineStore.is_fake is False


def test_pipeline_crop_runtime_validation_matches_typed_contract() -> None:
    async def scenario() -> None:
        store = InMemoryPipelineStore()
        scope = _scope()
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        plan = await store.create_pipeline(
            scope,
            {"pattern_ref": pattern.model_dump(mode="json")},
            idempotency_key="pipeline-crop-runtime-plan-001",
        )
        with pytest.raises((ValueError, TypeError)):
            await store.create_run(
                scope,
                plan.pipeline_id,
                identity_ref=identity,
                settings={"crop": {"x": 0.9, "y": 0, "width": 0.2, "height": 1}},
                idempotency_key="pipeline-crop-runtime-invalid-001",
                execute=False,
            )
        with pytest.raises((ValueError, TypeError)):
            await store.create_run(
                scope,
                plan.pipeline_id,
                identity_ref=identity,
                crop={"x": 0, "y": 0, "width": 0, "height": 1},
                idempotency_key="pipeline-crop-runtime-zero-001",
                execute=False,
            )
        valid = {"x": 0.1, "y": 0.2, "width": 0.6, "height": 0.7}
        run = await store.create_run(
            scope,
            plan.pipeline_id,
            identity_ref=identity,
            crop=valid,
            idempotency_key="pipeline-crop-runtime-valid-001",
            execute=False,
        )
        assert run.settings["crop"] == valid

    asyncio.run(scenario())
