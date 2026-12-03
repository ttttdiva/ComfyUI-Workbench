from __future__ import annotations

import asyncio
import inspect
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from generation_studio import pipeline as pipeline_domain
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
from generation_studio.pipeline import (
    FencingError,
    InMemoryPipelineStore,
    InvalidTransition,
    PipelineOutputRef,
    default_stage_contracts,
)
from tests.pipeline_contract.test_pipeline_contract import (
    _ScopedIdentityResolver,
    _identity_source_payload,
    _identity_store,
    _run_projection,
    _schema_errors,
    _scope,
    _stage_projection,
)
from packages.contracts.validate import _collect_effective_route_methods


ROOT = Path(__file__).resolve().parents[2]
PIPELINE_ROUTES = {
    "/api/v1/pipelines": {"GET", "POST"},
    "/api/v1/pipelines/{pipeline_id}": {"GET"},
    "/api/v1/pipelines/{pipeline_id}/runs": {"POST"},
    "/api/v1/pipeline-runs": {"GET"},
    "/api/v1/pipeline-runs/{pipeline_run_id}": {"GET"},
    "/api/v1/pipeline-runs/{pipeline_run_id}/rerun": {"POST"},
    "/api/v1/pipeline-runs/{pipeline_run_id}/invalidate": {"POST"},
    "/api/v1/pipeline-runs/{pipeline_run_id}/cancel": {"POST"},
    "/api/v1/pipeline-runs/{pipeline_run_id}/retry": {"POST"},
    "/api/v1/pipeline-runs/{pipeline_run_id}/lineage": {"GET"},
    "/api/v1/stage-runs/{stage_run_id}": {"GET"},
}


def test_pipeline_fastapi_route_and_injection_parity() -> None:
    from apps.api.main import create_app
    assert "pipeline_store" in inspect.signature(create_app).parameters
    app = create_app(scope=_scope(), pipeline_store=InMemoryPipelineStore())
    for path, expected in PIPELINE_ROUTES.items():
        actual = _collect_effective_route_methods(app.routes).get(path, set())
        assert expected <= actual, f"{path} is missing {sorted(expected - actual)}"


def test_pipeline_public_projection_redacts_server_owned_image_binding() -> None:
    from apps.api.main import PipelineRunCreateRequest, _pipeline_run_payload

    binding = {
        "image_selection": {
            "image_model_selection_id": "ims_pipeline_public_0001",
            "engine_id": "comfy",
            "family_id": "sdxl",
            "model_id": "imd_pipeline_public_0001",
            "settings": {},
        },
        "image_model_descriptor_id": "imd_pipeline_public_0001",
        "provider_model_id": "private/checkpoint.safetensors",
        "workflow_definition_id": "wfd_pipeline_public_0001",
        "workflow_version_id": "wfv_pipeline_public_0001",
        "workflow_definition_hash": "a" * 64,
        "compiled_graph_hash": "b" * 64,
        "compiler_version": "studio-compiler/1",
        "binding_checksum": "c" * 64,
    }
    projected = _pipeline_run_payload({"settings": {"image_execution_binding": binding, "seed": 7}, "stage_runs": []})
    assert projected["settings"] == {"seed": 7}
    with pytest.raises(ValueError, match="server-owned"):
        PipelineRunCreateRequest.model_validate(
            {
                "workspace_id": "wsp_pipeline_public_0001",
                "project_id": "prj_pipeline_public_0001",
                "identity_source": {
                    "source_type": "identity_version",
                    "source_id": "idv_pipeline_public_0001",
                    "mode": "change",
                },
                "settings": {"image_execution_binding": binding},
                "idempotency_key": "pipeline-public-binding-0001",
            }
        )


def test_pipeline_canonical_http_plan_run_partial_rerun_and_lineage() -> None:
    from apps.api.main import create_app
    async def arrange():
        scope = _scope()
        resolver = _ScopedIdentityResolver()
        store = _identity_store(resolver)
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity_a = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        identity_b = await store.register_source(scope, "identity", "idv_bbbbbbbbbbbb")
        resolver.set(scope, identity_a.ref_id, identity_a.checksum, backing_assets=(("ast_http_identity_a", "1" * 64),))
        resolver.set(scope, identity_b.ref_id, identity_b.checksum, backing_assets=(("ast_http_identity_b", "2" * 64),))
        await store.register_source(scope, "asset", "ast_http_identity_a", "1" * 64)
        await store.register_source(scope, "asset", "ast_http_identity_b", "2" * 64)
        return store, scope, pattern, identity_a, identity_b

    store, scope, pattern, identity_a, identity_b = asyncio.run(arrange())
    plan_request = {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "pattern_ref": pattern.model_dump(mode="json"),
        "stage_contracts": [stage.model_dump(mode="json") for stage in default_stage_contracts()],
        "name": "Contract pipeline",
        "idempotency_key": "pipeline-http-plan-001",
    }
    app = create_app(scope=scope, pipeline_store=store)
    with TestClient(app) as client:
        created_plan = client.post("/api/v1/pipelines", json=plan_request)
        assert created_plan.status_code == 201, created_plan.text
        plan = created_plan.json()
        assert _schema_errors("pipeline-plan.schema.json", plan) == []
        replay_plan = client.post("/api/v1/pipelines", json=plan_request)
        assert replay_plan.status_code == 201
        assert replay_plan.json()["pipeline_id"] == plan["pipeline_id"]
        conflict_plan = client.post("/api/v1/pipelines", json={**plan_request, "name": "Changed body"})
        assert conflict_plan.status_code == 409

        page = client.get(
            "/api/v1/pipelines",
            params={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "limit": 20},
        )
        assert page.status_code == 200, page.text
        assert page.json()["items"][0]["pipeline_id"] == plan["pipeline_id"]
        assert client.get(f"/api/v1/pipelines/{plan['pipeline_id']}").json() == plan

        run_request = {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "identity_source": _identity_source_payload(identity_a.ref_id),
            "seed": 101,
            "settings": {"denoise": 0.25},
            "skip_optional_stages": [],
            "pin_intermediate": [1],
            "idempotency_key": "pipeline-http-run-001",
        }
        created_run = client.post(f"/api/v1/pipelines/{plan['pipeline_id']}/runs", json=run_request)
        assert created_run.status_code == 202, created_run.text
        run = created_run.json()
        assert _schema_errors("pipeline-run.schema.json", run) == []
        # REUSE-03's browser boundary accepts only the typed ID/mode intent;
        # a legacy identity_ref or any server-owned checksum/binding field is
        # rejected before the pipeline store can allocate a Run.
        legacy_request = {key: value for key, value in run_request.items() if key != "identity_source"}
        legacy_request.update({"identity_ref": identity_a.model_dump(mode="json"), "idempotency_key": "pipeline-http-legacy-001"})
        assert client.post(f"/api/v1/pipelines/{plan['pipeline_id']}/runs", json=legacy_request).status_code == 422
        unsafe_request = {
            **run_request,
            "idempotency_key": "pipeline-http-unsafe-001",
            "identity_source": {**run_request["identity_source"], "identity_version_checksum": "a" * 64},
        }
        assert client.post(f"/api/v1/pipelines/{plan['pipeline_id']}/runs", json=unsafe_request).status_code == 422
        assert client.get(f"/api/v1/pipeline-runs/{run['pipeline_run_id']}").status_code == 200
        stage_one = next(item for item in run["stage_runs"] if item["stage_index"] == 1)
        stage_one_checksum = stage_one["output_refs"][0]["checksum"]

        rerun_request = {
            "from_stage": 2,
            "mode": "from_stage",
            "identity_source": _identity_source_payload(identity_b.ref_id),
            "seed": None,
            "settings": {"denoise": 0.3},
            "skip_optional_stages": [],
            "pin_intermediate": [1],
            "expected_stage_checksums": {"1": stage_one_checksum},
            "idempotency_key": "pipeline-http-rerun-001",
        }
        child_response = client.post(f"/api/v1/pipeline-runs/{run['pipeline_run_id']}/rerun", json=rerun_request)
        assert child_response.status_code == 202, child_response.text
        child = child_response.json()
        assert _schema_errors("pipeline-run.schema.json", child) == []
        assert child["stage_runs"][0]["stage_run_id"] == stage_one["stage_run_id"]
        assert child["stage_runs"][0]["output_refs"][0]["checksum"] == stage_one_checksum
        replay_child = client.post(f"/api/v1/pipeline-runs/{run['pipeline_run_id']}/rerun", json=rerun_request)
        assert replay_child.status_code == 202
        assert replay_child.json()["pipeline_run_id"] == child["pipeline_run_id"]
        changed_child = client.post(
            f"/api/v1/pipeline-runs/{run['pipeline_run_id']}/rerun",
            json={**rerun_request, "seed": 202},
        )
        assert changed_child.status_code == 409

        lineage = client.get(f"/api/v1/pipeline-runs/{child['pipeline_run_id']}/lineage")
        assert lineage.status_code == 200, lineage.text
        assert [item["stage_index"] for item in lineage.json()["stages"]] == [3, 2, 1]
        for stage in lineage.json()["stages"]:
            assert _schema_errors("pipeline-stage-run.schema.json", stage) == []
        assert client.get(f"/api/v1/stage-runs/{child['stage_runs'][0]['stage_run_id']}").status_code == 200

        foreign_body = {**run_request, "workspace_id": "wsp_bbbbbbbbbbbb"}
        assert client.post(f"/api/v1/pipelines/{plan['pipeline_id']}/runs", json=foreign_body).status_code == 403


def test_pipeline_cancel_wins_against_stale_worker_and_claim_is_fenced() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryPipelineStore()
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        plan = await store.create_pipeline(scope, {"pattern_ref": pattern.model_dump(mode="json")}, idempotency_key="pipeline-fence-plan-001")
        run = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-fence-run-001", execute=False)
        worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
        stage = run.stage_runs[0]
        claims = await asyncio.gather(
            store.claim_stage(worker_scope, stage.stage_run_id, "wrk_aaaaaaaaaaaa"),
            store.claim_stage(worker_scope, stage.stage_run_id, "wrk_bbbbbbbbbbbb"),
            return_exceptions=True,
        )
        leases = [item for item in claims if not isinstance(item, Exception)]
        failures = [item for item in claims if isinstance(item, Exception)]
        assert len(leases) == 1 and len(failures) == 1
        assert isinstance(failures[0], InvalidTransition)
        lease = leases[0]
        await store.cancel_run(scope, run.pipeline_run_id)
        with pytest.raises((FencingError, InvalidTransition)):
            await store.complete_stage(worker_scope, stage.stage_run_id, lease.lease_owner or "", lease.fencing_token)
        assert (await store.get_run(scope, run.pipeline_run_id)).status == "cancelled"

    asyncio.run(scenario())


def test_pipeline_invalidation_clears_stale_final_and_rejects_cross_run_output() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryPipelineStore()
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        plan = await store.create_pipeline(scope, {"pattern_ref": pattern.model_dump(mode="json")}, idempotency_key="pipeline-stale-plan-001")
        completed = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-stale-run-001")
        assert completed.final_output_ref is not None
        await store.invalidate_downstream(scope, completed.pipeline_run_id, from_stage=2, reason="identity")
        invalidated = await store.get_run(scope, completed.pipeline_run_id)
        assert invalidated.final_output_ref is None

        first = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-inject-a-001", execute=False)
        second = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-inject-b-001")
        foreign_output: PipelineOutputRef = second.stage_runs[0].output_refs[0]
        worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
        lease = await store.claim_stage(worker_scope, first.stage_runs[0].stage_run_id, "wrk_inject_0001")
        with pytest.raises((ValueError, ScopeViolation)):
            await store.complete_stage(
                worker_scope,
                first.stage_runs[0].stage_run_id,
                lease.lease_owner or "",
                lease.fencing_token,
                output=foreign_output,
            )

    asyncio.run(scenario())


def test_pipeline_create_and_rerun_faults_roll_back_aggregate_and_idempotency() -> None:
    async def scenario() -> None:
        scope = _scope()
        store = InMemoryPipelineStore()
        pattern = await store.register_source(scope, "pattern", "ptv_aaaaaaaaaaaa")
        identity = await store.register_source(scope, "identity", "idv_aaaaaaaaaaaa")
        plan = await store.create_pipeline(scope, {"pattern_ref": pattern.model_dump(mode="json")}, idempotency_key="pipeline-rollback-plan-001")

        original = store._materialize_stage_runs
        store._materialize_stage_runs = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("aggregate fault"))
        before_runs = set(store.runs)
        before_idempotency = set(store.run_idempotency)
        with pytest.raises(RuntimeError, match="aggregate fault"):
            await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-rollback-run-001", execute=False)
        assert set(store.runs) == before_runs
        assert set(store.run_idempotency) == before_idempotency
        store._materialize_stage_runs = original

        parent = await store.create_run(scope, plan.pipeline_id, identity_ref=identity, idempotency_key="pipeline-rollback-parent-001")
        store._materialize_stage_runs = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("rerun fault"))
        before_runs = set(store.runs)
        before_idempotency = set(store.rerun_idempotency)
        with pytest.raises(RuntimeError, match="rerun fault"):
            await store.rerun_from_stage(scope, parent.pipeline_run_id, stage_index=2, idempotency_key="pipeline-rollback-rerun-001")
        assert set(store.runs) == before_runs
        assert set(store.rerun_idempotency) == before_idempotency

    asyncio.run(scenario())


def test_pipeline_postgres_restart_surface_and_0008_offline_migration() -> None:
    store_type = getattr(pipeline_domain, "PostgresPipelineStore", None)
    assert store_type is not None, "PostgresPipelineStore is required for restart-safe Pipeline routes"
    required = {
        "create_pipeline", "list_pipelines", "get_pipeline", "create_run", "list_runs", "get_run",
        "rerun_from_stage", "invalidate_downstream", "cancel_run", "retry_run", "get_lineage", "get_stage",
        "claim_stage", "complete_stage", "recover_expired_leases",
    }
    assert required <= set(store_type.__dict__), "Postgres reads/writes must not inherit process-local cache behavior"
    combined = "\n".join(inspect.getsource(store_type.__dict__[name]) for name in required)
    assert "fencing_token" in combined and "lease" in combined
    assert "with_for_update" in combined or "skip_locked" in combined
    assert "idempotency" in combined and "session" in combined

    migrations = sorted((ROOT / "db/migrations/versions").glob("0008*_pipeline*.py"))
    assert len(migrations) == 1, "one canonical 0008 Pipeline runtime migration is required"
    source = migrations[0].read_text(encoding="utf-8").lower()
    for token in (
        "pipeline_plans", "pipeline_runs", "pipeline_stage_runs", "pipeline_intermediates",
        "fencing_token", "lease_owner", "lease_expires_at", "idempotency_key", "foreign key", "unique",
    ):
        assert token in source
    result = subprocess.run(
        [sys.executable, "-m", "alembic", "-c", "db/migrations/alembic.ini", "upgrade", "head", "--sql"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    sql = result.stdout.lower()
    assert migrations[0].stem.lower() in sql
    assert "pipeline_stage_runs" in sql and "foreign key" in sql
