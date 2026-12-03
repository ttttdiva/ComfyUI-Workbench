from __future__ import annotations

import asyncio
import inspect
from datetime import datetime, timedelta, timezone

import pytest
import yaml
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue
from generation_studio.repository import PostgresRunRepository
from packages.contracts.validate import validate_output_source_semantics
from generation_studio.core import InMemoryCoreStore
from generation_studio.llm import InMemoryPromptStore, PromptRequest


def _scope(*, project_id: str | None = None) -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
        project_id=project_id or opaque_id("prj"), role=MembershipRole.OWNER,
    )


def test_openapi_hydration_routes_are_scoped_cursor_pages() -> None:
    document = yaml.safe_load(open("packages/contracts/openapi.yaml", encoding="utf-8"))
    expected = {
        "/api/v1/jobs": "JobPage", "/api/v1/identity-packs": "IdentityPackPage", "/api/v1/patterns": "PatternPage",
        "/api/v1/batches": "BatchPage", "/api/v1/evaluations": "EvaluationPage",
        "/api/v1/evaluations/history": "EvaluationPage", "/api/v1/revisions": "RevisionPage",
    }
    required_parameters = {
        "#/components/parameters/WorkspaceQuery", "#/components/parameters/ProjectQuery",
        "#/components/parameters/CursorQuery", "#/components/parameters/LimitQuery",
    }
    for path, page in expected.items():
        operation = document["paths"][path]["get"]
        refs = {entry.get("$ref") for entry in operation["parameters"] if "$ref" in entry}
        assert required_parameters <= refs
        schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
        assert schema == {"$ref": f"#/components/schemas/{page}"}


def test_testclient_transport_hydrates_empty_scoped_pages_and_capabilities() -> None:
    scope = _scope()
    params = {"workspace_id": scope.workspace_id, "project_id": scope.project_id, "limit": 20}
    with TestClient(create_app(scope=scope)) as client:
        for path in ("/api/v1/jobs", "/api/v1/identity-packs", "/api/v1/patterns", "/api/v1/batches", "/api/v1/evaluations", "/api/v1/revisions"):
            response = client.get(path, params=params)
            assert response.status_code == 200, (path, response.text)
            body = response.json()
            assert body["scope"] == {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
            assert isinstance(body["items"], list)
            assert body["next_cursor"] is None or body["next_cursor"].startswith("cur_")

        capabilities = client.get("/api/v1/assistant/capabilities")
        assert capabilities.status_code == 200, capabilities.text
        body = capabilities.json()
        assert body["workspace_id"] == scope.workspace_id and body["project_id"] == scope.project_id
        assert body["providers"]
        assert all(provider["server_issued"] is True for provider in body["providers"])
        assert all(model["server_issued"] is True and model["verification"] in {"fake", "configured", "verified", "blocked"} for provider in body["providers"] for model in provider["models"])
        assert all(provider["version_refs"] for provider in body["providers"])
        assert all(
            ref["purpose"] == ref["output_format"]["purpose"]
            and ref["system_instruction"]["system_instruction_version_id"].startswith("siv_")
            and ref["few_shot_set"]["few_shot_set_version_id"].startswith("fsv_")
            and ref["output_format"]["output_format_version_id"].startswith("ofv_")
            and all(ref[name]["label"] for name in ("system_instruction", "few_shot_set", "output_format"))
            for provider in body["providers"] for ref in provider["version_refs"]
        )


@pytest.mark.asyncio
async def test_two_workers_claim_distinct_runs_and_recovery_releases_expired_lease() -> None:
    scope = _scope()
    queue = InMemoryRunQueue(lease_seconds=30)
    first = await queue.create_run(scope, {"seed": 1}, idempotency_key="review-claim-01")
    second = await queue.create_run(scope, {"seed": 2}, idempotency_key="review-claim-02")
    lease_a, lease_b = await asyncio.gather(
        queue.claim_next(scope, opaque_id("wrk")), queue.claim_next(scope, opaque_id("wrk")),
    )
    assert lease_a is not None and lease_b is not None
    assert {lease_a.run_id, lease_b.run_id} == {first.run.run_id, second.run.run_id}
    stale = queue._runs[lease_a.run_id]  # deterministic fake persistence boundary
    stale.lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    recovered = await queue.recover_expired()
    assert lease_a.run_id in recovered
    next_lease = await queue.claim_next(scope, opaque_id("wrk"))
    assert next_lease is not None and next_lease.run_id == lease_a.run_id
    assert next_lease.fencing_token > lease_a.fencing_token


@pytest.mark.asyncio
async def test_seed_only_reroll_replay_returns_one_child_and_one_revision() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    core = InMemoryCoreStore(queue)
    parent = await queue.create_run(scope, {"seed": 1}, idempotency_key="review-parent-01")
    body = {"seed": 2, "seed_only": True, "idempotency_key": "review-reroll-replay-01"}
    first, replay = await asyncio.gather(
        core.reroll(scope, parent.run.run_id, body), core.reroll(scope, parent.run.run_id, body),
    )
    assert replay.revision_id == first.revision_id
    assert replay.child_run_id == first.child_run_id
    assert len([row for row in core.revisions.values() if row.parent_run_id == parent.run.run_id]) == 1


@pytest.mark.asyncio
async def test_prompt_jobs_have_single_claim_leases_attempts_cancel_and_recovery() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    def request(key: str, text: str) -> PromptRequest:
        return PromptRequest(
            media="image", purpose="image_prompt", request=text, provider_id="fake", model_id="fake-v1",
            system_instruction_version=1, few_shot_version=1, output_format_version=1, idempotency_key=key,
        )
    jobs = [
        await store.create_job(scope, request("review-prompt-claim-01", "first")),
        await store.create_job(scope, request("review-prompt-claim-02", "second")),
    ]
    worker_a, worker_b = opaque_id("wrk"), opaque_id("wrk")
    claimed_a, claimed_b = await asyncio.gather(
        store.claim_job(scope, worker_id=worker_a), store.claim_job(scope, worker_id=worker_b),
    )
    assert claimed_a is not None and claimed_b is not None
    assert {claimed_a.job_id, claimed_b.job_id} == {job.job_id for job in jobs}
    assert claimed_a.attempt == claimed_b.attempt == 1
    assert claimed_a.lease_expires_at and claimed_b.lease_expires_at

    store.jobs[claimed_a.job_id] = store.jobs[claimed_a.job_id].model_copy(
        update={"lease_expires_at": datetime.now(timezone.utc) - timedelta(seconds=1)}
    )
    recovered = await store.recover_jobs(scope)
    assert [job.job_id for job in recovered] == [claimed_a.job_id]
    reclaimed = await store.claim_job(scope, worker_id=opaque_id("wrk"))
    assert reclaimed is not None and reclaimed.job_id == claimed_a.job_id and reclaimed.attempt == 2

    cancelled = await store.cancel_job(scope, claimed_b.job_id)
    assert cancelled.cancel_requested is True and cancelled.cancellation_requested_at is not None


def test_postgres_claim_and_recovery_publish_skip_locked_race_contract() -> None:
    assert "with_for_update(skip_locked=True)" in inspect.getsource(PostgresRunRepository.claim_next)
    assert "with_for_update(skip_locked=True)" in inspect.getsource(PostgresRunRepository.recover_expired)


def test_output_source_discriminator_rejects_cross_type_opaque_ids() -> None:
    assert validate_output_source_semantics({"source_type": "batch", "source_id": "run_aaaaaaaaaaaa"})
    assert validate_output_source_semantics({"source_type": "workflow_proposal", "source_id": "wfp_aaaaaaaaaaaa"}) == []


def test_unknown_assets_profiles_operations_and_cross_scope_are_closed() -> None:
    scope = _scope()
    params = {"workspace_id": scope.workspace_id, "project_id": scope.project_id}
    with TestClient(create_app(scope=scope)) as client:
        references = [
            {"asset_id": f"ast_{index:012d}", "role": role, "weight": 1, "decision": "approved"}
            for index, role in enumerate(("face", "body", "style"), 1)
        ]
        missing_asset = client.post("/api/v1/identity-packs", json={**params, "label": "unknown-assets", "promptless": True, "references": references})
        assert missing_asset.status_code == 404
        missing_profile = client.post("/api/v1/compose/preview", json={
            **params, "identity_version_id": "idv_aaaaaaaaaaaa", "pattern_version_ids": ["ptv_aaaaaaaaaaaa"],
            "render_profile_id": "rpf_aaaaaaaaaaaa", "seeds": [1],
        })
        assert missing_profile.status_code == 404
        unknown_operation = client.post("/api/v1/workflow-proposals", json={
            **params, "prompt_draft_id": "pdr_aaaaaaaaaaaa", "prompt_revision_id": "prv_aaaaaaaaaaaa",
            "parent_prompt_revision_id": None, "context_refs": [], "context_checksum": "0" * 64,
            "workflow_selector_id": "wsl_aaaaaaaaaaaa", "operation": "raw_graph",
            "semantic_diff": [{"field": "seed", "name": "seed", "before": 1, "after": 2}],
            "idempotency_key": "review-operation-01",
        })
        assert unknown_operation.status_code == 422
        cross_scope = client.get("/api/v1/jobs", params={**params, "workspace_id": "wsp_bbbbbbbbbbbb"})
        assert cross_scope.status_code in {403, 404}
        for method, path in (
            (client.get, "/api/v1/contact-sheets"),
            (client.post, "/api/v1/contact-sheets"),
            (client.get, "/api/v1/contact-sheets/cts_aaaaaaaaaaaa"),
            (client.post, "/api/v1/contact-sheets/cts_aaaaaaaaaaaa/winner"),
        ):
            assert method(path).status_code == 404


def test_http_idempotency_payload_conflict_and_reroll_fault_use_stable_errors() -> None:
    scope = _scope()
    with TestClient(create_app(scope=scope)) as client:
        first = client.post("/api/v1/jobs", json={"idempotency_key": "review-http-idempotency-01", "seed": 1})
        assert first.status_code == 202, first.text
        conflict = client.post("/api/v1/jobs", json={"idempotency_key": "review-http-idempotency-01", "seed": 2})
        assert conflict.status_code == 409
        assert set(conflict.json()) == {"error"}
        assert conflict.json()["error"]["request_id"].startswith("req_")

        reroll = client.post("/api/v1/jobs/run_aaaaaaaaaaaa/reroll", json={
            "seed": 2, "seed_only": True, "idempotency_key": "review-reroll-fault-01",
        })
        assert reroll.status_code == 404
        assert set(reroll.json()) == {"error"}
