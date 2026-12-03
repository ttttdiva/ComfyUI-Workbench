"""worker用Postgres RegistryがH3 Productionのverified recordを解決できる契約。"""
from __future__ import annotations

import hashlib
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3_production import ProductionError
from generation_studio.h3_production_runtime import WorkflowPin, canonical, workflow_record
from generation_studio.pipeline_executor import PostgresWorkflowRegistry, WorkflowVerificationError
from generation_studio.workflow import WorkflowVersionRecord

GRAPH = {"extract": {"class_type": "MiniMaxH3RefModExtract", "inputs": {}}}
GRAPH_HASH = hashlib.sha256(canonical(GRAPH).encode()).hexdigest()


def worker_scope(project_id: str | None = None) -> ScopeContext:
    return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
                        project_id=project_id or opaque_id("prj"), role=MembershipRole.WORKER)


def pin(version_id: str) -> WorkflowPin:
    return WorkflowPin(version_id=version_id, compiled_graph_hash=GRAPH_HASH, output_node="extract")


def registry_returning(monkeypatch, outcome):
    calls = []

    async def fake_get(self, version_id, *, scope=None):
        calls.append((version_id, scope))
        if isinstance(outcome, Exception):
            raise outcome
        return outcome
    monkeypatch.setattr(PostgresWorkflowRegistry, "get", fake_get)
    return PostgresWorkflowRegistry(session_factory=None), calls


async def test_worker_registry_resolves_verified_record_for_h3(monkeypatch):
    # 実運用で、worker RegistryのWorkflowVersionRecordにverification/scopeが無く
    # RefMod/Production Runが必ずworkflow_unverifiedで隔離された回帰。
    scope = worker_scope()
    version_id = opaque_id("wfv")
    record = WorkflowVersionRecord(definition_id=opaque_id("wfd"), version_id=version_id, version=1,
        definition_hash="d" * 64, compiled_graph_hash=GRAPH_HASH, compiler_version="studio-compiler/1",
        definition=SimpleNamespace(runtime_bindings=None), compiled_graph=GRAPH)
    registry, calls = registry_returning(monkeypatch, record)

    resolved = await workflow_record(registry, scope, pin(version_id))

    assert calls == [(version_id, scope)]
    assert resolved["verification"] == "verified" and resolved["active"] is True
    assert (resolved["workspace_id"], resolved["project_id"]) == (scope.workspace_id, scope.project_id)
    assert resolved["version_id"] == resolved["workflow_version_id"] == version_id
    assert resolved["compiled_graph"] == GRAPH and resolved["compiled_graph"] is not GRAPH


async def test_worker_registry_keeps_unverified_versions_blocked(monkeypatch):
    registry, _ = registry_returning(monkeypatch, WorkflowVerificationError("workflow version is not active or runtime verified"))
    with pytest.raises(WorkflowVerificationError):
        await workflow_record(registry, worker_scope(), pin(opaque_id("wfv")))


async def test_worker_registry_requires_project_scope(monkeypatch):
    registry, calls = registry_returning(monkeypatch, None)
    scope = worker_scope().model_copy(update={"project_id": None})
    with pytest.raises(WorkflowVerificationError):
        await registry.get_version(scope, opaque_id("wfv"))
    assert calls == []


async def test_worker_registry_graph_drift_is_still_rejected(monkeypatch):
    version_id = opaque_id("wfv")
    drifted = {"extract": {"class_type": "MiniMaxH3RefModExtract", "inputs": {"name": "other"}}}
    record = WorkflowVersionRecord(definition_id=opaque_id("wfd"), version_id=version_id, version=1,
        definition_hash="d" * 64, compiled_graph_hash=GRAPH_HASH, compiler_version="studio-compiler/1",
        definition=SimpleNamespace(runtime_bindings=None), compiled_graph=drifted)
    registry, _ = registry_returning(monkeypatch, record)
    with pytest.raises(ProductionError) as exc:
        await workflow_record(registry, worker_scope(), pin(version_id))
    assert exc.value.code == "workflow_drift"


class _FakeSession:
    def __init__(self, version, definition, capabilities):
        self.version = version
        self.definition = definition
        self.capabilities = capabilities

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def scalar(self, statement):
        from generation_studio.models import WorkflowDefinition, WorkflowVersion

        entity = statement.column_descriptions[0]["entity"]
        if entity is WorkflowVersion:
            return self.version
        if entity is WorkflowDefinition:
            return self.definition
        return None

    async def scalars(self, statement):
        class Rows:
            def __init__(self, items):
                self.items = items

            def all(self):
                return self.items

        return Rows(self.capabilities)


def _proof_registry_fixture(scope, *, proof_id="proof-first", binding=None, state="reserved", run_id=None):
    version_id = opaque_id("wfv")
    definition_id = opaque_id("wfd")
    version = SimpleNamespace(
        id=version_id,
        definition_id=definition_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        immutable=True,
        version=1,
        definition_hash="d" * 64,
        compiled_graph_hash=GRAPH_HASH,
        compiler_version="studio-compiler/1",
        studio_definition_json={},
        compiled_graph_json=GRAPH,
    )
    definition = SimpleNamespace(
        id=definition_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        active_version_id=None,
    )
    evidence = {
        "proof_id": proof_id,
        "state": state,
        "idempotency_key": "proof-reservation-key",
        "binding": binding or {},
    }
    if run_id is not None:
        evidence["run_id"] = run_id
    capability = SimpleNamespace(
        capability="runtime_initial_proof",
        available=False,
        evidence_json=evidence,
    )
    registry = PostgresWorkflowRegistry(
        session_factory=lambda: _FakeSession(version, definition, [capability])
    )
    return registry, version_id, capability


def _expected_proof_binding(scope, version_id):
    return {
        "proof_id": "proof-first",
        "version_id": version_id,
        "compiled_graph_hash": GRAPH_HASH,
        "run_key": "h3run-proof-first",
        "run_id": "run-proof-first",
        "production_id": "h3prod_" + "a" * 32,
        "production_revision": 7,
        "scene_id": "shot_scene_0000001",
        "snapshot_sha256": "e" * 64,
        "reference_pins": [{
            "reference_id": "h3ref_" + "b" * 32,
            "revision": 2,
            "asset_id": "ast_" + "c" * 32,
            "checksum": "f" * 64,
        }],
    }


async def test_initial_runtime_proof_getter_accepts_only_matching_scoped_reservation(monkeypatch):
    monkeypatch.setattr(
        "generation_studio.workflow._assert_persisted_version_safe",
        lambda version: SimpleNamespace(runtime_bindings=None),
    )
    scope = worker_scope()
    expected = _expected_proof_binding(scope, "unused")
    registry, version_id, capability = _proof_registry_fixture(scope, binding=expected, run_id="run-proof-first")
    expected = _expected_proof_binding(scope, version_id)
    capability.evidence_json["binding"] = {
        key: value for key, value in expected.items()
        if key not in {"proof_id", "version_id", "compiled_graph_hash", "run_id"}
    }

    resolved = await registry.get_initial_runtime_proof(
        scope,
        version_id,
        expected["proof_id"],
        run_key=expected["run_key"],
        run_id=expected["run_id"],
        production_id=expected["production_id"],
        production_revision=expected["production_revision"],
        scene_id=expected["scene_id"],
        snapshot_sha256=expected["snapshot_sha256"],
        expected_compiled_graph_hash=expected["compiled_graph_hash"],
        reference_pins=expected["reference_pins"],
    )

    assert resolved["verification"] == "unverified"
    assert resolved["active"] is False and resolved["immutable"] is True
    assert resolved["compiled_graph"] == GRAPH and resolved["compiled_graph"] is not GRAPH
    assert resolved["initial_runtime_proof"]["proof_id"] == expected["proof_id"]
    with pytest.raises(WorkflowVerificationError):
        await registry.get(version_id, scope=scope)
    with pytest.raises(WorkflowVerificationError):
        await registry.get_version(scope, version_id)


@pytest.mark.parametrize("changed", [
    {"proof_id": "proof-other"},
    {"run_key": "h3run-other"},
    {"production_id": "h3prod_" + "d" * 32},
    {"production_revision": 8},
    {"scene_id": "shot_scene_0000002"},
    {"snapshot_sha256": "0" * 64},
    {"expected_compiled_graph_hash": "0" * 64},
    {"reference_pins": []},
])
async def test_initial_runtime_proof_getter_rejects_unmatched_run_or_reservation(monkeypatch, changed):
    monkeypatch.setattr(
        "generation_studio.workflow._assert_persisted_version_safe",
        lambda version: SimpleNamespace(runtime_bindings=None),
    )
    scope = worker_scope()
    registry, version_id, capability = _proof_registry_fixture(scope, binding={})
    expected = _expected_proof_binding(scope, version_id)
    capability.evidence_json["binding"] = {
        key: value for key, value in expected.items()
        if key not in {"proof_id", "version_id", "compiled_graph_hash", "run_id"}
    }
    args = {
        "proof_id": expected["proof_id"],
        "run_key": expected["run_key"],
        "run_id": expected["run_id"],
        "production_id": expected["production_id"],
        "production_revision": expected["production_revision"],
        "scene_id": expected["scene_id"],
        "snapshot_sha256": expected["snapshot_sha256"],
        "expected_compiled_graph_hash": expected["compiled_graph_hash"],
        "reference_pins": expected["reference_pins"],
    }
    args.update(changed)
    with pytest.raises(WorkflowVerificationError):
        await registry.get_initial_runtime_proof(scope, version_id, **args)


async def test_initial_runtime_proof_getter_rejects_wrong_project_scope(monkeypatch):
    monkeypatch.setattr(
        "generation_studio.workflow._assert_persisted_version_safe",
        lambda version: SimpleNamespace(runtime_bindings=None),
    )
    scope = worker_scope()
    registry, version_id, capability = _proof_registry_fixture(scope, binding={})
    expected = _expected_proof_binding(scope, version_id)
    capability.evidence_json["binding"] = {
        key: value for key, value in expected.items()
        if key not in {"proof_id", "version_id", "compiled_graph_hash", "run_id"}
    }
    wrong_scope = scope.model_copy(update={"project_id": opaque_id("prj")})
    with pytest.raises(WorkflowVerificationError):
        await registry.get_initial_runtime_proof(
            wrong_scope,
            version_id,
            expected["proof_id"],
            run_key=expected["run_key"],
            run_id=expected["run_id"],
            production_id=expected["production_id"],
            production_revision=expected["production_revision"],
            scene_id=expected["scene_id"],
            snapshot_sha256=expected["snapshot_sha256"],
            expected_compiled_graph_hash=expected["compiled_graph_hash"],
            reference_pins=expected["reference_pins"],
        )


async def test_initial_runtime_proof_getter_rejects_another_bound_run(monkeypatch):
    monkeypatch.setattr("generation_studio.workflow._assert_persisted_version_safe",
                        lambda version: SimpleNamespace(runtime_bindings=None))
    scope = worker_scope()
    registry, version_id, capability = _proof_registry_fixture(scope, binding={}, run_id="run-original")
    expected = _expected_proof_binding(scope, version_id)
    capability.evidence_json["binding"] = {key: value for key, value in expected.items()
        if key not in {"proof_id", "version_id", "compiled_graph_hash", "run_id"}}
    with pytest.raises(WorkflowVerificationError):
        await registry.get_initial_runtime_proof(
            scope, version_id, expected["proof_id"], run_key=expected["run_key"], run_id="run-other",
            production_id=expected["production_id"], production_revision=expected["production_revision"],
            scene_id=expected["scene_id"], snapshot_sha256=expected["snapshot_sha256"],
            expected_compiled_graph_hash=expected["compiled_graph_hash"], reference_pins=expected["reference_pins"])


@pytest.mark.parametrize("state", ["submitted", "verified"])
async def test_recovery_proof_resolves_bound_run_and_preserves_verified_gate(monkeypatch, state):
    from unittest.mock import AsyncMock
    monkeypatch.setattr("generation_studio.workflow._assert_persisted_version_safe",
                        lambda version: SimpleNamespace(runtime_bindings=None))
    scope = worker_scope()
    registry, version_id, capability = _proof_registry_fixture(scope, binding={}, state=state, run_id="run-proof-first")
    expected = _expected_proof_binding(scope, version_id)
    capability.evidence_json.update(binding={key: value for key, value in expected.items()
        if key not in {"proof_id", "version_id", "compiled_graph_hash", "run_id"}},
        graph_hash="a" * 64, prompt_id="prompt-original")
    registry.get = AsyncMock(return_value=SimpleNamespace())
    args = dict(run_key=expected["run_key"], run_id=expected["run_id"],
                production_id=expected["production_id"], production_revision=expected["production_revision"],
                scene_id=expected["scene_id"], snapshot_sha256=expected["snapshot_sha256"],
                expected_compiled_graph_hash=expected["compiled_graph_hash"], reference_pins=expected["reference_pins"])
    result = await registry.get_initial_runtime_proof_for_recovery(scope, version_id, expected["proof_id"], **args)
    assert result["initial_runtime_proof"]["prompt_id"] == "prompt-original"
    assert registry.get.await_count == (1 if state == "verified" else 0)
    with pytest.raises(WorkflowVerificationError):
        await registry.get_initial_runtime_proof_for_recovery(scope, version_id, "wrong-proof", **args)
    with pytest.raises(WorkflowVerificationError):
        await registry.get_initial_runtime_proof_for_recovery(scope, version_id, expected["proof_id"], **(args | {"run_id": "other"}))
    with pytest.raises(WorkflowVerificationError):
        await registry.get_initial_runtime_proof_for_recovery(scope.model_copy(update={"project_id": opaque_id("prj")}), version_id, expected["proof_id"], **args)
    if state == "verified":
        registry.get.side_effect = WorkflowVerificationError("workflow version is not active or runtime verified")
        with pytest.raises(WorkflowVerificationError):
            await registry.get_initial_runtime_proof_for_recovery(scope, version_id, expected["proof_id"], **args)


class _FakeProductionStore:
    is_fake = True

    def __init__(self, operation):
        self.operation = operation

    @asynccontextmanager
    async def locked(self, scope, document):
        yield SimpleNamespace(operations=[self.operation])


class _ProofRegistry:
    def __init__(self, binding, *, state="reserved", prompt_id=None):
        self.binding = binding
        self.state = state
        self.prompt_id = prompt_id
        self.graph_hash = None
        self.calls = []

    async def get_initial_runtime_proof(self, scope, version_id, proof_id, **kwargs):
        assert kwargs["run_key"] == self.binding["run_key"]
        return {"initial_runtime_proof": {
            "proof_id": proof_id,
            "state": self.state,
            "binding": {
                key: self.binding[key] for key in (
                    "production_id", "production_revision", "scene_id", "run_key",
                    "snapshot_sha256", "reference_pins",
                )
            },
            **({"graph_hash": self.graph_hash} if self.graph_hash else {}),
            **({"prompt_id": self.prompt_id} if self.prompt_id else {}),
        }}

    async def record_initial_proof_transport(self, scope, version_id, proof_id, *, run_key, run_id, graph_hash, state, prompt_id=None):
        self.calls.append((state, prompt_id))
        self.state = state
        self.graph_hash = graph_hash
        self.prompt_id = prompt_id


class _ProofAdapter:
    def __init__(self, *, fail_first=False):
        self.submit_count = 0
        self.fail_first = fail_first
        self.queue_rows = []

    async def submit(self, graph, manifest):
        self.submit_count += 1
        if self.fail_first:
            self.fail_first = False
            raise TimeoutError("lost Comfy response")
        return SimpleNamespace(prompt_id="prompt-proof-1", submitted_at=datetime.now(UTC))

    async def queue(self):
        return {"queue_running": [], "queue_pending": self.queue_rows}


def _proof_submission_fixture(*, fail_first=False):
    from generation_studio.h3_production_submission import initial_runtime_proof_request

    scope = worker_scope()
    snapshot = {
        "production_id": "h3prod_" + "a" * 32,
        "revision": 7,
        "scene_id": "shot_scene_0000001",
        "references": [],
        "profile": {"profile_id": "h3prof_test"},
        "initial_workflow_proof": {
            "proof_id": "proof-first",
            "version_id": opaque_id("wfv"),
            "compiled_graph_hash": GRAPH_HASH,
        },
    }
    request = {"purpose": "h3_production", "h3_production": snapshot}
    run = SimpleNamespace(
        purpose="h3_production",
        run_id="run-proof-first",
        idempotency_key="h3run-proof-first",
        principal_id=scope.principal_id,
        project_id=scope.project_id,
        request_json=request,
    )
    expected = initial_runtime_proof_request(run)
    op = {"kind": "command", "run_key": run.idempotency_key, "request": request, "run_id": run.run_id}
    store = _FakeProductionStore(op)
    registry = _ProofRegistry(expected)
    adapter = _ProofAdapter(fail_first=fail_first)
    worker = SimpleNamespace(
        scope=scope,
        store=SimpleNamespace(_h3_production_store=store),
        workflow_registry=registry,
        adapter=adapter,
    )
    graph = {"extract": {"class_type": "MiniMaxH3RefModExtract", "inputs": {}}}
    return worker, run, graph, registry, adapter, op


async def test_initial_proof_submit_reuses_prompt_id_without_second_post():
    from generation_studio.h3_production_submission import submit_once

    worker, run, graph, registry, adapter, op = _proof_submission_fixture()
    first = await submit_once(worker, run, graph, None)
    replay = await submit_once(worker, run, graph, None)

    assert first.prompt_id == replay.prompt_id == "prompt-proof-1"
    assert adapter.submit_count == 1
    assert op["transport"]["prompt_id"] == "prompt-proof-1"
    assert registry.calls == [("submitting", None), ("submitted", "prompt-proof-1"), ("submitted", "prompt-proof-1")]


async def test_initial_proof_uncertain_replay_reconciles_and_never_resends():
    from generation_studio.h3_production_submission import SubmissionUncertain, submit_once

    worker, run, graph, registry, adapter, op = _proof_submission_fixture(fail_first=True)
    with pytest.raises(SubmissionUncertain):
        await submit_once(worker, run, graph, None)
    assert adapter.submit_count == 1
    assert registry.calls == [("submitting", None), ("uncertain", None)]

    from generation_studio.comfy import _history_provider_graph_hash
    graph_hash = _history_provider_graph_hash({"prompt_graph": graph})
    adapter.queue_rows = [[1, "prompt-proof-late", graph]]
    replay = await submit_once(worker, run, graph, None)

    assert replay.prompt_id == "prompt-proof-late"
    assert adapter.submit_count == 1
    assert op["transport"]["prompt_id"] == "prompt-proof-late"
    assert registry.calls[-1] == ("submitted", "prompt-proof-late")
    assert graph_hash == registry.graph_hash


async def test_initial_proof_without_matching_reservation_aborts_before_comfy():
    from generation_studio.h3_production_submission import submit_once

    worker, run, graph, registry, adapter, _op = _proof_submission_fixture()

    async def reject(*args, **kwargs):
        raise WorkflowVerificationError("initial workflow proof reservation does not match")

    registry.get_initial_runtime_proof = reject
    with pytest.raises(WorkflowVerificationError):
        await submit_once(worker, run, graph, None)
    assert adapter.submit_count == 0
