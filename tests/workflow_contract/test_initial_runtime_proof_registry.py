from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import (
    DomainError,
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
)
from generation_studio.models import Base, Principal, Project, WorkflowVersion, Workspace
from generation_studio.workflow import PostgresWorkflowRegistry
from sqlalchemy import CheckConstraint, MetaData, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_initial_proof(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


_TABLES = (
    "principals",
    "workspaces",
    "projects",
    "workflow_definitions",
    "workflow_versions",
    "workflow_capabilities",
    "idempotency_keys",
)

WORKSPACE_ID = "wsp_initialproof01"
PROJECT_ID = "prj_initialproof01"
PRINCIPAL_ID = "prn_initialproof01"


def _scope(role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id="ses_initialproof01",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=role,
    )


def _metadata() -> MetaData:
    metadata = MetaData()
    for name in _TABLES:
        Base.metadata.tables[name].to_metadata(metadata)
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def proof_registry() -> AsyncIterator[tuple[PostgresWorkflowRegistry, async_sessionmaker[AsyncSession], ScopeContext]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    async with engine.begin() as connection:
        await connection.run_sync(_metadata().create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = _scope()
    async with factory() as session:
        session.add(Principal(id=PRINCIPAL_ID, display_name="Initial proof"))
        await session.commit()
        session.add(Workspace(id=WORKSPACE_ID, name="Initial proof"))
        await session.commit()
        session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="Initial proof"))
        await session.commit()
    try:
        yield PostgresWorkflowRegistry(factory), factory, scope
    finally:
        await engine.dispose()


def _workflow_payload(scope: ScopeContext, name: str = "initial proof workflow") -> dict[str, Any]:
    return {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "name": name,
        "output_slots": ["image"],
        "api_graph": {"1": {"class_type": "KSampler", "inputs": {}}},
    }


def _binding(*, run_key: str = "run_key_initialproof01") -> dict[str, Any]:
    return {
        "production_id": "h3p_initialproof01",
        "production_revision": 4,
        "scene_id": "h3s_initialproof01",
        "run_key": run_key,
        "snapshot_sha256": "a" * 64,
        "reference_pins": [
            {
                "reference_id": "h3r_initialproof01",
                "revision": 2,
                "asset_id": "ast_initialproof01",
                "checksum": "b" * 64,
            }
        ],
    }


async def _create_version(registry: PostgresWorkflowRegistry, scope: ScopeContext, name: str = "initial proof workflow") -> dict[str, Any]:
    return await registry.create_definition(
        scope,
        _workflow_payload(scope, name),
        idempotency_key=f"initial-proof-create-{name.replace(' ', '-')}",
    )


class _ProofAdapter:
    def __init__(self, graph_hash: str, *, status: str = "success") -> None:
        self.provider_graph_hash = graph_hash
        self.status = status

    async def capabilities(self) -> ComfyCapabilities:
        return ComfyCapabilities("initial-proof-test", "c" * 64, ("KSampler",), (), True, {}, {})

    async def history(self, prompt_id: str) -> dict[str, Any]:
        return {
            "status": {"completed": self.status == "success", "status_str": self.status},
            "outputs": {"1": {"images": [{"filename": "proof.png", "subfolder": "", "type": "output"}]}},
            "provider_graph_hash": self.provider_graph_hash,
        }

    async def fetch_output(self, _reference: Any) -> bytes:
        return b"\x89PNG\r\n\x1a\ninitial-proof-output"


async def _reserve(registry: PostgresWorkflowRegistry, scope: ScopeContext, version: dict[str, Any], *, proof_id: str = "proof_initialproof01", key: str = "initial-proof-reserve-01") -> dict[str, Any]:
    return await registry.reserve_initial_proof(
        scope,
        version["workflow_version_id"],
        version["compiled_graph_hash"],
        proof_id=proof_id,
        binding=_binding(),
        idempotency_key=key,
    )


@pytest.mark.asyncio
async def test_initial_proof_reservation_requires_owner_project_exact_hash_and_immutable_unverified_version(proof_registry) -> None:
    registry, factory, owner = proof_registry
    version = await _create_version(registry, owner)

    with pytest.raises(ScopeViolation):
        await registry.reserve_initial_proof(
            owner.model_copy(update={"role": MembershipRole.EDITOR}),
            version["workflow_version_id"], version["compiled_graph_hash"],
            proof_id="proof_editor_denied01", binding=_binding(), idempotency_key="proof-editor-denied",
        )
    with pytest.raises(ScopeViolation):
        await registry.reserve_initial_proof(
            owner.model_copy(update={"project_id": "prj_other_initialproof01"}),
            version["workflow_version_id"], version["compiled_graph_hash"],
            proof_id="proof_foreign_denied01", binding=_binding(), idempotency_key="proof-foreign-denied",
        )
    with pytest.raises(DomainError, match="graph hash"):
        await registry.reserve_initial_proof(
            owner, version["workflow_version_id"], "0" * 64,
            proof_id="proof_hash_denied01", binding=_binding(), idempotency_key="proof-hash-denied",
        )
    unsafe_binding = _binding(run_key="C:\\private\\run")
    with pytest.raises(DomainError):
        await registry.reserve_initial_proof(
            owner, version["workflow_version_id"], version["compiled_graph_hash"],
            proof_id="proof_path_denied01", binding=unsafe_binding, idempotency_key="proof-path-denied",
        )
    prompt_binding = {**_binding(), "prompt": "must not be persisted"}
    with pytest.raises(DomainError):
        await registry.reserve_initial_proof(
            owner, version["workflow_version_id"], version["compiled_graph_hash"],
            proof_id="proof_prompt_denied01", binding=prompt_binding, idempotency_key="proof-prompt-denied",
        )

    async with factory() as session:
        row = await session.get(WorkflowVersion, version["workflow_version_id"])
        row.immutable = False
        await session.commit()
    with pytest.raises(DomainError):
        await registry.reserve_initial_proof(
            owner, version["workflow_version_id"], version["compiled_graph_hash"],
            proof_id="proof_mutable_denied01", binding=_binding(), idempotency_key="proof-mutable-denied",
        )


@pytest.mark.asyncio
async def test_initial_proof_reservation_is_one_shot_and_same_idempotency_replays_current_receipt(proof_registry) -> None:
    registry, _factory, owner = proof_registry
    version = await _create_version(registry, owner)
    first = await _reserve(registry, owner, version)
    replay = await _reserve(registry, owner, version)
    assert replay == first
    assert first["state"] == "reserved"
    assert first["binding"]["production_revision"] == 4
    assert first["binding"]["reference_pins"] == _binding()["reference_pins"]

    with pytest.raises(IdempotencyConflict):
        await registry.reserve_initial_proof(
            owner, version["workflow_version_id"], version["compiled_graph_hash"],
            proof_id="proof_initialproof01", binding=_binding(run_key="different_run_key01"),
            idempotency_key="initial-proof-reserve-01",
        )
    with pytest.raises(DomainError, match="one-shot"):
        await registry.reserve_initial_proof(
            owner, version["workflow_version_id"], version["compiled_graph_hash"],
            proof_id="proof_second_initialproof01", binding=_binding(), idempotency_key="initial-proof-reserve-02",
        )


@pytest.mark.asyncio
async def test_initial_proof_worker_read_transport_scope_and_monotonic_state(proof_registry) -> None:
    registry, _factory, owner = proof_registry
    version = await _create_version(registry, owner)
    reserved = await _reserve(registry, owner, version)
    worker = owner.model_copy(update={"role": MembershipRole.WORKER})

    assert await registry.get_initial_proof(worker, version["workflow_version_id"], reserved["proof_id"]) == reserved
    with pytest.raises(ScopeViolation):
        await registry.get_initial_proof(owner.model_copy(update={"role": MembershipRole.EDITOR}), version["workflow_version_id"], reserved["proof_id"])
    with pytest.raises(ScopeViolation):
        await registry.get_initial_proof(owner.model_copy(update={"project_id": "prj_other_initialproof01"}), version["workflow_version_id"], reserved["proof_id"])
    with pytest.raises(ScopeViolation):
        await registry.get_initial_proof(worker, version["workflow_version_id"], "proof_other_initialproof01")

    submitting = await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_initialproof01",
        graph_hash="d" * 64, prompt_id=None, state="submitting",
    )
    assert submitting["state"] == "submitting"
    with pytest.raises(ScopeViolation):
        await registry.record_initial_proof_transport(
            worker, version["workflow_version_id"], reserved["proof_id"],
            run_key="other_run_key01", run_id="run_initialproof01", graph_hash="d" * 64, state="uncertain",
        )

    submitted = await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_initialproof01",
        graph_hash="d" * 64, prompt_id="provider-initialproof01", state="submitted",
    )
    assert submitted["state"] == "submitted"
    assert (await registry.get_initial_proof(worker, version["workflow_version_id"], reserved["proof_id"])) == submitted
    assert await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_initialproof01",
        graph_hash="d" * 64, prompt_id="provider-initialproof01", state="submitted",
    ) == submitted
    assert await _reserve(registry, owner, version) == submitted
    with pytest.raises(IdempotencyConflict):
        await registry.record_initial_proof_transport(
            worker, version["workflow_version_id"], reserved["proof_id"],
            run_key=reserved["binding"]["run_key"], run_id="run_initialproof01",
            graph_hash="d" * 64, prompt_id="different-provider-prompt01", state="submitted",
        )
    with pytest.raises(DomainError):
        await registry.record_initial_proof_transport(
            worker, version["workflow_version_id"], reserved["proof_id"],
            run_key=reserved["binding"]["run_key"], run_id="run_initialproof01",
            graph_hash="d" * 64, prompt_id="provider-initialproof01", state="uncertain",
        )


@pytest.mark.asyncio
async def test_initial_proof_uncertain_receipt_requires_reconciliation_before_verify(proof_registry) -> None:
    registry, _factory, owner = proof_registry
    version = await _create_version(registry, owner, "uncertain proof workflow")
    reserved = await _reserve(registry, owner, version, proof_id="proof_uncertain01", key="reserve-uncertain-proof")
    worker = owner.model_copy(update={"role": MembershipRole.WORKER})
    await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_uncertain01",
        graph_hash="e" * 64, state="submitting",
    )
    uncertain = await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_uncertain01",
        graph_hash="e" * 64, state="uncertain",
    )
    assert uncertain["state"] == "uncertain"
    with pytest.raises(DomainError):
        await registry.verify(
            owner,
            version["workflow_version_id"],
            {"prompt_id": "provider-uncertain01", "source_hash": version["compiled_graph_hash"],
             "compiled_graph_hash": version["compiled_graph_hash"]},
            adapter=_ProofAdapter(version["compiled_graph_hash"]),
            idempotency_key="verify-uncertain-proof",
        )
    reconciled = await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_uncertain01",
        graph_hash="e" * 64, prompt_id="provider-uncertain01", state="submitted",
    )
    assert reconciled["state"] == "submitted"
    verified = await registry.verify(
        owner,
        version["workflow_version_id"],
        {"prompt_id": reconciled["prompt_id"], "source_hash": version["compiled_graph_hash"],
         "compiled_graph_hash": version["compiled_graph_hash"]},
        adapter=_ProofAdapter("e" * 64),
        idempotency_key="verify-reconciled-proof",
    )
    assert verified["verification"] == "verified"
    current = await registry.get_version(owner, version["workflow_version_id"])
    assert current["verification"] == "verified"
    assert current["active"] is True


@pytest.mark.asyncio
async def test_initial_proof_verify_requires_exact_submitted_prompt_graph_status_and_output(proof_registry) -> None:
    registry, _factory, owner = proof_registry
    version = await _create_version(registry, owner)
    reserved = await _reserve(registry, owner, version)
    worker = owner.model_copy(update={"role": MembershipRole.WORKER})
    await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_initialproof01",
        graph_hash="d" * 64, state="submitting",
    )
    submitted = await registry.record_initial_proof_transport(
        worker, version["workflow_version_id"], reserved["proof_id"],
        run_key=reserved["binding"]["run_key"], run_id="run_initialproof01",
        graph_hash="d" * 64, prompt_id="provider-initialproof01", state="submitted",
    )
    good_evidence = {
        "prompt_id": submitted["prompt_id"],
        "source_hash": version["compiled_graph_hash"],
        "compiled_graph_hash": version["compiled_graph_hash"],
        "output_reference": {"node_id": "1", "filename": "proof.png", "subfolder": "", "type": "output"},
    }

    assert_version_stays_unverified = ["prompt", "provider_hash", "status", "output", "source_hash", "compiled_hash"]
    for index, mismatch in enumerate(assert_version_stays_unverified):
        evidence = dict(good_evidence)
        adapter_hash = "d" * 64
        status = "success"
        if mismatch == "prompt":
            evidence["prompt_id"] = "other-provider-prompt01"
        elif mismatch == "provider_hash":
            adapter_hash = "e" * 64
        elif mismatch == "status":
            status = "failed"
        elif mismatch == "output":
            evidence["output_sha256"] = "0" * 64
        elif mismatch == "source_hash":
            evidence["source_hash"] = "0" * 64
        elif mismatch == "compiled_hash":
            evidence["compiled_graph_hash"] = "0" * 64
        with pytest.raises(DomainError):
            await registry.verify(
                owner, version["workflow_version_id"], evidence,
                adapter=_ProofAdapter(adapter_hash, status=status),
                idempotency_key=f"initial-proof-verify-bad-{index}",
            )
        current = await registry.get_version(owner, version["workflow_version_id"])
        receipt = await registry.get_initial_proof(worker, version["workflow_version_id"], reserved["proof_id"])
        assert current["verification"] == "unverified"
        assert current["active"] is False
        assert receipt["state"] == "submitted"

    verified = await registry.verify(
        owner, version["workflow_version_id"], good_evidence,
        adapter=_ProofAdapter("d" * 64), idempotency_key="initial-proof-verify-good",
    )
    assert verified["verification"] == "verified"
    assert verified["active"] is True
    proof_capability = next(item for item in verified["capabilities"] if item["capability"] == "runtime_initial_proof")
    assert proof_capability["available"] is False
    assert proof_capability["evidence"]["state"] == "verified"
    assert (await registry.get_initial_proof(worker, version["workflow_version_id"], reserved["proof_id"]))["state"] == "verified"


@pytest.mark.asyncio
async def test_initial_proof_reservation_rejects_already_verified_version(proof_registry) -> None:
    registry, _factory, owner = proof_registry
    version = await _create_version(registry, owner)
    await registry.verify(
        owner,
        version["workflow_version_id"],
        {
            "prompt_id": "ordinary-smoke-initialproof01",
            "source_hash": version["compiled_graph_hash"],
            "compiled_graph_hash": version["compiled_graph_hash"],
        },
        adapter=_ProofAdapter(version["compiled_graph_hash"]),
        idempotency_key="initial-proof-ordinary-verify",
    )
    with pytest.raises(DomainError, match="unverified, inactive"):
        await _reserve(registry, owner, version)


@pytest.mark.asyncio
async def test_verify_without_initial_proof_keeps_exact_compiled_graph_behavior(proof_registry) -> None:
    registry, _factory, owner = proof_registry
    version = await _create_version(registry, owner)
    evidence = {
        "prompt_id": "ordinary-smoke-initialproof02",
        "source_hash": version["compiled_graph_hash"],
        "compiled_graph_hash": version["compiled_graph_hash"],
    }
    with pytest.raises(DomainError):
        await registry.verify(
            owner, version["workflow_version_id"], evidence,
            adapter=_ProofAdapter("f" * 64), idempotency_key="initial-proof-no-proof-bad",
        )
    verified = await registry.verify(
        owner, version["workflow_version_id"], evidence,
        adapter=_ProofAdapter(version["compiled_graph_hash"]), idempotency_key="initial-proof-no-proof-good",
    )
    assert verified["verification"] == "verified"
    assert verified["active"] is True
