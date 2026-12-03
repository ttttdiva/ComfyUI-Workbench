from __future__ import annotations

import asyncio

import pytest

from generation_studio.domain import (
    DomainError,
    FencingError,
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    SourceRef,
    SourceRefType,
    StructuredCommand,
    body_digest,
    opaque_id,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.comfy import ComfyCapabilities
from generation_studio.workflow import WorkflowDefinitionInput, WorkflowRegistry


def scope(role: MembershipRole = MembershipRole.OWNER, *, workspace: str | None = None) -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=workspace or opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=role,
    )


@pytest.mark.asyncio
async def test_run_state_machine_and_fencing() -> None:
    owner = scope()
    worker_scope = owner.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue(lease_seconds=1)
    created = await queue.create_run(owner, {"prompt": "hello"}, idempotency_key="state-test-1")
    lease = await queue.claim_next(worker_scope, "worker-a")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.set_prompt_id(worker_scope, lease, "prompt-1")
    await queue.mark_output_pending(worker_scope, lease)
    done = await queue.complete(worker_scope, lease, opaque_id("outv"))
    assert done.status.value == "succeeded"
    with pytest.raises(FencingError):
        await queue.heartbeat(worker_scope, type(lease)(lease.run_id, "worker-b", lease.fencing_token, lease.expires_at))


@pytest.mark.asyncio
async def test_fifty_concurrent_idempotent_creates_one_run() -> None:
    owner = scope()
    queue = InMemoryRunQueue()

    async def create() -> str:
        result = await queue.create_run(owner, {"prompt": "same"}, idempotency_key="parallel-key")
        return result.run.run_id

    ids = await asyncio.gather(*(create() for _ in range(50)))
    assert len(set(ids)) == 1

    with pytest.raises(IdempotencyConflict):
        await queue.create_run(owner, {"prompt": "different"}, idempotency_key="parallel-key")


@pytest.mark.asyncio
async def test_scope_denies_cross_workspace() -> None:
    owner = scope()
    other = scope(workspace=opaque_id("wsp"))
    queue = InMemoryRunQueue()
    result = await queue.create_run(owner, {"prompt": "private"}, idempotency_key="scope-test-1")
    with pytest.raises(ScopeViolation):
        await queue.get_run(other, result.run.run_id)


@pytest.mark.asyncio
async def test_quarantine_is_terminal_until_explicit_retry() -> None:
    owner = scope()
    worker_scope = owner.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    result = await queue.create_run(owner, {"prompt": "bad-output"}, idempotency_key="quarantine-test-1")
    lease = await queue.claim_next(worker_scope, "worker-q")
    assert lease is not None
    await queue.start(worker_scope, lease)
    quarantined = await queue.fail(worker_scope, lease, "checksum_mismatch", quarantine=True)
    assert quarantined.status.value == "quarantined"
    retried = await queue.retry(owner, result.run.run_id)
    assert retried.status.value == "queued"


@pytest.mark.asyncio
async def test_terminal_cancel_is_idempotent_without_event_mutation() -> None:
    owner = scope()
    worker_scope = owner.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    created = await queue.create_run(owner, {"prompt": "terminal"}, idempotency_key="terminal-cancel-1")
    lease = await queue.claim_next(worker_scope, "worker-terminal")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    done = await queue.complete(worker_scope, lease, opaque_id("outv"))
    before_events = len(queue._events)
    cancelled = await queue.cancel(owner, created.run.run_id)
    assert cancelled.model_dump() == done.model_dump()
    assert len(queue._events) == before_events


@pytest.mark.asyncio
async def test_terminal_cancel_with_expired_lease_is_still_a_noop() -> None:
    from datetime import datetime, timedelta, timezone

    owner = scope()
    worker_scope = owner.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    created = await queue.create_run(owner, {"prompt": "terminal-expired"}, idempotency_key="terminal-cancel-2")
    lease = await queue.claim_next(worker_scope, "worker-terminal-expired")
    assert lease is not None
    await queue.start(worker_scope, lease)
    await queue.mark_output_pending(worker_scope, lease)
    done = await queue.complete(worker_scope, lease, opaque_id("outv"))
    queue._runs[created.run.run_id].lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    before_events = len(queue._events)
    cancelled = await queue.cancel_with_lease(worker_scope, lease)
    assert cancelled.status == done.status
    assert cancelled.cancel_requested == done.cancel_requested
    assert len(queue._events) == before_events


@pytest.mark.asyncio
async def test_all_fenced_mutations_reject_expired_lease() -> None:
    from datetime import datetime, timedelta, timezone

    owner = scope()
    worker_scope = owner.model_copy(update={"role": MembershipRole.WORKER})
    queue = InMemoryRunQueue()
    created = await queue.create_run(owner, {"prompt": "expired"}, idempotency_key="expired-fence-1")
    lease = await queue.claim_next(worker_scope, "worker-expired")
    assert lease is not None
    await queue.start(worker_scope, lease)
    queue._runs[created.run.run_id].lease_expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    with pytest.raises(FencingError):
        await queue.set_prompt_id(worker_scope, lease, "late-prompt")
    with pytest.raises(FencingError):
        await queue.mark_output_pending(worker_scope, lease)
    with pytest.raises(FencingError):
        await queue.fail(worker_scope, lease, "late-failure")
    with pytest.raises(FencingError):
        await queue.cancel_with_lease(worker_scope, lease)


def test_structured_command_rejects_duplicate_refs_and_secrets() -> None:
    workspace = opaque_id("wsp")
    project = opaque_id("prj")
    principal = opaque_id("prn")
    ref = SourceRef(ref_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum="a" * 64)
    with pytest.raises(ValueError):
        StructuredCommand(workspace_id=workspace, project_id=project, principal_id=principal, command_type="generate", source_refs=(ref, ref), idempotency_key="command-key", input_checksum=body_digest({"x": 1}), constraints={})
    conflicting_ref = SourceRef(ref_type=SourceRefType.ASSET, source_ref_version_id=ref.source_ref_version_id, checksum="b" * 64)
    with pytest.raises(ValueError):
        StructuredCommand(workspace_id=workspace, project_id=project, principal_id=principal, command_type="generate", source_refs=(ref, conflicting_ref), idempotency_key="command-key-conflict", input_checksum=body_digest({"x": 1}), constraints={})
    with pytest.raises(ValueError):
        StructuredCommand(workspace_id=workspace, project_id=project, principal_id=principal, command_type="generate", source_refs=(ref,), idempotency_key="command-key", input_checksum=body_digest({"x": 1}), constraints={"token": "do-not-store"})


def test_structured_command_contract_rejects_unknown_type_or_constraint() -> None:
    workspace = opaque_id("wsp")
    project = opaque_id("prj")
    principal = opaque_id("prn")
    ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum="c" * 64)
    base = {
        "workspace_id": workspace,
        "project_id": project,
        "principal_id": principal,
        "source_refs": (ref,),
        "idempotency_key": "strict-command-1",
        "input_checksum": body_digest({"x": 1}),
    }
    with pytest.raises(ValueError):
        StructuredCommand(command_type="unknown", **base)
    with pytest.raises(ValueError):
        StructuredCommand(command_type="generate", constraints={"unknown": True}, **base)
    with pytest.raises(ValueError):
        StructuredCommand(command_type="generate", constraints={"weights": {"seed": 2}}, **base)


@pytest.mark.parametrize("role", ["", "../escape", "C:/secret", "\x00"])
def test_source_ref_role_rejects_empty_or_path_like_values(role: str) -> None:
    with pytest.raises(ValueError):
        SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum="a" * 64, role=role)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_refs", ()),
        (
            "source_refs",
            tuple(SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=f"ast_{index:012d}", checksum="d" * 64) for index in range(65)),
        ),
        ("constraints", {"keep": ("",)}),
        ("constraints", {"weights": {"": 0.5}}),
        ("constraints", {"keep": ("../escape",)}),
        ("constraints", {"weights": {"C:/secret": 0.5}}),
    ],
)
def test_structured_command_domain_rejects_constraint_boundary_values(field: str, value: object) -> None:
    base = {
        "workspace_id": opaque_id("wsp"),
        "project_id": opaque_id("prj"),
        "principal_id": opaque_id("prn"),
        "command_type": "generate",
        "source_refs": (SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum="e" * 64),),
        "idempotency_key": "strict-boundary-1",
        "input_checksum": body_digest({"x": 1}),
    }
    base[field] = value
    with pytest.raises(ValueError):
        StructuredCommand(**base)


def test_canonical_structured_command_and_output_version_contract() -> None:
    workspace = opaque_id("wsp")
    project = opaque_id("prj")
    principal = opaque_id("prn")
    ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum="b" * 64)
    command = StructuredCommand(
        workspace_id=workspace,
        project_id=project,
        principal_id=principal,
        command_type="generate",
        source_refs=(ref,),
        idempotency_key="canonical-command-1",
        return_mode="sse",
        status="executing",
        input_checksum=body_digest({"x": 1}),
    )
    assert command.schema_version == "1.0"
    assert command.model_dump()["source_refs"][0]["source_type"] == "asset"


def test_workflow_requirements_and_unverified_capability_gate() -> None:
    registry = WorkflowRegistry()
    record = registry.register(WorkflowDefinitionInput(name="required", required_custom_nodes=("CustomNode",)))
    with pytest.raises(DomainError):
        registry.compile_for(
            record.version_id,
            capabilities=ComfyCapabilities("fake", "0" * 64, available=False),
            server_values={},
        )
    with pytest.raises(DomainError):
        registry.compile_for(
            record.version_id,
            capabilities=ComfyCapabilities("real", "0" * 64, node_classes=("OtherNode",), available=True),
            server_values={},
        )
    compiled = registry.compile_for(
        record.version_id,
        capabilities=ComfyCapabilities("real", "0" * 64, node_classes=("CustomNode",), available=True),
        server_values={"seed": 1},
    )
    assert compiled["__studio_compiler"] == "server-owned"
