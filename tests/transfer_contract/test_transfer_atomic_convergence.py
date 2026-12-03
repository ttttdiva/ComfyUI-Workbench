"""Regression contracts for durable Case/Handoff transfer boundaries."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from generation_studio.case_bundle import BundlePolicy, CaseBundleService, CaseSource
from generation_studio.domain import MembershipRole, ScopeContext, SourceRef, SourceRefType, opaque_id
from generation_studio.handoff import HandoffService, ResolvedSource
from generation_studio.models import (
    AnalyticsRollup,
    Asset,
    Base,
    CaseBundle,
    CaseImportRecord,
    CaseReceipt,
    ExternalHandoff,
    ExternalHandoffImportRecord,
    ExternalHandoffReceipt,
    Principal,
    Project,
    RetrievalCase,
    RetrievalProjectionHead,
    RetrievalRebuildReceipt,
    StructuredCommandRecord,
    StructuredCommandRef,
    Workspace,
)
from generation_studio.storage import CasStorage
from generation_studio.transfer_postgres import (
    DurableCaseImportCallbacks,
    DurableSourceResolver,
    TransferIdempotencyConflict,
    TransferPostgresFacade,
    TransferPostgresRepository,
)


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_transfer_convergence(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _metadata() -> MetaData:
    metadata = MetaData()
    names = {
        "workspaces",
        "projects",
        "principals",
        "assets",
        "structured_commands",
        "structured_command_refs",
        "external_handoffs",
        "external_handoff_receipts",
        "external_handoff_imports",
        "case_bundles",
        "case_import_previews",
        "case_receipts",
        "case_import_records",
        "retrieval_cases",
        "retrieval_projection_heads",
        "retrieval_rebuild_receipts",
        "analytics_rollups",
    }
    for table in Base.metadata.tables.values():
        if table.name in names:
            table.to_metadata(metadata)
    # The PostgreSQL-only regular-expression checks are covered by the domain
    # contracts.  SQLite is used only as a transaction/restart double here.
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


async def _seed_scope(factory: async_sessionmaker[Any], scope: ScopeContext) -> None:
    async with factory() as session:
        session.add_all(
            [
                Workspace(id=scope.workspace_id, name="transfer convergence"),
                Project(id=scope.project_id, workspace_id=scope.workspace_id, name="transfer convergence"),
                Principal(id=scope.principal_id, display_name="transfer convergence"),
            ]
        )
        await session.commit()


@pytest.mark.asyncio
async def test_handoff_same_checksum_replay_converges_to_canonical_asset(tmp_path: Path) -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"returned").hexdigest()
    command_id = opaque_id("cmd")
    handoff_id = opaque_id("ehf")
    receipt_id = opaque_id("hrec")
    canonical_asset_id = opaque_id("ast")
    transient_asset_a = opaque_id("ast")
    transient_asset_b = opaque_id("ast")
    command_digest = "c" * 64
    storage_key = f"objects/sha256/{checksum[:2]}/{checksum[2:4]}/{checksum}"

    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'handoff.db'}")
    metadata = _metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    await _seed_scope(factory, scope)
    async with factory() as session:
        session.add_all(
            [
                StructuredCommandRecord(
                    id=command_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    principal_id=scope.principal_id,
                    command_type="handoff",
                    constraints_json={},
                    idempotency_key="handoff-convergence-command-001",
                    return_mode="json",
                    schema_version="1.0",
                    input_checksum=command_digest,
                    status="draft",
                ),
                StructuredCommandRef(
                    id=opaque_id("scr"),
                    command_id=command_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    source_type="asset",
                    source_ref_version_id=canonical_asset_id,
                    checksum=command_digest,
                ),
                ExternalHandoff(
                    id=handoff_id,
                    preview_id=opaque_id("hpr"),
                    command_id=command_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    principal_id=scope.principal_id,
                    provider_kind="external",
                    external_session_id=opaque_id("hpr"),
                    action="preview",
                    status="previewed",
                    command_digest=command_digest,
                    request_digest=command_digest,
                    idempotency_key="handoff-convergence-command-001",
                    source_checksums_json=[command_digest],
                    bundle_json={},
                ),
                ExternalHandoffReceipt(
                    receipt_id=receipt_id,
                    handoff_id=handoff_id,
                    command_id=command_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    principal_id=scope.principal_id,
                    action="confirm",
                    status="confirmed",
                    command_digest=command_digest,
                    idempotency_key="handoff-convergence-confirm-001",
                    source_checksums_json=[command_digest],
                    request_digest=command_digest,
                ),
                Asset(
                    id=canonical_asset_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    checksum=checksum,
                    mime_type="image/png",
                    byte_size=len(b"returned"),
                    storage_key=storage_key,
                    state="ready",
                    source="external_handoff",
                    metadata_json={},
                    provenance_json={},
                ),
            ]
        )
        await session.commit()

    repository = TransferPostgresRepository(session_factory=factory)
    first = ExternalHandoffImportRecord(
        import_id=opaque_id("imp"),
        receipt_id=receipt_id,
        command_id=command_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        principal_id=scope.principal_id,
        asset_id=transient_asset_a,
        checksum=checksum,
        mime_type="image/png",
        byte_size=len(b"returned"),
        status="imported",
        idempotency_key=receipt_id,
        request_digest="d" * 64,
    )
    persisted = await repository.atomic_handoff_import(first, scope)
    assert persisted.asset_id == canonical_asset_id

    replay = ExternalHandoffImportRecord(
        import_id=opaque_id("imp"),
        receipt_id=receipt_id,
        command_id=command_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        principal_id=scope.principal_id,
        asset_id=transient_asset_b,
        checksum=checksum,
        mime_type="image/png",
        byte_size=len(b"returned"),
        status="imported",
        idempotency_key=receipt_id,
        request_digest="e" * 64,
    )
    replayed = await repository.atomic_handoff_import(replay, scope)
    assert replayed.import_id == persisted.import_id
    assert replayed.asset_id == canonical_asset_id
    async with factory() as session:
        imports = list((await session.execute(select(ExternalHandoffImportRecord))).scalars())
        assert len(imports) == 1
        parent = await session.scalar(select(ExternalHandoffReceipt).where(ExternalHandoffReceipt.receipt_id == receipt_id))
        assert parent is not None and parent.imported_asset_id == canonical_asset_id
    await engine.dispose()


@pytest.mark.asyncio
async def test_case_facade_finalizes_assets_and_receipt_in_one_session(tmp_path: Path) -> None:
    scope = _scope()
    raw = b"case-atomic"
    checksum = hashlib.sha256(raw).hexdigest()
    source_id = opaque_id("ast")

    async def resolve(_scope: ScopeContext, ref: SourceRef) -> dict[str, Any]:
        return {
            "source_type": ref.source_type.value,
            "source_ref_version_id": ref.source_ref_version_id,
            "asset_id": ref.source_ref_version_id,
            "workspace_id": _scope.workspace_id,
            "project_id": _scope.project_id,
            "checksum": ref.checksum,
            "mime_type": "image/png",
            "byte_size": len(raw),
            "state": "ready",
            "metadata": {"mime_type": "image/png"},
        }

    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'case.db'}")
    metadata = _metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    await _seed_scope(factory, scope)
    storage = CasStorage(tmp_path / "cas")
    callbacks = DurableCaseImportCallbacks(factory, storage)
    durable_resolver = DurableSourceResolver(resolver=resolve)
    service = CaseBundleService(durable_resolver, cas_reader=lambda *_args: raw, callbacks=callbacks)
    facade = TransferPostgresFacade(
        TransferPostgresRepository(session_factory=factory),
        case_service=service,
        cas_storage=storage,
    )
    source_ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=source_id, checksum=checksum)
    bundle = await facade.case_export(scope, (source_ref,), policy=BundlePolicy.CAS_BYTES, idempotency_key="case-atomic-export-001")
    replay_bundle = await facade.case_export(scope, (source_ref,), policy=BundlePolicy.CAS_BYTES, idempotency_key="case-atomic-export-001")
    assert replay_bundle.bundle_id == bundle.bundle_id
    preview = await facade.case_preview_import(scope, bundle)
    receipt = await facade.case_confirm_import(scope, preview, idempotency_key="case-atomic-confirm-001")
    assert receipt.imported_record_ids
    concurrent = await asyncio.gather(
        facade.case_confirm_import(scope, preview, idempotency_key="case-atomic-confirm-race-001"),
        facade.case_confirm_import(scope, preview, idempotency_key="case-atomic-confirm-race-001"),
    )
    assert concurrent[0].receipt_id == concurrent[1].receipt_id
    assert concurrent[0].imported_record_ids == concurrent[1].imported_record_ids
    async with factory() as session:
        assert await session.scalar(select(Asset).where(Asset.checksum == checksum)) is not None
        assert await session.scalar(select(CaseReceipt).where(CaseReceipt.receipt_id == receipt.receipt_id)) is not None
        imported = await session.scalar(select(CaseImportRecord).where(CaseImportRecord.receipt_id == receipt.receipt_id))
        assert imported is not None
        asset = await session.scalar(select(Asset).where(Asset.id == imported.asset_id))
        assert asset is not None and asset.state == "ready"
    await engine.dispose()


@pytest.mark.asyncio
async def test_handoff_receipt_updates_command_and_handoff_lifecycle_atomically(tmp_path: Path) -> None:
    scope = _scope()
    command_id = opaque_id("cmd")
    handoff_id = opaque_id("ehf")
    receipt_id = opaque_id("hrec")
    command_digest = "b" * 64
    return_bytes = b"lifecycle-return"
    return_checksum = hashlib.sha256(return_bytes).hexdigest()
    storage_key = f"objects/sha256/{return_checksum[:2]}/{return_checksum[2:4]}/{return_checksum}"
    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'handoff-lifecycle.db'}")
    metadata = _metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    await _seed_scope(factory, scope)
    async with factory() as session:
        session.add_all(
            [
                StructuredCommandRecord(
                    id=command_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    principal_id=scope.principal_id,
                    command_type="handoff",
                    constraints_json={},
                    idempotency_key="handoff-lifecycle-command-001",
                    return_mode="json",
                    schema_version="1.0",
                    input_checksum=command_digest,
                    status="draft",
                ),
                ExternalHandoff(
                    id=handoff_id,
                    preview_id=opaque_id("hpr"),
                    command_id=command_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    principal_id=scope.principal_id,
                    provider_kind="external",
                    external_session_id=opaque_id("hpr"),
                    action="preview",
                    status="previewed",
                    command_digest=command_digest,
                    request_digest=command_digest,
                    idempotency_key="handoff-lifecycle-command-001",
                    source_checksums_json=[command_digest],
                    bundle_json={},
                ),
                Asset(
                    id=opaque_id("ast"),
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    checksum=return_checksum,
                    mime_type="image/png",
                    byte_size=len(return_bytes),
                    storage_key=storage_key,
                    state="ready",
                    source="external_handoff",
                    metadata_json={},
                    provenance_json={},
                ),
            ]
        )
        await session.commit()

    repository = TransferPostgresRepository(session_factory=factory)
    confirmed = await repository.save_handoff_receipt(
        ExternalHandoffReceipt(
            receipt_id=receipt_id,
            handoff_id=handoff_id,
            command_id=command_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            principal_id=scope.principal_id,
            action="confirm",
            status="confirmed",
            command_digest=command_digest,
            idempotency_key="handoff-lifecycle-confirm-001",
            source_checksums_json=[command_digest],
            request_digest="c" * 64,
        ),
        scope,
    )
    assert confirmed.receipt_id == receipt_id
    async with factory() as session:
        command = await session.scalar(select(StructuredCommandRecord).where(StructuredCommandRecord.id == command_id))
        handoff = await session.scalar(select(ExternalHandoff).where(ExternalHandoff.id == handoff_id))
        assert command is not None and command.status == "accepted" and command.receipt_id == receipt_id
        assert handoff is not None and handoff.status == "confirmed" and handoff.receipt_id == receipt_id

    imported = await repository.atomic_handoff_import(
        ExternalHandoffImportRecord(
            import_id=opaque_id("imp"),
            receipt_id=receipt_id,
            command_id=command_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            principal_id=scope.principal_id,
            asset_id=opaque_id("ast"),
            checksum=return_checksum,
            mime_type="image/png",
            byte_size=len(return_bytes),
            status="imported",
            idempotency_key="handoff-lifecycle-return-001",
            request_digest="d" * 64,
        ),
        scope,
    )
    assert imported.status == "imported"
    async with factory() as session:
        command = await session.scalar(select(StructuredCommandRecord).where(StructuredCommandRecord.id == command_id))
        handoff = await session.scalar(select(ExternalHandoff).where(ExternalHandoff.id == handoff_id))
        assert command is not None and command.status == "completed" and command.receipt_id == receipt_id
        assert handoff is not None and handoff.status == "returned" and handoff.imported_asset_id == imported.asset_id

    rolled_back = await repository.atomic_handoff_rollback(
        ExternalHandoffReceipt(
            receipt_id=opaque_id("hrec"),
            handoff_id=handoff_id,
            command_id=command_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id,
            principal_id=scope.principal_id,
            action="rollback",
            status="rolled_back",
            command_digest=command_digest,
            idempotency_key="handoff-lifecycle-rollback-001",
            source_checksums_json=[command_digest],
            imported_asset_id=imported.asset_id,
            parent_receipt_id=receipt_id,
            request_digest="e" * 64,
        ),
        scope,
    )
    assert rolled_back.status == "rolled_back"
    async with factory() as session:
        command = await session.scalar(select(StructuredCommandRecord).where(StructuredCommandRecord.id == command_id))
        handoff = await session.scalar(select(ExternalHandoff).where(ExternalHandoff.id == handoff_id))
        assert command is not None and command.status == "completed"
        assert handoff is not None and handoff.status == "rolled_back" and handoff.receipt_id == rolled_back.receipt_id
    await engine.dispose()


def _retrieval_case(scope: ScopeContext, case_id: str, projection_hash: str) -> RetrievalCase:
    return RetrievalCase(
        case_id=case_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        output_version_id=None,
        output_id=None,
        asset_id=None,
        run_id=None,
        manifest_id=None,
        decision="accepted",
        score=1.0,
        reason="atomic rebuild",
        dimensions_json={},
        tags_json=[],
        workflow_key="workflow",
        workflow_version="1",
        model_checksums_json=[],
        seed=1,
        stage="final",
        pattern_id=None,
        identity_id=None,
        parameters_json={},
        status="succeeded",
        stale=False,
        deleted=False,
        projection_version="retrieval-projection.v1",
        projection_hash=projection_hash,
    )


def _retrieval_receipt(
    scope: ScopeContext,
    receipt_id: str,
    projection_hash: str,
    *,
    record_count: int = 1,
) -> RetrievalRebuildReceipt:
    return RetrievalRebuildReceipt(
        receipt_id=receipt_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        principal_id=scope.principal_id,
        projection_version="retrieval-projection.v1",
        projection_hash=projection_hash,
        record_count=record_count,
        ignored_stale_or_deleted=0,
        as_of=datetime.now(timezone.utc),
        idempotency_key=f"retrieval-rebuild:{projection_hash}",
        request_digest=projection_hash,
    )


@pytest.mark.asyncio
async def test_retrieval_rebuild_replaces_projection_atomically(tmp_path: Path) -> None:
    scope = _scope()
    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'retrieval.db'}")
    metadata = _metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    await _seed_scope(factory, scope)
    repository = TransferPostgresRepository(session_factory=factory)

    old_hash = "a" * 64
    old_case = _retrieval_case(scope, "case_old", old_hash)
    old_rollup = AnalyticsRollup(
        id=opaque_id("anr"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        principal_id=scope.principal_id,
        definition_version="analytics.v1",
        accepted_denominator_definition="accepted",
        query_digest=old_hash,
        group_by="overall",
        key="all",
        case_count=1,
        success_count=1,
        accepted_count=1,
        accepted_denominator=1,
        acceptance_rate=1.0,
        average_score=1.0,
        as_of=datetime.now(timezone.utc),
        decision_counts_json={"accepted": 1},
    )
    await repository.atomic_rebuild_retrieval(
        (old_case,),
        (old_rollup,),
        _retrieval_receipt(scope, "rrc_old", old_hash),
        scope,
    )

    new_hash = "b" * 64
    new_case = _retrieval_case(scope, "case_new", new_hash)
    new_rollup = old_rollup.__class__(
        id=opaque_id("anr"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        principal_id=scope.principal_id,
        definition_version="analytics.v1",
        accepted_denominator_definition="accepted",
        query_digest=new_hash,
        group_by="overall",
        key="all",
        case_count=1,
        success_count=1,
        accepted_count=1,
        accepted_denominator=1,
        acceptance_rate=1.0,
        average_score=1.0,
        as_of=datetime.now(timezone.utc),
        decision_counts_json={"accepted": 1},
    )
    await repository.atomic_rebuild_retrieval(
        (new_case,),
        (new_rollup,),
        _retrieval_receipt(scope, "rrc_new", new_hash),
        scope,
    )
    async with factory() as session:
        case_ids = list((await session.execute(select(RetrievalCase.case_id))).scalars())
        assert case_ids == ["case_new"]

    # Replaying a historical projection hash is only a no-op while that hash
    # is still the active materialized generation.  After A→B, replaying A
    # must restore A's rows rather than returning the old receipt while B
    # remains visible.
    replay_old_case = _retrieval_case(scope, "case_old", old_hash)
    replay_old_rollup = AnalyticsRollup(
        id=opaque_id("anr"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        principal_id=scope.principal_id,
        definition_version="analytics.v1",
        accepted_denominator_definition="accepted",
        query_digest=old_hash,
        group_by="overall",
        key="all",
        case_count=1,
        success_count=1,
        accepted_count=1,
        accepted_denominator=1,
        acceptance_rate=1.0,
        average_score=1.0,
        as_of=datetime.now(timezone.utc),
        decision_counts_json={"accepted": 1},
    )
    await repository.atomic_rebuild_retrieval(
        (replay_old_case,),
        (replay_old_rollup,),
        _retrieval_receipt(scope, "rrc_old", old_hash),
        scope,
    )
    async with factory() as session:
        case_ids = list((await session.execute(select(RetrievalCase.case_id))).scalars())
        rollup_hashes = list((await session.execute(select(AnalyticsRollup.query_digest))).scalars())
        assert case_ids == ["case_old"]
        assert rollup_hashes == [old_hash]

    # A failure after the scoped delete must roll the delete back as well;
    # callers must never observe a partially materialized generation.
    duplicate_eval_a = _retrieval_case(scope, "case_bad_a", "c" * 64)
    duplicate_eval_b = _retrieval_case(scope, "case_bad_b", "d" * 64)
    duplicate_eval_a.evaluation_id = "evaluation_duplicate"
    duplicate_eval_b.evaluation_id = "evaluation_duplicate"
    with pytest.raises(Exception):
        await repository.atomic_rebuild_retrieval(
            (duplicate_eval_a, duplicate_eval_b),
            (),
            _retrieval_receipt(scope, "rrc_bad", "e" * 64),
            scope,
        )
    async with factory() as session:
        case_ids = list((await session.execute(select(RetrievalCase.case_id))).scalars())
        assert case_ids == ["case_old"]
    await engine.dispose()


@pytest.mark.asyncio
async def test_retrieval_zero_row_head_replay_uses_latest_receipt(tmp_path: Path) -> None:
    """An empty materialized view still has a durable generation head."""

    scope = _scope()
    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'retrieval-empty.db'}")
    metadata = _metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    await _seed_scope(factory, scope)
    repository = TransferPostgresRepository(session_factory=factory)
    scope_other = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        role=MembershipRole.OWNER,
    )
    async with factory() as session:
        session.add(Principal(id=scope_other.principal_id, display_name="transfer other owner"))
        await session.commit()

    def rollup(query_digest: str, owner: ScopeContext = scope) -> AnalyticsRollup:
        return AnalyticsRollup(
            id=opaque_id("anr"),
            workspace_id=owner.workspace_id,
            project_id=owner.project_id,
            principal_id=owner.principal_id,
            definition_version="analytics.v1",
            accepted_denominator_definition="accepted",
            query_digest=query_digest,
            group_by="overall",
            key="all",
            case_count=0,
            success_count=0,
            accepted_count=0,
            accepted_denominator=0,
            acceptance_rate=None,
            average_score=None,
            as_of=datetime.now(timezone.utc),
            decision_counts_json={},
        )

    await repository.atomic_rebuild_retrieval(
        (),
        (rollup("a" * 64),),
        _retrieval_receipt(scope, "rrc_empty_a", "a" * 64, record_count=0),
        scope,
    )
    # Simulate a receipt created before migration 0043.  An exact replay while
    # its project head is active is allowed to seal the nullable proof column.
    async with factory() as session:
        legacy_a = await session.scalar(
            select(RetrievalRebuildReceipt).where(
                RetrievalRebuildReceipt.receipt_id == "rrc_empty_a"
            )
        )
        assert legacy_a is not None
        legacy_a.materialization_digest = None
        await session.commit()
    await repository.atomic_rebuild_retrieval(
        (),
        (rollup("a" * 64),),
        _retrieval_receipt(scope, "rrc_empty_a", "a" * 64, record_count=0),
        scope,
    )
    async with factory() as session:
        sealed_a = await session.scalar(
            select(RetrievalRebuildReceipt).where(
                RetrievalRebuildReceipt.receipt_id == "rrc_empty_a"
            )
        )
        assert sealed_a is not None and sealed_a.materialization_digest is not None
        sealed_a_digest = sealed_a.materialization_digest
    changed_rollup = rollup("a" * 64)
    changed_rollup.accepted_count = 1
    changed_rollup.accepted_denominator = 1
    changed_rollup.acceptance_rate = 1.0
    with pytest.raises(TransferIdempotencyConflict):
        await repository.atomic_rebuild_retrieval(
            (),
            (changed_rollup,),
            _retrieval_receipt(scope, "rrc_empty_a", "a" * 64, record_count=0),
            scope,
        )
    await repository.atomic_rebuild_retrieval(
        (),
        (rollup("b" * 64),),
        _retrieval_receipt(scope, "rrc_empty_b", "b" * 64, record_count=0),
        scope,
    )
    # Once A is historical, removing its proof must fail closed rather than
    # attaching an unverifiable candidate generation to the old receipt.
    async with factory() as session:
        legacy_a = await session.scalar(
            select(RetrievalRebuildReceipt).where(
                RetrievalRebuildReceipt.receipt_id == "rrc_empty_a"
            )
        )
        assert legacy_a is not None
        legacy_a.materialization_digest = None
        await session.commit()
    with pytest.raises(TransferIdempotencyConflict, match="inactive legacy"):
        await repository.atomic_rebuild_retrieval(
            (),
            (rollup("a" * 64),),
            _retrieval_receipt(scope, "rrc_empty_a", "a" * 64, record_count=0),
            scope,
        )
    async with factory() as session:
        restored_a = await session.scalar(
            select(RetrievalRebuildReceipt).where(
                RetrievalRebuildReceipt.receipt_id == "rrc_empty_a"
            )
        )
        assert restored_a is not None
        restored_a.materialization_digest = sealed_a_digest
        await session.commit()
    # Replaying A after a distinct empty generation B must restore A's rollup
    # head instead of treating the zero-row case table as already active.
    replay = await repository.atomic_rebuild_retrieval(
        (),
        (rollup("a" * 64),),
        _retrieval_receipt(scope, "rrc_empty_a", "a" * 64, record_count=0),
        scope,
    )
    assert replay.receipt_id == "rrc_empty_a"
    async with factory() as session:
        assert list((await session.execute(select(RetrievalCase.case_id))).scalars()) == []
        assert list((await session.execute(select(AnalyticsRollup.query_digest))).scalars()) == ["a" * 64]
        head = await session.scalar(
            select(RetrievalProjectionHead).where(
                RetrievalProjectionHead.workspace_id == scope.workspace_id,
                RetrievalProjectionHead.project_id == scope.project_id,
            )
        )
        assert head is not None and head.active_receipt_id == "rrc_empty_a" and head.generation == 3

    # And the reverse replay must move the project head back to B even though
    # both generations contain zero RetrievalCase rows.
    replay_b = await repository.atomic_rebuild_retrieval(
        (),
        (rollup("b" * 64),),
        _retrieval_receipt(scope, "rrc_empty_b", "b" * 64, record_count=0),
        scope,
    )
    assert replay_b.receipt_id == "rrc_empty_b"
    async with factory() as session:
        assert list((await session.execute(select(AnalyticsRollup.query_digest))).scalars()) == ["b" * 64]
        head = await session.scalar(
            select(RetrievalProjectionHead).where(
                RetrievalProjectionHead.workspace_id == scope.workspace_id,
                RetrievalProjectionHead.project_id == scope.project_id,
            )
        )
        assert head is not None and head.active_receipt_id == "rrc_empty_b" and head.generation == 4

    # The projection is project-scoped, not principal-scoped.  A second owner
    # moving the empty head must be visible to the first owner's replay.
    await repository.atomic_rebuild_retrieval(
        (),
        (rollup("c" * 64, scope_other),),
        _retrieval_receipt(scope_other, "rrc_empty_c", "c" * 64, record_count=0),
        scope_other,
    )
    await repository.atomic_rebuild_retrieval(
        (),
        (rollup("a" * 64),),
        _retrieval_receipt(scope, "rrc_empty_a", "a" * 64, record_count=0),
        scope,
    )
    async with factory() as session:
        assert list((await session.execute(select(AnalyticsRollup.query_digest))).scalars()) == ["a" * 64]
        head = await session.scalar(
            select(RetrievalProjectionHead).where(
                RetrievalProjectionHead.workspace_id == scope.workspace_id,
                RetrievalProjectionHead.project_id == scope.project_id,
            )
        )
        assert head is not None and head.active_receipt_id == "rrc_empty_a" and head.generation == 6
    await engine.dispose()
