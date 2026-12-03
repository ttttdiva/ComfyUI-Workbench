"""Durable Handoff/Case rollback lifecycle checks.

The production repository uses PostgreSQL row locks; this contract double
keeps the same persisted projections across two facades so the test exercises
the restart boundary without mutating the developer database.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from generation_studio.case_bundle import BundlePolicy, CaseBundleService, CaseSource
from generation_studio.domain import (
    MembershipRole,
    ScopeContext,
    SourceRef,
    SourceRefType,
    StructuredCommand,
    StructuredCommandConstraints,
    opaque_id,
)
from generation_studio.handoff import HandoffService, ResolvedSource
from generation_studio.models import (
    Asset,
    Base,
    CaseBundle,
    CaseImportRecord,
    CaseReceipt,
    Principal,
    Project,
    Workspace,
)
from generation_studio.transfer_postgres import (
    TransferPostgresFacade,
    TransferPostgresRepository,
    TransferStateConflict,
)


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_transfer_double(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    names = {
        "workspaces",
        "projects",
        "principals",
        "assets",
        "case_bundles",
        "case_receipts",
        "case_import_records",
    }
    for table in Base.metadata.tables.values():
        if table.name in names:
            table.to_metadata(metadata)
    # PostgreSQL regex/check expressions are covered by the domain contract;
    # the SQLite double focuses on row locks, transaction and restart state.
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


class DurableProjectionDouble:
    """Tiny restart-safe projection store implementing the atomic seam."""

    def __init__(self) -> None:
        self.handoffs: list[Any] = []
        self.handoff_receipts: list[Any] = []
        self.handoff_imports: list[Any] = []
        self.case_bundles: list[Any] = []
        self.case_previews: list[Any] = []
        self.case_receipts: list[Any] = []
        self.case_imports: list[Any] = []

    @staticmethod
    def _same_scope(row: Any, scope: ScopeContext) -> bool:
        return (
            getattr(row, "workspace_id", None) == scope.workspace_id
            and getattr(row, "project_id", None) == scope.project_id
        )

    async def save_handoff(self, row: Any, scope: ScopeContext) -> Any:
        for existing in self.handoffs:
            if self._same_scope(existing, scope) and (
                existing.command_digest,
                existing.idempotency_key,
            ) == (row.command_digest, row.idempotency_key):
                return existing
        self.handoffs.append(row)
        return row

    async def save_handoff_receipt(self, row: Any, scope: ScopeContext) -> Any:
        for existing in self.handoff_receipts:
            if self._same_scope(existing, scope) and (
                existing.action,
                existing.idempotency_key,
            ) == (row.action, row.idempotency_key):
                return existing
        self.handoff_receipts.append(row)
        return row

    async def save_handoff_import(self, row: Any, scope: ScopeContext) -> Any:
        for existing in self.handoff_imports:
            if self._same_scope(existing, scope) and existing.import_id == row.import_id:
                return existing
        self.handoff_imports.append(row)
        return row

    async def list_handoffs(self, scope: ScopeContext, **_: Any) -> list[Any]:
        return [row for row in self.handoffs if self._same_scope(row, scope)]

    async def list_handoff_receipts(self, scope: ScopeContext, **_: Any) -> list[Any]:
        return [row for row in self.handoff_receipts if self._same_scope(row, scope)]

    async def list_handoff_imports(self, scope: ScopeContext, **_: Any) -> list[Any]:
        return [row for row in self.handoff_imports if self._same_scope(row, scope)]

    async def atomic_handoff_rollback(self, row: Any, scope: ScopeContext) -> Any:
        existing = next(
            (
                item
                for item in self.handoff_receipts
                if self._same_scope(item, scope)
                and item.action == "rollback"
                and item.idempotency_key == row.idempotency_key
            ),
            None,
        )
        if existing is None:
            self.handoff_receipts.append(row)
            existing = row
        imports = [
            item
            for item in self.handoff_imports
            if self._same_scope(item, scope)
            and item.receipt_id == row.parent_receipt_id
            and item.asset_id == row.imported_asset_id
        ]
        assert len(imports) == 1
        updated = imports[0].model_copy(
            update={"status": "rolled_back", "rolled_back_at": datetime.now(timezone.utc)}
        )
        self.handoff_imports[self.handoff_imports.index(imports[0])] = updated
        return existing

    async def save_case_bundle(self, row: Any, scope: ScopeContext) -> Any:
        self.case_bundles.append(row)
        return row

    async def save_case_preview(self, row: Any, scope: ScopeContext) -> Any:
        for existing in self.case_previews:
            if self._same_scope(existing, scope) and existing.preview_id == row.preview_id:
                return existing
        self.case_previews.append(row)
        return row

    async def save_case_receipt(self, row: Any, scope: ScopeContext) -> Any:
        for existing in self.case_receipts:
            if self._same_scope(existing, scope) and (
                existing.action,
                existing.idempotency_key,
            ) == (row.action, row.idempotency_key):
                return existing
        self.case_receipts.append(row)
        return row

    async def save_case_import(self, row: Any, scope: ScopeContext) -> Any:
        for existing in self.case_imports:
            if self._same_scope(existing, scope) and existing.import_id == row.import_id:
                return existing
        self.case_imports.append(row)
        return row

    async def atomic_case_import(self, receipt: Any, imports: tuple[Any, ...], scope: ScopeContext) -> Any:
        """Mirror the production adapter's receipt+imports transaction seam."""

        persisted = await self.save_case_receipt(receipt, scope)
        for imported in imports:
            await self.save_case_import(imported, scope)
        return persisted

    async def list_case_bundles(self, scope: ScopeContext, **_: Any) -> list[Any]:
        return [row for row in self.case_bundles if self._same_scope(row, scope)]

    async def list_case_previews(self, scope: ScopeContext, **_: Any) -> list[Any]:
        return [row for row in self.case_previews if self._same_scope(row, scope)]

    async def list_case_receipts(self, scope: ScopeContext, **_: Any) -> list[Any]:
        return [row for row in self.case_receipts if self._same_scope(row, scope)]

    async def list_case_imports(self, scope: ScopeContext, **_: Any) -> list[Any]:
        return [row for row in self.case_imports if self._same_scope(row, scope)]

    async def atomic_case_rollback(self, row: Any, scope: ScopeContext) -> Any:
        existing = next(
            (
                item
                for item in self.case_receipts
                if self._same_scope(item, scope)
                and item.action == "rollback"
                and item.idempotency_key == row.idempotency_key
            ),
            None,
        )
        if existing is None:
            self.case_receipts.append(row)
            existing = row
        ids = set(row.imported_record_ids)
        imports = [
            item
            for item in self.case_imports
            if self._same_scope(item, scope)
            and item.import_id in ids
            and item.receipt_id == row.parent_receipt_id
        ]
        assert {item.import_id for item in imports} == ids
        for imported in imports:
            updated = imported.model_copy(
                update={"status": "rolled_back", "rolled_back_at": datetime.now(timezone.utc)}
            )
            self.case_imports[self.case_imports.index(imported)] = updated
        return existing


class _Sink:
    def ingest(self, payload: bytes, *, mime_type: str, **kwargs: Any) -> dict[str, Any]:
        return {
            "asset_id": opaque_id("ast"),
            "workspace_id": kwargs["workspace_id"],
            "project_id": kwargs["project_id"],
            "checksum": hashlib.sha256(payload).hexdigest(),
            "byte_size": len(payload),
            "mime_type": mime_type,
        }


def _handoff(scope: ScopeContext) -> HandoffService:
    checksum = hashlib.sha256(b"source").hexdigest()

    def resolve(current: ScopeContext, ref: SourceRef) -> ResolvedSource:
        return ResolvedSource(
            source_type=ref.source_type,
            source_ref_version_id=ref.source_ref_version_id,
            workspace_id=current.workspace_id,
            project_id=current.project_id or "",
            checksum=checksum,
            mime_type="image/png",
        )

    return HandoffService(resolve, _Sink())


@pytest.mark.asyncio
async def test_handoff_rollback_tombstone_survives_facade_restart() -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"source").hexdigest()
    command = StructuredCommand(
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        command_type="handoff",
        source_refs=(
            SourceRef(
                source_type=SourceRefType.ASSET,
                source_ref_version_id=opaque_id("ast"),
                checksum=checksum,
            ),
        ),
        constraints=StructuredCommandConstraints(),
        idempotency_key="durable-handoff-rollback-001",
        input_checksum=checksum,
    )
    repository = DurableProjectionDouble()
    first = TransferPostgresFacade(repository, handoff_service=_handoff(scope), row_factories={
        "handoff_preview": lambda value, _: value,
        "handoff_receipt": lambda value, _: value,
        "handoff_import": lambda value, _: value,
    })
    preview = await first.handoff_preview(scope, command)
    receipt = await first.handoff_confirm(scope, preview)
    imported = await first.handoff_import_return(scope, receipt, b"returned", mime_type="image/png")
    rollback = await first.handoff_rollback(scope, receipt)
    assert rollback.parent_receipt_id == receipt.receipt_id
    assert repository.handoff_imports[0].status == "rolled_back"

    restarted = TransferPostgresFacade(repository, handoff_service=_handoff(scope), row_factories={
        "handoff_preview": lambda value, _: value,
        "handoff_receipt": lambda value, _: value,
        "handoff_import": lambda value, _: value,
    })
    replay = await restarted.handoff_rollback(scope, receipt)
    assert replay.receipt_id == rollback.receipt_id
    assert restarted.handoff_service.get_import(scope, imported.import_id).status == "rolled_back"


@pytest.mark.asyncio
async def test_case_rollback_tombstone_survives_facade_restart() -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"case").hexdigest()
    source_ref = SourceRef(
        source_type=SourceRefType.ASSET,
        source_ref_version_id=opaque_id("ast"),
        checksum=checksum,
    )

    def resolve(current: ScopeContext, selected: SourceRef) -> CaseSource:
        return CaseSource(
            source_ref=selected,
            workspace_id=current.workspace_id,
            project_id=current.project_id or "",
            metadata={"kind": "image"},
            byte_size=4,
        )

    repository = DurableProjectionDouble()
    factories = {
        "case_bundle": lambda value, _: value,
        "case_preview": lambda value, _: value,
        "case_receipt": lambda value, _: value,
        "case_import": lambda value, _: value,
    }
    first = TransferPostgresFacade(repository, case_service=CaseBundleService(resolve), row_factories=factories)
    bundle = await first.case_export(
        scope,
        [source_ref],
        policy=BundlePolicy.METADATA_ONLY,
        idempotency_key="durable-case-rollback-001",
    )
    preview = await first.case_preview_import(scope, bundle)
    receipt = await first.case_confirm_import(scope, preview, idempotency_key="durable-case-import-001")
    rollback = await first.case_rollback(scope, receipt)
    assert rollback.parent_receipt_id == receipt.receipt_id
    assert repository.case_imports[0].status == "rolled_back"

    restarted = TransferPostgresFacade(repository, case_service=CaseBundleService(resolve), row_factories=factories)
    replay = await restarted.case_rollback(scope, receipt)
    assert replay.receipt_id == rollback.receipt_id
    assert restarted.case_service.get_import(scope, receipt.imported_record_ids[0]).status == "rolled_back"


@pytest.fixture
async def transfer_db_double(tmp_path: Any) -> Any:
    """SQLite stand-in for the PostgreSQL transfer tables."""

    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'transfer.db'}")
    metadata = _sqlite_metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    scope = _scope()
    bundle_id = opaque_id("bun")
    asset_id = opaque_id("ast")
    entry_id = opaque_id("cbe")
    async with factory() as session:
        session.add_all(
            [
                Workspace(id=scope.workspace_id, name="Transfer DB double"),
                Project(id=scope.project_id, workspace_id=scope.workspace_id, name="Transfer DB double"),
                Principal(id=scope.principal_id, display_name="Transfer owner"),
                Asset(
                    id=asset_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    checksum="a" * 64,
                    mime_type="image/png",
                    byte_size=1,
                    storage_key="objects/transfer-db-double",
                    state="ready",
                    source="upload",
                ),
                CaseBundle(
                    bundle_id=bundle_id,
                    workspace_id=scope.workspace_id,
                    project_id=scope.project_id,
                    principal_id=scope.principal_id,
                    schema_version="1.0",
                    compatibility="generation-studio/case-bundle/1",
                    policy="metadata_only",
                    idempotency_key="transfer-db-bundle-001",
                    canonical_digest="a" * 64,
                    entries_json=[
                        {
                            "entry_id": entry_id,
                            "source_ref": {
                                "source_type": "asset",
                                "source_ref_version_id": asset_id,
                                "checksum": "a" * 64,
                            },
                            "metadata": {},
                            "byte_size": 1,
                            "content_base64": None,
                        }
                    ],
                ),
            ]
        )
        await session.commit()
    try:
        yield factory, scope, bundle_id, asset_id, entry_id
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgres_repository_case_receipt_and_tombstones_share_transaction(transfer_db_double: Any) -> None:
    factory, scope, bundle_id, asset_id, entry_id = transfer_db_double
    repository = TransferPostgresRepository(session_factory=factory)
    receipt_id = opaque_id("crec")
    import_id = opaque_id("cimp")
    receipt = CaseReceipt(
        receipt_id=receipt_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        action="confirm",
        status="confirmed",
        bundle_id=bundle_id,
        bundle_digest="a" * 64,
        operation_digest="b" * 64,
        idempotency_key="transfer-db-confirm-001",
        imported_record_ids_json=[import_id],
        request_digest="c" * 64,
    )
    imported = CaseImportRecord(
        import_id=import_id,
        receipt_id=receipt_id,
        bundle_id=bundle_id,
        source_entry_id=entry_id,
        asset_id=asset_id,
        checksum="a" * 64,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        byte_size=1,
        status="imported",
        request_digest="d" * 64,
    )
    persisted = await repository.atomic_case_import(receipt, (imported,), scope)
    assert persisted.receipt_id == receipt_id
    rollback = CaseReceipt(
        receipt_id=opaque_id("crec"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        action="rollback",
        status="rolled_back",
        bundle_id=bundle_id,
        bundle_digest="a" * 64,
        operation_digest="b" * 64,
        idempotency_key="transfer-db-rollback-001",
        imported_record_ids_json=[import_id],
        parent_receipt_id=receipt_id,
        request_digest="e" * 64,
    )
    rolled = await repository.atomic_case_rollback(rollback, scope)
    assert rolled.receipt_id == rollback.receipt_id
    async with factory() as session:
        stored_import = (await session.execute(select(CaseImportRecord))).scalar_one()
        stored_receipts = list((await session.execute(select(CaseReceipt))).scalars().all())
    assert stored_import.status == "rolled_back"
    assert stored_import.rolled_back_at is not None
    assert {row.receipt_id for row in stored_receipts} == {receipt_id, rollback.receipt_id}

    # A second rollback key cannot manufacture another receipt over an
    # existing tombstone; the transaction rolls back the attempted insert.
    conflict = CaseReceipt(
        receipt_id=opaque_id("crec"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        action="rollback",
        status="rolled_back",
        bundle_id=bundle_id,
        bundle_digest="a" * 64,
        operation_digest="b" * 64,
        idempotency_key="transfer-db-rollback-002",
        imported_record_ids_json=[import_id],
        parent_receipt_id=receipt_id,
        request_digest="f" * 64,
    )
    with pytest.raises(TransferStateConflict):
        await repository.atomic_case_rollback(conflict, scope)
    async with factory() as session:
        assert len(list((await session.execute(select(CaseReceipt))).scalars().all())) == 2
