from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from generation_studio.case_bundle import (
    BundlePolicy,
    CaseBundleImportError,
    CaseBundleService,
)
from generation_studio.domain import (
    MembershipRole,
    ScopeContext,
    SourceRef,
    SourceRefType,
    opaque_id,
)
from generation_studio.handoff import HandoffService
from generation_studio.handoff import _resolved_source_from
from generation_studio.models import Asset, Base, Principal, Project, Workspace
from generation_studio.storage import CasStorage
from generation_studio.transfer_postgres import (
    DurableCaseImportCallbacks,
    DurableSourceResolver,
    TransferSourceError,
)


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_source_double(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _metadata(metadata: MetaData) -> None:
    names = {"workspaces", "projects", "principals", "assets"}
    for table in Base.metadata.tables.values():
        if table.name in names:
            table.to_metadata(metadata)
    # PostgreSQL regex/check expressions are covered by the domain contract;
    # the SQLite source double focuses on transaction/restart behavior.
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)


@pytest.mark.asyncio
async def test_durable_source_resolver_binds_async_asset_and_output_to_sync_services() -> None:
    scope = _scope()
    raw = b"durable-source"
    checksum = hashlib.sha256(raw).hexdigest()
    asset_id = opaque_id("ast")
    output_id = opaque_id("outv")

    async def resolve_asset(current: ScopeContext, source_id: str) -> dict[str, Any]:
        assert current.workspace_id == scope.workspace_id
        return {
            "source_type": "asset",
            "asset_id": source_id,
            "workspace_id": current.workspace_id,
            "project_id": current.project_id,
            "checksum": checksum,
            "mime_type": "image/png",
            "byte_size": len(raw),
            "state": "ready",
            "metadata": {"mime_type": "image/png", "kind": "reference"},
        }

    async def resolve_output(current: ScopeContext, source_id: str) -> dict[str, Any]:
        return {
            "source_type": "output_version",
            "output_version_id": source_id,
            "asset_id": asset_id,
            "run_id": opaque_id("run"),
            "workspace_id": current.workspace_id,
            "project_id": current.project_id,
            "checksum": checksum,
            "mime_type": "image/png",
            "byte_size": len(raw),
            "state": "ready",
        }

    resolver = DurableSourceResolver(
        asset_resolver=resolve_asset,
        output_version_resolver=resolve_output,
    )
    asset_ref = SourceRef(
        source_type=SourceRefType.ASSET,
        source_ref_version_id=asset_id,
        checksum=checksum,
    )
    output_ref = SourceRef(
        source_type=SourceRefType.OUTPUT_VERSION,
        source_ref_version_id=output_id,
        checksum=checksum,
    )

    # CaseBundleService remains synchronous, but sees a task-local immutable
    # snapshot while the facade has resolved it through async Core/Run rows.
    case = CaseBundleService(resolver)
    async with resolver.bind(scope, (asset_ref,)):
        bundle = case.export(scope, (asset_ref,), policy=BundlePolicy.METADATA_ONLY, idempotency_key="durable-source-case-001")
    assert bundle.entries[0].metadata["mime_type"] == "image/png"

    handoff = HandoffService(resolver)
    async with resolver.bind(scope, (output_ref,)):
        command = {
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "principal_id": scope.principal_id,
            "command_type": "handoff",
            "source_refs": [output_ref.model_dump(mode="json")],
            "idempotency_key": "durable-source-handoff-001",
            "input_checksum": checksum,
        }
        from generation_studio.domain import StructuredCommand

        preview = handoff.preview(scope, StructuredCommand.model_validate(command))
    assert preview.source_checksums == (checksum,)
    assert preview.bundle["source_refs"][0]["source_type"] == "output_version"

    stale = asset_ref.model_copy(update={"checksum": "f" * 64})
    with pytest.raises(TransferSourceError):
        await resolver.resolve(scope, stale)


def test_durable_asset_snapshot_is_not_misclassified_as_output_version() -> None:
    scope = _scope()
    checksum = "a" * 64
    ref = SourceRef(
        source_type=SourceRefType.ASSET,
        source_ref_version_id="ast_snapshot_asset_0001",
        checksum=checksum,
    )
    from generation_studio.transfer_postgres import DurableSourceSnapshot

    snapshot = DurableSourceSnapshot(
        source_type=SourceRefType.ASSET,
        source_ref_version_id=ref.source_ref_version_id,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        checksum=checksum,
        asset_id=ref.source_ref_version_id,
        byte_size=1,
        mime_type="image/png",
    )
    resolved = _resolved_source_from(snapshot, ref)
    assert resolved.source_type is SourceRefType.ASSET
    assert resolved.source_ref_version_id == ref.source_ref_version_id


@pytest.mark.asyncio
async def test_durable_case_callbacks_stage_cas_and_asset_rows_atomically(tmp_path: Path) -> None:
    scope = _scope()
    raw = b"case-cas-bytes"
    checksum = hashlib.sha256(raw).hexdigest()
    source_id = opaque_id("ast")

    async def resolve_asset(current: ScopeContext, source_ref: SourceRef) -> dict[str, Any]:
        return {
            "source_type": source_ref.source_type.value,
            "source_ref_version_id": source_ref.source_ref_version_id,
            "asset_id": source_ref.source_ref_version_id,
            "workspace_id": current.workspace_id,
            "project_id": current.project_id or "",
            "checksum": source_ref.checksum,
            "mime_type": "image/png",
            "byte_size": len(raw),
            "state": "ready",
            "metadata": {"mime_type": "image/png"},
        }

    resolver = DurableSourceResolver(resolver=resolve_asset)
    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'source.db'}")
    metadata = MetaData()
    _metadata(metadata)
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        session.add_all(
            [
                Workspace(id=scope.workspace_id, name="Source test"),
                Project(id=scope.project_id, workspace_id=scope.workspace_id, name="Source test"),
                Principal(id=scope.principal_id, display_name="Source test"),
            ]
        )
        await session.commit()

    storage = CasStorage(tmp_path / "cas")
    callbacks = DurableCaseImportCallbacks(factory, storage)
    service = CaseBundleService(
        resolver,
        cas_reader=lambda *_args: raw,
    )
    ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=source_id, checksum=checksum)
    async with resolver.bind(scope, (ref,)):
        bundle = service.export(scope, (ref,), policy=BundlePolicy.CAS_BYTES, idempotency_key="durable-source-cas-001")
    preview = service.preview_import(scope, bundle)
    service.callbacks = callbacks
    receipt = await service.confirm_import_async(scope, preview, idempotency_key="durable-source-cas-confirm-001")
    imported = service.get_import(scope, receipt.imported_record_ids[0])
    assert imported.checksum == checksum

    async with factory() as session:
        asset = await session.scalar(select(Asset).where(Asset.id == imported.asset_id))
        assert asset is not None
        assert asset.checksum == checksum
        assert asset.state == "ready"
        assert storage.verify(asset.storage_key, checksum)
    await engine.dispose()


@pytest.mark.asyncio
async def test_async_case_callback_abort_is_called_on_import_failure() -> None:
    scope = _scope()
    raw = b"abort-case"
    checksum = hashlib.sha256(raw).hexdigest()
    ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=checksum)
    class AsyncCallbacks:
        def __init__(self) -> None:
            self.aborted = False
            self.committed = False

        async def begin(self, _scope: ScopeContext, _preview: Any) -> object:
            return object()

        async def import_entry(self, _transaction: object, entry: Any) -> dict[str, Any]:
            if entry.source_entry_id != "never":
                raise RuntimeError("simulated asset transaction failure")
            return {"asset_id": opaque_id("ast")}

        async def commit(self, _transaction: object) -> None:
            self.committed = True

        async def abort(self, _transaction: object) -> None:
            self.aborted = True

    resolver = DurableSourceResolver(
        resolver=lambda _scope, _ref: {
            "source_type": "asset",
            "asset_id": _ref.source_ref_version_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": checksum,
            "mime_type": "image/png",
            "byte_size": len(raw),
            "state": "ready",
        }
    )
    callbacks = AsyncCallbacks()
    service = CaseBundleService(resolver, callbacks=callbacks, cas_reader=lambda *_: raw)
    async with resolver.bind(scope, (ref,)):
        bundle = service.export(scope, (ref,), policy=BundlePolicy.CAS_BYTES, idempotency_key="durable-source-abort-001")
    preview = service.preview_import(scope, bundle)
    with pytest.raises(CaseBundleImportError):
        await service.confirm_import_async(scope, preview, idempotency_key="durable-source-abort-confirm-001")
    assert callbacks.aborted is True
    assert callbacks.committed is False
    assert service.receipts == ()
