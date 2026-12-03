from __future__ import annotations

import hashlib
from types import SimpleNamespace
from datetime import datetime, timezone

import pytest

from generation_studio.case_bundle import BundlePolicy, CaseBundleService, CaseSource
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation, SourceRef, SourceRefType, StructuredCommand, StructuredCommandConstraints, opaque_id
from generation_studio.handoff import HandoffService, ResolvedSource
from generation_studio.retrieval import RetrievalProjection, RetrievalScope
from generation_studio.transfer_postgres import TransferNotFound, TransferPostgresFacade


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _viewer_scope(scope: ScopeContext) -> ScopeContext:
    return ScopeContext(
        principal_id=scope.principal_id,
        session_id=opaque_id("ses"),
        workspace_id=scope.workspace_id,
        project_id=scope.project_id,
        role=MembershipRole.VIEWER,
    )


class FakeRepository:
    """Repository double that records the rows a SQL adapter would commit."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, object]] = []

    async def _save(self, name: str, row: object, scope: ScopeContext):
        self.rows.append((name, row))
        return row

    async def save_handoff(self, row, scope): return await self._save("handoff", row, scope)
    async def save_handoff_receipt(self, row, scope): return await self._save("handoff_receipt", row, scope)
    async def save_handoff_import(self, row, scope): return await self._save("handoff_import", row, scope)
    async def save_case_bundle(self, row, scope): return await self._save("case_bundle", row, scope)
    async def save_case_preview(self, row, scope): return await self._save("case_preview", row, scope)
    async def save_case_receipt(self, row, scope): return await self._save("case_receipt", row, scope)
    async def save_case_import(self, row, scope): return await self._save("case_import", row, scope)
    async def upsert_retrieval_case(self, row, scope): return await self._save("retrieval_case", row, scope)
    async def save_analytics_rollup(self, row, scope): return await self._save("analytics_rollup", row, scope)
    async def save_rebuild_receipt(self, row, scope): return await self._save("rebuild_receipt", row, scope)


class RestartRepository(FakeRepository):
    """Small shared durable winner store used by two-facade restart tests."""

    def _winner(self, name: str, row: object) -> object:
        rows = [item for kind, item in self.rows if kind == name]
        if name == "handoff":
            key = (getattr(row, "idempotency_key", None), getattr(row, "command_digest", None))
            for item in rows:
                if (getattr(item, "idempotency_key", None), getattr(item, "command_digest", None)) == key:
                    return item
        elif name == "handoff_receipt":
            key = (getattr(row, "action", None), getattr(row, "idempotency_key", None))
            for item in rows:
                if (getattr(item, "action", None), getattr(item, "idempotency_key", None)) == key:
                    return item
        elif name == "handoff_import":
            key = (getattr(row, "receipt_id", None), getattr(row, "checksum", None))
            for item in rows:
                if (getattr(item, "receipt_id", None), getattr(item, "checksum", None)) == key:
                    return item
        elif name == "case_bundle":
            key = (getattr(row, "idempotency_key", None), getattr(row, "canonical_digest", None))
            for item in rows:
                if (getattr(item, "idempotency_key", None), getattr(item, "canonical_digest", None)) == key:
                    return item
        elif name == "case_preview":
            key = (getattr(row, "bundle_id", None), getattr(row, "operation_digest", None))
            for item in rows:
                if (getattr(item, "bundle_id", None), getattr(item, "operation_digest", None)) == key:
                    return item
        elif name == "case_receipt":
            key = (getattr(row, "action", None), getattr(row, "idempotency_key", None))
            for item in rows:
                if (getattr(item, "action", None), getattr(item, "idempotency_key", None)) == key:
                    return item
        elif name == "case_import":
            for item in rows:
                if getattr(item, "import_id", None) == getattr(row, "import_id", None):
                    return item
        return None

    async def _save(self, name: str, row: object, scope: ScopeContext):
        winner = self._winner(name, row)
        if winner is not None:
            return winner
        self.rows.append((name, row))
        return row

    async def list_handoffs(self, scope, **kwargs): return [row for name, row in self.rows if name == "handoff"]
    async def list_handoff_receipts(self, scope, **kwargs): return [row for name, row in self.rows if name == "handoff_receipt"]
    async def list_handoff_imports(self, scope, **kwargs): return [row for name, row in self.rows if name == "handoff_import"]
    async def list_case_bundles(self, scope, **kwargs): return [row for name, row in self.rows if name == "case_bundle"]
    async def list_case_previews(self, scope, **kwargs): return [row for name, row in self.rows if name == "case_preview"]
    async def list_case_receipts(self, scope, **kwargs): return [row for name, row in self.rows if name == "case_receipt"]
    async def list_case_imports(self, scope, **kwargs): return [row for name, row in self.rows if name == "case_import"]
    async def upsert_retrieval_case(self, row, scope):
        for name, item in self.rows:
            if name == "retrieval_case" and getattr(item, "case_id", None) == getattr(row, "case_id", None):
                return item
        self.rows.append(("retrieval_case", row))
        return row
    async def save_analytics_rollup(self, row, scope):
        self.rows.append(("analytics_rollup", row))
        return row
    async def save_rebuild_receipt(self, row, scope):
        self.rows.append(("rebuild_receipt", row))
        return row
    async def list_retrieval_cases(self, scope, *, limit=200, after=None):
        rows = [row for name, row in self.rows if name == "retrieval_case"]
        rows.sort(key=lambda item: (getattr(item, "created_at", datetime.min), item.case_id), reverse=True)
        if after is not None:
            rows = [row for row in rows if (row.created_at, row.case_id) < after]
        return rows[:limit]
    async def list_analytics_rollups(self, scope, **kwargs): return [row for name, row in self.rows if name == "analytics_rollup"]
    async def list_rebuild_receipts(self, scope, **kwargs): return [row for name, row in self.rows if name == "rebuild_receipt"]


class MissingPreviewProductionRepository(RestartRepository):
    """Production marker with no durable preview row."""

    async def _save_in_session(self, *args, **kwargs):
        raise AssertionError("the forged-preview probe must fail before persistence")


class Sink:
    def ingest(self, source: bytes, *, mime_type: str, **kwargs):
        digest = hashlib.sha256(source).hexdigest()
        return {
            "asset_id": opaque_id("ast"),
            "workspace_id": kwargs["workspace_id"],
            "project_id": kwargs["project_id"],
            "checksum": digest,
            "byte_size": len(source),
            "mime_type": mime_type,
        }


def _handoff(scope: ScopeContext) -> HandoffService:
    checksum = hashlib.sha256(b"source").hexdigest()

    def resolver(current, ref):
        return ResolvedSource(
            source_type=ref.source_type,
            source_ref_version_id=ref.source_ref_version_id,
            workspace_id=current.workspace_id,
            project_id=current.project_id or "",
            checksum=checksum,
            mime_type="image/png",
        )

    return HandoffService(resolver, Sink())


@pytest.mark.asyncio
async def test_transfer_facade_handoff_confirm_return_and_rollback_are_explicit() -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"source").hexdigest()
    command = StructuredCommand(
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        command_type="handoff",
        source_refs=(SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=checksum),),
        constraints=StructuredCommandConstraints(),
        idempotency_key="pg-facade-handoff-001",
        input_checksum=checksum,
    )
    repository = FakeRepository()
    facade = TransferPostgresFacade(repository, handoff_service=_handoff(scope), row_factories={
        "handoff_preview": lambda value, _scope: value,
        "handoff_receipt": lambda value, _scope: value,
        "handoff_import": lambda value, _scope: value,
    })
    preview = await facade.handoff_preview(scope, command)
    receipt = await facade.handoff_confirm(scope, preview)
    imported = await facade.handoff_import_return(scope, receipt, b"result", mime_type="image/png")
    rollback = await facade.handoff_rollback(scope, receipt)
    assert rollback.parent_receipt_id == receipt.receipt_id
    assert [name for name, _ in repository.rows] == ["handoff", "handoff_receipt", "handoff_import", "handoff_receipt"]
    assert imported.status == "imported"


@pytest.mark.asyncio
async def test_transfer_facade_rejects_unpersisted_handoff_preview() -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"source").hexdigest()
    command = StructuredCommand(
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        command_type="handoff",
        source_refs=(SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=checksum),),
        constraints=StructuredCommandConstraints(),
        idempotency_key="pg-forged-preview-001",
        input_checksum=checksum,
    )
    service = _handoff(scope)
    preview = service.preview(scope, command)
    repository = MissingPreviewProductionRepository()
    facade = TransferPostgresFacade(repository, handoff_service=service)

    with pytest.raises(TransferNotFound, match="preview"):
        await facade.handoff_confirm(scope, preview)

    assert repository.rows == []


@pytest.mark.asyncio
async def test_transfer_facade_rejects_viewer_mutation_before_service_call() -> None:
    owner = _scope()
    viewer = _viewer_scope(owner)
    checksum = hashlib.sha256(b"source").hexdigest()
    command = StructuredCommand(
        workspace_id=owner.workspace_id,
        project_id=owner.project_id or "",
        principal_id=owner.principal_id,
        command_type="handoff",
        source_refs=(SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=checksum),),
        constraints=StructuredCommandConstraints(),
        idempotency_key="pg-facade-viewer-001",
        input_checksum=checksum,
    )
    repository = FakeRepository()
    facade = TransferPostgresFacade(repository, handoff_service=_handoff(owner), row_factories={
        "handoff_preview": lambda value, _scope: value,
        "handoff_receipt": lambda value, _scope: value,
    })
    preview = await facade.handoff_preview(viewer, command)
    with pytest.raises(ScopeViolation):
        await facade.handoff_confirm(viewer, preview)
    assert [name for name, _ in repository.rows] == ["handoff"]


@pytest.mark.asyncio
async def test_transfer_facade_case_and_retrieval_share_same_backend_boundary() -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"case").hexdigest()
    ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=checksum)
    case_service = CaseBundleService(lambda current, selected: CaseSource(source_ref=selected, workspace_id=current.workspace_id, project_id=current.project_id or "", metadata={"kind": "image"}, byte_size=4))
    repository = FakeRepository()
    facade = TransferPostgresFacade(case_service=case_service, repository=repository, row_factories={
        "case_bundle": lambda value, _scope: value,
        "case_preview": lambda value, _scope: value,
        "case_receipt": lambda value, _scope: value,
        "case_import": lambda value, _scope: value,
    })
    bundle = await facade.case_export(scope, [ref], policy=BundlePolicy.METADATA_ONLY, idempotency_key="pg-facade-case-export-001")
    preview = await facade.case_preview_import(scope, bundle)
    receipt = await facade.case_confirm_import(scope, preview, idempotency_key="pg-facade-case-import-001")
    assert (await facade.case_rollback(scope, receipt)).parent_receipt_id == receipt.receipt_id
    assert {name for name, _ in repository.rows} == {"case_bundle", "case_preview", "case_receipt", "case_import"}

    projection = RetrievalProjection(outputs=[{
        "output_version_id": opaque_id("outv"),
        "output_id": opaque_id("out"),
        "asset_id": opaque_id("ast"),
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "status": "completed",
        "created_at": datetime.now(timezone.utc),
    }])
    retrieval = TransferPostgresFacade(repository=repository, retrieval_projection=projection)
    rebuild = await retrieval.retrieval_rebuild(RetrievalScope(scope.workspace_id, scope.project_id or ""))
    assert rebuild.record_count == 1
    assert retrieval.retrieval_search(RetrievalScope(scope.workspace_id, scope.project_id or ""), {"limit": 1}).total == 1
    assert retrieval.retrieval_analytics(RetrievalScope(scope.workspace_id, scope.project_id or "")).sample_size == 1


@pytest.mark.asyncio
async def test_two_handoff_facades_replay_persisted_winners_after_restart() -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"source").hexdigest()
    command = StructuredCommand(
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        command_type="handoff",
        source_refs=(SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=checksum),),
        constraints=StructuredCommandConstraints(),
        idempotency_key="pg-restart-handoff-001",
        input_checksum=checksum,
    )
    shared = RestartRepository()
    factories = {"handoff_preview": lambda value, _scope: value, "handoff_receipt": lambda value, _scope: value, "handoff_import": lambda value, _scope: value}
    first = TransferPostgresFacade(shared, handoff_service=_handoff(scope), row_factories=factories)
    preview = await first.handoff_preview(scope, command)
    receipt = await first.handoff_confirm(scope, preview)
    imported = await first.handoff_import_return(scope, receipt, b"returned", mime_type="image/png")

    restarted = TransferPostgresFacade(shared, handoff_service=_handoff(scope), row_factories=factories)
    replay_preview = await restarted.handoff_preview(scope, command)
    replay_receipt = await restarted.handoff_confirm(scope, replay_preview)
    replay_import = await restarted.handoff_import_return(scope, replay_receipt, b"returned", mime_type="image/png")
    assert replay_preview.preview_id == preview.preview_id
    assert replay_receipt.receipt_id == receipt.receipt_id
    assert replay_import.import_id == imported.import_id


@pytest.mark.asyncio
async def test_case_preview_persists_and_confirms_after_facade_restart() -> None:
    scope = _scope()
    checksum = hashlib.sha256(b"case").hexdigest()
    source_ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=checksum)
    resolver = lambda current, selected: CaseSource(source_ref=selected, workspace_id=current.workspace_id, project_id=current.project_id or "", metadata={"kind": "image"}, byte_size=4)
    shared = RestartRepository()
    factories = {"case_bundle": lambda value, _scope: value, "case_preview": lambda value, _scope: value, "case_receipt": lambda value, _scope: value, "case_import": lambda value, _scope: value}
    first = TransferPostgresFacade(shared, case_service=CaseBundleService(resolver), row_factories=factories)
    bundle = await first.case_export(scope, [source_ref], policy=BundlePolicy.METADATA_ONLY, idempotency_key="pg-restart-case-001")
    preview = await first.case_preview_import(scope, bundle)

    restarted = TransferPostgresFacade(shared, case_service=CaseBundleService(resolver), row_factories=factories)
    replay_preview = await restarted.case_preview_import(scope, bundle)
    receipt = await restarted.case_confirm_import(scope, replay_preview, idempotency_key="pg-restart-case-import-001")
    replay_receipt = await restarted.case_confirm_import(scope, replay_preview, idempotency_key="pg-restart-case-import-001")
    assert replay_preview.preview_id == preview.preview_id
    assert receipt.receipt_id == replay_receipt.receipt_id


@pytest.mark.asyncio
async def test_retrieval_search_and_analytics_hydrate_on_fresh_facade() -> None:
    scope = _scope()
    retrieval_scope = RetrievalScope(scope.workspace_id, scope.project_id or "")
    projection = RetrievalProjection(outputs=[{
        "output_version_id": opaque_id("outv"),
        "output_id": opaque_id("out"),
        "asset_id": opaque_id("ast"),
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "status": "completed",
        "created_at": datetime.now(timezone.utc),
    }])
    shared = RestartRepository()

    def retrieval_factory(value, _scope):
        data = value.to_public_dict()
        created_at = datetime.fromisoformat(data["created_at"])
        data.pop("created_at")
        return SimpleNamespace(
            **data,
            dimensions_json=data["dimensions"],
            tags_json=data["tags"],
            model_checksums_json=data["model_checksums"],
            parameters_json=data["parameters"],
            projection_version="retrieval.v1",
            projection_hash=projection.projection_hash,
            created_at=created_at,
        )

    first = TransferPostgresFacade(shared, retrieval_projection=projection, row_factories={"retrieval_case": retrieval_factory})
    await first.rebuild(retrieval_scope)
    restarted = TransferPostgresFacade(shared, retrieval_projection=RetrievalProjection())
    page = await restarted.search(retrieval_scope, {"limit": 1})
    report = await restarted.analytics(retrieval_scope)
    assert page.total == 1
    assert report.sample_size == 1
