from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone

import pytest

from generation_studio.case_bundle import (
    BundlePolicy,
    CaseBundleLimits,
    CaseBundleChecksumMismatch,
    CaseBundleImportError,
    CaseBundleLimitExceeded,
    CaseBundleService,
    CaseBundleStateError,
    CaseBundleUnsafeInput,
    CaseImportPreview,
    CaseSource,
    ScopeRemap,
)
from generation_studio.domain import (
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    SourceRef,
    SourceRefType,
    opaque_id,
)


def _scope(*, role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=role,
    )


SCOPE = _scope()


def _ref(value: bytes = b"source", *, kind: SourceRefType = SourceRefType.ASSET) -> SourceRef:
    prefix = "ast" if kind is SourceRefType.ASSET else "outv"
    return SourceRef(source_type=kind, source_ref_version_id=opaque_id(prefix), checksum=hashlib.sha256(value).hexdigest(), role="primary")


def _resolver(scope: ScopeContext, ref: SourceRef):
    return CaseSource(
        source_ref=ref,
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        metadata={"kind": "image", "tag": "selected"},
        byte_size=6,
    )


class AtomicCallbacks:
    def __init__(self, *, fail_entry: bool = False) -> None:
        self.fail_entry = fail_entry
        self.calls: list[str] = []
        self.rows: list[str] = []

    def begin(self, scope, preview):
        self.calls.append("begin")
        return []

    def import_entry(self, transaction, entry):
        self.calls.append(f"entry:{entry.source_entry_id}")
        if self.fail_entry:
            raise RuntimeError("injected failure")
        transaction.append(entry.source_entry_id)
        self.rows.append(entry.source_entry_id)
        return {"asset_id": entry.source_ref.source_ref_version_id, "checksum": entry.source_ref.checksum}

    def commit(self, transaction):
        self.calls.append("commit")

    def abort(self, transaction):
        self.calls.append("abort")
        self.rows.clear()

    def rollback_record(self, scope, record):
        self.calls.append(f"rollback:{record.import_id}")
        self.rows.remove(record.source_entry_id)


def test_CASE_001_metadata_export_has_canonical_digest_and_preview_is_read_only() -> None:
    reader_calls: list[str] = []

    def reader(scope, ref):
        reader_calls.append(ref.source_ref_version_id)
        return b"source"

    service = CaseBundleService(_resolver, cas_reader=reader)
    bundle = service.export(SCOPE, [_ref()], policy=BundlePolicy.METADATA_ONLY, idempotency_key="case-export-001")
    assert bundle.canonical_digest
    assert bundle.entries[0].content_base64 is None
    assert reader_calls == []
    preview = service.preview_import(SCOPE, bundle)
    assert preview.bundle_digest == bundle.canonical_digest
    assert service.receipts == ()
    assert service.imports == ()


def test_CASE_001_cas_bytes_policy_requires_reader_and_pins_checksum() -> None:
    ref = _ref(b"source")
    with pytest.raises(CaseBundleStateError):
        CaseBundleService(_resolver).export(SCOPE, [ref], policy=BundlePolicy.CAS_BYTES)
    service = CaseBundleService(_resolver, cas_reader=lambda scope, source_ref: b"source")
    bundle = service.export(SCOPE, [ref], policy=BundlePolicy.CAS_BYTES, idempotency_key="case-bytes-001")
    assert bundle.entries[0].content_base64 is not None
    with pytest.raises(CaseBundleChecksumMismatch):
        CaseBundleService(_resolver, cas_reader=lambda scope, source_ref: b"tampered").export(SCOPE, [ref], policy=BundlePolicy.CAS_BYTES, idempotency_key="case-bytes-002")


def test_CASE_001_limits_duplicate_checksum_and_unsafe_payloads_are_rejected() -> None:
    service = CaseBundleService(_resolver, limits=CaseBundleLimits(max_metadata_bytes=16))
    with pytest.raises(CaseBundleLimitExceeded):
        service.export(SCOPE, [_ref()], policy=BundlePolicy.METADATA_ONLY, idempotency_key="limit-key-001")
    service = CaseBundleService(_resolver)
    same = _ref()
    with pytest.raises(ValueError):
        service.export(SCOPE, [same, same], idempotency_key="duplicate-ref-001")
    other_ref = SourceRef(source_type=SourceRefType.OUTPUT_VERSION, source_ref_version_id=opaque_id("outv"), checksum=same.checksum)
    with pytest.raises(ValueError):
        service.export(SCOPE, [same, other_ref], idempotency_key="duplicate-checksum-001")

    def unsafe(scope, ref):
        return CaseSource(source_ref=ref, workspace_id=scope.workspace_id, project_id=scope.project_id or "", metadata={"raw_graph": {"nodes": []}})

    with pytest.raises(CaseBundleUnsafeInput):
        CaseBundleService(unsafe).export(SCOPE, [same], idempotency_key="raw-graph-001")


def test_CASE_001_scope_remap_preview_and_atomic_callback_confirm() -> None:
    source_scope = _scope()
    target_scope = _scope()
    source_asset = opaque_id("ast")
    ref = SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=source_asset, checksum=hashlib.sha256(b"source").hexdigest())

    def source_resolver(scope, selected):
        return CaseSource(source_ref=selected, workspace_id=scope.workspace_id, project_id=scope.project_id or "", metadata={"selected": True}, byte_size=6)

    exporter = CaseBundleService(source_resolver)
    bundle = exporter.export(source_scope, [ref], idempotency_key="remap-export-001")
    local_asset = opaque_id("ast")
    remap = ScopeRemap(
        source_workspace_id=source_scope.workspace_id,
        source_project_id=source_scope.project_id or "",
        source_principal_id=source_scope.principal_id,
        target_workspace_id=target_scope.workspace_id,
        target_project_id=target_scope.project_id or "",
        target_principal_id=target_scope.principal_id,
        id_map={source_asset: local_asset},
    )
    callbacks = AtomicCallbacks()
    importer = CaseBundleService(source_resolver, callbacks=callbacks)
    preview = importer.preview_import(target_scope, bundle, remap=remap)
    assert preview.entries[0].source_ref.source_ref_version_id == local_asset
    assert importer.receipts == ()
    receipt = importer.confirm_import(target_scope, preview, idempotency_key="remap-import-001")
    assert receipt.status == "confirmed"
    assert callbacks.calls[-1] == "commit"
    assert len(importer.imports) == 1


def test_CASE_001_atomic_failure_leaves_no_receipt_or_imported_records() -> None:
    callbacks = AtomicCallbacks(fail_entry=True)
    service = CaseBundleService(_resolver, callbacks=callbacks)
    bundle = service.export(SCOPE, [_ref()], idempotency_key="atomic-export-001")
    preview = service.preview_import(SCOPE, bundle)
    with pytest.raises(CaseBundleImportError):
        service.confirm_import(SCOPE, preview, idempotency_key="atomic-import-001")
    assert service.receipts == ()
    assert service.imports == ()
    assert callbacks.calls == ["begin", f"entry:{preview.entries[0].source_entry_id}", "abort"]


def test_CASE_001_idempotency_rollback_restart_and_source_preservation() -> None:
    callbacks = AtomicCallbacks()
    service = CaseBundleService(_resolver, callbacks=callbacks)
    ref = _ref()
    bundle = service.export(SCOPE, [ref], idempotency_key="idempotency-export-001")
    preview = service.preview_import(SCOPE, bundle)
    receipt = service.confirm_import(SCOPE, preview, idempotency_key="idempotency-import-001")
    replay = service.confirm_import(SCOPE, preview, idempotency_key="idempotency-import-001")
    assert replay.receipt_id == receipt.receipt_id
    changed_bundle = service.export(SCOPE, [_ref(b"changed")], idempotency_key="idempotency-export-002")
    changed_preview = service.preview_import(SCOPE, changed_bundle)
    with pytest.raises(IdempotencyConflict):
        service.confirm_import(SCOPE, changed_preview, idempotency_key="idempotency-import-001")
    rolled = service.rollback(SCOPE, receipt)
    assert rolled.parent_receipt_id == receipt.receipt_id
    assert service.rollback(SCOPE, receipt).receipt_id == rolled.receipt_id
    assert service.get_import(SCOPE, receipt.imported_record_ids[0]).status == "rolled_back"
    # Source refs are not owned by rollback; they remain exportable/resolvable.
    assert service.export(SCOPE, [ref], idempotency_key="post-rollback-export-001").entries[0].source_ref == ref
    state = json.loads(service.serialize_state())
    restored = CaseBundleService.from_state(state, _resolver, callbacks=callbacks)
    assert restored.get_receipt(SCOPE, receipt.receipt_id).receipt_id == receipt.receipt_id
    assert restored.rollback(SCOPE, receipt).receipt_id == rolled.receipt_id


def test_CASE_001_scope_expiry_and_stale_preview_are_rejected() -> None:
    current = [datetime(2026, 8, 8, tzinfo=timezone.utc)]
    service = CaseBundleService(_resolver, clock=lambda: current[0])
    bundle = service.export(SCOPE, [_ref()], expires_at=current[0] + timedelta(seconds=5), idempotency_key="expiry-export-001")
    preview = service.preview_import(SCOPE, bundle)
    current[0] += timedelta(seconds=6)
    with pytest.raises(ValueError):
        service.confirm_import(SCOPE, preview)
    other = _scope()
    current[0] = datetime(2026, 8, 8, tzinfo=timezone.utc)
    with pytest.raises(ScopeViolation):
        service.preview_import(other, bundle)


def test_CASE_001_viewer_can_preview_but_cannot_confirm_or_rollback_and_import_scope_is_principal_bound() -> None:
    service = CaseBundleService(_resolver)
    bundle = service.export(SCOPE, [_ref()], idempotency_key="viewer-export-001")
    viewer = SCOPE.model_copy(update={"role": MembershipRole.VIEWER})
    preview = service.preview_import(viewer, bundle)
    with pytest.raises(ScopeViolation):
        service.confirm_import(viewer, preview, idempotency_key="viewer-import-001")
    owner_receipt = service.confirm_import(SCOPE, service.preview_import(SCOPE, bundle), idempotency_key="viewer-owner-import-001")
    foreign = viewer.model_copy(update={"principal_id": opaque_id("prn")})
    with pytest.raises(ScopeViolation):
        service.get_import(foreign, owner_receipt.imported_record_ids[0])


def test_CASE_001_confirm_rechecks_each_entry_target_before_callbacks() -> None:
    callbacks = AtomicCallbacks()
    service = CaseBundleService(_resolver, callbacks=callbacks)
    bundle = service.export(SCOPE, [_ref()], idempotency_key="target-check-export-001")
    preview = service.preview_import(SCOPE, bundle)
    foreign = _scope()
    tampered_entry = preview.entries[0].model_copy(update={"target_workspace_id": foreign.workspace_id})
    tampered = preview.model_copy(update={"entries": (tampered_entry,)})
    with pytest.raises(ScopeViolation):
        service.confirm_import(SCOPE, tampered, idempotency_key="target-check-import-001")
    assert callbacks.calls == []
    assert service.receipts == ()
    assert service.imports == ()


def test_CASE_001_callback_record_scope_and_lineage_are_exact() -> None:
    class WrongLineage(AtomicCallbacks):
        def import_entry(self, transaction, entry):
            self.calls.append(f"entry:{entry.source_entry_id}")
            return {
                "asset_id": entry.source_ref.source_ref_version_id,
                "checksum": entry.source_ref.checksum,
                "workspace_id": opaque_id("wsp"),
            }

    callbacks = WrongLineage()
    service = CaseBundleService(_resolver, callbacks=callbacks)
    bundle = service.export(SCOPE, [_ref()], idempotency_key="lineage-export-001")
    preview = service.preview_import(SCOPE, bundle)
    with pytest.raises(CaseBundleImportError):
        service.confirm_import(SCOPE, preview, idempotency_key="lineage-import-001")
    assert service.receipts == ()
    assert service.imports == ()
    assert callbacks.calls[-1] == "abort"
