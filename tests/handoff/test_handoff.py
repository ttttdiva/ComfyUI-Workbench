from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest

from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    SourceRef,
    SourceRefType,
    StructuredCommand,
    StructuredCommandConstraints,
    opaque_id,
)
from generation_studio.handoff import (
    HandoffChecksumMismatch,
    HandoffError,
    HandoffExpired,
    HandoffRawGraphRejected,
    HandoffService,
    HandoffStateError,
    ResolvedSource,
    _reject_untrusted_bundle,
)


ZERO = "0" * 64


def _scope(*, principal: str | None = None, workspace: str | None = None, project: str | None = None) -> ScopeContext:
    return ScopeContext(
        principal_id=principal or opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=workspace or opaque_id("wsp"),
        project_id=project or opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _command(scope: ScopeContext, *, source_id: str | None = None, checksum: str = ZERO, key: str = "handoff-test-001", expires_at=None) -> StructuredCommand:
    source_id = source_id or opaque_id("ast")
    return StructuredCommand(
        workspace_id=scope.workspace_id,
        project_id=scope.project_id or "",
        principal_id=scope.principal_id,
        command_type="handoff",
        source_refs=(SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=source_id, checksum=checksum, role="primary"),),
        constraints=StructuredCommandConstraints(keep=("composition",), change=("lighting",), weights={"lighting": 0.5}),
        idempotency_key=key,
        input_checksum=checksum,
        expires_at=expires_at,
    )


class FakeSink:
    def __init__(self) -> None:
        self.assets: dict[str, AssetMetadata] = {}
        self.deleted: list[str] = []

    def ingest(self, source: bytes, *, mime_type: str, metadata=None, provenance=None, **kwargs):
        digest = hashlib.sha256(source).hexdigest()
        asset = AssetMetadata(
            workspace_id=kwargs.get("workspace_id", WORKSPACE),
            project_id=kwargs.get("project_id", PROJECT),
            checksum=digest,
            mime_type=mime_type,
            byte_size=len(source),
            storage_key=f"objects/sha256/{digest[:2]}/{digest[2:4]}/{digest}",
            state=AssetState.READY,
            source="external_handoff",
            metadata=dict(metadata or {}),
            provenance=dict(provenance or {}),
        )
        self.assets[asset.asset_id] = asset
        return asset

    def delete(self, asset_id: str, **kwargs):
        self.deleted.append(asset_id)
        self.assets.pop(asset_id, None)


SCOPE = _scope()
WORKSPACE = SCOPE.workspace_id
PROJECT = SCOPE.project_id or ""


def _resolver(scope: ScopeContext, ref: SourceRef):
    if scope.workspace_id != WORKSPACE or scope.project_id != PROJECT:
        return None
    return ResolvedSource(
        source_type=ref.source_type,
        source_ref_version_id=ref.source_ref_version_id,
        workspace_id=WORKSPACE,
        project_id=PROJECT,
        checksum=ref.checksum,
        mime_type="image/png",
    )


def test_HANDOFF_001_preview_is_read_only_then_confirm_is_idempotent() -> None:
    service = HandoffService(_resolver)
    command = _command(SCOPE)
    assert service.receipts == ()
    preview = service.preview(SCOPE, command)
    assert service.receipts == ()
    assert preview.bundle["command_type"] == "handoff"
    with pytest.raises(HandoffStateError):
        service.confirm(SCOPE, preview, confirmed=False)
    first = service.confirm(SCOPE, preview, confirmed=True)
    second = service.confirm(SCOPE, preview, confirmed=True)
    assert first.receipt_id == second.receipt_id
    assert first.model_dump(mode="json") == second.model_dump(mode="json")
    assert len(service.receipts) == 1


def test_HANDOFF_001_viewer_cannot_mutate_and_optional_role_is_omitted_from_wire_bundle() -> None:
    service = HandoffService(_resolver)
    source_id = opaque_id("ast")
    command = _command(SCOPE).model_copy(update={"source_refs": (SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=source_id, checksum=ZERO),)})
    # The source role is intentionally absent; canonical public bundle JSON
    # must omit the optional role rather than emitting ``role: null``.
    preview = service.preview(SCOPE, command)
    assert "role" not in preview.bundle["source_refs"][0]
    viewer = SCOPE.model_copy(update={"role": MembershipRole.VIEWER})
    with pytest.raises(ScopeViolation):
        service.confirm(viewer, preview)
    with pytest.raises(ScopeViolation):
        service.reject(viewer, preview)
    sink = FakeSink()
    returning = HandoffService(_resolver, sink)
    receipt = returning.confirm(SCOPE, returning.preview(SCOPE, command))
    imported = returning.import_return(SCOPE, receipt, b"viewer-guard", mime_type="image/png")
    with pytest.raises(ScopeViolation):
        returning.import_return(viewer, receipt, b"viewer-guard", mime_type="image/png")
    with pytest.raises(ScopeViolation):
        returning.rollback(viewer, receipt)
    foreign = viewer.model_copy(update={"principal_id": opaque_id("prn")})
    with pytest.raises(ScopeViolation):
        returning.get_import(foreign, imported.import_id)


def test_HANDOFF_001_return_upload_lineage_and_rollback_only_imported_asset() -> None:
    sink = FakeSink()
    service = HandoffService(_resolver, sink)
    preview = service.preview(SCOPE, _command(SCOPE))
    receipt = service.confirm(SCOPE, preview, confirmed=True)
    imported = service.import_return(SCOPE, receipt, b"returned-image", mime_type="image/png", idempotency_key="return-key-001")
    assert imported.receipt_id == receipt.receipt_id
    assert imported.checksum == hashlib.sha256(b"returned-image").hexdigest()
    assert imported.idempotency_key == "return-key-001"
    again = service.import_return(SCOPE, receipt, b"returned-image", mime_type="image/png", idempotency_key="return-key-001")
    assert again.import_id == imported.import_id
    with pytest.raises(IdempotencyConflict):
        service.import_return(SCOPE, receipt, b"different", mime_type="image/png", idempotency_key="return-key-001")
    with pytest.raises(IdempotencyConflict):
        service.import_return(SCOPE, receipt, b"returned-image", mime_type="image/png", idempotency_key="return-key-002")
    rollback = service.rollback(SCOPE, receipt)
    assert rollback.parent_receipt_id == receipt.receipt_id
    assert service.get_import(SCOPE, imported.import_id).status == "rolled_back"
    assert sink.deleted == [imported.asset_id]
    assert receipt.status == "confirmed"


def test_HANDOFF_001_scope_checksum_duplicate_and_expiry_rejections() -> None:
    other = _scope()
    service = HandoffService(_resolver)
    command = _command(SCOPE)
    preview = service.preview(SCOPE, command)
    with pytest.raises(ScopeViolation):
        service.confirm(other, preview, confirmed=True)

    def wrong_checksum(scope: ScopeContext, ref: SourceRef):
        return ResolvedSource(source_type=ref.source_type, source_ref_version_id=ref.source_ref_version_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "", checksum="1" * 64)

    with pytest.raises(HandoffChecksumMismatch):
        HandoffService(wrong_checksum).preview(SCOPE, command)
    expired = _command(SCOPE, key="handoff-expired-001", expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
    with pytest.raises(HandoffExpired):
        service.preview(SCOPE, expired)


def test_HANDOFF_001_idempotency_conflict_and_reject_receipt() -> None:
    service = HandoffService(_resolver)
    first = service.confirm(SCOPE, service.preview(SCOPE, _command(SCOPE, key="same-key-001")), confirmed=True)
    changed = _command(SCOPE, key="same-key-001", source_id=opaque_id("ast"), checksum="2" * 64)
    # The resolver pins whatever checksum the command asks for in this fake.
    # A different immutable command under one key is still an idempotency
    # conflict, not a second handoff.
    with pytest.raises(IdempotencyConflict):
        service.confirm(SCOPE, service.preview(SCOPE, changed), confirmed=True)
    rejected = service.reject(SCOPE, service.preview(SCOPE, _command(SCOPE, key="reject-key-001")), reason="not needed")
    assert rejected.action == "reject"
    with pytest.raises(IdempotencyConflict):
        service.confirm(SCOPE, service.preview(SCOPE, _command(SCOPE, key="reject-key-001")), confirmed=True)
    with pytest.raises(HandoffStateError):
        service.import_return(SCOPE, rejected, b"x", mime_type="image/png")


def test_HANDOFF_001_concurrent_same_key_has_one_receipt_and_different_body_conflicts() -> None:
    service = HandoffService(_resolver)
    first_command = _command(SCOPE, key="concurrent-key-001")
    second_command = _command(SCOPE, key="concurrent-key-001", checksum="1" * 64)
    first_preview = service.preview(SCOPE, first_command)
    second_preview = service.preview(SCOPE, second_command)

    def confirm(preview):
        try:
            return service.confirm(SCOPE, preview)
        except Exception as exc:  # exercise both outcomes without timing assumptions
            return exc

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(confirm, preview) for preview in (first_preview, second_preview)]
        outcomes = [future.result() for future in futures]
    receipts = [value for value in outcomes if not isinstance(value, Exception)]
    conflicts = [value for value in outcomes if isinstance(value, IdempotencyConflict)]
    assert len(receipts) == 1
    assert len(conflicts) == 1
    assert len(service.receipts) == 1


def test_HANDOFF_001_confirm_rechecks_expiry_and_stale_source_checksum() -> None:
    current = [datetime(2026, 8, 8, tzinfo=timezone.utc)]
    service = HandoffService(_resolver, clock=lambda: current[0])
    command = _command(SCOPE, key="clock-key-001", expires_at=current[0] + timedelta(seconds=5))
    preview = service.preview(SCOPE, command)
    current[0] += timedelta(seconds=6)
    with pytest.raises(HandoffExpired):
        service.confirm(SCOPE, preview)

    source_checksum = ["0" * 64]

    def changing_resolver(scope: ScopeContext, ref: SourceRef):
        return ResolvedSource(
            source_type=ref.source_type,
            source_ref_version_id=ref.source_ref_version_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            checksum=source_checksum[0],
        )

    checksum_command = _command(SCOPE, key="stale-source-key-001", checksum=source_checksum[0])
    changing = HandoffService(changing_resolver)
    stale_preview = changing.preview(SCOPE, checksum_command)
    source_checksum[0] = "1" * 64
    with pytest.raises(HandoffChecksumMismatch):
        changing.confirm(SCOPE, stale_preview)


def test_HANDOFF_001_rejects_raw_graph_secret_and_path_before_mutation() -> None:
    service = HandoffService(_resolver)
    command = _command(SCOPE)
    # StructuredCommand's extra-forbid boundary rejects arbitrary graph keys
    # before this service is invoked; exercise the service's own bundle guard
    # directly as a regression check.
    with pytest.raises(HandoffRawGraphRejected):
        _reject_untrusted_bundle({"raw_graph": {"nodes": []}})
    with pytest.raises(ValueError):
        sink = FakeSink()
        service_with_sink = HandoffService(_resolver, sink)
        service_with_sink.import_return(SCOPE, service_with_sink.confirm(SCOPE, service_with_sink.preview(SCOPE, command), confirmed=True), b"x", mime_type="image/png", metadata={"api_token": "secret"})


def test_HANDOFF_001_restart_snapshot_preserves_receipt_and_return_idempotency() -> None:
    sink = FakeSink()
    service = HandoffService(_resolver, sink)
    command = _command(SCOPE, key="restart-key-001")
    receipt = service.confirm(SCOPE, service.preview(SCOPE, command), confirmed=True)
    imported = service.import_return(SCOPE, receipt, b"restart", mime_type="image/png", idempotency_key="restart-return-001")
    state = json.loads(service.serialize_state())
    restored = HandoffService.from_state(state, _resolver, sink)
    assert restored.get_receipt(SCOPE, receipt.receipt_id).receipt_id == receipt.receipt_id
    replay_receipt = restored.confirm(SCOPE, service.preview(SCOPE, command))
    assert replay_receipt.receipt_id == receipt.receipt_id
    replay = restored.import_return(SCOPE, receipt.receipt_id, b"restart", mime_type="image/png", idempotency_key="restart-return-001")
    assert replay.import_id == imported.import_id
    with pytest.raises(IdempotencyConflict):
        restored.import_return(SCOPE, receipt.receipt_id, b"restart", mime_type="image/png", idempotency_key="restart-return-002")


def test_HANDOFF_001_rollback_is_idempotent_and_source_reference_remains_resolvable() -> None:
    sink = FakeSink()
    calls: list[str] = []

    def recording_resolver(scope: ScopeContext, ref: SourceRef):
        calls.append(ref.source_ref_version_id)
        return _resolver(scope, ref)

    service = HandoffService(recording_resolver, sink)
    command = _command(SCOPE, key="rollback-replay-key-001")
    preview = service.preview(SCOPE, command)
    receipt = service.confirm(SCOPE, preview)
    imported = service.import_return(SCOPE, receipt, b"rollback-source", mime_type="image/png")
    rollback = service.rollback(SCOPE, receipt)
    replay_rollback = service.rollback(SCOPE, receipt)
    assert replay_rollback.receipt_id == rollback.receipt_id
    assert service.preview(SCOPE, command).source_checksums == preview.source_checksums
    assert calls.count(command.source_refs[0].source_ref_version_id) >= 3
    assert imported.asset_id not in sink.assets


def test_HANDOFF_001_return_upload_validates_media_size_and_predecode_before_sink() -> None:
    sink = FakeSink()
    inspected: list[tuple[int, str]] = []

    def predecode(payload: bytes, mime_type: str) -> None:
        inspected.append((len(payload), mime_type))

    service = HandoffService(_resolver, sink, max_return_bytes=4, predecode=predecode)
    receipt = service.confirm(SCOPE, service.preview(SCOPE, _command(SCOPE, key="return-validation-001")))
    with pytest.raises(HandoffError):
        service.import_return(SCOPE, receipt, b"", mime_type="image/png")
    with pytest.raises(HandoffError):
        service.import_return(SCOPE, receipt, b"12345", mime_type="image/png")
    with pytest.raises(HandoffError):
        service.import_return(SCOPE, receipt, b"x", mime_type="application/octet-stream")
    assert sink.assets == {}
    imported = service.import_return(SCOPE, receipt, b"four", mime_type="IMAGE/PNG; charset=binary")
    assert imported.mime_type == "image/png"
    assert inspected == [(4, "image/png")]
    assert len(sink.assets) == 1


def test_HANDOFF_001_predecode_rejection_and_status_bound_digest() -> None:
    sink = FakeSink()
    service = HandoffService(_resolver, sink, predecode=lambda payload, mime: False)
    command = _command(SCOPE, key="return-predecode-001")
    preview = service.preview(SCOPE, command)
    with pytest.raises(HandoffError):
        service.import_return(SCOPE, service.confirm(SCOPE, preview), b"bytes", mime_type="image/png")
    # A status transition is part of the command digest and cannot be hidden
    # behind a draft preview.  The explicit lifecycle guard also runs before
    # any source/sink operation.
    transitioned = preview.model_copy(update={"command": command.model_copy(update={"status": "completed"})})
    with pytest.raises(HandoffStateError):
        service.confirm(SCOPE, transitioned)
