from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, RefResolver

from generation_studio.domain import (
    IdempotencyConflict, MembershipRole, ScopeContext, ScopeViolation, SourceRef, SourceRefType,
    StructuredCommand, StructuredCommandConstraints, opaque_id,
)
from generation_studio.handoff import (
    HandoffError, HandoffExpired, HandoffService, HandoffStateError, ResolvedSource,
    _reject_untrusted_bundle,
)

ROOT = Path(__file__).resolve().parents[2]
ZERO = "0" * 64


def schema(name: str):
    import json
    directory = ROOT / "packages/contracts/json-schema"
    document = json.loads((directory / name).read_text(encoding="utf-8"))
    store = {}
    for path in directory.glob("*.schema.json"):
        candidate = json.loads(path.read_text(encoding="utf-8"))
        store[path.name] = candidate
        if candidate.get("$id"):
            store[candidate["$id"]] = candidate
    return Draft202012Validator(document, resolver=RefResolver.from_schema(document, store=store))


def scope(role=MembershipRole.OWNER):
    return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=role)


def command(current: ScopeContext, key="handoff-contract-001", *, expires_at=None):
    return StructuredCommand(
        workspace_id=current.workspace_id, project_id=current.project_id or "", principal_id=current.principal_id,
        command_type="handoff", source_refs=(SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=ZERO),),
        constraints=StructuredCommandConstraints(keep=("composition",), change=("lighting",)), idempotency_key=key,
        input_checksum=ZERO, expires_at=expires_at,
    )


def resolver(current, ref):
    return ResolvedSource(source_type=ref.source_type, source_ref_version_id=ref.source_ref_version_id, workspace_id=current.workspace_id, project_id=current.project_id or "", checksum=ref.checksum, mime_type="image/png")


class Sink:
    def ingest(self, source, *, mime_type, **kwargs):
        return {
            "asset_id": opaque_id("ast"), "checksum": hashlib.sha256(source).hexdigest(),
            "workspace_id": kwargs["workspace_id"], "project_id": kwargs["project_id"],
            "byte_size": len(source), "mime_type": mime_type,
        }


def test_handoff_domain_round_trips_canonical_preview_receipt_return_and_rollback():
    current = scope()
    service = HandoffService(resolver, Sink())
    preview = service.preview(current, command(current))
    schema("handoff-preview.schema.json").validate(preview.model_dump(mode="json"))
    receipt = service.confirm(current, preview)
    schema("handoff-receipt.schema.json").validate(receipt.model_dump(mode="json"))
    imported = service.import_return(current, receipt, b"returned", mime_type="image/png")
    schema("handoff-import.schema.json").validate(imported.model_dump(mode="json"))
    rolled = service.rollback(current, receipt)
    schema("handoff-receipt.schema.json").validate(rolled.model_dump(mode="json"))


def test_handoff_rejects_scope_expiry_idempotency_unsafe_fields_and_wrong_prefix():
    current = scope()
    service = HandoffService(resolver)
    expired = command(current, "handoff-expired-001", expires_at=datetime.now(timezone.utc) - timedelta(seconds=1))
    with pytest.raises(HandoffExpired):
        service.preview(current, expired)
    with pytest.raises((HandoffError, ValueError)):
        _reject_untrusted_bundle({"raw_graph": {"nodes": []}})
    for unsafe in (
        {"metadata": {"api_token": "value"}},
        {"path": "C:/private/file.png"},
        {"callback_url": "https://untrusted.example/return"},
        {"graph": {"nodes": []}},
    ):
        with pytest.raises(ValueError):
            _reject_untrusted_bundle(unsafe)
    preview = service.preview(current, command(current))
    foreign = scope()
    with pytest.raises(ScopeViolation):
        service.confirm(foreign, preview)
    bad = preview.model_dump(mode="json") | {"preview_id": "run_wrongprefix00"}
    assert not schema("handoff-preview.schema.json").is_valid(bad)


def test_handoff_return_and_rollback_require_write_role():
    owner = scope()
    service = HandoffService(resolver, Sink())
    receipt = service.confirm(owner, service.preview(owner, command(owner)))
    viewer = owner.model_copy(update={"role": MembershipRole.VIEWER})
    with pytest.raises(ScopeViolation):
        service.import_return(viewer, receipt, b"returned", mime_type="image/png")
    imported = service.import_return(owner, receipt, b"returned", mime_type="image/png")
    assert imported.status == "imported"
    with pytest.raises(ScopeViolation):
        service.rollback(viewer, receipt)


def test_handoff_return_enforces_mime_size_action_and_content_idempotency():
    current = scope()
    service = HandoffService(resolver, Sink(), max_return_bytes=4)
    confirmed = service.confirm(current, service.preview(current, command(current, "handoff-return-guard-001")))
    with pytest.raises(HandoffError):
        service.import_return(current, confirmed, b"x", mime_type="application/octet-stream")
    with pytest.raises(HandoffError):
        service.import_return(current, confirmed, b"12345", mime_type="image/png")
    first = service.import_return(current, confirmed, b"same", mime_type="image/png")
    assert service.import_return(current, confirmed, b"same", mime_type="image/png").import_id == first.import_id
    with pytest.raises(IdempotencyConflict):
        service.import_return(current, confirmed, b"diff", mime_type="image/png")

    rejected = service.reject(current, service.preview(current, command(current, "handoff-rejected-guard-001")))
    with pytest.raises(HandoffStateError):
        service.import_return(current, rejected, b"x", mime_type="image/png")
    with pytest.raises(HandoffStateError):
        service.rollback(current, rejected)


def test_handoff_canonical_routes_round_trip_over_real_testclient_transport():
    from apps.api.main import create_app
    current = scope()
    app = create_app(scope=current, handoff_service=HandoffService(resolver, Sink()))
    with TestClient(app) as client:
        preview_response = client.post("/api/v1/handoffs/preview", json=command(current).model_dump(mode="json"))
        assert preview_response.status_code == 200, preview_response.text
        preview = preview_response.json()
        schema("handoff-preview.schema.json").validate(preview)

        receipt_response = client.post(
            f"/api/v1/handoffs/previews/{preview['preview_id']}/confirm",
            json={"preview": preview, "confirmed": True, "idempotency_key": preview["command"]["idempotency_key"]},
        )
        assert receipt_response.status_code == 201, receipt_response.text
        receipt = receipt_response.json()
        schema("handoff-receipt.schema.json").validate(receipt)

        returned = client.post(
            f"/api/v1/handoffs/receipts/{receipt['receipt_id']}/return",
            json={
                "mime_type": "image/png",
                "content_base64": "cmV0dXJuZWQ=",
                "metadata": {"label": "returned image"},
                "idempotency_key": "handoff-return-http-001",
            },
        )
        assert returned.status_code == 201, returned.text
        imported = returned.json()
        schema("handoff-import.schema.json").validate(imported)
        assert client.get(f"/api/v1/handoffs/imports/{imported['import_id']}").json() == imported


def test_handoff_rollback_http_requires_explicit_idempotency_key():
    from apps.api.main import create_app

    current = scope()
    service = HandoffService(resolver, Sink())
    receipt = service.confirm(current, service.preview(current, command(current, "handoff-rollback-key-001")))
    service.import_return(current, receipt, b"returned", mime_type="image/png")
    with TestClient(create_app(scope=current, handoff_service=service)) as client:
        response = client.post(
            f"/api/v1/handoffs/receipts/{receipt.receipt_id}/rollback",
            json={"receipt_id": receipt.receipt_id},
        )
        assert response.status_code == 422, response.text
