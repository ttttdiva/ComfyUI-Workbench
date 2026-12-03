from __future__ import annotations

import hashlib
import json
import base64
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator, RefResolver

from generation_studio.case_bundle import (
    BundlePolicy, CaseBundle, CaseBundleLimits, CaseBundleLimitExceeded,
    CaseBundleService, CaseBundleUnsafeInput, CaseSource, ScopeRemap,
    _operation_digest_from_preview,
)
from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation, SourceRef, SourceRefType, opaque_id

ROOT = Path(__file__).resolve().parents[2]


def validator(name):
    directory = ROOT / "packages/contracts/json-schema"
    doc = json.loads((directory / name).read_text(encoding="utf-8")); store = {}
    for path in directory.glob("*.schema.json"):
        item=json.loads(path.read_text(encoding="utf-8")); store[path.name]=item; store[item.get("$id",path.name)]=item
    return Draft202012Validator(doc, resolver=RefResolver.from_schema(doc, store=store))


def scope(role=MembershipRole.OWNER):
    return ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=role)


def source(value=b"case"):
    return SourceRef(source_type=SourceRefType.ASSET, source_ref_version_id=opaque_id("ast"), checksum=hashlib.sha256(value).hexdigest(), role=None)


def resolver(current, ref):
    return CaseSource(source_ref=ref, workspace_id=current.workspace_id, project_id=current.project_id or "", metadata={"kind":"image"}, byte_size=4)


def preview_wire(preview):
    """The wire contract is explicit base64; the service keeps decoded bytes internally."""
    document = preview.model_dump(mode="python")
    document["created_at"] = document["created_at"].isoformat()
    if document["expires_at"] is not None:
        document["expires_at"] = document["expires_at"].isoformat()
    document["entries"] = list(document["entries"])
    for entry in document["entries"]:
        source_type = entry["source_ref"]["source_type"]
        entry["source_ref"]["source_type"] = getattr(source_type, "value", source_type)
        content = entry.pop("content")
        entry["content_base64"] = base64.b64encode(content).decode("ascii") if content is not None else None
    return document


def test_case_export_preview_confirm_import_and_rollback_round_trip_schemas():
    current=scope(); service=CaseBundleService(resolver)
    bundle=service.export(current,[source()],policy=BundlePolicy.METADATA_ONLY,idempotency_key="case-contract-export-001")
    validator("case-bundle.schema.json").validate(bundle.model_dump(mode="json"))
    preview=service.preview_import(current,bundle)
    document=preview_wire(preview)
    validator("case-import-preview.schema.json").validate(document)
    receipt=service.confirm_import(current,preview,idempotency_key="case-contract-import-001")
    validator("case-receipt.schema.json").validate(receipt.model_dump(mode="json"))
    imported=service.get_import(current,receipt.imported_record_ids[0])
    validator("case-import-record.schema.json").validate(imported.model_dump(mode="json"))
    rolled=service.rollback(current,receipt)
    validator("case-receipt.schema.json").validate(rolled.model_dump(mode="json"))


def test_case_rejects_duplicate_size_depth_secret_path_raw_graph_and_digest_tamper():
    current=scope(); ref=source(); service=CaseBundleService(resolver)
    with pytest.raises(ValueError): service.export(current,[ref,ref],idempotency_key="case-duplicate-001")
    limited=CaseBundleService(resolver,limits=CaseBundleLimits(max_entries=1,max_total_bytes=1,max_metadata_bytes=64,max_depth=2))
    with pytest.raises(CaseBundleLimitExceeded): limited.export(current,[ref],idempotency_key="case-size-001")
    def unsafe(_scope, selected): return CaseSource(source_ref=selected,workspace_id=current.workspace_id,project_id=current.project_id or "",metadata={"nested":{"raw_graph":{}}},byte_size=1)
    with pytest.raises(CaseBundleUnsafeInput): CaseBundleService(unsafe).export(current,[ref],idempotency_key="case-unsafe-001")
    for metadata in (
        {"path":"C:/private/a.png"},
        {"api_token":"secret"},
        {"callback_url":"https://untrusted.example/import"},
    ):
        def bad(_scope, selected, metadata=metadata): return CaseSource(source_ref=selected,workspace_id=current.workspace_id,project_id=current.project_id or "",metadata=metadata,byte_size=1)
        with pytest.raises(CaseBundleUnsafeInput): CaseBundleService(bad).export(current,[ref],idempotency_key="case-unsafe-002")
    bundle=service.export(current,[ref],idempotency_key="case-digest-001")
    tampered=bundle.model_copy(update={"canonical_digest":"f"*64})
    with pytest.raises(ValueError): service.preview_import(current,tampered)


def test_case_scope_remap_is_explicit_and_prefix_typed():
    source_scope=scope(); target=scope(); bundle=CaseBundleService(resolver).export(source_scope,[source()],idempotency_key="case-remap-001")
    importer=CaseBundleService(resolver)
    with pytest.raises(ScopeViolation): importer.preview_import(target,bundle)
    remap=ScopeRemap(source_workspace_id=source_scope.workspace_id,source_project_id=source_scope.project_id or "",source_principal_id=source_scope.principal_id,target_workspace_id=target.workspace_id,target_project_id=target.project_id or "",target_principal_id=target.principal_id,id_map={})
    preview=importer.preview_import(target,bundle,remap=remap)
    assert preview.target_workspace_id==target.workspace_id
    bad=preview.model_dump(mode="json"); bad["preview_id"]="hpr_wrongprefix00"
    assert not validator("case-import-preview.schema.json").is_valid(bad)


def test_case_scope_remap_preserves_source_type_and_rejects_unknown_sources():
    source_scope = scope()
    target = scope()
    selected = source()
    bundle = CaseBundleService(resolver).export(
        source_scope, [selected], idempotency_key="case-remap-negative-001"
    )
    base = {
        "source_workspace_id": source_scope.workspace_id,
        "source_project_id": source_scope.project_id or "",
        "source_principal_id": source_scope.principal_id,
        "target_workspace_id": target.workspace_id,
        "target_project_id": target.project_id or "",
        "target_principal_id": target.principal_id,
    }
    with pytest.raises(CaseBundleUnsafeInput):
        CaseBundleService(resolver).preview_import(
            target,
            bundle,
            remap=ScopeRemap(**base, id_map={selected.source_ref_version_id: opaque_id("outv")}),
        )
    with pytest.raises(CaseBundleUnsafeInput):
        CaseBundleService(resolver).preview_import(
            target,
            bundle,
            remap=ScopeRemap(**base, id_map={opaque_id("ast"): opaque_id("ast")}),
        )


def test_case_cas_bytes_are_binary_safe_and_wire_encoded_as_base64():
    current = scope()
    raw = b"\xff\x00\x80"
    ref = source(raw)

    def binary_resolver(_scope, selected):
        return CaseSource(
            source_ref=selected,
            workspace_id=current.workspace_id,
            project_id=current.project_id or "",
            metadata={"kind": "image"},
            byte_size=len(raw),
        )

    service = CaseBundleService(binary_resolver, cas_reader=lambda *_: raw)
    bundle = service.export(
        current,
        [ref],
        policy=BundlePolicy.CAS_BYTES,
        idempotency_key="case-binary-export-001",
    )
    validator("case-bundle.schema.json").validate(bundle.model_dump(mode="json"))
    preview = service.preview_import(current, bundle)
    document = preview_wire(preview)
    validator("case-import-preview.schema.json").validate(document)
    assert base64.b64decode(document["entries"][0]["content_base64"], validate=True) == raw


def test_case_canonical_routes_preserve_full_preview_over_real_testclient_transport():
    from apps.api.main import create_app
    current = scope()
    app = create_app(scope=current, case_service=CaseBundleService(resolver))
    selected = source()
    export_request = {
        "workspace_id": current.workspace_id,
        "project_id": current.project_id,
        "principal_id": current.principal_id,
        "source_refs": [selected.model_dump(mode="json")],
        "policy": "metadata_only",
        "idempotency_key": "case-http-export-001",
        "expires_at": None,
    }
    with TestClient(app) as client:
        exported = client.post("/api/v1/cases/export", json=export_request)
        assert exported.status_code == 201, exported.text
        bundle = exported.json()
        validator("case-bundle.schema.json").validate(bundle)

        preview_response = client.post(
            "/api/v1/cases/import/preview",
            json={
                "workspace_id": current.workspace_id,
                "project_id": current.project_id,
                "principal_id": current.principal_id,
                "bundle": bundle,
                "remap": None,
            },
        )
        assert preview_response.status_code == 200, preview_response.text
        preview = preview_response.json()
        validator("case-import-preview.schema.json").validate(preview)

        receipt_response = client.post(
            f"/api/v1/cases/import/previews/{preview['preview_id']}/confirm",
            json={"preview": preview, "confirmed": True, "idempotency_key": "case-http-import-001"},
        )
        assert receipt_response.status_code == 201, receipt_response.text
        receipt = receipt_response.json()
        validator("case-receipt.schema.json").validate(receipt)
        assert client.get(f"/api/v1/cases/receipts/{receipt['receipt_id']}").json() == receipt


def test_case_import_entries_pin_target_scope_and_source_digest_and_reject_tamper():
    current = scope()
    raw = b"case"
    service = CaseBundleService(resolver, cas_reader=lambda *_: raw)
    bundle = service.export(current, [source(raw)], policy=BundlePolicy.CAS_BYTES, idempotency_key="case-entry-pin-001")
    preview = service.preview_import(current, bundle)
    entry = preview.entries[0]
    assert entry.target_workspace_id == current.workspace_id
    assert entry.target_project_id == current.project_id
    assert entry.source_ref.checksum == hashlib.sha256(raw).hexdigest()

    tampered_entry = entry.model_copy(update={"content": b"evil", "byte_size": 4})
    tampered = preview.model_copy(update={"entries": (tampered_entry,)})
    with pytest.raises((ValueError, CaseBundleUnsafeInput)):
        service.confirm_import(current, tampered, idempotency_key="case-entry-pin-confirm-001")

    # An operation digest is an integrity checksum, not an authorization MAC.
    # Recomputing it over attacker-controlled replacement bytes must still fail
    # because confirm is bound to the server-persisted preview snapshot.
    evil_ref = entry.source_ref.model_copy(update={"checksum": hashlib.sha256(b"evil").hexdigest()})
    self_consistent_entry = entry.model_copy(update={"source_ref": evil_ref, "content": b"evil", "byte_size": 4})
    self_consistent = preview.model_copy(update={"entries": (self_consistent_entry,)})
    self_consistent = self_consistent.model_copy(
        update={"operation_digest": _operation_digest_from_preview(self_consistent, current)}
    )
    with pytest.raises((ValueError, CaseBundleUnsafeInput)):
        service.confirm_import(current, self_consistent, idempotency_key="case-entry-pin-forged-001")


def test_case_rollback_http_requires_explicit_idempotency_key():
    from apps.api.main import create_app

    current = scope()
    service = CaseBundleService(resolver)
    bundle = service.export(current, [source()], idempotency_key="case-rollback-export-001")
    preview = service.preview_import(current, bundle)
    receipt = service.confirm_import(current, preview, idempotency_key="case-rollback-confirm-001")
    with TestClient(create_app(scope=current, case_service=service)) as client:
        response = client.post(
            f"/api/v1/cases/receipts/{receipt.receipt_id}/rollback",
            json={"receipt_id": receipt.receipt_id},
        )
        assert response.status_code == 422, response.text
