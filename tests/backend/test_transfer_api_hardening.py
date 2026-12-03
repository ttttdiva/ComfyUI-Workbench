from __future__ import annotations

import base64
import hashlib

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from apps.api.main import (
    CaseBundleEntryWire,
    CaseScopeRemapWire,
    HandoffReturnWire,
    RetrievalFiltersWire,
    TRANSFER_MAX_BASE64_LENGTH,
    StoreUnavailable,
    create_app,
)
from generation_studio.domain import MembershipRole, ScopeContext, SourceRef, SourceRefType, StructuredCommand, opaque_id
from generation_studio.handoff import HandoffService


def scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def command(current: ScopeContext) -> StructuredCommand:
    raw = b"source"
    return StructuredCommand(
        command_id=opaque_id("cmd"),
        workspace_id=current.workspace_id,
        project_id=current.project_id,
        principal_id=current.principal_id,
        command_type="handoff",
        source_refs=(
            SourceRef(
                source_type=SourceRefType.ASSET,
                source_ref_version_id=opaque_id("ast"),
                checksum=hashlib.sha256(raw).hexdigest(),
                role="reference",
            ),
        ),
        idempotency_key="transfer-hardening-001",
        input_checksum=hashlib.sha256(b"command").hexdigest(),
    )


def test_transfer_wire_dto_rejects_unknown_fields_and_bounds_base64_before_decode() -> None:
    with pytest.raises(ValidationError):
        HandoffReturnWire(
            mime_type="image/png",
            content_base64="cmV0dXJuZWQ=",
            metadata={},
            idempotency_key="transfer-hardening-002",
            unexpected=True,
        )
    with pytest.raises(ValidationError):
        HandoffReturnWire(
            mime_type="image/png",
            content_base64="A" * (TRANSFER_MAX_BASE64_LENGTH + 1),
            metadata={},
            idempotency_key="transfer-hardening-003",
        )


def test_transfer_wire_dto_rejects_unsafe_mime_depth_and_retrieval_limits() -> None:
    with pytest.raises(ValidationError):
        HandoffReturnWire(
            mime_type="application/octet-stream",
            content_base64="cmV0dXJuZWQ=",
            metadata={},
            idempotency_key="transfer-hardening-004",
        )
    nested: object = "leaf"
    for _ in range(10):
        nested = {"nested": nested}
    with pytest.raises(ValidationError):
        HandoffReturnWire(
            mime_type="image/png",
            content_base64="cmV0dXJuZWQ=",
            metadata=nested,
            idempotency_key="transfer-hardening-005",
        )
    with pytest.raises(ValidationError):
        RetrievalFiltersWire(limit=201)


def test_handoff_http_boundary_uses_strict_request_and_response_models() -> None:
    current = scope()

    def resolver(_scope, _ref):
        return {
            "source_type": "asset",
            "source_ref_version_id": _ref.source_ref_version_id,
            "workspace_id": current.workspace_id,
            "project_id": current.project_id,
            "checksum": _ref.checksum,
            "mime_type": "image/png",
        }

    app = create_app(scope=current, handoff_service=HandoffService(resolver, lambda *_args, **_kwargs: {"asset_id": opaque_id("ast")}))
    with TestClient(app) as client:
        body = command(current).model_dump(mode="json")
        ok = client.post("/api/v1/handoffs/preview", json=body)
        assert ok.status_code == 200, ok.text
        assert ok.json()["preview_id"].startswith("hpr_")
        bad = client.post("/api/v1/handoffs/preview", json={**body, "untrusted": True})
        assert bad.status_code == 422


def test_handoff_return_fails_closed_when_durable_cas_is_unavailable() -> None:
    current = scope()

    def resolver(_scope, ref):
        return {
            "source_type": "asset",
            "source_ref_version_id": ref.source_ref_version_id,
            "workspace_id": current.workspace_id,
            "project_id": current.project_id,
            "checksum": ref.checksum,
            "mime_type": "image/png",
        }

    # This is the production fail-closed storage state reached when a DB URL
    # is configured without a durable CAS root.  The explicit fake scope keeps
    # the transport fixture self-contained while exercising the exact sink
    # that create_app wires for transfer returns.
    app = create_app(scope=current, storage=StoreUnavailable())
    service = app.state.studio.handoff_service
    service.source_resolver = resolver
    with TestClient(app) as client:
        preview_response = client.post("/api/v1/handoffs/preview", json=command(current).model_dump(mode="json"))
        assert preview_response.status_code == 200, preview_response.text
        preview = preview_response.json()
        receipt_response = client.post(
            f"/api/v1/handoffs/previews/{preview['preview_id']}/confirm",
            json={"preview": preview, "confirmed": True, "idempotency_key": preview["command"]["idempotency_key"]},
        )
        assert receipt_response.status_code == 201, receipt_response.text
        receipt = receipt_response.json()
        returned = client.post(
            f"/api/v1/handoffs/receipts/{receipt['receipt_id']}/return",
            json={
                "mime_type": "image/png",
                "content_base64": base64.b64encode(b"returned").decode("ascii"),
                "metadata": {"label": "returned image"},
                "idempotency_key": "transfer-hardening-cas-001",
            },
        )
        assert returned.status_code == 503, returned.text
        error = returned.json()["error"]
        assert error["code"] == "service_unavailable"
        assert error["message"] == "request rejected"
        assert error["retryable"] is True
        assert "CAS" not in returned.text and "path" not in returned.text.lower()
        assert service.imports == ()


def test_case_entry_wire_rejects_noncanonical_base64_without_decoding() -> None:
    with pytest.raises(ValidationError):
        CaseBundleEntryWire(
            entry_id="cbe_aaaaaaaaaaaa",
            source_ref={
                "source_type": "asset",
                "source_ref_version_id": "ast_aaaaaaaaaaaa",
                "checksum": "0" * 64,
                "role": None,
            },
            metadata={},
            byte_size=1,
            content_base64="not-base64",
        )


def test_case_scope_remap_requires_explicit_id_map() -> None:
    with pytest.raises(ValidationError):
        CaseScopeRemapWire(
            source_workspace_id="wsp_aaaaaaaa",
            source_project_id="prj_aaaaaaaa",
            source_principal_id="prn_aaaaaaaa",
            target_workspace_id="wsp_aaaaaaaa",
            target_project_id="prj_aaaaaaaa",
            target_principal_id="prn_aaaaaaaa",
        )
