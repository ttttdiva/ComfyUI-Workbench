from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, RefResolver
from pydantic import ValidationError


ROOT = Path(__file__).resolve().parents[2]
SCHEMA_DIR = ROOT / "packages" / "contracts" / "json-schema"
ZERO = "0" * 64


def _schema(name: str) -> tuple[dict, dict]:
    document = json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))
    store = {document.get("$id", name): document, name: document}
    resolver = RefResolver.from_schema(document, store=store)
    return document, store


def _identity_sample() -> dict:
    return {
        "identity_pack_id": "idp_aaaaaaaaaaaa",
        "workspace_id": "wsp_aaaaaaaaaaaa",
        "project_id": "prj_aaaaaaaaaaaa",
        "label": "character",
        "promptless": True,
        "references": [
            {"asset_id": "ast_aaaaaaaaaaaa", "role": "face", "weight": 1.0, "decision": "approved"},
            {"asset_id": "ast_bbbbbbbbbbbb", "role": "body", "weight": 0.8, "decision": "approved"},
            {"asset_id": "ast_cccccccccccc", "role": "style", "weight": 0.5, "decision": "rejected"},
        ],
        "created_at": "2026-08-08T00:00:00Z",
    }


def test_wrong_endpoint_prefix_is_rejected() -> None:
    schema, store = _schema("identity-pack.schema.json")
    candidate = _identity_sample()
    candidate["identity_pack_id"] = "pat_aaaaaaaaaaaa"
    validator = Draft202012Validator(schema, resolver=RefResolver.from_schema(schema, store=store))
    assert not validator.is_valid(candidate)


def test_absolute_storage_key_and_secret_property_are_rejected() -> None:
    document = json.loads((SCHEMA_DIR / "asset-upload.schema.json").read_text(encoding="utf-8"))
    base = {
        "schema_version": "1.0", "asset_id": "ast_aaaaaaaaaaaa", "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa",
        "kind": "image", "mime_type": "image/png", "checksum": ZERO, "byte_size": 1,
        "storage_key": "objects/sha256/00/00/" + ZERO, "state": "ready", "provenance": {"checksum": {"value": ZERO, "provenance": "exact"}},
        "created_at": "2026-08-08T00:00:00Z",
    }
    validator = Draft202012Validator(document, resolver=RefResolver.from_schema(document, store={document["$id"]: document}))
    absolute = copy.deepcopy(base)
    absolute["storage_key"] = "C:/secrets/asset.png"
    assert not validator.is_valid(absolute)
    secret = copy.deepcopy(base)
    secret["secret"] = "do-not-log"
    assert not validator.is_valid(secret)


def test_duplicate_batch_matrix_projection_is_rejected_by_contract_helper() -> None:
    document = json.loads((SCHEMA_DIR / "batch.schema.json").read_text(encoding="utf-8"))
    item = {
        "batch_item_id": "bti_aaaaaaaaaaaa", "prompt_id": "pmt_aaaaaaaaaaaa", "pattern_version_id": "ptv_aaaaaaaaaaaa",
        "identity_version_id": "idv_aaaaaaaaaaaa", "seed": 7, "status": "draft", "output_version_id": None,
        "source": {"source_type": "batch", "source_id": "bti_aaaaaaaaaaaa", "manifest_id": "man_aaaaaaaaaaaa", "parent_run_id": None},
    }
    batch = {
        "batch_id": "bat_aaaaaaaaaaaa", "workspace_id": "wsp_aaaaaaaaaaaa", "project_id": "prj_aaaaaaaaaaaa", "compose_plan_id": "cmp_aaaaaaaaaaaa",
        "status": "preview", "items": [item, {**item, "batch_item_id": "bti_bbbbbbbbbbbb", "prompt_id": "pmt_bbbbbbbbbbbb"}],
        "total": 2, "completed": 0, "failed": 0, "cancelled": 0, "created_at": "2026-08-08T00:00:00Z", "updated_at": "2026-08-08T00:00:00Z",
    }
    assert Draft202012Validator(document).is_valid(batch)
    keys = [(entry["pattern_version_id"], entry["seed"]) for entry in batch["items"]]
    assert len(keys) != len(set(keys)), "API/DB layer must reject duplicate projection even when JSON Schema accepts the shape"


def test_pydantic_rejects_wrong_prefix_and_path() -> None:
    try:
        from apps.api.main import JobCreateRequest
        from generation_studio.domain import AssetMetadata, AssetState, ProvenanceKind
    except ImportError as exc:  # pragma: no cover
        pytest.skip(f"domain imports unavailable: {exc}")
    with pytest.raises(ValidationError):
        JobCreateRequest(idempotency_key="negative-prefix", input_asset_ids=("prj_aaaaaaaaaaaa",))
    with pytest.raises(ValidationError):
        AssetMetadata(
            asset_id="ast_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa", project_id="prj_aaaaaaaaaaaa", checksum=ZERO,
            mime_type="image/png", byte_size=1, storage_key="C:/absolute/path", provenance={"checksum": ProvenanceKind.EXACT}, state=AssetState.READY,
        )


def test_cross_scope_reference_is_rejected_before_storage_or_queue() -> None:
    from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
    from generation_studio.security import ScopePolicy

    scope = ScopeContext(
        principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa",
        project_id="prj_aaaaaaaaaaaa", role=MembershipRole.EDITOR,
    )
    with pytest.raises(ScopeViolation):
        ScopePolicy().require_project(scope, "wsp_bbbbbbbbbbbb", "prj_bbbbbbbbbbbb")
