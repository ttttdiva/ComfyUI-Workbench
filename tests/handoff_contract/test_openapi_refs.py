from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from packages.contracts.validate import _check_resolvable_refs, _yaml_safe_load_unique

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "packages" / "contracts"


def _documents():
    by_name = {}
    by_id = {}
    for path in (CONTRACTS / "json-schema").glob("*.schema.json"):
        document = json.loads(path.read_text(encoding="utf-8"))
        by_name[path.name] = document
        if identifier := document.get("$id"):
            by_id[identifier] = document
    return by_name, by_id


def test_openapi_refs_resolve_offline_and_reject_wrong_component_topology():
    openapi = yaml.safe_load((CONTRACTS / "openapi.yaml").read_text(encoding="utf-8"))
    by_name, by_id = _documents()

    assert _check_resolvable_refs(openapi, "openapi.yaml", by_name, by_id) == []

    broken = copy.deepcopy(openapi)
    schema = broken["components"]["schemas"].pop("HandoffReceiptId")
    broken["components"]["responses"]["HandoffReceiptId"] = schema
    failures = _check_resolvable_refs(broken, "openapi.yaml", by_name, by_id)

    assert failures
    assert any("#/components/schemas/HandoffReceiptId" in failure for failure in failures)


def test_h3_initial_workflow_proof_openapi_is_strict_and_project_admin_only():
    openapi = _yaml_safe_load_unique((CONTRACTS / "openapi.yaml").read_text(encoding="utf-8"))
    path = "/api/v1/h3-productions/{production_id}/initial-workflow-proof"
    operation = openapi["paths"][path]["post"]
    schema = openapi["components"]["schemas"]["H3InitialWorkflowProofRequest"]

    assert operation["operationId"] == "submitH3InitialWorkflowProof"
    assert operation["x-required-project-role"] == ["owner", "admin"]
    assert operation["requestBody"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/H3InitialWorkflowProofRequest"
    }
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {
        "expected_revision", "scene_id", "workflow_version_id",
        "expected_compiled_graph_hash", "idempotency_key",
    }
    assert _check_resolvable_refs(openapi, "openapi.yaml", *_documents()) == []


def test_openapi_yaml_duplicate_mapping_keys_fail_closed() -> None:
    with pytest.raises(yaml.constructor.ConstructorError, match="duplicate key"):
        _yaml_safe_load_unique("paths:\n  /api/v1/example:\n    post: {}\n    post: {}\n")


def test_workflow_registry_openapi_operations_are_on_canonical_paths() -> None:
    openapi = _yaml_safe_load_unique((CONTRACTS / "openapi.yaml").read_text(encoding="utf-8"))
    paths = openapi["paths"]
    assert paths["/api/v1/render-profiles"]["post"]["operationId"] == "createRenderProfile"
    assert paths["/api/v1/workflow-versions/{workflow_version_id}/verify"]["post"]["operationId"] == "verifyWorkflowVersion"
    verify = openapi["components"]["schemas"]["WorkflowVerifyRequest"]
    assert verify["properties"]["prompt_id"]["$ref"] == "#/components/schemas/ComfyPromptId"
