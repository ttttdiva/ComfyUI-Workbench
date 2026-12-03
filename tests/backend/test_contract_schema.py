from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

import pytest

from packages.contracts.validate import PREFIX_PATTERNS, _check_prefix_schema, validate_structured_command_semantics

jsonschema = pytest.importorskip("jsonschema")


def _command_sample() -> dict[str, object]:
    zero = "0" * 64
    return {
        "schema_version": "1.0",
        "command_id": "cmd_" + "a" * 12,
        "workspace_id": "wsp_" + "b" * 12,
        "project_id": "prj_" + "c" * 12,
        "principal_id": "prn_" + "d" * 12,
        "command_type": "generate",
        "source_refs": [{"source_type": "asset", "source_ref_version_id": "ast_" + "e" * 12, "checksum": zero}],
        "constraints": {},
        "idempotency_key": "schema-boundary-1",
        "return_mode": "json",
        "input_checksum": zero,
        "status": "draft",
        "receipt_id": None,
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("source_refs", []),
        (
            "source_refs",
            [
                {"source_type": "asset", "source_ref_version_id": f"ast_{index:012d}", "checksum": "0" * 64}
                for index in range(65)
            ],
        ),
        ("constraints", {"keep": [""]}),
        ("constraints", {"weights": {"": 0.5}}),
        ("constraints", {"keep": ["../escape"]}),
        ("constraints", {"weights": {"C:/secret": 0.5}}),
        ("source_refs", [{"source_type": "asset", "source_ref_version_id": "ast_" + "e" * 12, "checksum": "0" * 64, "role": ""}]),
        ("source_refs", [{"source_type": "asset", "source_ref_version_id": "ast_" + "e" * 12, "checksum": "0" * 64, "role": "../escape"}]),
        ("source_refs", [{"source_type": "asset", "source_ref_version_id": "ast_" + "e" * 12, "checksum": "0" * 64, "role": "C:/secret"}]),
        ("source_refs", [{"source_type": "asset", "source_ref_version_id": "ast_" + "e" * 12, "checksum": "0" * 64, "role": "\x00"}]),
    ],
)
def test_structured_command_json_schema_rejects_constraint_boundary_values(field: str, value: object) -> None:
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "packages/contracts/json-schema/structured-command.schema.json").read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    candidate = deepcopy(_command_sample())
    candidate[field] = value
    assert not validator.is_valid(candidate), field


def test_structured_command_projection_duplicate_uses_custom_semantic_validator() -> None:
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / "packages/contracts/json-schema/structured-command.schema.json").read_text(encoding="utf-8"))
    assert schema["properties"]["source_refs"]["x-unique-by"] == ["source_type", "source_ref_version_id"]
    candidate = _command_sample()
    first = candidate["source_refs"][0]
    candidate["source_refs"] = [first, {**first, "checksum": "f" * 64}]
    assert jsonschema.Draft202012Validator(schema).is_valid(candidate)
    errors = validate_structured_command_semantics(candidate, schema)
    assert any("checksum conflict" in error for error in errors)


def test_canvas_agent_openapi_schemas_keep_durable_ids_typed() -> None:
    root = Path(__file__).resolve().parents[2]
    yaml = pytest.importorskip("yaml")
    document = yaml.safe_load((root / "packages/contracts/openapi.yaml").read_text(encoding="utf-8"))
    schemas = document["components"]["schemas"]

    assert schemas["CanvasAgentPlanId"]["pattern"] == r"^cap_[A-Za-z0-9_-]{8,160}$"
    assert schemas["CanvasAgentProposalId"]["pattern"] == r"^aps_[A-Za-z0-9_-]{8,160}$"
    job = schemas["CanvasAgentJob"]
    assert {"job_id", "canvas_id", "prompt_job_id", "plan_id", "proposal_id", "session_id", "prompt_revision_id", "plan"} <= set(job["required"])
    assert job["properties"]["job_id"] == {"$ref": "#/components/schemas/PromptGenerationJobId"}
    assert job["properties"]["prompt_job_id"] == {"$ref": "#/components/schemas/PromptGenerationJobId"}
    assert job["properties"]["plan"]["$ref"] == "#/components/schemas/CanvasAgentPlan"
    proposal = schemas["CanvasAgentProposal"]
    assert proposal["properties"]["proposal_id"] == {"$ref": "#/components/schemas/CanvasAgentProposalId"}
    assert proposal["properties"]["artifact_id"] == {"$ref": "#/components/schemas/CanvasId"}
    assert proposal["properties"]["plan"] == {"$ref": "#/components/schemas/CanvasAgentPlan"}

    action = schemas["CanvasActionRequest"]
    assert "expected_revision_id" in action["properties"]
    assert action["properties"]["expected_revision_id"]["pattern"] == r"^cvr_[A-Za-z0-9_-]{8,160}$"
    duplicate = schemas["CanvasDuplicateRequest"]
    assert set(duplicate["required"]) == {
        "expected_revision_id",
        "expected_revision_checksum",
        "expected_layout_revision",
        "title",
        "idempotency_key",
    }
    assert duplicate["properties"]["expected_revision_id"] == {"$ref": "#/components/schemas/CanvasRevisionId"}
    assert duplicate["properties"]["expected_layout_revision"]["minimum"] == 1
    assert set(schemas["CanvasAgentAction"]["properties"]["action_type"]["enum"]) == {
        "add_node",
        "update_node",
        "remove_node",
        "connect_nodes",
        "disconnect_nodes",
        "group_nodes",
        "ungroup_nodes",
        "reorder_group",
        "bind_existing_output",
        "adopt_output",
        "submit_review",
        "request_revision",
    }


def test_openapi_prefix_validator_allows_canvas_agent_prompt_job_id_only() -> None:
    document = {
        "components": {
            "schemas": {
                "CanvasAgentJob": {
                    "type": "object",
                    "properties": {
                        "job_id": {"$ref": "#/components/schemas/PromptGenerationJobId"},
                    },
                },
                "LegacyRunEnvelope": {
                    "type": "object",
                    "properties": {
                        "job_id": {"$ref": "#/components/schemas/RunId"},
                    },
                },
            },
        },
    }
    assert _check_prefix_schema(document, "openapi.yaml") == []


def test_image_model_selection_contract_accepts_only_catalog_selection_ids() -> None:
    pattern = re.compile(PREFIX_PATTERNS["image_model_selection_id"])
    assert pattern.fullmatch("ims_" + "a" * 12)
    assert not pattern.fullmatch("imd_" + "a" * 12)
    assert not pattern.fullmatch("ien_" + "a" * 12)


def test_runtime_canvas_create_action_and_apply_responses_validate_against_openapi() -> None:
    """Validate real FastAPI payloads, not only checked-in schema references."""

    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[2]
    document = yaml.safe_load((root / "packages/contracts/openapi.yaml").read_text(encoding="utf-8"))
    resolver = jsonschema.RefResolver.from_schema(document)
    schemas = document["components"]["schemas"]

    from fastapi.testclient import TestClient

    from apps.api.main import create_app
    from generation_studio.domain import MembershipRole, ScopeContext, opaque_id

    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    with TestClient(create_app(scope=scope)) as client:
        created = client.post("/api/v1/canvases", json={"title": "Schema runtime"})
        assert created.status_code == 201
        create_validator = jsonschema.Draft202012Validator(schemas["CanvasHydration"], resolver=resolver)
        create_validator.validate(created.json())

        canvas = created.json()
        duplicate = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/duplicate",
            json={
                "expected_revision_id": canvas["current_revision_id"],
                "expected_revision_checksum": canvas["current_revision_checksum"],
                "expected_layout_revision": 1,
                "title": "Schema duplicate",
                "idempotency_key": "schema-duplicate-001",
            },
        )
        assert duplicate.status_code == 201
        create_validator.validate(duplicate.json())
        assert duplicate.json()["canvas_id"] != canvas["canvas_id"]

        action = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/actions",
            json={
                "action_type": "add_node",
                "expected_revision_id": canvas["current_revision_id"],
                "expected_revision_checksum": canvas["current_revision_checksum"],
                "idempotency_key": "schema-action-001",
                "payload": {"node": {"kind": "text", "title": "schema"}},
            },
        )
        assert action.status_code == 201
        jsonschema.Draft202012Validator(schemas["CanvasActionResult"], resolver=resolver).validate(action.json())

        agent = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/agent/jobs",
            json={"instruction": "schema plan", "idempotency_key": "schema-agent-001"},
        )
        assert agent.status_code == 202
        apply_response = client.post(
            f"/api/v1/canvases/{canvas['canvas_id']}/agent/plans/{agent.json()['plan_id']}/apply",
            json={},
        )
        assert apply_response.status_code == 202
        jsonschema.Draft202012Validator(schemas["CanvasAgentPlanApplyResponse"], resolver=resolver).validate(apply_response.json())
