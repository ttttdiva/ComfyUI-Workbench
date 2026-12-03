"""P-H3初回proofの純粋契約。実DB・モデル・Comfyに接続しない。"""
from copy import deepcopy
import hashlib

import pytest

from generation_studio.ph3_image_bootstrap_contract import (
    build_server_request, require_candidate, require_live_readiness,
)
from generation_studio.ph3_image_workflows import (
    build_ph3_image_graph, ph3_image_workflow_definition,
)
from generation_studio.workflow import canonical_json, definition_semantic_payload


def candidate():
    semantic = definition_semantic_payload(ph3_image_workflow_definition())
    graph = build_ph3_image_graph()
    digest = lambda value: hashlib.sha256(canonical_json(value).encode()).hexdigest()
    return {
        "workspace_id": "wsp_contracttest", "project_id": "prj_contracttest",
        "workflow_definition_id": "wfd_serveropaque", "workflow_version_id": "wfv_serveropaque",
        "compiler_version": "studio-compiler/1", "immutable": True, "active": False,
        "verification": "unverified", "studio_definition": semantic, "compiled_graph": graph,
        "definition_hash": digest(semantic), "compiled_graph_hash": digest(graph),
    }


def require(record):
    require_candidate(record, workspace_id="wsp_contracttest", project_id="prj_contracttest",
                      version_id="wfv_serveropaque")


def test_scoped_opaque_server_candidate_is_accepted():
    require(candidate())


@pytest.mark.parametrize(("key", "value"), [
    ("workspace_id", "wsp_other"), ("project_id", "prj_other"),
    ("workflow_version_id", "wfv_other"), ("immutable", 1),
    ("active", 0), ("active", True), ("verification", "verified"),
    ("definition_hash", "a" * 64), ("compiled_graph_hash", "b" * 64),
])
def test_candidate_rejects_scope_state_and_hash_mutation(key, value):
    record = candidate()
    record[key] = value
    with pytest.raises(ValueError):
        require(record)


def test_candidate_rejects_graph_change_even_if_claimed_hash_is_unchanged():
    record = candidate()
    record["compiled_graph"] = deepcopy(record["compiled_graph"])
    first = next(iter(record["compiled_graph"]))
    record["compiled_graph"][first]["class_type"] = "UntrustedReplacement"
    with pytest.raises(ValueError):
        require(record)


@pytest.mark.parametrize("source", ["live_comfy_probe", "server_injected"])
def test_trusted_live_root_receipt(source):
    require_live_readiness({"ready": True, "runtime_roots_attested": True, "root_source": source})


@pytest.mark.parametrize("receipt", [
    None, {}, {"ready": True},
    {"ready": 1, "runtime_roots_attested": True, "root_source": "server_injected"},
    {"ready": True, "runtime_roots_attested": 1, "root_source": "server_injected"},
    {"ready": True, "runtime_roots_attested": True, "root_source": "client"},
])
def test_missing_or_untrusted_readiness_fails_closed(receipt):
    with pytest.raises(ValueError):
        require_live_readiness(receipt)


def test_request_is_server_owned_and_returned_settings_are_independent():
    record = candidate()
    original = deepcopy(record)
    request = build_server_request(record, proof_id="h3proof_contract123", run_key="proof-contract01")
    assert record == original
    assert request["workflow_definition_id"] == "wfd_serveropaque"
    assert request["workflow_version_id"] == "wfv_serveropaque"
    assert request["compiled_graph_hash"] == record["compiled_graph_hash"]
    assert request["input_asset_ids"] == [] and request["attachment_roles"] == {}
    assert request["purpose"] == "image_generation" and request["output_kind"] == "image"
    assert request["generation_settings"]["prompt_upsampling_enabled"] is False
    request["generation_settings"]["seed"] = 99
    assert request["image_selection"]["settings"]["seed"] == 730501
    fresh = build_server_request(record, proof_id="h3proof_contract123", run_key="proof-contract01")
    assert fresh["generation_settings"]["seed"] == 730501


@pytest.mark.parametrize(("proof", "key"), [
    ("wrong_contract123", "proof-contract01"), ("h3proof_short", "proof-contract01"),
    ("h3proof_contract123", "short"),
    ("h3proof_contract123", "../unsafe-key"), (None, "proof-contract01"),
])
def test_invalid_reservation_identity_is_rejected(proof, key):
    with pytest.raises(ValueError):
        build_server_request(candidate(), proof_id=proof, run_key=key)
