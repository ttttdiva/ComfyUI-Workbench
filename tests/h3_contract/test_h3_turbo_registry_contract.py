"""Synthetic registry lineage tests; these do not attest live runtime readiness."""
from types import SimpleNamespace
from copy import deepcopy

import pytest

from generation_studio.comfy import comfy_unet_model_id
from generation_studio.h3_turbo import BASE_MODEL_FILENAME
from generation_studio.h3_turbo_registry import build_turbo_definition, validate_turbo_registry_contract
from generation_studio.workflow import WorkflowDefinitionInput, WorkflowRegistry, definition_semantic_payload
from tests.h3_contract.turbo_alias_fixture import h3_native_t2va_graph


def row(record, row_id):
    return SimpleNamespace(id=row_id, immutable=True, studio_definition_json=definition_semantic_payload(record.definition),
        compiled_graph_json=deepcopy(record.compiled_graph), compiled_graph_hash=record.compiled_graph_hash,
        definition_hash=record.definition_hash)


def contract(mode="T2VA"):
    registry = WorkflowRegistry()
    source = row(registry.register(WorkflowDefinitionInput(name="native", graph_template=h3_native_t2va_graph())), "wfv_source0001")
    definition = build_turbo_definition(source=source, source_render_profile_id="rpf_source0001", mode=mode)
    workflow = row(registry.register(definition), "wfv_turbo00001")
    source_profile = SimpleNamespace(id="vpr_source0001", enabled=True, verification="verified", workflow_version_id=source.id,
        render_profile_id="rpf_source0001", supported_binding_roles_json=[] if mode == "T2VA" else ["first_frame"],
        generation_model_ids_json=[comfy_unet_model_id(BASE_MODEL_FILENAME)])
    return dict(workflow=workflow, source=source, source_profile=source_profile, source_render_profile_id="rpf_source0001", selector_id="wsl_turbo00001",
        render_profile_id="rpf_turbo00001", profile_id="vpr_turbo00001", model_id=comfy_unet_model_id(BASE_MODEL_FILENAME),
        roles=[] if mode == "T2VA" else ["first_frame"])


@pytest.mark.parametrize("mode", ["T2VA", "I2VA"])
def test_certified_lineage_and_operator_definition(mode):
    args = contract(mode)
    result = validate_turbo_registry_contract(**args)
    assert result["h3_turbo"] is True
    assert result["h3_mode"] == mode
    assert result["turbo_registry"]["source_graph_hash"] == args["source"].compiled_graph_hash
    assert result["turbo_registry"]["roles"] == args["roles"]


@pytest.mark.parametrize("bad", ["source_graph", "turbo_graph", "turbo_binding", "source_id", "source_render", "model", "roles", "immutable", "source_profile_roles", "source_profile_model", "source_profile_verified"])
def test_lineage_mismatch_fails(bad):
    args = contract()
    if bad == "source_graph": args["source"].compiled_graph_json["1"]["inputs"]["unet_name"] = "other"
    if bad == "turbo_graph": args["workflow"].compiled_graph_json["1"]["inputs"]["unet_name"] = "other"
    if bad == "turbo_binding": args["workflow"].studio_definition_json["runtime_bindings"]["turbo_mode"] = "I2VA"
    if bad == "source_id": args["source"].id = "wfv_wrong00001"
    if bad == "source_render": args["source_render_profile_id"] = "rpf_wrong00001"
    if bad == "model": args["model_id"] = "gmd_wrong00001"
    if bad == "roles": args["roles"] = ["first_frame"]
    if bad == "immutable": args["workflow"].immutable = False
    if bad == "source_profile_roles": args["source_profile"].supported_binding_roles_json = ["first_frame"]
    if bad == "source_profile_model": args["source_profile"].generation_model_ids_json = ["gmd_wrong00001"]
    if bad == "source_profile_verified": args["source_profile"].verification = "unverified"
    with pytest.raises(ValueError): validate_turbo_registry_contract(**args)


def test_untrusted_flag_never_becomes_registry_evidence():
    args = contract()
    args["workflow"].studio_definition_json["runtime_bindings"] = {"h3_turbo": True}
    with pytest.raises(ValueError): validate_turbo_registry_contract(**args)


def test_plain_and_unknown_sources_cannot_be_certified_for_turbo():
    from tests.h3_contract.h3_graph_fixtures import h3_native_t2va_graph as standard_graph
    for name in ("minimax_h3_fl2va_pruned_int8_convrot.safetensors", "unknown.safetensors"):
        graph = standard_graph()
        graph["1"]["inputs"]["unet_name"] = name
        registry = WorkflowRegistry()
        source = row(registry.register(WorkflowDefinitionInput(name="native", graph_template=graph)), "wfv_source0001")
        with pytest.raises(ValueError):
            build_turbo_definition(source=source, source_render_profile_id="rpf_source0001", mode="T2VA")


def test_plain_model_id_rejected_for_alias_source():
    args = contract()
    args["model_id"] = comfy_unet_model_id("minimax_h3_fl2va_pruned_int8_convrot.safetensors")
    with pytest.raises(ValueError): validate_turbo_registry_contract(**args)
