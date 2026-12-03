"""P-H3 Core の固定 recipe/dispatch/設定を実 contract と binder で照合。"""
from __future__ import annotations

import asyncio
import copy
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from apps.api.main import build_core_image_execution_binding
from apps.worker.runner import _is_ph3_image_request, StudioWorker
from generation_studio.comfy import ComfyCapabilities, ComfyAdapterError
from generation_studio.core import InMemoryCoreStore
from generation_studio.domain import DomainError
from generation_studio.ph3_image_profiles import (
    PH3_IMAGE_ENGINE_ID, PH3_IMAGE_FAMILY_ID, PH3_IMAGE_MODEL_ID,
    PH3_IMAGE_SELECTION_ID, PH3_IMAGE_WORKFLOW, PH3_IMAGE_ASSETS,
    PH3_IMAGE_REQUIRED_NODES, PH3_IMAGE_REQUIRED_INPUTS,
)
from generation_studio.ph3_image_workflows import (
    PH3_IMAGE_DEFINITION_ID, PH3_IMAGE_BINDINGS,
    ph3_image_workflow_definition, build_ph3_image_graph, bind_ph3_image_graph,
)
from generation_studio.workflow import WorkflowRegistry, definition_semantic_payload


def selection():
    return {
        "image_model_selection_id": PH3_IMAGE_SELECTION_ID,
        "engine_id": PH3_IMAGE_ENGINE_ID, "family_id": PH3_IMAGE_FAMILY_ID,
        "model_id": PH3_IMAGE_MODEL_ID, "executor_kind": "comfy",
        "provider_model_id": "p-h3-image/" + PH3_IMAGE_ASSETS["unet"][2].rsplit("/", 1)[-1],
        "workflow_binding": {"workflow": PH3_IMAGE_WORKFLOW},
        "settings": {"width": 2048, "height": 2048, "seed": 0, "prompt_upsampling_enabled": False},
    }


def workflow():
    record = WorkflowRegistry().register(ph3_image_workflow_definition(), definition_id=PH3_IMAGE_DEFINITION_ID)
    return {"definition_id": record.definition_id, "workflow_version_id": record.version_id,
            "definition_hash": record.definition_hash, "compiled_graph_hash": record.compiled_graph_hash,
            "compiled_graph": record.compiled_graph, "compiler_version": record.compiler_version,
            "studio_definition": definition_semantic_payload(record.definition),
            "immutable": True, "active": True, "verification": "verified"}


def core_request(binding=None, profile_version=None, profile_binding=None, **plan_changes):
    binding = binding or build_core_image_execution_binding(selection(), workflow())
    plan = SimpleNamespace(image_execution_binding=binding, compose_id="cmp_synthetic123",
        plan_checksum="a" * 64, render_profile_id="rpf_synthetic123", execution_binding_checksum=binding.binding_checksum,
        identity_version_checksum="b" * 64, strategy_profile_id=None, strategy_profile_checksum=None,
        pattern_version_checksums={"pat_synthetic123": "c" * 64}, identity_version_id="idv_synthetic123",
        prompt="synthetic red cube", negative_prompt="")
    for key, value in plan_changes.items():
        setattr(plan, key, value)
    profile = SimpleNamespace(image_execution_binding=profile_binding or binding, workflow_version_id=profile_version or binding.workflow_version_id)
    return InMemoryCoreStore._core_image_run_request(plan, profile, "pat_synthetic123", 37)


def capabilities():
    enums = {}
    for node, field, path, _, _ in PH3_IMAGE_ASSETS.values():
        enums.setdefault(node, {}).setdefault(field, []).append("p-h3-image/" + path.rsplit("/", 1)[-1])
    enums["CLIPLoader"]["type"] = ("minimax",)
    return ComfyCapabilities(server_version="synthetic", object_info_hash="f" * 64, available=True, node_classes=tuple(PH3_IMAGE_REQUIRED_NODES),
        node_inputs={key: tuple(value) for key, value in PH3_IMAGE_REQUIRED_INPUTS.items()}, node_input_enums=enums)


def test_core_binding_keeps_verified_recipe_and_semantic_selection():
    selected, record = selection(), workflow()
    binding = build_core_image_execution_binding(selected, record)
    assert binding.workflow_definition_id == PH3_IMAGE_DEFINITION_ID
    assert binding.workflow_version_id == record["workflow_version_id"]
    assert binding.image_selection.settings == selected["settings"]
    assert binding.model_checksum is None  # 未観測の実weight hashを捏造しない。


@pytest.mark.parametrize("key,value", [
    ("workflow_definition_id", "wfd_conflicting123"), ("definition_id", ""), ("studio_definition", {}), ("compiled_graph", {"1": {"class_type": "SaveImage", "inputs": {}}}),
    ("definition_hash", "a" * 64), ("compiled_graph_hash", "b" * 64),
    ("workflow_definition_hash", "c" * 64), ("workflow_hash", "d" * 64),
    ("immutable", False), ("active", False), ("verification", "unverified"),
])
def test_core_binding_rejects_foreign_unverified_or_conflicting_pins(key, value):
    record = workflow()
    record[key] = value
    with pytest.raises(HTTPException):
        build_core_image_execution_binding(selection(), record)


@pytest.mark.parametrize("key,value", [
    ("model_id", "imd_foreign123"), ("workflow_binding", {"workflow": "builtin_anima"}),
    ("model_checksum", "e" * 64), ("settings", {"steps": 4}),
])
def test_core_binding_rejects_selection_and_recipe_forgery(key, value):
    selected = selection()
    selected[key] = value
    with pytest.raises(HTTPException):
        build_core_image_execution_binding(selected, workflow())


def test_core_request_reaches_ph3_binder_without_losing_seed_prompt_or_pins():
    request = core_request()
    assert request["workflow_key"] == PH3_IMAGE_WORKFLOW
    assert _is_ph3_image_request(request, build_ph3_image_graph())
    assert request["generation_settings"]["seed"] == 37
    assert request["generation_settings"]["positive_prompt"] == "synthetic red cube"
    assert request["image_selection"]["settings"]["prompt_upsampling_enabled"] is False
    selected = {**request["image_selection"], "provider_model_id": request["provider_model_id"]}
    graph = bind_ph3_image_graph(build_ph3_image_graph(), selection=selected,
        settings=request["generation_settings"], capabilities=capabilities(), runtime_bindings=PH3_IMAGE_BINDINGS)
    assert graph["6"]["inputs"]["noise_seed"] == 37
    assert graph["13"]["inputs"]["value"] == "synthetic red cube"
    assert graph["14"]["inputs"]["switch"] is False
    assert graph["4"]["inputs"]["width"] == 2048
    assert request["workflow_hash"] == request["compiled_graph_hash"]


def test_core_preserves_auto_mosaic_outside_fixed_recipe():
    selected = selection()
    selected["settings"]["auto_mosaic_enabled"] = False
    request = core_request(build_core_image_execution_binding(selected, workflow()))
    assert request["auto_mosaic_enabled"] is False
    assert "auto_mosaic_enabled" not in request["generation_settings"]
    assert request["image_selection"]["settings"]["auto_mosaic_enabled"] is False


@pytest.mark.parametrize("field,value", [("compiled_graph_hash", "a" * 64), ("workflow_definition_id", "wfd_foreign123")])
def test_restored_core_binding_cannot_bypass_recipe(field, value):
    binding = build_core_image_execution_binding(selection(), workflow()).model_copy(update={field: value})
    with pytest.raises(DomainError):
        core_request(binding, profile_binding=build_core_image_execution_binding(selection(), workflow()))


def test_core_rejects_unsupported_negative_prompt_before_enqueue():
    with pytest.raises(DomainError):
        core_request(negative_prompt="unsupported negative")


@pytest.mark.parametrize("key", [None, "builtin_anima"])
def test_worker_ph3_identity_with_missing_or_foreign_key_never_falls_back(key):
    request = core_request()
    if key is None:
        request.pop("workflow_key")
    else:
        request["workflow_key"] = key
    with pytest.raises(ComfyAdapterError):
        _is_ph3_image_request(request)


def test_worker_ph3_claim_with_foreign_identity_and_foreign_graph_is_rejected():
    request = core_request()
    with pytest.raises(ComfyAdapterError):
        _is_ph3_image_request(request, {"1": {"class_type": "SaveImage", "inputs": {}}})
    request["image_selection"]["model_id"] = "imd_foreign123"
    with pytest.raises(ComfyAdapterError):
        _is_ph3_image_request(request)


def test_non_ph3_worker_dispatch_remains_unchanged():
    assert _is_ph3_image_request({"workflow_key": "builtin_sdxl", "image_selection": {"model_id": "imd_foreign123"}}) is False


def test_core_restored_version_cannot_drift_from_profile():
    with pytest.raises(DomainError):
        core_request(profile_version="wfv_foreign123")


def test_core_keeps_historical_prompt_claim_out_of_generation():
    selected = selection()
    selected["settings"]["positive_prompt"] = "stale nested prompt"
    request = core_request(build_core_image_execution_binding(selected, workflow()))
    assert request["generation_settings"]["positive_prompt"] == "synthetic red cube"


@pytest.mark.asyncio
async def test_real_scoped_registry_create_verify_core_binding_accepts_opaque_definition():
    # Actual durable-shaped registry path; no patched verified flags or fixed builtin ID.
    import importlib.util
    from pathlib import Path
    from generation_studio.workflow import InMemoryWorkflowRegistry
    from generation_studio.domain import ScopeContext, MembershipRole
    source = Path.cwd() / "tests/backend/test_ph3_image_verification.py"
    spec = importlib.util.spec_from_file_location("ph3_real_verification_fixture", source)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    item, evidence, history, graph, cap, adapter = helper.make_case(2)
    scope = ScopeContext(principal_id="prn_ph3test01", session_id="ses_ph3test01",
        workspace_id="wsp_ph3test01", project_id="prj_ph3test01", role=MembershipRole.OWNER)
    registry = InMemoryWorkflowRegistry()
    registered = await registry.create_definition(scope, item["studio_definition"], idempotency_key="core-ph3-create")
    assert registered["workflow_definition_id"] != PH3_IMAGE_DEFINITION_ID
    await registry.verify(scope, registered["workflow_version_id"], evidence, adapter=adapter, idempotency_key="core-ph3-verify")
    record = await registry.get_version(scope, registered["workflow_version_id"])
    binding = build_core_image_execution_binding(selection(), record)
    assert binding.workflow_definition_id == registered["workflow_definition_id"]
    request = core_request(binding)
    assert request["workflow_definition_id"] == registered["workflow_definition_id"]
    assert request["workflow_key"] == PH3_IMAGE_WORKFLOW
    assert _is_ph3_image_request(request, record["compiled_graph"])
    with pytest.raises(HTTPException):
        build_core_image_execution_binding(selection(), {**record, "definition_id": "wfd_conflicting123"})


def test_core_rejects_profile_compiler_drift():
    binding = build_core_image_execution_binding(selection(), workflow())
    profile_binding = binding.model_copy(update={"compiler_version": "foreign-compiler/99"})
    with pytest.raises(DomainError):
        core_request(binding, profile_binding=profile_binding)


@pytest.mark.parametrize('field',['workflow_definition_hash','compiled_graph_hash'])
def test_core_rejects_profile_hash_drift_even_when_ids_and_compiler_match(field):
    binding=build_core_image_execution_binding(selection(),workflow())
    profile_binding=binding.model_copy(update={field:'e'*64})
    with pytest.raises(DomainError):
        core_request(binding,profile_binding=profile_binding)
