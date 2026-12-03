"""P-H3 Registry 候補の CPU-only 契約検証。提案差分はメモリ内だけに適用。"""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
from pathlib import Path

import pytest
import generation_studio
import generation_studio.workflow as workflow
from generation_studio.comfy import ComfyCapabilities, _history_provider_graph_hash
from generation_studio.domain import DomainError, MembershipRole, ScopeContext

import generation_studio.ph3_image_verification as verifier
from generation_studio.ph3_image_profiles import (
    PH3_IMAGE_ASSETS, PH3_IMAGE_DEFAULTS, PH3_IMAGE_ENGINE_ID, PH3_IMAGE_FAMILY_ID,
    PH3_IMAGE_MODEL_ID, PH3_IMAGE_SELECTION_ID, PH3_IMAGE_REQUIRED_INPUTS, PH3_IMAGE_REQUIRED_NODES,
)
import generation_studio.ph3_image_workflows as ph3_workflows
from generation_studio.ph3_image_workflows import PH3_IMAGE_BINDINGS, bind_ph3_image_graph, ph3_image_workflow_definition


@pytest.fixture
def patched_runtime():
    # Exercise the actual integrated implementation, not an in-memory source patch.
    return None


def capabilities():
    enums = {}
    for node, field, path, _size, _sha in PH3_IMAGE_ASSETS.values():
        enums.setdefault(node, {}).setdefault(field, []).append("models/" + path.rsplit("/", 1)[-1])
    enums["CLIPLoader"]["type"] = ["minimax"]
    cap = ComfyCapabilities(server_version="test", object_info_hash="a" * 64,
        node_classes=tuple(PH3_IMAGE_REQUIRED_NODES), available=True,
        node_input_enums=enums, node_inputs={k: tuple(v) for k, v in PH3_IMAGE_REQUIRED_INPUTS.items()})
    selection = {"engine_id": PH3_IMAGE_ENGINE_ID, "family_id": PH3_IMAGE_FAMILY_ID,
                 "model_id": PH3_IMAGE_MODEL_ID, "image_model_selection_id": PH3_IMAGE_SELECTION_ID}
    graph = bind_ph3_image_graph(ph3_workflows.build_ph3_image_graph(), selection=selection,
        settings={}, capabilities=cap, runtime_bindings=PH3_IMAGE_BINDINGS,
        reference_image_names=[f"fixture/{i}.png" for i in range(8)],
        reference_asset_ids=[f"ast_fixture_{i:08d}" for i in range(8)])
    for node in graph.values():
        kind = node["class_type"]
        cap.node_inputs[kind] = tuple(set(cap.node_inputs.get(kind, ())) | set(node["inputs"]))
    return cap


def make_case(count=2):
    cap = capabilities()
    definition = ph3_image_workflow_definition()
    semantic = workflow.definition_semantic_payload(definition)
    template = ph3_workflows.build_ph3_image_graph()
    source_hash = hashlib.sha256(workflow.canonical_json(template).encode()).hexdigest()
    item = {"studio_definition": copy.deepcopy(semantic), "compiled_graph": copy.deepcopy(template),
            "compiled_graph_hash": source_hash,
            "definition_hash": hashlib.sha256(workflow.canonical_json(semantic).encode()).hexdigest()}
    selection = {"engine_id": PH3_IMAGE_ENGINE_ID, "family_id": PH3_IMAGE_FAMILY_ID,
                 "model_id": PH3_IMAGE_MODEL_ID, "image_model_selection_id": PH3_IMAGE_SELECTION_ID}
    names = [f"staged/reference_{i}.png" for i in range(count)]
    settings = {**PH3_IMAGE_DEFAULTS, "positive_prompt": "synthetic verification prompt",
                "width": 1536, "height": 1024, "seed": 42, "prompt_upsampling_enabled": False}
    bound = bind_ph3_image_graph(template, selection=selection, settings=settings, capabilities=cap,
        runtime_bindings=PH3_IMAGE_BINDINGS, reference_image_names=names,
        reference_asset_ids=[f"ast_fixture_{i:08d}" for i in range(count)])
    output = b"\x89PNG\r\n\x1a\nsynthetic output"
    ref = {"node_id": "12", "filename": "proof.png", "subfolder": "codex_validation", "type": "output"}
    history = {"prompt": [0, "ph3proof01", bound, {}, ["12"]],
        "status": {"completed": True, "status_str": "success"},
        "outputs": {"12": {"images": [{k: v for k, v in ref.items() if k != "node_id"}]}}}
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    evidence = {"prompt_id": "ph3proof01", "source_hash": source_hash, "compiled_graph_hash": source_hash,
                "output_reference": ref, "output_sha256": hashlib.sha256(output).hexdigest()}
    class Adapter:
        async def capabilities(self): return cap
        async def history(self, prompt_id): return history
        async def fetch_output(self, reference): return output
    return item, evidence, history, bound, cap, Adapter()


@pytest.mark.parametrize("count", [0, 1, 2, 8])
@pytest.mark.asyncio
async def test_actual_registry_verify(patched_runtime, count):
    item, evidence, history, bound, cap, adapter = make_case(count)
    scope = ScopeContext(principal_id="prn_ph3test01", session_id="ses_ph3test01",
        workspace_id="wsp_ph3test01", project_id="prj_ph3test01", role=MembershipRole.OWNER)
    registry = workflow.InMemoryWorkflowRegistry()
    registered = await registry.create_definition(scope, item["studio_definition"], idempotency_key="ph3-create-01")
    assert registered["compiled_graph_hash"] == item["compiled_graph_hash"]
    result = await registry.verify(scope, registered["workflow_version_id"], evidence,
                                   adapter=adapter, idempotency_key="ph3-verify-01")
    assert result["verification"] == "verified"
    assert result["evidence"]["provider_graph_hash"] == _history_provider_graph_hash(history)
    assert result["evidence"]["dynamic_binding"] is True


@pytest.mark.parametrize("mutation", ["sampler", "sigmas", "loader", "edge", "extra_node", "extra_input",
    "missing_reference", "reference_hole", "unsafe_path", "ninth_reference", "invalid_seed", "bool_width", "ratio_format", "thinking",
    "switch_type", "bad_model_enum", "ambiguous_enum", "bad_clip_type", "missing_schema", "missing_dynamic_schema", "wrong_sampler_enum", "hash", "failure"])
def test_tampered_history_rejected(mutation):
    item, evidence, history, bound, cap, adapter = make_case()
    if mutation == "sampler": bound["8"]["inputs"]["sampler_name"] = "euler_ancestral"
    if mutation == "sigmas": bound["9"]["inputs"]["sigmas"] = "1,0"
    if mutation == "loader": bound["1"]["inputs"]["unet_name"] = "models/unapproved.safetensors"
    if mutation == "edge": bound["10"]["inputs"]["latent_image"] = ["4", 0]
    if mutation == "extra_node": bound["unexpected"] = {"class_type": "LoadImage", "inputs": {"image": "a.png"}}
    if mutation == "extra_input": bound["4"]["inputs"]["images.image_3"] = ["100", 0]
    if mutation == "missing_reference": del bound["103"]
    if mutation == "reference_hole": del bound["100"]
    if mutation == "unsafe_path": bound["100"]["inputs"]["image"] = "../private.png"
    if mutation == "ninth_reference": bound["124"] = {"class_type": "LoadImage", "inputs": {"image": "ninth.png"}}
    if mutation == "invalid_seed": bound["6"]["inputs"]["noise_seed"] = -1
    if mutation == "bool_width": bound["4"]["inputs"]["width"] = True
    if mutation == "ratio_format": bound["17"]["inputs"]["f_string"] = "incorrect ratio or reference format"
    if mutation == "thinking": bound["16"]["inputs"]["thinking"] = not bound["16"]["inputs"]["thinking"]
    if mutation == "switch_type": bound["14"]["inputs"]["switch"] = 1
    if mutation == "bad_model_enum": cap.node_input_enums["UNETLoader"]["unet_name"][:] = ["../" + PH3_IMAGE_ASSETS["unet"][2].rsplit("/", 1)[-1]]
    if mutation == "ambiguous_enum": cap.node_input_enums["UNETLoader"]["unet_name"].append("other/" + PH3_IMAGE_ASSETS["unet"][2].rsplit("/", 1)[-1])
    if mutation == "bad_clip_type": cap.node_input_enums["CLIPLoader"]["type"][:] = ["other"]
    if mutation == "missing_schema": cap.node_inputs["TextGenerate"] = ()
    if mutation == "missing_dynamic_schema": cap.node_inputs["ResizeAndPadImage"] = ()
    if mutation == "wrong_sampler_enum": cap.node_input_enums["KSamplerSelect"] = {"sampler_name": ["other"]}
    if mutation == "failure": history["status"]["completed"] = False
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    if mutation == "hash": history["provider_graph_hash"] = "0" * 64
    with pytest.raises((ValueError, TypeError, KeyError, AttributeError)):
        verifier.verify_ph3_image_history(item, history, cap)


@pytest.mark.parametrize("mutation", ["template", "bindings", "definition_hash", "source_hash", "compiled", "tag"])
def test_wrong_server_definition_is_never_selected(mutation):
    item, evidence, history, bound, cap, adapter = make_case()
    if mutation == "template": item["studio_definition"]["graph_template"]["8"]["inputs"]["sampler_name"] = "other"
    if mutation == "bindings": item["studio_definition"]["runtime_bindings"]["seed"]["input"] = "wrong"
    if mutation == "definition_hash": item["definition_hash"] = "0" * 64
    if mutation == "source_hash": item["compiled_graph_hash"] = "0" * 64
    if mutation == "compiled": item["compiled_graph"]["8"]["inputs"]["sampler_name"] = "other"
    if mutation == "tag": item["studio_definition"]["runtime_bindings"]["h3_turbo"] = True
    assert not verifier.is_ph3_image_verification_candidate(item)
    with pytest.raises(ValueError): verifier.verify_ph3_image_history(item, history, cap)


@pytest.mark.parametrize("mutation", ["history_hash", "forged_success", "forged_output", "output_hash", "source_hash"])
@pytest.mark.asyncio
async def test_no_forged_verified_receipt(patched_runtime, mutation):
    item, evidence, history, bound, cap, adapter = make_case()
    if mutation == "history_hash": history["provider_graph_hash"] = "0" * 64
    if mutation == "forged_success":
        bound["8"]["inputs"]["sampler_name"] = "other"
        history["provider_graph_hash"] = _history_provider_graph_hash(history)
    if mutation == "forged_output": evidence["output_reference"]["filename"] = "other.png"
    if mutation == "output_hash": evidence["output_sha256"] = "0" * 64
    if mutation == "source_hash": evidence["source_hash"] = "0" * 64
    with pytest.raises(DomainError): await workflow._verify_runtime_evidence(item, evidence, adapter)


@pytest.mark.parametrize("mutation", ["bindings", "source", "forged_receipt"])
@pytest.mark.asyncio
async def test_registry_never_marks_changed_or_forged_evidence_verified(patched_runtime, mutation):
    item, evidence, history, bound, cap, adapter = make_case(0)
    scope = ScopeContext(principal_id="prn_ph3test01", session_id="ses_ph3test01",
        workspace_id="wsp_ph3test01", project_id="prj_ph3test01", role=MembershipRole.OWNER)
    registry = workflow.InMemoryWorkflowRegistry()
    registered = await registry.create_definition(scope, item["studio_definition"], idempotency_key="ph3-create-02")
    stored = registry._find_item(scope, registered["workflow_version_id"])
    if mutation == "bindings":
        stored["studio_definition"]["runtime_bindings"]["seed"]["input"] = "wrong"
        stored["definition_hash"] = hashlib.sha256(workflow.canonical_json(stored["studio_definition"]).encode()).hexdigest()
    if mutation == "source":
        stored["studio_definition"]["graph_template"]["8"]["inputs"]["sampler_name"] = "other"
        stored["compiled_graph"]["8"]["inputs"]["sampler_name"] = "other"
        stored["compiled_graph_hash"] = hashlib.sha256(workflow.canonical_json(stored["compiled_graph"]).encode()).hexdigest()
        stored["definition_hash"] = hashlib.sha256(workflow.canonical_json(stored["studio_definition"]).encode()).hexdigest()
        evidence["source_hash"] = evidence["compiled_graph_hash"] = stored["compiled_graph_hash"]
    if mutation == "forged_receipt":
        bound["8"]["inputs"]["sampler_name"] = "other"
        history["provider_graph_hash"] = _history_provider_graph_hash(history)
    with pytest.raises(DomainError):
        await registry.verify(scope, registered["workflow_version_id"], evidence,
                              adapter=adapter, idempotency_key="ph3-verify-02")
    assert stored["verification"] == "unverified" and not stored["active"]


def test_final_source_passes_registry_capability_preflight():
    item, evidence, history, bound, cap, adapter = make_case()
    verifier.verify_ph3_image_history(item, history, cap)
    assert not workflow._missing_capabilities(ph3_image_workflow_definition(), cap)
