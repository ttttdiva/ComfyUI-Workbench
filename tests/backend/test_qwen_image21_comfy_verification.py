"""Qwen Registry verification: 合成 graph と fake attestation のみ。"""

import copy
import hashlib
import io

import generation_studio.qwen_image21_comfy_verification as verifier
import pytest
from generation_studio import workflow
from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.domain import DomainError, MembershipRole, ScopeContext
from generation_studio.qwen_image21_comfy_profiles import QWEN_IMAGE21_COMFY_PROFILES
from generation_studio.qwen_image21_comfy_workflows import (
    bind_qwen_image21_comfy_graph,
    qwen_image21_comfy_workflow_definition,
)
from PIL import Image

from tests.backend.test_qwen_image21_comfy_workflows import _capabilities, _selection


def case(profile, count):
    operation = "image_edit" if count else "t2i"
    definition = qwen_image21_comfy_workflow_definition(profile, operation)
    semantic = workflow.definition_semantic_payload(definition)
    compiled = workflow.WorkflowRegistry._compile(definition, {})
    digest = lambda x: hashlib.sha256(workflow.canonical_json(x).encode()).hexdigest()
    item = {
        "immutable": True,
        "studio_definition": semantic,
        "compiled_graph": compiled,
        "definition_hash": digest(semantic),
        "compiled_graph_hash": digest(compiled),
    }
    cap = _capabilities()
    cap.node_inputs["TextEncodeQwenImage21"] += tuple(f"images.image_{i}" for i in range(1, 11))
    graph = bind_qwen_image21_comfy_graph(
        compiled,
        selection=_selection(profile, operation=operation),
        settings={"lora_strength": 1.2} if profile.has_lora else {},
        capabilities=cap,
        runtime_bindings=semantic["runtime_bindings"],
        reference_image_names=[f"staged/{i}.png" for i in range(count)],
        reference_dimensions={"width": 1024, "height": 1024} if count else None,
    )
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), "blue").save(buffer, format="PNG")
    output = buffer.getvalue()
    ref = {
        "node_id": "8",
        "filename": "proof.png",
        "subfolder": "codex_validation",
        "type": "output",
    }
    history = {
        "prompt_graph": graph,
        "status": {"completed": True, "status_str": "success"},
        "outputs": {"8": {"images": [{k: v for k, v in ref.items() if k != "node_id"}]}},
    }
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    evidence = {
        "prompt_id": "qwenproof01",
        "source_hash": digest(compiled),
        "compiled_graph_hash": digest(compiled),
        "output_reference": ref,
        "output_sha256": hashlib.sha256(output).hexdigest(),
    }

    class Adapter:
        async def capabilities(self):
            return cap

        async def history(self, prompt_id):
            return history

        async def fetch_output(self, reference):
            return output

    return item, evidence, history, cap, Adapter()


@pytest.fixture(autouse=True)
def attestation(monkeypatch):
    async def ready(*args, **kwargs):
        return {"ready": True, "runtime_roots_attested": True}

    monkeypatch.setattr(verifier, "verify_qwen_image21_comfy_adapter_runtime", ready)


@pytest.mark.parametrize("profile", list(QWEN_IMAGE21_COMFY_PROFILES.values()))
@pytest.mark.parametrize("count", [0, 1, 2, 10])
@pytest.mark.asyncio
async def test_registry(profile, count):
    item, evidence, _history, _cap, adapter = case(profile, count)
    scope = ScopeContext(
        principal_id="prn_qwentest01",
        session_id="ses_qwentest01",
        workspace_id="wsp_qwentest01",
        project_id="prj_qwentest01",
        role=MembershipRole.OWNER,
    )
    registry = workflow.InMemoryWorkflowRegistry()
    registered = await registry.create_definition(
        scope, item["studio_definition"], idempotency_key="qwen-create-01"
    )
    result = await registry.verify(
        scope,
        registered["workflow_version_id"],
        evidence,
        adapter=adapter,
        idempotency_key="qwen-verify-01",
    )
    assert result["verification"] == "verified"


@pytest.mark.parametrize(
    "mutation",
    [
        "status",
        "hash",
        "template",
        "bindings",
        "definition_hash",
        "compiled",
        "model",
        "edge",
        "extra",
        "input",
        "reference",
        "path",
        "type",
        "output",
        "output_hash",
        "root",
    ],
)
@pytest.mark.asyncio
async def test_reject(mutation, monkeypatch):
    item, evidence, history, _cap, adapter = case(
        next(iter(QWEN_IMAGE21_COMFY_PROFILES.values())), 2
    )
    graph = history["prompt_graph"]
    if mutation == "status":
        history["status"]["completed"] = False
    if mutation == "template":
        item["studio_definition"]["graph_template"]["100"]["inputs"]["image"] = "fake.png"
    if mutation == "bindings":
        item["studio_definition"]["runtime_bindings"]["seed"]["input"] = "wrong"
    if mutation == "definition_hash":
        item["definition_hash"] = "0" * 64
    if mutation == "compiled":
        item["compiled_graph"]["4"]["inputs"]["resolution"] = 999
    if mutation == "model":
        graph["1"]["inputs"]["unet_name"] = "other"
    if mutation == "edge":
        graph["4"]["inputs"]["images.image_1"] = ["101", 0]
    if mutation == "extra":
        graph["110"] = copy.deepcopy(graph["100"])
    if mutation == "input":
        graph["4"]["inputs"]["unexpected"] = 1
    if mutation == "reference":
        del graph["100"]
    if mutation == "path":
        graph["100"]["inputs"]["image"] = "../private.png"
    if mutation == "type":
        graph["4"]["inputs"]["resolution"] = 1024.0
    if mutation == "output":
        evidence["output_reference"]["filename"] = "fake.png"
    if mutation == "output_hash":
        evidence["output_sha256"] = "0" * 64
    if mutation == "root":

        async def no(*args, **kwargs):
            return {"ready": True, "runtime_roots_attested": False}

        monkeypatch.setattr(verifier, "verify_qwen_image21_comfy_adapter_runtime", no)
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    if mutation == "hash":
        history["provider_graph_hash"] = "0" * 64
    with pytest.raises(DomainError):
        await workflow._verify_runtime_evidence(item, evidence, adapter)


@pytest.mark.parametrize("immutable", [False, None, 1])
@pytest.mark.asyncio
async def test_verification_requires_immutable_record(immutable):
    item, evidence, _history, _cap, adapter = case(
        next(iter(QWEN_IMAGE21_COMFY_PROFILES.values())), 0
    )
    item["immutable"] = immutable
    with pytest.raises(DomainError):
        await workflow._verify_runtime_evidence(item, evidence, adapter)


@pytest.mark.parametrize("profile", list(QWEN_IMAGE21_COMFY_PROFILES.values()))
@pytest.mark.parametrize("operation", ["t2i", "image_edit"])
def test_canonical_name_alone_keeps_candidate_out_of_generic_gate(profile, operation):
    definition = qwen_image21_comfy_workflow_definition(profile, operation)
    assert verifier.is_qwen_image21_comfy_verification_related(
        {"studio_definition": {"name": definition.name}, "compiled_graph": {}}
    )
    assert not verifier.is_qwen_image21_comfy_verification_related(
        {"studio_definition": {"name": "unrelated generic graph"}, "compiled_graph": {}}
    )


@pytest.mark.asyncio
async def test_qwen_requires_permanent_output_type():
    item, evidence, history, _cap, adapter = case(
        next(iter(QWEN_IMAGE21_COMFY_PROFILES.values())), 1
    )
    evidence["output_reference"]["type"] = "temp"
    history["outputs"]["8"]["images"][0]["type"] = "temp"
    with pytest.raises(DomainError):
        await workflow._verify_runtime_evidence(item, evidence, adapter)
