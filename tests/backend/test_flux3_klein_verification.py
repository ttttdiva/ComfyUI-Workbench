"""Klein 4定義の合成履歴検証。GPU/LLM/実データは使わない。"""

from __future__ import annotations

import hashlib
from copy import deepcopy

import pytest
from generation_studio.comfy import _history_provider_graph_hash
from generation_studio.domain import DomainError
from generation_studio.flux3_klein_verification import verify_flux3_klein_history
from generation_studio.flux3_klein_workflows import (
    bind_flux3_klein_image_graph,
    builtin_flux3_klein_workflow_definition,
)
from generation_studio.workflow import (
    InMemoryWorkflowRegistry,
    _verify_runtime_evidence,
    canonical_json,
    definition_semantic_payload,
)

from tests.backend.test_flux3_klein_registration import _scope
from tests.backend.test_flux3_klein_workflows import _capabilities, _selection


def make_case(variant="distilled", mode="t2i", count=0, enabled=False):
    definition = builtin_flux3_klein_workflow_definition(variant=variant, mode=mode)
    cap = _capabilities()
    semantic = definition_semantic_payload(definition)
    source_hash = hashlib.sha256(canonical_json(definition.graph_template).encode()).hexdigest()
    item = {
        "studio_definition": semantic,
        "compiled_graph": deepcopy(definition.graph_template),
        "definition_hash": hashlib.sha256(canonical_json(semantic).encode()).hexdigest(),
        "compiled_graph_hash": source_hash,
    }
    bound = bind_flux3_klein_image_graph(
        definition.graph_template, selection=_selection(variant, mode), capabilities=cap,
        settings={"positive_prompt": "synthetic geometric shapes", "seed": 73,
                  "width": 512, "height": 768, "prompt_upsampling_enabled": enabled},
        reference_image_names=[f"codex_validation/ref_{i}.png" for i in range(count)],
    )
    output = b"\x89PNG\r\n\x1a\nsynthetic output"
    ref = {"node_id": "9", "filename": "proof.png",
           "subfolder": "codex_validation", "type": "output"}
    history = {
        "prompt": [0, "klein-proof", bound, {}, ["9"]],
        "status": {"completed": True, "status_str": "success"},
        "outputs": {"9": {"images": [{k: v for k, v in ref.items() if k != "node_id"}]}},
    }
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    evidence = {"prompt_id": "klein-proof", "source_hash": source_hash,
                "compiled_graph_hash": source_hash, "output_reference": ref,
                "output_sha256": hashlib.sha256(output).hexdigest()}

    class Adapter:
        async def capabilities(self):
            return cap

        async def history(self, prompt_id):
            return history

        async def fetch_output(self, reference):
            return output

    return item, evidence, history, bound, cap, Adapter()


@pytest.mark.parametrize("variant", ["base", "distilled"])
@pytest.mark.parametrize("mode,count", [("t2i", 0), ("image_edit", 0), ("image_edit", 2)])
@pytest.mark.parametrize("enabled", [False, True])
async def test_registry_verifies_complete_klein_binder(variant, mode, count, enabled):
    item, evidence, history, _, _, adapter = make_case(variant, mode, count, enabled)
    registry = InMemoryWorkflowRegistry()
    row = await registry.create_definition(_scope(), item["studio_definition"], idempotency_key="create")
    result = await registry.verify(
        _scope(), row["workflow_version_id"], evidence, adapter=adapter, idempotency_key="verify"
    )
    assert result["verification"] == "verified"
    assert result["evidence"]["provider_graph_hash"] == _history_provider_graph_hash(history)
    assert result["evidence"]["dynamic_binding"] is True


@pytest.mark.parametrize("mutation", [
    "prompt", "seed", "system", "switch", "model", "extra_node", "edge", "output",
    "suffix", "definition", "hash", "failure", "reference_hole",
])
async def test_klein_tampering_is_rejected_by_runtime_gate(mutation):
    item, evidence, history, bound, _, adapter = make_case(mode="image_edit", count=2)
    if mutation == "prompt":
        bound["12"]["inputs"]["prompt"] = "different"
    elif mutation == "seed":
        bound["12"]["inputs"]["sampling_mode.seed"] += 1
    elif mutation == "system":
        bound["11"]["inputs"]["value"] += "x"
    elif mutation == "switch":
        bound["14"]["inputs"]["switch"] = 0
    elif mutation == "model":
        bound["1"]["inputs"]["unet_name"] = _capabilities().node_input_enums["UNETLoader"]["unet_name"][1]
    elif mutation == "extra_node":
        bound["99"] = {"class_type": "PreviewAny", "inputs": {"source": ["8", 0]}}
    elif mutation == "edge":
        bound["14"]["inputs"]["on_false"] = ["11", 0]
    elif mutation == "output":
        bound["9"]["inputs"]["filename_prefix"] = "elsewhere"
    elif mutation == "suffix":
        bound["16"]["inputs"]["string_b"] = "undeclared region text"
    elif mutation == "definition":
        item["studio_definition"]["name"] += "x"
    elif mutation == "hash":
        item["definition_hash"] = "f" * 64
    elif mutation == "failure":
        history["status"]["completed"] = False
    elif mutation == "reference_hole":
        del bound["18"]
    history["provider_graph_hash"] = _history_provider_graph_hash(history)
    with pytest.raises(DomainError):
        await _verify_runtime_evidence(item, evidence, adapter)


def test_unrelated_graph_does_not_get_klein_exception():
    assert verify_flux3_klein_history({}, {}, _capabilities()) is False
