"""Contract evidence for the server-owned standard Pipeline identity topology."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from generation_studio.pipeline import StageRunStatus
from generation_studio.pipeline_executor import (
    PIPELINE_IDENTITY_ADAPTER_FILE,
    PIPELINE_IDENTITY_CONDITIONER_NODE,
    PIPELINE_IDENTITY_VISION_FILE,
    PipelineExecutionConfig,
    PipelineExecutor,
)
from generation_studio.storage import CasStorage

from tests.pipeline_contract.test_pipeline_executor_bridge import (
    _GraphAdapter,
    _api_graph_fixture,
    _api_pipeline_run,
    _identity_binding_for_assets,
    _pipeline_upstream_ref,
)


@pytest.mark.asyncio
async def test_standard_pipeline_identity_injects_ipadapter_conditioner(
    tmp_path: Path,
) -> None:
    """Stage 2 uses a real identity-conditioning chain, not ImageBlend."""

    registry, record, capabilities, image_binding = _api_graph_fixture()
    # The base bridge fixture models ordinary SDXL capabilities.  Extend its
    # live inventory with the exact IPAdapter/CLIP-Vision nodes and model enum
    # values exposed by the RTX5090 Comfy runtime.
    node_classes = tuple(
        sorted(
            set(capabilities.node_classes)
            | {"IPAdapterModelLoader", "CLIPVisionLoader", PIPELINE_IDENTITY_CONDITIONER_NODE}
        )
    )
    enums = {
        **capabilities.node_input_enums,
        "IPAdapterModelLoader": {"ipadapter_file": (PIPELINE_IDENTITY_ADAPTER_FILE,)},
        "CLIPVisionLoader": {"clip_name": (PIPELINE_IDENTITY_VISION_FILE,)},
    }
    capabilities = replace(capabilities, node_classes=node_classes, node_input_enums=enums)

    _store, scope, run = await _api_pipeline_run(record, image_binding)
    storage = CasStorage(tmp_path)
    upstream = _pipeline_upstream_ref(
        storage,
        scope,
        b"\x89PNG\r\n\x1a\nidentity-topology-upstream",
        "identity-topology-upstream",
    )
    identity = storage.ingest(
        b"\x89PNG\r\n\x1a\nidentity-topology-reference",
        mime_type="image/png",
        metadata={"mime_type": "image/png"},
        provenance={"source": "pipeline_identity_topology"},
    )
    identity_binding = _identity_binding_for_assets(scope, [(identity, "reference")])
    run = run.model_copy(
        update={
            "identity_binding": identity_binding,
            "identity_ref": identity_binding.identity_ref,
        }
    )
    stage = run.stage_runs[1].model_copy(
        update={
            "status": StageRunStatus.CLAIMED.value,
            "input_refs": (upstream,),
        }
    )

    adapter = _GraphAdapter(capabilities)
    executor = PipelineExecutor(
        adapter,
        storage,
        registry,
        capabilities=capabilities,
        config=PipelineExecutionConfig(poll_seconds=0.0),
    )
    receipt = await executor.execute_stage(scope=scope, run=run, stage=stage)

    assert adapter.submitted_graph is not None
    graph = adapter.submitted_graph
    assert not any(
        isinstance(node, dict) and node.get("class_type") == "ImageBlend"
        for node in graph.values()
    )
    assert sum(
        isinstance(node, dict) and node.get("class_type") == PIPELINE_IDENTITY_CONDITIONER_NODE
        for node in graph.values()
    ) == 1
    assert any(
        isinstance(node, dict)
        and node.get("class_type") == "IPAdapterModelLoader"
        and node.get("inputs", {}).get("ipadapter_file") == PIPELINE_IDENTITY_ADAPTER_FILE
        for node in graph.values()
    )
    assert any(
        isinstance(node, dict)
        and node.get("class_type") == "CLIPVisionLoader"
        and node.get("inputs", {}).get("clip_name") == PIPELINE_IDENTITY_VISION_FILE
        for node in graph.values()
    )
    conditioned_model = graph["5"]["inputs"]["model"]
    conditioner = graph[str(conditioned_model[0])]
    assert conditioner["class_type"] == PIPELINE_IDENTITY_CONDITIONER_NODE
    assert conditioner["inputs"]["model"] == ["1", 0]
    assert receipt.execution_manifest.provenance["pipeline"]["identity_conditioner"] == PIPELINE_IDENTITY_CONDITIONER_NODE
    assert receipt.execution_manifest.provenance["pipeline"]["identity_reference_count"] == 1
    assert receipt.execution_manifest.provenance["identity_binding"] == identity_binding.model_dump(mode="json")
