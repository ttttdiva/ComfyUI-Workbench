from __future__ import annotations

import asyncio
import hashlib
import io

import pytest
from PIL import Image

from apps.worker.runner import StudioWorker, WorkerConfig, _local_inpaint_asset_pair
from generation_studio.comfy import FakeComfyAdapter, comfy_checkpoint_model_id
from generation_studio.domain import (
    AssetMetadata,
    AssetState,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_workflows import (
    ImageWorkflowBindingError,
    builtin_sdxl_workflow_definition,
    bind_image_execution_graph,
    build_sdxl_image_graph,
    build_sdxl_inpaint_graph,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.storage import CasStorage
from generation_studio.workflow import WorkflowRegistry


def _png(mode: str, *, size: tuple[int, int] = (64, 64), fill: int | tuple[int, ...] = 0) -> bytes:
    image = Image.new(mode, size, fill)
    if mode == "L":
        for x in range(16, 32):
            for y in range(16, 32):
                image.putpixel((x, y), 255)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.WORKER,
    )


def _adapter() -> FakeComfyAdapter:
    return FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        extra_node_classes=(
            "LoadImage",
            "ImageToMask",
            "VAEEncode",
            "SetLatentNoiseMask",
            "ImageCompositeMasked",
        ),
    )


def _selection() -> tuple[object, dict[str, object]]:
    adapter = _adapter()
    capabilities = asyncio.run(adapter.capabilities())
    catalog = ImageCatalogRegistry(capabilities=capabilities)
    selected = next(item for item in catalog.snapshot().selections if item.executor_kind == "comfy")
    payload = {
        "image_model_selection_id": selected.image_model_selection_id,
        "engine_id": selected.engine_id,
        "family_id": selected.family_id,
        "model_id": selected.model_id,
        "max_input_assets": selected.max_input_assets,
        "max_reference_assets": selected.max_reference_assets,
        "settings": {"width": 64, "height": 64, "sampler_name": "euler", "scheduler": "normal"},
    }
    return capabilities, payload


def _semantics(source_id: str, mask_id: str) -> dict[str, object]:
    return {
        "characters": [],
        "preserve_character_order": True,
        "image_to_image": None,
        "inpaint": {
            "asset_id": source_id,
            "mask_asset_id": mask_id,
            "add_original_image": True,
        },
        "vibes": [],
    }


def test_local_inpaint_catalog_capability_requires_live_standard_nodes() -> None:
    ready = _adapter()
    ready_capabilities = asyncio.run(ready.capabilities())
    ready_selection = next(item for item in ImageCatalogRegistry(capabilities=ready_capabilities).snapshot().selections if item.executor_kind == "comfy")
    assert ready_selection.max_input_assets == 2
    assert ready_selection.structured_capabilities.inpaint_mode == "fallback"
    assert ready_selection.structured_capabilities.inpaint_strength is True

    unavailable = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
    )
    unavailable_capabilities = asyncio.run(unavailable.capabilities())
    unavailable_selection = next(item for item in ImageCatalogRegistry(capabilities=unavailable_capabilities).snapshot().selections if item.executor_kind == "comfy")
    assert unavailable_selection.max_input_assets == 0
    assert unavailable_selection.structured_capabilities.inpaint_mode == "unsupported"
    assert unavailable_selection.structured_capabilities.inpaint_strength is False

    # A capability refresh must update the optional feature projection for the
    # same opaque checkpoint selection without registering a second model.
    registry = ImageCatalogRegistry(capabilities=unavailable_capabilities)
    initial = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    refreshed = next(item for item in registry.snapshot(capabilities=ready_capabilities).selections if item.executor_kind == "comfy")
    rolled_back = next(item for item in registry.snapshot(capabilities=unavailable_capabilities).selections if item.executor_kind == "comfy")
    assert refreshed.image_model_selection_id == initial.image_model_selection_id == rolled_back.image_model_selection_id
    assert refreshed.max_input_assets == 2 and rolled_back.max_input_assets == 0


def test_inpaint_strength_is_validated_and_forwarded_to_sampler() -> None:
    from generation_studio.image_semantics import ImageGenerationSemantics, ImageStructuredCapabilities, validate_image_semantics_for_capabilities

    capabilities, selection = _selection()
    raw = _semantics("ast_source_12345678", "ast_mask_12345678")
    raw["inpaint"]["strength"] = 0.42
    semantics = ImageGenerationSemantics.model_validate(raw)
    validate_image_semantics_for_capabilities(semantics, ImageStructuredCapabilities(inpaint_mode="fallback", inpaint_strength=True))
    with pytest.raises(ValueError, match="does not support inpaint strength"):
        validate_image_semantics_for_capabilities(semantics, ImageStructuredCapabilities(inpaint_mode="native"))
    kwargs = dict(selection=selection, capabilities=capabilities, settings={"width": 64, "height": 64, "denoise": 0.8}, source_image_name="source.png", mask_image_name="mask.png", source_dimensions=(64, 64), mask_dimensions=(64, 64))
    graph = bind_image_execution_graph(build_sdxl_image_graph(), semantics=semantics, **kwargs)
    assert graph["5"]["inputs"]["denoise"] == 0.42
    del raw["inpaint"]["strength"]
    assert bind_image_execution_graph(build_sdxl_image_graph(), semantics=raw, **kwargs)["5"]["inputs"]["denoise"] == 0.8
    assert "strength" not in ImageGenerationSemantics.model_validate(raw).model_dump()["inpaint"]
    for invalid in (True, -0.1, 1.1, float("nan"), "0.5"):
        raw["inpaint"]["strength"] = invalid
        with pytest.raises(ValueError):
            ImageGenerationSemantics.model_validate(raw)


def test_local_inpaint_binder_expands_server_owned_graph_and_preserves_base() -> None:
    capabilities, selection = _selection()
    original = build_sdxl_image_graph()
    graph = bind_image_execution_graph(
        original,
        selection=selection,
        capabilities=capabilities,
        source_image_name="generation_studio_inpaint_source.png",
        mask_image_name="generation_studio_inpaint_mask.png",
        source_dimensions=(64, 64),
        mask_dimensions=(64, 64),
    )

    assert set(graph) == {str(index) for index in range(1, 14)}
    assert graph["8"] == {"class_type": "LoadImage", "inputs": {"image": "generation_studio_inpaint_source.png"}}
    assert graph["9"] == {"class_type": "LoadImage", "inputs": {"image": "generation_studio_inpaint_mask.png"}}
    assert graph["11"]["inputs"] == {"pixels": ["8", 0], "vae": ["1", 2]}
    assert graph["12"]["inputs"] == {"samples": ["11", 0], "mask": ["10", 0]}
    assert graph["13"]["inputs"] == {
        "destination": ["8", 0],
        "source": ["6", 0],
        "x": 0,
        "y": 0,
        "resize_source": False,
        "mask": ["10", 0],
    }
    assert graph["5"]["inputs"]["latent_image"] == ["12", 0]
    assert graph["7"]["inputs"]["images"] == ["13", 0]
    assert original == build_sdxl_image_graph()

    # The complete helper graph is also accepted when a caller is inspecting
    # the server-owned topology directly; staged names still replace its
    # placeholders before the result is returned.
    complete = bind_image_execution_graph(
        build_sdxl_inpaint_graph(),
        selection=selection,
        capabilities=capabilities,
        source_image_name="source.png",
        mask_image_name="mask.png",
        source_dimensions=(64, 64),
        mask_dimensions=(64, 64),
    )
    assert complete["8"]["inputs"]["image"] == "source.png"


@pytest.mark.parametrize(
    ("source_name", "mask_name", "source_dimensions", "mask_dimensions"),
    (
        ("..\\source.png", "mask.png", (64, 64), (64, 64)),
        ("source.png", "mask.png", (64, 64), (32, 64)),
        ("source.png", "mask.png", (65, 64), (65, 64)),
    ),
)
def test_local_inpaint_binder_rejects_unsafe_or_mismatched_inputs(
    source_name: str,
    mask_name: str,
    source_dimensions: tuple[int, int],
    mask_dimensions: tuple[int, int],
) -> None:
    capabilities, selection = _selection()
    with pytest.raises(ImageWorkflowBindingError) as caught:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=selection,
            capabilities=capabilities,
            source_image_name=source_name,
            mask_image_name=mask_name,
            source_dimensions=source_dimensions,
            mask_dimensions=mask_dimensions,
        )
    assert caught.value.code == "unsupported_reference_mode"


def test_local_inpaint_binder_rejects_requested_size_that_would_be_ignored() -> None:
    capabilities, selection = _selection()
    with pytest.raises(ImageWorkflowBindingError, match="settings dimensions"):
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=selection,
            capabilities=capabilities,
            settings={"width": 128, "height": 128},
            source_image_name="source.png",
            mask_image_name="mask.png",
            source_dimensions=(64, 64),
            mask_dimensions=(64, 64),
        )


def test_local_inpaint_request_rejects_generic_reference_without_silent_drop() -> None:
    request = {
        "input_asset_ids": ["ast_source_0001", "ast_mask_0001", "ast_reference_0001"],
        "image_semantics": _semantics("ast_source_0001", "ast_mask_0001"),
    }
    with pytest.raises(ValueError, match="exactly source then mask"):
        _local_inpaint_asset_pair(request)


def test_local_inpaint_request_rejects_regional_character_combination_stably() -> None:
    request = {
        "input_asset_ids": ["ast_source_0001", "ast_mask_0001"],
        "image_semantics": {
            **_semantics("ast_source_0001", "ast_mask_0001"),
            "characters": [{"prompt": "left character"}],
        },
    }
    with pytest.raises(
        ValueError,
        match="regional character conditioning cannot be combined with local inpainting",
    ):
        _local_inpaint_asset_pair(request)


@pytest.mark.asyncio
async def test_local_inpaint_asset_read_verifies_checksum_and_dimensions(tmp_path) -> None:
    scope = _scope()
    storage = CasStorage(tmp_path)
    queue = InMemoryRunQueue()
    asset_scope = scope.model_copy(update={"role": MembershipRole.OWNER})
    source = _png("RGB")
    mask = _png("L")
    source_object = storage.ingest(source, mime_type="image/png", width=64, height=64)
    mask_object = storage.ingest(mask, mime_type="image/png", width=64, height=64)
    for item in (source_object, mask_object):
        metadata = AssetMetadata(
            asset_id=item.asset_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            checksum=item.checksum,
            mime_type="image/png",
            byte_size=item.byte_size,
            width=64,
            height=64,
            storage_key=item.storage_key,
            state=AssetState.READY,
            source="test",
            metadata={},
            provenance={},
        )
        await queue.create_asset(asset_scope, metadata.model_dump(mode="json"))

    worker = StudioWorker(queue, _adapter(), storage, scope, WorkerConfig("wrk_local_inpaint"))
    payload, metadata, width, height = await worker._read_local_inpaint_image_asset(
        source_object.asset_id,
        role="source",
    )
    assert hashlib.sha256(payload).hexdigest() == metadata.checksum
    assert (width, height) == (64, 64)

    mask_payload, _mask_metadata, mask_width, mask_height = await worker._read_local_inpaint_image_asset(
        mask_object.asset_id,
        role="mask",
        expected_dimensions=(64, 64),
    )
    assert mask_payload.startswith(b"\x89PNG")
    assert (mask_width, mask_height) == (64, 64)


@pytest.mark.asyncio
@pytest.mark.parametrize("semantic_mask", [False, True])
async def test_local_inpaint_worker_stages_both_assets_and_submits_composite_graph(tmp_path, semantic_mask) -> None:
    owner_scope = _scope().model_copy(update={"role": MembershipRole.OWNER})
    worker_scope = owner_scope.model_copy(update={"role": MembershipRole.WORKER})
    storage = CasStorage(tmp_path)
    queue = InMemoryRunQueue()
    adapter = _adapter()
    capabilities = await adapter.capabilities()
    catalog = ImageCatalogRegistry(capabilities=capabilities)
    selected = next(item for item in catalog.snapshot().selections if item.executor_kind == "comfy")
    selection = {
        "image_model_selection_id": selected.image_model_selection_id,
        "engine_id": selected.engine_id,
        "family_id": selected.family_id,
        "model_id": selected.model_id,
        "max_input_assets": selected.max_input_assets,
        "max_reference_assets": selected.max_reference_assets,
        "settings": {"width": 64, "height": 64, "sampler_name": "euler", "scheduler": "normal"},
    }
    asset_ids: list[str] = []
    soft_mask = Image.open(io.BytesIO(_png("L")))
    soft_mask.putpixel((15, 20), 64)
    soft_buffer = io.BytesIO()
    soft_mask.save(soft_buffer, format="PNG")
    for index, data in enumerate((_png("RGB"), soft_buffer.getvalue())):
        item = storage.ingest(data, mime_type="image/png", width=64, height=64)
        metadata = AssetMetadata(
            asset_id=item.asset_id,
            workspace_id=owner_scope.workspace_id,
            project_id=owner_scope.project_id or "",
            checksum=item.checksum,
            mime_type="image/png",
            byte_size=item.byte_size,
            width=64,
            height=64,
            storage_key=item.storage_key,
            state=AssetState.READY,
            source="image_tool" if semantic_mask and index == 1 else "test",
            metadata={"operation": "semantic_mask"} if semantic_mask and index == 1 else {},
            provenance={"source": "image_tool", "operation": "semantic_mask"} if semantic_mask and index == 1 else {},
        )
        await queue.create_asset(owner_scope, metadata.model_dump(mode="json"))
        asset_ids.append(item.asset_id)

    registry = WorkflowRegistry()
    workflow = registry.register(
        builtin_sdxl_workflow_definition(),
        definition_id="wfd_builtin_image_sdxl",
    )
    request = {
        "purpose": "image_generation",
        "output_kind": "image",
        "executor_kind": "comfy",
        "prompt": "a repaired room",
        "input_asset_ids": asset_ids,
        "image_selection": selection,
        "workflow_version_id": workflow.version_id,
        "workflow_definition_id": workflow.definition_id,
        "image_semantics": _semantics(asset_ids[0], asset_ids[1]),
    }
    created = await queue.create_run(
        owner_scope,
        request,
        idempotency_key="local-inpaint-worker-01",
    )
    worker = StudioWorker(
        queue,
        adapter,
        storage,
        worker_scope,
        WorkerConfig("wrk_local_inpaint_worker"),
        workflow_registry=registry,
    )

    assert await worker.run_once() == created.run.run_id
    completed = await queue.get_run(worker_scope, created.run.run_id)
    assert completed.status.value == "succeeded"
    assert len(adapter.staged_inputs) == 2
    graph = next(iter(adapter.prompts.values())).graph
    assert graph["8"]["inputs"]["image"] in adapter.staged_inputs
    assert graph["9"]["inputs"]["image"] in adapter.staged_inputs
    assert graph["7"]["inputs"]["images"] == ["13", 0]
    assert graph["13"]["inputs"]["destination"] == ["8", 0]
    staged_mask = adapter.staged_inputs[graph["9"]["inputs"]["image"]]
    with Image.open(io.BytesIO(staged_mask)) as image:
        assert image.convert("L").getpixel((15, 20)) == (64 if semantic_mask else 0)
        assert image.convert("L").getpixel((0, 0)) == 0
