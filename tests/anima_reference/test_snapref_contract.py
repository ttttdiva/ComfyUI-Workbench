from types import SimpleNamespace
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from generation_studio.image_workflows import (
    SNAPREF_ADAPTER_PLACEHOLDER, SNAPREF_REFERENCE_IMAGE_PLACEHOLDER,
    build_anima_image_graph, build_anima_snapref_image_graph,
)
from generation_studio.snapref import ADAPTERS, REQUIRED_INPUTS, inspect_snapref
from generation_studio.snapref import SNAPREF_MODE
from generation_studio.image_workflows import bind_anima_image_graph, ImageWorkflowBindingError
from generation_studio.image_catalog import ImageCatalogRegistry, deterministic_image_id
from tests.anima_reference.test_kawai_migration import BASE, CAT, caps


def test_snapref_graph_is_fresh_and_preserves_plain_graph_and_latent():
    plain = build_anima_image_graph()
    graph = build_anima_snapref_image_graph()
    assert build_anima_image_graph() == plain
    assert graph["6"] == plain["6"]
    assert graph["7"]["inputs"]["latent_image"] == ["6", 0]
    assert graph["7"]["inputs"]["model"] == ["11", 0]
    assert graph["10"]["inputs"]["image"] == SNAPREF_REFERENCE_IMAGE_PLACEHOLDER
    snap = graph["11"]["inputs"]
    assert (snap["model"], snap["clip"], snap["vae"], snap["image"]) == (["1", 0], ["2", 0], ["3", 0], ["10", 0])
    assert snap["adapter"] == SNAPREF_ADAPTER_PLACEHOLDER and snap["mode"] == "char"
    assert snap["strength"] == 0.0 and not snap["ref_guidance_on"] and not snap["ref_in_uncond"]
    assert not {"LoRALoader", "ModelPatchLoader"} & {node["class_type"] for node in graph.values()}
    snap["mode"] = "cs"
    assert build_anima_snapref_image_graph()["11"]["inputs"]["mode"] == "char"


@pytest.mark.parametrize("adapter_id", ADAPTERS)
def test_inventory_checks_schema_and_exact_enum(adapter_id):
    caps = SimpleNamespace(available=True, node_classes=tuple(REQUIRED_INPUTS),
        node_inputs=REQUIRED_INPUTS,
        node_input_enums={"SnapRef": {"mode": ("cs", "char"), "adapter": (ADAPTERS[adapter_id][0],)}})
    result = inspect_snapref(caps, adapter_id)
    assert result.ready and result.adapter_name == ADAPTERS[adapter_id][0]
    caps.node_input_enums["SnapRef"]["adapter"] = ("different.safetensors",)
    assert inspect_snapref(caps, adapter_id).reason == "snapref_adapter_unavailable"
    caps.node_input_enums["SnapRef"].pop("mode")
    assert inspect_snapref(caps, adapter_id).reason == "snapref_mode_unavailable"
    caps.node_inputs = {}
    assert inspect_snapref(caps, adapter_id).reason == "snapref_schema_unavailable"


def snap_caps():
    original = caps()
    return replace(original,
        node_classes=tuple(set(original.node_classes) | set(REQUIRED_INPUTS)),
        node_inputs={**original.node_inputs, **REQUIRED_INPUTS},
        node_input_enums={**original.node_input_enums, "SnapRef": {
            "mode": ("cs", "char"), "adapter": (ADAPTERS["snapref_v1b_bf16"][0],)}})


def test_bind_snapref_char_and_fresh_latent():
    selection = {"executor_kind": "comfy", "model_id": BASE, "provider_model_id": BASE}
    graph = bind_anima_image_graph(build_anima_image_graph(), selection=selection,
        settings={"reference_mode": SNAPREF_MODE}, capabilities=snap_caps(), reference_image_name="source.png")
    assert graph["10"]["inputs"]["image"] == "source.png"
    assert graph["11"]["inputs"]["adapter"] == "snapref_v1b.safetensors"
    assert graph["11"]["inputs"]["mode"] == "char"
    assert graph["7"]["inputs"]["model"] == ["11", 0]
    assert graph["7"]["inputs"]["latent_image"] == ["6", 0]
    assert not {"ModelPatchLoader", "LoRALoader"} & {n["class_type"] for n in graph.values()}


def test_snapref_rejects_missing_asset():
    for checkpoint, image in ((BASE, None),):
        with pytest.raises(ImageWorkflowBindingError, match="SnapRef"):
            bind_anima_image_graph(build_anima_image_graph(),
                selection={"executor_kind": "comfy", "model_id": checkpoint, "provider_model_id": checkpoint},
                settings={"reference_mode": SNAPREF_MODE}, capabilities=snap_caps(), reference_image_name=image)


def test_catalog_exposes_snapref_for_anima_family_and_enables_reference():
    registry = ImageCatalogRegistry(capabilities=snap_caps())
    def selection(family, checkpoint):
        selection_id = deterministic_image_id("ims", f"comfyui-local:{family}:{checkpoint}")
        return next(item for item in registry.snapshot().selections if item.image_model_selection_id == selection_id)
    base = selection("anima-base-v1", BASE)
    cat = selection("anima-cat-tower", CAT)
    def mode_options(selected):
        return next(c for c in selected.controls if c.control_id == "reference_mode").options
    assert any(o.option_id == SNAPREF_MODE and "snapref_v1b.safetensors" in o.label for o in mode_options(base))
    assert any(o.option_id == SNAPREF_MODE for o in mode_options(cat))
    graph = bind_anima_image_graph(build_anima_image_graph(), selection={"executor_kind": "comfy", "model_id": CAT, "provider_model_id": CAT}, settings={"reference_mode": SNAPREF_MODE}, capabilities=snap_caps(), reference_image_name="source.png")
    assert graph["7"]["inputs"]["model"] == ["11", 0]
    assert base.max_input_assets == 1


def test_snapref_adapter_is_not_a_generic_lora():
    from generation_studio.comfy import comfy_lora_adapter_id, comfy_lora_options
    from generation_studio.image_workflows import _comfy_lora_name_for_graph
    original = snap_caps()
    name = "snapref_v1b.safetensors"
    capabilities = replace(original, node_input_enums={**original.node_input_enums,
        "LoraLoaderModelOnly": {"lora_name": (name, "anima_ref_adapter_v2_r64.safetensors", "ordinary.safetensors")}})
    assert [item.label for item in comfy_lora_options(capabilities)] == ["ordinary.safetensors"]
    assert _comfy_lora_name_for_graph(comfy_lora_adapter_id(name), capabilities) is None


@pytest.mark.asyncio
async def test_worker_binds_snapref_without_kawai_receipt():
    from apps.worker.runner import StudioWorker, WorkerConfig
    from generation_studio.anima_reference import INPAINT_ID
    from generation_studio.image_workflows import ANIMA_RUNTIME_BINDINGS
    from tests.anima_reference.test_kawai_migration import scope
    worker = StudioWorker(object(), SimpleNamespace(capabilities=AsyncMock(return_value=snap_caps())),
        object(), scope(), WorkerConfig("wrk_snapref"))
    request = {"image_selection": {"executor_kind": "comfy", "model_id": BASE,
        "settings": {"reference_mode": SNAPREF_MODE, "reference_patch_id": INPAINT_ID}},
        "provider_model_id": BASE, "input_asset_ids": ["ast_reference"]}
    graph = await worker._bind_image_graph(build_anima_image_graph(), request,
        runtime_bindings=ANIMA_RUNTIME_BINDINGS, reference_image_name="staged.png")
    assert graph["10"]["inputs"]["image"] == "staged.png"
    assert graph["11"]["inputs"]["mode"] == "char"


@pytest.mark.asyncio
async def test_api_prepares_snapref_without_kawai_attestation(monkeypatch):
    from apps.api import main as api
    from tests.anima_reference.test_kawai_migration import scope
    selected = ImageCatalogRegistry(capabilities=snap_caps()).resolve(
        {"image_model_selection_id": deterministic_image_id("ims", f"comfyui-local:anima-base-v1:{BASE}")}
    ).model_dump(mode="python")
    adapter = SimpleNamespace(capabilities=AsyncMock(return_value=snap_caps()), model_patch_attestation=AsyncMock())
    monkeypatch.setattr(api, "_catalog_runtime_capabilities", AsyncMock(return_value=snap_caps()))
    monkeypatch.setattr(api, "_ensure_image_workflow_refs", AsyncMock(return_value={}))
    request = {"purpose": "image_generation", "executor_kind": "comfy", "output_kind": "image",
        "prompt": "portrait", "input_asset_ids": ["ast_reference"], "image_selection": selected,
        "generation_settings": {"reference_mode": SNAPREF_MODE}, "image_semantics": {}}
    prepared = await api.prepare_canonical_image_run(SimpleNamespace(adapter=adapter), scope(), request)
    assert prepared["generation_settings"]["reference_mode"] == SNAPREF_MODE
    assert "reference_patch_identity" not in prepared["image_selection"]
    adapter.model_patch_attestation.assert_not_called()


def snap_v2s_caps():
    from generation_studio.snapref import V2S_ADAPTER_ID, V2S_MODES
    original = snap_caps()
    inputs = {"model", "clip", "vae", "adapter", "mode", "reference", "strength", "fidelity"}
    inputs.update(f"{field}_{i}" for i in range(2, 9) for field in ("reference", "strength"))
    return replace(original, node_classes=(*original.node_classes, "SnapRefSimple"),
        node_inputs={**original.node_inputs, "SnapRefSimple": frozenset(inputs)},
        node_input_enums={**original.node_input_enums, "SnapRefSimple": {
            "adapter": (ADAPTERS[V2S_ADAPTER_ID][0],), "mode": V2S_MODES}})


@pytest.mark.parametrize("mode", ["Style", "Character", "Character & Style"])
def test_snapref_v2s_binds_eight_ordered_references(mode):
    from generation_studio.snapref import V2S_MODE
    names = tuple(f"reference-{i}.png" for i in range(1, 9))
    settings = {"reference_mode": V2S_MODE, "snapref_mode": mode, "snapref_fidelity": .75,
                **{f"snapref_strength_{i}": i / 4 for i in range(1, 9)}}
    graph = bind_anima_image_graph(build_anima_image_graph(),
        selection={"executor_kind": "comfy", "model_id": BASE, "provider_model_id": BASE},
        settings=settings, capabilities=snap_v2s_caps(), reference_image_names=names)
    node = graph[graph["7"]["inputs"]["model"][0]]
    assert node["class_type"] == "SnapRefSimple"
    assert node["inputs"]["adapter"] == "snapref_v2s_pre1.safetensors"
    assert node["inputs"]["mode"] == mode
    assert node["inputs"]["fidelity"] == .75
    for i, name in enumerate(names, 1):
        suffix = "" if i == 1 else f"_{i}"
        assert node["inputs"][f"reference{suffix}"] == name
        assert node["inputs"][f"strength{suffix}"] == i / 4
    assert graph["7"]["inputs"]["latent_image"] == ["6", 0]


def test_snapref_v2s_catalog_and_fail_closed():
    from generation_studio.snapref import V2S_MODE, inspect_snapref_v2s
    assert inspect_snapref_v2s(snap_v2s_caps()).ready
    assert not inspect_snapref_v2s(snap_caps()).ready
    selection_id = deterministic_image_id("ims", f"comfyui-local:anima-base-v1:{BASE}")
    selected = next(item for item in ImageCatalogRegistry(capabilities=snap_v2s_caps()).snapshot().selections
                    if item.image_model_selection_id == selection_id)
    assert selected.max_reference_assets == 8
    assert any(o.option_id == V2S_MODE for c in selected.controls if c.control_id == "reference_mode" for o in c.options)
    assert any(c.control_id == "snapref_strength_8" for c in selected.controls)
    for names, settings in [
        ((), {}), (("x.png",) * 9, {}), (("../x.png",), {}),
        (("x.png",), {"snapref_mode": "invalid"}), (("x.png",), {"snapref_strength_1": 2.1}),
    ]:
        with pytest.raises(ImageWorkflowBindingError):
            bind_anima_image_graph(build_anima_image_graph(),
                selection={"executor_kind": "comfy", "model_id": BASE, "provider_model_id": BASE},
                settings={"reference_mode": V2S_MODE, **settings}, capabilities=snap_v2s_caps(), reference_image_names=names)


@pytest.mark.asyncio
async def test_worker_binds_snapref_v2s_ordered_images():
    from apps.worker.runner import StudioWorker, WorkerConfig
    from generation_studio.snapref import V2S_MODE
    from generation_studio.image_workflows import ANIMA_RUNTIME_BINDINGS
    from tests.anima_reference.test_kawai_migration import scope
    worker = StudioWorker(object(), SimpleNamespace(capabilities=AsyncMock(return_value=snap_v2s_caps())),
        object(), scope(), WorkerConfig("wrk_snapref_v2s"))
    request = {"image_selection": {"executor_kind": "comfy", "model_id": BASE,
        "settings": {"reference_mode": V2S_MODE, "snapref_mode": "Style"}},
        "provider_model_id": BASE, "input_asset_ids": ["ast_first", "ast_second"]}
    graph = await worker._bind_image_graph(build_anima_image_graph(), request,
        runtime_bindings=ANIMA_RUNTIME_BINDINGS, reference_image_name="first.png",
        reference_image_names=("first.png", "second.png"))
    node = graph[graph["7"]["inputs"]["model"][0]]
    assert node["inputs"]["reference"] == "first.png"
    assert node["inputs"]["reference_2"] == "second.png"


@pytest.mark.asyncio
async def test_api_prepares_snapref_v2s_without_kawai_attestation(monkeypatch):
    from apps.api import main as api
    from generation_studio.snapref import V2S_MODE
    from tests.anima_reference.test_kawai_migration import scope
    selected = ImageCatalogRegistry(capabilities=snap_v2s_caps()).resolve(
        {"image_model_selection_id": deterministic_image_id("ims", f"comfyui-local:anima-base-v1:{BASE}")}
    ).model_dump(mode="python")
    adapter = SimpleNamespace(capabilities=AsyncMock(return_value=snap_v2s_caps()), model_patch_attestation=AsyncMock())
    monkeypatch.setattr(api, "_catalog_runtime_capabilities", AsyncMock(return_value=snap_v2s_caps()))
    monkeypatch.setattr(api, "_ensure_image_workflow_refs", AsyncMock(return_value={}))
    request = {"purpose": "image_generation", "executor_kind": "comfy", "output_kind": "image",
        "prompt": "portrait", "input_asset_ids": ["ast_first", "ast_second"], "image_selection": selected,
        "generation_settings": {"reference_mode": V2S_MODE, "snapref_mode": "Style", "snapref_strength_2": .8}, "image_semantics": {}}
    prepared = await api.prepare_canonical_image_run(SimpleNamespace(adapter=adapter), scope(), request)
    assert prepared["generation_settings"]["reference_mode"] == V2S_MODE
    assert prepared["generation_settings"]["snapref_strength_2"] == .8
    assert "reference_patch_identity" not in prepared["image_selection"]
    adapter.model_patch_attestation.assert_not_called()
