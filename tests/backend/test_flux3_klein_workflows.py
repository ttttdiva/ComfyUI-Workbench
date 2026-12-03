from __future__ import annotations

import asyncio

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_2K_PRESETS,
    FLUX3_KLEIN_BASE_FILENAME,
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_CLIP_TYPE,
    FLUX3_KLEIN_ENCODER_FILENAME,
    FLUX3_KLEIN_ENGINE_ID,
    FLUX3_KLEIN_FAMILY_ID,
    FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT,
    FLUX3_KLEIN_REQUIRED_NODES,
    FLUX3_KLEIN_SD_FILENAME,
    FLUX3_KLEIN_SD_MODEL_ID,
    FLUX3_KLEIN_SD_SELECTION_ID,
    FLUX3_KLEIN_T2I_SYSTEM_PROMPT,
    FLUX3_KLEIN_UPSAMPLER_FILENAME,
    FLUX3_KLEIN_VAE_FILENAME,
)
from generation_studio.flux3_klein_workflows import (
    FLUX3_KLEIN_MAX_REFERENCES,
    Flux3KleinWorkflowError,
    bind_flux3_klein_image_graph,
    build_flux3_klein_graph,
    builtin_flux3_klein_workflow_definition,
    validate_flux3_klein_graph,
)
from generation_studio.image_workflows import ensure_builtin_image_workflows
from generation_studio.workflow import WorkflowRegistry


def _capabilities() -> ComfyCapabilities:
    classes = tuple(sorted(FLUX3_KLEIN_REQUIRED_NODES | {
        "CLIPTextEncode", "ConditioningZeroOut", "KSampler", "VAEDecode", "SaveImage", "LoadImage", "BatchImagesNode", "StringConcatenate", "PreviewAny",
    }))
    return ComfyCapabilities(
        server_version="0.41.3",
        object_info_hash="test",
        node_classes=classes,
        node_input_enums={
            "UNETLoader": {
                "unet_name": (
                    FLUX3_KLEIN_SD_FILENAME,
                    FLUX3_KLEIN_BASE_FILENAME,
                )
            },
            "CLIPLoader": {
                "clip_name": (FLUX3_KLEIN_ENCODER_FILENAME, FLUX3_KLEIN_UPSAMPLER_FILENAME),
                "type": (FLUX3_KLEIN_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (FLUX3_KLEIN_VAE_FILENAME,)},
            "KSampler": {
                "sampler_name": ("euler",),
                "scheduler": ("simple",),
            },
        },
        frontend_version="1.55.17",
        workflow_templates_version="0.11.87",
    )


def _selection(variant: str, mode: str) -> dict[str, object]:
    distilled = variant == "distilled"
    return {
        "model_id": FLUX3_KLEIN_SD_MODEL_ID if distilled else FLUX3_KLEIN_BASE_MODEL_ID,
        "image_model_selection_id": FLUX3_KLEIN_SD_SELECTION_ID if distilled else FLUX3_KLEIN_BASE_SELECTION_ID,
        "engine_id": FLUX3_KLEIN_ENGINE_ID,
        "family_id": FLUX3_KLEIN_FAMILY_ID,
        "workflow_binding": {
            "workflow": "builtin_flux3_klein",
            "variant": variant,
            "mode": mode,
        },
    }


@pytest.mark.parametrize(
    ("variant", "steps", "cfg"),
    (("distilled", 16, 1.0), ("base", 50, 3.5)),
)
def test_flux3_klein_registry_graph_and_defaults(variant: str, steps: int, cfg: float) -> None:
    definition = builtin_flux3_klein_workflow_definition(variant=variant)
    record = WorkflowRegistry().register(definition)
    graph = record.compiled_graph
    assert graph["2"]["inputs"]["type"] == "flux3"
    assert graph["6"]["class_type"] == "EmptyFlux2LatentImage"
    assert graph["7"]["inputs"]["steps"] == steps
    assert graph["7"]["inputs"]["cfg"] == cfg

    bound = bind_flux3_klein_image_graph(
        graph,
        selection=_selection(variant, "t2i"),
        capabilities=_capabilities(),
        settings={
            "positive_prompt": "a fox",
            "negative_prompt": "text",
            "seed": 7302,
            "width": 768,
            "height": 512,
            "denoise": 1.0,
        },
    )
    assert bound["7"]["inputs"]["seed"] == 7302
    assert bound["6"]["inputs"]["width"] == 768
    assert bound["6"]["inputs"]["height"] == 512
    assert bound["7"]["inputs"]["negative"] == ["5", 0]


def test_flux3_klein_graph_uses_official_textgenerate_and_defaults_on() -> None:
    graph = build_flux3_klein_graph(variant="base", mode="t2i")
    assert graph["10"]["class_type"] == "CLIPLoader"
    assert graph["10"]["inputs"]["clip_name"] == "__studio_flux3_klein_upsampler__"
    assert graph["12"]["class_type"] == "TextGenerate"
    assert graph["12"]["inputs"]["system_prompt"] == ["11", 0]
    assert graph["11"]["inputs"]["value"] == FLUX3_KLEIN_T2I_SYSTEM_PROMPT
    assert graph["14"]["inputs"]["switch"] is True
    assert graph["4"]["inputs"]["text"] == ["16", 0]
    assert graph["16"]["inputs"]["string_a"] == ["14", 0]

    bound = bind_flux3_klein_image_graph(
        graph,
        selection=_selection("base", "t2i"),
        capabilities=_capabilities(),
        settings={"positive_prompt": "a fox", "prompt_upsampling_enabled": False},
    )
    assert bound["14"]["inputs"]["switch"] is False
    assert bound["13"]["inputs"]["value"] == "a fox"
    assert bound["12"]["inputs"]["prompt"] == "a fox"
    assert bound["12"]["inputs"]["sampling_mode.seed"] == 0


def test_flux3_klein_edit_prompt_upsampler_receives_ordered_references() -> None:
    graph = build_flux3_klein_graph(variant="distilled", mode="image_edit")
    assert graph["11"]["inputs"]["value"] == FLUX3_KLEIN_IMAGE_EDIT_SYSTEM_PROMPT
    bound = bind_flux3_klein_image_graph(
        graph,
        selection=_selection("distilled", "image_edit"),
        capabilities=_capabilities(),
        settings={"positive_prompt": "edit"},
        reference_image_names=["studio/ref_0.png", "studio/ref_1.png"],
    )
    assert bound["12"]["inputs"]["image"] == ["15", 0]
    assert bound["15"]["inputs"] == {
        "images.image0": ["18", 0],
        "images.image1": ["19", 0],
    }
    assert bound["17"]["inputs"]["images.image0"] == ["18", 0]
    assert bound["17"]["inputs"]["images.image1"] == ["19", 0]
    assert bound["7"]["inputs"]["positive"] == ["17", 0]
    assert bound["7"]["inputs"]["negative"] == ["17", 1]


def test_flux3_klein_region_suffix_is_appended_after_prompt_upsampling() -> None:
    graph = build_flux3_klein_graph(variant="base", mode="image_edit")
    bound = bind_flux3_klein_image_graph(
        graph,
        selection=_selection("base", "image_edit"),
        capabilities=_capabilities(),
        settings={"positive_prompt": "move the flower"},
        reference_image_names=["studio/ref.png"],
        reference_asset_ids=["ast_source_01"],
        region_plan={
            "schema_version": 1,
            "kind": "edit",
            "target_aspect_ratio": "4:3",
            "regions": [
                {
                    "region_id": "flower",
                    "operation": "move",
                    "description": "red flower",
                    "source_asset_id": "ast_source_01",
                    "source_box": {"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4},
                    "target_box": {"x": 0.3, "y": 0.1, "width": 0.2, "height": 0.5},
                }
            ],
        },
    )
    assert bound["12"]["inputs"]["prompt"] == "move the flower"
    assert bound["16"]["inputs"]["string_a"] == ["14", 0]
    assert bound["16"]["inputs"]["string_b"].startswith("\n\nMove <flower>")
    assert bound["4"]["inputs"]["text"] == ["16", 0]


def test_flux3_klein_prompt_capture_node_survives_ten_dynamic_references() -> None:
    bound = bind_flux3_klein_image_graph(
        build_flux3_klein_graph(variant="base", mode="image_edit"),
        selection=_selection("base", "image_edit"),
        capabilities=_capabilities(),
        settings={"positive_prompt": "compose"},
        reference_image_names=[f"studio/ref_{index}.png" for index in range(10)],
    )
    assert bound["80"]["class_type"] == "PreviewAny"
    assert bound["80"]["inputs"]["source"] == ["16", 0]
    assert bound["20"]["class_type"] == "LoadImage"
    assert bound["27"]["class_type"] == "LoadImage"


def test_flux3_klein_profiles_expose_shared_explicit_2k_presets() -> None:
    assert [item.id for item in FLUX3_KLEIN_2K_PRESETS] == [
        "flux3_2k_square",
        "flux3_2k_landscape",
        "flux3_2k_portrait",
        "flux3_2k_wide",
        "flux3_2k_tall",
    ]
    assert [(item.width, item.height, item.aspect_ratio) for item in FLUX3_KLEIN_2K_PRESETS] == [
        (2048, 2048, "1:1"),
        (2048, 1536, "4:3"),
        (1536, 2048, "3:4"),
        (2048, 1152, "16:9"),
        (1152, 2048, "9:16"),
    ]


@pytest.mark.parametrize("count", (0, 1, FLUX3_KLEIN_MAX_REFERENCES))
def test_flux3_klein_reference_order_and_both_conditionings(count: int) -> None:
    graph = build_flux3_klein_graph(variant="base", mode="image_edit")
    names = [f"studio/ref_{index}.png" for index in range(count)]
    bound = bind_flux3_klein_image_graph(
        graph,
        selection=_selection("base", "image_edit"),
        capabilities=_capabilities(),
        settings={"positive_prompt": "edit"},
        reference_image_names=names,
    )
    assert bound["7"]["inputs"]["positive"] == ["17", 0]
    assert bound["7"]["inputs"]["negative"] == ["17", 1]
    assert bound["7"]["inputs"]["latent_image"] == ["6", 0]
    assert [bound["17"]["inputs"][f"images.image{index}"] for index in range(count)] == [
        [str(18 + index), 0] for index in range(count)
    ]


def test_flux3_klein_edit_dimensions_use_empty_flux_latent_not_first_reference_ratio() -> None:
    graph = build_flux3_klein_graph(variant="base", mode="image_edit")
    bound = bind_flux3_klein_image_graph(
        graph,
        selection=_selection("base", "image_edit"),
        capabilities=_capabilities(),
        settings={"positive_prompt": "edit", "width": 1536, "height": 768},
        reference_image_names=["studio/tall_ref.png"],
    )
    assert bound["6"]["inputs"] == {"width": 1536, "height": 768, "batch_size": 1}
    assert bound["7"]["inputs"]["latent_image"] == ["6", 0]
    assert bound["7"]["inputs"]["positive"] == ["17", 0]
    assert bound["7"]["inputs"]["negative"] == ["17", 1]
    assert bound["17"]["inputs"]["resolution"] == "resize"
    assert bound["17"]["inputs"]["resolution.megapixels"] == 1.0


@pytest.mark.parametrize("width", (65, 4112))
def test_flux3_klein_dimensions_fail_closed_to_catalog_contract(width: int) -> None:
    with pytest.raises(Flux3KleinWorkflowError):
        bind_flux3_klein_image_graph(
            build_flux3_klein_graph(variant="base"),
            selection=_selection("base", "t2i"),
            capabilities=_capabilities(),
            settings={"width": width, "height": 1024},
        )


@pytest.mark.parametrize(
    "references",
    (
        [f"studio/ref_{index}.png" for index in range(FLUX3_KLEIN_MAX_REFERENCES + 1)],
        ["studio/duplicate.png", "studio/duplicate.png"],
    ),
)
def test_flux3_klein_references_fail_closed(references: list[str]) -> None:
    with pytest.raises(Flux3KleinWorkflowError):
        bind_flux3_klein_image_graph(
            build_flux3_klein_graph(variant="base", mode="image_edit"),
            selection=_selection("base", "image_edit"),
            capabilities=_capabilities(),
            reference_image_names=references,
        )


def test_flux3_klein_rejects_unknown_reference_input_key() -> None:
    with pytest.raises(Flux3KleinWorkflowError):
        bind_flux3_klein_image_graph(
            build_flux3_klein_graph(variant="base", mode="image_edit"),
            selection=_selection("base", "image_edit"),
            capabilities=_capabilities(),
            reference_image_names={"images.image10": "studio/ref.png"},
        )


def test_flux3_klein_distilled_edit_rejects_text_negative_prompt() -> None:
    with pytest.raises(Flux3KleinWorkflowError, match="negative prompt"):
        bind_flux3_klein_image_graph(
            build_flux3_klein_graph(variant="distilled", mode="image_edit"),
            selection=_selection("distilled", "image_edit"),
            capabilities=_capabilities(),
            settings={"negative_prompt": "text"},
        )


def test_flux3_klein_rejects_typed_img2img_without_latent_support() -> None:
    with pytest.raises(Flux3KleinWorkflowError, match="image-to-image"):
        bind_flux3_klein_image_graph(
            build_flux3_klein_graph(variant="base"),
            selection=_selection("base", "t2i"),
            capabilities=_capabilities(),
            semantics={"image_to_image": {"asset_id": "ast_source_01"}},
        )


def test_flux3_klein_rejects_binding_variant_that_conflicts_with_exact_selection() -> None:
    forged = _selection("base", "t2i")
    forged["workflow_binding"] = {
        "workflow": "builtin_flux3_klein",
        "variant": "distilled",
        "mode": "t2i",
    }
    with pytest.raises(Flux3KleinWorkflowError):
        bind_flux3_klein_image_graph(
            build_flux3_klein_graph(variant="distilled", mode="t2i"),
            selection=forged,
            capabilities=_capabilities(),
        )


def test_flux3_klein_rejects_partial_selection_identity() -> None:
    with pytest.raises(Flux3KleinWorkflowError):
        bind_flux3_klein_image_graph(
            build_flux3_klein_graph(variant="base", mode="t2i"),
            selection={
                "model_id": FLUX3_KLEIN_BASE_MODEL_ID,
                "workflow_binding": {"workflow": "builtin_flux3_klein"},
            },
            capabilities=_capabilities(),
        )


def test_flux3_klein_public_graph_validator_rejects_variant_or_mode_mismatch() -> None:
    graph = build_flux3_klein_graph(variant="base", mode="t2i")
    validate_flux3_klein_graph(graph, variant="base", mode="t2i")
    with pytest.raises(Flux3KleinWorkflowError):
        validate_flux3_klein_graph(graph, variant="distilled", mode="t2i")
    with pytest.raises(Flux3KleinWorkflowError):
        validate_flux3_klein_graph(graph, variant="base", mode="image_edit")


@pytest.mark.parametrize(
    "family_id",
    (
        "builtin_flux3_klein",
        "builtin_flux3_klein_distilled_t2i",
        "builtin_flux3_klein_distilled_image_edit",
        "builtin_flux3_klein_base_t2i",
        "builtin_flux3_klein_base_image_edit",
    ),
)
def test_flux3_klein_ensure_accepts_only_canonical_topology_keys(family_id: str) -> None:
    result = asyncio.run(
        ensure_builtin_image_workflows(
            WorkflowRegistry(),
            family_id=family_id,
        )
    )
    assert result.definition.name.startswith("Generation Studio FLUX.3 Image Klein")


@pytest.mark.parametrize(
    "family_id",
    (
        "flux3_klein",
        "flux-3-klein",
        "foo_flux3_klein",
        "prefix_flux3-klein",
        "builtin-flux3-klein-base-image-edit",
        "builtin_flux3_klein_distilled",
    ),
)
def test_flux3_klein_ensure_rejects_legacy_or_partial_keys(family_id: str) -> None:
    with pytest.raises(Flux3KleinWorkflowError):
        asyncio.run(
            ensure_builtin_image_workflows(
                WorkflowRegistry(),
                family_id=family_id,
            )
        )
