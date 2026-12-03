from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from generation_studio.comfy import ComfyModelPatchAttestation
from generation_studio.image_workflows import (
    ANIMA_INPAINT_PATCH_FILENAME,
    ANIMA_INPAINT_PATCH_SHA256,
    ANIMA_RUNTIME_BINDINGS,
    ImageWorkflowBindingError,
    bind_anima_body_repair_graph,
    bind_anima_image_graph,
    build_anima_image_graph,
)
from PIL import Image

from tests.backend.test_body_repair_revision_contract import (
    _anima_selection,
    _body_graph_capabilities,
)


def _attestation() -> ComfyModelPatchAttestation:
    return ComfyModelPatchAttestation(
        model_patch_name=ANIMA_INPAINT_PATCH_FILENAME,
        sha256=ANIMA_INPAINT_PATCH_SHA256,
        cond_in_channels=4,
        inpaint_masked_input=True,
    )


def _bind_body_graph(
    capabilities: Any | None = None,
    *,
    structure_guide_enabled: bool = False,
) -> dict[str, Any]:
    return bind_anima_body_repair_graph(
        build_anima_image_graph(),
        selection=_anima_selection(),
        settings={
            "positive_prompt": "repair",
            "negative_prompt": "blurry",
            "width": 768,
            "height": 512,
            "seed": 7302,
            "steps": 30,
            "cfg": 4.0,
            "sampler_name": "euler",
            "scheduler": "normal",
        },
        capabilities=capabilities or _body_graph_capabilities(),
        runtime_bindings=ANIMA_RUNTIME_BINDINGS,
        source_image_name="source.png",
        binary_mask_image_name="binary-mask.png",
        soft_mask_image_name="soft-mask.png",
        inpaint_patch_attestation=_attestation(),
        repair_strength=1.0,
        denoise=0.65,
        structure_guide_enabled=structure_guide_enabled,
        structure_image_name="structure.png" if structure_guide_enabled else None,
        structure_strength=0.55,
    )


def test_body_repair_boundary_graph_uses_binary_noise_and_soft_composite_masks() -> None:
    graph = _bind_body_graph()

    assert graph["26"]["inputs"] == {
        "samples": ["25", 0],
        "mask": ["22", 0],
    }
    assert graph["32"] == {
        "class_type": "ImageCompositeMasked",
        "inputs": {
            "destination": ["20", 0],
            "source": ["8", 0],
            "mask": ["24", 0],
            "x": 0,
            "y": 0,
            "resize_source": False,
        },
    }
    assert graph["9"]["inputs"]["images"] == ["32", 0]

    # The body graph's model, prompt, dimensions and generation controls stay
    # bound through the existing Anima contract.
    assert graph["1"]["inputs"]["unet_name"] == "anima-base-v1.0.safetensors"
    assert graph["2"]["inputs"]["clip_name"] == "qwen_3_06b_base.safetensors"
    assert graph["3"]["inputs"]["vae_name"] == "qwen_image_vae.safetensors"
    assert graph["4"]["inputs"]["text"] == "repair"
    assert graph["5"]["inputs"]["text"] == "blurry"
    assert graph["6"]["inputs"]["width"] == 768
    assert graph["6"]["inputs"]["height"] == 512
    assert graph["7"]["inputs"]["seed"] == 7302
    assert graph["7"]["inputs"]["denoise"] == 0.65


def test_body_repair_boundary_requires_composite_capability() -> None:
    capabilities = _body_graph_capabilities()
    missing_composite = replace(
        capabilities,
        node_classes=tuple(
            node for node in capabilities.node_classes if node != "ImageCompositeMasked"
        ),
    )

    with pytest.raises(ImageWorkflowBindingError) as caught:
        _bind_body_graph(missing_composite)

    assert caught.value.code == "unsupported_reference_mode"
    assert "ImageCompositeMasked" in str(caught.value)


@pytest.mark.parametrize("structure_guide_enabled", [False, True])
def test_body_repair_structure_toggle_preserves_boundary_graph(
    structure_guide_enabled: bool,
) -> None:
    graph = _bind_body_graph(structure_guide_enabled=structure_guide_enabled)

    assert graph["26"]["inputs"]["mask"] == ["22", 0]
    assert graph["32"]["inputs"]["destination"] == ["20", 0]
    assert graph["32"]["inputs"]["source"] == ["8", 0]
    assert graph["32"]["inputs"]["mask"] == ["24", 0]
    assert graph["9"]["inputs"]["images"] == ["32", 0]
    if structure_guide_enabled:
        assert graph["29"]["inputs"]["image"] == "structure.png"
        assert graph["31"]["inputs"]["model"] == ["28", 0]
    else:
        assert "29" not in graph
        assert "30" not in graph
        assert "31" not in graph


def test_normal_anima_graph_remains_the_nine_node_text_to_image_graph() -> None:
    graph = bind_anima_image_graph(
        build_anima_image_graph(),
        selection=_anima_selection(),
        settings={
            "positive_prompt": "normal",
            "negative_prompt": "blurry",
            "width": 768,
            "height": 512,
            "seed": 7302,
            "sampler_name": "euler",
            "scheduler": "normal",
        },
        capabilities=_body_graph_capabilities(),
        runtime_bindings=ANIMA_RUNTIME_BINDINGS,
    )

    assert set(graph) == {str(index) for index in range(1, 10)}
    assert graph["7"]["inputs"]["latent_image"] == ["6", 0]
    assert graph["9"]["inputs"]["images"] == ["8", 0]


def test_pillow_cpu_composite_oracle_preserves_source_and_blends_soft_boundary() -> None:
    source = Image.frombytes("RGB", (3, 1), bytes((10, 20, 30, 40, 50, 60, 70, 80, 90)))
    generated = Image.frombytes("RGB", (3, 1), bytes((110, 120, 130, 140, 150, 160, 210, 220, 230)))
    mask = Image.frombytes("L", (3, 1), bytes((0, 255, 128)))

    result = Image.composite(generated, source, mask)

    assert result.getpixel((0, 0)) == source.getpixel((0, 0))
    assert result.getpixel((1, 0)) == generated.getpixel((1, 0))
    assert result.getpixel((2, 0)) == tuple(
        (generated.getpixel((2, 0))[channel] * 128
         + source.getpixel((2, 0))[channel] * 127) // 255
        for channel in range(3)
    )
