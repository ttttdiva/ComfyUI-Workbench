from dataclasses import replace

import pytest
from generation_studio.anima_role_ref_kv import (
    REQUIRED_INPUTS,
    ROLE_REF_KV_MODES,
    ROLE_REF_KV_SDPOSE,
    ROLE_REF_KV_V2,
    ROLE_REF_KV_V3,
    ROLE_REF_KV_VARIANTS,
    SDPOSE_CHECKPOINT,
    inspect_role_ref_kv,
)
from generation_studio.image_workflows import (
    ImageWorkflowBindingError,
    bind_anima_image_graph,
    build_anima_image_graph,
)

from tests.anima_reference.test_kawai_migration import BASE, CAT, caps


def role_caps():
    base = caps()
    extra = {
        "CheckpointLoaderSimple": {"ckpt_name"},
        "ResizeImageMaskNode": {"input", "resize_type", "scale_method"},
        "SDPoseKeypointExtractor": {"model", "vae", "image", "batch_size"},
        "SDPoseDrawKeypoints": {
            "keypoints",
            "draw_body",
            "draw_hands",
            "draw_face",
            "draw_feet",
            "stick_width",
            "face_point_size",
            "score_threshold",
            "draw_head",
        },
    }
    inputs = {**base.node_inputs, **REQUIRED_INPUTS, **extra}
    return replace(
        base,
        node_classes=tuple(set(base.node_classes) | set(inputs)),
        node_inputs=inputs,
        node_input_enums={
            **base.node_input_enums,
            "CheckpointLoaderSimple": {"ckpt_name": (SDPOSE_CHECKPOINT,)},
            "AnimaRoleRefKVApply": {
                "adapter": tuple(ROLE_REF_KV_VARIANTS.values()),
                "inject": ("cond only",),
                "sigma": ("auto",),
            },
        },
    )


def bind(mode, identity="identity.png", pose=None, checkpoint=BASE):
    return bind_anima_image_graph(
        build_anima_image_graph(),
        selection={
            "executor_kind": "comfy",
            "model_id": checkpoint,
            "provider_model_id": checkpoint,
        },
        settings={"reference_mode": mode},
        capabilities=role_caps(),
        reference_image_name=identity,
        pose_image_name=pose,
    )


@pytest.mark.parametrize("mode", sorted(ROLE_REF_KV_MODES))
def test_readiness_and_model_restriction(mode):
    assert inspect_role_ref_kv(role_caps(), mode, BASE).ready
    assert not inspect_role_ref_kv(role_caps(), mode, CAT).ready
    broken = replace(role_caps(), node_input_enums={})
    assert not inspect_role_ref_kv(broken, mode, BASE).ready


@pytest.mark.parametrize(
    "mode,pose",
    [
        (ROLE_REF_KV_V2, None),
        (ROLE_REF_KV_V3, None),
        (ROLE_REF_KV_V3, "pose.png"),
        (ROLE_REF_KV_SDPOSE, "pose.png"),
    ],
)
def test_bind_modes(mode, pose):
    graph = bind(mode, pose=pose)
    apply = next(n for n in graph.values() if n["class_type"] == "AnimaRoleRefKVApply")
    assert apply["inputs"]["adapter"] == ROLE_REF_KV_VARIANTS[mode]
    assert apply["inputs"]["inject"] == "cond only"
    assert graph["6"]["class_type"] == "EmptySD3LatentImage"
    assert ("pose_image" in apply["inputs"]) == (pose is not None)
    assert any(n["class_type"] == "SDPoseKeypointExtractor" for n in graph.values()) == (
        mode == ROLE_REF_KV_SDPOSE
    )


@pytest.mark.parametrize(
    "mode,identity,pose",
    [
        (ROLE_REF_KV_V2, None, None),
        (ROLE_REF_KV_V2, "a.png", "p.png"),
        (ROLE_REF_KV_SDPOSE, "a.png", None),
    ],
)
def test_invalid_asset_combinations(mode, identity, pose):
    with pytest.raises(ImageWorkflowBindingError):
        bind(mode, identity, pose)


def test_lora_is_applied_before_role_reference():
    from generation_studio.comfy import comfy_lora_adapter_id

    capability = role_caps()
    capability = replace(
        capability,
        node_classes=tuple(set(capability.node_classes) | {"LoraLoaderModelOnly"}),
        node_input_enums={
            **capability.node_input_enums,
            "LoraLoaderModelOnly": {"lora_name": ("ordinary.safetensors",)},
        },
    )
    graph = bind_anima_image_graph(
        build_anima_image_graph(),
        selection={"executor_kind": "comfy", "model_id": BASE, "provider_model_id": BASE},
        settings={
            "reference_mode": ROLE_REF_KV_V3,
            "lora_1_id": comfy_lora_adapter_id("ordinary.safetensors"),
        },
        capabilities=capability,
        reference_image_name="identity.png",
    )
    apply = next(n for n in graph.values() if n["class_type"] == "AnimaRoleRefKVApply")
    assert graph[apply["inputs"]["model"][0]]["class_type"] == "LoraLoaderModelOnly"

def test_catalog_and_graph_keep_snapref_v2s_and_role_ref_kv_independent():
    from generation_studio.image_catalog import ImageCatalogRegistry, deterministic_image_id
    from generation_studio.snapref import V2S_MODE
    from tests.anima_reference.test_snapref_contract import snap_v2s_caps

    role = role_caps()
    snap = snap_v2s_caps()
    combined = replace(
        role,
        node_classes=tuple(set(role.node_classes) | set(snap.node_classes)),
        node_inputs={**role.node_inputs, **snap.node_inputs},
        node_input_enums={**role.node_input_enums, **snap.node_input_enums},
    )
    selected_id = deterministic_image_id("ims", f"comfyui-local:anima-base-v1:{BASE}")
    selected = next(item for item in ImageCatalogRegistry(capabilities=combined).snapshot().selections
                    if item.image_model_selection_id == selected_id)
    modes = {option.option_id for control in selected.controls
             if control.control_id == "reference_mode" for option in control.options}
    assert ROLE_REF_KV_MODES | {V2S_MODE} <= modes
    assert selected.max_input_assets == selected.max_reference_assets == 8
    assert "pose_structure" in selected.supported_attachment_roles
    selection = {"executor_kind": "comfy", "model_id": BASE, "provider_model_id": BASE}
    snap_graph = bind_anima_image_graph(
        build_anima_image_graph(), selection=selection,
        settings={"reference_mode": V2S_MODE}, capabilities=combined,
        reference_image_names=("a.png", "b.png"),
    )
    assert any(n["class_type"] == "SnapRefSimple" for n in snap_graph.values())
    assert not any(n["class_type"] == "AnimaRoleRefKVApply" for n in snap_graph.values())
    role_graph = bind_anima_image_graph(
        build_anima_image_graph(), selection=selection,
        settings={"reference_mode": ROLE_REF_KV_SDPOSE}, capabilities=combined,
        reference_image_name="identity.png", pose_image_name="pose.png",
    )
    assert any(n["class_type"] == "AnimaRoleRefKVApply" for n in role_graph.values())
    assert not any(n["class_type"] == "SnapRefSimple" for n in role_graph.values())
