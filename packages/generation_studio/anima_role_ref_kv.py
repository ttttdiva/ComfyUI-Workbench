"""Anima Role Ref KV の固定 variant と live schema の検査。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

OFFICIAL_REVISION = "b5ee1a0b990777d6a3ed383850dff3803771683d"
CLKARA_REVISION = "30946eb143950a298fc4a5f7d710d26cff025592"
ROLE_REF_KV_V2 = "anima_role_ref_kv_v2"
ROLE_REF_KV_V3 = "anima_role_ref_kv_v3"
ROLE_REF_KV_SDPOSE = "anima_role_ref_kv_sdpose"
ROLE_REF_KV_VARIANTS = {
    ROLE_REF_KV_V2: "anima-role-ref-kv-v2.0.safetensors",
    ROLE_REF_KV_V3: "anima-role-ref-kv-v3.0.safetensors",
    ROLE_REF_KV_SDPOSE: "Anima-v3-SDPose-Complex-00180-ComfyUI.safetensors",
}
ROLE_REF_KV_EXPECTED_SHA256 = {
    ROLE_REF_KV_V2: "94194fdcaa2664f33f3c6ecb4ad41884c7d11061534f7e429bccf6e37bfb5b7b",
    ROLE_REF_KV_V3: "d5e50bd4704958b476f6cebb2584f669e0f42a2b37dc5f061a50bdf6a82047b2",
    ROLE_REF_KV_SDPOSE: "9c9bb702b3fc6b102c24c1ac91481fecfe9e7754ec5a3e155173bf7aac3e5fa2",
}
ROLE_REF_KV_MODES = frozenset(ROLE_REF_KV_VARIANTS)
ROLE_REF_KV_IMAGE_SUFFIXES = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}
SDPOSE_CHECKPOINT = "sdpose_wholebody_fp16.safetensors"
SDPOSE_CHECKPOINT_REVISION = "acb43fbe8142b54d9ebd52b720b81dd4e14c8d81"
SDPOSE_CHECKPOINT_SHA256 = "63d01f9a7494560693b24767f4469d59c9d3266b31ff0a253e74d1e611442721"
SDPOSE_CHECKPOINT_SIZE = 1916645792
BASE_FILENAME = "anima-base-v1.0.safetensors"
REQUIRED_INPUTS = {
    "LoadImage": frozenset({"image"}),
    "EmptySD3LatentImage": frozenset({"width", "height", "batch_size"}),
    "ModelSamplingSD3": frozenset({"model", "shift"}),
    "AnimaRoleRefKVApply": frozenset(
        {
            "model",
            "vae",
            "adapter",
            "inject",
            "ref_megapixels",
            "sigma",
            "image",
            "strength",
            "pose_image",
        }
    ),
}


@dataclass(frozen=True)
class RoleRefKVReadiness:
    ready: bool
    reason: str
    message: str
    adapter_name: str | None = None
    pose_checkpoint_name: str | None = None


def inspect_role_ref_kv(capabilities: Any, mode: str, checkpoint: str) -> RoleRefKVReadiness:
    """固定 profile、node schema、enum のすべてが一致した場合だけ利用可能。"""

    def unavailable(reason: str, message: str) -> RoleRefKVReadiness:
        return RoleRefKVReadiness(False, reason, message)

    if not isinstance(mode, str) or mode not in ROLE_REF_KV_VARIANTS:
        return unavailable("role_ref_kv_variant_unknown", "Unsupported Role Ref KV variant.")
    if (
        not isinstance(checkpoint, str)
        or checkpoint.replace("\\", "/").split("/")[-1] != BASE_FILENAME
    ):
        return unavailable("role_ref_kv_model_unsupported", "Role Ref KV requires Anima Base v1.0.")
    if getattr(capabilities, "available", False) is not True:
        return unavailable("role_ref_kv_inventory_unavailable", "ComfyUI inventory is unavailable.")
    classes = getattr(capabilities, "node_classes", ())
    inputs = getattr(capabilities, "node_inputs", {}) or {}
    enums = getattr(capabilities, "node_input_enums", {}) or {}
    if (
        not isinstance(classes, (tuple, list, set, frozenset))
        or not isinstance(inputs, Mapping)
        or not isinstance(enums, Mapping)
    ):
        return unavailable(
            "role_ref_kv_schema_unavailable", "Role Ref KV input schema is unavailable."
        )
    for node, required in REQUIRED_INPUTS.items():
        actual = inputs.get(node, ())
        if (
            node not in classes
            or not isinstance(actual, (tuple, list, set, frozenset))
            or not required.issubset(actual)
        ):
            return unavailable(
                "role_ref_kv_schema_unavailable", f"Compatible {node} inputs are unavailable."
            )
    fields = enums.get("AnimaRoleRefKVApply", {})
    if not isinstance(fields, Mapping):
        return unavailable("role_ref_kv_schema_unavailable", "Role Ref KV enums are unavailable.")
    for field, value in (
        ("adapter", ROLE_REF_KV_VARIANTS[mode]),
        ("inject", "cond only"),
        ("sigma", "auto"),
    ):
        options = fields.get(field, ())
        if not isinstance(options, (tuple, list)) or value not in options:
            return unavailable(
                "role_ref_kv_enum_unavailable",
                f"Required Role Ref KV {field} option is unavailable.",
            )
    pose_checkpoint = None
    if mode == ROLE_REF_KV_SDPOSE:
        pose = inspect_sdpose(capabilities)
        if not pose.ready:
            return pose
        pose_checkpoint = pose.pose_checkpoint_name
    return RoleRefKVReadiness(
        True, "", "Role Ref KV is available.", ROLE_REF_KV_VARIANTS[mode], pose_checkpoint
    )


def inspect_sdpose(capabilities: Any) -> RoleRefKVReadiness:
    """SDPoseのノードとチェックポイントを検査する。"""
    classes = getattr(capabilities, "node_classes", ())
    inputs = getattr(capabilities, "node_inputs", {}) or {}
    enums = getattr(capabilities, "node_input_enums", {}) or {}
    requirements = {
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
    if (
        getattr(capabilities, "available", False) is not True
        or not isinstance(classes, (tuple, list, set, frozenset))
        or not isinstance(inputs, Mapping)
        or not isinstance(enums, Mapping)
    ):
        return RoleRefKVReadiness(
            False, "sdpose_schema_unavailable", "SDPose inventory is unavailable."
        )
    for node, required in requirements.items():
        actual = inputs.get(node, ())
        if (
            node not in classes
            or not isinstance(actual, (tuple, list, set, frozenset))
            or not required.issubset(actual)
        ):
            return RoleRefKVReadiness(
                False, "sdpose_schema_unavailable", f"Compatible {node} inputs are unavailable."
            )
    fields = enums.get("CheckpointLoaderSimple", {})
    names = fields.get("ckpt_name", ()) if isinstance(fields, Mapping) else ()
    matches = (
        [
            name
            for name in names
            if isinstance(name, str) and name.replace("\\", "/").split("/")[-1] == SDPOSE_CHECKPOINT
        ]
        if isinstance(names, (tuple, list))
        else []
    )
    if len(matches) != 1:
        return RoleRefKVReadiness(
            False,
            "sdpose_checkpoint_unavailable",
            "The exact SDPose checkpoint is missing or ambiguous.",
        )
    return RoleRefKVReadiness(True, "", "SDPose is available.", pose_checkpoint_name=matches[0])


def add_sdpose_chain(
    graph: dict[str, Any], *, image_ref: list[Any], checkpoint_name: str
) -> list[Any]:
    """SDPoseの前処理を追加し画像出力を返す。"""
    ids = (str(i) for i in range(10, 10000) if str(i) not in graph)
    loader, resize, extractor, draw = (next(ids) for _ in range(4))
    graph[loader] = {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": checkpoint_name},
    }
    graph[resize] = {
        "class_type": "ResizeImageMaskNode",
        "inputs": {
            "input": image_ref,
            "resize_type": "scale longer dimension",
            "resize_type.longer_size": 1024,
            "scale_method": "area",
        },
    }
    graph[extractor] = {
        "class_type": "SDPoseKeypointExtractor",
        "inputs": {
            "model": [loader, 0],
            "vae": [loader, 2],
            "image": [resize, 0],
            "batch_size": 16,
        },
    }
    graph[draw] = {
        "class_type": "SDPoseDrawKeypoints",
        "inputs": {
            "keypoints": [extractor, 0],
            "draw_body": True,
            "draw_hands": True,
            "draw_face": True,
            "draw_feet": True,
            "stick_width": 4,
            "face_point_size": 2,
            "score_threshold": 0.5,
            "draw_head": True,
        },
    }
    return [draw, 0]
