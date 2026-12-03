"""Focused contract tests for optional image graph quality passes."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient
from generation_studio.comfy import (
    ComfyCapabilities,
    comfy_checkpoint_model_id,
    comfy_lora_adapter_id,
)
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.image_catalog import ImageCatalogRegistry
from generation_studio.image_quality import (
    ImageQualityBindingError,
    ImageQualitySettings,
    PIXEL_HIRES_UPSCALE_METHOD,
    apply_image_quality_passes,
    controlnet_model_options,
    default_controlnet_model_id,
    image_quality_availability,
    image_quality_controls,
)
from generation_studio.image_semantics import ImageCharacterPrompt, ImageGenerationSemantics
from generation_studio.image_workflows import (
    ImageWorkflowBindingError,
    SDXL_RUNTIME_BINDINGS,
    bind_image_execution_graph,
    build_anima_image_graph,
    build_sdxl_image_graph,
)
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage

from apps.api.main import create_app
from apps.worker.runner import StudioWorker, WorkerConfig

CHECKPOINT = "models/fixture.safetensors"


def _capabilities(*, optional: bool = True) -> ComfyCapabilities:
    node_classes = [
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    ]
    node_inputs: dict[str, tuple[str, ...]] = {
        "CheckpointLoaderSimple": ("ckpt_name",),
        "CLIPTextEncode": ("text", "clip"),
        "EmptyLatentImage": ("width", "height", "batch_size"),
        "KSampler": ("model", "positive", "negative", "latent_image", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"),
        "VAEDecode": ("samples", "vae"),
        "SaveImage": ("filename_prefix", "images"),
    }
    enums: dict[str, dict[str, tuple[str, ...]]] = {
        "CheckpointLoaderSimple": {"ckpt_name": (CHECKPOINT,)},
        "KSampler": {"sampler_name": ("euler",), "scheduler": ("normal",)},
    }
    if optional:
        node_classes.extend(
            [
                "LatentUpscaleBy",
                "LoadImage",
                "ControlNetLoader",
                "ControlNetApplyAdvanced",
                "OpenposePreprocessor",
                "DWPreprocessor",
                "DepthAnythingV2Preprocessor",
                "FaceDetailer",
                "HandDetailer",
                "UltralyticsDetectorProvider",
            ]
        )
        node_inputs.update(
            {
                "LatentUpscaleBy": ("samples", "upscale_method", "scale_by"),
                "LoadImage": ("image",),
                "ControlNetLoader": ("control_net_name",),
                "ControlNetApplyAdvanced": ("positive", "negative", "control_net", "image", "strength", "start_percent", "end_percent", "vae"),
                "OpenposePreprocessor": ("image", "resolution", "detect_body", "detect_hand", "detect_face", "scale_stick_for_xinsr_cn"),
                "DWPreprocessor": ("image", "resolution", "detect_body", "detect_hand", "detect_face", "bbox_detector", "pose_estimator", "scale_stick_for_xinsr_cn"),
                "DepthAnythingV2Preprocessor": ("image", "ckpt_name", "resolution"),
                "FaceDetailer": ("image", "model", "clip", "vae", "positive", "negative", "bbox_detector", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"),
                "HandDetailer": ("image", "model", "clip", "vae", "positive", "negative", "bbox_detector", "seed", "steps", "cfg", "sampler_name", "scheduler", "denoise"),
                "UltralyticsDetectorProvider": ("model_name",),
            }
        )
        enums.update(
            {
                "LatentUpscaleBy": {"upscale_method": ("bislerp",)},
                "ControlNetLoader": {"control_net_name": ("control/CN-anytest4_illustrious2_A.safetensors", "control/openpose.safetensors")},
                "UltralyticsDetectorProvider": {"model_name": ("bbox/face_yolov8m.pt", "hand/hand_yolov8m.pt")},
                "OpenposePreprocessor": {
                    "detect_hand": ("enable", "disable"), "detect_body": ("enable", "disable"), "detect_face": ("enable", "disable"), "scale_stick_for_xinsr_cn": ("disable", "enable"),
                },
                "DWPreprocessor": {
                    "detect_hand": ("enable", "disable"), "detect_body": ("enable", "disable"), "detect_face": ("enable", "disable"), "bbox_detector": ("None", "yolox_l.torchscript.pt", "yolox_l.onnx", "yolo_nas_l_fp16.onnx", "yolo_nas_m_fp16.onnx", "yolo_nas_s_fp16.onnx"), "pose_estimator": ("dw-ll_ucoco_384_bs5.torchscript.pt", "dw-ll_ucoco_384.onnx", "dw-ll_ucoco.onnx"), "scale_stick_for_xinsr_cn": ("disable", "enable"),
                },
                "DepthAnythingV2Preprocessor": {"ckpt_name": ("depth_anything_v2_vitg.pth", "depth_anything_v2_vitl.pth", "depth_anything_v2_vitb.pth", "depth_anything_v2_vits.pth")},
            }
        )
    return ComfyCapabilities(
        server_version="fixture",
        object_info_hash="f" * 64,
        node_classes=tuple(node_classes),
        node_inputs=node_inputs,
        node_input_enums=enums,
    )


def _selection(capabilities: ComfyCapabilities) -> dict[str, object]:
    return {
        "executor_kind": "comfy",
        "image_model_selection_id": "ims_fixture",
        "model_id": comfy_checkpoint_model_id(CHECKPOINT),
        "provider_model_id": CHECKPOINT,
        "settings": {},
    }


def _pixel_hires_capabilities(*, latent: bool = True) -> ComfyCapabilities:
    base = _capabilities()
    node_classes = tuple(
        node
        for node in base.node_classes
        if latent or node != "LatentUpscaleBy"
    ) + ("ImageScaleBy", "VAEEncode")
    node_inputs = {
        **base.node_inputs,
        "ImageScaleBy": ("image", "upscale_method", "scale_by"),
        "VAEEncode": ("pixels", "vae"),
    }
    if not latent:
        node_inputs.pop("LatentUpscaleBy", None)
    enums = {
        **base.node_input_enums,
        "ImageScaleBy": {"upscale_method": (PIXEL_HIRES_UPSCALE_METHOD,)},
    }
    if not latent:
        enums.pop("LatentUpscaleBy", None)
    return replace(
        base,
        node_classes=node_classes,
        node_inputs=node_inputs,
        node_input_enums=enums,
    )


def _regional_refine_capabilities() -> ComfyCapabilities:
    base = _capabilities()
    impact_inputs = {
        "ToBasicPipe": ("model", "clip", "vae", "positive", "negative"),
        "KSamplerAdvancedProvider": ("cfg", "sampler_name", "scheduler", "sigma_factor", "basic_pipe"),
        "RegionalPrompt": ("mask", "advanced_sampler"),
        "CombineRegionalPrompts": ("regional_prompts1",),
        "RegionalSamplerAdvanced": (
            "add_noise", "noise_seed", "steps", "start_at_step", "end_at_step",
            "overlap_factor", "restore_latent", "return_with_leftover_noise", "latent_image",
            "base_sampler", "regional_prompts", "additional_mode", "additional_sampler",
            "additional_sigma_ratio",
        ),
        "ConditioningSetMask": ("conditioning", "mask", "strength", "set_cond_area"),
        "SolidMask": ("value", "width", "height"),
        "MaskComposite": ("destination", "source", "x", "y", "operation"),
    }
    impact_enums = {
        "KSamplerAdvancedProvider": {
            "sampler_name": ("euler",),
            "scheduler": ("normal",),
        },
        "RegionalSamplerAdvanced": {
            "additional_mode": ("DISABLE", "ratio additional", "ratio between"),
            "additional_sampler": ("AUTO", "euler"),
        },
    }
    impact_inputs["MaskComposite"] = ("destination", "source", "x", "y", "operation")
    return replace(
        base,
        node_classes=(*base.node_classes, *impact_inputs),
        node_inputs={**base.node_inputs, **impact_inputs},
        node_input_enums={**base.node_input_enums, **impact_enums},
    )


class _RegionalCapabilitiesAdapter:
    def __init__(self, capabilities: ComfyCapabilities) -> None:
        self._capabilities = capabilities

    async def capabilities(self) -> ComfyCapabilities:
        return self._capabilities


def test_quality_controls_use_flat_keys_and_opaque_controlnet_ids() -> None:
    capabilities = _capabilities()
    controls = image_quality_controls(capabilities)
    keys = {item["control_id"] for item in controls}
    assert {"hires_enabled", "controlnet_enabled", "controlnet_model_id", "controlnet_preprocessor", "face_detailer_enabled", "hand_detailer_enabled"} <= keys
    assert default_controlnet_model_id(capabilities) == controls[7]["default"]
    options = controlnet_model_options(capabilities)
    assert options and all(item["option_id"].startswith("cnm_") for item in options)
    assert all("AnyTest" not in item["option_id"] for item in options)


def test_regional_refine_availability_projects_live_impact_contract_only_for_sdxl() -> None:
    capabilities = _regional_refine_capabilities()
    sdxl = image_quality_availability(capabilities, workflow_kind="sdxl")
    assert sdxl["regional_local_refine"].available is True
    assert "regional_local_refine_enabled" in {item["control_id"] for item in image_quality_controls(capabilities, workflow_kind="sdxl")}

    anima = image_quality_availability(capabilities, workflow_kind="anima")
    assert anima["regional_local_refine"].available is False
    assert anima["regional_local_refine"].issues == ("unsupported_feature_combination",)
    assert "regional_local_refine_enabled" not in {item["control_id"] for item in image_quality_controls(capabilities, workflow_kind="anima")}

    incomplete = replace(
        capabilities,
        node_classes=tuple(node for node in capabilities.node_classes if node != "RegionalSamplerAdvanced"),
    )
    unavailable = image_quality_availability(incomplete, workflow_kind="sdxl")["regional_local_refine"]
    assert unavailable.available is False
    assert unavailable.issues == ("required_node_missing",)
    assert unavailable.reason == "required_node_missing:RegionalSamplerAdvanced"


def test_quality_disabled_keeps_standard_graph_content() -> None:
    capabilities = _capabilities(optional=False)
    original = build_sdxl_image_graph()
    bound = bind_image_execution_graph(original, selection=_selection(capabilities), capabilities=capabilities)
    expected = json.loads(json.dumps(original))
    expected["1"]["inputs"]["ckpt_name"] = CHECKPOINT
    assert json.dumps(bound, sort_keys=True) == json.dumps(expected, sort_keys=True)
    assert set(bound) == set(original)
    assert all(node["class_type"] not in {"LatentUpscaleBy", "ControlNetLoader", "FaceDetailer", "HandDetailer"} for node in bound.values())


def test_sdxl_quality_order_is_controlnet_hires_face_hand() -> None:
    capabilities = _capabilities()
    model_id = default_controlnet_model_id(capabilities)
    assert model_id is not None
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        settings={
            "controlnet_enabled": True,
            "controlnet_model_id": model_id,
            "controlnet_preprocessor": "openpose",
            "hires_enabled": True,
            "hires_steps": 8,
            "face_detailer_enabled": True,
            "hand_detailer_enabled": True,
        },
        reference_image_name="pose-structure.png",
    )
    classes = [node["class_type"] for node in graph.values()]
    assert classes.index("ControlNetApplyAdvanced") < classes.index("LatentUpscaleBy")
    assert classes.index("LatentUpscaleBy") < classes.index("FaceDetailer") < classes.index("HandDetailer")
    assert graph["7"]["inputs"]["images"] == [str(max(int(key) for key in graph if str(key).isdigit())), 0]
    assert any(node.get("inputs", {}).get("image") == "pose-structure.png" for node in graph.values() if node["class_type"] == "LoadImage")


@pytest.mark.parametrize(
    "option, class_name, expected",
    (
        ("openpose", "OpenposePreprocessor", {"detect_hand": "enable", "detect_body": "enable", "detect_face": "enable", "resolution": 512, "scale_stick_for_xinsr_cn": "disable"}),
        ("dwpose", "DWPreprocessor", {"detect_hand": "enable", "detect_body": "enable", "detect_face": "enable", "resolution": 512, "bbox_detector": "yolox_l.onnx", "pose_estimator": "dw-ll_ucoco_384_bs5.torchscript.pt", "scale_stick_for_xinsr_cn": "disable"}),
        ("depth", "DepthAnythingV2Preprocessor", {"ckpt_name": "depth_anything_v2_vitl.pth", "resolution": 512}),
    ),
)
def test_controlnet_preprocessors_bind_source_contract_defaults(option, class_name, expected) -> None:
    capabilities = _capabilities()
    model_id = default_controlnet_model_id(capabilities)
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        settings={"controlnet_enabled": True, "controlnet_model_id": model_id, "controlnet_preprocessor": option},
        reference_image_name="pose-structure.png",
    )
    preprocessor = next(node for node in graph.values() if node["class_type"] == class_name)
    assert preprocessor["inputs"] == {"image": [next(key for key, node in graph.items() if node["class_type"] == "LoadImage"), 0], **expected}


def test_preprocessor_node_presence_without_exact_input_contract_is_unavailable() -> None:
    capabilities = _capabilities()
    incomplete = replace(
        capabilities,
        node_inputs={**capabilities.node_inputs, "OpenposePreprocessor": ("image",)},
        node_input_enums={**capabilities.node_input_enums, "OpenposePreprocessor": {}},
    )
    availability = image_quality_availability(incomplete)
    assert availability["controlnet_preprocessor_openpose"].available is False
    assert "contract" in availability["controlnet_preprocessor_openpose"].reason


def test_face_detailer_requires_explicit_face_detector_model() -> None:
    capabilities = _capabilities()
    detector_only = replace(
        capabilities,
        node_input_enums={**capabilities.node_input_enums, "UltralyticsDetectorProvider": {"model_name": ("bbox/person_yolov8m.pt", "hand/hand_yolov8m.pt")}},
    )
    assert image_quality_availability(detector_only)["face_detailer"].available is False
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=_selection(detector_only),
            capabilities=detector_only,
            settings={"face_detailer_enabled": True},
        )
    assert error.value.code == "model_missing"


def test_regional_lora_hires_preserves_model_conditioning_and_seed_edges() -> None:
    base = _capabilities()
    node_inputs = dict(base.node_inputs)
    node_inputs["LoraLoaderModelOnly"] = ("model", "lora_name", "strength_model")
    enums = dict(base.node_input_enums)
    enums["LoraLoaderModelOnly"] = {"lora_name": ("styles/live.safetensors",)}
    capabilities = replace(
        base,
        node_classes=(*base.node_classes, "ConditioningSetAreaPercentage", "ConditioningCombine", "LoraLoaderModelOnly"),
        node_inputs=node_inputs,
        node_input_enums=enums,
    )
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        semantics=ImageGenerationSemantics(characters=(ImageCharacterPrompt(prompt="neutral character"),)),
        settings={
            "lora_1_id": comfy_lora_adapter_id("styles/live.safetensors"),
            "lora_1_strength": 0.8,
            "hires_enabled": True,
            "hires_steps": 9,
            "seed": 4242,
        },
    )
    hires = next(node for node in graph.values() if node["class_type"] == "LatentUpscaleBy")
    hires_sampler = next(node for node in graph.values() if node["class_type"] == "KSampler" and node is not graph["5"])
    assert hires["inputs"]["samples"] == ["5", 0]
    assert hires_sampler["inputs"]["model"] == ["__studio_image_lora_1", 0]
    assert hires_sampler["inputs"]["seed"] == 4242
    assert hires_sampler["inputs"]["cfg"] == 7.0
    assert graph["5"]["inputs"]["positive"][0] != "2"
    assert any(node["class_type"] == "ConditioningSetAreaPercentage" for node in graph.values())


def test_quality_enabled_without_live_contract_fails_visible() -> None:
    capabilities = _capabilities(optional=False)
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=_selection(capabilities),
            capabilities=capabilities,
            settings={"hires_enabled": True},
        )
    assert error.value.code == "required_node_missing"
    assert image_quality_availability(capabilities)["hires"].available is False


def test_hires_does_not_replace_requested_upscale_method() -> None:
    base = _capabilities()
    enums = dict(base.node_input_enums)
    enums["LatentUpscaleBy"] = {"upscale_method": ("nearest-exact",)}
    capabilities = replace(base, node_input_enums=enums)
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=_selection(capabilities),
            capabilities=capabilities,
            settings={"hires_enabled": True, "hires_upscale_method": "bislerp"},
        )
    assert error.value.code == "workflow_unavailable"


def test_hires_uses_pixel_lanczos_route_when_live_contract_exists() -> None:
    capabilities = _pixel_hires_capabilities()
    assert ImageQualitySettings.from_mapping(
        {},
        default_hires_upscale_method=PIXEL_HIRES_UPSCALE_METHOD,
    ).hires_upscale_method == PIXEL_HIRES_UPSCALE_METHOD
    assert ImageQualitySettings.from_mapping(
        None,
        default_hires_upscale_method=PIXEL_HIRES_UPSCALE_METHOD,
    ).hires_upscale_method == PIXEL_HIRES_UPSCALE_METHOD
    controls = {item["control_id"]: item for item in image_quality_controls(capabilities)}
    assert controls["hires_upscale_method"]["default"] == PIXEL_HIRES_UPSCALE_METHOD
    assert any(
        option["option_id"] == PIXEL_HIRES_UPSCALE_METHOD
        for option in controls["hires_upscale_method"]["options"]
    )
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        settings={"hires_enabled": True, "seed": 4242},
    )
    scale = next(node for node in graph.values() if node["class_type"] == "ImageScaleBy")
    encode = next(node for node in graph.values() if node["class_type"] == "VAEEncode")
    hires_sampler = next(
        node
        for node in graph.values()
        if node["class_type"] == "KSampler" and node is not graph["5"]
    )
    assert scale["inputs"] == {
        "image": ["6", 0],
        "upscale_method": PIXEL_HIRES_UPSCALE_METHOD,
        "scale_by": 1.5,
    }
    assert encode["inputs"] == {"pixels": [next(key for key, value in graph.items() if value is scale), 0], "vae": ["1", 2]}
    assert hires_sampler["inputs"]["latent_image"] == [next(key for key, value in graph.items() if value is encode), 0]
    assert hires_sampler["inputs"]["model"] == ["1", 0]
    assert hires_sampler["inputs"]["positive"] == ["2", 0]
    assert hires_sampler["inputs"]["negative"] == ["3", 0]
    assert hires_sampler["inputs"]["seed"] == 4242
    assert graph["6"]["inputs"]["samples"] == ["5", 0]
    final_decode = next(
        node
        for node in graph.values()
        if node["class_type"] == "VAEDecode" and node is not graph["6"]
    )
    assert final_decode["inputs"]["samples"] == [next(key for key, value in graph.items() if value is hires_sampler), 0]
    assert not any(node["class_type"] == "LatentUpscaleBy" for node in graph.values())


def test_hires_explicit_latent_method_keeps_latent_route_with_pixel_capability() -> None:
    capabilities = _pixel_hires_capabilities()
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        settings={"hires_enabled": True, "hires_upscale_method": "bislerp"},
    )
    assert any(node["class_type"] == "LatentUpscaleBy" for node in graph.values())
    assert not any(node["class_type"] == "ImageScaleBy" for node in graph.values())


def test_hires_pixel_route_is_available_without_legacy_latent_node() -> None:
    capabilities = _pixel_hires_capabilities(latent=False)
    assert image_quality_availability(capabilities)["hires"].available is True
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        settings={"hires_enabled": True},
    )
    assert any(node["class_type"] == "ImageScaleBy" for node in graph.values())
    assert not any(node["class_type"] == "LatentUpscaleBy" for node in graph.values())


def test_regional_local_refine_opt_in_preserves_slots_and_hires_source() -> None:
    capabilities = _regional_refine_capabilities()
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        semantics=ImageGenerationSemantics(
            characters=(
                ImageCharacterPrompt(prompt="left character", negative_prompt="avoid left artifacts"),
                ImageCharacterPrompt(prompt="right character"),
            )
        ),
        settings={
            "regional_local_refine_enabled": True,
            "regional_local_refine_denoise": 0.25,
            "hires_enabled": True,
            "positive_prompt": "shared scene",
            "negative_prompt": "avoid blur",
            "seed": 7302,
        },
    )
    assert not any(node["class_type"] == "ConditioningSetMask" for node in graph.values())
    assert len([node for node in graph.values() if node["class_type"] == "RegionalPrompt"]) == 2
    assert len([node for node in graph.values() if node["class_type"] == "ToBasicPipe"]) == 3
    regional = next(node for node in graph.values() if node["class_type"] == "RegionalSamplerAdvanced")
    assert regional["inputs"]["add_noise"] is True
    assert regional["inputs"]["noise_seed"] == 7302
    assert regional["inputs"]["steps"] == 28
    assert regional["inputs"]["start_at_step"] == 21
    assert regional["inputs"]["end_at_step"] == 28
    assert regional["inputs"]["overlap_factor"] == 0
    assert regional["inputs"]["restore_latent"] is True
    assert regional["inputs"]["return_with_leftover_noise"] is False
    assert regional["inputs"]["additional_mode"] == "DISABLE"
    text_nodes = {
        node_id: node["inputs"]["text"]
        for node_id, node in graph.items()
        if node["class_type"] == "CLIPTextEncode"
    }
    flattened_positive = graph["5"]["inputs"]["positive"]
    flattened_negative = graph["5"]["inputs"]["negative"]
    assert text_nodes[flattened_positive[0]] == "shared scene, left character, right character"
    assert text_nodes[flattened_negative[0]] == "avoid blur, avoid left artifacts"
    assert graph["5"]["inputs"]["positive"] == flattened_positive
    assert graph["5"]["inputs"]["negative"] == flattened_negative
    hires = next(node for node in graph.values() if node["class_type"] == "LatentUpscaleBy")
    regional_ref = [next(key for key, value in graph.items() if value is regional), 0]
    assert hires["inputs"]["samples"] == regional_ref
    pipes = [node for node in graph.values() if node["class_type"] == "ToBasicPipe"]
    assert pipes[0]["inputs"]["positive"] == flattened_positive
    assert pipes[0]["inputs"]["negative"] == flattened_negative
    assert text_nodes[pipes[1]["inputs"]["negative"][0]] == "avoid blur, avoid left artifacts"
    assert text_nodes[pipes[2]["inputs"]["negative"][0]] == "avoid blur"
    hires_sampler = next(
        node
        for node in graph.values()
        if node["class_type"] == "KSampler" and node is not graph["5"]
    )
    assert graph["6"]["inputs"]["samples"] == [next(key for key, value in graph.items() if value is hires_sampler), 0]


def test_regional_local_refine_rejects_missing_impact_contract_before_graph() -> None:
    capabilities = _capabilities()
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=_selection(capabilities),
            capabilities=capabilities,
            semantics=ImageGenerationSemantics(
                characters=(
                    ImageCharacterPrompt(prompt="left character"),
                    ImageCharacterPrompt(prompt="right character"),
                )
            ),
            settings={"regional_local_refine_enabled": True},
        )
    assert error.value.code == "required_node_missing"


def test_regional_local_refine_uses_live_numeric_disable_bounds() -> None:
    capabilities = _regional_refine_capabilities()
    object.__setattr__(
        capabilities,
        "node_input_ranges",
        {
            "RegionalSamplerAdvanced": {
                "overlap_factor": {"minimum": 0.1, "maximum": 1.0},
                "additional_sigma_ratio": {"minimum": 0.2, "maximum": 1.0},
            }
        },
    )
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        semantics=ImageGenerationSemantics(
            characters=(ImageCharacterPrompt(prompt="left"), ImageCharacterPrompt(prompt="right"))
        ),
        settings={"regional_local_refine_enabled": True},
    )
    regional = next(node for node in graph.values() if node["class_type"] == "RegionalSamplerAdvanced")
    assert regional["inputs"]["overlap_factor"] == pytest.approx(0.1)
    assert regional["inputs"]["additional_sigma_ratio"] == pytest.approx(0.2)


def test_regional_local_refine_fans_out_shared_controlnet_to_every_slot() -> None:
    capabilities = _regional_refine_capabilities()
    controlnet_id = default_controlnet_model_id(capabilities)
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        semantics=ImageGenerationSemantics(
            characters=(
                ImageCharacterPrompt(prompt="left character"),
                ImageCharacterPrompt(prompt="right character"),
            )
        ),
        settings={
            "regional_local_refine_enabled": True,
            "controlnet_enabled": True,
            "controlnet_model_id": controlnet_id,
            "controlnet_preprocessor": "none",
        },
        reference_image_name="pose-structure.png",
    )
    applies = [node for node in graph.values() if node["class_type"] == "ControlNetApplyAdvanced"]
    assert len(applies) == 3
    assert len({tuple(node["inputs"]["control_net"]) for node in applies}) == 1
    assert len({tuple(node["inputs"]["image"]) for node in applies}) == 1
    pipes = [node for node in graph.values() if node["class_type"] == "ToBasicPipe"]
    assert len(pipes) == 3
    assert all(pipe["inputs"]["model"] == ["1", 0] for pipe in pipes)
    assert all(pipe["inputs"]["positive"][0] in graph for pipe in pipes)


def test_http_generation_pins_regional_settings_through_manifest_and_worker_binding(tmp_path) -> None:
    capabilities = _regional_refine_capabilities()
    capabilities = replace(
        capabilities,
        node_classes=(*capabilities.node_classes, "ConditioningSetAreaPercentage", "ConditioningCombine"),
    )
    registry = ImageCatalogRegistry(capabilities=capabilities)
    public = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    queue = InMemoryRunQueue()
    adapter = _RegionalCapabilitiesAdapter(capabilities)
    app = create_app(
        queue=queue,
        adapter=adapter,
        scope=scope,
        auth_resolver=FakeScopeResolver(scope),
        storage=CasStorage(tmp_path),
        image_catalog=registry,
    )
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/image-generations",
            json={
                "image_model_selection_id": public.image_model_selection_id,
                "prompt": "two people in a studio",
                "idempotency_key": "regional-refine-http-fixture",
                "generation_settings": {
                    "regional_local_refine_enabled": True,
                    "regional_local_refine_denoise": 0.25,
                },
                "image_semantics": {
                    "characters": [{"prompt": "left person"}, {"prompt": "right person"}],
                },
            },
        )
    assert response.status_code == 202, response.text
    run = queue._runs[response.json()["run_id"]]
    settings = run.request_json["generation_settings"]
    assert settings["regional_local_refine_enabled"] is True
    assert settings["regional_local_refine_denoise"] == pytest.approx(0.25)
    assert run.request_json["image_selection"]["settings"] == settings
    assert run.request_json["image_semantics"]["characters"] == [
        {"prompt": "left person", "negative_prompt": "", "position": None},
        {"prompt": "right person", "negative_prompt": "", "position": None},
    ]

    worker_scope = scope.model_copy(update={"role": MembershipRole.WORKER})
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), worker_scope, WorkerConfig("regional-refine-http"))
    manifest = worker._manifest(run)
    assert manifest.image_selection.settings["regional_local_refine_enabled"] is True
    bound = asyncio.run(
        worker._bind_image_graph(
            build_sdxl_image_graph(),
            run.request_json,
            runtime_bindings=SDXL_RUNTIME_BINDINGS,
        )
    )
    assert any(node["class_type"] == "RegionalSamplerAdvanced" for node in bound.values())


def test_controlnet_strength_rejects_negative_node_value() -> None:
    capabilities = _capabilities()
    model_id = default_controlnet_model_id(capabilities)
    with pytest.raises(ImageWorkflowBindingError) as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=_selection(capabilities),
            capabilities=capabilities,
            settings={"controlnet_enabled": True, "controlnet_model_id": model_id, "controlnet_strength": -0.1},
            reference_image_name="pose-structure.png",
        )
    assert error.value.code == "unsupported_feature_combination"


def test_hires_rejects_native_oom_sized_output_before_graph_append() -> None:
    capabilities = _capabilities()
    with pytest.raises(ImageWorkflowBindingError, match="dimensions") as error:
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=_selection(capabilities),
            capabilities=capabilities,
            settings={"hires_enabled": True, "hires_scale_by": 4.0},
        )
    assert error.value.code == "unsupported_feature_combination"


def test_controlnet_none_preprocessor_uses_one_staged_reference_and_opaque_id() -> None:
    capabilities = _capabilities()
    model_id = default_controlnet_model_id(capabilities)
    graph = bind_image_execution_graph(
        build_sdxl_image_graph(),
        selection=_selection(capabilities),
        capabilities=capabilities,
        settings={"controlnet_enabled": True, "controlnet_model_id": model_id, "controlnet_preprocessor": "none"},
        reference_image_name="pose-structure.png",
    )
    load_nodes = [node for node in graph.values() if node["class_type"] == "LoadImage"]
    assert len(load_nodes) == 1
    assert load_nodes[0]["inputs"]["image"] == "pose-structure.png"
    assert not any(node["class_type"] in {"OpenposePreprocessor", "DWPreprocessor", "DepthAnythingV2Preprocessor"} for node in graph.values())
    with pytest.raises(ImageWorkflowBindingError):
        bind_image_execution_graph(
            build_sdxl_image_graph(),
            selection=_selection(capabilities),
            capabilities=capabilities,
            settings={"controlnet_enabled": True, "controlnet_model_id": "control/CN-anytest4_illustrious2_A.safetensors"},
            reference_image_name="pose-structure.png",
        )


def test_anima_hires_is_supported_but_sdxl_only_controls_fail_closed() -> None:
    base = _capabilities()
    enums = dict(base.node_input_enums)
    enums["KSampler"] = {"sampler_name": ("euler", "er_sde"), "scheduler": ("normal", "simple")}
    capabilities = replace(base, node_input_enums=enums)
    graph = apply_image_quality_passes(
        build_anima_image_graph(),
        settings={"hires_enabled": True},
        capabilities=capabilities,
        sampler_node_id="7",
        decode_node_id="8",
        save_node_id="9",
        clip_ref=["2", 0],
        vae_ref=["3", 0],
        workflow_kind="anima",
        allow_controlnet=False,
        allow_detailers=False,
    )
    assert any(node["class_type"] == "LatentUpscaleBy" for node in graph.values())
    with pytest.raises(ImageQualityBindingError, match="unavailable"):
        apply_image_quality_passes(
            build_anima_image_graph(),
            settings={"controlnet_enabled": True},
            capabilities=capabilities,
            sampler_node_id="7",
            decode_node_id="8",
            save_node_id="9",
            clip_ref=["2", 0],
            vae_ref=["3", 0],
            workflow_kind="anima",
            allow_controlnet=False,
            allow_detailers=False,
        )
