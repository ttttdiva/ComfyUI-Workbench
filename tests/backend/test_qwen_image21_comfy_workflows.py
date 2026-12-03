"""Qwen-Image-2.1 Comfy profiles/graph/binder regression.

Pure parts only: no real models, images, GPU, database, or network.
"""

from __future__ import annotations

import copy
from dataclasses import replace

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.qwen_image21_comfy_profiles import (
    QWEN_IMAGE21_COMFY_CLIP_FILENAME,
    QWEN_IMAGE21_COMFY_CLIP_TYPE,
    QWEN_IMAGE21_COMFY_LORA_FILENAME,
    QWEN_IMAGE21_COMFY_LORA_LICENSE,
    QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_PROFILE,
    QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE,
    QWEN_IMAGE21_COMFY_NORMAL_PROFILE,
    QWEN_IMAGE21_COMFY_PROFILES,
    QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE,
    QWEN_IMAGE21_COMFY_VAE_FILENAME,
    QwenImage21ComfyProfile,
    qwen_image21_comfy_expected_edit_dimensions,
    qwen_image21_comfy_missing_components,
    qwen_image21_comfy_workflow_key,
    resolve_qwen_image21_comfy_profile,
)
from generation_studio.qwen_image21_comfy_workflows import (
    QWEN_IMAGE21_COMFY_RUNTIME_BINDINGS,
    QwenImage21ComfyWorkflowError,
    bind_qwen_image21_comfy_graph,
    build_qwen_image21_comfy_graph,
    ensure_builtin_qwen_image21_comfy_workflow,
    normalize_qwen_image21_comfy_settings,
    qwen_image21_comfy_registry_graph,
    qwen_image21_comfy_runtime_bindings,
    qwen_image21_comfy_workflow_definition,
    validate_qwen_image21_comfy_graph,
    validate_qwen_image21_comfy_semantics,
)

_ALL_NODE_CLASSES = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "TextEncodeQwenImage21",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
    "LoraLoaderModelOnly",
    "LoadImage",
)

_NODE_INPUTS = {
    "UNETLoader": ("unet_name", "weight_dtype"),
    "CLIPLoader": ("clip_name", "type", "device"),
    "VAELoader": ("vae_name",),
    "TextEncodeQwenImage21": ("clip", "prompt", "negative_prompt", "resolution", "vae"),
    "EmptyLatentImage": ("width", "height", "batch_size"),
    "KSampler": (
        "model",
        "positive",
        "negative",
        "latent_image",
        "seed",
        "steps",
        "cfg",
        "sampler_name",
        "scheduler",
        "denoise",
    ),
    "VAEDecode": ("samples", "vae"),
    "SaveImage": ("filename_prefix", "images"),
    "LoraLoaderModelOnly": ("model", "lora_name", "strength_model"),
    "LoadImage": ("image",),
}


def _capabilities(**overrides) -> ComfyCapabilities:
    kwargs: dict[str, object] = {
        "server_version": "0.41.0",
        "object_info_hash": "q" * 64,
        "node_classes": _ALL_NODE_CLASSES,
        "node_inputs": _NODE_INPUTS,
        "node_input_enums": {
            "UNETLoader": {
                "unet_name": (
                    "qwen_image_2.1_int8_convrot.safetensors",
                    "NoctQ_V4_int8_convrot.safetensors",
                    "NoctQA_V1_int8_convrot.safetensors",
                )
            },
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE, "stable_diffusion"),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {
                "sampler_name": ("euler", "dpmpp_2m"),
                "scheduler": ("simple", "normal"),
            },
            "LoraLoaderModelOnly": {"lora_name": (QWEN_IMAGE21_COMFY_LORA_FILENAME,)},
        },
    }
    kwargs.update(overrides)
    return ComfyCapabilities(**kwargs)  # type: ignore[arg-type]


def _selection(
    profile: QwenImage21ComfyProfile,
    *,
    operation: str = "t2i",
    workflow: str | None = None,
) -> dict[str, object]:
    selection: dict[str, object] = {
        "engine_id": profile.engine_id,
        "family_id": profile.family_id,
        "model_id": profile.model_id,
        "selection_id": profile.image_model_selection_id,
        "operation": operation,
    }
    if workflow is not None:
        selection["workflow"] = workflow
    return selection


def _bind(
    profile: QwenImage21ComfyProfile,
    graph,
    *,
    settings=None,
    capabilities=None,
    operation: str = "t2i",
    references=(),
    reference_dimensions=None,
    semantics=None,
):
    return bind_qwen_image21_comfy_graph(
        graph,
        selection=_selection(profile, operation=operation),
        settings=settings,
        capabilities=capabilities or _capabilities(),
        reference_image_names=references,
        reference_dimensions=reference_dimensions,
        semantics=semantics,
    )


def test_profiles_have_pinned_source_and_license() -> None:
    assert len(QWEN_IMAGE21_COMFY_PROFILES) == 4
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    assert normal.unet_filename == "qwen_image_2.1_int8_convrot.safetensors"
    assert normal.unet_repository == "Comfy-Org/Qwen-Image-2.1"
    assert normal.unet_revision == "aacf31a6d48e707f352ecba714cee0680da3479b"
    assert normal.unet_sha256 == "cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d"
    assert normal.unet_size == 7256783064
    assert normal.lora_filename is None
    assert normal.license == "Qwen Research License"
    noct_v4 = QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE
    assert noct_v4.unet_filename == "NoctQ_V4_int8_convrot.safetensors"
    assert noct_v4.unet_repository == "Noctaluna/Noct-Q-Uncensored-Qwen-Image-2.1"
    assert noct_v4.unet_revision == "a81b9af51120a78e285e57906f2250a2a02080e9"
    assert noct_v4.unet_sha256 == "4d92d5538253ab36e6a73b056cce5f697950f4303cb9e6686a3198d0ea13f9e8"
    assert noct_v4.unet_size == 7256784368
    assert noct_v4.is_noct and noct_v4.lora_filename is None
    noct_anime = QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_PROFILE
    assert noct_anime.unet_filename == "NoctQA_V1_int8_convrot.safetensors"
    assert noct_anime.unet_repository == "Noctaluna/Noct-Q-Anime-Uncensored-Qwen-Image-2.1"
    assert noct_anime.unet_revision == "c2fc350de543f2afdda61e551cf0d98f3a97dd28"
    assert (
        noct_anime.unet_sha256 == "817cabab9bc08551bdb6398181ce713d0bd416820174022c1a9e25d42524e2e7"
    )
    assert noct_anime.unet_size == 7256784368
    assert noct_anime.is_noct and noct_anime.lora_filename is None
    lora = QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE
    assert lora.unet_filename == normal.unet_filename
    assert lora.lora_filename == QWEN_IMAGE21_COMFY_LORA_FILENAME
    assert lora.lora_repository == "mpasila/Qwen-Image-2.1-LoRAs"
    assert lora.lora_revision == "401c3423daed3d678eb7bb6477eb695ba0a01f4d"
    assert lora.lora_sha256 == "83aba822ad8ee10a1e836828f5088259d93bce7b5f3419b46dbc0258c2be46a9"
    assert lora.lora_size == 79744352
    assert lora.lora_strength_default == 0.8
    assert QWEN_IMAGE21_COMFY_LORA_LICENSE is None
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        assert profile.clip_filename == QWEN_IMAGE21_COMFY_CLIP_FILENAME
        assert profile.clip_type == QWEN_IMAGE21_COMFY_CLIP_TYPE
        assert profile.vae_filename == QWEN_IMAGE21_COMFY_VAE_FILENAME


def test_profile_defaults_split_noct_and_normal() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    assert (normal.default_width, normal.default_height) == (1024, 1024)
    assert (normal.default_steps, normal.default_cfg) == (40, 1.0)
    for profile in (
        QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE,
        QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_PROFILE,
    ):
        assert (profile.default_width, profile.default_height) == (1024, 1536)
        assert (profile.default_steps, profile.default_cfg) == (25, 3.0)
    lora = QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE
    assert (lora.default_width, lora.default_height) == (1024, 1024)
    assert (lora.default_steps, lora.default_cfg) == (40, 1.0)
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        assert profile.sampler_name == "euler"
        assert profile.scheduler == "simple"
        assert profile.denoise == 1.0


def test_workflow_keys_are_stable_and_operation_specific() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    assert qwen_image21_comfy_workflow_key(normal, "t2i") == normal.workflow
    assert qwen_image21_comfy_workflow_key(normal, "image_edit") == normal.workflow_edit
    assert qwen_image21_comfy_workflow_key(normal, "t2i") != qwen_image21_comfy_workflow_key(
        normal, "image_edit"
    )
    keys = {
        qwen_image21_comfy_workflow_key(profile, operation)
        for profile in QWEN_IMAGE21_COMFY_PROFILES.values()
        for operation in ("t2i", "image_edit")
    }
    assert len(keys) == 8
    with pytest.raises(ValueError):
        qwen_image21_comfy_workflow_key(normal, "video")
    with pytest.raises(ValueError):
        qwen_image21_comfy_workflow_key("unknown-key", "t2i")


def test_resolve_profile_requires_exact_selection() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    assert resolve_qwen_image21_comfy_profile("qwen21-comfy-normal") is normal
    assert resolve_qwen_image21_comfy_profile(_selection(normal)) is normal
    assert resolve_qwen_image21_comfy_profile("unknown-key") is None
    wrong_engine = _selection(normal)
    wrong_engine["engine_id"] = "other-engine"
    assert resolve_qwen_image21_comfy_profile(wrong_engine) is None
    wrong_workflow = _selection(normal, workflow="builtin_other")
    assert resolve_qwen_image21_comfy_profile(wrong_workflow) is None
    assert (
        resolve_qwen_image21_comfy_profile(_selection(normal, workflow=normal.workflow_edit))
        is normal
    )


def test_build_t2i_graph_has_fixed_topology() -> None:
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        graph = build_qwen_image21_comfy_graph(profile)
        expected_ids = {"1", "2", "3", "4", "5", "6", "7", "8"}
        if profile.has_lora:
            expected_ids.add("9")
        assert set(graph) == expected_ids
        assert graph["1"]["class_type"] == "UNETLoader"
        assert graph["2"]["class_type"] == "CLIPLoader"
        assert graph["3"]["class_type"] == "VAELoader"
        assert graph["4"]["class_type"] == "TextEncodeQwenImage21"
        assert graph["5"]["class_type"] == "EmptyLatentImage"
        assert graph["6"]["class_type"] == "KSampler"
        assert graph["7"]["class_type"] == "VAEDecode"
        assert graph["8"]["class_type"] == "SaveImage"
        assert graph["4"]["inputs"]["clip"] == ["2", 0]
        assert graph["4"]["inputs"]["resolution"] == 1024
        assert "vae" not in graph["4"]["inputs"]
        assert not any(key.startswith("images.") for key in graph["4"]["inputs"])
        assert graph["6"]["inputs"]["positive"] == ["4", 0]
        assert graph["6"]["inputs"]["negative"] == ["4", 1]
        assert graph["6"]["inputs"]["latent_image"] == ["5", 0]
        assert graph["6"]["inputs"]["model"] == (["9", 0] if profile.has_lora else ["1", 0])
        assert graph["7"]["inputs"] == {"samples": ["6", 0], "vae": ["3", 0]}
        assert graph["8"]["inputs"]["images"] == ["7", 0]
        assert graph["8"]["inputs"]["filename_prefix"].endswith(f"/{profile.key}")
        if profile.has_lora:
            assert graph["9"]["class_type"] == "LoraLoaderModelOnly"
            assert graph["9"]["inputs"]["model"] == ["1", 0]
            assert graph["9"]["inputs"]["strength_model"] == 0.8
        else:
            assert "9" not in graph


def test_build_edit_graph_references_in_order() -> None:
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    names = [f"ref{i}.png" for i in range(1, 11)]
    graph = build_qwen_image21_comfy_graph(
        profile, operation="image_edit", reference_image_names=names
    )
    assert "5" not in graph
    assert graph["6"]["inputs"]["latent_image"] == ["4", 2]
    assert graph["4"]["inputs"]["vae"] == ["3", 0]
    for index, name in enumerate(names):
        node_id = str(100 + index)
        assert graph[node_id]["class_type"] == "LoadImage"
        assert graph[node_id]["inputs"]["image"] == name
        assert graph["4"]["inputs"][f"images.image_{index + 1}"] == [node_id, 0]
    one = build_qwen_image21_comfy_graph(
        profile, operation="image_edit", reference_image_names=["only.png"]
    )
    assert set(one) == {"1", "2", "3", "4", "6", "7", "8", "100"}
    with pytest.raises(QwenImage21ComfyWorkflowError):
        build_qwen_image21_comfy_graph(profile, operation="image_edit")
    with pytest.raises(QwenImage21ComfyWorkflowError):
        build_qwen_image21_comfy_graph(profile, operation="t2i", reference_image_names=["ref.png"])
    with pytest.raises(QwenImage21ComfyWorkflowError):
        build_qwen_image21_comfy_graph(
            profile,
            operation="image_edit",
            reference_image_names=[f"ref{i}.png" for i in range(11)],
        )


def test_bind_t2i_happy_path_and_deepcopy() -> None:
    profile = QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE
    graph = build_qwen_image21_comfy_graph(profile)
    settings = {
        "positive_prompt": "a red cat",
        "negative_prompt": "",
        "width": 1024,
        "height": 1024,
        "seed": 7,
        "steps": 30,
        "cfg": 2.5,
    }
    snapshot_graph = copy.deepcopy(graph)
    snapshot_settings = copy.deepcopy(settings)
    bound = _bind(profile, graph, settings=settings)
    assert bound["1"]["inputs"]["unet_name"] == "qwen_image_2.1_int8_convrot.safetensors"
    assert bound["2"]["inputs"]["clip_name"] == QWEN_IMAGE21_COMFY_CLIP_FILENAME
    assert bound["2"]["inputs"]["type"] == "qwen_image"
    assert bound["2"]["inputs"]["device"] == "default"
    assert bound["3"]["inputs"]["vae_name"] == QWEN_IMAGE21_COMFY_VAE_FILENAME
    assert bound["4"]["inputs"]["prompt"] == "a red cat"
    assert bound["4"]["inputs"]["negative_prompt"] == ""
    assert bound["5"]["inputs"]["width"] == 1024
    assert bound["6"]["inputs"]["seed"] == 7
    assert bound["6"]["inputs"]["steps"] == 30
    assert bound["6"]["inputs"]["cfg"] == 2.5
    assert bound["6"]["inputs"]["sampler_name"] == "euler"
    assert bound["6"]["inputs"]["scheduler"] == "simple"
    assert bound["6"]["inputs"]["denoise"] == 1.0
    assert bound["9"]["inputs"]["lora_name"] == QWEN_IMAGE21_COMFY_LORA_FILENAME
    assert bound["9"]["inputs"]["strength_model"] == 0.8
    assert bound["8"]["inputs"]["filename_prefix"].endswith("/qwen21-comfy-thesealpacas-v2")
    assert graph == snapshot_graph
    assert settings == snapshot_settings


def test_bind_lora_strength_defaults_and_bounds() -> None:
    profile = QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE
    graph = build_qwen_image21_comfy_graph(profile)
    bound = _bind(profile, graph, settings={"lora_strength": 1.5})
    assert bound["9"]["inputs"]["strength_model"] == 1.5
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(profile, graph, settings={"lora_strength": 2.5})
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(profile, graph, settings={"lora_strength": -0.1})
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            normal,
            build_qwen_image21_comfy_graph(normal),
            settings={"lora_strength": 0.8},
        )


def test_bind_rejects_identity_and_capability_problems() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    graph = build_qwen_image21_comfy_graph(normal)
    with pytest.raises(QwenImage21ComfyWorkflowError):
        bind_qwen_image21_comfy_graph(
            graph,
            selection={"engine_id": "other"},
            capabilities=_capabilities(),
        )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        bind_qwen_image21_comfy_graph(
            graph,
            selection=_selection(normal, workflow="builtin_other"),
            capabilities=_capabilities(),
        )
    no_node = _capabilities(
        node_classes=tuple(name for name in _ALL_NODE_CLASSES if name != "TextEncodeQwenImage21")
    )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(normal, graph, capabilities=no_node)
    no_unet = _capabilities(
        node_input_enums={
            "UNETLoader": {"unet_name": ("other_model.safetensors",)},
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        }
    )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(normal, graph, capabilities=no_unet)
    ambiguous = _capabilities(
        node_input_enums={
            "UNETLoader": {
                "unet_name": (
                    "a/qwen_image_2.1_int8_convrot.safetensors",
                    "b/qwen_image_2.1_int8_convrot.safetensors",
                )
            },
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        }
    )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(normal, graph, capabilities=ambiguous)
    wrong_clip = _capabilities(
        node_input_enums={
            "UNETLoader": {"unet_name": ("qwen_image_2.1_int8_convrot.safetensors",)},
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": ("stable_diffusion",),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        }
    )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(normal, graph, capabilities=wrong_clip)
    unavailable = _capabilities(available=False)
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(normal, graph, capabilities=unavailable)


def test_bind_settings_validation() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    graph = build_qwen_image21_comfy_graph(normal)
    cases = [
        {"steps": 0},
        {"steps": 81},
        {"steps": True},
        {"steps": 20.5},
        {"cfg": 0},
        {"cfg": 11},
        {"cfg": "3"},
        {"width": 100},
        {"width": 2049},
        {"width": 1000},
        {"height": 255},
        {"seed": -1},
        {"seed": 2**64},
        {"seed": True},
        {"sampler_name": "dpmpp_2m"},
        {"scheduler": "normal"},
        {"denoise": 0.5},
        {"denoise": 2},
        {"unknown_key": 1},
        {"prompt": "a", "positive_prompt": "b"},
        {"prompt": 3},
    ]
    for settings in cases:
        with pytest.raises(QwenImage21ComfyWorkflowError):
            _bind(normal, graph, settings=settings)
    with pytest.raises(QwenImage21ComfyWorkflowError) as exc_info:
        _bind(normal, graph, settings={"negative_prompt": "blurry", "cfg": 1})
    assert exc_info.value.code == "qwen_image21_negative_requires_guidance"
    bound = _bind(normal, graph, settings={"negative_prompt": "blurry", "cfg": 2})
    assert bound["4"]["inputs"]["negative_prompt"] == "blurry"


def test_bind_edit_dimensions_and_references() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    dims = {"width": 1536, "height": 1024}
    expected = qwen_image21_comfy_expected_edit_dimensions(1536, 1024)
    assert expected == (1248, 832)
    assert qwen_image21_comfy_expected_edit_dimensions(1024, 1024) == (1024, 1024)
    assert qwen_image21_comfy_expected_edit_dimensions(1024, 1536) == (832, 1248)
    graph = qwen_image21_comfy_registry_graph(normal, "image_edit")
    bound = _bind(
        normal,
        graph,
        operation="image_edit",
        references=["a.png"],
        reference_dimensions=dims,
    )
    assert bound["6"]["inputs"]["latent_image"] == ["4", 2]
    assert bound["100"]["inputs"]["image"] == "a.png"
    assert bound["4"]["inputs"]["images.image_1"] == ["100", 0]
    explicit = _bind(
        normal,
        graph,
        settings={"width": 1248, "height": 832},
        operation="image_edit",
        references=["a.png"],
        reference_dimensions=dims,
    )
    assert explicit["6"]["inputs"]["seed"] == 0
    with pytest.raises(QwenImage21ComfyWorkflowError) as exc_info:
        _bind(
            normal,
            graph,
            settings={"width": 1024, "height": 1024},
            operation="image_edit",
            references=["a.png"],
            reference_dimensions=dims,
        )
    assert exc_info.value.code == "edit_dimensions_mismatch"
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            normal,
            graph,
            operation="image_edit",
            references=["a.png"],
            reference_dimensions=None,
        )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(normal, graph, operation="image_edit", references=[])
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            normal,
            build_qwen_image21_comfy_graph(normal),
            operation="t2i",
            references=["a.png"],
        )
    with pytest.raises(QwenImage21ComfyWorkflowError) as exc_info:
        _bind(
            normal,
            build_qwen_image21_comfy_graph(
                normal,
                operation="image_edit",
                reference_image_names=[f"r{i}.png" for i in range(11)],
            ),
            operation="image_edit",
            references=[f"r{i}.png" for i in range(11)],
            reference_dimensions=dims,
        )
    assert exc_info.value.code == "qwen_image21_reference_limit"
    for bad_name in ("/abs/ref.png", "../escape.png", "a/../b.png", "C:\\win\\ref.png"):
        with pytest.raises(QwenImage21ComfyWorkflowError):
            _bind(
                normal,
                build_qwen_image21_comfy_graph(
                    normal, operation="image_edit", reference_image_names=[bad_name]
                ),
                operation="image_edit",
                references=[bad_name],
                reference_dimensions=dims,
            )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            normal,
            graph,
            operation="image_edit",
            references=["a.png"],
            reference_dimensions=dims,
            semantics={"inpaint": {"x": 1}},
        )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            normal,
            graph,
            operation="image_edit",
            references=["a.png"],
            reference_dimensions=dims,
            semantics={"characters": ["someone"]},
        )


def test_missing_components_reports_live_facts() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    assert qwen_image21_comfy_missing_components(_capabilities(), normal) == ()
    missing_node = _capabilities(
        node_classes=tuple(name for name in _ALL_NODE_CLASSES if name != "VAELoader")
    )
    assert "VAELoader" in qwen_image21_comfy_missing_components(missing_node, normal)
    ambiguous = _capabilities(
        node_input_enums={
            "UNETLoader": {
                "unet_name": (
                    "a/qwen_image_2.1_int8_convrot.safetensors",
                    "b/qwen_image_2.1_int8_convrot.safetensors",
                )
            },
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {"sampler_name": ("euler",), "scheduler": ("simple",)},
        }
    )
    missing = qwen_image21_comfy_missing_components(ambiguous, normal)
    assert any(item.startswith("ambiguous:UNETLoader.unet_name=") for item in missing)
    no_sampler = _capabilities(
        node_input_enums={
            "UNETLoader": {"unet_name": ("qwen_image_2.1_int8_convrot.safetensors",)},
            "CLIPLoader": {
                "clip_name": (QWEN_IMAGE21_COMFY_CLIP_FILENAME,),
                "type": (QWEN_IMAGE21_COMFY_CLIP_TYPE,),
            },
            "VAELoader": {"vae_name": (QWEN_IMAGE21_COMFY_VAE_FILENAME,)},
            "KSampler": {"sampler_name": ("dpmpp_2m",), "scheduler": ("simple",)},
        }
    )
    assert "KSampler.sampler_name=euler" in qwen_image21_comfy_missing_components(
        no_sampler, normal
    )
    assert qwen_image21_comfy_missing_components(None, normal) == ("comfy_unavailable",)
    with pytest.raises(ValueError):
        qwen_image21_comfy_missing_components(_capabilities(), "unknown-key")


def test_validate_graph_rejects_tampered_template() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    graph = build_qwen_image21_comfy_graph(normal)
    validate_qwen_image21_comfy_graph(graph, profile=normal)
    wrong_class = copy.deepcopy(graph)
    wrong_class["4"]["class_type"] = "CLIPTextEncode"
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_graph(wrong_class, profile=normal)
    missing_node = copy.deepcopy(graph)
    del missing_node["5"]
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_graph(missing_node, profile=normal)
    wrong_link = copy.deepcopy(graph)
    wrong_link["6"]["inputs"]["latent_image"] = ["4", 0]
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_graph(wrong_link, profile=normal)
    wrong_prefix = copy.deepcopy(graph)
    wrong_prefix["8"]["inputs"]["filename_prefix"] = "somewhere/else"
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_graph(wrong_prefix, profile=normal)
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(normal, wrong_prefix)
    assert QWEN_IMAGE21_COMFY_RUNTIME_BINDINGS["unet_name"] == {
        "node_id": "1",
        "input": "unet_name",
    }


class _EmptyTypedSemantics:
    """Typed empty semantics: a model_dump() shaped object with no features."""

    def model_dump(self, mode: str = "json") -> dict[str, object]:
        return {}


class _EmptyAttributeSemantics:
    """Typed empty semantics: an attribute shaped object with no features."""

    characters = None
    inpaint = None
    vibes = None
    image_to_image = None
    region = None


class _NonEmptyTypedSemantics:
    """Typed semantics requesting a feature the graph does not implement."""

    def model_dump(self, mode: str = "json") -> dict[str, object]:
        return {"characters": ["someone"]}


def test_normalize_settings_is_idempotent_for_all_profiles() -> None:
    settings = {
        "positive_prompt": "a red cat",
        "negative_prompt": "",
        "width": 1024,
        "height": 1536,
        "seed": 7,
        "steps": 30,
        "cfg": 2.5,
    }
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        first = normalize_qwen_image21_comfy_settings(settings, profile=profile)
        second = normalize_qwen_image21_comfy_settings(first, profile=profile)
        assert second == first
        assert normalize_qwen_image21_comfy_settings(first, profile=profile.key) == first
        if profile.has_lora:
            assert first["lora_strength"] == profile.lora_strength_default
        else:
            assert "lora_strength" not in first


def test_normalize_settings_keeps_lora_strength_for_lora_profile() -> None:
    profile = QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE
    first = normalize_qwen_image21_comfy_settings({"lora_strength": 1.5}, profile=profile)
    assert first["lora_strength"] == 1.5
    assert normalize_qwen_image21_comfy_settings(first, profile=profile) == first


def test_normalize_settings_edit_is_idempotent() -> None:
    dims = {"width": 1536, "height": 1024}
    assert qwen_image21_comfy_expected_edit_dimensions(1536, 1024) == (1248, 832)
    first = normalize_qwen_image21_comfy_settings(
        {},
        profile="qwen21-comfy-normal",
        operation="image_edit",
        reference_count=1,
        reference_dimensions=dims,
    )
    assert (first["width"], first["height"]) == (1248, 832)
    again = normalize_qwen_image21_comfy_settings(
        first,
        profile="qwen21-comfy-normal",
        operation="image_edit",
        reference_count=1,
        reference_dimensions=dims,
    )
    assert again == first


def test_normalize_settings_rejects_non_canonical_profile_and_operation() -> None:
    normal = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    with pytest.raises(QwenImage21ComfyWorkflowError):
        normalize_qwen_image21_comfy_settings({}, profile="unknown-key")
    with pytest.raises(QwenImage21ComfyWorkflowError):
        normalize_qwen_image21_comfy_settings({}, profile=123)
    tampered = replace(normal, default_steps=99)
    with pytest.raises(QwenImage21ComfyWorkflowError):
        normalize_qwen_image21_comfy_settings({}, profile=tampered)
    with pytest.raises(QwenImage21ComfyWorkflowError):
        normalize_qwen_image21_comfy_settings({}, profile=normal, operation="video")
    with pytest.raises(QwenImage21ComfyWorkflowError):
        normalize_qwen_image21_comfy_settings({"steps": 0}, profile=normal)
    with pytest.raises(QwenImage21ComfyWorkflowError):
        normalize_qwen_image21_comfy_settings({"unknown_key": 1}, profile=normal)


def test_normalize_settings_agree_with_bind() -> None:
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    graph = build_qwen_image21_comfy_graph(profile)
    settings = {"positive_prompt": "a red cat", "steps": 30, "cfg": 2.5}
    normalized = normalize_qwen_image21_comfy_settings(settings, profile=profile)
    assert _bind(profile, graph, settings=settings) == _bind(profile, graph, settings=normalized)


def test_validate_semantics_accepts_typed_empty_semantics() -> None:
    validate_qwen_image21_comfy_semantics(None)
    validate_qwen_image21_comfy_semantics({})
    validate_qwen_image21_comfy_semantics({"inpaint": None, "region": {}})
    validate_qwen_image21_comfy_semantics(_EmptyTypedSemantics())
    from generation_studio.image_semantics import ImageGenerationSemantics

    semantics = ImageGenerationSemantics()
    validate_qwen_image21_comfy_semantics(semantics)
    validate_qwen_image21_comfy_semantics(semantics.model_dump(mode="json"))
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_semantics(_EmptyAttributeSemantics())
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_semantics({"inpaint": {"x": 1}})
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_semantics(_NonEmptyTypedSemantics())


@pytest.mark.parametrize("profile", list(QWEN_IMAGE21_COMFY_PROFILES.values()), ids=lambda p: p.key)
def test_catalog_identity_and_spoofing(profile):
    from generation_studio.image_catalog import ResolvedImageSelection, deterministic_image_id

    family = "comfyui-local:qwen-image-21-comfy"
    model = f"{family}:{profile.key}"
    assert profile.engine_id == deterministic_image_id("ien", "comfyui-local")
    assert profile.family_id == deterministic_image_id("ifm", family)
    assert profile.model_id == deterministic_image_id("imd", model)
    assert profile.image_model_selection_id == deterministic_image_id("ims", model)
    selection = ResolvedImageSelection(
        engine_id=profile.engine_id,
        family_id=profile.family_id,
        model_id=profile.model_id,
        image_model_selection_id=profile.image_model_selection_id,
        executor_kind="comfy",
        transport="local",
        provider_family="qwen",
        provider_model_id=profile.provider_model_id,
        workflow_binding={"workflow": profile.workflow},
    )
    assert resolve_qwen_image21_comfy_profile(selection) is profile
    for field in (
        "engine_id",
        "family_id",
        "model_id",
        "image_model_selection_id",
        "provider_model_id",
        "executor_kind",
        "transport",
        "provider_family",
    ):
        assert (
            resolve_qwen_image21_comfy_profile(selection.model_copy(update={field: "forged"}))
            is None
        )
    assert (
        resolve_qwen_image21_comfy_profile(
            selection.model_copy(update={"workflow_binding": {"workflow": "forged"}})
        )
        is None
    )
    assert (
        resolve_qwen_image21_comfy_profile(replace(profile, default_cfg=int(profile.default_cfg)))
        is None
    )
    assert resolve_qwen_image21_comfy_profile(replace(profile, default_width=True)) is None


@pytest.mark.parametrize(
    "key",
    [
        "characters",
        "image_to_image",
        "inpaint",
        "vibes",
        "region",
        "region_plan",
        "regions",
        "precise_references",
        "unknown",
    ],
)
def test_nonempty_semantics_rejected(key):
    with pytest.raises(QwenImage21ComfyWorkflowError):
        validate_qwen_image21_comfy_semantics({key: {"x": 1}})


@pytest.mark.parametrize("profile", list(QWEN_IMAGE21_COMFY_PROFILES.values()), ids=lambda p: p.key)
@pytest.mark.parametrize("count", [0, 1, 2, 10])
def test_immutable_template_dynamic_references(profile, count):
    operation = "image_edit" if count else "t2i"
    template = qwen_image21_comfy_registry_graph(profile, operation)
    snapshot = copy.deepcopy(template)
    bindings = qwen_image21_comfy_runtime_bindings(profile, operation)
    for binding in bindings.values():
        assert binding["input"] in template[binding["node_id"]]["inputs"]
    names = [f"staged/ref{i}.png" for i in range(count)]
    bound = _bind(
        profile,
        template,
        operation=operation,
        references=names,
        reference_dimensions={"width": 1024, "height": 1024} if count else None,
        settings={"seed": 9},
    )
    assert template == snapshot
    for index, name in enumerate(names):
        assert bound[str(100 + index)]["inputs"]["image"] == name
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            profile,
            bound,
            operation=operation,
            references=names,
            reference_dimensions={"width": 1024, "height": 1024} if count else None,
        )
    if count:
        arbitrary = build_qwen_image21_comfy_graph(
            profile, operation=operation, reference_image_names=["a.png"]
        )
        with pytest.raises(QwenImage21ComfyWorkflowError):
            _bind(
                profile,
                arbitrary,
                operation=operation,
                references=names,
                reference_dimensions={"width": 1024, "height": 1024},
            )


@pytest.mark.parametrize(
    "node,field,value",
    [
        ("1", "weight_dtype", "fp8"),
        ("6", "seed", False),
        ("6", "cfg", 1),
        ("6", "model", ["2", 0]),
        ("8", "filename_prefix", "other"),
    ],
)
def test_template_fixed_values_and_types(node, field, value):
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    graph = qwen_image21_comfy_registry_graph(profile, "t2i")
    graph[node]["inputs"][field] = value
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(profile, graph)


@pytest.mark.parametrize(
    "name",
    [
        "a:b.png",
        "C:/a.png",
        "/a.png",
        "a//b.png",
        "./a.png",
        "a/../b.png",
        "a/./b.png",
        "a\x00b.png",
        "a\\b.png",
    ],
)
def test_staged_names_rejected(name):
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            profile,
            qwen_image21_comfy_registry_graph(profile, "image_edit"),
            operation="image_edit",
            references=[name],
            reference_dimensions={"width": 1024, "height": 1024},
        )


@pytest.mark.parametrize("value", [0, -1, True, 1.0, "1"])
def test_invalid_reference_dimensions(value):
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    with pytest.raises(ValueError):
        qwen_image21_comfy_expected_edit_dimensions(value, 1024)
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(
            profile,
            qwen_image21_comfy_registry_graph(profile, "image_edit"),
            operation="image_edit",
            references=["a.png"],
            reference_dimensions={"width": value, "height": 1024},
        )


def test_edit_does_not_require_empty_latent_and_wrong_mode_rejected():
    profile = QWEN_IMAGE21_COMFY_NORMAL_PROFILE
    capabilities = _capabilities(
        node_classes=tuple(n for n in _ALL_NODE_CLASSES if n != "EmptyLatentImage"),
        node_inputs={k: v for k, v in _NODE_INPUTS.items() if k != "EmptyLatentImage"},
    )
    assert not qwen_image21_comfy_missing_components(capabilities, profile, operation="image_edit")
    graph = qwen_image21_comfy_registry_graph(profile, "image_edit")
    _bind(
        profile,
        graph,
        operation="image_edit",
        references=["a.png"],
        reference_dimensions={"width": 1024, "height": 1024},
        capabilities=capabilities,
    )
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(profile, graph, operation="t2i")
    with pytest.raises(QwenImage21ComfyWorkflowError):
        _bind(QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE, qwen_image21_comfy_registry_graph(profile, "t2i"))


@pytest.mark.asyncio
async def test_definition_and_registry_contract():
    import hashlib

    from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
    from generation_studio.workflow import (
        WorkflowRegistry,
        canonical_json,
        definition_semantic_payload,
    )

    registry = WorkflowRegistry()
    hashes = set()
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        for operation in ("t2i", "image_edit"):
            definition = qwen_image21_comfy_workflow_definition(profile, operation)
            assert definition == qwen_image21_comfy_workflow_definition(profile, operation)
            assert definition.graph_template == qwen_image21_comfy_registry_graph(
                profile, operation
            )
            assert definition.runtime_bindings == qwen_image21_comfy_runtime_bindings(
                profile, operation
            )
            assert set(definition.input_slots) == set(definition.runtime_bindings)
            record = await ensure_builtin_qwen_image21_comfy_workflow(
                registry, profile=profile, operation=operation
            )
            assert record is await ensure_builtin_qwen_image21_comfy_workflow(
                registry, profile=profile, operation=operation
            )
            assert (
                record.definition_hash
                == hashlib.sha256(
                    canonical_json(definition_semantic_payload(definition)).encode()
                ).hexdigest()
            )
            hashes.add(record.definition_hash)
    assert len(hashes) == 8

    class Durable:
        compiler_version = "studio-compiler/1"

        def __init__(self):
            self.rows = []
            self.keys = []

        async def list_definitions(self, scope):
            return [
                {
                    "workspace_id": row["workspace_id"],
                    "project_id": row["project_id"],
                    "versions": [row],
                }
                for row in self.rows
            ]

        async def get_version(self, scope, version_id):
            return next(row for row in self.rows if row["workflow_version_id"] == version_id)

        async def create_definition(self, scope, payload, *, idempotency_key):
            from generation_studio.workflow import WorkflowDefinitionInput

            definition = WorkflowDefinitionInput.model_validate(payload)
            graph = WorkflowRegistry._compile(definition, server_values={})
            row = {
                "workspace_id": scope.workspace_id,
                "project_id": scope.project_id,
                "workflow_version_id": f"wfv_{len(self.rows)}",
                "immutable": True,
                "definition_hash": hashlib.sha256(
                    canonical_json(definition_semantic_payload(definition)).encode()
                ).hexdigest(),
                "compiled_graph_hash": hashlib.sha256(canonical_json(graph).encode()).hexdigest(),
                "compiler_version": self.compiler_version,
                "studio_definition": payload,
                "compiled_graph": graph,
                "verification": "unverified",
                "active": False,
            }
            self.keys.append(idempotency_key)
            self.rows.append(row)
            return row

    scope = ScopeContext(
        principal_id="prn_owner_12345678",
        session_id="ses_session_12345678",
        workspace_id="wsp_workspace_12345678",
        project_id="prj_project_12345678",
        role=MembershipRole.OWNER,
    )
    reader = scope.model_copy(update={"role": MembershipRole.EDITOR})
    durable = Durable()
    with pytest.raises(ScopeViolation):
        await ensure_builtin_qwen_image21_comfy_workflow(
            durable, profile=QWEN_IMAGE21_COMFY_NORMAL_PROFILE, operation="t2i", scope=reader
        )
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        for operation in ("t2i", "image_edit"):
            row = await ensure_builtin_qwen_image21_comfy_workflow(
                durable, profile=profile, operation=operation, scope=scope
            )
            assert row["verification"] == "unverified" and row["active"] is False
            assert row is await ensure_builtin_qwen_image21_comfy_workflow(
                durable, profile=profile, operation=operation, scope=reader
            )
    assert len(set(durable.keys)) == len(durable.keys) == 8
