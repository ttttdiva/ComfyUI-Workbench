from __future__ import annotations

import asyncio

import pytest
from generation_studio.comfy import (
    ComfyCapabilities,
    FakeComfyAdapter,
    comfy_checkpoint_model_id,
    comfy_checkpoint_options,
)
from generation_studio.image_catalog import (
    CHATGPT_BROWSER_MODEL_ID,
    CHATGPT_BROWSER_PROVIDER_ID,
    GEMINI_BROWSER_MODEL_ID,
    GEMINI_BROWSER_PROVIDER_ID,
    ImageCatalogRegistry,
)
from generation_studio.novelai_image_provider import (
    NOVELAI_V4_5_MODEL_ID,
    NOVELAI_V5_CURATED_MODEL_ID,
    NOVELAI_V5_FULL_MODEL_ID,
)
from generation_studio.qwen_image21_provider import (
    QWEN_IMAGE21_ANYANGLE_MODEL_ID,
    QWEN_IMAGE21_ANYANGLE_PROMPT,
    QWEN_IMAGE21_ANYANGLE_RECIPE_ID,
    QWEN_IMAGE21_MODEL_ID,
    QWEN_IMAGE21_PROVIDER_ID,
)


def _capabilities(*, checkpoints: tuple[str, ...] = (), available: bool = True) -> ComfyCapabilities:
    classes = ("CheckpointLoaderSimple", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage")
    return ComfyCapabilities(
        server_version="test",
        object_info_hash="a" * 64,
        node_classes=classes,
        available=available,
        node_input_enums={"CheckpointLoaderSimple": {"ckpt_name": checkpoints}, "KSampler": {"sampler_name": ("euler",), "scheduler": ("normal",)}},
    )


def test_local_comfy_selection_exposes_opaque_lora_inventory() -> None:
    adapter = FakeComfyAdapter(
        checkpoint_names=("foo/model.safetensors",),
        sampler_names=("euler",),
        scheduler_names=("normal",),
        lora_names=("characters/hero.safetensors", "styles/ink.safetensors"),
    )
    capabilities = asyncio.run(adapter.capabilities())
    selection = next(
        item
        for item in ImageCatalogRegistry(capabilities=capabilities).snapshot().selections
        if item.executor_kind == "comfy"
    )
    assert selection.max_loras == 4
    assert [item.label for item in selection.lora_options] == [
        "characters/hero.safetensors",
        "styles/ink.safetensors",
    ]
    assert all(item.adapter_id.startswith("wad_") for item in selection.lora_options)
    assert all("/" not in item.adapter_id and "\\" not in item.adapter_id for item in selection.lora_options)


def test_local_regional_capability_is_compositional_and_fail_closed() -> None:
    base = _capabilities(checkpoints=("foo/model.safetensors",))
    base_registry = ImageCatalogRegistry(capabilities=base, novelai_credential_configured=True)
    base_selection = next(item for item in base_registry.snapshot().selections if item.executor_kind == "comfy")
    assert base_selection.structured_capabilities.multi_character is False
    assert base_selection.structured_capabilities.inpaint_mode == "unsupported"

    regional = ComfyCapabilities(
        server_version=base.server_version,
        object_info_hash="b" * 64,
        node_classes=base.node_classes + ("ConditioningSetAreaPercentage", "ConditioningCombine"),
        models=base.models,
        available=base.available,
        node_inputs=base.node_inputs,
        node_input_enums=base.node_input_enums,
    )
    regional_registry = ImageCatalogRegistry(capabilities=regional, novelai_credential_configured=True)
    regional_selection = next(item for item in regional_registry.snapshot().selections if item.executor_kind == "comfy")
    assert regional_selection.structured_capabilities.multi_character is True
    assert regional_selection.structured_capabilities.max_character_prompts == 3
    assert regional_selection.structured_capabilities.character_region_fallback is True
    assert regional_selection.structured_capabilities.per_character_negative_prompt is True
    assert regional_selection.structured_capabilities.inpaint_mode == "unsupported"

    both = ComfyCapabilities(
        server_version=regional.server_version,
        object_info_hash="c" * 64,
        node_classes=regional.node_classes + (
            "LoadImage",
            "ImageToMask",
            "VAEEncode",
            "SetLatentNoiseMask",
            "ImageCompositeMasked",
        ),
        models=regional.models,
        available=regional.available,
        node_inputs=regional.node_inputs,
        node_input_enums=regional.node_input_enums,
    )
    both_selection = next(
        item
        for item in ImageCatalogRegistry(capabilities=both, novelai_credential_configured=True).snapshot().selections
        if item.executor_kind == "comfy"
    )
    assert both_selection.structured_capabilities.multi_character is True
    assert both_selection.structured_capabilities.inpaint_mode == "fallback"
    assert both_selection.max_input_assets == 2


def test_live_sdxl_controlnet_projects_one_pose_structure_reference() -> None:
    base = _capabilities(checkpoints=("foo/model.safetensors",))
    node_inputs = {
        **base.node_inputs,
        "LoadImage": ("image",),
        "ControlNetLoader": ("control_net_name",),
        "ControlNetApplyAdvanced": ("positive", "negative", "control_net", "image", "strength", "start_percent", "end_percent"),
    }
    node_enums = {
        **base.node_input_enums,
        "ControlNetLoader": {"control_net_name": ("pose/openpose.safetensors",)},
    }
    capabilities = ComfyCapabilities(
        server_version=base.server_version,
        object_info_hash="d" * 64,
        node_classes=base.node_classes + ("LoadImage", "ControlNetLoader", "ControlNetApplyAdvanced"),
        models=base.models,
        available=True,
        node_inputs=node_inputs,
        node_input_enums=node_enums,
    )
    selection = next(item for item in ImageCatalogRegistry(capabilities=capabilities).snapshot().selections if item.executor_kind == "comfy")
    assert selection.max_input_assets >= 1
    assert selection.max_reference_assets >= 1
    assert "pose_structure" in selection.supported_attachment_roles
    assert selection.quality_availability["controlnet"]["available"] is True
    assert any(control.control_id == "auto_mosaic_enabled" for control in selection.controls)


def test_builtin_novelai_entries_use_canonical_ids_and_known_mapping_without_marker() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities(available=False), novelai_credential_configured=True)
    snapshot = registry.snapshot()
    models = {item.model_id for item in snapshot.models}
    assert {NOVELAI_V4_5_MODEL_ID, NOVELAI_V5_CURATED_MODEL_ID, NOVELAI_V5_FULL_MODEL_ID}.issubset(
        {getattr(entry, "provider_model_id", None) for entry in registry._entries}
    )
    assert all(
        item.available
        for item in snapshot.models
        if item.executor_kind == "remote_image" and item.label.startswith("NovelAI")
    )
    assert all(item.image_model_selection_id.startswith("ims_") for item in snapshot.selections)
    assert snapshot.defaults["image_model_selection_id"] in {item.image_model_selection_id for item in snapshot.selections}
    assert models
    remote = {
        item.label: item
        for item in snapshot.selections
        if item.executor_kind == "remote_image"
    }
    assert remote["NovelAI V5 Full"].max_reference_assets == 18
    assert remote["NovelAI V5 Full"].max_input_assets == 18
    assert remote["NovelAI V5 Curated"].max_reference_assets == 18
    assert remote["NovelAI V5 Curated"].max_input_assets == 18
    assert remote["NovelAI V5 Full"].generic_reference_requires_metered_confirmation is True
    assert remote["NovelAI V5 Curated"].generic_reference_requires_metered_confirmation is True
    assert remote["NovelAI V4.5 Full"].max_reference_assets == 3
    assert remote["NovelAI V4.5 Full"].max_input_assets == 18
    assert remote["NovelAI V4.5 Full"].generic_reference_requires_metered_confirmation is True


def test_native_cloud_entries_are_unavailable_without_named_credentials() -> None:
    registry = ImageCatalogRegistry(
        capabilities=_capabilities(available=False),
        novelai_credential_configured=True,
        openai_credential_configured=False,
        gemini_credential_configured=False,
    )
    remote = {
        item.provider_family: item
        for item in registry.snapshot().models
        if item.transport == "api"
    }
    assert remote["chatgpt"].available is False
    assert remote["chatgpt"].issues[0].code == "credential_missing"
    assert remote["gemini"].available is False
    assert remote["gemini"].issues[0].code == "credential_missing"


def test_browser_cloud_entries_are_primary_per_provider_and_never_use_api_credentials() -> None:
    registry = ImageCatalogRegistry(
        capabilities=_capabilities(available=False),
        novelai_credential_configured=False,
        openai_credential_configured=False,
        gemini_credential_configured=False,
        browser_status={
            CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True},
            GEMINI_BROWSER_PROVIDER_ID: {"available": False, "browser_ready": True, "reason_code": "browser_login_required"},
        },
        include_comfy=False,
    )
    snapshot = registry.snapshot()
    browser = {item.provider_family: item for item in snapshot.selections if item.transport == "browser"}
    api = {item.provider_family: item for item in snapshot.selections if item.transport == "api"}

    assert browser["chatgpt"].available is True
    assert browser["chatgpt"].default_for_provider is True
    assert browser["gemini"].available is False
    assert browser["gemini"].default_for_provider is True
    assert browser["gemini"].issues[0].code == "browser_login_required"
    assert api["chatgpt"].available is False
    assert api["chatgpt"].issues[0].code == "credential_missing"
    assert api["gemini"].available is False
    assert api["gemini"].issues[0].code == "credential_missing"
    assert snapshot.provider_defaults == {
        "chatgpt": browser["chatgpt"].image_model_selection_id,
        "gemini": browser["gemini"].image_model_selection_id,
    }
    assert browser["chatgpt"].controls and {control.control_id for control in browser["chatgpt"].controls} <= {"aspect_ratio", "auto_mosaic_enabled"}
    assert browser["gemini"].controls and {control.control_id for control in browser["gemini"].controls} <= {"aspect_ratio", "auto_mosaic_enabled"}
    assert registry.resolve(browser["chatgpt"].image_model_selection_id).transport == "browser"
    with pytest.raises(ValueError) as error:
        registry.resolve(browser["gemini"].image_model_selection_id)
    assert error.value.issue.code == "browser_login_required"


def test_browser_entries_default_to_connection_required_without_runtime_status() -> None:
    snapshot = ImageCatalogRegistry(include_comfy=False).snapshot()
    browser = [item for item in snapshot.selections if item.transport == "browser"]
    assert {item.provider_family for item in browser} == {"chatgpt", "gemini"}
    assert all(not item.available for item in browser)
    assert {item.issues[0].code for item in browser} == {"browser_connection_required"}
    assert {item.default_for_provider for item in browser} == {True}
    # Public model/selection IDs stay opaque while the server-side entry map
    # retains the concrete browser wire IDs.
    assert all(item.model_id.startswith("imd_") for item in browser)
    assert {
        entry.provider_model_id
        for entry in ImageCatalogRegistry(include_comfy=False)._entries
        if entry.transport == "browser"
    } == {CHATGPT_BROWSER_MODEL_ID, GEMINI_BROWSER_MODEL_ID}


def test_browser_availability_requires_browser_ready_attestation() -> None:
    marker_only = ImageCatalogRegistry(
        include_comfy=False,
        browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True}},
    ).snapshot()
    chatgpt_marker = next(item for item in marker_only.selections if item.provider_family == "chatgpt" and item.transport == "browser")
    assert chatgpt_marker.available is False
    assert chatgpt_marker.issues[0].code == "browser_connection_required"

    connected = ImageCatalogRegistry(
        include_comfy=False,
        browser_status={CHATGPT_BROWSER_PROVIDER_ID: {"available": True, "browser_ready": True}},
    ).snapshot()
    chatgpt_connected = next(item for item in connected.selections if item.provider_family == "chatgpt" and item.transport == "browser")
    assert chatgpt_connected.available is True


@pytest.mark.parametrize("preferred_family", ["chatgpt", "gemini", "chatgpt_browser"])
def test_explicit_browser_provider_preference_becomes_global_catalog_default(preferred_family: str) -> None:
    registry = ImageCatalogRegistry(
        include_comfy=False,
        preferred_provider_family=preferred_family,
        browser_status={
            CHATGPT_BROWSER_PROVIDER_ID: {"available": False, "browser_ready": False},
            GEMINI_BROWSER_PROVIDER_ID: {"available": False, "browser_ready": False},
        },
    )
    snapshot = registry.snapshot()
    selected = next(item for item in snapshot.selections if item.image_model_selection_id == snapshot.defaults["image_model_selection_id"])
    assert selected.provider_family == ("chatgpt" if preferred_family.startswith("chatgpt") else "gemini")
    assert selected.transport == "browser"
    assert selected.default_for_provider is True
    assert selected.available is False


def test_novelai_catalog_projects_structured_capability_caps() -> None:
    registry = ImageCatalogRegistry(
        capabilities=_capabilities(available=False),
        novelai_credential_configured=True,
    )
    remote = {
        item.label: item
        for item in registry.snapshot().selections
        if item.executor_kind == "remote_image"
    }

    v5_full = remote["NovelAI V5 Full"]
    assert v5_full.structured_capabilities.multi_character is True
    assert v5_full.structured_capabilities.max_character_prompts == 22
    assert v5_full.structured_capabilities.image_to_image is True
    assert v5_full.structured_capabilities.inpaint_mode == "native"
    assert v5_full.structured_capabilities.vibe_transfer is False
    assert v5_full.structured_capabilities.alpha_output is True
    assert v5_full.structured_capabilities.character_action_tags is True

    v5_curated = remote["NovelAI V5 Curated"]
    assert v5_curated.structured_capabilities.inpaint_mode == "fallback"
    assert v5_curated.structured_capabilities.vibe_transfer is False

    v45 = remote["NovelAI V4.5 Full"]
    assert v45.structured_capabilities.max_character_prompts == 6
    assert v45.structured_capabilities.vibe_transfer is True
    assert v45.structured_capabilities.max_vibes == 16
    assert v45.structured_capabilities.character_action_tags is True


def test_novelai_catalog_default_follows_operator_profile() -> None:
    v45 = ImageCatalogRegistry(novelai_credential_configured=True).snapshot()
    assert next(
        item for item in v45.selections
        if item.image_model_selection_id == v45.defaults["image_model_selection_id"]
    ).label == "NovelAI V4.5 Full"

    v5 = ImageCatalogRegistry(
        novelai_credential_configured=True,
        default_novelai_api_model_id="nai-diffusion-5-full",
    ).snapshot()
    assert next(
        item for item in v5.selections
        if item.image_model_selection_id == v5.defaults["image_model_selection_id"]
    ).label == "NovelAI V5 Full"


def test_novelai_catalog_rejects_unknown_default_and_exposes_only_builtins() -> None:
    registry = ImageCatalogRegistry(
        capabilities=_capabilities(available=False),
        novelai_credential_configured=True,
    )
    novelai_models = [
        item
        for item in registry.snapshot().models
        if item.provider_family == "novelai"
    ]
    assert {item.label for item in novelai_models} == {
        "NovelAI V4.5 Full",
        "NovelAI V5 Curated",
        "NovelAI V5 Full",
    }
    assert len(novelai_models) == 3

    with pytest.raises(ValueError, match="supported NovelAI model"):
        ImageCatalogRegistry(default_novelai_api_model_id="nai-diffusion-6-full")


def test_checkpoint_inventory_is_opaque_and_missing_checkpoint_fails_closed() -> None:
    capabilities = _capabilities(checkpoints=("foo/model.safetensors", "other/model.safetensors"))
    options = comfy_checkpoint_options(capabilities)
    assert len(options) == 2
    assert all(option.model_id.startswith("imd_") for option in options)
    assert all("/" not in option.model_id and "\\" not in option.model_id for option in options)
    registry = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=False)
    selected_id = comfy_checkpoint_model_id("foo/model.safetensors")
    selected = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy" and item.model_id == selected_id)
    resolved = registry.resolve(selected.image_model_selection_id, capabilities=capabilities)
    assert resolved.model_id == selected.model_id
    disappeared = _capabilities(checkpoints=("other/model.safetensors",))
    with pytest.raises(ValueError) as error:
        registry.resolve(selected.image_model_selection_id, capabilities=disappeared)
    assert error.value.issue.code == "model_missing"


def test_builtin_sdxl_catalog_excludes_known_non_sdxl_checkpointloader_entries() -> None:
    capabilities = _capabilities(checkpoints=(
        r"anime\waiIllustriousSDXL_v160.safetensors",
        r"wan\wan2.2_s2v_14B_fp8_scaled.safetensors",
        "DasiwaWAN22I2V14BTruevision_snatchkissHighV11-fp8-e4m3fn-mixed.safetensors",
        "sam3.1_multiplex_fp16.safetensors",
        "flux1-dev-fp8.safetensors",
        "unknown-custom-sdxl.safetensors",
    ))
    snapshot = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=False).snapshot()
    family = next(item for item in snapshot.families if item.label == "SDXL / Illustrious")
    labels = {item.label for item in snapshot.selections if item.family_id == family.family_id}
    assert "waiIllustriousSDXL_v160.safetensors" in labels
    assert "unknown-custom-sdxl.safetensors" in labels
    assert not any("wan" in label.casefold() for label in labels)
    assert not any("sam3" in label.casefold() for label in labels)
    assert not any("flux1-" in label.casefold() for label in labels)


def test_checkpoint_selection_id_is_separator_stable_but_provider_name_is_raw() -> None:
    slash = "anime/animagineXLV3_v30.safetensors"
    backslash = r"anime\animagineXLV3_v30.safetensors"
    slash_capabilities = _capabilities(checkpoints=(slash,))
    backslash_capabilities = _capabilities(checkpoints=(backslash,))
    slash_selection = next(item for item in ImageCatalogRegistry(capabilities=slash_capabilities, novelai_credential_configured=False).snapshot().selections if item.executor_kind == "comfy")
    backslash_registry = ImageCatalogRegistry(capabilities=backslash_capabilities, novelai_credential_configured=False)
    backslash_selection = next(item for item in backslash_registry.snapshot().selections if item.executor_kind == "comfy")
    assert backslash_selection.image_model_selection_id == slash_selection.image_model_selection_id
    resolved = backslash_registry.resolve(backslash_selection.image_model_selection_id, capabilities=backslash_capabilities)
    assert resolved.provider_model_id == backslash


def test_unavailable_comfy_is_visible_with_actionable_issue_and_future_family_registers() -> None:
    registry = ImageCatalogRegistry(capabilities=None, novelai_credential_configured=False)
    snapshot = registry.snapshot()
    unavailable = next(item for item in snapshot.selections if item.executor_kind == "comfy")
    assert not unavailable.available
    assert unavailable.issues[0].code == "comfy_unavailable"

    engine_id = registry.register_engine(key="anima", label="Anima 3.8B", executor_kind="comfy")
    family_id = registry.register_family(engine_key="anima", key="anima-3.8b", label="Anima 3.8B", executor_kind="comfy")
    model_id = registry.register_model(engine_key="anima", family_key="anima-3.8b", key="future", label="Future checkpoint", executor_kind="comfy")
    assert engine_id.startswith("ien_") and family_id.startswith("ifm_") and model_id.startswith("imd_")


def test_live_sampler_scheduler_are_projected_without_paths() -> None:
    adapter = FakeComfyAdapter(checkpoint_names=("foo/model.safetensors",), sampler_names=("euler",), scheduler_names=("normal",))
    capabilities = asyncio.run(adapter.capabilities())
    registry = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=True)
    selection = next(item for item in registry.snapshot().selections if item.executor_kind == "comfy")
    controls = {control.control_id: control for control in selection.controls}
    assert controls["sampler_name"].options[0].option_id.startswith("sam_")
    assert controls["scheduler"].options[0].option_id.startswith("sch_")


def test_anima_catalog_exposes_opaque_lllite_reference_controls() -> None:
    capabilities = ComfyCapabilities(
        server_version="test",
        object_info_hash="b" * 64,
        node_classes=("UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage", "KSampler", "VAEDecode", "SaveImage"),
        available=True,
        node_input_enums={
            "UNETLoader": {"unet_name": ("animaCatTower_v01.safetensors",)},
            "CLIPLoader": {"clip_name": ("qwen_3_06b_base.safetensors",)},
            "VAELoader": {"vae_name": ("qwen_image_vae.safetensors",)},
            "KSampler": {"sampler_name": ("er_sde",), "scheduler": ("simple",)},
        },
    )
    registry = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=True)
    selection = next(item for item in registry.snapshot().selections if item.label == "Anima Cat Tower v0.1")
    controls = {control.control_id: control for control in selection.controls}
    assert controls["reference_mode"].default == "none"
    options = {item.option_id: item.label for item in controls["reference_mode"].options}
    assert set(options) == {"none", "anima_lllite", "anima_snapref_char", "anima_ref_adapter_v2"}
    assert "Anima Kawai LLLite" in options["anima_lllite"]
    assert "SnapRef" in options["anima_snapref_char"]
    assert "Anima Ref Adapter v2" in options["anima_ref_adapter_v2"]
    assert controls["reference_patch_id"].options[0].option_id == "anima_lllite_v1"
    assert selection.max_input_assets == 0


def test_anima_catalog_advertises_one_reference_only_when_lllite_is_live() -> None:
    capabilities = ComfyCapabilities(
        server_version="test",
        object_info_hash="c" * 64,
        node_classes=(
            "UNETLoader", "CLIPLoader", "VAELoader", "CLIPTextEncode", "EmptyLatentImage",
            "KSampler", "VAEDecode", "SaveImage", "LoadImage", "ModelPatchLoader", "AnimaLLLiteApply",
        ),
        available=True,
        node_input_enums={
            "UNETLoader": {"unet_name": ("animaCatTower_v01.safetensors",)},
            "CLIPLoader": {"clip_name": ("qwen_3_06b_base.safetensors",)},
            "VAELoader": {"vae_name": ("qwen_image_vae.safetensors",)},
            "ModelPatchLoader": {"name": ("anima-lllite-any-test-like-v2.safetensors",)},
        },
    )
    registry = ImageCatalogRegistry(capabilities=capabilities, novelai_credential_configured=True)
    selection = next(item for item in registry.snapshot().selections if item.label == "Anima Cat Tower v0.1")
    assert selection.max_input_assets == 1
    assert registry.resolve(selection.image_model_selection_id).max_input_assets == 1


def test_qwen_base_and_anyangle_are_separate_selections() -> None:
    registry = ImageCatalogRegistry(
        qwen_image21_issue=None,
        qwen_image21_anyangle_issue="lora_missing",
        include_comfy=False,
    )
    snapshot = registry.snapshot()
    qwen = [item for item in snapshot.selections if item.provider_family == "qwen"]
    assert len(qwen) == 2
    base = next(item for item in qwen if item.max_reference_assets == 10)
    anyangle = next(item for item in qwen if item.max_reference_assets == 2)
    assert base.available and not anyangle.available
    assert anyangle.issues[0].code == "lora_missing"
    assert "AnyAngle" in anyangle.label
    assert base.image_model_selection_id != anyangle.image_model_selection_id
    resolved_base = registry.resolve(base.image_model_selection_id)
    assert (resolved_base.provider_id, resolved_base.provider_model_id) == (
        QWEN_IMAGE21_PROVIDER_ID,
        QWEN_IMAGE21_MODEL_ID,
    )
    with pytest.raises(ValueError, match="lora_missing"):
        registry.resolve(anyangle.image_model_selection_id)


def test_qwen_anyangle_available_when_issue_cleared() -> None:
    registry = ImageCatalogRegistry(
        qwen_image21_issue=None,
        qwen_image21_anyangle_issue=None,
        include_comfy=False,
    )
    anyangle = next(
        item
        for item in registry.snapshot().selections
        if item.provider_family == "qwen" and item.max_reference_assets == 2
    )
    assert anyangle.available
    resolved = registry.resolve(anyangle.image_model_selection_id)
    assert resolved.provider_model_id == QWEN_IMAGE21_ANYANGLE_MODEL_ID
    assert resolved.fixed_recipe is not None
    assert resolved.fixed_recipe.recipe_id == QWEN_IMAGE21_ANYANGLE_RECIPE_ID


def test_qwen_anyangle_fixed_recipe_projection_and_controls() -> None:
    registry = ImageCatalogRegistry(
        qwen_image21_issue=None,
        qwen_image21_anyangle_issue=None,
        include_comfy=False,
    )
    anyangle = next(
        item
        for item in registry.snapshot().selections
        if item.provider_family == "qwen" and item.max_reference_assets == 2
    )
    recipe = anyangle.fixed_recipe
    assert recipe is not None
    assert recipe.recipe_id == QWEN_IMAGE21_ANYANGLE_RECIPE_ID
    assert recipe.prompt == QWEN_IMAGE21_ANYANGLE_PROMPT
    assert recipe.prompt_editable is False
    assert [slot.role for slot in recipe.input_slots] == ["camera_guide", "source_image"]
    assert [slot.image_number for slot in recipe.input_slots] == [1, 2]
    assert recipe.fixed_parameters.lora_strength == 1.0
    assert recipe.fixed_parameters.scale == 3.0
    assert len(recipe.notices) == 3
    assert anyangle.defaults["scale"] == 3.0
    assert anyangle.defaults["alpha_output"] is False
    assert anyangle.defaults["steps"] == 40
    control_ids = {control.control_id for control in anyangle.controls}
    assert "scale" not in control_ids
    assert "alpha_output" not in control_ids
    steps = next(control for control in anyangle.controls if control.control_id == "steps")
    assert steps.minimum == 20 and steps.maximum == 80 and steps.default == 40
    assert anyangle.supported_attachment_roles == ("camera_guide", "source_image")
    model = next(item for item in registry.snapshot().models if item.image_model_selection_id == anyangle.image_model_selection_id)
    assert model.capabilities == ("reference_edit", "camera_angle_transfer")
    assert model.structured_capabilities.image_to_image is False
    assert model.structured_capabilities.inpaint_mode == "unsupported"
    assert model.structured_capabilities.vibe_transfer is False
    assert model.structured_capabilities.alpha_output is False
    public = anyangle.model_dump_json()
    assert "D:" not in public
    assert "D:/" not in public
    assert "hf_" not in public
    assert "e4d7a0d44a45ed62daabd0f2484a1a59046618a4c47e76b1eab5e386a7a35d8a" not in public
    assert QWEN_IMAGE21_ANYANGLE_MODEL_ID not in public
    assert "GENERATION_STUDIO_QWEN_IMAGE21_ANYANGLE_ADAPTER_ROOT" not in public
