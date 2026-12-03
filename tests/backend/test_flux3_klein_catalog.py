from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import (
    ExecutionManifest,
    ImageExecutionSelection,
    MembershipRole,
    ScopeContext,
    opaque_id,
)
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_FILENAME,
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_CLIP_TYPE,
    FLUX3_KLEIN_ENCODER_FILENAME,
    FLUX3_KLEIN_ENGINE_ID,
    FLUX3_KLEIN_FAMILY_ID,
    FLUX3_KLEIN_PROFILES,
    FLUX3_KLEIN_REQUIRED_NODES,
    FLUX3_KLEIN_SD_FILENAME,
    FLUX3_KLEIN_SD_MODEL_ID,
    FLUX3_KLEIN_SD_SELECTION_ID,
    FLUX3_KLEIN_UPSAMPLER_FILENAME,
    FLUX3_KLEIN_VAE_FILENAME,
    FLUX3_KLEIN_WORKFLOW,
    flux3_klein_profile_for_model_key,
    is_flux3_klein_selection,
    resolve_flux3_klein_profile,
)
from generation_studio.image_catalog import (
    ImageCatalogRegistry,
    ResolvedImageSelection,
    deterministic_image_id,
)
from generation_studio.image_region_prompt import build_region_prompt, region_bbox_1000
from generation_studio.image_semantics import ImageGenerationSemantics


def _capabilities(
    *,
    unets: tuple[str, ...] = (FLUX3_KLEIN_SD_FILENAME, FLUX3_KLEIN_BASE_FILENAME),
    clip_type: tuple[str, ...] = (FLUX3_KLEIN_CLIP_TYPE,),
    encoder_values: tuple[str, ...] = (FLUX3_KLEIN_ENCODER_FILENAME,),
    vae_values: tuple[str, ...] = (FLUX3_KLEIN_VAE_FILENAME,),
    available: bool = True,
) -> ComfyCapabilities:
    return ComfyCapabilities(
        server_version="0.41.3",
        object_info_hash="k" * 64,
        node_classes=tuple(sorted(FLUX3_KLEIN_REQUIRED_NODES)),
        available=available,
        node_input_enums={
            "UNETLoader": {"unet_name": unets},
            "CLIPLoader": {
                "clip_name": (*encoder_values, FLUX3_KLEIN_UPSAMPLER_FILENAME),
                "type": clip_type,
            },
            "VAELoader": {"vae_name": vae_values},
        },
        frontend_version="1.55.17",
        workflow_templates_version="0.11.87",
    )


def test_klein_profile_ids_match_catalog_digest_and_shared_workflow() -> None:
    assert FLUX3_KLEIN_ENGINE_ID == deterministic_image_id("ien", "comfyui-local")
    assert FLUX3_KLEIN_FAMILY_ID == deterministic_image_id("ifm", "comfyui-local:flux3-image-klein")
    assert {profile.model_id for profile in FLUX3_KLEIN_PROFILES} == {
        FLUX3_KLEIN_SD_MODEL_ID,
        FLUX3_KLEIN_BASE_MODEL_ID,
    }
    assert {profile.selection_id for profile in FLUX3_KLEIN_PROFILES} == {
        FLUX3_KLEIN_SD_SELECTION_ID,
        FLUX3_KLEIN_BASE_SELECTION_ID,
    }
    assert FLUX3_KLEIN_WORKFLOW == "builtin_flux3_klein"


def test_klein_catalog_registers_variants_independently_and_exposes_only_real_controls() -> None:
    snapshot = ImageCatalogRegistry(capabilities=_capabilities()).snapshot()
    klein = [item for item in snapshot.selections if item.family_id == FLUX3_KLEIN_FAMILY_ID]
    assert len(klein) == 2
    assert {item.model_id for item in klein} == {FLUX3_KLEIN_SD_MODEL_ID, FLUX3_KLEIN_BASE_MODEL_ID}
    assert all(item.available for item in klein)
    assert all(item.max_input_assets == item.max_reference_assets == 10 for item in klein)
    assert all(item.max_loras == 0 and item.lora_options == () for item in klein)
    assert all(item.workflow_binding == {"workflow": FLUX3_KLEIN_WORKFLOW} for item in snapshot.families if item.family_id == FLUX3_KLEIN_FAMILY_ID)
    by_model = {item.model_id: item for item in klein}
    distilled = by_model[FLUX3_KLEIN_SD_MODEL_ID]
    base = by_model[FLUX3_KLEIN_BASE_MODEL_ID]
    assert distilled.defaults["steps"] == 16 and distilled.defaults["cfg"] == 1.0
    assert base.defaults["steps"] == 50 and base.defaults["cfg"] == 3.5
    assert {control.control_id for control in distilled.controls} == {
        "width", "height", "seed", "steps", "cfg", "auto_mosaic_enabled",
        "prompt_upsampling_enabled", "face_refine_enabled", "hand_refine_enabled",
    }
    assert distilled.structured_capabilities.region_layout
    assert distilled.structured_capabilities.region_edit
    assert distilled.structured_capabilities.region_operations == (
        "create", "keep", "move", "replace", "remove"
    )
    assert distilled.structured_capabilities.image_to_image is False
    assert distilled.structured_capabilities.inpaint_mode == "unsupported"


def test_klein_resolve_rejects_unbound_controls_and_pins_variant_defaults() -> None:
    registry = ImageCatalogRegistry(capabilities=_capabilities())
    selected = next(
        item
        for item in registry.snapshot().selections
        if item.model_id == FLUX3_KLEIN_BASE_MODEL_ID
    )
    resolved = registry.resolve(selected.image_model_selection_id)
    assert resolved.settings["steps"] == 50
    assert resolved.settings["cfg"] == 3.5
    with pytest.raises(ValueError, match="unsupported control"):
        registry.resolve({
            "image_model_selection_id": selected.image_model_selection_id,
            "generation_settings": {"denoise": 0.5},
        })


def test_klein_variants_keep_independent_live_model_availability() -> None:
    snapshot = ImageCatalogRegistry(
        capabilities=_capabilities(unets=(FLUX3_KLEIN_BASE_FILENAME,))
    ).snapshot()
    entries = {
        item.model_id: item
        for item in snapshot.selections
        if item.family_id == FLUX3_KLEIN_FAMILY_ID
    }
    assert entries[FLUX3_KLEIN_BASE_MODEL_ID].available
    assert not entries[FLUX3_KLEIN_SD_MODEL_ID].available
    assert entries[FLUX3_KLEIN_SD_MODEL_ID].issues[0].code == "model_missing"


def test_klein_catalog_resolves_prefixed_and_windows_live_enum_paths_once() -> None:
    capabilities = _capabilities(
        unets=(
            "FLUX3/diffusion_models/flux3_image_klein_sd_int8_convrot.safetensors",
            r"FLUX3\diffusion_models\flux3_image_klein_int8_convrot.safetensors",
        ),
        encoder_values=("FLUX3/text_encoders/qwen3vl_4b_int8_convrot.safetensors",),
        vae_values=(r"FLUX3\vae\flux2-vae.safetensors",),
    )
    registry = ImageCatalogRegistry(capabilities=capabilities)
    entries = {
        item.model_id: item
        for item in registry.snapshot().selections
        if item.family_id == FLUX3_KLEIN_FAMILY_ID
    }
    assert all(item.available for item in entries.values())
    assert registry.resolve(entries[FLUX3_KLEIN_SD_MODEL_ID].image_model_selection_id).provider_model_id == "FLUX3/diffusion_models/flux3_image_klein_sd_int8_convrot.safetensors"
    assert registry.resolve(entries[FLUX3_KLEIN_BASE_MODEL_ID].image_model_selection_id).provider_model_id == r"FLUX3\diffusion_models\flux3_image_klein_int8_convrot.safetensors"

    ambiguous = _capabilities(
        unets=(
            "one/flux3_image_klein_sd_int8_convrot.safetensors",
            "two/flux3_image_klein_sd_int8_convrot.safetensors",
            FLUX3_KLEIN_BASE_FILENAME,
        )
    )
    ambiguous_entry = next(
        item
        for item in ImageCatalogRegistry(capabilities=ambiguous).snapshot().selections
        if item.model_id == FLUX3_KLEIN_SD_MODEL_ID
    )
    assert not ambiguous_entry.available
    assert ambiguous_entry.issues[0].code == "workflow_unavailable"


@pytest.mark.parametrize(
    "capabilities",
    [
        _capabilities(clip_type=()),
        _capabilities(available=False),
        ComfyCapabilities(
            server_version="0.34.0",
            object_info_hash="o" * 64,
            node_classes=("UNETLoader", "CLIPLoader", "VAELoader"),
            available=True,
            node_input_enums={},
        ),
    ],
)
def test_klein_catalog_fails_closed_for_old_or_partial_object_info(capabilities: ComfyCapabilities) -> None:
    entries = [
        item
        for item in ImageCatalogRegistry(capabilities=capabilities).snapshot().selections
        if item.family_id == FLUX3_KLEIN_FAMILY_ID
    ]
    assert entries and all(not item.available for item in entries)
    assert all(item.issues[0].code in {"comfy_unavailable", "required_node_missing"} for item in entries)


def test_is_flux3_klein_selection_requires_exact_variant_identity() -> None:
    valid = ImageExecutionSelection(
        image_model_selection_id=FLUX3_KLEIN_SD_SELECTION_ID,
        engine_id=FLUX3_KLEIN_ENGINE_ID,
        family_id=FLUX3_KLEIN_FAMILY_ID,
        model_id=FLUX3_KLEIN_SD_MODEL_ID,
    )
    assert is_flux3_klein_selection(valid)
    assert not is_flux3_klein_selection(valid.model_copy(update={"model_id": FLUX3_KLEIN_BASE_MODEL_ID}))
    assert not is_flux3_klein_selection(valid.model_copy(update={"family_id": deterministic_image_id("ifm", "comfyui-local:sdxl-illustrious")}))


def test_profile_resolver_requires_exact_four_field_identity_and_matching_variant() -> None:
    distilled = {
        "engine_id": FLUX3_KLEIN_ENGINE_ID,
        "family_id": FLUX3_KLEIN_FAMILY_ID,
        "model_id": FLUX3_KLEIN_SD_MODEL_ID,
        "image_model_selection_id": FLUX3_KLEIN_SD_SELECTION_ID,
        "workflow_binding": {"workflow": FLUX3_KLEIN_WORKFLOW, "variant": "distilled"},
    }
    base = {
        **distilled,
        "model_id": FLUX3_KLEIN_BASE_MODEL_ID,
        "image_model_selection_id": FLUX3_KLEIN_BASE_SELECTION_ID,
        "workflow_binding": {"workflow": FLUX3_KLEIN_WORKFLOW, "variant": "base"},
    }
    assert resolve_flux3_klein_profile(distilled).model_key == "flux3_image_klein_sd_int8"
    assert resolve_flux3_klein_profile(base).model_key == "flux3_image_klein_base_int8"
    assert resolve_flux3_klein_profile(
        {**base, "workflow_binding": {"workflow": FLUX3_KLEIN_WORKFLOW, "variant": "distilled"}}
    ) is None
    assert resolve_flux3_klein_profile(
        {**base, "model_id": FLUX3_KLEIN_SD_MODEL_ID}
    ) is None
    assert resolve_flux3_klein_profile(
        {**base, "family_id": deterministic_image_id("ifm", "comfyui-local:anima")}
    ) is None
    assert resolve_flux3_klein_profile(
        {
            "provider_model_id": FLUX3_KLEIN_BASE_FILENAME,
            "workflow_binding": {"variant": "base"},
        }
    ) is None
    assert flux3_klein_profile_for_model_key(FLUX3_KLEIN_BASE_FILENAME).model_key == "flux3_image_klein_base_int8"

    selection = ImageExecutionSelection(**{key: value for key, value in base.items() if key != "workflow_binding"})
    assert resolve_flux3_klein_profile(selection).model_key == "flux3_image_klein_base_int8"
    resolved = ResolvedImageSelection(
        image_model_selection_id=FLUX3_KLEIN_BASE_SELECTION_ID,
        engine_id=FLUX3_KLEIN_ENGINE_ID,
        family_id=FLUX3_KLEIN_FAMILY_ID,
        model_id=FLUX3_KLEIN_BASE_MODEL_ID,
        executor_kind="comfy",
        workflow_binding=base["workflow_binding"],
    )
    assert resolve_flux3_klein_profile(resolved).model_key == "flux3_image_klein_base_int8"


def _region_plan(kind: str = "edit") -> dict:
    source = "ast_source_12345678"
    box = {"x": 0.0005, "y": 0.1005, "width": 0.3, "height": 0.4}
    region = {
        "region_id": "subject",
        "operation": "create" if kind == "layout" else "move",
        "description": "red flower",
        "target_box": box,
    }
    if kind == "edit":
        region.update({"source_asset_id": source, "source_box": box})
    return {
        "schema_version": 1,
        "kind": kind,
        "target_aspect_ratio": "1:1",
        "regions": [region],
    }


def test_neutral_region_prompt_preserves_half_up_bbox_and_ordered_asset_index() -> None:
    request = SimpleNamespace(
        prompt="base prompt",
        input_images=[SimpleNamespace(asset_id="ast_other_12345678"), SimpleNamespace(asset_id="ast_source_12345678")],
        image_semantics=ImageGenerationSemantics(region_plan=_region_plan()),
    )
    rendered = build_region_prompt(request)
    rows = json.loads(rendered.rsplit("\n", 1)[1])
    assert rows[0]["from"] == "ref_image_1"
    assert rows[0]["src_bbox"] == rows[0]["tgt_bbox"] == [101, 1, 501, 301]
    assert region_bbox_1000({"x": 0.1, "y": 0.2, "width": 0.3, "height": 0.4}) == [200, 100, 600, 400]


def test_execution_manifest_allows_only_bfl_or_exact_klein_region_selection() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    selection = ImageExecutionSelection(
        image_model_selection_id=FLUX3_KLEIN_SD_SELECTION_ID,
        engine_id=FLUX3_KLEIN_ENGINE_ID,
        family_id=FLUX3_KLEIN_FAMILY_ID,
        model_id=FLUX3_KLEIN_SD_MODEL_ID,
        max_input_assets=10,
        max_reference_assets=10,
    )
    manifest = ExecutionManifest(
        run_id=opaque_id("run"),
        scope=scope,
        executor_kind="comfy",
        workflow_definition_id=opaque_id("wfd"),
        workflow_version_id=opaque_id("wfv"),
        workflow_hash="a" * 64,
        compiled_graph_hash="b" * 64,
        compiler_version="test",
        purpose="image_generation",
        prompt="edit",
        image_selection=selection,
        image_semantics=ImageGenerationSemantics(region_plan=_region_plan()),
    )
    assert manifest.image_selection == selection
    rejected = selection.model_copy(update={"family_id": deterministic_image_id("ifm", "comfyui-local:anima")})
    with pytest.raises(ValueError, match="does not support image regions"):
        ExecutionManifest(
            run_id=opaque_id("run"),
            scope=scope,
            executor_kind="comfy",
            workflow_definition_id=opaque_id("wfd"),
            workflow_version_id=opaque_id("wfv"),
            workflow_hash="a" * 64,
            compiled_graph_hash="b" * 64,
            compiler_version="test",
            purpose="image_generation",
            prompt="edit",
            image_selection=rejected,
            image_semantics=ImageGenerationSemantics(region_plan=_region_plan()),
        )
