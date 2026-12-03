from __future__ import annotations

import hashlib

import pytest
from generation_studio.comfy import ComfyCapabilities
from generation_studio.flux3_klein_profiles import (
    FLUX3_KLEIN_BASE_MODEL_ID,
    FLUX3_KLEIN_BASE_SELECTION_ID,
    FLUX3_KLEIN_ENGINE_ID,
    FLUX3_KLEIN_FAMILY_ID,
)
from generation_studio.moss_image_profiles import (
    MOSS_IMAGE_CLIP_TYPE,
    MOSS_IMAGE_DMD_MODEL_ID,
    MOSS_IMAGE_DMD_PROFILE,
    MOSS_IMAGE_ENCODER_FILENAME,
    MOSS_IMAGE_ENGINE_ID,
    MOSS_IMAGE_ENGINE_KEY,
    MOSS_IMAGE_FAMILY_ID,
    MOSS_IMAGE_FAMILY_KEY,
    MOSS_IMAGE_FILENAME,
    MOSS_IMAGE_MAX_REFERENCES,
    MOSS_IMAGE_MODEL_ID,
    MOSS_IMAGE_MODEL_KEY,
    MOSS_IMAGE_PROFILE,
    MOSS_IMAGE_PROFILES,
    MOSS_IMAGE_SELECTION_ID,
    MOSS_IMAGE_VAE_FILENAME,
    MOSS_IMAGE_WORKFLOW,
    MOSS_SERENITY_BF16_FILENAME,
    MOSS_SERENITY_BF16_SHA256,
    MOSS_SERENITY_BF16_SIZE,
    MOSS_SERENITY_DIT_SHA256,
    MOSS_SERENITY_DIT_SIZE,
    MOSS_SERENITY_DMD_LORA_FILENAME,
    MOSS_SERENITY_DMD_LORA_SHA256,
    MOSS_SERENITY_DMD_LORA_SIZE,
    MOSS_SERENITY_FAMILY_ID,
    MOSS_SERENITY_PROFILE,
    MOSS_SERENITY_TURBO_MODEL_ID,
    MOSS_SERENITY_TURBO_PROFILE,
    MOSS_SERENITY_TURBO_SELECTION_ID,
    MOSS_SERENITY_VAE_ALIASES,
    MOSS_SERENITY_WORKFLOW,
    is_moss_image_selection,
    moss_image_dmd_lora_for_adapter,
    moss_image_dmd_lora_live_candidates,
    moss_image_missing_components,
    resolve_moss_image_profile,
)


def _deterministic_id(prefix: str, canonical_key: str) -> str:
    digest = hashlib.sha256(
        f"generation-studio:{prefix}:{canonical_key}".encode()
    ).hexdigest()[:32]
    return f"{prefix}_{digest}"


def _exact_selection(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "engine_id": MOSS_IMAGE_ENGINE_ID,
        "family_id": MOSS_IMAGE_FAMILY_ID,
        "model_id": MOSS_IMAGE_MODEL_ID,
        "image_model_selection_id": MOSS_IMAGE_SELECTION_ID,
        "workflow_binding": {"workflow": MOSS_IMAGE_WORKFLOW},
    }
    payload.update(overrides)
    return payload


def test_moss_image_ids_are_stable_across_two_digest_calls() -> None:
    first_engine = _deterministic_id("ien", MOSS_IMAGE_ENGINE_KEY)
    second_engine = _deterministic_id("ien", MOSS_IMAGE_ENGINE_KEY)
    first_family = _deterministic_id("ifm", f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}")
    second_family = _deterministic_id("ifm", f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}")
    model_key = f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}:{MOSS_IMAGE_MODEL_KEY}"
    first_model = _deterministic_id("imd", model_key)
    second_model = _deterministic_id("imd", model_key)
    first_selection = _deterministic_id("ims", model_key)
    second_selection = _deterministic_id("ims", model_key)
    assert first_engine == second_engine == MOSS_IMAGE_ENGINE_ID
    assert first_family == second_family == MOSS_IMAGE_FAMILY_ID
    assert first_model == second_model == MOSS_IMAGE_MODEL_ID
    assert first_selection == second_selection == MOSS_IMAGE_SELECTION_ID
    assert MOSS_IMAGE_ENGINE_ID == FLUX3_KLEIN_ENGINE_ID
    assert MOSS_IMAGE_WORKFLOW == "builtin_moss_image"
    assert len(MOSS_IMAGE_PROFILES) == 4
    assert MOSS_IMAGE_PROFILE.label == "MOSS-Image SFT BF16"
    assert MOSS_IMAGE_DMD_PROFILE.model_id == MOSS_IMAGE_DMD_MODEL_ID
    assert MOSS_IMAGE_DMD_PROFILE.default_steps == 8
    assert MOSS_IMAGE_DMD_PROFILE.default_cfg == 1.0
    assert [item.default_strength for item in MOSS_IMAGE_DMD_PROFILE.dmd_loras] == [1.0, 0.7]
    assert MOSS_IMAGE_MAX_REFERENCES == 0


def test_is_moss_image_selection_requires_exact_four_field_identity() -> None:
    assert is_moss_image_selection(_exact_selection())
    assert resolve_moss_image_profile(_exact_selection()) is MOSS_IMAGE_PROFILE
    assert not is_moss_image_selection(
        {
            "provider_model_id": MOSS_IMAGE_FILENAME,
            "family_label": "MOSS-Image",
            "workflow_binding": {"workflow": MOSS_IMAGE_WORKFLOW},
        }
    )
    assert not is_moss_image_selection({"family_id": MOSS_IMAGE_FAMILY_ID})
    assert not is_moss_image_selection({"model_id": MOSS_IMAGE_MODEL_ID})
    assert resolve_moss_image_profile({"provider_model_id": MOSS_IMAGE_FILENAME}) is None


def test_image_selection_id_alias_resolves_the_same_profile() -> None:
    payload = _exact_selection()
    del payload["image_model_selection_id"]
    payload["image_selection_id"] = MOSS_IMAGE_SELECTION_ID
    assert is_moss_image_selection(payload)
    assert resolve_moss_image_profile(payload) is MOSS_IMAGE_PROFILE


def test_is_moss_image_selection_rejects_mixed_klein_or_anima_ids() -> None:
    anima_family_id = _deterministic_id("ifm", "comfyui-local:anima-cat-tower")
    assert not is_moss_image_selection(
        _exact_selection(family_id=FLUX3_KLEIN_FAMILY_ID)
    )
    assert not is_moss_image_selection(
        _exact_selection(
            model_id=FLUX3_KLEIN_BASE_MODEL_ID,
            image_model_selection_id=FLUX3_KLEIN_BASE_SELECTION_ID,
        )
    )
    assert not is_moss_image_selection(
        {
            "engine_id": FLUX3_KLEIN_ENGINE_ID,
            "family_id": FLUX3_KLEIN_FAMILY_ID,
            "model_id": FLUX3_KLEIN_BASE_MODEL_ID,
            "image_model_selection_id": FLUX3_KLEIN_BASE_SELECTION_ID,
        }
    )
    assert not is_moss_image_selection(_exact_selection(family_id=anima_family_id))
    assert resolve_moss_image_profile(
        _exact_selection(workflow_binding={"workflow": "builtin_flux3_klein"})
    ) is None
    assert resolve_moss_image_profile(
        _exact_selection(workflow_binding={"workflow": "builtin_anima"})
    ) is None


def test_moss_image_missing_components_name_dit_encoder_and_vae() -> None:
    missing = moss_image_missing_components(
        ComfyCapabilities(
            server_version="0.41.0",
            object_info_hash="m" * 64,
            node_classes=tuple(sorted(MOSS_IMAGE_PROFILE.defaults)),
            available=True,
            node_input_enums={},
        )
    )
    joined = " ".join(missing)
    assert MOSS_IMAGE_FILENAME in joined
    assert MOSS_IMAGE_ENCODER_FILENAME in joined
    assert MOSS_IMAGE_VAE_FILENAME in joined
    ready = moss_image_missing_components(
        ComfyCapabilities(
            server_version="0.41.0",
            object_info_hash="m" * 64,
            node_classes=(
                "UNETLoader",
                "CLIPLoader",
                "VAELoader",
                "CLIPTextEncode",
                "EmptyFlux2LatentImage",
                "SkipLayerGuidanceDiTSimple",
                "KSampler",
                "VAEDecode",
                "SaveImage",
            ),
            available=True,
            node_input_enums={
                "UNETLoader": {"unet_name": (MOSS_IMAGE_FILENAME,)},
                "CLIPLoader": {
                    "clip_name": (MOSS_IMAGE_ENCODER_FILENAME,),
                    "type": (MOSS_IMAGE_CLIP_TYPE,),
                },
                "VAELoader": {"vae_name": (MOSS_IMAGE_VAE_FILENAME,)},
            },
        )
    )
    assert ready == ()


def test_moss_serenity_profiles_keep_native_full_and_base_dmd_turbo_contract() -> None:
    assert MOSS_SERENITY_PROFILE.default_steps == 50
    assert MOSS_SERENITY_PROFILE.default_cfg == 4.0
    assert MOSS_SERENITY_PROFILE.scheduler == "simple"
    assert MOSS_SERENITY_PROFILE.slg_end_percent == 0.5
    assert MOSS_SERENITY_PROFILE.negative_prompt == "bad ugly blurry"
    assert MOSS_SERENITY_PROFILE.defaults["width"] == 1920
    assert MOSS_SERENITY_PROFILE.defaults["height"] == 1088
    assert MOSS_SERENITY_TURBO_PROFILE.default_steps == 8
    assert MOSS_SERENITY_TURBO_PROFILE.default_cfg == 4.0
    assert MOSS_SERENITY_TURBO_PROFILE.defaults["width"] == 1584
    assert MOSS_SERENITY_TURBO_PROFILE.defaults["height"] == 1776
    assert MOSS_SERENITY_TURBO_PROFILE.requires_dmd_lora is True
    assert MOSS_SERENITY_PROFILE.workflow == MOSS_SERENITY_WORKFLOW
    assert MOSS_SERENITY_TURBO_PROFILE.workflow_definition_id != MOSS_SERENITY_PROFILE.workflow_definition_id
    assert MOSS_SERENITY_BF16_FILENAME in MOSS_SERENITY_PROFILE.unet_candidates
    assert MOSS_SERENITY_VAE_ALIASES == ("flux2_vae.safetensors", "flux2-vae.safetensors")
    assert MOSS_SERENITY_TURBO_PROFILE.model_id == MOSS_SERENITY_TURBO_MODEL_ID
    assert MOSS_SERENITY_TURBO_PROFILE.selection_id == MOSS_SERENITY_TURBO_SELECTION_ID
    assert MOSS_SERENITY_FAMILY_ID == MOSS_SERENITY_TURBO_PROFILE.family_id


def test_moss_serenity_asset_metadata_uses_hf_sha256_and_sizes() -> None:
    assert MOSS_SERENITY_DIT_SHA256 == "521a740fdb89e8c021ba37356eee7f07f8cab2a4be100db0ad1381bcd6d0ac68"
    assert MOSS_SERENITY_DIT_SIZE == 5413708446
    assert MOSS_SERENITY_BF16_SHA256 == "e86560a67c17dea1467fae685536800794154cf5630416178f87cafda6558e73"
    assert MOSS_SERENITY_BF16_SIZE == 10164665728
    assert MOSS_SERENITY_DMD_LORA_SHA256 == "f0e6cd07f222dfaea798afe3b796e2c2995cadfd44ad56e02ca616f0467aec28"
    assert MOSS_SERENITY_DMD_LORA_SIZE == 1189176800
    assert MOSS_SERENITY_DMD_LORA_FILENAME == "moss-serenity-dmd/lora.safetensors"


def test_moss_serenity_base_dmd_lora_accepts_one_nested_live_path() -> None:
    option = MOSS_SERENITY_TURBO_PROFILE.dmd_loras[0]
    live = moss_image_dmd_lora_live_candidates(
        MOSS_SERENITY_TURBO_PROFILE,
        (r"MOSS-SERENITY-DMD\LORA.SAFETENSORS",),
    )
    assert live[option.adapter_id] == (r"MOSS-SERENITY-DMD\LORA.SAFETENSORS",)


def test_moss_serenity_dmd_allowlist_is_separate_from_sft_dmd() -> None:
    option = MOSS_SERENITY_TURBO_PROFILE.dmd_loras[0]
    live = moss_image_dmd_lora_live_candidates(
        MOSS_SERENITY_TURBO_PROFILE,
        (
            r"moss-dmd\lora.safetensors",
            r"moss-serenity-dmd\lora.safetensors",
            "alternate-root/lora.safetensors",
        ),
    )
    assert live[option.adapter_id] == (r"moss-serenity-dmd\lora.safetensors",)
    assert moss_image_dmd_lora_for_adapter(
        MOSS_SERENITY_TURBO_PROFILE,
        MOSS_IMAGE_DMD_PROFILE.dmd_loras[0].adapter_id,
    ) is None


def test_sft_dmd_does_not_fallback_to_serenity_dmd_path() -> None:
    live = moss_image_dmd_lora_live_candidates(
        MOSS_IMAGE_DMD_PROFILE,
        (r"moss-serenity-dmd\lora.safetensors",),
    )
    assert live == {}
    assert moss_image_dmd_lora_for_adapter(
        MOSS_IMAGE_DMD_PROFILE,
        MOSS_SERENITY_TURBO_PROFILE.dmd_loras[0].adapter_id,
    ) is None


def test_serenity_dmd_keeps_the_sft_allowlist_separate() -> None:
    live = tuple(item.filename for item in MOSS_IMAGE_DMD_PROFILE.dmd_loras)
    resolved = moss_image_dmd_lora_live_candidates(MOSS_IMAGE_DMD_PROFILE, live)
    assert set(resolved) == {
        item.adapter_id for item in MOSS_IMAGE_DMD_PROFILE.dmd_loras
    }
    assert moss_image_dmd_lora_live_candidates(MOSS_SERENITY_TURBO_PROFILE, live) == {}


@pytest.mark.parametrize(
    "live",
    (
        (),
        ("moss-dmd/lora.safetensors",),
        ("moss-dmd/lora.safetensors", "moss-dmd/lora_latest.safetensors"),
        ("alternate-root/lora.safetensors",),
        ("lora.safetensors",),
    ),
)
def test_serenity_dmd_rejects_absent_sft_only_or_unverified_rename(
    live: tuple[str, ...],
) -> None:
    assert moss_image_dmd_lora_live_candidates(MOSS_SERENITY_TURBO_PROFILE, live) == {}


def test_serenity_dmd_rejects_ambiguous_or_duplicate_basename() -> None:
    assert (
        moss_image_dmd_lora_live_candidates(
            MOSS_SERENITY_TURBO_PROFILE,
            (
                "alternate-root/lora.safetensors",
                "other-root/lora.safetensors",
            ),
        )
        == {}
    )
    assert (
        moss_image_dmd_lora_live_candidates(
            MOSS_SERENITY_TURBO_PROFILE,
            (
                "moss-serenity-dmd/lora.safetensors",
                r"MOSS-SERENITY-DMD\LORA.SAFETENSORS",
            ),
        )
        == {}
    )
