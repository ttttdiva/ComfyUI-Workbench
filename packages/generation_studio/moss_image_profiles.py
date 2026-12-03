"""Pure identity and runtime contract for the local MOSS-Image lanes.

This module has no dependency on the catalog, domain, Comfy adapter, or
worker.  Opaque IDs use the same digest as ``image_catalog.deterministic_image_id``.

Source (Apache-2.0): Hugging Face ``Comfy-Org/MOSS-Image`` revision
``6c170adf6af419f9877872ae9c7d397fcb341b99``.

* DiT ``moss_image_sft_bf16.safetensors`` sha256
  ``f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f``
  size 10164655808.
* Encoder ``qwen3.5_9b_int8_convrot.safetensors`` sha256
  ``32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a``
  size 9748121532.
* Reused VAE ``flux2-vae.safetensors`` sha256
  ``868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3``
  size 336211292.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MOSS_IMAGE_ENGINE_KEY = "comfyui-local"
MOSS_IMAGE_FAMILY_KEY = "moss-image"
MOSS_IMAGE_WORKFLOW = "builtin_moss_image"
MOSS_SNAPREF_NODE = "SnapRefMossAdvanced"
MOSS_SNAPREF_ADAPTER = "snapref_moss_v1_pre1.safetensors"
MOSS_SNAPREF_MAX_REFERENCES = 4
MOSS_SNAPREF_CONTROL_RANGES = {
    "moss_ref_strength": (1.0, 2.0),
    "moss_ref_fidelity": (0.65, 1.0),
    **{f"moss_ref_weight_{index}": (1.0, 2.0) for index in range(1, MOSS_SNAPREF_MAX_REFERENCES + 1)},
}


def normalize_moss_snapref_controls(settings: Mapping[str, Any]) -> dict[str, float]:
    controls = {}
    for name, (default, maximum) in MOSS_SNAPREF_CONTROL_RANGES.items():
        value = settings.get(name, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= maximum:
            raise ValueError(f"{name} must be a finite number between 0 and {maximum}")
        controls[name] = float(value)
    return controls

MOSS_KALOSCOPE_FAMILY_KEY = "moss-image-kaloscope"
MOSS_KALOSCOPE_ARTIST_WORKFLOW = "builtin_moss_kaloscope_artist"
MOSS_KALOSCOPE_MIX_WORKFLOW = "builtin_moss_kaloscope_mix"
MOSS_KALOSCOPE_REFERENCE_WORKFLOW = "builtin_moss_kaloscope_reference"
MOSS_KALOSCOPE_REFERENCE_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_moss_kaloscope_reference"
MOSS_KALOSCOPE_MODEL_KEY = "moss_image_base_kaloscope_artist"
MOSS_KALOSCOPE_MIX_MODEL_KEY = "moss_image_base_kaloscope_mix"
MOSS_KALOSCOPE_REFERENCE_MODEL_KEY = "moss_image_base_kaloscope_reference"
MOSS_KALOSCOPE_DIT_FILENAME = "moss_image_base_bf16.safetensors"
MOSS_KALOSCOPE_ENCODER_FILENAME = "qwen3.5_9b_bf16.safetensors"
MOSS_KALOSCOPE_ADAPTER_FILENAME = "Kaloscope-MOSS-B8-D256-step17000.safetensors"
MOSS_KALOSCOPE_ARTIST_BANK_FILENAME = "artist-v1.safetensors"
MOSS_KALOSCOPE_ENCODER_FOLDER = "artist-v1"
MOSS_KALOSCOPE_MOSS_SOURCE_REPO = "Comfy-Org/MOSS-Image"
MOSS_KALOSCOPE_MOSS_SOURCE_REVISION = "24147db865fcdc207270f844777587223fed8d6e"
MOSS_KALOSCOPE_MOSS_LICENSE = "Apache-2.0"
MOSS_KALOSCOPE_DIT_SIZE = 10164655808
MOSS_KALOSCOPE_DIT_SHA256 = "cacd158728a1fb9e57c408a922b54752ec71fceb566b3821269927964e62b41f"
MOSS_KALOSCOPE_ENCODER_SIZE = 19306312328
MOSS_KALOSCOPE_ENCODER_SHA256 = "7e6e9f08d598f829cb940e60ac0c698e1f1c27a47daffd7e598cd78c78b4cc53"
MOSS_KALOSCOPE_ADAPTER_REPO = "heathcliff01/Kaloscope-style-adapter"
MOSS_KALOSCOPE_ADAPTER_REVISION = "1906ab0adbce6bc41b69f2671d9b70d5123d8285"
MOSS_KALOSCOPE_ADAPTER_LICENSE = "Apache-2.0"
MOSS_KALOSCOPE_ADAPTER_SIZE = 53247296
MOSS_KALOSCOPE_ADAPTER_SHA256 = "87eb171f1f5990d414681a89b5348d3a389c7772cd219944e3f398a73735681e"
MOSS_KALOSCOPE_ARTIST_BANK_LICENSE = "DINOv3 License terms apply"
MOSS_KALOSCOPE_ARTIST_BANK_SIZE = 46485156
MOSS_KALOSCOPE_ARTIST_BANK_SHA256 = "22e8bab46f5848f74d643277133fc65d760de2a5961cc51a575d818ee319104a"
MOSS_KALOSCOPE_ENCODER_MODEL_SIZE = 353825976
MOSS_KALOSCOPE_ENCODER_MODEL_SHA256 = "b06d71ba6d655aae035dfb5dc4a32dde4fd0aba00bf553facedd654d8e2e5a64"
MOSS_KALOSCOPE_ENCODER_CONFIG_SHA256 = "ad378817753abd91dac75709ef4c5fb475ea4389b9babcdfe69ca546a36ade29"
MOSS_KALOSCOPE_ENCODER_LICENSE_SHA256 = "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e"
MOSS_KALOSCOPE_NODE_REPO = "Chenkin-x/Kaloscope-Style-adapter-Comfyui"
MOSS_KALOSCOPE_NODE_REVISION = "146ff542bbb4241fdec757c74e609bc360884f8d"
MOSS_KALOSCOPE_NODE_VERSION = "3.2.2"

MOSS_SERENITY_FAMILY_KEY = "moss-serenity"
MOSS_SERENITY_WORKFLOW = "builtin_moss_serenity"

MOSS_IMAGE_MODEL_KEY = "moss_image_sft_bf16"
MOSS_IMAGE_DMD_MODEL_KEY = "moss_image_sft_bf16_dmd_8"
MOSS_IMAGE_FILENAME = "moss_image_sft_bf16.safetensors"
MOSS_IMAGE_ENCODER_FILENAME = "qwen3.5_9b_int8_convrot.safetensors"
MOSS_IMAGE_VAE_FILENAME = "flux2-vae.safetensors"

MOSS_SERENITY_FILENAME = "serenity_base_v1_24000_int8_convrot.safetensors"
MOSS_SERENITY_BF16_FILENAME = "serenity_base_v1_24000_bf16.safetensors"
MOSS_SERENITY_ENCODER_FILENAME = MOSS_IMAGE_ENCODER_FILENAME
MOSS_SERENITY_VAE_FILENAME = "flux2_vae.safetensors"
MOSS_SERENITY_VAE_ALIASES = (
    MOSS_SERENITY_VAE_FILENAME,
    MOSS_IMAGE_VAE_FILENAME,
)
MOSS_SERENITY_MODEL_FILENAMES = (
    MOSS_SERENITY_FILENAME,
    MOSS_SERENITY_BF16_FILENAME,
)

MOSS_IMAGE_SOURCE_REPO = "Comfy-Org/MOSS-Image"
MOSS_IMAGE_SOURCE_REVISION = "6c170adf6af419f9877872ae9c7d397fcb341b99"
MOSS_IMAGE_SOURCE_LICENSE = "Apache-2.0"
MOSS_IMAGE_DIT_SHA256 = "f96738d8116d78b7316b57c663d8c98591ddafab7488f48e3099b7655e34ab6f"
MOSS_IMAGE_DIT_SIZE = 10164655808
MOSS_IMAGE_ENCODER_SHA256 = "32e3787472f708fa5f83624acbf5ef23f7fc89c439e05065ea57cfe5a97f025a"
MOSS_IMAGE_ENCODER_SIZE = 9748121532
MOSS_IMAGE_VAE_SHA256 = "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"
MOSS_IMAGE_VAE_SIZE = 336211292

MOSS_SERENITY_SOURCE_REPO = "malcolmrey/moss-serenity"
MOSS_SERENITY_SOURCE_REVISION = "70f37fc5c222d41effff29e6a6a666e8064f6599"
MOSS_SERENITY_SOURCE_LICENSE = "Apache-2.0"
MOSS_SERENITY_DIT_SHA256 = "521a740fdb89e8c021ba37356eee7f07f8cab2a4be100db0ad1381bcd6d0ac68"
MOSS_SERENITY_DIT_SIZE = 5413708446
MOSS_SERENITY_BF16_SHA256 = "e86560a67c17dea1467fae685536800794154cf5630416178f87cafda6558e73"
MOSS_SERENITY_BF16_SIZE = 10164665728

# DMD adapters are server-owned metadata for the existing SFT BF16 DiT.  They
# are not inferred from every live LoRA so an unrelated adapter cannot become a
# MOSS execution option by merely appearing in ComfyUI's inventory.
MOSS_IMAGE_DMD_SOURCE_REPO = "lodestones/MOSS-Image-SFT-8-steps-dmd"
MOSS_IMAGE_DMD_SOURCE_REVISION = "f95df83b5e90ae91ea412434b3f9b7f1c8c6314f"
MOSS_IMAGE_DMD_LORA_DIRECTORY = "moss-dmd"
MOSS_IMAGE_DMD_LORA_FILENAME = f"{MOSS_IMAGE_DMD_LORA_DIRECTORY}/lora.safetensors"
MOSS_IMAGE_DMD_LORA_LATEST_FILENAME = f"{MOSS_IMAGE_DMD_LORA_DIRECTORY}/lora_latest.safetensors"
MOSS_IMAGE_DMD_LORA_SIZE = 1189176800
MOSS_IMAGE_DMD_LORA_SHA256 = "4abb14e39c1a59018907581e609f43616ec6810126144ec2b1d2e6f8969628fe"
MOSS_IMAGE_DMD_LORA_LATEST_SHA256 = "be82ab2bef78194651815bb6de443cec67553e01c14559f2ad365449445f0452"

MOSS_SERENITY_DMD_SOURCE_REPO = "lodestones/MOSS-Image-Base-8-steps-dmd"
MOSS_SERENITY_DMD_SOURCE_REVISION = "b9ea04f07123bc4e80b2e07a6eea756b92b25ef5"
MOSS_SERENITY_DMD_LORA_FILENAME = "moss-serenity-dmd/lora.safetensors"
MOSS_SERENITY_DMD_LORA_SIZE = 1189176800
MOSS_SERENITY_DMD_LORA_SHA256 = "f0e6cd07f222dfaea798afe3b796e2c2995cadfd44ad56e02ca616f0467aec28"

MOSS_IMAGE_REQUIRED_NODES = frozenset(
    {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "EmptyFlux2LatentImage",
        "SkipLayerGuidanceDiTSimple",
        "KSampler",
        "VAEDecode",
        "SaveImage",
    }
)
MOSS_IMAGE_DMD_REQUIRED_NODES = frozenset(
    node for node in MOSS_IMAGE_REQUIRED_NODES if node != "SkipLayerGuidanceDiTSimple"
)
MOSS_IMAGE_CLIP_TYPE = "moss_image"
MOSS_IMAGE_MAX_REFERENCES = 0
MOSS_IMAGE_WEIGHT_DTYPE = "default"
MOSS_IMAGE_SHIFT = 5.0
MOSS_IMAGE_SKIP_SINGLE_LAYERS = "22"
MOSS_IMAGE_SKIP_DOUBLE_LAYERS = ""


def _dmd_lora_adapter_id(filename: str) -> str:
    """Mirror ``comfy_lora_adapter_id`` without importing the Comfy adapter."""

    digest = hashlib.sha256(f"comfy-lora:{filename}".encode()).hexdigest()[:32]
    return f"wad_{digest}"


@dataclass(frozen=True)
class MossImageDmdLora:
    """One explicitly allowlisted DMD adapter and its calibrated strength."""

    filename: str
    label: str
    adapter_id: str
    default_strength: float
    sha256: str
    size: int
    source_repo: str = MOSS_IMAGE_DMD_SOURCE_REPO
    source_revision: str = MOSS_IMAGE_DMD_SOURCE_REVISION


MOSS_IMAGE_DMD_LORAS = (
    MossImageDmdLora(
        filename=MOSS_IMAGE_DMD_LORA_FILENAME,
        label="MOSS-Image DMD · lora.safetensors",
        adapter_id=_dmd_lora_adapter_id(MOSS_IMAGE_DMD_LORA_FILENAME),
        default_strength=1.0,
        sha256=MOSS_IMAGE_DMD_LORA_SHA256,
        size=MOSS_IMAGE_DMD_LORA_SIZE,
    ),
    MossImageDmdLora(
        filename=MOSS_IMAGE_DMD_LORA_LATEST_FILENAME,
        label="MOSS-Image DMD · lora_latest.safetensors",
        adapter_id=_dmd_lora_adapter_id(MOSS_IMAGE_DMD_LORA_LATEST_FILENAME),
        default_strength=0.7,
        sha256=MOSS_IMAGE_DMD_LORA_LATEST_SHA256,
        size=MOSS_IMAGE_DMD_LORA_SIZE,
    ),
)

MOSS_SERENITY_DMD_LORAS = (
    MossImageDmdLora(
        filename=MOSS_SERENITY_DMD_LORA_FILENAME,
        label="MOSS-Image Base DMD · lora.safetensors",
        adapter_id=_dmd_lora_adapter_id(MOSS_SERENITY_DMD_LORA_FILENAME),
        default_strength=1.0,
        sha256=MOSS_SERENITY_DMD_LORA_SHA256,
        size=MOSS_SERENITY_DMD_LORA_SIZE,
        source_repo=MOSS_SERENITY_DMD_SOURCE_REPO,
        source_revision=MOSS_SERENITY_DMD_SOURCE_REVISION,
    ),
)


def _deterministic_id(prefix: str, canonical_key: str) -> str:
    """Mirror ``image_catalog.deterministic_image_id`` without importing it."""

    digest = hashlib.sha256(
        f"generation-studio:{prefix}:{canonical_key}".encode()
    ).hexdigest()[:32]
    return f"{prefix}_{digest}"


MOSS_IMAGE_ENGINE_ID = _deterministic_id("ien", MOSS_IMAGE_ENGINE_KEY)
MOSS_IMAGE_FAMILY_ID = _deterministic_id(
    "ifm", f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}"
)
MOSS_IMAGE_MODEL_ID = _deterministic_id(
    "imd",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}:{MOSS_IMAGE_MODEL_KEY}",
)
MOSS_IMAGE_DMD_MODEL_ID = _deterministic_id(
    "imd",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}:{MOSS_IMAGE_DMD_MODEL_KEY}",
)
MOSS_IMAGE_SELECTION_ID = _deterministic_id(
    "ims",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}:{MOSS_IMAGE_MODEL_KEY}",
)
MOSS_IMAGE_DMD_SELECTION_ID = _deterministic_id(
    "ims",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}:{MOSS_IMAGE_DMD_MODEL_KEY}",
)
MOSS_KALOSCOPE_ENGINE_ID = _deterministic_id("ien", MOSS_IMAGE_ENGINE_KEY)
MOSS_KALOSCOPE_FAMILY_ID = _deterministic_id(
    "ifm", f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_KALOSCOPE_FAMILY_KEY}"
)
MOSS_KALOSCOPE_MODEL_ID = _deterministic_id(
    "imd",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_KALOSCOPE_FAMILY_KEY}:{MOSS_KALOSCOPE_MODEL_KEY}",
)
MOSS_KALOSCOPE_MIX_MODEL_ID = _deterministic_id(
    "imd",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_KALOSCOPE_FAMILY_KEY}:{MOSS_KALOSCOPE_MIX_MODEL_KEY}",
)
MOSS_KALOSCOPE_REFERENCE_MODEL_ID = _deterministic_id(
    "imd",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_KALOSCOPE_FAMILY_KEY}:{MOSS_KALOSCOPE_REFERENCE_MODEL_KEY}",
)
MOSS_KALOSCOPE_SELECTION_ID = _deterministic_id(
    "ims",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_KALOSCOPE_FAMILY_KEY}:{MOSS_KALOSCOPE_MODEL_KEY}",
)
MOSS_KALOSCOPE_MIX_SELECTION_ID = _deterministic_id(
    "ims",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_KALOSCOPE_FAMILY_KEY}:{MOSS_KALOSCOPE_MIX_MODEL_KEY}",
)
MOSS_KALOSCOPE_REFERENCE_SELECTION_ID = _deterministic_id(
    "ims",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_KALOSCOPE_FAMILY_KEY}:{MOSS_KALOSCOPE_REFERENCE_MODEL_KEY}",
)
MOSS_KALOSCOPE_ARTIST_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_moss_kaloscope_artist"
MOSS_KALOSCOPE_MIX_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_moss_kaloscope_mix"
MOSS_KALOSCOPE_STYLE_CFG = 6.0
MOSS_KALOSCOPE_ADAPTER_STRENGTH = 1.0
MOSS_KALOSCOPE_SHIFT = 5.0

MOSS_SERENITY_ENGINE_ID = _deterministic_id("ien", MOSS_IMAGE_ENGINE_KEY)
MOSS_SERENITY_FAMILY_ID = _deterministic_id(
    "ifm", f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_SERENITY_FAMILY_KEY}"
)
MOSS_SERENITY_MODEL_KEY = "moss_serenity_int8_convrot"
MOSS_SERENITY_TURBO_MODEL_KEY = "moss_serenity_int8_convrot_turbo_8"
MOSS_SERENITY_MODEL_ID = _deterministic_id(
    "imd",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_SERENITY_FAMILY_KEY}:{MOSS_SERENITY_MODEL_KEY}",
)
MOSS_SERENITY_TURBO_MODEL_ID = _deterministic_id(
    "imd",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_SERENITY_FAMILY_KEY}:{MOSS_SERENITY_TURBO_MODEL_KEY}",
)
MOSS_SERENITY_SELECTION_ID = _deterministic_id(
    "ims",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_SERENITY_FAMILY_KEY}:{MOSS_SERENITY_MODEL_KEY}",
)
MOSS_SERENITY_TURBO_SELECTION_ID = _deterministic_id(
    "ims",
    f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_SERENITY_FAMILY_KEY}:{MOSS_SERENITY_TURBO_MODEL_KEY}",
)
MOSS_SERENITY_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_moss_serenity"
MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID = "wfd_builtin_image_moss_serenity_turbo_8"


@dataclass(frozen=True)
class MossImageProfile:
    """Server-owned profile facts needed by catalog and execution binders."""

    model_key: str
    model_id: str
    selection_id: str
    filename: str
    label: str
    default_steps: int
    default_cfg: float
    variant: str = "sft"
    dmd_loras: tuple[MossImageDmdLora, ...] = ()
    family_key: str = MOSS_IMAGE_FAMILY_KEY
    workflow: str = MOSS_IMAGE_WORKFLOW
    workflow_definition_id: str | None = None
    encoder_filename: str = MOSS_IMAGE_ENCODER_FILENAME
    adapter_filename: str | None = None
    artist_bank_filename: str | None = None
    encoder_folder: str | None = None
    artist_name: str | None = None
    artist_tags: str | None = None
    unet_filenames: tuple[str, ...] = ()
    vae_filenames: tuple[str, ...] = ()
    scheduler_name: str = "sgm_uniform"
    negative_prompt: str = ""
    skip_end_percent: float = 1.0
    use_skip_layer_guidance: bool = True
    requires_dmd_lora: bool = False
    default_width: int = 1024
    default_height: int = 1024
    sampler_override: str = "euler"
    sampling_shift: float | None = None

    @property
    def is_dmd(self) -> bool:
        return self.variant == "dmd_8"

    @property
    def is_serenity(self) -> bool:
        return self.family_key == MOSS_SERENITY_FAMILY_KEY

    @property
    def is_kaloscope(self) -> bool:
        return self.family_key == MOSS_KALOSCOPE_FAMILY_KEY

    @property
    def is_kaloscope_mix(self) -> bool:
        return self.is_kaloscope and self.artist_tags is not None

    @property
    def is_kaloscope_reference(self) -> bool:
        return self.is_kaloscope and self.variant == "kaloscope_reference"

    @property
    def is_snapref(self) -> bool:
        return self.variant == "snapref_moss_pre1"

    @property
    def max_reference_assets(self) -> int:
        if self.is_snapref:
            return MOSS_SNAPREF_MAX_REFERENCES
        return int(self.is_kaloscope_reference)

    @property
    def family_id(self) -> str:
        return _deterministic_id("ifm", f"{MOSS_IMAGE_ENGINE_KEY}:{self.family_key}")

    @property
    def uses_dmd_lora(self) -> bool:
        return bool(self.dmd_loras)

    @property
    def unet_name(self) -> str:
        return self.filename

    @property
    def unet_candidates(self) -> tuple[str, ...]:
        return self.unet_filenames or (self.filename,)

    @property
    def clip_name(self) -> str:
        return self.encoder_filename

    @property
    def vae_name(self) -> str:
        return self.vae_candidates[0]

    @property
    def vae_candidates(self) -> tuple[str, ...]:
        return self.vae_filenames or (MOSS_IMAGE_VAE_FILENAME,)

    @property
    def steps(self) -> int:
        return self.default_steps

    @property
    def cfg(self) -> float:
        return self.default_cfg

    @property
    def sampler_name(self) -> str:
        return self.sampler_override

    @property
    def scheduler(self) -> str:
        return self.scheduler_name

    @property
    def denoise(self) -> float:
        return 1.0

    @property
    def shift(self) -> float:
        return self.sampling_shift if self.sampling_shift is not None else MOSS_IMAGE_SHIFT

    @property
    def skip_layer_single(self) -> str:
        return MOSS_IMAGE_SKIP_SINGLE_LAYERS

    @property
    def skip_layer_double(self) -> str:
        return MOSS_IMAGE_SKIP_DOUBLE_LAYERS

    @property
    def slg_end_percent(self) -> float:
        return self.skip_end_percent

    @property
    def batch_size(self) -> int:
        return 1

    @property
    def defaults(self) -> dict[str, int | float | str]:
        result: dict[str, int | float | str] = {
            "width": self.default_width,
            "height": self.default_height,
            "seed": 0,
            "steps": self.default_steps,
            "cfg": self.default_cfg,
        }
        if self.negative_prompt:
            result["negative_prompt"] = self.negative_prompt
        if self.artist_name is not None:
            result["artist_name"] = self.artist_name
        if self.artist_tags is not None:
            result["artist_tags"] = self.artist_tags
        if self.is_kaloscope_reference:
            result["style_strength"] = MOSS_KALOSCOPE_ADAPTER_STRENGTH
        if self.is_snapref:
            result.update(normalize_moss_snapref_controls({}))
        return result


MOSS_IMAGE_PROFILE = MossImageProfile(
    model_key=MOSS_IMAGE_MODEL_KEY,
    model_id=MOSS_IMAGE_MODEL_ID,
    selection_id=MOSS_IMAGE_SELECTION_ID,
    filename=MOSS_IMAGE_FILENAME,
    label="MOSS-Image SFT BF16",
    default_steps=50,
    default_cfg=3.0,
)
MOSS_IMAGE_DMD_PROFILE = MossImageProfile(
    model_key=MOSS_IMAGE_DMD_MODEL_KEY,
    model_id=MOSS_IMAGE_DMD_MODEL_ID,
    selection_id=MOSS_IMAGE_DMD_SELECTION_ID,
    filename=MOSS_IMAGE_FILENAME,
    label="MOSS-Image SFT BF16 · DMD 8-step",
    default_steps=8,
    default_cfg=1.0,
    variant="dmd_8",
    dmd_loras=MOSS_IMAGE_DMD_LORAS,
    use_skip_layer_guidance=False,
)
# 単一合成画像の実GPU確認済み。通常StudioのRun/CASは別途検証する。
MOSS_RAEL_SOURCE_REVISION = "fc7fc769b51201457c4b3baf8dd97ef1d166736a"
MOSS_RAEL_SIZE = 5413724128
MOSS_RAEL_SHA256 = "1b219a78efbe5414b1e7fc77026e55fc8da4a2684a13b82466e8de37f289a77c"
_MOSS_RAEL_KEY = "moss_rael_preview_int8_convrot"
_MOSS_RAEL_CANONICAL = f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}:{_MOSS_RAEL_KEY}"
MOSS_RAEL_CANDIDATE = MossImageProfile(
    model_key=_MOSS_RAEL_KEY,
    model_id=_deterministic_id("imd", _MOSS_RAEL_CANONICAL),
    selection_id=_deterministic_id("ims", _MOSS_RAEL_CANONICAL),
    filename="MossRAEL_preview_int8_convrot.safetensors",
    label="MossRAEL preview INT8 ConvRot",
    default_steps=25,
    default_cfg=2.5,
    variant="moss_rael",
    workflow_definition_id="wfd_builtin_image_moss_rael",
    scheduler_name="simple",
    sampler_override="er_sde",
    sampling_shift=8.0,
    use_skip_layer_guidance=False,
)
_MOSS_SNAPREF_KEY = "moss_image_base_snapref_pre1"
_MOSS_SNAPREF_CANONICAL = f"{MOSS_IMAGE_ENGINE_KEY}:{MOSS_IMAGE_FAMILY_KEY}:{_MOSS_SNAPREF_KEY}"
MOSS_SNAPREF_PROFILE = MossImageProfile(
    model_key=_MOSS_SNAPREF_KEY,
    model_id=_deterministic_id("imd", _MOSS_SNAPREF_CANONICAL),
    selection_id=_deterministic_id("ims", _MOSS_SNAPREF_CANONICAL),
    filename=MOSS_KALOSCOPE_DIT_FILENAME,
    label="MOSS-Image Base BF16 · SnapRef Moss PRE1",
    default_steps=28,
    default_cfg=4.0,
    variant="snapref_moss_pre1",
    workflow_definition_id="wfd_builtin_image_moss_snapref_pre1",
    encoder_filename=MOSS_KALOSCOPE_ENCODER_FILENAME,
    adapter_filename=MOSS_SNAPREF_ADAPTER,
    vae_filenames=("flux2-vae_small.safetensors",),
    scheduler_name="simple",
    negative_prompt="nsfw, worst quality, bad anatomy, watermark, jpeg artifact",
)
MOSS_IMAGE_PROFILES = (MOSS_IMAGE_PROFILE, MOSS_IMAGE_DMD_PROFILE, MOSS_RAEL_CANDIDATE, MOSS_SNAPREF_PROFILE)

MOSS_KALOSCOPE_ARTIST_PROFILE = MossImageProfile(
    model_key=MOSS_KALOSCOPE_MODEL_KEY,
    model_id=MOSS_KALOSCOPE_MODEL_ID,
    selection_id=MOSS_KALOSCOPE_SELECTION_ID,
    filename=MOSS_KALOSCOPE_DIT_FILENAME,
    encoder_filename=MOSS_KALOSCOPE_ENCODER_FILENAME,
    adapter_filename=MOSS_KALOSCOPE_ADAPTER_FILENAME,
    artist_bank_filename=MOSS_KALOSCOPE_ARTIST_BANK_FILENAME,
    encoder_folder=MOSS_KALOSCOPE_ENCODER_FOLDER,
    artist_name="chahan_(fried_rice0614)",
    label="Kaloscope MOSS · Artist-v1",
    default_steps=50,
    default_cfg=3.0,
    variant="kaloscope_artist",
    family_key=MOSS_KALOSCOPE_FAMILY_KEY,
    workflow=MOSS_KALOSCOPE_ARTIST_WORKFLOW,
    workflow_definition_id=MOSS_KALOSCOPE_ARTIST_WORKFLOW_DEFINITION_ID,
    use_skip_layer_guidance=False,
    default_width=512,
    default_height=512,
)
MOSS_KALOSCOPE_MIX_PROFILE = MossImageProfile(
    model_key=MOSS_KALOSCOPE_MIX_MODEL_KEY,
    model_id=MOSS_KALOSCOPE_MIX_MODEL_ID,
    selection_id=MOSS_KALOSCOPE_MIX_SELECTION_ID,
    filename=MOSS_KALOSCOPE_DIT_FILENAME,
    encoder_filename=MOSS_KALOSCOPE_ENCODER_FILENAME,
    adapter_filename=MOSS_KALOSCOPE_ADAPTER_FILENAME,
    artist_bank_filename=MOSS_KALOSCOPE_ARTIST_BANK_FILENAME,
    artist_tags="fkey, (rolua:0.8)",
    label="Kaloscope MOSS · Artist Mix",
    default_steps=50,
    default_cfg=3.0,
    variant="kaloscope_mix",
    family_key=MOSS_KALOSCOPE_FAMILY_KEY,
    workflow=MOSS_KALOSCOPE_MIX_WORKFLOW,
    workflow_definition_id=MOSS_KALOSCOPE_MIX_WORKFLOW_DEFINITION_ID,
    use_skip_layer_guidance=False,
    default_width=512,
    default_height=512,
)
MOSS_KALOSCOPE_REFERENCE_PROFILE = MossImageProfile(
    model_key=MOSS_KALOSCOPE_REFERENCE_MODEL_KEY,
    model_id=MOSS_KALOSCOPE_REFERENCE_MODEL_ID,
    selection_id=MOSS_KALOSCOPE_REFERENCE_SELECTION_ID,
    filename=MOSS_KALOSCOPE_DIT_FILENAME,
    encoder_filename=MOSS_KALOSCOPE_ENCODER_FILENAME,
    adapter_filename=MOSS_KALOSCOPE_ADAPTER_FILENAME,
    artist_bank_filename=MOSS_KALOSCOPE_ARTIST_BANK_FILENAME,
    encoder_folder=MOSS_KALOSCOPE_ENCODER_FOLDER,
    label="Kaloscope MOSS · Reference Style Only",
    default_steps=50,
    default_cfg=3.0,
    variant="kaloscope_reference",
    family_key=MOSS_KALOSCOPE_FAMILY_KEY,
    workflow=MOSS_KALOSCOPE_REFERENCE_WORKFLOW,
    workflow_definition_id=MOSS_KALOSCOPE_REFERENCE_WORKFLOW_DEFINITION_ID,
    use_skip_layer_guidance=False,
    default_width=512,
    default_height=512,
)
MOSS_KALOSCOPE_PROFILES = (
    MOSS_KALOSCOPE_ARTIST_PROFILE,
    MOSS_KALOSCOPE_MIX_PROFILE,
    MOSS_KALOSCOPE_REFERENCE_PROFILE,
)

MOSS_SERENITY_PROFILE = MossImageProfile(
    model_key=MOSS_SERENITY_MODEL_KEY,
    model_id=MOSS_SERENITY_MODEL_ID,
    selection_id=MOSS_SERENITY_SELECTION_ID,
    filename=MOSS_SERENITY_FILENAME,
    label="MOSS Serenity · Full 50-step",
    default_steps=50,
    default_cfg=4.0,
    variant="serenity_full",
    family_key=MOSS_SERENITY_FAMILY_KEY,
    workflow=MOSS_SERENITY_WORKFLOW,
    workflow_definition_id=MOSS_SERENITY_WORKFLOW_DEFINITION_ID,
    unet_filenames=MOSS_SERENITY_MODEL_FILENAMES,
    vae_filenames=MOSS_SERENITY_VAE_ALIASES,
    scheduler_name="simple",
    negative_prompt="bad ugly blurry",
    skip_end_percent=0.5,
    default_width=1920,
    default_height=1088,
)
MOSS_SERENITY_TURBO_PROFILE = MossImageProfile(
    model_key=MOSS_SERENITY_TURBO_MODEL_KEY,
    model_id=MOSS_SERENITY_TURBO_MODEL_ID,
    selection_id=MOSS_SERENITY_TURBO_SELECTION_ID,
    filename=MOSS_SERENITY_FILENAME,
    label="MOSS Serenity · Turbo 8-step",
    default_steps=8,
    default_cfg=4.0,
    variant="serenity_turbo_8",
    dmd_loras=MOSS_SERENITY_DMD_LORAS,
    family_key=MOSS_SERENITY_FAMILY_KEY,
    workflow=MOSS_SERENITY_WORKFLOW,
    workflow_definition_id=MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID,
    unet_filenames=MOSS_SERENITY_MODEL_FILENAMES,
    vae_filenames=MOSS_SERENITY_VAE_ALIASES,
    scheduler_name="simple",
    negative_prompt="bad ugly blurry",
    skip_end_percent=0.5,
    requires_dmd_lora=True,
    default_width=1584,
    default_height=1776,
)
MOSS_SERENITY_PROFILES = (MOSS_SERENITY_PROFILE, MOSS_SERENITY_TURBO_PROFILE)
MOSS_ALL_PROFILES = (
    *(profile for profile in MOSS_IMAGE_PROFILES if not profile.is_snapref),
    *MOSS_SERENITY_PROFILES,
    *MOSS_KALOSCOPE_PROFILES,
    MOSS_SNAPREF_PROFILE,
)

MOSS_KALOSCOPE_COMMON_REQUIRED_NODES = frozenset(
    {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPTextEncode",
        "EmptyFlux2LatentImage",
        "KaloscopeStyleAdapterLoader",
        "KaloscopeStyleApply",
        "KaloscopeMOSSSigmas",
        "KSamplerSelect",
        "SamplerCustom",
        "VAEDecode",
        "SaveImage",
    }
)
MOSS_KALOSCOPE_ARTIST_REQUIRED_NODES = MOSS_KALOSCOPE_COMMON_REQUIRED_NODES | {
    "KaloscopeStyleArtist"
}
MOSS_KALOSCOPE_MIX_REQUIRED_NODES = MOSS_KALOSCOPE_COMMON_REQUIRED_NODES | {
    "KaloscopeStyleArtistMix"
}
MOSS_KALOSCOPE_REFERENCE_REQUIRED_NODES = MOSS_KALOSCOPE_COMMON_REQUIRED_NODES | {
    "KaloscopeStyleEncoderLoader",
    "KaloscopeStyleEncodeReference",
    "LoadImage",
}
MOSS_KALOSCOPE_REQUIRED_NODE_INPUTS = {
    "UNETLoader": frozenset({"unet_name", "weight_dtype"}),
    "CLIPLoader": frozenset({"clip_name", "type", "device"}),
    "VAELoader": frozenset({"vae_name"}),
    "CLIPTextEncode": frozenset({"text", "clip"}),
    "EmptyFlux2LatentImage": frozenset({"width", "height", "batch_size"}),
    "KaloscopeStyleAdapterLoader": frozenset({"checkpoint"}),
    "KaloscopeStyleArtist": frozenset({"bank", "artist_name"}),
    "KaloscopeStyleArtistMix": frozenset({"bank", "artist_tags"}),
    "KaloscopeStyleEncoderLoader": frozenset({"model_folder", "device"}),
    "KaloscopeStyleEncodeReference": frozenset({"reference_images", "model", "resize_mode"}),
    "LoadImage": frozenset({"image"}),
    "KaloscopeStyleApply": frozenset(
        {"model", "adapter", "style_features", "style_guidance", "adapter_strength"}
    ),
    "KaloscopeMOSSSigmas": frozenset({"steps", "shift"}),
    "KSamplerSelect": frozenset({"sampler_name"}),
    "SamplerCustom": frozenset(
        {"model", "positive", "negative", "sampler", "sigmas", "latent_image", "add_noise", "noise_seed", "cfg"}
    ),
    "VAEDecode": frozenset({"samples", "vae"}),
    "SaveImage": frozenset({"filename_prefix", "images"}),
}

MOSS_SERENITY_REQUIRED_NODE_INPUTS = {
    "UNETLoader": frozenset({"unet_name", "weight_dtype"}),
    "CLIPLoader": frozenset({"clip_name", "type", "device"}),
    "CLIPTextEncode": frozenset({"text", "clip"}),
    "VAELoader": frozenset({"vae_name"}),
    "EmptyFlux2LatentImage": frozenset({"width", "height", "batch_size"}),
    "SkipLayerGuidanceDiTSimple": frozenset(
        {"model", "double_layers", "single_layers", "start_percent", "end_percent"}
    ),
    "KSampler": frozenset(
        {
            "seed",
            "steps",
            "cfg",
            "sampler_name",
            "scheduler",
            "denoise",
            "model",
            "positive",
            "negative",
            "latent_image",
        }
    ),
    "VAEDecode": frozenset({"samples", "vae"}),
    "SaveImage": frozenset({"filename_prefix", "images"}),
}
MOSS_SERENITY_REQUIRED_NODE_ENUMS = {
    ("UNETLoader", "weight_dtype"): "default",
    ("CLIPLoader", "type"): MOSS_IMAGE_CLIP_TYPE,
    ("KSampler", "sampler_name"): "euler",
    ("KSampler", "scheduler"): "simple",
}


def moss_image_required_nodes(
    profile_or_filename: MossImageProfile | str | None = None,
) -> frozenset[str]:
    """Return the native node set required by the MOSS-Image graph."""

    if profile_or_filename is None:
        return MOSS_IMAGE_REQUIRED_NODES
    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename)
    )
    if profile is None:
        raise ValueError("unknown MOSS-Image profile")
    if profile.is_kaloscope:
        return (
            MOSS_KALOSCOPE_REFERENCE_REQUIRED_NODES
            if profile.is_kaloscope_reference
            else MOSS_KALOSCOPE_MIX_REQUIRED_NODES
            if profile.is_kaloscope_mix
            else MOSS_KALOSCOPE_ARTIST_REQUIRED_NODES
        )
    nodes = set(
        MOSS_IMAGE_REQUIRED_NODES
        if profile.use_skip_layer_guidance
        else MOSS_IMAGE_DMD_REQUIRED_NODES
    )
    if profile.requires_dmd_lora:
        nodes.add("LoraLoaderModelOnly")
    if profile.sampling_shift is not None:
        nodes.add("ModelSamplingAuraFlow")
    if profile.is_snapref:
        nodes.update(("LoadImage", MOSS_SNAPREF_NODE))
    return frozenset(nodes)


def moss_image_dmd_lora_for_adapter(
    profile_or_filename: MossImageProfile | str | None,
    adapter_id: str,
) -> MossImageDmdLora | None:
    """Resolve one adapter only from the DMD profile's explicit allowlist."""

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_IMAGE_DMD_MODEL_KEY)
    )
    if profile is None or not profile.uses_dmd_lora or not isinstance(adapter_id, str):
        return None
    return next((item for item in profile.dmd_loras if item.adapter_id == adapter_id), None)


def moss_image_dmd_lora_for_filename(
    profile_or_filename: MossImageProfile | str | None,
    filename: str,
) -> MossImageDmdLora | None:
    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_IMAGE_DMD_MODEL_KEY)
    )
    if profile is None or not profile.uses_dmd_lora or not isinstance(filename, str):
        return None
    return next((item for item in profile.dmd_loras if item.filename == filename), None)


def moss_image_dmd_lora_live_candidates(
    profile_or_filename: MossImageProfile | str | None,
    live_filenames: Sequence[str],
) -> dict[str, tuple[str, ...]]:
    """Map each allowlisted adapter to unambiguous live enum spellings.

    Serenity's Base DMD identity includes its managed directory.  Accept
    only that complete path after case and separator normalization, and
    reject duplicate canonical identities.  An unverified rename or
    relocation cannot become a Turbo asset by merely appearing in ComfyUI's
    inventory. Existing SFT DMD paths remain exact because their profile owns
    two distinct managed filenames.
    """

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_IMAGE_DMD_MODEL_KEY)
    )
    if profile is None:
        return {}
    values = tuple(item for item in live_filenames if isinstance(item, str))
    result: dict[str, tuple[str, ...]] = {}
    for option in profile.dmd_loras:
        if profile.is_serenity:
            expected = option.filename.replace("\\", "/").casefold()
            exact = tuple(
                item
                for item in values
                if item.replace("\\", "/").casefold() == expected
            )
            if len(exact) == 1:
                result[option.adapter_id] = exact
            continue
        exact = tuple(item for item in values if item.replace("\\", "/") == option.filename)
        if exact:
            result[option.adapter_id] = exact
            continue
    return result


def moss_image_profile_for_model_key(value: str) -> MossImageProfile | None:
    """Resolve a known model key, public model ID, selection ID, or filename."""

    if not isinstance(value, str):
        return None
    basename = value.replace("\\", "/").rsplit("/", 1)[-1]
    return next(
        (
            profile
            for profile in MOSS_ALL_PROFILES
            if value
            in {
                profile.model_key,
                profile.model_id,
                profile.selection_id,
                *profile.unet_candidates,
            }
            or basename in {
                item.replace("\\", "/").rsplit("/", 1)[-1]
                for item in profile.unet_candidates
            }
        ),
        None,
    )


def resolve_moss_image_profile(selection: Any) -> MossImageProfile | None:
    """Resolve only an exact catalog identity, then verify workflow metadata."""

    if not is_moss_image_selection(selection):
        return None
    model_id = _selection_value(selection, "model_id")
    selection_id = _moss_selection_id(selection)
    profile = next(
        (
            item
            for item in MOSS_ALL_PROFILES
            if item.model_id == model_id and item.selection_id == selection_id
        ),
        None,
    )
    if profile is None:
        return None
    binding = _selection_value(selection, "workflow_binding")
    if binding is None:
        return profile
    if not isinstance(binding, Mapping):
        return None
    workflow = binding.get("workflow")
    if workflow is not None and workflow != profile.workflow:
        return None
    return profile


moss_image_profile_for_selection = resolve_moss_image_profile


def _selection_value(selection: Any, name: str) -> Any:
    if isinstance(selection, Mapping):
        return selection.get(name)
    return getattr(selection, name, None)


def _moss_selection_id(selection: Any) -> Any:
    """Read the one selection-id alias list shared by recognition and resolve."""

    for name in ("image_model_selection_id", "selection_id", "image_selection_id"):
        value = _selection_value(selection, name)
        if value is not None:
            return value
    return None


def is_moss_image_selection(selection: Any) -> bool:
    """Return true only for the exact server-issued MOSS-Image selection.

    All four identity fields are required.  A filename or family label
    alone is never enough, and mixing Klein/Anima tokens is false.
    ``image_model_selection_id``, ``selection_id``, and ``image_selection_id``
    are the same field, in that order.
    """

    engine_id = _selection_value(selection, "engine_id")
    family_id = _selection_value(selection, "family_id")
    model_id = _selection_value(selection, "model_id")
    selection_id = _moss_selection_id(selection)
    if engine_id != MOSS_IMAGE_ENGINE_ID:
        return False
    return any(
        family_id == profile.family_id
        and model_id == profile.model_id
        and selection_id == profile.selection_id
        for profile in MOSS_ALL_PROFILES
    )


def _live_enum_values(capabilities: Any, node: str, field: str) -> tuple[str, ...]:
    if isinstance(capabilities, Mapping):
        enums = capabilities.get("node_input_enums", {})
    else:
        enums = getattr(capabilities, "node_input_enums", {})
    if not isinstance(enums, Mapping):
        return ()
    inputs = enums.get(node, {})
    if not isinstance(inputs, Mapping):
        return ()
    values = inputs.get(field, ())
    if isinstance(values, (str, bytes, bytearray)):
        return (values.decode() if isinstance(values, bytes) else str(values),)
    if not isinstance(values, (tuple, list, set, frozenset)):
        return ()
    return tuple(value for value in values if isinstance(value, str))


def moss_kaloscope_missing_capabilities(
    capabilities: Any,
    profile_or_filename: MossImageProfile | str | None = None,
) -> tuple[str, ...]:
    """Validate the pinned Kaloscope v3 node schema for the selected MOSS lane."""

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_KALOSCOPE_MODEL_KEY)
    )
    if profile is None or not profile.is_kaloscope:
        return ()
    if capabilities is None:
        return ("comfy_unavailable",)
    if isinstance(capabilities, Mapping):
        node_inputs = capabilities.get("node_inputs", {})
        node_classes = capabilities.get("node_classes", ())
        available = capabilities.get("available")
    else:
        node_inputs = getattr(capabilities, "node_inputs", {})
        node_classes = getattr(capabilities, "node_classes", ())
        available = getattr(capabilities, "available", None)
    if available is not True:
        return ("comfy_unavailable",)
    if not isinstance(node_inputs, Mapping):
        node_inputs = {}
    classes = set(node_classes) if isinstance(node_classes, (tuple, list, set, frozenset)) else set()
    required = dict(MOSS_KALOSCOPE_REQUIRED_NODE_INPUTS)
    if profile.is_kaloscope_reference:
        required.pop("KaloscopeStyleArtist", None)
        required.pop("KaloscopeStyleArtistMix", None)
    else:
        required.pop("KaloscopeStyleArtistMix" if not profile.is_kaloscope_mix else "KaloscopeStyleArtist", None)
    missing: list[str] = []
    for node, inputs in required.items():
        if node not in classes:
            continue
        actual = node_inputs.get(node, ())
        actual_values = set(actual) if isinstance(actual, (tuple, list, set, frozenset)) else set()
        for field in sorted(inputs - actual_values):
            missing.append(f"node_input:{node}.{field}")
    expected_enums = (
        ("CLIPLoader", "type", MOSS_IMAGE_CLIP_TYPE),
        ("UNETLoader", "weight_dtype", MOSS_IMAGE_WEIGHT_DTYPE),
        ("KaloscopeStyleAdapterLoader", "checkpoint", profile.adapter_filename),
        ("KSamplerSelect", "sampler_name", "euler"),
    )
    for node, field, expected in expected_enums:
        if expected and node in classes:
            values = _live_enum_values(capabilities, node, field)
            if values.count(expected) != 1:
                missing.append(f"node_enum:{node}.{field}={expected}")
    if profile.is_kaloscope_reference:
        for node, field, expected in (
            ("KaloscopeStyleEncoderLoader", "model_folder", MOSS_KALOSCOPE_ENCODER_FOLDER),
            ("KaloscopeStyleEncoderLoader", "device", "auto"),
            ("KaloscopeStyleEncodeReference", "resize_mode", "center_crop"),
        ):
            if node in classes and _live_enum_values(capabilities, node, field).count(expected) != 1:
                missing.append(f"node_enum:{node}.{field}={expected}")
    else:
        artist_node = "KaloscopeStyleArtistMix" if profile.is_kaloscope_mix else "KaloscopeStyleArtist"
        if artist_node in classes and _live_enum_values(capabilities, artist_node, "bank").count(profile.artist_bank_filename) != 1:
            missing.append(f"node_enum:{artist_node}.bank={profile.artist_bank_filename}")
    return tuple(missing)


def moss_image_live_model_name(
    capabilities: Any,
    profile_or_filename: MossImageProfile | str | None = None,
    *,
    node: str,
    field: str,
) -> str | None:
    """Resolve one exact live enum spelling without accepting ambiguity."""

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_IMAGE_MODEL_KEY)
    )
    if profile is None:
        raise ValueError("unknown MOSS-Image profile")
    expected_values = {
        ("UNETLoader", "unet_name"): profile.unet_candidates,
        ("CLIPLoader", "clip_name"): (profile.clip_name,),
        ("VAELoader", "vae_name"): profile.vae_candidates,
    }.get((node, field))
    if expected_values is None:
        raise ValueError("unsupported MOSS-Image model enum")
    values = _live_enum_values(capabilities, node, field)
    for expected in expected_values:
        exact_matches = [value for value in values if value == expected]
        if len(exact_matches) == 1:
            return exact_matches[0]
        if len(exact_matches) > 1:
            return None
        basename = expected.replace("\\", "/").rsplit("/", 1)[-1]
        matches = [
            value
            for value in values
            if value.replace("\\", "/").rsplit("/", 1)[-1] == basename
        ]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            return None
    return None


def moss_image_live_model_components(
    capabilities: Any,
    profile_or_filename: MossImageProfile | str | None = None,
) -> tuple[str, str, str] | None:
    """Return the unique live ``(UNET, CLIP, VAE)`` enum spellings."""

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_IMAGE_MODEL_KEY)
    )
    if profile is None:
        raise ValueError("unknown MOSS-Image profile")
    resolved = (
        moss_image_live_model_name(
            capabilities, profile, node="UNETLoader", field="unet_name"
        ),
        moss_image_live_model_name(
            capabilities, profile, node="CLIPLoader", field="clip_name"
        ),
        moss_image_live_model_name(
            capabilities, profile, node="VAELoader", field="vae_name"
        ),
    )
    return resolved if all(value is not None for value in resolved) else None  # type: ignore[return-value]


def moss_image_missing_components(
    capabilities: Any,
    profile_or_filename: MossImageProfile | str | None = None,
) -> tuple[str, ...]:
    """Return missing live ``/object_info`` facts for the MOSS-Image profile.

    Reports name the DiT, encoder, and VAE filenames.  ``capabilities`` is
    duck typed so tests can pass a mapping or ``ComfyCapabilities``.
    """

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_IMAGE_MODEL_KEY)
    )
    if profile is None:
        raise ValueError("unknown MOSS-Image profile")
    if capabilities is None:
        return ("comfy_unavailable",)
    if isinstance(capabilities, Mapping):
        available = capabilities.get("available")
        node_classes = capabilities.get("node_classes", ())
    else:
        available = getattr(capabilities, "available", None)
        node_classes = getattr(capabilities, "node_classes", ())
    if available is not True:
        return ("comfy_unavailable",)
    if not isinstance(node_classes, (tuple, list, set, frozenset)):
        node_classes = ()
    missing: list[str] = [
        node
        for node in sorted(moss_image_required_nodes(profile))
        if node not in set(node_classes)
    ]
    for node, field, expected in (
        ("UNETLoader", "unet_name", profile.unet_candidates),
        ("CLIPLoader", "clip_name", (profile.clip_name,)),
        ("VAELoader", "vae_name", profile.vae_candidates),
    ):
        values = _live_enum_values(capabilities, node, field)
        resolved = False
        ambiguous = False
        for expected_name in expected:
            exact_matches = [value for value in values if value == expected_name]
            if len(exact_matches) == 1:
                resolved = True
                break
            if len(exact_matches) > 1:
                ambiguous = True
                break
            basename = expected_name.replace("\\", "/").rsplit("/", 1)[-1]
            matches = [
                value
                for value in values
                if value.replace("\\", "/").rsplit("/", 1)[-1] == basename
            ]
            if len(matches) == 1:
                resolved = True
                break
            if len(matches) > 1:
                ambiguous = True
                break
        if ambiguous:
            missing.append(f"ambiguous:{node}.{field}={'|'.join(expected)}")
        elif not resolved:
            missing.append(f"{node}.{field}={'|'.join(expected)}")
    if MOSS_IMAGE_CLIP_TYPE not in _live_enum_values(capabilities, "CLIPLoader", "type"):
        missing.append(f"CLIPLoader.type={MOSS_IMAGE_CLIP_TYPE}")
    if profile.sampling_shift is not None or profile.is_snapref:
        for field, value in (("sampler_name", profile.sampler_name), ("scheduler", profile.scheduler)):
            if value not in _live_enum_values(capabilities, "KSampler", field):
                missing.append(f"KSampler.{field}={value}")
    if profile.is_snapref:
        node_inputs = capabilities.get("node_inputs", {}) if isinstance(capabilities, Mapping) else getattr(capabilities, "node_inputs", {})
        required = {"model", "vae", "adapter", "strength", "fidelity", "background"}
        required.update(
            f"{field}_{index}"
            for field in ("image", "mask", "weight")
            for index in range(1, MOSS_SNAPREF_MAX_REFERENCES + 1)
        )
        for field in sorted(required - set(node_inputs.get(MOSS_SNAPREF_NODE, ()))):
            missing.append(f"node_input:{MOSS_SNAPREF_NODE}.{field}")
        for field, value in (("adapter", MOSS_SNAPREF_ADAPTER), ("background", "auto")):
            if _live_enum_values(capabilities, MOSS_SNAPREF_NODE, field).count(value) != 1:
                missing.append(f"{MOSS_SNAPREF_NODE}.{field}={value}")
    if profile.requires_dmd_lora:
        lora_values = _live_enum_values(capabilities, "LoraLoaderModelOnly", "lora_name")
        if "LoraLoaderModelOnly" not in set(node_classes) and "LoraLoaderModelOnly" not in missing:
            missing.append("LoraLoaderModelOnly")
        elif not moss_image_dmd_lora_live_candidates(profile, lora_values):
            missing.append(f"lora={profile.dmd_loras[0].filename}")
    if profile.is_kaloscope:
        for node, field, expected in (
            ("KaloscopeStyleAdapterLoader", "checkpoint", profile.adapter_filename),
            (
                "KaloscopeStyleArtistMix" if profile.is_kaloscope_mix else "KaloscopeStyleArtist",
                "bank",
                profile.artist_bank_filename,
            ),
        ):
            if expected:
                matches = _live_enum_values(capabilities, node, field).count(expected)
                if matches > 1:
                    missing.append(f"ambiguous:{node}.{field}={expected}")
                elif matches == 0:
                    missing.append(f"{node}.{field}={expected}")
    return tuple(missing)


def moss_image_serenity_missing_capabilities(
    capabilities: Any,
    profile_or_filename: MossImageProfile | str | None = None,
) -> tuple[str, ...]:
    """Return Serenity-only node schema and enum facts missing from object_info."""

    profile = (
        profile_or_filename
        if isinstance(profile_or_filename, MossImageProfile)
        else moss_image_profile_for_model_key(profile_or_filename or MOSS_SERENITY_MODEL_KEY)
    )
    if profile is None:
        raise ValueError("unknown MOSS-Image profile")
    if not profile.is_serenity:
        return ()
    if capabilities is None:
        return ("comfy_unavailable",)
    if isinstance(capabilities, Mapping):
        node_inputs = capabilities.get("node_inputs", {})
    else:
        node_inputs = getattr(capabilities, "node_inputs", {})
    if not isinstance(node_inputs, Mapping):
        node_inputs = {}
    missing: list[str] = []
    for node, required in MOSS_SERENITY_REQUIRED_NODE_INPUTS.items():
        actual = node_inputs.get(node, ())
        actual_values = set(actual) if isinstance(actual, (tuple, list, set, frozenset)) else set()
        for field in sorted(required - actual_values):
            missing.append(f"node_input:{node}.{field}")
    for (node, field), expected in MOSS_SERENITY_REQUIRED_NODE_ENUMS.items():
        values = _live_enum_values(capabilities, node, field)
        if expected not in values:
            missing.append(f"node_enum:{node}.{field}={expected}")
    if profile.requires_dmd_lora:
        actual = node_inputs.get("LoraLoaderModelOnly", ())
        actual_values = set(actual) if isinstance(actual, (tuple, list, set, frozenset)) else set()
        for field in ("model", "lora_name", "strength_model"):
            if field not in actual_values:
                missing.append(f"node_input:LoraLoaderModelOnly.{field}")
    return tuple(missing)


__all__ = [
    "MOSS_ALL_PROFILES",
    "MOSS_KALOSCOPE_ADAPTER_FILENAME",
    "MOSS_KALOSCOPE_ADAPTER_LICENSE",
    "MOSS_KALOSCOPE_ADAPTER_REVISION",
    "MOSS_KALOSCOPE_ADAPTER_SHA256",
    "MOSS_KALOSCOPE_ADAPTER_SIZE",
    "MOSS_KALOSCOPE_ARTIST_BANK_FILENAME",
    "MOSS_KALOSCOPE_ARTIST_BANK_LICENSE",
    "MOSS_KALOSCOPE_ARTIST_BANK_SHA256",
    "MOSS_KALOSCOPE_ARTIST_BANK_SIZE",
    "MOSS_KALOSCOPE_ARTIST_PROFILE",
    "MOSS_KALOSCOPE_ARTIST_REQUIRED_NODES",
    "MOSS_KALOSCOPE_ARTIST_WORKFLOW",
    "MOSS_KALOSCOPE_ARTIST_WORKFLOW_DEFINITION_ID",
    "MOSS_KALOSCOPE_REFERENCE_PROFILE",
    "MOSS_KALOSCOPE_REFERENCE_REQUIRED_NODES",
    "MOSS_KALOSCOPE_REFERENCE_MODEL_ID",
    "MOSS_KALOSCOPE_REFERENCE_MODEL_KEY",
    "MOSS_KALOSCOPE_REFERENCE_SELECTION_ID",
    "MOSS_KALOSCOPE_REFERENCE_WORKFLOW",
    "MOSS_KALOSCOPE_REFERENCE_WORKFLOW_DEFINITION_ID",
    "MOSS_KALOSCOPE_COMMON_REQUIRED_NODES",
    "MOSS_KALOSCOPE_DIT_FILENAME",
    "MOSS_KALOSCOPE_DIT_SHA256",
    "MOSS_KALOSCOPE_DIT_SIZE",
    "MOSS_KALOSCOPE_ENCODER_CONFIG_SHA256",
    "MOSS_KALOSCOPE_ENCODER_FILENAME",
    "MOSS_KALOSCOPE_ENCODER_FOLDER",
    "MOSS_KALOSCOPE_ENCODER_LICENSE_SHA256",
    "MOSS_KALOSCOPE_ENCODER_MODEL_SHA256",
    "MOSS_KALOSCOPE_ENCODER_MODEL_SIZE",
    "MOSS_KALOSCOPE_ENCODER_SHA256",
    "MOSS_KALOSCOPE_ENCODER_SIZE",
    "MOSS_KALOSCOPE_ENGINE_ID",
    "MOSS_KALOSCOPE_FAMILY_ID",
    "MOSS_KALOSCOPE_FAMILY_KEY",
    "MOSS_KALOSCOPE_MIX_MODEL_ID",
    "MOSS_KALOSCOPE_MIX_MODEL_KEY",
    "MOSS_KALOSCOPE_MIX_PROFILE",
    "MOSS_KALOSCOPE_MIX_REQUIRED_NODES",
    "MOSS_KALOSCOPE_MIX_SELECTION_ID",
    "MOSS_KALOSCOPE_MIX_WORKFLOW",
    "MOSS_KALOSCOPE_MIX_WORKFLOW_DEFINITION_ID",
    "MOSS_KALOSCOPE_MOSS_LICENSE",
    "MOSS_KALOSCOPE_MOSS_SOURCE_REPO",
    "MOSS_KALOSCOPE_MOSS_SOURCE_REVISION",
    "MOSS_KALOSCOPE_NODE_REPO",
    "MOSS_KALOSCOPE_NODE_REVISION",
    "MOSS_KALOSCOPE_NODE_VERSION",
    "MOSS_KALOSCOPE_PROFILES",
    "MOSS_KALOSCOPE_REQUIRED_NODE_INPUTS",
    "MOSS_KALOSCOPE_SELECTION_ID",
    "MOSS_KALOSCOPE_SHIFT",
    "MOSS_KALOSCOPE_STYLE_CFG",
    "MOSS_KALOSCOPE_MODEL_ID",
    "MOSS_KALOSCOPE_MODEL_KEY",
    "MOSS_KALOSCOPE_ADAPTER_STRENGTH",
    "MOSS_IMAGE_CLIP_TYPE",
    "MOSS_IMAGE_DIT_SHA256",
    "MOSS_IMAGE_DIT_SIZE",
    "MOSS_IMAGE_DMD_LORAS",
    "MOSS_IMAGE_DMD_LORA_DIRECTORY",
    "MOSS_IMAGE_DMD_LORA_FILENAME",
    "MOSS_IMAGE_DMD_LORA_LATEST_FILENAME",
    "MOSS_IMAGE_DMD_LORA_LATEST_SHA256",
    "MOSS_IMAGE_DMD_LORA_SHA256",
    "MOSS_IMAGE_DMD_LORA_SIZE",
    "MOSS_IMAGE_DMD_MODEL_ID",
    "MOSS_IMAGE_DMD_MODEL_KEY",
    "MOSS_IMAGE_DMD_PROFILE",
    "MOSS_IMAGE_DMD_REQUIRED_NODES",
    "MOSS_IMAGE_DMD_SELECTION_ID",
    "MOSS_IMAGE_DMD_SOURCE_REPO",
    "MOSS_IMAGE_DMD_SOURCE_REVISION",
    "MOSS_IMAGE_ENCODER_FILENAME",
    "MOSS_IMAGE_ENCODER_SHA256",
    "MOSS_IMAGE_ENCODER_SIZE",
    "MOSS_IMAGE_ENGINE_ID",
    "MOSS_IMAGE_ENGINE_KEY",
    "MOSS_IMAGE_FAMILY_ID",
    "MOSS_IMAGE_FAMILY_KEY",
    "MOSS_IMAGE_FILENAME",
    "MOSS_IMAGE_MAX_REFERENCES",
    "MOSS_IMAGE_MODEL_ID",
    "MOSS_IMAGE_MODEL_KEY",
    "MOSS_IMAGE_PROFILE",
    "MOSS_IMAGE_PROFILES",
    "MOSS_IMAGE_REQUIRED_NODES",
    "MOSS_IMAGE_SELECTION_ID",
    "MOSS_IMAGE_SHIFT",
    "MOSS_IMAGE_SKIP_DOUBLE_LAYERS",
    "MOSS_IMAGE_SKIP_SINGLE_LAYERS",
    "MOSS_IMAGE_SOURCE_LICENSE",
    "MOSS_IMAGE_SOURCE_REPO",
    "MOSS_IMAGE_SOURCE_REVISION",
    "MOSS_IMAGE_VAE_FILENAME",
    "MOSS_IMAGE_VAE_SHA256",
    "MOSS_IMAGE_VAE_SIZE",
    "MOSS_IMAGE_WEIGHT_DTYPE",
    "MOSS_IMAGE_WORKFLOW",
    "MOSS_SERENITY_BF16_FILENAME",
    "MOSS_SERENITY_BF16_SHA256",
    "MOSS_SERENITY_BF16_SIZE",
    "MOSS_SERENITY_DIT_SHA256",
    "MOSS_SERENITY_DIT_SIZE",
    "MOSS_SERENITY_DMD_LORAS",
    "MOSS_SERENITY_DMD_LORA_FILENAME",
    "MOSS_SERENITY_DMD_LORA_SHA256",
    "MOSS_SERENITY_DMD_LORA_SIZE",
    "MOSS_SERENITY_DMD_SOURCE_REPO",
    "MOSS_SERENITY_DMD_SOURCE_REVISION",
    "MOSS_SERENITY_ENCODER_FILENAME",
    "MOSS_SERENITY_ENGINE_ID",
    "MOSS_SERENITY_FAMILY_ID",
    "MOSS_SERENITY_FAMILY_KEY",
    "MOSS_SERENITY_FILENAME",
    "MOSS_SERENITY_MODEL_FILENAMES",
    "MOSS_SERENITY_MODEL_ID",
    "MOSS_SERENITY_MODEL_KEY",
    "MOSS_SERENITY_PROFILE",
    "MOSS_SERENITY_PROFILES",
    "MOSS_SERENITY_REQUIRED_NODE_ENUMS",
    "MOSS_SERENITY_REQUIRED_NODE_INPUTS",
    "MOSS_SERENITY_SELECTION_ID",
    "MOSS_SERENITY_SOURCE_LICENSE",
    "MOSS_SERENITY_SOURCE_REPO",
    "MOSS_SERENITY_SOURCE_REVISION",
    "MOSS_SERENITY_TURBO_MODEL_ID",
    "MOSS_SERENITY_TURBO_MODEL_KEY",
    "MOSS_SERENITY_TURBO_PROFILE",
    "MOSS_SERENITY_TURBO_SELECTION_ID",
    "MOSS_SERENITY_TURBO_WORKFLOW_DEFINITION_ID",
    "MOSS_SERENITY_VAE_ALIASES",
    "MOSS_SERENITY_VAE_FILENAME",
    "MOSS_SERENITY_WORKFLOW",
    "MOSS_SERENITY_WORKFLOW_DEFINITION_ID",
    "MossImageDmdLora",
    "MossImageProfile",
    "is_moss_image_selection",
    "moss_kaloscope_missing_capabilities",
    "moss_image_dmd_lora_for_adapter",
    "moss_image_dmd_lora_for_filename",
    "moss_image_dmd_lora_live_candidates",
    "moss_image_live_model_components",
    "moss_image_live_model_name",
    "moss_image_missing_components",
    "moss_image_profile_for_model_key",
    "moss_image_profile_for_selection",
    "moss_image_required_nodes",
    "moss_image_serenity_missing_capabilities",
    "resolve_moss_image_profile",
]
