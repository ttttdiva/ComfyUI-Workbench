"""Server-owned Qwen-Image-2.1 ComfyUI profiles (pure data, no I/O).

This module has no dependency on the catalog, domain, Comfy adapter, or
worker.  It only records the pinned revisions, digests, sizes, defaults,
and license facts the native Comfy graph in
``qwen_image21_comfy_workflows`` binds against.

Source (public Hugging Face, revision-pinned):

* UNET ``qwen_image_2.1_int8_convrot.safetensors`` sha256
  ``cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d``
  size 7256783064, from ``Comfy-Org/Qwen-Image-2.1`` revision
  ``aacf31a6d48e707f352ecba714cee0680da3479b``.
* UNET ``NoctQ_V4_int8_convrot.safetensors`` sha256
  ``4d92d5538253ab36e6a73b056cce5f697950f4303cb9e6686a3198d0ea13f9e8``
  size 7256784368, from ``Noctaluna/Noct-Q-Uncensored-Qwen-Image-2.1``
  revision ``a81b9af51120a78e285e57906f2250a2a02080e9``.
* UNET ``NoctQA_V1_int8_convrot.safetensors`` sha256
  ``817cabab9bc08551bdb6398181ce713d0bd416820174022c1a9e25d42524e2e7``
  size 7256784368, from ``Noctaluna/Noct-Q-Anime-Uncensored-Qwen-Image-2.1``
  revision ``c2fc350de543f2afdda61e551cf0d98f3a97dd28``.
* Encoder ``qwen3vl_8b_int8_convrot.safetensors`` sha256
  ``8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f``
  size 9350798360, from ``Comfy-Org/Qwen-Image-2.1`` revision
  ``aacf31a6d48e707f352ecba714cee0680da3479b``.
* VAE ``qwen_image_2.1_vae_bf16.safetensors`` sha256
  ``bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9``
  size 675509688, from ``Comfy-Org/Qwen-Image-2.1`` revision
  ``aacf31a6d48e707f352ecba714cee0680da3479b``.
* LoRA ``NSFW Qwen by TheseAlpacas V2.safetensors`` sha256
  ``83aba822ad8ee10a1e836828f5088259d93bce7b5f3419b46dbc0258c2be46a9``
  size 79744352, from ``mpasila/Qwen-Image-2.1-LoRAs`` revision
  ``401c3423daed3d678eb7bb6477eb695ba0a01f4d``.

License: the Qwen-Image-2.1 weights and both Noct derivatives are declared
``qwen-research`` on Hugging Face (Qwen Research License, non-commercial
research/evaluation only). The LoRA author permits commercial use and
derivatives in Civitai API model 2958918 (checked 2026-11-09); its Hugging
Face redistribution has no model card. Qwen restrictions remain applicable
when the LoRA is used with the Qwen weights.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from typing import Any

QWEN_IMAGE21_COMFY_ENGINE_ID = "comfyui-local"
QWEN_IMAGE21_COMFY_FAMILY_ID = "qwen-image-21-comfy"

QWEN_IMAGE21_COMFY_SOURCE_REPO = "Comfy-Org/Qwen-Image-2.1"
QWEN_IMAGE21_COMFY_SOURCE_REVISION = "aacf31a6d48e707f352ecba714cee0680da3479b"
QWEN_IMAGE21_COMFY_LICENSE = "Qwen Research License"
QWEN_IMAGE21_COMFY_LICENSE_NOTE = (
    "Qwen Research License: non-commercial research/evaluation use only."
)
QWEN_IMAGE21_COMFY_LORA_LICENSE = None
QWEN_IMAGE21_COMFY_LORA_LICENSE_NOTE = (
    "Civitai model 2958918 author permissions (2026-11-09): commercial use, "
    "derivatives, no credit and different licenses allowed. The Hugging Face "
    "redistribution has no model card. Qwen Research License restrictions "
    "remain applicable when combined with Qwen weights."
)

QWEN_IMAGE21_COMFY_UNET_FILENAME = "qwen_image_2.1_int8_convrot.safetensors"
QWEN_IMAGE21_COMFY_UNET_SHA256 = "cb74113cb03faecd79611b01fd7fd642f0aa60d6f0b95086abee214d75eaa57d"
QWEN_IMAGE21_COMFY_UNET_SIZE = 7256783064

QWEN_IMAGE21_COMFY_NOCT_V4_FILENAME = "NoctQ_V4_int8_convrot.safetensors"
QWEN_IMAGE21_COMFY_NOCT_V4_REPO = "Noctaluna/Noct-Q-Uncensored-Qwen-Image-2.1"
QWEN_IMAGE21_COMFY_NOCT_V4_REVISION = "a81b9af51120a78e285e57906f2250a2a02080e9"
QWEN_IMAGE21_COMFY_NOCT_V4_SHA256 = (
    "4d92d5538253ab36e6a73b056cce5f697950f4303cb9e6686a3198d0ea13f9e8"
)
QWEN_IMAGE21_COMFY_NOCT_V4_SIZE = 7256784368

QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_FILENAME = "NoctQA_V1_int8_convrot.safetensors"
QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_REPO = "Noctaluna/Noct-Q-Anime-Uncensored-Qwen-Image-2.1"
QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_REVISION = "c2fc350de543f2afdda61e551cf0d98f3a97dd28"
QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_SHA256 = (
    "817cabab9bc08551bdb6398181ce713d0bd416820174022c1a9e25d42524e2e7"
)
QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_SIZE = 7256784368

QWEN_IMAGE21_COMFY_CLIP_FILENAME = "qwen3vl_8b_int8_convrot.safetensors"
QWEN_IMAGE21_COMFY_CLIP_SHA256 = "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f"
QWEN_IMAGE21_COMFY_CLIP_SIZE = 9350798360
QWEN_IMAGE21_COMFY_CLIP_TYPE = "qwen_image"
QWEN_IMAGE21_COMFY_CLIP_DEVICE = "default"

QWEN_IMAGE21_COMFY_VAE_FILENAME = "qwen_image_2.1_vae_bf16.safetensors"
QWEN_IMAGE21_COMFY_VAE_SHA256 = "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"
QWEN_IMAGE21_COMFY_VAE_SIZE = 675509688

QWEN_IMAGE21_COMFY_LORA_FILENAME = "NSFW Qwen by TheseAlpacas V2.safetensors"
QWEN_IMAGE21_COMFY_LORA_REPO = "mpasila/Qwen-Image-2.1-LoRAs"
QWEN_IMAGE21_COMFY_LORA_REVISION = "401c3423daed3d678eb7bb6477eb695ba0a01f4d"
QWEN_IMAGE21_COMFY_LORA_SHA256 = "83aba822ad8ee10a1e836828f5088259d93bce7b5f3419b46dbc0258c2be46a9"
QWEN_IMAGE21_COMFY_LORA_SIZE = 79744352
QWEN_IMAGE21_COMFY_LORA_STRENGTH_DEFAULT = 0.8

QWEN_IMAGE21_COMFY_SAMPLER = "euler"
QWEN_IMAGE21_COMFY_SCHEDULER = "simple"
QWEN_IMAGE21_COMFY_DENOISE = 1.0
QWEN_IMAGE21_COMFY_MAX_REFERENCES = 10
QWEN_IMAGE21_COMFY_EDIT_RESOLUTION = 1024

QWEN_IMAGE21_COMFY_T2I_OPERATION = "t2i"
QWEN_IMAGE21_COMFY_EDIT_OPERATION = "image_edit"
QWEN_IMAGE21_COMFY_OPERATIONS = (
    QWEN_IMAGE21_COMFY_T2I_OPERATION,
    QWEN_IMAGE21_COMFY_EDIT_OPERATION,
)


def qwen_image21_comfy_opaque_id(prefix: str, canonical_key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'generation-studio:{prefix}:{canonical_key}'.encode()).hexdigest()[:32]}"


@dataclass(frozen=True)
class QwenImage21ComfyProfile:
    """One server-owned Qwen-Image-2.1 ComfyUI profile.

    ``provider_model_id`` and ``selection_id`` are server-owned identifiers
    resolved by the API; they are never a public selection token.  Noct
    profiles are separate UNETs and never carry a LoRA.
    """

    key: str
    provider_model_id: str
    selection_id: str
    workflow: str
    workflow_edit: str
    unet_filename: str
    unet_repository: str
    unet_revision: str
    unet_sha256: str
    unet_size: int
    clip_filename: str = QWEN_IMAGE21_COMFY_CLIP_FILENAME
    clip_type: str = QWEN_IMAGE21_COMFY_CLIP_TYPE
    clip_device: str = QWEN_IMAGE21_COMFY_CLIP_DEVICE
    vae_filename: str = QWEN_IMAGE21_COMFY_VAE_FILENAME
    lora_filename: str | None = None
    lora_repository: str | None = None
    lora_revision: str | None = None
    lora_sha256: str | None = None
    lora_size: int | None = None
    lora_strength_default: float = QWEN_IMAGE21_COMFY_LORA_STRENGTH_DEFAULT
    default_width: int = 1024
    default_height: int = 1024
    default_steps: int = 40
    default_cfg: float = 1.0
    edit_default_cfg: float = 1.0
    sampler_name: str = QWEN_IMAGE21_COMFY_SAMPLER
    scheduler: str = QWEN_IMAGE21_COMFY_SCHEDULER
    denoise: float = QWEN_IMAGE21_COMFY_DENOISE
    license: str = QWEN_IMAGE21_COMFY_LICENSE
    is_noct: bool = False

    @property
    def engine_id(self) -> str:
        return qwen_image21_comfy_opaque_id("ien", QWEN_IMAGE21_COMFY_ENGINE_ID)

    @property
    def family_id(self) -> str:
        return qwen_image21_comfy_opaque_id(
            "ifm", f"{QWEN_IMAGE21_COMFY_ENGINE_ID}:{QWEN_IMAGE21_COMFY_FAMILY_ID}"
        )

    @property
    def model_id(self) -> str:
        return qwen_image21_comfy_opaque_id(
            "imd", f"{QWEN_IMAGE21_COMFY_ENGINE_ID}:{QWEN_IMAGE21_COMFY_FAMILY_ID}:{self.key}"
        )

    @property
    def image_model_selection_id(self) -> str:
        return qwen_image21_comfy_opaque_id(
            "ims", f"{QWEN_IMAGE21_COMFY_ENGINE_ID}:{QWEN_IMAGE21_COMFY_FAMILY_ID}:{self.key}"
        )

    @property
    def has_lora(self) -> bool:
        return self.lora_filename is not None


def _profile(
    key: str,
    model_suffix: str,
    workflow_suffix: str,
    unet_filename: str,
    unet_repository: str,
    unet_revision: str,
    unet_sha256: str,
    unet_size: int,
    *,
    lora_filename: str | None = None,
    lora_repository: str | None = None,
    lora_revision: str | None = None,
    lora_sha256: str | None = None,
    lora_size: int | None = None,
    default_width: int = 1024,
    default_height: int = 1024,
    default_steps: int = 40,
    default_cfg: float = 1.0,
    is_noct: bool = False,
) -> QwenImage21ComfyProfile:
    return QwenImage21ComfyProfile(
        key=key,
        provider_model_id=f"qwen_image21_comfy_{model_suffix}",
        selection_id=f"qwen_image21_comfy_{model_suffix}",
        workflow=f"builtin_qwen_image21_comfy_{workflow_suffix}",
        workflow_edit=f"builtin_qwen_image21_comfy_{workflow_suffix}_edit",
        unet_filename=unet_filename,
        unet_repository=unet_repository,
        unet_revision=unet_revision,
        unet_sha256=unet_sha256,
        unet_size=unet_size,
        lora_filename=lora_filename,
        lora_repository=lora_repository,
        lora_revision=lora_revision,
        lora_sha256=lora_sha256,
        lora_size=lora_size,
        default_width=default_width,
        default_height=default_height,
        default_steps=default_steps,
        default_cfg=default_cfg,
        is_noct=is_noct,
    )


QWEN_IMAGE21_COMFY_NORMAL_PROFILE = _profile(
    "qwen21-comfy-normal",
    "normal",
    "normal",
    QWEN_IMAGE21_COMFY_UNET_FILENAME,
    QWEN_IMAGE21_COMFY_SOURCE_REPO,
    QWEN_IMAGE21_COMFY_SOURCE_REVISION,
    QWEN_IMAGE21_COMFY_UNET_SHA256,
    QWEN_IMAGE21_COMFY_UNET_SIZE,
    default_width=1024,
    default_height=1024,
    default_steps=40,
    default_cfg=1.0,
)

QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE = _profile(
    "qwen21-comfy-noct-v4",
    "noct_v4",
    "noct_v4",
    QWEN_IMAGE21_COMFY_NOCT_V4_FILENAME,
    QWEN_IMAGE21_COMFY_NOCT_V4_REPO,
    QWEN_IMAGE21_COMFY_NOCT_V4_REVISION,
    QWEN_IMAGE21_COMFY_NOCT_V4_SHA256,
    QWEN_IMAGE21_COMFY_NOCT_V4_SIZE,
    default_width=1024,
    default_height=1536,
    default_steps=25,
    default_cfg=3.0,
    is_noct=True,
)

QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_PROFILE = _profile(
    "qwen21-comfy-noct-anime-v1",
    "noct_anime_v1",
    "noct_anime_v1",
    QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_FILENAME,
    QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_REPO,
    QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_REVISION,
    QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_SHA256,
    QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_SIZE,
    default_width=1024,
    default_height=1536,
    default_steps=25,
    default_cfg=3.0,
    is_noct=True,
)

QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE = _profile(
    "qwen21-comfy-thesealpacas-v2",
    "thesealpacas_v2",
    "thesealpacas_v2",
    QWEN_IMAGE21_COMFY_UNET_FILENAME,
    QWEN_IMAGE21_COMFY_SOURCE_REPO,
    QWEN_IMAGE21_COMFY_SOURCE_REVISION,
    QWEN_IMAGE21_COMFY_UNET_SHA256,
    QWEN_IMAGE21_COMFY_UNET_SIZE,
    lora_filename=QWEN_IMAGE21_COMFY_LORA_FILENAME,
    lora_repository=QWEN_IMAGE21_COMFY_LORA_REPO,
    lora_revision=QWEN_IMAGE21_COMFY_LORA_REVISION,
    lora_sha256=QWEN_IMAGE21_COMFY_LORA_SHA256,
    lora_size=QWEN_IMAGE21_COMFY_LORA_SIZE,
    default_width=1024,
    default_height=1024,
    default_steps=40,
    default_cfg=1.0,
)

QWEN_IMAGE21_COMFY_PROFILES: Mapping[str, QwenImage21ComfyProfile] = {
    profile.key: profile
    for profile in (
        QWEN_IMAGE21_COMFY_NORMAL_PROFILE,
        QWEN_IMAGE21_COMFY_NOCT_V4_PROFILE,
        QWEN_IMAGE21_COMFY_NOCT_ANIME_V1_PROFILE,
        QWEN_IMAGE21_COMFY_THESEALPACAS_V2_PROFILE,
    )
}

QWEN_IMAGE21_COMFY_REQUIRED_NODES: tuple[str, ...] = (
    "UNETLoader",
    "CLIPLoader",
    "VAELoader",
    "TextEncodeQwenImage21",
    "EmptyLatentImage",
    "KSampler",
    "VAEDecode",
    "SaveImage",
)


def qwen_image21_comfy_required_nodes(
    profile: QwenImage21ComfyProfile | None = None,
    *,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
) -> tuple[str, ...]:
    """Return the node classes the profile (and operation) requires."""

    nodes = list(QWEN_IMAGE21_COMFY_REQUIRED_NODES)
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        nodes.remove("EmptyLatentImage")
        nodes.append("LoadImage")
    if profile is not None and profile.has_lora:
        nodes.append("LoraLoaderModelOnly")
    return tuple(nodes)


def qwen_image21_comfy_workflow_key(
    profile_or_key: QwenImage21ComfyProfile | str,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
) -> str:
    """Return the stable workflow key for one profile and operation."""

    profile = (
        profile_or_key
        if isinstance(profile_or_key, QwenImage21ComfyProfile)
        else QWEN_IMAGE21_COMFY_PROFILES.get(profile_or_key)
    )
    if profile is None:
        raise ValueError("unknown Qwen-Image-2.1 Comfy profile")
    if operation == QWEN_IMAGE21_COMFY_T2I_OPERATION:
        return profile.workflow
    if operation == QWEN_IMAGE21_COMFY_EDIT_OPERATION:
        return profile.workflow_edit
    raise ValueError("unknown Qwen-Image-2.1 Comfy operation")


def _selection_value(selection: Any, name: str) -> Any:
    if isinstance(selection, Mapping):
        return selection.get(name)
    return getattr(selection, name, None)


def _selection_id(selection: Any) -> Any:
    for name in ("image_model_selection_id", "selection_id", "image_selection_id"):
        value = _selection_value(selection, name)
        if value is not None:
            return value
    return None


def is_qwen_image21_comfy_selection(selection: Any) -> bool:
    return (
        not isinstance(selection, (str, QwenImage21ComfyProfile))
        and resolve_qwen_image21_comfy_profile(selection) is not None
    )


def resolve_qwen_image21_comfy_profile(selection: Any) -> QwenImage21ComfyProfile | None:
    if isinstance(selection, QwenImage21ComfyProfile):
        canonical = QWEN_IMAGE21_COMFY_PROFILES.get(selection.key)
        if type(selection) is not QwenImage21ComfyProfile or canonical is None:
            return None
        return (
            canonical
            if all(
                type(getattr(selection, f.name)) is type(getattr(canonical, f.name))
                and getattr(selection, f.name) == getattr(canonical, f.name)
                for f in fields(canonical)
            )
            else None
        )
    if isinstance(selection, str):
        return QWEN_IMAGE21_COMFY_PROFILES.get(selection)
    for profile in QWEN_IMAGE21_COMFY_PROFILES.values():
        if (
            _selection_value(selection, "engine_id"),
            _selection_value(selection, "family_id"),
            _selection_value(selection, "model_id"),
            _selection_id(selection),
        ) != (
            profile.engine_id,
            profile.family_id,
            profile.model_id,
            profile.image_model_selection_id,
        ):
            continue
        for field, expected in (
            ("provider_model_id", profile.provider_model_id),
            ("executor_kind", "comfy"),
            ("transport", "local"),
            ("provider_family", "qwen"),
        ):
            value = _selection_value(selection, field)
            if value is not None and value != expected:
                return None
        workflow = _selection_value(selection, "workflow")
        if workflow is None:
            binding = _selection_value(selection, "workflow_binding")
            if isinstance(binding, Mapping):
                workflow = binding.get("workflow")
        if workflow is not None and workflow not in (profile.workflow, profile.workflow_edit):
            return None
        return profile
    return None


def _live_enum_values(capabilities: Any, node: str, field: str) -> tuple[str, ...]:
    if capabilities is None:
        return ()
    if isinstance(capabilities, Mapping):
        enums = capabilities.get("node_input_enums", {})
    else:
        enums = getattr(capabilities, "node_input_enums", {})
    if not isinstance(enums, Mapping):
        return ()
    values = enums.get(node, {})
    if not isinstance(values, Mapping):
        return ()
    raw = values.get(field, ())
    if not isinstance(raw, (tuple, list, set, frozenset)):
        return ()
    return tuple(str(item) for item in raw)


def _resolve_live_name(
    values: Sequence[str],
    expected: str,
) -> tuple[str | None, bool]:
    """Resolve one fixed basename against live enum values.

    Returns ``(resolved, ambiguous)``. Exact and subfolder-prefixed basename
    matches are equally candidates. Two or
    more candidates are ambiguous and are never resolved by picking the first.
    """

    basename = expected.replace("\\", "/").rsplit("/", 1)[-1]
    matches = [value for value in values if value.replace("\\", "/").rsplit("/", 1)[-1] == basename]
    if len(matches) == 1:
        return matches[0], False
    if len(matches) > 1:
        return None, True
    return None, False


def qwen_image21_comfy_missing_components(
    capabilities: Any,
    profile_or_key: QwenImage21ComfyProfile | str | None = None,
    *,
    operation: str = QWEN_IMAGE21_COMFY_T2I_OPERATION,
) -> tuple[str, ...]:
    """Return missing live ``/object_info`` facts for the Qwen Comfy profile.

    Reports name the required node classes, the model filenames, the CLIP
    type, and the sampler/scheduler enums.  ``capabilities`` is duck typed so
    tests can pass a mapping or ``ComfyCapabilities``.
    """

    profile = (
        profile_or_key
        if isinstance(profile_or_key, QwenImage21ComfyProfile)
        else QWEN_IMAGE21_COMFY_PROFILES.get(profile_or_key or "qwen21-comfy-normal")
    )
    if profile is None:
        raise ValueError("unknown Qwen-Image-2.1 Comfy profile")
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
    known_nodes = set(node_classes)
    missing: list[str] = [
        node
        for node in sorted(qwen_image21_comfy_required_nodes(profile, operation=operation))
        if node not in known_nodes
    ]
    for node, field, expected in (
        ("UNETLoader", "unet_name", (profile.unet_filename,)),
        ("CLIPLoader", "clip_name", (profile.clip_filename,)),
        ("VAELoader", "vae_name", (profile.vae_filename,)),
    ):
        values = _live_enum_values(capabilities, node, field)
        resolved, ambiguous = _resolve_live_name(values, expected[0])
        if ambiguous:
            missing.append(f"ambiguous:{node}.{field}={expected[0]}")
        elif resolved is None:
            missing.append(f"{node}.{field}={expected[0]}")
    if profile.has_lora:
        values = _live_enum_values(capabilities, "LoraLoaderModelOnly", "lora_name")
        resolved, ambiguous = _resolve_live_name(values, profile.lora_filename or "")
        if ambiguous:
            missing.append(f"ambiguous:LoraLoaderModelOnly.lora_name={profile.lora_filename}")
        elif resolved is None:
            missing.append(f"lora={profile.lora_filename}")
    if QWEN_IMAGE21_COMFY_CLIP_TYPE not in _live_enum_values(capabilities, "CLIPLoader", "type"):
        missing.append(f"CLIPLoader.type={QWEN_IMAGE21_COMFY_CLIP_TYPE}")
    for field, value in (
        ("sampler_name", profile.sampler_name),
        ("scheduler", profile.scheduler),
    ):
        if value not in _live_enum_values(capabilities, "KSampler", field):
            missing.append(f"KSampler.{field}={value}")
    return tuple(missing)


def qwen_image21_comfy_live_model_name(
    capabilities: Any,
    profile: QwenImage21ComfyProfile,
    *,
    node: str,
    field: str,
) -> str | None:
    """Resolve one profile filename to its exact live enum value, or None."""

    expected = {
        ("UNETLoader", "unet_name"): profile.unet_filename,
        ("CLIPLoader", "clip_name"): profile.clip_filename,
        ("VAELoader", "vae_name"): profile.vae_filename,
        ("LoraLoaderModelOnly", "lora_name"): profile.lora_filename,
    }.get((node, field))
    if expected is None:
        return None
    values = _live_enum_values(capabilities, node, field)
    resolved, ambiguous = _resolve_live_name(values, expected)
    if ambiguous or resolved is None:
        return None
    return resolved


def qwen_image21_comfy_expected_edit_dimensions(width: int, height: int) -> tuple[int, int]:
    """Return the native-node edit dimensions for one reference aspect.

    The native ``TextEncodeQwenImage21`` normalization keeps the area at
    about 1024 x 1024 while preserving the aspect ratio: ``ratio = w / h``,
    ``out_w`` from ``sqrt(1024 * 1024 * ratio)`` and ``out_h`` from
    ``sqrt(1024 * 1024 / ratio)``, each rounded to a multiple of 32 with a
    minimum of 32.

    Note: the request text repeats the ``ratio`` term in the ``out_h`` term;
    taken literally that would force a square output and contradict the
    aspect-inheritance contract, so the reciprocal form is used here and the
    discrepancy is reported to the reviewer instead of silently applied.
    """

    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("reference dimensions must be positive integers")
    ratio = width / height
    area = 1024 * 1024
    out_w = max(32, round(math.sqrt(area * ratio) / 32) * 32)
    out_h = max(32, round(math.sqrt(area / ratio) / 32) * 32)
    return out_w, out_h
