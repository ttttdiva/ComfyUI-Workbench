"""ローカルVideo adapterのserver-owned契約とgraph binder。

portable UI workflowを丸ごと移植せず、ComfyUI本体・custom node sourceで
入力契約を確認できる最小のAPI graphだけを保持する。model/LoRA selectorは
server resolver用placeholderのまま扱い、browserにはopaque IDだけを返す。

source確認済みgraphとruntime検証済みprofileは別のgateである。GPU受入receiptが
exact graph hashとmedia dimensionsをlive ComfyUI inventoryへ結びつけるまでは、
このmoduleは決して ``verified`` を返さない。
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from .workflow import canonical_json, validate_api_graph

_ID = re.compile(r"^(?:ast|outv)_[A-Za-z0-9_-]{8,160}$")
_CHECKSUM = re.compile(r"^[a-f0-9]{64}$")
_MODEL_PLACEHOLDER = re.compile(r"^__studio_[a-z0-9_]+__$")
_MODEL_INPUT = re.compile(r"(?:^|_)(?:model|ckpt|checkpoint|lora|vae|embedding|clip|unet|upscale|audio_encoder)(?:$|_)", re.IGNORECASE)
_UPLOAD_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,159}$")
_SAFE_GRAPH_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_SECRET_OR_PATH = re.compile(
    r"(?:[A-Za-z]:[\\/]|(?:^|\s)[\\/]|\.\.(?:[\\/]|$)|\b(?:sk|hf|ghp|xoxb|xoxp|bearer)[-_A-Za-z0-9]{8,})",
    re.IGNORECASE,
)

TRUEVISION_BASELINE_STEPS = 4
TRUEVISION_BASELINE_CFG = 8.0
TRUEVISION_CFG_VALUES = (1.0, 8.0)


class LocalVideoAdapterId(str, Enum):
    """Opaque server-owned IDs for the bounded local profiles."""

    WAN_TRUEVISION_I2V = "wad_local_truevision_i2v"
    LTX23_I2V = "wad_local_ltx23_i2v"
    WAN_S2V_LIPSYNC = "wad_local_wan_s2v_lipsync"


AdapterId = LocalVideoAdapterId


class LocalVideoBindingRole(str, Enum):
    FIRST_FRAME = "first_frame"
    LAST_FRAME = "last_frame"
    REFERENCE_VIDEO = "reference_video"
    REFERENCE_AUDIO = "reference_audio"


class LocalVideoLoraStage(str, Enum):
    HIGH = "high"
    LOW = "low"
    MODEL = "model"


class LocalVideoLoraSelection(BaseModel):
    """serverがinstalled fileへ解決するopaqueな任意LoRA選択。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_id: str = Field(pattern=r"^wad_[A-Za-z0-9_-]{8,160}$")
    stage: LocalVideoLoraStage
    strength: StrictFloat = Field(default=1.0, ge=0.0, le=2.0, allow_inf_nan=False)


@dataclass(frozen=True)
class LocalVideoLoraOption:
    """Safe projection of one current Wan LoRA enum entry.

    The runtime may keep a relative filename or other metadata, but the Video
    boundary only exposes the opaque adapter ID, a human label, and the stages
    that the server declared.  No path or recommendation data crosses this
    projection.
    """

    adapter_id: str
    label: str
    stages: tuple[LocalVideoLoraStage, ...] = (LocalVideoLoraStage.MODEL,)


class LocalVideoAdapterError(ValueError):
    """Expected fail-closed adapter or media-binding rejection."""


class LocalVideoAssetBinding(BaseModel):
    """A scope-pinned generic VideoPlan asset reference.

    This mirrors the public VideoAssetBinding contract without importing the
    mutable Video service module.  ``model_validate`` accepts the public model
    through its ``model_dump`` representation.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: str = Field(pattern=r"^(?:asset|output_version)$")
    source_id: str
    source_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    media_type: str = Field(pattern=r"^(?:image|video|audio)$")
    role: LocalVideoBindingRole
    label: str = Field(min_length=1, max_length=80)

    @field_validator("source_id")
    @classmethod
    def source_id_safe(cls, value: str) -> str:
        if not _ID.fullmatch(value):
            raise ValueError("local video asset references must be opaque Studio IDs")
        return value

    @model_validator(mode="after")
    def media_matches_role(self) -> LocalVideoAssetBinding:
        expected = {
            LocalVideoBindingRole.FIRST_FRAME: "image",
            LocalVideoBindingRole.LAST_FRAME: "image",
            LocalVideoBindingRole.REFERENCE_VIDEO: "video",
            LocalVideoBindingRole.REFERENCE_AUDIO: "audio",
        }[self.role]
        if self.media_type != expected:
            raise ValueError(f"{self.role.value} requires {expected} media")
        if not re.fullmatch(r"^<(?:Picture|Video|Audio) [1-9][0-9]*>$", self.label):
            raise ValueError("local video binding label must be server-assigned")
        return self


class LocalVideoPlanInput(BaseModel):
    """Server-side subset of a generic VideoPlan used by local graph builders."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    adapter_id: LocalVideoAdapterId
    prompt: str = Field(default="quiet landscape, slow clouds over a calm lake", min_length=1, max_length=20_000)
    negative_prompt: str = Field(default="blurry, distorted, flicker, unreadable text", max_length=20_000)
    width: StrictInt = Field(default=640, ge=64, le=8192)
    height: StrictInt = Field(default=384, ge=64, le=8192)
    length: StrictInt = Field(default=81, ge=1, le=4096)
    fps: StrictFloat = Field(default=24.0, ge=1.0, le=120.0, allow_inf_nan=False)
    seed: StrictInt = Field(default=0, ge=0, le=0xFFFFFFFFFFFFFFFF)
    asset_bindings: tuple[LocalVideoAssetBinding, ...] = Field(default=(), max_length=32)
    local_loras: tuple[LocalVideoLoraSelection, ...] = Field(default=(), max_length=3)

    @field_validator("prompt", "negative_prompt")
    @classmethod
    def safe_prompt(cls, value: str) -> str:
        if _SECRET_OR_PATH.search(value):
            raise ValueError("local video prompt contains a path or credential-like value")
        return value

    @model_validator(mode="after")
    def unique_roles(self) -> LocalVideoPlanInput:
        roles = [item.role for item in self.asset_bindings]
        if len(roles) != len(set(roles)):
            raise ValueError("local video asset binding roles must be unique")
        stages = [item.stage for item in self.local_loras]
        if len(stages) != len(set(stages)):
            raise ValueError("local video LoRA stages must be unique")
        return self

    @model_validator(mode="after")
    def adapter_shape_contract(self) -> LocalVideoPlanInput:
        spec = LOCAL_VIDEO_ADAPTER_SPECS.get(self.adapter_id)
        if spec is None:
            raise LocalVideoAdapterError("unknown local video adapter")
        if self.width % spec.width_multiple or self.height % spec.height_multiple:
            raise LocalVideoAdapterError("local video dimensions do not match adapter stride")
        if spec.frame_multiple > 1 and (self.length - spec.frame_remainder) % spec.frame_multiple:
            raise LocalVideoAdapterError("local video frame count does not match adapter frame grid")
        return self


@dataclass(frozen=True)
class LocalVideoMediaSlot:
    """A graph input that receives one server-uploaded media name."""

    role: LocalVideoBindingRole
    node_id: str
    input_name: str
    media_type: str
    required: bool


@dataclass(frozen=True)
class LocalVideoAdapterSpec:
    adapter_id: LocalVideoAdapterId
    label: str
    workflow_file: str
    required_roles: tuple[LocalVideoBindingRole, ...]
    optional_roles: tuple[LocalVideoBindingRole, ...]
    required_nodes: tuple[str, ...]
    source_contracts: tuple[str, ...]
    model_slots: tuple[str, ...]
    supports_audio_output: bool = True
    width_multiple: int = 16
    height_multiple: int = 16
    frame_multiple: int = 1
    frame_remainder: int = 0

    @property
    def supported_roles(self) -> tuple[LocalVideoBindingRole, ...]:
        return self.required_roles + self.optional_roles


_TRUEVISION_NODES = (
    "CLIPLoader",
    "UNETLoader",
    "ModelSamplingSD3",
    "CLIPTextEncode",
    "WanImageToVideo",
    "KSamplerAdvanced",
    "VAELoader",
    "VAEDecode",
    "CreateVideo",
    "SaveVideo",
    "LoadImage",
)


LOCAL_VIDEO_ADAPTER_SPECS: dict[LocalVideoAdapterId, LocalVideoAdapterSpec] = {
    LocalVideoAdapterId.WAN_TRUEVISION_I2V: LocalVideoAdapterSpec(
        adapter_id=LocalVideoAdapterId.WAN_TRUEVISION_I2V,
        label="Wan Truevision I2V high/low two-stage",
        workflow_file="wan_truevision_i2v_studio_api.json",
        required_roles=(LocalVideoBindingRole.FIRST_FRAME,),
        optional_roles=(
            LocalVideoBindingRole.LAST_FRAME,
            LocalVideoBindingRole.REFERENCE_VIDEO,
            LocalVideoBindingRole.REFERENCE_AUDIO,
        ),
        required_nodes=_TRUEVISION_NODES,
        source_contracts=(
            "ComfyUI/comfy_extras/nodes_wan.py:WanImageToVideo",
            "ComfyUI/nodes.py:UNETLoader/KSamplerAdvanced/VAELoader",
            "ComfyUI/nodes.py:LoraLoaderModelOnly",
            "ComfyUI/comfy_extras/nodes_model_advanced.py:ModelSamplingSD3",
            "ComfyUI/comfy_extras/nodes_wan.py:WanFirstLastFrameToVideo (optional last_frame)",
            "ComfyUI/comfy_extras/nodes_video.py:LoadVideo/GetVideoComponents (optional reference_video)",
            "ComfyUI/comfy_extras/nodes_audio.py:LoadAudio (optional reference_audio)",
            "ComfyUI/comfy_extras/nodes_video.py:CreateVideo/SaveVideo",
        ),
        model_slots=(
            "truevision_high_model",
            "truevision_low_model",
            "truevision_high_lora",
            "truevision_low_lora",
            "wan_clip",
            "wan_vae",
        ),
        width_multiple=16,
        height_multiple=16,
        frame_multiple=4,
        frame_remainder=1,
    ),
    LocalVideoAdapterId.LTX23_I2V: LocalVideoAdapterSpec(
        adapter_id=LocalVideoAdapterId.LTX23_I2V,
        label="LTX 2.3 I2V",
        workflow_file="ltx23_i2v_studio_api.json",
        required_roles=(LocalVideoBindingRole.FIRST_FRAME,),
        optional_roles=(
            LocalVideoBindingRole.LAST_FRAME,
            LocalVideoBindingRole.REFERENCE_VIDEO,
            LocalVideoBindingRole.REFERENCE_AUDIO,
        ),
        required_nodes=(
            "CheckpointLoaderSimple",
            "LTXAVTextEncoderLoader",
            "LTXVAudioVAELoader",
            "LTXVImgToVideo",
            "LTXVConditioning",
            "LTXVConcatAVLatent",
            "LTXVSeparateAVLatent",
            "LTXVLatentUpsampler",
            "LatentUpscaleModelLoader",
            "SamplerCustomAdvanced",
            "CFGGuider",
            "KSamplerSelect",
            "ManualSigmas",
            "VAEDecodeTiled",
            "LTXVAudioVAEDecode",
            "CreateVideo",
            "SaveVideo",
            "LoadImage",
        ),
        source_contracts=(
            "ComfyUI/comfy_extras/nodes_lt.py:LTXVImgToVideo/LTXVConcatAVLatent/LTXVSeparateAVLatent",
            "ComfyUI/comfy_extras/nodes_lt_upsampler.py:LTXVLatentUpsampler",
            "ComfyUI/comfy_extras/nodes_lt_audio.py:LTXVAudioVAELoader/LTXAVTextEncoderLoader",
            "ComfyUI/nodes.py:CheckpointLoaderSimple",
            "ComfyUI/nodes.py:SamplerCustomAdvanced",
            "ComfyUI/comfy_extras/nodes_video.py:CreateVideo/SaveVideo",
        ),
        model_slots=("ltx23_checkpoint", "ltx23_text_encoder", "ltx23_spatial_upscaler"),
        width_multiple=32,
        height_multiple=32,
        frame_multiple=8,
        frame_remainder=1,
    ),
    LocalVideoAdapterId.WAN_S2V_LIPSYNC: LocalVideoAdapterSpec(
        adapter_id=LocalVideoAdapterId.WAN_S2V_LIPSYNC,
        label="Wan S2V lip-sync",
        workflow_file="wan_s2v_lipsync_studio_api.json",
        required_roles=(LocalVideoBindingRole.REFERENCE_VIDEO, LocalVideoBindingRole.REFERENCE_AUDIO),
        optional_roles=(LocalVideoBindingRole.FIRST_FRAME,),
        required_nodes=(
            "CLIPLoader",
            "UNETLoader",
            "VAELoader",
            "CLIPTextEncode",
            "WanSoundImageToVideo",
            "AudioEncoderLoader",
            "AudioEncoderEncode",
            "LoadVideo",
            "GetVideoComponents",
            "LoadAudio",
            "KSampler",
            "VAEDecode",
            "CreateVideo",
            "SaveVideo",
        ),
        source_contracts=(
            "ComfyUI/comfy_extras/nodes_wan.py:WanSoundImageToVideo",
            "ComfyUI/comfy_extras/nodes_audio_encoder.py:AudioEncoderLoader/AudioEncoderEncode",
            "ComfyUI/nodes.py:CLIPLoader/UNETLoader/VAELoader/KSampler",
            "ComfyUI/comfy_extras/nodes_video.py:LoadVideo/GetVideoComponents/CreateVideo/SaveVideo",
            "ComfyUI/comfy_extras/nodes_sam3.py:SAM3 source available (optional pre/post gate)",
            "comfyui_controlnet_aux/node_wrappers/depth_anything_v2.py:Depth source available (optional pre/post gate)",
        ),
        model_slots=("wan_s2v_unet", "wan_clip", "wan_vae", "wan_audio_encoder"),
        width_multiple=16,
        height_multiple=16,
        frame_multiple=4,
        frame_remainder=1,
    ),
}


def _adapter_id(value: LocalVideoAdapterId | str) -> LocalVideoAdapterId:
    try:
        return value if isinstance(value, LocalVideoAdapterId) else LocalVideoAdapterId(str(value))
    except ValueError as exc:
        raise LocalVideoAdapterError("unknown local video adapter") from exc


def get_local_video_adapter_spec(adapter_id: LocalVideoAdapterId | str) -> LocalVideoAdapterSpec:
    return LOCAL_VIDEO_ADAPTER_SPECS[_adapter_id(adapter_id)]


def _runtime_adapter_id(runtime_bindings: Mapping[str, Any]) -> LocalVideoAdapterId:
    value = runtime_bindings.get("video_adapter_id", runtime_bindings.get("adapter_id"))
    if not isinstance(value, str):
        raise LocalVideoAdapterError("runtime bindings must declare video_adapter_id")
    return _adapter_id(value)


def _wan_local_adapter(adapter_id: LocalVideoAdapterId | str) -> bool:
    """Return whether local LoRA projection is valid for this adapter.

    LTX is intentionally excluded.  The two Wan adapters are the only local
    profiles allowed to consume the dedicated Wan LoRA inventory.
    """

    adapter = _adapter_id(adapter_id)
    return adapter in {
        LocalVideoAdapterId.WAN_TRUEVISION_I2V,
        LocalVideoAdapterId.WAN_S2V_LIPSYNC,
    }


def _safe_option_label(value: Any, fallback: str) -> str:
    if not isinstance(value, str) or not value.strip():
        return fallback
    # Labels are presentation text, never a path.  Keep only the final
    # relative component when a runtime enum carries a folder prefix.
    label = value.replace("\\", "/").rsplit("/", 1)[-1].strip()
    if not label or len(label) > 160 or ".." in label:
        return fallback
    return label


def _runtime_lora_entries(runtime_bindings: Mapping[str, Any]) -> list[Any]:
    """Read the server-owned current LoRA enum from known binding shapes."""

    for key in ("wan_lora_enum", "wan_lora_options", "lora_options", "lora_enums", "lora_inputs"):
        value = runtime_bindings.get(key)
        if value is None:
            continue
        if isinstance(value, Mapping):
            # ``lora_inputs`` is normally a list of node/input declarations;
            # a mapping keyed by stage is also accepted as a server shape.
            if any(key_name in value for key_name in ("allowed_values", "enum", "values", "adapter_id", "id")):
                return [value]
            flattened: list[Any] = []
            for stage, child in value.items():
                if isinstance(child, Sequence) and not isinstance(child, (str, bytes, bytearray)):
                    flattened.extend({"stage": stage, "value": item} for item in child)
                else:
                    flattened.append({"stage": stage, "value": child})
            return flattened
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return list(value)
    return []


def _wan_metadata_allows(entry: Mapping[str, Any], runtime_bindings: Mapping[str, Any]) -> bool:
    """Require explicit Wan family/root metadata before exposing a candidate."""

    metadata = entry.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    root = entry.get("root") or entry.get("root_kind") or entry.get("model_root")
    root_text = str(root).casefold() if isinstance(root, str) else ""
    for key in ("family", "model_family", "base_model", "architecture", "runtime_family"):
        value = metadata.get(key, entry.get(key))
        if isinstance(value, str) and "wan" in value.casefold():
            return True
    if "wan" in root_text:
        return True
    # A runtime binding can explicitly certify that its enum is already
    # filtered to the dedicated Wan root.  A generic global lora enum never
    # receives this shortcut.
    return runtime_bindings.get("wan_lora_root_verified") is True or runtime_bindings.get("lora_family") == "wan"


def _entry_values(entry: Any) -> tuple[Any, Mapping[str, Any]]:
    if isinstance(entry, Mapping):
        value = entry.get("adapter_id", entry.get("id", entry.get("value")))
        if value is None:
            values = entry.get("allowed_values", entry.get("enum", entry.get("values")))
            if isinstance(values, Sequence) and not isinstance(values, (str, bytes, bytearray)):
                return (values[0] if values else None), entry
        return value, entry
    return entry, {}


def project_wan_local_lora_options(
    runtime_bindings: Mapping[str, Any] | None,
    *,
    adapter_id: LocalVideoAdapterId | str | None = None,
) -> tuple[LocalVideoLoraOption, ...]:
    """Project current live Wan LoRA enums into opaque UI options.

    Missing or unverified runtime metadata returns an empty projection.  This
    prevents the generic global LoRA inventory from being treated as Wan
    compatible by default.
    """

    if not isinstance(runtime_bindings, Mapping):
        return ()
    try:
        adapter = _adapter_id(adapter_id) if adapter_id is not None else _runtime_adapter_id(runtime_bindings)
    except LocalVideoAdapterError:
        return ()
    if not _wan_local_adapter(adapter):
        return ()
    options: dict[str, LocalVideoLoraOption] = {}
    for raw_entry in _runtime_lora_entries(runtime_bindings):
        value, entry = _entry_values(raw_entry)
        if isinstance(value, Mapping):
            nested = value
            value = nested.get("adapter_id", nested.get("id", nested.get("value")))
            entry = {**entry, **nested}
        if not isinstance(value, str) or not value.strip():
            continue
        if not _wan_metadata_allows(entry, runtime_bindings):
            continue
        adapter_value = value if re.fullmatch(r"^wad_[A-Za-z0-9_-]{8,160}$", value) else None
        if adapter_value is None:
            # The server may store a safe Comfy enum filename in the binding;
            # hashing it preserves the opaque-ID boundary for the browser.
            try:
                from .comfy import comfy_lora_adapter_id

                adapter_value = comfy_lora_adapter_id(value)
            except (ImportError, TypeError, ValueError):
                continue
        raw_stages = entry.get("stages", entry.get("stage"))
        if isinstance(raw_stages, str):
            raw_stages = (raw_stages,)
        if not isinstance(raw_stages, Sequence) or isinstance(raw_stages, (bytes, bytearray)):
            raw_stages = ("model",)
        stages: list[LocalVideoLoraStage] = []
        for raw_stage in raw_stages:
            try:
                stage = LocalVideoLoraStage(str(raw_stage))
            except ValueError:
                continue
            if stage not in stages:
                stages.append(stage)
        if not stages:
            continue
        label = _safe_option_label(entry.get("label") or entry.get("name") or value, adapter_value)
        options[adapter_value] = LocalVideoLoraOption(adapter_value, label, tuple(stages))
    return tuple(sorted(options.values(), key=lambda item: (item.label.casefold(), item.adapter_id)))


def validate_wan_local_lora_selections(
    adapter_id: LocalVideoAdapterId | str,
    selections: Sequence[LocalVideoLoraSelection] | Sequence[Mapping[str, Any]] | None,
    runtime_bindings: Mapping[str, Any] | None,
) -> tuple[LocalVideoLoraSelection, ...]:
    """Validate opaque local LoRA selections against the current Wan enum."""

    if selections is None or len(selections) == 0:
        return ()
    if not _wan_local_adapter(adapter_id):
        raise LocalVideoAdapterError("local LoRA selections require a verified Wan adapter")
    typed = tuple(item if isinstance(item, LocalVideoLoraSelection) else LocalVideoLoraSelection.model_validate(item) for item in selections)
    if len(typed) > 3:
        raise LocalVideoAdapterError("local video LoRA selections have too many items")
    options = {item.adapter_id: item for item in project_wan_local_lora_options(runtime_bindings, adapter_id=adapter_id)}
    if not options:
        raise LocalVideoAdapterError("current Wan LoRA inventory is unavailable")
    if len({item.adapter_id for item in typed}) != len(typed):
        raise LocalVideoAdapterError("local video LoRA selections must not contain duplicates")
    for item in typed:
        option = options.get(item.adapter_id)
        if option is None or item.stage not in option.stages:
            raise LocalVideoAdapterError("selected local Wan LoRA is unavailable in the current inventory")
    return typed


def _dump(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump") and callable(value.model_dump):
        return value.model_dump(mode="json")
    return value


def _strict_numeric(value: Any, *, field: str, default: float, integer: bool = False) -> int | float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise LocalVideoAdapterError(f"local video {field} must be a finite typed number")
    if integer and not isinstance(value, int):
        raise LocalVideoAdapterError(f"local video {field} must be an integer")
    return value


def _binding_values(plan: Any) -> list[dict[str, Any]]:
    raw = plan.get("asset_bindings", ()) if isinstance(plan, Mapping) else getattr(plan, "asset_bindings", ())
    return [_dump(item) for item in (raw or ())]


def _plan_adapter(plan: Any, explicit: LocalVideoAdapterId | str | None) -> LocalVideoAdapterId:
    if explicit is not None:
        return _adapter_id(explicit)
    if isinstance(plan, Mapping):
        direct = plan.get("typed_local_video_adapter_id", plan.get("local_video_adapter_id", plan.get("adapter_id")))
        selection = plan.get("workflow_selection") or {}
        if direct is None and isinstance(selection, Mapping):
            direct = selection.get("local_video_adapter_id", selection.get("adapter_id"))
    else:
        direct = getattr(plan, "typed_local_video_adapter_id", getattr(plan, "local_video_adapter_id", getattr(plan, "adapter_id", None)))
        selection = getattr(plan, "workflow_selection", None)
        if direct is None and selection is not None:
            direct = getattr(selection, "local_video_adapter_id", getattr(selection, "adapter_id", None))
    if direct is None:
        raise LocalVideoAdapterError("local video adapter ID is required")
    return _adapter_id(str(direct))


def normalize_local_video_plan(
    plan: Any,
    *,
    adapter_id: LocalVideoAdapterId | str | None = None,
) -> LocalVideoPlanInput:
    """Extract the safe generic VideoPlan shape without accepting raw graphs."""

    if isinstance(plan, LocalVideoPlanInput) and (adapter_id is None or plan.adapter_id == _adapter_id(adapter_id)):
        return plan
    def value(name: str, default: Any) -> Any:
        if isinstance(plan, Mapping):
            result = plan.get(name, default)
        else:
            result = getattr(plan, name, default)
        return default if result is None else result

    media = value("media_settings", {})
    media = _dump(media)
    width = value("width", None)
    height = value("height", None)
    fps = value("fps", None)
    length = value("length", None)
    derived_length = False
    if width is None and isinstance(media, Mapping):
        width = media.get("width")
    if height is None and isinstance(media, Mapping):
        height = media.get("height")
    if fps is None and isinstance(media, Mapping):
        fps = media.get("fps")
    if length is None and isinstance(media, Mapping):
        duration_ms = media.get("duration_ms")
        if duration_ms is not None and fps is None:
            raise LocalVideoAdapterError("duration_ms requires a typed fps value")
        if duration_ms is not None and fps is not None:
            duration_value = _strict_numeric(duration_ms, field="duration_ms", default=0.0)
            fps_value = _strict_numeric(fps, field="fps", default=24.0)
            if float(duration_value) <= 0 or float(fps_value) <= 0:
                raise LocalVideoAdapterError("duration_ms and fps must be positive")
            raw_length = float(duration_value) * float(fps_value) / 1000.0
            rounded_length = round(raw_length)
            if abs(raw_length - rounded_length) > 1e-9:
                actual_ms = round(rounded_length * 1000.0 / float(fps_value))
                raise LocalVideoAdapterError(
                    f"duration_ms/fps does not produce an exact frame count; actual_ms={actual_ms}"
                )
            length = max(1, rounded_length)
            derived_length = True
    selection = value("workflow_selection", {})
    controls = value("workflow_controls", {})
    direct_adapter = value("adapter_id", None)
    if direct_adapter is None and isinstance(selection, Mapping):
        direct_adapter = selection.get("adapter_id")
    raw_local_loras = value("local_loras", None)
    if raw_local_loras is None and isinstance(controls, Mapping):
        raw_local_loras = controls.get("local_loras")
    if raw_local_loras is None and isinstance(selection, Mapping):
        raw_local_loras = selection.get("local_loras")
    resolved_adapter = _plan_adapter(plan, adapter_id or direct_adapter)
    if derived_length:
        spec = LOCAL_VIDEO_ADAPTER_SPECS.get(resolved_adapter)
        if spec is not None and spec.frame_multiple > 1 and (int(length) - spec.frame_remainder) % spec.frame_multiple:
            lower = int(length) - ((int(length) - spec.frame_remainder) % spec.frame_multiple)
            upper = lower + spec.frame_multiple
            candidates = [round(candidate * 1000.0 / float(fps)) for candidate in (lower, upper) if candidate > 0]
            raise LocalVideoAdapterError(
                "duration_ms/fps falls outside the adapter frame grid; actual_ms="
                + " or ".join(str(candidate) for candidate in candidates)
            )
    try:
        return LocalVideoPlanInput(
            adapter_id=resolved_adapter,
            prompt=str(value("prompt", "quiet landscape, slow clouds over a calm lake")),
            negative_prompt=str(value("negative_prompt", "blurry, distorted, flicker, unreadable text")),
            width=int(_strict_numeric(width, field="width", default=640, integer=True)),
            height=int(_strict_numeric(height, field="height", default=384, integer=True)),
            length=int(_strict_numeric(length, field="length", default=81, integer=True)),
            fps=float(_strict_numeric(fps, field="fps", default=24.0)),
            seed=int(_strict_numeric(value("seed", 0), field="seed", default=0, integer=True)),
            asset_bindings=tuple(LocalVideoAssetBinding.model_validate(item) for item in _binding_values(plan)),
            local_loras=tuple(LocalVideoLoraSelection.model_validate(item) for item in (raw_local_loras or ())),
        )
    except ValidationError as exc:
        raise LocalVideoAdapterError(str(exc)) from exc


def _binding_map(plan: LocalVideoPlanInput) -> dict[LocalVideoBindingRole, LocalVideoAssetBinding]:
    return {item.role: item for item in plan.asset_bindings}


def _placeholder(slot: str) -> str:
    return f"__studio_{slot}__"


def _resolved_model(slot: str, model_resolver: Callable[[str], str] | Mapping[str, str] | None) -> str:
    if model_resolver is None:
        return _placeholder(slot)
    value: Any
    if callable(model_resolver):
        value = model_resolver(slot)
    else:
        value = model_resolver.get(slot)
    if not isinstance(value, str) or not value.strip() or "/" in value or "\\" in value or ".." in value:
        raise LocalVideoAdapterError("server model resolver returned an unsafe selector")
    return value


def _resolved_lora(
    adapter_id: str,
    lora_resolver: Callable[[str], str] | Mapping[str, str] | None,
) -> str:
    if lora_resolver is None:
        raise LocalVideoAdapterError("installed LoRA resolver is required for a local_loras selection")
    value: Any
    value = lora_resolver(adapter_id) if callable(lora_resolver) else lora_resolver.get(adapter_id)
    if not isinstance(value, str) or not value.strip() or "/" in value or "\\" in value or ".." in value:
        raise LocalVideoAdapterError("installed LoRA resolver returned an unsafe selector")
    return value


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def _link(node_id: str, output: int = 0) -> list[Any]:
    return [node_id, output]


def _graph_filename(adapter_id: LocalVideoAdapterId) -> str:
    return f"codex_validation/{adapter_id.value.replace('wad_local_', '').replace('-', '_')}"


def _build_truevision_graph(
    plan: LocalVideoPlanInput,
    *,
    model_resolver: Callable[[str], str] | Mapping[str, str] | None,
    lora_resolver: Callable[[str], str] | Mapping[str, str] | None,
) -> tuple[dict[str, Any], tuple[LocalVideoMediaSlot, ...]]:
    bindings = _binding_map(plan)
    lora_by_stage = {item.stage: item for item in plan.local_loras}
    graph: dict[str, Any] = {
        "tv_clip": _node("CLIPLoader", clip_name=_resolved_model("wan_clip", model_resolver), type="wan", device="default"),
        "tv_vae": _node("VAELoader", vae_name=_resolved_model("wan_vae", model_resolver)),
        # Truevision/Wan2.2 high-noise and low-noise checkpoints are two
        # stages of one immutable graph.  The 4-step / CFG 8 baseline comes
        # from the existing Dasiwa Wan22 source workflow.  It is source
        # evidence only; GPU quality remains unverified.
        "tv_high_unet": _node("UNETLoader", unet_name=_resolved_model("truevision_high_model", model_resolver), weight_dtype="default"),
        "tv_low_unet": _node("UNETLoader", unet_name=_resolved_model("truevision_low_model", model_resolver), weight_dtype="default"),
        "tv_high_sampling": _node("ModelSamplingSD3", model=_link("tv_high_unet"), shift=5.0),
        "tv_low_sampling": _node("ModelSamplingSD3", model=_link("tv_low_unet"), shift=5.0),
        "tv_positive": _node("CLIPTextEncode", clip=_link("tv_clip"), text=plan.prompt),
        "tv_negative": _node("CLIPTextEncode", clip=_link("tv_clip"), text=plan.negative_prompt),
        "tv_first": _node("LoadImage", image="__studio_media_first_frame__"),
        "tv_start": _node(
            "WanImageToVideo",
            positive=_link("tv_positive"),
            negative=_link("tv_negative"),
            vae=_link("tv_vae"),
            width=plan.width,
            height=plan.height,
            length=plan.length,
            batch_size=1,
            start_image=_link("tv_first"),
        ),
        "tv_high_sampler": _node(
            "KSamplerAdvanced",
            model=_link("tv_high_sampling"),
            add_noise="enable",
            noise_seed=plan.seed,
            steps=TRUEVISION_BASELINE_STEPS,
            cfg=TRUEVISION_BASELINE_CFG,
            sampler_name="euler",
            scheduler="simple",
            positive=_link("tv_start"),
            negative=_link("tv_start", 1),
            latent_image=_link("tv_start", 2),
            start_at_step=0,
            end_at_step=2,
            return_with_leftover_noise="enable",
        ),
        "tv_low_sampler": _node(
            "KSamplerAdvanced",
            model=_link("tv_low_sampling"),
            add_noise="disable",
            noise_seed=plan.seed,
            steps=TRUEVISION_BASELINE_STEPS,
            cfg=TRUEVISION_BASELINE_CFG,
            sampler_name="euler",
            scheduler="simple",
            positive=_link("tv_start"),
            negative=_link("tv_start", 1),
            latent_image=_link("tv_high_sampler"),
            start_at_step=2,
            end_at_step=4,
            return_with_leftover_noise="disable",
        ),
        "tv_decode": _node("VAEDecode", samples=_link("tv_low_sampler"), vae=_link("tv_vae")),
        "tv_create": _node(
            "CreateVideo",
            images=_link("tv_decode"),
            fps=plan.fps,
            bit_depth="auto",
            color_space="sRGB",
        ),
        "tv_save": _node(
            "SaveVideo",
            video=_link("tv_create"),
            filename_prefix=_graph_filename(plan.adapter_id),
            format="mp4",
            codec="auto",
        ),
    }
    high_lora = lora_by_stage.get(LocalVideoLoraStage.HIGH)
    low_lora = lora_by_stage.get(LocalVideoLoraStage.LOW)
    model_lora = lora_by_stage.get(LocalVideoLoraStage.MODEL)
    if model_lora is not None:
        # A model-scoped Wan LoRA is applied to both halves of the immutable
        # Truevision graph.  Explicit high/low selections remain stage-specific
        # and take precedence for that half.
        high_lora = high_lora or model_lora
        low_lora = low_lora or model_lora
    if high_lora is not None:
        graph["tv_high_lora"] = _node(
            "LoraLoaderModelOnly",
            model=_link("tv_high_unet"),
            lora_name=_resolved_lora(high_lora.adapter_id, lora_resolver),
            strength_model=high_lora.strength,
        )
        graph["tv_high_sampling"]["inputs"]["model"] = _link("tv_high_lora")
    if low_lora is not None:
        graph["tv_low_lora"] = _node(
            "LoraLoaderModelOnly",
            model=_link("tv_low_unet"),
            lora_name=_resolved_lora(low_lora.adapter_id, lora_resolver),
            strength_model=low_lora.strength,
        )
        graph["tv_low_sampling"]["inputs"]["model"] = _link("tv_low_lora")
    slots: list[LocalVideoMediaSlot] = [
        LocalVideoMediaSlot(LocalVideoBindingRole.FIRST_FRAME, "tv_first", "image", "image", True)
    ]
    if LocalVideoBindingRole.LAST_FRAME in bindings:
        graph["tv_last"] = _node("LoadImage", image="__studio_media_last_frame__")
        graph["tv_start"] = _node(
            "WanFirstLastFrameToVideo",
            positive=_link("tv_positive"),
            negative=_link("tv_negative"),
            vae=_link("tv_vae"),
            width=plan.width,
            height=plan.height,
            length=plan.length,
            batch_size=1,
            start_image=_link("tv_first"),
            end_image=_link("tv_last"),
        )
        # Keep the explicit core class in the graph contract when FLF is used.
        slots.append(LocalVideoMediaSlot(LocalVideoBindingRole.LAST_FRAME, "tv_last", "image", "image", False))
    if LocalVideoBindingRole.REFERENCE_VIDEO in bindings:
        graph["tv_reference_video"] = _node("LoadVideo", file="__studio_media_reference_video__")
        graph["tv_reference_components"] = _node("GetVideoComponents", video=_link("tv_reference_video"))
        graph["tv_image_batch"] = _node("ImageBatch", image1=_link("tv_first"), image2=_link("tv_reference_components"))
        graph["tv_start"]["inputs"]["start_image"] = _link("tv_image_batch")
        slots.append(LocalVideoMediaSlot(LocalVideoBindingRole.REFERENCE_VIDEO, "tv_reference_video", "file", "video", False))
    if LocalVideoBindingRole.REFERENCE_AUDIO in bindings:
        graph["tv_reference_audio"] = _node("LoadAudio", audio="__studio_media_reference_audio__")
        graph["tv_create"]["inputs"]["audio"] = _link("tv_reference_audio")
        slots.append(LocalVideoMediaSlot(LocalVideoBindingRole.REFERENCE_AUDIO, "tv_reference_audio", "audio", "audio", False))
    return graph, tuple(slots)


def _build_ltx_graph(
    plan: LocalVideoPlanInput,
    *,
    model_resolver: Callable[[str], str] | Mapping[str, str] | None,
) -> tuple[dict[str, Any], tuple[LocalVideoMediaSlot, ...]]:
    bindings = _binding_map(plan)
    graph: dict[str, Any] = {
        "ltx_checkpoint": _node("CheckpointLoaderSimple", ckpt_name=_resolved_model("ltx23_checkpoint", model_resolver)),
        "ltx_text_encoder": _node(
            "LTXAVTextEncoderLoader",
            text_encoder=_resolved_model("ltx23_text_encoder", model_resolver),
            ckpt_name=_resolved_model("ltx23_checkpoint", model_resolver),
            device="default",
        ),
        "ltx_audio_vae": _node(
            "LTXVAudioVAELoader",
            ckpt_name=_resolved_model("ltx23_checkpoint", model_resolver),
        ),
        "ltx_positive": _node("CLIPTextEncode", clip=_link("ltx_text_encoder"), text=plan.prompt),
        "ltx_negative": _node("CLIPTextEncode", clip=_link("ltx_text_encoder"), text=plan.negative_prompt),
        "ltx_conditioning": _node(
            "LTXVConditioning",
            positive=_link("ltx_positive"),
            negative=_link("ltx_negative"),
            frame_rate=plan.fps,
        ),
        "ltx_first": _node("LoadImage", image="__studio_media_first_frame__"),
        "ltx_image": _node(
            "LTXVImgToVideo",
            positive=_link("ltx_conditioning"),
            negative=_link("ltx_conditioning", 1),
            vae=_link("ltx_checkpoint", 2),
            image=_link("ltx_first"),
            width=plan.width,
            height=plan.height,
            length=plan.length,
            batch_size=1,
            strength=1.0,
        ),
        "ltx_audio_empty": _node(
            "LTXVEmptyLatentAudio",
            frames_number=plan.length,
            frame_rate=round(plan.fps),
            batch_size=1,
            audio_vae=_link("ltx_audio_vae"),
        ),
        "ltx_concat": _node(
            "LTXVConcatAVLatent",
            video_latent=_link("ltx_image", 2),
            audio_latent=_link("ltx_audio_empty"),
        ),
        "ltx_noise": _node("RandomNoise", noise_seed=plan.seed),
        "ltx_sampler_select": _node("KSamplerSelect", sampler_name="euler_cfg_pp"),
        "ltx_sigmas": _node("ManualSigmas", sigmas="0.85,0.725,0.4219,0.0"),
        "ltx_guider": _node(
            "CFGGuider",
            model=_link("ltx_checkpoint"),
            positive=_link("ltx_conditioning"),
            negative=_link("ltx_conditioning", 1),
            cfg=1.0,
        ),
        "ltx_sample": _node(
            "SamplerCustomAdvanced",
            noise=_link("ltx_noise"),
            guider=_link("ltx_guider"),
            sampler=_link("ltx_sampler_select"),
            sigmas=_link("ltx_sigmas"),
            latent_image=_link("ltx_concat"),
        ),
        "ltx_separate": _node("LTXVSeparateAVLatent", av_latent=_link("ltx_sample")),
        "ltx_upscale_model": _node(
            "LatentUpscaleModelLoader",
            model_name=_resolved_model("ltx23_spatial_upscaler", model_resolver),
        ),
        "ltx_upsample": _node(
            "LTXVLatentUpsampler",
            samples=_link("ltx_separate"),
            upscale_model=_link("ltx_upscale_model"),
            vae=_link("ltx_checkpoint", 2),
        ),
        "ltx_recombine": _node(
            "LTXVConcatAVLatent",
            video_latent=_link("ltx_upsample"),
            audio_latent=_link("ltx_separate", 1),
        ),
        "ltx_final_separate": _node("LTXVSeparateAVLatent", av_latent=_link("ltx_recombine")),
        "ltx_video_decode": _node(
            "VAEDecodeTiled",
            samples=_link("ltx_final_separate"),
            vae=_link("ltx_checkpoint", 2),
            tile_size=768,
            overlap=64,
            temporal_size=4096,
            temporal_overlap=4,
        ),
        "ltx_audio_decode": _node(
            "LTXVAudioVAEDecode",
            samples=_link("ltx_final_separate", 1),
            audio_vae=_link("ltx_audio_vae"),
        ),
        "ltx_create": _node(
            "CreateVideo",
            images=_link("ltx_video_decode"),
            audio=_link("ltx_audio_decode"),
            fps=plan.fps,
            bit_depth="auto",
            color_space="sRGB",
        ),
        "ltx_save": _node(
            "SaveVideo",
            video=_link("ltx_create"),
            filename_prefix=_graph_filename(plan.adapter_id),
            format="mp4",
            codec="auto",
        ),
    }
    slots: list[LocalVideoMediaSlot] = [
        LocalVideoMediaSlot(LocalVideoBindingRole.FIRST_FRAME, "ltx_first", "image", "image", True)
    ]
    # Optional guides remain source-contract nodes and are chained only when
    # their corresponding scoped binding is present in the immutable plan.
    current_positive, current_negative, current_latent = "ltx_image", "ltx_image", "ltx_image"
    if LocalVideoBindingRole.REFERENCE_VIDEO in bindings:
        graph["ltx_reference_video"] = _node("LoadVideo", file="__studio_media_reference_video__")
        graph["ltx_reference_components"] = _node("GetVideoComponents", video=_link("ltx_reference_video"))
        graph["ltx_reference_guide"] = _node(
            "LTXVAddGuide",
            positive=_link(current_positive),
            negative=_link(current_negative, 1),
            vae=_link("ltx_checkpoint", 2),
            latent=_link(current_latent, 2),
            image=_link("ltx_reference_components"),
            frame_idx=0,
            strength=0.5,
        )
        current_positive, current_negative, current_latent = "ltx_reference_guide", "ltx_reference_guide", "ltx_reference_guide"
        slots.append(LocalVideoMediaSlot(LocalVideoBindingRole.REFERENCE_VIDEO, "ltx_reference_video", "file", "video", False))
    if LocalVideoBindingRole.LAST_FRAME in bindings:
        graph["ltx_last"] = _node("LoadImage", image="__studio_media_last_frame__")
        graph["ltx_last_guide"] = _node(
            "LTXVAddGuide",
            positive=_link(current_positive),
            negative=_link(current_negative, 1),
            vae=_link("ltx_checkpoint", 2),
            latent=_link(current_latent, 2),
            image=_link("ltx_last"),
            frame_idx=-1,
            strength=0.7,
        )
        current_positive, current_negative, current_latent = "ltx_last_guide", "ltx_last_guide", "ltx_last_guide"
        slots.append(LocalVideoMediaSlot(LocalVideoBindingRole.LAST_FRAME, "ltx_last", "image", "image", False))
    graph["ltx_guider"]["inputs"]["positive"] = _link(current_positive)
    graph["ltx_guider"]["inputs"]["negative"] = _link(current_negative, 1)
    # The sampler must receive the packed AV latent.  Guides modify the video
    # stream before it is packed; bypassing ltx_concat here leaves the sampler
    # with a video-only latent and makes LTXVSeparateAVLatent fail after the
    # sample with a missing audio stream.
    graph["ltx_concat"]["inputs"]["video_latent"] = _link(current_latent, 2)
    graph["ltx_sample"]["inputs"]["latent_image"] = _link("ltx_concat")
    if LocalVideoBindingRole.REFERENCE_AUDIO in bindings:
        graph["ltx_reference_audio"] = _node("LoadAudio", audio="__studio_media_reference_audio__")
        graph["ltx_audio_encode"] = _node(
            "LTXVAudioVAEEncode",
            audio=_link("ltx_reference_audio"),
            audio_vae=_link("ltx_audio_vae"),
        )
        graph["ltx_concat"]["inputs"]["audio_latent"] = _link("ltx_audio_encode")
        slots.append(LocalVideoMediaSlot(LocalVideoBindingRole.REFERENCE_AUDIO, "ltx_reference_audio", "audio", "audio", False))
    return graph, tuple(slots)


def _build_lipsync_graph(
    plan: LocalVideoPlanInput,
    *,
    model_resolver: Callable[[str], str] | Mapping[str, str] | None,
) -> tuple[dict[str, Any], tuple[LocalVideoMediaSlot, ...]]:
    bindings = _binding_map(plan)
    graph: dict[str, Any] = {
        "s2v_clip": _node("CLIPLoader", clip_name=_resolved_model("wan_clip", model_resolver), type="wan", device="default"),
        "s2v_unet": _node("UNETLoader", unet_name=_resolved_model("wan_s2v_unet", model_resolver), weight_dtype="default"),
        "s2v_vae": _node("VAELoader", vae_name=_resolved_model("wan_vae", model_resolver)),
        "s2v_positive_text": _node("CLIPTextEncode", clip=_link("s2v_clip"), text=plan.prompt),
        "s2v_negative_text": _node("CLIPTextEncode", clip=_link("s2v_clip"), text=plan.negative_prompt),
        "s2v_video": _node("LoadVideo", file="__studio_media_reference_video__"),
        "s2v_components": _node("GetVideoComponents", video=_link("s2v_video")),
        "s2v_audio": _node("LoadAudio", audio="__studio_media_reference_audio__"),
        "s2v_audio_encoder": _node("AudioEncoderLoader", audio_encoder_name=_resolved_model("wan_audio_encoder", model_resolver)),
        "s2v_audio_features": _node("AudioEncoderEncode", audio_encoder=_link("s2v_audio_encoder"), audio=_link("s2v_audio")),
        "s2v_condition": _node(
            "WanSoundImageToVideo",
            positive=_link("s2v_positive_text"),
            negative=_link("s2v_negative_text"),
            vae=_link("s2v_vae"),
            width=plan.width,
            height=plan.height,
            length=plan.length,
            batch_size=1,
            audio_encoder_output=_link("s2v_audio_features"),
            ref_image=_link("s2v_components"),
        ),
        "s2v_sampler": _node(
            "KSampler",
            model=_link("s2v_unet"),
            seed=plan.seed,
            steps=20,
            cfg=6.0,
            sampler_name="euler",
            scheduler="simple",
            positive=_link("s2v_condition"),
            negative=_link("s2v_condition", 1),
            latent_image=_link("s2v_condition", 2),
            denoise=1.0,
        ),
        "s2v_decode": _node("VAEDecode", samples=_link("s2v_sampler"), vae=_link("s2v_vae")),
        "s2v_create": _node(
            "CreateVideo",
            images=_link("s2v_decode"),
            audio=_link("s2v_audio"),
            fps=plan.fps,
            bit_depth="auto",
            color_space="sRGB",
        ),
        "s2v_save": _node(
            "SaveVideo",
            video=_link("s2v_create"),
            filename_prefix=_graph_filename(plan.adapter_id),
            format="mp4",
            codec="auto",
        ),
    }
    slots = [
        LocalVideoMediaSlot(LocalVideoBindingRole.REFERENCE_VIDEO, "s2v_video", "file", "video", True),
        LocalVideoMediaSlot(LocalVideoBindingRole.REFERENCE_AUDIO, "s2v_audio", "audio", "audio", True),
    ]
    if LocalVideoBindingRole.FIRST_FRAME in bindings:
        graph["s2v_first"] = _node("LoadImage", image="__studio_media_first_frame__")
        graph["s2v_condition"]["inputs"]["ref_image"] = _link("s2v_first")
        slots.append(LocalVideoMediaSlot(LocalVideoBindingRole.FIRST_FRAME, "s2v_first", "image", "image", False))
    return graph, tuple(slots)


@dataclass(frozen=True)
class LocalVideoGraphBuild:
    adapter_id: LocalVideoAdapterId
    graph: dict[str, Any]
    media_slots: tuple[LocalVideoMediaSlot, ...]
    graph_hash: str
    readiness: LocalVideoReadiness

    def copy_graph(self) -> dict[str, Any]:
        return copy.deepcopy(self.graph)


@dataclass(frozen=True)
class LocalVideoReadiness:
    adapter_id: LocalVideoAdapterId
    source_contract: bool
    graph_gate: bool
    binding_gate: bool
    runtime_gate: bool
    verification: str
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter_id": self.adapter_id.value,
            "source_contract": self.source_contract,
            "graph_gate": self.graph_gate,
            "binding_gate": self.binding_gate,
            "runtime_gate": self.runtime_gate,
            "verification": self.verification,
            "reasons": list(self.reasons),
        }


def _build_graph_raw(
    plan: LocalVideoPlanInput,
    *,
    model_resolver: Callable[[str], str] | Mapping[str, str] | None,
    lora_resolver: Callable[[str], str] | Mapping[str, str] | None,
) -> tuple[dict[str, Any], tuple[LocalVideoMediaSlot, ...]]:
    if plan.adapter_id in {
        LocalVideoAdapterId.WAN_TRUEVISION_I2V,
    }:
        return _build_truevision_graph(plan, model_resolver=model_resolver, lora_resolver=lora_resolver)
    if plan.adapter_id == LocalVideoAdapterId.LTX23_I2V:
        return _build_ltx_graph(plan, model_resolver=model_resolver)
    if plan.adapter_id == LocalVideoAdapterId.WAN_S2V_LIPSYNC:
        return _build_lipsync_graph(plan, model_resolver=model_resolver)
    raise LocalVideoAdapterError("local video adapter graph is not implemented")


def validate_local_video_graph(
    adapter_id: LocalVideoAdapterId | str,
    graph: Mapping[str, Any],
    *,
    media_slots: Sequence[LocalVideoMediaSlot] = (),
) -> dict[str, Any]:
    """Validate an API graph and its source-backed adapter node contract."""

    adapter = _adapter_id(adapter_id)
    spec = get_local_video_adapter_spec(adapter)
    try:
        normalized = validate_api_graph(graph, allow_empty=False)
    except Exception as exc:
        raise LocalVideoAdapterError("local video graph schema validation failed") from exc
    classes = {str(node.get("class_type")) for node in normalized.values()}
    missing = sorted(set(spec.required_nodes) - classes)
    # Wan core's first/last-frame conditioner is the source-backed alternate
    # for the single-start-image conditioner when a last_frame binding exists.
    if adapter == LocalVideoAdapterId.WAN_TRUEVISION_I2V and "WanFirstLastFrameToVideo" in classes:
        missing = [item for item in missing if item != "WanImageToVideo"]
    if missing:
        raise LocalVideoAdapterError(f"local video graph is missing source-backed nodes: {','.join(missing)}")
    for node_id, node in normalized.items():
        if not _SAFE_GRAPH_ID.fullmatch(str(node_id)):
            raise LocalVideoAdapterError("local video graph node ID is invalid")
        for value in node.get("inputs", {}).values():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
                and isinstance(value[1], int)
                and value[0] not in normalized
            ):
                raise LocalVideoAdapterError("local video graph link points to a missing node")
    role_names = {slot.role for slot in media_slots}
    if not set(role_names).issubset(set(spec.supported_roles)):
        raise LocalVideoAdapterError("local video graph contains an unsupported media binding role")
    return normalized


def build_local_graph_result(
    plan: Any,
    adapter_id: LocalVideoAdapterId | str | None = None,
    *,
    model_resolver: Callable[[str], str] | Mapping[str, str] | None = None,
    lora_resolver: Callable[[str], str] | Mapping[str, str] | None = None,
    runtime_evidence: Mapping[str, Any] | None = None,
) -> LocalVideoGraphBuild:
    normalized = normalize_local_video_plan(plan, adapter_id=adapter_id)
    spec = get_local_video_adapter_spec(normalized.adapter_id)
    bindings = _binding_map(normalized)
    missing_roles = [role.value for role in spec.required_roles if role not in bindings]
    graph, slots = _build_graph_raw(normalized, model_resolver=model_resolver, lora_resolver=lora_resolver)
    graph = validate_local_video_graph(normalized.adapter_id, graph, media_slots=slots)
    graph_hash = hashlib.sha256(canonical_json(graph).encode("utf-8")).hexdigest()
    runtime_gate = bool(
        runtime_evidence
        and str(runtime_evidence.get("status", "")).upper() == "PASS"
        and str(runtime_evidence.get("compiled_graph_hash", "")) == graph_hash
    )
    reasons = ["source graph settings are contract evidence only; quality is unverified", "runtime acceptance receipt is required"]
    if missing_roles:
        reasons.insert(0, "missing required media roles: " + ",".join(missing_roles))
    if runtime_evidence is not None and not runtime_gate:
        reasons.append("runtime evidence does not match the exact graph hash")
    binding_gate = not missing_roles
    verification = "verified" if binding_gate and runtime_gate else "unverified"
    readiness = LocalVideoReadiness(
        adapter_id=normalized.adapter_id,
        source_contract=True,
        graph_gate=True,
        binding_gate=binding_gate,
        runtime_gate=runtime_gate,
        verification=verification,
        reasons=tuple(reasons),
    )
    return LocalVideoGraphBuild(normalized.adapter_id, graph, slots, graph_hash, readiness)


def build_local_graph(
    plan: Any,
    adapter_id: LocalVideoAdapterId | str | None = None,
    *,
    model_resolver: Callable[[str], str] | Mapping[str, str] | None = None,
    lora_resolver: Callable[[str], str] | Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build only the API graph for runner seams that do not need evidence."""

    return build_local_graph_result(plan, adapter_id, model_resolver=model_resolver, lora_resolver=lora_resolver).graph


build_local_video_graph = build_local_graph
build_adapter_graph = build_local_graph_result


def local_video_readiness(
    adapter_id: LocalVideoAdapterId | str,
    *,
    graph: Mapping[str, Any] | None = None,
    media_roles: Sequence[LocalVideoBindingRole | str] = (),
    runtime_evidence: Mapping[str, Any] | None = None,
) -> LocalVideoReadiness:
    adapter = _adapter_id(adapter_id)
    spec = get_local_video_adapter_spec(adapter)
    graph_gate = False
    reasons: list[str] = []
    if graph is None:
        reasons.append("graph has not been built")
    else:
        try:
            validate_local_video_graph(adapter, graph)
            graph_gate = True
        except LocalVideoAdapterError as exc:
            reasons.append(str(exc))
    role_set = {LocalVideoBindingRole(str(role)) for role in media_roles}
    missing = [role.value for role in spec.required_roles if role not in role_set]
    binding_gate = not missing
    if missing:
        reasons.append("missing required media roles: " + ",".join(missing))
    runtime_gate = bool(runtime_evidence and str(runtime_evidence.get("status", "")).upper() == "PASS")
    if not runtime_gate:
        reasons.append("runtime acceptance receipt is required")
    verification = "verified" if graph_gate and binding_gate and runtime_gate else "unverified"
    return LocalVideoReadiness(adapter, True, graph_gate, binding_gate, runtime_gate, verification, tuple(reasons))


class ScopedAssetResolver(Protocol):
    async def resolve(self, scope: Any, binding: LocalVideoAssetBinding) -> Any: ...


class LocalMediaUploader(Protocol):
    async def upload(self, payload: bytes, *, file_name: str, mime_type: str, checksum: str) -> Any: ...


@dataclass(frozen=True)
class BoundLocalMedia:
    adapter_id: LocalVideoAdapterId
    graph: dict[str, Any]
    graph_hash: str
    uploads: tuple[dict[str, Any], ...]
    dimensions: tuple[dict[str, Any], ...]
    readiness: LocalVideoReadiness


@dataclass(frozen=True)
class BoundLocalVideoExecutionGraph:
    """Registry graph after explicit execution-time media/scalar binding."""

    adapter_id: LocalVideoAdapterId
    graph: dict[str, Any]
    template_graph_hash: str
    source_template_hash: str | None
    execution_graph_hash: str
    uploads: tuple[dict[str, Any], ...]
    dimensions: tuple[dict[str, Any], ...]
    evidence: Mapping[str, Any]
    readiness: LocalVideoReadiness


def _scope_value(scope: Any, key: str) -> Any:
    if isinstance(scope, Mapping):
        return scope.get(key)
    return getattr(scope, key, None)


def _resolved_value(value: Any, key: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(key, default)
    return getattr(value, key, default)


async def _resolve_asset(resolver: Any, scope: Any, binding: LocalVideoAssetBinding) -> Any:
    fn = resolver.resolve if hasattr(resolver, "resolve") else resolver
    result = fn(scope, binding)
    return await result if inspect.isawaitable(result) else result


async def _upload_media(
    uploader: Any,
    payload: bytes,
    *,
    file_name: str,
    mime_type: str,
    checksum: str,
) -> Any:
    fn = uploader.upload if hasattr(uploader, "upload") else uploader
    signature = None
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        pass
    if signature is not None:
        names = tuple(signature.parameters)
        if names and names[0] in {"scope", "current_scope"}:
            raise LocalVideoAdapterError("media uploader must not receive an unscoped raw path")
    result = fn(payload, file_name=file_name, mime_type=mime_type, checksum=checksum)
    return await result if inspect.isawaitable(result) else result


def _mime_extension(media_type: str, mime_type: str | None) -> str:
    if media_type == "image":
        return ".png"
    if media_type == "video":
        return ".mp4"
    if mime_type == "audio/wav":
        return ".wav"
    return ".audio"


def _staged_media_filename(
    adapter_id: LocalVideoAdapterId,
    role: LocalVideoBindingRole,
    checksum: str,
    extension: str,
) -> str:
    """Return a deterministic, checksum-isolated Comfy upload basename.

    Comfy's upload endpoint may replace an existing file when two requests
    use the same basename.  The bounded checksum suffix makes identical bytes
    reusable while ensuring different source bytes cannot collide across runs.
    Only server-owned adapter/role tokens and a validated checksum enter the
    basename; asset IDs and paths never do.
    """

    if not _CHECKSUM.fullmatch(checksum):
        raise LocalVideoAdapterError("staged media checksum is invalid")
    if not isinstance(extension, str) or not re.fullmatch(r"\.[A-Za-z0-9]{1,12}", extension):
        raise LocalVideoAdapterError("staged media extension is invalid")
    stem = f"studio_{adapter_id.value.replace('wad_local_', '')}_{role.value}_{checksum[:24]}"
    # Keep the full basename within the uploader's existing 160-character
    # allowlist while preserving the extension and checksum suffix.
    max_stem = 160 - len(extension)
    if len(stem) > max_stem:
        stem = stem[:max_stem]
    filename = stem + extension
    if not _UPLOAD_NAME.fullmatch(filename):
        raise LocalVideoAdapterError("staged media filename is invalid")
    return filename


def _media_dimensions_or_duration(resolved: Any, *, media_type: str, mime_type: str) -> dict[str, Any]:
    """Validate media metadata without requiring image dimensions for audio."""

    if media_type in {"image", "video"}:
        width = _resolved_value(resolved, "width")
        height = _resolved_value(resolved, "height")
        if width is None or height is None or isinstance(width, bool) or isinstance(height, bool) or int(width) <= 0 or int(height) <= 0:
            raise LocalVideoAdapterError("scoped media dimensions are required")
        return {"width": int(width), "height": int(height)}
    if not mime_type.casefold().startswith("audio/"):
        raise LocalVideoAdapterError("audio binding requires an audio MIME type")
    duration = _resolved_value(resolved, "duration_ms", _resolved_value(resolved, "durationMs"))
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(float(duration)) or float(duration) <= 0:
        raise LocalVideoAdapterError("audio binding duration metadata is required")
    return {"duration_ms": round(float(duration)), "mime_type": mime_type}


async def bind_local_media(
    scope: Any,
    plan: Any,
    *,
    asset_resolver: ScopedAssetResolver | Callable[[Any, LocalVideoAssetBinding], Any],
    uploader: LocalMediaUploader | Callable[..., Any],
    adapter_id: LocalVideoAdapterId | str | None = None,
    model_resolver: Callable[[str], str] | Mapping[str, str] | None = None,
    lora_resolver: Callable[[str], str] | Mapping[str, str] | None = None,
) -> BoundLocalMedia:
    """Resolve scoped assets and replace graph media placeholders atomically.

    The resolver is responsible for reading the server-owned CAS.  It must
    return scope identity, bytes, checksum, MIME type, and dimensions; paths or
    browser-supplied filenames are rejected before upload.
    """

    normalized = normalize_local_video_plan(plan, adapter_id=adapter_id)
    build = build_local_graph_result(normalized, model_resolver=model_resolver, lora_resolver=lora_resolver)
    scope_workspace = _scope_value(scope, "workspace_id")
    scope_project = _scope_value(scope, "project_id")
    if not isinstance(scope_workspace, str) or not isinstance(scope_project, str):
        raise LocalVideoAdapterError("local video media binding requires workspace and project scope")
    binding_map = _binding_map(normalized)
    expected_slots = {slot.role: slot for slot in build.media_slots}
    graph = build.copy_graph()
    upload_rows: list[dict[str, Any]] = []
    dimension_rows: list[dict[str, Any]] = []
    for role, binding in binding_map.items():
        slot = expected_slots.get(role)
        if slot is None:
            raise LocalVideoAdapterError("asset binding role is not supported by the selected adapter")
        resolved = await _resolve_asset(asset_resolver, scope, binding)
        if resolved is None:
            raise LocalVideoAdapterError("scoped asset could not be resolved")
        resolved_workspace = _resolved_value(resolved, "workspace_id")
        resolved_project = _resolved_value(resolved, "project_id")
        if (resolved_workspace, resolved_project) != (scope_workspace, scope_project):
            raise LocalVideoAdapterError("scoped asset belongs to another project")
        checksum = str(_resolved_value(resolved, "checksum", _resolved_value(resolved, "source_checksum", "")))
        if checksum != binding.source_checksum or not _CHECKSUM.fullmatch(checksum):
            raise LocalVideoAdapterError("scoped asset checksum does not match the plan")
        media_type = str(_resolved_value(resolved, "media_type", ""))
        if media_type != slot.media_type:
            raise LocalVideoAdapterError("scoped asset media type does not match the graph slot")
        state = str(_resolved_value(resolved, "state", "ready"))
        if state != "ready":
            raise LocalVideoAdapterError("scoped asset is not ready")
        payload = _resolved_value(resolved, "bytes", _resolved_value(resolved, "data"))
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            raise LocalVideoAdapterError("scoped asset bytes are required for local upload")
        expected = hashlib.sha256(bytes(payload)).hexdigest()
        if expected != checksum:
            raise LocalVideoAdapterError("scoped asset payload checksum is stale")
        mime_type = str(_resolved_value(resolved, "mime_type", "application/octet-stream"))
        media_metadata = _media_dimensions_or_duration(resolved, media_type=media_type, mime_type=mime_type)
        file_name = _staged_media_filename(
            normalized.adapter_id,
            role,
            checksum,
            _mime_extension(slot.media_type, mime_type),
        )
        upload_result = await _upload_media(
            uploader,
            bytes(payload),
            file_name=file_name,
            mime_type=mime_type,
            checksum=checksum,
        )
        uploaded_name = str(_resolved_value(upload_result, "filename", _resolved_value(upload_result, "name", file_name)))
        if not _UPLOAD_NAME.fullmatch(uploaded_name):
            raise LocalVideoAdapterError("uploader returned an unsafe filename")
        graph[slot.node_id]["inputs"][slot.input_name] = uploaded_name
        upload_rows.append(
            {
                "role": role.value,
                "source_type": binding.source_type,
                "source_id": binding.source_id,
                "checksum": checksum,
                "filename": uploaded_name,
                "media_type": media_type,
            }
        )
        dimension_rows.append({"role": role.value, **media_metadata})
    validate_local_video_graph(normalized.adapter_id, graph, media_slots=build.media_slots)
    graph_hash = hashlib.sha256(canonical_json(graph).encode("utf-8")).hexdigest()
    readiness = LocalVideoReadiness(
        normalized.adapter_id,
        source_contract=True,
        graph_gate=True,
        binding_gate=True,
        runtime_gate=False,
        verification="unverified",
        reasons=("source graph settings are contract evidence only; quality is unverified", "runtime acceptance receipt is required"),
    )
    return BoundLocalMedia(
        adapter_id=normalized.adapter_id,
        graph=graph,
        graph_hash=graph_hash,
        uploads=tuple(upload_rows),
        dimensions=tuple(dimension_rows),
        readiness=readiness,
    )


def _request_value(request: Any, key: str) -> Any:
    if isinstance(request, Mapping):
        value = request.get(key)
        if value is not None:
            return value
        named = request.get("named_inputs")
        if isinstance(named, Mapping) and key in named:
            return named[key]
        media = request.get("media_settings")
        if isinstance(media, Mapping) and key in media:
            return media[key]
        canvas = request.get("canvas")
        if isinstance(canvas, Mapping) and key in canvas:
            return canvas[key]
        return None
    value = getattr(request, key, None)
    if value is not None:
        return value
    media = getattr(request, "media_settings", None)
    if isinstance(media, BaseModel):
        media = media.model_dump(mode="json")
    if isinstance(media, Mapping):
        return media.get(key)
    return None


def _sampling_cfg_descriptor(value: Any) -> dict[str, Any]:
    """Validate and sanitize the server-owned Truevision CFG declaration."""

    if not isinstance(value, Mapping):
        raise LocalVideoAdapterError("Truevision sampling cfg declaration is invalid")
    raw_default = value.get("default")
    raw_values = value.get("values")
    if isinstance(raw_default, bool) or not isinstance(raw_default, (int, float)) or not math.isfinite(float(raw_default)):
        raise LocalVideoAdapterError("Truevision sampling cfg default is invalid")
    if not isinstance(raw_values, Sequence) or isinstance(raw_values, (str, bytes, bytearray)) or not raw_values:
        raise LocalVideoAdapterError("Truevision sampling cfg values are invalid")
    values: list[float] = []
    for raw_value in raw_values:
        if isinstance(raw_value, bool) or not isinstance(raw_value, (int, float)) or not math.isfinite(float(raw_value)):
            raise LocalVideoAdapterError("Truevision sampling cfg values are invalid")
        numeric = float(raw_value)
        if numeric not in values:
            values.append(numeric)
    expected = tuple(sorted(float(item) for item in TRUEVISION_CFG_VALUES))
    if tuple(sorted(values)) != expected or float(raw_default) != float(TRUEVISION_BASELINE_CFG):
        raise LocalVideoAdapterError("Truevision sampling cfg declaration must allow exactly 1 and 8 with default 8")

    def json_number(item: float) -> int | float:
        return int(item) if item.is_integer() else item

    return {
        "default": json_number(float(raw_default)),
        "values": [json_number(item) for item in values],
    }


def project_local_sampling_controls(
    runtime_bindings: Mapping[str, Any] | None,
    *,
    adapter_id: LocalVideoAdapterId | str | None = None,
) -> dict[str, dict[str, Any]]:
    """Expose only the safe sampling-control DTO for a verified local row."""

    if not isinstance(runtime_bindings, Mapping):
        return {}
    try:
        adapter = _adapter_id(adapter_id) if adapter_id is not None else _runtime_adapter_id(runtime_bindings)
    except LocalVideoAdapterError:
        return {}
    raw_controls = runtime_bindings.get("sampling_controls")
    if raw_controls is None:
        return {}
    if adapter is not LocalVideoAdapterId.WAN_TRUEVISION_I2V and (
        (isinstance(raw_controls, Mapping) and not raw_controls)
        or (isinstance(raw_controls, Sequence) and not isinstance(raw_controls, (str, bytes, bytearray)) and not raw_controls)
    ):
        # Rolling-deploy rows may carry an explicit empty declaration before
        # the optional Truevision control is provisioned.  For other local
        # adapters this is equivalent to omitting the field entirely.
        return {}
    if adapter is not LocalVideoAdapterId.WAN_TRUEVISION_I2V:
        raise LocalVideoAdapterError("sampling controls require the Truevision adapter")
    if not isinstance(raw_controls, Mapping) or "cfg" not in raw_controls:
        raise LocalVideoAdapterError("Truevision sampling cfg declaration is missing")
    return {"cfg": _sampling_cfg_descriptor(raw_controls["cfg"])}


def validate_local_sampling_control(
    adapter_id: LocalVideoAdapterId | str,
    name: str,
    value: Any,
    controls: Mapping[str, Any] | None,
) -> float:
    """Validate one public sampling named parameter against its DTO."""

    adapter = _adapter_id(adapter_id)
    if name != "cfg":
        raise LocalVideoAdapterError("unsupported local sampling control")
    if adapter is not LocalVideoAdapterId.WAN_TRUEVISION_I2V:
        raise LocalVideoAdapterError("cfg requires the Truevision adapter")
    if not isinstance(controls, Mapping) or "cfg" not in controls:
        raise LocalVideoAdapterError("cfg is unavailable for this local workflow version")
    descriptor = _sampling_cfg_descriptor(controls["cfg"])
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise LocalVideoAdapterError("local video cfg must be a finite number")
    numeric = float(value)
    allowed = {float(item) for item in descriptor["values"]}
    if numeric not in allowed:
        raise LocalVideoAdapterError("local video cfg is outside the declared values")
    return numeric


def _runtime_target_list(value: Any, field: str) -> tuple[dict[str, str], ...]:
    if value is None:
        return ()
    if isinstance(value, Mapping):
        value = (value,)
    if not isinstance(value, (list, tuple)):
        raise LocalVideoAdapterError(f"runtime binding {field} must be an array")
    targets: list[dict[str, str]] = []
    for raw in value:
        if not isinstance(raw, Mapping):
            raise LocalVideoAdapterError(f"runtime binding {field} contains an invalid target")
        node_id = raw.get("node_id")
        input_name = raw.get("input_name", raw.get("input"))
        if not isinstance(node_id, str) or not isinstance(input_name, str):
            raise LocalVideoAdapterError(f"runtime binding {field} target is incomplete")
        targets.append({"node_id": node_id, "input_name": input_name})
    return tuple(targets)


def _validate_truevision_cfg_targets(graph: Mapping[str, Any], raw_targets: Any) -> tuple[dict[str, str], ...]:
    targets = _runtime_target_list(raw_targets, "named_inputs.cfg")
    expected = {("tv_high_sampler", "cfg"), ("tv_low_sampler", "cfg")}
    actual = {(item["node_id"], item["input_name"]) for item in targets}
    if actual != expected or len(targets) != len(expected):
        raise LocalVideoAdapterError("Truevision cfg binding must target both KSamplerAdvanced nodes")
    for target in targets:
        node = graph.get(target["node_id"])
        if not isinstance(node, Mapping) or node.get("class_type") != "KSamplerAdvanced" or not isinstance(node.get("inputs"), Mapping) or target["input_name"] not in node["inputs"]:
            raise LocalVideoAdapterError("Truevision cfg binding target is not a KSamplerAdvanced cfg input")
    return targets


def _set_runtime_target(graph: dict[str, Any], target: Mapping[str, str], value: Any) -> None:
    node_id = target["node_id"]
    input_name = target["input_name"]
    node = graph.get(node_id)
    if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
        raise LocalVideoAdapterError("runtime binding points outside the compiled graph")
    if input_name not in node["inputs"]:
        raise LocalVideoAdapterError("runtime binding input is not present in the compiled graph")
    node["inputs"][input_name] = value


def _runtime_enum_inputs(
    graph: Mapping[str, Any],
    runtime_bindings: Mapping[str, Any],
    field: str,
) -> None:
    raw_items = runtime_bindings.get(field, ())
    if isinstance(raw_items, Mapping):
        raw_items = tuple(raw_items.values())
    if not isinstance(raw_items, (list, tuple)):
        raise LocalVideoAdapterError(f"runtime binding {field} must be an array")
    for item in raw_items:
        if not isinstance(item, Mapping):
            raise LocalVideoAdapterError(f"runtime binding {field} contains an invalid item")
        node_id = item.get("node_id")
        input_name = item.get("input_name", item.get("input"))
        allowed = item.get("allowed_values", item.get("enum"))
        if not isinstance(node_id, str) or not isinstance(input_name, str) or not isinstance(allowed, (list, tuple)):
            raise LocalVideoAdapterError(f"runtime binding {field} item is incomplete")
        node = graph.get(node_id)
        if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping) or input_name not in node["inputs"]:
            raise LocalVideoAdapterError(f"runtime binding {field} input is not present in the compiled graph")
        value = node["inputs"][input_name]
        if not isinstance(value, str) or _MODEL_PLACEHOLDER.fullmatch(value) or value not in {str(item) for item in allowed}:
            raise LocalVideoAdapterError(f"runtime binding {field} contains a stale or unknown enum value")


def _runtime_enum_field(runtime_bindings: Mapping[str, Any], *names: str) -> Any:
    """Read one immutable enum declaration with rolling-deploy aliases."""

    for name in names:
        if name in runtime_bindings:
            return runtime_bindings[name]
    return ()


def _reject_unresolved_model_inputs(graph: Mapping[str, Any]) -> None:
    for node_id, raw_node in graph.items():
        if not isinstance(raw_node, Mapping) or not isinstance(raw_node.get("inputs"), Mapping):
            continue
        for input_name, value in raw_node["inputs"].items():
            if isinstance(value, str) and _MODEL_PLACEHOLDER.fullmatch(value) and _MODEL_INPUT.search(str(input_name)):
                raise LocalVideoAdapterError(f"compiled graph contains an unresolved model selector: {node_id}.{input_name}")


def _runtime_media_slots(runtime_bindings: Mapping[str, Any]) -> dict[LocalVideoBindingRole, LocalVideoMediaSlot]:
    raw_slots = runtime_bindings.get("media_slots")
    if not isinstance(raw_slots, Mapping) or not raw_slots:
        raise LocalVideoAdapterError("runtime bindings must declare media_slots")
    slots: dict[LocalVideoBindingRole, LocalVideoMediaSlot] = {}
    for raw_role, raw_slot in raw_slots.items():
        try:
            role = LocalVideoBindingRole(str(raw_role))
        except ValueError as exc:
            raise LocalVideoAdapterError("runtime bindings contain an unsupported media role") from exc
        if not isinstance(raw_slot, Mapping):
            raise LocalVideoAdapterError("runtime media slot is invalid")
        node_id = raw_slot.get("node_id")
        input_name = raw_slot.get("input_name", raw_slot.get("input"))
        media_type = raw_slot.get("media_type")
        if not isinstance(node_id, str) or not isinstance(input_name, str) or media_type not in {"image", "video", "audio"}:
            raise LocalVideoAdapterError("runtime media slot is incomplete")
        slots[role] = LocalVideoMediaSlot(role, node_id, input_name, str(media_type), bool(raw_slot.get("required", False)))
    return slots


def _validate_runtime_frame_proof(plan: LocalVideoPlanInput, runtime_bindings: Mapping[str, Any]) -> None:
    """Check adapter-published frame constraints before graph mutation."""

    proof = runtime_bindings.get("frame_proof", runtime_bindings.get("frame_count_proof"))
    if proof is None:
        return
    if not isinstance(proof, Mapping):
        raise LocalVideoAdapterError("runtime frame proof is invalid")
    length = plan.length
    for key, predicate in (
        ("min", lambda value: length >= value),
        ("minimum", lambda value: length >= value),
        ("max", lambda value: length <= value),
        ("maximum", lambda value: length <= value),
    ):
        raw = proof.get(key)
        if raw is None:
            continue
        if isinstance(raw, bool) or not isinstance(raw, int) or not predicate(raw):
            raise LocalVideoAdapterError("local video frame count does not match adapter proof")
    multiple = proof.get("multiple", proof.get("modulo"))
    remainder = proof.get("remainder", 0)
    if multiple is not None and (
        isinstance(multiple, bool)
        or not isinstance(multiple, int)
        or multiple <= 0
        or isinstance(remainder, bool)
        or not isinstance(remainder, int)
        or (length - remainder) % multiple != 0
    ):
        raise LocalVideoAdapterError("local video frame count does not match adapter proof")


def _runtime_lora_anchor_map(runtime_bindings: Mapping[str, Any]) -> dict[LocalVideoLoraStage, tuple[dict[str, Any], ...]]:
    raw = runtime_bindings.get("runtime_lora_anchor", runtime_bindings.get("runtime_lora_anchors"))
    if not isinstance(raw, Mapping):
        return {}
    anchors: dict[LocalVideoLoraStage, tuple[dict[str, Any], ...]] = {}
    for raw_stage, raw_targets in raw.items():
        try:
            stage = LocalVideoLoraStage(str(raw_stage))
        except ValueError:
            continue
        if isinstance(raw_targets, Mapping):
            raw_targets = (raw_targets,)
        if not isinstance(raw_targets, Sequence) or isinstance(raw_targets, (str, bytes, bytearray)):
            raise LocalVideoAdapterError("runtime_lora_anchor targets are invalid")
        normalized: list[dict[str, Any]] = []
        for target in raw_targets:
            if isinstance(target, Mapping) and isinstance(target.get("consumer"), Mapping):
                target = {**dict(target), **dict(target["consumer"])}
            if not isinstance(target, Mapping) or not isinstance(target.get("node_id"), str) or not isinstance(target.get("input_name", target.get("input")), str):
                raise LocalVideoAdapterError("runtime_lora_anchor target is incomplete")
            normalized.append(dict(target))
        anchors[stage] = tuple(normalized)
    return anchors


def _runtime_lora_value_map(runtime_bindings: Mapping[str, Any]) -> dict[str, str]:
    values: dict[str, str] = {}
    for raw_entry in _runtime_lora_entries(runtime_bindings):
        value, entry = _entry_values(raw_entry)
        if isinstance(value, Mapping):
            entry = {**entry, **value}
            value = value.get("adapter_id", value.get("id", value.get("value")))
        if not isinstance(value, str):
            continue
        adapter_id = entry.get("adapter_id", entry.get("id"))
        if isinstance(adapter_id, str) and re.fullmatch(r"^wad_[A-Za-z0-9_-]{8,160}$", adapter_id):
            values[adapter_id] = value
        elif re.fullmatch(r"^wad_[A-Za-z0-9_-]{8,160}$", value):
            values[value] = value
        else:
            try:
                from .comfy import comfy_lora_adapter_id

                values[comfy_lora_adapter_id(value)] = value
            except (ImportError, TypeError, ValueError):
                continue
    return values


def inject_local_loras_into_graph(
    compiled_graph: Mapping[str, Any],
    local_loras: Sequence[LocalVideoLoraSelection] | Sequence[Mapping[str, Any]] | None,
    *,
    runtime_bindings: Mapping[str, Any],
) -> dict[str, Any]:
    """Purely inject typed local LoRAs into a copied immutable graph.

    ``runtime_lora_anchor`` is the only declaration that may be mutated.  A
    missing anchor or live enum value fails closed; the input graph is never
    changed in place.
    """

    if not isinstance(compiled_graph, Mapping):
        raise LocalVideoAdapterError("compiled graph must be an API graph object")
    graph = copy.deepcopy(dict(compiled_graph))
    if local_loras in (None, (), []):
        return graph
    adapter_id = _runtime_adapter_id(runtime_bindings)
    typed = validate_wan_local_lora_selections(adapter_id, local_loras, runtime_bindings)
    anchors = _runtime_lora_anchor_map(runtime_bindings)
    value_map = _runtime_lora_value_map(runtime_bindings)
    if not anchors:
        raise LocalVideoAdapterError("runtime_lora_anchor declarations are required for local LoRA selections")
    for selection in typed:
        stage_targets = anchors.get(selection.stage, ())
        if not stage_targets:
            raise LocalVideoAdapterError(f"runtime_lora_anchor is missing for {selection.stage.value}")
        resolved_value = value_map.get(selection.adapter_id, selection.adapter_id)
        for target in stage_targets:
            node_id = target["node_id"]
            input_name = target.get("input_name", target.get("input"))
            node = graph.get(node_id)
            if not isinstance(node, Mapping) or not isinstance(node.get("inputs"), Mapping):
                raise LocalVideoAdapterError("runtime_lora_anchor points outside the compiled graph")
            class_type = str(node.get("class_type"))
            if class_type == "LoraLoaderModelOnly" and input_name in {"lora_name", "lora", "adapter"}:
                _set_runtime_target(graph, {"node_id": node_id, "input_name": str(input_name)}, resolved_value)
                strength_input = target.get("strength_input_name", "strength_model")
                if isinstance(strength_input, str) and strength_input in node["inputs"]:
                    _set_runtime_target(graph, {"node_id": node_id, "input_name": strength_input}, selection.strength)
                continue
            # A baseline registry graph may intentionally omit LoraLoader nodes.
            # An explicit model-consumer anchor permits a deterministic loader
            # insertion on the copied graph while preserving the consumer's
            # original model link.
            if input_name not in {"model", "unet"}:
                raise LocalVideoAdapterError("runtime_lora_anchor has no supported LoRA input")
            original_model = node["inputs"].get(input_name)
            if not (isinstance(original_model, list) and len(original_model) == 2 and isinstance(original_model[0], str) and isinstance(original_model[1], int)):
                raise LocalVideoAdapterError("runtime_lora_anchor model consumer is not linked")
            loader_id = str(target.get("loader_node_id") or f"studio_local_lora_{selection.stage.value}")
            if loader_id in graph:
                existing_loader = graph[loader_id]
                if not isinstance(existing_loader, Mapping) or str(existing_loader.get("class_type")) != "LoraLoaderModelOnly":
                    raise LocalVideoAdapterError("runtime_lora_anchor loader node collides with a non-LoRA node")
            else:
                graph[loader_id] = {
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {
                        "model": original_model,
                        "lora_name": resolved_value,
                        "strength_model": selection.strength,
                    },
                }
            node["inputs"][input_name] = [loader_id, 0]
    return graph


async def bind_local_video_execution_graph(
    compiled_graph: Mapping[str, Any],
    request_json: Any,
    *,
    scope: Any,
    runtime_bindings: Mapping[str, Any],
    resolve_asset_bytes: ScopedAssetResolver | Callable[[Any, LocalVideoAssetBinding], Any],
    adapter: LocalVideoAdapterId | str | Any,
    upload_media: LocalMediaUploader | Callable[..., Any] | None = None,
) -> BoundLocalVideoExecutionGraph:
    """Bind execution inputs onto an immutable registry graph copy.

    This function never calls a graph builder.  The registry's compiled graph
    is the execution source of truth; only runtime_bindings-declared media and
    semantic scalar inputs may change.  Model/LoRA selectors are checked
    against the live enum snapshot in runtime_bindings and unresolved
    placeholders are rejected.
    """

    binding_adapter = runtime_bindings.get("video_adapter_id", runtime_bindings.get("adapter_id"))
    adapter_value = getattr(adapter, "adapter_id", None)
    if adapter_value is None and isinstance(adapter, (str, LocalVideoAdapterId)):
        adapter_value = adapter
    if adapter_value is None:
        adapter_value = binding_adapter
    adapter_id = _adapter_id(str(adapter_value))
    if str(binding_adapter or "") != adapter_id.value:
        raise LocalVideoAdapterError("runtime adapter identity does not match the compiled graph")
    if not isinstance(compiled_graph, Mapping):
        raise LocalVideoAdapterError("compiled graph must be an API graph object")
    graph = copy.deepcopy(dict(compiled_graph))
    original_template_hash = graph_hash(graph)
    expected_template_hash = runtime_bindings.get("compiled_graph_hash", runtime_bindings.get("template_graph_hash"))
    if expected_template_hash is not None and str(expected_template_hash) != original_template_hash:
        raise LocalVideoAdapterError("compiled graph hash does not match runtime binding evidence")
    source_template_hash = runtime_bindings.get("source_template_hash")
    if source_template_hash is not None and (not isinstance(source_template_hash, str) or not _CHECKSUM.fullmatch(source_template_hash)):
        raise LocalVideoAdapterError("source template hash is invalid")
    validate_local_video_graph(adapter_id, graph)
    _reject_unresolved_model_inputs(graph)
    # ``model_enums``/``lora_enums`` are the canonical compiled-graph names;
    # ``*_inputs`` remains accepted for already provisioned local rows.
    enum_bindings = dict(runtime_bindings)
    enum_bindings["model_inputs"] = _runtime_enum_field(runtime_bindings, "model_enums", "model_inputs", "models")
    enum_bindings["lora_inputs"] = _runtime_enum_field(runtime_bindings, "lora_enums", "lora_inputs", "loras")
    _runtime_enum_inputs(graph, enum_bindings, "model_inputs")
    _runtime_enum_inputs(graph, enum_bindings, "lora_inputs")

    plan = normalize_local_video_plan(request_json, adapter_id=adapter_id)
    spec = get_local_video_adapter_spec(adapter_id)
    _validate_runtime_frame_proof(plan, runtime_bindings)
    graph = inject_local_loras_into_graph(graph, plan.local_loras, runtime_bindings=runtime_bindings)
    # Re-run enum and placeholder checks after the typed LoRA injection.  The
    # registry graph remains the source of truth, and only declared anchors
    # could have changed.
    _runtime_enum_inputs(graph, enum_bindings, "lora_inputs")
    binding_map = _binding_map(plan)
    for required_role in spec.required_roles:
        if required_role not in binding_map:
            raise LocalVideoAdapterError(f"required media role is missing: {required_role.value}")
    media_slots = _runtime_media_slots(runtime_bindings)
    for role in binding_map:
        if role not in media_slots:
            raise LocalVideoAdapterError(f"runtime media slot is missing: {role.value}")

    named_inputs = runtime_bindings.get("named_inputs")
    scalar_inputs = runtime_bindings.get("scalar_inputs")
    if named_inputs is None:
        named_inputs = scalar_inputs if scalar_inputs is not None else {}
    elif scalar_inputs is not None:
        if not isinstance(named_inputs, Mapping) or not isinstance(scalar_inputs, Mapping):
            raise LocalVideoAdapterError("runtime named_inputs must be an object")
        # A provisioned row may carry both during a rolling deploy.  The
        # canonical named-input declaration wins on duplicate names.
        named_inputs = {**dict(scalar_inputs), **dict(named_inputs)}
    if not isinstance(named_inputs, Mapping):
        raise LocalVideoAdapterError("runtime named_inputs must be an object")
    sampling_controls = project_local_sampling_controls(runtime_bindings, adapter_id=adapter_id)
    cfg_declared = "cfg" in named_inputs
    if cfg_declared:
        if not sampling_controls:
            raise LocalVideoAdapterError("cfg is unavailable for this local workflow version")
        _validate_truevision_cfg_targets(graph, named_inputs["cfg"])
    elif sampling_controls:
        raise LocalVideoAdapterError("Truevision sampling cfg declaration has no runtime target")
    requested_cfg = _request_value(request_json, "cfg")
    if requested_cfg is not None and not cfg_declared:
        raise LocalVideoAdapterError("cfg is not declared by the selected local workflow version")
    if _request_value(request_json, "steps") is not None:
        raise LocalVideoAdapterError("steps is fixed by the selected local workflow version")
    allowed_named_names = {
        "prompt", "negative_prompt", "seed", "length", "fps", "width", "height",
        "duration_ms", "strength", "denoise", "audio", "first_frame", "last_frame",
        "reference_video", "reference_audio",
    }
    if cfg_declared:
        allowed_named_names.add("cfg")
    for name, raw_targets in named_inputs.items():
        if name not in allowed_named_names:
            raise LocalVideoAdapterError("runtime named binding is outside the generic VideoPlan contract")
        value = _request_value(request_json, name)
        if value is None:
            continue
        if name == "cfg":
            value = validate_local_sampling_control(adapter_id, name, value, sampling_controls)
            _validate_truevision_cfg_targets(graph, raw_targets)
        for target in _runtime_target_list(raw_targets, f"named_inputs.{name}"):
            _set_runtime_target(graph, target, value)

    scope_workspace = _scope_value(scope, "workspace_id")
    scope_project = _scope_value(scope, "project_id")
    if not isinstance(scope_workspace, str) or not isinstance(scope_project, str):
        raise LocalVideoAdapterError("local video execution binding requires workspace and project scope")
    uploader = upload_media or adapter
    if isinstance(uploader, (str, LocalVideoAdapterId)) or uploader is None:
        raise LocalVideoAdapterError("execution binding requires a media uploader")
    uploads: list[dict[str, Any]] = []
    dimensions: list[dict[str, Any]] = []
    for role, binding in binding_map.items():
        slot = media_slots[role]
        resolved = await _resolve_asset(resolve_asset_bytes, scope, binding)
        if resolved is None:
            raise LocalVideoAdapterError("scoped asset could not be resolved")
        if (_resolved_value(resolved, "workspace_id"), _resolved_value(resolved, "project_id")) != (scope_workspace, scope_project):
            raise LocalVideoAdapterError("scoped asset belongs to another project")
        checksum = str(_resolved_value(resolved, "checksum", _resolved_value(resolved, "source_checksum", "")))
        if checksum != binding.source_checksum or not _CHECKSUM.fullmatch(checksum):
            raise LocalVideoAdapterError("scoped asset checksum does not match the request")
        media_type = str(_resolved_value(resolved, "media_type", ""))
        if media_type != slot.media_type:
            raise LocalVideoAdapterError("scoped asset media type does not match the runtime slot")
        if str(_resolved_value(resolved, "state", "ready")) != "ready":
            raise LocalVideoAdapterError("scoped asset is not ready")
        payload = _resolved_value(resolved, "bytes", _resolved_value(resolved, "data"))
        if not isinstance(payload, (bytes, bytearray)) or hashlib.sha256(bytes(payload)).hexdigest() != checksum:
            raise LocalVideoAdapterError("scoped asset payload checksum is stale")
        mime_type = str(_resolved_value(resolved, "mime_type", "application/octet-stream"))
        media_metadata = _media_dimensions_or_duration(resolved, media_type=media_type, mime_type=mime_type)
        file_name = _staged_media_filename(
            adapter_id,
            role,
            checksum,
            _mime_extension(slot.media_type, mime_type),
        )
        uploaded = await _upload_media(uploader, bytes(payload), file_name=file_name, mime_type=mime_type, checksum=checksum)
        uploaded_name = str(_resolved_value(uploaded, "filename", _resolved_value(uploaded, "name", file_name)))
        if not _UPLOAD_NAME.fullmatch(uploaded_name):
            raise LocalVideoAdapterError("uploader returned an unsafe filename")
        _set_runtime_target(graph, {"node_id": slot.node_id, "input_name": slot.input_name}, uploaded_name)
        uploads.append({"role": role.value, "source_id": binding.source_id, "checksum": checksum, "filename": uploaded_name, "media_type": media_type})
        dimensions.append({"role": role.value, **media_metadata})
    validate_local_video_graph(adapter_id, graph)
    execution_hash = graph_hash(graph)
    readiness = LocalVideoReadiness(
        adapter_id,
        source_contract=True,
        graph_gate=True,
        binding_gate=True,
        runtime_gate=False,
        verification="unverified",
        reasons=("source graph settings are contract evidence only; quality is unverified", "runtime acceptance receipt is required"),
    )
    evidence = {
        "video_adapter_id": adapter_id.value,
        "template_graph_hash": original_template_hash,
        "source_template_hash": source_template_hash,
        "execution_graph_hash": execution_hash,
        "media_dimensions": dimensions,
    }
    return BoundLocalVideoExecutionGraph(
        adapter_id=adapter_id,
        graph=graph,
        template_graph_hash=original_template_hash,
        source_template_hash=source_template_hash,
        execution_graph_hash=execution_hash,
        uploads=tuple(uploads),
        dimensions=tuple(dimensions),
        evidence=evidence,
        readiness=readiness,
    )


bind_local_video_media = bind_local_media


def graph_hash(graph: Mapping[str, Any]) -> str:
    """Return the immutable hash used by readiness and acceptance receipts."""

    return hashlib.sha256(canonical_json(dict(graph)).encode("utf-8")).hexdigest()


__all__ = [
    "LOCAL_VIDEO_ADAPTER_SPECS",
    "TRUEVISION_CFG_VALUES",
    "AdapterId",
    "BoundLocalMedia",
    "BoundLocalVideoExecutionGraph",
    "LocalMediaUploader",
    "LocalVideoAdapterError",
    "LocalVideoAdapterId",
    "LocalVideoAdapterSpec",
    "LocalVideoAssetBinding",
    "LocalVideoBindingRole",
    "LocalVideoGraphBuild",
    "LocalVideoLoraOption",
    "LocalVideoLoraSelection",
    "LocalVideoLoraStage",
    "LocalVideoMediaSlot",
    "LocalVideoPlanInput",
    "LocalVideoReadiness",
    "bind_local_media",
    "bind_local_video_execution_graph",
    "bind_local_video_media",
    "build_adapter_graph",
    "build_local_graph",
    "build_local_graph_result",
    "build_local_video_graph",
    "get_local_video_adapter_spec",
    "graph_hash",
    "inject_local_loras_into_graph",
    "local_video_readiness",
    "normalize_local_video_plan",
    "project_local_sampling_controls",
    "project_wan_local_lora_options",
    "validate_local_sampling_control",
    "validate_local_video_graph",
    "validate_wan_local_lora_selections",
]
