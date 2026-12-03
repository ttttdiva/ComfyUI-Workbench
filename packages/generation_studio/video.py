"""Standalone, non-H3 Video Studio domain and durable store.

The Video Studio owns the semantic request that is sent to a verified
Workflow Registry.  It deliberately never accepts a raw Comfy graph, a
provider path, or a secret.  Runs and output assets are still created through
the shared Run/CAS boundary so Desktop, Mobile, and H3 use one execution
history.

``InMemoryVideoStore`` is an explicit fake used by contract/browser tests.
``PostgresVideoStore`` is the production boundary: plans, jobs, applications,
and history are scoped and idempotent, while the shared ``PostgresRunStore``
owns the worker lease/fencing and output ingest transaction.
"""

from __future__ import annotations

import copy

import asyncio
import base64
import hashlib
import inspect
import json
import math
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime, timezone
from typing import Any, Literal, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)
from sqlalchemy import and_, or_, select

from .image_recommendations import (
    RecommendationPresetReference,
    RecommendationResourceRequest,
    RecommendationSwitches,
    recommendation_definitions_from_metadata,
    resolve_image_recommendations,
)
from .local_video_adapters import (
    LocalVideoAdapterError,
    LocalVideoAdapterId,
    LocalVideoLoraSelection,
    get_local_video_adapter_spec,
    project_local_sampling_controls,
    project_wan_local_lora_options,
    validate_local_sampling_control,
    validate_wan_local_lora_selections,
)
from .video_postprocess import VideoPostProcessSettings, resolve_ffmpeg_path, resolve_ffprobe_path
from .domain import H3GenerationMethod, H3TurboSettings

try:  # installed package imports
    from generation_studio.creative_prompt import (
        GenerationPromptPin,
        GenerationReferencePin,
        VideoCreativePrompt,
        canonical_checksum,
    )
    from generation_studio.domain import (
        DomainError,
        IdempotencyConflict,
        MembershipRole,
        RunSnapshot,
        RunStatus,
        ScopeContext,
        ScopeViolation,
        body_digest,
        normalize_creation_artifact_pin,
        opaque_id,
    )
    from generation_studio.llm import (
        FAKE_PROVIDER_ID,
        LOCAL_OPENAI_PUBLIC_MODEL_ID,
        LOCAL_OPENAI_PUBLIC_PROVIDER_ID,
        ProviderRegistry,
    )
    from generation_studio.security import reject_secret_or_path
except ModuleNotFoundError:  # source tree imports
    from generation_studio.creative_prompt import (
        GenerationPromptPin,
        GenerationReferencePin,
        VideoCreativePrompt,
        canonical_checksum,
    )
    from generation_studio.domain import (
        DomainError,
        IdempotencyConflict,
        MembershipRole,
        RunSnapshot,
        RunStatus,
        ScopeContext,
        ScopeViolation,
        body_digest,
        normalize_creation_artifact_pin,
        opaque_id,
    )
    from generation_studio.llm import (
        FAKE_PROVIDER_ID,
        LOCAL_OPENAI_PUBLIC_MODEL_ID,
        LOCAL_OPENAI_PUBLIC_PROVIDER_ID,
        ProviderRegistry,
    )
    from generation_studio.security import reject_secret_or_path


_VIDEO_RUNTIME_OPTIONS_TIMEOUT_SECONDS = 8.0
VIDEO_ID = re.compile(r"^vid_[A-Za-z0-9_-]{8,160}$")
CAPABILITY_ID = re.compile(r"^vcap_[A-Za-z0-9_-]{8,160}$")
PROFILE_ID = re.compile(r"^vpf_[A-Za-z0-9_-]{8,160}$")
PLAN_ID = re.compile(r"^vpl_[A-Za-z0-9_-]{8,160}$")
PREVIEW_ID = re.compile(r"^vpv_[A-Za-z0-9_-]{8,160}$")
JOB_ID = re.compile(r"^vjob_[A-Za-z0-9_-]{8,160}$")
APPLICATION_ID = re.compile(r"^vapp_[A-Za-z0-9_-]{8,160}$")
OUTPUT_ID = re.compile(r"^vout_[A-Za-z0-9_-]{8,160}$")
SELECTOR_ID = re.compile(r"^vws_[A-Za-z0-9_-]{8,160}$")
ASSET_ID = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
WORKFLOW_ID = re.compile(r"^wfv_[A-Za-z0-9_-]{8,160}$")
HEX64 = re.compile(r"^[a-f0-9]{64}$")
IDEMPOTENCY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$")
# Server-issued opaque identifiers are valid in durable lineage, but never in
# the natural-language context sent to a provider.  Keep the detector broad so
# newly introduced ID prefixes do not accidentally become model-facing data.
# ``opaque_id`` permits one-character prefixes (for example ``x_...``), so
# keep the detector just as broad.  The surrounding boundaries prevent an
# ordinary underscore-containing word from being treated as an ID when it is
# embedded in a larger identifier.
OPAQUE_TOKEN = re.compile(r"(?<![A-Za-z0-9])[a-z][a-z0-9]{0,31}_[A-Za-z0-9_-]{8,160}(?![A-Za-z0-9_-])")
OPAQUE_CHECKSUM = re.compile(r"(?<![A-Za-z0-9])[0-9a-f]{64}(?![A-Za-z0-9])", re.IGNORECASE)
_DURABLE_CANCEL_TIMEOUT_SECONDS = 1.0

# Native H3 mode names are intentionally kept local to the Video boundary.
# Canvas I2VA is a semantic operation, not a client-controlled provider
# switch; the selected registry evidence must prove the mode before it is
# copied into a shared Run request.
VIDEO_H3_MODES = frozenset({"T2VA", "I2VA", "FL2VA", "L2VA", "RF2VA"})
CANVAS_VIDEO_I2VA_OPERATION = "video_i2va"

VideoMode = Literal["natural", "manual"]
# Stable roles remain documented below, while the server-owned registry may
# publish additional role names (for example ``depth_map`` or ``motion_mask``)
# without requiring a browser release.  The registry's capability evidence is
# the allowlist at plan validation time; this type only enforces a safe token.
VideoInputRole = str
VIDEO_INPUT_ROLE_RE = re.compile(r"^[a-z][a-z0-9_.-]{0,63}$")
VIDEO_STABLE_INPUT_ROLES = frozenset({"first_frame", "last_frame", "reference_picture", "reference_video", "reference_audio"})
VideoJobStatus = Literal[
    "draft",
    "queued",
    "claimed",
    "running",
    "output_pending",
    "succeeded",
    "failed",
    "cancelled",
    "quarantined",
]


class VideoError(DomainError):
    """Base error for the typed Video Studio boundary."""


class VideoNotFound(VideoError):
    pass


class VideoWorkflowUnavailable(VideoError):
    pass


class VideoValidationError(VideoError, ValueError):
    pass


class VideoSettingsUnsupported(VideoValidationError):
    """ユーザーへ公開可能な固定メッセージによるH3設定の拒否。"""


class CanvasVideoLegacySettingsRejected(VideoValidationError):
    """旧denoiseを拒否し、同じkeyのlifecycle未作成を照合した結果。"""


def _reject_model_opaque(value: Any, field: str = "video.semantic_llm_context") -> None:
    """Fail closed if a provider-facing semantic value contains lineage data.

    The semantic projection is explicitly allowlisted below, but this guard
    protects it against future additions and legacy values.  It intentionally
    checks both server-issued opaque IDs (including ``llp_``/``lmd_``) and
    content checksums; neither is useful to the model and both belong only in
    the durable VideoPlan/provenance/request digest.
    """

    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            _reject_model_opaque(child, f"{field}.{key_text}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _reject_model_opaque(child, f"{field}[{index}]")
    elif isinstance(value, str) and (OPAQUE_TOKEN.search(value) or OPAQUE_CHECKSUM.search(value)):
        # Do not interpolate the secret/token itself into a validation error.
        raise VideoValidationError(f"{field} contains an opaque identifier")


class VideoNamedParameter(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1, max_length=96)
    value: str | int | float | bool | None

    @model_validator(mode="after")
    def safe_name(self) -> "VideoNamedParameter":
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.:-]{0,95}", self.name):
            raise ValueError("video named parameter name is invalid")
        reject_secret_or_path(self.value, "video.named_parameter")
        return self


class VideoStageSetting(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    stage: Literal["composition", "identity_replace", "repair", "audio", "postprocess"]
    enabled: bool = True
    strength: float | None = Field(default=None, ge=0, le=1)
    denoise: float | None = Field(default=None, ge=0, le=1)
    seed: int | None = None
    generation_model_id: str | None = None
    adapter_id: str | None = None
    named_parameters: tuple[VideoNamedParameter, ...] = ()


class VideoH3Lora(BaseModel):
    """通常Videoで明示選択したH3 LoRA。runtime adapterとは別の設定。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    adapter_id: str = Field(pattern=r"^wad_[A-Za-z0-9_-]{8,160}$")
    # 1.0はアプリ既定値。配布元の推奨強度や品質検証を意味しない。
    strength: float = Field(default=1.0, strict=True, ge=0, le=2, allow_inf_nan=False)


class SavedVideoRefModPin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    refmod_id: str = Field(pattern=r"^h3mod_[A-Za-z0-9_-]{8,160}$")
    revision: int = Field(strict=True, ge=1)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")


class VideoWorkflowSelection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    workflow_selector_id: str
    workflow_version_id: str
    render_profile_id: str
    generation_model_id: str
    adapter_id: str | None = None
    # Local Video adapters are separate from the generic registry adapter
    # selector.  The value is server-projected from immutable runtime
    # bindings; callers cannot use it to select an arbitrary graph.
    local_video_adapter_id: str | None = Field(default=None, pattern=r"^wad_local_[A-Za-z0-9_-]{8,160}$")
    pipeline_preset_id: str | None = None
    saved_refmod: SavedVideoRefModPin | None = None
    stage_settings: tuple[VideoStageSetting, ...] = ()
    named_parameters: tuple[VideoNamedParameter, ...] = ()
    h3_lora: VideoH3Lora | None = None
    h3_loras: tuple[VideoH3Lora, ...] = Field(default_factory=tuple, max_length=8)
    local_loras: tuple[LocalVideoLoraSelection, ...] = Field(default_factory=tuple, max_length=3)
    h3_video_vae: Literal["official", "seamless_anime"] | None = None
    generation_method: H3GenerationMethod | None = None
    relay_hires: bool | None = Field(default=None, strict=True)
    h3_turbo_settings: H3TurboSettings | None = None
    verified: bool = False

    @model_validator(mode="before")
    @classmethod
    def normalize_turbo_selection(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        method = data.get("generation_method")
        if method != H3GenerationMethod.TURBO:
            if data.get("h3_turbo_settings") is not None:
                raise ValueError("Turbo settings require generation_method h3_turbo")
            return data
        if data.get("relay_hires") not in (None, False) or type(data.get("relay_hires")) not in (bool, type(None)):
            raise ValueError("Turbo cannot be combined with Relay")
        data["relay_hires"] = False
        if data.get("stage_settings") or data.get("local_loras") or data.get("local_video_adapter_id") or data.get("pipeline_preset_id"):
            raise ValueError("Turbo cannot be combined with stage or local adapter settings")
        parameters = data.get("named_parameters") or ()
        if not isinstance(parameters, (list, tuple)):
            raise ValueError("named_parameters must be an array")
        names = [item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None) for item in parameters]
        if any(not isinstance(name, str) for name in names):
            raise ValueError("Turbo named parameter names must be strings")
        if len(names) != len(set(names)):
            raise ValueError("Turbo named parameters must be unique")
        steps = [item.get("value") if isinstance(item, Mapping) else item.value
                 for item in parameters if (item.get("name") if isinstance(item, Mapping) else getattr(item, "name", None)) == "steps"]
        if len(steps) > 1:
            raise ValueError("Turbo steps must be specified only once")
        raw_settings = data.get("h3_turbo_settings")
        if isinstance(raw_settings, H3TurboSettings):
            raw_settings = raw_settings.model_dump()
        if raw_settings is None:
            raw_settings = {}
        if not isinstance(raw_settings, Mapping):
            raise ValueError("Turbo settings must be an object")
        raw_settings = dict(raw_settings)
        if steps:
            if "steps" in raw_settings and (type(steps[0]) is not int or steps[0] != raw_settings["steps"]):
                raise ValueError("Turbo steps settings disagree")
            raw_settings["steps"] = steps[0]
        data["h3_turbo_settings"] = H3TurboSettings.model_validate(raw_settings)
        return data

    @model_serializer(mode="wrap")
    def serialize_optional_lora(self, handler: Any) -> dict[str, Any]:
        result = handler(self)
        # 旧保存selectionのJSON/hashを、未選択のnull追加で変えない。
        if self.saved_refmod is None:
            result.pop("saved_refmod", None)
        if self.h3_lora is None:
            result.pop("h3_lora", None)
        if not self.h3_loras:
            result.pop("h3_loras", None)
        if self.local_video_adapter_id is None:
            result.pop("local_video_adapter_id", None)
        if not self.local_loras:
            result.pop("local_loras", None)
        if self.h3_video_vae is None:
            result.pop("h3_video_vae", None)
        if self.generation_method is None:
            result.pop("generation_method", None)
        if self.relay_hires is None:
            result.pop("relay_hires", None)
        if self.h3_turbo_settings is None:
            result.pop("h3_turbo_settings", None)
        return result

    @field_validator("h3_loras")
    @classmethod
    def unique_h3_loras(cls, value: tuple[VideoH3Lora, ...]) -> tuple[VideoH3Lora, ...]:
        ids = [item.adapter_id for item in value]
        if len(ids) != len(set(ids)):
            raise ValueError("H3 LoRA selections must not contain duplicates")
        return value

    @field_validator("workflow_selector_id", "render_profile_id", "generation_model_id", "adapter_id", "pipeline_preset_id")
    @classmethod
    def opaque_selector_parts(cls, value: str | None) -> str | None:
        if value is None:
            return None
        prefixes = ("wsl_", "rpf_", "gmd_", "wad_", "ppl_")
        if not any(value.startswith(prefix) and re.fullmatch(r"[A-Za-z0-9_-]{8,160}", value[len(prefix):]) for prefix in prefixes):
            raise ValueError("video selector value must be server-issued")
        return value

    @field_validator("workflow_version_id")
    @classmethod
    def workflow_version_opaque(cls, value: str) -> str:
        if not WORKFLOW_ID.fullmatch(value):
            raise ValueError("video workflow IDs must be server-issued")
        return value

    @model_validator(mode="after")
    def selection_verified(self) -> "VideoWorkflowSelection":
        if self.h3_lora is not None and self.h3_loras:
            raise ValueError("h3_lora and h3_loras cannot be selected together")
        if self.local_loras and (self.h3_lora is not None or self.h3_loras):
            raise ValueError("local_loras cannot be selected with H3 LoRAs")
        if len({item.stage for item in self.local_loras}) != len(self.local_loras):
            raise ValueError("local video LoRA stages must be unique")
        if self.local_loras and self.local_video_adapter_id is None:
            raise VideoWorkflowUnavailable("local video LoRA selections require a typed local adapter")
        if not self.verified:
            raise VideoWorkflowUnavailable("video workflow selection has no verification evidence")
        return self


class VideoAssetBinding(BaseModel):
    """An immutable, scope-checked asset role; paths are never accepted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version"]
    source_id: str
    source_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    media_type: Literal["image", "video", "audio"]
    role: VideoInputRole = Field(pattern=r"^[a-z][a-z0-9_.-]{0,63}$")
    label: str = Field(min_length=1, max_length=80)

    @field_validator("source_id")
    @classmethod
    def asset_opaque(cls, value: str) -> str:
        if not re.fullmatch(r"(?:ast|outv)_[A-Za-z0-9_-]{8,160}", value):
            raise ValueError("video asset references must be Studio IDs")
        return value

    @model_validator(mode="after")
    def role_media(self) -> "VideoAssetBinding":
        expected = {
            "first_frame": "image", "last_frame": "image", "reference_picture": "image",
            "reference_video": "video", "reference_audio": "audio",
        }.get(self.role)
        # Unknown roles are accepted only after the selected workflow
        # registry proves that role and its media contract.  At this model
        # boundary retain the explicitly typed media kind so a future role
        # can survive persistence/reload without a browser-side guess.
        if expected is not None and self.media_type != expected:
            raise ValueError(f"{self.role} requires {expected} media")
        if not re.fullmatch(r"^<(?:Picture|Video|Audio) [1-9][0-9]*>$", self.label):
            raise ValueError("video binding label must be a server-assigned reference label")
        return self


class VideoWorkflowSelector(BaseModel):
    """Server-owned verified workflow/model/adapter selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    selector_id: str
    workflow_version_id: str
    model_id: str = Field(min_length=1, max_length=96)
    adapter_id: str = Field(min_length=1, max_length=96)
    render_profile_id: str = "rpf_video_default"
    pipeline_preset_id: str | None = None
    capabilities: tuple[str, ...] = ()
    evidence: Mapping[str, Any] = Field(default_factory=dict)
    verified: bool = False

    @field_validator("selector_id")
    @classmethod
    def selector_opaque(cls, value: str) -> str:
        if not re.fullmatch(r"^wsl_[A-Za-z0-9_-]{8,160}$", value):
            raise ValueError("video selector IDs must be server-issued")
        return value

    @field_validator("workflow_version_id")
    @classmethod
    def workflow_opaque(cls, value: str) -> str:
        if not WORKFLOW_ID.fullmatch(value):
            raise ValueError("video workflow IDs must be server-issued")
        return value

    @model_validator(mode="after")
    def must_be_verified(self) -> "VideoWorkflowSelector":
        if not self.verified:
            raise VideoWorkflowUnavailable("video workflow selector has no verification evidence")
        return self

    def as_selection(self) -> VideoWorkflowSelection:
        local_adapter = None
        if isinstance(self.evidence, Mapping):
            candidate = self.evidence.get("local_video_adapter_id")
            if candidate is None and isinstance(self.evidence.get("local_video_adapter"), Mapping):
                candidate = self.evidence["local_video_adapter"].get("video_adapter_id", self.evidence["local_video_adapter"].get("adapter_id"))
            if isinstance(candidate, str) and re.fullmatch(r"^wad_local_[A-Za-z0-9_-]{8,160}$", candidate):
                local_adapter = candidate
        return VideoWorkflowSelection(
            workflow_selector_id=self.selector_id,
            workflow_version_id=self.workflow_version_id,
            render_profile_id=self.render_profile_id,
            generation_model_id=self.model_id,
            adapter_id=self.adapter_id,
            local_video_adapter_id=local_adapter,
            pipeline_preset_id=self.pipeline_preset_id,
            verified=self.verified,
        )


class H3TurboRuntimeVerifier(Protocol):
    """Server-owned verifier; never construct from a request or registry flag."""

    async def verify_h3_turbo(self, selector: VideoWorkflowSelector) -> bool: ...


_NAMED_INPUTS = frozenset(
    {
        "prompt",
        "negative_prompt",
        "seed",
        "width",
        "height",
        "fps",
        "duration_ms",
        "steps",
        "split_step",
        "sampler",
        "scheduler",
        "upscale_by",
        "inline_refmod",
        "strength",
        "denoise",
        "first_frame",
        "last_frame",
        "reference_image",
        "reference_video",
        "audio",
    }
)


def _safe_named_inputs(value: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise VideoValidationError("named_inputs must be an object")
    unknown = set(value) - _NAMED_INPUTS
    if unknown:
        raise VideoValidationError("named_inputs contains undeclared workflow fields")
    result = dict(value)
    reject_secret_or_path(result, "video.named_inputs")
    if len(result) > 32:
        raise VideoValidationError("named_inputs has too many values")
    for key, item in result.items():
        if isinstance(item, (dict, list, tuple)) and key not in {"first_frame", "last_frame", "reference_image", "reference_video", "audio"}:
            raise VideoValidationError("named_inputs values must be scalar or typed references")
        if isinstance(item, str) and len(item) > 100_000:
            raise VideoValidationError("named input text is too large")
    return result


class VideoAudioSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = False
    codec: Literal["aac", "opus", "pcm", "flac", "none", "other"] = "none"
    sample_rate_hz: int | None = Field(default=None, ge=8000, le=192000)
    channels: int | None = Field(default=None, ge=1, le=32)


class VideoPosterSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    enabled: bool = True
    mode: Literal["first_frame", "timestamp", "source_asset"] = "first_frame"
    timestamp_ms: int | None = Field(default=None, ge=0)
    asset_id: str | None = None
    source_checksum: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class VideoMediaSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    duration_ms: int = Field(ge=1, le=86_400_000)
    fps: float = Field(ge=1, le=240)
    width: int | None = Field(default=None, ge=1, le=16384)
    height: int | None = Field(default=None, ge=1, le=16384)
    codec: Literal["h264", "h265", "vp9", "av1", "prores", "webm", "other"] = "h264"
    audio: VideoAudioSettings = Field(default_factory=VideoAudioSettings)
    poster: VideoPosterSettings = Field(default_factory=VideoPosterSettings)
    # 旧Video JSON/hashでは未選択後処理を出力しない。明示的に設定された
    # postprocessだけがPlan/Preview/Application/Runのimmutable snapshotへ入る。
    postprocess: VideoPostProcessSettings | None = None

    @model_serializer(mode="wrap")
    def serialize_optional_postprocess(self, handler: Any) -> dict[str, Any]:
        result = handler(self)
        if self.postprocess is None:
            result.pop("postprocess", None)
        return result


class VideoOutputLineage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    video_plan_id: str
    video_application_id: str
    source_asset_ids: tuple[str, ...] = ()
    source_output_version_ids: tuple[str, ...] = ()
    parent_output_version_id: str | None = None


class VideoOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    video_output_id: str = Field(default_factory=lambda: opaque_id("vout"))
    workspace_id: str
    project_id: str
    asset_id: str
    output_version_id: str
    run_id: str
    manifest_id: str
    version: int = Field(default=1, ge=1)
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    mime_type: Literal["video/mp4", "video/webm", "video/quicktime", "video/x-matroska", "video/other"]
    content_url: str
    role: Literal["video_preview"] | None = None
    duration_ms: int = Field(ge=1)
    fps: float = Field(ge=1)
    codec: Literal["h264", "h265", "vp9", "av1", "prores", "webm", "other"]
    audio: VideoAudioSettings
    poster: VideoPosterSettings
    lineage: VideoOutputLineage
    immutable: Literal[True] = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class VideoPromptContextRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["asset", "output_version"]
    source_id: str
    role: Literal["reference", "control", "source"]

    @model_validator(mode="after")
    def validate_id(self) -> "VideoPromptContextRef":
        expected = r"^ast_[A-Za-z0-9_-]{8,160}$" if self.source_type == "asset" else r"^outv_[A-Za-z0-9_-]{8,160}$"
        if not re.fullmatch(expected, self.source_id):
            raise ValueError("video prompt context source ID is invalid")
        return self


class VideoPromptRawOutputRef(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_type: Literal["prompt_revision", "asset", "output_version"]
    source_id: str
    checksum: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_id(self) -> "VideoPromptRawOutputRef":
        prefixes = {"prompt_revision": r"^prv_[A-Za-z0-9_-]{8,160}$", "asset": r"^ast_[A-Za-z0-9_-]{8,160}$", "output_version": r"^outv_[A-Za-z0-9_-]{8,160}$"}
        if not re.fullmatch(prefixes[self.source_type], self.source_id):
            raise ValueError("video prompt raw output source ID is invalid")
        return self


class VideoPromptProvenance(BaseModel):
    """Safe typed lineage for a generated video prompt.

    Provider payloads, filesystem paths, and simulation-only internals are
    deliberately excluded.  The corresponding durable prompt revision remains
    available through Prompt Assistant history using the opaque IDs below.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["generated", "edited", "reused"] = "generated"
    prompt_generation_job_id: str
    prompt_draft_id: str
    prompt_revision_id: str
    parent_prompt_revision_id: str | None = None
    input_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    output_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    provider_id: str = Field(pattern=r"^llp_[A-Za-z0-9_-]{8,160}$")
    model_id: str = Field(pattern=r"^lmd_[A-Za-z0-9_-]{8,160}$")
    raw_output_ref: VideoPromptRawOutputRef | None = None
    context_asset_ids: tuple[str, ...] = ()
    context_output_version_ids: tuple[str, ...] = ()
    context_refs: tuple[VideoPromptContextRef, ...] = ()

    @model_validator(mode="after")
    def validate_ids(self) -> "VideoPromptProvenance":
        for value, prefix in ((self.prompt_generation_job_id, "pgj"), (self.prompt_draft_id, "pdr"), (self.prompt_revision_id, "prv")):
            if not re.fullmatch(rf"^{prefix}_[A-Za-z0-9_-]{{8,160}}$", value):
                raise ValueError("video prompt provenance ID is invalid")
        if self.parent_prompt_revision_id is not None and not re.fullmatch(r"^prv_[A-Za-z0-9_-]{8,160}$", self.parent_prompt_revision_id):
            raise ValueError("video prompt parent revision ID is invalid")
        for value in self.context_asset_ids:
            if not re.fullmatch(r"^ast_[A-Za-z0-9_-]{8,160}$", value):
                raise ValueError("video prompt context asset ID is invalid")
        for value in self.context_output_version_ids:
            if not re.fullmatch(r"^outv_[A-Za-z0-9_-]{8,160}$", value):
                raise ValueError("video prompt context output version ID is invalid")
        if len(set(self.context_asset_ids)) != len(self.context_asset_ids) or len(set(self.context_output_version_ids)) != len(self.context_output_version_ids):
            raise ValueError("video prompt provenance context IDs must be unique")
        return self


class VideoPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    video_plan_id: str = Field(default_factory=lambda: opaque_id("vpl"))
    workspace_id: str
    project_id: str
    purpose: Literal["video_prompt"] = "video_prompt"
    mode: VideoMode
    natural_request: str | None = Field(default=None, max_length=100_000)
    prompt: str = Field(min_length=1, max_length=20_000)
    provider_id: str | None = None
    model_id: str | None = None
    version_refs: Mapping[str, Any] | None = None
    prompt_provenance: VideoPromptProvenance | None = None
    external_submission: Mapping[str, Any] | None = None
    creation_artifact_pin: Mapping[str, str] | None = None
    material_bindings: tuple[Mapping[str, Any], ...] = Field(default=(), max_length=8)
    material_expansion: tuple[Mapping[str, str], ...] = Field(default=(), max_length=8)
    # Shared catalog recommendation resolution is an optional projection of
    # existing Preset revisions.  Audit source URLs remain outside execution
    # request snapshots; only the server-safe trace/pins are persisted here.
    recommendation_trace: tuple[Mapping[str, Any], ...] = ()
    recommendation_audit_trace: tuple[Mapping[str, Any], ...] = ()
    recommendation_preset_refs: tuple[Mapping[str, Any], ...] = ()
    recommendation_controls_snapshot: Mapping[str, Any] = Field(default_factory=dict)
    recommendation_draft_prompt: str | None = None
    recommendation_switches_snapshot: Mapping[str, Any] = Field(default_factory=dict)
    workflow_selection: VideoWorkflowSelection
    asset_bindings: tuple[VideoAssetBinding, ...] = Field(default=(), max_length=32)
    media_settings: VideoMediaSettings
    plan_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    idempotency_key: str
    status: Literal["draft", "previewed", "validated", "applied", "queued", "failed"] = "draft"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @model_serializer(mode="wrap")
    def serialize_external(self, handler):
        result = handler(self)
        if not self.material_bindings:
            result.pop("material_bindings", None)
            result.pop("material_expansion", None)
        if self.external_submission is None:
            result.pop("external_submission", None)
        if not self.recommendation_trace:
            result.pop("recommendation_trace", None)
        if not self.recommendation_audit_trace:
            result.pop("recommendation_audit_trace", None)
        if not self.recommendation_preset_refs:
            result.pop("recommendation_preset_refs", None)
        if not self.recommendation_controls_snapshot:
            result.pop("recommendation_controls_snapshot", None)
        if self.recommendation_draft_prompt is None:
            result.pop("recommendation_draft_prompt", None)
        if not self.recommendation_switches_snapshot:
            result.pop("recommendation_switches_snapshot", None)
        return result

    @field_validator("creation_artifact_pin", mode="before")
    @classmethod
    def creation_pin_valid(cls, value: Any) -> dict[str, str] | None:
        pin = normalize_creation_artifact_pin(value, default_media="video")
        if pin is not None:
            if pin.get("media", "video") != "video":
                raise ValueError("video creation artifact must be a video")
            pin["media"] = "video"
        return pin

    @field_validator("video_plan_id")
    @classmethod
    def plan_opaque(cls, value: str) -> str:
        if not PLAN_ID.fullmatch(value):
            raise ValueError("video plan ID is invalid")
        return value

    @field_validator("workspace_id")
    @classmethod
    def workspace_opaque(cls, value: str) -> str:
        if not value.startswith("wsp_"):
            raise ValueError("workspace ID is invalid")
        return value

    @field_validator("project_id")
    @classmethod
    def project_opaque(cls, value: str) -> str:
        if not value.startswith("prj_"):
            raise ValueError("project ID is invalid")
        return value

    @field_validator("idempotency_key")
    @classmethod
    def idempotency_safe(cls, value: str) -> str:
        if not IDEMPOTENCY.fullmatch(value):
            raise ValueError("video idempotency key is invalid")
        return value

    @field_validator("provider_id")
    @classmethod
    def provider_opaque(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"^llp_[A-Za-z0-9_-]{8,160}$", value):
            raise ValueError("video provider ID is invalid")
        return value

    @field_validator("model_id")
    @classmethod
    def model_opaque(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(r"^lmd_[A-Za-z0-9_-]{8,160}$", value):
            raise ValueError("video model ID is invalid")
        return value

    @field_validator("prompt")
    @classmethod
    def prompt_safe(cls, value: str) -> str:
        reject_secret_or_path(value, "video.prompt")
        return value

    @model_validator(mode="after")
    def validate_request(self) -> "VideoPlan":
        reject_secret_or_path(self.media_settings, "video.media_settings")
        reject_secret_or_path(self.recommendation_trace, "video.recommendation_trace")
        reject_secret_or_path(self.recommendation_audit_trace, "video.recommendation_audit_trace")
        reject_secret_or_path(self.recommendation_preset_refs, "video.recommendation_preset_refs")
        reject_secret_or_path(self.recommendation_controls_snapshot, "video.recommendation_controls_snapshot")
        if self.recommendation_draft_prompt is not None:
            reject_secret_or_path(self.recommendation_draft_prompt, "video.recommendation_draft_prompt")
        reject_secret_or_path(self.recommendation_switches_snapshot, "video.recommendation_switches_snapshot")
        if self.mode == "natural" and not self.natural_request:
            raise VideoValidationError("natural video plans require natural_request")
        if self.mode == "manual" and not self.prompt:
            raise VideoValidationError("manual video plans require prompt")
        if self.mode == "natural" and self.version_refs is None:
            raise VideoValidationError("natural video plans require version_refs")
        if self.mode == "natural" and self.prompt_provenance is None:
            raise VideoValidationError("natural video plans require prompt_provenance")
        if self.mode == "manual" and self.version_refs is not None:
            raise VideoValidationError("manual video plans cannot include version_refs")
        if self.mode == "manual" and self.prompt_provenance is not None:
            raise VideoValidationError("manual video plans cannot include prompt_provenance")
        if self.natural_request:
            reject_secret_or_path(self.natural_request, "video.natural_request")
        if len({binding.role for binding in self.asset_bindings}) != len(self.asset_bindings):
            raise VideoValidationError("video input roles must be unique")
        return self

    # Compatibility projections used by the worker/request adapter.  They are
    # properties, not persisted fields, so the public DTO remains the
    # canonical contracts ``workflow_selection``/``asset_bindings``.
    @property
    def workflow_selector(self) -> VideoWorkflowSelector:
        return VideoWorkflowSelector(
            selector_id=self.workflow_selection.workflow_selector_id,
            workflow_version_id=self.workflow_selection.workflow_version_id,
            model_id=self.workflow_selection.generation_model_id,
            adapter_id=self.workflow_selection.adapter_id or "adapter_video_default",
            render_profile_id=self.workflow_selection.render_profile_id,
            pipeline_preset_id=self.workflow_selection.pipeline_preset_id,
            verified=True,
        )

    @property
    def input_bindings(self) -> tuple[VideoAssetBinding, ...]:
        return self.asset_bindings

    @property
    def named_inputs(self) -> dict[str, Any]:
        return {item.name: item.value for item in self.workflow_selection.named_parameters}

    @property
    def settings(self) -> Mapping[str, Any]:
        return self.media_settings.model_dump(mode="json")


class VideoJob(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    video_job_id: str
    video_plan_id: str
    video_application_id: str
    run_id: str
    workspace_id: str
    project_id: str
    purpose: Literal["video_prompt"] = "video_prompt"
    status: VideoJobStatus = "queued"
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    attempt: int = Field(default=1, ge=1)
    fencing_token: int = Field(default=0, ge=0)
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    cancel_requested: bool = False
    outputs: tuple[VideoOutput, ...] = ()
    error: Mapping[str, Any] | None = None
    retry_of_video_job_id: str | None = None
    generation_method: H3GenerationMethod | None = None
    relay_hires: bool | None = None
    turbo_steps: Literal[4, 6, 8] | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("video_job_id")
    @classmethod
    def job_opaque(cls, value: str) -> str:
        if not JOB_ID.fullmatch(value):
            raise ValueError("video job ID is invalid")
        return value

    @field_validator("video_plan_id")
    @classmethod
    def job_plan_opaque(cls, value: str) -> str:
        if not PLAN_ID.fullmatch(value):
            raise ValueError("video plan ID is invalid")
        return value

    @field_validator("video_application_id")
    @classmethod
    def app_opaque(cls, value: str) -> str:
        if not APPLICATION_ID.fullmatch(value):
            raise ValueError("video application ID is invalid")
        return value

    @field_validator("outputs")
    @classmethod
    def outputs_valid(cls, values: tuple[VideoOutput, ...]) -> tuple[VideoOutput, ...]:
        return tuple(values)

    @property
    def output_asset_ids(self) -> tuple[str, ...]:
        return tuple(item.asset_id for item in self.outputs)

    @property
    def output_version_id(self) -> str | None:
        return self.outputs[0].output_version_id if self.outputs else None

    @property
    def error_code(self) -> str | None:
        return str(self.error.get("code")) if isinstance(self.error, Mapping) and self.error.get("code") else None


class VideoApplication(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    video_application_id: str
    video_plan_id: str
    video_preview_id: str
    workspace_id: str
    project_id: str
    purpose: Literal["video_prompt"] = "video_prompt"
    prompt: str
    workflow_selection: VideoWorkflowSelection
    asset_bindings: tuple[VideoAssetBinding, ...] = ()
    media_settings: VideoMediaSettings
    status: Literal["awaiting_confirmation", "confirmed", "rejected"] = "awaiting_confirmation"
    proposal_checksum: str = Field(pattern=r"^[a-f0-9]{64}$")
    semantic_diff: tuple[Mapping[str, Any], ...] = ()
    idempotency_key: str
    run_id: str | None = None
    confirmed_at: datetime | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("video_application_id")
    @classmethod
    def application_opaque(cls, value: str) -> str:
        if not APPLICATION_ID.fullmatch(value):
            raise ValueError("video application ID is invalid")
        return value


class VideoPreview(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    video_preview_id: str = Field(default_factory=lambda: opaque_id("vpv"))
    video_plan_id: str
    workspace_id: str
    project_id: str
    purpose: Literal["video_prompt"] = "video_prompt"
    prompt: str
    workflow_selection: VideoWorkflowSelection
    asset_bindings: tuple[VideoAssetBinding, ...] = ()
    media_settings: VideoMediaSettings
    plan_checksum: str
    preview_checksum: str
    validation_state: Literal["pending", "valid", "invalid"] = "valid"
    validation_errors: tuple[str, ...] = ()
    rendered_preview: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("video_preview_id")
    @classmethod
    def preview_opaque(cls, value: str) -> str:
        if not PREVIEW_ID.fullmatch(value):
            raise ValueError("video preview ID is invalid")
        return value


class VideoHistoryPage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: Mapping[str, Any] = Field(default_factory=dict)
    items: tuple[VideoPlan | VideoApplication | VideoJob | VideoOutput, ...] = ()
    next_cursor: str | None = None


class VideoPromptGenerator:
    """Bridge natural video planning to the shared Prompt Assistant.

    The adapter intentionally consumes the existing ``PromptStore`` contract
    instead of owning another provider client.  It resolves public provider
    and model IDs, loads the immutable version-pinned assets, and executes a
    durable prompt job.  The returned payload carries only typed prompt text,
    exact assistant refs/checksums, and revision provenance; provider output
    or arbitrary workflow data never crosses the Video contract.
    """

    def __init__(
        self,
        prompt_store: Any,
        *,
        allow_fake: bool = False,
        default_provider_id: str = LOCAL_OPENAI_PUBLIC_PROVIDER_ID,
        default_model_id: str = LOCAL_OPENAI_PUBLIC_MODEL_ID,
        durable_wait_seconds: float = 180.0,
        durable_poll_seconds: float = 0.25,
    ) -> None:
        self.prompt_store = prompt_store
        self.allow_fake = bool(allow_fake)
        self.default_provider_id = default_provider_id
        self.default_model_id = default_model_id

        def finite_duration(value: Any, *, name: str, maximum: float) -> float:
            # ``bool`` is an ``int`` subclass, but accepting True here would
            # silently turn a malformed config into a one-second wait/poll.
            # Keep this boundary strict as these values control deadline and
            # polling behavior and must never accept NaN/Infinity or a value
            # whose conversion overflows to Infinity.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a finite number")
            try:
                normalized = float(value)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a finite number") from exc
            if not math.isfinite(normalized) or normalized <= 0 or normalized > maximum:
                raise ValueError(f"{name} is outside the safe range")
            return normalized

        self.durable_wait_seconds = finite_duration(
            durable_wait_seconds,
            name="durable video wait",
            maximum=900.0,
        )
        self.durable_poll_seconds = finite_duration(
            durable_poll_seconds,
            name="durable video poll",
            maximum=5.0,
        )

    def _uses_durable_prompt_queue(self) -> bool:
        """Production PostgreSQL owns provider execution in the worker."""

        return getattr(self.prompt_store, "session_factory", None) is not None and all(
            callable(getattr(self.prompt_store, name, None))
            for name in ("create_job", "get_job", "get_draft")
        )

    async def _wait_for_durable_job(self, scope: ScopeContext, job: Any) -> Any:
        getter = getattr(self.prompt_store, "get_job", None)
        if not callable(getter):
            raise VideoWorkflowUnavailable("video LLM provider queue is unavailable")
        deadline = asyncio.get_running_loop().time() + self.durable_wait_seconds
        current = job
        last_job_id = getattr(job, "job_id", None)
        cancel_attempted = False

        async def best_effort_cancel(*, preserve_cancellation: bool = False) -> None:
            """Fence the durable prompt job without masking the timeout."""

            nonlocal cancel_attempted
            cancel = getattr(self.prompt_store, "cancel_job", None)
            job_id = getattr(current, "job_id", None) or last_job_id
            if not callable(cancel) or not isinstance(job_id, str) or not job_id:
                return
            # Mark the attempt before the first await.  If the caller is
            # cancelled while a bounded compensation is in flight, the outer
            # cancellation handler must not issue a second potentially stuck
            # PG/network cancellation request.
            cancel_attempted = True

            async def invoke_cancel() -> None:
                result = cancel(scope, job_id)
                if inspect.isawaitable(result):
                    await result

            # ``shield`` keeps wait_for's timeout from propagating cancellation
            # into a PG/network operation.  We then explicitly cancel the
            # child and consume its eventual exception so no orphan task or
            # "Task exception was never retrieved" warning remains.
            cancel_task = asyncio.create_task(invoke_cancel())

            def consume_cancel_result(done: asyncio.Future[Any]) -> None:
                try:
                    done.exception()
                except BaseException:
                    return

            try:
                await asyncio.wait_for(
                    asyncio.shield(cancel_task),
                    timeout=min(_DURABLE_CANCEL_TIMEOUT_SECONDS, 1.0),
                )
            except asyncio.TimeoutError:
                cancel_task.cancel()
                cancel_task.add_done_callback(consume_cancel_result)
            except Exception:
                # Cancellation is compensating cleanup.  The caller still
                # receives the authoritative timeout even if the store is
                # already terminal, restarting, or temporarily unavailable.
                return
            except asyncio.CancelledError:
                cancel_task.cancel()
                cancel_task.add_done_callback(consume_cancel_result)
                parent_task = asyncio.current_task()
                if preserve_cancellation or (parent_task is not None and parent_task.cancelling()):
                    raise
                return

        async def timeout() -> Any:
            await best_effort_cancel()
            raise VideoWorkflowUnavailable("video LLM provider queue timed out")

        try:
            while getattr(current, "status", None) in {"queued", "running", "recovering"}:
                remaining = deadline - asyncio.get_running_loop().time()
                if remaining <= 0:
                    return await timeout()
                # Do not oversleep the deadline and then accept a provider
                # success returned by a late poll.  The cancellation below is
                # the fencing point for queued/running/recovering jobs.
                await asyncio.sleep(min(self.durable_poll_seconds, remaining))
                if asyncio.get_running_loop().time() >= deadline:
                    return await timeout()
                poll_job_id = getattr(current, "job_id", None) or last_job_id
                if isinstance(poll_job_id, str) and poll_job_id:
                    last_job_id = poll_job_id
                polled = getter(scope, poll_job_id)
                if inspect.isawaitable(polled):
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        return await timeout()
                    try:
                        current = await asyncio.wait_for(polled, timeout=remaining)
                    except asyncio.TimeoutError:
                        return await timeout()
                else:
                    current = polled
                refreshed_job_id = getattr(current, "job_id", None)
                if isinstance(refreshed_job_id, str) and refreshed_job_id:
                    last_job_id = refreshed_job_id
                # A database/provider read can itself cross the deadline.  A
                # terminal success observed after that point is still late and
                # must not be accepted as a Video prompt result.
                if asyncio.get_running_loop().time() >= deadline:
                    return await timeout()
        except asyncio.CancelledError:
            if not cancel_attempted:
                await best_effort_cancel(preserve_cancellation=True)
            raise
        return current

    @classmethod
    def _internal_provider_model(
        cls,
        provider_id: str,
        model_id: str,
        *,
        catalog: Sequence[Any] | None = None,
    ) -> tuple[str, str]:
        """Resolve public IDs through the server-owned provider catalog."""

        rows: list[Any] = list(catalog or ())
        if not rows:
            default_catalog = getattr(ProviderRegistry, "_default_catalog", None)
            if callable(default_catalog):
                try:
                    rows.extend(default_catalog())
                except (TypeError, ValueError):
                    rows = []
        for row in rows:
            internal_provider = getattr(row, "provider_id", None)
            internal_model = getattr(row, "model_id", None)
            if not isinstance(internal_provider, str) or not isinstance(internal_model, str):
                continue
            provider_aliases = {internal_provider}
            model_aliases = {internal_model}
            public_provider = getattr(row, "public_provider_id", None)
            public_model = getattr(row, "public_model_id", None)
            if isinstance(public_provider, str) and public_provider:
                provider_aliases.add(public_provider)
            if isinstance(public_model, str) and public_model:
                model_aliases.add(public_model)
            if provider_id not in provider_aliases or model_id not in model_aliases:
                continue
            media = getattr(row, "media", ())
            if "video" not in media or getattr(row, "enabled", True) is not True:
                raise VideoWorkflowUnavailable("video LLM provider/model is unavailable")
            return internal_provider, internal_model
        raise VideoWorkflowUnavailable("video LLM provider/model is not allowlisted")

    def _provider_catalog(self) -> tuple[Any, ...]:
        """Return the effective server catalog without duplicating policy."""

        registry = getattr(self.prompt_store, "providers", None)
        capabilities = getattr(registry, "capabilities", None)
        if callable(capabilities):
            try:
                rows = capabilities()
                if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes)):
                    merged = list(rows)
                    adapters = getattr(registry, "_providers", {})
                    if isinstance(adapters, Mapping):
                        for adapter in adapters.values():
                            capability = getattr(adapter, "capability", None)
                            if capability is not None:
                                # Keep adapter capabilities as alias-bearing
                                # rows even when an older registry projection
                                # already contains the same internal pair.
                                merged.append(capability)
                    return tuple(merged)
            except (TypeError, ValueError):
                pass
        return ()

    @staticmethod
    def _version_refs(bundle: Any, *, purpose: str = "video_prompt") -> dict[str, Any]:
        return {
            "system_instruction": {
                "system_instruction_version_id": bundle.system_instruction_id,
                "version": bundle.system_instruction_version,
                "checksum": bundle.checksums["system"],
            },
            "few_shot_set": {
                "few_shot_set_version_id": bundle.few_shot_set_id,
                "version": bundle.few_shot_version,
                "checksum": bundle.checksums["few_shot"],
            },
            "output_format": {
                "output_format_version_id": bundle.output_format_id,
                "version": bundle.output_format_version,
                "checksum": bundle.checksums["output_format"],
                "purpose": purpose,
            },
        }

    @classmethod
    def _requested_versions(cls, refs: Mapping[str, Any]) -> tuple[int, int, int]:
        try:
            system = refs["system_instruction"]
            few = refs["few_shot_set"]
            output = refs["output_format"]
            versions = (int(system["version"]), int(few["version"]), int(output["version"]))
            if any(value < 1 or value > 1000 for value in versions):
                raise ValueError
            checksums = (str(system["checksum"]), str(few["checksum"]), str(output["checksum"]))
            if not all(HEX64.fullmatch(value) for value in checksums):
                raise ValueError
            return versions
        except (KeyError, TypeError, ValueError) as exc:
            raise VideoValidationError("video version_refs must contain fixed assistant versions/checksums") from exc

    @staticmethod
    def _context_ids(bindings: Sequence[Any]) -> tuple[tuple[str, ...], tuple[str, ...]]:
        assets: list[str] = []
        outputs: list[str] = []
        for item in bindings:
            if not isinstance(item, Mapping):
                continue
            source_id = item.get("source_id")
            if not isinstance(source_id, str):
                continue
            if item.get("source_type") == "asset":
                assets.append(source_id)
            elif item.get("source_type") == "output_version":
                outputs.append(source_id)
        return tuple(assets), tuple(outputs)

    @staticmethod
    def _model_facing_context(
        selection: Mapping[str, Any],
        bindings: Sequence[Any],
        media_settings: Any,
    ) -> dict[str, Any]:
        """Build the small semantic context that is safe to show the model.

        Workflow and asset identifiers are server-owned routing/provenance
        data.  They are needed by the VideoPlan and the durable request
        digest, but they are not creative instructions and must never be
        interpolated into the provider message.  Keep this allowlist explicit
        rather than copying ``workflow_selection`` or ``media_settings`` and
        trying to redact fields after the fact; that makes adding a new
        identifier-bearing field fail closed by default.
        """

        def as_mapping(value: Any) -> Mapping[str, Any]:
            if isinstance(value, Mapping):
                return value
            dump = getattr(value, "model_dump", None)
            if callable(dump):
                result = dump(mode="json")
                if isinstance(result, Mapping):
                    return result
            return {}

        selection_map = as_mapping(selection)

        def scalar(value: Any, *, field: str) -> Any:
            # Semantic context is intentionally JSON scalar-only.  Strings in
            # named parameters are not needed by the planner (the natural
            # request carries the creative text), and accepting arbitrary
            # strings would re-open an opaque ID/path injection channel.
            if value is None or isinstance(value, (bool, int, float)):
                if isinstance(value, float) and not math.isfinite(value):
                    raise VideoValidationError(f"video semantic context {field} is not finite")
                return value
            raise VideoValidationError(f"video semantic context {field} must be scalar")

        # Stage settings expose only controls that have meaning to a planner.
        # In particular, generation_model_id/adapter_id/named_parameters are
        # deliberately omitted even when supplied by a legacy caller.
        stages: list[dict[str, Any]] = []
        raw_stages = selection_map.get("stage_settings", ())
        if isinstance(raw_stages, Sequence) and not isinstance(raw_stages, (str, bytes, bytearray)):
            for index, raw_stage in enumerate(raw_stages):
                stage = as_mapping(raw_stage)
                name = stage.get("stage")
                if name not in {"composition", "identity_replace", "repair", "audio", "postprocess"}:
                    raise VideoValidationError(f"video semantic context stage_settings[{index}].stage is invalid")
                item: dict[str, Any] = {"stage": name}
                for key in ("enabled", "strength", "denoise", "seed"):
                    if key in stage and stage[key] is not None:
                        value = scalar(stage[key], field=f"stage_settings[{index}].{key}")
                        if isinstance(value, float) and not math.isfinite(value):
                            raise VideoValidationError(f"video semantic context stage_settings[{index}].{key} is not finite")
                        if key in {"strength", "denoise"} and (not isinstance(value, (int, float)) or not 0 <= value <= 1):
                            raise VideoValidationError(f"video semantic context stage_settings[{index}].{key} is out of range")
                        if key == "seed" and (isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2**63 - 1):
                            raise VideoValidationError(f"video semantic context stage_settings[{index}].seed is out of range")
                        item[key] = value
                stages.append(item)

        # Named workflow controls are useful semantic hints, but arbitrary
        # named values are routing/graph surface and are intentionally not
        # copied.  Keep only the numeric controls that already have typed
        # PromptRequest fields.
        controls: dict[str, Any] = {}
        raw_named = selection_map.get("named_parameters", ())
        if isinstance(raw_named, Sequence) and not isinstance(raw_named, (str, bytes, bytearray)):
            for raw_parameter in raw_named:
                parameter = as_mapping(raw_parameter)
                name = parameter.get("name")
                value = parameter.get("value")
                if name in {"seed", "strength", "denoise", "variation"} and isinstance(value, (bool, int, float)):
                    if isinstance(value, float) and not math.isfinite(value):
                        raise VideoValidationError(f"video semantic context named parameter {name} is not finite")
                    if name in {"strength", "denoise", "variation"} and not 0 <= value <= 1:
                        raise VideoValidationError(f"video semantic context named parameter {name} is out of range")
                    if name == "seed" and (isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 2**63 - 1):
                        raise VideoValidationError("video semantic context named parameter seed is out of range")
                    controls[str(name)] = value

        # The media contract is also projected through a whitelist.  Poster
        # asset_id/source_checksum are lineage-only and must not enter the
        # model prompt, while dimensions/codec/audio mode are useful semantic
        # constraints for a video planner.
        raw_media = as_mapping(media_settings)
        semantic_media: dict[str, Any] = {}
        for key in ("duration_ms", "fps", "width", "height", "codec"):
            if key in raw_media and raw_media[key] is not None:
                value = raw_media[key]
                if key == "codec":
                    if not isinstance(value, str) or value not in {"h264", "h265", "vp9", "av1", "prores", "webm", "other"}:
                        raise VideoValidationError("video semantic context codec is invalid")
                    semantic_media[key] = value
                else:
                    semantic_media[key] = scalar(value, field=f"media_settings.{key}")
        raw_audio = as_mapping(raw_media.get("audio"))
        if raw_audio:
            audio: dict[str, Any] = {}
            for key in ("enabled", "sample_rate_hz", "channels"):
                if key in raw_audio and raw_audio[key] is not None:
                    audio[key] = scalar(raw_audio[key], field=f"media_settings.audio.{key}")
            if "codec" in raw_audio and raw_audio["codec"] is not None:
                codec = raw_audio["codec"]
                if not isinstance(codec, str) or codec not in {"aac", "opus", "pcm", "flac", "none", "other"}:
                    raise VideoValidationError("video semantic context audio codec is invalid")
                audio["codec"] = codec
            if audio:
                semantic_media["audio"] = audio
        raw_poster = as_mapping(raw_media.get("poster"))
        if raw_poster:
            poster: dict[str, Any] = {}
            if "enabled" in raw_poster and raw_poster["enabled"] is not None:
                poster["enabled"] = scalar(raw_poster["enabled"], field="media_settings.poster.enabled")
            if "mode" in raw_poster and raw_poster["mode"] is not None:
                mode = raw_poster["mode"]
                if not isinstance(mode, str) or mode not in {"first_frame", "timestamp", "source_asset"}:
                    raise VideoValidationError("video semantic context poster mode is invalid")
                poster["mode"] = mode
            if "timestamp_ms" in raw_poster and raw_poster["timestamp_ms"] is not None:
                poster["timestamp_ms"] = scalar(raw_poster["timestamp_ms"], field="media_settings.poster.timestamp_ms")
            if poster:
                semantic_media["poster"] = poster

        # A reference's role/type/label are semantic information.  The source
        # ID and checksum are not: they stay in PromptRequest lineage fields
        # (and consequently the request digest) only.
        references: list[dict[str, str]] = []
        if isinstance(bindings, Sequence) and not isinstance(bindings, (str, bytes, bytearray)):
            for index, raw_binding in enumerate(bindings):
                binding = as_mapping(raw_binding)
                role = binding.get("role")
                media_type = binding.get("media_type")
                label = binding.get("label")
                if not isinstance(role, str) or not VIDEO_INPUT_ROLE_RE.fullmatch(role):
                    raise VideoValidationError(f"video semantic context binding[{index}].role is invalid")
                if media_type not in {"image", "video", "audio"}:
                    raise VideoValidationError(f"video semantic context binding[{index}].media_type is invalid")
                if not isinstance(label, str) or not re.fullmatch(r"<(?:Picture|Video|Audio) [1-9][0-9]*>", label):
                    raise VideoValidationError(f"video semantic context binding[{index}].label is invalid")
                references.append({"role": role, "media_type": media_type, "label": label})

        context: dict[str, Any] = {
            "stage_settings": stages,
            "media_settings": semantic_media,
            "references": references,
        }
        if controls:
            context["controls"] = controls
        # No opaque selector/provider/asset values are copied above.  Keep
        # final recursive guards for secrets, paths, checksums, and opaque
        # identifiers in future semantic additions without weakening the
        # explicit allowlist.
        try:
            reject_secret_or_path(context, "video.semantic_llm_context")
        except ValueError as exc:
            raise VideoValidationError("video semantic context contains an unsafe value") from exc
        _reject_model_opaque(context)
        return context

    async def generate_video_prompt(self, scope: ScopeContext, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Generate one typed video prompt and preserve assistant lineage.

        PostgreSQL PromptStore calls enqueue a durable job owned by the worker;
        explicit in-memory fixtures may process directly. A provider outage
        or malformed output therefore fails the plan request rather than
        leaving a synthetic prompt in the durable Video plan table.
        """

        from .llm import PromptRequest, ProviderUnavailable

        natural_request = payload.get("natural_request")
        if not isinstance(natural_request, str) or not natural_request.strip():
            raise VideoValidationError("natural video planning requires natural_request")
        provider_public = payload.get("provider_id") or self.default_provider_id
        model_public = payload.get("model_id") or self.default_model_id
        if not isinstance(provider_public, str) or not isinstance(model_public, str):
            raise VideoWorkflowUnavailable("video LLM provider/model is unavailable")
        provider_id, model_id = self._internal_provider_model(
            provider_public,
            model_public,
            catalog=self._provider_catalog(),
        )
        if provider_id == FAKE_PROVIDER_ID and not self.allow_fake:
            raise VideoWorkflowUnavailable("deterministic fake video LLM is disabled in production")

        refs = payload.get("version_refs")
        if not isinstance(refs, Mapping):
            raise VideoValidationError("natural video plans require version_refs")
        system_version, few_version, output_version = self._requested_versions(refs)
        assets_loader = getattr(self.prompt_store, "assets", None)
        if assets_loader is None or not callable(getattr(assets_loader, "load", None)):
            raise VideoWorkflowUnavailable("configured PromptStore has no versioned asset loader")
        assets = assets_loader.load(
            "video",
            purpose="video_prompt",
            system_version=system_version,
            few_shot_version=few_version,
            output_version=output_version,
        )
        expected_refs = self._version_refs(assets)
        if json.dumps(dict(refs), sort_keys=True, separators=(",", ":")) != json.dumps(expected_refs, sort_keys=True, separators=(",", ":")):
            raise VideoValidationError("video version_refs do not match immutable assistant assets")

        bindings = payload.get("asset_bindings") or ()
        context_assets, context_outputs = self._context_ids(bindings if isinstance(bindings, Sequence) and not isinstance(bindings, (str, bytes)) else ())
        selection = payload.get("workflow_selection") if isinstance(payload.get("workflow_selection"), Mapping) else {}
        named = {}
        for item in selection.get("named_parameters", ()) if isinstance(selection, Mapping) else ():
            if isinstance(item, Mapping) and isinstance(item.get("name"), str):
                named[item["name"]] = item.get("value")
        controls = {key: named[key] for key in ("seed", "strength", "denoise", "variation") if key in named}
        # ``selection`` above is retained by VideoPlan/request-digest only.
        # Provider messages receive an explicit semantic projection with all
        # selector, model, adapter, pipeline, asset, and checksum fields
        # removed.  This also keeps legacy stage/media mappings from leaking
        # opaque IDs through a copied nested object.
        context = self._model_facing_context(
            selection,
            bindings if isinstance(bindings, Sequence) and not isinstance(bindings, (str, bytes)) else (),
            payload.get("media_settings") or {},
        )
        context_json = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        request_text = f"{natural_request.strip()}\n\nGeneration Studio context (typed selectors only):\n{context_json}"
        if len(request_text) > 16_000:
            raise VideoValidationError("video natural request plus typed context is too large")
        llm_request = PromptRequest(
            media="video",
            purpose="video_prompt",
            request=request_text,
            material_bindings=payload.get("material_bindings") or (),
            context_asset_ids=context_assets,
            context_output_version_ids=context_outputs,
            provider_id=provider_id,
            model_id=model_id,
            external_egress_approved=bool(payload.get("external_egress_approved", False)),
            max_cost_micros=payload.get("max_cost_micros"),
            system_instruction_version=system_version,
            few_shot_version=few_version,
            output_format_version=output_version,
            seed=controls.get("seed") if isinstance(controls.get("seed"), int) else None,
            strength=float(controls["strength"]) if isinstance(controls.get("strength"), (int, float)) else None,
            denoise=float(controls["denoise"]) if isinstance(controls.get("denoise"), (int, float)) else None,
            variation=float(controls["variation"]) if isinstance(controls.get("variation"), (int, float)) else None,
            idempotency_key=f"video-llm-{str(payload.get('idempotency_key') or opaque_id('vreq'))}",
        )
        try:
            job = await self.prompt_store.create_job(scope, llm_request)
            if self._uses_durable_prompt_queue():
                processed = await self._wait_for_durable_job(scope, job)
            else:
                processed = await self.prompt_store.process_job(scope, job.job_id, worker_id="wrk_video_prompt")
        except (ProviderUnavailable, VideoWorkflowUnavailable):
            raise VideoWorkflowUnavailable("video LLM provider is unavailable") from None
        except Exception as exc:
            # PromptStore implementations use typed LLM errors, but a missing
            # DB/provider adapter must still fail closed at the Video boundary.
            if exc.__class__.__name__ in {"LLMError", "PromptAssetError", "InvalidProposal", "StaleJobLease"}:
                raise VideoWorkflowUnavailable("video LLM generation failed") from exc
            raise
        if getattr(processed, "status", None) != "succeeded" or not getattr(processed, "draft_id", None):
            raise VideoWorkflowUnavailable("video LLM generation did not produce a typed revision")
        draft = await self.prompt_store.get_draft(scope, processed.draft_id)
        revision_id = getattr(draft, "current_revision_id", None)
        revision = None
        for candidate in getattr(draft, "revisions", ()):
            if candidate.revision_id == revision_id:
                revision = candidate
                break
        if revision is None:
            raise VideoWorkflowUnavailable("video LLM revision provenance is unavailable")
        output = revision.output
        prompt = str(output.positive).strip()
        if not prompt:
            raise VideoValidationError("video LLM returned an empty typed prompt")
        output_checksum = _checksum(output.model_dump(mode="json"))
        bindings = payload.get("asset_bindings") or payload.get("input_bindings") or ()
        context_asset_ids: list[str] = []
        context_output_ids: list[str] = []
        context_refs: list[dict[str, Any]] = []
        for item in bindings if isinstance(bindings, Sequence) and not isinstance(bindings, (str, bytes, bytearray)) else ():
            if not isinstance(item, Mapping):
                continue
            source_type = str(item.get("source_type") or ("asset" if item.get("asset_id") else "output_version"))
            source_id = str(item.get("source_id") or item.get("asset_id") or item.get("output_version_id") or "")
            if not source_id:
                continue
            role = str(item.get("role") or "reference")
            context_role = "reference" if role in {"first_frame", "last_frame", "reference_picture", "reference_video"} else ("source" if role == "reference_audio" else "control")
            context_refs.append({"source_type": source_type, "source_id": source_id, "role": context_role})
            (context_asset_ids if source_type == "asset" else context_output_ids).append(source_id)
        provenance = {
            "source": "generated",
            "prompt_generation_job_id": processed.job_id,
            "prompt_draft_id": draft.draft_id,
            "prompt_revision_id": revision.revision_id,
            "parent_prompt_revision_id": revision.parent_revision_id,
            "input_checksum": revision.input_checksum,
            "output_checksum": output_checksum,
            "provider_id": provider_public,
            "model_id": model_public,
            "raw_output_ref": {"source_type": "prompt_revision", "source_id": revision.revision_id, "checksum": output_checksum},
            "context_asset_ids": tuple(dict.fromkeys(context_asset_ids)),
            "context_output_version_ids": tuple(dict.fromkeys(context_output_ids)),
            "context_refs": tuple(context_refs),
        }
        return {
            "prompt": prompt,
            "provider_id": provider_public,
            "model_id": model_public,
            "version_refs": expected_refs,
            "prompt_provenance": provenance,
            # Durable store only; this typed PromptOutput snapshot is never
            # included in the public VideoPlan provenance DTO.
            "prompt_output_json": output.model_dump(mode="json"),
            # Internal audit only; never exposed on VideoPlan/contract DTO.
            "prompt_provenance_internal": {"simulation_only": provider_public == "llp_fake_local", "raw_output_source": "prompt_store"},
        }


class VideoWorkflowRegistry(Protocol):
    async def resolve_video_selector(self, scope: ScopeContext, selector_id: str, *, workflow_version_id: str | None = None, model_id: str | None = None, adapter_id: str | None = None) -> VideoWorkflowSelector: ...


class InMemoryVideoWorkflowRegistry:
    """Explicit fake registry; unregistered selectors fail closed."""

    def __init__(self) -> None:
        self._selectors: dict[tuple[str, str, str], VideoWorkflowSelector] = {}

    def register(self, selector: VideoWorkflowSelector, *, workspace_id: str, project_id: str) -> None:
        self._selectors[(workspace_id, project_id, selector.selector_id)] = selector

    async def resolve_video_selector(self, scope: ScopeContext, selector_id: str, *, workflow_version_id: str | None = None, model_id: str | None = None, adapter_id: str | None = None) -> VideoWorkflowSelector:
        item = self._selectors.get((scope.workspace_id, scope.project_id or "", selector_id))
        if item is None or not item.verified:
            raise VideoWorkflowUnavailable("video workflow selector is not verified")
        if workflow_version_id is not None and item.workflow_version_id != workflow_version_id:
            raise VideoWorkflowUnavailable("workflow selector mismatch")
        if model_id is not None and item.model_id != model_id:
            raise VideoWorkflowUnavailable("model selector mismatch")
        if adapter_id is not None and item.adapter_id != adapter_id:
            raise VideoWorkflowUnavailable("adapter selector mismatch")
        return item


class PostgresVideoWorkflowRegistry:
    """Scoped read-only registry adapter for production video selection."""

    def __init__(self, session_factory: Any, *, allowed_selector_ids: Iterable[str] = ()) -> None:
        self.session_factory = session_factory
        self.allowed_selector_ids = set(allowed_selector_ids)

    async def list_capabilities(
        self,
        scope: ScopeContext,
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Hydrate only scoped, durable capability evidence.

        Capability rows are the production source of truth for the selector
        matrix.  The API must not manufacture a capability list when the
        PostgreSQL registry is configured; an empty result is explicit
        ``unverified``/not-ready evidence rather than a fake Ready state.
        """

        from .models import VideoCapabilityRecord

        page_size = max(1, min(int(limit), 100))
        async with self.session_factory() as session:
            query = (
                select(VideoCapabilityRecord)
                .where(
                    VideoCapabilityRecord.workspace_id == scope.workspace_id,
                    VideoCapabilityRecord.project_id == scope.project_id,
                )
                .order_by(VideoCapabilityRecord.id)
                .limit(page_size + 1)
            )
            if cursor:
                query = query.where(VideoCapabilityRecord.id > cursor)
            rows = list((await session.scalars(query)).all())
        selected = rows[:page_size]
        return [
            {
                "video_capability_id": row.id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "name": row.name,
                "label": row.label,
                "kind": row.kind,
                "enabled": bool(row.enabled),
                "verification": row.verification,
                "workflow_selector_ids": list(row.workflow_selector_ids_json or ()),
                "workflow_version_ids": list(row.workflow_version_ids_json or ()),
                "render_profile_ids": list(row.render_profile_ids_json or ()),
                "generation_model_ids": list(row.generation_model_ids_json or ()),
                "adapter_ids": list(row.adapter_ids_json or ()),
                "pipeline_preset_ids": list(row.pipeline_preset_ids_json or ()),
                "supported_binding_roles": list(row.supported_binding_roles_json or ()),
                "observed_at": row.observed_at,
            }
            for row in selected
        ], (selected[-1].id if len(rows) > len(selected) and selected else None)

    async def list_profiles(
        self,
        scope: ScopeContext,
        *,
        limit: int = 100,
        cursor: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Hydrate scoped profile rows for Desktop/Mobile shared selectors."""

        from .models import VideoProfileRecord

        page_size = max(1, min(int(limit), 100))
        async with self.session_factory() as session:
            query = (
                select(VideoProfileRecord)
                .where(
                    VideoProfileRecord.workspace_id == scope.workspace_id,
                    VideoProfileRecord.project_id == scope.project_id,
                )
                .order_by(VideoProfileRecord.id)
                .limit(page_size + 1)
            )
            if cursor:
                query = query.where(VideoProfileRecord.id > cursor)
            rows = list((await session.scalars(query)).all())
        selected = rows[:page_size]
        items: list[dict[str, Any]] = []
        for row in selected:
            item: dict[str, Any] = {
                "video_profile_id": row.id,
                "workspace_id": row.workspace_id,
                "project_id": row.project_id,
                "label": row.label,
                "purpose": row.purpose,
                "workflow_selector_id": row.workflow_selector_id,
                "workflow_version_id": row.workflow_version_id,
                "render_profile_id": row.render_profile_id,
                "generation_model_ids": list(row.generation_model_ids_json or ()),
                "adapter_ids": list(row.adapter_ids_json or ()),
                "pipeline_preset_ids": list(row.pipeline_preset_ids_json or ()),
                "supported_binding_roles": list(row.supported_binding_roles_json or ()),
                "supported_codecs": list(row.supported_codecs_json or ()),
                "supports_audio": bool(row.supports_audio),
                "supports_poster": bool(row.supports_poster),
                "verification": row.verification,
                "enabled": bool(row.enabled),
                "created_at": row.created_at,
            }
            # Resolve optional H3/mode/default fields through this exact
            # profile binding.  A capability belonging to another profile
            # must never leak into the public profile projection.
            if bool(row.enabled) and row.verification == "verified":
                try:
                    selector = await self.resolve_video_selector(
                        scope,
                        str(row.workflow_selector_id),
                        workflow_version_id=str(row.workflow_version_id),
                        model_id=(str(row.generation_model_ids_json[0]) if row.generation_model_ids_json else None),
                        adapter_id=(str(row.adapter_ids_json[0]) if row.adapter_ids_json else None),
                    )
                except (VideoWorkflowUnavailable, ValueError, TypeError):
                    selector = None
                evidence = selector.evidence if selector is not None and isinstance(selector.evidence, Mapping) else {}
                if selector is not None and evidence.get("profile_id") == row.id:
                    if evidence.get("native_h3") is True:
                        item["native_h3"] = True
                    if evidence.get("native_h3") is True:
                        item["h3_denoise_fixed"] = 1.0
                    if isinstance(evidence.get("h3_mode"), str) and evidence["h3_mode"].upper() in VIDEO_H3_MODES:
                        item["mode"] = evidence["h3_mode"].upper()
                    capability_ids = evidence.get("capability_ids")
                    if isinstance(capability_ids, (list, tuple)) and capability_ids:
                        item["capability_ids"] = [str(value) for value in capability_ids]
                    defaults = evidence.get("defaults")
                    if isinstance(defaults, Mapping) and defaults:
                        item["defaults"] = dict(defaults)
            items.append(item)
        return items, (selected[-1].id if len(rows) > len(selected) and selected else None)

    async def resolve_video_selector(self, scope: ScopeContext, selector_id: str, *, workflow_version_id: str | None = None, model_id: str | None = None, adapter_id: str | None = None) -> VideoWorkflowSelector:
        from .models import RenderProfileRecord, VideoCapabilityRecord, VideoProfileRecord, WorkflowCapability, WorkflowDefinition, WorkflowVersion

        if not re.fullmatch(r"^wsl_[A-Za-z0-9_-]{8,160}$", selector_id):
            raise VideoWorkflowUnavailable("video workflow selector is malformed")
        if self.allowed_selector_ids and selector_id not in self.allowed_selector_ids:
            raise VideoWorkflowUnavailable("video workflow selector is not allowlisted")
        if workflow_version_id is not None and not WORKFLOW_ID.fullmatch(workflow_version_id):
            raise VideoWorkflowUnavailable("video workflow version is malformed")
        async with self.session_factory() as session:
            profile_query = select(VideoProfileRecord).where(
                VideoProfileRecord.workspace_id == scope.workspace_id,
                VideoProfileRecord.project_id == scope.project_id,
                VideoProfileRecord.workflow_selector_id == selector_id,
            )
            if workflow_version_id is not None:
                profile_query = profile_query.where(VideoProfileRecord.workflow_version_id == workflow_version_id)
            profile_rows = list((await session.scalars(profile_query.order_by(VideoProfileRecord.id))).all())
            capability_rows = list((await session.scalars(select(VideoCapabilityRecord).where(VideoCapabilityRecord.workspace_id == scope.workspace_id, VideoCapabilityRecord.project_id == scope.project_id))).all())
        profiles = [item for item in profile_rows if bool(item.enabled) and item.verification == "verified"]
        if not profiles:
            raise VideoWorkflowUnavailable("video render profile is not verified")
        profile = profiles[0]
        resolved_workflow_version_id = workflow_version_id or str(profile.workflow_version_id or "")
        if not WORKFLOW_ID.fullmatch(resolved_workflow_version_id):
            raise VideoWorkflowUnavailable("video workflow version is not verified")
        async with self.session_factory() as session:
            row = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == resolved_workflow_version_id, WorkflowVersion.workspace_id == scope.workspace_id, WorkflowVersion.project_id == scope.project_id).with_for_update())
            runtime_smoke_row = None
            if row is not None:
                runtime_smoke_row = await session.scalar(
                    select(WorkflowCapability).where(
                        WorkflowCapability.workflow_version_id == resolved_workflow_version_id,
                        WorkflowCapability.capability == "runtime_smoke",
                        WorkflowCapability.available.is_(True),
                    )
                )
            definition_row = None
            render_row = await session.scalar(select(RenderProfileRecord).where(
                RenderProfileRecord.id == profile.render_profile_id,
                RenderProfileRecord.workspace_id == scope.workspace_id,
                RenderProfileRecord.project_id == scope.project_id,
            ))
            definition_id = getattr(row, "definition_id", None) if row is not None else None
            if isinstance(definition_id, str) and definition_id:
                definition_row = await session.scalar(
                    select(WorkflowDefinition).where(
                        WorkflowDefinition.id == definition_id,
                        WorkflowDefinition.workspace_id == scope.workspace_id,
                        WorkflowDefinition.project_id == scope.project_id,
                    )
                )
            native_official_source = None
            native_definition = getattr(row, "studio_definition_json", None)
            native_bindings = native_definition.get("runtime_bindings") if isinstance(native_definition, Mapping) else None
            turbo_source = None
            turbo_source_profiles = []
            if isinstance(native_bindings, Mapping) and any(str(key).startswith("turbo_") for key in native_bindings):
                from .h3_turbo_registry import TURBO_BINDING_KEYS
                from .h3_video_vae import resolve_official_native_source
                if set(native_bindings) != TURBO_BINDING_KEYS:
                    raise VideoWorkflowUnavailable("invalid Turbo registry bindings")
                try:
                    turbo_source = await resolve_official_native_source(session, scope,
                        workflow_version_id=native_bindings["turbo_source_workflow_version_id"],
                        render_profile_id=native_bindings["turbo_source_render_profile_id"],
                        expected_hash=native_bindings["turbo_source_graph_hash"])
                    turbo_source_profiles = list((await session.scalars(select(VideoProfileRecord).where(
                        VideoProfileRecord.workspace_id == scope.workspace_id,
                        VideoProfileRecord.project_id == scope.project_id,
                        VideoProfileRecord.workflow_version_id == native_bindings["turbo_source_workflow_version_id"],
                        VideoProfileRecord.render_profile_id == native_bindings["turbo_source_render_profile_id"],
                    ))).all())
                except (ValueError, TypeError, KeyError) as exc:
                    raise VideoWorkflowUnavailable("Turbo certified source is unavailable") from exc
            if isinstance(native_bindings, Mapping) and "native_h3_official_workflow_version_id" in native_bindings:
                from .h3_video_vae import resolve_official_native_source
                try:
                    native_official_source = await resolve_official_native_source(session, scope,
                        workflow_version_id=native_bindings.get("native_h3_official_workflow_version_id"),
                        render_profile_id=native_bindings.get("native_h3_official_render_profile_id"),
                        expected_hash=native_bindings.get("native_h3_official_graph_hash"))
                except (ValueError, TypeError, KeyError) as exc:
                    raise VideoWorkflowUnavailable("native H3 official source is unavailable") from exc
        if row is None or not bool(row.immutable):
            raise VideoWorkflowUnavailable("video workflow version is not verified")
        runtime_smoke_evidence = getattr(runtime_smoke_row, "evidence_json", None)
        if not isinstance(runtime_smoke_evidence, Mapping):
            runtime_smoke_evidence = None
        selected_model = model_id
        if selected_model is None and profile.generation_model_ids_json:
            selected_model = str(profile.generation_model_ids_json[0])
        if selected_model is None or not re.fullmatch(r"^gmd_[A-Za-z0-9_-]{8,160}$", selected_model):
            raise VideoWorkflowUnavailable("video generation model is not verified")
        allowed_models = {str(value) for value in (profile.generation_model_ids_json or ())}
        if allowed_models and selected_model not in allowed_models:
            raise VideoWorkflowUnavailable("video generation model is not enabled for this profile")
        selected_adapter = adapter_id or (str((profile.adapter_ids_json or ())[0]) if profile.adapter_ids_json else "wad_default_video")
        if not re.fullmatch(r"^wad_[A-Za-z0-9_-]{8,160}$", selected_adapter):
            raise VideoWorkflowUnavailable("video adapter is not verified")
        allowed_adapters = {str(value) for value in (profile.adapter_ids_json or ())}
        if allowed_adapters and selected_adapter not in allowed_adapters:
            raise VideoWorkflowUnavailable("video adapter is not enabled for this profile")
        capabilities: set[str] = set()
        capability_ids: list[str] = []
        capability_evidence: list[dict[str, Any]] = []
        for capability in capability_rows:
            if not bool(capability.enabled) or capability.verification != "verified":
                continue
            selectors = {str(value) for value in (capability.workflow_selector_ids_json or ())}
            versions = {str(value) for value in (capability.workflow_version_ids_json or ())}
            if not selectors or selector_id not in selectors:
                continue
            if not versions or resolved_workflow_version_id not in versions:
                continue
            profiles_for_capability = {str(value) for value in (capability.render_profile_ids_json or ())}
            if not profiles_for_capability or profile.render_profile_id not in profiles_for_capability:
                continue
            models_for_capability = {str(value) for value in (capability.generation_model_ids_json or ())}
            if not models_for_capability or selected_model not in models_for_capability:
                continue
            adapters_for_capability = {str(value) for value in (capability.adapter_ids_json or ())}
            if not adapters_for_capability or selected_adapter not in adapters_for_capability:
                continue
            capabilities.add(str(capability.name))
            capability_ids.append(str(capability.id))
            capability_evidence.append(
                {
                    "video_capability_id": str(capability.id),
                    "name": str(capability.name),
                    "supported_binding_roles": list(capability.supported_binding_roles_json or ()),
                }
            )
        supported_roles = list(profile.supported_binding_roles_json or ())
        evidence = {
            "source": "postgres_workflow_registry",
            "profile_id": profile.id,
            "video_profile_id": profile.id,
            "workflow_selector_id": selector_id,
            "workflow_version_id": resolved_workflow_version_id,
            "render_profile_id": profile.render_profile_id,
            "generation_model_id": selected_model,
            "adapter_id": selected_adapter,
            "workflow_immutable": True,
            "workflow_hash": getattr(row, "definition_hash", None),
            "compiled_graph_hash": getattr(row, "compiled_graph_hash", None),
            "supported_binding_roles": supported_roles,
            "supported_codecs": list(profile.supported_codecs_json or ()),
            "supports_audio": bool(profile.supports_audio),
            "supports_poster": bool(profile.supports_poster),
            "capabilities": sorted(capabilities),
            "capability_ids": capability_ids,
            "capability_evidence": capability_evidence,
        }
        runtime_bindings: Mapping[str, Any] | None = None
        immutable_definition = getattr(row, "studio_definition_json", None)
        immutable_bindings = immutable_definition.get("runtime_bindings") if isinstance(immutable_definition, Mapping) else None
        definition_runtime = getattr(definition_row, "runtime_bindings", None)
        if isinstance(immutable_bindings, Mapping) and ("video_vae_id" in immutable_bindings or "feihou" in immutable_bindings):
            runtime_bindings = immutable_bindings
        elif isinstance(definition_runtime, Mapping):
            runtime_bindings = definition_runtime
        if runtime_bindings is None:
            definition_payload = getattr(definition_row, "capability_json", None)
            if isinstance(definition_payload, Mapping) and isinstance(definition_payload.get("runtime_bindings"), Mapping):
                runtime_bindings = definition_payload["runtime_bindings"]
        if runtime_bindings is None:
            semantic_payload = getattr(row, "studio_definition_json", None)
            if isinstance(semantic_payload, Mapping) and isinstance(semantic_payload.get("runtime_bindings"), Mapping):
                runtime_bindings = semantic_payload["runtime_bindings"]
        if runtime_bindings is None and isinstance(getattr(row, "runtime_bindings", None), Mapping):
            runtime_bindings = getattr(row, "runtime_bindings")
        if runtime_bindings is None:
            version_definition = getattr(row, "studio_definition_json", None)
            if isinstance(version_definition, Mapping) and isinstance(version_definition.get("runtime_bindings"), Mapping):
                runtime_bindings = version_definition["runtime_bindings"]
        compiled_graph = getattr(row, "compiled_graph_json", None)
        if isinstance(runtime_bindings, Mapping) and isinstance(runtime_bindings.get("feihou"), Mapping):
            from .comfy import comfy_unet_model_id
            from .h3_feihou_registry import ADAPTER_ID, MODELS, ROLES, validate_feihou_dependencies
            pin = runtime_bindings["feihou"]
            filename = pin.get("model_name")
            variants = {
                "FeiHou_MiniMax-H3_Remix_v0.6_int8_convrot_v2.safetensors": "v0.6-int8-convrot-v2",
                "FeiHou_MiniMax-H3_Remix_v0.6.safetensors": "v0.6-bf16",
            }
            render_proof = getattr(render_row, "evidence_json", None)
            fingerprints = render_proof.get("dependency_fingerprints") if isinstance(render_proof, Mapping) else None
            compiled_hash = getattr(row, "compiled_graph_hash", None)
            if (set(runtime_bindings) != {"feihou"} or filename not in variants
                    or filename not in MODELS.values() or selected_model != comfy_unet_model_id(filename)
                    or selected_adapter != ADAPTER_ID or supported_roles != ROLES
                    or not isinstance(render_proof, Mapping) or render_proof.get("source") != "feihou_runtime"
                    or render_proof.get("selector_id") != selector_id
                    or not isinstance(fingerprints, Mapping)
                    or not isinstance(runtime_smoke_evidence, Mapping)
                    or runtime_smoke_evidence.get("status") != "verified"
                    or not _feihou_smoke_graph_matches(compiled_graph, compiled_hash, runtime_smoke_evidence)
                    or render_proof.get("output_sha256") != runtime_smoke_evidence.get("output_sha256")
                    or not HEX64.fullmatch(str(render_proof.get("output_sha256") or ""))):
                raise VideoWorkflowUnavailable("FeiHou model pin is invalid")
            try:
                validate_feihou_dependencies(fingerprints, variants[filename])
            except ValueError as exc:
                raise VideoWorkflowUnavailable("FeiHou dependency evidence is invalid") from exc
            evidence["feihou"] = True
            evidence["feihou_model"] = variants[filename]
            evidence["feihou_file_identities"] = copy.deepcopy(fingerprints["file_identities"])
            typed_roles = []
            for role in supported_roles:
                if isinstance(role, str) and re.fullmatch(r"reference_(picture|video|audio)_[1-9][0-9]*", role):
                    kind = "image" if role.startswith("reference_picture_") else "video" if role.startswith("reference_video_") else "audio"
                    typed_roles.append({"role": role, "media": kind})
                else:
                    typed_roles.append(role)
            evidence["supported_binding_roles"] = typed_roles
        from .h3_video_vae import OFFICIAL, video_vae_filename
        video_vae_id = runtime_bindings.get("video_vae_id", OFFICIAL) if isinstance(runtime_bindings, Mapping) else OFFICIAL
        try:
            video_vae_filename(video_vae_id)
        except ValueError as exc:
            raise VideoWorkflowUnavailable("invalid certified H3 video VAE") from exc
        pika_mode = runtime_bindings.get("pika_h3_mode") if isinstance(runtime_bindings, Mapping) else None
        if video_vae_id != OFFICIAL:
            try:
                actual_source_hash = hashlib.sha256(json.dumps(compiled_graph, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            except (TypeError, ValueError) as exc:
                raise VideoWorkflowUnavailable("H3 video VAE source graph is invalid") from exc
            if actual_source_hash != getattr(row, "compiled_graph_hash", None):
                raise VideoWorkflowUnavailable("H3 video VAE source hash mismatch")
            # Only the operator's independently rechecked proof certifies the
            # loaded weight. A successful smoke or enum alone is insufficient.
            render_evidence = getattr(render_row, "evidence_json", None)
            relay_variant = isinstance(runtime_bindings, Mapping) and "candidate_recipe_id" in runtime_bindings
            native_variant = native_official_source is not None
            proof = render_evidence.get("h3_vae_runtime_proof" if relay_variant or native_variant else "pika_runtime_proof") if isinstance(render_evidence, Mapping) else None
            from .pika_h3_flex import SEAMLESS_VAE_SHA256
            if relay_variant or native_variant:
                from .h3_vae_runtime_proof import validate_h3_vae_proof
                proof_mode = "T2VA" if relay_variant else runtime_bindings.get("native_h3_mode")
                if (runtime_bindings is not immutable_bindings or getattr(render_row, "enabled", False) is not True
                        or getattr(render_row, "verification", None) != "verified"
                        or getattr(render_row, "workflow_version_id", None) != resolved_workflow_version_id
                        or not isinstance(runtime_smoke_evidence, Mapping)
                        or not validate_h3_vae_proof(proof, smoke=runtime_smoke_evidence, mode=proof_mode,
                            video_vae_id=video_vae_id, workflow_version_id=resolved_workflow_version_id,
                            render_profile_id=str(profile.render_profile_id), source_hash=str(getattr(row, "compiled_graph_hash", "")))):
                    raise VideoWorkflowUnavailable("H3 video VAE profile lacks matching runtime proof")
                if native_variant:
                    roles = render_evidence.get("h3_vae_proven_roles")
                    valid_roles = {"T2VA": set(), "I2VA": {"first_frame"}, "L2VA": {"last_frame"}, "FL2VA": {"first_frame", "last_frame"}}
                    if (not isinstance(roles, list) or any(not isinstance(role, str) for role in roles)
                            or len(roles) != len(set(roles)) or set(roles) != set(supported_roles)
                            or (proof_mode == "RF2VA" and (not roles or not set(roles) <= {"reference_picture", "reference_video", "reference_audio"}))
                            or (proof_mode != "RF2VA" and set(roles) != valid_roles.get(proof_mode))):
                        raise VideoWorkflowUnavailable("native H3 video VAE role proof mismatch")
            elif (runtime_bindings is not immutable_bindings or pika_mode is None or not isinstance(proof, Mapping)
                    or not re.fullmatch(r"[0-9a-f]{64}", str(getattr(row, "compiled_graph_hash", "")))
                    or not re.fullmatch(r"[0-9a-f]{64}", str(proof.get("provider_graph_hash") or ""))
                    or not re.fullmatch(r"[0-9a-f]{64}", str(proof.get("output_sha256") or ""))
                    or not isinstance(proof.get("prompt_id"), str) or not proof.get("prompt_id")
                    or getattr(render_row, "enabled", False) is not True
                    or getattr(render_row, "verification", None) != "verified"
                    or getattr(render_row, "workflow_version_id", None) != resolved_workflow_version_id
                    or proof.get("video_vae_id") != video_vae_id
                    or proof.get("video_vae_sha256") != SEAMLESS_VAE_SHA256
                    or proof.get("graph_hash") != getattr(row, "compiled_graph_hash", None)
                    or proof.get("mode") != pika_mode
                    or not isinstance(runtime_smoke_evidence, Mapping)
                    or runtime_smoke_evidence.get("status") != "verified"
                    or runtime_smoke_evidence.get("source_hash") != getattr(row, "compiled_graph_hash", None)
                    or proof.get("output_sha256") != runtime_smoke_evidence.get("output_sha256")
                    or proof.get("provider_graph_hash") != runtime_smoke_evidence.get("provider_graph_hash")
                    or proof.get("prompt_id") != runtime_smoke_evidence.get("prompt_id")):
                raise VideoWorkflowUnavailable("H3 video VAE profile lacks matching runtime proof")
        candidate_contract = None
        if isinstance(runtime_bindings, Mapping) and any(str(k).startswith("candidate_") for k in runtime_bindings):
            from .h3_relay import BASE_RECIPE_ID, RELAY_RECIPE_IDS, validate_candidate_metadata, validate_relay_candidate
            from .comfy import comfy_unet_model_id
            recipe, method = runtime_bindings.get("candidate_recipe_id"), runtime_bindings.get("candidate_generation_method")
            try:
                from .h3_pika_relay import (RECIPE_ID as PIKA_RELAY_RECIPE_ID,
                    validate_candidate_metadata as validate_pika_relay_metadata,
                    validate_pika_relay_candidate)
                if recipe == PIKA_RELAY_RECIPE_ID:
                    if video_vae_id != "official":
                        raise ValueError("Pika Relay requires official VAE")
                    validate_pika_relay_metadata(dict(runtime_bindings), recipe_id=recipe, method=method)
                    validate_pika_relay_candidate(compiled_graph, recipe_id=recipe, method=method)
                else:
                    if recipe not in (*RELAY_RECIPE_IDS, BASE_RECIPE_ID) or method not in ("h3", "h3_fast_tail"):
                        raise ValueError("unsupported candidate")
                    validate_candidate_metadata(dict(runtime_bindings), recipe_id=recipe, method=method, video_vae_id=video_vae_id)
                    validate_relay_candidate(compiled_graph, recipe_id=recipe, method=method, video_vae_id=video_vae_id)
                if supported_roles or selected_model != comfy_unet_model_id(compiled_graph["1"]["inputs"]["unet_name"]):
                    raise ValueError("candidate profile mismatch")
            except (ValueError, TypeError, KeyError) as exc:
                raise VideoWorkflowUnavailable("H3 candidate profile does not match its certified contract") from exc
            candidate_contract = {"recipe_id": recipe, "generation_method": method, "relay_hires": recipe in RELAY_RECIPE_IDS or recipe == PIKA_RELAY_RECIPE_ID, "variant_group": "h3_t2va_960x544_124f", "verified_canvas": {"width": 960, "height": 544, "frame_count": 124, "fps": 24, "final_width": 960 * runtime_bindings["candidate_canvas"]["scale"], "final_height": 544 * runtime_bindings["candidate_canvas"]["scale"]}}
            evidence["h3_candidate"] = candidate_contract
            evidence["h3_mode"] = "T2VA"
        if selected_adapter.startswith("wad_local_"):
            if not isinstance(runtime_bindings, Mapping):
                raise VideoWorkflowUnavailable("local video runtime bindings are unavailable")
            try:
                local_adapter = LocalVideoAdapterId(str(runtime_bindings.get("video_adapter_id", "")))
            except ValueError as exc:
                raise VideoWorkflowUnavailable("local video adapter evidence is unavailable") from exc
            if local_adapter.value != selected_adapter:
                raise VideoWorkflowUnavailable("local video adapter does not match the verified profile adapter")
            local_spec = get_local_video_adapter_spec(local_adapter)
            local_supported_roles, local_required_roles, local_input_roles = _project_local_runtime_roles(
                runtime_bindings,
                compiled_graph if isinstance(compiled_graph, Mapping) else None,
                profile.supported_binding_roles_json or (),
                local_spec,
            )
            supported_roles = local_supported_roles
            evidence["supported_binding_roles"] = supported_roles
            local_options = project_wan_local_lora_options(runtime_bindings, adapter_id=local_adapter)
            try:
                local_sampling_controls = project_local_sampling_controls(runtime_bindings, adapter_id=local_adapter)
            except LocalVideoAdapterError as exc:
                raise VideoWorkflowUnavailable("local video sampling controls are invalid") from exc
            local_defaults: dict[str, Any] = {}
            shape_proof = runtime_bindings.get("shape_proof")
            if isinstance(shape_proof, Mapping):
                for key in ("width", "height", "length", "frame_count", "fps"):
                    value = shape_proof.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        local_defaults["frame_count" if key == "length" else key] = value
            if not local_defaults and isinstance(compiled_graph, Mapping):
                local_node = next(
                    (
                        node for node in compiled_graph.values()
                        if isinstance(node, Mapping)
                        and str(node.get("class_type")) in {"WanImageToVideo", "WanFirstLastFrameToVideo", "WanSoundImageToVideo", "LTXVImgToVideo"}
                    ),
                    None,
                )
                inputs = local_node.get("inputs") if isinstance(local_node, Mapping) else None
                if isinstance(inputs, Mapping):
                    for key in ("width", "height", "length"):
                        value = inputs.get(key)
                        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                            local_defaults["frame_count" if key == "length" else key] = value
            evidence["local_video_adapter"] = {
                "video_adapter_id": local_adapter.value,
                "width_multiple": local_spec.width_multiple,
                "height_multiple": local_spec.height_multiple,
                "frame_multiple": local_spec.frame_multiple,
                "frame_remainder": local_spec.frame_remainder,
                "required_binding_roles": local_required_roles,
                "input_roles": local_input_roles,
                "lora_options": [
                    {"id": item.adapter_id, "label": item.label, "stages": [stage.value for stage in item.stages]}
                    for item in local_options
                ],
                # This is a sanitized projection used for later request
                # validation; it contains no root path or filename enum.
                "wan_lora_root_verified": bool(local_options),
            }
            if local_sampling_controls:
                evidence["local_sampling_controls"] = local_sampling_controls
                evidence["local_video_adapter"]["local_sampling_controls"] = local_sampling_controls
            evidence["local_video_adapter_id"] = local_adapter.value
            if local_defaults:
                evidence["defaults"] = {**(evidence.get("defaults") or {}), **local_defaults}
        # The provisioned H3 I2VA profile is intentionally first-frame-only.
        # Store the mode as registry evidence only after the immutable
        # workflow itself proves a native H3 conditioning node.  Role shape
        # by itself is insufficient because a future non-H3 I2V adapter may
        # also accept a first frame.
        native_h3 = isinstance(compiled_graph, Mapping) and any(
            isinstance(node, Mapping)
            and str(node.get("class_type")) in {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"}
            for node in compiled_graph.values()
        )
        if not native_h3 and isinstance(runtime_bindings, Mapping) and "video_vae_id" in runtime_bindings:
            raise VideoWorkflowUnavailable("H3 video VAE metadata requires a native H3 graph")
        if video_vae_id != OFFICIAL and native_official_source is not None:
            from .h3_video_vae import validate_native_vae_variant
            if set(runtime_bindings or {}) != {"video_vae_id", "native_h3_mode", "native_h3_official_workflow_version_id", "native_h3_official_render_profile_id", "native_h3_official_graph_hash"}:
                raise VideoWorkflowUnavailable("native H3 video VAE metadata is invalid")
            try:
                validate_native_vae_variant(compiled_graph, native_official_source.compiled_graph_json,
                    official_graph_hash=runtime_bindings["native_h3_official_graph_hash"],
                    mode=runtime_bindings["native_h3_mode"], video_vae_id=video_vae_id)
            except (ValueError, TypeError, KeyError) as exc:
                raise VideoWorkflowUnavailable("native H3 video VAE source is invalid") from exc
            evidence["h3_mode"] = runtime_bindings["native_h3_mode"]
            official_video_id = render_evidence.get("native_h3_official_video_profile_id")
            if isinstance(official_video_id, str) and official_video_id:
                evidence["native_vae_lineage"] = {
                    "official_video_profile_id": official_video_id,
                    "official_workflow_id": runtime_bindings["native_h3_official_workflow_version_id"],
                    "official_render_id": runtime_bindings["native_h3_official_render_profile_id"],
                    "official_graph_hash": runtime_bindings["native_h3_official_graph_hash"],
                    "mode": runtime_bindings["native_h3_mode"],
                }
        elif video_vae_id != OFFICIAL and candidate_contract is None and set(runtime_bindings or {}) != {"pika_h3_mode", "video_vae_id"}:
            raise VideoWorkflowUnavailable("H3 video VAE metadata is invalid")
        if native_h3:
            evidence["native_h3"] = True
            evidence["video_vae_id"] = video_vae_id
            h3_node = next(
                (
                    node
                    for node in compiled_graph.values()
                    if isinstance(node, Mapping)
                    and str(node.get("class_type")) in {"MiniMaxH3ImageToVideo", "MiniMaxH3ReferenceToVideo"}
                ),
                None,
            )
            h3_inputs = h3_node.get("inputs") if isinstance(h3_node, Mapping) else None
            if isinstance(h3_inputs, Mapping):
                try:
                    from .h3_execution import H3_FPS, H3ExecutionError, normalize_h3_video_canvas

                    native_fps = float(H3_FPS)
                except (ImportError, AttributeError, TypeError, ValueError):
                    native_fps = None
                # 通常Videoは empty AV latent から全scheduleで生成する。
                defaults: dict[str, Any] = {"denoise": 1.0}
                for key in ("width", "height", "length"):
                    value = h3_inputs.get(key)
                    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                        defaults["frame_count" if key == "length" else key] = value
                if candidate_contract is None and "width" in defaults and "height" in defaults:
                    try:
                        defaults["width"], defaults["height"] = normalize_h3_video_canvas(defaults["width"], defaults["height"])
                    except H3ExecutionError as exc:
                        raise VideoWorkflowUnavailable("H3 profile default canvas is unavailable") from exc
                if native_fps is not None and native_fps > 0:
                    defaults["fps"] = native_fps
                    if isinstance(defaults.get("frame_count"), int):
                        defaults["duration_ms"] = int(round(defaults["frame_count"] * 1000.0 / native_fps))
                if profile.supported_codecs_json:
                    defaults["codec"] = str(profile.supported_codecs_json[0])
                defaults["audio"] = bool(profile.supports_audio)
                defaults["poster_enabled"] = bool(profile.supports_poster)
                if defaults:
                    evidence["defaults"] = defaults
        if pika_mode is not None:
            from .pika_h3_flex import validate_pika_profile
            try:
                pika_contract = validate_pika_profile(compiled_graph, str(pika_mode), supported_roles, selected_model, video_vae_id=video_vae_id)
            except (TypeError, ValueError, KeyError) as exc:
                raise VideoWorkflowUnavailable("Pika profile does not match its fixed graph contract") from exc
            evidence["pika_h3"] = pika_contract
            evidence["h3_mode"] = str(pika_mode)
        if native_h3 and h3_node.get("class_type") == "MiniMaxH3ImageToVideo" and {str(role) for role in supported_roles} == {"first_frame"} and "image_to_video" in capabilities:
            evidence["h3_mode"] = "I2VA"
        if turbo_source is not None:
            from .h3_turbo_registry import validate_turbo_registry_contract
            try:
                if (getattr(render_row, "enabled", False) is not True
                        or getattr(render_row, "verification", None) != "verified"
                        or getattr(render_row, "workflow_version_id", None) != resolved_workflow_version_id):
                    raise ValueError("Turbo render profile is not verified")
                matches = [item for item in turbo_source_profiles
                    if getattr(item, "enabled", False) is True and getattr(item, "verification", None) == "verified"
                    and list(getattr(item, "supported_binding_roles_json", None) or ()) == supported_roles
                    and selected_model in (getattr(item, "generation_model_ids_json", None) or ())]
                if len(matches) != 1:
                    raise ValueError("Turbo source profile is absent or ambiguous")
                evidence.update(validate_turbo_registry_contract(workflow=row, source=turbo_source,
                    source_profile=matches[0],
                    source_render_profile_id=native_bindings["turbo_source_render_profile_id"],
                    selector_id=selector_id, render_profile_id=str(profile.render_profile_id),
                    profile_id=str(profile.id), model_id=selected_model, roles=supported_roles))
            except (ValueError, TypeError, KeyError) as exc:
                raise VideoWorkflowUnavailable("Turbo registry evidence is invalid") from exc
        # FL2VA promotion is receipt-gated.  A runtime binding that merely
        # names the mode (or a client boolean) never becomes selector evidence;
        # the strict verifier compares the exact graph/model/node/GPU pins.
        if native_h3 and pika_mode in (None, "FL2VA"):
            receipt = None
            for source in (runtime_smoke_evidence, runtime_bindings):
                if not isinstance(source, Mapping):
                    continue
                receipt = next(
                    (
                        source.get(key)
                        for key in ("video_mode_evidence", "fl2va_verification", "fl2va_evidence", "runtime_receipt")
                        if isinstance(source.get(key), Mapping)
                    ),
                    None,
                )
                if receipt is None and str(source.get("mode", source.get("h3_mode", ""))).upper() == "FL2VA":
                    receipt = source
                if isinstance(receipt, Mapping):
                    break
            if isinstance(receipt, Mapping):
                try:
                    from .video_mode_evidence import verify_fl2va_registry_evidence

                    authority_selector = {
                        **dict(evidence),
                        **dict(receipt),
                        "selector_id": selector_id,
                        "workflow_version_id": resolved_workflow_version_id,
                        "model_id": selected_model,
                        "verified": True,
                    }
                    authority_workflow = {
                        "id": resolved_workflow_version_id,
                        "immutable": True,
                        "compiled_graph_hash": getattr(row, "compiled_graph_hash", None),
                    }
                    dto = verify_fl2va_registry_evidence(
                        selector=authority_selector,
                        workflow_version=authority_workflow,
                        evidence=receipt,
                    )
                    verified_modes = dto.verified_video_modes
                except (ImportError, TypeError, ValueError, KeyError):
                    dto = None
                    verified_modes = ()
                if verified_modes and dto is not None:
                    # Preserve the sanitized DTO: the worker re-resolves the
                    # selector later and invokes the same strict verifier
                    # without a separate evidence argument.
                    evidence["video_mode_evidence"] = dto.model_dump(mode="json")
                    evidence["verified_video_modes"] = list(verified_modes)
                    if "FL2VA" in verified_modes:
                        evidence["h3_mode"] = "FL2VA"
        return VideoWorkflowSelector(selector_id=selector_id, workflow_version_id=resolved_workflow_version_id, model_id=selected_model, adapter_id=selected_adapter, render_profile_id=profile.render_profile_id, verified=True, capabilities=tuple(sorted(capabilities)), evidence=evidence)


def _scope_key(scope: ScopeContext) -> tuple[str, str, str]:
    """Stable fake tenant key; role/session rotation must not hide jobs."""

    return (scope.principal_id, scope.workspace_id, scope.project_id or "")


def _scope_key_visible(key: Any, scope: ScopeContext) -> bool:
    """Match current keys and pre-Phase1 role-bearing fake keys."""

    if not isinstance(key, tuple):
        return False
    if len(key) == 3:
        principal_id, workspace_id, project_id = key
    elif len(key) == 4:
        principal_id, workspace_id, project_id, _role = key
    else:
        return False
    if (workspace_id, project_id) != (scope.workspace_id, scope.project_id or ""):
        return False
    return scope.role in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER} or principal_id == scope.principal_id


def _find_scoped(mapping: Mapping[Any, Any], scope: ScopeContext, resource_id: str) -> tuple[Any, Any]:
    direct_key = (_scope_key(scope), resource_id)
    if direct_key in mapping:
        return direct_key, mapping[direct_key]
    for key, value in mapping.items():
        if isinstance(key, tuple) and len(key) == 2 and key[1] == resource_id and _scope_key_visible(key[0], scope):
            return key, value
    raise KeyError(resource_id)


def _history_cursor(created_at: datetime, job_id: str) -> str:
    """Encode the complete keyset position for ``created_at DESC, id DESC``."""

    timestamp = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=timezone.utc)
    raw = f"{timestamp.astimezone(timezone.utc).isoformat()}|{job_id}".encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _parse_history_cursor(cursor: str) -> tuple[datetime, str]:
    if not isinstance(cursor, str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,255}", cursor):
        raise VideoValidationError("video history cursor is invalid")
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        timestamp, job_id = decoded.rsplit("|", 1)
    except (ValueError, UnicodeDecodeError, base64.binascii.Error) as exc:
        raise VideoValidationError("video history cursor is invalid") from exc
    if not job_id or not JOB_ID.fullmatch(job_id):
        raise VideoValidationError("video history cursor is invalid")
    try:
        parsed = datetime.fromisoformat(timestamp)
    except ValueError as exc:
        raise VideoValidationError("video history cursor is invalid") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc), job_id


def _checksum(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _video_prompt_pin(plan: VideoPlan) -> GenerationPromptPin | None:
    """Compile the immutable VideoPlan prompt at the Generate boundary."""

    if plan.prompt_provenance is None:
        # Manual Video plans are already canonical provider text and have no
        # Assistant PromptRevision identity to pin. Preserve the legacy
        # manifest shape rather than inventing assistant provenance.
        return None

    canonical = VideoCreativePrompt.from_legacy(plan.prompt)
    refs = tuple(
        GenerationReferencePin(
            reference_id=item.source_id,
            checksum=item.source_checksum,
            role=item.role,
            source_type=item.source_type,
        )
        for item in plan.asset_bindings
    )
    revision_id = (
        plan.prompt_provenance.prompt_revision_id
        if plan.prompt_provenance is not None
        else plan.video_plan_id
    )
    return GenerationPromptPin(
        source="assistant_revision",
        artifact_id=plan.video_plan_id,
        revision_id=revision_id,
        revision_checksum=plan.plan_checksum,
        media="video",
        canonical_prompt=canonical,
        compiled_prompt=canonical.compile_provider_prompt(),
        compiled_negative_prompt="",
        settings=plan.media_settings.model_dump(mode="json"),
        references=refs,
    )


async def _current_video_prompt_pin(store: Any, scope: ScopeContext, plan: VideoPlan) -> GenerationPromptPin | None:
    """Resolve the linked PromptRevision at Generate time.

    VideoPlan.prompt is retained for legacy display/compatibility, but a
    natural or assistant-edited plan is only executable while its linked
    PromptDraft pointer still names the same immutable current revision.
    """

    await store._validate_creation_artifact_pin(scope, plan.creation_artifact_pin)
    provenance = plan.prompt_provenance
    prompt_store = getattr(getattr(store, "prompt_generator", None), "prompt_store", None)
    if provenance is None or prompt_store is None:
        return _video_prompt_pin(plan)
    try:
        draft = await prompt_store.get_draft(scope, provenance.prompt_draft_id)
        if draft.current_revision_id != provenance.prompt_revision_id:
            raise IdempotencyConflict("video PromptDraft current revision changed since plan Apply")
        revision = await prompt_store.get_revision(scope, provenance.prompt_revision_id)
    except IdempotencyConflict:
        raise
    except Exception as exc:
        raise VideoWorkflowUnavailable("video PromptRevision provenance is unavailable") from exc
    canonical_data = dict(getattr(revision, "canonical_json", None) or {})
    typed_keys = {"scene", "subject_action", "timeline", "camera", "motion", "audio_dialogue", "constraints", "reference_alignment"}
    if typed_keys.intersection(canonical_data):
        canonical = VideoCreativePrompt.model_validate(canonical_data)
        compiled = canonical.compile_provider_prompt()
    else:
        canonical = VideoCreativePrompt.from_legacy(str(canonical_data.get("positive") or revision.output.positive))
        compiled = plan.prompt
    if plan.material_bindings:
        canonical = VideoCreativePrompt.from_legacy(plan.prompt)
        compiled = plan.prompt
    refs = tuple(
        GenerationReferencePin(reference_id=item.source_id, checksum=item.source_checksum, role=item.role, source_type=item.source_type)
        for item in plan.asset_bindings
    )
    revision_checksum = getattr(revision, "canonical_checksum", None) or canonical_checksum(canonical)
    return GenerationPromptPin(
        source="assistant_revision",
        artifact_id=plan.video_plan_id,
        revision_id=revision.revision_id,
        revision_checksum=revision_checksum,
        media="video",
        canonical_prompt=canonical,
        compiled_prompt=compiled,
        compiled_negative_prompt="",
        settings=plan.media_settings.model_dump(mode="json"),
        references=refs,
    )


def _selector_supported_roles(selector: VideoWorkflowSelector) -> set[str] | None:
    """Return the role names proven by selector evidence.

    ``None`` means the registry row predates explicit role evidence.  An
    explicitly empty list is meaningful and must remain an empty allowlist.
    This small projection is shared by mode resolution and request binding so
    an I2VA request cannot be inferred from a browser supplied role list.
    """

    evidence = selector.evidence if isinstance(selector.evidence, Mapping) else {}
    raw = evidence.get("supported_binding_roles")
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple, set, frozenset)):
        raise VideoValidationError("video workflow role evidence is invalid")
    roles: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            role = item
            if role not in VIDEO_STABLE_INPUT_ROLES:
                raise VideoValidationError("dynamic video roles must declare their media kind")
        elif isinstance(item, Mapping):
            if item.get("enabled") is False or item.get("available") is False or item.get("verification") in {"blocked", "unverified"}:
                continue
            role = str(item.get("role") or item.get("value") or item.get("id") or "")
            media = str(item.get("media") or item.get("media_type") or item.get("mediaKind") or "")
            if not VIDEO_INPUT_ROLE_RE.fullmatch(role) or media not in {"image", "video", "audio"}:
                raise VideoValidationError("video workflow role evidence is invalid")
        else:
            raise VideoValidationError("video workflow role evidence is invalid")
        roles.add(role)
    return roles


def _project_local_runtime_roles(
    runtime_bindings: Mapping[str, Any],
    compiled_graph: Mapping[str, Any] | None,
    profile_roles: Sequence[Any],
    adapter_spec: Any,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Project only runtime media slots that are connected in the immutable graph.

    Local profile rows are provisioned from these slots.  The static adapter
    spec remains a safety upper bound, while the profile declaration remains
    the public allowlist; neither may widen a missing or disconnected slot.
    """

    raw_slots = runtime_bindings.get("media_slots")
    if not isinstance(raw_slots, Mapping) or not raw_slots:
        raise VideoWorkflowUnavailable("local video runtime media slots are unavailable")
    if not isinstance(compiled_graph, Mapping):
        raise VideoWorkflowUnavailable("local video compiled graph is unavailable")
    static_roles = {str(role.value) for role in adapter_spec.supported_roles}
    declared_roles = [str(role) for role in profile_roles if isinstance(role, str)]
    declared_set = set(declared_roles)
    runtime_declared = runtime_bindings.get("supported_binding_roles")
    if isinstance(runtime_declared, Sequence) and not isinstance(runtime_declared, (str, bytes)):
        runtime_roles = [str(role) for role in runtime_declared]
        if set(runtime_roles) != {str(role) for role in raw_slots}:
            raise VideoWorkflowUnavailable("local runtime role evidence does not match media slots")
    else:
        runtime_roles = [str(role) for role in raw_slots]
    if len(runtime_roles) != len(set(runtime_roles)) or not set(runtime_roles).issubset(static_roles):
        raise VideoWorkflowUnavailable("local runtime media role evidence is invalid")
    if not set(runtime_roles).issubset(declared_set):
        raise VideoWorkflowUnavailable("local runtime roles are not published by the verified profile")
    media_for_role = {"first_frame": "image", "last_frame": "image", "reference_video": "video", "reference_audio": "audio"}
    input_roles: list[dict[str, Any]] = []
    for role in runtime_roles:
        slot = raw_slots.get(role)
        if not isinstance(slot, Mapping):
            raise VideoWorkflowUnavailable("local runtime media slot evidence is invalid")
        node_id = str(slot.get("node_id") or "")
        input_name = str(slot.get("input_name") or "")
        node = compiled_graph.get(node_id)
        node_inputs = node.get("inputs") if isinstance(node, Mapping) else None
        if not isinstance(node_inputs, Mapping) or input_name not in node_inputs:
            raise VideoWorkflowUnavailable("local runtime media slot is not connected to the compiled graph")
        media = str(slot.get("media_type") or "")
        if media != media_for_role.get(role):
            raise VideoWorkflowUnavailable("local runtime media slot kind is invalid")
        input_roles.append({
            "role": role,
            "media": media,
            "required": bool(slot.get("required")),
            "enabled": True,
            "verification": "verified",
            "capability": "local_video",
        })
    raw_required = runtime_bindings.get("required_binding_roles")
    if isinstance(raw_required, Sequence) and not isinstance(raw_required, (str, bytes)):
        required = [str(role) for role in raw_required]
        if len(required) != len(set(required)) or not set(required).issubset(set(runtime_roles)):
            raise VideoWorkflowUnavailable("local runtime required role evidence is invalid")
    else:
        required = [role for role, item in zip(runtime_roles, input_roles) if item["required"]]
        static_required = [str(role.value) for role in adapter_spec.required_roles]
        required = [role for role in static_required if role in runtime_roles] if not required else required
    return runtime_roles, required, input_roles


def _selector_h3_mode(
    selector: VideoWorkflowSelector,
    bindings: Sequence[Mapping[str, Any]],
    *,
    requested_mode: str | None = None,
    canvas: bool = False,
) -> str | None:
    """Resolve a native H3 mode from verified registry evidence.

    The generic Video contract has no public ``h3_mode`` field.  A verified
    selector can still carry one in its evidence, and an explicit Canvas
    ``video_i2va`` adapter request can ask for I2VA.  In both cases the
    first-frame role must be present and FL2VA is rejected because it has no
    verified Canvas execution evidence.
    """

    evidence = selector.evidence if isinstance(selector.evidence, Mapping) else {}
    evidence_mode = next(
        (
            evidence.get(key)
            for key in ("h3_mode", "native_h3_mode", "mode")
            if evidence.get(key) is not None
        ),
        None,
    )
    normalized_evidence_mode = str(evidence_mode).upper() if evidence_mode is not None else None
    if normalized_evidence_mode not in VIDEO_H3_MODES:
        normalized_evidence_mode = None
    if requested_mode is not None and normalized_evidence_mode is not None and str(requested_mode).upper() != normalized_evidence_mode:
        raise VideoWorkflowUnavailable("requested H3 mode does not match verified selector evidence")
    supported_roles = _selector_supported_roles(selector)
    raw_mode = requested_mode if requested_mode is not None else normalized_evidence_mode
    if raw_mode is None:
        # A native H3 graph that advertises both temporal frame roles is not
        # safe to treat as the text-only T2VA default.  Its mode must be
        # published by the server registry (and FL2VA must separately carry
        # the strict runtime receipt) before the worker can select a graph.
        if evidence.get("native_h3") is True and supported_roles is not None and {"first_frame", "last_frame"}.issubset(supported_roles):
            raise VideoWorkflowUnavailable("native H3 dual-frame mode requires verified mode evidence")
        # Role shape alone does not prove that a selector is native H3; a
        # future/non-H3 I2V profile may also accept one first frame.  The
        # registry must explicitly mark the native graph/adapter evidence.
        if supported_roles == {"first_frame"} and evidence.get("native_h3") is True and "image_to_video" in (set(selector.capabilities) | {str(item) for item in (evidence.get("capabilities") or ())}):
            raw_mode = "I2VA"
        else:
            return None
    mode = str(raw_mode).upper()
    if mode not in VIDEO_H3_MODES:
        raise VideoValidationError("unsupported H3 video mode")
    if mode == "FL2VA":
        if canvas:
            raise VideoWorkflowUnavailable("FL2VA is not verified for Canvas video branches")
        verified_modes = evidence.get("verified_video_modes")
        if not isinstance(verified_modes, (list, tuple, set, frozenset)) or "FL2VA" not in {str(item).upper() for item in verified_modes}:
            raise VideoWorkflowUnavailable("FL2VA is not verified")
        roles = {str(item.get("role") or "") for item in bindings if isinstance(item, Mapping)}
        if not {"first_frame", "last_frame"}.issubset(roles):
            raise VideoValidationError("FL2VA requires first_frame and last_frame bindings")
    if mode == "I2VA" and evidence.get("native_h3") is not True:
        raise VideoWorkflowUnavailable("selected video profile has no verified native H3 I2VA evidence")
    if mode == "I2VA":
        capabilities = set(selector.capabilities) | {str(item) for item in (evidence.get("capabilities") or ())}
        if "image_to_video" not in capabilities:
            raise VideoWorkflowUnavailable("selected video profile has no verified image_to_video capability")
        for evidence_key, selector_value in (
            ("workflow_selector_id", selector.selector_id),
            ("workflow_version_id", selector.workflow_version_id),
            ("render_profile_id", selector.render_profile_id),
            ("generation_model_id", selector.model_id),
            ("adapter_id", selector.adapter_id),
        ):
            if evidence.get(evidence_key) is not None and str(evidence.get(evidence_key)) != selector_value:
                raise VideoWorkflowUnavailable("native H3 selector evidence does not match its server selection")
    if mode == "I2VA":
        roles = {str(item.get("role") or "") for item in bindings if isinstance(item, Mapping)}
        if "first_frame" not in roles:
            raise VideoValidationError("I2VA requires a verified first_frame binding")
        supported_roles = _selector_supported_roles(selector)
        if supported_roles is not None and "first_frame" not in supported_roles:
            raise VideoWorkflowUnavailable("selected video profile does not verify first_frame I2VA input")
    return mode


def _validate_video_postprocess(selector: VideoWorkflowSelector, media_settings: Any) -> None:
    """有効な後処理をlocal selectorと実在するFFmpegへ限定する。"""

    if media_settings is None:
        return
    if isinstance(media_settings, Mapping) and "postprocess" not in media_settings:
        return
    try:
        settings = media_settings if isinstance(media_settings, VideoMediaSettings) else VideoMediaSettings.model_validate(media_settings or {})
    except (TypeError, ValueError) as exc:
        raise VideoValidationError("video media settings are invalid") from exc
    postprocess = settings.postprocess
    if postprocess is None or not (postprocess.frame_interpolation or postprocess.upscale):
        return
    evidence = selector.evidence if isinstance(selector.evidence, Mapping) else {}
    # Existing registry rows are local Comfy selectors. A future remote row
    # must carry an explicit runtime_kind and will fail closed here.
    runtime_kind = str(evidence.get("runtime_kind") or "local_comfy")
    if runtime_kind != "local_comfy":
        raise VideoWorkflowUnavailable("video postprocess requires a verified local selector")
    if resolve_ffmpeg_path() is None or resolve_ffprobe_path() is None:
        raise VideoWorkflowUnavailable("video postprocess requires configured FFmpeg and ffprobe")


def normalize_h3_turbo_contract(selector: VideoWorkflowSelector, selection: VideoWorkflowSelection,
                                bindings: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Normalize a Turbo selection against server-owned evidence, not live readiness.

    The coordinator must independently verify the immutable graph, node/model
    revisions and live loader state before enabling a worker execution path.
    """
    from .comfy import comfy_unet_model_id
    from .h3_turbo import BASE_MODEL_FILENAME

    evidence = selector.evidence
    if selection.generation_method != H3GenerationMethod.TURBO or selection.h3_turbo_settings is None:
        raise VideoValidationError("Turbo method and settings are required")
    if (evidence.get("native_h3") is not True or evidence.get("h3_turbo") is not True
            or evidence.get("pika_h3") is not None or evidence.get("h3_candidate") is not None
            or (evidence.get("relay_hires") is not None and evidence.get("relay_hires") is not False)):
        raise VideoWorkflowUnavailable("Turbo requires exclusive native H3 selector evidence")
    if selector.model_id != comfy_unet_model_id(BASE_MODEL_FILENAME):
        raise VideoWorkflowUnavailable("Turbo base model is not supported")
    if (selection.workflow_selector_id != selector.selector_id
            or selection.workflow_version_id != selector.workflow_version_id
            or selection.render_profile_id != selector.render_profile_id
            or selection.generation_model_id != selector.model_id
            or selection.adapter_id != selector.adapter_id):
        raise VideoWorkflowUnavailable("Turbo selection does not match verified selector evidence")
    mode = evidence.get("h3_mode")
    if mode not in ("T2VA", "I2VA"):
        raise VideoWorkflowUnavailable("Turbo requires verified T2VA or I2VA mode")
    if any(evidence.get(key) is not None and evidence[key] != mode for key in ("native_h3_mode", "mode")):
        raise VideoWorkflowUnavailable("Turbo mode evidence is inconsistent")
    roles = [item.get("role") for item in bindings if isinstance(item, Mapping)]
    if len(roles) != len(bindings) or sorted(roles, key=str) != ([] if mode == "T2VA" else ["first_frame"]):
        raise VideoValidationError("Turbo input roles do not match its mode")
    if _selector_h3_mode(selector, bindings, requested_mode=mode) != mode:
        raise VideoWorkflowUnavailable("Turbo mode evidence is unavailable")
    return {"generation_method": H3GenerationMethod.TURBO.value, "h3_mode": mode,
            "relay_hires": False, "h3_turbo_settings": selection.h3_turbo_settings.model_dump(mode="json")}


def _feihou_smoke_graph_matches(graph: Any, compiled_hash: Any, smoke: Mapping[str, Any]) -> bool:
    """固定graphを維持し、Comfy FLOAT socketの型変換だけを許す。"""
    if not isinstance(graph, Mapping) or not isinstance(compiled_hash, str):
        return False
    if smoke.get("source_hash") != compiled_hash or smoke.get("compiled_graph_hash") != compiled_hash:
        return False
    from .h3_feihou_proof import feihou_normalized_graph_hash
    try:
        return smoke.get("provider_graph_hash") in {compiled_hash, feihou_normalized_graph_hash(graph)}
    except (TypeError, ValueError):
        return False


def _feihou_inline_refmod_supported(capabilities: Any) -> bool:
    """live nodeの必要socketが揃う場合だけinline抽出を公開する。"""
    nodes = getattr(capabilities, "node_inputs", {})
    return bool(getattr(capabilities, "available", False)
        and "MiniMaxH3RefModExtract" in getattr(capabilities, "node_classes", ())
        and {"refs_image", "vae", "save"} <= set(nodes.get("MiniMaxH3RefModExtract", ()))
        and "refmods" in nodes.get("FeiHouEasyH3Setup", ()))


def _validate_selector_capability(selector: VideoWorkflowSelector, payload: Mapping[str, Any]) -> None:
    """Fail closed when an advertised video mode and typed slots disagree."""

    evidence = selector.evidence if isinstance(selector.evidence, Mapping) else {}
    _validate_video_postprocess(selector, payload.get("media_settings"))
    if evidence.get("h3_turbo") is not None and type(evidence["h3_turbo"]) is not bool:
        raise VideoWorkflowUnavailable("invalid Turbo selector evidence")
    raw_selection = payload.get("workflow_selection") or {}
    if isinstance(raw_selection, Mapping):
        items = raw_selection.get("named_parameters") or ()
        names = [item.get("name") for item in items if isinstance(item, Mapping)]
        feihou_names = {"split_step", "sampler", "scheduler", "upscale_by", "inline_refmod"}
        if feihou_names.intersection(names) and evidence.get("feihou") is not True:
            raise VideoWorkflowUnavailable("FeiHou controls require a verified FeiHou selector")
        if evidence.get("feihou") is True:
            if len(names) != len(set(names)):
                raise VideoValidationError("FeiHou controls must be unique")
            params = {item["name"]: item.get("value") for item in items if isinstance(item, Mapping) and "name" in item}
            steps, split = params.get("steps", 8), params.get("split_step", 4)
            upscale = params.get("upscale_by", 2)
            inline_refmod = params.get("inline_refmod", False)
            if (type(steps) is not int or type(split) is not int or not 1 <= split < steps <= 200
                    or type(upscale) not in (int, float) or not 1 <= upscale <= 4
                    or type(inline_refmod) is not bool
                    or any(not isinstance(params.get(key, default), str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", params.get(key, default))
                           for key, default in (("sampler", "euler"), ("scheduler", "beta")))):
                raise VideoValidationError("FeiHou sampling controls are invalid")
            if raw_selection.get("stage_settings") or raw_selection.get("h3_lora") or raw_selection.get("h3_loras") or raw_selection.get("local_loras") or raw_selection.get("relay_hires") or raw_selection.get("h3_video_vae"):
                raise VideoValidationError("FeiHou does not support these workflow controls")
            media = payload.get("media_settings") or {}
            if not isinstance(media, Mapping):
                raise VideoValidationError("FeiHou media settings are invalid")
            duration, fps = media.get("duration_ms", 12000), media.get("fps", 24)
            if type(duration) is not int or not 200 <= duration <= 30000 or fps != 24:
                raise VideoValidationError("FeiHou duration or fps is invalid")
            bindings = payload.get("asset_bindings") or payload.get("input_bindings") or ()
            slots = {"picture": [], "video": [], "audio": []}
            frame_roles = set()
            for binding in bindings:
                if not isinstance(binding, Mapping):
                    raise VideoValidationError("FeiHou reference is invalid")
                role = binding.get("role")
                if role in {"first_frame", "last_frame"}:
                    if binding.get("media_type") != "image" or role in frame_roles:
                        raise VideoValidationError("FeiHou keyframe is invalid")
                    frame_roles.add(role)
                    continue
                match = re.fullmatch(r"reference_(picture|video|audio)_([1-9][0-9]*)", str(role))
                if not match or binding.get("media_type") != {"picture": "image", "video": "video", "audio": "audio"}[match[1]]:
                    raise VideoValidationError("FeiHou reference role is invalid")
                slots[match[1]].append(int(match[2]))
            if any(values != list(range(1, len(values) + 1)) or len(values) > limit
                   for values, limit in ((slots["picture"], 9), (slots["video"], 3), (slots["audio"], 3))):
                raise VideoValidationError("FeiHou reference slots must be contiguous and ordered")
            if frame_roles and any(slots.values()):
                raise VideoValidationError("FeiHou keyframes and reference mode cannot be mixed")
            if slots["audio"] and not (slots["picture"] or slots["video"]):
                raise VideoValidationError("FeiHou reference audio requires an image or video reference")
            if inline_refmod and (evidence.get("feihou_model") != "v0.6-int8-convrot-v2"
                    or frame_roles or slots != {"picture": [1], "video": [], "audio": []}):
                raise VideoValidationError("FeiHou inline RefMod requires INT8 and exactly one reference picture")
    method = raw_selection.get("generation_method") if isinstance(raw_selection, Mapping) else None
    turbo = method == H3GenerationMethod.TURBO
    if method is not None:
        try:
            method = H3GenerationMethod(method)
        except (ValueError, TypeError) as exc:
            raise VideoValidationError("unsupported H3 generation method") from exc
        candidate = evidence.get("h3_candidate")
        selected_method = (candidate.get("generation_method") if isinstance(candidate, Mapping)
                           else "pika_h3_flex" if evidence.get("pika_h3")
                           else "h3_turbo" if evidence.get("h3_turbo") is True else "h3")
        if evidence.get("native_h3") is not True or method != selected_method:
            raise VideoWorkflowUnavailable("generation method does not match verified selector evidence")
        if isinstance(raw_selection, Mapping) and raw_selection.get("relay_hires") is not None:
            requested_relay = raw_selection["relay_hires"]
            actual_relay = candidate.get("relay_hires") if isinstance(candidate, Mapping) else False
            if type(requested_relay) is not bool or type(actual_relay) is not bool or requested_relay != actual_relay:
                raise VideoWorkflowUnavailable("Relay selection does not match verified selector evidence")
    elif evidence.get("h3_turbo") is True:
        raise VideoWorkflowUnavailable("Turbo generation method must be explicit")
    elif isinstance(raw_selection, Mapping) and raw_selection.get("relay_hires") is not None:
        candidate = evidence.get("h3_candidate")
        actual_relay = candidate.get("relay_hires") if isinstance(candidate, Mapping) else False
        if type(raw_selection["relay_hires"]) is not bool or type(actual_relay) is not bool or raw_selection["relay_hires"] != actual_relay:
            raise VideoWorkflowUnavailable("Relay selection does not match verified selector evidence")
    if turbo:
        selection_model = VideoWorkflowSelection.model_validate(raw_selection)
        bindings = payload.get("asset_bindings") or payload.get("input_bindings") or ()
        contract = normalize_h3_turbo_contract(selector, selection_model, bindings)
        for key in ("_h3_mode", "h3_mode"):
            if key in payload and payload[key] is not None and payload[key] != contract["h3_mode"]:
                raise VideoWorkflowUnavailable("requested H3 mode does not match Turbo evidence")
    if evidence.get("native_h3") is True:
        from .h3_execution import H3ExecutionError, validate_h3_video_settings

        selection = payload.get("workflow_selection") or {}
        named = {item["name"]: item.get("value") for item in selection.get("named_parameters", ()) if isinstance(item, Mapping) and "name" in item}
        if turbo:
            named.pop("steps", None)
        try:
            candidate = evidence.get("h3_candidate")
            if isinstance(candidate, Mapping):
                from .h3_execution import _bind_certified_relay
                from .h3_relay import build_relay_candidate, candidate_runtime_bindings
                if selection.get("stage_settings"):
                    raise H3ExecutionError("candidate stage settings are unsupported")
                recipe, method = candidate["recipe_id"], candidate["generation_method"]
                prefixes = {"14": "studio/validation/preview"}
                if candidate["relay_hires"]:
                    prefixes["21"] = "studio/validation/final"
                candidate_request = {"prompt": payload.get("prompt") or "validation", "named_inputs": named,
                     "h3_mode": payload.get("_h3_mode") or payload.get("h3_mode") or evidence.get("h3_mode") or "T2VA",
                     "media_settings": payload.get("media_settings") or {},
                     "asset_bindings": payload.get("asset_bindings") or payload.get("input_bindings") or (),
                     "reference_bindings": payload.get("reference_bindings") or ()}
                from .h3_pika_relay import RECIPE_ID as PIKA_RELAY_RECIPE_ID
                if recipe == PIKA_RELAY_RECIPE_ID:
                    from .h3_execution import _bind_certified_pika_relay
                    from .h3_pika_relay import build_pika_relay_candidate, candidate_runtime_bindings as pika_bindings
                    _bind_certified_pika_relay(build_pika_relay_candidate(recipe_id=recipe, method=method),
                                               candidate_request, pika_bindings(recipe_id=recipe, method=method), prefixes)
                else:
                    _bind_certified_relay(build_relay_candidate(recipe_id=recipe, method=method, seed=0).graph,
                                          candidate_request, candidate_runtime_bindings(recipe_id=recipe, method=method), prefixes)
            else:
                validate_h3_video_settings(payload.get("media_settings") or {}, named, stage_settings=selection.get("stage_settings"))
        except H3ExecutionError as exc:
            raise VideoSettingsUnsupported(str(exc)) from exc
    capabilities = set(selector.capabilities) | {str(item) for item in (evidence.get("capabilities") or ())}
    requested = str(payload.get("capability") or payload.get("video_capability") or evidence.get("default_capability") or "")
    requested_mode_raw = payload.get("_h3_mode") or payload.get("h3_mode")
    evidence_mode_raw = next(
        (
            evidence.get(key)
            for key in ("h3_mode", "native_h3_mode", "mode")
            if evidence.get(key) is not None
        ),
        None,
    )
    requested_mode = str(requested_mode_raw if requested_mode_raw is not None else evidence_mode_raw).upper() if (requested_mode_raw is not None or evidence_mode_raw is not None) else None
    normalized_evidence_mode = str(evidence_mode_raw).upper() if evidence_mode_raw is not None else None
    if normalized_evidence_mode not in VIDEO_H3_MODES:
        normalized_evidence_mode = None
    if requested_mode_raw is not None and normalized_evidence_mode is not None and requested_mode != normalized_evidence_mode:
        raise VideoWorkflowUnavailable("requested H3 mode does not match verified selector evidence")
    if requested_mode is not None:
        if requested_mode not in VIDEO_H3_MODES:
            raise VideoValidationError("unsupported H3 video mode")
        if requested_mode == "FL2VA":
            verified_modes = evidence.get("verified_video_modes")
            if not isinstance(verified_modes, (list, tuple, set, frozenset)) or "FL2VA" not in {str(item).upper() for item in verified_modes}:
                raise VideoWorkflowUnavailable("FL2VA is not verified")
    bindings = payload.get("asset_bindings") or payload.get("input_bindings") or ()
    roles = {str(item.get("role")) for item in bindings if isinstance(item, Mapping)}
    if isinstance(evidence.get("pika_h3"), Mapping):
        from .h3_execution import normalize_h3_length
        from .pika_h3_flex import pika_roles_valid
        pika_mode = str(evidence["pika_h3"].get("mode") or "")
        if len(bindings) != len(roles) or not pika_roles_valid(pika_mode, list(roles)):
            raise VideoValidationError("Pika profile requires its exact input roles")
        media = payload.get("media_settings") or {}
        duration = media.get("duration_ms") if isinstance(media, Mapping) else None
        if duration is not None and not 124 <= normalize_h3_length(duration_seconds=duration / 1000) <= 362:
            raise VideoSettingsUnsupported("Pika requires 124–362 frames at 24 fps")
        width, height = (media.get("width"), media.get("height")) if isinstance(media, Mapping) else (None, None)
        if width is not None and height is not None and min(width, height) < 768:
            raise VideoSettingsUnsupported("Pika 480p is not supported; use a 768 canvas")
    # A published profile with ``supported_binding_roles=[]`` explicitly
    # advertises a text-only (T2V) slot set.  Do not treat an empty allowlist
    # as "unknown"; only an absent field leaves compatibility unresolved.
    supported_raw = evidence.get("supported_binding_roles")
    stable_media = {
        "first_frame": "image",
        "last_frame": "image",
        "reference_picture": "image",
        "reference_video": "video",
        "reference_audio": "audio",
    }
    if supported_raw is None:
        # Older registry rows predate explicit role evidence.  Preserve their
        # stable five-role compatibility, but do not let a client smuggle an
        # arbitrary role into a workflow that has never declared it.
        supported = VIDEO_STABLE_INPUT_ROLES
        supported_media = stable_media
    else:
        if not isinstance(supported_raw, (list, tuple, set, frozenset)):
            raise VideoValidationError("video workflow role evidence is invalid")
        supported: set[str] = set()
        supported_media: dict[str, str] = {}
        for item in supported_raw:
            if isinstance(item, str):
                role = item
                if role not in VIDEO_STABLE_INPUT_ROLES:
                    raise VideoValidationError("dynamic video roles must declare their media kind")
                media = stable_media[role]
            elif isinstance(item, Mapping):
                if item.get("enabled") is False or item.get("available") is False or item.get("verification") in {"blocked", "unverified"}:
                    continue
                role = str(item.get("role") or item.get("value") or item.get("id") or "")
                media = str(item.get("media") or item.get("media_type") or item.get("mediaKind") or "")
                if not VIDEO_INPUT_ROLE_RE.fullmatch(role) or media not in {"image", "video", "audio"}:
                    raise VideoValidationError("video workflow role evidence is invalid")
            else:
                raise VideoValidationError("video workflow role evidence is invalid")
            if role in supported and supported_media.get(role) != media:
                raise VideoValidationError("video workflow role evidence is invalid")
            supported.add(role)
            supported_media[role] = media
    if not roles.issubset(supported):
        raise VideoValidationError("video bindings are not supported by the selected profile")
    for item in bindings:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "")
        media = str(item.get("media_type") or "")
        if role in supported_media and media != supported_media[role]:
            raise VideoValidationError("video binding media kind is not supported by the selected profile")
    local_projection = evidence.get("local_video_adapter")
    required_local_roles = (
        local_projection.get("required_binding_roles")
        if isinstance(local_projection, Mapping)
        else evidence.get("required_binding_roles")
    )
    if isinstance(required_local_roles, (list, tuple, set, frozenset)):
        required_local = {str(role) for role in required_local_roles}
        if not required_local.issubset(roles):
            missing = ",".join(sorted(required_local - roles))
            raise VideoValidationError(f"local video adapter requires typed media bindings: {missing}")
    if (
        evidence.get("native_h3") is True
        and supported_raw is not None
        and {"first_frame", "last_frame"}.issubset(supported)
        and normalized_evidence_mode is None
    ):
        raise VideoWorkflowUnavailable("native H3 dual-frame mode requires verified mode evidence")
    if not requested:
        return
    if capabilities and requested not in capabilities:
        raise VideoWorkflowUnavailable("video capability is not supported by the selected workflow")
    # A generic image_to_video capability historically required both slots.
    # A verified native I2VA profile may publish only ``first_frame``; that
    # role evidence is the authority for the narrower requirement.  This keeps
    # the old capability contract intact while allowing the proven H3 path.
    if requested == "image_to_video" and isinstance(evidence.get("pika_h3"), Mapping) and evidence["pika_h3"].get("mode") == "RF2VA":
        required = {"reference_picture"}
    elif requested == "image_to_video" and (
        requested_mode == "I2VA" or supported == {"first_frame"}
    ):
        required = {"first_frame"}
    else:
        required = {
            "image_to_video": {"first_frame", "reference_picture"},
            "video_to_video": {"reference_video"},
            "text_to_video": set(),
            "first_last_frame": {"first_frame", "last_frame"},
            "frame_to_video": {"first_frame", "last_frame"},
        }.get(requested)
    if required is None:
        raise VideoValidationError("unsupported video capability")
    if not required.issubset(roles):
        raise VideoValidationError(f"{requested} requires typed reference bindings")


def _video_plan_body(payload: VideoPlan | Mapping[str, Any]) -> dict[str, Any]:
    body = payload.model_dump(mode="json") if isinstance(payload, VideoPlan) else dict(payload)
    if body.get("external_submission") is None:
        body.pop("external_submission", None)
    if body.get("creation_artifact_pin") is None:
        body.pop("creation_artifact_pin", None)
    selection = body.get("workflow_selection")
    if isinstance(selection, Mapping) and selection.get("h3_lora") is None and "h3_lora" in selection:
        selection = dict(selection)
        selection.pop("h3_lora")
        body["workflow_selection"] = selection
    selection = body.get("workflow_selection")
    if isinstance(selection, Mapping) and selection.get("h3_loras") in (None, [], ()):
        selection = dict(selection)
        selection.pop("h3_loras", None)
        body["workflow_selection"] = selection
    return body


def _expand_video_materials(body: dict[str, Any], revisions: Any, selector: VideoWorkflowSelector) -> None:
    """検証済み素材を plan の prompt と negative に反映する。"""
    bindings = body.get("material_bindings") or ()
    if not bindings:
        body.pop("material_bindings", None)
        return
    if revisions is None:
        raise VideoValidationError("video material revisions are unavailable")
    from .material_prompt_expansion import expand_material_mentions

    result = expand_material_mentions(str(body.get("prompt") or ""), bindings, revisions)
    body["prompt"] = result.prompt
    body["material_expansion"] = list(result.receipts)
    if result.negative:
        # H3 は negative 専用入力を持たないため、自然文の回避指示として渡す。
        if selector.evidence.get("native_h3") is True:
            body["prompt"] = f"{result.prompt}\nAvoid: {result.negative}"
            return
        selection = dict(body.get("workflow_selection") or {})
        parameters = [dict(item) for item in selection.get("named_parameters", ())]
        existing = next((str(item.get("value") or "") for item in parameters if item.get("name") == "negative_prompt"), "")
        parts = []
        seen = set()
        for part in (existing + "," + result.negative).split(","):
            part = part.strip()
            if part and part.casefold() not in seen:
                parts.append(part)
                seen.add(part.casefold())
        parameters = [item for item in parameters if item.get("name") != "negative_prompt"]
        parameters.append({"name": "negative_prompt", "value": ", ".join(parts)})
        selection["named_parameters"] = parameters
        body["workflow_selection"] = selection


def _coerce_plan(scope: ScopeContext, payload: VideoPlan | Mapping[str, Any], *, selector: VideoWorkflowSelector | None = None, idempotency_key: str | None = None) -> VideoPlan:
    body = _video_plan_body(payload)
    if not body.get("video_plan_id"):
        # Idempotent natural/manual requests must not hash a fresh random plan
        # ID on every retry.  Scope + idempotency key deterministically
        # allocate the server-owned plan identity; a changed body with the
        # same key still fails the subsequent checksum comparison.
        if idempotency_key:
            stable = hashlib.sha256(f"{scope.principal_id}:{scope.workspace_id}:{scope.project_id or ''}:{idempotency_key}".encode("utf-8")).hexdigest()[:32]
            body["video_plan_id"] = f"vpl_{stable}"
        else:
            body["video_plan_id"] = opaque_id("vpl")
    body.setdefault("workspace_id", scope.workspace_id)
    body.setdefault("project_id", scope.project_id)
    body.setdefault("idempotency_key", idempotency_key or f"plan-{body['video_plan_id']}")
    if selector is not None:
        # The public DTO only exposes ``workflow_selection``.  Keep any
        # caller-supplied stage/named settings while replacing the selector,
        # model, adapter and render profile with the registry-verified values;
        # never leave the legacy ``workflow_selector`` compatibility key in
        # the strict VideoPlan payload.
        incoming_selection = body.get("workflow_selection")
        if isinstance(incoming_selection, Mapping):
            local_projection = selector.evidence.get("local_video_adapter") if isinstance(selector.evidence, Mapping) else None
            local_adapter = None
            if isinstance(local_projection, Mapping):
                candidate = local_projection.get("video_adapter_id", local_projection.get("adapter_id"))
                if isinstance(candidate, str):
                    local_adapter = candidate
            body["workflow_selection"] = {
                **dict(incoming_selection),
                "workflow_selector_id": selector.selector_id,
                "workflow_version_id": selector.workflow_version_id,
                "render_profile_id": selector.render_profile_id,
                "generation_model_id": selector.model_id,
                "adapter_id": selector.adapter_id,
                **({"local_video_adapter_id": local_adapter} if local_adapter is not None else {}),
                "pipeline_preset_id": dict(incoming_selection).get("pipeline_preset_id", selector.pipeline_preset_id),
                "verified": True,
            }
        else:
            body["workflow_selection"] = selector.as_selection().model_dump(mode="json")
        body.pop("workflow_selector", None)
    elif "workflow_selection" not in body and isinstance(body.get("workflow_selector"), Mapping):
        old = dict(body.pop("workflow_selector"))
        body["workflow_selection"] = {
            "workflow_selector_id": old.get("selector_id"),
            "workflow_version_id": old.get("workflow_version_id"),
            "render_profile_id": old.get("render_profile_id", "rpf_video_default"),
            "generation_model_id": old.get("model_id"),
            "adapter_id": old.get("adapter_id"),
            "pipeline_preset_id": old.get("pipeline_preset_id"),
            "stage_settings": old.get("stage_settings", []),
            "named_parameters": old.get("named_parameters", []),
            "verified": True,
        }
    body.setdefault("natural_request", body.get("natural_request"))
    body.setdefault("asset_bindings", body.get("input_bindings", ()))
    if body.get("asset_bindings"):
        # Older callers used asset_id/checksum/mime_type.  Normalize once at
        # the boundary and keep all persisted rows on the canonical shape.
        normalized_bindings = []
        for item in body["asset_bindings"]:
            if isinstance(item, Mapping) and "source_id" not in item:
                item = {**item, "source_type": "asset", "source_id": item.get("asset_id"), "source_checksum": item.get("checksum") or "0" * 64, "media_type": (item.get("mime_type") or "image/png").split("/", 1)[0], "role": {"reference_image": "reference_picture", "audio": "reference_audio"}.get(item.get("role"), item.get("role")), "label": item.get("label") or "<Picture 1>"}
            normalized_bindings.append(item)
        body["asset_bindings"] = normalized_bindings
    # LLM同意/予算はPromptRequest側の値で、manual planにもwire既定値が届く。
    body.pop("external_egress_approved", None)
    body.pop("max_cost_micros", None)
    body.setdefault("media_settings", body.get("settings", {"duration_ms": 1000, "fps": 24, "codec": "h264", "audio": {"enabled": False, "codec": "none"}, "poster": {"enabled": True, "mode": "first_frame"}}))
    # A natural request is intentionally retained as the prompt preview in
    # the deterministic fake.  A real provider may replace it before Apply,
    # but the immutable plan still records the exact source text.
    if body.get("mode") == "natural" and not body.get("prompt"):
        body["prompt"] = str(body.get("natural_request") or "")
    body["plan_checksum"] = _checksum({key: value for key, value in body.items() if key not in {"plan_checksum", "created_at", "updated_at"}})
    return VideoPlan.model_validate(body)


def _canvas_node_value(node: Any, name: str, default: Any = None) -> Any:
    if isinstance(node, Mapping):
        return node.get(name, default)
    return getattr(node, name, default)


def _canvas_video_binding(raw: Any) -> VideoAssetBinding:
    """Project a persisted Canvas source binding into the Video role shape."""

    if isinstance(raw, VideoAssetBinding):
        binding = raw
    elif isinstance(raw, Mapping):
        source_type = str(raw.get("source_type") or "")
        source_id = str(raw.get("source_id") or "")
        source_checksum = raw.get("source_checksum")
        if not source_type or not source_id or not isinstance(source_checksum, str):
            raise VideoValidationError("Canvas video branch source binding is incomplete")
        # CanvasSourceBinding carries additional lineage fields (binding_id,
        # run_id, asset_id, output_version_id, adopted_at).  Only the typed
        # media reference crosses into Video; those fields are never copied to
        # the provider request.
        binding = VideoAssetBinding(
            source_type=source_type,
            source_id=source_id,
            source_checksum=source_checksum,
            # Canvas display metadata (label/media/role) is not a provider
            # selection input.  The I2VA adapter owns the fixed typed slot.
            media_type="image",
            role="first_frame",
            # I2VA owns the provider slot label; a Canvas display label is not
            # allowed to select a different H3 role.
            label="<Picture 1>",
        )
    else:
        raise VideoValidationError("Canvas video branch source binding is invalid")
    if binding.source_type not in {"asset", "output_version"} or binding.media_type != "image" or binding.role != "first_frame":
        raise VideoValidationError("Canvas video branch requires an image first_frame binding")
    return binding


def _canvas_video_action_key(payload: Mapping[str, Any], node: Any) -> str:
    raw = payload.get("idempotency_key") or _canvas_node_value(node, "payload", {})
    if isinstance(raw, Mapping):
        raw = raw.get("idempotency_key")
    if not isinstance(raw, str) or not IDEMPOTENCY.fullmatch(raw):
        raise VideoValidationError("Canvas video branch requires the action idempotency key")
    return raw


def _canvas_video_lifecycle_key(action_key: str, phase: str) -> str:
    """Derive bounded, replayable keys for the four existing Video receipts."""

    suffix = f":{phase}"
    if len(action_key) + len(suffix) <= 256:
        return action_key + suffix
    digest = hashlib.sha256(action_key.encode("utf-8")).hexdigest()[:24]
    return f"canvas-video-{digest}:{phase}"


_CANVAS_VIDEO_SETTING_ALIASES = {
    "duration": "duration_ms",
    "durationMs": "duration_ms",
    "frameCount": "frame_count",
    "audioEnabled": "audio_enabled",
    "audioCodec": "audio_codec",
    "sampleRateHz": "sample_rate_hz",
    "posterEnabled": "poster_enabled",
    "posterMode": "poster_mode",
}
_CANVAS_VIDEO_ALLOWED_SETTINGS = frozenset(
    {
        "duration_ms",
        "frame_count",
        "width",
        "height",
        "fps",
        "codec",
        "audio",
        "audio_enabled",
        "audio_codec",
        "sample_rate_hz",
        "channels",
        "poster_enabled",
        "poster_mode",
    }
)


def _selector_verified_defaults(selector: VideoWorkflowSelector) -> dict[str, Any]:
    """Return only server-published, typed media defaults for a selector."""

    evidence = selector.evidence if isinstance(selector.evidence, Mapping) else {}
    raw = next(
        (
            evidence.get(key)
            for key in ("defaults", "verified_defaults", "default_settings", "generation_defaults")
            if evidence.get(key) is not None
        ),
        None,
    )
    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise VideoValidationError("video profile defaults evidence is invalid")
    defaults: dict[str, Any] = {}
    for key, value in raw.items():
        canonical = _CANVAS_VIDEO_SETTING_ALIASES.get(str(key), str(key))
        if canonical in _CANVAS_VIDEO_ALLOWED_SETTINGS or canonical == "profile_id":
            defaults[canonical] = value
    # These capability projections are still server evidence, not caller
    # defaults.  They let the runtime profile expose codec/audio/poster policy
    # while keeping optional controls absent when the registry has no value.
    supported_codecs = evidence.get("supported_codecs")
    if "codec" not in defaults and isinstance(supported_codecs, (list, tuple)) and supported_codecs:
        defaults["codec"] = str(supported_codecs[0])
    if "audio" not in defaults and isinstance(evidence.get("supports_audio"), bool):
        defaults["audio"] = bool(evidence["supports_audio"])
    if "poster_enabled" not in defaults and isinstance(evidence.get("supports_poster"), bool):
        defaults["poster_enabled"] = bool(evidence["supports_poster"])
    return defaults


def _canvas_video_media_settings(
    selector: VideoWorkflowSelector,
    node_payload: Mapping[str, Any],
    request_payload: Mapping[str, Any],
) -> VideoMediaSettings:
    """Overlay typed Canvas controls on the selector's verified defaults."""

    defaults = _selector_verified_defaults(selector)
    settings_raw = request_payload.get("generation_settings")
    if settings_raw is None:
        settings_raw = request_payload.get("generationSettings")
    if settings_raw is None:
        settings_raw = node_payload.get("generation_settings")
    if settings_raw is None:
        settings_raw = node_payload.get("generationSettings")
    if settings_raw is None:
        settings_raw = {}
    if not isinstance(settings_raw, Mapping):
        raise VideoValidationError("Canvas video generation_settings must be an object")
    incoming: dict[str, Any] = {}
    for raw_key, value in settings_raw.items():
        key = _CANVAS_VIDEO_SETTING_ALIASES.get(str(raw_key), str(raw_key))
        if key not in _CANVAS_VIDEO_ALLOWED_SETTINGS:
            raise VideoValidationError("Canvas video generation_settings contains an unsupported control")
        incoming[key] = value

    merged = dict(defaults)
    merged.update(incoming)
    supported_codecs = {
        str(item)
        for item in ((selector.evidence or {}).get("supported_codecs") or ())
    } if isinstance(selector.evidence, Mapping) else set()
    codec = merged.get("codec")
    if codec is not None:
        if not isinstance(codec, str) or codec not in {"h264", "h265", "vp9", "av1", "prores", "webm", "other"}:
            raise VideoValidationError("Canvas video codec is invalid")
        if supported_codecs and codec not in supported_codecs:
            raise VideoWorkflowUnavailable("Canvas video codec is not enabled by the verified profile")
    else:
        raise VideoWorkflowUnavailable("verified video profile defaults must include codec")

    def _positive_int(value: Any, field: str) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or int(value) != value or int(value) <= 0:
            raise VideoValidationError(f"Canvas video {field} must be a positive integer")
        return int(value)

    def _positive_number(value: Any, field: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) <= 0:
            raise VideoValidationError(f"Canvas video {field} must be a positive number")
        return float(value)

    duration_ms = _positive_int(merged.get("duration_ms"), "duration_ms") if merged.get("duration_ms") is not None else None
    frame_count = _positive_int(merged.get("frame_count"), "frame_count") if merged.get("frame_count") is not None else None
    fps = _positive_number(merged.get("fps"), "fps") if merged.get("fps") is not None else None
    width = _positive_int(merged.get("width"), "width") if merged.get("width") is not None else None
    height = _positive_int(merged.get("height"), "height") if merged.get("height") is not None else None
    if duration_ms is None or fps is None:
        raise VideoWorkflowUnavailable("verified video profile defaults must include duration_ms and fps")
    expected_frames = duration_ms * fps / 1000.0
    if frame_count is not None:
        if "frame_count" in incoming and "duration_ms" in incoming:
            if not math.isclose(expected_frames, frame_count, rel_tol=0.0, abs_tol=0.5):
                raise VideoValidationError("Canvas video duration_ms, frame_count, and fps are inconsistent")
        elif "frame_count" in incoming and "duration_ms" not in incoming:
            duration_ms = int(round(frame_count * 1000.0 / fps))
        elif "duration_ms" in incoming and "frame_count" not in incoming:
            frame_count = int(round(expected_frames))
        elif "fps" in incoming and "duration_ms" not in incoming and "frame_count" not in incoming:
            # Keep the profile's verified duration when a caller adjusts only
            # the rate, and derive the corresponding frame count.
            frame_count = int(round(expected_frames))
        elif not math.isclose(expected_frames, frame_count, rel_tol=0.0, abs_tol=0.5):
            # Contradictory registry evidence must not silently select a new
            # temporal envelope at the worker boundary.
            raise VideoWorkflowUnavailable("verified video profile duration/frame defaults are inconsistent")
    elif "frame_count" in incoming:
        frame_count = int(round(duration_ms * fps / 1000.0))

    audio_raw = merged.get("audio")
    if "audio_enabled" in merged:
        audio_raw = merged["audio_enabled"]
    if audio_raw is None:
        raise VideoWorkflowUnavailable("verified video profile defaults must include audio policy")
    if isinstance(audio_raw, Mapping):
        audio_enabled = audio_raw.get("enabled", False)
        audio_codec = audio_raw.get("codec", merged.get("audio_codec", "aac" if audio_enabled else "none"))
        sample_rate = audio_raw.get("sample_rate_hz", merged.get("sample_rate_hz"))
        channels = audio_raw.get("channels", merged.get("channels"))
    else:
        audio_enabled = audio_raw if audio_raw is not None else False
        audio_codec = merged.get("audio_codec", "aac" if audio_enabled else "none")
        sample_rate = merged.get("sample_rate_hz")
        channels = merged.get("channels")
    if not isinstance(audio_enabled, bool):
        raise VideoValidationError("Canvas video audio setting is invalid")
    if selector.evidence.get("supports_audio") is False and audio_enabled:
        raise VideoWorkflowUnavailable("Canvas video profile does not support audio")
    if audio_codec not in {"aac", "opus", "pcm", "flac", "none", "other"}:
        raise VideoValidationError("Canvas video audio codec is invalid")

    if "poster_enabled" not in merged:
        raise VideoWorkflowUnavailable("verified video profile defaults must include poster policy")
    poster_enabled = merged["poster_enabled"]
    poster_mode = merged.get("poster_mode", "first_frame")
    if not isinstance(poster_enabled, bool) or poster_mode not in {"first_frame", "timestamp", "source_asset"}:
        raise VideoValidationError("Canvas video poster setting is invalid")
    if selector.evidence.get("supports_poster") is False and poster_enabled:
        raise VideoWorkflowUnavailable("Canvas video profile does not support a poster")
    return VideoMediaSettings(
        duration_ms=duration_ms,
        fps=fps,
        width=width,
        height=height,
        codec=codec or "h264",
        audio=VideoAudioSettings(
            enabled=audio_enabled,
            codec=audio_codec,
            sample_rate_hz=sample_rate,
            channels=channels,
        ),
        poster=VideoPosterSettings(enabled=poster_enabled, mode=poster_mode),
    )


def _project_native_vae_families(rows: list[tuple[dict[str, Any], Mapping[str, Any]]]) -> None:
    """検証済み variant と公式 profile が一対一で一致する場合だけ公開する。"""
    def axis(profile: Mapping[str, Any]) -> str | None:
        keys = ("generation_model_ids", "adapter_ids", "input_roles", "required_binding_roles", "supported_binding_roles")
        values = []
        for key in keys:
            value = profile.get(key)
            if value is None:
                values.append(None)
                continue
            if not isinstance(value, (list, tuple)):
                return None
            try:
                items = sorted(json.dumps(item, ensure_ascii=True, sort_keys=True, separators=(",", ":")) for item in value)
            except (ValueError, TypeError):
                return None
            if len(items) != len(set(items)):
                return None
            values.append(items)
        if not values[0] or not values[1]:
            return None
        return json.dumps(values, separators=(",", ":"))

    matches = []
    for variant, evidence in rows:
        lineage = evidence.get("native_vae_lineage")
        if (evidence.get("video_vae_id") != "seamless_anime" or not isinstance(lineage, Mapping)
                or variant.get("enabled") is not True or variant.get("verification") != "verified"
                or lineage.get("mode") not in {"T2VA", "I2VA", "FL2VA"} or axis(variant) is None):
            continue
        if variant.get("mode") not in (None, lineage["mode"]) or evidence.get("h3_mode") not in (None, lineage["mode"]):
            continue
        expected_roles = {"T2VA": [], "I2VA": ["first_frame"], "FL2VA": ["first_frame", "last_frame"]}[lineage["mode"]]
        actual_roles = evidence.get("supported_binding_roles")
        if not isinstance(actual_roles, list) or any(not isinstance(role, str) for role in actual_roles) or sorted(actual_roles) != expected_roles:
            continue
        for official, official_evidence in rows:
            if (official_evidence.get("video_vae_id", "official") != "official"
                    or official.get("enabled") is not True or official.get("verification") != "verified"
                    or official_evidence.get("native_h3") is not True
                    or official.get("mode") not in (None, lineage["mode"])
                    or official_evidence.get("h3_mode") not in (None, lineage["mode"])
                    or official_evidence.get("h3_candidate") or official_evidence.get("pika_h3")
                    or official.get("video_profile_id") != lineage.get("official_video_profile_id")
                    or official.get("workflow_version_id") != lineage.get("official_workflow_id")
                    or official.get("render_profile_id") != lineage.get("official_render_id")
                    or official_evidence.get("compiled_graph_hash") != lineage.get("official_graph_hash")
                    or official.get("workspace_id") != variant.get("workspace_id")
                    or official.get("project_id") != variant.get("project_id")
                    or axis(official) != axis(variant)
                    or official.get("verified_canvas") != variant.get("verified_canvas")
                    or not isinstance(official_evidence.get("supported_binding_roles"), list)
                    or any(not isinstance(role, str) for role in official_evidence["supported_binding_roles"])
                    or sorted(official_evidence["supported_binding_roles"]) != expected_roles):
                continue
            matches.append((official, variant, lineage, axis(variant)))
    for official, variant, lineage, contract in matches:
        if sum(a is official for a, _, _, _ in matches) != 1 or sum(b is variant for _, b, _, _ in matches) != 1:
            continue
        identity = [official["workspace_id"], official["project_id"], lineage["official_workflow_id"],
                    lineage["official_render_id"], lineage["official_graph_hash"], lineage["mode"], contract]
        group = "h3_native_vae_" + hashlib.sha256(json.dumps(identity, separators=(",", ":")).encode()).hexdigest()[:32]
        for profile in (official, variant):
            profile["variant_group"] = group
            profile["mode"] = lineage["mode"]


def _video_method_projection(selection: VideoWorkflowSelection) -> dict[str, Any]:
    return {
        "generation_method": selection.generation_method,
        "relay_hires": selection.relay_hires,
        "turbo_steps": selection.h3_turbo_settings.steps if selection.h3_turbo_settings is not None else None,
    }


class InMemoryVideoStore:
    """Deterministic fake implementation of the formal Video contract."""

    def __init__(self, queue: Any, *, workflow_registry: VideoWorkflowRegistry | None = None, prompt_generator: Any | None = None, asset_metadata_resolver: Any | None = None, h3_runtime_adapter: Any | None = None, preset_store: Any | None = None, h3_turbo_verifier: H3TurboRuntimeVerifier | None = None) -> None:
        self.queue = queue
        self.saved_refmod_service: Any | None = None
        self.saved_refmod_connection: Any | None = None
        self.workflow_registry = workflow_registry or InMemoryVideoWorkflowRegistry()
        # Explicit fake/dev callers may inject the shared fake PromptStore
        # bridge.  Natural requests never fall back to copying raw text into
        # ``prompt``; production uses the Postgres subclass and its durable
        # generator, while fake mode still validates pinned assets/provenance.
        self.prompt_generator = prompt_generator
        self.creation_artifact_resolver: Any | None = None
        self.asset_metadata_resolver = asset_metadata_resolver
        self.h3_runtime_adapter = h3_runtime_adapter
        self.h3_turbo_verifier = h3_turbo_verifier
        self._turbo_catalog_tasks: dict[str, asyncio.Task[bool]] = {}
        self._turbo_catalog_results: dict[str, tuple[float, bool]] = {}
        self.recommendation_preset_store = preset_store
        self.prompt_provenance: dict[tuple[tuple[str, str, str, str | None], str], Mapping[str, Any]] = {}
        self.prompt_provenance_internal: dict[tuple[tuple[str, str, str, str | None], str], Mapping[str, Any]] = {}
        self.plans: dict[tuple[tuple[str, str, str, str | None], str], VideoPlan] = {}
        self.jobs: dict[tuple[tuple[str, str, str, str | None], str], VideoJob] = {}
        self.applications: dict[tuple[tuple[str, str, str, str | None], str], VideoApplication] = {}
        self.previews: dict[tuple[tuple[str, str, str, str | None], str], VideoPreview] = {}
        self.plan_idempotency: dict[tuple[tuple[str, str, str, str | None], str], tuple[str, str]] = {}
        self.job_idempotency: dict[tuple[tuple[str, str, str, str | None], str], tuple[str, str]] = {}
        # Preview/application/cancel/retry command receipts are intentionally
        # scoped to the operation and idempotency key.  The request digest
        # includes the target/checksum, so reusing one key for another target
        # fails closed instead of replaying the first response.
        self.preview_idempotency: dict[tuple[tuple[str, str, str, str | None], str], tuple[str, str]] = {}
        self.application_idempotency: dict[tuple[tuple[str, str, str, str | None], str], tuple[str, str]] = {}
        self.command_idempotency: dict[tuple[tuple[str, str, str, str | None], str, str], tuple[str, str, Any]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _scope(scope: ScopeContext | Mapping[str, Any]) -> ScopeContext:
        return scope if isinstance(scope, ScopeContext) else ScopeContext.model_validate(scope)

    async def _turbo_ready(self, selector: VideoWorkflowSelector) -> bool:
        verifier = self.h3_turbo_verifier
        if verifier is None:
            return False
        try:
            return (await verifier.verify_h3_turbo(selector)) is True
        except Exception:
            return False

    async def _turbo_catalog_ready(self, scope: ScopeContext, selector: VideoWorkflowSelector) -> bool:
        """表示を待たせず、Turboは新鮮な検証完了まで未準備とする。"""
        key = hashlib.sha256(json.dumps({"workspace": scope.workspace_id, "project": scope.project_id,
                                         "selector": selector.model_dump(mode="json")}, sort_keys=True,
                                        separators=(",", ":")).encode()).hexdigest()
        now = time.monotonic()
        cached = self._turbo_catalog_results.get(key)
        if cached and now < cached[0]:
            return cached[1]
        task = self._turbo_catalog_tasks.get(key)
        if task is None:
            task = asyncio.create_task(self._turbo_ready(selector))
            self._turbo_catalog_tasks[key] = task
            def done(completed: asyncio.Task[bool]) -> None:
                self._turbo_catalog_tasks.pop(key, None)
                if completed.cancelled():
                    return
                try:
                    ready = completed.result() is True
                except Exception:
                    ready = False
                self._turbo_catalog_results[key] = (time.monotonic() + (5.0 if ready else 30.0), ready)
            task.add_done_callback(done)
        try:
            return await asyncio.wait_for(asyncio.shield(task), timeout=0.2)
        except asyncio.TimeoutError:
            return False

    @staticmethod
    def _require_write(scope: ScopeContext, *, trusted_worker: bool = False) -> None:
        if trusted_worker:
            if scope.role == MembershipRole.WORKER:
                return
            raise ScopeViolation("trusted video worker scope is required")
        if scope.can_write():
            return
        raise ScopeViolation("video write permission is required")

    async def _validate_asset_bindings(self, scope: ScopeContext, bindings: Sequence[Mapping[str, Any]]) -> None:
        """Resolve each reference through the scoped Core/CAS metadata boundary."""

        if not bindings:
            return
        resolver = self.asset_metadata_resolver
        if resolver is None:
            raise VideoWorkflowUnavailable("video asset registry is unavailable")
        result = resolver(scope, [dict(item) for item in bindings])
        if hasattr(result, "__await__"):
            result = await result
        if not isinstance(result, Mapping):
            raise VideoWorkflowUnavailable("video asset registry returned no metadata")
        expected_media = {
            "first_frame": "image",
            "last_frame": "image",
            "reference_picture": "image",
            "reference_video": "video",
            "reference_audio": "audio",
        }
        for item in bindings:
            source_id = str(item.get("source_id") or "")
            metadata = result.get(source_id)
            if not isinstance(metadata, Mapping):
                raise VideoNotFound(source_id)
            current_checksum = metadata.get("checksum")
            if not isinstance(current_checksum, str) or current_checksum != item.get("source_checksum"):
                raise IdempotencyConflict("video asset checksum is stale")
            mime_type = str(metadata.get("mime_type") or "").lower()
            media_type = expected_media.get(str(item.get("role")), str(item.get("media_type") or ""))
            if media_type not in {"image", "video", "audio"} or not mime_type.startswith(media_type + "/"):
                raise VideoValidationError("video asset MIME type does not match its binding role")

    async def _h3_runtime_options(self) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        from .comfy import comfy_h3_lora_options, comfy_h3_unet_options

        if self.h3_runtime_adapter is None:
            return (), ()
        async def project_inventory() -> tuple[tuple[Any, ...], tuple[Any, ...]]:
            capabilities = await self.h3_runtime_adapter.capabilities()
            if not capabilities.available:
                return (), ()
            # Filesystem search-order validation can block on a cold model
            # drive. Keep it off the API event loop as well as bounded for the
            # caller; the existing adapter capability task is shielded.
            return await asyncio.to_thread(lambda: (
                comfy_h3_lora_options(capabilities, adapter=self.h3_runtime_adapter),
                comfy_h3_unet_options(capabilities, adapter=self.h3_runtime_adapter),
            ))
        try:
            # Optional live labels and LoRAs must not hold the entire profile
            # catalog indefinitely when Comfy is busy.  This uses the same
            # empty-inventory fallback as a failed probe; execution still
            # performs its existing live verification.
            return await asyncio.wait_for(project_inventory(), timeout=_VIDEO_RUNTIME_OPTIONS_TIMEOUT_SECONDS)
        except Exception:  # noqa: BLE001 -- 能力照会失敗は追加LoRAを非公開にする
            # ランタイム停止時にもprofileは読めるが、追加LoRAは選択不可。
            return (), ()

    async def project_profile_options(self, scope: ScopeContext, profiles: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """既存profileの許可範囲を維持し、公開名と任意LoRAを投影する。"""
        loras, models = await self._h3_runtime_options()
        model_labels = {item.model_id: item.label for item in models}
        postprocess_tools_available = resolve_ffmpeg_path() is not None and resolve_ffprobe_path() is not None
        result = []
        family_rows: list[tuple[dict[str, Any], Mapping[str, Any]]] = []
        for raw in profiles:
            profile = dict(raw)
            family_evidence: list[Mapping[str, Any]] = []
            profile.pop("h3_denoise_fixed", None)
            profile.pop("video_vae_id", None)
            profile["generation_model_options"] = []
            profile["h3_lora_options"] = []
            profile["local_lora_options"] = []
            profile["postprocess_available"] = False
            if (
                profile.get("workspace_id") != scope.workspace_id
                or profile.get("project_id") != scope.project_id
                or profile.get("enabled") is not True
                or profile.get("verification") != "verified"
            ):
                result.append(profile)
                continue
            for index, model_id in enumerate(profile.get("generation_model_ids") or ()):
                try:
                    selector = await self.workflow_registry.resolve_video_selector(
                        scope, str(profile.get("workflow_selector_id") or ""),
                        workflow_version_id=str(profile.get("workflow_version_id") or ""),
                        model_id=str(model_id),
                        adapter_id=next(iter(profile.get("adapter_ids") or ()), None),
                    )
                except (VideoWorkflowUnavailable, ValueError, TypeError):
                    continue
                if selector.verified is not True or selector.render_profile_id != profile.get("render_profile_id") or selector.evidence.get("profile_id") != profile.get("video_profile_id"):
                    continue
                family_evidence.append(selector.evidence)
                if postprocess_tools_available and str(selector.evidence.get("runtime_kind") or "local_comfy") == "local_comfy":
                    profile["postprocess_available"] = True
                profile["generation_model_options"].append({"id": model_id, "label": model_labels.get(model_id) or f"{profile.get('label') or 'Video'} · model {index + 1}"})
                if selector.evidence.get("native_h3") is True:
                    profile["video_vae_id"] = selector.evidence.get("video_vae_id", "official")
                    candidate = selector.evidence.get("h3_candidate")
                    profile["generation_method"] = candidate["generation_method"] if isinstance(candidate, Mapping) else ("pika_h3_flex" if selector.evidence.get("pika_h3") else "h3_turbo" if selector.evidence.get("h3_turbo") is True else "h3")
                    if selector.evidence.get("h3_turbo") is True:
                        profile["generation_method"] = "h3_turbo"
                        profile["mode"] = selector.evidence["h3_mode"]
                        profile["relay_hires"] = False
                        ready = await self._turbo_catalog_ready(scope, selector)
                        profile["enabled"] = bool(profile.get("enabled")) and ready
                        profile["turbo_dependency_status"] = "verified" if ready else "unverified"
                        if not ready:
                            profile["unavailable_reason"] = "H3 Turbo の実行時証明が未検証です。"
                        profile["turbo_steps"] = [4, 6, 8]
                        profile["turbo_default_steps"] = 6
                        profile["turbo_strength"] = 1.0
                        profile["turbo_low_vram"] = False
                    if isinstance(candidate, Mapping):
                        profile["relay_hires"] = candidate["relay_hires"]
                        profile["variant_group"] = candidate["variant_group"]
                        profile["verified_canvas"] = dict(candidate["verified_canvas"])
                        if candidate["generation_method"] == "h3_fast_tail":
                            profile["sampling_notice"] = "同じSeedでも通常H3とは映像・音声が異なります。"
                    if selector.evidence.get("pika_h3") or (isinstance(candidate, Mapping) and candidate.get("generation_method") == "pika_h3_flex"):
                        profile["sampling_notice"] = "同じSeedでも通常H3とは映像・音声が異なります。"
                        profile["pika_sampling"] = {"sampler": "lcm", "evaluations": 6, "guidance": 1, "lora_strength": 1, "shift_video": 12, "shift_audio": 3}
                    if selector.evidence.get("native_h3") is True:
                        profile["h3_denoise_fixed"] = 1.0
                        profile["defaults"] = {**(profile.get("defaults") or {}), "denoise": 1.0}
                    profile["h3_lora_options"] = [] if selector.evidence.get("pika_h3") or candidate else [{"id": item.adapter_id, "label": item.label} for item in loras]
                    profile["h3_lora_default_strength"] = 1.0
                if selector.evidence.get("feihou") is True:
                    profile["feihou"] = True
                    profile["feihou_model"] = selector.evidence.get("feihou_model")
                    profile["supported_binding_roles"] = list(selector.evidence.get("supported_binding_roles") or ())
                    profile["feihou_inline_refmod_available"] = False
                    profile["feihou_saved_refmod_available"] = bool(self.saved_refmod_service and selector.evidence.get("feihou_model") == "v0.6-int8-convrot-v2")
                    try:
                        capabilities = await self.h3_runtime_adapter.fresh_capabilities()
                        enums = capabilities.node_input_enums.get("FeiHouEasyH3SampleEnhancer1st", {})
                        profile["feihou_sampler_options"] = list(enums.get("sampler_name", ()))
                        profile["feihou_scheduler_options"] = list(enums.get("scheduler", ()))
                        profile["feihou_inline_refmod_available"] = bool(
                            selector.verified and selector.evidence.get("feihou_model") == "v0.6-int8-convrot-v2"
                            and _feihou_inline_refmod_supported(capabilities))
                        if profile["feihou_inline_refmod_available"]:
                            try:
                                from .feihou_video_execution import verify_inline_refmod_revision
                                await asyncio.to_thread(verify_inline_refmod_revision)
                            except Exception:
                                profile["feihou_inline_refmod_available"] = False
                        if not profile["feihou_sampler_options"] or not profile["feihou_scheduler_options"]:
                            raise ValueError("FeiHou sampling enums missing")
                    except Exception:
                        profile["enabled"] = False
                        profile["unavailable_reason"] = "FeiHou sampling capabilities are unavailable"
                local_projection = selector.evidence.get("local_video_adapter")
                if isinstance(local_projection, Mapping):
                    local_id = local_projection.get("video_adapter_id", local_projection.get("adapter_id"))
                    if isinstance(local_id, str) and re.fullmatch(r"^wad_local_[A-Za-z0-9_-]{8,160}$", local_id):
                        profile["local_video_adapter_id"] = local_id
                    supported_roles = selector.evidence.get("supported_binding_roles")
                    if isinstance(supported_roles, Sequence) and not isinstance(supported_roles, (str, bytes)):
                        profile["supported_binding_roles"] = [
                            dict(role) if isinstance(role, Mapping) else str(role)
                            for role in supported_roles
                            if isinstance(role, (str, Mapping))
                        ]
                    required_binding_roles = local_projection.get("required_binding_roles")
                    if isinstance(required_binding_roles, Sequence) and not isinstance(required_binding_roles, (str, bytes)):
                        profile["required_binding_roles"] = [str(role) for role in required_binding_roles]
                    input_roles = local_projection.get("input_roles")
                    if isinstance(input_roles, Sequence) and not isinstance(input_roles, (str, bytes)):
                        profile["input_roles"] = [dict(role) for role in input_roles if isinstance(role, Mapping)]
                    for shape_key in ("width_multiple", "height_multiple", "frame_multiple", "frame_remainder"):
                        shape_value = local_projection.get(shape_key)
                        if isinstance(shape_value, int) and shape_value > 0:
                            profile[shape_key] = shape_value
                    options = local_projection.get("lora_options", local_projection.get("local_lora_options"))
                    if isinstance(options, Sequence) and not isinstance(options, (str, bytes)):
                        profile["local_lora_options"] = [
                            {
                                "id": str(item.get("id", item.get("adapter_id"))),
                                "label": str(item.get("label", "Local Wan LoRA")),
                                "stages": [str(stage) for stage in (item.get("stages") or ("model",))],
                            }
                            for item in options
                            if isinstance(item, Mapping)
                            and re.fullmatch(r"^wad_[A-Za-z0-9_-]{8,160}$", str(item.get("id", item.get("adapter_id", ""))))
                        ]
                    sampling_controls = selector.evidence.get("local_sampling_controls")
                    if isinstance(sampling_controls, Mapping):
                        profile["local_sampling_controls"] = {
                            str(name): dict(value)
                            for name, value in sampling_controls.items()
                            if isinstance(name, str) and isinstance(value, Mapping)
                        }
                    defaults = selector.evidence.get("defaults")
                    if isinstance(defaults, Mapping) and defaults:
                        profile["defaults"] = dict(defaults)
            model_ids = profile.get("generation_model_ids") or []
            if (family_evidence and len(family_evidence) == len(model_ids)
                    and all(item.get("native_h3") is True and not item.get("h3_candidate") and not item.get("pika_h3")
                            for item in family_evidence)
                    and all(item.get("native_vae_lineage") == family_evidence[0].get("native_vae_lineage")
                            and item.get("compiled_graph_hash") == family_evidence[0].get("compiled_graph_hash")
                            and item.get("supported_binding_roles") == family_evidence[0].get("supported_binding_roles")
                            for item in family_evidence)):
                family_rows.append((profile, family_evidence[0]))
            result.append(profile)
        _project_native_vae_families(family_rows)
        return result

    async def _validate_selection_controls(self, selector: VideoWorkflowSelector, selection: Mapping[str, Any]) -> None:
        if selection.get("render_profile_id") is not None and selection["render_profile_id"] != selector.render_profile_id:
            raise VideoWorkflowUnavailable("video render profile does not match verified selector")
        if selector.evidence.get("feihou") is True:
            if self.h3_runtime_adapter is None:
                raise VideoWorkflowUnavailable("FeiHou runtime is unavailable")
            try:
                capabilities = await self.h3_runtime_adapter.fresh_capabilities()
                enums = capabilities.node_input_enums.get("FeiHouEasyH3SampleEnhancer1st", {})
                parameters = {item.get("name"): item.get("value") for item in selection.get("named_parameters", ()) if isinstance(item, Mapping)}
                if (parameters.get("sampler", "euler") not in enums.get("sampler_name", ())
                        or parameters.get("scheduler", "beta") not in enums.get("scheduler", ())):
                    raise VideoSettingsUnsupported("FeiHou sampler or scheduler is unavailable")
                if parameters.get("inline_refmod", False) is True and (
                        selector.evidence.get("feihou_model") != "v0.6-int8-convrot-v2"
                        or not _feihou_inline_refmod_supported(capabilities)):
                    raise VideoSettingsUnsupported("FeiHou inline RefMod is unavailable")
                if parameters.get("inline_refmod", False) is True:
                    from .feihou_video_execution import verify_inline_refmod_revision
                    try:
                        await asyncio.to_thread(verify_inline_refmod_revision)
                    except Exception as exc:
                        raise VideoSettingsUnsupported("FeiHou inline RefMod revision is unavailable") from exc
            except VideoSettingsUnsupported:
                raise
            except Exception as exc:
                raise VideoWorkflowUnavailable("FeiHou sampling capabilities are unavailable") from exc
        requested_vae = selection.get("h3_video_vae")
        if requested_vae is None and selector.evidence.get("video_vae_id", "official") != "official":
            raise VideoWorkflowUnavailable("H3 video VAE does not match the verified profile")
        if requested_vae is not None:
            from .h3_video_vae import video_vae_filename, video_vae_recognized

            try:
                video_vae_filename(requested_vae)
                if selector.evidence.get("native_h3") is not True or requested_vae != selector.evidence.get("video_vae_id", "official"):
                    raise VideoWorkflowUnavailable("H3 video VAE does not match the verified profile")
                if self.h3_runtime_adapter is None or not video_vae_recognized(await self.h3_runtime_adapter.fresh_capabilities(), requested_vae):
                    raise VideoWorkflowUnavailable("selected H3 video VAE is unavailable")
            except VideoWorkflowUnavailable:
                raise
            except Exception as exc:
                raise VideoWorkflowUnavailable("selected H3 video VAE is unavailable") from exc
        local_sampling_adapter_ids = {item.value for item in LocalVideoAdapterId}
        if selector.adapter_id in local_sampling_adapter_ids:
            raw_named_parameters = selection.get("named_parameters") or ()
            if not isinstance(raw_named_parameters, Sequence) or isinstance(raw_named_parameters, (str, bytes)):
                raise VideoValidationError("video named_parameters must be an array")
            seen_sampling_names: set[str] = set()
            sampling_controls = selector.evidence.get("local_sampling_controls") if isinstance(selector.evidence, Mapping) else None
            for raw_parameter in raw_named_parameters:
                if not isinstance(raw_parameter, Mapping):
                    raise VideoValidationError("video named_parameters must contain objects")
                name = raw_parameter.get("name")
                if name == "steps":
                    raise VideoWorkflowUnavailable("video steps is fixed by the selected workflow version")
                if name != "cfg":
                    continue
                if name in seen_sampling_names:
                    raise VideoValidationError("video named_parameters contains duplicate cfg")
                seen_sampling_names.add(name)
                try:
                    validate_local_sampling_control(selector.adapter_id, "cfg", raw_parameter.get("value"), sampling_controls)
                except LocalVideoAdapterError as exc:
                    raise VideoWorkflowUnavailable(str(exc)) from exc
        raw_local_loras = selection.get("local_loras")
        local_adapter = selection.get("local_video_adapter_id")
        local_projection = selector.evidence.get("local_video_adapter") if isinstance(selector.evidence, Mapping) else None
        projected_local_adapter = None
        runtime_bindings = None
        if isinstance(local_projection, Mapping):
            projected_local_adapter = local_projection.get("video_adapter_id", local_projection.get("adapter_id"))
            runtime_bindings = local_projection.get("runtime_bindings")
        if raw_local_loras not in (None, [], ()):
            if not isinstance(local_adapter, str) or local_adapter != projected_local_adapter:
                raise VideoWorkflowUnavailable("local video adapter does not match verified runtime bindings")
            try:
                validate_wan_local_lora_selections(
                    local_adapter,
                    raw_local_loras,
                    runtime_bindings if isinstance(runtime_bindings, Mapping) else local_projection,
                )
            except LocalVideoAdapterError as exc:
                raise VideoWorkflowUnavailable(str(exc)) from exc
        elif local_adapter is not None and local_adapter != projected_local_adapter:
            raise VideoWorkflowUnavailable("local video adapter does not match verified runtime bindings")
        raw_lora = selection.get("h3_lora")
        raw_loras = selection.get("h3_loras")
        if (selector.evidence.get("pika_h3") or selector.evidence.get("h3_candidate")) and (raw_lora is not None or raw_loras not in (None, [], ())):
            raise VideoWorkflowUnavailable("Protected H3 profile does not accept additional LoRAs")
        if raw_lora is not None and raw_loras not in (None, [], ()):
            raise VideoValidationError("h3_lora and h3_loras cannot be selected together")
        raw_items: list[Any]
        if raw_loras not in (None, [], ()):
            if not isinstance(raw_loras, Sequence) or isinstance(raw_loras, (str, bytes)):
                raise VideoValidationError("h3_loras must be an array")
            if len(raw_loras) > 8:
                raise VideoValidationError("h3_loras has too many selections")
            raw_items = list(raw_loras)
        elif raw_lora is not None:
            raw_items = [raw_lora]
        else:
            return
        if selector.evidence.get("native_h3") is not True:
            raise VideoWorkflowUnavailable("H3 LoRA requires a verified native H3 video profile")
        loras = [VideoH3Lora.model_validate(item) for item in raw_items]
        if len({item.adapter_id for item in loras}) != len(loras):
            raise VideoValidationError("H3 LoRA selections must not contain duplicates")
        inventory, _ = await self._h3_runtime_options()
        available = {item.adapter_id for item in inventory}
        if any(item.adapter_id not in available for item in loras):
            raise VideoWorkflowUnavailable("selected H3 LoRA is not available in the current H3 inventory")

    async def _replay_job(self, scope: ScopeContext, idempotency_key: str, digest: str) -> VideoJob | None:
        prior = self.job_idempotency.get((_scope_key(scope), idempotency_key))
        if prior is None:
            return None
        if prior[1] != digest:
            raise IdempotencyConflict("video job idempotency key was reused with a different body")
        return await self.get_job(scope, prior[0])

    async def _canvas_video_lifecycle_absent(self, scope: ScopeContext, action_key: str) -> bool:
        """履歴が一部でも存在する操作はpayload修復を許可しない。"""
        for step, receipts in (
            ("plan", self.plan_idempotency),
            ("preview", self.preview_idempotency),
            ("apply", self.application_idempotency),
            ("run", self.job_idempotency),
        ):
            if (_scope_key(scope), _canvas_video_lifecycle_key(action_key, step)) in receipts:
                return False
        lookup = getattr(self.queue, "get_run_by_idempotency", None)
        if not callable(lookup):
            return False
        return await lookup(scope, _canvas_video_lifecycle_key(action_key, "run")) is None

    async def _validate_workflow_selection(
        self,
        scope: ScopeContext,
        selection: VideoWorkflowSelection,
        bindings: Sequence[Mapping[str, Any]],
        media_settings: VideoMediaSettings | None = None,
    ) -> VideoWorkflowSelector:
        """Resolve and revalidate a persisted workflow selection.

        Preview/application rows are immutable snapshots, but they are still
        untrusted at every process boundary.  Re-resolving the server-owned
        selector before Apply/Run prevents a tampered profile, model, adapter
        or binding-mode combination from bypassing the capability matrix.
        """

        selector = await self.workflow_registry.resolve_video_selector(
            scope,
            selection.workflow_selector_id,
            workflow_version_id=selection.workflow_version_id,
            model_id=selection.generation_model_id,
            adapter_id=selection.adapter_id,
        )
        await self._validate_selection_controls(selector, selection.model_dump(mode="json"))
        _validate_video_postprocess(selector, media_settings)
        _validate_selector_capability(
            selector,
            {
                "workflow_selection": selection.model_dump(mode="json"),
                "asset_bindings": [dict(item) for item in bindings],
                "media_settings": media_settings.model_dump(mode="json") if media_settings else {},
            },
        )
        await self._resolve_saved_refmod(scope, selection, bindings, selector)
        return selector

    async def _validate_creation_artifact_pin(self, scope: ScopeContext, value: Any) -> dict[str, str] | None:
        """通常Videoの所有文書を正本のscope/current revisionで再検証する。"""
        pin = VideoPlan.creation_pin_valid(value)
        if pin is None:
            return None
        resolver = self.creation_artifact_resolver
        if not callable(resolver):
            raise VideoWorkflowUnavailable("video creation artifact persistence is unavailable")
        try:
            current = resolver(scope, pin["artifact_id"])
            if inspect.isawaitable(current):
                current = await current
        except ScopeViolation:
            raise
        except Exception as exc:
            raise IdempotencyConflict("video creation artifact revision is unavailable") from exc
        if current.media != "video":
            raise VideoValidationError("video creation artifact must be a video")
        if current.revision_id != pin["revision_id"] or current.revision_checksum != pin["revision_checksum"]:
            raise IdempotencyConflict("video creation artifact revision changed")
        return pin

    async def _resolve_recommendations(
        self,
        scope: ScopeContext,
        selector: VideoWorkflowSelector,
        body: dict[str, Any],
    ) -> dict[str, Any]:
        """Resolve shared Preset catalog recommendations into a Video snapshot."""

        raw_refs = body.get("recommendation_preset_refs") or ()
        if not raw_refs:
            if body.get("recommendation_switches"):
                raise VideoValidationError("video recommendation switches require pinned Preset revisions")
            return body
        store = self.recommendation_preset_store
        if store is None:
            raise VideoWorkflowUnavailable("video recommendation PresetStore is unavailable")
        try:
            refs = tuple(RecommendationPresetReference.model_validate({key: value for key, value in dict(item).items() if key != "checksum"}) for item in raw_refs if isinstance(item, Mapping))
            if len(refs) != len(raw_refs):
                raise ValueError("recommendation reference is not an object")
        except Exception as exc:
            raise VideoValidationError("video recommendation preset references are invalid") from exc
        definitions: list[Any] = []
        pins: list[dict[str, Any]] = []
        for ref, raw_ref in zip(refs, raw_refs):
            try:
                if ref.preset_revision_id is not None:
                    loader = getattr(store, "get_revision_by_id", None)
                    if not callable(loader):
                        raise VideoWorkflowUnavailable("video recommendation revision resolver is unavailable")
                    revision = loader(scope, ref.preset_id, ref.preset_revision_id)
                elif ref.preset_revision is not None:
                    loader = getattr(store, "get_revision", None)
                    if not callable(loader):
                        raise VideoWorkflowUnavailable("video recommendation revision resolver is unavailable")
                    revision = loader(scope, ref.preset_id, ref.preset_revision)
                else:
                    loader = getattr(store, "get", None)
                    if not callable(loader):
                        raise VideoWorkflowUnavailable("video recommendation PresetStore is unavailable")
                    revision = loader(scope, ref.preset_id)
                if inspect.isawaitable(revision):
                    revision = await revision
            except VideoWorkflowUnavailable:
                raise
            except Exception as exc:
                raise VideoWorkflowUnavailable("video recommendation Preset revision is unavailable") from exc
            metadata = getattr(revision, "metadata", None)
            if metadata is None and isinstance(revision, Mapping):
                metadata = revision.get("metadata")
            try:
                definitions.extend(recommendation_definitions_from_metadata(metadata if isinstance(metadata, Mapping) else {}))
            except Exception as exc:
                raise VideoValidationError("video recommendation metadata is invalid") from exc
            revision_id = getattr(revision, "revision_id", None)
            revision_number = getattr(revision, "revision", None)
            checksum = getattr(revision, "checksum", None)
            expected_checksum = raw_ref.get("checksum") if isinstance(raw_ref, Mapping) else None
            if expected_checksum is not None and expected_checksum != checksum:
                raise IdempotencyConflict("video recommendation Preset revision checksum is stale")
            pin = {"preset_id": ref.preset_id}
            if ref.preset_revision_id is not None and isinstance(revision_id, str) and revision_id:
                pin["preset_revision_id"] = revision_id
            elif isinstance(revision_number, int):
                pin["preset_revision"] = revision_number
            if isinstance(checksum, str) and checksum:
                pin["checksum"] = checksum
            pins.append(pin)
        selection = body.get("workflow_selection") or {}
        if not isinstance(selection, Mapping):
            raise VideoValidationError("video workflow selection is invalid")
        selected_loras: list[RecommendationResourceRequest] = []
        for raw in selection.get("h3_loras") or ():
            if isinstance(raw, Mapping) and isinstance(raw.get("adapter_id"), str):
                selected_loras.append(RecommendationResourceRequest(resource_id=raw["adapter_id"], settings_enabled=True))
        if selection.get("h3_lora") and isinstance(selection.get("h3_lora"), Mapping):
            raw = selection["h3_lora"]
            if isinstance(raw.get("adapter_id"), str):
                selected_loras.append(RecommendationResourceRequest(resource_id=raw["adapter_id"], settings_enabled=True))
        for raw in selection.get("local_loras") or ():
            if isinstance(raw, Mapping) and isinstance(raw.get("adapter_id"), str):
                selected_loras.append(RecommendationResourceRequest(resource_id=raw["adapter_id"], settings_enabled=True))
        switches = body.get("recommendation_switches") or body.get("recommendation_switches_snapshot") or {}
        try:
            parsed_switches = RecommendationSwitches.model_validate(switches if isinstance(switches, Mapping) else {})
        except Exception as exc:
            raise VideoValidationError("video recommendation switches are invalid") from exc
        model_switch = parsed_switches.model
        lora_switches = parsed_switches.loras
        selected_loras = [
            request.model_copy(
                update={
                    # Video recommendations are explicitly opt-in.  Keep
                    # model and each selected LoRA independent, even when a
                    # shared Preset metadata row carries historical model
                    # defaults.
                    "settings_enabled": (lora_switches.get(request.resolved_resource_id).settings_enabled if lora_switches.get(request.resolved_resource_id) is not None else False),
                    "prompt_enabled": (lora_switches.get(request.resolved_resource_id).prompt_enabled if lora_switches.get(request.resolved_resource_id) is not None else False),
                }
            )
            for request in selected_loras
        ]
        selected_lora_ids = tuple(dict.fromkeys(request.resolved_resource_id for request in selected_loras))
        normalized_switches = {
            "model": {
                "settings_enabled": model_switch.settings_enabled is True,
                "prompt_enabled": model_switch.prompt_enabled is True,
            },
            "loras": {
                resource_id: {
                    "settings_enabled": (
                        lora_switches[resource_id].settings_enabled is True
                        if resource_id in lora_switches
                        else False
                    ),
                    "prompt_enabled": (
                        lora_switches[resource_id].prompt_enabled is True
                        if resource_id in lora_switches
                        else False
                    ),
                }
                for resource_id in selected_lora_ids
            },
        }
        prompt = str(body.get("prompt") or "")
        draft_prompt = body.get("recommendation_draft_prompt")
        if not isinstance(draft_prompt, str) or not draft_prompt:
            draft_prompt = prompt
        resolved = resolve_image_recommendations(
            model_id=selector.model_id,
            selected_loras=selected_loras,
            generation_settings={item.get("name"): item.get("value") for item in selection.get("named_parameters", ()) if isinstance(item, Mapping)},
            positive_prompt=draft_prompt,
            model_settings_enabled=normalized_switches["model"]["settings_enabled"],
            model_prompt_enabled=normalized_switches["model"]["prompt_enabled"],
            recommendations=definitions,
            catalog={"selections": [{"image_model_selection_id": selector.model_id, "model_id": selector.model_id, "lora_options": [{"adapter_id": item.resolved_resource_id} for item in selected_loras], "controls": []}]},
        )
        body["prompt"] = resolved.positive_prompt or draft_prompt
        body["recommendation_draft_prompt"] = draft_prompt
        body["recommendation_trace"] = resolved.execution_payload().get("recommendation_trace", [])
        body["recommendation_audit_trace"] = [item.model_dump(mode="json") for item in resolved.trace]
        body["recommendation_preset_refs"] = pins
        body["recommendation_controls_snapshot"] = dict(resolved.actual_settings)
        body["recommendation_switches_snapshot"] = normalized_switches
        updated_selection = dict(selection)
        named_parameters = [dict(item) for item in (selection.get("named_parameters") or ()) if isinstance(item, Mapping)]
        if resolved.negative_prompt:
            named_parameters = [item for item in named_parameters if item.get("name") != "negative_prompt"]
            named_parameters.append({"name": "negative_prompt", "value": resolved.negative_prompt})
        updated_selection["named_parameters"] = named_parameters
        for field in ("h3_loras", "local_loras"):
            values = updated_selection.get(field)
            if isinstance(values, list):
                adjusted: list[dict[str, Any]] = []
                for index, item in enumerate(values, start=1):
                    if not isinstance(item, Mapping):
                        adjusted.append(item)
                        continue
                    copy_item = dict(item)
                    strength = resolved.actual_settings.get(f"lora_{index}_strength")
                    if isinstance(strength, (int, float)) and not isinstance(strength, bool) and math.isfinite(float(strength)):
                        copy_item["strength"] = strength
                    adjusted.append(copy_item)
                updated_selection[field] = adjusted
        if isinstance(updated_selection.get("h3_lora"), Mapping) and "lora_1_strength" in resolved.actual_settings:
            copy_item = dict(updated_selection["h3_lora"])
            strength = resolved.actual_settings.get("lora_1_strength")
            if isinstance(strength, (int, float)) and not isinstance(strength, bool) and math.isfinite(float(strength)):
                copy_item["strength"] = strength
            updated_selection["h3_lora"] = copy_item
        body["workflow_selection"] = updated_selection
        body.pop("recommendation_switches", None)
        return body

    async def saved_refmod_catalog(self, scope):
        if self.saved_refmod_service is None:
            raise VideoWorkflowUnavailable("保存済みRefModサービスを利用できません。")
        return await self.saved_refmod_service.saved_video_refmods(self._scope(scope))

    async def _resolve_saved_refmod(self, scope, selection, bindings, selector):
        pin = selection.saved_refmod
        if pin is None:
            return None
        if self.saved_refmod_service is None:
            raise VideoWorkflowUnavailable("保存済みRefModサービスを利用できません。")
        if selector.evidence.get("feihou") is not True or selector.evidence.get("feihou_model") != "v0.6-int8-convrot-v2":
            raise VideoWorkflowUnavailable("保存済みRefModにはFeiHou INT8が必要です。")
        from .h3_production import ProductionError
        from .security import AuthenticationError
        try:
            connection = await self.saved_refmod_connection(scope) if self.saved_refmod_connection else None
            if connection:
                resolved = await self.saved_refmod_service.shared_video_refmod(scope, pin.model_dump(), connection)
            else:
                resolved = await self.saved_refmod_service.saved_video_refmod(scope, pin.model_dump())
        except (ProductionError, ScopeViolation, AuthenticationError) as exc:
            raise VideoWorkflowUnavailable("保存済みRefModを利用できません。再選択してください。") from exc
        if bindings:
            raise VideoValidationError("保存済みRefMod使用時は参照画像を追加できません。")
        if any(x.name == "inline_refmod" and x.value is True for x in selection.named_parameters):
            raise VideoValidationError("保存済みRefModとinline抽出は同時に使用できません。")
        return resolved

    async def create_plan(self, scope: ScopeContext | Mapping[str, Any], payload: VideoPlan | Mapping[str, Any], *, idempotency_key: str | None = None) -> VideoPlan:
        scope = self._scope(scope)
        if scope.project_id is None or not scope.can_write():
            raise ScopeViolation("video plan write scope required")
        body = _video_plan_body(payload)
        material_revisions = body.pop("_material_revisions", None)
        if body.get("creation_artifact_pin") is not None:
            body["creation_artifact_pin"] = await self._validate_creation_artifact_pin(scope, body["creation_artifact_pin"])
        reuse_generation = bool(body.pop("_reuse_prompt_generation", False))
        reused_provenance = body.get("_reuse_provenance")
        body.pop("_reuse_provenance", None)
        # Canvas may carry this private semantic hint while proving the
        # selector.  It is consumed at validation time and never persisted as
        # a caller-controlled VideoPlan field; request mode is re-derived from
        # the verified selector at Create Job.
        # Resolve and validate the server-owned workflow/role capability
        # before any natural-language provider call.  Unsupported dynamic
        # roles must fail closed without spending an external LLM request.
        selector_body = body.get("workflow_selection") or body.get("workflow_selector") or {}
        selector = await self.workflow_registry.resolve_video_selector(
            scope,
            str(selector_body.get("workflow_selector_id", selector_body.get("selector_id", body.get("workflow_selector_id", "")))),
            workflow_version_id=selector_body.get("workflow_version_id") or body.get("workflow_version_id"),
            model_id=selector_body.get("generation_model_id") or selector_body.get("model_id") or body.get("model_id"),
            adapter_id=selector_body.get("adapter_id") or body.get("adapter_id"),
        )
        body = await self._resolve_recommendations(scope, selector, body)
        selector_body = body.get("workflow_selection") or selector_body
        raw_bindings = body.get("asset_bindings") or body.get("input_bindings") or ()
        if isinstance(raw_bindings, Sequence) and not isinstance(raw_bindings, (str, bytes)):
            await self._validate_asset_bindings(scope, [item for item in raw_bindings if isinstance(item, Mapping)])
        _validate_selector_capability(selector, body)
        if selector_body.get("saved_refmod") is not None:
            await self._resolve_saved_refmod(scope, VideoWorkflowSelection.model_validate(selector_body), list(raw_bindings), selector)
        await self._validate_selection_controls(selector, selector_body)
        body.pop("_h3_mode", None)
        body.pop("capability", None)
        body.pop("video_capability", None)
        prompt_provenance_internal: Mapping[str, Any] | None = None
        if body.get("mode") == "natural" and not reuse_generation:
            generator = self.prompt_generator
            if generator is None:
                raise VideoWorkflowUnavailable("natural video planning requires a configured LLM assistant")
            generate = getattr(generator, "generate_video_prompt", None)
            if not callable(generate):
                raise VideoWorkflowUnavailable("configured video LLM adapter does not expose generate_video_prompt")
            generated = generate(scope, dict(body))
            if hasattr(generated, "__await__"):
                generated = await generated
            if not isinstance(generated, Mapping) or not isinstance(generated.get("prompt"), str) or not generated.get("prompt", "").strip():
                raise VideoValidationError("video LLM adapter returned no typed prompt")
            body["prompt"] = generated["prompt"]
            if generated.get("provider_id") is not None:
                body["provider_id"] = generated["provider_id"]
            if generated.get("model_id") is not None:
                body["model_id"] = generated["model_id"]
            if generated.get("version_refs") is not None:
                body["version_refs"] = generated["version_refs"]
            prompt_provenance = generated.get("prompt_provenance")
            prompt_provenance_internal = generated.get("prompt_provenance_internal")
            body["prompt_provenance"] = prompt_provenance
            # Consent/budget are durable on PromptRequest/PromptGenerationJob,
            # not semantic VideoPlan fields.
            body.pop("external_egress_approved", None)
            body.pop("max_cost_micros", None)
        elif body.get("mode") == "natural" and isinstance(reused_provenance, Mapping):
            prompt_provenance = dict(reused_provenance)
            body["prompt_provenance"] = prompt_provenance
        else:
            prompt_provenance = None
        _expand_video_materials(body, material_revisions, selector)
        plan = _coerce_plan(scope, body, selector=selector, idempotency_key=idempotency_key)
        key = (_scope_key(scope), plan.idempotency_key)
        prior = self.plan_idempotency.get(key)
        if prior:
            if prior[1] != plan.plan_checksum:
                raise IdempotencyConflict("video plan idempotency key was reused with a different body")
            try:
                return _find_scoped(self.plans, scope, prior[0])[1]
            except KeyError:
                raise VideoNotFound(prior[0]) from None
        self.plans[(_scope_key(scope), plan.video_plan_id)] = plan
        if isinstance(prompt_provenance, Mapping):
            self.prompt_provenance[(_scope_key(scope), plan.video_plan_id)] = dict(prompt_provenance)
        if isinstance(prompt_provenance_internal, Mapping):
            self.prompt_provenance_internal[(_scope_key(scope), plan.video_plan_id)] = dict(prompt_provenance_internal)
        self.plan_idempotency[key] = (plan.video_plan_id, plan.plan_checksum)
        return plan

    async def generate_canvas_branch(
        self,
        scope: ScopeContext | Mapping[str, Any],
        node: Any | None = None,
        payload: Mapping[str, Any] | None = None,
        canvas_node: Any | None = None,
        **adapter_fields: Any,
    ) -> VideoJob:
        """Run a Canvas I2VA branch through the existing Video lifecycle.

        Canvas owns the source node and persists a server-resolved
        ``branch_source_binding`` before dispatch.  This adapter accepts only
        that typed binding plus the child execution selector; it then rechecks
        the current CAS metadata and registry evidence at every existing
        Video boundary.  No H3 store, private queue, or HTTP loopback is
        introduced here.
        """

        scope_obj = self._scope(scope)
        self._require_write(scope_obj)
        if node is None:
            node = canvas_node
        if node is None:
            raise VideoValidationError("Canvas video branch node is required")
        request_payload = dict(adapter_fields)
        request_payload.update(dict(payload or {}))
        node_payload = _canvas_node_value(node, "payload", {})
        if not isinstance(node_payload, Mapping):
            node_payload = {}
        execution = _canvas_node_value(node, "execution")
        execution_kind = _canvas_node_value(execution, "kind")
        node_kind = _canvas_node_value(node, "kind")
        if node_kind != "video" or execution_kind not in {"video", "h3"}:
            raise VideoValidationError("Canvas video branch requires a video child and video/H3 execution")

        operation = node_payload.get("branch_operation") or node_payload.get("operation") or request_payload.get("branch_operation") or request_payload.get("operation")
        if operation != CANVAS_VIDEO_I2VA_OPERATION:
            raise VideoValidationError("unsupported Canvas video branch operation")

        binding_raw = node_payload.get("branch_source_binding")
        request_binding_raw = request_payload.get("branch_source_binding")
        if binding_raw is None:
            binding_raw = request_binding_raw
        elif request_binding_raw is not None:
            # A dispatcher payload may echo the server-owned node snapshot;
            # reject a disagreement instead of choosing whichever copy was
            # convenient for the caller.
            if _canvas_video_binding(binding_raw) != _canvas_video_binding(request_binding_raw):
                raise IdempotencyConflict("Canvas video branch source binding does not match its node pin")
        binding = _canvas_video_binding(binding_raw)

        lineage = node_payload.get("branch_source_lineage")
        if lineage is None:
            lineage = request_payload.get("branch_source_lineage")
        if lineage is not None:
            if not isinstance(lineage, Mapping):
                raise VideoValidationError("Canvas video branch source lineage is invalid")
            for key in ("source_type", "source_id", "source_checksum"):
                if key in lineage and lineage.get(key) != getattr(binding, key):
                    raise IdempotencyConflict("Canvas video branch source lineage does not match its binding")

        selector_id = _canvas_node_value(execution, "workflow_selector_id")
        if not isinstance(selector_id, str) or not re.fullmatch(r"^wsl_[A-Za-z0-9_-]{8,160}$", selector_id):
            raise VideoWorkflowUnavailable("Canvas video branch requires a server-issued workflow selector")
        resolver = getattr(self.workflow_registry, "resolve_video_selector", None)
        if not callable(resolver):
            raise VideoWorkflowUnavailable("video workflow registry is unavailable")
        selector_kwargs: dict[str, Any] = {}
        execution_version = _canvas_node_value(execution, "workflow_version_id")
        if execution_version is not None:
            selector_kwargs["workflow_version_id"] = execution_version
        resolved = resolver(scope_obj, selector_id, **selector_kwargs)
        if hasattr(resolved, "__await__"):
            resolved = await resolved
        if isinstance(resolved, Mapping):
            resolved = VideoWorkflowSelector.model_validate(resolved)
        if not isinstance(resolved, VideoWorkflowSelector) or not resolved.verified:
            raise VideoWorkflowUnavailable("Canvas video branch selector is not verified")
        selector = resolved
        _selector_h3_mode(selector, [binding.model_dump(mode="json")], requested_mode="I2VA", canvas=True)
        _validate_selector_capability(
            selector,
            {
                "capability": "image_to_video",
                "_h3_mode": "I2VA",
                "asset_bindings": [binding.model_dump(mode="json")],
            },
        )

        if "request" in request_payload:
            prompt_value = request_payload.get("request")
            if not isinstance(prompt_value, str) or not prompt_value.strip():
                raise VideoValidationError("Canvas video branch request is empty")
        else:
            prompt_value = node_payload.get("prompt") or _canvas_node_value(node, "instruction") or node_payload.get("instruction") or _canvas_node_value(node, "title")
        prompt = str(prompt_value or "").strip()
        if not prompt:
            raise VideoValidationError("Canvas video branch requires an instruction")
        action_key = _canvas_video_action_key(request_payload, node)
        try:
            media_settings = _canvas_video_media_settings(selector, node_payload, request_payload)
        except VideoValidationError:
            # 旧UIが転送した固定denoiseだけを修復候補にする。任意の不支持設定、
            # 結果不明の既存Plan/Run、異なる値を黙って捨てることはない。
            settings = request_payload.get("generation_settings")
            if not isinstance(settings, Mapping) or isinstance(settings.get("denoise"), bool) or settings.get("denoise") != 1.0 or selector.evidence.get("native_h3") is not True:
                raise
            normalized = {key: value for key, value in settings.items() if key != "denoise"}
            _canvas_video_media_settings(selector, node_payload, {**request_payload, "generation_settings": normalized})
            if not await self._canvas_video_lifecycle_absent(scope_obj, action_key):
                raise
            raise CanvasVideoLegacySettingsRejected("Legacy Canvas video settings were rejected before dispatch") from None

        plan_key = _canvas_video_lifecycle_key(action_key, "plan")
        preview_key = _canvas_video_lifecycle_key(action_key, "preview")
        apply_key = _canvas_video_lifecycle_key(action_key, "apply")
        run_key = _canvas_video_lifecycle_key(action_key, "run")
        plan = await self.create_plan(
            scope_obj,
            {
                "workspace_id": scope_obj.workspace_id,
                "project_id": scope_obj.project_id,
                "purpose": "video_prompt",
                "mode": "manual",
                "prompt": prompt,
                # All workflow/model/profile/adapter values come from the
                # verified registry result above, never from Canvas JSON.
                "workflow_selection": selector.as_selection().model_dump(mode="json"),
                "asset_bindings": [binding.model_dump(mode="json")],
                "media_settings": media_settings.model_dump(mode="json"),
                "capability": "image_to_video",
                "_h3_mode": "I2VA",
                "idempotency_key": plan_key,
            },
            idempotency_key=plan_key,
        )
        preview = await self.preview_plan(
            scope_obj,
            plan.video_plan_id,
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key=preview_key,
        )
        application = await self.apply_preview(
            scope_obj,
            preview.video_preview_id,
            idempotency_key=apply_key,
            expected_preview_checksum=preview.preview_checksum,
        )
        return await self.run_application(
            scope_obj,
            application.video_application_id,
            proposal_checksum=application.proposal_checksum,
            idempotency_key=run_key,
        )

    async def reuse_plan(self, scope: ScopeContext | Mapping[str, Any], source_plan_id: str, payload: Mapping[str, Any]) -> VideoPlan:
        """Create a natural plan from a scoped immutable Prompt revision.

        Reuse is not a provider shortcut: the source revision is loaded from
        the shared Prompt Assistant store, checksum-pinned, and edited through
        its typed revision API so the new provenance has a distinct child
        revision and parent link.
        """

        scope_obj = self._scope(scope)
        self._require_write(scope_obj)
        source = await self.get_plan(scope_obj, source_plan_id)
        creation_pin = await self._validate_creation_artifact_pin(scope_obj, payload.get("creation_artifact_pin") or source.creation_artifact_pin)
        if payload.get("expected_source_plan_checksum") != source.plan_checksum:
            raise IdempotencyConflict("source video plan checksum is stale")
        revision_id = str(payload.get("source_prompt_revision_id") or "")
        if source.prompt_provenance is None or source.prompt_provenance.prompt_revision_id != revision_id:
            raise VideoValidationError("source prompt revision is not the immutable revision used by the plan")
        generator = self.prompt_generator
        prompt_store = getattr(generator, "prompt_store", None)
        if generator is None or prompt_store is None or not callable(getattr(prompt_store, "get_revision", None)):
            raise VideoWorkflowUnavailable("Prompt Assistant revision store is unavailable")
        revision = await prompt_store.get_revision(scope_obj, revision_id)
        source_revision_checksum = _checksum(revision.output.model_dump(mode="json"))
        if payload.get("expected_source_revision_checksum") != source_revision_checksum:
            raise IdempotencyConflict("source prompt revision checksum is stale")
        if getattr(revision, "snapshot_status", "ready") != "ready":
            raise VideoWorkflowUnavailable("source prompt revision requires repair")
        provider_id = payload.get("provider_id")
        model_id = payload.get("model_id")
        if not isinstance(provider_id, str) or not isinstance(model_id, str):
            raise VideoValidationError("reused video plans require a provider and model")
        generator._internal_provider_model(provider_id, model_id, catalog=generator._provider_catalog())
        refs = payload.get("version_refs")
        if not isinstance(refs, Mapping):
            raise VideoValidationError("reused video plans require version_refs")
        system_version, few_version, output_version = generator._requested_versions(refs)
        loader = getattr(prompt_store, "assets", None)
        if loader is None or not callable(getattr(loader, "load", None)):
            raise VideoWorkflowUnavailable("Prompt Assistant asset loader is unavailable")
        assets = loader.load("video", purpose="video_prompt", system_version=system_version, few_shot_version=few_version, output_version=output_version)
        expected_refs = generator._version_refs(assets)
        if json.dumps(dict(refs), sort_keys=True, separators=(",", ":")) != json.dumps(expected_refs, sort_keys=True, separators=(",", ":")):
            raise VideoValidationError("reused version_refs do not match immutable assistant assets")
        from .llm import PromptOutput

        prompt = str(payload.get("prompt") or revision.output.positive).strip()
        if not prompt:
            raise VideoValidationError("reused prompt is empty")
        # Always create a child typed revision, even when the text is
        # unchanged, so parent_prompt_revision_id differs and reuse is
        # auditable after a restart.
        edited_output = revision.output.model_copy(update={"positive": prompt})
        edit_key = "video-reuse-edit-" + hashlib.sha256(str(payload.get("idempotency_key")).encode("utf-8")).hexdigest()[:32]
        child_revision = await prompt_store.edit_draft(scope_obj, revision.draft_id, PromptOutput.model_validate(edited_output.model_dump(mode="json")), idempotency_key=edit_key)
        draft = await prompt_store.get_draft(scope_obj, revision.draft_id)
        bindings = payload.get("asset_bindings") or ()
        context_assets: list[str] = []
        context_outputs: list[str] = []
        context_refs: list[VideoPromptContextRef] = []
        for item in bindings:
            if not isinstance(item, Mapping):
                continue
            source_type = str(item.get("source_type"))
            source_id = str(item.get("source_id"))
            role = str(item.get("role"))
            context_role = "reference" if role in {"first_frame", "last_frame", "reference_picture", "reference_video"} else ("source" if role == "reference_audio" else "control")
            context_refs.append(VideoPromptContextRef(source_type=source_type, source_id=source_id, role=context_role))
            (context_assets if source_type == "asset" else context_outputs).append(source_id)
        child_checksum = _checksum(child_revision.output.model_dump(mode="json"))
        provenance = VideoPromptProvenance(source="reused", prompt_generation_job_id=draft.job_id, prompt_draft_id=draft.draft_id, prompt_revision_id=child_revision.revision_id, parent_prompt_revision_id=revision_id, input_checksum=revision.input_checksum or body_digest(revision.input.model_dump(mode="json")), output_checksum=child_checksum, provider_id=provider_id, model_id=model_id, raw_output_ref=VideoPromptRawOutputRef(source_type="prompt_revision", source_id=revision_id, checksum=source_revision_checksum), context_asset_ids=tuple(dict.fromkeys(context_assets)), context_output_version_ids=tuple(dict.fromkeys(context_outputs)), context_refs=tuple(context_refs))
        body = dict(payload)
        if creation_pin is not None:
            body["creation_artifact_pin"] = creation_pin
        for key in ("source_prompt_revision_id", "expected_source_plan_checksum", "expected_source_revision_checksum"):
            body.pop(key, None)
        body.update({"mode": "natural", "purpose": "video_prompt", "prompt": prompt, "prompt_provenance": provenance.model_dump(mode="json"), "_reuse_prompt_generation": True, "_reuse_provenance": provenance.model_dump(mode="json")})
        return await self.create_plan(scope_obj, body, idempotency_key=str(payload["idempotency_key"]))

    async def get_plan_by_idempotency(
        self, scope: ScopeContext | Mapping[str, Any], idempotency_key: str
    ) -> VideoPlan:
        scope_obj = self._scope(scope)
        key = _scope_key(scope_obj)
        prior = self.plan_idempotency.get((key, idempotency_key))
        plan = self.plans.get((key, prior[0])) if prior else None
        if plan is None:
            raise VideoNotFound(idempotency_key)
        return plan

    async def get_plan(self, scope: ScopeContext | Mapping[str, Any], video_plan_id: str) -> VideoPlan:
        scope = self._scope(scope)
        try:
            return _find_scoped(self.plans, scope, video_plan_id)[1]
        except KeyError:
            raise VideoNotFound(video_plan_id) from None

    async def apply_prompt_revision(
        self,
        scope: ScopeContext | Mapping[str, Any],
        video_plan_id: str,
        *,
        prompt: str,
        prompt_revision_id: str,
        expected_plan_checksum: str | None = None,
    ) -> VideoPlan:
        """CAS-update a plan after the shared PromptDraft Apply."""

        scope = self._scope(scope)
        self._require_write(scope)
        async with self._lock:
            try:
                plan = _find_scoped(self.plans, scope, video_plan_id)[1]
            except KeyError:
                raise VideoNotFound(video_plan_id) from None
            provenance = plan.prompt_provenance
            if provenance is not None and provenance.prompt_revision_id == prompt_revision_id:
                if plan.prompt != prompt:
                    raise IdempotencyConflict("video prompt revision is reused with different content")
                return plan
            if expected_plan_checksum is not None and plan.plan_checksum != expected_plan_checksum:
                raise IdempotencyConflict("video plan changed since assistant proposal")
            if provenance is not None:
                provenance = provenance.model_copy(
                    update={
                        "prompt_revision_id": prompt_revision_id,
                        "parent_prompt_revision_id": provenance.prompt_revision_id,
                    }
                )
            body = plan.model_dump(mode="json")
            body.update({"prompt": prompt, "prompt_provenance": provenance.model_dump(mode="json") if provenance is not None else None})
            body["plan_checksum"] = _checksum(
                {key: value for key, value in body.items() if key not in {"plan_checksum", "created_at", "updated_at"}}
            )
            updated = VideoPlan.model_validate(body)
            self.plans[(_scope_key(scope), video_plan_id)] = updated
            return updated

    async def preview_plan(self, scope: ScopeContext | Mapping[str, Any], video_plan_id: str, *, expected_plan_checksum: str | None = None, idempotency_key: str = "video-preview-0001") -> VideoPreview:
        scope = self._scope(scope)
        self._require_write(scope)
        plan = await self.get_plan(scope, video_plan_id)
        plan_bindings = [item.model_dump(mode="json") for item in plan.asset_bindings]
        await self._validate_workflow_selection(scope, plan.workflow_selection, plan_bindings, plan.media_settings)
        await self._validate_asset_bindings(scope, plan_bindings)
        if expected_plan_checksum and expected_plan_checksum != plan.plan_checksum:
            raise IdempotencyConflict("video plan checksum is stale")
        if not IDEMPOTENCY.fullmatch(idempotency_key):
            raise VideoValidationError("video preview idempotency key is invalid")
        preview_digest = body_digest({"plan_id": plan.video_plan_id, "plan_checksum": plan.plan_checksum, "expected_plan_checksum": expected_plan_checksum})
        preview_key = (_scope_key(scope), idempotency_key)
        prior = self.preview_idempotency.get(preview_key)
        if prior is not None:
            if prior[1] != preview_digest:
                raise IdempotencyConflict("video preview idempotency key was reused with a different plan")
            try:
                return _find_scoped(self.previews, scope, prior[0])[1]
            except KeyError:
                raise VideoNotFound(prior[0]) from None
        rendered = json.dumps({"prompt": plan.prompt, "workflow_selection": plan.workflow_selection.model_dump(mode="json"), "asset_bindings": [item.model_dump(mode="json") for item in plan.asset_bindings], "media_settings": plan.media_settings.model_dump(mode="json")}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        preview = VideoPreview(video_plan_id=plan.video_plan_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "", prompt=plan.prompt, workflow_selection=plan.workflow_selection, asset_bindings=plan.asset_bindings, media_settings=plan.media_settings, plan_checksum=plan.plan_checksum, preview_checksum=_checksum({"plan": plan.plan_checksum, "rendered": rendered}), rendered_preview=rendered)
        self.previews[(_scope_key(scope), preview.video_preview_id)] = preview
        self.preview_idempotency[preview_key] = (preview.video_preview_id, preview_digest)
        return preview

    async def get_preview(self, scope: ScopeContext | Mapping[str, Any], video_preview_id: str) -> VideoPreview:
        scope = self._scope(scope)
        try:
            return _find_scoped(self.previews, scope, video_preview_id)[1]
        except KeyError:
            raise VideoNotFound(video_preview_id) from None

    async def apply_preview(self, scope: ScopeContext | Mapping[str, Any], video_preview_id: str, *, idempotency_key: str, expected_preview_checksum: str) -> VideoApplication:
        scope = self._scope(scope)
        self._require_write(scope)
        preview = await self.get_preview(scope, video_preview_id)
        plan = await self.get_plan(scope, preview.video_plan_id)
        if (
            preview.plan_checksum != plan.plan_checksum
            or preview.workflow_selection != plan.workflow_selection
            or preview.asset_bindings != plan.asset_bindings
        ):
            raise IdempotencyConflict("video preview does not match its immutable plan snapshot")
        # Re-resolve scoped inputs at the confirmation boundary.  A preview
        # is immutable, but its referenced Asset/OutputVersion may have been
        # replaced or quarantined between preview and Apply.  Never issue an
        # application receipt for a stale checksum or cross-scope binding.
        preview_bindings = [item.model_dump(mode="json") for item in preview.asset_bindings]
        await self._validate_workflow_selection(scope, preview.workflow_selection, preview_bindings, preview.media_settings)
        await self._validate_asset_bindings(scope, preview_bindings)
        if expected_preview_checksum != preview.preview_checksum:
            raise IdempotencyConflict("video preview checksum is stale")
        if not IDEMPOTENCY.fullmatch(idempotency_key):
            raise VideoValidationError("video application idempotency key is invalid")
        application_digest = body_digest({"preview_id": preview.video_preview_id, "preview_checksum": preview.preview_checksum, "confirmed": True})
        application_key = (_scope_key(scope), idempotency_key)
        prior = self.application_idempotency.get(application_key)
        if prior is not None:
            if prior[1] != application_digest:
                raise IdempotencyConflict("video application idempotency key was reused with a different preview")
            try:
                return _find_scoped(self.applications, scope, prior[0])[1]
            except KeyError:
                raise VideoNotFound(prior[0]) from None
        app_id = opaque_id("vapp")
        application = VideoApplication(video_application_id=app_id, video_plan_id=preview.video_plan_id, video_preview_id=preview.video_preview_id, workspace_id=scope.workspace_id, project_id=scope.project_id or "", prompt=preview.prompt, workflow_selection=preview.workflow_selection, asset_bindings=preview.asset_bindings, media_settings=preview.media_settings, status="awaiting_confirmation", proposal_checksum=_checksum({"preview": preview.preview_checksum, "application": app_id}), semantic_diff=({"field": "prompt", "before": None, "after": preview.prompt}, {"field": "workflow_selector", "before": None, "after": preview.workflow_selection.workflow_selector_id}), idempotency_key=idempotency_key)
        self.applications[(_scope_key(scope), app_id)] = application
        self.application_idempotency[application_key] = (app_id, application_digest)
        return application

    @staticmethod
    def _request(
        plan: VideoPlan,
        job_id: str,
        retry_of: str | None = None,
        *,
        application_id: str | None = None,
        prompt_pin: GenerationPromptPin | None = None,
        selector: VideoWorkflowSelector | None = None,
        turbo_authorized: bool = False,
    ) -> dict[str, Any]:
        if plan.workflow_selection.generation_method == H3GenerationMethod.TURBO or (selector is not None and selector.evidence.get("h3_turbo") is True):
            if not turbo_authorized or selector is None:
                raise VideoWorkflowUnavailable("H3 Turbo runtime dependencies are unverified")
            normalize_h3_turbo_contract(selector, plan.workflow_selection, [item.model_dump(mode="json") for item in plan.asset_bindings])
            registry = selector.evidence.get("turbo_registry")
            if not isinstance(registry, Mapping) or not HEX64.fullmatch(str(registry.get("compiled_graph_hash") or "")):
                raise VideoWorkflowUnavailable("H3 Turbo registry evidence is unavailable")
        prompt_pin = prompt_pin if prompt_pin is not None else _video_prompt_pin(plan)
        input_bindings = [item.model_dump(mode="json") for item in plan.asset_bindings]
        request = {
            "output_kind": "video",
            "purpose": "video_prompt",
            "video_plan_id": plan.video_plan_id,
            "video_application_id": application_id,
            "video_job_id": job_id,
            "video_mode": plan.mode,
            "video_selector_id": plan.workflow_selection.workflow_selector_id,
            "workflow_version_id": plan.workflow_selection.workflow_version_id,
            "model_id": plan.workflow_selection.generation_model_id,
            "adapter_id": plan.workflow_selection.adapter_id,
            **({"generation_method": plan.workflow_selection.generation_method.value} if plan.workflow_selection.generation_method is not None else {}),
            **({"relay_hires": plan.workflow_selection.relay_hires} if plan.workflow_selection.relay_hires is not None else {}),
            **({"h3_video_vae": plan.workflow_selection.h3_video_vae} if plan.workflow_selection.h3_video_vae is not None else {}),
            **({"typed_local_video_adapter_id": plan.workflow_selection.local_video_adapter_id} if plan.workflow_selection.local_video_adapter_id is not None else {}),
            "prompt": prompt_pin.compiled_prompt if prompt_pin is not None else plan.prompt,
            "named_inputs": dict(plan.named_inputs),
            "recommendation_trace": [dict(item) for item in plan.recommendation_trace],
            "recommendation_preset_refs": [dict(item) for item in plan.recommendation_preset_refs],
            "recommendation_controls_snapshot": dict(plan.recommendation_controls_snapshot),
            "recommendation_switches_snapshot": dict(plan.recommendation_switches_snapshot),
            "media_settings": plan.media_settings.model_dump(mode="json"),
            # ``input_bindings`` remains for existing Video consumers.  H3's
            # worker binder reads the canonical ``asset_bindings`` envelope;
            # both values are the same immutable typed snapshot.
            "input_bindings": input_bindings,
            "asset_bindings": input_bindings,
            "input_asset_ids": [item.source_id for item in plan.asset_bindings if item.source_type == "asset"],
            "retry_of_video_job_id": retry_of,
        }
        if plan.material_bindings:
            request["material_bindings"] = [dict(item) for item in plan.material_bindings]
            request["material_expansion"] = [dict(item) for item in plan.material_expansion]
        if selector is not None and selector.evidence.get("feihou") is True:
            request["feihou"] = True
            request["feihou_file_identities"] = copy.deepcopy(selector.evidence["feihou_file_identities"])
        h3_mode = _selector_h3_mode(selector, input_bindings) if selector is not None else None
        if h3_mode is not None:
            request["h3_mode"] = h3_mode
        if plan.workflow_selection.generation_method == H3GenerationMethod.TURBO:
            request["h3_turbo_settings"] = plan.workflow_selection.h3_turbo_settings.model_dump(mode="json")
            request["workflow_selection"] = plan.workflow_selection.model_dump(mode="json")
            request["compiled_graph_hash"] = registry["compiled_graph_hash"]
            request["h3_turbo_registry"] = copy.deepcopy(dict(registry))
        if plan.workflow_selection.h3_lora is not None:
            if selector is None or selector.evidence.get("native_h3") is not True:
                raise VideoWorkflowUnavailable("H3 LoRA requires a verified native H3 video profile")
            request["workflow_controls"] = {
                "adapter_id": plan.workflow_selection.h3_lora.adapter_id,
                "adapter_strength": plan.workflow_selection.h3_lora.strength,
            }
        elif plan.workflow_selection.h3_loras:
            if selector is None or selector.evidence.get("native_h3") is not True:
                raise VideoWorkflowUnavailable("H3 LoRA requires a verified native H3 video profile")
            request["workflow_controls"] = {
                "h3_loras": [
                    {"adapter_id": item.adapter_id, "strength": item.strength}
                    for item in plan.workflow_selection.h3_loras
                ],
            }
        elif plan.workflow_selection.local_loras:
            if plan.workflow_selection.local_video_adapter_id is None:
                raise VideoWorkflowUnavailable("local video LoRA requires a typed local adapter")
            request["workflow_controls"] = {
                "local_loras": [
                    {
                        "adapter_id": item.adapter_id,
                        "strength": item.strength,
                        "stage": item.stage.value,
                    }
                    for item in plan.workflow_selection.local_loras
                ],
            }
        if prompt_pin is not None:
            request["prompt_pin"] = prompt_pin.model_dump(mode="json")
        if plan.external_submission is not None:
            request["external_video_submission"] = dict(plan.external_submission)
        if plan.creation_artifact_pin is not None:
            request["creation_artifact_pin"] = dict(plan.creation_artifact_pin)
        return request

    async def create_job(self, scope: ScopeContext | Mapping[str, Any], video_plan_id: str, *, idempotency_key: str, retry_of: str | None = None, application_id: str | None = None) -> VideoJob:
        async with self._lock:
            return await self._create_job_locked(scope, video_plan_id, idempotency_key=idempotency_key, retry_of=retry_of, application_id=application_id)

    async def _create_job_locked(self, scope: ScopeContext | Mapping[str, Any], video_plan_id: str, *, idempotency_key: str, retry_of: str | None = None, application_id: str | None = None) -> VideoJob:
        scope = self._scope(scope)
        self._require_write(scope)
        plan = await self.get_plan(scope, video_plan_id)
        if not IDEMPOTENCY.fullmatch(idempotency_key):
            raise VideoValidationError("video job idempotency key is invalid")
        body_digest_value = body_digest({"plan": plan.plan_checksum, "retry_of": retry_of, "application_id": application_id})
        key = (_scope_key(scope), idempotency_key)
        prior = self.job_idempotency.get(key)
        if prior:
            if prior[1] != body_digest_value:
                raise IdempotencyConflict("video job idempotency key was reused with a different body")
            try:
                return _find_scoped(self.jobs, scope, prior[0])[1]
            except KeyError:
                raise VideoNotFound(prior[0]) from None
        selector = await self._validate_workflow_selection(scope, plan.workflow_selection, [item.model_dump(mode="json") for item in plan.asset_bindings], plan.media_settings)
        await self._validate_asset_bindings(scope, [item.model_dump(mode="json") for item in plan.asset_bindings])
        job_id = opaque_id("vjob")
        app_id = application_id or opaque_id("vapp")
        if application_id:
            bound = await self.get_application(scope, application_id)
            if bound.run_id is not None and retry_of is None:
                raise IdempotencyConflict("video application was already submitted with another idempotency key")
            if (
                bound.video_plan_id != plan.video_plan_id
                or bound.workflow_selection != plan.workflow_selection
                or bound.asset_bindings != plan.asset_bindings
            ):
                raise IdempotencyConflict("video application does not match its immutable plan snapshot")
        prompt_pin = await _current_video_prompt_pin(self, scope, plan)
        turbo_authorized = await self._turbo_ready(selector) if plan.workflow_selection.generation_method == H3GenerationMethod.TURBO else False
        run_request = self._request(plan, job_id, retry_of, application_id=app_id, prompt_pin=prompt_pin, selector=selector, turbo_authorized=turbo_authorized)
        saved_refmod = await self._resolve_saved_refmod(scope, plan.workflow_selection, [item.model_dump(mode="json") for item in plan.asset_bindings], selector)
        if saved_refmod is not None:
            run_request["saved_refmod"] = saved_refmod
        run_result = await self.queue.create_run(scope, run_request, idempotency_key=idempotency_key)
        run: RunSnapshot = getattr(run_result, "run", run_result)
        # The explicit fake queue does not have a workflow compiler boundary,
        # but generic Video Job responses still require an immutable manifest
        # discriminator before they become visible.  Pin a deterministic,
        # secret-free fake manifest on the queue's in-memory Run projection;
        # the worker may later replace it with its typed manifest at ingest.
        if getattr(run, "manifest_id", None) is None:
            fake_manifest_id = "man_" + hashlib.sha256(f"video-manifest:{run.run_id}".encode("utf-8")).hexdigest()[:24]
            queue_runs = getattr(self.queue, "_runs", None)
            internal_run = queue_runs.get(run.run_id) if isinstance(queue_runs, Mapping) else None
            if internal_run is not None:
                internal_run.manifest_id = fake_manifest_id
            run = run.model_copy(update={"manifest_id": fake_manifest_id})
        try:
            existing_app = _find_scoped(self.applications, scope, app_id)[1] if application_id else None
        except KeyError:
            existing_app = None
        application = existing_app or VideoApplication(
            video_application_id=app_id,
            video_plan_id=plan.video_plan_id,
            video_preview_id=opaque_id("vpv"),
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            prompt=plan.prompt,
            workflow_selection=plan.workflow_selection,
            asset_bindings=plan.asset_bindings,
            media_settings=plan.media_settings,
            status="confirmed",
            proposal_checksum=_checksum({"plan": plan.plan_checksum, "job": job_id}),
            semantic_diff=({"field": "prompt", "before": None, "after": plan.prompt},),
            idempotency_key=idempotency_key,
        )
        application = application.model_copy(update={"status": "confirmed", "run_id": run.run_id, "confirmed_at": application.confirmed_at or datetime.now(timezone.utc)})
        job = VideoJob(
            video_job_id=job_id,
            video_plan_id=plan.video_plan_id,
            video_application_id=app_id,
            run_id=run.run_id,
            workspace_id=scope.workspace_id,
            project_id=scope.project_id or "",
            purpose="video_prompt",
            status=getattr(run.status, "value", str(run.status)),
            # RunSnapshot.attempt is zero before the first worker claim and
            # increments to one at claim.  Public VideoJob attempts are
            # one-based, so do not add an extra phantom attempt here.
            attempt=max(1, run.attempt),
            retry_of_video_job_id=retry_of,
            **_video_method_projection(plan.workflow_selection),
        )
        self.applications[(_scope_key(scope), app_id)] = application
        self.jobs[(_scope_key(scope), job_id)] = job
        self.job_idempotency[key] = (job_id, body_digest_value)
        return job

    async def run_application(self, scope: ScopeContext | Mapping[str, Any], video_application_id: str, *, proposal_checksum: str, idempotency_key: str) -> VideoJob:
        scope = self._scope(scope)
        self._require_write(scope)
        application = await self.get_application(scope, video_application_id)
        # Recheck the immutable application snapshot at execution time.  This
        # closes the apply→run TOCTOU window if an input Asset was quarantined
        # or its checksum was superseded after confirmation.
        application_bindings = [item.model_dump(mode="json") for item in application.asset_bindings]
        plan = await self.get_plan(scope, application.video_plan_id)
        if application.workflow_selection != plan.workflow_selection or application.asset_bindings != plan.asset_bindings:
            raise IdempotencyConflict("video application does not match its immutable plan snapshot")
        if application.proposal_checksum != proposal_checksum:
            raise IdempotencyConflict("video proposal checksum is stale")
        digest = body_digest({"plan": plan.plan_checksum, "retry_of": None, "application_id": video_application_id})
        replay = await self._replay_job(scope, idempotency_key, digest)
        if replay is not None:
            return replay
        if application.run_id is not None:
            raise IdempotencyConflict("video application was already submitted with another idempotency key")
        await self._validate_workflow_selection(scope, application.workflow_selection, application_bindings, application.media_settings)
        await self._validate_asset_bindings(scope, application_bindings)
        return await self.create_job(scope, application.video_plan_id, idempotency_key=idempotency_key, application_id=video_application_id)

    async def get_job(self, scope: ScopeContext | Mapping[str, Any], video_job_id: str) -> VideoJob:
        scope = self._scope(scope)
        try:
            job_key, job = _find_scoped(self.jobs, scope, video_job_id)
        except KeyError:
            raise VideoNotFound(video_job_id) from None
        run = await self.queue.get_run(scope, job.run_id)
        status_value = getattr(run.status, "value", str(run.status))
        outputs = self._outputs_for_run(scope, run, job)
        try:
            plan = _find_scoped(self.plans, scope, job.video_plan_id)[1]
        except KeyError:
            plan = None
        poster_required = bool(plan is not None and plan.media_settings.poster.enabled)
        if status_value == "succeeded" and poster_required and not any(item.poster.enabled for item in outputs):
            # A GET/history read must not create a shared Run event.  The
            # shared Run remains the source of truth until a trusted worker
            # performs the audited compensating transition.  Worker hydration
            # is the explicit reconcile boundary and converges Job/history.
            if scope.role == MembershipRole.WORKER:
                reconciled = await self._quarantine_shared_run(scope, run.run_id, "poster_missing", reconcile=True)
                status_value = getattr(reconciled.status, "value", str(reconciled.status))
                run = reconciled
        failure = ({"code": (run.quarantine_reason or ("poster_missing" if status_value == "quarantined" else None)), "message": ("requested poster was not published" if status_value == "quarantined" and not run.quarantine_reason else "video run failed"), "retryable": run.quarantine_reason not in {"h3_turbo_submission_uncertain", "h3_turbo_execution_receipt_invalid", "output_recovery_uncertain"} or job.generation_method != H3GenerationMethod.TURBO} if (run.quarantine_reason or status_value == "quarantined") else None)
        updated = job.model_copy(update={"status": status_value, "progress": (1.0 if status_value == "succeeded" else job.progress), "attempt": max(1, run.attempt), "cancel_requested": run.cancel_requested, "error": failure, "outputs": outputs})
        # Hydration for ordinary readers is a projection only.  A trusted
        # worker reconcile may update the fake's durable-like Job projection;
        # OWNER/EDITOR/VIEWER GET/history calls remain side-effect free.
        if scope.role == MembershipRole.WORKER:
            self.jobs[job_key] = updated
        return updated

    async def record_output(self, scope: ScopeContext | Mapping[str, Any], run: RunSnapshot) -> VideoOutput | None:
        """Join fake CAS metadata and reconcile the shared Run/VideoJob.

        The fake worker follows the same boundary as PostgreSQL: media
        validation happens after CAS ingest, and a missing required poster is
        represented by an audited compensating Run quarantine rather than a
        silent VideoJob-only status update.
        """

        scope_obj = self._scope(scope)
        self._require_write(scope_obj, trusted_worker=True)
        if getattr(run, "purpose", None) != "video_prompt" or getattr(run, "output_kind", None) != "video" or not run.video_job_id:
            return None
        try:
            job = await self.get_job(scope_obj, run.video_job_id)
        except VideoNotFound:
            return None
        outputs = self._outputs_for_run(scope_obj, run, job)
        try:
            plan = _find_scoped(self.plans, scope_obj, job.video_plan_id)[1]
        except KeyError:
            plan = None
        poster_required = bool(plan is not None and plan.media_settings.poster.enabled)
        poster_missing = poster_required and not any(item.poster.enabled for item in outputs)
        if poster_missing:
            await self._quarantine_shared_run(scope_obj, run.run_id, "poster_missing")
            updated = job.model_copy(
                update={
                    "status": "quarantined",
                    "progress": 0,
                    "outputs": outputs,
                    "error": {"code": "poster_missing", "message": "requested poster was not published", "retryable": True},
                }
            )
            job_key, _ = _find_scoped(self.jobs, scope_obj, job.video_job_id)
            self.jobs[job_key] = updated
            return None
        updated = job.model_copy(update={"status": "succeeded", "progress": 1, "outputs": outputs, "error": None})
        job_key, _ = _find_scoped(self.jobs, scope_obj, job.video_job_id)
        self.jobs[job_key] = updated
        return outputs[0] if outputs else None

    async def _quarantine_shared_run(self, scope: ScopeContext, run_id: str, reason: str, *, reconcile: bool = False) -> RunSnapshot:
        if scope.role != MembershipRole.WORKER:
            raise ScopeViolation("trusted video worker scope is required")
        quarantine = getattr(self.queue, "reconcile_quarantine" if reconcile else "quarantine", None)
        if callable(quarantine):
            result = quarantine(scope, run_id, reason)
            if hasattr(result, "__await__"):
                result = await result
            return result
        raise VideoWorkflowUnavailable("shared Run quarantine boundary is unavailable")

    def _outputs_for_run(self, scope: ScopeContext, run: RunSnapshot, job: VideoJob) -> tuple[VideoOutput, ...]:
        """Hydrate typed output metadata from the fake queue's CAS projection.

        Worker ingest persists probe dimensions/duration/fps/codec, poster and
        lineage on the shared Asset metadata.  Hydrating that projection here
        keeps the public VideoJob contract useful without inventing provider
        claims when the output boundary has not completed.
        """
        if getattr(run, "output_kind", None) != "video" or not run.output_version_id or not run.output_asset_ids or not run.manifest_id:
            return ()
        assets = getattr(self.queue, "_assets", {})
        asset = None
        for key, value in assets.items() if isinstance(assets, Mapping) else ():
            if isinstance(key, tuple) and len(key) == 3 and key[0] == scope.workspace_id and key[1] == (scope.project_id or "") and key[2] == getattr(value, "checksum", None) and getattr(value, "asset_id", None) in run.output_asset_ids:
                asset = value
                break
        if asset is None:
            return ()
        metadata = dict(getattr(asset, "metadata", None) or {})
        probe = dict(metadata.get("video_probe") or metadata)
        media_type = str(getattr(asset, "mime_type", "video/other") or "video/other").split(";", 1)[0].lower()
        if media_type not in {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska"}:
            media_type = "video/other"
        codec = str(probe.get("video_codec") or "other").lower()
        codec = {"h.264": "h264", "h-264": "h264", "h.265": "h265", "h-265": "h265"}.get(codec, codec)
        if codec not in {"h264", "h265", "vp9", "av1", "prores", "webm", "other"}:
            codec = "other"
        audio_data = probe.get("audio") if isinstance(probe.get("audio"), Mapping) else {}
        has_audio = bool(probe.get("has_audio"))
        audio = VideoAudioSettings(
            enabled=has_audio,
            codec=str(audio_data.get("codec") or ("aac" if has_audio else "none")),
            sample_rate_hz=audio_data.get("sample_rate_hz"),
            channels=audio_data.get("channels"),
        )
        poster_data = probe.get("poster") if isinstance(probe.get("poster"), Mapping) else {}
        poster_checksum = poster_data.get("checksum")
        poster_id = metadata.get("poster_asset_id")
        poster_mode = "first_frame"
        plan = None
        try:
            plan = _find_scoped(self.plans, scope, job.video_plan_id)[1]
            requested_mode = plan.media_settings.poster.mode
            if requested_mode in {"first_frame", "timestamp", "source_asset"}:
                poster_mode = requested_mode
        except KeyError:
            pass
        poster_timestamp_ms = (
            plan.media_settings.poster.timestamp_ms
            if plan is not None and poster_mode == "timestamp"
            else None
        )
        poster = VideoPosterSettings(
            enabled=bool(poster_checksum or poster_id),
            mode=poster_mode,
            timestamp_ms=poster_timestamp_ms,
            asset_id=poster_id if isinstance(poster_id, str) else None,
            source_checksum=poster_checksum if isinstance(poster_checksum, str) else None,
        )
        try:
            output = VideoOutput(
                workspace_id=scope.workspace_id,
                project_id=scope.project_id or "",
                asset_id=str(getattr(asset, "asset_id")),
                output_version_id=run.output_version_id,
                run_id=run.run_id,
                manifest_id=run.manifest_id,
                checksum=str(getattr(asset, "checksum")),
                mime_type=media_type,
                content_url=f"/api/v1/assets/{getattr(asset, 'asset_id')}/content",
                duration_ms=int(probe.get("duration_ms") or getattr(asset, "duration_ms", None) or 1),
                fps=float(probe.get("frame_rate") or 1),
                codec=codec,
                audio=audio,
                poster=poster,
                lineage=VideoOutputLineage(
                    video_plan_id=job.video_plan_id,
                    video_application_id=job.video_application_id,
                    source_asset_ids=tuple(item.source_id for item in _find_scoped(self.plans, scope, job.video_plan_id)[1].asset_bindings if item.source_type == "asset"),
                    source_output_version_ids=tuple(item.source_id for item in _find_scoped(self.plans, scope, job.video_plan_id)[1].asset_bindings if item.source_type == "output_version"),
                ),
                created_at=run.updated_at,
            )
        except (KeyError, TypeError, ValueError):
            return ()
        return (output,)

    async def list_history(self, scope: ScopeContext | Mapping[str, Any], *, limit: int = 50, cursor: str | None = None) -> VideoHistoryPage:
        scope = self._scope(scope)
        values: list[VideoJob] = []
        for key, job in tuple((key, job) for (key, _), job in self.jobs.items() if _scope_key_visible(key, scope)):
            try:
                values.append(await self.get_job(scope, job.video_job_id))
            except VideoNotFound:
                # Preserve the durable receipt if a fake queue has already
                # been torn down; no foreign row is ever added to history.
                values.append(job)
        values.sort(key=lambda item: (item.created_at, item.video_job_id), reverse=True)
        if cursor:
            cursor_at, cursor_id = _parse_history_cursor(cursor)
            values = [
                item for item in values
                if (item.created_at.replace(tzinfo=timezone.utc) if item.created_at.tzinfo is None else item.created_at) < cursor_at
                or ((item.created_at.replace(tzinfo=timezone.utc) if item.created_at.tzinfo is None else item.created_at) == cursor_at and item.video_job_id < cursor_id)
            ]
        selected = tuple(values[: max(1, min(limit, 100))])
        return VideoHistoryPage(items=selected, next_cursor=_history_cursor(selected[-1].created_at, selected[-1].video_job_id) if len(values) > len(selected) and selected else None)

    async def cancel_job(self, scope: ScopeContext | Mapping[str, Any], video_job_id: str, *, idempotency_key: str | None = None) -> VideoJob:
        scope = self._scope(scope)
        self._require_write(scope)
        idempotency_key = idempotency_key or f"video-cancel-{video_job_id}"
        job = await self.get_job(scope, video_job_id)
        digest = body_digest({"action": "cancel", "video_job_id": video_job_id})
        command_key = (_scope_key(scope), "cancel", idempotency_key)
        prior = self.command_idempotency.get(command_key)
        if prior is not None:
            if prior[0] != digest:
                raise IdempotencyConflict("video cancel idempotency key was reused for another job")
            return await self.get_job(scope, video_job_id)
        run = await self.queue.cancel(scope, job.run_id)
        updated = job.model_copy(update={"status": getattr(run.status, "value", str(run.status)), "progress": (1.0 if getattr(run.status, "value", str(run.status)) == "succeeded" else job.progress), "attempt": max(1, run.attempt), "cancel_requested": bool(run.cancel_requested)})
        job_key, _ = _find_scoped(self.jobs, scope, video_job_id)
        self.jobs[job_key] = updated
        self.command_idempotency[command_key] = (digest, video_job_id, updated)
        return updated

    async def retry_job(self, scope: ScopeContext | Mapping[str, Any], video_job_id: str, *, idempotency_key: str) -> VideoJob:
        scope = self._scope(scope)
        self._require_write(scope)
        old = await self.get_job(scope, video_job_id)
        if old.generation_method == H3GenerationMethod.TURBO and isinstance(old.error, Mapping) and old.error.get("code") in {"h3_turbo_submission_uncertain", "h3_turbo_execution_receipt_invalid", "output_recovery_uncertain"}:
            raise VideoWorkflowUnavailable("H3 Turbo submission outcome is uncertain; retry is unavailable")
        if old.status not in {"failed", "cancelled", "quarantined"}:
            raise VideoValidationError("video retry requires a failed, cancelled, or quarantined job")
        plan = await self.get_plan(scope, old.video_plan_id)
        return await self.create_job(scope, plan.video_plan_id, idempotency_key=idempotency_key, retry_of=old.video_job_id, application_id=old.video_application_id)

    async def get_application(self, scope: ScopeContext | Mapping[str, Any], video_application_id: str) -> VideoApplication:
        scope = self._scope(scope)
        try:
            return _find_scoped(self.applications, scope, video_application_id)[1]
        except KeyError:
            raise VideoNotFound(video_application_id) from None


class PostgresVideoStore(InMemoryVideoStore):
    """PostgreSQL implementation with scoped rows and transactional Run bind."""

    def __init__(self, session_factory: Any, run_store: Any, *, workflow_registry: VideoWorkflowRegistry | None = None, prompt_generator: Any | None = None, asset_metadata_resolver: Any | None = None, h3_runtime_adapter: Any | None = None, preset_store: Any | None = None, h3_turbo_verifier: H3TurboRuntimeVerifier | None = None) -> None:
        # The in-process maps are a short-lived projection only; all public
        # production reads hydrate from PostgreSQL below.
        super().__init__(run_store, workflow_registry=workflow_registry, asset_metadata_resolver=asset_metadata_resolver, h3_runtime_adapter=h3_runtime_adapter, preset_store=preset_store, h3_turbo_verifier=h3_turbo_verifier)
        self.session_factory = session_factory
        self.run_store = run_store
        # A production natural-language plan must cross the shared LLM
        # Assistant/provider adapter.  ``None`` is intentionally fail-closed;
        # only the explicit InMemory fake uses deterministic prompt preview.
        self.prompt_generator = prompt_generator

    async def _canvas_video_lifecycle_absent(self, scope: ScopeContext, action_key: str) -> bool:
        from .models import IdempotencyKey, Run, VideoApplicationRecord, VideoJobRecord, VideoPlanRecord, VideoPreviewRecord

        # Run本体だけでなく予約receiptも照合する。一部commitや結果不明は修復不可。
        async with self.session_factory() as session:
            for model, step, key_column in (
                (VideoPlanRecord, "plan", VideoPlanRecord.idempotency_key),
                (VideoPreviewRecord, "preview", VideoPreviewRecord.idempotency_key),
                (VideoApplicationRecord, "apply", VideoApplicationRecord.idempotency_key),
                (VideoJobRecord, "run", VideoJobRecord.idempotency_key),
                (Run, "run", Run.idempotency_key),
                (IdempotencyKey, "run", IdempotencyKey.key),
            ):
                existing = await session.scalar(select(model.id).where(model.principal_id == scope.principal_id, model.workspace_id == scope.workspace_id, model.project_id == scope.project_id, key_column == _canvas_video_lifecycle_key(action_key, step)).limit(1))
                if existing is not None:
                    return False
        return True

    async def _replay_job(self, scope: ScopeContext, idempotency_key: str, digest: str) -> VideoJob | None:
        from .models import VideoJobRecord

        async with self.session_factory() as session:
            existing = await session.scalar(select(VideoJobRecord).where(VideoJobRecord.principal_id == scope.principal_id, VideoJobRecord.workspace_id == scope.workspace_id, VideoJobRecord.project_id == scope.project_id, VideoJobRecord.idempotency_key == idempotency_key))
            if existing is None:
                return None
            if existing.request_digest != digest:
                raise IdempotencyConflict("video job idempotency key was reused with a different body")
            job_id = existing.id
        return await self.get_job(scope, job_id)

    async def create_plan(self, scope: ScopeContext | Mapping[str, Any], payload: VideoPlan | Mapping[str, Any], *, idempotency_key: str | None = None) -> VideoPlan:
        from .models import VideoPlanRecord

        scope_obj = self._scope(scope)
        if scope_obj.project_id is None or not scope_obj.can_write():
            raise ScopeViolation("video plan write scope required")
        body = _video_plan_body(payload)
        material_revisions = body.pop("_material_revisions", None)
        if body.get("creation_artifact_pin") is not None:
            body["creation_artifact_pin"] = await self._validate_creation_artifact_pin(scope_obj, body["creation_artifact_pin"])
        reuse_generation = bool(body.pop("_reuse_prompt_generation", False))
        reused_provenance = body.get("_reuse_provenance")
        body.pop("_reuse_provenance", None)
        request_key = idempotency_key or (str(body.get("idempotency_key")) if body.get("idempotency_key") else None)
        request_body = dict(body)
        volatile_fields = ("video_plan_id", "plan_checksum", "created_at", "updated_at", "idempotency_key", "prompt_provenance")
        # A natural plan's prompt is provider-generated after this digest is
        # computed, so retain the historical exclusion only for that initial
        # generation request.  Manual prompt text is caller intent and must be
        # part of the idempotency body.
        if body.get("mode") == "natural" and not reuse_generation:
            volatile_fields = (*volatile_fields, "prompt")
        for volatile in volatile_fields:
            request_body.pop(volatile, None)
        request_digest = body_digest(request_body)
        if request_key:
            # Replay a durable natural plan before invoking the provider.  A
            # process restart or a temporarily unavailable Ollama endpoint
            # must not turn an exact idempotent retry into a new provider call.
            async with self.session_factory() as session:
                existing_request = await session.scalar(select(VideoPlanRecord).where(VideoPlanRecord.principal_id == scope_obj.principal_id, VideoPlanRecord.workspace_id == scope_obj.workspace_id, VideoPlanRecord.project_id == scope_obj.project_id, VideoPlanRecord.idempotency_key == request_key).with_for_update())
                if existing_request is not None:
                    if getattr(existing_request, "request_digest", None) != request_digest:
                        raise IdempotencyConflict("video plan idempotency key was reused with a different body")
                    return self._plan_from_row(existing_request)
        # Validate the selected workflow and all declared role/media pairs
        # before invoking the natural-language provider.
        selector_body = body.get("workflow_selection") or body.get("workflow_selector") or {}
        selector = await self.workflow_registry.resolve_video_selector(
            scope_obj,
            str(selector_body.get("workflow_selector_id", selector_body.get("selector_id", body.get("workflow_selector_id", "")))),
            workflow_version_id=selector_body.get("workflow_version_id") or body.get("workflow_version_id"),
            model_id=selector_body.get("generation_model_id") or selector_body.get("model_id") or body.get("model_id"),
            adapter_id=selector_body.get("adapter_id") or body.get("adapter_id"),
        )
        body = await self._resolve_recommendations(scope_obj, selector, body)
        selector_body = body.get("workflow_selection") or selector_body
        raw_bindings = body.get("asset_bindings") or body.get("input_bindings") or ()
        if isinstance(raw_bindings, Sequence) and not isinstance(raw_bindings, (str, bytes)):
            await self._validate_asset_bindings(scope_obj, [item for item in raw_bindings if isinstance(item, Mapping)])
        _validate_selector_capability(selector, body)
        if selector_body.get("saved_refmod") is not None:
            await self._resolve_saved_refmod(scope_obj, VideoWorkflowSelection.model_validate(selector_body), list(raw_bindings), selector)
        await self._validate_selection_controls(selector, selector_body)
        body.pop("_h3_mode", None)
        body.pop("capability", None)
        body.pop("video_capability", None)
        prompt_provenance: dict[str, Any] = {}
        prompt_output_json: Mapping[str, Any] | None = None
        if body.get("mode") == "natural" and not reuse_generation:
            generator = self.prompt_generator
            if generator is None:
                raise VideoWorkflowUnavailable("natural video planning requires a configured LLM assistant")
            generate = getattr(generator, "generate_video_prompt", None)
            if not callable(generate):
                raise VideoWorkflowUnavailable("configured video LLM adapter does not expose generate_video_prompt")
            generated = generate(scope_obj, dict(body))
            if hasattr(generated, "__await__"):
                generated = await generated
            if not isinstance(generated, Mapping) or not isinstance(generated.get("prompt"), str) or not generated.get("prompt", "").strip():
                raise VideoValidationError("video LLM adapter returned no typed prompt")
            body["prompt"] = generated["prompt"]
            if generated.get("provider_id") is not None:
                body["provider_id"] = generated["provider_id"]
            if generated.get("model_id") is not None:
                body["model_id"] = generated["model_id"]
            if generated.get("version_refs") is not None:
                body["version_refs"] = generated["version_refs"]
            prompt_output_json = generated.get("prompt_output_json") if isinstance(generated.get("prompt_output_json"), Mapping) else None
            if isinstance(generated.get("prompt_provenance"), Mapping):
                prompt_provenance = dict(generated["prompt_provenance"])
                body["prompt_provenance"] = prompt_provenance
        elif body.get("mode") == "natural" and isinstance(reused_provenance, Mapping):
            prompt_provenance = dict(reused_provenance)
            body["prompt_provenance"] = prompt_provenance
        _expand_video_materials(body, material_revisions, selector)
        plan = _coerce_plan(scope_obj, body, selector=selector, idempotency_key=idempotency_key)
        async with self.session_factory() as session:
            existing = await session.scalar(select(VideoPlanRecord).where(VideoPlanRecord.principal_id == scope_obj.principal_id, VideoPlanRecord.workspace_id == scope_obj.workspace_id, VideoPlanRecord.project_id == scope_obj.project_id, VideoPlanRecord.idempotency_key == plan.idempotency_key).with_for_update())
            if existing is not None:
                if existing.plan_checksum != plan.plan_checksum:
                    raise IdempotencyConflict("video plan idempotency key was reused with a different body")
                return self._plan_from_row(existing)
            row = VideoPlanRecord(id=plan.video_plan_id, principal_id=scope_obj.principal_id, workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id, purpose=plan.purpose, mode=plan.mode, natural_request=plan.natural_request, prompt=plan.prompt, provider_id=plan.provider_id, model_id=plan.model_id, version_refs_json=dict(plan.version_refs) if plan.version_refs is not None else None, prompt_job_id=prompt_provenance.get("prompt_generation_job_id"), prompt_draft_id=prompt_provenance.get("prompt_draft_id"), prompt_revision_id=prompt_provenance.get("prompt_revision_id"), prompt_input_checksum=prompt_provenance.get("input_checksum"), prompt_output_json=prompt_output_json, prompt_provenance_json=prompt_provenance or None, workflow_selection_json=plan.workflow_selection.model_dump(mode="json"), workflow_selector_id=selector.selector_id, workflow_version_id=selector.workflow_version_id, render_profile_id=selector.render_profile_id, generation_model_id=selector.model_id, adapter_id=selector.adapter_id, asset_bindings_json=[item.model_dump(mode="json") for item in plan.asset_bindings], media_settings_json=plan.media_settings.model_dump(mode="json"), plan_json=plan.model_dump(mode="json"), idempotency_key=plan.idempotency_key, request_digest=request_digest, plan_checksum=plan.plan_checksum, status=plan.status)
            session.add(row)
            await session.commit()
            return plan

    @staticmethod
    def _plan_from_row(row: Any) -> VideoPlan:
        payload = dict(getattr(row, "plan_json", {}) or {})
        if payload:
            if "prompt_provenance" not in payload:
                payload["prompt_provenance"] = getattr(row, "prompt_provenance_json", None)
            return VideoPlan.model_validate(payload)
        selection = VideoWorkflowSelection.model_validate({**dict(row.workflow_selection_json or {}), "verified": True})
        return VideoPlan(video_plan_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, purpose=getattr(row, "purpose", "video_prompt"), mode=row.mode, natural_request=row.natural_request, prompt=row.prompt, provider_id=row.provider_id, model_id=row.model_id, version_refs=getattr(row, "version_refs_json", None), prompt_provenance=getattr(row, "prompt_provenance_json", None), workflow_selection=selection, asset_bindings=tuple(VideoAssetBinding.model_validate(x) for x in row.asset_bindings_json), media_settings=row.media_settings_json, plan_checksum=row.plan_checksum, idempotency_key=row.idempotency_key, status=row.status, created_at=row.created_at, updated_at=getattr(row, "updated_at", row.created_at))

    async def get_plan_by_idempotency(
        self, scope: ScopeContext | Mapping[str, Any], idempotency_key: str
    ) -> VideoPlan:
        from .models import VideoPlanRecord

        scope_obj = self._scope(scope)
        async with self.session_factory() as session:
            row = await session.scalar(
                select(VideoPlanRecord).where(
                    VideoPlanRecord.principal_id == scope_obj.principal_id,
                    VideoPlanRecord.workspace_id == scope_obj.workspace_id,
                    VideoPlanRecord.project_id == scope_obj.project_id,
                    VideoPlanRecord.idempotency_key == idempotency_key,
                )
            )
        if row is None:
            raise VideoNotFound(idempotency_key)
        return self._plan_from_row(row)

    async def get_plan(self, scope: ScopeContext | Mapping[str, Any], video_plan_id: str) -> VideoPlan:
        from .models import VideoPlanRecord

        scope_obj = self._scope(scope)
        async with self.session_factory() as session:
            row = await session.scalar(select(VideoPlanRecord).where(VideoPlanRecord.id == video_plan_id, VideoPlanRecord.principal_id == scope_obj.principal_id, VideoPlanRecord.workspace_id == scope_obj.workspace_id, VideoPlanRecord.project_id == scope_obj.project_id))
        if row is None:
            raise VideoNotFound(video_plan_id)
        return self._plan_from_row(row)

    async def apply_prompt_revision(
        self,
        scope: ScopeContext | Mapping[str, Any],
        video_plan_id: str,
        *,
        prompt: str,
        prompt_revision_id: str,
        expected_plan_checksum: str | None = None,
    ) -> VideoPlan:
        """Transactionally update the canonical VideoPlan prompt pointer."""

        from .models import VideoPlanRecord

        scope_obj = self._scope(scope)
        if not scope_obj.can_write():
            raise ScopeViolation("video plan write scope required")
        async with self.session_factory() as session:
            row = await session.scalar(
                select(VideoPlanRecord)
                .where(
                    VideoPlanRecord.id == video_plan_id,
                    VideoPlanRecord.principal_id == scope_obj.principal_id,
                    VideoPlanRecord.workspace_id == scope_obj.workspace_id,
                    VideoPlanRecord.project_id == scope_obj.project_id,
                )
                .with_for_update()
            )
            if row is None:
                raise VideoNotFound(video_plan_id)
            plan = self._plan_from_row(row)
            provenance = plan.prompt_provenance
            if provenance is not None and provenance.prompt_revision_id == prompt_revision_id:
                if plan.prompt != prompt:
                    raise IdempotencyConflict("video prompt revision is reused with different content")
                await session.rollback()
                return plan
            if expected_plan_checksum is not None and row.plan_checksum != expected_plan_checksum:
                raise IdempotencyConflict("video plan changed since assistant proposal")
            if provenance is not None:
                provenance = provenance.model_copy(update={"prompt_revision_id": prompt_revision_id, "parent_prompt_revision_id": provenance.prompt_revision_id})
            body = plan.model_dump(mode="json")
            body.update({"prompt": prompt, "prompt_provenance": provenance.model_dump(mode="json") if provenance is not None else None})
            body["plan_checksum"] = _checksum({key: value for key, value in body.items() if key not in {"plan_checksum", "created_at", "updated_at"}})
            updated = VideoPlan.model_validate(body)
            row.prompt = updated.prompt
            row.plan_checksum = updated.plan_checksum
            row.prompt_revision_id = prompt_revision_id
            row.prompt_provenance_json = updated.prompt_provenance.model_dump(mode="json") if updated.prompt_provenance is not None else None
            row.plan_json = updated.model_dump(mode="json")
            await session.commit()
            return updated

    @staticmethod
    def _preview_from_row(row: Any) -> VideoPreview:
        selection = VideoWorkflowSelection.model_validate({**dict(row.workflow_selection_json or {}), "verified": True})
        return VideoPreview(
            video_preview_id=row.id,
            video_plan_id=row.plan_id,
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            prompt=row.prompt,
            workflow_selection=selection,
            asset_bindings=tuple(VideoAssetBinding.model_validate(item) for item in (row.asset_bindings_json or ())),
            media_settings=VideoMediaSettings.model_validate(row.media_settings_json or {}),
            plan_checksum=row.plan_checksum,
            preview_checksum=row.preview_checksum,
            validation_state=row.validation_state,
            validation_errors=tuple(row.validation_errors_json or ()),
            rendered_preview=row.rendered_preview,
            created_at=row.created_at,
        )

    async def preview_plan(self, scope: ScopeContext | Mapping[str, Any], video_plan_id: str, *, expected_plan_checksum: str | None = None, idempotency_key: str = "video-preview-0001") -> VideoPreview:
        """Persist an immutable preview so restart does not lose the apply boundary."""

        from .models import VideoPlanRecord, VideoPreviewRecord

        scope_obj = self._scope(scope)
        self._require_write(scope_obj)
        if not IDEMPOTENCY.fullmatch(idempotency_key):
            raise VideoValidationError("video preview idempotency key is invalid")
        plan = await self.get_plan(scope_obj, video_plan_id)
        plan_bindings = [item.model_dump(mode="json") for item in plan.asset_bindings]
        await self._validate_workflow_selection(scope_obj, plan.workflow_selection, plan_bindings, plan.media_settings)
        await self._validate_asset_bindings(scope_obj, plan_bindings)
        if expected_plan_checksum and expected_plan_checksum != plan.plan_checksum:
            raise IdempotencyConflict("video plan checksum is stale")
        digest = body_digest({"plan_id": plan.video_plan_id, "plan_checksum": plan.plan_checksum, "expected_plan_checksum": expected_plan_checksum})
        rendered = json.dumps({"prompt": plan.prompt, "workflow_selection": plan.workflow_selection.model_dump(mode="json"), "asset_bindings": [item.model_dump(mode="json") for item in plan.asset_bindings], "media_settings": plan.media_settings.model_dump(mode="json")}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        preview_checksum = _checksum({"plan": plan.plan_checksum, "rendered": rendered})
        async with self.session_factory() as session:
            # Lock the plan row to make the plan checksum and scope snapshot
            # immutable while the preview receipt is created.
            plan_row = await session.scalar(select(VideoPlanRecord).where(VideoPlanRecord.id == plan.video_plan_id, VideoPlanRecord.principal_id == scope_obj.principal_id, VideoPlanRecord.workspace_id == scope_obj.workspace_id, VideoPlanRecord.project_id == scope_obj.project_id).with_for_update())
            if plan_row is None:
                raise VideoNotFound(video_plan_id)
            # The public idempotency key is scoped to the operation, not to a
            # caller-selected plan.  Query without ``plan_id`` so reusing a
            # preview key for another plan fails with a deterministic 409
            # instead of creating a second durable preview row.
            existing = await session.scalar(select(VideoPreviewRecord).where(VideoPreviewRecord.principal_id == scope_obj.principal_id, VideoPreviewRecord.workspace_id == scope_obj.workspace_id, VideoPreviewRecord.project_id == scope_obj.project_id, VideoPreviewRecord.idempotency_key == idempotency_key).with_for_update())
            if existing is not None:
                existing_digest = body_digest({"plan_id": existing.plan_id, "plan_checksum": existing.plan_checksum, "expected_plan_checksum": expected_plan_checksum})
                if existing.plan_id != plan.video_plan_id or existing_digest != digest or existing.preview_checksum != preview_checksum:
                    raise IdempotencyConflict("video preview idempotency key was reused with a different plan")
                return self._preview_from_row(existing)
            row = VideoPreviewRecord(
                id=opaque_id("vpv"),
                principal_id=scope_obj.principal_id,
                workspace_id=scope_obj.workspace_id,
                project_id=scope_obj.project_id,
                plan_id=plan.video_plan_id,
                purpose="video_prompt",
                prompt=plan.prompt,
                workflow_selection_json=plan.workflow_selection.model_dump(mode="json"),
                asset_bindings_json=[item.model_dump(mode="json") for item in plan.asset_bindings],
                media_settings_json=plan.media_settings.model_dump(mode="json"),
                plan_checksum=plan.plan_checksum,
                preview_checksum=preview_checksum,
                validation_state="valid",
                validation_errors_json=[],
                rendered_preview=rendered,
                idempotency_key=idempotency_key,
            )
            session.add(row)
            plan_row.status = "previewed"
            await session.commit()
            return self._preview_from_row(row)

    async def get_preview(self, scope: ScopeContext | Mapping[str, Any], video_preview_id: str) -> VideoPreview:
        from .models import VideoPreviewRecord

        scope_obj = self._scope(scope)
        async with self.session_factory() as session:
            row = await session.scalar(select(VideoPreviewRecord).where(VideoPreviewRecord.id == video_preview_id, VideoPreviewRecord.principal_id == scope_obj.principal_id, VideoPreviewRecord.workspace_id == scope_obj.workspace_id, VideoPreviewRecord.project_id == scope_obj.project_id))
        if row is None:
            raise VideoNotFound(video_preview_id)
        return self._preview_from_row(row)

    @staticmethod
    def _application_from_row(row: Any) -> VideoApplication:
        selection = VideoWorkflowSelection.model_validate({**dict(row.workflow_selection_json or {}), "verified": True})
        return VideoApplication(
            video_application_id=row.id,
            video_plan_id=row.plan_id,
            video_preview_id=row.preview_id or "vpv_missing",
            workspace_id=row.workspace_id,
            project_id=row.project_id,
            prompt=row.prompt,
            workflow_selection=selection,
            asset_bindings=tuple(VideoAssetBinding.model_validate(item) for item in (row.asset_bindings_json or ())),
            media_settings=VideoMediaSettings.model_validate(row.media_settings_json or {}),
            status=row.status,
            proposal_checksum=row.proposal_checksum,
            semantic_diff=tuple(row.semantic_diff_json or ()),
            idempotency_key=row.idempotency_key,
            run_id=row.run_id,
            confirmed_at=row.confirmed_at,
            created_at=row.created_at,
        )

    async def apply_preview(self, scope: ScopeContext | Mapping[str, Any], video_preview_id: str, *, idempotency_key: str, expected_preview_checksum: str) -> VideoApplication:
        from .models import VideoApplicationRecord, VideoPreviewRecord

        scope_obj = self._scope(scope)
        self._require_write(scope_obj)
        if not IDEMPOTENCY.fullmatch(idempotency_key):
            raise VideoValidationError("video application idempotency key is invalid")
        persisted_preview = await self.get_preview(scope_obj, video_preview_id)
        plan = await self.get_plan(scope_obj, persisted_preview.video_plan_id)
        if (
            persisted_preview.plan_checksum != plan.plan_checksum
            or persisted_preview.workflow_selection != plan.workflow_selection
            or persisted_preview.asset_bindings != plan.asset_bindings
        ):
            raise IdempotencyConflict("video preview does not match its immutable plan snapshot")
        persisted_bindings = [item.model_dump(mode="json") for item in persisted_preview.asset_bindings]
        await self._validate_workflow_selection(scope_obj, persisted_preview.workflow_selection, persisted_bindings, persisted_preview.media_settings)
        await self._validate_asset_bindings(scope_obj, persisted_bindings)
        async with self.session_factory() as session:
            preview_row = await session.scalar(select(VideoPreviewRecord).where(VideoPreviewRecord.id == video_preview_id, VideoPreviewRecord.principal_id == scope_obj.principal_id, VideoPreviewRecord.workspace_id == scope_obj.workspace_id, VideoPreviewRecord.project_id == scope_obj.project_id).with_for_update())
            if preview_row is None:
                raise VideoNotFound(video_preview_id)
            row_selection = VideoWorkflowSelection.model_validate({**dict(preview_row.workflow_selection_json or {}), "verified": True})
            row_bindings = tuple(VideoAssetBinding.model_validate(item) for item in (preview_row.asset_bindings_json or ()))
            if (
                preview_row.plan_checksum != plan.plan_checksum
                or row_selection != plan.workflow_selection
                or row_bindings != plan.asset_bindings
            ):
                raise IdempotencyConflict("video preview does not match its immutable plan snapshot")
            # Resolve bindings again immediately before persisting the
            # application.  The preview carries an immutable snapshot, but
            # the underlying CAS rows are mutable (state/checksum/scope).
            # This second check closes the preview→apply TOCTOU window.
            # The row is locked below; the preflight above validates the
            # canonical snapshot before entering the transaction.
            await self._validate_asset_bindings(scope_obj, [dict(item) for item in (preview_row.asset_bindings_json or ())])
            if expected_preview_checksum != preview_row.preview_checksum:
                raise IdempotencyConflict("video preview checksum is stale")
            proposal_checksum = _checksum({"preview": preview_row.preview_checksum})
            existing = await session.scalar(select(VideoApplicationRecord).where(VideoApplicationRecord.principal_id == scope_obj.principal_id, VideoApplicationRecord.workspace_id == scope_obj.workspace_id, VideoApplicationRecord.project_id == scope_obj.project_id, VideoApplicationRecord.idempotency_key == idempotency_key).with_for_update())
            if existing is not None:
                if existing.proposal_checksum != proposal_checksum or existing.preview_id != video_preview_id:
                    raise IdempotencyConflict("video application idempotency key was reused with a different preview")
                return self._application_from_row(existing)
            selection = VideoWorkflowSelection.model_validate({**dict(preview_row.workflow_selection_json or {}), "verified": True})
            row = VideoApplicationRecord(
                id=opaque_id("vapp"), principal_id=scope_obj.principal_id,
                workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id,
                plan_id=preview_row.plan_id, preview_id=preview_row.id, job_id=None,
                purpose="video_prompt", prompt=preview_row.prompt,
                workflow_selection_json=selection.model_dump(mode="json"),
                asset_bindings_json=list(preview_row.asset_bindings_json or ()),
                media_settings_json=dict(preview_row.media_settings_json or {}),
                status="awaiting_confirmation", proposal_checksum=proposal_checksum,
                semantic_diff_json=[{"field": "prompt", "before": None, "after": preview_row.prompt}, {"field": "workflow_selector", "before": None, "after": selection.workflow_selector_id}],
                idempotency_key=idempotency_key,
            )
            session.add(row)
            await session.commit()
            return self._application_from_row(row)

    async def run_application(self, scope: ScopeContext | Mapping[str, Any], video_application_id: str, *, proposal_checksum: str, idempotency_key: str) -> VideoJob:
        scope_obj = self._scope(scope)
        self._require_write(scope_obj)
        application = await self.get_application(scope_obj, video_application_id)
        application_bindings = [item.model_dump(mode="json") for item in application.asset_bindings]
        plan = await self.get_plan(scope_obj, application.video_plan_id)
        if application.workflow_selection != plan.workflow_selection or application.asset_bindings != plan.asset_bindings:
            raise IdempotencyConflict("video application does not match its immutable plan snapshot")
        if application.proposal_checksum != proposal_checksum:
            raise IdempotencyConflict("video proposal checksum is stale")
        digest = body_digest({"plan": plan.plan_checksum, "retry_of": None, "application_id": video_application_id})
        replay = await self._replay_job(scope_obj, idempotency_key, digest)
        if replay is not None:
            return replay
        if application.run_id is not None:
            raise IdempotencyConflict("video application was already submitted with another idempotency key")
        await self._validate_workflow_selection(scope_obj, application.workflow_selection, application_bindings, application.media_settings)
        await self._validate_asset_bindings(scope_obj, application_bindings)
        return await self.create_job(scope_obj, application.video_plan_id, idempotency_key=idempotency_key, application_id=video_application_id)

    async def create_job(self, scope: ScopeContext | Mapping[str, Any], video_plan_id: str, *, idempotency_key: str, retry_of: str | None = None, application_id: str | None = None) -> VideoJob:
        from .models import ExecutionManifest as ExecutionManifestRow, Run, VideoApplicationRecord, VideoJobRecord, WorkflowVersion
        from .repository import PostgresRunRepository
        from .workflow import WorkflowDefinitionInput, WorkflowVersionRecord, build_manifest

        scope_obj = self._scope(scope)
        self._require_write(scope_obj)
        plan = await self.get_plan(scope_obj, video_plan_id)
        plan_bindings = [item.model_dump(mode="json") for item in plan.asset_bindings]
        digest = body_digest({"plan": plan.plan_checksum, "retry_of": retry_of, "application_id": application_id})
        replay = await self._replay_job(scope_obj, idempotency_key, digest)
        if replay is not None:
            return replay
        selector = await self._validate_workflow_selection(scope_obj, plan.workflow_selection, plan_bindings, plan.media_settings)
        turbo_authorized = await self._turbo_ready(selector) if plan.workflow_selection.generation_method == H3GenerationMethod.TURBO else False
        saved_refmod = await self._resolve_saved_refmod(scope_obj, plan.workflow_selection, plan_bindings, selector)
        await self._validate_asset_bindings(scope_obj, plan_bindings)
        bound_application = await self.get_application(scope_obj, application_id) if application_id else None
        if bound_application is not None and (
            bound_application.video_plan_id != plan.video_plan_id
            or bound_application.workflow_selection != plan.workflow_selection
            or bound_application.asset_bindings != plan.asset_bindings
        ):
            raise IdempotencyConflict("video application does not match its immutable plan snapshot")
        async with self.session_factory() as session:
            existing = await session.scalar(select(VideoJobRecord).where(VideoJobRecord.principal_id == scope_obj.principal_id, VideoJobRecord.workspace_id == scope_obj.workspace_id, VideoJobRecord.project_id == scope_obj.project_id, VideoJobRecord.idempotency_key == idempotency_key).with_for_update())
            if existing is not None:
                if existing.request_digest != digest:
                    raise IdempotencyConflict("video job idempotency key was reused with a different body")
                return self._job_from_row(existing).model_copy(update=_video_method_projection(plan.workflow_selection))
            app_row = await session.scalar(select(VideoApplicationRecord).where(VideoApplicationRecord.id == application_id, VideoApplicationRecord.principal_id == scope_obj.principal_id, VideoApplicationRecord.workspace_id == scope_obj.workspace_id, VideoApplicationRecord.project_id == scope_obj.project_id).with_for_update()) if application_id else None
            if application_id and app_row is None:
                raise VideoNotFound(application_id)
            if app_row is not None:
                if app_row.status == "rejected":
                    raise VideoValidationError("video application was rejected")
                # lock待ち中に同一keyで確定したRunは既存receiptを返す。
                existing = await session.scalar(select(VideoJobRecord).where(VideoJobRecord.principal_id == scope_obj.principal_id, VideoJobRecord.workspace_id == scope_obj.workspace_id, VideoJobRecord.project_id == scope_obj.project_id, VideoJobRecord.idempotency_key == idempotency_key))
                if existing is not None:
                    if existing.request_digest != digest:
                        raise IdempotencyConflict("video job idempotency key was reused with a different body")
                    return self._job_from_row(existing).model_copy(update=_video_method_projection(plan.workflow_selection))
                if (app_row.run_id is not None or app_row.job_id is not None) and retry_of is None:
                    raise IdempotencyConflict("video application was already submitted with another idempotency key")
            workflow_row = await session.scalar(select(WorkflowVersion).where(WorkflowVersion.id == plan.workflow_selection.workflow_version_id, WorkflowVersion.workspace_id == scope_obj.workspace_id, WorkflowVersion.project_id == scope_obj.project_id).with_for_update())
            if workflow_row is None or not workflow_row.immutable:
                raise VideoWorkflowUnavailable("video workflow version is not verified")
            definition = WorkflowDefinitionInput.model_validate(dict(workflow_row.studio_definition_json or {}))
            record = WorkflowVersionRecord(definition_id=workflow_row.definition_id, version_id=workflow_row.id, version=workflow_row.version, definition_hash=workflow_row.definition_hash, compiled_graph_hash=workflow_row.compiled_graph_hash or "", compiler_version=workflow_row.compiler_version, definition=definition, compiled_graph=dict(workflow_row.compiled_graph_json or {}))
            if not HEX64.fullmatch(record.definition_hash) or not HEX64.fullmatch(record.compiled_graph_hash):
                raise VideoWorkflowUnavailable("video workflow hashes are not verified")
            job_id, app_id = opaque_id("vjob"), application_id or opaque_id("vapp")
            prompt_pin = await _current_video_prompt_pin(self, scope_obj, plan)
            run_request = self._request(plan, job_id, retry_of, application_id=app_id, prompt_pin=prompt_pin, selector=selector, turbo_authorized=turbo_authorized)
            if saved_refmod is not None:
                run_request["saved_refmod"] = saved_refmod
            repo = PostgresRunRepository(session)
            run_snapshot = await repo.create_run(scope_obj, run_request, idempotency_key)
            prompt_pin = GenerationPromptPin.model_validate(run_request["prompt_pin"]) if isinstance(run_request.get("prompt_pin"), Mapping) else None
            manifest = build_manifest(scope=scope_obj, run_id=run_snapshot.run_id, record=record, prompt=(prompt_pin.compiled_prompt if prompt_pin is not None else plan.prompt), seed=plan.named_inputs.get("seed") if isinstance(plan.named_inputs, Mapping) else None, input_asset_ids=tuple(item.source_id for item in plan.asset_bindings if item.source_type == "asset"), prompt_pin=prompt_pin)
            if plan.workflow_selection.generation_method == H3GenerationMethod.TURBO:
                manifest = manifest.model_copy(update={"provenance": {**manifest.provenance, "h3_turbo": {"generation_method": "h3_turbo", "h3_mode": run_request["h3_mode"], "settings": dict(run_request["h3_turbo_settings"]), "registry": dict(run_request["h3_turbo_registry"])}}})
            if saved_refmod is not None:
                manifest = manifest.model_copy(update={"provenance": {**manifest.provenance, "saved_refmod": {k: v for k, v in saved_refmod.items() if k != "runtime_logical_name"}}})
            # Reuse the repository's verified workflow and output boundary.
            await repo._ensure_workflow_refs(scope_obj, manifest)
            manifest_row = ExecutionManifestRow(id=manifest.manifest_id, run_id=manifest.run_id, workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id, workflow_definition_id=manifest.workflow_definition_id, workflow_version_id=manifest.workflow_version_id, workflow_hash=manifest.workflow_hash, compiled_graph_hash=manifest.compiled_graph_hash, compiler_version=manifest.compiler_version, prompt_pin_json=(manifest.prompt_pin.model_dump(mode="json") if manifest.prompt_pin is not None else None), manifest_json=manifest.model_dump(mode="json"), immutable=True)
            session.add(manifest_row)
            run_row = await session.get(Run, run_snapshot.run_id)
            if run_row is None:
                raise VideoNotFound(run_snapshot.run_id)
            run_row.manifest_id = manifest.manifest_id
            if app_row is None:
                app_row = VideoApplicationRecord(id=app_id, principal_id=scope_obj.principal_id, workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id, plan_id=plan.video_plan_id, job_id=job_id, preview_id=None, workflow_selector_id=plan.workflow_selection.workflow_selector_id, workflow_version_id=plan.workflow_selection.workflow_version_id, model_id=plan.workflow_selection.generation_model_id, adapter_id=plan.workflow_selection.adapter_id or "adapter_video_default", status="confirmed", semantic_diff_json={"mode": plan.mode, "named_inputs": dict(plan.named_inputs), "input_bindings": [item.model_dump(mode="json") for item in plan.asset_bindings]}, application_checksum=_checksum({"plan": plan.plan_checksum, "job": job_id}), proposal_checksum=_checksum({"plan": plan.plan_checksum, "job": job_id}), idempotency_key=idempotency_key)
                session.add(app_row)
            else:
                if app_row.plan_id != plan.video_plan_id or app_row.status not in {"confirmed", "awaiting_confirmation"}:
                    raise IdempotencyConflict("video application cannot be reused for another plan")
                existing_selection = VideoWorkflowSelection.model_validate({**dict(app_row.workflow_selection_json or {}), "verified": True})
                existing_bindings = tuple(VideoAssetBinding.model_validate(item) for item in (app_row.asset_bindings_json or ()))
                if existing_selection != plan.workflow_selection or existing_bindings != plan.asset_bindings:
                    raise IdempotencyConflict("video application does not match its immutable plan snapshot")
                app_row.job_id = job_id
                app_row.status = "confirmed"
            app_row.run_id = run_snapshot.run_id
            app_row.confirmed_at = app_row.confirmed_at or datetime.now(timezone.utc)
            session.add(app_row)
            job_row = VideoJobRecord(id=job_id, principal_id=scope_obj.principal_id, workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id, plan_id=plan.video_plan_id, application_id=app_id, run_id=run_snapshot.run_id, purpose="video_prompt", status="queued", progress=0, attempt=max(1, run_snapshot.attempt), fencing_token=0, cancel_requested=False, output_json=[], error_code=None, retry_of_job_id=retry_of, request_digest=digest, idempotency_key=idempotency_key)
            session.add(job_row)
            await session.commit()
            return VideoJob(video_job_id=job_id, video_plan_id=plan.video_plan_id, video_application_id=app_id, run_id=run_snapshot.run_id, workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id, status="queued", attempt=max(1, run_snapshot.attempt), retry_of_video_job_id=retry_of, **_video_method_projection(plan.workflow_selection))

    @staticmethod
    def _job_from_row(row: Any) -> VideoJob:
        # Output metadata is hydrated only from the worker's typed receipt;
        # a queued job row alone never fabricates a content URL or MIME claim.
        outputs = tuple(VideoOutput.model_validate(item) for item in (getattr(row, "output_json", None) or ()) if isinstance(item, Mapping))
        return VideoJob(video_job_id=row.id, video_plan_id=row.plan_id, video_application_id=row.application_id, run_id=row.run_id, workspace_id=row.workspace_id, project_id=row.project_id, purpose="video_prompt", status=row.status, progress=(1.0 if row.status == "succeeded" else float(row.progress or 0)), attempt=max(1, int(row.attempt or 0)), fencing_token=int(row.fencing_token or 0), lease_owner=row.lease_owner, lease_expires_at=row.lease_expires_at, cancel_requested=bool(row.cancel_requested), outputs=outputs, error=({"code": row.error_code, "message": "video run failed", "retryable": row.status in {"failed", "quarantined"}} if row.error_code else None), retry_of_video_job_id=row.retry_of_job_id, created_at=row.created_at, updated_at=row.updated_at)

    async def get_job(self, scope: ScopeContext | Mapping[str, Any], video_job_id: str) -> VideoJob:
        from .models import VideoApplicationRecord, VideoJobRecord

        scope_obj = self._scope(scope)
        async with self.session_factory() as session:
            row = await session.scalar(select(VideoJobRecord).where(VideoJobRecord.id == video_job_id, VideoJobRecord.principal_id == scope_obj.principal_id, VideoJobRecord.workspace_id == scope_obj.workspace_id, VideoJobRecord.project_id == scope_obj.project_id))
            if row is None:
                raise VideoNotFound(video_job_id)
            job = self._job_from_row(row)
            application = await session.scalar(select(VideoApplicationRecord).where(VideoApplicationRecord.id == row.application_id, VideoApplicationRecord.principal_id == scope_obj.principal_id, VideoApplicationRecord.workspace_id == scope_obj.workspace_id, VideoApplicationRecord.project_id == scope_obj.project_id))
            media_settings = dict((application.media_settings_json if application is not None else {}) or {})
            poster_required = bool(dict(media_settings.get("poster") or {}).get("enabled", False))
        try:
            run = await self.run_store.get_run(scope_obj, job.run_id)
        except (ScopeViolation, KeyError) as exc:
            # A missing/foreign shared Run must not be ignored: returning a
            # VideoJob from the row alone would bypass Run principal checks.
            raise VideoNotFound(video_job_id) from exc
        if run is not None:
            # Run/CAS completion commits before the worker publishes the
            # VideoJob receipt.  Reconcile that exact terminal state once via
            # the existing worker validator, which also quarantines a truly
            # missing requested poster.  The scoped Run lookup above is the
            # authority for this internal call; no client output is accepted.
            # Readers can repair a valid projection, but cannot trigger a
            # compensating Run quarantine reserved for a trusted worker.
            if (getattr(run.status, "value", str(run.status)) == "succeeded"
                    and run.output_version_id and run.output_asset_ids and run.manifest_id
                    and not job.outputs):
                await self.record_output(scope_obj.model_copy(update={"role": MembershipRole.WORKER}), run, valid_only=True)
                run = await self.run_store.get_run(scope_obj, job.run_id)
            # The worker may have committed its receipt between the initial
            # job read and the shared Run read.  Re-read under the same lock
            # used for projection updates before deciding that a poster is
            # absent; otherwise an older empty output_json can overwrite a
            # newly succeeded receipt with a spurious quarantine.
            async with self.session_factory() as session:
                current_row = await session.scalar(
                    select(VideoJobRecord).where(
                        VideoJobRecord.id == video_job_id,
                        VideoJobRecord.principal_id == scope_obj.principal_id,
                        VideoJobRecord.workspace_id == scope_obj.workspace_id,
                        VideoJobRecord.project_id == scope_obj.project_id,
                    ).with_for_update()
                )
                if current_row is None:
                    raise VideoNotFound(video_job_id)
                job = self._job_from_row(current_row)
                stored_status = job.status
                stored_cancel_requested = job.cancel_requested
                stored_attempt = job.attempt
                status_value = getattr(run.status, "value", str(run.status))
                if status_value == "succeeded" and poster_required and not any(item.poster.enabled for item in job.outputs):
                    status_value = "quarantined"
                if status_value != job.status or run.output_asset_ids or run.output_version_id:
                    reason = run.quarantine_reason or ("poster_missing" if status_value == "quarantined" and poster_required else None)
                    job = job.model_copy(update={"status": status_value, "progress": (1.0 if status_value == "succeeded" else job.progress), "attempt": max(1, run.attempt), "cancel_requested": run.cancel_requested, "error": ({"code": reason, "message": "requested poster was not published" if reason == "poster_missing" else "video run failed", "retryable": True} if reason else None)})
                run_cancelled = bool(getattr(run, "cancel_requested", False))
                run_attempt = max(1, int(getattr(run, "attempt", 0) or 0))
                run_reason = getattr(run, "quarantine_reason", None)
                if status_value != stored_status or run_cancelled != stored_cancel_requested or run_attempt != stored_attempt:
                    current_row.status = status_value
                    current_row.progress = 1 if status_value == "succeeded" else float(job.progress)
                    current_row.attempt = run_attempt
                    current_row.cancel_requested = run_cancelled
                    if isinstance(run_reason, str) and run_reason:
                        current_row.error_code = run_reason
                    await session.commit()
            if job.status == "succeeded" and job.outputs:
                preview = await self._preview_output(scope_obj, run, job.outputs[0])
                if preview is not None:
                    job = job.model_copy(update={"outputs": (job.outputs[0], preview)})
            request = getattr(run, "request_json", None)
            if isinstance(request, Mapping) and request.get("generation_method") is not None:
                try:
                    method = H3GenerationMethod(request["generation_method"])
                    settings = H3TurboSettings.model_validate(request.get("h3_turbo_settings")) if method == H3GenerationMethod.TURBO else None
                    relay = request.get("relay_hires")
                    if relay is not None and type(relay) is not bool:
                        raise ValueError("invalid relay setting")
                    job = job.model_copy(update={"generation_method": method, "relay_hires": relay, "turbo_steps": settings.steps if settings else None})
                    if method == H3GenerationMethod.TURBO and isinstance(job.error, Mapping) and job.error.get("code") in {"h3_turbo_submission_uncertain", "h3_turbo_execution_receipt_invalid", "output_recovery_uncertain"}:
                        job = job.model_copy(update={"error": {**job.error, "retryable": False}})
                except (ValueError, TypeError):
                    pass
            return job
        return job

    async def _preview_output(self, scope: ScopeContext, run: RunSnapshot, primary: VideoOutput) -> VideoOutput | None:
        """Project only the unique, immutable same-Run preview without writing a receipt."""
        from .models import Asset, OutputVersion

        ids = (run.request_json or {}).get("output_version_ids")
        if (not isinstance(ids, list) or len(ids) != 2
                or any(not isinstance(item, str) or not re.fullmatch(r"outv_[A-Za-z0-9_-]{8,160}", item) for item in ids)
                or len(ids) != len(set(ids)) or ids[0] != run.output_version_id
                or primary.output_version_id != run.output_version_id or primary.run_id != run.run_id
                or primary.manifest_id != run.manifest_id or not primary.immutable):
            return None
        async with self.session_factory() as session:
            rows = (await session.scalars(select(OutputVersion).where(
                OutputVersion.id != run.output_version_id, OutputVersion.workspace_id == scope.workspace_id,
                OutputVersion.project_id == scope.project_id, OutputVersion.run_id == run.run_id,
                OutputVersion.manifest_id == run.manifest_id).limit(10))).all()
            if len(rows) == 10:
                return None
            previews = [version for version in rows if isinstance(version.provenance_json, Mapping)
                        and version.provenance_json.get("role") == "video_preview"]
            if len(previews) != 1 or previews[0].id != ids[1]:
                return None
            version = previews[0]
            asset = await session.scalar(select(Asset).where(Asset.id == version.asset_id,
                Asset.workspace_id == scope.workspace_id, Asset.project_id == scope.project_id))
        if asset is None:
            return None
        if (not version.immutable or asset.state != "ready" or not ASSET_ID.fullmatch(asset.id)
                or asset.id == primary.asset_id or version.id == primary.output_version_id
                or version.checksum != asset.checksum or version.checksum == primary.checksum
                or not re.fullmatch(r"[a-f0-9]{64}", version.checksum or "")
                or asset.mime_type not in {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska"}):
            return None
        metadata = asset.metadata_json if isinstance(asset.metadata_json, Mapping) else {}
        probe = metadata.get("video_probe") if isinstance(metadata.get("video_probe"), Mapping) else metadata
        if not (probe.get("duration_ms") or asset.duration_ms) or not probe.get("frame_rate") or not isinstance(probe.get("has_audio"), bool):
            return None
        codec = str(probe.get("video_codec") or "other").lower()
        codec = {"h.264": "h264", "h-264": "h264", "h.265": "h265", "h-265": "h265"}.get(codec, codec)
        if codec not in {"h264", "h265", "vp9", "av1", "prores", "webm", "other"}:
            codec = "other"
        audio_data = probe.get("audio") if isinstance(probe.get("audio"), Mapping) else {}
        has_audio = bool(probe.get("has_audio"))
        values = primary.model_dump(mode="python")
        values.update(video_output_id="vout_" + hashlib.sha256(version.id.encode()).hexdigest()[:32],
            role="video_preview", asset_id=asset.id, output_version_id=version.id, version=version.version,
            checksum=version.checksum, mime_type=asset.mime_type, content_url=f"/api/v1/assets/{asset.id}/content",
            duration_ms=probe.get("duration_ms") or asset.duration_ms,
            fps=probe.get("frame_rate"), codec=codec,
            audio={"enabled": has_audio, "codec": audio_data.get("codec") or ("aac" if has_audio else "none"),
                "sample_rate_hz": audio_data.get("sample_rate_hz"), "channels": audio_data.get("channels")},
            poster=VideoPosterSettings(enabled=False),
            created_at=version.created_at)
        try:
            return VideoOutput.model_validate(values)
        except (ValueError, TypeError):
            return None

    async def list_history(self, scope: ScopeContext | Mapping[str, Any], *, limit: int = 50, cursor: str | None = None) -> VideoHistoryPage:
        from .models import VideoJobRecord

        scope_obj = self._scope(scope)
        async with self.session_factory() as session:
            page_size = max(1, min(limit, 100))
            query = select(VideoJobRecord).where(VideoJobRecord.principal_id == scope_obj.principal_id, VideoJobRecord.workspace_id == scope_obj.workspace_id, VideoJobRecord.project_id == scope_obj.project_id)
            if cursor:
                cursor_at, cursor_id = _parse_history_cursor(cursor)
                query = query.where(or_(VideoJobRecord.created_at < cursor_at, and_(VideoJobRecord.created_at == cursor_at, VideoJobRecord.id < cursor_id)))
            query = query.order_by(VideoJobRecord.created_at.desc(), VideoJobRecord.id.desc()).limit(page_size + 1)
            rows = list((await session.scalars(query)).all())
        selected = tuple(self._job_from_row(row) for row in rows[:page_size])
        # A worker persists the canonical Run transition first; hydrate each
        # page item through ``get_job`` so stale denormalized rows (for
        # example, queued VideoJob rows whose Run was cancelled during a
        # restart) converge on the same status/progress/error projection that
        # the single-job endpoint exposes.  This remains scoped and bounded by
        # the requested page size.
        hydrated: list[VideoJob] = []
        for item in selected:
            try:
                hydrated.append(await self.get_job(scope_obj, item.video_job_id))
            except VideoNotFound:
                # A concurrent scope deletion may remove a row between the
                # page query and hydration; omit it rather than leaking an
                # unscoped/partial receipt.
                continue
        selected = tuple(hydrated)
        return VideoHistoryPage(items=selected, next_cursor=_history_cursor(selected[-1].created_at, selected[-1].video_job_id) if len(rows) > len(selected) and selected else None)

    async def cancel_job(self, scope: ScopeContext | Mapping[str, Any], video_job_id: str, *, idempotency_key: str | None = None) -> VideoJob:
        """Cancel through the shared Run boundary with a durable command receipt."""

        from .models import IdempotencyKey

        scope_obj = self._scope(scope)
        self._require_write(scope_obj)
        idempotency_key = idempotency_key or f"video-cancel-{video_job_id}"
        if not IDEMPOTENCY.fullmatch(idempotency_key):
            raise VideoValidationError("video cancel idempotency key is invalid")
        receipt_key = f"video-cancel:{idempotency_key}"
        digest = body_digest({"action": "cancel", "video_job_id": video_job_id})
        async with self.session_factory() as session:
            existing = await session.scalar(select(IdempotencyKey).where(IdempotencyKey.principal_id == scope_obj.principal_id, IdempotencyKey.workspace_id == scope_obj.workspace_id, IdempotencyKey.project_id == scope_obj.project_id, IdempotencyKey.key == receipt_key).with_for_update())
            if existing is not None:
                if existing.request_digest != digest:
                    raise IdempotencyConflict("video cancel idempotency key was reused for another job")
                return VideoJob.model_validate(existing.response_json)
        job = await self.get_job(scope_obj, video_job_id)
        await self.run_store.cancel(scope_obj, job.run_id)
        updated = await self.get_job(scope_obj, video_job_id)
        payload = updated.model_dump(mode="json")
        async with self.session_factory() as session:
            session.add(IdempotencyKey(id=opaque_id("idem"), principal_id=scope_obj.principal_id, workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id, key=receipt_key, request_digest=digest, purpose="video_prompt", response_json=payload))
            try:
                await session.commit()
            except Exception:
                await session.rollback()
                existing = await session.scalar(select(IdempotencyKey).where(IdempotencyKey.principal_id == scope_obj.principal_id, IdempotencyKey.workspace_id == scope_obj.workspace_id, IdempotencyKey.project_id == scope_obj.project_id, IdempotencyKey.key == receipt_key).with_for_update())
                if existing is None or existing.request_digest != digest:
                    raise IdempotencyConflict("video cancel idempotency key was reused for another job")
                return VideoJob.model_validate(existing.response_json)
        return updated

    async def retry_job(self, scope: ScopeContext | Mapping[str, Any], video_job_id: str, *, idempotency_key: str) -> VideoJob:
        self._require_write(self._scope(scope))
        old = await self.get_job(scope, video_job_id)
        if old.generation_method == H3GenerationMethod.TURBO and isinstance(old.error, Mapping) and old.error.get("code") in {"h3_turbo_submission_uncertain", "h3_turbo_execution_receipt_invalid", "output_recovery_uncertain"}:
            raise VideoWorkflowUnavailable("H3 Turbo submission outcome is uncertain; retry is unavailable")
        if old.status not in {"failed", "cancelled", "quarantined"}:
            raise VideoValidationError("video retry requires a failed, cancelled, or quarantined job")
        return await self.create_job(scope, old.video_plan_id, idempotency_key=idempotency_key, retry_of=old.video_job_id, application_id=old.video_application_id)

    async def get_application(self, scope: ScopeContext | Mapping[str, Any], video_application_id: str) -> VideoApplication:
        from .models import VideoApplicationRecord

        scope_obj = self._scope(scope)
        async with self.session_factory() as session:
            row = await session.scalar(select(VideoApplicationRecord).where(VideoApplicationRecord.id == video_application_id, VideoApplicationRecord.principal_id == scope_obj.principal_id, VideoApplicationRecord.workspace_id == scope_obj.workspace_id, VideoApplicationRecord.project_id == scope_obj.project_id))
        if row is None:
            raise VideoNotFound(video_application_id)
        selection = VideoWorkflowSelection.model_validate({**dict(row.workflow_selection_json or {}), "verified": True})
        return VideoApplication(video_application_id=row.id, video_plan_id=row.plan_id, video_preview_id=row.preview_id, workspace_id=row.workspace_id, project_id=row.project_id, purpose="video_prompt", prompt=row.prompt, workflow_selection=selection, asset_bindings=tuple(VideoAssetBinding.model_validate(x) for x in row.asset_bindings_json), media_settings=row.media_settings_json, status=row.status, proposal_checksum=row.proposal_checksum, semantic_diff=tuple(row.semantic_diff_json or ()), idempotency_key=row.idempotency_key, run_id=row.run_id, confirmed_at=row.confirmed_at, created_at=row.created_at)

    async def _quarantine_run_transition(self, scope: ScopeContext, run_id: str, *, session: Any | None = None) -> RunSnapshot:
        """Use the shared repository's audited compensating transition.

        Output ingestion passes its locked Video session so the Run status,
        attempt audit, event/outbox records, and VideoJob receipt commit or
        roll back together.  The facade fallback is retained for adapters
        that expose only the shared Run store outside this transaction.
        """

        if session is not None:
            from .models import OutboxEvent, Run, RunAttempt, RunEvent
            from .repository import PostgresRunRepository

            row = await session.scalar(
                select(Run)
                .where(
                    Run.id == run_id,
                    Run.workspace_id == scope.workspace_id,
                    Run.project_id == scope.project_id,
                )
                .with_for_update()
            )
            if row is None:
                raise VideoWorkflowUnavailable("shared Run quarantine boundary is unavailable")
            if row.principal_id != scope.principal_id and scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.WORKER}:
                raise ScopeViolation("run outside principal scope")
            if row.status == RunStatus.QUARANTINED.value:
                return PostgresRunRepository._to_snapshot(row)
            if row.status not in {RunStatus.SUCCEEDED.value, RunStatus.OUTPUT_PENDING.value, RunStatus.RUNNING.value}:
                raise VideoWorkflowUnavailable("shared Run cannot be quarantined from its current state")
            row.status = RunStatus.QUARANTINED.value
            row.output_pending = False
            row.quarantine_reason = "poster_missing"
            attempt = await session.scalar(
                select(RunAttempt)
                .where(RunAttempt.run_id == row.id, RunAttempt.attempt_number == row.attempt)
                .with_for_update()
            )
            if attempt is not None:
                attempt.status = RunStatus.QUARANTINED.value
                attempt.error_code = "poster_missing"
            payload = {"reason": "poster_missing", "compensating": True}
            session.add(RunEvent(id=opaque_id("evt"), run_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, event_type="run.quarantined", status=row.status, payload_json=payload))
            session.add(OutboxEvent(id=opaque_id("evt"), aggregate_type="run", aggregate_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, event_type="run.quarantined", payload_json=payload))
            PostgresRunRepository._touch_run(row)
            await session.flush()
            return PostgresRunRepository._to_snapshot(row)

        get_run = getattr(self.run_store, "get_run", None)
        transition = getattr(self.run_store, "transition", None)
        if not callable(transition):
            raise VideoWorkflowUnavailable("shared Run quarantine boundary is unavailable")
        if callable(get_run):
            current = get_run(scope, run_id)
            if hasattr(current, "__await__"):
                current = await current
            if getattr(current.status, "value", current.status) == RunStatus.QUARANTINED.value:
                return current
        result = transition(scope, run_id, RunStatus.QUARANTINED, reason="poster_missing")
        if hasattr(result, "__await__"):
            result = await result
        return result

    async def record_output(self, scope: ScopeContext | Mapping[str, Any], run: RunSnapshot, *, valid_only: bool = False) -> VideoOutput | None:
        """Persist the typed video receipt after shared Run/CAS completion.

        The worker owns media probing and CAS publication; this method only
        joins the already durable Asset/OutputVersion rows to the VideoJob
        lineage.  It is idempotent on ``(scope, job, checksum)`` and never
        accepts a provider path or raw graph.
        """
        from .models import Asset, OutputVersion, VideoApplicationRecord, VideoJobRecord, VideoOutputRecord

        scope_obj = self._scope(scope)
        # Output ingestion is a worker-only mutation boundary.  User-facing
        # callers (including VIEWER) must not be able to publish or quarantine
        # a VideoJob by presenting an arbitrary shared Run snapshot.
        self._require_write(scope_obj, trusted_worker=True)
        if getattr(run, "purpose", None) != "video_prompt" or getattr(run, "output_kind", None) != "video":
            return None
        asset_id = next(iter(getattr(run, "output_asset_ids", ()) or ()), None)
        if not asset_id or not run.output_version_id or not run.manifest_id:
            return None
        async with self.session_factory() as session:
            job_filters = [VideoJobRecord.run_id == run.run_id, VideoJobRecord.workspace_id == scope_obj.workspace_id, VideoJobRecord.project_id == scope_obj.project_id]
            if scope_obj.role != MembershipRole.WORKER:
                job_filters.append(VideoJobRecord.principal_id == scope_obj.principal_id)
            job_row = await session.scalar(select(VideoJobRecord).where(*job_filters).with_for_update())
            if job_row is None:
                return None
            asset = await session.scalar(select(Asset).where(Asset.id == asset_id, Asset.workspace_id == scope_obj.workspace_id, Asset.project_id == scope_obj.project_id))
            version = await session.scalar(select(OutputVersion).where(OutputVersion.id == run.output_version_id, OutputVersion.workspace_id == scope_obj.workspace_id, OutputVersion.project_id == scope_obj.project_id))
            if asset is None or version is None:
                return None
            if valid_only and (asset.state != "ready" or version.run_id != run.run_id
                    or version.manifest_id != run.manifest_id or version.asset_id != asset.id
                    or version.checksum != asset.checksum or not version.immutable):
                return None
            metadata = dict(asset.metadata_json or {})
            probe = dict(metadata.get("video_probe") or metadata)
            checksum = str(asset.checksum)
            existing = await session.scalar(select(VideoOutputRecord).where(VideoOutputRecord.job_id == job_row.id, VideoOutputRecord.checksum == checksum, VideoOutputRecord.workspace_id == scope_obj.workspace_id, VideoOutputRecord.project_id == scope_obj.project_id).with_for_update())
            if existing is not None:
                output = self._output_from_record(existing)
                job_row.output_json = [output.model_dump(mode="json")]
                existing_app = await session.scalar(select(VideoApplicationRecord).where(VideoApplicationRecord.id == job_row.application_id, VideoApplicationRecord.workspace_id == scope_obj.workspace_id, VideoApplicationRecord.project_id == scope_obj.project_id))
                media_request = dict((existing_app.media_settings_json if existing_app is not None else {}) or {})
                poster_requested = bool(dict(media_request.get("poster") or {}).get("enabled", True))
                if valid_only:
                    if (output.run_id != run.run_id or output.manifest_id != run.manifest_id
                            or output.output_version_id != version.id or output.asset_id != asset.id):
                        return None
                    if poster_requested:
                        poster_asset = await session.scalar(select(Asset).where(
                            Asset.id == output.poster.asset_id, Asset.workspace_id == scope_obj.workspace_id,
                            Asset.project_id == scope_obj.project_id, Asset.state == "ready")) if output.poster.asset_id else None
                        if (poster_asset is None or not poster_asset.mime_type.startswith("image/")
                                or (output.poster.source_checksum and output.poster.source_checksum != poster_asset.checksum)):
                            return None
                if poster_requested and not output.poster.enabled:
                    if valid_only:
                        return None
                    job_row.status = "quarantined"
                    job_row.error_code = "poster_missing"
                    job_row.progress = 0
                    await self._quarantine_run_transition(scope_obj, run.run_id, session=session)
                else:
                    job_row.status = "succeeded"
                    job_row.progress = 1
                await session.commit()
                return output
            app_row = await session.scalar(select(VideoApplicationRecord).where(VideoApplicationRecord.id == job_row.application_id, VideoApplicationRecord.workspace_id == scope_obj.workspace_id, VideoApplicationRecord.project_id == scope_obj.project_id))
            bindings = tuple(VideoAssetBinding.model_validate(item) for item in ((app_row.asset_bindings_json if app_row is not None else []) or []))
            mime = str(asset.mime_type or "video/other").split(";", 1)[0].lower()
            mime = mime if mime in {"video/mp4", "video/webm", "video/quicktime", "video/x-matroska"} else "video/other"
            codec = str(probe.get("video_codec") or "other").lower()
            codec = {"h.264": "h264", "h-264": "h264", "h.265": "h265", "h-265": "h265"}.get(codec, codec)
            if codec not in {"h264", "h265", "vp9", "av1", "prores", "webm", "other"}:
                codec = "other"
            audio_data = probe.get("audio") if isinstance(probe.get("audio"), Mapping) else {}
            has_audio = bool(probe.get("has_audio"))
            audio = VideoAudioSettings(enabled=has_audio, codec=str(audio_data.get("codec") or ("aac" if has_audio else "none")), sample_rate_hz=audio_data.get("sample_rate_hz"), channels=audio_data.get("channels"))
            poster_data = probe.get("poster") if isinstance(probe.get("poster"), Mapping) else {}
            poster_id = metadata.get("poster_asset_id")
            media_request = dict((app_row.media_settings_json if app_row is not None else {}) or {})
            poster_request = dict(media_request.get("poster") or {})
            requested_mode = poster_request.get("mode")
            poster_mode = requested_mode if requested_mode in {"first_frame", "timestamp", "source_asset"} else "first_frame"
            poster_timestamp_ms = poster_request.get("timestamp_ms") if poster_mode == "timestamp" else None
            poster = VideoPosterSettings(enabled=bool(poster_id or poster_data.get("checksum")), mode=poster_mode, timestamp_ms=poster_timestamp_ms, asset_id=poster_id if isinstance(poster_id, str) else None, source_checksum=poster_data.get("checksum") if isinstance(poster_data.get("checksum"), str) else None)
            poster_requested = bool(poster_request.get("enabled", True))
            if valid_only and poster_requested:
                # A reader may repair only an already published, scoped
                # poster, not a checksum-only or stale metadata claim.
                poster_asset = await session.scalar(select(Asset).where(
                    Asset.id == poster_id, Asset.workspace_id == scope_obj.workspace_id,
                    Asset.project_id == scope_obj.project_id, Asset.state == "ready")) if isinstance(poster_id, str) else None
                if (poster_asset is None or not poster_asset.mime_type.startswith("image/")
                        or (poster.source_checksum and poster.source_checksum != poster_asset.checksum)):
                    return None
            if poster_requested and not poster.enabled:
                if valid_only:
                    return None
                # Keep the shared CAS output immutable, but do not expose a
                # successful Video receipt that omitted a requested poster.
                job_row.status = "quarantined"
                job_row.error_code = "poster_missing"
                job_row.output_json = []
                job_row.progress = 0
                await self._quarantine_run_transition(scope_obj, run.run_id, session=session)
                await session.commit()
                return None
            plan_id = job_row.plan_id
            app_id = job_row.application_id
            output = VideoOutput(video_output_id=opaque_id("vout"), workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id or "", asset_id=asset.id, output_version_id=version.id, run_id=run.run_id, manifest_id=run.manifest_id, version=int(version.version or 1), checksum=checksum, mime_type=mime, content_url=f"/api/v1/assets/{asset.id}/content", duration_ms=int(probe.get("duration_ms") or asset.duration_ms or 1), fps=float(probe.get("frame_rate") or 1), codec=codec, audio=audio, poster=poster, lineage=VideoOutputLineage(video_plan_id=plan_id, video_application_id=app_id, source_asset_ids=tuple(item.source_id for item in bindings if item.source_type == "asset"), source_output_version_ids=tuple(item.source_id for item in bindings if item.source_type == "output_version")), created_at=getattr(asset, "created_at", datetime.now(timezone.utc)))
            # ``video_outputs`` keeps one immutable receipt per scoped content
            # checksum.  A deterministic local workflow can legitimately
            # produce the same bytes for a retry/new Run; treating the unique
            # checksum index as a fresh-run failure would quarantine an
            # otherwise successful execution.  Preserve the first receipt row
            # and attach a current-run projection to this job's output_json.
            # The current Run/OutputVersion/Asset remain independently
            # durable, so provenance and Gallery bindings still point at this
            # execution rather than silently reusing the previous run ID.
            duplicate_checksum = await session.scalar(
                select(VideoOutputRecord)
                .where(
                    VideoOutputRecord.workspace_id == scope_obj.workspace_id,
                    VideoOutputRecord.project_id == scope_obj.project_id,
                    VideoOutputRecord.checksum == checksum,
                )
                .with_for_update()
            )
            if duplicate_checksum is not None and duplicate_checksum.job_id != job_row.id:
                if duplicate_checksum.mime_type != output.mime_type:
                    raise VideoWorkflowUnavailable("video output checksum has conflicting MIME metadata")
                job_row.output_json = [output.model_dump(mode="json")]
                job_row.status = "succeeded"
                job_row.progress = 1
                await session.commit()
                return output
            session.add(VideoOutputRecord(id=output.video_output_id, principal_id=job_row.principal_id, workspace_id=scope_obj.workspace_id, project_id=scope_obj.project_id, job_id=job_row.id, asset_id=output.asset_id, output_version_id=output.output_version_id, run_id=output.run_id, manifest_id=output.manifest_id, version=output.version, checksum=output.checksum, mime_type=output.mime_type, duration_ms=output.duration_ms, fps=output.fps, codec=output.codec, audio_json=output.audio.model_dump(mode="json"), poster_json=output.poster.model_dump(mode="json"), lineage_json=output.lineage.model_dump(mode="json"), content_url=output.content_url))
            job_row.output_json = [output.model_dump(mode="json")]
            job_row.status = "succeeded"
            job_row.progress = 1
            await session.commit()
            return output

    @staticmethod
    def _output_from_record(row: Any) -> VideoOutput:
        return VideoOutput(video_output_id=row.id, workspace_id=row.workspace_id, project_id=row.project_id, asset_id=row.asset_id, output_version_id=row.output_version_id, run_id=row.run_id, manifest_id=row.manifest_id, version=int(row.version or 1), checksum=row.checksum, mime_type=row.mime_type, content_url=row.content_url, duration_ms=int(row.duration_ms), fps=float(row.fps), codec=row.codec, audio=row.audio_json, poster=row.poster_json, lineage=row.lineage_json, created_at=row.created_at)


__all__ = [
    "APPLICATION_ID",
    "ASSET_ID",
    "CANVAS_VIDEO_I2VA_OPERATION",
    "InMemoryVideoStore",
    "InMemoryVideoWorkflowRegistry",
    "PostgresVideoStore",
    "VideoApplication",
    "VideoAssetBinding",
    "VideoError",
    "VIDEO_H3_MODES",
    "VideoHistoryPage",
    "VideoJob",
    "VideoNotFound",
    "VideoNamedParameter",
    "VideoStageSetting",
    "VideoAudioSettings",
    "VideoPosterSettings",
    "VideoMediaSettings",
    "VideoOutputLineage",
    "VideoOutput",
    "VideoPostProcessSettings",
    "VideoPromptContextRef",
    "VideoPromptRawOutputRef",
    "VideoPromptProvenance",
    "VideoPlan",
    "VideoPromptGenerator",
    "VideoValidationError",
    "VideoWorkflowSelection",
    "VideoWorkflowSelector",
    "VideoWorkflowRegistry",
    "VideoWorkflowUnavailable",
    "PostgresVideoWorkflowRegistry",
]
