from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .anima_reference import (
    INPAINT_ID as ANIMA_INPAINT_PATCH_ID,
    INPAINT_FILENAME as ANIMA_INPAINT_PATCH_FILENAME,
    INPAINT_SHA256 as ANIMA_INPAINT_PATCH_SHA256,
    LEGACY_INPAINT_ID, LEGACY_INPAINT_SHA256, AnimaReferenceError,
)

from .comfy import (
    ComfyCapabilities,
    ComfyModelPatchAttestation,
)
from .domain import (
    MembershipRole,
    ScopeContext,
    body_digest,
    normalize_creation_artifact_pin,
    opaque_id,
    utc_now,
)
from .repair_sequence import (
    RepairMaskPreset,
    RepairMaskPresetCatalog,
    RepairSequenceSnapshot,
    RepairSequenceStage,
    choose_person_by_mask_intersection,
    load_repair_mask_presets,
    repair_sequence_body_repair_key,
    repair_sequence_composite_key,
    repair_sequence_key,
    stage_for_body_repair_status,
    validate_focus_parent,
)


SAM31_CHECKPOINT = "sam3.1_multiplex_fp16.safetensors"
SAM31_CHECKPOINT_SHA256 = (
    "9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03"
)

SAM3D_INT8_MODEL = "sam_3d_body_dinov3_int8_convrot.safetensors"
SAM3D_INT8_SHA256 = (
    "ba8d4c34a81bc072b3f53db5241074d370b26e3b72ae793630be5344efd28934"
)
SAM3D_BF16_MODEL = "sam_3d_body_dinov3_bf16.safetensors"


ANIMA_STRUCTURE_PATCH_ID = "anima_lllite_v1"
ANIMA_STRUCTURE_PATCH_FILENAME = "anima-lllite-any-test-like-v2.safetensors"

PLAN_ID_RE = re.compile(r"^brp_[A-Za-z0-9_-]{8,160}$")
ASSET_ID_RE = re.compile(r"^ast_[A-Za-z0-9_-]{8,160}$")
OUTPUT_VERSION_ID_RE = re.compile(r"^outv_[A-Za-z0-9_-]{8,160}$")
OUTPUT_ID_RE = re.compile(r"^out_[A-Za-z0-9_-]{8,160}$")
RUN_ID_RE = re.compile(r"^run_[A-Za-z0-9_-]{8,160}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class BodyRepairError(RuntimeError):
    """Base error for semantic Body Repair state."""


class BodyRepairConflict(BodyRepairError):
    """Optimistic revision, lease, or state conflict."""


class BodyRepairNotFound(BodyRepairError):
    """Scoped Body Repair plan was not found."""


class BodyRepairStoreUnavailable(BodyRepairError):
    """Durable/fake Body Repair store is unavailable."""


class BodyRepairStatus(StrEnum):
    DETECT_QUEUED = "detect_queued"
    DETECTING = "detecting"
    AWAITING_TARGET = "awaiting_target"
    ANALYZE_QUEUED = "analyze_queued"
    ANALYZING = "analyzing"
    READY = "ready"
    GENERATING = "generating"
    COMPLETED = "completed"
    FAILED = "failed"


class BodyRepairStage(StrEnum):
    DETECT = "detect"
    ANALYZE = "analyze"


class BodyRepairCleanupPolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    analysis_max_dimension: int = Field(default=1024, ge=256, le=2048)
    observed_guard_px: int = Field(default=4, ge=0, le=64)
    connection_radius_px: int = Field(default=32, ge=1, le=256)
    min_component_area_ratio: float = Field(
        default=0.00035,
        ge=0.0,
        le=0.1,
    )
    repair_dilate_px: int = Field(default=12, ge=0, le=128)
    inferred_margin_px: int = Field(default=6, ge=0, le=64)
    max_auto_area_ratio: float = Field(
        default=0.35,
        gt=0.0,
        le=0.75,
    )
    max_manual_area_ratio: float = Field(
        default=0.45,
        gt=0.0,
        le=0.9,
    )
    # Set only by the Focus → Body Repair continuation.  It pins the exact
    # source mask used for automatic person selection in the existing plan
    # JSON, without introducing another persistence table or queue.
    continuation_mask_asset_id: str | None = Field(
        default=None,
        pattern=r"^ast_[A-Za-z0-9_-]{8,160}$",
    )
    # Set only by the Focus → Body Repair continuation after the server has
    # validated the Focus generation Run.  The existing cleanup JSON is the
    # durable continuation metadata; no parallel artifact/output store is
    # introduced.
    continuation_creation_artifact_pin: dict[str, str] | None = None

    @field_validator("continuation_creation_artifact_pin", mode="before")
    @classmethod
    def creation_artifact_pin_safe(
        cls,
        value: object,
    ) -> dict[str, str] | None:
        if value is None:
            return None
        try:
            normalized = normalize_creation_artifact_pin(
                value,
                default_media="image",
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Body Repair continuation Creation pin is invalid"
            ) from exc
        if normalized is None:
            return None
        if normalized.get("media") not in (None, "image"):
            raise ValueError(
                "Body Repair continuation Creation pin must be an image pin"
            )
        # Body Repair always produces an image; make that known output media
        # explicit while preserving the server-verified opaque identity and
        # revision/checksum verbatim.
        normalized["media"] = "image"
        return normalized


def body_repair_cleanup_payload(
    value: BodyRepairCleanupPolicy | Mapping[str, Any],
    *,
    omit_continuation_creation_artifact_pin: bool = False,
) -> dict[str, Any]:
    """Return the persisted cleanup shape with the nullable pin normalized.

    The continuation pin was added after Body Repair plans already existed.
    Omitting only this field when it is ``None`` keeps old idempotency digests
    stable while preserving every other nullable cleanup value verbatim.  The
    legacy replay comparison can explicitly omit the incoming pin while
    retaining all other incoming policy values.
    """

    if isinstance(value, BodyRepairCleanupPolicy):
        payload = value.model_dump(mode="json")
    elif isinstance(value, Mapping):
        payload = dict(value)
    else:
        raise TypeError("Body Repair cleanup payload is invalid")
    if (
        omit_continuation_creation_artifact_pin
        or payload.get("continuation_creation_artifact_pin") is None
    ):
        payload.pop("continuation_creation_artifact_pin", None)
    return payload


class BodyRepairPerson(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    person_index: int = Field(ge=0, le=63)
    mask_asset_id: str
    mask_checksum: str
    mask_content_url: str
    bbox_xyxy: tuple[int, int, int, int]
    area_ratio: float = Field(ge=0.0, le=1.0)

    @field_validator("mask_asset_id")
    @classmethod
    def asset_id_safe(cls, value: str) -> str:
        if not ASSET_ID_RE.fullmatch(value):
            raise ValueError("person mask asset id is invalid")
        return value

    @field_validator("mask_checksum")
    @classmethod
    def checksum_safe(cls, value: str) -> str:
        if not SHA256_RE.fullmatch(value):
            raise ValueError("person mask checksum is invalid")
        return value

    @model_validator(mode="after")
    def canonical_url(self) -> "BodyRepairPerson":
        if self.mask_content_url != (
            f"/api/v1/assets/{self.mask_asset_id}/content"
        ):
            raise ValueError("person mask content URL is not canonical")

        x1, y1, x2, y2 = self.bbox_xyxy
        if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
            raise ValueError("person bbox is invalid")
        return self


class BodyRepairCapabilityIssue(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(
        pattern=r"^[a-z][a-z0-9_]{1,63}$"
    )
    message: str = Field(min_length=1, max_length=240)
    retryable: bool = False


class BodyRepairCapability(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool
    sam31_ready: bool
    sam3d_ready: bool
    anima_inpaint_ready: bool
    structure_guide_ready: bool
    sam3d_model_id: str | None = None
    issues: tuple[BodyRepairCapabilityIssue, ...] = ()


class BodyRepairPlanSnapshot(BaseModel):
    """Public Body Repair state projection without tenant/session identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_id: str
    status: BodyRepairStatus
    revision: int = Field(ge=1)

    source_output_version_id: str
    source_output_id: str
    source_asset_id: str
    source_checksum: str
    source_content_url: str
    source_width: int = Field(ge=1)
    source_height: int = Field(ge=1)

    persons: tuple[BodyRepairPerson, ...] = ()
    selected_person_index: int | None = Field(
        default=None,
        ge=0,
        le=63,
    )

    observed_mask_asset_id: str | None = None
    inferred_mask_asset_id: str | None = None
    auto_mask_asset_id: str | None = None
    final_mask_asset_id: str | None = None
    overlay_asset_id: str | None = None

    observed_mask_content_url: str | None = None
    inferred_mask_content_url: str | None = None
    auto_mask_content_url: str | None = None
    final_mask_content_url: str | None = None
    overlay_content_url: str | None = None

    repair_run_id: str | None = None
    result_output_version_id: str | None = None

    cleanup: BodyRepairCleanupPolicy = Field(
        default_factory=BodyRepairCleanupPolicy
    )
    warnings: tuple[str, ...] = ()
    error_code: str | None = None
    error_message: str | None = None

    @field_validator("plan_id")
    @classmethod
    def plan_id_safe(cls, value: str) -> str:
        if not PLAN_ID_RE.fullmatch(value):
            raise ValueError("body repair plan id is invalid")
        return value

    @field_validator(
        "source_output_version_id",
        "result_output_version_id",
    )
    @classmethod
    def output_version_safe(
        cls,
        value: str | None,
    ) -> str | None:
        if (
            value is not None
            and not OUTPUT_VERSION_ID_RE.fullmatch(value)
        ):
            raise ValueError("output version id is invalid")
        return value

    @field_validator("source_output_id")
    @classmethod
    def output_safe(cls, value: str) -> str:
        if not OUTPUT_ID_RE.fullmatch(value):
            raise ValueError("output id is invalid")
        return value

    @field_validator(
        "source_asset_id",
        "observed_mask_asset_id",
        "inferred_mask_asset_id",
        "auto_mask_asset_id",
        "final_mask_asset_id",
        "overlay_asset_id",
    )
    @classmethod
    def asset_safe(
        cls,
        value: str | None,
    ) -> str | None:
        if (
            value is not None
            and not ASSET_ID_RE.fullmatch(value)
        ):
            raise ValueError("asset id is invalid")
        return value

    @field_validator("source_checksum")
    @classmethod
    def source_checksum_safe(cls, value: str) -> str:
        if not SHA256_RE.fullmatch(value):
            raise ValueError("source checksum is invalid")
        return value

    @field_validator("repair_run_id")
    @classmethod
    def run_safe(
        cls,
        value: str | None,
    ) -> str | None:
        if (
            value is not None
            and not RUN_ID_RE.fullmatch(value)
        ):
            raise ValueError("repair run id is invalid")
        return value

    @model_validator(mode="after")
    def urls_safe(self) -> "BodyRepairPlanSnapshot":
        if self.source_content_url != (
            f"/api/v1/assets/{self.source_asset_id}/content"
        ):
            raise ValueError(
                "source content URL is not canonical"
            )

        pairs = (
            (
                self.observed_mask_asset_id,
                self.observed_mask_content_url,
            ),
            (
                self.inferred_mask_asset_id,
                self.inferred_mask_content_url,
            ),
            (
                self.auto_mask_asset_id,
                self.auto_mask_content_url,
            ),
            (
                self.final_mask_asset_id,
                self.final_mask_content_url,
            ),
            (
                self.overlay_asset_id,
                self.overlay_content_url,
            ),
        )

        for asset_id, content_url in pairs:
            if asset_id is None:
                if content_url is not None:
                    raise ValueError(
                        "content URL exists without asset"
                    )
                continue

            if content_url != (
                f"/api/v1/assets/{asset_id}/content"
            ):
                raise ValueError(
                    "asset content URL is not canonical"
                )

        return self


class BodyRepairLease(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_id: str
    stage: BodyRepairStage
    worker_id: str
    fencing_token: int = Field(ge=1)

    @field_validator("plan_id")
    @classmethod
    def plan_safe(cls, value: str) -> str:
        if not PLAN_ID_RE.fullmatch(value):
            raise ValueError("body repair lease plan id is invalid")
        return value

    @field_validator("worker_id")
    @classmethod
    def worker_safe(cls, value: str) -> str:
        if not re.fullmatch(
            r"wrk_[A-Za-z0-9_-]{8,60}",
            value,
        ):
            raise ValueError("body repair worker id is invalid")
        return value


class BodyRepairGenerateSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    prompt: str = Field(default="", max_length=32_000)
    negative_prompt: str = Field(
        default="",
        max_length=32_000,
    )
    denoise: float = Field(
        default=0.65,
        ge=0.05,
        le=1.0,
    )
    repair_strength: float = Field(
        default=1.0,
        ge=-10.0,
        le=10.0,
    )
    feather_px: int = Field(
        default=16,
        ge=0,
        le=128,
    )
    structure_guide_enabled: bool = True
    structure_strength: float = Field(
        default=0.55,
        ge=-10.0,
        le=10.0,
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=2**63 - 1,
    )


class BodyRepairRunLineage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"

    plan_id: str
    plan_revision: int = Field(ge=1)

    source_output_version_id: str
    source_output_id: str
    source_asset_id: str
    source_checksum: str

    selected_person_index: int = Field(ge=0, le=63)

    observed_mask_asset_id: str
    inferred_mask_asset_id: str
    final_mask_asset_id: str
    overlay_asset_id: str | None = None

    sam31_checkpoint_id: Literal[
        "sam3.1_multiplex_fp16.safetensors"
    ] = SAM31_CHECKPOINT
    sam31_checkpoint_sha256: Literal[
        "9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03"
    ] = SAM31_CHECKPOINT_SHA256

    sam3d_model_id: str

    inpaint_patch_id: Literal[ANIMA_INPAINT_PATCH_ID, LEGACY_INPAINT_ID] | None = None
    inpaint_patch_sha256: Literal[ANIMA_INPAINT_PATCH_SHA256, LEGACY_INPAINT_SHA256] | None = None

    @model_validator(mode="after")
    def patch_identity_matches(self):
        pairs = {ANIMA_INPAINT_PATCH_ID: ANIMA_INPAINT_PATCH_SHA256, LEGACY_INPAINT_ID: LEGACY_INPAINT_SHA256}
        if self.inpaint_patch_id is not None and self.inpaint_patch_sha256 is not None and pairs[self.inpaint_patch_id] != self.inpaint_patch_sha256:
            raise ValueError("inpaint patch identity and checksum do not match")
        return self

    def require_current_patch(self) -> None:
        if self.inpaint_patch_id is None or self.inpaint_patch_sha256 is None:
            raise AnimaReferenceError("anima_inpaint_identity_missing", "Create a new Kawai repair with an explicit current identity.")
        if self.inpaint_patch_id != ANIMA_INPAINT_PATCH_ID:
            raise AnimaReferenceError("anima_inpaint_retired", "The saved Kohya patch is retired. Create a new Kawai repair.")

    cleanup: BodyRepairCleanupPolicy
    generation: BodyRepairGenerateSettings

    @field_validator("plan_id")
    @classmethod
    def plan_safe(cls, value: str) -> str:
        if not PLAN_ID_RE.fullmatch(value):
            raise ValueError("plan id is invalid")
        return value

    @field_validator(
        "source_output_version_id",
    )
    @classmethod
    def output_version_safe(cls, value: str) -> str:
        if not OUTPUT_VERSION_ID_RE.fullmatch(value):
            raise ValueError(
                "source output version id is invalid"
            )
        return value

    @field_validator("source_output_id")
    @classmethod
    def output_safe(cls, value: str) -> str:
        if not OUTPUT_ID_RE.fullmatch(value):
            raise ValueError(
                "source output id is invalid"
            )
        return value

    @field_validator(
        "source_asset_id",
        "observed_mask_asset_id",
        "inferred_mask_asset_id",
        "final_mask_asset_id",
        "overlay_asset_id",
    )
    @classmethod
    def assets_safe(
        cls,
        value: str | None,
    ) -> str | None:
        if (
            value is not None
            and not ASSET_ID_RE.fullmatch(value)
        ):
            raise ValueError(
                "body repair lineage asset id is invalid"
            )
        return value

    @field_validator("source_checksum")
    @classmethod
    def checksum_safe(cls, value: str) -> str:
        if not SHA256_RE.fullmatch(value):
            raise ValueError(
                "source checksum is invalid"
            )
        return value

    @field_validator("sam3d_model_id")
    @classmethod
    def model_safe(cls, value: str) -> str:
        if value not in {
            SAM3D_INT8_MODEL,
            SAM3D_BF16_MODEL,
        }:
            raise ValueError(
                "unexpected SAM3D model id"
            )
        return value


def body_repair_run_key(
    plan_id: str,
    plan_revision: int,
) -> str:
    if (
        not PLAN_ID_RE.fullmatch(plan_id)
        or plan_revision < 1
    ):
        raise ValueError(
            "invalid body repair plan identity"
        )

    digest = hashlib.sha256(
        f"{plan_id}:{plan_revision}".encode(
            "utf-8"
        )
    ).hexdigest()

    return f"body-repair-{digest}"


def _enum_values(
    capabilities: ComfyCapabilities,
    class_name: str,
    input_name: str,
) -> set[str]:
    values = (
        capabilities.node_input_enums or {}
    ).get(class_name, {}).get(input_name, ())

    return {
        str(value).replace("\\", "/")
        for value in values
        if isinstance(value, str)
    }


def _verified_anima_inpaint_patch(
    attestation: ComfyModelPatchAttestation | None,
) -> bool:
    return bool(
        attestation is not None
        and attestation.model_patch_name
        == ANIMA_INPAINT_PATCH_FILENAME
        and attestation.sha256
        == ANIMA_INPAINT_PATCH_SHA256
        and attestation.cond_in_channels == 4
        and attestation.inpaint_masked_input is True
    )


def inspect_body_repair_capability(
    capabilities: ComfyCapabilities,
    *,
    sam3d_model_id: str | None,
    anima_inpaint_selection_ready: bool,
    inpaint_patch_attestation:
        ComfyModelPatchAttestation | None,
) -> BodyRepairCapability:
    issues: list[BodyRepairCapabilityIssue] = []

    classes = (
        set(capabilities.node_classes)
        if capabilities.available
        else set()
    )

    sam31_nodes = {
        "CheckpointLoaderSimple",
        "CLIPTextEncode",
        "LoadImage",
        "SAM3_Detect",
        "MaskToImage",
        "ImageToMask",
        "SAM3_VideoTrack",
        "SaveImage",
    }
    sam3d_nodes = {
        "SAM3DBody_Loader",
        "SAM3DBody_Predict",
        "SAM3DBody_Render",
    }
    inpaint_nodes = {
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "VAEEncode",
        "SetLatentNoiseMask",
        "ImageCompositeMasked",
        "KSampler",
        "VAEDecode",
        "ModelPatchLoader",
        "AnimaLLLiteApply",
    }

    sam31_ready = bool(
        capabilities.available
        and sam31_nodes.issubset(classes)
        and SAM31_CHECKPOINT
        in _enum_values(
            capabilities,
            "CheckpointLoaderSimple",
            "ckpt_name",
        )
    )
    if not sam31_ready:
        issues.append(
            BodyRepairCapabilityIssue(
                code="sam31_unavailable",
                message=(
                    "SAM3.1 detection/segmentation is "
                    "not available in the connected "
                    "ComfyUI runtime."
                ),
                retryable=True,
            )
        )

    sam3d_ready = bool(
        capabilities.available
        and sam3d_nodes.issubset(classes)
        and sam3d_model_id
        in {
            SAM3D_INT8_MODEL,
            SAM3D_BF16_MODEL,
        }
        and sam3d_model_id
        in _enum_values(
            capabilities,
            "SAM3DBody_Loader",
            "model_file",
        )
    )
    if not sam3d_ready:
        issues.append(
            BodyRepairCapabilityIssue(
                code="sam3d_unavailable",
                message=(
                    "The configured SAM 3D Body runtime "
                    "model is not available."
                ),
                retryable=True,
            )
        )

    live_model_patch_names = _enum_values(
        capabilities,
        "ModelPatchLoader",
        "name",
    )
    anima_inpaint_ready = bool(
        capabilities.available
        and inpaint_nodes.issubset(classes)
        and ANIMA_INPAINT_PATCH_FILENAME
        in live_model_patch_names
        and anima_inpaint_selection_ready
        and _verified_anima_inpaint_patch(
            inpaint_patch_attestation
        )
    )
    if not anima_inpaint_ready:
        issues.append(
            BodyRepairCapabilityIssue(
                code="anima_inpaint_unavailable",
                message=(
                    "The exact Anima Kawai inpaint "
                    "4-channel masked repair patch "
                    "is unavailable."
                ),
                retryable=True,
            )
        )

    structure_guide_ready = bool(
        capabilities.available
        and {
            "LoadImage",
            "ModelPatchLoader",
            "AnimaLLLiteApply",
        }.issubset(classes)
        and ANIMA_STRUCTURE_PATCH_FILENAME
        in _enum_values(
            capabilities,
            "ModelPatchLoader",
            "name",
        )
    )

    return BodyRepairCapability(
        enabled=(
            sam31_ready
            and sam3d_ready
            and anima_inpaint_ready
        ),
        sam31_ready=sam31_ready,
        sam3d_ready=sam3d_ready,
        anima_inpaint_ready=anima_inpaint_ready,
        structure_guide_ready=structure_guide_ready,
        sam3d_model_id=(
            sam3d_model_id
            if sam3d_ready
            else None
        ),
        issues=tuple(issues),
    )


def lineage_from_mapping(
    value: Mapping[str, Any],
) -> BodyRepairRunLineage:
    return BodyRepairRunLineage.model_validate(
        value
    )


@dataclass
class _MemoryRepairRecord:
    snapshot: BodyRepairPlanSnapshot
    workspace_id: str
    project_id: str
    principal_id: str
    idempotency_key: str
    request_digest: str

    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    fencing_token: int = 0
    attempt: int = 0

    detect_model: dict[str, Any] = field(
        default_factory=dict
    )
    analyze_model: dict[str, Any] = field(
        default_factory=dict
    )
    generation: dict[str, Any] = field(
        default_factory=dict
    )


class InMemoryBodyRepairStore:
    """
    Explicit fake/dev durable-state analogue.

    It models the same revision, lease expiry, fencing and
    scope decisions as PostgresBodyRepairStore. It is never a
    production persistence fallback.
    """

    def __init__(self) -> None:
        self._records: dict[
            str,
            _MemoryRepairRecord,
        ] = {}
        self._idempotency: dict[
            tuple[str, str, str, str],
            tuple[str, str],
        ] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _require_project(
        scope: ScopeContext,
    ) -> str:
        if scope.project_id is None:
            raise BodyRepairConflict(
                "Body Repair requires project scope"
            )
        return scope.project_id

    @classmethod
    def _require_write(
        cls,
        scope: ScopeContext,
    ) -> str:
        project_id = cls._require_project(scope)
        if (
            not scope.can_write()
            and scope.role != MembershipRole.WORKER
        ):
            raise BodyRepairConflict(
                "Body Repair requires write scope"
            )
        return project_id

    @classmethod
    def _require_worker(
        cls,
        scope: ScopeContext,
    ) -> str:
        project_id = cls._require_project(scope)
        if scope.role not in {
            MembershipRole.WORKER,
            MembershipRole.OWNER,
            MembershipRole.ADMIN,
        }:
            raise BodyRepairConflict(
                "Body Repair preprocessing requires "
                "worker/admin scope"
            )
        return project_id

    @staticmethod
    def _check_scope(
        scope: ScopeContext,
        record: _MemoryRepairRecord,
    ) -> None:
        if (
            scope.workspace_id != record.workspace_id
            or scope.project_id != record.project_id
        ):
            raise BodyRepairNotFound(
                "Body Repair plan not found"
            )

    @staticmethod
    def _url(
        asset_id: str | None,
    ) -> str | None:
        if asset_id is None:
            return None
        return (
            f"/api/v1/assets/{asset_id}/content"
        )

    @staticmethod
    def _active_status(
        stage: BodyRepairStage,
    ) -> BodyRepairStatus:
        return (
            BodyRepairStatus.DETECTING
            if stage == BodyRepairStage.DETECT
            else BodyRepairStatus.ANALYZING
        )

    def _require_live_lease(
        self,
        *,
        scope: ScopeContext,
        lease: BodyRepairLease,
        record: _MemoryRepairRecord,
    ) -> None:
        self._check_scope(scope, record)

        expected_status = self._active_status(
            lease.stage
        )
        now = utc_now()

        if (
            record.snapshot.status != expected_status
            or record.lease_owner
            != lease.worker_id
            or record.fencing_token
            != lease.fencing_token
            or record.lease_expires_at is None
            or record.lease_expires_at <= now
        ):
            raise BodyRepairConflict(
                "Body Repair lease was lost"
            )

    async def create_plan(
        self,
        scope: ScopeContext,
        *,
        source: Mapping[str, Any],
        cleanup: BodyRepairCleanupPolicy,
        idempotency_key: str,
    ) -> BodyRepairPlanSnapshot:
        project_id = self._require_write(scope)

        cleanup_payload = body_repair_cleanup_payload(cleanup)
        canonical = {
            "source_output_version_id":
                source["output_version_id"],
            "source_output_id":
                source["output_id"],
            "source_asset_id":
                source["asset_id"],
            "source_checksum":
                source["checksum"],
            "source_width":
                int(source["width"]),
            "source_height":
                int(source["height"]),
            "cleanup": cleanup_payload,
        }
        digest = body_digest(canonical)

        idempotency_identity = (
            scope.principal_id,
            scope.workspace_id,
            project_id,
            idempotency_key,
        )

        async with self._lock:
            existing = self._idempotency.get(
                idempotency_identity
            )
            if existing is not None:
                existing_digest, plan_id = existing
                if existing_digest != digest:
                    existing_record = self._records[plan_id]
                    existing_cleanup = existing_record.snapshot.cleanup.model_dump(
                        mode="json"
                    )
                    if (
                        existing_cleanup.get(
                            "continuation_creation_artifact_pin"
                        ) is None
                    ):
                        legacy_canonical = dict(canonical)
                        legacy_canonical["cleanup"] = (
                            body_repair_cleanup_payload(
                                cleanup_payload,
                                omit_continuation_creation_artifact_pin=True,
                            )
                        )
                        if existing_digest == body_digest(legacy_canonical):
                            return existing_record.snapshot.model_copy(
                                deep=True
                            )
                    raise BodyRepairConflict(
                        "Body Repair idempotency conflict"
                    )
                return (
                    self._records[plan_id]
                    .snapshot.model_copy(deep=True)
                )

            snapshot = BodyRepairPlanSnapshot(
                plan_id=opaque_id("brp"),
                status=BodyRepairStatus.DETECT_QUEUED,
                revision=1,
                source_output_version_id=str(
                    source["output_version_id"]
                ),
                source_output_id=str(
                    source["output_id"]
                ),
                source_asset_id=str(
                    source["asset_id"]
                ),
                source_checksum=str(
                    source["checksum"]
                ),
                source_content_url=(
                    f"/api/v1/assets/"
                    f"{source['asset_id']}/content"
                ),
                source_width=int(
                    source["width"]
                ),
                source_height=int(
                    source["height"]
                ),
                cleanup=cleanup,
            )

            record = _MemoryRepairRecord(
                snapshot=snapshot,
                workspace_id=scope.workspace_id,
                project_id=project_id,
                principal_id=scope.principal_id,
                idempotency_key=idempotency_key,
                request_digest=digest,
            )

            self._records[
                snapshot.plan_id
            ] = record
            self._idempotency[
                idempotency_identity
            ] = (
                digest,
                snapshot.plan_id,
            )

            return snapshot.model_copy(deep=True)

    async def get_plan(
        self,
        scope: ScopeContext,
        plan_id: str,
    ) -> BodyRepairPlanSnapshot:
        self._require_project(scope)

        async with self._lock:
            record = self._records.get(plan_id)
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            self._check_scope(scope, record)
            return record.snapshot.model_copy(
                deep=True
            )

    async def get_plan_by_idempotency(
        self,
        scope: ScopeContext,
        idempotency_key: str,
    ) -> BodyRepairPlanSnapshot:
        """Resolve a durable plan before its child Run id is available."""

        project_id = self._require_project(scope)
        identity = (
            scope.principal_id,
            scope.workspace_id,
            project_id,
            idempotency_key,
        )
        async with self._lock:
            existing = self._idempotency.get(identity)
            if existing is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            return self._records[existing[1]].snapshot.model_copy(
                deep=True
            )

    async def cancel_plan(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        expected_revision: int | None = None,
    ) -> BodyRepairPlanSnapshot:
        """Persist cancellation as the existing failed terminal state."""

        self._require_write(scope)
        async with self._lock:
            record = self._records.get(plan_id)
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            self._check_scope(scope, record)
            plan = record.snapshot
            if plan.status in {
                BodyRepairStatus.COMPLETED,
                BodyRepairStatus.FAILED,
            }:
                return plan.model_copy(deep=True)
            if (
                expected_revision is not None
                and plan.revision != expected_revision
            ):
                raise BodyRepairConflict(
                    "Body Repair plan revision changed"
                )
            record.lease_owner = None
            record.lease_expires_at = None
            record.snapshot = plan.model_copy(
                update={
                    "status": BodyRepairStatus.FAILED,
                    "revision": plan.revision + 1,
                    "error_code": "cancelled",
                    "error_message": "Body Repair cancelled by user",
                }
            )
            return record.snapshot.model_copy(deep=True)

    async def claim_next(
        self,
        scope: ScopeContext,
        *,
        worker_id: str,
        lease_seconds: int = 60,
    ) -> BodyRepairLease | None:
        self._require_worker(scope)

        if not re.fullmatch(
            r"wrk_[A-Za-z0-9_-]{8,60}",
            worker_id,
        ):
            raise ValueError(
                "Body Repair worker id is invalid"
            )
        if not 10 <= lease_seconds <= 600:
            raise ValueError(
                "Body Repair lease duration is invalid"
            )

        now = utc_now()

        async with self._lock:
            for record in self._records.values():
                if (
                    record.workspace_id
                    != scope.workspace_id
                    or record.project_id
                    != scope.project_id
                ):
                    continue

                current = record.snapshot.status

                if current == BodyRepairStatus.DETECT_QUEUED:
                    stage = BodyRepairStage.DETECT
                elif current == BodyRepairStatus.ANALYZE_QUEUED:
                    stage = BodyRepairStage.ANALYZE
                elif (
                    current == BodyRepairStatus.DETECTING
                    and record.lease_expires_at
                    is not None
                    and record.lease_expires_at <= now
                ):
                    stage = BodyRepairStage.DETECT
                elif (
                    current == BodyRepairStatus.ANALYZING
                    and record.lease_expires_at
                    is not None
                    and record.lease_expires_at <= now
                ):
                    stage = BodyRepairStage.ANALYZE
                else:
                    continue

                record.fencing_token += 1
                record.attempt += 1
                record.lease_owner = worker_id
                record.lease_expires_at = (
                    now
                    + timedelta(
                        seconds=lease_seconds
                    )
                )

                record.snapshot = (
                    record.snapshot.model_copy(
                        update={
                            "status":
                                self._active_status(
                                    stage
                                ),
                            "error_code": None,
                            "error_message": None,
                        }
                    )
                )

                return BodyRepairLease(
                    plan_id=
                        record.snapshot.plan_id,
                    stage=stage,
                    worker_id=worker_id,
                    fencing_token=
                        record.fencing_token,
                )

        return None

    async def heartbeat(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        lease_seconds: int = 60,
    ) -> None:
        self._require_worker(scope)

        if not 10 <= lease_seconds <= 600:
            raise ValueError(
                "Body Repair lease duration is invalid"
            )

        async with self._lock:
            record = self._records.get(
                lease.plan_id
            )
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )

            self._require_live_lease(
                scope=scope,
                lease=lease,
                record=record,
            )

            record.lease_expires_at = (
                utc_now()
                + timedelta(
                    seconds=lease_seconds
                )
            )

    async def complete_detect(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        persons: tuple[BodyRepairPerson, ...],
        detect_model: Mapping[str, Any],
    ) -> BodyRepairPlanSnapshot:
        self._require_worker(scope)

        if lease.stage != BodyRepairStage.DETECT:
            raise BodyRepairConflict(
                "wrong Body Repair lease stage"
            )
        if not persons:
            raise ValueError("no_person_detected")

        indices = [
            person.person_index
            for person in persons
        ]
        if (
            len(indices) != len(set(indices))
            or sorted(indices)
            != list(range(len(indices)))
        ):
            raise ValueError(
                "Body Repair person indices "
                "must be contiguous and unique"
            )

        async with self._lock:
            record = self._records.get(
                lease.plan_id
            )
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )

            self._require_live_lease(
                scope=scope,
                lease=lease,
                record=record,
            )

            record.detect_model = dict(
                detect_model
            )
            record.lease_owner = None
            record.lease_expires_at = None

            record.snapshot = (
                record.snapshot.model_copy(
                    update={
                        "status":
                            BodyRepairStatus.AWAITING_TARGET,
                        "revision":
                            record.snapshot.revision + 1,
                        "persons": persons,
                        "selected_person_index": None,
                        "observed_mask_asset_id": None,
                        "observed_mask_content_url": None,
                        "inferred_mask_asset_id": None,
                        "inferred_mask_content_url": None,
                        "auto_mask_asset_id": None,
                        "auto_mask_content_url": None,
                        "final_mask_asset_id": None,
                        "final_mask_content_url": None,
                        "overlay_asset_id": None,
                        "overlay_content_url": None,
                        "warnings": (),
                        "error_code": None,
                        "error_message": None,
                    }
                )
            )

            return record.snapshot.model_copy(
                deep=True
            )

    async def select_target(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        person_index: int,
        expected_revision: int,
    ) -> BodyRepairPlanSnapshot:
        self._require_write(scope)

        async with self._lock:
            record = self._records.get(plan_id)
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            self._check_scope(scope, record)

            plan = record.snapshot
            if plan.revision != expected_revision:
                raise BodyRepairConflict(
                    "Body Repair plan revision changed"
                )
            if plan.status not in {
                BodyRepairStatus.AWAITING_TARGET,
                BodyRepairStatus.READY,
            }:
                raise BodyRepairConflict(
                    "Body Repair plan is not "
                    "waiting for a target"
                )

            person = next(
                (
                    item
                    for item in plan.persons
                    if item.person_index
                    == person_index
                ),
                None,
            )
            if person is None:
                raise BodyRepairConflict(
                    "target person is not available"
                )

            record.snapshot = plan.model_copy(
                update={
                    "status":
                        BodyRepairStatus.ANALYZE_QUEUED,
                    "revision":
                        plan.revision + 1,
                    "selected_person_index":
                        person_index,
                    "observed_mask_asset_id":
                        person.mask_asset_id,
                    "observed_mask_content_url":
                        person.mask_content_url,
                    "inferred_mask_asset_id": None,
                    "inferred_mask_content_url": None,
                    "auto_mask_asset_id": None,
                    "auto_mask_content_url": None,
                    "final_mask_asset_id": None,
                    "final_mask_content_url": None,
                    "overlay_asset_id": None,
                    "overlay_content_url": None,
                    "warnings": (),
                    "error_code": None,
                    "error_message": None,
                }
            )

            record.analyze_model.clear()

            return record.snapshot.model_copy(
                deep=True
            )

    async def complete_analysis(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        inferred_mask_asset_id: str,
        auto_mask_asset_id: str,
        final_mask_asset_id: str | None,
        overlay_asset_id: str,
        analyze_model: Mapping[str, Any],
        warnings: tuple[str, ...],
    ) -> BodyRepairPlanSnapshot:
        self._require_worker(scope)

        if lease.stage != BodyRepairStage.ANALYZE:
            raise BodyRepairConflict(
                "wrong Body Repair lease stage"
            )

        for asset_id in (
            inferred_mask_asset_id,
            auto_mask_asset_id,
            overlay_asset_id,
        ):
            if not ASSET_ID_RE.fullmatch(asset_id):
                raise ValueError(
                    "Body Repair analysis asset id "
                    "is invalid"
                )

        if (
            final_mask_asset_id is not None
            and not ASSET_ID_RE.fullmatch(
                final_mask_asset_id
            )
        ):
            raise ValueError(
                "Body Repair final mask id is invalid"
            )

        async with self._lock:
            record = self._records.get(
                lease.plan_id
            )
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )

            self._require_live_lease(
                scope=scope,
                lease=lease,
                record=record,
            )

            if (
                record.snapshot
                .selected_person_index
                is None
                or record.snapshot
                .observed_mask_asset_id
                is None
            ):
                raise BodyRepairConflict(
                    "Body Repair target is missing"
                )

            record.analyze_model = dict(
                analyze_model
            )
            record.lease_owner = None
            record.lease_expires_at = None

            record.snapshot = (
                record.snapshot.model_copy(
                    update={
                        "status":
                            BodyRepairStatus.READY,
                        "revision":
                            record.snapshot.revision
                            + 1,
                        "inferred_mask_asset_id":
                            inferred_mask_asset_id,
                        "inferred_mask_content_url":
                            self._url(
                                inferred_mask_asset_id
                            ),
                        "auto_mask_asset_id":
                            auto_mask_asset_id,
                        "auto_mask_content_url":
                            self._url(
                                auto_mask_asset_id
                            ),
                        "final_mask_asset_id":
                            final_mask_asset_id,
                        "final_mask_content_url":
                            self._url(
                                final_mask_asset_id
                            ),
                        "overlay_asset_id":
                            overlay_asset_id,
                        "overlay_content_url":
                            self._url(
                                overlay_asset_id
                            ),
                        "warnings":
                            tuple(warnings),
                        "error_code": None,
                        "error_message": None,
                    }
                )
            )

            return record.snapshot.model_copy(
                deep=True
            )

    async def set_final_mask(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        mask_asset_id: str,
        expected_revision: int,
    ) -> BodyRepairPlanSnapshot:
        self._require_write(scope)

        if not ASSET_ID_RE.fullmatch(mask_asset_id):
            raise ValueError(
                "Body Repair mask asset id is invalid"
            )

        async with self._lock:
            record = self._records.get(plan_id)
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            self._check_scope(scope, record)

            plan = record.snapshot

            if (
                plan.status
                != BodyRepairStatus.READY
                or plan.revision
                != expected_revision
            ):
                raise BodyRepairConflict(
                    "Body Repair plan changed "
                    "before mask update"
                )

            record.snapshot = plan.model_copy(
                update={
                    "revision":
                        plan.revision + 1,
                    "final_mask_asset_id":
                        mask_asset_id,
                    "final_mask_content_url":
                        self._url(mask_asset_id),
                }
            )

            return record.snapshot.model_copy(
                deep=True
            )

    async def link_generation(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        run_id: str,
        expected_revision: int,
        generation: Mapping[str, Any],
    ) -> BodyRepairPlanSnapshot:
        self._require_write(scope)

        if not RUN_ID_RE.fullmatch(run_id):
            raise ValueError(
                "Body Repair run id is invalid"
            )

        async with self._lock:
            record = self._records.get(plan_id)
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            self._check_scope(scope, record)

            plan = record.snapshot

            if (
                plan.status
                != BodyRepairStatus.READY
                or plan.revision
                != expected_revision
                or plan.final_mask_asset_id
                is None
            ):
                raise BodyRepairConflict(
                    "Body Repair plan changed "
                    "before generation"
                )

            record.generation = dict(generation)
            record.snapshot = plan.model_copy(
                update={
                    "status":
                        BodyRepairStatus.GENERATING,
                    "revision":
                        plan.revision + 1,
                    "repair_run_id":
                        run_id,
                    "error_code": None,
                    "error_message": None,
                }
            )

            return record.snapshot.model_copy(
                deep=True
            )

    async def mark_completed(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        run_id: str,
        output_version_id: str,
    ) -> None:
        self._require_write(scope)

        if not RUN_ID_RE.fullmatch(run_id):
            raise ValueError(
                "Body Repair run id is invalid"
            )
        if not OUTPUT_VERSION_ID_RE.fullmatch(
            output_version_id
        ):
            raise ValueError(
                "Body Repair result output version "
                "id is invalid"
            )

        async with self._lock:
            record = self._records.get(plan_id)
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            self._check_scope(scope, record)

            plan = record.snapshot

            if (
                plan.status
                == BodyRepairStatus.COMPLETED
                and plan.repair_run_id == run_id
                and plan.result_output_version_id
                == output_version_id
            ):
                return

            if (
                plan.status
                != BodyRepairStatus.GENERATING
                or plan.repair_run_id != run_id
            ):
                raise BodyRepairConflict(
                    "Body Repair generation state changed"
                )

            record.snapshot = plan.model_copy(
                update={
                    "status":
                        BodyRepairStatus.COMPLETED,
                    "revision":
                        plan.revision + 1,
                    "result_output_version_id":
                        output_version_id,
                    "error_code": None,
                    "error_message": None,
                }
            )

    async def mark_generation_failed(
        self,
        scope: ScopeContext,
        *,
        plan_id: str,
        run_id: str,
        code: str,
        message: str,
    ) -> None:
        self._require_write(scope)

        if not RUN_ID_RE.fullmatch(run_id):
            raise ValueError(
                "Body Repair run id is invalid"
            )

        async with self._lock:
            record = self._records.get(plan_id)
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )
            self._check_scope(scope, record)

            plan = record.snapshot

            if (
                plan.status
                == BodyRepairStatus.FAILED
                and plan.repair_run_id == run_id
            ):
                return

            if (
                plan.status
                != BodyRepairStatus.GENERATING
                or plan.repair_run_id != run_id
            ):
                raise BodyRepairConflict(
                    "Body Repair generation state changed"
                )

            record.snapshot = plan.model_copy(
                update={
                    "status":
                        BodyRepairStatus.FAILED,
                    "revision":
                        plan.revision + 1,
                    "error_code":
                        str(code)[:80],
                    "error_message":
                        str(message)[:320],
                }
            )

    async def fail_claim(
        self,
        scope: ScopeContext,
        lease: BodyRepairLease,
        *,
        code: str,
        message: str,
    ) -> None:
        self._require_worker(scope)

        async with self._lock:
            record = self._records.get(
                lease.plan_id
            )
            if record is None:
                raise BodyRepairNotFound(
                    "Body Repair plan not found"
                )

            self._require_live_lease(
                scope=scope,
                lease=lease,
                record=record,
            )

            record.lease_owner = None
            record.lease_expires_at = None

            record.snapshot = (
                record.snapshot.model_copy(
                    update={
                        "status":
                            BodyRepairStatus.FAILED,
                        "revision":
                            record.snapshot.revision
                            + 1,
                        "error_code":
                            str(code)[:80],
                        "error_message":
                            str(message)[:320],
                    }
                )
            )


__all__ = [
    "ANIMA_INPAINT_PATCH_FILENAME",
    "ANIMA_INPAINT_PATCH_ID",
    "ANIMA_INPAINT_PATCH_SHA256",
    "ANIMA_STRUCTURE_PATCH_FILENAME",
    "ANIMA_STRUCTURE_PATCH_ID",
    "BodyRepairCapability",
    "BodyRepairCapabilityIssue",
    "BodyRepairCleanupPolicy",
    "BodyRepairConflict",
    "BodyRepairError",
    "BodyRepairGenerateSettings",
    "BodyRepairLease",
    "BodyRepairNotFound",
    "BodyRepairPerson",
    "BodyRepairPlanSnapshot",
    "BodyRepairRunLineage",
    "BodyRepairStage",
    "BodyRepairStatus",
    "BodyRepairStoreUnavailable",
    "InMemoryBodyRepairStore",
    "RepairSequenceSnapshot",
    "RepairSequenceStage",
    "RepairMaskPreset",
    "RepairMaskPresetCatalog",
    "SAM31_CHECKPOINT",
    "SAM31_CHECKPOINT_SHA256",
    "SAM3D_BF16_MODEL",
    "SAM3D_INT8_MODEL",
    "SAM3D_INT8_SHA256",
    "body_repair_cleanup_payload",
    "body_repair_run_key",
    "choose_person_by_mask_intersection",
    "inspect_body_repair_capability",
    "lineage_from_mapping",
    "load_repair_mask_presets",
    "repair_sequence_body_repair_key",
    "repair_sequence_composite_key",
    "repair_sequence_key",
    "stage_for_body_repair_status",
    "validate_focus_parent",
]
