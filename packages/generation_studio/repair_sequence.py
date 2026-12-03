"""Contracts shared by the Focus Inpaint → Body Repair continuation.

The sequence deliberately has no queue or persistence of its own.  Focus
generation and compositing remain ordinary image Runs, while the final stage
is the existing Body Repair plan.  These helpers only provide stable
idempotency keys and a public projection that the API and browser can use to
resume a continuation after a reload.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Literal

from PIL import Image, ImageChops
from pydantic import BaseModel, ConfigDict, Field, field_validator

_IDEMPOTENCY_KEY_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$"
)
_OUTPUT_VERSION_ID_RE = re.compile(
    r"^outv_[A-Za-z0-9_-]{8,160}$"
)
_OUTPUT_ID_RE = re.compile(
    r"^out_[A-Za-z0-9_-]{8,160}$"
)
_ASSET_ID_RE = re.compile(
    r"^ast_[A-Za-z0-9_-]{8,160}$"
)
_RUN_ID_RE = re.compile(
    r"^run_[A-Za-z0-9_-]{8,160}$"
)
_CHECKSUM_RE = re.compile(r"^[0-9a-f]{64}$")
_PRESET_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_REPAIR_MASK_PRESET_SCHEMA = "repair-mask-presets/v1"
_REPAIR_MASK_PRESET_MAX_BYTES = 256 * 1024
_REPAIR_MASK_PRESET_MAX_ITEMS = 64


class RepairSequenceStage(StrEnum):
    """Public continuation stage, derived from existing durable records."""

    FOCUS_PREPARE = "focus_prepare"
    FOCUS_GENERATION = "focus_generation"
    FOCUS_COMPOSITE = "focus_composite"
    BODY_REPAIR = "body_repair"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class RepairMaskPreset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    label: str = Field(min_length=1, max_length=120)
    phrase: str = Field(min_length=1, max_length=512)


class RepairMaskPresetCatalog(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
    )

    schema_name: Literal["repair-mask-presets/v1"] | None = Field(
        default=None,
        alias="schema",
    )
    available: bool
    reason: Literal[
        "ok",
        "missing",
        "invalid_json",
        "unknown_schema",
        "invalid_content",
    ]
    presets: tuple[RepairMaskPreset, ...] = ()


def load_repair_mask_presets(
    path: str | Path | None = None,
) -> RepairMaskPresetCatalog:
    """Read the bounded, server-owned mask phrase catalog.

    The data file is optional at runtime.  Failure is returned as a safe
    empty catalog so the UI can show a visible unavailable state without
    copying raw file content or paths into an API error.
    """

    source = Path(path) if path is not None else Path(__file__).resolve().parent / "data" / "repair_mask_presets.json"
    try:
        if source.stat().st_size > _REPAIR_MASK_PRESET_MAX_BYTES:
            return RepairMaskPresetCatalog(available=False, reason="invalid_content")
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return RepairMaskPresetCatalog(available=False, reason="missing")
    except (OSError, UnicodeError, json.JSONDecodeError):
        return RepairMaskPresetCatalog(available=False, reason="invalid_json")

    if not isinstance(payload, Mapping) or payload.get("schema") != _REPAIR_MASK_PRESET_SCHEMA:
        return RepairMaskPresetCatalog(available=False, reason="unknown_schema")
    raw_presets = payload.get("presets")
    if not isinstance(raw_presets, list) or len(raw_presets) > _REPAIR_MASK_PRESET_MAX_ITEMS:
        return RepairMaskPresetCatalog(available=False, reason="invalid_content")
    try:
        presets = tuple(RepairMaskPreset.model_validate(item) for item in raw_presets)
    except (TypeError, ValueError):
        return RepairMaskPresetCatalog(available=False, reason="invalid_content")
    if len({item.id for item in presets}) != len(presets):
        return RepairMaskPresetCatalog(available=False, reason="invalid_content")
    return RepairMaskPresetCatalog(
        schema="repair-mask-presets/v1",
        available=True,
        reason="ok",
        presets=presets,
    )


class RepairSequenceSnapshot(BaseModel):
    """Safe, flat projection used by the sequence API and browser.

    All media references are opaque IDs/checksums.  The source fields always
    refer to the original immutable OutputVersion; ``focus_output_version_id``
    is the derived version that becomes the Body Repair source.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal["1.0"] = "1.0"
    status: RepairSequenceStage

    source_output_version_id: str
    source_output_id: str
    source_asset_id: str
    source_checksum: str
    mask_asset_id: str
    mask_checksum: str

    focus_run_id: str | None = None
    focus_composite_run_id: str | None = None
    focus_output_version_id: str | None = None

    body_repair_plan_id: str | None = None
    body_repair_status: str | None = None
    body_repair_run_id: str | None = None
    result_output_version_id: str | None = None

    error_code: str | None = None
    error_message: str | None = None

    @field_validator("source_output_version_id", "focus_output_version_id")
    @classmethod
    def output_version_id_safe(cls, value: str | None) -> str | None:
        if value is not None and not _OUTPUT_VERSION_ID_RE.fullmatch(value):
            raise ValueError("repair sequence output version id is invalid")
        return value

    @field_validator("source_output_id")
    @classmethod
    def output_id_safe(cls, value: str) -> str:
        if not _OUTPUT_ID_RE.fullmatch(value):
            raise ValueError("repair sequence output id is invalid")
        return value

    @field_validator("source_asset_id", "mask_asset_id")
    @classmethod
    def asset_id_safe(cls, value: str) -> str:
        if not _ASSET_ID_RE.fullmatch(value):
            raise ValueError("repair sequence asset id is invalid")
        return value

    @field_validator("source_checksum", "mask_checksum")
    @classmethod
    def checksum_safe(cls, value: str) -> str:
        if not _CHECKSUM_RE.fullmatch(value):
            raise ValueError("repair sequence checksum is invalid")
        return value

    @field_validator("focus_run_id", "focus_composite_run_id", "body_repair_run_id")
    @classmethod
    def run_id_safe(cls, value: str | None) -> str | None:
        if value is not None and not _RUN_ID_RE.fullmatch(value):
            raise ValueError("repair sequence run id is invalid")
        return value

    @field_validator("body_repair_plan_id")
    @classmethod
    def plan_id_safe(cls, value: str | None) -> str | None:
        if value is not None and not re.fullmatch(
            r"^brp_[A-Za-z0-9_-]{8,160}$", value
        ):
            raise ValueError("repair sequence Body Repair plan id is invalid")
        return value


def _validate_idempotency_key(value: str) -> str:
    if not isinstance(value, str) or not _IDEMPOTENCY_KEY_RE.fullmatch(value):
        raise ValueError("repair sequence idempotency key is invalid")
    return value


def repair_sequence_key(
    idempotency_key: str,
    phase: Literal["focus", "composite", "body-repair"],
) -> str:
    """Return a bounded, deterministic key for an existing Run/plan store."""

    value = _validate_idempotency_key(idempotency_key)
    digest = hashlib.sha256(
        f"repair-sequence:{phase}:{value}".encode()
    ).hexdigest()
    return f"repair-sequence-{phase}-{digest}"


def repair_sequence_body_repair_key(idempotency_key: str) -> str:
    """Stable Body Repair idempotency key used by sequence continuation."""

    return repair_sequence_key(idempotency_key, "body-repair")


def repair_sequence_composite_key(idempotency_key: str) -> str:
    """Stable Image Tools idempotency key for one focus composite."""

    return repair_sequence_key(idempotency_key, "composite")


def stage_for_body_repair_status(
    status: str,
    *,
    result_output_version_id: str | None = None,
    error_code: str | None = None,
) -> RepairSequenceStage:
    """Map the existing Body Repair lifecycle to the sequence projection."""

    if status == "completed" and result_output_version_id:
        return RepairSequenceStage.COMPLETED
    if status == "failed" and error_code == "cancelled":
        return RepairSequenceStage.CANCELLED
    if status == "failed":
        return RepairSequenceStage.FAILED
    return RepairSequenceStage.BODY_REPAIR


def validate_focus_parent(
    *,
    source: dict[str, str],
    parent: dict[str, str] | None,
) -> None:
    """Require a focus composite to retain the exact selected source lineage."""

    if parent is None:
        raise ValueError("focus composite output has no source lineage")
    if any(
        parent.get(key) != source.get(key)
        for key in ("output_version_id", "output_id", "asset_id", "checksum")
    ):
        raise ValueError("focus composite output is not derived from the selected source")


def choose_person_by_mask_intersection(
    source_mask_png: bytes,
    candidate_masks: Mapping[int, bytes],
    *,
    min_overlap_ratio: float = 0.05,
    tie_margin: float = 0.05,
) -> int:
    """Choose a detected person only when a manual mask identifies one.

    The score is the fraction of selected source-mask pixels covered by each
    detected person mask.  A missing overlap or a near tie is deliberately
    surfaced as a manual-selection error so an automatic continuation cannot
    repair the wrong person.
    """

    if not candidate_masks:
        raise ValueError("repair_target_not_found")
    if not 0.0 < min_overlap_ratio <= 1.0:
        raise ValueError("repair target overlap threshold is invalid")
    if not 0.0 <= tie_margin < 1.0:
        raise ValueError("repair target tie threshold is invalid")

    def binary(data: bytes) -> Image.Image:
        try:
            with Image.open(io.BytesIO(data)) as image:
                return image.convert("L").point(
                    lambda value: 255 if value >= 128 else 0,
                    mode="L",
                )
        except (OSError, ValueError) as exc:
            raise ValueError("repair_target_mask_invalid") from exc

    source = binary(source_mask_png)
    source_area = sum(1 for value in source.tobytes() if value)
    if source_area <= 0:
        raise ValueError("repair_target_mask_empty")

    scores: list[tuple[int, float]] = []
    for person_index, candidate_png in sorted(candidate_masks.items()):
        candidate = binary(candidate_png)
        if candidate.size != source.size:
            raise ValueError("repair_target_mask_dimensions")
        overlap = ImageChops.multiply(source, candidate)
        overlap_area = sum(1 for value in overlap.tobytes() if value)
        scores.append((person_index, overlap_area / source_area))

    scores.sort(key=lambda item: (-item[1], item[0]))
    best_index, best_score = scores[0]
    if best_score < min_overlap_ratio:
        raise ValueError("repair_target_not_found")
    if len(scores) > 1 and best_score - scores[1][1] <= tie_margin:
        raise ValueError("repair_target_ambiguous")
    return best_index


__all__ = [
    "RepairMaskPreset",
    "RepairMaskPresetCatalog",
    "RepairSequenceSnapshot",
    "RepairSequenceStage",
    "choose_person_by_mask_intersection",
    "load_repair_mask_presets",
    "repair_sequence_body_repair_key",
    "repair_sequence_composite_key",
    "repair_sequence_key",
    "stage_for_body_repair_status",
    "validate_focus_parent",
]
