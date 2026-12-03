"""外部制作アプリの入力pin。provider設定・URL・pathを受け付けない。"""

from __future__ import annotations

from typing import Annotated, Literal

from generation_studio.image_semantics import IMAGE_MAX_TOTAL_INPUT_ASSETS
from generation_studio.security import reject_secret_or_path
from pydantic import BaseModel, ConfigDict, Field, model_validator

AssetId = Annotated[str, Field(pattern=r"^ast_[A-Za-z0-9_-]{8,160}$")]
Checksum = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Identity = Annotated[
    str, Field(min_length=1, max_length=176, pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,175}$")
]


class ExternalFrameProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    project_id: Identity
    asset_version_id: Identity
    checksum: Checksum
    source_frame: int = Field(strict=True, ge=0)
    fps_num: int = Field(strict=True, ge=1, le=240_000)
    fps_den: int = Field(strict=True, ge=1, le=100_000)


class ExternalReferenceFrame(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    input_asset_id: AssetId
    provenance: ExternalFrameProvenance
    role: Literal["source", "reference"] = "source"


class ExternalBoundingBox(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["bbox"]
    reference_input_asset_id: AssetId
    coordinate_space: Literal["source_pixels"]
    x: int = Field(strict=True, ge=0)
    y: int = Field(strict=True, ge=0)
    width: int = Field(strict=True, ge=1)
    height: int = Field(strict=True, ge=1)


class ExternalMask(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["mask"]
    reference_input_asset_id: AssetId
    mask_input_asset_id: AssetId
    # source/frame pinはreference_frames、mask pinはここで保持する。
    mask_checksum: Checksum
    coordinate_space: Literal["source_pixels"]


class ExternalTimeRange(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["range"]
    start_frame: int = Field(strict=True, ge=0)
    end_frame: int = Field(strict=True, ge=0)
    fps_num: int = Field(strict=True, ge=1, le=240_000)
    fps_den: int = Field(strict=True, ge=1, le=100_000)

    @model_validator(mode="after")
    def ordered(self):
        if self.end_frame < self.start_frame:
            raise ValueError("temporal end_frame must be at least start_frame")
        return self


class ExternalImageOperation(BaseModel):
    """Presetの実行モデルを保持し、指定した制御だけ上書きする。"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_asset_ids: tuple[AssetId, ...] = Field(
        default=(), max_length=IMAGE_MAX_TOTAL_INPUT_ASSETS
    )
    reference_frames: tuple[ExternalReferenceFrame, ...] = Field(
        default=(), max_length=IMAGE_MAX_TOTAL_INPUT_ASSETS
    )
    width: int | None = Field(default=None, strict=True, ge=64, le=2048, multiple_of=64)
    height: int | None = Field(default=None, strict=True, ge=64, le=2048, multiple_of=64)
    seed: int | None = Field(default=None, strict=True, ge=0, le=2**63 - 1)
    batch_size: int = Field(default=1, strict=True, ge=1, le=4)
    accept_metered_generation: bool = Field(default=False, strict=True)
    spatial: Annotated[ExternalBoundingBox | ExternalMask, Field(discriminator="kind")] | None = (
        None
    )
    temporal: ExternalTimeRange | None = None

    @model_validator(mode="after")
    def complete_pins(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be supplied together")
        if len(set(self.input_asset_ids)) != len(self.input_asset_ids):
            raise ValueError("input_asset_ids must be unique")
        refs = [item.input_asset_id for item in self.reference_frames]
        if len(set(refs)) != len(refs) or set(refs) != set(self.input_asset_ids):
            raise ValueError("each input asset requires exactly one immutable reference frame pin")
        if self.spatial is not None and self.spatial.reference_input_asset_id not in refs:
            raise ValueError("spatial source must have an immutable reference frame pin")
        if isinstance(self.spatial, ExternalMask) and self.spatial.mask_input_asset_id in refs:
            raise ValueError("mask must be distinct from reference frames")
        if self.temporal is not None:
            for ref in self.reference_frames:
                provenance = ref.provenance
                if (
                    provenance.fps_num * self.temporal.fps_den
                    != self.temporal.fps_num * provenance.fps_den
                ):
                    raise ValueError("temporal FPS must match reference frames")
                if (
                    not self.temporal.start_frame
                    <= provenance.source_frame
                    <= self.temporal.end_frame
                ):
                    raise ValueError("reference frame must be within the temporal range")
        reject_secret_or_path(
            self.model_dump(mode="json", exclude_none=True), "external_image_operation"
        )
        return self


class ExternalImageCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    asset_id: AssetId
    checksum: Checksum
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    ordinal: int = Field(ge=0)
    actual_seed: int | None = Field(default=None, strict=True, ge=0, le=2**63 - 1)
    seed_provenance: Literal["provider_reported", "unreported"] = "unreported"
    seed_evidence: Literal["comfy_output_png_graph"] | None = None
