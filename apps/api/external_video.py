"""CineGraphの固定I2VA操作を既存VideoPlan/Queueへ接続する。"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from generation_studio.domain import ScopeViolation
from generation_studio.video import _validate_selector_capability
from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from .external_image_contracts import AssetId, Checksum, ExternalImageOperation, ExternalTimeRange
from .external_images import resolve_external_operation


class VideoPin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    workflow_selector_id: str = Field(pattern=r"^wsl_[A-Za-z0-9_-]{8,160}$")
    workflow_version_id: str = Field(pattern=r"^wfv_[A-Za-z0-9_-]{8,160}$")
    render_profile_id: str = Field(pattern=r"^rpf_[A-Za-z0-9_-]{8,160}$")
    generation_model_id: str = Field(pattern=r"^gmd_[A-Za-z0-9_-]{8,160}$")
    adapter_id: str = Field(pattern=r"^wad_[A-Za-z0-9_-]{8,160}$")
    workflow_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    compiled_graph_hash: str = Field(pattern=r"^[a-f0-9]{64}$")


class VideoProjection(BaseModel):
    """77が所有する追跡・合成方針を投入と回収に固定する。"""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    schema_version: Literal["cinegraph-video-correction/1"]
    owner: Literal["cinegraph"]
    tracking: Literal["motion", "fixed"]
    boundary: bool
    transition: bool


class FeiHouReference(BaseModel):
    """CineGraphが所有する順序付き素材の不変pin。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    asset_id: AssetId
    checksum: Checksum
    media: Literal["image", "video", "audio"]
    role: Literal["character", "outfit", "background", "composition", "lighting", "storyboard",
                  "first_frame", "last_frame", "reference_image", "reference_video",
                  "reference_audio", "refmod"]

    @model_validator(mode="after")
    def compatible_role(self):
        if self.role == "refmod":
            raise ValueError("RefMod requires an approved model artifact, not an uploaded asset")
        expected = {"reference_video": "video", "reference_audio": "audio"}.get(self.role, "image")
        if self.media != expected:
            raise ValueError("reference role and media do not match")
        return self


class SavedRefModPin(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    refmod_id: str = Field(pattern=r"^h3mod_[a-f0-9]{32}$")
    revision: int = Field(strict=True, ge=1)
    sha256: Checksum
    source_checksum: Checksum


class FeiHouOperation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: Literal["v0.6-int8-convrot-v2", "v0.6-bf16"] = "v0.6-int8-convrot-v2"
    preset: Literal["cinematic-2-pass"] = "cinematic-2-pass"
    sampler: str = Field(default="euler", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    scheduler: str = Field(default="beta", min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    steps: int = Field(default=8, strict=True, ge=2, le=100)
    split_step: int = Field(default=4, strict=True, ge=1, le=99)
    latent_upscale: float = Field(default=2, ge=1, le=4, allow_inf_nan=False)
    references: tuple[FeiHouReference, ...] = Field(default=(), max_length=15)
    inline_refmod: bool = Field(default=False, strict=True)
    saved_refmod: SavedRefModPin | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        value = handler(self)
        if not self.inline_refmod:
            value.pop("inline_refmod", None)
        if self.saved_refmod is None:
            value.pop("saved_refmod", None)
        return value

    @model_validator(mode="after")
    def validate_controls(self):
        if self.saved_refmod is not None and (self.inline_refmod or self.references or self.model != "v0.6-int8-convrot-v2"):
            raise ValueError("saved RefMod requires INT8 without inline RefMod or references")
        if self.inline_refmod and (
            self.model != "v0.6-int8-convrot-v2" or len(self.references) != 1
            or self.references[0].media != "image"
            or self.references[0].role in {"first_frame", "last_frame"}
        ):
            raise ValueError("inline RefMod requires INT8 and exactly one reference image")
        if self.split_step >= self.steps:
            raise ValueError("split_step must be less than steps")
        if any(sum(ref.media == media for ref in self.references) > limit
               for media, limit in (("image", 9), ("video", 3), ("audio", 3))):
            raise ValueError("too many references for media type")
        if any(sum(ref.role == role for ref in self.references) > 1
               for role in ("first_frame", "last_frame")):
            raise ValueError("first and last frame must each be unique")
        if any(ref.role in {"first_frame", "last_frame"} for ref in self.references) and any(
            ref.role not in {"first_frame", "last_frame"} for ref in self.references
        ):
            raise ValueError("first/last frames cannot be combined with reference mode")
        if any(ref.media == "audio" for ref in self.references) and not any(
            ref.media in {"image", "video"} for ref in self.references
        ):
            raise ValueError("reference audio requires an image or video reference")
        return self


class VideoOperation(ExternalImageOperation):
    temporal: ExternalTimeRange
    width: int = Field(strict=True, ge=256, le=1536, multiple_of=64)
    height: int = Field(strict=True, ge=256, le=1536, multiple_of=64)
    seed: int = Field(strict=True, ge=0, le=2**63 - 1)
    projection: VideoProjection | None = None
    feihou: FeiHouOperation | None = None

    @model_serializer(mode="wrap")
    def serialize(self, handler):
        value = handler(self)
        if self.projection is None:
            value.pop("projection", None)
        if self.feihou is None:
            value.pop("feihou", None)
        return value

    @model_validator(mode="after")
    def supported(self):
        if self.batch_size != 1 or self.accept_metered_generation:
            raise ValueError("video supports one local candidate")
        if self.feihou is not None:
            if self.input_asset_ids or self.reference_frames or self.spatial is not None:
                raise ValueError("FeiHou references must use the typed references field")
            if self.projection is not None or self.temporal.start_frame != 0:
                raise ValueError("FeiHou creates a new shot; interval correction is unsupported")
            if self.temporal.fps_num != 24 or self.temporal.fps_den != 1:
                raise ValueError("H3 requires 24 fps")
            # 17k+5へ切り上げてもgraphの30秒以下を超えない最大値。
            if not 4 <= self.temporal.end_frame <= 719:
                raise ValueError("unsupported FeiHou duration")
            return self
        if len(self.reference_frames) != 1 or self.reference_frames[0].role != "source":
            raise ValueError("I2VA requires exactly one pinned source frame")
        if self.temporal.fps_num != 24 or self.temporal.fps_den != 1:
            raise ValueError("H3 requires 24 fps")
        frames = self.temporal.end_frame - self.temporal.start_frame
        if not 4 <= frames <= 240:
            raise ValueError("select 4..240 frames; a single frame requires image generation")
        if self.reference_frames[0].provenance.source_frame != self.temporal.start_frame:
            raise ValueError("the first frame must be the selected interval start")
        return self


class VideoRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    pin: VideoPin
    operation: VideoOperation
    prompt: str = Field(min_length=1, max_length=12000)
    idempotency_key: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{7,175}$")
    correlation_id: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,175}$")


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def create_external_video_router(state, scope_dependency):
    router = APIRouter(prefix="/api/v1/external/video-generations")

    def grant_for(request):
        grant = getattr(request.state, "companion_grant", None)
        if grant is None or grant.contract_version != "cinegraph-workbench-session/3":
            raise HTTPException(403, "video requires a scoped companion v3 connection")
        return grant

    async def prepare(request, payload, app_state, scope):
        grant = grant_for(request)
        pin = payload.pin.model_dump(mode="json")
        if grant.video_pins.get(payload.pin.workflow_selector_id) != pin:
            raise ScopeViolation("video workflow/model is outside the connection")
        service = app_state.video_store
        selector = await service.workflow_registry.resolve_video_selector(
            scope,
            payload.pin.workflow_selector_id,
            workflow_version_id=payload.pin.workflow_version_id,
            model_id=payload.pin.generation_model_id,
            adapter_id=payload.pin.adapter_id,
        )
        if (
            selector.render_profile_id != payload.pin.render_profile_id
            or any(
                selector.evidence.get(key) != pin[key]
                for key in ("workflow_hash", "compiled_graph_hash")
            )
            or (payload.operation.feihou is None and selector.evidence.get("h3_mode") != "I2VA")
            or (payload.operation.feihou is not None and (
                selector.evidence.get("feihou") is not True
                or selector.evidence.get("feihou_model") != payload.operation.feihou.model
            ))
        ):
            raise HTTPException(409, "pinned video workflow is unavailable or changed")
        operation = payload.operation
        # 画像経路と同じCAS/checksum/領域検証。時間区間は動画契約が別に検証する。
        bindings = []
        if operation.feihou is None:
            await resolve_external_operation(
                ExternalImageOperation.model_validate(
                    operation.model_dump(exclude={"temporal", "projection", "feihou"})
                ),
                scope=scope, run_store=app_state.run_store,
                storage=app_state.storage, prompt=payload.prompt,
            )
            frame = operation.reference_frames[0]
            bindings.append({"source_type": "asset", "source_id": frame.input_asset_id,
                "source_checksum": frame.provenance.checksum, "media_type": "image",
                "role": "first_frame", "label": "<Picture 1>"})
        else:
            counts = {"image": 0, "video": 0, "audio": 0}
            names = {"image": "Picture", "video": "Video", "audio": "Audio"}
            if operation.feihou.saved_refmod is not None:
                from generation_studio.h3_production import ProductionError
                if service.saved_refmod_service is None:
                    raise HTTPException(409, "shared RefMod unavailable")
                try:
                    await service.saved_refmod_service.shared_video_refmod(
                        scope, operation.feihou.saved_refmod.model_dump(mode="json"), grant.connection_id
                    )
                except ProductionError:
                    raise HTTPException(409, "shared RefMod unavailable") from None
            for ref in operation.feihou.references:
                counts[ref.media] += 1
                role = ref.role if ref.role in {"first_frame", "last_frame"} else (
                    {"image": "reference_picture", "video": "reference_video",
                     "audio": "reference_audio"}[ref.media] + f"_{counts[ref.media]}"
                )
                bindings.append({"source_type": "asset", "source_id": ref.asset_id,
                    "source_checksum": ref.checksum, "media_type": ref.media, "role": role,
                    "label": f"<{names[ref.media]} {counts[ref.media]}>"})
            # preflightもenqueueと同じscope、checksum、MIME境界を通す。
            await service._validate_asset_bindings(scope, bindings)
        frames = operation.temporal.end_frame - operation.temporal.start_frame
        # H3の17k+5 latent長。回収後77が要求区間へ正確にtrimする。
        generated_frames = ((max(0, frames - 5) + 16) // 17) * 17 + 5
        settings = {
            "duration_ms": round(generated_frames * 1000 / 24),
            "fps": 24,
            "width": operation.width,
            "height": operation.height,
            "codec": "h264",
            "audio": {
                "enabled": True,
                "codec": "aac",
            },
            "poster": {"enabled": True, "mode": "first_frame"},
        }
        selection = selector.as_selection().model_dump(mode="json")
        if operation.feihou is not None and operation.feihou.saved_refmod is not None:
            selection["saved_refmod"] = operation.feihou.saved_refmod.model_dump(mode="json")
        parameters = {
            "seed": operation.seed, "width": operation.width,
            "height": operation.height, "denoise": 1.0,
        }
        if operation.feihou is not None:
            controls = operation.feihou
            parameters = {"seed": operation.seed, "width": operation.width,
                "height": operation.height, "steps": controls.steps,
                "split_step": controls.split_step, "sampler": controls.sampler,
                "scheduler": controls.scheduler, "upscale_by": controls.latent_upscale}
            if controls.inline_refmod:
                parameters["inline_refmod"] = True
        selection["named_parameters"] = [
            {"name": key, "value": value}
            for key, value in parameters.items()
        ]
        body = {
            "mode": "manual",
            "prompt": payload.prompt,
            "workflow_selection": selection,
            "asset_bindings": bindings,
            "media_settings": settings,
            "external_submission": {
                "pin": pin,
                "operation": operation.model_dump(mode="json"),
                "request_digest": digest(payload.model_dump(mode="json")),
                "connection_id": grant.connection_id,
                "correlation_id": payload.correlation_id,
            },
        }
        if operation.feihou is not None:
            # 77は保持するpin/operation/promptから独立して再計算できる。
            body["external_submission"]["recipe_digest"] = digest({
                "pin": pin, "operation": operation.model_dump(mode="json"), "prompt": payload.prompt,
            })
        _validate_selector_capability(selector, body)
        if operation.feihou is not None:
            await service._validate_selection_controls(selector, selection)
        return body, generated_frames

    async def receipt(request, job_id, app_state, scope):
        grant = grant_for(request)
        service = app_state.video_store
        job = await service.get_job(scope, job_id)
        run = await app_state.run_store.get_run(scope, job.run_id)
        external = (run.request_json or {}).get("external_video_submission")
        if (
            run.principal_id != grant.principal_id
            or not isinstance(external, dict)
            or external.get("connection_id") != grant.connection_id
        ):
            raise ScopeViolation("video Run is outside the connection")
        return {
            "video_job_id": job.video_job_id,
            "run_id": run.run_id,
            "status": str(getattr(run.status, "value", run.status)),
            "progress": float(getattr(run, "progress", job.progress)),
            "cancel_requested": bool(run.cancel_requested),
            "error_code": getattr(run, "error_code", None)
            or getattr(run, "quarantine_reason", None),
            "output_asset_ids": list(job.output_asset_ids),
            "candidates": [item.model_dump(mode="json") for item in job.outputs],
            **external,
        }

    @router.post("/preflight")
    async def preflight(
        request: Request,
        payload: VideoRequest,
        app_state=Depends(state),  # noqa: B008
        scope=Depends(scope_dependency),  # noqa: B008
    ):
        body, frames = await prepare(request, payload, app_state, scope)
        return {
            "supported": True,
            "max_candidates": 1,
            "generated_frames": frames,
            "media_settings": body["media_settings"],
            **body["external_submission"],
        }

    @router.post("", status_code=202)
    async def submit(
        request: Request,
        payload: VideoRequest,
        app_state=Depends(state),  # noqa: B008
        scope=Depends(scope_dependency),  # noqa: B008
    ):
        body, _ = await prepare(request, payload, app_state, scope)
        service = app_state.video_store
        key = (
            "external-video:"
            + digest(
                {"key": payload.idempotency_key, "connection": grant_for(request).connection_id}
            )[:40]
        )
        plan = await service.create_plan(scope, body, idempotency_key=key + ":plan")
        preview = await service.preview_plan(
            scope,
            plan.video_plan_id,
            expected_plan_checksum=plan.plan_checksum,
            idempotency_key=key + ":preview",
        )
        application = await service.apply_preview(
            scope,
            preview.video_preview_id,
            expected_preview_checksum=preview.preview_checksum,
            idempotency_key=key + ":apply",
        )
        job = await service.run_application(
            scope,
            application.video_application_id,
            proposal_checksum=application.proposal_checksum,
            idempotency_key=key + ":run",
        )
        return await receipt(request, job.video_job_id, app_state, scope)

    @router.get("/{job_id}")
    async def observe(
        request: Request,
        job_id: str,
        app_state=Depends(state),  # noqa: B008
        scope=Depends(scope_dependency),  # noqa: B008
    ):
        return await receipt(request, job_id, app_state, scope)

    @router.post("/{job_id}/cancel")
    async def cancel(
        request: Request,
        job_id: str,
        payload: dict,
        app_state=Depends(state),  # noqa: B008
        scope=Depends(scope_dependency),  # noqa: B008
    ):
        if payload:
            raise HTTPException(422, "cancellation accepts an empty body")
        value = await receipt(request, job_id, app_state, scope)
        await app_state.run_store.cancel(scope, value["run_id"])
        return await receipt(request, job_id, app_state, scope)

    return router
