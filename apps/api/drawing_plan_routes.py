"""作画計画 (drawing_plan.v1) の保存・版管理ルート。

既存 ``create_sequence_router`` と同じ scoped service / require_write に
接続する。計画の編集・保存だけを行い、画像生成や作品の正式設定変更は
行わない。通常 Storyboard の経路は従来どおり使える。
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from generation_studio.drawing_plan import DrawingPlanError, DrawingPlanService
from generation_studio.sequence import SequenceConflict, SequenceError, SequenceNotFound
from pydantic import BaseModel, ConfigDict, Field


class DrawingPlanSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence_revision: int = Field(ge=1)
    plan: dict[str, Any]


class DrawingPlanValidateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: dict[str, Any]


class DrawingPlanSourceSnapshotSaveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence_revision: int = Field(ge=1)
    source_document: dict[str, Any]


def create_drawing_plan_router(
    service: Any | None = None,
    *,
    service_dependency: Callable[..., Any] | None = None,
    auth_dependency: Callable[..., Any] | None = None,
    write_guard: Callable[[Any], Any] | None = None,
    prefix: str = "/api/v1",
) -> APIRouter:
    """作画計画ルーターを構築する。

    ``service`` / ``service_dependency`` / ``auth_dependency`` /
    ``write_guard`` は ``create_sequence_router`` と同じ意味で使う。
    """

    router = APIRouter(prefix=prefix, tags=["drawing-plan"])

    async def _maybe(value: Any) -> Any:
        return await value if inspect.isawaitable(value) else value

    async def require_auth(request: Request) -> Any:
        if auth_dependency is None:
            return None
        try:
            value = auth_dependency(request)
        except TypeError:
            value = auth_dependency()
        return await _maybe(value)

    async def resolve_service(request: Request) -> Any:
        auth_value = await require_auth(request)
        candidate = service_dependency() if service_dependency is not None else service
        if candidate is None:
            raise HTTPException(status_code=503, detail="Sequence persistence is not configured")
        scope = getattr(auth_value, "scope", auth_value)
        binder = getattr(candidate, "for_scope", None) or getattr(candidate, "with_scope", None)
        if callable(binder) and scope is not None:
            candidate = binder(scope)
        return await _maybe(candidate)

    async def require_write(current_service: Any) -> Any:
        if write_guard is not None:
            result = write_guard(current_service)
            await _maybe(result)
        return current_service

    def drawing_plans(current_service: Any) -> DrawingPlanService:
        return DrawingPlanService(current_service)

    @router.get("/sequences/{sequence_id}/drawing-plan", response_model=None)
    async def get_drawing_plan(
        sequence_id: str, current_service: Any = Depends(resolve_service)
    ) -> Any:
        try:
            result = await drawing_plans(current_service).get_drawing_plan(sequence_id)
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if result is None:
            # 認証・Sequence の存在確認後の正常な空状態は、共通 404 handler で
            # 匿名化させない。未登録・閲覧不可の 404 と区別し、初回計画を作れる。
            return JSONResponse(
                status_code=404,
                content={"detail": "Drawing plan is not saved for this sequence"},
            )
        return result

    @router.put("/sequences/{sequence_id}/drawing-plan", response_model=None)
    async def save_drawing_plan(
        sequence_id: str,
        payload: DrawingPlanSaveRequest,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        await require_write(current_service)
        try:
            return await drawing_plans(current_service).save_drawing_plan(
                sequence_id, payload.plan, sequence_revision=payload.sequence_revision
            )
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            code = str(getattr(exc, "code", "") or "sequence_revision_conflict")
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": code, "message": str(exc)},
            ) from exc
        except DrawingPlanError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "drawing_plan_invalid",
                    "message": str(exc),
                    "errors": exc.errors,
                    "needs_confirmation": exc.needs_confirmation,
                },
            ) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.post("/sequences/{sequence_id}/drawing-plan/validate", response_model=None)
    async def validate_drawing_plan(
        sequence_id: str,
        payload: DrawingPlanValidateRequest,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        # 読取操作。計画のみ検証し、Sequence へ書き込まない。
        return await drawing_plans(current_service).validate(payload.plan)

    @router.put("/sequences/{sequence_id}/drawing-plan/source-snapshot", response_model=None)
    async def save_source_snapshot(
        sequence_id: str,
        payload: DrawingPlanSourceSnapshotSaveRequest,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        # 計画がまだ無い段階でも、入力原稿 snapshot を版・SHA付きで保存する。
        await require_write(current_service)
        try:
            return await drawing_plans(current_service).save_source_snapshot(
                sequence_id,
                payload.source_document,
                sequence_revision=payload.sequence_revision,
            )
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceConflict as exc:
            code = str(getattr(exc, "code", "") or "sequence_revision_conflict")
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": code, "message": str(exc)},
            ) from exc
        except DrawingPlanError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "drawing_plan_source_invalid",
                    "message": str(exc),
                    "errors": exc.errors,
                    "needs_confirmation": exc.needs_confirmation,
                },
            ) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @router.get("/sequences/{sequence_id}/drawing-plan/source-snapshot", response_model=None)
    async def get_source_snapshot(
        sequence_id: str,
        snapshot_sha256: str | None = None,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        try:
            result = await drawing_plans(current_service).get_source_snapshot(
                sequence_id, snapshot_sha256=snapshot_sha256
            )
        except SequenceNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except SequenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if result is None:
            raise HTTPException(
                status_code=404, detail="Source snapshot is not saved for this sequence"
            )
        return result

    return router
