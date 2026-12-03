"""保存済み作画計画 (drawing_plan.v1) の指定ページを実行するルート。

``create_drawing_plan_router`` と同じ scoped service / require_write に
接続する。計画の編集・保存は行わず、保存済み計画の指定ページを既存の
画像 Provider 選択・事前検査・Run 境界へ渡すだけにする。

- ``POST /sequences/{sequence_id}/drawing-plan/prepare`` は読取操作。
  Run を作らず、描画・事前検査・操作キー・pin だけを返す。
- ``POST /sequences/{sequence_id}/drawing-plan/execute`` は書込操作。
  既存 Run 境界へキューし、受領（run_id・状態・出力版）を返す。

main.py への登録はレビュー後に行う。利用例::

    from apps.api.drawing_plan_execution_routes import (
        create_drawing_plan_execution_router,
    )

    app.include_router(
        create_drawing_plan_execution_router(
            app.state.studio.sequence_store,
            auth_dependency=auth_context_dependency,
        )
    )

``run_queue_hook`` / ``run_lookup`` を渡さない場合、サービスが持つ
``async_run_queue_hook`` / ``run_queue_hook`` /
``async_run_reconcile_hook`` を使う。scoped facade
（PostgresSequenceService）では async hook は内部の ``._service`` が
持つため、facade 本体と ``._service`` の両方から探す。画像モデルの
選択は同期 resolver を優先し、無い場合は live catalog 用の非同期
resolver（``selection_resolver_async`` / ``async_selection_resolver``）
を DrawingPlanExecutionService へ渡す。``prepare`` には既存の
``build_sequence_run_enricher(_prepare_sequence_semantic)`` の結果を渡す。
明示注入が無い場合は、現在の scoped service（正式
PostgresSequenceService）が for_scope 後に持つ ``run_request_enricher``
を使い、同じ service の ``_scope``（現在の認証 scope）を事前検査へ渡す。
明示注入がある場合はそちらを優先する。
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from generation_studio.drawing_plan import DrawingPlanError, DrawingPlanService
from generation_studio.drawing_plan_execution import (
    DrawingPlanExecutionError,
    DrawingPlanExecutionService,
)
from generation_studio.scenario import ModelUnavailableError
from generation_studio.sequence import SequenceConflict, SequenceError, SequenceNotFound
from pydantic import BaseModel, ConfigDict, Field


class DrawingPlanPrepareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence_revision: int = Field(ge=1)
    page_ids: list[str] | None = None
    image_model_selection_id: str | None = None
    confirm: bool = False
    accept_metered_generation: bool = False
    seed: int | None = None


class DrawingPlanExecuteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sequence_revision: int = Field(ge=1)
    page_ids: list[str] | None = None
    image_model_selection_id: str | None = None
    confirm: bool = False
    regenerate: bool = False
    operation_idempotency_key: str | None = None
    accept_metered_generation: bool = False
    seed: int | None = None


def create_drawing_plan_execution_router(
    service: Any | None = None,
    *,
    service_dependency: Callable[..., Any] | None = None,
    auth_dependency: Callable[..., Any] | None = None,
    write_guard: Callable[[Any], Any] | None = None,
    run_queue_hook: Callable[..., Any] | None = None,
    run_lookup: Callable[[str], Any] | None = None,
    prepare: Callable[..., Any] | None = None,
    scope: Any = None,
    prefix: str = "/api/v1",
) -> APIRouter:
    """作画計画の実行ルーターを構築する。

    ``service`` / ``service_dependency`` / ``auth_dependency`` /
    ``write_guard`` は ``create_sequence_router`` と同じ意味で使う。
    """

    router = APIRouter(prefix=prefix, tags=["drawing-plan-execution"])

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
        scope_value = getattr(auth_value, "scope", auth_value)
        binder = getattr(candidate, "for_scope", None) or getattr(candidate, "with_scope", None)
        if callable(binder) and scope_value is not None:
            candidate = binder(scope_value)
        return await _maybe(candidate)

    async def require_write(current_service: Any) -> Any:
        if write_guard is not None:
            result = write_guard(current_service)
            await _maybe(result)
        return current_service

    def execution_service(current_service: Any) -> DrawingPlanExecutionService:
        def find_callable(*names: str) -> Any:
            for candidate in (current_service, getattr(current_service, "_service", None)):
                if candidate is None:
                    continue
                for name in names:
                    value = getattr(candidate, name, None)
                    if callable(value):
                        return value
            return None

        def find_scoped_scope() -> Any:
            # 正式な scoped service は for_scope 後に現在の認証 scope を
            # _scope に持つ。router 生成時の固定引数（通常 None）ではなく、
            # リクエストごとの scoped service から読む。
            for candidate in (current_service, getattr(current_service, "_service", None)):
                if candidate is None:
                    continue
                value = getattr(candidate, "_scope", None)
                if value is not None:
                    return value
            return None

        queue_hook = run_queue_hook or find_callable("async_run_queue_hook", "run_queue_hook")
        lookup = run_lookup or find_callable("async_run_reconcile_hook", "run_reconcile_hook")
        # 明示注入が無い場合は、現在の scoped service の run_request_enricher
        # を事前検査（prepare）として使い、現在の認証 scope を渡す。通常の
        # Sequence queue も同じ enricher を同じ scope で使うため、prepare 時
        # 点にも正式な事前検査が入る。明示注入がある場合はそちらを優先する。
        scoped_prepare = prepare if prepare is not None else find_callable("run_request_enricher")
        scoped_scope = scope if scope is not None else find_scoped_scope()
        return DrawingPlanExecutionService(
            DrawingPlanService(current_service),
            selection_resolver=getattr(current_service, "selection_resolver", None),
            selection_resolver_async=find_callable(
                "selection_resolver_async", "async_selection_resolver"
            ),
            run_queue_hook=queue_hook,
            run_lookup=lookup,
            prepare=scoped_prepare,
            scope=scoped_scope,
        )

    def _http_error(exc: Exception) -> HTTPException:
        if isinstance(exc, SequenceNotFound):
            return HTTPException(status_code=404, detail=str(exc))
        if isinstance(exc, SequenceConflict):
            code = str(getattr(exc, "code", "") or "sequence_revision_conflict")
            return HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"code": code, "message": str(exc)},
            )
        if isinstance(exc, DrawingPlanError):
            return HTTPException(
                status_code=422,
                detail={
                    "code": "drawing_plan_invalid",
                    "message": str(exc),
                    "errors": exc.errors,
                    "needs_confirmation": exc.needs_confirmation,
                },
            )
        if isinstance(exc, DrawingPlanExecutionError):
            return HTTPException(
                status_code=422,
                detail={"code": exc.code, "message": str(exc), "details": exc.details},
            )
        if isinstance(exc, ModelUnavailableError):
            return HTTPException(
                status_code=422,
                detail={"code": "model_unavailable", "message": str(exc)},
            )
        if isinstance(exc, SequenceError):
            return HTTPException(status_code=422, detail=str(exc))
        raise exc

    @router.post("/sequences/{sequence_id}/drawing-plan/prepare", response_model=None)
    async def prepare_drawing_plan(
        sequence_id: str,
        payload: DrawingPlanPrepareRequest,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        # 読取操作。Run を作らず、生成準備だけを返す。
        try:
            return await execution_service(current_service).prepare_execution(
                sequence_id,
                page_ids=payload.page_ids,
                image_model_selection_id=payload.image_model_selection_id,
                confirm=payload.confirm,
                accept_metered_generation=payload.accept_metered_generation,
                expected_sequence_revision=payload.sequence_revision,
                seed=payload.seed,
            )
        except Exception as exc:  # 既存ルーターと同じ HTTP 変換に寄せる
            raise _http_error(exc) from exc

    @router.post("/sequences/{sequence_id}/drawing-plan/execute", response_model=None)
    async def execute_drawing_plan(
        sequence_id: str,
        payload: DrawingPlanExecuteRequest,
        current_service: Any = Depends(resolve_service),
    ) -> Any:
        await require_write(current_service)
        try:
            return await execution_service(current_service).execute(
                sequence_id,
                page_ids=payload.page_ids,
                image_model_selection_id=payload.image_model_selection_id,
                confirm=payload.confirm,
                regenerate=payload.regenerate,
                operation_idempotency_key=payload.operation_idempotency_key,
                accept_metered_generation=payload.accept_metered_generation,
                expected_sequence_revision=payload.sequence_revision,
                seed=payload.seed,
            )
        except Exception as exc:  # 既存ルーターと同じ HTTP 変換に寄せる
            raise _http_error(exc) from exc

    return router


__all__ = [
    "DrawingPlanExecuteRequest",
    "DrawingPlanPrepareRequest",
    "create_drawing_plan_execution_router",
]
