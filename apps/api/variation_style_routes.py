"""既存V2内のStyle比較HTTP境界。認証/生成callbackの所有者はmain。"""
from __future__ import annotations
from typing import Any
from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import ValidationError
from apps.api.variation_program_routes import _auth_call, _scope_from_context, _require_write
from apps.api.variation_style_bridge import WorkbenchStyleBridge
from generation_studio.variation_style import StyleComparisonCreate, StyleSubmit, StyleError, StyleProgramEnable
from generation_studio.variation_style_service import StyleComparisonService
from generation_studio.variation_style_store import InMemoryStyleComparisonStore, PostgresStyleComparisonStore
from generation_studio.variation_program_postgres import PromptProgramNotFound

BASE = "/api/v1/variation-style-comparisons"


def create_variation_style_router(*, program_store: Any, preset_store: Any, run_store: Any,
        auth_dependency: Any, prepare: Any, enqueue: Any, lookup: Any,
        selection: Any, project_job: Any, service: Any = None) -> APIRouter:
    router=APIRouter()
    if service is None:
        store = None
        if getattr(program_store,"is_fake",False) is True:
            store=InMemoryStyleComparisonStore()
        elif getattr(program_store,"is_fake",None) is False:
            # StoreUnavailableの動的__getattr__をsession factoryと誤認しない。
            factory=getattr(program_store,"session_factory",None)
            store=PostgresStyleComparisonStore(factory) if factory is not None else None
        if store is not None:
            service=StyleComparisonService(store,WorkbenchStyleBridge(
                program_store=program_store,preset_store=preset_store,run_store=run_store,
                prepare=prepare,enqueue=enqueue,lookup=lookup,selection=selection,project_job=project_job))

    async def scope(request: Request):
        return _scope_from_context(await _auth_call(auth_dependency,request))

    async def invoke(method: str, *args: Any):
        if service is None:
            raise HTTPException(503,detail={"code":"style_store_unavailable","message":"Style比較のPostgreSQLが利用できません。"})
        try:
            return await getattr(service,method)(*args)
        except StyleError as exc:
            raise HTTPException(exc.status,detail={"code":exc.code,"message":str(exc),"retryable":exc.status>=500}) from None
        except HTTPException:
            raise
        except PromptProgramNotFound:
            # 別scopeと存在しないsourceを区別せず、内部store例外は返さない。
            raise HTTPException(404,detail={"code":"style_source_not_found","message":"比較元のPreview/Revisionが見つかりません。"}) from None
        except (ValueError,TypeError,ValidationError) as exc:
            raise HTTPException(422,detail={"code":"style_invalid","message":"保存されたStyle/生成設定を検証できません。"}) from exc
        except Exception as exc:
            raise HTTPException(503,detail={"code":"style_unavailable","message":"Style比較を完了できません。保存済み比較から再開してください。"}) from exc

    @router.get(BASE)
    async def list_comparisons(current=Depends(scope)):
        return await invoke("list",current)

    @router.post(BASE,status_code=201)
    async def create_comparison(payload:StyleComparisonCreate,current=Depends(scope)):
        _require_write(current)
        return await invoke("create",current,payload)

    @router.post(BASE+"/enable-style-program")
    async def enable_program(payload:StyleProgramEnable,current=Depends(scope)):
        _require_write(current)
        return await invoke("enable_program",current,payload.source_program_revision_id)

    @router.get(BASE+"/{comparison_id}")
    async def get_comparison(comparison_id:str,current=Depends(scope)):
        return await invoke("get",current,comparison_id)

    @router.post(BASE+"/{comparison_id}/submit",status_code=202)
    async def submit(comparison_id:str,payload:StyleSubmit,current=Depends(scope)):
        _require_write(current)
        return await invoke("submit",current,comparison_id,payload)

    return router
