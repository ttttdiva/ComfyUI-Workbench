"""共有キャラクターconsumer API。"""
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from generation_studio.shared_character_service import SharedCharacterError
from pydantic import BaseModel, ConfigDict, Field


class AdoptInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    expected_checksum: str = Field(pattern=r'^[a-f0-9]{64}$')
    expected_version: int = Field(ge=0)
    idempotency_key: str = Field(min_length=8, max_length=256)

class LinkInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    asset_type: Literal['prompt_component','identity_pack','catalog_character']
    asset_id: str = Field(min_length=1,max_length=64)

class CandidateInput(LinkInput):
    connection_id: str = Field(pattern=r'^[a-f0-9]{64}$')
    shared_id: str = Field(min_length=36,max_length=36)

class ApplyInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    items: list[CandidateInput] = Field(min_length=1,max_length=500)

def create_shared_character_router(service: Any, scope_dependency: Any) -> APIRouter:
    router = APIRouter(prefix='/api/v1/shared-characters', tags=['shared-characters'])
    dep = Depends(scope_dependency)
    async def invoke(method, *args):
        try: return await method(*args)
        except SharedCharacterError as exc: raise HTTPException(exc.status, {'code':exc.code,'message':str(exc)}) from exc

    @router.get('/status')
    async def status(scope=dep): return await invoke(service.status)
    @router.get('/remote')
    async def remote(scope=dep): return await invoke(service.remote)
    @router.get('/remote/{shared_id}')
    async def remote_head(shared_id: str, scope=dep): return await invoke(service.remote_call, 'get_head', shared_id)
    @router.get('/adopted')
    async def adopted(scope=dep): return await invoke(service.adopted, scope)
    @router.get('/adopted/{shared_id}')
    async def detail(shared_id: str, connection_id: str = Query(pattern=r'^[a-f0-9]{64}$'), scope=dep):
        return await invoke(service.get_adopted, scope, connection_id, shared_id)
    @router.get('/adopted/{shared_id}/check-update')
    async def check(shared_id: str, connection_id: str = Query(pattern=r'^[a-f0-9]{64}$'), scope=dep):
        return await invoke(service.check_update, scope, connection_id, shared_id)
    @router.post('/remote/{shared_id}/revisions/{revision}/preview')
    async def preview_number(shared_id: str, revision: int = Path(ge=1, le=2**53 - 1), scope=dep):
        return await invoke(service.preview_number, scope, shared_id, revision)
    @router.get('/adopted/{shared_id}/snapshots')
    async def snapshots(shared_id: str, connection_id: str = Query(pattern=r'^[a-f0-9]{64}$'), scope=dep):
        return await invoke(service.snapshots, scope, connection_id, shared_id)
    @router.post('/adopted/{shared_id}/snapshots/{revision_id}/preview')
    async def preview_snapshot(shared_id: str, revision_id: str, connection_id: str = Query(pattern=r'^[a-f0-9]{64}$'), scope=dep):
        return await invoke(service.preview_snapshot, scope, connection_id, shared_id, revision_id)
    @router.post('/revisions/{revision_id}/preview')
    async def preview(revision_id: str, scope=dep): return await invoke(service.preview, scope, revision_id)
    @router.post('/previews/{preview_id}/adopt')
    async def adopt(preview_id: str, payload: AdoptInput, scope=dep):
        return await invoke(service.adopt, scope, preview_id, payload.expected_checksum, payload.expected_version, payload.idempotency_key)
    @router.get('/adopted/{shared_id}/links')
    async def links(shared_id: str, connection_id: str = Query(pattern=r'^[a-f0-9]{64}$'), scope=dep):
        return await invoke(service.links, scope, connection_id, shared_id)
    @router.post('/adopted/{shared_id}/links')
    async def link(shared_id: str, payload: LinkInput, connection_id: str = Query(pattern=r'^[a-f0-9]{64}$'), scope=dep):
        return await invoke(service.link, scope, connection_id, shared_id, payload.asset_type, payload.asset_id)
    @router.delete('/adopted/{shared_id}/links/{asset_type}/{asset_id}')
    async def unlink(shared_id: str, asset_type: str, asset_id: str, connection_id: str = Query(pattern=r'^[a-f0-9]{64}$'), scope=dep):
        return await invoke(service.unlink, scope, connection_id, shared_id, asset_type, asset_id)
    @router.get('/asset-links')
    async def reverse_all(scope=dep): return await invoke(service.reverse_all, scope)
    @router.get('/assets/{asset_type}/{asset_id}/shared-characters')
    async def reverse(asset_type: str, asset_id: str, scope=dep): return await invoke(service.reverse, scope, asset_type, asset_id)
    @router.get('/link-candidates')
    async def candidates(scope=dep): return await invoke(service.candidates, scope)
    @router.post('/link-candidates/apply')
    async def apply(payload: ApplyInput, scope=dep): return await invoke(service.apply_candidates, scope, [i.model_dump() for i in payload.items])
    return router
