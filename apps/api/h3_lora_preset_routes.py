"""HTTP routes for named H3 LoRA combinations.

The router is deliberately a thin adapter over ``H3LoraPresetService``.  The
service writes the existing scoped ``state.preset_store`` and asks the live
Comfy H3 inventory before save/apply.  It never accepts a provider path or a
publisher recommendation payload.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from generation_studio.comfy import comfy_h3_lora_options
from generation_studio.domain import ScopeContext
from generation_studio.h3_lora_presets import (
    H3_LORA_MAX,
    H3LoraCatalogCandidateUnavailable,
    H3LoraCatalogService,
    H3LoraCombo,
    H3LoraInventory,
    H3LoraInventoryStale,
    H3LoraInventoryUnavailable,
    H3LoraPresetError,
    H3LoraPresetProjection,
    H3LoraPresetService,
)
from generation_studio.preset import (
    PresetAccessDenied,
    PresetNotFound,
    PresetRevisionConflict,
    PresetValidationError,
)
from pydantic import BaseModel, ConfigDict, Field

H3_LORA_PRESETS_ROUTE_PATH = "/api/v1/h3/lora-presets"
H3_LORA_PRESET_ROUTE_PATH = f"{H3_LORA_PRESETS_ROUTE_PATH}/{{preset_id}}"


class H3LoraPresetSaveRequest(BaseModel):
    """Request body for one user-named H3 LoRA combination."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=500)
    loras: tuple[Any, ...] = Field(max_length=H3_LORA_MAX)

    def combo(self) -> H3LoraCombo:
        return H3LoraCombo.model_validate({
            "name": self.name,
            "description": self.description,
            "loras": self.loras,
        })


class H3LoraPresetListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: tuple[H3LoraPresetProjection, ...]
    total: int = Field(ge=0)
    inventory_available: bool


class H3LoraCatalogImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_id: str = Field(pattern=r"^h3c_[A-Za-z0-9_-]{8,160}$")


def _json_projection(value: H3LoraPresetProjection) -> dict[str, Any]:
    return value.model_dump(mode="json")


def _scope(value: Any) -> ScopeContext:
    candidate = getattr(value, "scope", value)
    if isinstance(candidate, ScopeContext):
        return candidate
    try:
        return ScopeContext.model_validate(candidate)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="authentication required") from exc


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, H3LoraInventoryStale):
        return HTTPException(
            status_code=409,
            detail={
                "code": exc.code,
                "message": "One or more saved H3 LoRAs are missing from the live H3 inventory.",
                "missing_adapter_ids": list(exc.missing_adapter_ids),
            },
        )
    if isinstance(exc, H3LoraInventoryUnavailable):
        return HTTPException(status_code=503, detail={"code": exc.code, "message": "H3 LoRA inventory is unavailable."})
    if isinstance(exc, H3LoraCatalogCandidateUnavailable):
        return HTTPException(status_code=409, detail={"code": exc.code, "message": "The configured H3 LoRA catalog candidate is unavailable."})
    if isinstance(exc, (PresetNotFound,)):
        return HTTPException(status_code=404, detail={"code": "not_found", "message": "H3 LoRA preset not found."})
    if isinstance(exc, PresetAccessDenied):
        return HTTPException(status_code=403, detail={"code": "forbidden", "message": "H3 LoRA preset access denied."})
    if isinstance(exc, PresetRevisionConflict):
        return HTTPException(status_code=409, detail={"code": "revision_conflict", "message": "H3 LoRA preset revision is stale."})
    if isinstance(exc, (PresetValidationError, ValueError)):
        return HTTPException(status_code=422, detail={"code": "invalid_request", "message": "H3 LoRA preset request is invalid."})
    if isinstance(exc, H3LoraPresetError):
        return HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)})
    if isinstance(exc, HTTPException):
        return exc
    return HTTPException(status_code=503, detail={"code": "h3_lora_preset_unavailable", "message": "H3 LoRA presets are unavailable."})


def _default_inventory_provider(state: Any) -> Callable[[], Any]:
    async def read_live_inventory() -> H3LoraInventory:
        adapter = getattr(state, "adapter", None)
        capabilities_method = getattr(adapter, "capabilities", None)
        if not callable(capabilities_method):
            raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable")
        try:
            capabilities = capabilities_method()
            if inspect.isawaitable(capabilities):
                capabilities = await capabilities
            if not getattr(capabilities, "available", False):
                raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable")
            options = comfy_h3_lora_options(capabilities, adapter=adapter)
            return H3LoraInventory(
                frozenset(item.adapter_id for item in options),
                available=True,
                labels={item.adapter_id: (item.label,) for item in options},
            )
        except H3LoraInventoryUnavailable:
            raise
        except Exception as exc:
            raise H3LoraInventoryUnavailable("H3 LoRA inventory is unavailable") from exc

    return read_live_inventory


def create_h3_lora_preset_router(
    state: Any = None,
    scope_dependency: Callable[..., Any] | None = None,
    *,
    service: H3LoraPresetService | None = None,
    preset_store: Any = None,
    inventory_provider: Callable[[], Any] | None = None,
    catalog_source_loader: Callable[[], Any] | None = None,
) -> APIRouter:
    """Create the scoped H3 LoRA combination router.

    ``preset_store`` and ``inventory_provider`` are injectable for HTTP tests.
    Production wiring passes ``state`` and therefore uses ``state.preset_store``
    plus the live H3 Comfy adapter.  No fake inventory is created implicitly.
    """

    if scope_dependency is None or not callable(scope_dependency):
        raise TypeError("scope_dependency is required")
    if service is None:
        store = preset_store if preset_store is not None else getattr(state, "preset_store", None)
        provider = inventory_provider if inventory_provider is not None else _default_inventory_provider(state)
        service = H3LoraPresetService(store, provider)

    catalog_service = H3LoraCatalogService(
        getattr(service, "preset_store", preset_store),
        getattr(service, "inventory_provider", inventory_provider),
        source_loader=catalog_source_loader,
    )

    router = APIRouter()
    scoped = Depends(scope_dependency)

    @router.get(H3_LORA_PRESETS_ROUTE_PATH, response_model=None)
    async def list_h3_lora_presets(scope: Any = scoped) -> dict[str, Any]:
        try:
            list_with_status = getattr(service, "list_with_status", None)
            if callable(list_with_status):
                items, inventory_available = await list_with_status(_scope(scope))
            else:
                items = await service.list(_scope(scope))
                inventory_available = all(item.inventory_available for item in items) if items else True
            return H3LoraPresetListResponse(items=items, total=len(items), inventory_available=inventory_available).model_dump(mode="json")
        except Exception as exc:
            raise _error(exc) from exc

    @router.post(H3_LORA_PRESETS_ROUTE_PATH, response_model=None, status_code=status.HTTP_201_CREATED)
    async def save_h3_lora_preset(payload: H3LoraPresetSaveRequest, scope: Any = scoped) -> dict[str, Any]:
        try:
            return _json_projection(await service.save(_scope(scope), payload.combo()))
        except Exception as exc:
            raise _error(exc) from exc

    @router.get(H3_LORA_PRESETS_ROUTE_PATH + "/catalog", response_model=None)
    async def h3_lora_catalog(scope: Any = scoped) -> dict[str, Any]:
        del scope  # Source is immutable; live inventory is resolved server-side.
        try:
            return (await catalog_service.candidates()).model_dump(mode="json", by_alias=True)
        except Exception as exc:
            raise _error(exc) from exc

    @router.post(H3_LORA_PRESETS_ROUTE_PATH + "/catalog/import-recommendation", response_model=None, status_code=status.HTTP_201_CREATED)
    async def import_h3_lora_recommendation(payload: H3LoraCatalogImportRequest, scope: Any = scoped) -> dict[str, Any]:
        try:
            return await catalog_service.import_recommendation(_scope(scope), payload.candidate_id)
        except Exception as exc:
            raise _error(exc) from exc

    @router.post(H3_LORA_PRESETS_ROUTE_PATH + "/catalog/import-combination", response_model=None, status_code=status.HTTP_201_CREATED)
    async def import_h3_lora_combination(payload: H3LoraCatalogImportRequest, scope: Any = scoped) -> dict[str, Any]:
        try:
            return _json_projection(await catalog_service.import_combination(_scope(scope), payload.candidate_id))
        except Exception as exc:
            raise _error(exc) from exc

    @router.get(H3_LORA_PRESET_ROUTE_PATH, response_model=None)
    async def get_h3_lora_preset(preset_id: str, scope: Any = scoped) -> dict[str, Any]:
        try:
            return _json_projection(await service.get(_scope(scope), preset_id))
        except Exception as exc:
            raise _error(exc) from exc

    @router.post(H3_LORA_PRESET_ROUTE_PATH + "/apply", response_model=None)
    async def apply_h3_lora_preset(preset_id: str, scope: Any = scoped) -> dict[str, Any]:
        try:
            return _json_projection(await service.apply(_scope(scope), preset_id))
        except Exception as exc:
            raise _error(exc) from exc

    return router


# Short alias for callers that use the feature name rather than the resource
# name.  It keeps the router factory easy to discover without adding a second
# route surface.
create_h3_lora_router = create_h3_lora_preset_router


__all__ = [
    "H3_LORA_PRESETS_ROUTE_PATH",
    "H3_LORA_PRESET_ROUTE_PATH",
    "H3LoraCatalogImportRequest",
    "H3LoraPresetListResponse",
    "H3LoraPresetSaveRequest",
    "create_h3_lora_preset_router",
    "create_h3_lora_router",
]
