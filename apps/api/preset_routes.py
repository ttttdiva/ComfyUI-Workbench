"""HTTP boundary for the generic user-owned Preset domain.

The main application owns authentication and dependency wiring.  This module
keeps the routes independently testable and can be mounted with
``create_preset_router(store, scope_dependency)``.  No route creates a Run or
copies CAS bytes; stack resolution returns semantic input for the existing
Scenario/Run submit path.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import inspect
from typing import Any

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from generation_studio.domain import ScopeContext
from generation_studio.preset import (
    InMemoryPresetStore,
    PresetAccessDenied,
    PresetCreate,
    PresetModelConflict,
    PresetNotFound,
    PresetPatch,
    PresetRevision,
    PresetRevisionConflict,
    PresetStack,
    PresetValidationError,
    ResolvedPreset,
)


PRESETS_ROUTE_PATH = "/api/v1/presets"
PRESET_ROUTE_PATH = f"{PRESETS_ROUTE_PATH}/{{preset_id}}"
PRESET_RESOLVE_ROUTE_PATH = f"{PRESETS_ROUTE_PATH}/resolve"


class PresetResolveRequest(BaseModel):
    """Canonical ordered preset stack request."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    preset_ids: tuple[str, ...] = Field(default=(), max_length=64)
    local_override: dict[str, Any] = Field(default_factory=dict, max_length=128)

    _stack: PresetStack = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._stack = PresetStack(preset_ids=self.preset_ids, local_override=self.local_override)


class PresetDeleteResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset_id: str
    deleted: bool
    revision: int


def _scope_from_context(context: Any) -> ScopeContext:
    value = getattr(context, "scope", context)
    if isinstance(value, ScopeContext):
        return value
    try:
        return ScopeContext.model_validate(value)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="authentication required") from exc


async def _call_auth_dependency(dependency: Callable[..., Any], request: Request) -> Any:
    try:
        result = dependency(request)
    except TypeError:
        result = dependency()
    if inspect.isawaitable(result):
        return await result
    return result


async def _invoke(store: Any, names: tuple[str, ...], *args: Any, **kwargs: Any) -> Any:
    method = getattr(store, names[0], None)
    if not callable(method):
        method = None
    if method is None:
        raise HTTPException(status_code=503, detail="Preset service is unavailable")
    try:
        result = method(*args, **kwargs)
    except TypeError:
        # A small number of host adapters expose the expected revision as a
        # positional argument. Keep the canonical keyword first, then retry
        # only when that shape is unsupported.
        if "expected_revision" in kwargs:
            kwargs = dict(kwargs)
            expected = kwargs.pop("expected_revision")
            result = method(*args, expected, **kwargs)
        else:
            raise
    return await result if inspect.isawaitable(result) else result


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, PresetNotFound):
        return HTTPException(status_code=404, detail="Preset not found")
    if isinstance(exc, PresetAccessDenied):
        return HTTPException(status_code=403, detail="Preset access denied")
    if isinstance(exc, PresetRevisionConflict):
        return HTTPException(status_code=409, detail={"code": "preset_revision_conflict", "message": "Preset revision is stale"})
    if isinstance(exc, PresetModelConflict):
        # Model conflicts must not be coerced into a later selection: callers
        # receive a stable, secret-free fail-closed marker.
        return HTTPException(status_code=409, detail={"code": "preset_model_conflict", "message": "Preset stack contains incompatible models", "fail_closed": True})
    if isinstance(exc, (PresetValidationError, ValueError)):
        return HTTPException(status_code=422, detail="Preset request is invalid")
    if isinstance(exc, HTTPException):
        return exc
    return HTTPException(status_code=503, detail="Preset service is unavailable")


def create_preset_router(store: Any, auth_dependency: Callable[..., Any], *, prefix: str = "") -> APIRouter:
    """Build the authenticated Preset router.

    The store may be synchronous (``InMemoryPresetStore``) or asynchronous
    (a PostgreSQL adapter); both shapes are normalized at this boundary.
    """

    if store is None:
        raise TypeError("preset store dependency is invalid")
    if not callable(auth_dependency):
        raise TypeError("preset authentication dependency is invalid")
    router = APIRouter(prefix=prefix)

    async def require_scope(request: Request) -> ScopeContext:
        try:
            return _scope_from_context(await _call_auth_dependency(auth_dependency, request))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=401, detail="authentication required") from exc

    @router.get(PRESETS_ROUTE_PATH, response_model=None)
    async def list_presets(scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            return await _invoke(store, ("list",), scope)
        except Exception as exc:
            raise _error(exc) from exc

    @router.post(PRESETS_ROUTE_PATH, response_model=None, status_code=status.HTTP_201_CREATED)
    async def create_preset(payload: PresetCreate, scope: ScopeContext = Depends(require_scope)) -> PresetRevision:
        try:
            return await _invoke(store, ("create",), scope, payload)
        except Exception as exc:
            raise _error(exc) from exc

    # Declare resolve before the ``{preset_id}`` route so FastAPI never treats
    # the static word ``resolve`` as a preset id.
    @router.post(PRESET_RESOLVE_ROUTE_PATH, response_model=None)
    async def resolve_preset_stack(payload: PresetResolveRequest, scope: ScopeContext = Depends(require_scope)) -> ResolvedPreset:
        try:
            return await _invoke(store, ("resolve_stack",), scope, payload.preset_ids, local_override=payload.local_override)
        except Exception as exc:
            raise _error(exc) from exc

    @router.get(PRESET_ROUTE_PATH, response_model=None)
    async def get_preset(preset_id: str, scope: ScopeContext = Depends(require_scope)) -> PresetRevision:
        try:
            return await _invoke(store, ("get",), scope, preset_id)
        except Exception as exc:
            raise _error(exc) from exc

    @router.get(f"{PRESET_ROUTE_PATH}/revisions/{{revision}}", response_model=None)
    async def get_preset_revision(preset_id: str, revision: int, scope: ScopeContext = Depends(require_scope)) -> PresetRevision:
        try:
            return await _invoke(store, ("get_revision",), scope, preset_id, revision)
        except Exception as exc:
            raise _error(exc) from exc

    @router.patch(PRESET_ROUTE_PATH, response_model=None)
    async def patch_preset(
        preset_id: str,
        payload: Mapping[str, Any] = Body(...),
        expected_revision: int | None = Query(default=None, ge=1),
        if_match: str | None = Header(default=None, alias="If-Match"),
        scope: ScopeContext = Depends(require_scope),
    ) -> PresetRevision:
        try:
            body = dict(payload)
            revision = expected_revision
            if revision is None and if_match:
                try:
                    revision = int(if_match.strip().strip('"'))
                except ValueError:
                    raise HTTPException(status_code=422, detail="expected revision is invalid") from None
            # Accept an envelope from clients that cannot send query params,
            # while keeping all ordinary fields sparse.
            for key in ("expected_revision", "revision"):
                if revision is None and key in body:
                    try:
                        revision = int(body.pop(key))
                    except (TypeError, ValueError):
                        raise HTTPException(status_code=422, detail="expected revision is invalid") from None
            typed = PresetPatch.model_validate(body)
            return await _invoke(store, ("patch",), scope, preset_id, typed, expected_revision=revision)
        except HTTPException:
            raise
        except Exception as exc:
            raise _error(exc) from exc

    @router.delete(PRESET_ROUTE_PATH, response_model=PresetDeleteResponse)
    async def delete_preset(preset_id: str, scope: ScopeContext = Depends(require_scope)) -> Any:
        try:
            return await _invoke(store, ("delete",), scope, preset_id)
        except Exception as exc:
            raise _error(exc) from exc

    return router


def mount_preset_router(app: Any, router: APIRouter) -> None:
    """Eagerly mount routes, preserving the runtime OpenAPI route table."""

    if not isinstance(router, APIRouter):
        raise TypeError("preset router is invalid")
    application_router = getattr(app, "router", None)
    if application_router is None or not hasattr(application_router, "routes"):
        raise TypeError("application router is invalid")
    existing = {id(route) for route in application_router.routes}
    application_router.routes.extend(route for route in router.routes if id(route) not in existing)
    mark = getattr(application_router, "_mark_routes_changed", None)
    if callable(mark):
        mark()


__all__ = [
    "PRESETS_ROUTE_PATH", "PRESET_ROUTE_PATH", "PRESET_RESOLVE_ROUTE_PATH",
    "PresetResolveRequest", "create_preset_router",
    "mount_preset_router",
]
