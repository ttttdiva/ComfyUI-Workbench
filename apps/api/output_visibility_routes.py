"""Hide/restore generated Outputs in Library and History (soft, reversible).

Hiding sets the existing ``outputs.deleted_at`` marker only.  CAS bytes,
Assets, OutputVersions, Runs, manifests and lineage are never deleted, so a
hidden output can be restored and derived outputs keep resolving their parent.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from generation_studio.domain import ScopeContext, ScopeViolation
from pydantic import BaseModel, ConfigDict, Field, field_validator


class OutputVisibilityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_version_ids: list[str] = Field(min_length=1, max_length=500)
    hidden: bool

    @field_validator("output_version_ids")
    @classmethod
    def opaque_ids(cls, values: list[str]) -> list[str]:
        for value in values:
            if not (8 <= len(value) <= 176) or not all(ch.isalnum() or ch in "_-" for ch in value):
                raise ValueError("output version ids must be opaque server ids")
        return values


def create_output_visibility_router(state_dependency: Any, scope_dependency: Any) -> APIRouter:
    router = APIRouter(prefix="/api/v1/output-versions", tags=["outputs"])

    def _store(state: Any) -> Any:
        store = getattr(state, "run_store", None)
        if not callable(getattr(store, "set_output_versions_hidden", None)) or not callable(getattr(store, "list_hidden_output_versions", None)):
            raise HTTPException(status_code=503, detail="output visibility is unavailable")
        return store

    @router.post("/visibility")
    async def set_visibility(
        payload: OutputVisibilityRequest,
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if current_scope.project_id is None or not current_scope.can_write():
            raise HTTPException(status_code=403, detail="project write scope required")
        try:
            affected = await _store(state).set_output_versions_hidden(current_scope, payload.output_version_ids, payload.hidden)
        except ScopeViolation as exc:
            raise HTTPException(status_code=404, detail="output version not found") from exc
        return {"hidden": payload.hidden, "output_version_ids": affected}

    @router.get("/hidden")
    async def list_hidden(
        current_scope: ScopeContext = Depends(scope_dependency),
        state: Any = Depends(state_dependency),
    ) -> dict[str, Any]:
        if current_scope.project_id is None:
            raise HTTPException(status_code=403, detail="project scope required")
        return {"output_version_ids": await _store(state).list_hidden_output_versions(current_scope)}

    return router


__all__ = ["create_output_visibility_router"]
