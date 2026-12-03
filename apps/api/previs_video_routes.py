"""通常Video内のプレビズ制作API。課金生成はworkerだけで行う。"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from generation_studio.previs_video import (
    AdoptRequest,
    AgentCandidateImport,
    AgentWorkOrderRequest,
    ApprovalRequest,
    EgressApprovalRequest,
    IdempotentAction,
    PrevisVideoError,
    SessionCreate,
    SessionPatch,
    StageAction,
)
from pydantic import ValidationError


def create_previs_video_router(state_dependency, scope_dependency):
    scope_dep, state_dep = Depends(scope_dependency), Depends(state_dependency)
    router = APIRouter(prefix="/api/v1/video/previs", tags=["video-previs"])

    def service(state):
        result = getattr(state, "previs_video_service", None)
        if result is None:
            raise HTTPException(503, detail={"code": "previs_service_unavailable"})
        return result

    async def call(function, *args):
        try:
            return await function(*args)
        except PrevisVideoError as exc:
            raise HTTPException(exc.status_code, detail={"code": exc.code}) from None
        except ValidationError:
            raise HTTPException(
                422, detail={"code": "previs_request_invalid"}
            ) from None

    @router.get("/capabilities")
    async def capabilities(scope=scope_dep, state=state_dep):
        return await call(service(state).capabilities, scope)

    @router.get("/sessions")
    async def list_sessions(scope=scope_dep, state=state_dep):
        return await call(service(state).list_sessions, scope)

    @router.post("/sessions", status_code=201)
    async def create_session(body: SessionCreate, scope=scope_dep, state=state_dep):
        return await call(service(state).create_session, scope, body)

    @router.get("/sessions/{session_id}")
    async def get_session(session_id: str, scope=scope_dep, state=state_dep):
        return await call(service(state).get_session, scope, session_id)

    @router.patch("/sessions/{session_id}")
    async def patch_session(
        session_id: str, body: SessionPatch, scope=scope_dep, state=state_dep
    ):
        return await call(service(state).update_session, scope, session_id, body)

    @router.post("/sessions/{session_id}/previews", status_code=202)
    async def prepare_preview(
        session_id: str, body: StageAction, scope=scope_dep, state=state_dep
    ):
        return await call(
            service(state).prepare_stage, scope, session_id, "previs", body
        )

    @router.post("/sessions/{session_id}/agent-work-orders")
    async def export_agent_work_order(
        session_id: str,
        body: AgentWorkOrderRequest,
        scope=scope_dep,
        state=state_dep,
    ):
        return await call(
            service(state).export_agent_work_order, scope, session_id, body
        )

    @router.post("/sessions/{session_id}/agent-candidates", status_code=201)
    async def import_agent_candidate(
        session_id: str,
        body: AgentCandidateImport,
        scope=scope_dep,
        state=state_dep,
    ):
        return await call(
            service(state).import_agent_candidate, scope, session_id, body
        )

    @router.post("/sessions/{session_id}/depth", status_code=202)
    async def prepare_depth(
        session_id: str, body: StageAction, scope=scope_dep, state=state_dep
    ):
        return await call(
            service(state).prepare_stage, scope, session_id, "depth", body
        )

    @router.post("/sessions/{session_id}/finals", status_code=202)
    async def prepare_final(
        session_id: str, body: StageAction, scope=scope_dep, state=state_dep
    ):
        return await call(
            service(state).prepare_stage, scope, session_id, "final", body
        )

    @router.post("/sessions/{session_id}/stages/{stage_id}/approve-egress")
    async def approve_egress(
        session_id: str,
        stage_id: str,
        body: EgressApprovalRequest,
        scope=scope_dep,
        state=state_dep,
    ):
        return await call(
            service(state).approve_egress, scope, session_id, stage_id, body
        )

    @router.post("/sessions/{session_id}/stages/{stage_id}/approve", status_code=202)
    async def approve(
        session_id: str,
        stage_id: str,
        body: ApprovalRequest,
        scope=scope_dep,
        state=state_dep,
    ):
        return await call(
            service(state).approve_stage, scope, session_id, stage_id, body
        )

    @router.post("/sessions/{session_id}/adopt")
    async def adopt(
        session_id: str, body: AdoptRequest, scope=scope_dep, state=state_dep
    ):
        return await call(service(state).adopt, scope, session_id, body)

    @router.post("/sessions/{session_id}/stages/{stage_id}/cancel")
    async def cancel(
        session_id: str,
        stage_id: str,
        body: IdempotentAction,
        scope=scope_dep,
        state=state_dep,
    ):
        return await call(
            service(state).cancel_stage, scope, session_id, stage_id, body
        )

    @router.post(
        "/sessions/{session_id}/stages/{stage_id}/resume-result", status_code=202
    )
    async def resume(
        session_id: str,
        stage_id: str,
        body: IdempotentAction,
        scope=scope_dep,
        state=state_dep,
    ):
        return await call(
            service(state).resume_result, scope, session_id, stage_id, body
        )

    return router
