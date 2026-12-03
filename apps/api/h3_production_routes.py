"""認証済みH3 Production API。外部runtimeの任意URL proxyを提供しない。"""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from generation_studio.domain import DomainError, ScopeViolation
from generation_studio.domain import request_id as new_request_id
from generation_studio.h3_production import (
    Command,
    Contract,
    InitialWorkflowProofRequest,
    ProductionError,
    ReferenceCreate,
    RefModCreate,
    ReviewDecision,
    RuntimeMetadataResponse,
    SaveProduction,
    ValidationDraftRequest,
    ValidationDraftResponse,
)
from generation_studio.h3_production_runtime import fetch_review_preview, public_review
from generation_studio.h3_production_service import ProductionService
from generation_studio.h3_production_store import InMemoryProductionStore, PostgresProductionStore
from generation_studio.h3_scene_templates import (
    H3SceneTemplateService,
    SceneTemplateApplyRequest,
    SceneTemplateCandidateImportRequest,
    SceneTemplateSaveRequest,
    candidate_save_request,
    load_bundled_candidates,
)
from pydantic import BaseModel, ConfigDict, Field

from .external_video import SavedRefModPin
from generation_studio.companion_sessions import CONNECTION_PATTERN
from generation_studio.security import AuthenticationError

BASE = "/api/v1/h3-productions"
_LOGGER = logging.getLogger("generation_studio.h3_production")
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAFE_ERROR_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_REQUEST_ID = re.compile(r"^req_[A-Za-z0-9_-]{8,160}$")


class RefModShareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    connection_id: str | None = Field(default=None, pattern=CONNECTION_PATTERN)
    saved_refmod: SavedRefModPin


def safe_initial_proof_request_id(detail: Mapping[str, object] | None) -> str | None:
    """Return only the server-issued request ID attached to an H3 proof error."""

    value = detail.get("request_id") if isinstance(detail, Mapping) else None
    return value if isinstance(value, str) and _SAFE_REQUEST_ID.fullmatch(value) else None


def _safe_trace_frames(exc: BaseException, *, limit: int = 8) -> tuple[str, ...]:
    frames: list[str] = []
    trace = exc.__traceback__
    while trace is not None and len(frames) < limit:
        frame = trace.tb_frame
        filename = Path(frame.f_code.co_filename)
        try:
            filename.resolve().relative_to(_REPO_ROOT)
        except (OSError, ValueError):
            trace = trace.tb_next
            continue
        basename = re.sub(r"[^A-Za-z0-9_.-]", "_", filename.name)[:80]
        function = re.sub(r"[^A-Za-z0-9_<>.-]", "_", frame.f_code.co_name)[:80]
        frames.append(f"{basename}:{trace.tb_lineno}:{function}")
        trace = trace.tb_next
    return tuple(frames)


def _log_initial_proof_failure(request_id_value: str, error_code: str, exc: BaseException) -> None:
    safe_code = (
        error_code
        if isinstance(error_code, str) and _SAFE_ERROR_CODE.fullmatch(error_code)
        else "production_unavailable"
    )
    exception_type = type(exc).__name__
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", exception_type):
        exception_type = "Exception"
    frames = _safe_trace_frames(exc)
    _LOGGER.warning(
        "H3 initial proof failure request_id=%s method=submit_initial_workflow_proof "
        "error_code=%s exception_type=%s frames=%s",
        request_id_value,
        safe_code,
        exception_type,
        ",".join(frames),
    )


class ProductionHTTPError(HTTPException):
    """秘密値を含まない制作エラーだけを共通HTTP envelopeへ渡す。"""


class OperationKey(Contract):
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


def create_h3_production_router(*, state, scope_dependency, explicit_fake=False, service=None):
    router = APIRouter()
    scoped = Depends(scope_dependency)
    if service is None:
        factory = getattr(state, "session_factory", None)
        store = PostgresProductionStore(factory) if factory else InMemoryProductionStore() if explicit_fake else None
        service = ProductionService(store, state.run_store, state.workflow_registry, state.adapter) if store else None
    if state is not None and getattr(state, "video_store", None) is not None:
        state.video_store.saved_refmod_service = service
    template_store = getattr(state, "preset_store", None) if state is not None else None
    template_service = H3SceneTemplateService(template_store, service) if template_store is not None else None

    async def invoke(method, *args):
        if service is None:
            raise ProductionHTTPError(503, detail={"code":"database_unavailable", "message":"H3 ProductionのPostgreSQLが未設定です。"})
        try:
            return await getattr(service, method)(*args)
        except ProductionError as exc:
            detail = {"code": exc.code, "message": str(exc)}
            if method == "submit_initial_workflow_proof":
                diagnostic_id = new_request_id()
                _log_initial_proof_failure(diagnostic_id, exc.code, exc)
                detail["request_id"] = diagnostic_id
            raise ProductionHTTPError(exc.status, detail=detail) from None
        except ScopeViolation as exc:
            detail = {"code":"not_found", "message":"このProjectの対象データが見つかりません。"}
            if method == "submit_initial_workflow_proof":
                diagnostic_id = new_request_id()
                _log_initial_proof_failure(diagnostic_id, "not_found", exc)
                detail["request_id"] = diagnostic_id
            raise ProductionHTTPError(404, detail=detail) from None
        except Exception as exc:
            detail = {"code":"production_unavailable", "message":"制作データを取得できません。状態を再確認してください。"}
            if method == "submit_initial_workflow_proof":
                diagnostic_id = new_request_id()
                _log_initial_proof_failure(diagnostic_id, "production_unavailable", exc)
                detail["request_id"] = diagnostic_id
            raise ProductionHTTPError(503, detail=detail) from exc

    @router.get("/api/v1/video/refmods")
    async def saved_video_refmods(current_scope=Depends(scope_dependency)):
        return await invoke("saved_video_refmods", current_scope)

    async def invoke_template(method, *args):
        if template_service is None:
            raise ProductionHTTPError(503, detail={"code": "scene_template_unavailable", "message": "H3 Scene TemplateのPreset storeが未設定です。"})
        try:
            return await getattr(template_service, method)(*args)
        except ProductionError as exc:
            raise ProductionHTTPError(exc.status, detail={"code": exc.code, "message": str(exc)}) from None
        except Exception as exc:
            raise ProductionHTTPError(503, detail={"code": "scene_template_unavailable", "message": "H3 Scene Templateを取得できません。状態を再確認してください。"}) from exc

    def bundled_candidates():
        try:
            return load_bundled_candidates()
        except ProductionError as exc:
            raise ProductionHTTPError(exc.status, detail={"code": exc.code, "message": str(exc)}) from None

    @router.get(BASE)
    async def productions(scope=scoped):
        return await invoke("list", scope)

    @router.get(BASE + "/profiles")
    async def profiles(scope=scoped):
        return await invoke("readiness", scope)

    @router.get(BASE + "/references")
    async def references(scope=scoped):
        return await invoke("references", scope)

    @router.post(BASE + "/references", status_code=201)
    async def create_reference(payload: ReferenceCreate, scope=scoped):
        return await invoke("create_reference", scope, payload)

    @router.post(BASE, status_code=201)
    async def create(payload: SaveProduction, scope=scoped):
        return await invoke("save", scope, None, payload)

    @router.post(BASE + "/validation-drafts", status_code=201, response_model=ValidationDraftResponse,
                 openapi_extra={"requestBody": {"required": True, "content": {"application/json": {"schema": ValidationDraftRequest.model_json_schema()}}}})
    async def validation_draft(request: Request, scope=scoped):
        # ValidationErrorのinput値はprivate入力を含み得るため応答へ出さない。
        try:
            payload = ValidationDraftRequest.model_validate(await request.json())
        except (ValueError, TypeError):
            raise ProductionHTTPError(422, detail={"code": "invalid_request", "message": "入力を確認してください。"}) from None
        return await invoke("prepare_validation_draft", scope, payload)

    @router.get(BASE + "/scene-template-candidates")
    async def scene_template_candidates(scope=scoped):
        del scope
        return [item.model_dump(mode="json") for item in bundled_candidates()]

    @router.post(BASE + "/scene-template-candidates/{candidate_id}/import", status_code=201)
    async def import_scene_template_candidate(candidate_id: str, payload: SceneTemplateCandidateImportRequest | None = None, scope=scoped):
        candidate = next((item for item in bundled_candidates() if item.candidate_id == candidate_id), None)
        if candidate is None:
            raise ProductionHTTPError(404, detail={"code": "scene_template_candidate_not_found", "message": "指定したH3 Scene Template候補が見つかりません。"})
        item = await invoke_template("save", scope, candidate_save_request(candidate, payload or SceneTemplateCandidateImportRequest()))
        return item.model_dump(mode="json")

    # Scene Templateは既存Preset storeを共有する。static pathを
    # ``/{production_id}``より前に宣言し、production identityとTemplate
    # identityのroute境界を分ける。
    @router.get(BASE + "/scene-templates")
    async def scene_templates(scope=scoped):
        return [item.model_dump(mode="json") for item in await invoke_template("list", scope)]

    @router.post(BASE + "/scene-templates", status_code=201)
    async def save_scene_template(payload: SceneTemplateSaveRequest, scope=scoped):
        item = await invoke_template("save", scope, payload)
        return item.model_dump(mode="json")

    @router.get(BASE + "/scene-templates/{template_id}")
    async def scene_template(template_id: str, scope=scoped):
        item = await invoke_template("get", scope, template_id)
        return item.model_dump(mode="json")

    @router.post(BASE + "/scene-templates/{template_id}/apply")
    async def apply_scene_template(template_id: str, payload: SceneTemplateApplyRequest, scope=scoped):
        result = await invoke_template("apply", scope, template_id, payload)
        return result.model_dump(mode="json")

    async def share_connections(scope):
        sessions = getattr(state, "companion_sessions", None)
        video_registry = getattr(getattr(state, "video_store", None), "workflow_registry", None)
        if not scope.can_write() or sessions is None or video_registry is None:
            raise HTTPException(403, "connection unavailable")
        grants = await sessions.video_connections_for_scope(scope)
        candidates = []
        for grant in grants:
            for pin in grant.video_pins.values():
                try:
                    selector = await video_registry.resolve_video_selector(
                        scope, pin["workflow_selector_id"], workflow_version_id=pin["workflow_version_id"],
                        model_id=pin["generation_model_id"], adapter_id=pin["adapter_id"])
                    if (selector.evidence.get("feihou") is True
                            and selector.evidence.get("feihou_model") == "v0.6-int8-convrot-v2"
                            and selector.render_profile_id == pin["render_profile_id"]
                            and all(selector.evidence.get(key) == pin[key] for key in ("workflow_hash", "compiled_graph_hash"))):
                        candidates.append(grant.connection_id)
                        break
                except (KeyError, ValueError, DomainError):
                    continue
        return sorted(set(candidates))

    @router.get(BASE + "/refmods/share-connections")
    async def list_share_connections(scope=scoped):
        ids = await share_connections(scope)
        return {"connections": [{"connection_id": value, "label": "CineGraph · " + value[-8:]} for value in ids]}

    @router.post(BASE + "/refmods/share")
    async def share_refmod(payload: RefModShareRequest, scope=scoped):
        ids = await share_connections(scope)
        connection_id = payload.connection_id
        if connection_id is None and len(ids) == 1:
            connection_id = ids[0]
        if connection_id not in ids:
            raise HTTPException(409, "select an available connection")
        try:
            await state.companion_sessions.active_video_connection_for_scope(scope, connection_id)
        except AuthenticationError:
            raise HTTPException(403, "connection unavailable") from None
        return await invoke("share_saved_video_refmod", scope, payload.saved_refmod.model_dump(), connection_id)

    @router.get(BASE + "/refmods")
    async def refmods(scope=scoped):
        return await invoke("refmods", scope)

    @router.post(BASE + "/refmods", status_code=202)
    async def create_refmod(payload: RefModCreate, scope=scoped):
        return await invoke("create_refmod", scope, payload)

    @router.get(BASE + "/refmods/{refmod_id}")
    async def refmod_detail(refmod_id: str, scope=scoped):
        return await invoke("get_refmod", scope, refmod_id)

    @router.post(BASE + "/refmods/{refmod_id}/dispatch", status_code=202)
    async def refmod_dispatch(refmod_id: str, scope=scoped):
        return await invoke("dispatch_refmod", scope, refmod_id)

    @router.get(BASE + "/{production_id}")
    async def detail(production_id: str, scope=scoped):
        return await invoke("get", scope, production_id)

    @router.put(BASE + "/{production_id}")
    async def save(production_id: str, payload: SaveProduction, scope=scoped):
        return await invoke("save", scope, production_id, payload)

    @router.post(BASE + "/{production_id}/fork", status_code=201)
    async def fork(production_id: str, payload: OperationKey, scope=scoped):
        return await invoke("fork", scope, production_id, payload.idempotency_key)

    @router.get(BASE + "/{production_id}/readiness")
    async def readiness(production_id: str, scope=scoped):
        return await invoke("readiness", scope, production_id)

    @router.get(BASE + "/{production_id}/runtime")
    async def runtime(production_id: str, scope=scoped):
        return await invoke("runtime_state", scope, production_id)

    @router.get(BASE + "/{production_id}/runtime-metadata", response_model=RuntimeMetadataResponse)
    async def runtime_metadata(production_id: str, scope=scoped):
        return await invoke("runtime_metadata", scope, production_id)

    @router.post(BASE + "/{production_id}/commands", status_code=202)
    async def command(production_id: str, payload: Command, scope=scoped):
        return await invoke("submit", scope, production_id, payload)

    @router.post(BASE + "/{production_id}/initial-workflow-proof", status_code=202)
    async def initial_workflow_proof(production_id: str, payload: InitialWorkflowProofRequest, scope=scoped):
        return await invoke("submit_initial_workflow_proof", scope, production_id, payload)

    @router.post(BASE + "/{production_id}/dispatch", status_code=202)
    async def dispatch(production_id: str, payload: OperationKey, scope=scoped):
        return await invoke("dispatch", scope, production_id, payload.idempotency_key)

    @router.post(BASE + "/{production_id}/review")
    async def review(production_id: str, payload: ReviewDecision, scope=scoped):
        return await invoke("review", scope, production_id, payload)

    @router.post(BASE + "/{production_id}/cancel")
    async def cancel(production_id: str, payload: OperationKey, scope=scoped):
        return await invoke("cancel", scope, production_id, payload.idempotency_key)

    @router.get(BASE + "/{production_id}/previews/{review_id}")
    async def preview(production_id: str, review_id: str, scope=scoped):
        await invoke("get", scope, production_id)
        try:
            doc = await service.store.get(scope, production_id)
            name = service.native_name(scope, doc)
            reviews = await service.runtime.reviews(name)
            native = next((r for r in reviews if public_review(r,name)["review_id"] == review_id), None)
            if not native or not isinstance(native.get("video"), dict):
                raise HTTPException(404, detail="Previewは終了済みです。")
            data, mime = await fetch_review_preview(service.adapter, native, name)
            return Response(data, media_type=mime, headers={"Cache-Control":"no-store", "X-Content-Type-Options":"nosniff"})
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(503, detail="Previewを取得できません。") from exc

    return router
