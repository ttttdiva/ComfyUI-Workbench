"""認証済み動画部品プレビュー。生成やQueue投入は行わない。"""
from collections.abc import Mapping

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from generation_studio.prompt_profiles import resolve_video_prompt_profile
from generation_studio.variation_program import PromptComponentKind, PromptComponentRevision
from generation_studio.variation_program_postgres import PromptProgramNotFound
from generation_studio.video_prompt_components import ROLE_FIELDS, compose_video_prompt, to_h3_composer


class VideoComponentsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    selections: dict[str, list[str]] = Field(max_length=32)
    provider: str | None = Field(default=None, max_length=200)
    workflow: str | None = Field(default=None, max_length=200)
    family: str | None = Field(default=None, max_length=200)


def create_video_prompt_component_router(state_dependency, scope_dependency):
    router = APIRouter(prefix="/api/v1/video", tags=["video"])

    @router.post("/prompt-from-components")
    async def prompt_from_components(body: VideoComponentsRequest, scope=Depends(scope_dependency), state=Depends(state_dependency)):
        if any(role not in ROLE_FIELDS for role in body.selections) or sum(map(len, body.selections.values())) > 64:
            raise HTTPException(422, detail={"code": "video_component_selection_invalid"})
        store = state.variation_program_store
        selections = {}
        try:
            for role, ids in body.selections.items():
                revisions = []
                for revision_id in ids:
                    revision = await store.get_component_revision(scope, revision_id)
                    if revision is None:
                        raise PromptProgramNotFound("revision not found")
                    revision = PromptComponentRevision.model_validate(revision)
                    component = await store.get_component(scope, revision.component_id, include_revisions=False)
                    # PostgreSQL store は dict の view を返すため、属性と key の両方を受ける。
                    field = component.get if isinstance(component, Mapping) else lambda name: getattr(component, name, None)
                    revisions.append(revision.model_copy(update={
                        "role_id": field("role_id"),
                        "component_kind": PromptComponentKind(getattr(field("component_kind"), "value", field("component_kind"))),
                    }))
                selections[role] = revisions
        except (PromptProgramNotFound, LookupError):
            raise HTTPException(404, detail={"code": "video_component_revision_not_found"}) from None
        profile = resolve_video_prompt_profile(provider=body.provider, workflow=body.workflow, family=body.family)
        try:
            result = compose_video_prompt(selections, profile)
            h3 = to_h3_composer(result.prompt) if profile.profile_id == "minimax_h3" else None
        except (ValueError, ValidationError):
            raise HTTPException(422, detail={"code": "video_component_content_invalid"}) from None
        if h3 is not None:
            guide_for = getattr(state.h3_store, "guide_for", None)
            if not callable(guide_for):
                raise HTTPException(503, detail={"code": "h3_guide_unavailable"})
            guide = guide_for("base")
            h3["guide"] = guide.model_dump(mode="json")
        return {**result.model_dump(mode="json"), "h3_composer": h3}

    return router
