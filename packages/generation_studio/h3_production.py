"""H3制作の公開契約。実行状態・checkpoint・conditioningは保持しない。"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_serializer, model_validator

from .domain import ScopeContext

Category = Literal["character", "outfit", "style", "image", "video", "audio"]
TERMINAL = frozenset({"succeeded", "failed", "cancelled", "quarantined"})


class ProductionError(ValueError):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code, self.status = code, status


def canonical(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def identity(prefix: str, *parts: Any) -> str:
    return f"{prefix}_{digest(parts)[:32]}"


def now() -> str:
    return datetime.now(UTC).isoformat()


def scope_key(scope: ScopeContext) -> tuple[str, str, str]:
    if not scope.project_id:
        raise ProductionError("project_required", "Projectを選択してください。", 403)
    return scope.workspace_id, scope.project_id, scope.principal_id


def require_write(scope: ScopeContext) -> None:
    scope_key(scope)
    if not scope.can_write():
        raise ProductionError("write_required", "この操作にはProjectの編集権限が必要です。", 403)


def require_admin(scope: ScopeContext) -> None:
    scope_key(scope)
    if not scope.can_admin():
        raise ProductionError("admin_required", "この操作にはProjectのOwnerまたはAdmin権限が必要です。", 403)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ReferenceUse(Contract):
    reference_id: str = Field(pattern=r"^h3ref_[a-f0-9]{32}$")
    revision: int = Field(ge=1)
    strength: float = Field(default=1, ge=0, le=1)
    refmod_id: str | None = Field(default=None, pattern=r"^h3mod_[a-f0-9]{32}$")
    refmod_revision: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def paired_refmod(self):
        if (self.refmod_id is None) != (self.refmod_revision is None):
            raise ValueError("RefModのIDとrevisionは同時に指定してください。")
        return self


class Scene(Contract):
    scene_id: str = Field(pattern=r"^shot_[A-Za-z0-9_-]{8,64}$")
    title: str = Field(min_length=1, max_length=160)
    prompt: str = Field(default="", max_length=32000)
    frame_count: int = Field(default=124, ge=5, le=3592)
    seed: str = "0"
    context_length: int | None = None
    references: list[ReferenceUse] = Field(default_factory=list, max_length=16)

    @field_validator("frame_count")
    @classmethod
    def valid_length(cls, value: int) -> int:
        if value % 17 != 5:
            raise ValueError("H3のframe数は17k+5です。")
        return value

    @field_validator("context_length")
    @classmethod
    def valid_context_length(cls, value: int | None) -> int | None:
        if value is not None and value not in (0, 1, 5, *range(22, 244, 17)):
            raise ValueError("H3のcontext長は0、1、5または22〜243の17刻みです。")
        return value

    @model_serializer(mode="wrap")
    def serialize_scene(self, handler):
        result = handler(self)
        if result.get("context_length") is None:
            result.pop("context_length", None)
        return result

    @field_validator("seed")
    @classmethod
    def valid_seed(cls, value: str) -> str:
        if not re.fullmatch(r"0|[1-9][0-9]{0,19}", value) or int(value) > 2**64 - 1:
            raise ValueError("seedは0〜18446744073709551615の整数文字列です。")
        return value

    @model_validator(mode="after")
    def unique_refs(self):
        if len({r.reference_id for r in self.references}) != len(self.references):
            raise ValueError("同じReferenceを重複指定できません。")
        return self


class ProductionDraft(Contract):
    title: str = Field(min_length=1, max_length=160)
    brief: str = Field(default="", max_length=8000)
    profile_id: str = Field(default="", max_length=80, pattern=r"^[A-Za-z0-9_-]*$")
    scenes: list[Scene] = Field(default_factory=list, max_length=128)

    @model_validator(mode="after")
    def unique_scenes(self):
        if len({s.scene_id for s in self.scenes}) != len(self.scenes):
            raise ValueError("Scene IDは一意である必要があります。")
        for scene in self.scenes[1:]:
            if scene.context_length and scene.frame_count <= scene.context_length:
                raise ValueError("2番目以降のSceneではframe数をcontext長より大きくしてください。")
        return self


class SaveProduction(ProductionDraft):
    expected_revision: int = Field(ge=0)
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


class ReferenceCreate(Contract):
    title: str = Field(min_length=1, max_length=160)
    category: Category
    asset_id: str = Field(min_length=8, max_length=100)
    notes: str = Field(default="", max_length=4000)
    tags: list[str] = Field(default_factory=list, max_length=24)
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")

    @field_validator("tags")
    @classmethod
    def valid_tags(cls, values):
        if any(not t.strip() or len(t) > 64 for t in values):
            raise ValueError("Tagは1〜64文字です。")
        return list(dict.fromkeys(t.strip() for t in values))


class Command(Contract):
    action: Literal["generate", "resume", "assemble"]
    scene_id: str | None = None
    expected_revision: int = Field(ge=1)
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


class RuntimeMetadataReview(Contract):
    review_id: str = Field(pattern=r"^[a-f0-9]{64}$")
    scene_index: int | None = Field(default=None, ge=0, strict=True)
    scene_id: str | None = Field(default=None, pattern=r"^shot_[A-Za-z0-9_-]{8,64}$")
    actionable: bool = Field(strict=True)
    candidate_batch: bool = Field(strict=True)
    has_preview: bool = Field(strict=True)
    durable: bool = Field(strict=True)


class RuntimeMetadataResponse(Contract):
    authority: Literal["context_loop"]
    reviews: list[RuntimeMetadataReview]
    checkpoint_count: int = Field(ge=0, strict=True)


class ValidationDraftRequest(Contract):
    source_production_id: str = Field(pattern=r"^h3prod_[a-f0-9]{32}$")
    scene_id: str = Field(pattern=r"^shot_[A-Za-z0-9_-]{8,64}$")
    profile_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    frame_count: int = Field(ge=5, le=3592, strict=True)
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")

    _valid_length = field_validator("frame_count")(Scene.valid_length.__func__)


class ValidationDraftResponse(Contract):
    source_ref: str
    production_id: str
    revision: int
    scene_id: str
    profile_id: str
    frame_count: int


class InitialWorkflowProofRequest(Contract):
    expected_revision: int = Field(ge=1)
    scene_id: str = Field(pattern=r"^shot_[A-Za-z0-9_-]{8,64}$")
    workflow_version_id: str = Field(pattern=r"^wfv_[A-Za-z0-9_-]+$")
    expected_compiled_graph_hash: str = Field(pattern=r"^[a-f0-9]{64}$")
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


class RefModCreate(Contract):
    source_reference_id: str = Field(pattern=r"^h3ref_[a-f0-9]{32}$")
    source_reference_revision: int = Field(ge=1)
    variant: Literal["full", "compressed"]
    profile_id: str = Field(min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$")
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")


class ReviewDecision(Contract):
    token: str = Field(min_length=1, max_length=256)
    action: Literal["approve", "retry", "reroll", "stop"]
    scene_prompt: str = Field(max_length=32000)
    seed: str
    idempotency_key: str = Field(min_length=8, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")

    _seed = field_validator("seed")(Scene.valid_seed.__func__)


def public_document(document: dict) -> dict:
    return deepcopy({k: v for k, v in document.items() if not k.startswith("_")})
