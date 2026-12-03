"""Server-owned Prompt Knowledge profiles and immutable guide revisions.

Prompt Knowledge is intentionally a small domain boundary.  A profile groups
one or more guides, while a guide keeps a stable identity across append-only
revisions.  Guides are selected by the server from a model id (or the generic
fallback); clients may request a profile but cannot provide guide text,
revision checksums, paths, credentials, or provider payloads.

The in-memory store is used by contract/fake tests.  PostgreSQL adapters can
persist the same models using the ``*Record`` mappings in ``models.py``; no
SQLite or filesystem-backed fallback is provided here.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator

try:  # package import
    from .domain import IdempotencyConflict, ScopeContext, ScopeViolation, body_digest, opaque_id
    from .security import reject_secret_or_path
except ImportError:  # source-tree invocation
    from generation_studio.domain import IdempotencyConflict, ScopeContext, ScopeViolation, body_digest, opaque_id
    from generation_studio.security import reject_secret_or_path


_CHECKSUM = re.compile(r"^[a-f0-9]{64}$")
_PROFILE_ID = re.compile(r"^pkp_[A-Za-z0-9_-]{8,160}$")
_GUIDE_ID = re.compile(r"^pgg_[A-Za-z0-9_-]{8,160}$")
_REVISION_ID = re.compile(r"^pgr_[A-Za-z0-9_-]{8,160}$")
_PROFILE_REVISION_ID = re.compile(r"^pkr_[A-Za-z0-9_-]{8,160}$")
_MODEL_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{1,127}$")
_FORBIDDEN_KEY = re.compile(
    r"(?:^|_)(?:raw|secret|token|password|cookie|credential|api[_-]?key|authorization|"
    r"path|file|filename|filepath|cwd|command|shell|graph|workflow_json|custom_node)(?:_|$)",
    re.I,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _check_opaque(value: str, pattern: re.Pattern[str], field: str) -> str:
    if not pattern.fullmatch(value):
        raise ValueError(f"{field} must be a server-issued opaque identifier")
    return value


def _safe_tree(value: Any, field: str = "prompt_knowledge") -> None:
    """Reject secrets, paths and raw execution-shaped keys recursively."""

    reject_secret_or_path(value, field)
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            if _FORBIDDEN_KEY.search(key_text):
                raise ValueError(f"{field}.{key_text} is not accepted")
            _safe_tree(child, f"{field}.{key_text}")
    elif isinstance(value, (list, tuple, set)):
        for index, child in enumerate(value):
            _safe_tree(child, f"{field}[{index}]")


def _guide_checksum(
    *,
    guide_id: str,
    profile_id: str,
    model_id: str | None,
    generic_only: bool,
    content: str,
    provenance: Mapping[str, Any],
) -> str:
    """Hash canonical semantic guide content, excluding revision/timestamps."""

    return body_digest(
        {
            "guide_id": guide_id,
            "profile_id": profile_id,
            "model_id": model_id,
            "generic_only": generic_only,
            "content": content,
            "provenance": dict(provenance),
        }
    )


class PromptKnowledgeProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str
    workspace_id: str
    project_id: str
    label: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4_000)
    generic_only: bool = False
    current_revision_id: str | None = None
    current_checksum: str | None = None
    guide_ids: tuple[str, ...] = ()
    immutable: bool = True
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def safe(self) -> "PromptKnowledgeProfile":
        _check_opaque(self.profile_id, _PROFILE_ID, "profile_id")
        for name, prefix in (("workspace_id", "wsp_"), ("project_id", "prj_")):
            value = getattr(self, name)
            if not value.startswith(prefix) or len(value) < 12:
                raise ValueError(f"{name} must be a server-issued opaque identifier")
        if self.current_revision_id is not None:
            _check_opaque(self.current_revision_id, _PROFILE_REVISION_ID, "current_revision_id")
        if self.current_checksum is not None and not _CHECKSUM.fullmatch(self.current_checksum):
            raise ValueError("current_checksum must be a lowercase SHA-256 checksum")
        for guide_id in self.guide_ids:
            _check_opaque(guide_id, _GUIDE_ID, "guide_id")
        if len(self.guide_ids) != len(set(self.guide_ids)):
            raise ValueError("guide_ids must be unique")
        _safe_tree(self.model_dump(mode="json"), "prompt_knowledge.profile")
        return self


class PromptKnowledgeProfileRevision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_revision_id: str
    profile_id: str
    workspace_id: str
    project_id: str
    revision: int = Field(ge=1)
    parent_revision_id: str | None = None
    label: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4_000)
    generic_only: bool = False
    guide_ids: tuple[str, ...] = ()
    checksum: str
    immutable: bool = True
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def safe(self) -> "PromptKnowledgeProfileRevision":
        _check_opaque(self.profile_revision_id, _PROFILE_REVISION_ID, "profile_revision_id")
        _check_opaque(self.profile_id, _PROFILE_ID, "profile_id")
        if self.parent_revision_id is not None:
            _check_opaque(self.parent_revision_id, _PROFILE_REVISION_ID, "parent_revision_id")
        if not _CHECKSUM.fullmatch(self.checksum):
            raise ValueError("checksum must be a lowercase SHA-256 checksum")
        expected = body_digest({"label": self.label, "description": self.description, "generic_only": self.generic_only, "guide_ids": list(self.guide_ids)})
        if self.checksum != expected:
            raise ValueError("profile revision checksum does not match canonical content")
        for guide_id in self.guide_ids:
            _check_opaque(guide_id, _GUIDE_ID, "guide_id")
        if len(self.guide_ids) != len(set(self.guide_ids)):
            raise ValueError("guide_ids must be unique")
        _safe_tree(self.model_dump(mode="json"), "prompt_knowledge.profile_revision")
        return self


class PromptGuide(BaseModel):
    """Stable guide identity and current revision projection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    guide_id: str
    profile_id: str
    workspace_id: str
    project_id: str
    model_id: str | None = None
    generic_only: bool = False
    current_revision_id: str
    current_checksum: str
    revision: int = Field(ge=1)
    immutable: bool = True
    created_at: datetime = Field(default_factory=_now)
    updated_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def safe(self) -> "PromptGuide":
        _check_opaque(self.guide_id, _GUIDE_ID, "guide_id")
        _check_opaque(self.profile_id, _PROFILE_ID, "profile_id")
        _check_opaque(self.current_revision_id, _REVISION_ID, "current_revision_id")
        if not _CHECKSUM.fullmatch(self.current_checksum):
            raise ValueError("current_checksum must be a lowercase SHA-256 checksum")
        if self.generic_only:
            if self.model_id is not None:
                raise ValueError("generic_only guide cannot target a model")
        elif self.model_id is None or not _MODEL_ID.fullmatch(self.model_id):
            raise ValueError("model-specific guide requires a bounded model_id")
        _safe_tree(self.model_dump(mode="json"), "prompt_knowledge.guide")
        return self


class PromptGuideRevision(BaseModel):
    """Immutable content snapshot; ``guide_id`` remains stable across edits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    guide_revision_id: str
    guide_id: str
    profile_id: str
    workspace_id: str
    project_id: str
    revision: int = Field(ge=1)
    parent_revision_id: str | None = None
    model_id: str | None = None
    generic_only: bool = False
    content: str = Field(min_length=1, max_length=64_000)
    checksum: str
    provenance: dict[str, Any] = Field(default_factory=dict)
    immutable: bool = True
    created_at: datetime = Field(default_factory=_now)

    @model_validator(mode="after")
    def safe(self) -> "PromptGuideRevision":
        _check_opaque(self.guide_revision_id, _REVISION_ID, "guide_revision_id")
        _check_opaque(self.guide_id, _GUIDE_ID, "guide_id")
        _check_opaque(self.profile_id, _PROFILE_ID, "profile_id")
        if self.parent_revision_id is not None:
            _check_opaque(self.parent_revision_id, _REVISION_ID, "parent_revision_id")
        if self.generic_only:
            if self.model_id is not None:
                raise ValueError("generic_only guide cannot target a model")
        elif self.model_id is None or not _MODEL_ID.fullmatch(self.model_id):
            raise ValueError("model-specific guide requires a bounded model_id")
        expected = _guide_checksum(
            guide_id=self.guide_id,
            profile_id=self.profile_id,
            model_id=self.model_id,
            generic_only=self.generic_only,
            content=self.content,
            provenance=self.provenance,
        )
        if self.checksum != expected:
            raise ValueError("guide checksum does not match canonical content")
        _safe_tree(self.content, "prompt_knowledge.guide.content")
        _safe_tree(self.provenance, "prompt_knowledge.guide.provenance")
        return self

    @property
    def stable_guide_id(self) -> str:
        return self.guide_id


class PromptGuideLineage(BaseModel):
    """Compact, secret-free lineage copied into LLM jobs/revisions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    profile_id: str
    guide_id: str
    guide_revision_id: str
    guide_checksum: str
    model_id: str | None = None
    generic_only: bool = False
    provenance: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def safe(self) -> "PromptGuideLineage":
        _check_opaque(self.profile_id, _PROFILE_ID, "profile_id")
        _check_opaque(self.guide_id, _GUIDE_ID, "guide_id")
        _check_opaque(self.guide_revision_id, _REVISION_ID, "guide_revision_id")
        if not _CHECKSUM.fullmatch(self.guide_checksum):
            raise ValueError("guide_checksum must be a lowercase SHA-256 checksum")
        _safe_tree(self.model_dump(mode="json"), "prompt_knowledge.lineage")
        return self

    @property
    def knowledge_profile_id(self) -> str:
        return self.profile_id

    @property
    def knowledge_guide_id(self) -> str:
        return self.guide_id

    @property
    def knowledge_guide_revision_id(self) -> str:
        return self.guide_revision_id

    @property
    def knowledge_guide_checksum(self) -> str:
        return self.guide_checksum


class PromptKnowledgeError(ValueError):
    """Expected Prompt Knowledge operation failure."""


class PromptKnowledgeNotFound(PromptKnowledgeError):
    pass


class PromptKnowledgeConflict(PromptKnowledgeError):
    pass


def _scope_key(scope: ScopeContext) -> tuple[str, str]:
    if scope.project_id is None:
        raise ScopeViolation("Prompt Knowledge requires a project scope")
    return scope.workspace_id, scope.project_id


class InMemoryPromptKnowledgeStore:
    """Scoped append-only Prompt Knowledge repository for fake/API tests."""

    def __init__(self) -> None:
        self.profiles: dict[str, PromptKnowledgeProfile] = {}
        self.profile_revisions: dict[str, PromptKnowledgeProfileRevision] = {}
        self.profile_history: dict[str, list[str]] = {}
        self.guides: dict[str, PromptGuide] = {}
        self.guide_revisions: dict[str, PromptGuideRevision] = {}
        self.guide_history: dict[str, list[str]] = {}
        self._scopes: dict[str, tuple[str, str]] = {}
        self._lock = asyncio.Lock()

    @staticmethod
    def _copy(value: BaseModel) -> Any:
        return value.model_copy(deep=True)

    def _check_scope(self, scope: ScopeContext, workspace_id: str, project_id: str) -> None:
        if (scope.workspace_id, scope.project_id) != (workspace_id, project_id):
            raise ScopeViolation("Prompt Knowledge resource is outside current scope")

    def _remember(self, value: BaseModel, scope: ScopeContext) -> None:
        self._scopes[getattr(value, "profile_id", getattr(value, "guide_id", ""))] = _scope_key(scope)

    async def create_profile(
        self,
        scope: ScopeContext,
        *,
        label: str,
        description: str = "",
        generic_only: bool = False,
        idempotency_key: str | None = None,
    ) -> PromptKnowledgeProfile:
        workspace_id, project_id = _scope_key(scope)
        profile_id = opaque_id("pkp")
        checksum_payload = {"label": label, "description": description, "generic_only": generic_only, "guide_ids": []}
        revision = PromptKnowledgeProfileRevision(
            profile_revision_id=opaque_id("pkr"),
            profile_id=profile_id,
            workspace_id=workspace_id,
            project_id=project_id,
            revision=1,
            label=label,
            description=description,
            generic_only=generic_only,
            guide_ids=(),
            checksum=body_digest(checksum_payload),
        )
        profile = PromptKnowledgeProfile(
            profile_id=profile_id,
            workspace_id=workspace_id,
            project_id=project_id,
            label=label,
            description=description,
            generic_only=generic_only,
            current_revision_id=revision.profile_revision_id,
            current_checksum=revision.checksum,
            guide_ids=(),
        )
        async with self._lock:
            self.profiles[profile_id] = profile
            self.profile_revisions[revision.profile_revision_id] = revision
            self.profile_history[profile_id] = [revision.profile_revision_id]
            self._remember(profile, scope)
        return self._copy(profile)

    async def get_profile(self, scope: ScopeContext, profile_id: str) -> PromptKnowledgeProfile:
        profile = self.profiles.get(profile_id)
        if profile is None:
            raise PromptKnowledgeNotFound("Prompt Knowledge profile not found")
        self._check_scope(scope, profile.workspace_id, profile.project_id)
        return self._copy(profile)

    async def list_profiles(self, scope: ScopeContext) -> list[PromptKnowledgeProfile]:
        workspace_id, project_id = _scope_key(scope)
        return [self._copy(row) for row in self.profiles.values() if (row.workspace_id, row.project_id) == (workspace_id, project_id)]

    async def get_profile_history(self, scope: ScopeContext, profile_id: str) -> list[PromptKnowledgeProfileRevision]:
        profile = await self.get_profile(scope, profile_id)
        return [self._copy(self.profile_revisions[item]) for item in self.profile_history.get(profile.profile_id, [])]

    async def revise_profile(
        self,
        scope: ScopeContext,
        profile_id: str,
        *,
        label: str,
        description: str = "",
        generic_only: bool | None = None,
        expected_checksum: str,
    ) -> PromptKnowledgeProfile:
        current = await self.get_profile(scope, profile_id)
        if current.current_checksum != expected_checksum:
            raise PromptKnowledgeConflict("Prompt Knowledge profile changed since it was read")
        next_generic = current.generic_only if generic_only is None else generic_only
        guide_ids = current.guide_ids
        revision = PromptKnowledgeProfileRevision(
            profile_revision_id=opaque_id("pkr"), profile_id=profile_id, workspace_id=current.workspace_id, project_id=current.project_id,
            revision=len(self.profile_history.get(profile_id, [])) + 1,
            parent_revision_id=current.current_revision_id, label=label, description=description, generic_only=next_generic,
            guide_ids=guide_ids, checksum=body_digest({"label": label, "description": description, "generic_only": next_generic, "guide_ids": list(guide_ids)}),
        )
        updated = current.model_copy(update={"label": label, "description": description, "generic_only": next_generic, "current_revision_id": revision.profile_revision_id, "current_checksum": revision.checksum, "updated_at": _now()})
        async with self._lock:
            self.profile_revisions[revision.profile_revision_id] = revision
            self.profile_history.setdefault(profile_id, []).append(revision.profile_revision_id)
            self.profiles[profile_id] = updated
        return self._copy(updated)

    async def create_guide(
        self,
        scope: ScopeContext,
        profile_id: str,
        *,
        content: str,
        model_id: str | None = None,
        generic_only: bool = False,
        guide_id: str | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> PromptGuide:
        profile = await self.get_profile(scope, profile_id)
        if profile.generic_only and not generic_only:
            raise PromptKnowledgeConflict("generic-only profile cannot contain a model-specific guide")
        stable_id = guide_id or opaque_id("pgg")
        if guide_id is not None:
            _check_opaque(guide_id, _GUIDE_ID, "guide_id")
            if guide_id in self.guides:
                raise PromptKnowledgeConflict("guide_id already exists")
        provenance_value = dict(provenance or {"source": "operator-authored", "profile_id": profile_id})
        revision = PromptGuideRevision(
            guide_revision_id=opaque_id("pgr"), guide_id=stable_id, profile_id=profile_id,
            workspace_id=profile.workspace_id, project_id=profile.project_id, revision=1,
            model_id=model_id, generic_only=generic_only, content=content,
            checksum=_guide_checksum(guide_id=stable_id, profile_id=profile_id, model_id=model_id, generic_only=generic_only, content=content, provenance=provenance_value),
            provenance=provenance_value,
        )
        guide = PromptGuide(
            guide_id=stable_id, profile_id=profile_id, workspace_id=profile.workspace_id, project_id=profile.project_id,
            model_id=model_id, generic_only=generic_only, current_revision_id=revision.guide_revision_id,
            current_checksum=revision.checksum, revision=1,
        )
        async with self._lock:
            self.guides[stable_id] = guide
            self.guide_revisions[revision.guide_revision_id] = revision
            self.guide_history[stable_id] = [revision.guide_revision_id]
            # Guide membership is part of the profile's immutable revision
            # lineage.  Never mutate only the profile projection: readers
            # must be able to reproduce the exact guide set from the pinned
            # profile revision/checksum used by an LLM job.
            next_guide_ids = (*profile.guide_ids, stable_id)
            profile_revision = PromptKnowledgeProfileRevision(
                profile_revision_id=opaque_id("pkr"),
                profile_id=profile.profile_id,
                workspace_id=profile.workspace_id,
                project_id=profile.project_id,
                revision=len(self.profile_history.get(profile.profile_id, [])) + 1,
                parent_revision_id=profile.current_revision_id,
                label=profile.label,
                description=profile.description,
                generic_only=profile.generic_only,
                guide_ids=next_guide_ids,
                checksum=body_digest({"label": profile.label, "description": profile.description, "generic_only": profile.generic_only, "guide_ids": list(next_guide_ids)}),
            )
            updated_profile = profile.model_copy(update={"guide_ids": next_guide_ids, "current_revision_id": profile_revision.profile_revision_id, "current_checksum": profile_revision.checksum, "updated_at": _now()})
            self.profile_revisions[profile_revision.profile_revision_id] = profile_revision
            self.profile_history.setdefault(profile.profile_id, []).append(profile_revision.profile_revision_id)
            self.profiles[profile_id] = updated_profile
            self._remember(guide, scope)
        return self._copy(guide)

    async def get_guide(self, scope: ScopeContext, guide_id: str) -> PromptGuide:
        guide = self.guides.get(guide_id)
        if guide is None:
            raise PromptKnowledgeNotFound("Prompt Guide not found")
        self._check_scope(scope, guide.workspace_id, guide.project_id)
        return self._copy(guide)

    async def get_guide_revision(self, scope: ScopeContext, guide_revision_id: str) -> PromptGuideRevision:
        revision = self.guide_revisions.get(guide_revision_id)
        if revision is None:
            raise PromptKnowledgeNotFound("Prompt Guide revision not found")
        self._check_scope(scope, revision.workspace_id, revision.project_id)
        return self._copy(revision)

    async def list_guides(self, scope: ScopeContext, profile_id: str | None = None) -> list[PromptGuide]:
        workspace_id, project_id = _scope_key(scope)
        if profile_id is not None:
            await self.get_profile(scope, profile_id)
        return [self._copy(row) for row in self.guides.values() if (row.workspace_id, row.project_id) == (workspace_id, project_id) and (profile_id is None or row.profile_id == profile_id)]

    async def get_guide_history(self, scope: ScopeContext, guide_id: str) -> list[PromptGuideRevision]:
        guide = await self.get_guide(scope, guide_id)
        return [self._copy(self.guide_revisions[item]) for item in self.guide_history.get(guide.guide_id, [])]

    async def revise_guide(
        self,
        scope: ScopeContext,
        guide_id: str,
        *,
        content: str,
        expected_checksum: str,
        provenance: Mapping[str, Any] | None = None,
    ) -> PromptGuide:
        current = await self.get_guide(scope, guide_id)
        if current.current_checksum != expected_checksum:
            raise PromptKnowledgeConflict("Prompt Guide changed since it was read")
        previous = await self.get_guide_revision(scope, current.current_revision_id)
        provenance_value = dict(provenance or previous.provenance)
        revision = PromptGuideRevision(
            guide_revision_id=opaque_id("pgr"), guide_id=current.guide_id, profile_id=current.profile_id,
            workspace_id=current.workspace_id, project_id=current.project_id, revision=current.revision + 1,
            parent_revision_id=current.current_revision_id, model_id=current.model_id, generic_only=current.generic_only,
            content=content, checksum=_guide_checksum(guide_id=current.guide_id, profile_id=current.profile_id, model_id=current.model_id, generic_only=current.generic_only, content=content, provenance=provenance_value), provenance=provenance_value,
        )
        updated = current.model_copy(update={"current_revision_id": revision.guide_revision_id, "current_checksum": revision.checksum, "revision": revision.revision, "updated_at": _now()})
        async with self._lock:
            self.guide_revisions[revision.guide_revision_id] = revision
            self.guide_history.setdefault(guide_id, []).append(revision.guide_revision_id)
            self.guides[guide_id] = updated
        return self._copy(updated)

    async def resolve_guide(
        self,
        scope: ScopeContext,
        profile_id: str,
        *,
        model_id: str | None = None,
        generic_only: bool = False,
        guide_id: str | None = None,
        guide_revision_id: str | None = None,
        guide_checksum: str | None = None,
    ) -> PromptGuideLineage:
        profile = await self.get_profile(scope, profile_id)
        if guide_revision_id is not None:
            revision = await self.get_guide_revision(scope, guide_revision_id)
            if revision.profile_id != profile_id:
                raise ScopeViolation("guide revision does not belong to the requested profile")
            guide = await self.get_guide(scope, revision.guide_id)
            if guide_id is not None and guide_id != guide.guide_id:
                raise PromptKnowledgeConflict("guide id does not match guide revision")
            if guide_checksum is not None and guide_checksum != revision.checksum:
                raise PromptKnowledgeConflict("guide checksum does not match guide revision")
            if generic_only and not revision.generic_only:
                raise PromptKnowledgeConflict("generic-only request cannot use a model-specific guide")
            if not generic_only and revision.generic_only is False and model_id and revision.model_id != model_id:
                raise PromptKnowledgeConflict("guide revision targets a different model")
        else:
            guides = [row for row in self.guides.values() if row.profile_id == profile_id and (row.workspace_id, row.project_id) == _scope_key(scope)]
            if generic_only or profile.generic_only:
                candidates = [row for row in guides if row.generic_only]
            elif model_id:
                exact = [row for row in guides if not row.generic_only and row.model_id == model_id]
                candidates = exact or [row for row in guides if row.generic_only]
            else:
                candidates = [row for row in guides if row.generic_only]
            if not candidates:
                raise PromptKnowledgeNotFound("no Prompt Guide matches the requested profile/model")
            guide = sorted(candidates, key=lambda row: (row.revision, row.guide_id), reverse=True)[0]
            if guide_id is not None and guide_id != guide.guide_id:
                raise PromptKnowledgeConflict("guide id is not the server-selected guide")
            revision = await self.get_guide_revision(scope, guide.current_revision_id)
            if guide_checksum is not None and guide_checksum != revision.checksum:
                raise PromptKnowledgeConflict("guide checksum does not match the server-selected revision")
        return PromptGuideLineage(
            profile_id=profile.profile_id,
            guide_id=guide.guide_id,
            guide_revision_id=revision.guide_revision_id,
            guide_checksum=revision.checksum,
            model_id=revision.model_id,
            generic_only=revision.generic_only,
            provenance={**revision.provenance, "profile_revision_id": profile.current_revision_id, "resolved_at": _now().isoformat()},
        )

    async def resolve_for_request(self, scope: ScopeContext, request: Any) -> PromptGuideLineage | None:
        profile_id = getattr(request, "knowledge_profile_id", None) or getattr(request, "prompt_knowledge_profile_id", None)
        if profile_id is None:
            explicit = any(getattr(request, name, None) is not None for name in ("guide_id", "guide_revision_id", "guide_checksum"))
            if explicit:
                raise PromptKnowledgeConflict("guide lineage requires a knowledge_profile_id")
            return None
        return await self.resolve_guide(
            scope,
            profile_id,
            model_id=getattr(request, "model_id", None),
            generic_only=bool(getattr(request, "generic_only", False)),
            guide_id=getattr(request, "guide_id", None),
            guide_revision_id=getattr(request, "guide_revision_id", None),
            guide_checksum=getattr(request, "guide_checksum", None),
        )


# Concise aliases used by API/domain integrations and external contract tests.
PromptKnowledgeStore = InMemoryPromptKnowledgeStore
PromptKnowledgeGuide = PromptGuide
PromptKnowledgeGuideRevision = PromptGuideRevision


__all__ = [
    "InMemoryPromptKnowledgeStore",
    "PromptKnowledgeStore",
    "PromptKnowledgeError",
    "PromptKnowledgeNotFound",
    "PromptKnowledgeConflict",
    "PromptKnowledgeProfile",
    "PromptKnowledgeProfileRevision",
    "PromptGuide",
    "PromptKnowledgeGuide",
    "PromptGuideRevision",
    "PromptKnowledgeGuideRevision",
    "PromptGuideLineage",
]
