"""Creative Memory / Generation Experience Memory domain.

The authority is raw evidence.  Scores and lessons are derived projections and
can be invalidated when their sources are corrected or deprecated.  Existing
Run/OutputVersion/Preset/Prompt Component identities are referenced, never
copied into a parallel generation history.
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .domain import ScopeContext, opaque_id


class CreativeMemoryError(Exception):
    pass


class CreativeMemoryNotFound(CreativeMemoryError):
    pass


class CreativeMemoryConflict(CreativeMemoryError):
    pass


class EvaluatorType(StrEnum):
    HUMAN_EXPLICIT = "human_explicit"
    HUMAN_PAIRWISE = "human_pairwise"
    HUMAN_IMPLICIT = "human_implicit"
    LLM = "llm"
    AUTOMATIC = "automatic"


class Verdict(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    MIXED = "mixed"
    NEUTRAL = "neutral"
    REJECTED = "rejected"
    ACCEPTED = "accepted"


class MemoryScopeKind(StrEnum):
    GENERAL = "general"
    MODEL = "model"
    WORKFLOW = "workflow"
    PROJECT = "project"
    USER = "user"
    CHARACTER = "character"
    MODALITY = "modality"


class EvidenceQuality(StrEnum):
    OBSERVATIONAL = "observational"
    REPEATED_OBSERVATIONAL = "repeated_observational"
    PAIRWISE = "pairwise"
    CONTROLLED_LIKE = "controlled_like"


class EvidenceStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    DEPRECATED = "deprecated"


class LessonStatus(StrEnum):
    ACTIVE = "active"
    STALE = "stale"
    DEPRECATED = "deprecated"


class Preference(StrEnum):
    A = "a"
    B = "b"
    TIE = "tie"


def utc_now() -> datetime:
    return datetime.now(UTC)


def canonical_concept(value: str) -> str:
    value = value.strip().lower().replace("/", "_").replace("-", "_")
    value = re.sub(r"[^a-z0-9_\s]+", "", value)
    value = re.sub(r"[\s_]+", "_", value).strip("_")
    if not value:
        raise ValueError("canonical concept cannot be empty")
    return value[:160]


class MemoryScope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: MemoryScopeKind = MemoryScopeKind.GENERAL
    ref_id: str | None = Field(default=None, max_length=176)

    @model_validator(mode="after")
    def validate_ref(self) -> MemoryScope:
        if self.kind == MemoryScopeKind.GENERAL and self.ref_id is not None:
            raise ValueError("general scope cannot carry ref_id")
        if self.kind != MemoryScopeKind.GENERAL and not self.ref_id:
            raise ValueError("scoped memory requires ref_id")
        return self


class EvaluationScope(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["whole_output", "character", "object", "region", "shot", "scene", "time_range", "frame_range"] = "whole_output"
    ref: str | None = Field(default=None, max_length=256)
    start: float | None = None
    end: float | None = None

    @model_validator(mode="after")
    def validate_range(self) -> EvaluationScope:
        if self.kind in {"time_range", "frame_range"} and (self.start is None or self.end is None or self.end < self.start):
            raise ValueError("range scope requires ordered start/end")
        return self


class FacetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str = Field(min_length=1, max_length=160)
    canonical: str | None = Field(default=None, max_length=160)
    description: str = Field(default="", max_length=4000)
    synonyms: tuple[str, ...] = Field(default=(), max_length=32)
    related: tuple[str, ...] = Field(default=(), max_length=32)
    category: str | None = Field(default=None, max_length=120)

    @model_validator(mode="after")
    def normalized(self) -> FacetInput:
        self.label = self.label.strip()
        self.canonical = canonical_concept(self.canonical or self.label)
        self.description = self.description.strip()
        self.synonyms = tuple(dict.fromkeys(x.strip() for x in self.synonyms if x.strip()))
        self.related = tuple(dict.fromkeys(canonical_concept(x) for x in self.related if x.strip()))
        if self.category:
            self.category = canonical_concept(self.category)
        return self


class GoalInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=240)
    description: str = Field(default="", max_length=8000)
    modality: Literal["image", "video", "mixed"] = "image"
    facets: tuple[FacetInput, ...] = Field(default=(), max_length=64)
    status: Literal["active", "accepted", "rejected", "archived"] = "active"


class InterventionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal[
        "positive_prompt_fragment", "negative_prompt_fragment", "prompt_component_revision",
        "preset_revision", "model", "workflow", "lora", "sampler", "cfg", "steps",
        "denoise", "seed_strategy", "reference_strategy", "control", "camera_instruction",
        "generation_setting", "other"
    ]
    semantic_concept: str = Field(min_length=1, max_length=160)
    exact_text: str | None = Field(default=None, max_length=8000)
    canonical_ref_type: str | None = Field(default=None, max_length=80)
    canonical_ref_id: str | None = Field(default=None, max_length=176)
    snapshot: dict[str, Any] = Field(default_factory=dict, max_length=64)

    @field_validator("semantic_concept")
    @classmethod
    def concept(cls, value: str) -> str:
        return canonical_concept(value)

    @model_validator(mode="after")
    def ref_pair(self) -> InterventionInput:
        if bool(self.canonical_ref_type) != bool(self.canonical_ref_id):
            raise ValueError("canonical ref type/id must be supplied together")
        return self


class AttemptInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal_id: str
    parent_attempt_id: str | None = None
    run_id: str | None = None
    output_version_id: str | None = None
    modality: Literal["image", "video"]
    final_prompt_snapshot: str = Field(default="", max_length=64000)
    negative_prompt_snapshot: str = Field(default="", max_length=64000)
    context: dict[str, Any] = Field(default_factory=dict, max_length=128)
    intervention_ids: tuple[str, ...] = Field(default=(), max_length=128)
    used_memory_ids: tuple[str, ...] = Field(default=(), max_length=128)
    exploration_intervention_ids: tuple[str, ...] = Field(default=(), max_length=128)
    intervention_sources: dict[str, Literal["user", "memory", "assistant", "preset", "prompt_library", "exploration"]] = Field(default_factory=dict, max_length=128)

    @model_validator(mode="after")
    def validate_intervention_sources(self) -> AttemptInput:
        known = set(self.intervention_ids)
        if not set(self.intervention_sources).issubset(known):
            raise ValueError("intervention source keys must be linked intervention ids")
        if not set(self.exploration_intervention_ids).issubset(known):
            raise ValueError("exploration interventions must be linked intervention ids")
        return self


class ParsedClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facet: FacetInput
    verdict: Verdict
    text: str = Field(default="", max_length=4000)
    desired_change: str | None = Field(default=None, max_length=2000)
    confidence: float = Field(default=1.0, ge=0, le=1)
    intervention_ids: tuple[str, ...] = Field(default=(), max_length=64)
    evaluation_scope: EvaluationScope = Field(default_factory=EvaluationScope)


class FeedbackInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal_id: str
    attempt_id: str | None = None
    raw_text: str = Field(min_length=1, max_length=32000)
    evaluator_type: EvaluatorType = EvaluatorType.HUMAN_EXPLICIT
    claims: tuple[ParsedClaimInput, ...] = Field(default=(), max_length=64)
    parser_provider: str | None = Field(default=None, max_length=80)
    parser_model: str | None = Field(default=None, max_length=160)
    parser_revision: str | None = Field(default=None, max_length=160)
    parser_confidence: float | None = Field(default=None, ge=0, le=1)
    evidence_quality: EvidenceQuality = EvidenceQuality.OBSERVATIONAL


class PairwiseFacetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    facet: FacetInput
    preference: Preference
    note: str = Field(default="", max_length=4000)


class PairwiseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal_id: str
    attempt_a_id: str
    attempt_b_id: str
    output_a_version_id: str | None = None
    output_b_version_id: str | None = None
    overall: Preference | None = None
    facets: tuple[PairwiseFacetInput, ...] = Field(default=(), max_length=64)
    free_text: str = Field(default="", max_length=16000)
    quality: EvidenceQuality = EvidenceQuality.PAIRWISE
    controlled_conditions: dict[str, Any] = Field(default_factory=dict, max_length=64)


class RetrievalContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    goal_id: str | None = None
    query: str = Field(default="", max_length=8000)
    facets: tuple[str, ...] = Field(default=(), max_length=64)
    modality: Literal["image", "video", "mixed"] | None = None
    model: str | None = Field(default=None, max_length=176)
    workflow: str | None = Field(default=None, max_length=176)
    character: str | None = Field(default=None, max_length=176)
    reference_strategy: str | None = Field(default=None, max_length=240)
    settings: dict[str, Any] = Field(default_factory=dict, max_length=64)
    limit: int = Field(default=24, ge=1, le=100)

    @field_validator("facets")
    @classmethod
    def normalize_facets(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(canonical_concept(item) for item in value if item.strip()))


class PromptCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    kind: Literal["proven", "variation", "explore"]
    title: str
    prompt_fragment: str
    rationale: str
    evidence_ids: tuple[str, ...] = ()
    lesson_ids: tuple[str, ...] = ()
    intervention_ids: tuple[str, ...] = ()


class CreativeMemoryStore(Protocol):
    async def create_goal(self, scope: ScopeContext, data: GoalInput) -> Mapping[str, Any]: ...
    async def get_goal(self, scope: ScopeContext, goal_id: str) -> Mapping[str, Any]: ...
    async def list_goals(self, scope: ScopeContext) -> list[Mapping[str, Any]]: ...
    async def create_intervention(self, scope: ScopeContext, data: InterventionInput) -> Mapping[str, Any]: ...
    async def link_attempt(self, scope: ScopeContext, data: AttemptInput) -> Mapping[str, Any]: ...
    async def record_feedback(self, scope: ScopeContext, data: FeedbackInput, *, supersedes_id: str | None = None) -> Mapping[str, Any]: ...
    async def record_pairwise(self, scope: ScopeContext, data: PairwiseInput) -> Mapping[str, Any]: ...
    async def update_attribution(self, scope: ScopeContext, attribution_id: str, *, direction: Verdict | None = None, confidence: float | None = None, status: str | None = None) -> Mapping[str, Any]: ...
    async def retrieve(self, scope: ScopeContext, context: RetrievalContext) -> Mapping[str, Any]: ...


class InMemoryCreativeMemoryStore:
    """Deterministic reference implementation used by tests/dev.

    The PostgreSQL adapter mirrors these semantics; this store is deliberately
    rich enough to exercise cross-goal retrieval and invalidation without a DB.
    """

    def __init__(self) -> None:
        self.goals: dict[str, dict[str, Any]] = {}
        self.concepts: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.goal_facets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.interventions: dict[str, dict[str, Any]] = {}
        self.attempts: dict[str, dict[str, Any]] = {}
        self.feedback: dict[str, dict[str, Any]] = {}
        self.claims: dict[str, dict[str, Any]] = {}
        self.evaluations: dict[str, dict[str, Any]] = {}
        self.evidence: dict[str, dict[str, Any]] = {}
        self.attributions: dict[str, dict[str, Any]] = {}
        self.lessons: dict[str, dict[str, Any]] = {}
        self.pairwise: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _scope_key(scope: ScopeContext) -> tuple[str, str]:
        if not scope.project_id:
            raise CreativeMemoryError("Creative Memory requires project scope")
        return scope.workspace_id, scope.project_id

    def _owned(self, scope: ScopeContext, row: Mapping[str, Any]) -> bool:
        return (row.get("workspace_id"), row.get("project_id")) == self._scope_key(scope)

    def _require(self, scope: ScopeContext, rows: Mapping[str, dict[str, Any]], object_id: str) -> dict[str, Any]:
        row = rows.get(object_id)
        if row is None or not self._owned(scope, row):
            raise CreativeMemoryNotFound(object_id)
        return row

    def _concept(self, scope: ScopeContext, facet: FacetInput) -> dict[str, Any]:
        workspace_id, project_id = self._scope_key(scope)
        key = (workspace_id, project_id, facet.canonical or canonical_concept(facet.label))
        row = self.concepts.get(key)
        if row is None:
            row = {
                "concept_id": opaque_id("fct"), "workspace_id": workspace_id, "project_id": project_id,
                "canonical": key[-1], "label": facet.label, "description": facet.description,
                "synonyms": list(facet.synonyms), "related": list(facet.related), "category": facet.category,
                "created_at": utc_now(), "updated_at": utc_now(),
            }
            self.concepts[key] = row
        else:
            row["synonyms"] = list(dict.fromkeys([*row.get("synonyms", []), *facet.synonyms]))
            row["updated_at"] = utc_now()
        return row

    async def create_goal(self, scope: ScopeContext, data: GoalInput) -> Mapping[str, Any]:
        if not scope.can_write():
            raise CreativeMemoryError("write access required")
        workspace_id, project_id = self._scope_key(scope)
        goal_id = opaque_id("gol")
        row = {"goal_id": goal_id, "workspace_id": workspace_id, "project_id": project_id,
               "principal_id": scope.principal_id, **data.model_dump(mode="python", exclude={"facets"}),
               "created_at": utc_now(), "updated_at": utc_now(), "revision": 1}
        self.goals[goal_id] = row
        for index, facet in enumerate(data.facets):
            concept = self._concept(scope, facet)
            self.goal_facets[goal_id].append({"goal_facet_id": opaque_id("gft"), "goal_id": goal_id,
                "concept_id": concept["concept_id"], "canonical": concept["canonical"], "label": facet.label,
                "description": facet.description, "position": index, "active": True})
        return await self.get_goal(scope, goal_id)

    async def update_goal(self, scope: ScopeContext, goal_id: str, data: GoalInput) -> Mapping[str, Any]:
        row = self._require(scope, self.goals, goal_id)
        row.update(data.model_dump(mode="python", exclude={"facets"}))
        row["revision"] += 1; row["updated_at"] = utc_now()
        self.goal_facets[goal_id] = []
        for index, facet in enumerate(data.facets):
            concept = self._concept(scope, facet)
            self.goal_facets[goal_id].append({"goal_facet_id": opaque_id("gft"), "goal_id": goal_id,
                "concept_id": concept["concept_id"], "canonical": concept["canonical"], "label": facet.label,
                "description": facet.description, "position": index, "active": True})
        return await self.get_goal(scope, goal_id)

    async def get_goal(self, scope: ScopeContext, goal_id: str) -> Mapping[str, Any]:
        row = dict(self._require(scope, self.goals, goal_id))
        row["facets"] = [dict(x) for x in self.goal_facets.get(goal_id, []) if x.get("active", True)]
        return row

    async def list_goals(self, scope: ScopeContext) -> list[Mapping[str, Any]]:
        rows = [await self.get_goal(scope, k) for k, v in self.goals.items() if self._owned(scope, v)]
        return sorted(rows, key=lambda x: x["updated_at"], reverse=True)

    async def create_intervention(self, scope: ScopeContext, data: InterventionInput) -> Mapping[str, Any]:
        workspace_id, project_id = self._scope_key(scope)
        iid = opaque_id("intv")
        row = {"intervention_id": iid, "workspace_id": workspace_id, "project_id": project_id,
               "principal_id": scope.principal_id, **data.model_dump(mode="python"), "deprecated": False,
               "do_not_use": False, "created_at": utc_now(), "updated_at": utc_now()}
        self.interventions[iid] = row
        return row

    async def update_intervention(self, scope: ScopeContext, intervention_id: str, *, deprecated: bool | None = None, do_not_use: bool | None = None) -> Mapping[str, Any]:
        row = self._require(scope, self.interventions, intervention_id)
        if deprecated is not None: row["deprecated"] = deprecated
        if do_not_use is not None: row["do_not_use"] = do_not_use
        row["updated_at"] = utc_now()
        return dict(row)

    async def link_attempt(self, scope: ScopeContext, data: AttemptInput) -> Mapping[str, Any]:
        self._require(scope, self.goals, data.goal_id)
        for iid in data.intervention_ids:
            self._require(scope, self.interventions, iid)
        workspace_id, project_id = self._scope_key(scope)
        aid = opaque_id("gatt")
        row = {"attempt_id": aid, "workspace_id": workspace_id, "project_id": project_id,
               "principal_id": scope.principal_id, **data.model_dump(mode="python"), "created_at": utc_now()}
        self.attempts[aid] = row
        return row

    def _invalidate_lessons_for_evidence(self, evidence_ids: set[str]) -> None:
        for lesson in self.lessons.values():
            if evidence_ids.intersection(lesson.get("supporting_evidence_ids", ()) + lesson.get("contradictory_evidence_ids", ())):
                lesson["status"] = LessonStatus.STALE.value
                lesson["updated_at"] = utc_now()

    async def record_feedback(self, scope: ScopeContext, data: FeedbackInput, *, supersedes_id: str | None = None) -> Mapping[str, Any]:
        self._require(scope, self.goals, data.goal_id)
        if data.attempt_id:
            self._require(scope, self.attempts, data.attempt_id)
        workspace_id, project_id = self._scope_key(scope)
        old_evidence: set[str] = set()
        if supersedes_id:
            old = self._require(scope, self.feedback, supersedes_id)
            old["status"] = "superseded"
            old["superseded_at"] = utc_now()
            for claim in self.claims.values():
                if claim["feedback_id"] == supersedes_id and claim["status"] == "active":
                    claim["status"] = "superseded"
                    for ev in self.evidence.values():
                        if ev.get("claim_id") == claim["claim_id"] and ev["status"] == EvidenceStatus.ACTIVE.value:
                            ev["status"] = EvidenceStatus.SUPERSEDED.value
                            old_evidence.add(ev["evidence_id"])
            self._invalidate_lessons_for_evidence(old_evidence)
        fid = opaque_id("fbk")
        event = {"feedback_id": fid, "workspace_id": workspace_id, "project_id": project_id,
                 "principal_id": scope.principal_id, "goal_id": data.goal_id, "attempt_id": data.attempt_id,
                 "raw_text": data.raw_text, "evaluator_type": data.evaluator_type.value,
                 "parser_provider": data.parser_provider, "parser_model": data.parser_model,
                 "parser_revision": data.parser_revision, "parser_confidence": data.parser_confidence,
                 "evidence_quality": data.evidence_quality.value, "supersedes_id": supersedes_id,
                 "status": "active", "created_at": utc_now()}
        self.feedback[fid] = event
        claim_rows: list[dict[str, Any]] = []
        for parsed in data.claims:
            concept = self._concept(scope, parsed.facet)
            cid = opaque_id("clm")
            claim = {"claim_id": cid, "feedback_id": fid, "workspace_id": workspace_id, "project_id": project_id,
                     "concept_id": concept["concept_id"], "canonical": concept["canonical"],
                     "verdict": parsed.verdict.value, "text": parsed.text, "desired_change": parsed.desired_change,
                     "confidence": parsed.confidence, "intervention_ids": list(parsed.intervention_ids),
                     "evaluation_scope": parsed.evaluation_scope.model_dump(mode="json"), "status": "active",
                     "created_at": utc_now()}
            self.claims[cid] = claim; claim_rows.append(claim)
            evid = opaque_id("evid")
            evaluation_id = opaque_id("fev")
            self.evaluations[evaluation_id] = {"evaluation_id": evaluation_id, "workspace_id": workspace_id,
                "project_id": project_id, "goal_id": data.goal_id, "attempt_id": data.attempt_id,
                "feedback_id": fid, "claim_id": cid, "concept_id": concept["concept_id"], "canonical": concept["canonical"],
                "evaluator_type": data.evaluator_type.value, "verdict": parsed.verdict.value, "score": None,
                "preference": None, "text": parsed.text, "confidence": parsed.confidence,
                "evaluation_scope": parsed.evaluation_scope.model_dump(mode="json"), "status": "active", "created_at": utc_now()}
            self.evidence[evid] = {"evidence_id": evid, "workspace_id": workspace_id, "project_id": project_id,
                "goal_id": data.goal_id, "attempt_id": data.attempt_id, "feedback_id": fid, "claim_id": cid,
                "evaluation_id": evaluation_id, "concept_id": concept["concept_id"], "canonical": concept["canonical"],
                "verdict": parsed.verdict.value, "evaluator_type": data.evaluator_type.value,
                "quality": data.evidence_quality.value, "confidence": parsed.confidence, "status": EvidenceStatus.ACTIVE.value,
                "created_at": utc_now()}
            for iid in parsed.intervention_ids:
                self._require(scope, self.interventions, iid)
                hid = opaque_id("attr")
                self.attributions[hid] = {"attribution_id": hid, "workspace_id": workspace_id, "project_id": project_id,
                    "evidence_id": evid, "intervention_id": iid, "concept_id": concept["concept_id"],
                    "canonical": concept["canonical"], "direction": parsed.verdict.value,
                    "confidence": parsed.confidence, "status": "hypothesis", "created_at": utc_now()}
        return {**event, "claims": claim_rows, "invalidated_evidence_ids": sorted(old_evidence)}

    async def correct_feedback(self, scope: ScopeContext, feedback_id: str, data: FeedbackInput) -> Mapping[str, Any]:
        old = self._require(scope, self.feedback, feedback_id)
        if data.goal_id != old["goal_id"]:
            raise CreativeMemoryConflict("feedback correction cannot change goal")
        return await self.record_feedback(scope, data, supersedes_id=feedback_id)

    async def record_pairwise(self, scope: ScopeContext, data: PairwiseInput) -> Mapping[str, Any]:
        self._require(scope, self.goals, data.goal_id)
        self._require(scope, self.attempts, data.attempt_a_id); self._require(scope, self.attempts, data.attempt_b_id)
        workspace_id, project_id = self._scope_key(scope)
        pid = opaque_id("pw")
        row = {"pairwise_id": pid, "workspace_id": workspace_id, "project_id": project_id,
               "principal_id": scope.principal_id, **data.model_dump(mode="python", exclude={"facets"}),
               "facets": [], "created_at": utc_now()}
        def add_pairwise_evidence(facet: FacetInput, preference: Preference, text: str) -> tuple[dict[str, Any], str]:
            concept = self._concept(scope, facet)
            evaluation_id = opaque_id("fev"); evidence_id = opaque_id("evid")
            self.evaluations[evaluation_id] = {"evaluation_id": evaluation_id, "workspace_id": workspace_id, "project_id": project_id,
                "goal_id": data.goal_id, "attempt_id": None, "feedback_id": None, "claim_id": None, "pairwise_id": pid,
                "concept_id": concept["concept_id"], "canonical": concept["canonical"], "evaluator_type": EvaluatorType.HUMAN_PAIRWISE.value,
                "verdict": Verdict.NEUTRAL.value, "score": None, "preference": preference.value, "text": text,
                "confidence": 1.0, "evaluation_scope": EvaluationScope().model_dump(mode="json"), "status": "active", "created_at": utc_now()}
            self.evidence[evidence_id] = {"evidence_id": evidence_id, "workspace_id": workspace_id, "project_id": project_id,
                "goal_id": data.goal_id, "attempt_id": None, "feedback_id": None, "claim_id": None, "pairwise_id": pid,
                "evaluation_id": evaluation_id, "concept_id": concept["concept_id"], "canonical": concept["canonical"],
                "verdict": Verdict.NEUTRAL.value, "evaluator_type": EvaluatorType.HUMAN_PAIRWISE.value,
                "quality": data.quality.value, "confidence": 1.0, "status": EvidenceStatus.ACTIVE.value, "created_at": utc_now()}
            return concept, evidence_id
        if data.overall:
            _, row["overall_evidence_id"] = add_pairwise_evidence(FacetInput(label="Overall", canonical="overall"), data.overall, data.free_text)
        for item in data.facets:
            concept, evidence_id = add_pairwise_evidence(item.facet, item.preference, item.note or data.free_text)
            row["facets"].append({"pairwise_facet_id": opaque_id("pwf"), "concept_id": concept["concept_id"],
                                  "canonical": concept["canonical"], "label": item.facet.label,
                                  "preference": item.preference.value, "note": item.note, "evidence_id": evidence_id})
        self.pairwise[pid] = row
        return row

    async def update_attribution(self, scope: ScopeContext, attribution_id: str, *, direction: Verdict | None = None, confidence: float | None = None, status: str | None = None) -> Mapping[str, Any]:
        row = self._require(scope, self.attributions, attribution_id)
        if direction is not None:
            if direction not in {Verdict.POSITIVE, Verdict.NEGATIVE, Verdict.MIXED, Verdict.NEUTRAL}:
                raise CreativeMemoryError("attribution direction must describe an effect")
            row["direction"] = direction.value
        if confidence is not None:
            if not 0 <= confidence <= 1: raise CreativeMemoryError("attribution confidence must be in [0,1]")
            row["confidence"] = confidence
        if status is not None:
            if status not in {"hypothesis", "confirmed", "rejected", "deprecated"}:
                raise CreativeMemoryError("attribution status is invalid")
            row["status"] = status
        row["updated_at"] = utc_now()
        self._invalidate_lessons_for_evidence({row["evidence_id"]})
        return dict(row)

    async def create_lesson(self, scope: ScopeContext, *, statement: str, facet_canonicals: Iterable[str], supporting_evidence_ids: Iterable[str], contradictory_evidence_ids: Iterable[str] = (), applicable_context: Mapping[str, Any] | None = None, memory_scope: MemoryScope | None = None, provenance: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        workspace_id, project_id = self._scope_key(scope)
        supporting = tuple(dict.fromkeys(supporting_evidence_ids)); contradictory = tuple(dict.fromkeys(contradictory_evidence_ids))
        for eid in (*supporting, *contradictory): self._require(scope, self.evidence, eid)
        lid = opaque_id("les")
        row = {"lesson_id": lid, "workspace_id": workspace_id, "project_id": project_id, "principal_id": scope.principal_id,
               "statement": statement.strip(), "facet_canonicals": [canonical_concept(x) for x in facet_canonicals],
               "supporting_evidence_ids": list(supporting), "contradictory_evidence_ids": list(contradictory),
               "applicable_context": dict(applicable_context or {}), "provenance": dict(provenance or {}), "memory_scope": (memory_scope or MemoryScope()).model_dump(mode="json"),
               "confidence": self._project_confidence(supporting, contradictory), "status": LessonStatus.ACTIVE.value,
               "pinned": False, "do_not_use": False, "revision": 1, "created_at": utc_now(), "updated_at": utc_now(),
               "last_recomputed_at": utc_now()}
        self.lessons[lid] = row
        return row

    def _project_confidence(self, supporting: Iterable[str], contradictory: Iterable[str]) -> float:
        s = len(tuple(supporting)); c = len(tuple(contradictory))
        return round(s / max(1, s + c + 1), 4)

    async def update_lesson(self, scope: ScopeContext, lesson_id: str, *, statement: str | None = None, status: LessonStatus | None = None, pinned: bool | None = None, do_not_use: bool | None = None, applicable_context: Mapping[str, Any] | None = None, memory_scope: MemoryScope | None = None) -> Mapping[str, Any]:
        row = self._require(scope, self.lessons, lesson_id)
        if statement is not None: row["statement"] = statement.strip()
        if status is not None: row["status"] = status.value
        if pinned is not None: row["pinned"] = pinned
        if do_not_use is not None: row["do_not_use"] = do_not_use
        if applicable_context is not None: row["applicable_context"] = dict(applicable_context)
        if memory_scope is not None: row["memory_scope"] = memory_scope.model_dump(mode="json")
        row["revision"] += 1; row["updated_at"] = utc_now()
        return dict(row)

    def _requested_facets(self, context: RetrievalContext) -> set[str]:
        facets = set(context.facets)
        if context.goal_id:
            goal = self.goals.get(context.goal_id)
            if goal:
                facets.update(item["canonical"] for item in self.goal_facets.get(context.goal_id, []) if item.get("active", True))
        query = canonical_concept(context.query) if context.query.strip() else ""
        query_tokens = set(query.split("_"))
        for (_, _, canonical), concept in self.concepts.items():
            tokens = set(canonical.split("_")) | {str(x).lower() for x in concept.get("synonyms", [])}
            if query_tokens and query_tokens.intersection(tokens): facets.add(canonical)
        return facets

    def _context_match(self, row: Mapping[str, Any], context: RetrievalContext) -> tuple[bool, list[str]]:
        mismatches: list[str] = []
        attempt = self.attempts.get(row.get("attempt_id")) if row.get("attempt_id") else None
        attempt_ctx = (attempt or {}).get("context", {})
        for key in ("model", "workflow", "character", "reference_strategy"):
            wanted = getattr(context, key)
            observed = attempt_ctx.get(key)
            if wanted and observed and wanted != observed: mismatches.append(key)
        if context.modality and attempt and attempt.get("modality") not in {context.modality, "mixed"}: mismatches.append("modality")
        return not mismatches, mismatches

    async def retrieve(self, scope: ScopeContext, context: RetrievalContext) -> Mapping[str, Any]:
        facets = self._requested_facets(context)
        positive: list[dict[str, Any]] = []; negative: list[dict[str, Any]] = []; neutral: list[dict[str, Any]] = []
        grouped: dict[tuple[str, str], set[str]] = defaultdict(set)
        mismatches: list[dict[str, Any]] = []
        for ev in self.evidence.values():
            if not self._owned(scope, ev) or ev["status"] != EvidenceStatus.ACTIVE.value: continue
            if facets and ev["canonical"] not in facets: continue
            attempt = self.attempts.get(ev.get("attempt_id")) if ev.get("attempt_id") else None
            ok, diff = self._context_match(ev, context)
            if not ok:
                mismatches.append({"evidence_id": ev["evidence_id"], "facet": ev["canonical"], "mismatch": diff})
            attrs = [a for a in self.attributions.values() if a["evidence_id"] == ev["evidence_id"] and a.get("status") in {"hypothesis", "confirmed"}]
            usable: list[tuple[dict[str, Any], dict[str, Any]]] = []
            for attr in attrs:
                intervention = self.interventions.get(attr["intervention_id"])
                if not intervention or intervention.get("deprecated") or intervention.get("do_not_use"):
                    continue
                usable.append((attr, intervention))
            projections: list[tuple[str | None, dict[str, Any] | None]] = [
                (intervention["intervention_id"], intervention) for _, intervention in usable
            ] or [(None, None)]
            for intervention_id, intervention in projections:
                item = {"evidence_id": ev["evidence_id"], "facet": ev["canonical"], "verdict": ev["verdict"],
                        "intervention_id": intervention_id, "intervention": intervention,
                        "confidence": ev["confidence"], "quality": ev["quality"], "evaluator_type": ev.get("evaluator_type"), "context_match": ok, "context_mismatch": diff,
                        "source_goal_id": ev["goal_id"], "source_attempt_id": ev["attempt_id"],
                        "source_run_id": (attempt or {}).get("run_id"), "source_output_version_id": (attempt or {}).get("output_version_id")}
                grouped[(ev["canonical"], intervention_id or "__facet__")].add(ev["verdict"])
                if ev["verdict"] == Verdict.POSITIVE.value: positive.append(item)
                elif ev["verdict"] == Verdict.NEGATIVE.value: negative.append(item)
                else: neutral.append(item)
        contradictory_keys = {key for key, values in grouped.items() if Verdict.POSITIVE.value in values and Verdict.NEGATIVE.value in values}
        contradictory = [item for item in positive + negative if (item["facet"], item.get("intervention_id") or "__facet__") in contradictory_keys]
        lessons = []
        for lesson in self.lessons.values():
            if not self._owned(scope, lesson) or lesson["status"] != LessonStatus.ACTIVE.value or lesson.get("do_not_use"): continue
            if facets and not facets.intersection(lesson.get("facet_canonicals", [])): continue
            lessons.append(dict(lesson))
        key = lambda item: (not item["context_match"], -float(item.get("confidence") or 0), item["evidence_id"], item.get("intervention_id") or "")
        positive.sort(key=key); negative.sort(key=key)
        missing = sorted(facets - {item["facet"] for item in positive + negative + neutral})
        return {"facets": sorted(facets), "positive": positive[:context.limit], "negative": negative[:context.limit],
                "mixed_or_contradictory": contradictory[:context.limit], "lessons": lessons[:context.limit],
                "context_mismatch": mismatches[:context.limit], "unconfirmed_facets": missing}

    async def generate_candidates(self, scope: ScopeContext, context: RetrievalContext) -> list[PromptCandidate]:
        result = await self.retrieve(scope, context)
        positive = result["positive"]; negative = result["negative"]
        proven = next((item for item in positive if item.get("intervention")), None)
        caution = negative[0] if negative else None
        used_evidence = tuple(dict.fromkeys(x["evidence_id"] for x in positive[:3]))
        used_lessons = tuple(x["lesson_id"] for x in result["lessons"][:3])
        fragment = ""
        intervention_ids: tuple[str, ...] = ()
        if proven:
            iv = proven["intervention"]
            fragment = iv.get("exact_text") or iv.get("semantic_concept") or proven["facet"]
            intervention_ids = (iv["intervention_id"],)
        caution_text = ""
        if caution:
            caution_intervention = caution.get("intervention")
            caution_text = (
                f" Avoid repeating {caution_intervention.get('exact_text') or caution_intervention.get('semantic_concept')}."
                if caution_intervention
                else f" Negative Human Evidence exists for {caution['facet']}; no specific causal Intervention is confirmed."
            )
        return [
            PromptCandidate(kind="proven", title="Proven", prompt_fragment=fragment or "Use the strongest relevant established direction.", rationale=f"Uses relevant positive human evidence.{caution_text}", evidence_ids=used_evidence, lesson_ids=used_lessons, intervention_ids=intervention_ids),
            PromptCandidate(kind="variation", title="Variation", prompt_fragment=(fragment + ", with a controlled wording variation").strip(", ") if fragment else "Try a controlled variation of the best-supported direction.", rationale="Keeps supported semantics while varying wording so the system does not overfit a single phrase.", evidence_ids=used_evidence, lesson_ids=used_lessons, intervention_ids=intervention_ids),
            PromptCandidate(kind="explore", title="Explore", prompt_fragment="Introduce one novel intervention for an unconfirmed facet while keeping other conditions stable.", rationale="Exploration candidate intentionally tests an unconfirmed area instead of permanently exploiting historical winners.", evidence_ids=(), lesson_ids=(), intervention_ids=()),
        ]

    async def memory_detail(self, scope: ScopeContext, intervention_id: str) -> Mapping[str, Any]:
        intervention = dict(self._require(scope, self.interventions, intervention_id))
        attrs = [a for a in self.attributions.values() if a["intervention_id"] == intervention_id and self._owned(scope, a)]
        evidence = [dict(self.evidence[a["evidence_id"]]) for a in attrs if a["evidence_id"] in self.evidence]
        return {"intervention": intervention, "evidence": evidence, "attributions": [dict(a) for a in attrs],
                "positive_count": sum(e["verdict"] == Verdict.POSITIVE.value and e["status"] == EvidenceStatus.ACTIVE.value for e in evidence),
                "negative_count": sum(e["verdict"] == Verdict.NEGATIVE.value and e["status"] == EvidenceStatus.ACTIVE.value for e in evidence),
                "contradictory": any(e["verdict"] == Verdict.POSITIVE.value for e in evidence) and any(e["verdict"] == Verdict.NEGATIVE.value for e in evidence)}

    async def list_lessons(self, scope: ScopeContext) -> list[Mapping[str, Any]]:
        return [dict(x) for x in self.lessons.values() if self._owned(scope, x)]

    async def list_feedback(self, scope: ScopeContext, goal_id: str | None = None) -> list[Mapping[str, Any]]:
        rows = []
        for source in self.feedback.values():
            if not self._owned(scope, source) or (goal_id is not None and source["goal_id"] != goal_id):
                continue
            row = dict(source)
            row["claims"] = [
                dict(claim) for claim in self.claims.values()
                if claim.get("feedback_id") == source["feedback_id"] and self._owned(scope, claim)
            ]
            rows.append(row)
        return sorted(rows, key=lambda x: x["created_at"], reverse=True)
