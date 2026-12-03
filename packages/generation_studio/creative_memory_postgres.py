"""Durable PostgreSQL adapter for Creative Memory.

The adapter keeps raw feedback/evidence authoritative and derives retrieval at
read time.  It never copies Run/OutputVersion/Preset/Prompt Component data;
canonical identifiers are referenced through scoped FKs or typed opaque refs.
"""
from __future__ import annotations

# SQLAlchemy transaction scopes are intentionally nested for explicit session/transaction ownership.
# ruff: noqa: SIM117
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select, update

from .creative_memory import (
    AttemptInput,
    CreativeMemoryConflict,
    CreativeMemoryError,
    CreativeMemoryNotFound,
    EvaluationScope,
    EvaluatorType,
    EvidenceStatus,
    FacetInput,
    FeedbackInput,
    GoalInput,
    InterventionInput,
    LessonStatus,
    MemoryScope,
    PairwiseInput,
    Preference,
    PromptCandidate,
    RetrievalContext,
    Verdict,
    canonical_concept,
)
from .domain import MembershipRole, ScopeContext, opaque_id
from .models import (
    CreativeMemoryAttemptInterventionRecord as AttemptIntervention,
)
from .models import (
    CreativeMemoryAttemptRecord as Attempt,
)
from .models import (
    CreativeMemoryAttributionRecord as Attribution,
)
from .models import (
    CreativeMemoryClaimInterventionRecord as ClaimIntervention,
)
from .models import (
    CreativeMemoryEvidenceRecord as Evidence,
)
from .models import (
    CreativeMemoryFacetConceptRecord as FacetConcept,
)
from .models import (
    CreativeMemoryFacetEvaluationRecord as FacetEvaluation,
)
from .models import (
    CreativeMemoryFeedbackClaimRecord as FeedbackClaim,
)
from .models import (
    CreativeMemoryFeedbackEventRecord as FeedbackEvent,
)
from .models import (
    CreativeMemoryGoalFacetRecord as GoalFacet,
)
from .models import (
    CreativeMemoryGoalRecord as Goal,
)
from .models import (
    CreativeMemoryInterventionRecord as Intervention,
)
from .models import (
    CreativeMemoryLessonEvidenceRecord as LessonEvidence,
)
from .models import (
    CreativeMemoryLessonFacetRecord as LessonFacet,
)
from .models import (
    CreativeMemoryLessonRecord as Lesson,
)
from .models import (
    CreativeMemoryPairwiseFacetRecord as PairwiseFacet,
)
from .models import (
    CreativeMemoryPairwiseRecord as Pairwise,
)
from .models import (
    OutputVersion,
    Run,
)


def _utc() -> datetime:
    return datetime.now(UTC)


def _scope(scope: ScopeContext) -> tuple[str, str, str]:
    if not scope.project_id:
        raise CreativeMemoryError("Creative Memory requires project scope")
    return scope.workspace_id, scope.project_id, scope.principal_id


def _write(scope: ScopeContext) -> tuple[str, str, str]:
    if scope.role not in {MembershipRole.OWNER, MembershipRole.ADMIN, MembershipRole.EDITOR}:
        raise CreativeMemoryError("Creative Memory mutation requires editor access")
    return _scope(scope)


def _row(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    return {column.name: getattr(value, column.name) for column in value.__table__.columns}


class PostgresCreativeMemoryStore:
    is_fake = False

    def __init__(self, session_factory: Any, *, session: Any | None = None) -> None:
        if session_factory is None and session is None:
            raise CreativeMemoryError("Creative Memory PostgreSQL store is not configured")
        self.session_factory = session_factory
        self._session = session

    @asynccontextmanager
    async def _sessions(self):
        if self._session is not None:
            yield self._session
            return
        candidate = self.session_factory() if callable(self.session_factory) else self.session_factory
        if hasattr(candidate, "__aenter__"):
            async with candidate as session:
                yield session
        else:
            yield candidate

    @staticmethod
    def _project_scope(query: Any, model: Any, scope: ScopeContext) -> Any:
        w, p, _ = _scope(scope)
        return query.where(model.workspace_id == w, model.project_id == p)

    async def _one(self, session: Any, model: Any, scope: ScopeContext, object_id: str, *, lock: bool = False) -> Any:
        q = self._project_scope(select(model).where(model.id == object_id), model, scope)
        if lock:
            q = q.with_for_update()
        value = await session.scalar(q)
        if value is None:
            raise CreativeMemoryNotFound(object_id)
        return value

    async def _concept(self, session: Any, scope: ScopeContext, facet: FacetInput) -> FacetConcept:
        w, p, _ = _scope(scope)
        canonical = facet.canonical or canonical_concept(facet.label)
        value = await session.scalar(select(FacetConcept).where(
            FacetConcept.workspace_id == w, FacetConcept.project_id == p, FacetConcept.canonical == canonical))
        if value is None:
            value = FacetConcept(id=opaque_id("fct"), workspace_id=w, project_id=p, canonical=canonical,
                label=facet.label, description=facet.description, synonyms=list(facet.synonyms), related=list(facet.related),
                category=facet.category, updated_at=_utc())
            session.add(value); await session.flush()
        else:
            value.synonyms = list(dict.fromkeys([*(value.synonyms or []), *facet.synonyms]))
            if not value.description and facet.description: value.description = facet.description
            value.updated_at = _utc()
        return value

    async def create_goal(self, scope: ScopeContext, data: GoalInput) -> Mapping[str, Any]:
        w, p, principal = _write(scope)
        async with self._sessions() as session:
            async with session.begin():
                goal = Goal(id=opaque_id("gol"), workspace_id=w, project_id=p, principal_id=principal,
                    title=data.title, description=data.description, modality=data.modality, status=data.status,
                    revision=1, updated_at=_utc())
                session.add(goal); await session.flush()
                for index, facet in enumerate(data.facets):
                    concept = await self._concept(session, scope, facet)
                    session.add(GoalFacet(id=opaque_id("gft"), workspace_id=w, project_id=p, goal_id=goal.id,
                        concept_id=concept.id, raw_label=facet.label, description=facet.description, position=index, active=True))
                await session.flush()
                goal_id = goal.id
        return await self.get_goal(scope, goal_id)

    async def update_goal(self, scope: ScopeContext, goal_id: str, data: GoalInput) -> Mapping[str, Any]:
        _write(scope); w, p, _ = _scope(scope)
        async with self._sessions() as session:
            async with session.begin():
                goal = await self._one(session, Goal, scope, goal_id, lock=True)
                goal.title, goal.description, goal.modality, goal.status = data.title, data.description, data.modality, data.status
                goal.revision += 1; goal.updated_at = _utc()
                await session.execute(update(GoalFacet).where(GoalFacet.workspace_id == w, GoalFacet.project_id == p,
                    GoalFacet.goal_id == goal_id, GoalFacet.active.is_(True)).values(active=False))
                for index, facet in enumerate(data.facets):
                    concept = await self._concept(session, scope, facet)
                    session.add(GoalFacet(id=opaque_id("gft"), workspace_id=w, project_id=p, goal_id=goal_id,
                        concept_id=concept.id, raw_label=facet.label, description=facet.description, position=index, active=True))
        return await self.get_goal(scope, goal_id)

    async def get_goal(self, scope: ScopeContext, goal_id: str) -> Mapping[str, Any]:
        async with self._sessions() as session:
            goal = await self._one(session, Goal, scope, goal_id)
            q = select(GoalFacet, FacetConcept).join(FacetConcept,
                (FacetConcept.id == GoalFacet.concept_id) & (FacetConcept.workspace_id == GoalFacet.workspace_id) & (FacetConcept.project_id == GoalFacet.project_id)
            ).where(GoalFacet.workspace_id == goal.workspace_id, GoalFacet.project_id == goal.project_id,
                    GoalFacet.goal_id == goal.id, GoalFacet.active.is_(True)).order_by(GoalFacet.position)
            facets = []
            for gf, concept in (await session.execute(q)).all():
                facets.append({"goal_facet_id": gf.id, "concept_id": concept.id, "canonical": concept.canonical,
                    "label": gf.raw_label, "description": gf.description, "synonyms": list(concept.synonyms or []),
                    "related": list(concept.related or []), "category": concept.category, "position": gf.position, "active": gf.active})
            result = _row(goal); result["goal_id"] = result.pop("id"); result["facets"] = facets
            return result

    async def list_goals(self, scope: ScopeContext) -> list[Mapping[str, Any]]:
        w, p, _ = _scope(scope)
        async with self._sessions() as session:
            ids = list((await session.scalars(select(Goal.id).where(Goal.workspace_id == w, Goal.project_id == p).order_by(Goal.updated_at.desc()))).all())
        return [await self.get_goal(scope, value) for value in ids]

    async def create_intervention(self, scope: ScopeContext, data: InterventionInput) -> Mapping[str, Any]:
        w, p, principal = _write(scope)
        async with self._sessions() as session:
            async with session.begin():
                value = Intervention(id=opaque_id("intv"), workspace_id=w, project_id=p, principal_id=principal,
                    kind=data.kind, semantic_concept=data.semantic_concept, exact_text=data.exact_text,
                    canonical_ref_type=data.canonical_ref_type, canonical_ref_id=data.canonical_ref_id,
                    snapshot_json=data.snapshot, deprecated=False, do_not_use=False, updated_at=_utc())
                session.add(value); await session.flush(); result = _row(value)
        result["intervention_id"] = result.pop("id"); return result

    async def update_intervention(self, scope: ScopeContext, intervention_id: str, *, deprecated: bool | None = None, do_not_use: bool | None = None) -> Mapping[str, Any]:
        _write(scope)
        async with self._sessions() as session, session.begin():
            value = await self._one(session, Intervention, scope, intervention_id, lock=True)
            if deprecated is not None: value.deprecated = deprecated
            if do_not_use is not None: value.do_not_use = do_not_use
            value.updated_at = _utc(); await session.flush(); result = _row(value)
        result["intervention_id"] = result.pop("id"); return result

    async def link_attempt(self, scope: ScopeContext, data: AttemptInput) -> Mapping[str, Any]:
        w, p, principal = _write(scope)
        async with self._sessions() as session:
            async with session.begin():
                await self._one(session, Goal, scope, data.goal_id)
                if data.parent_attempt_id: await self._one(session, Attempt, scope, data.parent_attempt_id)
                resolved_run_id = data.run_id
                if data.run_id:
                    await self._one(session, Run, scope, data.run_id)
                if data.output_version_id:
                    output = await self._one(session, OutputVersion, scope, data.output_version_id)
                    if resolved_run_id is not None and output.run_id != resolved_run_id:
                        raise CreativeMemoryConflict("output version does not belong to the selected Run")
                    resolved_run_id = output.run_id
                value = Attempt(id=opaque_id("gatt"), workspace_id=w, project_id=p, principal_id=principal,
                    goal_id=data.goal_id, parent_attempt_id=data.parent_attempt_id, run_id=resolved_run_id,
                    output_version_id=data.output_version_id, modality=data.modality,
                    final_prompt_snapshot=data.final_prompt_snapshot, negative_prompt_snapshot=data.negative_prompt_snapshot,
                    context_json=data.context, used_memory_ids=list(data.used_memory_ids),
                    exploration_intervention_ids=list(data.exploration_intervention_ids))
                session.add(value); await session.flush()
                for index, iid in enumerate(data.intervention_ids):
                    await self._one(session, Intervention, scope, iid)
                    source = data.intervention_sources.get(iid) or ("exploration" if iid in data.exploration_intervention_ids else "user")
                    session.add(AttemptIntervention(attempt_id=value.id, intervention_id=iid, source=source,
                        workspace_id=w, project_id=p, position=index))
                await session.flush(); result = _row(value)
        result["attempt_id"] = result.pop("id"); result["context"] = result.pop("context_json")
        result["intervention_ids"] = list(data.intervention_ids); result["intervention_sources"] = dict(data.intervention_sources); return result

    async def _invalidate_lessons(self, session: Any, scope: ScopeContext, evidence_ids: set[str]) -> None:
        if not evidence_ids: return
        w, p, _ = _scope(scope)
        lesson_ids = list((await session.scalars(select(LessonEvidence.lesson_id).where(
            LessonEvidence.workspace_id == w, LessonEvidence.project_id == p, LessonEvidence.evidence_id.in_(evidence_ids)))).all())
        if lesson_ids:
            await session.execute(update(Lesson).where(Lesson.workspace_id == w, Lesson.project_id == p,
                Lesson.id.in_(lesson_ids), Lesson.status == LessonStatus.ACTIVE.value).values(status=LessonStatus.STALE.value, updated_at=_utc()))

    async def record_feedback(self, scope: ScopeContext, data: FeedbackInput, *, supersedes_id: str | None = None) -> Mapping[str, Any]:
        w, p, principal = _write(scope)
        async with self._sessions() as session:
            async with session.begin():
                await self._one(session, Goal, scope, data.goal_id)
                if data.attempt_id: await self._one(session, Attempt, scope, data.attempt_id)
                invalidated: set[str] = set()
                if supersedes_id:
                    old = await self._one(session, FeedbackEvent, scope, supersedes_id, lock=True)
                    if old.goal_id != data.goal_id: raise CreativeMemoryConflict("feedback correction cannot change goal")
                    old.status = "superseded"; old.superseded_at = _utc()
                    claims = list((await session.scalars(select(FeedbackClaim).where(FeedbackClaim.workspace_id == w,
                        FeedbackClaim.project_id == p, FeedbackClaim.feedback_id == supersedes_id, FeedbackClaim.status == "active"))).all())
                    claim_ids = [c.id for c in claims]
                    for claim in claims: claim.status = "superseded"
                    if claim_ids:
                        evidence = list((await session.scalars(select(Evidence).where(Evidence.workspace_id == w,
                            Evidence.project_id == p, Evidence.claim_id.in_(claim_ids), Evidence.status == EvidenceStatus.ACTIVE.value))).all())
                        for ev in evidence: ev.status = EvidenceStatus.SUPERSEDED.value; invalidated.add(ev.id)
                        await session.execute(update(FacetEvaluation).where(FacetEvaluation.workspace_id == w,
                            FacetEvaluation.project_id == p, FacetEvaluation.claim_id.in_(claim_ids), FacetEvaluation.status == "active").values(status="superseded"))
                    await self._invalidate_lessons(session, scope, invalidated)
                event = FeedbackEvent(id=opaque_id("fbk"), workspace_id=w, project_id=p, principal_id=principal,
                    goal_id=data.goal_id, attempt_id=data.attempt_id, raw_text=data.raw_text,
                    evaluator_type=data.evaluator_type.value, parser_provider=data.parser_provider, parser_model=data.parser_model,
                    parser_revision=data.parser_revision, parser_confidence=data.parser_confidence,
                    evidence_quality=data.evidence_quality.value, supersedes_id=supersedes_id, status="active")
                session.add(event); await session.flush()
                claims_out: list[dict[str, Any]] = []
                for parsed in data.claims:
                    concept = await self._concept(session, scope, parsed.facet)
                    claim = FeedbackClaim(id=opaque_id("clm"), workspace_id=w, project_id=p, feedback_id=event.id,
                        concept_id=concept.id, verdict=parsed.verdict.value, text=parsed.text,
                        desired_change=parsed.desired_change, confidence=parsed.confidence,
                        scope_json=parsed.evaluation_scope.model_dump(mode="json"), status="active")
                    session.add(claim); await session.flush()
                    evaluation = FacetEvaluation(id=opaque_id("fev"), workspace_id=w, project_id=p, goal_id=data.goal_id,
                        attempt_id=data.attempt_id, feedback_id=event.id, claim_id=claim.id, concept_id=concept.id,
                        evaluator_type=data.evaluator_type.value, verdict=parsed.verdict.value, score=None, preference=None,
                        text=parsed.text, confidence=parsed.confidence, scope_json=parsed.evaluation_scope.model_dump(mode="json"), status="active")
                    session.add(evaluation); await session.flush()
                    evidence = Evidence(id=opaque_id("evid"), workspace_id=w, project_id=p, goal_id=data.goal_id,
                        attempt_id=data.attempt_id, feedback_id=event.id, claim_id=claim.id, evaluation_id=evaluation.id,
                        concept_id=concept.id, verdict=parsed.verdict.value, evaluator_type=data.evaluator_type.value,
                        quality=data.evidence_quality.value, confidence=parsed.confidence, status=EvidenceStatus.ACTIVE.value)
                    session.add(evidence); await session.flush()
                    for iid in parsed.intervention_ids:
                        await self._one(session, Intervention, scope, iid)
                        session.add(ClaimIntervention(claim_id=claim.id, intervention_id=iid, workspace_id=w, project_id=p))
                        session.add(Attribution(id=opaque_id("attr"), workspace_id=w, project_id=p, evidence_id=evidence.id,
                            intervention_id=iid, concept_id=concept.id, direction=parsed.verdict.value,
                            confidence=parsed.confidence, status="hypothesis", updated_at=_utc()))
                    claims_out.append({"claim_id": claim.id, "feedback_id": event.id, "concept_id": concept.id,
                        "canonical": concept.canonical, "verdict": claim.verdict, "text": claim.text,
                        "desired_change": claim.desired_change, "confidence": claim.confidence,
                        "intervention_ids": list(parsed.intervention_ids), "evaluation_scope": claim.scope_json, "status": claim.status})
                await session.flush(); event_out = _row(event)
        event_out["feedback_id"] = event_out.pop("id"); event_out["claims"] = claims_out
        event_out["invalidated_evidence_ids"] = sorted(invalidated); return event_out

    async def correct_feedback(self, scope: ScopeContext, feedback_id: str, data: FeedbackInput) -> Mapping[str, Any]:
        return await self.record_feedback(scope, data, supersedes_id=feedback_id)

    async def list_feedback(self, scope: ScopeContext, goal_id: str | None = None) -> list[Mapping[str, Any]]:
        w, p, _ = _scope(scope)
        async with self._sessions() as session:
            q = select(FeedbackEvent).where(FeedbackEvent.workspace_id == w, FeedbackEvent.project_id == p)
            if goal_id: q = q.where(FeedbackEvent.goal_id == goal_id)
            rows = list((await session.scalars(q.order_by(FeedbackEvent.created_at.desc()))).all())
            out: list[dict[str, Any]] = []
            for event in rows:
                claims_q = select(FeedbackClaim, FacetConcept).join(
                    FacetConcept,
                    (FacetConcept.id == FeedbackClaim.concept_id)
                    & (FacetConcept.workspace_id == FeedbackClaim.workspace_id)
                    & (FacetConcept.project_id == FeedbackClaim.project_id),
                ).where(
                    FeedbackClaim.workspace_id == w,
                    FeedbackClaim.project_id == p,
                    FeedbackClaim.feedback_id == event.id,
                ).order_by(FeedbackClaim.created_at, FeedbackClaim.id)
                claim_rows: list[dict[str, Any]] = []
                for claim, concept in (await session.execute(claims_q)).all():
                    intervention_ids = list((await session.scalars(select(ClaimIntervention.intervention_id).where(
                        ClaimIntervention.workspace_id == w,
                        ClaimIntervention.project_id == p,
                        ClaimIntervention.claim_id == claim.id,
                    ))).all())
                    claim_rows.append({
                        "claim_id": claim.id,
                        "feedback_id": event.id,
                        "concept_id": concept.id,
                        "canonical": concept.canonical,
                        "label": concept.label,
                        "verdict": claim.verdict,
                        "text": claim.text,
                        "desired_change": claim.desired_change,
                        "confidence": claim.confidence,
                        "intervention_ids": intervention_ids,
                        "evaluation_scope": claim.scope_json,
                        "status": claim.status,
                        "created_at": claim.created_at,
                    })
                row = _row(event); row["feedback_id"] = row.pop("id"); row["claims"] = claim_rows
                out.append(row)
            return out

    async def record_pairwise(self, scope: ScopeContext, data: PairwiseInput) -> Mapping[str, Any]:
        w, p, principal = _write(scope)
        async with self._sessions() as session:
            async with session.begin():
                await self._one(session, Goal, scope, data.goal_id); await self._one(session, Attempt, scope, data.attempt_a_id); await self._one(session, Attempt, scope, data.attempt_b_id)
                value = Pairwise(id=opaque_id("pw"), workspace_id=w, project_id=p, principal_id=principal,
                    goal_id=data.goal_id, attempt_a_id=data.attempt_a_id, attempt_b_id=data.attempt_b_id,
                    output_a_version_id=data.output_a_version_id, output_b_version_id=data.output_b_version_id,
                    overall_preference=data.overall.value if data.overall else None, free_text=data.free_text,
                    quality=data.quality.value, controlled_conditions=data.controlled_conditions)
                session.add(value); await session.flush(); facets = []; overall_evidence_id = None
                async def add_pairwise_evidence(facet: FacetInput, preference: Preference, text_value: str) -> tuple[Any, str]:
                    concept = await self._concept(session, scope, facet)
                    evaluation = FacetEvaluation(id=opaque_id("fev"), workspace_id=w, project_id=p, goal_id=data.goal_id,
                        attempt_id=None, feedback_id=None, claim_id=None, pairwise_id=value.id, concept_id=concept.id,
                        evaluator_type=EvaluatorType.HUMAN_PAIRWISE.value, verdict=Verdict.NEUTRAL.value, score=None,
                        preference=preference.value, text=text_value, confidence=1.0, scope_json=EvaluationScope().model_dump(mode="json"), status="active")
                    session.add(evaluation); await session.flush()
                    evidence = Evidence(id=opaque_id("evid"), workspace_id=w, project_id=p, goal_id=data.goal_id,
                        attempt_id=None, feedback_id=None, claim_id=None, pairwise_id=value.id, evaluation_id=evaluation.id,
                        concept_id=concept.id, verdict=Verdict.NEUTRAL.value, evaluator_type=EvaluatorType.HUMAN_PAIRWISE.value,
                        quality=data.quality.value, confidence=1.0, status=EvidenceStatus.ACTIVE.value)
                    session.add(evidence); await session.flush(); return concept, evidence.id
                if data.overall:
                    _, overall_evidence_id = await add_pairwise_evidence(FacetInput(label="Overall", canonical="overall"), data.overall, data.free_text)
                for item in data.facets:
                    concept, evidence_id = await add_pairwise_evidence(item.facet, item.preference, item.note or data.free_text)
                    pf = PairwiseFacet(id=opaque_id("pwf"), workspace_id=w, project_id=p, pairwise_id=value.id,
                        concept_id=concept.id, preference=item.preference.value, note=item.note)
                    session.add(pf); facets.append({"pairwise_facet_id": pf.id, "concept_id": concept.id,
                        "canonical": concept.canonical, "label": item.facet.label, "preference": item.preference.value, "note": item.note, "evidence_id": evidence_id})
                await session.flush(); result = _row(value)
        result["pairwise_id"] = result.pop("id"); result["facets"] = facets; result["overall_evidence_id"] = overall_evidence_id; return result

    async def update_attribution(self, scope: ScopeContext, attribution_id: str, *, direction: Verdict | None = None, confidence: float | None = None, status: str | None = None) -> Mapping[str, Any]:
        _write(scope)
        async with self._sessions() as session:
            async with session.begin():
                value = await self._one(session, Attribution, scope, attribution_id, lock=True)
                if direction is not None:
                    if direction not in {Verdict.POSITIVE, Verdict.NEGATIVE, Verdict.MIXED, Verdict.NEUTRAL}:
                        raise CreativeMemoryError("attribution direction must describe an effect")
                    value.direction = direction.value
                if confidence is not None:
                    if not 0 <= confidence <= 1: raise CreativeMemoryError("attribution confidence must be in [0,1]")
                    value.confidence = confidence
                if status is not None:
                    if status not in {"hypothesis", "confirmed", "rejected", "deprecated"}:
                        raise CreativeMemoryError("attribution status is invalid")
                    value.status = status
                value.updated_at = _utc()
                await self._invalidate_lessons(session, scope, {value.evidence_id})
                await session.flush(); result = _row(value)
        result["attribution_id"] = result.pop("id")
        return result

    async def create_lesson(self, scope: ScopeContext, *, statement: str, facet_canonicals: Iterable[str], supporting_evidence_ids: Iterable[str], contradictory_evidence_ids: Iterable[str] = (), applicable_context: Mapping[str, Any] | None = None, memory_scope: MemoryScope | None = None, provenance: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
        w, p, principal = _write(scope); supporting = list(dict.fromkeys(supporting_evidence_ids)); contradictory = list(dict.fromkeys(contradictory_evidence_ids)); ms = memory_scope or MemoryScope()
        async with self._sessions() as session:
            async with session.begin():
                evidence_rows = {}
                for eid in [*supporting, *contradictory]: evidence_rows[eid] = await self._one(session, Evidence, scope, eid)
                confidence = round(len(supporting) / max(1, len(supporting) + len(contradictory) + 1), 4)
                value = Lesson(id=opaque_id("les"), workspace_id=w, project_id=p, principal_id=principal,
                    statement=statement.strip(), scope_kind=ms.kind.value, scope_ref_id=ms.ref_id,
                    applicable_context=dict(applicable_context or {}), provenance_json=dict(provenance or {}), confidence=confidence, status=LessonStatus.ACTIVE.value,
                    pinned=False, do_not_use=False, revision=1, created_by="human", updated_by="human", updated_at=_utc(), last_recomputed_at=_utc())
                session.add(value); await session.flush(); canonicals=[]
                for canonical in dict.fromkeys(canonical_concept(x) for x in facet_canonicals):
                    concept = await self._concept(session, scope, FacetInput(label=canonical, canonical=canonical))
                    session.add(LessonFacet(lesson_id=value.id, concept_id=concept.id, workspace_id=w, project_id=p)); canonicals.append(canonical)
                for relation, ids in (("supporting", supporting), ("contradictory", contradictory)):
                    for eid in ids: session.add(LessonEvidence(lesson_id=value.id, evidence_id=eid, relation=relation, workspace_id=w, project_id=p))
                await session.flush(); result = _row(value)
        result["lesson_id"] = result.pop("id"); result["facet_canonicals"] = canonicals; result["supporting_evidence_ids"] = supporting; result["contradictory_evidence_ids"] = contradictory; result["memory_scope"] = {"kind": ms.kind.value, "ref_id": ms.ref_id}; result["provenance"] = result.pop("provenance_json", {}); return result

    async def update_lesson(self, scope: ScopeContext, lesson_id: str, *, statement: str | None = None, status: LessonStatus | None = None, pinned: bool | None = None, do_not_use: bool | None = None, applicable_context: Mapping[str, Any] | None = None, memory_scope: MemoryScope | None = None) -> Mapping[str, Any]:
        _write(scope)
        async with self._sessions() as session:
            async with session.begin():
                value = await self._one(session, Lesson, scope, lesson_id, lock=True)
                if statement is not None: value.statement = statement.strip()
                if status is not None: value.status = status.value
                if pinned is not None: value.pinned = pinned
                if do_not_use is not None: value.do_not_use = do_not_use
                if applicable_context is not None: value.applicable_context = dict(applicable_context)
                if memory_scope is not None: value.scope_kind, value.scope_ref_id = memory_scope.kind.value, memory_scope.ref_id
                value.revision += 1; value.updated_at = _utc(); value.updated_by = "human"; await session.flush()
                result = _row(value)
        result["lesson_id"] = result.pop("id"); result["memory_scope"] = {"kind": result.pop("scope_kind"), "ref_id": result.pop("scope_ref_id")}; result["provenance"] = result.pop("provenance_json", {}); return result

    async def list_lessons(self, scope: ScopeContext) -> list[Mapping[str, Any]]:
        w,p,_ = _scope(scope)
        async with self._sessions() as session:
            rows = list((await session.scalars(select(Lesson).where(Lesson.workspace_id==w, Lesson.project_id==p).order_by(Lesson.pinned.desc(), Lesson.updated_at.desc()))).all())
            out=[]
            for value in rows:
                facets=list((await session.execute(select(FacetConcept.canonical).join(LessonFacet,
                    (LessonFacet.concept_id==FacetConcept.id)&(LessonFacet.workspace_id==FacetConcept.workspace_id)&(LessonFacet.project_id==FacetConcept.project_id)).where(LessonFacet.workspace_id==w,LessonFacet.project_id==p,LessonFacet.lesson_id==value.id))).scalars().all())
                refs=(await session.execute(select(LessonEvidence.evidence_id,LessonEvidence.relation).where(LessonEvidence.workspace_id==w,LessonEvidence.project_id==p,LessonEvidence.lesson_id==value.id))).all()
                row=_row(value); row["lesson_id"]=row.pop("id"); row["facet_canonicals"]=facets; row["supporting_evidence_ids"]=[eid for eid,r in refs if r=="supporting"]; row["contradictory_evidence_ids"]=[eid for eid,r in refs if r=="contradictory"]; row["memory_scope"]={"kind":row.pop("scope_kind"),"ref_id":row.pop("scope_ref_id")}; row["provenance"]=row.pop("provenance_json",{}); out.append(row)
            return out

    async def _requested_concepts(self, session: Any, scope: ScopeContext, context: RetrievalContext) -> set[str]:
        w,p,_=_scope(scope); facets=set(context.facets)
        if context.goal_id:
            await self._one(session, Goal, scope, context.goal_id)
            rows=(await session.execute(select(FacetConcept.canonical).join(GoalFacet,
                (GoalFacet.concept_id==FacetConcept.id)&(GoalFacet.workspace_id==FacetConcept.workspace_id)&(GoalFacet.project_id==FacetConcept.project_id)).where(GoalFacet.workspace_id==w,GoalFacet.project_id==p,GoalFacet.goal_id==context.goal_id,GoalFacet.active.is_(True)))).scalars().all(); facets.update(rows)
        if context.query.strip():
            tokens=set(canonical_concept(context.query).split("_"))
            concepts=list((await session.scalars(select(FacetConcept).where(FacetConcept.workspace_id==w,FacetConcept.project_id==p))).all())
            for concept in concepts:
                candidates=set(concept.canonical.split("_"))|{str(x).lower() for x in concept.synonyms or []}
                if tokens.intersection(candidates): facets.add(concept.canonical)
        return facets

    @staticmethod
    def _context_match(context: RetrievalContext, attempt: Attempt | None) -> tuple[bool,list[str]]:
        diff=[]; source=(attempt.context_json or {}) if attempt else {}
        for key in ("model","workflow","character","reference_strategy"):
            wanted=getattr(context,key); observed=source.get(key)
            if wanted and observed and wanted!=observed: diff.append(key)
        if context.modality and attempt and attempt.modality not in {context.modality,"mixed"}: diff.append("modality")
        return not diff,diff

    async def retrieve(self, scope: ScopeContext, context: RetrievalContext) -> Mapping[str, Any]:
        w,p,_=_scope(scope)
        async with self._sessions() as session:
            facets=await self._requested_concepts(session,scope,context)
            q=select(Evidence,FacetConcept,Attempt).join(FacetConcept,
                (FacetConcept.id==Evidence.concept_id)&(FacetConcept.workspace_id==Evidence.workspace_id)&(FacetConcept.project_id==Evidence.project_id)).outerjoin(Attempt,
                (Attempt.id==Evidence.attempt_id)&(Attempt.workspace_id==Evidence.workspace_id)&(Attempt.project_id==Evidence.project_id)).where(
                Evidence.workspace_id==w,Evidence.project_id==p,Evidence.status==EvidenceStatus.ACTIVE.value)
            if facets: q=q.where(FacetConcept.canonical.in_(facets))
            rows=(await session.execute(q)).all(); positive=[]; negative=[]; neutral=[]; mismatches=[]; grouped={}
            for ev,concept,attempt in rows:
                ok,diff=self._context_match(context,attempt)
                if diff: mismatches.append({"evidence_id":ev.id,"facet":concept.canonical,"mismatch":diff})
                attr_q=select(Attribution,Intervention).join(Intervention,
                    (Intervention.id==Attribution.intervention_id)
                    &(Intervention.workspace_id==Attribution.workspace_id)
                    &(Intervention.project_id==Attribution.project_id)).where(
                    Attribution.workspace_id==w,Attribution.project_id==p,Attribution.evidence_id==ev.id,
                    Attribution.status.in_(["hypothesis","confirmed"]),
                    Intervention.deprecated.is_(False),Intervention.do_not_use.is_(False))
                attr_rows=(await session.execute(attr_q)).all()
                projections=[(intervention.id, intervention) for _,intervention in attr_rows] or [(None,None)]
                for intervention_id,intervention in projections:
                    intervention_payload = None if intervention is None else {
                        "intervention_id":intervention.id,"kind":intervention.kind,"semantic_concept":intervention.semantic_concept,
                        "exact_text":intervention.exact_text,"canonical_ref_type":intervention.canonical_ref_type,"canonical_ref_id":intervention.canonical_ref_id,
                        "snapshot":intervention.snapshot_json,"deprecated":intervention.deprecated,"do_not_use":intervention.do_not_use,
                    }
                    item={"evidence_id":ev.id,"facet":concept.canonical,"verdict":ev.verdict,"intervention_id":intervention_id,
                        "intervention":intervention_payload,"confidence":ev.confidence,"quality":ev.quality,"evaluator_type":ev.evaluator_type,
                        "context_match":ok,"context_mismatch":diff,"source_goal_id":ev.goal_id,"source_attempt_id":ev.attempt_id,
                        "source_run_id":attempt.run_id if attempt else None,"source_output_version_id":attempt.output_version_id if attempt else None}
                    grouped.setdefault((concept.canonical,intervention_id or "__facet__"),set()).add(ev.verdict)
                    (positive if ev.verdict==Verdict.POSITIVE.value else negative if ev.verdict==Verdict.NEGATIVE.value else neutral).append(item)
            contradictory_keys={k for k,v in grouped.items() if Verdict.POSITIVE.value in v and Verdict.NEGATIVE.value in v}
            contradictory=[x for x in positive+negative if (x["facet"],x.get("intervention_id") or "__facet__") in contradictory_keys]
            lesson_q=select(Lesson).where(Lesson.workspace_id==w,Lesson.project_id==p,Lesson.status==LessonStatus.ACTIVE.value,Lesson.do_not_use.is_(False))
            lesson_rows=list((await session.scalars(lesson_q.order_by(Lesson.pinned.desc(),Lesson.updated_at.desc()))).all()); lessons=[]
            for lesson in lesson_rows:
                lf=list((await session.execute(select(FacetConcept.canonical).join(LessonFacet,
                    (LessonFacet.concept_id==FacetConcept.id)&(LessonFacet.workspace_id==FacetConcept.workspace_id)&(LessonFacet.project_id==FacetConcept.project_id)).where(LessonFacet.workspace_id==w,LessonFacet.project_id==p,LessonFacet.lesson_id==lesson.id))).scalars().all())
                if facets and not facets.intersection(lf): continue
                item=_row(lesson); item["lesson_id"]=item.pop("id"); item["facet_canonicals"]=lf; item["memory_scope"]={"kind":item.pop("scope_kind"),"ref_id":item.pop("scope_ref_id")}; item["provenance"]=item.pop("provenance_json",{}); lessons.append(item)
            sortkey=lambda x:(not x["context_match"],-float(x.get("confidence") or 0),x["evidence_id"],x.get("intervention_id") or ""); positive.sort(key=sortkey); negative.sort(key=sortkey)
            missing=sorted(facets-{x["facet"] for x in positive+negative+neutral})
            return {"facets":sorted(facets),"positive":positive[:context.limit],"negative":negative[:context.limit],
                "mixed_or_contradictory":contradictory[:context.limit],"lessons":lessons[:context.limit],
                "context_mismatch":mismatches[:context.limit],"unconfirmed_facets":missing}

    async def generate_candidates(self, scope: ScopeContext, context: RetrievalContext) -> list[PromptCandidate]:
        result=await self.retrieve(scope,context); positive=result["positive"]; negative=result["negative"]; proven=next((x for x in positive if x.get("intervention")),None); caution=negative[0] if negative else None
        evidence_ids=tuple(dict.fromkeys(x["evidence_id"] for x in positive[:3])); lesson_ids=tuple(x["lesson_id"] for x in result["lessons"][:3]); fragment=""; intervention_ids=()
        if proven:
            iv=proven["intervention"]; fragment=iv.get("exact_text") or iv.get("semantic_concept") or proven["facet"]; intervention_ids=(iv["intervention_id"],)
        caution_text=""
        if caution:
            caution_intervention=caution.get("intervention")
            caution_text=(f" Avoid repeating {caution_intervention.get('exact_text') or caution_intervention.get('semantic_concept')}." if caution_intervention else f" Negative Human Evidence exists for {caution['facet']}; no specific causal Intervention is confirmed.")
        return [
            PromptCandidate(kind="proven",title="Proven",prompt_fragment=fragment or "Use the strongest relevant established direction.",rationale=f"Uses relevant positive evidence.{caution_text}",evidence_ids=evidence_ids,lesson_ids=lesson_ids,intervention_ids=intervention_ids),
            PromptCandidate(kind="variation",title="Variation",prompt_fragment=(fragment+", with a controlled wording variation").strip(", ") if fragment else "Try a controlled variation of the best-supported direction.",rationale="Keeps supported semantics while varying wording.",evidence_ids=evidence_ids,lesson_ids=lesson_ids,intervention_ids=intervention_ids),
            PromptCandidate(kind="explore",title="Explore",prompt_fragment="Introduce one novel intervention for an unconfirmed facet while keeping other conditions stable.",rationale="Intentional exploration of an unconfirmed area.")]

    async def memory_detail(self, scope: ScopeContext, intervention_id: str) -> Mapping[str, Any]:
        w,p,_=_scope(scope)
        async with self._sessions() as session:
            iv=await self._one(session,Intervention,scope,intervention_id)
            rows=(await session.execute(select(Evidence,FacetConcept,Attribution).join(Attribution,
                (Attribution.evidence_id==Evidence.id)&(Attribution.workspace_id==Evidence.workspace_id)&(Attribution.project_id==Evidence.project_id)).join(FacetConcept,
                (FacetConcept.id==Evidence.concept_id)&(FacetConcept.workspace_id==Evidence.workspace_id)&(FacetConcept.project_id==Evidence.project_id)).where(
                Attribution.workspace_id==w,Attribution.project_id==p,Attribution.intervention_id==intervention_id))).all()
            evidence=[{**_row(ev),"evidence_id":ev.id,"canonical":concept.canonical,"attribution_status":attr.status,"attribution_id":attr.id} for ev,concept,attr in rows]
            attributions=[{"attribution_id":attr.id,"evidence_id":ev.id,"canonical":concept.canonical,"direction":attr.direction,"confidence":attr.confidence,"status":attr.status,"updated_at":attr.updated_at} for ev,concept,attr in rows]
            active=[x for x in evidence if x["status"]==EvidenceStatus.ACTIVE.value]; pos=sum(x["verdict"]==Verdict.POSITIVE.value for x in active); neg=sum(x["verdict"]==Verdict.NEGATIVE.value for x in active)
            item=_row(iv); item["intervention_id"]=item.pop("id"); item["snapshot"]=item.pop("snapshot_json")
            return {"intervention":item,"evidence":evidence,"attributions":attributions,"positive_count":pos,"negative_count":neg,"contradictory":bool(pos and neg)}
