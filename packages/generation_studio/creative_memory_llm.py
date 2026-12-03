"""Creative Memory integration with the existing durable LLM PromptStore.

This module does not introduce a new provider stack.  When a configured
PromptStore provider is available it creates/processes a normal durable text
job and reads its immutable PromptRevision.  Deterministic fallbacks are used
only for text structure when no provider is available; this service never
pretends to have visually inspected an image/video.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .creative_memory import (
    FacetInput,
    ParsedClaimInput,
    PromptCandidate,
    RetrievalContext,
    Verdict,
    canonical_concept,
)
from .domain import ScopeContext, opaque_id
from .llm import PromptRequest, ProviderUnavailable


class CreativeMemoryAssistantOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    provider_id: str | None = Field(default=None, max_length=64)
    model_id: str | None = Field(default=None, max_length=128)
    external_egress_approved: bool = False
    max_cost_micros: int | None = Field(default=None, ge=1, le=1_000_000_000)
    reasoning_effort: str | None = Field(default=None, max_length=8)


class GoalExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    description: str = ""
    modality: str = "image"
    facets: tuple[FacetInput, ...] = ()
    source: str = "fallback"
    provider_id: str | None = None
    model_id: str | None = None
    revision_id: str | None = None


class FeedbackParseResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: tuple[ParsedClaimInput, ...]
    source: str
    provider_id: str | None = None
    model_id: str | None = None
    revision_id: str | None = None
    confidence: float = Field(default=0.6, ge=0, le=1)


class CandidateResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidates: tuple[PromptCandidate, ...]
    source: str
    provider_id: str | None = None
    model_id: str | None = None
    revision_id: str | None = None
    memory_context: dict[str, Any] = Field(default_factory=dict)


class LessonSuggestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str
    facet_canonicals: tuple[str, ...] = ()
    supporting_evidence_ids: tuple[str, ...] = ()
    contradictory_evidence_ids: tuple[str, ...] = ()
    applicable_context: dict[str, Any] = Field(default_factory=dict)
    source: str
    provider_id: str | None = None
    model_id: str | None = None
    revision_id: str | None = None


class CreativeMemoryAssistantService:
    def __init__(self, memory_store: Any, llm_store: Any | None) -> None:
        self.memory_store = memory_store
        self.llm_store = llm_store

    def _capabilities(self, options: CreativeMemoryAssistantOptions) -> list[tuple[str, str]]:
        providers = getattr(self.llm_store, "providers", None)
        capabilities = getattr(providers, "capabilities", None)
        resolver = getattr(providers, "resolve", None)
        if not callable(capabilities) or not callable(resolver):
            return []
        rows = list(capabilities())
        if bool(options.provider_id) != bool(options.model_id):
            return []
        if options.provider_id and options.model_id:
            rows = [row for row in rows if (str(row.provider_id), str(row.model_id)) == (options.provider_id, options.model_id)]
        else:
            priority = {"fake": 0, "local_openai": 1, "cli": 2}
            rows.sort(key=lambda row: (not bool(getattr(row, "default", False)), priority.get(str(getattr(row, "provider_kind", "")), 9), str(row.provider_id), str(row.model_id)))
        available: list[tuple[str, str]] = []
        for row in rows:
            if not bool(getattr(row, "enabled", True)):
                continue
            if bool(getattr(row, "requires_external_egress", False)) and not options.external_egress_approved:
                continue
            provider_id, model_id = str(row.provider_id), str(row.model_id)
            try:
                resolver(provider_id, model_id)
            except ProviderUnavailable:
                continue
            available.append((provider_id, model_id))
        return available

    async def _run_text(self, scope: ScopeContext, instruction: str, options: CreativeMemoryAssistantOptions) -> tuple[str, dict[str, str]] | None:
        if self.llm_store is None:
            return None
        for provider_id, model_id in self._capabilities(options):
            request = PromptRequest(media="image", purpose="image_prompt", request=instruction, provider_id=provider_id, model_id=model_id,
                external_egress_approved=options.external_egress_approved, max_cost_micros=options.max_cost_micros,
                reasoning_effort=options.reasoning_effort, idempotency_key=f"cm-{opaque_id('req')}")
            try:
                job = await self.llm_store.create_job(scope, request)
                job = await self.llm_store.process_job(scope, job.job_id, worker_id="wrk_creativememory")
                if job.status != "succeeded" or not job.draft_id:
                    continue
                draft = await self.llm_store.get_draft(scope, job.draft_id)
                revision = next((x for x in draft.revisions if x.revision_id == draft.current_revision_id), draft.revisions[-1] if draft.revisions else None)
                if revision is None:
                    continue
                return revision.output.positive, {"provider_id": revision.provider_id, "model_id": revision.model_id, "revision_id": revision.revision_id}
            except (ProviderUnavailable, KeyError, ValueError, RuntimeError):
                continue
        return None

    @staticmethod
    def _json_object(value: str) -> Mapping[str, Any] | None:
        text = value.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if fenced:
            text = fenced.group(1)
        else:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                text = text[start:end + 1]
        try:
            parsed = json.loads(text)
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, Mapping) else None

    @staticmethod
    def _fallback_facets(text: str) -> tuple[FacetInput, ...]:
        lower = text.lower()
        dictionary = [
            (("顔", "identity", "似"), "identity_similarity", "Identity similarity"),
            (("歩", "walking", "walk"), "natural_walking", "Natural walking"),
            (("カメラ", "camera", "寄り", "push-in", "push in"), "camera_push_in", "Camera push-in"),
            (("反射", "reflection", "濡れた路面", "wet asphalt"), "wet_neon_reflection", "Wet/neon reflection"),
            (("光", "lighting"), "lighting", "Lighting"),
            (("髪", "hair"), "hair", "Hair"),
            (("背景", "background"), "background", "Background"),
            (("動き", "motion"), "motion", "Motion"),
            (("スタイル", "style"), "style", "Style"),
        ]
        result=[]
        for tokens, canonical, label in dictionary:
            if any(token in lower or token in text for token in tokens): result.append(FacetInput(label=label, canonical=canonical))
        if not result:
            words=[x for x in re.split(r"[\s、。,.]+", text.strip()) if len(x)>=2][:4]
            result=[FacetInput(label=x, canonical=canonical_concept(x)) for x in words]
        dedup={x.canonical:x for x in result}; return tuple(dedup.values())

    async def extract_goal(self, scope: ScopeContext, text: str, options: CreativeMemoryAssistantOptions | None = None) -> GoalExtraction:
        options = options or CreativeMemoryAssistantOptions()
        instruction = """You structure a user's creative generation goal. Return JSON only: {\"title\": string, \"description\": string, \"modality\": \"image\"|\"video\"|\"mixed\", \"facets\": [{\"label\":string,\"canonical\":snake_case,\"description\":string,\"synonyms\":[string],\"related\":[snake_case],\"category\":string|null}]}. Reuse semantic facet names instead of inventing near-duplicates. Do not judge the work. User goal:\n""" + text
        result = await self._run_text(scope, instruction, options)
        if result:
            body, lineage = result; obj = self._json_object(body)
            try:
                if obj:
                    facets=tuple(FacetInput.model_validate(x) for x in obj.get("facets", []))
                    return GoalExtraction(title=str(obj.get("title") or text[:160]), description=str(obj.get("description") or text), modality=str(obj.get("modality") or "image"), facets=facets, source="llm", **lineage)
            except (KeyError, TypeError, ValueError):
                obj = None
        modality = "video" if any(x in text.lower() for x in ("video","動画","camera","カメラ","motion","動き")) else "image"
        return GoalExtraction(title=text.strip()[:160], description=text.strip(), modality=modality, facets=self._fallback_facets(text), source="fallback")

    async def parse_feedback(self, scope: ScopeContext, raw_text: str, goal_facets: tuple[FacetInput, ...] = (), intervention_ids: tuple[str, ...] = (), options: CreativeMemoryAssistantOptions | None = None) -> FeedbackParseResult:
        options = options or CreativeMemoryAssistantOptions()
        facet_context=[{"label":x.label,"canonical":x.canonical,"description":x.description} for x in goal_facets]
        instruction = """Structure human creative feedback without changing its meaning. Return JSON only: {\"claims\":[{\"facet\":{\"label\":string,\"canonical\":snake_case},\"verdict\":\"positive\"|\"negative\"|\"mixed\"|\"neutral\",\"text\":string,\"desired_change\":string|null,\"confidence\":0..1}]}. Multiple facets must remain separate. Human words are authoritative; this is interpretation only. Known facets: """ + json.dumps(facet_context, ensure_ascii=False) + "\nFeedback: " + raw_text
        result=await self._run_text(scope,instruction,options)
        if result:
            body,lineage=result; obj=self._json_object(body)
            try:
                if obj and isinstance(obj.get("claims"),list):
                    claims=[]
                    for item in obj["claims"]:
                        facet=FacetInput.model_validate(item.get("facet") or {})
                        claims.append(ParsedClaimInput(facet=facet,verdict=Verdict(str(item.get("verdict"))),text=str(item.get("text") or raw_text),desired_change=item.get("desired_change"),confidence=float(item.get("confidence",.7)),intervention_ids=intervention_ids))
                    if claims: return FeedbackParseResult(claims=tuple(claims),source="llm",confidence=sum(x.confidence for x in claims)/len(claims),**lineage)
            except (KeyError, TypeError, ValueError):
                obj = None
        positive_tokens=("\u826f\u3044","\u3044\u3044","\u597d\u304d","\u3059\u3054\u304f\u826f","\u3053\u308c\u3053\u308c","good","like","great","natural","works","better")
        negative_tokens=("\u9055\u3046","\u5909","\u60aa\u3044","\u901f\u3059\u304e","\u9045\u3059\u304e","\u3060\u3081","\u30c0\u30e1","bad","wrong","too fast","too slow","\u5d29")
        clauses=[x.strip(" \u3001,") for x in re.split(r"[\u3002.!?]|(?:^|[\u3001,\s])\u3067\u3082(?:[\u3001,\s]|$)|(?:^|[\u3001,\s])\u3051\u3069(?:[\u3001,\s]|$)|\u305f\u3060\u3057",raw_text) if x.strip(" \u3001,")]
        fallback_facets=self._fallback_facets(raw_text)
        facets_by_canonical={facet.canonical:facet for facet in (*goal_facets,*fallback_facets) if facet.canonical}
        cue_map={
            "identity_similarity":("\u9854","identity","\u4f3c","\u672c\u4eba","face"),
            "natural_walking":("\u6b69","walking","walk","\u6b69\u304d\u65b9","cadence"),
            "camera_push_in":("\u30ab\u30e1\u30e9","\u5bc4\u308a","push-in","push in","dolly","approach"),
            "wet_neon_reflection":("\u53cd\u5c04","\u6fe1\u308c","\u8def\u9762","reflection","wet asphalt","neon reflection"),
            "lighting":("\u5149","lighting","light"), "hair":("\u9aea","hair"), "background":("\u80cc\u666f","background"),
            "motion":("\u52d5\u304d","motion"), "style":("\u30b9\u30bf\u30a4\u30eb","style"),
        }
        claims=[]
        for facet in facets_by_canonical.values():
            canonical=facet.canonical or canonical_concept(facet.label)
            aliases=[facet.label.lower(),canonical.replace("_"," "),*(x.lower() for x in facet.synonyms),*cue_map.get(canonical,())]
            relevant=[clause for clause in clauses if any(str(alias).lower() in clause.lower() for alias in aliases if str(alias).strip())]
            if not relevant: continue
            text="\u3002".join(relevant); lower_text=text.lower()
            pos=any(token.lower() in lower_text for token in positive_tokens); neg=any(token.lower() in lower_text for token in negative_tokens)
            verdict=Verdict.MIXED if pos and neg else Verdict.NEGATIVE if neg else Verdict.POSITIVE if pos else Verdict.NEUTRAL
            desired_change="slower" if "\u901f\u3059\u304e" in text or "too fast" in lower_text else "faster" if "\u9045\u3059\u304e" in text or "too slow" in lower_text else None
            claims.append(ParsedClaimInput(facet=facet,verdict=verdict,text=text,desired_change=desired_change,confidence=.6,intervention_ids=intervention_ids))
        if not claims:
            facets=fallback_facets or self._fallback_facets(raw_text)
            for facet in facets: claims.append(ParsedClaimInput(facet=facet,verdict=Verdict.NEUTRAL,text=raw_text,confidence=.35,intervention_ids=intervention_ids))
        confidence=sum(claim.confidence for claim in claims)/len(claims) if claims else .35
        return FeedbackParseResult(claims=tuple(claims),source="fallback",confidence=confidence)

    async def generate_prompt_candidates(self, scope: ScopeContext, context: RetrievalContext, options: CreativeMemoryAssistantOptions | None = None) -> CandidateResult:
        options=options or CreativeMemoryAssistantOptions(); memory=await self.memory_store.retrieve(scope,context)
        compact={"facets":memory.get("facets",[]),"positive":[{"facet":x["facet"],"phrase":(x.get("intervention") or {}).get("exact_text") or (x.get("intervention") or {}).get("semantic_concept"),"evidence_id":x["evidence_id"],"intervention_id":x.get("intervention_id"),"context_match":x["context_match"]} for x in memory.get("positive",[])[:8]],"negative":[{"facet":x["facet"],"phrase":(x.get("intervention") or {}).get("exact_text") or (x.get("intervention") or {}).get("semantic_concept"),"evidence_id":x["evidence_id"],"intervention_id":x.get("intervention_id")} for x in memory.get("negative",[])[:6]],"contradictory":[x["evidence_id"] for x in memory.get("mixed_or_contradictory",[])[:8]],"lessons":[{"lesson_id":x["lesson_id"],"statement":x["statement"],"confidence":x.get("confidence")} for x in memory.get("lessons",[])[:6]],"unconfirmed_facets":memory.get("unconfirmed_facets",[])}
        instruction="""Create exactly three creative prompt/strategy candidates using the compact Creative Memory below. Return JSON only: {\"candidates\":[{\"kind\":\"proven\"|\"variation\"|\"explore\",\"title\":string,\"prompt_fragment\":string,\"rationale\":string,\"evidence_ids\":[string],\"lesson_ids\":[string],\"intervention_ids\":[string]}]}. One of each kind. Respect negative/contradictory evidence; Explore must introduce a genuinely new intervention. Never claim memory evidence that is not listed. Creative Memory:\n"""+json.dumps(compact,ensure_ascii=False)+"\nCurrent goal/query: "+context.query
        result=await self._run_text(scope,instruction,options)
        if result:
            body,lineage=result; obj=self._json_object(body)
            try:
                candidates=tuple(PromptCandidate.model_validate(x) for x in obj.get("candidates",[])) if obj else ()
                kinds={x.kind for x in candidates}
                all_evidence=memory.get("positive",[])+memory.get("negative",[])+memory.get("mixed_or_contradictory",[])
                allowed_evidence={x["evidence_id"] for x in all_evidence}; allowed_lessons={x["lesson_id"] for x in memory.get("lessons",[])}; allowed_interventions={x.get("intervention_id") for x in all_evidence if x.get("intervention_id")}
                if len(candidates)==3 and kinds=={"proven","variation","explore"} and all(set(x.evidence_ids)<=allowed_evidence and set(x.lesson_ids)<=allowed_lessons and set(x.intervention_ids)<=allowed_interventions for x in candidates):
                    return CandidateResult(candidates=candidates,source="llm",memory_context=compact,**lineage)
            except (KeyError, TypeError, ValueError):
                obj = None
        fallback=await self.memory_store.generate_candidates(scope,context)
        return CandidateResult(candidates=tuple(fallback),source="fallback",memory_context=compact)

    async def suggest_lesson(self, scope: ScopeContext, context: RetrievalContext, options: CreativeMemoryAssistantOptions | None = None) -> LessonSuggestion:
        options = options or CreativeMemoryAssistantOptions()
        memory = await self.memory_store.retrieve(scope, context)
        evidence_rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for bucket in ("positive", "negative", "mixed_or_contradictory"):
            for row in memory.get(bucket, []):
                evidence_id = str(row.get("evidence_id") or "")
                if not evidence_id or evidence_id in seen:
                    continue
                seen.add(evidence_id)
                evidence_rows.append({
                    "evidence_id": evidence_id,
                    "facet": row.get("facet"),
                    "verdict": row.get("verdict"),
                    "phrase": (row.get("intervention") or {}).get("exact_text") or (row.get("intervention") or {}).get("semantic_concept"),
                    "quality": row.get("quality"),
                    "confidence": row.get("confidence"),
                    "context_match": row.get("context_match"),
                    "context_mismatch": row.get("context_mismatch") or [],
                })
        allowed_ids = {row["evidence_id"] for row in evidence_rows}
        compact = {
            "goal_id": context.goal_id,
            "query": context.query,
            "facets": memory.get("facets", []),
            "evidence": evidence_rows[:16],
            "context": {
                key: value for key, value in {
                    "modality": context.modality,
                    "model": context.model,
                    "workflow": context.workflow,
                    "character": context.character,
                    "reference_strategy": context.reference_strategy,
                    "settings": context.settings or {},
                }.items() if value not in (None, "", {}, [])
            },
            "unconfirmed_facets": memory.get("unconfirmed_facets", []),
        }
        instruction = """Synthesize one cautious reusable Creative Memory Lesson candidate from the compact Evidence below. Return JSON only: {"statement":string,"facet_canonicals":[string],"supporting_evidence_ids":[string],"contradictory_evidence_ids":[string],"applicable_context":object}. The Lesson is derived knowledge, not truth. Preserve contradictions, avoid causal certainty from observational evidence, and use only evidence IDs provided. If context-specific, state the limitation. Creative Memory:
""" + json.dumps(compact, ensure_ascii=False)
        result = await self._run_text(scope, instruction, options)
        if result:
            body, lineage = result
            obj = self._json_object(body)
            try:
                if obj:
                    supporting = tuple(dict.fromkeys(str(x) for x in obj.get("supporting_evidence_ids", []) if str(x) in allowed_ids))
                    contradictory = tuple(dict.fromkeys(str(x) for x in obj.get("contradictory_evidence_ids", []) if str(x) in allowed_ids and str(x) not in supporting))
                    facets = tuple(dict.fromkeys(canonical_concept(str(x)) for x in obj.get("facet_canonicals", []) if str(x).strip()))
                    statement = str(obj.get("statement") or "").strip()
                    applicable_context = obj.get("applicable_context") if isinstance(obj.get("applicable_context"), Mapping) else {}
                    if statement and (supporting or contradictory):
                        return LessonSuggestion(
                            statement=statement,
                            facet_canonicals=facets,
                            supporting_evidence_ids=supporting,
                            contradictory_evidence_ids=contradictory,
                            applicable_context=dict(applicable_context),
                            source="llm",
                            **lineage,
                        )
            except (KeyError, TypeError, ValueError):
                obj = None
        if evidence_rows:
            first = evidence_rows[0]
            phrase = first.get("phrase") or first.get("facet") or "the tested intervention"
            facet = canonical_concept(str(first.get("facet") or "creative_quality"))
            positive_ids = tuple(row["evidence_id"] for row in evidence_rows if row.get("verdict") == Verdict.POSITIVE.value)[:6]
            negative_ids = tuple(row["evidence_id"] for row in evidence_rows if row.get("verdict") == Verdict.NEGATIVE.value)[:6]
            if positive_ids:
                statement = f"{phrase} has positive Evidence for {facet} in observed contexts; treat this as provisional outside matching model/workflow conditions."
                supporting, contradictory = positive_ids, negative_ids
            else:
                statement = f"{phrase} has negative or mixed Evidence for {facet}; treat it as a caution until additional Human Evidence is collected."
                supporting, contradictory = negative_ids or (first["evidence_id"],), ()
            return LessonSuggestion(
                statement=statement,
                facet_canonicals=(facet,),
                supporting_evidence_ids=supporting,
                contradictory_evidence_ids=contradictory,
                applicable_context=compact["context"],
                source="fallback",
            )
        return LessonSuggestion(
            statement="No reusable Lesson can be derived yet because no relevant Evidence is available.",
            facet_canonicals=tuple(memory.get("facets", [])),
            source="fallback",
        )
