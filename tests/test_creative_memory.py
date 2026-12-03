from __future__ import annotations

import pytest
from generation_studio.creative_memory import (
    AttemptInput,
    FacetInput,
    FeedbackInput,
    GoalInput,
    InMemoryCreativeMemoryStore,
    InterventionInput,
    LessonStatus,
    PairwiseFacetInput,
    PairwiseInput,
    ParsedClaimInput,
    Preference,
    RetrievalContext,
    Verdict,
)
from generation_studio.domain import MembershipRole, ScopeContext


@pytest.fixture
def scope() -> ScopeContext:
    return ScopeContext(principal_id="prn_creativememory01", session_id="ses_creativememory01",
        workspace_id="wsp_creativememory01", project_id="prj_creativememory01",
        role=MembershipRole.EDITOR)


async def build_tokyo(store: InMemoryCreativeMemoryStore, scope: ScopeContext):
    goal = await store.create_goal(scope, GoalInput(
        title="雨の東京を歩く女性の映画的動画",
        modality="video",
        facets=(
            FacetInput(label="identity similarity", canonical="identity_similarity"),
            FacetInput(label="natural walking", canonical="natural_walking"),
            FacetInput(label="camera push in", canonical="camera_push_in"),
            FacetInput(label="wet neon reflection", canonical="wet_neon_reflection"),
        ),
    ))
    specs = [
        ("slow cinematic push-in", "camera_push_in"),
        ("wet asphalt reflecting neon signage", "wet_neon_reflection"),
        ("consistent facial identity", "identity_similarity"),
        ("natural walking cadence", "natural_walking"),
    ]
    interventions = []
    for text, concept in specs:
        interventions.append(await store.create_intervention(scope, InterventionInput(
            kind="positive_prompt_fragment", semantic_concept=concept, exact_text=text)))
    attempt = await store.link_attempt(scope, AttemptInput(
        goal_id=goal["goal_id"], modality="video", final_prompt_snapshot=", ".join(x[0] for x in specs),
        intervention_ids=tuple(x["intervention_id"] for x in interventions), context={"model": "h3", "workflow": "cinematic"}))
    claims = (
        ParsedClaimInput(facet=FacetInput(label="identity", canonical="identity_similarity"), verdict=Verdict.NEGATIVE, text="顔は違う", intervention_ids=(interventions[2]["intervention_id"],)),
        ParsedClaimInput(facet=FacetInput(label="walking", canonical="natural_walking"), verdict=Verdict.NEGATIVE, text="歩き方も変", intervention_ids=(interventions[3]["intervention_id"],)),
        ParsedClaimInput(facet=FacetInput(label="camera push in", canonical="camera_push_in"), verdict=Verdict.POSITIVE, text="寄り方は良い", intervention_ids=(interventions[0]["intervention_id"],)),
        ParsedClaimInput(facet=FacetInput(label="reflection", canonical="wet_neon_reflection"), verdict=Verdict.POSITIVE, text="路面の反射は良い", intervention_ids=(interventions[1]["intervention_id"],)),
    )
    feedback = await store.record_feedback(scope, FeedbackInput(goal_id=goal["goal_id"], attempt_id=attempt["attempt_id"],
        raw_text="顔は違う。歩き方も変。でも寄り方と路面の反射は良い。", claims=claims))
    goal["status"] = "rejected"
    return goal, attempt, interventions, feedback


@pytest.mark.asyncio
async def test_cross_goal_positive_facet_survives_rejected_goal(scope: ScopeContext):
    store = InMemoryCreativeMemoryStore()
    _, _, interventions, _ = await build_tokyo(store, scope)
    goal_b = await store.create_goal(scope, GoalInput(title="巨大ロボットへゆっくりcamera push-in", modality="video",
        facets=(FacetInput(label="camera push in", canonical="camera_push_in"),)))
    result = await store.retrieve(scope, RetrievalContext(goal_id=goal_b["goal_id"], modality="video", model="h3"))
    assert any(item["intervention_id"] == interventions[0]["intervention_id"] for item in result["positive"])
    assert not any(item["facet"] in {"identity_similarity", "natural_walking"} for item in result["negative"])


@pytest.mark.asyncio
async def test_feedback_correction_supersedes_old_interpretation_and_stales_lesson(scope: ScopeContext):
    store = InMemoryCreativeMemoryStore()
    goal = await store.create_goal(scope, GoalInput(title="ネオン反射", facets=(FacetInput(label="neon", canonical="neon_lighting"),)))
    intervention = await store.create_intervention(scope, InterventionInput(kind="positive_prompt_fragment", semantic_concept="neon_lighting", exact_text="neon glow"))
    attempt = await store.link_attempt(scope, AttemptInput(goal_id=goal["goal_id"], modality="image", intervention_ids=(intervention["intervention_id"],)))
    original = await store.record_feedback(scope, FeedbackInput(goal_id=goal["goal_id"], attempt_id=attempt["attempt_id"], raw_text="ネオンが良い",
        parser_provider="openai", parser_model="model", parser_revision="1", parser_confidence=.8,
        claims=(ParsedClaimInput(facet=FacetInput(label="neon lighting", canonical="neon_lighting"), verdict=Verdict.POSITIVE, intervention_ids=(intervention["intervention_id"],), confidence=.8),)))
    evidence_id = next(iter(store.evidence))
    lesson = await store.create_lesson(scope, statement="neon glow helps", facet_canonicals=("neon_lighting",), supporting_evidence_ids=(evidence_id,))
    corrected = await store.correct_feedback(scope, original["feedback_id"], FeedbackInput(goal_id=goal["goal_id"], attempt_id=attempt["attempt_id"], raw_text="違う。ネオン自体じゃなくて濡れた路面への反射が良かった",
        claims=(ParsedClaimInput(facet=FacetInput(label="wet reflection", canonical="wet_neon_reflection"), verdict=Verdict.POSITIVE, intervention_ids=(intervention["intervention_id"],)),)))
    assert original["feedback_id"] != corrected["feedback_id"]
    assert store.feedback[original["feedback_id"]]["status"] == "superseded"
    assert store.lessons[lesson["lesson_id"]]["status"] == LessonStatus.STALE.value
    result = await store.retrieve(scope, RetrievalContext(facets=("neon_lighting",)))
    assert result["positive"] == []
    reflection = await store.retrieve(scope, RetrievalContext(facets=("wet_neon_reflection",)))
    assert len(reflection["positive"]) == 1


@pytest.mark.asyncio
async def test_contradictory_evidence_is_retained(scope: ScopeContext):
    store = InMemoryCreativeMemoryStore()
    goal = await store.create_goal(scope, GoalInput(title="髪", facets=(FacetInput(label="wispy hair", canonical="wispy_hair"),)))
    intervention = await store.create_intervention(scope, InterventionInput(kind="positive_prompt_fragment", semantic_concept="wispy_hair", exact_text="individual wispy hair strands"))
    for verdict in (Verdict.POSITIVE, Verdict.NEGATIVE):
        attempt = await store.link_attempt(scope, AttemptInput(goal_id=goal["goal_id"], modality="image", intervention_ids=(intervention["intervention_id"],)))
        await store.record_feedback(scope, FeedbackInput(goal_id=goal["goal_id"], attempt_id=attempt["attempt_id"], raw_text=verdict.value,
            claims=(ParsedClaimInput(facet=FacetInput(label="wispy hair", canonical="wispy_hair"), verdict=verdict, intervention_ids=(intervention["intervention_id"],)),)))
    detail = await store.memory_detail(scope, intervention["intervention_id"])
    assert detail["positive_count"] == 1 and detail["negative_count"] == 1 and detail["contradictory"] is True
    retrieved = await store.retrieve(scope, RetrievalContext(facets=("wispy_hair",)))
    assert {x["verdict"] for x in retrieved["mixed_or_contradictory"]} == {"positive", "negative"}


@pytest.mark.asyncio
async def test_pairwise_keeps_each_facet_preference(scope: ScopeContext):
    store = InMemoryCreativeMemoryStore()
    goal = await store.create_goal(scope, GoalInput(title="compare", facets=(FacetInput(label="hair"), FacetInput(label="background"))))
    a = await store.link_attempt(scope, AttemptInput(goal_id=goal["goal_id"], modality="image"))
    b = await store.link_attempt(scope, AttemptInput(goal_id=goal["goal_id"], modality="image"))
    pair = await store.record_pairwise(scope, PairwiseInput(goal_id=goal["goal_id"], attempt_a_id=a["attempt_id"], attempt_b_id=b["attempt_id"], overall=Preference.B,
        facets=(PairwiseFacetInput(facet=FacetInput(label="hair"), preference=Preference.B), PairwiseFacetInput(facet=FacetInput(label="background"), preference=Preference.A))))
    assert pair["overall"] == Preference.B
    assert {x["canonical"]: x["preference"] for x in pair["facets"]} == {"hair": "b", "background": "a"}
    assert pair["overall_evidence_id"]
    hair_evidence = next(x["evidence_id"] for x in pair["facets"] if x["canonical"] == "hair")
    assert store.evidence[hair_evidence]["evaluator_type"] == "human_pairwise"
    assert store.evidence[hair_evidence]["verdict"] == "neutral"
    assert not any(row["evidence_id"] == hair_evidence for row in store.attributions.values())
    lesson = await store.create_lesson(scope, statement="Pairwise supports hair preference", facet_canonicals=("hair",), supporting_evidence_ids=(hair_evidence,))
    assert lesson["supporting_evidence_ids"] == [hair_evidence]


@pytest.mark.asyncio
async def test_candidates_include_proven_variation_and_explore_with_provenance(scope: ScopeContext):
    store = InMemoryCreativeMemoryStore(); await build_tokyo(store, scope)
    result = await store.generate_candidates(scope, RetrievalContext(facets=("camera_push_in",), modality="video"))
    assert [x.kind for x in result] == ["proven", "variation", "explore"]
    assert result[0].evidence_ids and result[0].intervention_ids
    assert result[2].evidence_ids == ()


@pytest.mark.asyncio
async def test_deprecated_or_do_not_use_memory_is_excluded(scope: ScopeContext):
    store = InMemoryCreativeMemoryStore(); _, _, interventions, _ = await build_tokyo(store, scope)
    await store.update_intervention(scope, interventions[0]["intervention_id"], do_not_use=True)
    result = await store.retrieve(scope, RetrievalContext(facets=("camera_push_in",)))
    assert result["positive"] and all(item.get("intervention_id") is None for item in result["positive"])


@pytest.mark.asyncio
async def test_rejected_attribution_is_removed_from_retrieval_and_stales_dependent_lesson(scope: ScopeContext):
    store = InMemoryCreativeMemoryStore()
    _, _, interventions, _ = await build_tokyo(store, scope)
    camera_id = interventions[0]["intervention_id"]
    attribution = next(row for row in store.attributions.values() if row["intervention_id"] == camera_id)
    lesson = await store.create_lesson(
        scope,
        statement="slow cinematic push-in may improve camera push-in",
        facet_canonicals=("camera_push_in",),
        supporting_evidence_ids=(attribution["evidence_id"],),
    )

    await store.update_attribution(scope, attribution["attribution_id"], status="rejected", confidence=0.2)

    retrieved = await store.retrieve(scope, RetrievalContext(facets=("camera_push_in",)))
    assert retrieved["positive"] and all(item.get("intervention_id") is None for item in retrieved["positive"])
    assert store.lessons[lesson["lesson_id"]]["status"] == LessonStatus.STALE.value
    detail = await store.memory_detail(scope, camera_id)
    assert detail["evidence"]  # Human Evidence remains source-of-truth.
    assert detail["attributions"][0]["status"] == "rejected"
    assert detail["attributions"][0]["confidence"] == 0.2
