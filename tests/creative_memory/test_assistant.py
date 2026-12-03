from __future__ import annotations

import json

import pytest
from generation_studio.creative_memory import (
    AttemptInput,
    FacetInput,
    FeedbackInput,
    GoalInput,
    InMemoryCreativeMemoryStore,
    InterventionInput,
    ParsedClaimInput,
    RetrievalContext,
    Verdict,
)
from generation_studio.creative_memory_llm import (
    CreativeMemoryAssistantOptions,
    CreativeMemoryAssistantService,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    FAKE_MODEL_ID,
    FAKE_PROVIDER_ID,
    InMemoryPromptStore,
    PromptOutput,
    ProviderCapability,
    ProviderRegistry,
)


class JsonCreativeMemoryProvider:
    """Test adapter registered through the existing ProviderRegistry/PromptStore.

    It is intentionally not a Creative Memory provider stack. The service must
    still allocate a normal PromptGenerationJob and immutable PromptRevision.
    """

    capability = ProviderCapability(
        provider_id=FAKE_PROVIDER_ID,
        model_id=FAKE_MODEL_ID,
        label="Creative Memory JSON fixture",
        provider_label="Fake registry adapter",
        provider_kind="fake",
        status="available",
        media=("image",),
        local_only=True,
        provenance={"kind": "test"},
    )

    async def generate(self, request, assets, cancel=None):
        del assets, cancel
        if "structure a user's creative generation goal" in request.request.lower():
            payload = {
                "title": "Robot cinematic push-in",
                "description": "A slow cinematic push-in toward a giant robot",
                "modality": "video",
                "facets": [
                    {"label": "Camera push-in", "canonical": "camera_push_in", "description": "Slow forward camera movement", "synonyms": [], "related": [], "category": "camera"},
                    {"label": "Cinematic mood", "canonical": "cinematic_mood", "description": "Film-like atmosphere", "synonyms": [], "related": [], "category": "style"},
                ],
            }
        elif "structure human creative feedback" in request.request.lower():
            payload = {
                "claims": [
                    {"facet": {"label": "Camera push-in", "canonical": "camera_push_in"}, "verdict": "positive", "text": "寄り方は良い", "confidence": 0.91},
                    {"facet": {"label": "Identity", "canonical": "identity_similarity"}, "verdict": "negative", "text": "顔は違う", "confidence": 0.95},
                ]
            }
        elif "synthesize one cautious reusable creative memory lesson" in request.request.lower():
            payload = {
                "statement": "Slow cinematic push-in has positive camera evidence in observed contexts; keep it provisional outside similar workflows.",
                "facet_canonicals": ["camera_push_in"],
                "supporting_evidence_ids": ["EVIDENCE_ID"],
                "contradictory_evidence_ids": [],
                "applicable_context": {"modality": "video"},
            }
        else:
            payload = {
                "candidates": [
                    {"kind": "proven", "title": "Proven", "prompt_fragment": "slow cinematic push-in", "rationale": "Supported by human camera evidence", "evidence_ids": ["EVIDENCE_ID"], "lesson_ids": [], "intervention_ids": ["INTERVENTION_ID"]},
                    {"kind": "variation", "title": "Variation", "prompt_fragment": "gentle cinematic dolly-in", "rationale": "Nearby wording with retained camera intent", "evidence_ids": ["EVIDENCE_ID"], "lesson_ids": [], "intervention_ids": ["INTERVENTION_ID"]},
                    {"kind": "explore", "title": "Explore", "prompt_fragment": "subtle lateral parallax during the approach", "rationale": "New intervention for exploration", "evidence_ids": [], "lesson_ids": [], "intervention_ids": []},
                ]
            }
        return PromptOutput(positive=json.dumps(payload, ensure_ascii=False))

    async def cancel(self, provider_generation_id: str) -> None:
        del provider_generation_id


@pytest.fixture
def scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_cmassistant0001",
        session_id="ses_cmassistant0001",
        workspace_id="wsp_cmassistant0001",
        project_id="prj_cmassistant0001",
        role=MembershipRole.EDITOR,
    )


def prompt_store_with_json_provider() -> InMemoryPromptStore:
    registry = ProviderRegistry(include_fake=True)
    registry._providers[(FAKE_PROVIDER_ID, FAKE_MODEL_ID)] = JsonCreativeMemoryProvider()
    return InMemoryPromptStore(providers=registry)


@pytest.mark.asyncio
async def test_goal_and_feedback_use_existing_prompt_store_and_keep_parser_lineage(scope: ScopeContext) -> None:
    memory = InMemoryCreativeMemoryStore()
    prompt_store = prompt_store_with_json_provider()
    service = CreativeMemoryAssistantService(memory, prompt_store)
    options = CreativeMemoryAssistantOptions(provider_id=FAKE_PROVIDER_ID, model_id=FAKE_MODEL_ID)

    goal = await service.extract_goal(scope, "巨大ロボットへゆっくり寄る映画的な動画", options)
    assert goal.source == "llm"
    assert goal.provider_id == FAKE_PROVIDER_ID and goal.model_id == FAKE_MODEL_ID
    assert goal.revision_id and goal.revision_id.startswith("prv_")
    assert {facet.canonical for facet in goal.facets} == {"camera_push_in", "cinematic_mood"}

    parsed = await service.parse_feedback(
        scope,
        "顔は違う。でも寄り方は良い。",
        (
            FacetInput(label="Camera push-in", canonical="camera_push_in"),
            FacetInput(label="Identity", canonical="identity_similarity"),
        ),
        options=options,
    )
    assert parsed.source == "llm"
    assert parsed.revision_id and parsed.provider_id == FAKE_PROVIDER_ID
    assert [(claim.facet.canonical, claim.verdict) for claim in parsed.claims] == [
        ("camera_push_in", Verdict.POSITIVE),
        ("identity_similarity", Verdict.NEGATIVE),
    ]
    # The path must have created real PromptStore jobs/drafts/revisions rather
    # than a Creative-Memory-only provider shortcut.
    assert len(prompt_store.jobs) == 2
    assert all(job.status == "succeeded" and job.draft_id for job in prompt_store.jobs.values())
    assert len(prompt_store.revisions) == 2


@pytest.mark.asyncio
async def test_candidate_generation_uses_compact_retrieval_and_validates_memory_provenance(scope: ScopeContext) -> None:
    memory = InMemoryCreativeMemoryStore()
    goal = await memory.create_goal(scope, GoalInput(
        title="Robot push-in",
        modality="video",
        facets=(FacetInput(label="Camera push-in", canonical="camera_push_in"),),
    ))
    intervention = await memory.create_intervention(scope, InterventionInput(
        kind="positive_prompt_fragment",
        semantic_concept="camera_push_in",
        exact_text="slow cinematic push-in",
    ))
    attempt = await memory.link_attempt(scope, AttemptInput(
        goal_id=goal["goal_id"],
        modality="video",
        intervention_ids=(intervention["intervention_id"],),
    ))
    await memory.record_feedback(scope, FeedbackInput(
        goal_id=goal["goal_id"],
        attempt_id=attempt["attempt_id"],
        raw_text="寄り方は良い",
        claims=(ParsedClaimInput(
            facet=FacetInput(label="Camera push-in", canonical="camera_push_in"),
            verdict=Verdict.POSITIVE,
            intervention_ids=(intervention["intervention_id"],),
        ),),
    ))
    retrieved = await memory.retrieve(scope, RetrievalContext(goal_id=goal["goal_id"], modality="video"))
    evidence_id = retrieved["positive"][0]["evidence_id"]

    provider = JsonCreativeMemoryProvider()
    original_generate = provider.generate
    async def generate_with_real_ids(request, assets, cancel=None):
        output = await original_generate(request, assets, cancel)
        if "exactly three" in request.request.lower():
            body = json.loads(output.positive)
            for candidate in body["candidates"][:2]:
                candidate["evidence_ids"] = [evidence_id]
                candidate["intervention_ids"] = [intervention["intervention_id"]]
            return PromptOutput(positive=json.dumps(body))
        if "synthesize one cautious reusable creative memory lesson" in request.request.lower():
            body = json.loads(output.positive)
            body["supporting_evidence_ids"] = [evidence_id]
            return PromptOutput(positive=json.dumps(body))
        return output

    provider.generate = generate_with_real_ids  # type: ignore[method-assign]
    registry = ProviderRegistry(include_fake=True)
    registry._providers[(FAKE_PROVIDER_ID, FAKE_MODEL_ID)] = provider
    prompt_store = InMemoryPromptStore(providers=registry)
    service = CreativeMemoryAssistantService(memory, prompt_store)
    result = await service.generate_prompt_candidates(
        scope,
        RetrievalContext(goal_id=goal["goal_id"], query="giant robot slow approach", modality="video"),
        CreativeMemoryAssistantOptions(provider_id=FAKE_PROVIDER_ID, model_id=FAKE_MODEL_ID),
    )

    assert result.source == "llm"
    assert result.revision_id and result.provider_id == FAKE_PROVIDER_ID
    assert [candidate.kind for candidate in result.candidates] == ["proven", "variation", "explore"]
    assert result.candidates[0].evidence_ids == (evidence_id,)
    assert result.candidates[0].intervention_ids == (intervention["intervention_id"],)
    assert result.candidates[2].evidence_ids == ()
    # Only selected retrieval records enter the LLM context; the whole DB is
    # never dumped into the prompt.
    assert len(result.memory_context["positive"]) == 1

    lesson = await service.suggest_lesson(
        scope,
        RetrievalContext(goal_id=goal["goal_id"], query="giant robot slow approach", modality="video"),
        CreativeMemoryAssistantOptions(provider_id=FAKE_PROVIDER_ID, model_id=FAKE_MODEL_ID),
    )
    assert lesson.source == "llm"
    assert lesson.supporting_evidence_ids == (evidence_id,)
    assert lesson.facet_canonicals == ("camera_push_in",)
    assert lesson.revision_id and lesson.provider_id == FAKE_PROVIDER_ID


@pytest.mark.asyncio
async def test_default_selection_uses_available_non_egress_provider_without_external_consent(scope: ScopeContext) -> None:
    memory = InMemoryCreativeMemoryStore()
    prompt_store = prompt_store_with_json_provider()
    service = CreativeMemoryAssistantService(memory, prompt_store)
    result = await service.extract_goal(scope, "giant robot camera push-in")
    assert result.source == "llm"
    assert result.provider_id == FAKE_PROVIDER_ID
    assert result.revision_id and result.revision_id.startswith("prv_")


@pytest.mark.asyncio
async def test_unavailable_provider_falls_back_to_text_structure_without_visual_judgement(scope: ScopeContext) -> None:
    memory = InMemoryCreativeMemoryStore()
    service = CreativeMemoryAssistantService(memory, None)
    result = await service.extract_goal(scope, "雨の東京を歩く人へカメラがゆっくり寄る動画")
    assert result.source == "fallback"
    assert result.provider_id is None and result.revision_id is None
    assert result.modality == "video"
    assert any(facet.canonical == "camera_push_in" for facet in result.facets)

    parsed = await service.parse_feedback(
        scope,
        "顔は違う。でもカメラの寄り方と濡れた路面の反射は良い。",
        (
            FacetInput(label="Identity", canonical="identity_similarity"),
            FacetInput(label="Camera push-in", canonical="camera_push_in"),
            FacetInput(label="Wet reflection", canonical="wet_neon_reflection"),
        ),
    )
    by_facet = {claim.facet.canonical: claim.verdict for claim in parsed.claims}
    assert by_facet["identity_similarity"] == Verdict.NEGATIVE
    assert by_facet["camera_push_in"] == Verdict.POSITIVE
    assert by_facet["wet_neon_reflection"] == Verdict.POSITIVE
