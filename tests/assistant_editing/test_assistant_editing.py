from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest
from generation_studio.assistant_editing import (
    AssistantEditingService,
    AssistantNotFound,
    AssistantProviderUnavailable,
    AssistantSession,
    AssistantTurn,
    CanvasAgentProposal,
    CompiledAssistantContext,
    CompositeReferenceResolver,
    ContextCompiler,
    CreativeRevision,
    ExistingLLMAssistantPatchGenerator,
    InMemoryAssistantStore,
    PostgresAssistantStore,
    PromptStoreAssistantPatchGenerator,
    StaleProposal,
    persist_canvas_agent_plan,
)
from generation_studio.canvas import CanvasAgentPlan
from generation_studio.creative_prompt import (
    GenerationReferencePin,
    ImageCreativePrompt,
    VideoCreativePrompt,
)
from generation_studio.domain import (
    AssetMediaMismatch,
    IdempotencyConflict,
    MembershipRole,
    ScopeContext,
    ScopeViolation,
)
from generation_studio.llm import (
    InMemoryPromptStore,
    PromptRequest,
    _canvas_agent_plan_id,
    canvas_agent_prompt_ids,
)


def scope(suffix: str = "12345678") -> ScopeContext:
    return ScopeContext(
        principal_id=f"prn_{suffix}",
        session_id=f"ses_{suffix}",
        workspace_id=f"wsp_{suffix}",
        project_id=f"prj_{suffix}",
        role=MembershipRole.OWNER,
    )


def canvas_apply_key(plan_id: str, principal_id: str) -> str:
    return f"canvas-agent-apply:{hashlib.sha256(plan_id.encode('utf-8')).hexdigest()}:{principal_id}"


@pytest.mark.asyncio
async def test_composite_reference_resolver_prefers_run_for_image_assets():
    current_scope = scope()
    image_metadata = {"asset_id": "ast_image_source", "checksum": "a" * 64, "mime_type": "image/png"}
    calls: list[str] = []

    class RunStore:
        async def resolve_asset_metadata(self, requested_scope, asset_id):
            assert requested_scope is current_scope
            calls.append(asset_id)
            return image_metadata

    class CoreStore:
        async def get_asset(self, *_args):
            raise AssertionError("Core must not shadow a Run-owned image asset")

    resolved = await CompositeReferenceResolver(RunStore(), CoreStore()).resolve_asset_metadata(
        current_scope,
        image_metadata["asset_id"],
    )

    assert resolved == image_metadata
    assert calls == [image_metadata["asset_id"]]


@pytest.mark.asyncio
async def test_composite_reference_resolver_falls_back_for_character_swap_video_and_picture():
    current_scope = scope()
    rows = {
        "ast_video_source": {"asset_id": "ast_video_source", "checksum": "b" * 64, "mime_type": "video/mp4"},
        "ast_picture_replacement": {"asset_id": "ast_picture_replacement", "checksum": "c" * 64, "mime_type": "image/png"},
    }

    class RunStore:
        async def resolve_asset_metadata(self, _requested_scope, asset_id):
            if asset_id == "ast_video_source":
                raise AssetMediaMismatch("image generation inputs must be ready image assets")
            raise ScopeViolation("asset not found")

    class CoreStore:
        async def get_asset(self, requested_scope, asset_id):
            assert requested_scope is current_scope
            return rows.get(asset_id)

    resolver = CompositeReferenceResolver(RunStore(), CoreStore())

    assert await resolver.resolve_asset_metadata(current_scope, "ast_video_source") == rows["ast_video_source"]
    assert await resolver.resolve_asset_metadata(current_scope, "ast_picture_replacement") == rows["ast_picture_replacement"]


@pytest.mark.asyncio
async def test_composite_reference_resolver_does_not_swallow_arbitrary_value_error():
    current_scope = scope()

    class RunStore:
        async def resolve_asset_metadata(self, *_args):
            raise ValueError("asset metadata is corrupt")

    class CoreStore:
        async def get_asset(self, *_args):
            raise AssertionError("corrupt Run metadata must not fall through")

    with pytest.raises(ValueError, match="asset metadata is corrupt"):
        await CompositeReferenceResolver(RunStore(), CoreStore()).resolve_asset_metadata(current_scope, "ast_corrupt")


@pytest.mark.asyncio
async def test_composite_reference_resolver_keeps_foreign_assets_unavailable():
    current_scope = scope()

    class RunStore:
        async def resolve_asset_metadata(self, *_args):
            raise ScopeViolation("asset is outside current scope")

    class CoreStore:
        async def get_asset(self, *_args):
            return None

    assert await CompositeReferenceResolver(RunStore(), CoreStore()).resolve_asset_metadata(current_scope, "ast_foreign") is None


@pytest.mark.asyncio
async def test_composite_reference_resolver_keeps_output_version_resolution_unchanged():
    current_scope = scope()
    output = {"output_version_id": "outv_source", "checksum": "d" * 64, "mime_type": "video/mp4"}

    class RunStore:
        async def resolve_output_version_reference(self, requested_scope, source_id):
            assert requested_scope is current_scope
            assert source_id == output["output_version_id"]
            return output

    class CoreStore:
        async def get_output_version(self, *_args):
            raise AssertionError("Core must not shadow a Run-owned output version")

    assert await CompositeReferenceResolver(RunStore(), CoreStore()).resolve_output_version_source(
        current_scope,
        output["output_version_id"],
    ) == output


@pytest.mark.asyncio
async def test_existing_llm_patch_generator_uses_explicit_instruction_over_stale_context():
    """A retry instruction must not be replaced by a stale compiled turn."""

    current = CreativeRevision(
        revision_id="crv_explicit_instruction_01",
        artifact_id="art_explicit_instruction_01",
        workspace_id="wsp_explicit_instruction_01",
        project_id="prj_explicit_instruction_01",
        media="image",
        canonical_prompt=ImageCreativePrompt(subject="pilot arv_aaaaaaaaaaaaaaaa"),
    )
    context = CompiledAssistantContext(
        current_revision={
            "media": "image",
            "canonical_prompt": current.canonical_prompt.model_dump(mode="json"),
        },
        instruction="stale instruction from the previous turn",
    )
    received: dict[str, object] = {}

    async def provider(model_payload, instruction, canonical):
        received.update(
            {
                "payload_instruction": model_payload["instruction"],
                "argument_instruction": instruction,
                "canonical": canonical,
            }
        )
        return {"changes": {"subject": "pilot in a forest"}, "changed_fields": ("subject",)}

    patch = await ExistingLLMAssistantPatchGenerator(provider=provider).generate_patch(
        context,
        "explicit replacement instruction",
        current,
    )

    assert received["payload_instruction"] == "explicit replacement instruction"
    assert received["argument_instruction"] == "explicit replacement instruction"
    assert "arv_aaaaaaaaaaaaaaaa" not in json.dumps(received["canonical"])
    assert patch.changes["subject"] == "pilot in a forest"


@pytest.mark.asyncio
async def test_image_edit_preserves_unspecified_fields_and_apply_has_no_run():
    service = AssistantEditingService(InMemoryAssistantStore())
    s = scope()
    artifact = await service.create_artifact(
        s,
        "image",
        ImageCreativePrompt(positive="portrait", subject="pilot", lighting="softbox", negative="blur"),
    )
    session = await service.create_session(s, artifact.artifact_id)
    proposal = await service.propose_edit(
        s,
        session.session_id,
        "in a forest",
        base_revision_id=artifact.current_revision_id,
        base_revision_checksum=artifact.current_revision_checksum,
        idempotency_key="edit-12345678",
    )
    assert proposal.patch.changed_fields == ("subject",)
    assert "lighting" in proposal.patch.preserved_fields
    applied = await service.apply_proposal(s, proposal.proposal_id)
    assert applied.status == "applied"
    current = await service.get_artifact(s, artifact.artifact_id)
    assert current.current_revision.canonical_prompt.lighting == "softbox"
    assert current.current_revision.canonical_prompt.negative == "blur"
    assert not hasattr(applied, "run_id")


@pytest.mark.asyncio
async def test_stale_proposal_and_double_apply_are_fenced():
    service = AssistantEditingService(InMemoryAssistantStore())
    s = scope()
    artifact = await service.create_artifact(s, "video", VideoCreativePrompt(scene="studio", subject_action="walk"))
    session = await service.create_session(s, artifact.artifact_id)
    p1 = await service.propose_edit(s, session.session_id, "toward camera", base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum, idempotency_key="edit-a-123456")
    await service.apply_proposal(s, p1.proposal_id)
    with pytest.raises(StaleProposal):
        await service.apply_proposal(s, p1.proposal_id, idempotency_key="apply-new-123456")
    # Exact replay remains idempotent.
    replay = await service.apply_proposal(s, p1.proposal_id)
    assert replay.status == "applied"


@pytest.mark.asyncio
async def test_new_chat_and_start_over_keep_lineage_and_bounded_context():
    service = AssistantEditingService(InMemoryAssistantStore(), context_compiler=ContextCompiler(recent_turn_limit=1, max_context_chars=1500))
    s = scope()
    artifact = await service.create_artifact(s, "image", {"positive": "cat", "subject": "cat"})
    session = await service.create_session(s, artifact.artifact_id)
    assert (await service.get_artifact(s, artifact.artifact_id)).current_revision_id == artifact.current_revision_id


@pytest.mark.asyncio
async def test_new_chat_idempotency_replays_durable_session_identity():
    service = AssistantEditingService(InMemoryAssistantStore())
    s = scope()
    artifact = await service.create_artifact(s, "video", {"scene": "studio", "subject_action": "walk"})
    first = await service.create_session(s, artifact.artifact_id, media="video", idempotency_key="session-replay-123456")
    replay = await service.create_session(s, artifact.artifact_id, media="video", idempotency_key="session-replay-123456")
    assert replay.session_id == first.session_id
    with pytest.raises(Exception):
        await service.create_session(s, artifact.artifact_id, media="image", idempotency_key="session-replay-123456")


@pytest.mark.asyncio
async def test_turn_idempotency_replays_exact_payload_and_rejects_mismatch():
    """Turn IDs are the transcript idempotency fence, not message text."""

    store = InMemoryAssistantStore()
    service = AssistantEditingService(store)
    s = scope()
    artifact = await service.create_artifact(s, "image", {"positive": "cat"})
    session = await service.create_session(s, artifact.artifact_id)
    turn = AssistantTurn(
        turn_id="atu_canvas_agent_12345678",
        session_id=session.session_id,
        role="user",
        content="same instruction",
        changed_fields=("positive",),
        preserved_fields=("negative",),
        token_count=2,
    )
    first = await store.append_turn(s, turn)
    replay = await store.append_turn(s, turn.model_copy(update={"created_at": turn.created_at.replace(year=2030)}))
    assert replay == first
    assert len(await store.list_turns(s, session.session_id)) == 1
    with pytest.raises(IdempotencyConflict, match="turn id was reused"):
        await store.append_turn(s, turn.model_copy(update={"content": "different instruction"}))


@pytest.mark.asyncio
async def test_inmemory_canvas_session_replay_is_atomic_and_binding_mismatch_conflicts():
    store = InMemoryAssistantStore()
    s = scope()
    session = AssistantSession(
        session_id="ses_canvas_session_1234",
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        artifact_id="cvs_canvas_session_1234",
        started_revision_id="cvr_canvas_revision_1234",
        started_revision_checksum="a" * 64,
    )
    first = await store.create_session(s, session)
    replay = await store.create_session(s, session.model_copy(update={"summary": "local loser"}))
    assert replay.session_id == first.session_id
    assert replay.summary == first.summary
    with pytest.raises(IdempotencyConflict, match="session id was reused"):
        await store.create_session(s, session.model_copy(update={"started_revision_checksum": "b" * 64}))


@pytest.mark.asyncio
async def test_generic_canvas_session_replay_is_rejected_without_side_effects():
    store = InMemoryAssistantStore()
    service = AssistantEditingService(store)
    s = scope()
    session = AssistantSession(
        session_id="ses_canvas_generic_replay_1234",
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        artifact_id="cvs_canvas_generic_replay_1234",
        started_revision_id="cvr_canvas_revision_1234",
        started_revision_checksum="a" * 64,
    )
    await store.create_session(s, session)
    with pytest.raises(AssistantNotFound):
        await service.create_session(s, session.artifact_id, session_id=session.session_id)
    assert store.turns[session.session_id] == []
    assert store.proposals == {}


@pytest.mark.asyncio
async def test_generic_canvas_propose_and_discard_replay_are_rejected_before_mutation():
    store = InMemoryAssistantStore()
    service = AssistantEditingService(store)
    s = scope()
    session = AssistantSession(
        session_id="ses_canvas_generic_propose_1234",
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        artifact_id="cvs_canvas_generic_propose_1234",
        started_revision_id="cvr_canvas_revision_1234",
        started_revision_checksum="a" * 64,
    )
    await store.create_session(s, session)
    with pytest.raises(AssistantNotFound):
        await service.propose_edit(
            s,
            session.session_id,
            "ignored",
            base_revision_id=session.started_revision_id,
            base_revision_checksum=session.started_revision_checksum,
            idempotency_key="canvas-generic-propose-01",
        )
    assert store.proposals == {}
    assert store.turns[session.session_id] == []

    class LegacyCanvasProposalStore(InMemoryAssistantStore):
        def __init__(self):
            super().__init__()
            self.updated = 0
            self.events_recorded = 0

        async def get_proposal(self, _scope, _proposal_id):
            return SimpleNamespace(artifact_id="cvs_canvas_legacy_proposal_1234", status="proposed")

        async def update_proposal(self, *_args, **_kwargs):
            self.updated += 1

        async def record_event(self, *_args, **_kwargs):
            self.events_recorded += 1

    legacy_store = LegacyCanvasProposalStore()
    legacy_service = AssistantEditingService(legacy_store)
    with pytest.raises(AssistantNotFound):
        await legacy_service.discard_proposal(s, "aps_canvas_legacy_proposal_1234")
    assert legacy_store.updated == 0
    assert legacy_store.events_recorded == 0


@pytest.mark.asyncio
async def test_inmemory_canvas_proposal_replay_never_overwrites_winner_payload():
    store = InMemoryAssistantStore()
    s = scope()
    session = AssistantSession(
        session_id="ses_canvas_proposal_1234",
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        artifact_id="cvs_canvas_proposal_1234",
        started_revision_id="cvr_canvas_revision_1234",
        started_revision_checksum="a" * 64,
    )
    await store.create_session(s, session)
    plan = CanvasAgentPlan(
        plan_id="cap_canvas_proposal_1234",
        canvas_id=session.artifact_id,
        base_canvas_revision_id=session.started_revision_id,
        base_canvas_checksum=session.started_revision_checksum,
        summary="first",
        actions=(),
    )
    proposal = CanvasAgentProposal(
        proposal_id="aps_canvas_proposal_1234",
        session_id=session.session_id,
        artifact_id=session.artifact_id,
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        base_revision_id=session.started_revision_id,
        base_revision_checksum=session.started_revision_checksum,
        plan=plan.model_dump(mode="json"),
        prompt_revision_id="prv_canvas_proposal_1234",
        idempotency_key="canvas-proposal-1234",
        request_digest="c" * 64,
    )
    first = await store.save_canvas_proposal(s, proposal)
    replay = await store.save_canvas_proposal(s, proposal.model_copy(update={"created_at": proposal.created_at.replace(year=2030)}))
    assert replay.proposal_id == first.proposal_id
    assert replay.created_at == first.created_at
    changed_plan = plan.model_copy(update={"summary": "different"})
    with pytest.raises(IdempotencyConflict, match="proposal payload conflicts"):
        await store.save_canvas_proposal(s, proposal.model_copy(update={"plan": changed_plan.model_dump(mode="json"), "proposal_checksum": ""}))


@pytest.mark.parametrize("action_type", ("generate_node", "regenerate_node", "run_skill", "apply_agent_plan"))
def test_canvas_agent_proposal_rejects_execution_actions_in_persisted_plan(action_type: str):
    s = scope()
    plan = CanvasAgentPlan(
        plan_id="cap_canvas_proposal_guard",
        canvas_id="cvs_canvas_proposal_guard",
        base_canvas_revision_id="cvr_canvas_revision_guard",
        base_canvas_checksum="a" * 64,
        actions=(),
    ).model_dump(mode="json")
    plan["actions"] = [{"action_type": action_type, "payload": {}}]
    with pytest.raises(ValueError, match="proposal plan is invalid"):
        CanvasAgentProposal(
            proposal_id="aps_canvas_proposal_guard",
            session_id="ses_canvas_proposal_guard",
            artifact_id="cvs_canvas_proposal_guard",
            workspace_id=s.workspace_id,
            project_id=s.project_id,
            principal_id=s.principal_id,
            base_revision_id="cvr_canvas_revision_guard",
            base_revision_checksum="a" * 64,
            plan=plan,
            prompt_revision_id="prv_canvas_proposal_guard",
        )


@pytest.mark.asyncio
async def test_canvas_agent_apply_reservation_reconcile_release_and_discard_are_separate_from_save():
    store = InMemoryAssistantStore()
    s = scope()
    session = AssistantSession(
        session_id="ses_canvas_reservation_1234",
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        artifact_id="cvs_canvas_reservation_1234",
        started_revision_id="cvr_canvas_revision_1234",
        started_revision_checksum="a" * 64,
    )
    await store.create_session(s, session)
    plan = CanvasAgentPlan(
        plan_id="cap_canvas_reservation_1234",
        canvas_id=session.artifact_id,
        base_canvas_revision_id=session.started_revision_id,
        base_canvas_checksum=session.started_revision_checksum,
        actions=(),
    )
    proposal = CanvasAgentProposal(
        proposal_id="aps_canvas_reservation_1234",
        session_id=session.session_id,
        artifact_id=session.artifact_id,
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        base_revision_id=session.started_revision_id,
        base_revision_checksum=session.started_revision_checksum,
        plan=plan.model_dump(mode="json"),
        prompt_revision_id="prv_canvas_reservation_1234",
        idempotency_key="canvas-reservation-1234",
        request_digest="c" * 64,
    )
    await store.save_canvas_proposal(s, proposal)

    reserved = await store.reserve_canvas_proposal_apply(
        s, proposal.proposal_id, apply_idempotency_key="canvas-apply-reservation-1234"
    )
    assert reserved.status == "applying"
    assert reserved.apply_idempotency_key == "canvas-apply-reservation-1234"
    assert await store.reserve_canvas_proposal_apply(
        s, proposal.proposal_id, apply_idempotency_key="canvas-apply-reservation-1234"
    ) == reserved
    with pytest.raises(StaleProposal, match="already reserved"):
        await store.reserve_canvas_proposal_apply(
            s, proposal.proposal_id, apply_idempotency_key="canvas-apply-other-1234"
        )

    released = await store.release_canvas_proposal_apply(
        s, proposal.proposal_id, apply_idempotency_key="canvas-apply-reservation-1234"
    )
    assert released.status == "proposed"
    assert released.apply_idempotency_key is None

    reserved = await store.reserve_canvas_proposal_apply(
        s, proposal.proposal_id, apply_idempotency_key="canvas-apply-reservation-1234"
    )
    applied = await store.reconcile_canvas_proposal_applied(
        s,
        proposal.proposal_id,
        apply_idempotency_key=reserved.apply_idempotency_key or "",
        applied_revision_id="cvr_canvas_applied_1234",
    )
    assert applied.status == "applied"
    assert applied.applied_revision_id == "cvr_canvas_applied_1234"
    assert await store.reconcile_canvas_proposal_applied(
        s,
        proposal.proposal_id,
        apply_idempotency_key="canvas-apply-reservation-1234",
        applied_revision_id="cvr_canvas_applied_1234",
    ) == applied
    with pytest.raises(StaleProposal, match="cannot be discarded"):
        await store.discard_canvas_proposal(s, proposal.proposal_id)

    # Generic save/update cannot forge a terminal status.  The status remains
    # owned by the dedicated lifecycle methods above.
    with pytest.raises(StaleProposal, match="managed by its lifecycle"):
        await store.save_canvas_proposal(s, applied)



@pytest.mark.asyncio
async def test_postgres_canvas_lifecycle_conflicts_rollback_original_exception():
    """Lifecycle conflict paths must rollback without masking the conflict."""

    s = scope()
    plan = CanvasAgentPlan(
        plan_id="cap_canvas_pg_rollback_1234",
        canvas_id="cvs_canvas_pg_rollback_1234",
        base_canvas_revision_id="cvr_canvas_pg_revision_1234",
        base_canvas_checksum="a" * 64,
        actions=(),
    )
    proposal = CanvasAgentProposal(
        proposal_id="aps_canvas_pg_rollback_1234",
        session_id="ses_canvas_pg_rollback_1234",
        artifact_id=plan.canvas_id,
        workspace_id=s.workspace_id,
        project_id=s.project_id,
        principal_id=s.principal_id,
        base_revision_id=plan.base_canvas_revision_id,
        base_revision_checksum=plan.base_canvas_checksum,
        plan=plan.model_dump(mode="json"),
        prompt_revision_id="prv_canvas_pg_rollback_1234",
        status="applying",
        proposal_checksum="",
        idempotency_key="canvas-pg-rollback-1234",
        request_digest="c" * 64,
        apply_idempotency_key="canvas-apply-owner-1234",
    )
    row = SimpleNamespace(
        id=proposal.proposal_id,
        session_id=proposal.session_id,
        artifact_id=proposal.artifact_id,
        workspace_id=proposal.workspace_id,
        project_id=proposal.project_id,
        principal_id=proposal.principal_id,
        base_revision_id=proposal.base_revision_id,
        base_checksum=proposal.base_revision_checksum,
        base_revision_number=None,
        proposed_json={"kind": "canvas_agent_plan", "plan": proposal.plan, "prompt_revision_id": proposal.prompt_revision_id},
        patch_json={"kind": "canvas_agent_plan", "plan_id": plan.plan_id, "prompt_revision_id": proposal.prompt_revision_id},
        proposal_checksum=proposal.proposal_checksum,
        idempotency_key=proposal.idempotency_key,
        request_digest=proposal.request_digest,
        apply_idempotency_key=proposal.apply_idempotency_key,
        status=proposal.status,
        applied_revision_id=None,
        applied_at=None,
        created_at=proposal.created_at,
    )

    class FakeSession:
        def __init__(self, value):
            self.value = value
            self.rollback_count = 0

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def scalar(self, _statement):
            return self.value

        async def flush(self):
            return None

        async def commit(self):
            return None

        async def rollback(self):
            self.rollback_count += 1

    fake = FakeSession(row)
    store = PostgresAssistantStore(lambda: fake)
    with pytest.raises(StaleProposal, match="already reserved"):
        await store.reserve_canvas_proposal_apply(
            s,
            proposal.proposal_id,
            apply_idempotency_key="canvas-apply-other-1234",
        )
    with pytest.raises(StaleProposal, match="currently applying"):
        await store.discard_canvas_proposal(s, proposal.proposal_id)
    with pytest.raises(StaleProposal, match="belongs to another request"):
        await store.reconcile_canvas_proposal_applied(
            s,
            proposal.proposal_id,
            apply_idempotency_key="canvas-apply-other-1234",
            applied_revision_id="cvr_canvas_applied_1234",
        )
    with pytest.raises(StaleProposal, match="belongs to another request"):
        await store.release_canvas_proposal_apply(
            s,
            proposal.proposal_id,
            apply_idempotency_key="canvas-apply-other-1234",
        )
    row.status = "discarded"
    row.apply_idempotency_key = None
    repaired = await store.reconcile_canvas_proposal_applied(
        s,
        proposal.proposal_id,
        apply_idempotency_key=canvas_apply_key(plan.plan_id, proposal.principal_id),
        applied_revision_id="cvr_canvas_pg_applied_1234",
    )
    assert repaired.status == "applied"
    assert row.status == "applied"
    assert row.apply_idempotency_key == canvas_apply_key(plan.plan_id, proposal.principal_id)
    assert row.applied_revision_id == "cvr_canvas_pg_applied_1234"
    assert store.canvas_proposals[proposal.proposal_id].status == "applied"
    assert fake.rollback_count == 4


@pytest.mark.asyncio
async def test_postgres_generic_canvas_proposal_rows_are_hidden_before_acl_or_parse():
    """Canvas Agent JSON cannot enter the generic AssistantProposal path."""

    s = scope()
    foreign = s.model_copy(update={"principal_id": "prn_canvas_generic_foreign", "role": MembershipRole.EDITOR})
    row = SimpleNamespace(
        id="aps_canvas_generic_hidden_1234",
        principal_id=s.principal_id,
        proposed_json={"kind": "canvas_agent_plan", "plan": {}},
    )

    class Result:
        def all(self):
            return [row]

    class FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        async def scalar(self, _statement):
            return row

        async def scalars(self, _statement):
            return Result()

    store = PostgresAssistantStore(lambda: FakeSession())
    with pytest.raises(AssistantNotFound):
        await store.get_proposal(foreign, row.id)
    assert await store.list_proposals(foreign) == []
    assert await store.find_proposal_by_idempotency(foreign, "ses_canvas_generic_hidden_1234", "canvas-generic-hidden-01") is None
    assert store.proposals == {}


@pytest.mark.asyncio
async def test_canvas_reconcile_repairs_proposed_and_discarded_with_verified_receipt_key():
    s = scope()
    for initial_status in ("proposed", "discarded"):
        store = InMemoryAssistantStore()
        session = AssistantSession(
            session_id="ses_canvas_reconcile_matrix_1234",
            workspace_id=s.workspace_id,
            project_id=s.project_id,
            principal_id=s.principal_id,
            artifact_id="cvs_canvas_reconcile_matrix_1234",
            started_revision_id="cvr_canvas_reconcile_revision_1234",
            started_revision_checksum="a" * 64,
        )
        await store.create_session(s, session)
        plan = CanvasAgentPlan(
            plan_id="cap_canvas_reconcile_matrix_1234",
            canvas_id=session.artifact_id,
            base_canvas_revision_id=session.started_revision_id,
            base_canvas_checksum=session.started_revision_checksum,
            actions=(),
        )
        proposal = CanvasAgentProposal(
            proposal_id="aps_canvas_reconcile_matrix_1234",
            session_id=session.session_id,
            artifact_id=session.artifact_id,
            workspace_id=s.workspace_id,
            project_id=s.project_id,
            principal_id=s.principal_id,
            base_revision_id=plan.base_canvas_revision_id,
            base_revision_checksum=plan.base_canvas_checksum,
            plan=plan.model_dump(mode="json"),
            prompt_revision_id="prv_canvas_reconcile_matrix_1234",
            status="proposed",
            idempotency_key="canvas-reconcile-matrix-1234",
            request_digest="c" * 64,
        )
        await store.save_canvas_proposal(s, proposal)
        if initial_status == "discarded":
            proposal = await store.discard_canvas_proposal(s, proposal.proposal_id)
        key = canvas_apply_key(plan.plan_id, proposal.principal_id)
        applied = await store.reconcile_canvas_proposal_applied(
            s,
            proposal.proposal_id,
            apply_idempotency_key=key,
            applied_revision_id="cvr_canvas_reconcile_applied_1234",
        )
        assert applied.status == "applied"
        assert applied.apply_idempotency_key == key
        assert applied.applied_revision_id == "cvr_canvas_reconcile_applied_1234"
        with pytest.raises(StaleProposal):
            await store.reconcile_canvas_proposal_applied(
                s,
                proposal.proposal_id,
                apply_idempotency_key=canvas_apply_key("cap_canvas_reconcile_other_1234", proposal.principal_id),
                applied_revision_id="cvr_canvas_reconcile_applied_1234",
            )


@pytest.mark.asyncio
async def test_canvas_plan_facade_delegates_typed_dtos_to_prompt_store_seam():
    """The facade constructs DTOs but leaves durable winner/projection logic to PromptStore."""

    prompt_store = InMemoryPromptStore()
    s = scope()
    job = await prompt_store.create_job(
        s,
        PromptRequest(
            media="canvas",
            purpose="canvas_plan",
            request="add a brief",
            idempotency_key="canvas-helper-123456",
        ),
    )
    plan = CanvasAgentPlan(
        plan_id=_canvas_agent_plan_id(job.job_id),
        canvas_id="cvs_canvas_helper_12345678",
        base_canvas_revision_id="cvr_canvas_helper_12345678",
        base_canvas_checksum="a" * 64,
        summary="Add a brief",
        actions=(),
    )
    first = await persist_canvas_agent_plan(prompt_store, s, job, plan, proposal_id="aps_canvas_helper_12345678")
    draft_id, revision_id = canvas_agent_prompt_ids(job.job_id)
    assert first[0].draft_id == draft_id
    assert first[1].draft_id == draft_id
    assert first[1].current_revision_id == revision_id
    assert first[2].revision_id == revision_id
    assert first[2].output.structured_content["kind"] == "canvas_agent_plan"
    assert first[2].output.structured_content["plan_id"] == plan.plan_id

    # A retry is resolved by the store's durable seam and returns the same
    # immutable winner rather than adding another revision/projection.
    replay = await persist_canvas_agent_plan(prompt_store, s, job, plan, proposal_id="aps_canvas_helper_12345678")
    assert replay[0].job_id == first[0].job_id
    assert replay[1].current_revision_id == first[1].current_revision_id
    assert replay[2].revision_id == first[2].revision_id
    assert len((await prompt_store.get_draft(s, draft_id)).revisions) == 1


@pytest.mark.asyncio
async def test_prompt_store_patch_generator_uses_typed_provider_output():
    prompt_store = InMemoryPromptStore()
    patch_generator = PromptStoreAssistantPatchGenerator(prompt_store, provider_id="fake", model_id="fake-v1")
    assistant_store = InMemoryAssistantStore()
    service = AssistantEditingService(assistant_store, prompt_store=prompt_store, patch_generator=patch_generator)
    s = scope()
    artifact = await assistant_store.create_artifact(s, "image", {"positive": "portrait", "subject": "pilot", "negative": "blur"})
    session = await service.create_session(s, artifact.artifact_id)
    proposal = await service.propose_edit(s, session.session_id, "in a forest", base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum, idempotency_key="provider-edit-123456")
    assert proposal.patch.changed_fields
    assert proposal.proposed_revision.canonical_prompt.subject == "pilot"
    new = await service.start_over(s, artifact.artifact_id, expected_revision_id=artifact.current_revision_id, expected_revision_checksum=artifact.current_revision_checksum)
    assert new.artifact_id != artifact.artifact_id
    assert new.parent_artifact_id == artifact.artifact_id
    assert (await service.get_artifact(s, artifact.artifact_id)).current_revision_id == artifact.current_revision_id


@pytest.mark.asyncio
async def test_real_prompt_draft_projection_keeps_current_settings_and_cas_pins():
    prompts = InMemoryPromptStore()
    service = AssistantEditingService(InMemoryAssistantStore(), prompt_store=prompts)
    s = scope()
    settings = {"image_model_selection_id": "ims_fixture", "width": 768, "height": 1024, "seed": 23,
                "image_semantics": {"inpaint": {"assetId": "ast_source", "maskAssetId": "ast_mask"}}}
    draft = await prompts.create_manual_draft(s, "image", "A room", settings=settings, idempotency_key="projection-settings-fixture")
    original = draft.revisions[-1]
    artifact = await service.get_artifact(s, draft.draft_id)
    assert all(artifact.settings[key] == value for key, value in settings.items())
    assert artifact.current_revision.settings == artifact.settings
    assert artifact.current_revision_id == original.revision_id
    assert artifact.current_revision_checksum == original.canonical_checksum
    pin = await service.prepare_generate(s, draft.draft_id)
    assert pin.settings == artifact.settings
    assert pin.revision_checksum == original.canonical_checksum


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy_apply", [False, True])
async def test_prompt_draft_assistant_apply_keeps_frame_settings_after_reload_and_followup(legacy_apply):
    from generation_studio.llm import PromptOutput

    prompts = InMemoryPromptStore()
    assistant = InMemoryAssistantStore()
    service = AssistantEditingService(assistant, prompt_store=prompts)
    current_scope = scope()
    settings = {
        "image_model_selection_id": "ims_frame", "width": 768, "height": 768,
        "seed": 12345, "cfg": 7, "denoise": 0.6, "accept_metered_generation": False,
        "video_frame_context": {"source_output_version_id": "outv_video", "time_seconds": 0.5},
        "image_semantics": {"inpaint": {"assetId": "ast_frame", "maskAssetId": "ast_mask"}},
    }
    references = ({"reference_id": "ast_frame", "source_type": "asset", "role": "reference", "checksum": "a" * 64},)
    draft = await prompts.create_manual_draft(current_scope, "image", "A fictional adult portrait",
        settings=settings, references=references, idempotency_key="frame-preservation-fixture")
    if legacy_apply:
        await prompts.edit_draft(current_scope, draft.draft_id, PromptOutput(positive="A smiling adult"),
            canonical_json={"positive": "A smiling adult", "negative": ""}, assistant_proposal_id="aps_legacy_12345678")
    for turn in range(2):
        # API再読込と同じprojectionを作り直し、前回設定をブラウザcacheに頼らない。
        service = AssistantEditingService(assistant, prompt_store=prompts,
            patch_generator=PromptStoreAssistantPatchGenerator(prompts, provider_id="fake", model_id="fake-v1"))
        artifact = await service.get_artifact(current_scope, draft.draft_id)
        assert all(artifact.settings[key] == value for key, value in settings.items())
        session = await service.create_session(current_scope, draft.draft_id)
        proposal = await service.propose_edit(current_scope, session.session_id, "Warm the light",
            base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum,
            idempotency_key=f"frame-followup-{turn:02d}")
        applied = await service.apply_proposal(current_scope, proposal.proposal_id)
        replay = await service.apply_proposal(current_scope, proposal.proposal_id)
        assert replay.applied_revision_id == applied.applied_revision_id
        artifact = await service.get_artifact(current_scope, draft.draft_id)
        assert all(artifact.settings[key] == value for key, value in settings.items())
        assert len(artifact.references) == 1
        assert artifact.references[0].checksum == "a" * 64
        persisted = await prompts.get_revision(current_scope, applied.applied_revision_id)
        assert persisted.canonical_json["settings"] == artifact.settings
        assert (await service.prepare_generate(current_scope, draft.draft_id)).settings == artifact.settings


@pytest.mark.asyncio
async def test_legacy_setting_recovery_respects_explicit_empty_settings():
    from generation_studio.llm import PromptOutput

    prompts = InMemoryPromptStore()
    service = AssistantEditingService(InMemoryAssistantStore(), prompt_store=prompts)
    current_scope = scope()
    draft = await prompts.create_manual_draft(current_scope, "image", "Portrait", settings={"seed": 17, "video_frame_context": {"time_seconds": 0.5}})
    await prompts.edit_draft(current_scope, draft.draft_id, PromptOutput(positive="Smile"),
        canonical_json={"positive": "Smile", "settings": {}}, assistant_proposal_id="aps_explicit_empty")
    assert "video_frame_context" not in (await service.get_artifact(current_scope, draft.draft_id)).settings


@pytest.mark.asyncio
async def test_model_payload_projects_semantics_without_durable_lineage_ids():
    service = AssistantEditingService(InMemoryAssistantStore())
    s = scope()
    artifact = await service.create_artifact(
        s,
        "image",
        ImageCreativePrompt(positive="portrait", subject="pilot"),
        references=(GenerationReferencePin(reference_id="ast_model_projection_1234", checksum="a" * 64, role="style", source_type="asset"),),
        settings={
            "seed": 17,
            "model_id": "lmd_server_only",
            "provider_id": "llp_server_only",
            "system_instruction_id": "siv_system_12345678",
            "few_shot_set_id": "fsv_fewshot_12345678",
            "output_format_id": "ofv_output_12345678",
            "provider_generation_id": "gen_generation_12345678",
        },
    )
    session = await service.create_session(s, artifact.artifact_id)
    context = service.context_compiler.compile(
        artifact,
        session,
        [AssistantTurn(session_id=session.session_id, role="assistant", content="proposal aps_model_projection_1234 lmd_model_12345678 arv_aaaaaaaaaaaaaaaa")],
        "Keep the pilot, warm the lighting",
    )

    # The complete envelope remains available for server-side digest/CAS use.
    server_payload = context.as_payload()
    assert server_payload["current_revision"]["revision_id"] == artifact.current_revision_id
    assert server_payload["references"][0]["reference_id"] == "ast_model_projection_1234"

    model_payload = context.model_payload()
    encoded = json.dumps(model_payload, ensure_ascii=False, sort_keys=True)
    assert artifact.current_revision_id not in encoded
    assert "ast_model_projection_1234" not in encoded
    assert "a" * 64 not in encoded
    assert "aps_model_projection_1234" not in encoded
    for token in (
        "llp_server_only",
        "lmd_server_only",
        "siv_system_12345678",
        "fsv_fewshot_12345678",
        "ofv_output_12345678",
        "gen_generation_12345678",
        "lmd_model_12345678",
        "arv_aaaaaaaaaaaaaaaa",
    ):
        assert token not in encoded
    assert "model_id" not in encoded
    assert "graph" not in encoded
    assert "path" not in encoded
    assert model_payload["current_revision"]["canonical_prompt"]["subject"] == "pilot"
    assert model_payload["references"] == [{"role": "style", "source_type": "asset"}]
    request_text = PromptStoreAssistantPatchGenerator._request_text(context, "Keep the pilot, warm the lighting")
    assert "ast_model_projection_1234" not in request_text
    assert artifact.current_revision_id not in request_text


def test_model_payload_filters_camel_case_lineage_keys_but_keeps_durable_payload():
    """camelCase DTO aliases and letter-only opaque values stay server-side."""

    letters_only = {
        "model": "modelabcdefghijklmnop",
        "provider": "providerabcdefghijklmnop",
        "revision": "revisionabcdefghijklmnop",
        "parent": "parentrevisionabcdefghijklmnop",
        "source": "sourceabcdefghijklmnop",
        "reference": "referenceabcdefghijklmnop",
        "workspace": "workspaceabcdefghijklmnop",
        "project": "projectabcdefghijklmnop",
        "checksum": "checksumabcdefghijklmnop",
    }
    context = CompiledAssistantContext(
        current_revision={
            "revisionId": letters_only["revision"],
            "media": "image",
            "canonical_prompt": {
                "subject": "pilot",
                "constraints": {
                    "modelId": letters_only["model"],
                    "providerId": letters_only["provider"],
                    "parentRevisionId": letters_only["parent"],
                    "sourceId": letters_only["source"],
                    "referenceId": letters_only["reference"],
                    "workspaceId": letters_only["workspace"],
                    "projectId": letters_only["project"],
                    "checksum": letters_only["checksum"],
                    "style_note": "warm lighting",
                },
            },
        },
        references=({"referenceId": letters_only["reference"], "role": "style", "sourceType": "asset"},),
        settings={"modelId": letters_only["model"], "providerId": letters_only["provider"], "keep": "semantic"},
        instruction="Keep the pilot and preserve the warm lighting",
    )

    durable = json.dumps(context.as_payload(), ensure_ascii=False, sort_keys=True)
    projected = json.dumps(context.model_payload(), ensure_ascii=False, sort_keys=True)

    for value in letters_only.values():
        assert value in durable
        assert value not in projected
    for key in ("modelId", "providerId", "parentRevisionId", "sourceId", "referenceId", "workspaceId", "projectId", "checksum"):
        assert key not in projected
    assert "style_note" in projected
    assert "warm lighting" in projected


@pytest.mark.asyncio
async def test_prompt_store_patch_generator_uses_worker_queue_for_durable_store():
    """Production-shaped stores must not call the API-side provider directly."""

    class DurableFixture(InMemoryPromptStore):
        def __init__(self):
            super().__init__()
            self.session_factory = object()

        async def create_job(self, scope, request):
            job = await super().create_job(scope, request)
            # Simulate the independent StudioWorker claiming the durable row.
            asyncio.create_task(self.process_job(scope, job.job_id, worker_id="wrk_queue_fixture"))
            return job

    prompt_store = DurableFixture()
    patch_generator = PromptStoreAssistantPatchGenerator(
        prompt_store,
        provider_id="fake",
        model_id="fake-v1",
        durable_wait_seconds=5,
        durable_poll_seconds=0.01,
    )
    assistant_store = InMemoryAssistantStore()
    service = AssistantEditingService(assistant_store, prompt_store=prompt_store, patch_generator=patch_generator)
    s = scope()
    artifact = await assistant_store.create_artifact(s, "image", {"positive": "portrait", "subject": "pilot"})
    session = await service.create_session(s, artifact.artifact_id)

    proposal = await service.propose_edit(
        s,
        session.session_id,
        "in a forest",
        base_revision_id=artifact.current_revision_id,
        base_revision_checksum=artifact.current_revision_checksum,
        idempotency_key="provider-queue-123456",
    )

    assert proposal.patch.provider_id == "llp_fake_local"
    assert proposal.patch.model_id == "lmd_fake_local"
    assert proposal.patch.prompt_job_id is not None
    assert proposal.patch.prompt_job_id.startswith("pgj_")


@pytest.mark.asyncio
@pytest.mark.parametrize("durable", [False, True])
async def test_provider_model_path_uses_catalog_public_provenance_and_replays(durable):
    """Internal model names may contain slashes; public proposals remain opaque."""
    from generation_studio.llm import FakeLLMProvider, ProviderRegistry

    class Provider(FakeLLMProvider):
        capability = FakeLLMProvider.capability.model_copy(update={
            "provider_id": "deepinfra",
            "model_id": "deepseek-ai/DeepSeek-V4-Flash-0731",
            "public_provider_id": "llp_deepinfra_cloud",
            "public_model_id": "lmd_deepseek_v4_flash_0731",
        })

        def __init__(self):
            self.calls = 0

        async def generate(self, request, assets, cancel=None):
            assert request.model_id == self.capability.model_id
            self.calls += 1
            return await super().generate(request, assets, cancel)

    class Store(InMemoryPromptStore):
        async def create_job(self, scope, request):
            job = await super().create_job(scope, request)
            asyncio.create_task(self.process_job(scope, job.job_id, worker_id="wrk_provenance"))
            return job

    provider = Provider()
    prompt_store = Store(providers=ProviderRegistry(deepinfra=provider, include_fake=False))
    if durable:
        prompt_store.session_factory = object()
    assistant_store = InMemoryAssistantStore()
    generator = PromptStoreAssistantPatchGenerator(prompt_store, durable_poll_seconds=0.01)
    service = AssistantEditingService(assistant_store, prompt_store=prompt_store, patch_generator=generator)
    current_scope = scope()
    artifact = await assistant_store.create_artifact(current_scope, "image", {"positive": "portrait"})
    session = await service.create_session(current_scope, artifact.artifact_id)
    arguments = dict(
        base_revision_id=artifact.current_revision_id,
        base_revision_checksum=artifact.current_revision_checksum,
        idempotency_key="model-provenance-replay-01",
        provider_id=provider.capability.public_provider_id,
        model_id=provider.capability.public_model_id,
        external_egress_approved=True,
        max_cost_micros=10_000,
    )
    proposal = await service.propose_edit(current_scope, session.session_id, "A gentle smile", **arguments)
    replay = await service.propose_edit(current_scope, session.session_id, "A gentle smile", **arguments)
    assert proposal.patch.provider_id == provider.capability.public_provider_id
    assert proposal.patch.model_id == provider.capability.public_model_id
    assert "deepseek-ai/" not in json.dumps(proposal.model_dump(mode="json"))
    assert replay.proposal_id == proposal.proposal_id
    assert provider.calls == 1
    assert len(await assistant_store.list_turns(current_scope, session.session_id)) == 2


def test_prompt_store_patch_generator_distinguishes_provider_unavailable_from_invalid_patch():
    class UnavailableRegistry:
        def capabilities(self):
            return [SimpleNamespace(
                enabled=True,
                media=("image",),
                provider_id="llp_local_unavailable",
                model_id="lmd_local_unavailable",
                public_provider_id="local_openai",
                public_model_id="local-model",
                provider_kind="local_openai",
                default=True,
                requires_external_egress=False,
            )]

        def resolve(self, _provider_id, _model_id):
            raise RuntimeError("model missing")

    prompt_store = SimpleNamespace(providers=UnavailableRegistry())
    generator = PromptStoreAssistantPatchGenerator(
        prompt_store,
        provider_id="local_openai",
        model_id="local-model",
    )

    with pytest.raises(AssistantProviderUnavailable, match="provider/model is unavailable"):
        generator._select_provider("image")


def test_assistant_proposal_route_reports_provider_unavailable_as_retryable_503():
    from fastapi.testclient import TestClient

    from apps.api.main import create_app

    class UnavailableService:
        async def create_artifact(self):
            raise AssertionError("route availability probe only")

        async def propose_edit(self, *_args, **_kwargs):
            raise AssistantProviderUnavailable("assistant provider/model is unavailable")

    app = create_app(scope=scope(), assistant_editing_service=UnavailableService())

    with TestClient(app) as client:
        response = client.post("/api/v1/assistant/proposals", json={
            "session_id": "ses_provider_unavailable",
            "instruction": "Warm the light",
            "base_revision_id": "prv_provider_unavailable",
            "base_revision_checksum": "a" * 64,
            "idempotency_key": "provider-unavailable-01",
        })

    assert response.status_code == 503
    assert response.json()["error"] | {"request_id": "<redacted>"} == {
        "code": "provider_unavailable",
        "message": "Assistant provider is unavailable.",
        "request_id": "<redacted>",
        "retryable": True,
        "details": {"action": "configure_assistant_provider"},
    }


@pytest.mark.asyncio
async def test_scope_isolation():
    store = InMemoryAssistantStore()
    service = AssistantEditingService(store)
    a = await service.create_artifact(scope(), "image", {"positive": "cat"})
    with pytest.raises(Exception):
        await service.get_artifact(scope("87654321"), a.artifact_id)


@pytest.mark.asyncio
async def test_latest_session_recovers_only_current_principal_and_artifact():
    store = InMemoryAssistantStore()
    service = AssistantEditingService(store)
    owner = scope()
    artifact = await service.create_artifact(owner, "image", {"positive": "Synthetic portrait"})
    assert await service.get_latest_session(owner, artifact.artifact_id) is None
    own = await service.create_session(owner, artifact.artifact_id)
    foreign = owner.model_copy(update={"principal_id": "prn_other_12345678"})
    other = await service.create_session(foreign, artifact.artifact_id)
    assert (await service.get_latest_session(owner, artifact.artifact_id)).session_id == own.session_id
    assert (await service.get_latest_session(foreign, artifact.artifact_id)).session_id == other.session_id
    latest = await service.create_session(owner, artifact.artifact_id)
    assert (await service.get_latest_session(owner, artifact.artifact_id)).session_id == latest.session_id
    with pytest.raises(ScopeViolation):
        await service.get_latest_session(scope("87654321"), artifact.artifact_id)


def test_latest_session_route_returns_existing_history_without_creating_chat():
    from fastapi.testclient import TestClient
    from apps.api.main import create_app

    current_scope = scope()
    store = InMemoryAssistantStore()
    service = AssistantEditingService(store)
    artifact = asyncio.run(service.create_artifact(current_scope, "image", {"positive": "Synthetic portrait"}))
    app = create_app(scope=current_scope, assistant_editing_service=service)
    with TestClient(app) as client:
        url = "/api/v1/assistant/sessions/latest?artifact_id=" + artifact.artifact_id
        assert client.get(url).json() is None
        created = client.post("/api/v1/assistant/sessions", json={"artifact_id": artifact.artifact_id}).json()
        session_id = created["session_id"]
        asyncio.run(store.append_turn(current_scope, AssistantTurn(session_id=session_id, role="user", content="Synthetic followup")))
        response = client.get(url)
        assert response.status_code == 200
        assert response.json()["session_id"] == session_id
        assert response.json()["turns"][0]["content"] == "Synthetic followup"
        assert len(store.sessions) == 1
        assert client.get("/api/v1/assistant/sessions/latest?artifact_id=cvs_missing_12345678").status_code == 404


@pytest.mark.asyncio
async def test_same_project_sessions_and_proposals_are_principal_isolated():
    store = InMemoryAssistantStore()
    service = AssistantEditingService(store)
    owner = scope("12345678")
    other = ScopeContext(
        principal_id="prn_87654321",
        session_id="ses_87654321",
        workspace_id=owner.workspace_id,
        project_id=owner.project_id,
        role=MembershipRole.EDITOR,
    )
    artifact = await service.create_artifact(owner, "image", {"positive": "cat"})
    session = await service.create_session(owner, artifact.artifact_id)
    with pytest.raises(Exception):
        await service.get_session(other, session.session_id)

@pytest.mark.asyncio
async def test_material_proposal_preserves_plan_and_fences_idempotency():
    from apps.api.assistant_routes import _proposal_public
    from generation_studio.assistant_editing import AssistantPatch
    from generation_studio.llm import MaterialBinding, ReferencePlanItem

    binding = MaterialBinding(handle="Alice", component_id="vpc_material_prompt", component_revision_id="vpcr_material_prompt", checksum="a" * 64, image_role="primary")
    plan = ReferencePlanItem(handle="Alice", component_id=binding.component_id, component_revision_id=binding.component_revision_id, asset_id="ast_material_image", mode="anima_ref_adapter_v2", strength=0.7)
    received = []

    class Generator:
        async def generate_patch(self, context, instruction, current, *, material_bindings, active_reference_modes):
            received.append((material_bindings, active_reference_modes))
            return AssistantPatch(base_revision_id=current.revision_id, base_revision_checksum=current.checksum, media="image", changes={"positive": "portrait"}, changed_fields=("positive",), preserved_fields=("negative", "subject", "composition", "lighting", "constraints"), reference_plan=(plan,))

    store = InMemoryAssistantStore()
    service = AssistantEditingService(store, patch_generator=Generator())
    s = scope()
    artifact = await service.create_artifact(s, "image", ImageCreativePrompt(positive="portrait"))
    session = await service.create_session(s, artifact.artifact_id)
    args = dict(base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum, idempotency_key="material-proposal-001", material_bindings=(binding,), active_reference_modes=("anima_ref_adapter_v2",))
    proposal = await service.propose_edit(s, session.session_id, "@Alice", **args)
    replay = await service.propose_edit(s, session.session_id, "@Alice", **args)
    assert replay.proposal_id == proposal.proposal_id
    assert received == [((binding,), ("anima_ref_adapter_v2",))]
    assert _proposal_public(await service.get_proposal(s, proposal.proposal_id))["reference_plan"] == [plan.model_dump(mode="json")]
    with pytest.raises(IdempotencyConflict):
        await service.propose_edit(s, session.session_id, "@Alice", **{**args, "material_bindings": (binding.model_copy(update={"checksum": "b" * 64}),)})
    with pytest.raises(IdempotencyConflict):
        await service.propose_edit(s, session.session_id, "@Alice", **{**args, "active_reference_modes": ("kawai",)})


@pytest.mark.asyncio
async def test_material_proposal_forwards_pins_to_prompt_request():
    from generation_studio.llm import MaterialBinding, PromptOutput

    binding = MaterialBinding(handle="Alice", component_id="vpc_material_prompt", component_revision_id="vpcr_material_prompt", checksum="a" * 64, image_role="primary")
    seen = []
    plan = {"handle": "Alice", "component_id": binding.component_id, "component_revision_id": binding.component_revision_id, "asset_id": "ast_material_image", "mode": "anima_ref_adapter_v2", "strength": 0.6}

    class Store(InMemoryPromptStore):
        async def _resolve_material_bindings(self, requested_scope, request, capability=None):
            seen.append(request)
            return ()

    store = Store()
    provider = store.providers.resolve("fake", "fake-v1")
    async def generate(request, assets):
        return PromptOutput(positive="portrait", negative="", reference_plan=[plan])
    provider.generate = generate
    assistant_store = InMemoryAssistantStore()
    generator = PromptStoreAssistantPatchGenerator(store, provider_id="fake", model_id="fake-v1")
    service = AssistantEditingService(assistant_store, prompt_store=store, patch_generator=generator)
    s = scope()
    artifact = await assistant_store.create_artifact(s, "image", {"positive": "portrait"})
    session = await service.create_session(s, artifact.artifact_id)
    proposal = await service.propose_edit(s, session.session_id, "@Alice", base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum, idempotency_key="material-request-001", material_bindings=(binding,), active_reference_modes=("anima_ref_adapter_v2",))
    assert seen[0].material_bindings == (binding,)
    assert seen[0].active_reference_modes == ("anima_ref_adapter_v2",)
    assert proposal.proposed_revision.reference_plan[0].model_dump(mode="json") == plan


def test_creation_settings_material_bindings_validation():
    from generation_studio.assistant_editing import validate_creation_settings

    binding = {"handle": "ミナ", "component_id": "vpc_material_prompt", "component_revision_id": "vpcr_material_prompt", "checksum": "a" * 64}
    assert validate_creation_settings({"material_bindings": [binding]}) == {"material_bindings": [binding]}
    invalid = [None, {}, [binding] * 9, [{**binding, "handle": "bad handle"}], [{**binding, "component_id": "bad"}], [{**binding, "component_revision_id": "bad"}], [{**binding, "checksum": "a" * 63}], [{**binding, "image_role": "primary"}], [{k: v for k, v in binding.items() if k != "handle"}]]
    for value in invalid:
        with pytest.raises(ValueError):
            validate_creation_settings({"material_bindings": value})


@pytest.mark.asyncio
async def test_material_proposal_uses_revision_bindings_when_unspecified():
    from generation_studio.assistant_editing import AssistantPatch
    from generation_studio.llm import MaterialBinding

    binding = {"handle": "ミナ", "component_id": "vpc_material_prompt", "component_revision_id": "vpcr_material_prompt", "checksum": "a" * 64}
    received = []

    class Generator:
        async def generate_patch(self, context, instruction, current, *, material_bindings, active_reference_modes):
            received.append(material_bindings)
            return AssistantPatch(base_revision_id=current.revision_id, base_revision_checksum=current.checksum, media="image", changes={"positive": "portrait"}, changed_fields=("positive",), preserved_fields=("negative", "subject", "composition", "lighting", "constraints"))

    service = AssistantEditingService(InMemoryAssistantStore(), patch_generator=Generator())
    s = scope()
    artifact = await service.create_artifact(s, "image", ImageCreativePrompt(positive="portrait"), settings={"material_bindings": [binding]})
    session = await service.create_session(s, artifact.artifact_id)
    args = dict(base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum)
    await service.propose_edit(s, session.session_id, "ミナ", idempotency_key="revision-binding-001", **args)
    await service.propose_edit(s, session.session_id, "ミナ", idempotency_key="revision-binding-002", material_bindings=(), **args)
    assert received == [(MaterialBinding.model_validate(binding),), ()]
