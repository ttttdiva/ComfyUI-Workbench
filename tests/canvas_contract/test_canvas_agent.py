from __future__ import annotations

import asyncio
import hashlib
from typing import get_args

import pytest

from generation_studio.canvas import CanvasActionRequest, CanvasAgentPlan, CanvasAgentActionSpec, CanvasAgentReviewedActionType, CanvasError, CanvasExecutionDispatcher, CanvasNode, CanvasRevisionConflict, InMemoryCanvasStore
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext, body_digest


def test_agent_plan_is_typed_and_base_cas_is_enforced() -> None:
    async def scenario() -> None:
        scope = ScopeContext(principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa", project_id="prj_aaaaaaaaaaaa", role=MembershipRole.OWNER)
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Agent")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        plan = CanvasAgentPlan(canvas_id=canvas.canvas_id, base_canvas_revision_id=current.revision_id, base_canvas_checksum=current.checksum, summary="add brief", actions=(CanvasAgentActionSpec(action_type="add_node", payload={"node": {"kind": "brief", "title": "Brief"}}),))
        result = await store.execute_action(scope, canvas.canvas_id, {"action_type": "apply_agent_plan", "expected_revision_checksum": current.checksum, "idempotency_key": "agent-apply-001", "payload": {"plan": plan.model_dump(mode="json")}}, actor_type="agent")
        assert result.revision.created_by == "agent"
        assert result.action.actor_type == "agent"
        stale = CanvasAgentPlan(canvas_id=canvas.canvas_id, base_canvas_revision_id=current.revision_id, base_canvas_checksum=current.checksum, actions=())
        with pytest.raises(CanvasRevisionConflict):
            await store.execute_action(scope, canvas.canvas_id, {"action_type": "apply_agent_plan", "expected_revision_checksum": result.revision.checksum, "idempotency_key": "agent-apply-002", "payload": {"plan": stale.model_dump(mode="json")}}, actor_type="agent")
    asyncio.run(scenario())


def test_reviewed_agent_apply_is_semantic_only_with_one_outer_receipt() -> None:
    async def scenario() -> None:
        scope = ScopeContext(principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa", project_id="prj_aaaaaaaaaaaa", role=MembershipRole.OWNER)
        dispatch_calls = 0

        async def dispatch(*_args, **_kwargs):
            nonlocal dispatch_calls
            dispatch_calls += 1
            return {"run_id": "run_unexpected_0001"}

        store = InMemoryCanvasStore(dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch))
        canvas = await store.create_canvas(scope, title="Semantic Apply")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "agent-semantic-add",
                "payload": {"node": {"node_id": "cvn_agent_semantic", "kind": "image", "title": "Before", "execution": {"kind": "image"}}},
            },
        )
        plan = CanvasAgentPlan(
            canvas_id=canvas.canvas_id,
            base_canvas_revision_id=added.revision.revision_id,
            base_canvas_checksum=added.revision.checksum,
            actions=(
                CanvasAgentActionSpec(
                    action_type="update_node",
                    payload={"node_id": "cvn_agent_semantic", "changes": {"instruction": "Keep identity", "title": "After"}},
                ),
            ),
        )
        baseline = (
            len(await store.history(scope, canvas.canvas_id)),
            len(store.actions),
            sum(map(len, store.events_by_canvas.values())),
        )
        result = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "apply_agent_plan",
                "expected_revision_checksum": added.revision.checksum,
                "idempotency_key": "agent-semantic-apply",
                "payload": {"plan": plan.model_dump(mode="json")},
            },
            actor_type="agent",
        )
        assert dispatch_calls == 0
        assert result.action.action_type == "apply_agent_plan"
        assert result.revision.created_by == "agent"
        assert result.revision.graph.nodes[0].instruction == "Keep identity"
        assert result.revision.graph.nodes[0].title == "After"
        assert (
            len(await store.history(scope, canvas.canvas_id)),
            len(store.actions),
            sum(map(len, store.events_by_canvas.values())),
        ) == tuple(value + 1 for value in baseline)

    asyncio.run(scenario())


def test_reviewed_agent_apply_guard_rejects_constructed_execution_action_without_side_effect() -> None:
    async def scenario() -> None:
        scope = ScopeContext(principal_id="prn_aaaaaaaaaaaa", session_id="ses_aaaaaaaaaaaa", workspace_id="wsp_aaaaaaaaaaaa", project_id="prj_aaaaaaaaaaaa", role=MembershipRole.OWNER)
        dispatch_calls = 0

        async def dispatch(*_args, **_kwargs):
            nonlocal dispatch_calls
            dispatch_calls += 1
            return {"run_id": "run_unexpected_0001"}

        store = InMemoryCanvasStore(dispatcher=CanvasExecutionDispatcher(image_dispatcher=dispatch))
        canvas = await store.create_canvas(scope, title="Guard")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        added = await store.execute_action(
            scope,
            canvas.canvas_id,
            {
                "action_type": "add_node",
                "expected_revision_checksum": current.checksum,
                "idempotency_key": "agent-guard-add",
                "payload": {"node": {"node_id": "cvn_agent_guard", "kind": "image", "title": "A", "execution": {"kind": "image"}}},
            },
        )
        unsafe_action = CanvasAgentActionSpec.model_construct(
            action_type="generate_node",
            payload={"node_id": "cvn_agent_guard"},
        )
        unsafe_plan = CanvasAgentPlan.model_construct(
            plan_id="cap_agent_guard_0001",
            canvas_id=canvas.canvas_id,
            base_canvas_revision_id=added.revision.revision_id,
            base_canvas_checksum=added.revision.checksum,
            summary="unsafe",
            actions=(unsafe_action,),
            created_by="agent",
        )
        request = CanvasActionRequest.model_construct(
            action_type="apply_agent_plan",
            expected_revision_checksum=added.revision.checksum,
            idempotency_key="agent-guard-apply",
            payload={"plan": unsafe_plan},
        )
        baseline = (
            len(await store.history(scope, canvas.canvas_id)),
            len(store.actions),
            sum(map(len, store.events_by_canvas.values())),
        )
        with pytest.raises(CanvasError, match="cannot execute runtime actions"):
            await store.execute_action(scope, canvas.canvas_id, request, actor_type="agent")
        assert dispatch_calls == 0
        assert (
            len(await store.history(scope, canvas.canvas_id)),
            len(store.actions),
            sum(map(len, store.events_by_canvas.values())),
        ) == baseline

    asyncio.run(scenario())


def test_agent_plan_rejects_unknown_actions_and_unsafe_payload() -> None:
    with pytest.raises(Exception):
        CanvasAgentActionSpec.model_validate({"action_type": "unknown", "payload": {}})
    with pytest.raises(Exception):
        CanvasAgentActionSpec(action_type="add_node", payload={"source_path": "C:\\private\\file"})


@pytest.mark.parametrize("action_type", ("generate_node", "regenerate_node", "run_skill", "apply_agent_plan"))
def test_reviewed_agent_plan_rejects_execution_actions(action_type: str) -> None:
    with pytest.raises(ValueError):
        CanvasAgentActionSpec(action_type=action_type, payload={})


def test_reviewed_agent_action_type_is_an_exact_semantic_allowlist() -> None:
    assert set(get_args(CanvasAgentReviewedActionType)) == {
        "add_node",
        "update_node",
        "remove_node",
        "connect_nodes",
        "disconnect_nodes",
        "group_nodes",
        "ungroup_nodes",
        "reorder_group",
        "bind_existing_output",
        "adopt_output",
        "submit_review",
        "request_revision",
    }


@pytest.mark.parametrize(
    "changes",
    (
        {"current_output": {"source_type": "asset", "source_id": "ast_foreign_0001"}},
        {"candidates": []},
        {"status": "accepted"},
        {"payload": {"run_id": "run_foreign_0001"}},
    ),
)
def test_agent_plan_rejects_server_owned_node_changes(changes: dict) -> None:
    with pytest.raises(ValueError):
        CanvasAgentActionSpec(
            action_type="update_node",
            payload={"node_id": "cvn_agent_target_0001", "changes": changes},
        )

    allowed = CanvasAgentActionSpec(
        action_type="update_node",
        payload={"node_id": "cvn_agent_target_0001", "changes": {"instruction": "Keep the face unchanged"}},
    )
    assert allowed.payload["changes"] == {"instruction": "Keep the face unchanged"}


def test_prompt_dispatch_requires_explicit_capability_and_never_injects_fake_defaults() -> None:
    async def scenario() -> None:
        scope = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        requests = []

        class PromptStore:
            async def create_job(self, _scope, request):
                requests.append(request)
                return request

        dispatcher = CanvasExecutionDispatcher(prompt_store=PromptStore())
        missing = CanvasNode(kind="text", title="Prompt", execution={"kind": "prompt"})
        # A missing provider/model must not be silently converted to the
        # PromptRequest compatibility defaults (fake/fake-v1).
        with pytest.raises(CanvasError):
            await dispatcher.dispatch(scope, missing)
        assert requests == []

        explicit = CanvasNode(
            kind="text",
            title="Prompt",
            execution={"kind": "prompt", "provider_id": "deepinfra", "model_id": "deepseek-ai/DeepSeek-V4-Flash-0731"},
        )
        await dispatcher.dispatch(scope, explicit)
        assert requests[0].provider_id == "deepinfra"
        assert requests[0].model_id == "deepseek-ai/DeepSeek-V4-Flash-0731"

    asyncio.run(scenario())


def test_canvas_action_finder_is_scoped_and_rejects_changed_body() -> None:
    async def scenario() -> None:
        scope = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Action finder")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        request = {
            "action_type": "add_node",
            "expected_revision_checksum": current.checksum,
            "idempotency_key": "canvas-finder-001",
            "payload": {"node": {"kind": "text", "title": "one"}},
        }
        result = await store.execute_action(scope, canvas.canvas_id, request)
        found = await store.find_action_by_idempotency(scope, canvas.canvas_id, request["idempotency_key"])
        assert found is not None
        assert found.action_id == result.action.action_id
        with pytest.raises(IdempotencyConflict):
            await store.find_action_by_idempotency(
                scope,
                canvas.canvas_id,
                request["idempotency_key"],
                request_digest="0" * 64,
            )

    asyncio.run(scenario())


def test_canvas_agent_action_receipt_finder_is_narrow_and_cross_principal() -> None:
    async def scenario() -> None:
        owner = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        worker = ScopeContext(
            principal_id="prn_bbbbbbbbbbbb",
            session_id="ses_bbbbbbbbbbbb",
            workspace_id=owner.workspace_id,
            project_id=owner.project_id,
            role=MembershipRole.WORKER,
        )
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(owner, title="Agent receipt")
        current = await store.get_current_revision(owner, canvas.canvas_id)
        plan = CanvasAgentPlan(
            canvas_id=canvas.canvas_id,
            base_canvas_revision_id=current.revision_id,
            base_canvas_checksum=current.checksum,
            actions=(CanvasAgentActionSpec(action_type="add_node", payload={"node": {"kind": "brief", "title": "Brief"}}),),
        )
        request_key = f"canvas-agent-apply:{hashlib.sha256(plan.plan_id.encode()).hexdigest()}:{owner.principal_id}"
        request = {
            "action_type": "apply_agent_plan",
            "expected_revision_checksum": current.checksum,
            "idempotency_key": request_key,
            "payload": {"plan": plan.model_dump(mode="json")},
        }
        result = await store.execute_action(owner, canvas.canvas_id, request, actor_type="agent")
        found = await store.find_canvas_agent_action_result(
            worker,
            canvas.canvas_id,
            request["idempotency_key"],
            request_digest=body_digest(request),
        )
        assert found is not None
        assert found.action.action_id == result.action.action_id
        assert found.revision.revision_id == result.revision.revision_id
        assert found.event.event_id == result.event.event_id
        # A same-key row with a mismatched digest is non-qualifying noise;
        # receipt cardinality is computed only after exact digest/action
        # qualification.
        assert await store.find_canvas_agent_action_result(
            worker,
            canvas.canvas_id,
            request["idempotency_key"],
            request_digest="0" * 64,
        ) is None

    asyncio.run(scenario())


def test_canvas_agent_receipt_finder_rejects_noncanonical_apply_key() -> None:
    async def scenario() -> None:
        scope = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Canonical receipt key")
        with pytest.raises(ValueError, match="canonical format"):
            await store.find_canvas_agent_action_result(
                scope,
                canvas.canvas_id,
                "canvas-agent-plan-cap_removed_1234",
                request_digest="0" * 64,
            )

    asyncio.run(scenario())


def test_canvas_agent_receipt_finder_fails_closed_when_linked_event_is_missing() -> None:
    async def scenario() -> None:
        scope = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope, title="Receipt event")
        current = await store.get_current_revision(scope, canvas.canvas_id)
        plan = CanvasAgentPlan(
            canvas_id=canvas.canvas_id,
            base_canvas_revision_id=current.revision_id,
            base_canvas_checksum=current.checksum,
            actions=(),
        )
        key = f"canvas-agent-apply:{hashlib.sha256(plan.plan_id.encode()).hexdigest()}:{scope.principal_id}"
        request = {
            "action_type": "apply_agent_plan",
            "expected_revision_checksum": current.checksum,
            "idempotency_key": key,
            "payload": {"plan": plan.model_dump(mode="json")},
        }
        result = await store.execute_action(scope, canvas.canvas_id, request, actor_type="agent")
        for rows in store.events_by_canvas.values():
            rows[:] = [event for event in rows if event.action_id != result.action.action_id]
        with pytest.raises(CanvasError, match="exactly one event"):
            await store.find_canvas_agent_action_result(
                scope,
                canvas.canvas_id,
                key,
                request_digest=body_digest(request),
            )

    asyncio.run(scenario())



def test_canvas_agent_apply_receipt_binds_new_key_to_action_principal() -> None:
    async def scenario() -> None:
        scope_a = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        scope_b = ScopeContext(
            principal_id="prn_bbbbbbbbbbbb",
            session_id="ses_bbbbbbbbbbbb",
            workspace_id=scope_a.workspace_id,
            project_id=scope_a.project_id,
            role=MembershipRole.OWNER,
        )
        store = InMemoryCanvasStore()
        canvas = await store.create_canvas(scope_a, title="Receipt owner")
        current = await store.get_current_revision(scope_a, canvas.canvas_id)
        plan = CanvasAgentPlan(
            canvas_id=canvas.canvas_id,
            base_canvas_revision_id=current.revision_id,
            base_canvas_checksum=current.checksum,
            summary="receipt",
            actions=(),
        )

        def key(principal: str) -> str:
            return f"canvas-agent-apply:{hashlib.sha256(plan.plan_id.encode()).hexdigest()}:{principal}"

        key_a = key(scope_a.principal_id)
        key_b = key(scope_b.principal_id)
        request_a = {
            "action_type": "apply_agent_plan",
            "expected_revision_checksum": current.checksum,
            "idempotency_key": key_a,
            "payload": {"plan": plan.model_dump(mode="json")},
        }
        poisoned = await store.execute_action(scope_b, canvas.canvas_id, request_a, actor_type="agent")
        assert poisoned.action.principal_id == scope_b.principal_id
        # The principal-mismatched row is non-qualifying noise and therefore
        # cannot be used as a receipt by the privileged reconciler.
        assert await store.find_canvas_agent_action_result(
            scope_b,
            canvas.canvas_id,
            key_a,
            request_digest=body_digest(request_a),
        ) is None

        current_b = await store.get_current_revision(scope_b, canvas.canvas_id)
        plan_b = plan.model_copy(
            update={
                "base_canvas_revision_id": current_b.revision_id,
                "base_canvas_checksum": current_b.checksum,
            }
        )
        request_b = {
            "action_type": "apply_agent_plan",
            "expected_revision_checksum": current_b.checksum,
            "idempotency_key": key_b,
            "payload": {"plan": plan_b.model_dump(mode="json")},
        }
        accepted = await store.execute_action(scope_b, canvas.canvas_id, request_b, actor_type="agent")
        found_b = await store.find_canvas_agent_action_result(
            scope_b,
            canvas.canvas_id,
            key_b,
            request_digest=body_digest(request_b),
        )
        assert found_b is not None
        assert found_b.action.action_id == accepted.action.action_id
        assert found_b.action.principal_id == scope_b.principal_id

        # A valid foreign-principal receipt remains reconcilable by an
        # elevated scope; the key/action owner must still match.
        current_a = await store.get_current_revision(scope_a, canvas.canvas_id)
        plan_a = plan.model_copy(update={"plan_id": "cap_canvas_receipt_owner_5678", "base_canvas_revision_id": current_a.revision_id, "base_canvas_checksum": current_a.checksum})
        key_a2 = f"canvas-agent-apply:{hashlib.sha256(plan_a.plan_id.encode()).hexdigest()}:{scope_a.principal_id}"
        request_a2 = {
            "action_type": "apply_agent_plan",
            "expected_revision_checksum": current_a.checksum,
            "idempotency_key": key_a2,
            "payload": {"plan": plan_a.model_dump(mode="json")},
        }
        valid_a = await store.execute_action(scope_a, canvas.canvas_id, request_a2, actor_type="agent")
        found_a = await store.find_canvas_agent_action_result(
            scope_b,
            canvas.canvas_id,
            key_a2,
            request_digest=body_digest(request_a2),
        )
        assert found_a is not None
        assert found_a.action.action_id == valid_a.action.action_id
        assert found_a.action.principal_id == scope_a.principal_id

    asyncio.run(scenario())



def test_canvas_agent_receipt_ignores_wrong_canvas_same_key_before_cardinality() -> None:
    async def scenario() -> None:
        scope_a = ScopeContext(
            principal_id="prn_aaaaaaaaaaaa",
            session_id="ses_aaaaaaaaaaaa",
            workspace_id="wsp_aaaaaaaaaaaa",
            project_id="prj_aaaaaaaaaaaa",
            role=MembershipRole.OWNER,
        )
        scope_b = ScopeContext(
            principal_id="prn_bbbbbbbbbbbb",
            session_id="ses_bbbbbbbbbbbb",
            workspace_id=scope_a.workspace_id,
            project_id=scope_a.project_id,
            role=MembershipRole.OWNER,
        )
        store = InMemoryCanvasStore()
        canvas_a = await store.create_canvas(scope_a, title="A")
        canvas_b = await store.create_canvas(scope_b, title="B")
        rev_a = await store.get_current_revision(scope_a, canvas_a.canvas_id)
        rev_b = await store.get_current_revision(scope_b, canvas_b.canvas_id)
        plan_a = CanvasAgentPlan(
            plan_id="cap_canvas_shared_receipt_1234",
            canvas_id=canvas_a.canvas_id,
            base_canvas_revision_id=rev_a.revision_id,
            base_canvas_checksum=rev_a.checksum,
            actions=(),
        )
        plan_b = plan_a.model_copy(update={
            "canvas_id": canvas_b.canvas_id,
            "base_canvas_revision_id": rev_b.revision_id,
            "base_canvas_checksum": rev_b.checksum,
        })
        key_a = f"canvas-agent-apply:{hashlib.sha256(plan_a.plan_id.encode()).hexdigest()}:{scope_a.principal_id}"
        wrong = {"action_type": "apply_agent_plan", "expected_revision_checksum": rev_b.checksum, "idempotency_key": key_a, "payload": {"plan": plan_b.model_dump(mode="json")}}
        await store.execute_action(scope_b, canvas_b.canvas_id, wrong, actor_type="agent")
        valid = {"action_type": "apply_agent_plan", "expected_revision_checksum": rev_a.checksum, "idempotency_key": key_a, "payload": {"plan": plan_a.model_dump(mode="json")}}
        winner = await store.execute_action(scope_a, canvas_a.canvas_id, valid, actor_type="agent")
        found = await store.find_canvas_agent_action_result(
            scope_b,
            canvas_a.canvas_id,
            key_a,
            request_digest=body_digest(valid),
        )
        assert found is not None
        assert found.action.action_id == winner.action.action_id
        assert found.action.canvas_id == canvas_a.canvas_id

    asyncio.run(scenario())
