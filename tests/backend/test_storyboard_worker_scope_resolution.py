from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
import pytest

from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
from generation_studio.storyboard_automation import (
    AUTOMATION_PROVENANCE_KEY,
    StoryboardAutomationService,
)
from generation_studio.storyboard_automation_coordinator import StoryboardAutomationCoordinator
from generation_studio.worker_scope import resolve_storyboard_requester_scope

WORKER_PID = "prn_7e1971c78ba85892d6aa5473"
USER_PID = "prn_23941b6beca487ca8984092e"
WSP_ID = "wsp_2eae928f43edd976600dc2c9"
PRJ_ID = "prj_d9a9570a679a17da296d4584"
SES_ID = "ses_7e1971c78ba85892d6aa5473"


def make_worker_scope() -> ScopeContext:
    return ScopeContext(
        principal_id=WORKER_PID,
        session_id=SES_ID,
        workspace_id=WSP_ID,
        project_id=PRJ_ID,
        role=MembershipRole.WORKER,
    )


class MockSequenceService:
    def __init__(self):
        self.sequences = {}
        self.origins = {}

    async def get(self, sequence_id: str):
        return self.sequences.get(sequence_id)

    async def get_sequence_origin(self, sequence_id: str):
        return self.origins.get(sequence_id)

    def for_scope(self, scope):
        return self


def make_mock_session_factory(role_to_return: str | None):
    class MockSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            pass

        async def scalar(self, statement):
            return role_to_return

    def factory():
        return MockSession()

    return factory


@pytest.mark.asyncio
async def test_resolve_requester_scope_for_parent_sequence():
    worker_scope = make_worker_scope()
    seq_service = MockSequenceService()

    seq_service.sequences["seq_parent_01"] = MagicMock(
        id="seq_parent_01",
        provenance={},
    )
    seq_service.origins["seq_parent_01"] = {
        "creator_principal_id": USER_PID,
        "workspace_id": WSP_ID,
        "project_id": PRJ_ID,
        "creation_receipt": {"operation_idempotency_key": "op-create-parent"},
    }

    session_factory = make_mock_session_factory("editor")

    resolved = await resolve_storyboard_requester_scope(
        "seq_parent_01",
        worker_scope=worker_scope,
        session_factory=session_factory,
        sequence_service=seq_service,
    )

    assert resolved.principal_id == USER_PID
    assert resolved.workspace_id == WSP_ID
    assert resolved.project_id == PRJ_ID
    assert resolved.role == MembershipRole.EDITOR
    assert resolved.can_write() is True


@pytest.mark.asyncio
async def test_resolve_requester_scope_for_child_sequence_inheritance():
    worker_scope = make_worker_scope()
    seq_service = MockSequenceService()

    # 親Sequence: scheduleにchild IDとoperation keyが保存されている
    seq_service.sequences["seq_parent_02"] = MagicMock(
        id="seq_parent_02",
        provenance={
            "storyboard_automation": {
                "schedule": {
                    "child_sequence_id": "seq_child_02",
                    "child_operation_idempotency_key": "op-child-key-999",
                }
            }
        },
    )
    seq_service.origins["seq_parent_02"] = {
        "creator_principal_id": USER_PID,
        "workspace_id": WSP_ID,
        "project_id": PRJ_ID,
    }

    # 子Sequence: provenanceと不変receiptが親のscheduleと完全一致
    seq_service.sequences["seq_child_02"] = MagicMock(
        id="seq_child_02",
        provenance={
            "storyboard_schedule_parent": {
                "sequence_id": "seq_parent_02",
                "operation_idempotency_key": "op-child-key-999",
            }
        },
    )
    seq_service.origins["seq_child_02"] = {
        "creator_principal_id": WORKER_PID,  # 子はworkerが作成
        "workspace_id": WSP_ID,
        "project_id": PRJ_ID,
        "creation_receipt": {"operation_idempotency_key": "op-child-key-999", "request_digest": "digest"},
    }

    session_factory = make_mock_session_factory("owner")

    resolved = await resolve_storyboard_requester_scope(
        "seq_child_02",
        worker_scope=worker_scope,
        session_factory=session_factory,
        sequence_service=seq_service,
    )

    assert resolved.principal_id == USER_PID
    assert resolved.role == MembershipRole.OWNER
    assert resolved.can_write() is True


@pytest.mark.asyncio
async def test_resolve_requester_scope_rejects_forged_parent():
    worker_scope = make_worker_scope()
    seq_service = MockSequenceService()

    # 親のscheduleがchildと一致しない（偽親）
    seq_service.sequences["seq_parent_legit"] = MagicMock(
        id="seq_parent_legit",
        provenance={
            "storyboard_automation": {
                "schedule": {
                    "child_sequence_id": "seq_other_child",
                    "child_operation_idempotency_key": "op-legit-key",
                }
            }
        },
    )
    seq_service.origins["seq_parent_legit"] = {
        "creator_principal_id": USER_PID,
        "workspace_id": WSP_ID,
        "project_id": PRJ_ID,
    }

    # 偽親参照を持つ子Sequence
    seq_service.sequences["seq_child_forged"] = MagicMock(
        id="seq_child_forged",
        provenance={
            "storyboard_schedule_parent": {
                "sequence_id": "seq_parent_legit",
                "operation_idempotency_key": "op-forged-key",
            }
        },
    )
    seq_service.origins["seq_child_forged"] = {
        "creator_principal_id": WORKER_PID,
        "workspace_id": WSP_ID,
        "project_id": PRJ_ID,
        "creation_receipt": {"operation_idempotency_key": "op-forged-key"},
    }

    session_factory = make_mock_session_factory("owner")

    with pytest.raises(ScopeViolation, match="Parent schedule reference mismatch"):
        await resolve_storyboard_requester_scope(
            "seq_child_forged",
            worker_scope=worker_scope,
            session_factory=session_factory,
            sequence_service=seq_service,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("history,receipt,creator,project,role,allowed", [
    (True, "op-child-key-999", USER_PID, PRJ_ID, "owner", True),
    (False, "op-child-key-999", USER_PID, PRJ_ID, "owner", False),
    (True, "op-other", USER_PID, PRJ_ID, "owner", False),
    (True, "op-child-key-999", "prn_foreign", PRJ_ID, "owner", False),
    (True, "op-child-key-999", USER_PID, "prj_foreign", "owner", False),
    (True, "op-child-key-999", USER_PID, PRJ_ID, None, False),
    (True, "op-child-key-999", USER_PID, PRJ_ID, "viewer", False),
])
async def test_historical_child_requires_evidence_and_current_owner_membership(history, receipt, creator, project, role, allowed):
    service = MockSequenceService()
    service.sequences["parent"] = SimpleNamespace(provenance={"storyboard_automation": {"schedule": {"child_sequence_id": "new-child"}}})
    service.sequences["child"] = SimpleNamespace(provenance={"storyboard_schedule_parent": {"sequence_id": "parent", "operation_idempotency_key": "op-child-key-999"}})
    service.origins["parent"] = {"creator_principal_id": USER_PID, "workspace_id": WSP_ID, "project_id": PRJ_ID}
    service.origins["child"] = {"creator_principal_id": creator, "workspace_id": WSP_ID, "project_id": project, "creation_receipt": {"operation_idempotency_key": receipt, "request_digest": "synthetic"}}
    service.has_schedule_child_history = AsyncMock(return_value=history)
    args = dict(worker_scope=make_worker_scope(), session_factory=make_mock_session_factory(role), sequence_service=service)
    if allowed:
        result = await resolve_storyboard_requester_scope("child", **args)
        assert result.principal_id == USER_PID and result.can_write()
    else:
        with pytest.raises(ScopeViolation):
            await resolve_storyboard_requester_scope("child", **args)
    service.has_schedule_child_history.assert_awaited_once_with("parent", "child", "op-child-key-999")


@pytest.mark.asyncio
async def test_resolve_requester_scope_rejects_different_project():
    worker_scope = make_worker_scope()
    seq_service = MockSequenceService()

    seq_service.sequences["seq_foreign"] = MagicMock(id="seq_foreign", provenance={})
    seq_service.origins["seq_foreign"] = {
        "creator_principal_id": USER_PID,
        "workspace_id": WSP_ID,
        "project_id": "prj_different_99999",  # 別project
    }

    session_factory = make_mock_session_factory("editor")

    with pytest.raises(ScopeViolation, match="outside worker project scope"):
        await resolve_storyboard_requester_scope(
            "seq_foreign",
            worker_scope=worker_scope,
            session_factory=session_factory,
            sequence_service=seq_service,
        )


@pytest.mark.asyncio
async def test_resolve_requester_scope_rejects_revoked_member():
    worker_scope = make_worker_scope()
    seq_service = MockSequenceService()

    seq_service.sequences["seq_parent_revoked"] = MagicMock(id="seq_parent_revoked", provenance={})
    seq_service.origins["seq_parent_revoked"] = {
        "creator_principal_id": USER_PID,
        "workspace_id": WSP_ID,
        "project_id": PRJ_ID,
    }

    # DBにactive membershipが存在しない (None)
    session_factory = make_mock_session_factory(None)

    with pytest.raises(ScopeViolation, match="no active project membership"):
        await resolve_storyboard_requester_scope(
            "seq_parent_revoked",
            worker_scope=worker_scope,
            session_factory=session_factory,
            sequence_service=seq_service,
        )


@pytest.mark.asyncio
async def test_coordinator_dispatches_with_resolved_requester_scope_can_write():
    worker_scope = make_worker_scope()
    target_scope = worker_scope.model_copy(update={"principal_id": USER_PID, "role": MembershipRole.EDITOR})

    created_runs = []

    class MockRunStore:
        async def create_run(self, scope, payload, idempotency_key, enqueue=True):
            if not scope.can_write():
                raise ScopeViolation("run creation requires write permission")
            created_runs.append((scope, payload, idempotency_key))
            return MagicMock(run=MagicMock(run_id="run_new_01", status="queued"))

    run_store = MockRunStore()

    class ScopedSeqService:
        def __init__(self, current_scope):
            self.current_scope = current_scope

        async def get(self, seq_id):
            return {"sequence_id": seq_id, "stage": "generating"}

        async def list_sequences(self):
            return [{"id": "seq_test_dispatch"}]

        def for_scope(self, scope):
            return ScopedSeqService(scope)

    root_seq_service = ScopedSeqService(worker_scope)

    async def fake_scope_resolver(seq_id):
        return target_scope

    coordinator = StoryboardAutomationCoordinator(
        scope=worker_scope,
        sequence_service=root_seq_service,
        run_store=run_store,
        scope_resolver=fake_scope_resolver,
    )

    resolved = await coordinator.resolve_scope("seq_test_dispatch")
    assert resolved.principal_id == USER_PID
    assert resolved.can_write() is True

    # 解決されたScopeでサービスが構築されること
    svc = coordinator._service("seq_test_dispatch", {}, scope=resolved)
    assert svc.sequence_service.current_scope.can_write() is True


@pytest.mark.asyncio
async def test_reopen_child_reuses_completed_prompt_store_and_zero_llm_resend():
    # child Sequenceが planning: applied, prompt_compilation: completed の場合、
    # resume時に新規LLM送信を行わずにcompletedのまま保持されること
    planner_calls = []

    class MockPlanner:
        async def plan(self, *args, **kwargs):
            planner_calls.append((args, kwargs))
            return {}

    state = {
        "sequence_id": "seq_child_01",
        "operation_idempotency_key": "completed-reopen-synthetic-operation",
        "stage": "scheduled",
        "generation_started": False,
        "planning": {"status": "applied", "result": {"scenes": []}},
        "prompt_compilation": {"status": "completed", "job_ids": ["job_1"]},
    }

    seq_obj = SimpleNamespace(
        id="seq_child_01",
        provenance={AUTOMATION_PROVENANCE_KEY: state},
        items=[],
    )

    class MemorySeqService:
        async def get(self, seq_id):
            return seq_obj

        async def _persist(self, seq_id, new_state, **kwargs):
            pass

    service = StoryboardAutomationService(
        MemorySeqService(),
        planner=MockPlanner(),
    )

    # resumeの呼び出し
    resumed = await service.resume("seq_child_01")

    # planning/compilation完了済みのため、LLM planは再送されない（calls: 0）
    assert len(planner_calls) == 0
    assert resumed["stage"] == "scheduled"


@pytest.mark.asyncio
async def test_saved_sequence_runs_resume_and_regeneration_creates_new_runs():
    from generation_studio.sequence import InMemorySequenceStore, SequenceService, SequenceConflict
    from generation_studio.sequence_postgres import PostgresSequenceService

    scope = make_worker_scope().model_copy(update={"principal_id": USER_PID, "role": MembershipRole.EDITOR})
    ids = ["run_mDM0QqidjE_OLm0Ph-nCl_Pq", "run_5s4HimVkq-O4jNK9YgmWQLBy", "run_jVJwfepFSx5myBYaXS4qcdFV"]
    records, created, reads = {}, [], []

    class Store:
        async def create_run(self, scope, payload, idempotency_key, enqueue=True):
            run_id = ids[len(created)] if len(created) < 3 else f"run_new_{len(created)}"
            created.append(run_id)
            records[run_id] = SimpleNamespace(run_id=run_id, status="succeeded", request_json=payload, output_asset_ids=())
            return SimpleNamespace(run=records[run_id])

        async def get_run(self, scope, run_id):
            reads.append((scope.principal_id, run_id))
            return records[run_id]

        async def get_run_by_idempotency(self, scope, key):
            return None

    adapter = PostgresSequenceService.__new__(PostgresSequenceService)
    adapter.run_store, adapter.run_request_enricher, adapter._scope = Store(), None, scope
    class Registry:
        def resolve(self, selection_id):
            return {"image_model_selection_id": selection_id, "engine_id": "ien_fixture", "family_id": "ifm_fixture", "model_id": "imd_fixture", "executor_kind": "remote_image", "provider_id": "novelai", "provider_model_id": "model", "settings": {}}
    service = SequenceService(store=InMemorySequenceStore(), selection_resolver=Registry(), async_run_queue_hook=adapter._queue_existing_run, async_run_reconcile_hook=adapter._reconcile_existing_run)
    seq = service.create({"id": "seq_existing", "title": "Parent", "image_model_selection_id": "ims_fixture", "items": [{"item_id": f"sqi_scene_{i}", "title": f"Scene {i}", "visual_prompt": f"prompt {i}"} for i in range(3)]})
    operation = "general-auto-series-20261101"
    await service.generate_all_async(seq.id, operation_idempotency_key=operation)
    from generation_studio.storyboard_automation import StoryboardAutomationRequest
    class AsyncSequence:
        def __getattr__(self, name):
            return getattr(service, name)
        async def generate_all(self, sequence_id, **kwargs):
            return await service.generate_all_async(sequence_id, **kwargs)

    automation = StoryboardAutomationService(AsyncSequence())
    request = StoryboardAutomationRequest(sequence_id=seq.id, operation_idempotency_key=operation, postprocess_enabled=False)
    state = automation._initial_state(request, "auto_fixture", "digest")
    state.update(stage="generating", planning={"status": "applied"}, prompt_compilation={"status": "completed", "job_ids": ["job_saved"]}, claim_released=True)
    await automation._persist(seq.id, state)
    result = await automation.resume(seq.id)
    resumed = service.get(seq.id)
    assert result["generation_started"] is True
    assert result["prompt_compilation"]["job_ids"] == ["job_saved"]
    assert len(result["scenes"]) == 3
    assert [item.latest_run.run_id for item in resumed.items] == ids
    assert len(created) == 3 and [run_id for _, run_id in reads] == ids
    original = dict(records[ids[0]].request_json)
    for field, value in (("scene_id", "sqi_other"), ("scenario_id", "seq_other"), ("idempotency_key", "other-operation")):
        records[ids[0]].request_json = {**original, field: value}
        with pytest.raises(SequenceConflict):
            await service.generate_all_async(seq.id, operation_idempotency_key=operation)
        assert len(created) == 3
    records[ids[0]].request_json = original
    regenerated = await service.generate_all_async(seq.id, operation_idempotency_key="intentional-regeneration-01")
    assert len(created) == 6
    assert all(item.latest_run.run_id not in ids for item in regenerated.items)
    assert [item.latest_run.regeneration_of_run_id for item in regenerated.items] == ids

    child = service.create({"id": "seq_child", "title": "Child", "image_model_selection_id": "ims_fixture", "items": [{"item_id": f"sqi_child_{i}", "title": f"Scene {i}", "visual_prompt": f"child prompt {i}"} for i in range(3)]})
    child_request = StoryboardAutomationRequest(sequence_id=child.id, operation_idempotency_key="child-operation-01", postprocess_enabled=False)
    child_state = automation._initial_state(child_request, "auto_child", "digest")
    child_state.update(stage="scheduled", planning={"status": "applied"}, prompt_compilation={"status": "completed", "job_ids": ["child_job_saved"]}, claim_released=True)
    await automation._persist(child.id, child_state)
    child_result = await automation.resume(child.id)
    assert child_result["generation_started"] is True
    assert child_result["prompt_compilation"]["job_ids"] == ["child_job_saved"]
    assert len(created) == 9
    assert len({item.latest_run.run_id for item in service.get(child.id).items}) == 3


@pytest.mark.asyncio
async def test_membership_query_compiles_without_self_join():
    from sqlalchemy.dialects import postgresql

    statements = []

    class Session:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def scalar(self, statement):
            statements.append(str(statement.compile(dialect=postgresql.dialect())))
            return "editor"

    service = MockSequenceService()
    service.sequences["seq_parent"] = MagicMock(provenance={})
    service.origins["seq_parent"] = {"creator_principal_id": USER_PID, "workspace_id": WSP_ID, "project_id": PRJ_ID}
    await resolve_storyboard_requester_scope("seq_parent", worker_scope=make_worker_scope(), session_factory=Session, sequence_service=service)
    sql = statements[0].lower()
    assert sql.count("join project_memberships ") == 1
    assert "from principals join workspace_memberships " in sql


@pytest.mark.asyncio
async def test_missing_database_factory_is_rejected():
    service = MockSequenceService()
    service.sequences["seq_parent"] = MagicMock(provenance={})
    service.origins["seq_parent"] = {"creator_principal_id": USER_PID, "workspace_id": WSP_ID, "project_id": PRJ_ID}
    with pytest.raises(ScopeViolation, match="session factory"):
        await resolve_storyboard_requester_scope("seq_parent", worker_scope=make_worker_scope(), session_factory=None, sequence_service=service)


@pytest.mark.asyncio
async def test_invalid_resolved_scope_is_rejected():
    service = MockSequenceService()
    coordinator = StoryboardAutomationCoordinator(scope=make_worker_scope(), sequence_service=service, scope_resolver=lambda _: None)
    with pytest.raises(ScopeViolation, match="invalid scope"):
        await coordinator.resolve_scope("seq_parent")

@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["missing_receipt", "mismatched_receipt", "other_human", "worker_revoked", "invalid_role"])
async def test_child_rejects_invalid_origin_or_membership(case):
    service = MockSequenceService()
    parent_ref = {"sequence_id": "parent", "operation_idempotency_key": "child-op"}
    service.sequences["parent"] = MagicMock(provenance={"storyboard_automation": {"schedule": {
        "child_sequence_id": "child", "child_operation_idempotency_key": "child-op"}}})
    service.sequences["child"] = MagicMock(provenance={"storyboard_schedule_parent": parent_ref})
    service.origins["parent"] = {"creator_principal_id": USER_PID, "workspace_id": WSP_ID, "project_id": PRJ_ID}
    service.origins["child"] = {"creator_principal_id": WORKER_PID, "workspace_id": WSP_ID, "project_id": PRJ_ID,
        "creation_receipt": {"operation_idempotency_key": "child-op", "request_digest": "digest"}}
    if case == "missing_receipt":
        service.origins["child"]["creation_receipt"] = None
    elif case == "mismatched_receipt":
        service.origins["child"]["creation_receipt"]["operation_idempotency_key"] = "other"
    elif case == "other_human":
        service.origins["child"]["creator_principal_id"] = "other-human"

    class Session:
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def scalar(self, statement):
            from sqlalchemy.dialects import postgresql
            sql = str(statement.compile(dialect=postgresql.dialect())).lower()
            assert sql.count("join project_memberships ") == 1
            assert "from principals join workspace_memberships " in sql
            if "principals.id as" in sql or sql.startswith("select principals.id "):
                return None if case == "worker_revoked" else WORKER_PID
            return "invalid" if case == "invalid_role" else "editor"

    with pytest.raises(ScopeViolation):
        await resolve_storyboard_requester_scope("child", worker_scope=make_worker_scope(), session_factory=Session, sequence_service=service)
