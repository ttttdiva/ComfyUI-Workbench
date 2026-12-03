from datetime import datetime, timedelta, timezone
from copy import deepcopy
import pytest
from sqlalchemy import BigInteger, select
from sqlalchemy.ext.compiler import compiles
from generation_studio.domain import ScopeContext, MembershipRole, IdempotencyConflict, ScopeViolation
from generation_studio.llm import PostgresPromptStore, MUSE_REMOTE_PROVIDER_ID, MUSE_REMOTE_MODEL_ID
from generation_studio.models import PromptGenerationJobRecord, LLMEventRecord
from tests.llm_contract.test_postgres_prompt_sql_order import prompt_order_db, JOB_ID, WORKSPACE_ID, PROJECT_ID, PRINCIPAL_ID
from tests.backend.test_muse_native_provider import request

@compiles(BigInteger, 'sqlite')
def _integer_for_sqlite(_type, _compiler, **_kw):
    return 'INTEGER'

OP = 'c73-muse-native-' + 'a' * 64 + '-0'
CANVAS = 'cvs_synthetic_0001'

def scope(role=MembershipRole.OWNER, principal=PRINCIPAL_ID):
    return ScopeContext(principal_id=principal, session_id='ses_synthetic_0001', workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, role=role)

async def seed(factory):
    req0 = request()
    req = type(req0).model_validate({**req0.model_dump(), 'canvas_selected_node_ids': (), 'canvas_context': dict(req0.canvas_context, selected_node_ids=[]), 'canvas_tools_enabled': False, 'canvas_tool_sources': (), 'canvas_tagger_license_acknowledged': False, 'canvas_material_tools_enabled': True})
    native = {'session': {'state': 'ready', 'session_id': 'synthetic'}, 'turns': {OP: {'state': 'in_flight', 'session_id': 'synthetic', 'baseline': 0, 'digest': 'b' * 64}}, 'tools': {}}
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        row.media, row.purpose = 'canvas', 'canvas_plan'
        row.request_json = req.model_dump(mode='json')
        row.provider_id, row.model_id = MUSE_REMOTE_PROVIDER_ID, MUSE_REMOTE_MODEL_ID
        row.status, row.error_code, row.attempt, row.fencing_token = 'failed', 'provider_unavailable', 1, 5
        row.created_at = datetime.now(timezone.utc) - timedelta(hours=1)
        row.muse_native_state = native
        session.add(LLMEventRecord(workspace_id=WORKSPACE_ID, project_id=PROJECT_ID,
                                   event_id='evt_synthetic_failed', event_type='prompt_generation.failed',
                                   payload_json={'job_id': JOB_ID, 'error_code': 'provider_unavailable'}))
        await session.commit()
    return req.model_dump(mode='json'), native

@pytest.mark.asyncio
async def test_owner_request_replay_and_fenced_claim(prompt_order_db, monkeypatch):
    factory, _ = prompt_order_db
    original, native = await seed(factory)
    store = PostgresPromptStore(factory)
    result = await store.request_muse_history_recovery(scope(), CANVAS, JOB_ID, expected_fence=5, request_id='recovery1')
    assert result['fencing_token'] == 6
    assert await store.request_muse_history_recovery(scope(), CANVAS, JOB_ID, expected_fence=5, request_id='recovery1') == result
    with pytest.raises(IdempotencyConflict):
        await store.request_muse_history_recovery(scope(), CANVAS, JOB_ID, expected_fence=5, request_id='recovery2')
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        assert row.request_json == original
        assert all(row.muse_native_state[k] == native[k] for k in native)
        events = (await session.scalars(select(LLMEventRecord).order_by(LLMEventRecord.sequence))).all()
        assert [event.event_type for event in events] == ['prompt_generation.failed', 'prompt_generation.history_recovery_requested']
        assert events[0].payload_json == {'job_id': JOB_ID, 'error_code': 'provider_unavailable'}
    async def no_write(*args, **kwargs): pass
    monkeypatch.setattr(store, '_write', no_write)
    claimed = await store.claim_job(scope(), worker_id='wrk_synthetic_0001', job_id=JOB_ID)
    assert claimed.attempt == 1 and claimed.fencing_token == 7
    assert claimed.history_recovery_requested_at > claimed.created_at
    assert await store.claim_job(scope(), worker_id='wrk_synthetic_0002', job_id=JOB_ID) is None
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        assert row.muse_native_state['recovery']['state'] == 'running'

@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['acl', 'creator', 'fence', 'session', 'missing', 'ambiguous'])
async def test_denials_do_not_queue(prompt_order_db, case):
    factory, _ = prompt_order_db
    await seed(factory)
    if case in {'session', 'missing', 'ambiguous'}:
        async with factory() as session:
            row = await session.get(PromptGenerationJobRecord, JOB_ID)
            native = deepcopy(row.muse_native_state)
            if case == 'session': native['session']['session_id'] = 'different'
            if case == 'missing': native['turns'] = {}
            if case == 'ambiguous': native['turns']['c73-muse-native-' + 'c' * 64 + '-0'] = native['turns'][OP]
            row.muse_native_state = native
            await session.commit()
    actor = scope(MembershipRole.VIEWER) if case == 'acl' else scope(principal='prn_different_0001') if case == 'creator' else scope()
    with pytest.raises((ScopeViolation, KeyError, IdempotencyConflict)):
        await PostgresPromptStore(factory).request_muse_history_recovery(actor, CANVAS, JOB_ID, expected_fence=4 if case == 'fence' else 5, request_id='recovery1')
    async with factory() as session:
        row = await session.get(PromptGenerationJobRecord, JOB_ID)
        assert row.status == 'failed'
        assert [event.event_type for event in (await session.scalars(select(LLMEventRecord))).all()] == ['prompt_generation.failed']
