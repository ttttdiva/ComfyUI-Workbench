import asyncio
import copy
import hashlib
import json

import pytest

from generation_studio.storyboard_automation import StoryboardAutomationService
from tests.backend.test_storyboard_automation import _service
from tests.backend.test_storyboard_planner import _proposal


@pytest.mark.parametrize('pose_flag', [None, True, False])
def test_postgres_proposal_receipt_roundtrip(pose_flag):
    from generation_studio.sequence_postgres import PostgresSequenceService, _canvas_payload
    from generation_studio.models import Canvas, CanvasRevision
    from generation_studio.storyboard_planner import StoryboardPlannerProposal, storyboard_proposal_checksum
    from tests.backend.test_sequence_postgres import _scope

    service, sequence_id = _service()
    proposal = _proposal(sequence_id, service.get(sequence_id).revision, count=1).model_dump(mode='json')
    proposal['source'] = {'provider_id': 'llp_synthetic', 'model_id': 'lmd_synthetic'}
    if pose_flag is not None:
        proposal['scenes'][0]['uses_drawn_pose'] = pose_flag
    typed = StoryboardPlannerProposal.model_validate(proposal)
    checksum = storyboard_proposal_checksum(typed)
    payload = service.get(sequence_id).model_dump(mode='json')
    payload['provenance'] = {'storyboard_automation': {'planning': {'proposal': typed.model_dump(mode='json'), 'proposal_checksum': checksum}}, 'storyboard_planner': {'applied_operations': [{'operation_idempotency_key': 'synthetic-plan-key', 'proposal_checksum': checksum}]}}
    class FakeSession:
        def __init__(self):
            self.rows = []
        async def scalars(self, _query):
            return self
        def all(self):
            return []
        def add(self, row):
            self.rows.append(row)
        async def flush(self):
            pass

    async def persist_and_load():
        scope = _scope()
        view = PostgresSequenceService(lambda: None).for_scope(scope)
        session = FakeSession()
        await view._persist(scope, 'generation_sequence', sequence_id, 'synthetic', payload, session=session)
        canvas = next(row for row in session.rows if isinstance(row, Canvas))
        revision = next(row for row in session.rows if isinstance(row, CanvasRevision))
        revision.graph_json = json.loads(json.dumps(revision.graph_json))
        async def rows(request_scope):
            return [(canvas, revision)] if request_scope == scope else []
        view._rows = rows
        foreign = PostgresSequenceService(lambda: None).for_scope(scope.model_copy(update={'project_id': 'prj_foreign_fixture'}))
        foreign._rows = rows
        assert await foreign.get(sequence_id) is None
        return await view.get(sequence_id)

    restored = asyncio.run(persist_and_load())
    planning = restored.provenance['storyboard_automation']['planning']
    receipt = restored.provenance['storyboard_planner']['applied_operations'][0]
    assert storyboard_proposal_checksum(StoryboardPlannerProposal.model_validate(planning['proposal'])) == planning['proposal_checksum'] == receipt['proposal_checksum']
    invalid = copy.deepcopy(payload)
    invalid['provenance']['storyboard_automation']['planning']['proposal']['unexpected'] = 'invalid'
    invalid_safe = _canvas_payload(invalid, kind='generation_sequence')
    assert 'provider_id' not in invalid_safe['provenance']['storyboard_automation']['planning']['proposal']['source']
    assert 'provider_id' not in _canvas_payload(payload, kind='generation_sequence_template')['provenance']['storyboard_automation']['planning']['proposal']['source']


def test_legacy_four_material_schema_proposal_checksum():
    from generation_studio.storyboard_planner import StoryboardPlannerProposal, StoryboardPlannerRequest, storyboard_proposal_checksum
    from generation_studio.sequence_postgres import _canvas_payload

    service, sequence_id = _service()
    legacy = _proposal(sequence_id, service.get(sequence_id).revision).model_dump(mode='json')
    assert 'uses_drawn_pose' not in legacy['scenes'][0]
    old_digest = hashlib.sha256(json.dumps({k: v for k, v in legacy.items() if k != 'created_at'}, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()
    materials = {name: {'candidate_id': 'vpc_' + name, 'component_revision_id': 'vpcr_' + name, 'label': name, 'revision': 1} for name in ('location', 'character', 'outfit', 'emotion')}
    request = StoryboardPlannerRequest(storyboard_id=sequence_id, base_revision=1, scene_count=1, material_selection=materials)
    assert request.material_selection.pose is None
    legacy_request = request.model_dump(mode='json')
    legacy_request['material_selection'].pop('pose')
    saved = _canvas_payload({'provenance': {'storyboard_automation': {'planning': {'request': legacy_request, 'proposal': legacy}}}}, kind='generation_sequence')
    loaded = json.loads(json.dumps(saved))['provenance']['storyboard_automation']['planning']
    assert StoryboardPlannerRequest.model_validate(loaded['request']).material_selection.pose is None
    assert storyboard_proposal_checksum(StoryboardPlannerProposal.model_validate(loaded['proposal'])) == old_digest
    assert storyboard_proposal_checksum(StoryboardPlannerProposal.model_validate(legacy)) == old_digest


@pytest.mark.parametrize('case', ['match', 'provider', 'checksum', 'child', 'missing_receipt'])
def test_legacy_postgres_proposal_recovery_is_checksum_bound(case, monkeypatch):
    from generation_studio.sequence_postgres import PostgresSequenceService, _canvas_payload
    from generation_studio.storyboard_planner import StoryboardPlannerRequest

    async def exercise():
        service, sequence_id = _service()
        service.generate_all(sequence_id, operation_idempotency_key='synthetic-existing-run')
        automation = StoryboardAutomationService(service)
        proposal = _proposal(sequence_id, service.get(sequence_id).revision, count=1).model_dump(mode='json')
        proposal['source'] = {'provider_id': 'llp_synthetic', 'model_id': 'lmd_synthetic'}
        original = automation._persist

        async def interrupt(sequence_id, state, **kwargs):
            if state.get('planning', {}).get('status') == 'applied':
                raise asyncio.CancelledError()
            return await original(sequence_id, state, **kwargs)

        monkeypatch.setattr(automation, '_persist', interrupt)
        with pytest.raises(asyncio.CancelledError):
            await automation.start({'sequence_id': sequence_id, 'operation_idempotency_key': 'synthetic-legacy-replay', 'proposal': proposal, 'postprocess_enabled': False})
        monkeypatch.setattr(automation, '_persist', original)
        snapshot = service.get(sequence_id)
        edited_items = [item.model_dump(mode='json') for item in snapshot.items]
        edited_items[0]['title'] = 'synthetic human edit after apply'
        snapshot = service.update(sequence_id, {'revision': snapshot.revision, 'items': edited_items})
        payload = snapshot.model_dump(mode='json')
        state = payload['provenance']['storyboard_automation']
        state['stage'] = 'waiting_dependency'
        state['claim_released'] = True
        state['planning']['request'] = StoryboardPlannerRequest(
            storyboard_id=sequence_id, base_revision=1, direction='synthetic', scene_count=1,
            provider_id='llp_synthetic', model_id='lmd_synthetic',
        ).model_dump(mode='json')
        state['prompt_compilation'] = {'status': 'pending', 'job_id': 'pgj_formatter_synthetic'}
        safe = _canvas_payload(payload, kind='generation_sequence')
        planning = safe['provenance']['storyboard_automation']['planning']
        planning['proposal']['source'].pop('provider_id')  # 旧 serializer の保存結果
        if case == 'provider':
            planning['request']['provider_id'] = 'llp_other'
        elif case == 'checksum':
            safe['provenance']['storyboard_planner']['applied_operations'][0]['proposal_checksum'] = '0' * 64
        elif case == 'child':
            planning['request']['storyboard_id'] = 'seq_other_synthetic'
        elif case == 'missing_receipt':
            safe['provenance']['storyboard_planner']['applied_operations'] = []
        graph = json.loads(json.dumps({'nodes': [{'payload': {'generation_sequence': safe}}]}))
        restored = PostgresSequenceService._sequence_projection(*PostgresSequenceService._marker(graph))
        service.store.save_sequence(restored)
        item_ids = [item.item_id for item in restored.items]
        runs_before = [item.runs for item in restored.items]
        assert any(runs_before)
        async def stop_before_formatter(*_args):
            return None
        monkeypatch.setattr(automation, '_compile_prompts', stop_before_formatter)
        result = await automation.resume(sequence_id)
        assert result['planning']['status'] == ('applied' if case == 'match' else 'proposal_ready')
        assert result['prompt_compilation']['job_id'] == 'pgj_formatter_synthetic'
        assert [item.item_id for item in service.get(sequence_id).items] == item_ids
        assert [item.runs for item in service.get(sequence_id).items] == runs_before
        assert service.get(sequence_id).items[0].title == 'synthetic human edit after apply'

    asyncio.run(exercise())


def test_reconcile_after_saved_apply_receipt(monkeypatch):
    async def exercise():
        service, sequence_id = _service()
        automation = StoryboardAutomationService(service)
        original = automation._persist

        async def crash_after_apply(sequence_id, state, **kwargs):
            if state.get('planning', {}).get('status') == 'applied':
                raise asyncio.CancelledError()
            return await original(sequence_id, state, **kwargs)

        monkeypatch.setattr(automation, '_persist', crash_after_apply)
        with pytest.raises(asyncio.CancelledError):
            await automation.start({'sequence_id': sequence_id, 'operation_idempotency_key': 'synthetic-receipt-replay', 'proposal': _proposal(sequence_id, service.get(sequence_id).revision, count=1).model_dump(mode='json'), 'postprocess_enabled': False})
        monkeypatch.setattr(automation, '_persist', original)
        state = await automation.get(sequence_id)
        assert state['planning']['status'] == 'proposal_ready'
        snapshot = service.get(sequence_id)
        receipt = snapshot.provenance['storyboard_planner']['applied_operations'][0]
        assert receipt['proposal_checksum'] == state['planning']['proposal_checksum']
        original_item_ids = [item.item_id for item in snapshot.items]
        source_revision = state['planning']['source_sequence_revision']
        state['stage'] = 'waiting_dependency'
        state['claim_released'] = True
        await original(sequence_id, state)
        assert service.get(sequence_id).revision > source_revision + 1
        result = await automation.resume(sequence_id)
        assert result['planning']['status'] == 'applied', result
        assert [item.item_id for item in service.get(sequence_id).items] == original_item_ids
        repeated = await automation.resume(sequence_id)
        assert repeated['planning']['status'] == 'applied'
        assert [item.item_id for item in service.get(sequence_id).items] == original_item_ids

    asyncio.run(exercise())
