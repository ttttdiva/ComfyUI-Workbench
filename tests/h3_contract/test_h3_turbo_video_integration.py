"""合成 Registry/runtime 証拠を用いた通常 Video HTTP 契約。実機証明ではない。"""
from __future__ import annotations

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.h3_turbo_registry import validate_turbo_registry_contract
from generation_studio.queue import InMemoryRunQueue
from generation_studio.video import InMemoryVideoStore, InMemoryVideoWorkflowRegistry
from tests.h3_contract.test_h3_turbo_registry_contract import contract
from tests.h3_contract.test_h3_turbo_request import selection, selector
from tests.h3_contract.test_h3_turbo_receipt import evidence


class TrustedFixtureVerifier:
    """Receipt 検証境界の合成代役。実 runtime を認証しない。"""

    def __init__(self, ready: bool):
        self.ready = ready
        self.calls = 0

    async def verify_h3_turbo(self, selected):
        self.calls += 1
        assert selected.evidence['turbo_registry']['mode'] == 'T2VA'
        return self.ready


def setup(ready):
    scope = ScopeContext(principal_id='prn_turbotest01', session_id='ses_turbotest01',
        workspace_id='wsp_turbotest01', project_id='prj_turbotest01', role=MembershipRole.OWNER)
    args = contract()
    evidence = validate_turbo_registry_contract(**args)
    selected = selector().model_copy(update={
        'selector_id': args['selector_id'], 'workflow_version_id': args['workflow'].id,
        'render_profile_id': args['render_profile_id'],
        'evidence': {**selector().evidence, **evidence},
    })
    registry = InMemoryVideoWorkflowRegistry()
    registry.register(selected, workspace_id=scope.workspace_id, project_id=scope.project_id)
    queue = InMemoryRunQueue()
    verifier = TrustedFixtureVerifier(ready)
    store = InMemoryVideoStore(queue, workflow_registry=registry, h3_turbo_verifier=verifier)
    return scope, args, selected, queue, verifier, store


def plan_and_apply(client, scope, selected, steps):
    chosen = selection(workflow_selector_id=selected.selector_id,
        workflow_version_id=selected.workflow_version_id, render_profile_id=selected.render_profile_id,
        generation_method='h3_turbo', relay_hires=False,
        named_parameters=[{'name': 'steps', 'value': steps}])
    response = client.post('/api/v1/video/plans/manual', json={
        'workspace_id': scope.workspace_id, 'project_id': scope.project_id,
        'mode': 'manual', 'prompt': 'fixture', 'workflow_selection': chosen, 'asset_bindings': [],
        'media_settings': {'duration_ms': 1625, 'fps': 24, 'codec': 'h264',
            'audio': {'enabled': False, 'codec': 'none'},
            'poster': {'enabled': False, 'mode': 'first_frame'}},
        'idempotency_key': 'turbo-integration-plan',
    })
    assert response.status_code == 201, response.text
    plan = response.json()
    assert plan['workflow_selection']['h3_turbo_settings'] == {'steps': steps, 'strength': 1.0, 'low_vram': False}
    restored = client.get('/api/v1/video/plans/' + plan['video_plan_id'])
    assert restored.status_code == 200
    assert restored.json()['workflow_selection'] == plan['workflow_selection']
    response = client.post(f"/api/v1/video/plans/{plan['video_plan_id']}/preview", json={
        'idempotency_key': 'turbo-integration-preview', 'expected_plan_checksum': plan['plan_checksum']})
    assert response.status_code == 200, response.text
    preview = response.json()
    response = client.post(f"/api/v1/video/previews/{preview['video_preview_id']}/apply", json={
        'idempotency_key': 'turbo-integration-apply', 'expected_preview_checksum': preview['preview_checksum'], 'confirmed': True})
    assert response.status_code == 202, response.text
    return plan, response.json()


@pytest.mark.parametrize('steps', [4, 6, 8])
def test_video_http_submit_and_history_pin_source_and_settings(steps):
    scope, args, selected, queue, verifier, store = setup(True)
    with TestClient(create_app(scope=scope, queue=queue, video_store=store)) as client:
        plan, application = plan_and_apply(client, scope, selected, steps)
        response = client.post(f"/api/v1/video/applications/{application['video_application_id']}/run", json={
            'idempotency_key': 'turbo-integration-run', 'proposal_checksum': application['proposal_checksum']})
        assert response.status_code == 202, response.text
        job = response.json()
        assert (job['generation_method'], job['relay_hires'], job['turbo_steps']) == ('h3_turbo', False, steps)
        history = client.get('/api/v1/video/jobs')
        assert history.status_code == 200
        item = next(item for item in history.json()['items'] if item['video_job_id'] == job['video_job_id'])
        assert (item['generation_method'], item['relay_hires'], item['turbo_steps']) == ('h3_turbo', False, steps)
        assert client.get('/api/v1/video/jobs/' + job['video_job_id']).json()['turbo_steps'] == steps
        request = deepcopy(queue._runs[job['run_id']].request_json)
        assert request['workflow_selection'] == plan['workflow_selection']
        assert request['h3_turbo_settings'] == {'steps': steps, 'strength': 1.0, 'low_vram': False}
        assert request['compiled_graph_hash'] == args['source'].compiled_graph_hash
        assert request['h3_turbo_registry']['source_graph_hash'] == args['source'].compiled_graph_hash
        assert request['h3_turbo_registry']['source_workflow_version_id'] == args['source'].id
        assert request['h3_mode'] == 'T2VA'
        assert verifier.calls >= 1


def test_video_http_missing_runtime_proof_cannot_create_run():
    scope, _, selected, queue, verifier, store = setup(False)
    with TestClient(create_app(scope=scope, queue=queue, video_store=store)) as client:
        _, application = plan_and_apply(client, scope, selected, 6)
        response = client.post(f"/api/v1/video/applications/{application['video_application_id']}/run", json={
            'idempotency_key': 'turbo-integration-run', 'proposal_checksum': application['proposal_checksum']})
        assert response.status_code in (400, 409, 422, 503), response.text
        assert not queue._runs
        assert verifier.calls >= 1


def test_submission_snapshot_isolated_from_registry_mutation():
    scope, _, selected, queue, _, store = setup(True)
    with TestClient(create_app(scope=scope, queue=queue, video_store=store)) as client:
        _, application = plan_and_apply(client, scope, selected, 6)
        response = client.post(f"/api/v1/video/applications/{application['video_application_id']}/run", json={
            'idempotency_key': 'turbo-integration-run', 'proposal_checksum': application['proposal_checksum']})
        assert response.status_code == 202, response.text
        run = queue._runs[response.json()['run_id']]
        original = deepcopy(run.request_json)
        selected.evidence['turbo_registry']['roles'].append('first_frame')
        assert run.request_json == original


@pytest.mark.parametrize('valid', [True, False, 'old'])
def test_video_http_rejects_generic_signed_runtime_receipt(evidence, monkeypatch, valid):
    from pathlib import Path
    from generation_studio import h3_turbo_readiness as readiness
    from generation_studio.h3_turbo_receipt import H3TurboExecutionVerifier, H3TurboRuntimeProvider

    scope, _, selected, queue, _, store = setup(True)
    async def identity():
        return deepcopy(evidence['identity'])
    async def receipt():
        if not valid:
            return None
        envelope = deepcopy(evidence['receipt'])
        if valid == 'old':
            del envelope['payload']['dependencies']['base_name']
            envelope['signature'] = evidence['sign'](envelope['payload'])
        return envelope
    async def object_info():
        return {'fixture': True}
    monkeypatch.setattr(readiness, 'inspect_h3_turbo_dependencies', lambda **kwargs: evidence['snapshot'])
    provider = H3TurboRuntimeProvider(authority=evidence['authority'], process_identity=identity,
        receipt=receipt, object_info=object_info, node_directory=Path('unused'),
        lora_search_roots=[], diffusion_search_roots=[])
    store.h3_turbo_verifier = H3TurboExecutionVerifier(registry=store.workflow_registry, runtime_provider=provider)
    with TestClient(create_app(scope=scope, queue=queue, video_store=store)) as client:
        _, application = plan_and_apply(client, scope, selected, 6)
        response = client.post(f"/api/v1/video/applications/{application['video_application_id']}/run", json={
            'idempotency_key': 'turbo-integration-run', 'proposal_checksum': application['proposal_checksum']})
        assert response.status_code in (400, 409, 422, 503), response.text
        assert not queue._runs



@pytest.mark.parametrize('reason', ['h3_turbo_submission_uncertain', 'output_recovery_uncertain', 'h3_turbo_execution_receipt_invalid'])
def test_quarantined_uncertain_turbo_cannot_retry_or_create_run(reason):
    from generation_studio.domain import RunStatus

    scope, _, selected, queue, _, store = setup(True)
    with TestClient(create_app(scope=scope, queue=queue, video_store=store)) as client:
        _, application = plan_and_apply(client, scope, selected, 6)
        response = client.post(f"/api/v1/video/applications/{application['video_application_id']}/run", json={
            'idempotency_key': 'turbo-integration-run', 'proposal_checksum': application['proposal_checksum']})
        assert response.status_code == 202, response.text
        job = response.json()
        run = queue._runs[job['run_id']]
        # Worker が保存した隔離済み Run の回復状態を合成する。
        run.status = RunStatus.QUARANTINED
        run.quarantine_reason = reason
        projected = client.get('/api/v1/video/jobs/' + job['video_job_id'])
        assert projected.status_code == 200
        assert projected.json()['status'] == 'quarantined'
        assert projected.json()['error']['code'] == reason
        assert projected.json()['error']['retryable'] is False
        response = client.post('/api/v1/video/jobs/' + job['video_job_id'] + '/retry',
            json={'idempotency_key': 'turbo-integration-retry'})
        assert response.status_code in (400, 409, 422, 503), response.text
        assert set(queue._runs) == {job['run_id']}


