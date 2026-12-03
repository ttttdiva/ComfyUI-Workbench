from fastapi.testclient import TestClient

from apps.api.main import FakeRunStore, create_app
from apps.worker.runner import StudioWorker, WorkerConfig
from generation_studio.domain import MembershipRole
from generation_studio.prompt_profiles import PROMPT_PROFILES
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from generation_studio.variation_program import render_free_text_prompt
from tests.backend.test_anima_model_profiles import Adapter, BF16, resolve, scope


def test_free_text_profile_preserves_at_and_parentheses():
    text = '@name,a,, 1.2::blue::,(intentional)'
    assert render_free_text_prompt(text, profile=PROMPT_PROFILES['sdxl']) == '@name, a, (blue:1.2), (intentional)'
    assert render_free_text_prompt('(blue:1.2)', profile=PROMPT_PROFILES['novelai']) == '1.2::blue::'


def test_manual_image_profile_and_manifest(tmp_path):
    current_scope = scope()
    queue = FakeRunStore()
    adapter = Adapter()
    app = create_app(queue=queue, scope=current_scope, auth_resolver=FakeScopeResolver(current_scope), adapter=adapter)
    _, public, _ = resolve(BF16)
    text = 'artist:name,blue,, 1.2::sky::,(intentional)'
    negative = 'artist:bad,, 1.3::blur::'
    with TestClient(app) as client:
        def submit(key):
            response = client.post('/api/v1/image-generations', json={
                'image_model_selection_id': public.image_model_selection_id,
                'prompt': text, 'negative_prompt': negative, 'idempotency_key': key,
            })
            assert response.status_code == 202, response.text
            return queue._runs[response.json()['run_id']]
        off = submit('phase1b-profile-off')
        assert off.request_json['prompt'] == text
        assert off.request_json['negative_prompt'] == negative
        assert 'prompt_profile_provenance' not in off.request_json
        assert client.put('/api/v1/project/settings', json={'prompt_profile_rules_enabled': True}).status_code == 200
        on = submit('phase1b-profile-on')
    request = on.request_json
    assert request['prompt'] == '@name, blue, (sky:1.2), (intentional)'
    assert request['negative_prompt'] == '@bad, (blur:1.3)'
    provenance = request['prompt_profile_provenance']
    assert provenance == {'prompt_profile_rules_enabled': True, 'prompt_profile_id': 'anima', 'prompt_profile_version': '1', 'user_prompt': text, 'user_negative_prompt': negative, 'provider_prompt': request['prompt'], 'provider_negative_prompt': request['negative_prompt']}
    worker = StudioWorker(queue, adapter, CasStorage(tmp_path), current_scope.model_copy(update={'role': MembershipRole.WORKER}), WorkerConfig('phase1b-manifest'))
    assert worker._manifest(on).provenance['prompt_profile'] == provenance

