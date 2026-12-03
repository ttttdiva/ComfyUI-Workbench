from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.shared_character_service import SharedCharacterService, diff, identity
from apps.api.shared_character_routes import create_shared_character_router
from generation_studio.domain import ScopeContext, MembershipRole


def test_diff_and_connection_identity():
    assert diff({'name': '旧'}, {'name': '新'}) == [{'field':'name', 'before':'旧', 'after':'新'}]
    assert identity('https://example.test', 'one') != identity('https://example.test', 'two')


def test_write_requires_editor():
    scope = ScopeContext(principal_id='prn_testtest', session_id='ses_testtest', workspace_id='wsp_testtest', role=MembershipRole.VIEWER)
    service = SharedCharacterService(None)
    try:
        service.write(scope)
    except Exception as exc:
        assert exc.code == 'forbidden'
    else:
        raise AssertionError('viewer may not write')


def test_routes_reject_untrusted_adoption_body():
    app = FastAPI()
    app.include_router(create_shared_character_router(SharedCharacterService(None), lambda: None))
    client = TestClient(app)
    result = client.post('/api/v1/shared-characters/previews/scp_123/adopt', json={'expected_checksum':'a'*64,'expected_version':0,'idempotency_key':'12345678','profile':{'name':'forged'}})
    assert result.status_code == 422


def test_unexpected_route_errors_are_not_reported_as_unavailable():
    class BrokenService:
        async def status(self):
            raise RuntimeError('unexpected')
    app = FastAPI()
    app.include_router(create_shared_character_router(BrokenService(), lambda: None))
    result = TestClient(app, raise_server_exceptions=False).get('/api/v1/shared-characters/status')
    assert result.status_code == 500


def test_shared_character_errors_reach_the_studio_envelope(monkeypatch):
    from apps.api.main import create_app
    from generation_studio.security import FakeScopeResolver
    from generation_studio.shared_character_service import SharedCharacterError

    scope = ScopeContext(principal_id='prn_testtest', session_id='ses_testtest', workspace_id='wsp_testtest', role=MembershipRole.OWNER)
    response = {}

    async def fail(_self):
        raise SharedCharacterError(response['code'], response['message'], response['status'])

    monkeypatch.setattr(SharedCharacterService, 'status', fail)
    client = TestClient(create_app(auth_resolver=FakeScopeResolver(scope)))
    for status, code, message in [
        (403, 'forbidden', '編集権限が必要です。'),
        (404, 'not_found', 'キャラクターが見つかりません。'),
        (409, 'stale', '候補が変更されています。再確認してください。'),
        (503, 'unavailable', '保存先を利用できません。'),
    ]:
        response.update(status=status, code=code, message=message)
        result = client.get('/api/v1/shared-characters/status')
        assert result.status_code == status
        assert result.json()['error']['code'] == code
        assert result.json()['error']['message'] == message


def test_generation_pin_component_ids_come_from_server_owned_request_fields():
    from apps.api.main import _shared_character_component_ids
    payload = {
        "variation_lineage": {"members": [{"component_id": "vpc_member0001"}], "pinned_fragments": [{"component_id": "vpc_fragment01"}]},
        "prompt_fragment_provenance": [{"component_id": "vpc_promptfrag1"}],
        "material_bindings": [{"handle": "a", "component_id": "vpc_binding001"}],
        "shared_character_pins": [{"component_id": "vpc_forged0001"}],
    }
    assert _shared_character_component_ids(payload) == ["vpc_member0001", "vpc_fragment01", "vpc_promptfrag1", "vpc_binding001"]
    assert _shared_character_component_ids({}) == []
