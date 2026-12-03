from fastapi.testclient import TestClient

from apps.api.main import FakeRunStore, create_app
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.security import FakeScopeResolver


def test_project_prompt_profile_settings_api() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )
    client = TestClient(create_app(auth_resolver=FakeScopeResolver(scope), run_store=FakeRunStore()))
    path = "/api/v1/project/settings"
    assert client.get(path).json() == {"prompt_profile_rules_enabled": False}
    assert client.put(path, json={"prompt_profile_rules_enabled": True}).json() == {"prompt_profile_rules_enabled": True}
    assert client.get(path).json() == {"prompt_profile_rules_enabled": True}
    assert client.put(path, json={"prompt_profile_rules_enabled": False}).json() == {"prompt_profile_rules_enabled": False}
    assert client.put(path, json={"prompt_profile_rules_enabled": True, "extra": 1}).status_code == 422


def test_viewer_cannot_change_project_prompt_profile_settings() -> None:
    scope = ScopeContext(
        principal_id=opaque_id("prn"), session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"),
        role=MembershipRole.VIEWER,
    )
    client = TestClient(create_app(auth_resolver=FakeScopeResolver(scope), run_store=FakeRunStore()))
    assert client.get("/api/v1/project/settings").json() == {"prompt_profile_rules_enabled": False}
    assert client.put("/api/v1/project/settings", json={"prompt_profile_rules_enabled": True}).status_code == 404
