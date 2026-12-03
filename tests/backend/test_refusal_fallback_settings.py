from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from generation_studio.security import MembershipRole, ScopeContext

from apps.api.main import create_app


def owner_scope() -> ScopeContext:
    return ScopeContext(
        workspace_id="wsp_fallback01",
        project_id="prj_fallback01",
        principal_id="prn_fallback01",
        session_id="ses_fallback01",
        role=MembershipRole.OWNER,
    )


def test_settings_get_includes_secret_free_refusal_fallback(monkeypatch) -> None:
    monkeypatch.delenv("GENERATION_STUDIO_LLM_REFUSAL_FALLBACK", raising=False)
    monkeypatch.delenv("GENERATION_STUDIO_LLM_REFUSAL_FALLBACK_ORDER", raising=False)
    with TestClient(create_app(scope=owner_scope())) as client:
        response = client.get("/api/v1/settings/llm/providers")
    assert response.status_code == 200
    payload = response.json()["refusal_fallback"]
    assert payload["enabled"] is True
    assert payload["order"][0] == "llp_grok_gateway"
    assert payload["available_order"] == ["llp_grok_gateway", "llp_deepinfra_cloud", "llp_local_openai"]
    assert "AI_GATEWAY_API_KEY" not in response.text


def test_settings_put_persists_refusal_fallback_to_isolated_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GENERATION_STUDIO_LLM_REFUSAL_FALLBACK", "1")
    monkeypatch.setenv("GENERATION_STUDIO_LLM_REFUSAL_FALLBACK_ORDER", "grok,deepinfra,local_openai")
    env_path = tmp_path / ".env"
    env_path.write_text("OPENAI_API_KEY=keep-me\n", encoding="utf-8")
    with TestClient(create_app(scope=owner_scope(), provider_env_path=env_path)) as client:
        forbidden = client.put(
            "/api/v1/settings/llm/refusal-fallback",
            json={"enabled": False, "order": ["llp_grok_gateway"]},
        )
        assert forbidden.status_code == 200
        payload = forbidden.json()["refusal_fallback"]
        assert payload["enabled"] is False
        assert payload["order"] == ["llp_grok_gateway"]
    content = env_path.read_text(encoding="utf-8")
    assert "GENERATION_STUDIO_LLM_REFUSAL_FALLBACK=0" in content
    assert "GENERATION_STUDIO_LLM_REFUSAL_FALLBACK_ORDER=grok" in content
    assert "OPENAI_API_KEY=keep-me" in content
    assert "keep-me" not in payload["order"]


def test_refusal_fallback_put_requires_admin(tmp_path: Path) -> None:
    viewer = owner_scope().model_copy(update={"role": MembershipRole.VIEWER})
    env_path = tmp_path / ".env"
    with TestClient(create_app(scope=viewer, provider_env_path=env_path)) as client:
        assert client.put("/api/v1/settings/llm/refusal-fallback", json={"enabled": False}).status_code == 403
    assert not env_path.exists()
