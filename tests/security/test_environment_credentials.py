"""Provider values live only in the root environment, not application storage."""
from __future__ import annotations

import asyncio
import builtins
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from generation_studio.image_provider import ImageGenerationProviderError
from generation_studio.llm import DeepInfraProvider, ProviderUnavailable
from generation_studio.novelai_image_provider import NovelAIImageProvider
from generation_studio.openai_provider import OpenAIResponsesProvider
from generation_studio.security import MembershipRole, ScopeContext

from apps.api.main import create_app
from apps.worker.main import _build_image_provider_registry

ROOT = Path(__file__).resolve().parents[2]
VARIABLES = (
    "NOVELAI_PERSISTENT_API_TOKEN", "OPENAI_API_KEY", "GEMINI_API_KEY",
    "BFL_API_KEY", "DEEPINFRA_API_KEY", "MINIMAX_H3_V2_API_KEY",
    "FAL_KEY", "COMFY_API_KEY", "AI_GATEWAY_API_KEY",
)


@pytest.fixture(autouse=True)
def isolated_provider_environment(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def owner_scope() -> ScopeContext:
    return ScopeContext(
        workspace_id="wsp_envtest01", project_id="prj_envtest01",
        principal_id="prn_envtest01", session_id="ses_envtest01",
        role=MembershipRole.OWNER,
    )


def test_worker_novelai_uses_the_canonical_environment_value(monkeypatch):
    token = "pst-environment-unit-test-value"
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", token)
    registry, provider = _build_image_provider_registry()
    assert registry.resolve(provider.provider_id, provider.model_id) is provider
    assert provider.configured is True
    assert asyncio.run(provider._resolve_token()) == token
    assert token not in repr(provider.config)
    assert token not in repr(provider)


def test_missing_novelai_token_fails_before_network(caplog):
    provider = NovelAIImageProvider.from_env()
    assert provider.configured is False
    with pytest.raises(ImageGenerationProviderError, match="credential is unavailable"):
        asyncio.run(provider._resolve_token())
    assert caplog.text == ""


@pytest.mark.parametrize("provider_type,variable", [
    (DeepInfraProvider, "DEEPINFRA_API_KEY"),
    (OpenAIResponsesProvider, "OPENAI_API_KEY"),
])
def test_llm_adapters_read_environment_and_fail_closed(provider_type, variable, monkeypatch):
    provider = provider_type()
    with pytest.raises(ProviderUnavailable):
        asyncio.run(provider._auth_headers())
    monkeypatch.setenv(variable, "  ")
    with pytest.raises(ProviderUnavailable):
        asyncio.run(provider._auth_headers())
    monkeypatch.setenv(variable, "env-only-test-key")
    assert asyncio.run(provider._auth_headers()) == {"Authorization": "Bearer env-only-test-key"}


def test_settings_response_is_boolean_only_and_all_credentials_are_covered(monkeypatch, caplog):
    values = {name: "pst-" + name.lower() + "-sentinel" for name in VARIABLES}
    for name, value in values.items():
        monkeypatch.setenv(name, value)
    with TestClient(create_app(scope=owner_scope())) as client:
        response = client.get("/api/v1/settings/llm/providers")
        assert response.status_code == 200
        assert len(response.json()["providers"]) == 10
        assert all(row["configured"] is True for row in response.json()["providers"])
        capabilities = client.get("/api/v1/assistant/capabilities")
        schema = client.get("/openapi.json")
        for value in values.values():
            assert value not in response.text + capabilities.text + schema.text + caplog.text
        for row in response.json()["providers"]:
            assert set(row) == {"provider_id", "label", "configured", "requires_credential", "requires_external_egress"}


@pytest.mark.parametrize("path", [
    "/api/v1/settings/llm/deepinfra-key",
    "/api/v1/settings/credentials",
    "/api/v1/credentials",
])
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_obsolete_endpoints_cannot_save_or_delete_provider_values(path, method, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "untouched-test-value")
    with TestClient(create_app(scope=owner_scope())) as client:
        response = client.request(method, path, json={"api_key": "must-not-be-saved"})
        assert response.status_code in {404, 405}
        assert "must-not-be-saved" not in response.text
    assert os.environ["OPENAI_API_KEY"] == "untouched-test-value"




def test_authenticated_provider_credential_save_persists_root_env_without_echo(tmp_path, monkeypatch, caplog):
    env_path = tmp_path / ".env"
    env_path.write_text("# keep me\nOPENAI_API_KEY=old-value\n", encoding="utf-8")
    secret = "pst-webui-save-test"
    with TestClient(create_app(scope=owner_scope(), provider_env_path=env_path)) as client:
        response = client.put(
            "/api/v1/settings/llm/providers/novelai/credential",
            json={"credential": secret},
        )
        assert response.status_code == 200
        rows = response.json()["providers"]
        assert next(row for row in rows if row["provider_id"] == "novelai")["configured"] is True
        assert secret not in response.text
        assert secret not in client.get("/openapi.json").text
    persisted = env_path.read_text(encoding="utf-8")
    assert "NOVELAI_PERSISTENT_API_TOKEN=" + secret in persisted
    assert "OPENAI_API_KEY=old-value" in persisted
    assert "# keep me" in persisted
    assert os.environ["NOVELAI_PERSISTENT_API_TOKEN"] == secret
    assert secret not in caplog.text


def test_provider_credential_save_replaces_existing_value_without_duplicates(tmp_path, monkeypatch):
    env_path = tmp_path / ".env"
    env_path.write_text("NOVELAI_PERSISTENT_API_TOKEN=old\nGEMINI_API_KEY=other\n", encoding="utf-8")
    with TestClient(create_app(scope=owner_scope(), provider_env_path=env_path)) as client:
        response = client.put(
            "/api/v1/settings/llm/providers/novelai/credential",
            json={"credential": "pst-new"},
        )
        assert response.status_code == 200
    content = env_path.read_text(encoding="utf-8")
    assert content.count("NOVELAI_PERSISTENT_API_TOKEN=") == 1
    assert "NOVELAI_PERSISTENT_API_TOKEN=pst-new" in content
    assert "GEMINI_API_KEY=other" in content


def test_provider_credential_save_requires_admin_and_allowlisted_provider(tmp_path):
    viewer = owner_scope().model_copy(update={"role": MembershipRole.VIEWER})
    env_path = tmp_path / ".env"
    with TestClient(create_app(scope=viewer, provider_env_path=env_path)) as client:
        assert client.put("/api/v1/settings/llm/providers/novelai/credential", json={"credential": "secret"}).status_code == 403
    with TestClient(create_app(scope=owner_scope(), provider_env_path=env_path)) as client:
        assert client.put("/api/v1/settings/llm/providers/unknown/credential", json={"credential": "secret"}).status_code == 404
        assert client.put("/api/v1/settings/llm/providers/novelai/credential", json={"credential": "line1\nline2"}).status_code == 422
    assert not env_path.exists()


def test_status_requires_administrator_and_is_not_a_mutation_api():
    scope = owner_scope().model_copy(update={"role": MembershipRole.VIEWER})
    with TestClient(create_app(scope=scope)) as client:
        assert client.get("/api/v1/settings/llm/providers").status_code == 403
        assert client.put("/api/v1/settings/llm/providers", json={}).status_code == 405


def test_blank_environment_is_not_configured(monkeypatch):
    for name in VARIABLES:
        monkeypatch.setenv(name, "  ")
    with TestClient(create_app(scope=owner_scope())) as client:
        rows = client.get("/api/v1/settings/llm/providers").json()["providers"]
        assert all(row["configured"] is False for row in rows)


def test_old_files_and_old_environment_names_are_never_consulted(tmp_path, monkeypatch):
    # These literal obsolete names are regression fixtures, not runtime support.
    old_root = tmp_path / "runtime/generation-studio/secrets"
    old_root.mkdir(parents=True)
    paths = [old_root / name for name in (
        "novelai-api-token.dpapi", "novelai-persistent-token.dpapi",
        "novelai-persistent-api-token.dpapi", "deepinfra-api-key.dpapi",
    )]
    for path in paths:
        path.write_bytes(b"old-fixture-remains-untouched")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("NOVELAI_API_TOKEN", "pst-unsupported-old-environment")
    monkeypatch.setenv("GENERATION_STUDIO_CREDENTIAL_STORE_PATH", str(old_root))
    original_open = builtins.open

    def checked_open(file, *args, **kwargs):
        assert not str(file).endswith(".dpapi"), "runtime tried to read an obsolete secret file"
        return original_open(file, *args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(builtins, "open", checked_open)
        provider = NovelAIImageProvider.from_env()
        assert provider.configured is False
        with pytest.raises(ImageGenerationProviderError):
            asyncio.run(provider._resolve_token())
    assert all(path.read_bytes() == b"old-fixture-remains-untouched" for path in paths)


def test_production_sources_do_not_reference_obsolete_secret_infrastructure():
    markers = (
        "DPAPI", "Dpapi", "CryptProtectData", "CryptUnprotectData", "CredentialStore",
        "credential_store", ".dpapi", "NOVELAI_API_TOKEN", "Initialize-CredentialStore",
        "AllowNovelAiCredentialImport", "runtime/generation-studio/secrets",
        "credential store", "secret store",
    )
    paths = [ROOT / "scripts/generation-studio.ps1"]
    for directory in (ROOT / "apps/api", ROOT / "apps/worker", ROOT / "packages/generation_studio"):
        paths.extend(directory.rglob("*.py"))
    for path in paths:
        content = path.read_text(encoding="utf-8-sig")
        assert not any(marker in content for marker in markers), str(path.relative_to(ROOT))


def test_every_provider_credential_is_in_the_root_example():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    declared = {line.split("=", 1)[0] for line in example.splitlines() if line and not line.startswith("#") and "=" in line}
    assert set(VARIABLES) <= declared
    credential_lines = [line for line in example.splitlines() if line and not line.startswith("#") and line.split("=", 1)[0] in VARIABLES]
    assert all(line.endswith("=") for line in credential_lines)


def test_readonly_status_matches_the_published_contract():
    import jsonschema
    import yaml

    document = yaml.safe_load((ROOT / "packages/contracts/openapi.yaml").read_text(encoding="utf-8"))
    schema = document["components"]["schemas"]["ProviderConfigurationStatus"]
    resolver = jsonschema.RefResolver.from_schema(document)
    with TestClient(create_app(scope=owner_scope())) as client:
        rows = client.get("/api/v1/settings/llm/providers").json()["providers"]
    for row in rows:
        jsonschema.validate(row, schema, resolver=resolver)
    assert set(document["paths"]["/api/v1/settings/llm/providers"]) == {"get"}
    assert set(document["paths"]["/api/v1/settings/llm/providers/{provider_id}/credential"]) == {"put"}
    assert set(document["paths"]["/api/v1/settings/llm/refusal-fallback"]) == {"put"}
    assert not any(path.endswith("/deepinfra-key") for path in document["paths"])
