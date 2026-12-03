from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID,
    LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID,
    LOCAL_OPENAI_PUBLIC_MODEL_ID,
    QWEN38_HERETIC_PROFILE,
    QWEN38_OFFICIAL_PROFILE,
)


SCOPE = ScopeContext(
    principal_id="prn_llm_selection01",
    session_id="ses_llm_selection01",
    workspace_id="wsp_llm_selection01",
    project_id="prj_llm_selection01",
    role=MembershipRole.OWNER,
)

_LOCAL_ENV_NAMES = (
    "GENERATION_STUDIO_LOCAL_LLM_PROFILE",
    "GENERATION_STUDIO_LOCAL_LLM_PROFILE_ID",
    "GENERATION_STUDIO_LOCAL_LLM_MODEL_ID",
    "GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE",
    "GENERATION_STUDIO_LOCAL_LLM_MODEL_FILENAME",
    "GENERATION_STUDIO_LOCAL_LLM_MODEL_PATH",
    "GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT",
    "GENERATION_STUDIO_LOCAL_LLM_SERVER",
    "GENERATION_STUDIO_LOCAL_LLM_SERVER_PATH",
    "GENERATION_STUDIO_LOCAL_LLM_LLAMA_SERVER_PATH",
    "GENERATION_STUDIO_LOCAL_LLM_ENDPOINT",
)


def _configure_local_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    profile_id: str = QWEN38_OFFICIAL_PROFILE.id,
    include_heretic: bool = True,
) -> Path:
    for name in _LOCAL_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / "models"
    root.mkdir()
    (root / QWEN38_OFFICIAL_PROFILE.gguf_filename).write_bytes(b"fake-normal-gguf")
    if include_heretic:
        (root / QWEN38_HERETIC_PROFILE.gguf_filename).write_bytes(b"fake-heretic-gguf")
    binary = tmp_path / "llama-server.exe"
    binary.write_bytes(b"fake-llama-server")
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_LLM_PROFILE", profile_id)
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT", str(root))
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_LLM_SERVER", str(binary))
    return root


def _local_models(client: TestClient) -> list[dict[str, object]]:
    payload = client.get("/api/v1/assistant/capabilities")
    assert payload.status_code == 200, payload.text
    provider = next(item for item in payload.json()["providers"] if item["provider_id"] == "llp_local_openai")
    return provider["models"]


def _prompt_request(model_id: str, *, key: str = "local-model-selection-01") -> dict[str, object]:
    return {
        "workspace_id": SCOPE.workspace_id,
        "project_id": SCOPE.project_id,
        "provider_id": "llp_local_openai",
        "model_id": model_id,
        "media": "image",
        "purpose": "image_prompt",
        "intent": "A safe local profile selection probe",
        "context_refs": [],
        "consent": {"approved": True, "external_egress": False},
        "required_capabilities": ["structured_output", "image_prompt"],
        "idempotency_key": key,
    }


def test_full_asgi_projects_text_profiles_as_configured_when_both_files_exist(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _configure_local_runtime(monkeypatch, tmp_path, include_heretic=True)
    with TestClient(create_app(scope=SCOPE)) as client:
        models = _local_models(client)

    by_id = {str(model["model_id"]): model for model in models}
    assert list(by_id)[:2] == [
        "lmd_qwen3_8_27b",
        "lmd_qwen3_8_27b_heretic_uncensored",
    ]
    assert LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID in by_id
    text_model_ids = (LOCAL_OPENAI_PUBLIC_MODEL_ID, LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID)
    for model_id in text_model_ids:
        model = by_id[model_id]
        assert model["configured"] is True
        assert model["available"] is True
        assert model["verification"] == "configured"
        assert model["status"] == "configured"
        assert model["reason"] == "runtime_unverified"


def test_full_asgi_keeps_missing_heretic_unavailable_and_rejects_enqueue(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _configure_local_runtime(monkeypatch, tmp_path, include_heretic=False)
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        models = {str(model["model_id"]): model for model in _local_models(client)}
        heretic = models[LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID]
        normal = models[LOCAL_OPENAI_PUBLIC_MODEL_ID]
        assert normal["configured"] is True and normal["available"] is True
        assert heretic["configured"] is False
        assert heretic["available"] is False
        assert heretic["status"] == "unavailable"
        assert heretic["verification"] == "blocked"
        assert heretic["reason"] == "model_missing"

        rejected = client.post(
            "/api/v1/prompt-generation-jobs",
            json=_prompt_request(LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID),
        )
        assert rejected.status_code == 503, rejected.text
    assert app.state.studio.llm_store.jobs == {}


def test_full_asgi_honors_heretic_default_profile_order_without_starting_runtime(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _configure_local_runtime(
        monkeypatch,
        tmp_path,
        profile_id=QWEN38_HERETIC_PROFILE.id,
        include_heretic=True,
    )
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        models = _local_models(client)
    assert models[0]["model_id"] == LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID
    assert models[1]["model_id"] == LOCAL_OPENAI_PUBLIC_MODEL_ID


def test_full_asgi_public_heretic_model_is_stored_as_internal_model_id(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _configure_local_runtime(monkeypatch, tmp_path, include_heretic=True)
    app = create_app(scope=SCOPE)
    with TestClient(app) as client:
        accepted = client.post(
            "/api/v1/prompt-generation-jobs",
            json=_prompt_request(LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID, key="local-model-selection-02"),
        )
        assert accepted.status_code == 202, accepted.text
        job_id = accepted.json()["prompt_generation_job_id"]
    job = app.state.studio.llm_store.jobs[job_id]
    assert job.model_id == QWEN38_HERETIC_PROFILE.id
    assert job.request.model_id == QWEN38_HERETIC_PROFILE.id


def test_full_asgi_existing_grok_key_presence_keeps_public_pair_configured(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _configure_local_runtime(monkeypatch, tmp_path, include_heretic=False)
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "test-grok-presence-only")
    with TestClient(create_app(scope=SCOPE)) as client:
        payload = client.get("/api/v1/assistant/capabilities")
        assert payload.status_code == 200, payload.text
        provider = next(item for item in payload.json()["providers"] if item["provider_id"] == "llp_grok_gateway")
        model = next(item for item in provider["models"] if item["model_id"] == "lmd_grok_4")
        assert model["configured"] is True
        assert model["available"] is True
        assert model["status"] == "configured"
        assert model["verification"] == "configured"
