from __future__ import annotations

import pytest

from apps.api.main import create_app
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    LOCAL_OPENAI_MODEL_ID,
    LOCAL_OPENAI_PROVIDER_ID,
    ProviderUnavailable,
)


SCOPE = ScopeContext(
    principal_id="prn_local_runtime_01",
    session_id="ses_local_runtime_01",
    workspace_id="wsp_local_runtime_01",
    project_id="prj_local_runtime_01",
    role=MembershipRole.OWNER,
)


@pytest.mark.parametrize(
    ("setting", "value", "reason"),
    (
        (
            "GENERATION_STUDIO_LOCAL_LLM_PROFILE",
            "not-a-server-owned-profile",
            "acceptance_inspection_failed",
        ),
        (
            "GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE",
            "wrong-model.gguf",
            "acceptance_inspection_failed",
        ),
        (
            "GENERATION_STUDIO_LOCAL_LLM_MODEL_PATH",
            "C:/does-not-exist/generation-studio-models",
            "model_missing",
        ),
    ),
)
def test_api_local_runtime_configuration_fail_closed_without_provider_fallback(
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
    value: str,
    reason: str,
) -> None:
    """Invalid local runtime settings never crash API startup or switch providers."""

    for name in (
        "GENERATION_STUDIO_LOCAL_LLM_PROFILE",
        "GENERATION_STUDIO_LOCAL_LLM_PROFILE_ID",
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_ID",
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_FILE",
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_FILENAME",
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_PATH",
        "GENERATION_STUDIO_LOCAL_LLM_MODEL_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(setting, value)

    # ``scope=`` is an explicit test fixture, which makes the in-memory
    # PromptStore available for inspecting the registry.  The local provider
    # itself remains unavailable and cannot resolve to another adapter.
    app = create_app(scope=SCOPE)
    registry = app.state.studio.llm_store.providers
    local = next(
        row
        for row in registry.capabilities()
        if row.provider_id == LOCAL_OPENAI_PROVIDER_ID
    )

    assert local.model_id == LOCAL_OPENAI_MODEL_ID
    assert local.status == "unavailable"
    assert local.provenance["available"] == "false"
    assert local.provenance["reason_code"] == reason
    with pytest.raises(ProviderUnavailable):
        registry.resolve(LOCAL_OPENAI_PROVIDER_ID, LOCAL_OPENAI_MODEL_ID)
