"""X01 durable provider/model/effective-settings projection checks."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from generation_studio.codex_cli_provider import CodexCLIProvider
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    CODEX_CLI_MODEL_ID,
    CODEX_CLI_PROVIDER_ID,
    DEEPINFRA_DEFAULT_MAX_TOKENS,
    LOCAL_CANVAS_MAX_TOKENS,
    LOCAL_CANVAS_REASONING_EFFORT,
    LOCAL_H3_REASONING_EFFORT,
    LOCAL_H3_TEMPERATURE,
    DeepInfraProvider,
    FakeLLMProvider,
    InMemoryPromptStore,
    LocalOpenAIProvider,
    PostgresPromptStore,
    PromptRequest,
    ProviderRegistry,
    _prompt_job_output_json,
    _prompt_revision_canonical_and_execution,
    project_provider_execution,
)


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id="prn_llm_execution_history",
        session_id="ses_llm_execution_history",
        workspace_id="wsp_llm_execution_history",
        project_id="prj_llm_execution_history",
        role=MembershipRole.WORKER,
    )


class _ProjectedFake(FakeLLMProvider):
    """Fake output with a server-owned payload projection like local H3."""

    @classmethod
    def _payload(cls, _request, _compiled):
        return {
            "reasoning_effort": "low",
            "temperature": 0.0,
            "top_p": 0.95,
            "api_key": "must never persist",
            "endpoint": "https://provider.invalid/private",
        }


@pytest.mark.asyncio
async def test_inmemory_revision_records_actual_pair_and_allowlisted_effective_settings() -> None:
    providers = ProviderRegistry(include_fake=True)
    providers._providers[("fake", "fake-v1")] = _ProjectedFake()
    store = InMemoryPromptStore(providers=providers)
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="a paper boat",
        provider_id="fake",
        model_id="fake-v1",
        reasoning_effort="high",
        idempotency_key="llm-execution-history-01",
    )

    job = await store.create_job(_scope(), request)
    completed = await store.process_job(_scope(), job.job_id)
    assert completed.execution is not None
    assert completed.execution.actual_provider == "fake"
    assert completed.execution.actual_model == "fake-v1"
    assert completed.execution.effective_settings == {
        "reasoning_effort": "low",
        "temperature": 0.0,
        "top_p": 0.95,
    }

    draft = await store.get_draft(_scope(), completed.draft_id)
    revision = await store.get_revision(_scope(), draft.current_revision_id)
    assert revision.execution == completed.execution
    encoded = revision.model_dump(mode="json")
    assert "api_key" not in str(encoded)
    assert "provider.invalid" not in str(encoded)
    assert "endpoint" not in str(encoded)
    assert set(revision.output.model_dump(mode="json")) == {
        "positive",
        "negative",
        "notes",
        "suggestions",
        "structured_content",
    }


@pytest.mark.asyncio
async def test_edit_and_reuse_keep_original_execution_lineage() -> None:
    store = InMemoryPromptStore()
    scope = _scope()
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="a quiet room",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key="llm-execution-history-02",
    )
    first = await store.process_job(scope, (await store.create_job(scope, request)).job_id)
    draft = await store.get_draft(scope, first.draft_id)
    current = await store.get_revision(scope, draft.current_revision_id)

    edited = await store.edit_draft(
        scope,
        draft.draft_id,
        current.output.model_copy(update={"positive": "a bright room"}),
        idempotency_key="llm-execution-history-edit-02",
    )
    assert edited.execution == current.execution

    reused = await store.reuse_revision(
        scope,
        current.revision_id,
        idempotency_key="llm-execution-history-reuse-02",
    )
    replay = await store.process_job(scope, reused.job_id)
    replay_draft = await store.get_draft(scope, replay.draft_id)
    replay_revision = await store.get_revision(scope, replay_draft.current_revision_id)
    assert current.execution is not None
    assert replay_revision.execution is not None
    assert replay_revision.execution.actual_provider == "fake"
    assert replay_revision.execution.actual_model == "fake-v1"
    assert replay_revision.reuse_source_revision_id == current.revision_id
    reloaded_current = await store.get_revision(scope, current.revision_id)
    assert current.execution == reloaded_current.execution


def test_legacy_json_loaders_ignore_unknown_execution_metadata_without_raw_projection() -> None:
    job = SimpleNamespace(
        job_id="pgj_llm_execution_loader",
    )
    # The job helper is intentionally tested through its existing bounded JSON
    # projection, while legacy revisions use the shared decoder below.
    del job
    canonical, execution = _prompt_revision_canonical_and_execution(
        {
            "media": "image",
            "positive": "safe",
            "execution": {
                "actual_provider": "fake",
                "actual_model": "fake-v1",
                "effective_settings": {
                    "reasoning_effort": "low",
                    "authorization": "secret",
                },
            },
        }
    )
    assert canonical == {"media": "image", "positive": "safe"}
    assert execution is None


def test_job_projection_keeps_execution_next_to_legacy_draft_pointer() -> None:
    from generation_studio.llm import PromptExecution, PromptGenerationJob

    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="safe",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key="llm-execution-history-03",
    )
    job = PromptGenerationJob(
        job_id="pgj_llm_execution_history",
        workspace_id=_scope().workspace_id,
        project_id=_scope().project_id,
        principal_id=_scope().principal_id,
        request=request,
        provider_id="fake",
        model_id="fake-v1",
        system_instruction_id="siv_llm_execution_history",
        few_shot_set_id="fsv_llm_execution_history",
        output_format_id="ofv_llm_execution_history",
        request_digest="a" * 64,
        purpose="image_prompt",
        draft_id="pdr_llm_execution_history",
        execution=PromptExecution(
            actual_provider="fake",
            actual_model="fake-v1",
            effective_settings={"reasoning_effort": "medium"},
        ),
    )
    assert _prompt_job_output_json(job) == {
        "draft_id": "pdr_llm_execution_history",
        "execution": {
            "actual_provider": "fake",
            "actual_model": "fake-v1",
            "effective_settings": {"reasoning_effort": "medium"},
        },
    }


def test_provider_projection_helper_does_not_copy_raw_payload_fields() -> None:
    provider = _ProjectedFake()
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="safe",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key="llm-execution-history-04",
    )
    assets = InMemoryPromptStore().assets.load("image", purpose="image_prompt")
    projection = project_provider_execution(
        provider,
        request,
        assets,
        actual_provider="fake",
        actual_model="fake-v1",
    )
    assert projection.effective_settings["reasoning_effort"] == "low"
    assert "api_key" not in projection.effective_settings
    assert "endpoint" not in projection.effective_settings


def test_deepinfra_projection_records_server_owned_max_token_ceiling() -> None:
    provider = DeepInfraProvider(
        api_key_resolver=lambda: "fixture-key",
        extra_body={"max_tokens": 9999, "reasoning_effort": "medium"},
    )
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="safe",
        provider_id="deepinfra",
        model_id="deepseek-ai/DeepSeek-V4-Flash-0731",
        idempotency_key="llm-execution-history-05",
    )
    assets = InMemoryPromptStore().assets.load("image", purpose="image_prompt")
    projection = project_provider_execution(
        provider,
        request,
        assets,
        actual_provider="deepinfra",
        actual_model=request.model_id,
    )
    assert projection.effective_settings["max_tokens"] == DEEPINFRA_DEFAULT_MAX_TOKENS
    assert projection.effective_settings["reasoning_effort"] == "medium"


def test_codex_cli_projection_records_effective_reasoning_without_account_model_guess() -> None:
    provider = CodexCLIProvider(models=(CODEX_CLI_MODEL_ID,))
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="safe",
        provider_id=CODEX_CLI_PROVIDER_ID,
        model_id=CODEX_CLI_MODEL_ID,
        reasoning_effort="low",
        external_egress_approved=True,
        idempotency_key="llm-execution-history-06",
    )
    assets = InMemoryPromptStore().assets.load("image", purpose="image_prompt")
    projection = project_provider_execution(
        provider,
        request,
        assets,
        actual_provider=CODEX_CLI_PROVIDER_ID,
        actual_model=CODEX_CLI_MODEL_ID,
    )
    assert projection.effective_settings == {"reasoning_effort": "low"}
    assert projection.actual_model == CODEX_CLI_MODEL_ID


def test_local_h3_and_canvas_projection_records_server_owned_overrides() -> None:
    provider = LocalOpenAIProvider()
    model_id = provider.capability.model_id
    assets_loader = InMemoryPromptStore().assets
    h3_request = PromptRequest(
        media="video",
        purpose="h3_base",
        request="safe H3 scene",
        provider_id="local_openai",
        model_id=model_id,
        h3_mode="T2VA",
        reasoning_effort="high",
        idempotency_key="llm-execution-history-07",
    )
    h3_projection = project_provider_execution(
        provider,
        h3_request,
        assets_loader.load("video", purpose="h3_base"),
        actual_provider="local_openai",
        actual_model=model_id,
    )
    assert h3_projection.effective_settings["reasoning_effort"] == LOCAL_H3_REASONING_EFFORT
    assert h3_projection.effective_settings["temperature"] == LOCAL_H3_TEMPERATURE

    canvas_request = PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="safe Canvas plan",
        provider_id="local_openai",
        model_id=model_id,
        canvas_id="cvs_llm_execution_canvas",
        canvas_revision_id="cvr_llm_execution_canvas",
        canvas_revision_checksum="a" * 64,
        canvas_plan_mode="reviewed",
        reasoning_effort="high",
        idempotency_key="llm-execution-history-08",
    )
    canvas_projection = project_provider_execution(
        provider,
        canvas_request,
        assets_loader.load("canvas", purpose="canvas_plan"),
        actual_provider="local_openai",
        actual_model=model_id,
    )
    assert canvas_projection.effective_settings["reasoning_effort"] == LOCAL_CANVAS_REASONING_EFFORT
    assert canvas_projection.effective_settings["max_tokens"] == LOCAL_CANVAS_MAX_TOKENS


def test_postgres_revision_loader_uses_reserved_execution_decoder() -> None:
    row = SimpleNamespace(
        id="prv_llm_execution_loader",
        draft_id="pdr_llm_execution_loader",
        revision=1,
        parent_revision_id=None,
        output_json={"positive": "safe", "negative": "", "notes": [], "suggestions": []},
        canonical_json={
            "media": "image",
            "positive": "safe",
            "execution": {
                "actual_provider": "fake",
                "actual_model": "fake-v1",
                "effective_settings": {"reasoning_effort": "low"},
            },
        },
        canonical_checksum=None,
        assistant_proposal_id=None,
        provider_id="fake",
        model_id="fake-v1",
        system_instruction_version=1,
        few_shot_version=1,
        output_format_version=1,
        system_instruction_version_id="siv_llm_execution_loader",
        few_shot_set_version_id="fsv_llm_execution_loader",
        output_format_version_id="ofv_llm_execution_loader",
        knowledge_profile_id=None,
        guide_id=None,
        guide_revision_id=None,
        guide_checksum=None,
        guide_provenance_json={},
        asset_checksums_json={
            "system": "a" * 64,
            "few_shot": "b" * 64,
            "output_format": "c" * 64,
        },
        input_checksum="d" * 64,
        snapshot_status="ready",
        snapshot_repair_reason=None,
        reuse_source_revision_id=None,
        context_refs_json=[],
        edited=False,
        created_at=datetime.now(UTC),
    )
    revision = PostgresPromptStore._revision_from_row(row)
    assert revision.execution is not None
    assert revision.execution.effective_settings == {"reasoning_effort": "low"}
    assert revision.canonical_json == {"media": "image", "positive": "safe"}
