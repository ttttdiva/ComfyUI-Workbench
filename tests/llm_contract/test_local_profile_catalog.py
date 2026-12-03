from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest

from generation_studio.domain import (
    MembershipRole,
    ScopeContext,
    ScopeViolation,
    opaque_id,
)
from generation_studio.llm import (
    CANVAS_PROMPT_MAX_ATTEMPTS,
    LOCAL_CANVAS_MAX_ATTEMPTS,
    LOCAL_CANVAS_MAX_TOKENS,
    LOCAL_CANVAS_REASONING_EFFORT,
    LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID,
    LOCAL_OPENAI_DARK_SCARLETT_PUBLIC_MODEL_ID,
    LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID,
    LOCAL_OPENAI_MODEL_ID,
    LOCAL_OPENAI_PROVIDER_ID,
    LOCAL_OPENAI_PUBLIC_MODEL_ID,
    LOCAL_OPENAI_PUBLIC_MODEL_IDS,
    CanvasAgentProviderOutput,
    CanvasAgentProviderUpdate,
    CanvasAgentToolSource,
    InMemoryPromptStore,
    LocalOpenAIProvider,
    LocalOpenAIProviderRouter,
    local_llm_capability_rows,
    PromptAssetLoader,
    PromptCompiler,
    PromptOutput,
    PromptRequest,
    ProviderRegistry,
    ProviderUnavailable,
    StaleJobLease,
)
from generation_studio.local_llm_catalog import (
    resolve_local_llm_model_id,
    resolve_local_llm_profile,
)
from generation_studio.local_llm_runtime import LocalLLMRuntimeConfig
from generation_studio.local_llm_profiles import (
    DARK_SCARLETT_PROFILE,
    DEFAULT_LOCAL_LLM_PROFILE_ID,
    QWEN38_HERETIC_PROFILE,
    QWEN38_OFFICIAL_PROFILE,
    all_local_llm_profiles,
    get_local_llm_profile,
    resolve_profile_model_path,
)


@pytest.mark.asyncio
async def test_local_canvas_production_transport_receives_payload_knobs_and_single_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    import packages.openai_compatible as openai_transport

    class _Client:
        instances: ClassVar[list["_Client"]] = []

        def __init__(self, config: Any) -> None:
            self.config = config
            self.calls: list[dict[str, Any]] = []
            self.instances.append(self)

        async def chat_completions(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return SimpleNamespace(
                body={
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "summary": "Canvas summary",
                                        "updates": [{"instruction": "Keep the selected node"}],
                                    }
                                )
                            }
                        }
                    ]
                },
                content="",
            )

    monkeypatch.setattr(openai_transport, "OpenAICompatibleClient", _Client)
    provider = LocalOpenAIProvider()
    request = _canvas_request(
        provider="local_openai",
        model=LOCAL_OPENAI_MODEL_ID,
        selected=("cvn_selected123",),
    )
    await provider.generate(request, PromptAssetLoader().load("canvas", purpose="canvas_plan"))

    client = _Client.instances[0]
    assert client.config.max_attempts == 1
    call = client.calls[0]
    assert call["extra_body"]["reasoning_effort"] == LOCAL_CANVAS_REASONING_EFFORT
    assert call["extra_body"]["max_tokens"] == LOCAL_CANVAS_MAX_TOKENS
    assert call["extra_body"]["temperature"] == 1.0
    assert call["extra_body"]["top_p"] == 0.95
    assert call["extra_body"]["top_k"] == 64
    assert "model" not in call["extra_body"]
    assert "messages" not in call["extra_body"]
    assert "response_format" not in call["extra_body"]


class _Transport:
    def __init__(self, body: Any) -> None:
        self.body = body
        self.payloads: list[dict[str, Any]] = []

    async def post_json(
        self,
        _url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str],
        timeout: float,
        **_: Any,
    ) -> tuple[int, Any]:
        del headers, timeout
        self.payloads.append(payload)
        return 200, {"choices": [{"message": {"content": json.dumps(self.body)}}]}


def _canvas_request(*, provider: str = "fake", model: str = "fake-v1", selected: tuple[str, ...] = ()) -> PromptRequest:
    return PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="Revise the selected Canvas nodes",
        provider_id=provider,
        model_id=model,
        canvas_selected_node_ids=selected,
        idempotency_key="local-profile-canvas-01",
    )


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def test_normal_qwen_profile_is_default_and_heretic_is_explicit_compatibility() -> None:
    assert DEFAULT_LOCAL_LLM_PROFILE_ID == "qwen3.8-27b"
    assert get_local_llm_profile() is QWEN38_OFFICIAL_PROFILE
    assert QWEN38_OFFICIAL_PROFILE.gguf_filename == "Qwen3.8-27B-UD-Q4_K_XL.gguf"
    assert QWEN38_OFFICIAL_PROFILE.source_repository == "unsloth/Qwen3.8-27B-GGUF"
    assert QWEN38_OFFICIAL_PROFILE.source_url == "https://huggingface.co/unsloth/Qwen3.8-27B-GGUF"
    assert QWEN38_OFFICIAL_PROFILE.default_context_size == 32_768
    assert QWEN38_OFFICIAL_PROFILE.native_context_size == 262_144
    assert QWEN38_OFFICIAL_PROFILE.reasoning_effort == ("low", "medium", "xhigh")
    assert QWEN38_OFFICIAL_PROFILE.mtp_supported is False
    assert QWEN38_HERETIC_PROFILE.id != QWEN38_OFFICIAL_PROFILE.id
    assert get_local_llm_profile(QWEN38_HERETIC_PROFILE.id) is QWEN38_HERETIC_PROFILE
    assert tuple(profile.id for profile in all_local_llm_profiles()) == (
        QWEN38_OFFICIAL_PROFILE.id,
        QWEN38_HERETIC_PROFILE.id,
        DARK_SCARLETT_PROFILE.id,
    )


def test_dark_scarlett_profile_is_multimodal_and_projects_a_public_model_id() -> None:
    assert get_local_llm_profile(DARK_SCARLETT_PROFILE.id) is DARK_SCARLETT_PROFILE
    assert DARK_SCARLETT_PROFILE.image is True
    assert DARK_SCARLETT_PROFILE.source_repository == "unknown"
    assert DARK_SCARLETT_PROFILE.source_url == "unknown"
    assert DARK_SCARLETT_PROFILE.license == "unknown"
    assert DARK_SCARLETT_PROFILE.model_sha256 == "464c09dd5fb42bd8b8e61b8d3c6e368c75d1089a3cf5ed01bd47ac0c9b46739b"
    assert DARK_SCARLETT_PROFILE.mmproj_sha256 == "08af092b6bf0e29ef907170e2e0ef8c284333779962fcf7dac4a05a759056637"
    provider = LocalOpenAIProvider(profile=DARK_SCARLETT_PROFILE)
    assert provider.capability.model_id == LOCAL_OPENAI_DARK_SCARLETT_MODEL_ID
    assert provider.capability.public_model_id == LOCAL_OPENAI_DARK_SCARLETT_PUBLIC_MODEL_ID
    assert provider.capability.provenance["image_input"] == "true"
    assert provider.capability.provenance["mmproj"] == DARK_SCARLETT_PROFILE.mmproj_filename


def test_profile_paths_are_server_owned_and_public_ids_are_distinct() -> None:
    assert resolve_profile_model_path(QWEN38_OFFICIAL_PROFILE, {}).name == QWEN38_OFFICIAL_PROFILE.gguf_filename
    assert resolve_profile_model_path(QWEN38_HERETIC_PROFILE, {}).name == QWEN38_HERETIC_PROFILE.gguf_filename
    spoof = replace(QWEN38_OFFICIAL_PROFILE, gguf_filename="arbitrary-model.gguf")
    with pytest.raises(ValueError, match="server-owned"):
        resolve_profile_model_path(spoof, {})

    normal = LocalOpenAIProvider()
    heretic = LocalOpenAIProvider(profile=QWEN38_HERETIC_PROFILE)
    assert normal.capability.public_model_id == LOCAL_OPENAI_PUBLIC_MODEL_ID
    assert heretic.capability.public_model_id == LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID
    assert normal.capability.public_model_id != heretic.capability.public_model_id


def test_local_model_catalog_projects_all_profiles_and_resolves_public_ids() -> None:
    assert tuple(LOCAL_OPENAI_PUBLIC_MODEL_IDS) == (
        QWEN38_OFFICIAL_PROFILE.id,
        QWEN38_HERETIC_PROFILE.id,
        DARK_SCARLETT_PROFILE.id,
    )
    assert resolve_local_llm_model_id(LOCAL_OPENAI_MODEL_ID) == QWEN38_OFFICIAL_PROFILE.id
    assert resolve_local_llm_model_id(
        LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID,
        public_model_ids=LOCAL_OPENAI_PUBLIC_MODEL_IDS,
    ) == QWEN38_HERETIC_PROFILE.id
    assert resolve_local_llm_profile(
        LOCAL_OPENAI_PUBLIC_MODEL_ID,
        public_model_ids=LOCAL_OPENAI_PUBLIC_MODEL_IDS,
    ) is QWEN38_OFFICIAL_PROFILE
    assert resolve_local_llm_profile(
        LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID,
        public_model_ids=LOCAL_OPENAI_PUBLIC_MODEL_IDS,
    ) is QWEN38_HERETIC_PROFILE
    assert resolve_local_llm_model_id(
        LOCAL_OPENAI_DARK_SCARLETT_PUBLIC_MODEL_ID,
        public_model_ids=LOCAL_OPENAI_PUBLIC_MODEL_IDS,
    ) == DARK_SCARLETT_PROFILE.id
    assert resolve_local_llm_profile(
        LOCAL_OPENAI_DARK_SCARLETT_PUBLIC_MODEL_ID,
        public_model_ids=LOCAL_OPENAI_PUBLIC_MODEL_IDS,
    ) is DARK_SCARLETT_PROFILE


def test_local_model_catalog_rejects_unknown_or_unprojected_model_ids() -> None:
    with pytest.raises(KeyError, match="unknown local LLM model"):
        resolve_local_llm_profile("lmd_local_model_path", public_model_ids=LOCAL_OPENAI_PUBLIC_MODEL_IDS)
    with pytest.raises(KeyError, match="unknown local LLM model"):
        resolve_local_llm_model_id("qwen3.8-27b-unknown", public_model_ids=LOCAL_OPENAI_PUBLIC_MODEL_IDS)


def test_provider_catalog_projects_the_injected_active_profile() -> None:
    normal = ProviderRegistry(local_openai=LocalOpenAIProvider())
    normal_row = next(row for row in normal.capabilities() if row.provider_id == "local_openai")
    assert (normal_row.model_id, normal_row.public_model_id) == (LOCAL_OPENAI_MODEL_ID, LOCAL_OPENAI_PUBLIC_MODEL_ID)
    assert normal_row.provenance["profile"] == QWEN38_OFFICIAL_PROFILE.id
    assert normal_row.provenance["quantization"] == QWEN38_OFFICIAL_PROFILE.quantization
    assert all(row.model_id != QWEN38_HERETIC_PROFILE.id for row in normal.capabilities() if row.provider_id == "local_openai")

    heretic = ProviderRegistry(local_openai=LocalOpenAIProvider(profile=QWEN38_HERETIC_PROFILE))
    heretic_row = next(row for row in heretic.capabilities() if row.provider_id == "local_openai")
    assert (heretic_row.model_id, heretic_row.public_model_id) == (
        QWEN38_HERETIC_PROFILE.id,
        LOCAL_OPENAI_HERETIC_PUBLIC_MODEL_ID,
    )
    assert heretic_row.provenance["profile"] == QWEN38_HERETIC_PROFILE.id


@pytest.mark.asyncio
async def test_local_router_selects_profiles_on_one_runtime_and_preserves_model_history() -> None:
    class _Runtime:
        def __init__(self) -> None:
            self.selections: list[str] = []
            self.releases = 0

        async def ensure_ready(self, profile: str) -> str:
            self.selections.append(profile)
            return "http://127.0.0.1:8091/v1"

        async def release(self) -> None:
            self.releases += 1

    runtime = _Runtime()
    transport = _Transport({"summary": "Canvas summary", "updates": [{"instruction": "Keep the selected node"}]})
    router = LocalOpenAIProviderRouter(runtime_manager=runtime, transport=transport)
    registry = ProviderRegistry(local_openai=router)

    rows = [row for row in registry.capabilities() if row.provider_id == LOCAL_OPENAI_PROVIDER_ID]
    assert {row.model_id for row in rows} == {
        QWEN38_OFFICIAL_PROFILE.id,
        QWEN38_HERETIC_PROFILE.id,
        DARK_SCARLETT_PROFILE.id,
    }
    assert registry.resolve(LOCAL_OPENAI_PROVIDER_ID, QWEN38_HERETIC_PROFILE.id) is router

    assets = PromptAssetLoader().load("canvas", purpose="canvas_plan")
    for model_id in (
        QWEN38_OFFICIAL_PROFILE.id,
        QWEN38_HERETIC_PROFILE.id,
        QWEN38_OFFICIAL_PROFILE.id,
    ):
        await router.generate(
            _canvas_request(provider=LOCAL_OPENAI_PROVIDER_ID, model=model_id, selected=("cvn_selected123",)),
            assets,
        )

    assert runtime.selections == [
        QWEN38_OFFICIAL_PROFILE.id,
        QWEN38_HERETIC_PROFILE.id,
        QWEN38_OFFICIAL_PROFILE.id,
    ]
    assert runtime.releases == 3
    assert [payload["model"] for payload in transport.payloads] == runtime.selections

    gated = ProviderRegistry(
        local_openai=router,
        availability=lambda p, m: p != LOCAL_OPENAI_PROVIDER_ID or m == QWEN38_OFFICIAL_PROFILE.id,
    )
    assert gated.resolve(LOCAL_OPENAI_PROVIDER_ID, QWEN38_OFFICIAL_PROFILE.id) is router
    with pytest.raises(ProviderUnavailable, match="provider/model is unavailable"):
        gated.resolve(LOCAL_OPENAI_PROVIDER_ID, QWEN38_HERETIC_PROFILE.id)


@pytest.mark.asyncio
async def test_local_canvas_tool_loop_releases_profile_before_dark_scarlett_caption_and_reacquires() -> None:
    class _LeaseRuntime:
        def __init__(self) -> None:
            self.active_profile: str | None = None
            self.active_leases = 0
            self.transitions: list[str] = []

        async def ensure_ready(self, profile: str) -> str:
            if self.active_leases and self.active_profile != profile:
                raise RuntimeError("profile switch while active lease")
            if self.active_leases == 0:
                self.active_profile = profile
            self.active_leases += 1
            self.transitions.append(f"acquire:{profile}")
            return "http://127.0.0.1:8091/v1/chat/completions"

        async def release(self) -> None:
            self.active_leases -= 1
            self.transitions.append(f"release:{self.active_profile}")
            if self.active_leases == 0:
                self.active_profile = None

    class _QueueTransport:
        def __init__(self) -> None:
            self.timeouts: list[float] = []
            self.bodies = [
                {
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "call_caption_1",
                                "type": "function",
                                "function": {"name": "caption_reference_image", "arguments": '{"source_ordinal":1}'},
                            }],
                        },
                    }]
                },
                {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps({"summary": "The reference has warm lighting.", "updates": [{"instruction": "Keep warm lighting."}]})},
                    }]
                },
            ]

        async def post_json(self, _url: str, _payload: Any, **kwargs: Any) -> tuple[int, Any]:
            self.timeouts.append(float(kwargs["timeout"]))
            return 200, self.bodies.pop(0)

    runtime = _LeaseRuntime()
    transport = _QueueTransport()
    provider = LocalOpenAIProvider(profile=QWEN38_OFFICIAL_PROFILE, transport=transport)
    provider.runtime_manager = runtime
    provider.capability = provider.capability.model_copy(update={"enabled": True, "status": "configured"})
    request = PromptRequest(
        media="canvas",
        purpose="canvas_plan",
        request="Caption this image and preserve its hair.",
        provider_id=LOCAL_OPENAI_PROVIDER_ID,
        model_id=QWEN38_OFFICIAL_PROFILE.id,
        canvas_selected_node_ids=("cvn_local_tool_selected",),
        canvas_tools_enabled=True,
        canvas_tool_sources=(CanvasAgentToolSource(source_type="asset", source_id="ast_local_tool_source", checksum="a" * 64),),
        canvas_tagger_license_acknowledged=False,
        idempotency_key="local-canvas-tool-loop-01",
    )
    captions: list[str] = []

    async def executor(name: str, _args: Any) -> dict[str, str]:
        assert name == "caption_reference_image"
        caption_url = await runtime.ensure_ready(DARK_SCARLETT_PROFILE.id)
        captions.append(caption_url)
        await runtime.release()
        return {"status": "ok", "caption": "young woman with warm light"}

    result = await provider.generate_with_canvas_tools(
        request,
        PromptAssetLoader().load("canvas", purpose="canvas_plan"),
        None,
        executor,
    )
    assert result.structured_content["kind"] == "canvas_agent_provider_output"
    assert "MOSS CaptionVLM: young woman with warm light" in result.positive
    assert len(transport.timeouts) == 2
    assert all(timeout >= 479 for timeout in transport.timeouts)
    assert captions == ["http://127.0.0.1:8091/v1/chat/completions"]
    assert runtime.active_leases == 0
    assert runtime.transitions == [
        f"acquire:{QWEN38_OFFICIAL_PROFILE.id}",
        f"release:{QWEN38_OFFICIAL_PROFILE.id}",
        f"acquire:{DARK_SCARLETT_PROFILE.id}",
        f"release:{DARK_SCARLETT_PROFILE.id}",
        f"acquire:{QWEN38_OFFICIAL_PROFILE.id}",
        f"release:{QWEN38_OFFICIAL_PROFILE.id}",
    ]


@pytest.mark.asyncio
async def test_metadata_only_local_router_cannot_execute_without_runtime_manager() -> None:
    transport = _Transport({"summary": "must not run", "updates": [{"instruction": "must not run"}]})
    router = LocalOpenAIProviderRouter(transport=transport)
    with pytest.raises(ProviderUnavailable, match="local runtime is unavailable"):
        await router.generate(
            _canvas_request(provider=LOCAL_OPENAI_PROVIDER_ID, model=QWEN38_OFFICIAL_PROFILE.id, selected=("cvn_selected123",)),
            PromptAssetLoader().load("canvas", purpose="canvas_plan"),
        )
    assert transport.payloads == []


def test_local_router_preserves_worker_selected_profile_as_capability_default() -> None:
    class _SelectedRuntime:
        config = SimpleNamespace(profile=QWEN38_HERETIC_PROFILE)

        def profile_config(self, profile: Any) -> Any:
            return SimpleNamespace(profile=profile)

    router = LocalOpenAIProviderRouter(runtime_manager=_SelectedRuntime())
    assert router.capability.model_id == QWEN38_HERETIC_PROFILE.id
    assert tuple(row.model_id for row in router.capabilities()) == (
        QWEN38_HERETIC_PROFILE.id,
        QWEN38_OFFICIAL_PROFILE.id,
        DARK_SCARLETT_PROFILE.id,
    )


def test_local_capability_rows_project_missing_heretic_without_fallback(tmp_path: Any) -> None:
    binary = tmp_path / "llama-server.exe"
    normal_model = tmp_path / QWEN38_OFFICIAL_PROFILE.gguf_filename
    binary.write_bytes(b"fake")
    normal_model.write_bytes(b"fake-normal")
    config = LocalLLMRuntimeConfig(
        profile=QWEN38_OFFICIAL_PROFILE,
        binary_path=binary,
        model_root=tmp_path,
        model_path=normal_model,
    )

    rows = {row.model_id: row for row in local_llm_capability_rows(config)}
    assert rows[QWEN38_OFFICIAL_PROFILE.id].provenance["configured"] == "true"
    assert rows[QWEN38_OFFICIAL_PROFILE.id].status == "configured"
    assert rows[QWEN38_HERETIC_PROFILE.id].status == "unavailable"
    assert rows[QWEN38_HERETIC_PROFILE.id].provenance["reason_code"] == "model_missing"
    heretic_rows = local_llm_capability_rows(config.for_profile(QWEN38_HERETIC_PROFILE))
    assert heretic_rows[0].model_id == QWEN38_HERETIC_PROFILE.id


@pytest.mark.asyncio
async def test_canvas_local_provider_uses_strict_summary_updates_schema_without_selection_ids() -> None:
    transport = _Transport({"summary": "Canvas summary", "updates": [{"instruction": "Tighten the selected layout"}]})
    provider = LocalOpenAIProvider(transport=transport)
    request = _canvas_request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID, selected=("cvn_selected123",))
    output = await provider.generate(request, PromptAssetLoader().load("canvas", purpose="canvas_plan"))

    assert output.positive == "Canvas summary"
    assert output.negative == ""
    assert output.structured_content == {
        "kind": "canvas_agent_provider_output",
        "summary": "Canvas summary",
        "updates": [{"instruction": "Tighten the selected layout"}],
    }
    assert all("cvn_selected123" not in message["content"] for message in transport.payloads[0]["messages"])
    assert all(message["role"] != "assistant" for message in transport.payloads[0]["messages"])
    response_schema = transport.payloads[0]["response_format"]["json_schema"]
    assert response_schema["name"] == "studio_canvas_agent_output"
    schema = response_schema["schema"]
    assert set(schema["required"]) == {"summary", "updates"}
    assert schema["additionalProperties"] is False
    update_schema = schema["$defs"]["CanvasAgentProviderUpdate"]
    assert update_schema["additionalProperties"] is False
    assert set(update_schema["required"]) == {"instruction"}


@pytest.mark.asyncio
async def test_canvas_local_payload_pins_low_reasoning_bound_and_selected_count_without_ids() -> None:
    transport = _Transport({
        "summary": "Canvas summary",
        "updates": [
            {"instruction": "First instruction"},
            {"instruction": "Second instruction"},
        ],
    })
    provider = LocalOpenAIProvider(transport=transport)
    selected = ("cvn_selected123", "cvn_selected456")
    await provider.generate(
        _canvas_request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID, selected=selected),
        PromptAssetLoader().load("canvas", purpose="canvas_plan"),
    )

    payload = transport.payloads[0]
    assert payload["reasoning_effort"] == LOCAL_CANVAS_REASONING_EFFORT
    assert payload["max_tokens"] == LOCAL_CANVAS_MAX_TOKENS
    assert payload["response_format"]["json_schema"]["name"] == "studio_canvas_agent_output"
    assert "Server-selected Canvas node count: 2" in payload["messages"][0]["content"]
    assert "Return exactly 2 ordinal updates" in payload["messages"][-1]["content"]
    assert all(node_id not in message["content"] for node_id in selected for message in payload["messages"])


def test_provider_extra_body_projection_only_removes_transport_reserved_fields() -> None:
    projected = LocalOpenAIProvider._extra_body_from_payload({
        "model": "spoof-model",
        "messages": [],
        "stream": True,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
        "max_tokens": LOCAL_CANVAS_MAX_TOKENS,
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 32,
    })
    assert projected == {
        "reasoning_effort": "low",
        "max_tokens": LOCAL_CANVAS_MAX_TOKENS,
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 32,
    }
    assert LOCAL_CANVAS_MAX_ATTEMPTS == 1


def test_canvas_compiler_keeps_selection_out_of_model_request_and_typed_output_is_cardinality_bound() -> None:
    request = _canvas_request(selected=("cvn_selected123",))
    assets = PromptAssetLoader().load("canvas", purpose="canvas_plan")
    compiled = PromptCompiler.compile(request, assets)
    assert "cvn_selected123" not in compiled.user_request
    other = PromptCompiler.compile(
        request.model_copy(update={"canvas_selected_node_ids": ("cvn_other12345",)}),
        assets,
    )
    assert compiled.digest != other.digest

    valid = CanvasAgentProviderOutput(
        summary="Canvas summary",
        updates=(CanvasAgentProviderUpdate(instruction="Tighten the selected layout"),),
    )
    output = PromptOutput(
        positive=valid.summary,
        negative="",
        structured_content={"kind": "canvas_agent_provider_output", **valid.model_dump(mode="json")},
    )
    store = InMemoryPromptStore()
    assert store._canvas_provider_output(request, output).summary == "Canvas summary"
    invalid = output.model_copy(
        update={
            "structured_content": {
                "kind": "canvas_agent_provider_output",
                "summary": "Canvas summary",
                "updates": [],
            }
        }
    )
    with pytest.raises(ProviderUnavailable, match="update count"):
        store._canvas_provider_output(request, invalid)


def test_canvas_prompt_request_requires_explicit_purpose() -> None:
    with pytest.raises(ValueError):
        PromptRequest(
            media="canvas",
            purpose=None,
            request="Use the selected Canvas nodes",
            idempotency_key="canvas-purpose-required-01",
        )


@pytest.mark.asyncio
async def test_canvas_prompt_job_has_one_durable_attempt_across_create_claim_recover_and_projection() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    request = _canvas_request(selected=("cvn_selected123",))

    created = await store.create_job(scope, request)
    assert created.max_attempts == CANVAS_PROMPT_MAX_ATTEMPTS == 1

    # Simulate a stale in-memory projection. Direct ``get_job`` and
    # claim/recovery must still apply the server-owned bound.
    stale = created.model_copy(update={"max_attempts": 3})
    store.jobs[created.job_id] = stale
    projected = await store.get_job(scope, created.job_id)
    assert projected.max_attempts == 1

    stale = projected.model_copy(
        update={
            "max_attempts": 3,
            "status": "running",
            "attempt": 0,
            "lease_owner": "wrk_stale_canvas_01",
            "claimed_by": "wrk_stale_canvas_01",
            "lease_expires_at": projected.created_at,
        }
    )
    store.jobs[created.job_id] = stale
    recovered = await store.recover_jobs(scope)
    assert len(recovered) == 1
    assert recovered[0].max_attempts == 1
    assert recovered[0].fencing_token == stale.fencing_token + 1

    claimed = await store.claim_job(scope, job_id=created.job_id)
    assert claimed is not None
    assert claimed.max_attempts == 1
    assert claimed.attempt == 1

    # A second attempt is never eligible, even when a caller supplied a stale
    # max_attempts value through a model-copy/fake boundary.
    store.jobs[created.job_id] = claimed.model_copy(
        update={"max_attempts": 3, "status": "running", "lease_expires_at": projected.created_at}
    )
    assert await store.claim_job(scope, job_id=created.job_id) is None


@pytest.mark.asyncio
async def test_stale_provider_failure_cannot_overwrite_newer_fenced_job() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    started = asyncio.Event()
    release = asyncio.Event()

    async def fail_after_lease_change(*_args: Any, **_kwargs: Any) -> PromptOutput:
        started.set()
        await release.wait()
        raise ProviderUnavailable("simulated provider failure")

    assert store.providers.fake is not None
    store.providers.fake.generate = fail_after_lease_change  # type: ignore[method-assign]
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request="A lease-fenced prompt",
        idempotency_key="llm-stale-failure-01",
    )
    job = await store.create_job(scope, request)
    processing = asyncio.create_task(store.process_job(scope, job.job_id, worker_id="wrk_first_lease_01"))
    await started.wait()

    running = store.jobs[job.job_id]
    store.jobs[job.job_id] = running.model_copy(
        update={
            "lease_owner": "wrk_second_lease_01",
            "claimed_by": "wrk_second_lease_01",
            "fencing_token": running.fencing_token + 1,
            "status": "running",
        }
    )
    release.set()
    with pytest.raises(StaleJobLease, match="fenced"):
        await processing

    latest = await store.get_job(scope, job.job_id)
    assert latest.status == "running"
    assert latest.lease_owner == "wrk_second_lease_01"
    assert latest.error_code is None


@pytest.mark.asyncio
async def test_fail_job_is_scoped_and_does_not_resurrect_terminal_state() -> None:
    scope = _scope()
    store = InMemoryPromptStore()
    job = await store.create_job(scope, _canvas_request(selected=("cvn_selected123",)))
    failed = await store.fail_job(scope, job.job_id, error_code="malformed_output")
    assert failed.status == "failed"
    assert failed.error_code == "malformed_output"
    replay = await store.fail_job(scope, job.job_id, error_code="other_failure")
    assert replay.status == "failed"
    assert replay.error_code == "malformed_output"
    with pytest.raises(ScopeViolation):
        await store.fail_job(_scope(), job.job_id)


@pytest.mark.asyncio
async def test_local_runtime_start_timeout_maps_to_transport_diagnostic(caplog: pytest.LogCaptureFixture) -> None:
    from generation_studio.llm import prompt_diagnostic_from_error

    cancelled = asyncio.Event()

    class SlowManager:
        async def ensure_ready(self, profile: str) -> str:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
            return "http://127.0.0.1:1234"

    provider = LocalOpenAIProvider(runtime_manager=SlowManager(), runtime_startup_timeout_seconds=0.01)
    with pytest.raises(ProviderUnavailable) as caught:
        await provider.generate(_canvas_request(provider="local_openai", model=LOCAL_OPENAI_MODEL_ID),
                                PromptAssetLoader().load("canvas", purpose="canvas_plan"))
    assert cancelled.is_set()
    assert prompt_diagnostic_from_error(caught.value).kind == "transport_timeout"
    assert "TimeoutError" in caplog.text
