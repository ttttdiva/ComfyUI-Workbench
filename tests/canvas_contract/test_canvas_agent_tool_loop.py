from __future__ import annotations

import asyncio
import hashlib
import io
import json
from types import SimpleNamespace
from typing import Any

import pytest
from generation_studio.canvas_agent_tools import (
    CANVAS_IMAGE_CONTEXT_FAMILIES,
    CanvasAgentImageToolExecutor,
    canvas_image_tool_schemas,
    select_image_context_families,
    user_opted_out_of_tagger,
    user_requested_image_analysis,
    user_requested_image_context_tools,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.llm import (
    CanvasAgentProviderOutput,
    CanvasAgentProviderUpdate,
    CanvasAgentToolSource,
    FakeLLMProvider,
    InMemoryPromptStore,
    OpenAICompatibleProvider,
    PromptAssetLoader,
    PromptOutput,
    PromptRequest,
    ProviderRegistry,
    ProviderUnavailable,
)
from generation_studio.moss_caption import MOSS_CAPTION_RUNTIME_PROFILE_ID
from PIL import Image

_PNG_BUFFER = io.BytesIO()
Image.new("RGB", (2, 2), (64, 128, 192)).save(_PNG_BUFFER, format="PNG")
_PNG_DATA = _PNG_BUFFER.getvalue()
CHECKSUM = hashlib.sha256(_PNG_DATA).hexdigest()
SOURCE = CanvasAgentToolSource(
    source_type="output_version",
    source_id="outv_tool_loop_0001",
    checksum=CHECKSUM,
)


def _request(**overrides: Any) -> PromptRequest:
    values: dict[str, Any] = {
        "media": "canvas",
        "purpose": "canvas_plan",
        "request": "この画像のキャラクターと髪型を分析し、必要な点を反映して。",
        "provider_id": "fake",
        "model_id": "fake-v1",
        "canvas_id": "cvs_canvas_tool_loop",
        "canvas_revision_id": "cvr_canvas_tool_loop",
        "canvas_revision_checksum": CHECKSUM,
        "canvas_plan_mode": "reviewed",
        "canvas_selected_node_ids": ("cvn_tool_loop_selected",),
        "canvas_context": {
            "revision_id": "cvr_canvas_tool_loop",
            "revision_checksum": CHECKSUM,
            "selected_node_ids": ["cvn_tool_loop_selected"],
            "references": [],
            "model": {"selected": [], "recent_turns": []},
        },
        "canvas_tools_enabled": True,
        "canvas_tool_sources": (SOURCE,),
        "canvas_tagger_license_acknowledged": True,
        "idempotency_key": "canvas-tool-loop-request-0001",
    }
    values.update(overrides)
    return PromptRequest(**values)


class _QueuedTransport:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.payloads: list[dict[str, Any]] = []

    def post_json(self, _url: str, payload: dict[str, Any], **_kwargs: Any) -> dict[str, Any]:
        self.payloads.append(payload)
        return self.responses.pop(0)


def _tool_turn(call_id: str = "call_1", *, name: str = "tag_reference_image") -> dict[str, Any]:
    arguments = {"source_ordinal": 1, "families": ["character", "hair"]}
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": json.dumps(arguments)},
                        }
                    ],
                },
            }
        ]
    }


def _final_turn() -> dict[str, Any]:
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "summary": "Character and hairstyle observations are ready for review.",
                            "updates": [{"instruction": "Keep the character identity and hairstyle from the pinned reference."}],
                        }
                    ),
                },
            }
        ]
    }


def _provider(responses: list[dict[str, Any]]) -> tuple[OpenAICompatibleProvider, _QueuedTransport]:
    transport = _QueuedTransport(responses)
    provider = OpenAICompatibleProvider(
        capability=FakeLLMProvider.capability,
        endpoint="http://127.0.0.1:8123/v1",
        transport=transport,
    )
    return provider, transport


@pytest.mark.asyncio
async def test_native_tool_loop_dispatches_reinserts_results_and_composes_confidence() -> None:
    provider, transport = _provider([_tool_turn(), _final_turn()])
    calls: list[tuple[str, dict[str, Any]]] = []

    async def execute(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        calls.append((name, arguments))
        return {
            "status": "ok",
            "source_ordinal": 1,
            "families": ["character", "hair"],
            "tags": [{"tag": "long_hair", "confidence": 0.91, "group": "general"}],
        }

    output = await provider.generate_with_canvas_tools(
        _request(),
        PromptAssetLoader().load("canvas", purpose="canvas_plan"),
        None,
        execute,
    )

    assert calls == [("tag_reference_image", {"source_ordinal": 1, "families": ["character", "hair"]})]
    assert len(transport.payloads) == 2
    assert [item["function"]["name"] for item in transport.payloads[0]["tools"]] == [
        "caption_reference_image",
        "tag_reference_image",
    ]
    assert "response_format" not in transport.payloads[0]
    model_messages = json.dumps(transport.payloads[0]["messages"], ensure_ascii=False)
    assert SOURCE.source_id not in model_messages
    assert CHECKSUM not in model_messages
    assert "cvn_tool_loop_selected" not in model_messages
    continuation = transport.payloads[1]["messages"]
    assert continuation[-2]["role"] == "assistant"
    assert continuation[-1]["role"] == "tool"
    assert continuation[-1]["tool_call_id"] == "call_1"
    assert "long_hair" in continuation[-1]["content"]
    assert "long_hair (0.91)" in output.positive


@pytest.mark.asyncio
async def test_tool_loop_no_tool_call_preserves_normal_final_response() -> None:
    provider, transport = _provider([_final_turn()])

    async def execute(_name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("no tool was requested")

    output = await provider.generate_with_canvas_tools(
        _request(),
        PromptAssetLoader().load("canvas", purpose="canvas_plan"),
        None,
        execute,
    )
    assert len(transport.payloads) == 1
    assert "解析候補" not in output.positive


@pytest.mark.parametrize(
    ("instruction", "families"),
    [
        ("この画像の衣装を維持して背景だけ変えて", ["attire"]),
        ("このキャラを再現して", ["character"]),
        ("この髪型だけ参考にして", ["hair"]),
        ("keep this outfit, change the background", ["attire"]),
    ],
)
def test_reference_edit_intents_publish_the_matching_family_tools(
    instruction: str, families: list[str]
) -> None:
    request = _request(request=instruction)
    assert user_requested_image_context_tools(instruction) is True
    assert select_image_context_families(instruction) == tuple(families)
    schemas = canvas_image_tool_schemas(request)
    assert [tool["function"]["name"] for tool in schemas] == [
        "caption_reference_image",
        "tag_reference_image",
    ]
    tag_schema = schemas[1]["function"]["parameters"]["properties"]["families"]
    assert tag_schema["items"]["enum"] == families


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "instruction",
    [
        "この画像の衣装を維持して背景だけ変えて",
        "このキャラを再現して",
        "この髪型だけ参考にして",
        "keep this outfit, change the background",
    ],
)
async def test_reference_edit_model_can_choose_no_tool(instruction: str) -> None:
    provider, transport = _provider([_final_turn()])
    calls: list[str] = []

    async def execute(name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        calls.append(name)
        return {"status": "ok"}

    await provider.generate_with_canvas_tools(
        _request(request=instruction),
        PromptAssetLoader().load("canvas", purpose="canvas_plan"),
        None,
        execute,
    )

    assert transport.payloads[0]["tool_choice"] == "auto"
    assert calls == []


@pytest.mark.asyncio
async def test_tool_loop_enforces_continuation_limit_and_cancellation() -> None:
    provider, _transport = _provider([_tool_turn("call_1"), _tool_turn("call_2"), _tool_turn("call_3")])
    calls = 0

    async def execute(_name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"status": "unavailable", "reason": "model_bundle_missing"}

    with pytest.raises(ProviderUnavailable, match="continuation limit"):
        await provider.generate_with_canvas_tools(
            _request(), PromptAssetLoader().load("canvas", purpose="canvas_plan"), None, execute
        )
    assert calls == 2

    provider, _transport = _provider([_tool_turn()])
    cancel = asyncio.Event()

    async def cancel_during_tool(_name: str, _arguments: dict[str, Any]) -> dict[str, Any]:
        cancel.set()
        return {"status": "ok"}

    with pytest.raises(asyncio.CancelledError):
        await provider.generate_with_canvas_tools(
            _request(), PromptAssetLoader().load("canvas", purpose="canvas_plan"), cancel, cancel_during_tool
        )


def test_tool_schemas_are_absent_without_user_opt_in_and_license() -> None:
    disabled = _request(canvas_tools_enabled=False, canvas_tool_sources=(), canvas_tagger_license_acknowledged=False)
    assert canvas_image_tool_schemas(disabled) == ()
    caption_only = _request(canvas_tagger_license_acknowledged=False)
    assert [tool["function"]["name"] for tool in canvas_image_tool_schemas(caption_only)] == [
        "caption_reference_image"
    ]
    assert user_requested_image_analysis("この画像を分析して") is True
    assert user_requested_image_analysis("Add a red scarf to the next image") is False
    assert user_requested_image_analysis("この画像に赤いマフラーを追加して") is False
    edit_request = _request(request="この画像に赤いマフラーを追加して")
    assert canvas_image_tool_schemas(edit_request) == ()
    unrelated_reference = "The outfit looks vivid, and the background is soft."
    assert user_requested_image_context_tools(unrelated_reference) is False
    assert canvas_image_tool_schemas(_request(request=unrelated_reference)) == ()


def test_explicit_image_and_tagger_opt_outs_are_respected_independently() -> None:
    for instruction in ("この画像を分析しないで", "don't analyze this image"):
        assert user_requested_image_context_tools(instruction) is False
        assert canvas_image_tool_schemas(_request(request=instruction)) == ()

    tagger_denial = "この髪型だけ参考にして、タグは使わないで"
    assert user_requested_image_context_tools(tagger_denial) is True
    assert user_opted_out_of_tagger(tagger_denial) is True
    schemas = canvas_image_tool_schemas(_request(request=tagger_denial))
    assert [tool["function"]["name"] for tool in schemas] == ["caption_reference_image"]


class _ScopedRunStore:
    def __init__(self, *, checksum: str = CHECKSUM) -> None:
        self.checksum = checksum

    async def resolve_output_version_source(self, scope: ScopeContext, output_version_id: str) -> dict[str, str]:
        assert scope.project_id == "prj_tool_scope"
        assert output_version_id == SOURCE.source_id
        return {"output_version_id": output_version_id, "asset_id": "ast_tool_scope_0001", "checksum": self.checksum}

    async def resolve_asset_metadata(self, scope: ScopeContext, asset_id: str) -> dict[str, Any]:
        assert scope.project_id == "prj_tool_scope"
        assert asset_id == "ast_tool_scope_0001"
        return {
            "asset_id": asset_id,
            "workspace_id": scope.workspace_id,
            "project_id": scope.project_id,
            "checksum": self.checksum,
            "mime_type": "image/png",
            "state": "ready",
            "storage_key": "cas_fixture_key",
            "byte_size": len(_png_bytes()),
            "label": "fixture.png",
        }


def _png_bytes() -> bytes:
    return _PNG_DATA


class _ScopedStorage:
    def verify(self, _key: str, _checksum: str) -> bool:
        return True

    def open(self, _key: str):
        return io.BytesIO(_png_bytes())


class _TaggerService:
    def __init__(self, *, available: bool = True) -> None:
        self.available = available
        self.calls = 0

    def capabilities(self) -> dict[str, Any]:
        return {"available": self.available, "unavailableReason": None if self.available else "model_bundle_missing"}

    async def analyze_image_bytes_async(self, _image: bytes, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        assert kwargs["threshold"] == 0.55
        return {
            "threshold": 0.55,
            "tags": [{"tag": "character", "confidence": 0.88, "group": "character"}],
            "groups": {"character": [{"tag": "character", "confidence": 0.88}]},
        }


class _CaptionProvider:
    def caption(self, image_bytes: bytes, mime_type: str, **_kwargs: Any) -> dict[str, str]:
        assert hashlib.sha256(image_bytes).hexdigest() == CHECKSUM
        assert mime_type == "image/png"
        return {
            "long": "A synthetic portrait with a blue coat and long dark hair.",
            "medium": "A blue coat and long dark hair.",
            "short": "Blue coat, long dark hair.",
        }


class _CaptionService:
    providers = {MOSS_CAPTION_RUNTIME_PROFILE_ID: _CaptionProvider()}

    def capabilities(self, _scope: ScopeContext) -> SimpleNamespace:
        return SimpleNamespace(enabled=True)


def _scope(role: MembershipRole = MembershipRole.EDITOR) -> ScopeContext:
    return ScopeContext(
        principal_id="prn_tool_scope",
        session_id="ses_tool_scope",
        workspace_id="wsp_tool_scope",
        project_id="prj_tool_scope",
        role=role,
    )


@pytest.mark.asyncio
async def test_scoped_executor_resolves_output_version_and_fails_closed_for_stale_or_unauthorized() -> None:
    tagger = _TaggerService()
    executor = CanvasAgentImageToolExecutor(
        run_store=_ScopedRunStore(),
        storage=_ScopedStorage(),
        moss_caption_service=None,
        reference_tagger_service=tagger,
    )
    request = _request()
    result = await executor(
        _scope(),
        request,
        "tag_reference_image",
        {"source_ordinal": 1, "families": ["character"]},
    )
    assert result["status"] == "ok"
    assert result["source_ordinal"] == 1
    assert result["tags"][0]["confidence"] == 0.88
    assert tagger.calls == 1

    worker_result = await executor(
        _scope(MembershipRole.WORKER),
        request,
        "tag_reference_image",
        {"source_ordinal": 1, "families": ["character"]},
    )
    assert worker_result["status"] == "ok"
    assert tagger.calls == 2

    unauthorized = await executor(
        _scope(MembershipRole.VIEWER),
        request,
        "tag_reference_image",
        {"source_ordinal": 1, "families": ["character"]},
    )
    assert unauthorized == {"status": "unauthorized", "reason": "project_write_scope_required"}
    assert tagger.calls == 2

    stale_executor = CanvasAgentImageToolExecutor(
        run_store=_ScopedRunStore(checksum="b" * 64),
        storage=_ScopedStorage(),
        moss_caption_service=None,
        reference_tagger_service=tagger,
    )
    stale = await stale_executor(
        _scope(),
        request,
        "tag_reference_image",
        {"source_ordinal": 1, "families": ["character"]},
    )
    assert stale["status"] == "unavailable"
    assert stale["reason"] == "source_unavailable_or_stale"
    assert tagger.calls == 2


@pytest.mark.asyncio
async def test_caption_tool_reuses_the_existing_moss_caption_provider() -> None:
    executor = CanvasAgentImageToolExecutor(
        run_store=_ScopedRunStore(),
        storage=_ScopedStorage(),
        moss_caption_service=_CaptionService(),
        reference_tagger_service=None,
    )
    result = await executor(
        _scope(),
        _request(request="この髪型だけ参考にして"),
        "caption_reference_image",
        {"source_ordinal": 1},
    )

    assert result["status"] == "ok"
    assert result["caption"] == "Blue coat, long dark hair."
    assert result["model"] == "MOSS CaptionVLM"
    assert result["untrusted_image_text"] is True


@pytest.mark.asyncio
async def test_scoped_executor_rechecks_explicit_image_and_tagger_opt_outs() -> None:
    tagger = _TaggerService()
    executor = CanvasAgentImageToolExecutor(
        run_store=_ScopedRunStore(),
        storage=_ScopedStorage(),
        moss_caption_service=_CaptionService(),
        reference_tagger_service=tagger,
    )
    image_denial = await executor(
        _scope(),
        _request(request="この画像を分析しないで", canvas_tagger_license_acknowledged=True),
        "caption_reference_image",
        {"source_ordinal": 1},
    )
    tagger_denial = await executor(
        _scope(),
        _request(
            request="この髪型だけ参考にして、タグは使わないで",
            canvas_tagger_license_acknowledged=True,
        ),
        "tag_reference_image",
        {"source_ordinal": 1, "families": ["hair"]},
    )

    assert image_denial == {"status": "unauthorized", "reason": "image_context_not_requested"}
    assert tagger_denial == {"status": "unauthorized", "reason": "tagger_not_requested"}
    assert tagger.calls == 0


def test_families_are_bounded_to_the_known_canvas_image_controls() -> None:
    assert CANVAS_IMAGE_CONTEXT_FAMILIES == (
        "character", "attire", "hair", "face", "pose", "background", "style"
    )


@pytest.mark.asyncio
async def test_existing_prompt_store_invokes_the_scoped_executor_for_canvas_jobs() -> None:
    class Provider:
        capability = FakeLLMProvider.capability

        async def generate(self, *_args: Any, **_kwargs: Any) -> PromptOutput:
            raise AssertionError("explicit Canvas image tools must use the tool-call provider entry")

        async def generate_with_canvas_tools(self, request: PromptRequest, _assets: Any, _cancel: Any, executor: Any) -> PromptOutput:
            result = await executor("tag_reference_image", {"source_ordinal": 1, "families": ["character", "hair"]})
            assert result["status"] == "ok"
            output = CanvasAgentProviderOutput(
                summary="The image has a recognizable character and long hair.",
                updates=(CanvasAgentProviderUpdate(instruction="Preserve the character and hairstyle."),),
            )
            assert request.canvas_tools_enabled is True
            return PromptOutput(
                positive=output.summary,
                negative="",
                notes=[],
                suggestions=[],
                structured_content={"kind": "canvas_agent_provider_output", **output.model_dump(mode="json")},
            )

        async def cancel(self, _generation_id: str) -> None:
            return None

    providers = ProviderRegistry(include_fake=True)
    providers._providers[("fake", "fake-v1")] = Provider()
    store = InMemoryPromptStore(providers=providers)
    scope = _scope()
    executor_calls: list[tuple[ScopeContext, str, str]] = []

    async def scoped_executor(current_scope: ScopeContext, request: PromptRequest, name: str, _args: Any) -> dict[str, Any]:
        executor_calls.append((current_scope, request.canvas_id or "", name))
        return {"status": "ok", "source_ordinal": 1, "tags": [{"tag": "long_hair", "confidence": 0.91}]}

    store.canvas_tool_executor = scoped_executor
    job = await store.create_job(scope, _request())
    completed = await store.process_job(scope, job.job_id, worker_id="wrk_canvas_tool_loop")
    assert completed.status == "succeeded"
    assert executor_calls == [(scope, "cvs_canvas_tool_loop", "tag_reference_image")]
    draft = store.drafts[completed.draft_id]
    revision = store.revisions[draft.current_revision_id]
    assert revision.output.structured_content["kind"] == "canvas_agent_provider_output"
