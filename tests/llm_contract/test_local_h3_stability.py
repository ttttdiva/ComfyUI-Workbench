from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any, ClassVar

import httpx
import pytest
from generation_studio.h3 import _fake_content, validate_h3_content
from generation_studio.h3_character_swap import (
    character_swap_content_mapping,
    validate_character_swap_content,
)
from generation_studio.llm import (
    LOCAL_H3_REASONING_EFFORT,
    LOCAL_H3_TEMPERATURE,
    LOCAL_H3_TOP_K,
    LOCAL_H3_TOP_P,
    LOCAL_OPENAI_MODEL_ID,
    LOCAL_OPENAI_PROVIDER_ID,
    LocalOpenAIProvider,
    PromptAssetLoader,
    PromptRequest,
    ProviderUnavailable,
    _h3_semantic_repair_directive,
    _H3SemanticResponseError,
)


def _request(
    *,
    purpose: str = "h3_base",
    reasoning_effort: str | None = "xhigh",
    request_text: str = "A safe H3 director brief",
    h3_character_swap: bool = False,
) -> PromptRequest:
    values: dict[str, Any] = {
        "media": "video",
        "purpose": purpose,
        "provider_id": "local_openai",
        "model_id": LOCAL_OPENAI_MODEL_ID,
        "request": request_text,
        "reasoning_effort": reasoning_effort,
        "idempotency_key": "local-h3-stability-01",
    }
    if h3_character_swap:
        values["h3_character_swap"] = True
        values["context_asset_ids"] = ("ast_source_video", "ast_replacement_picture")
    if purpose == "h3_base":
        values["h3_mode"] = "T2VA"
    return PromptRequest(**values)


def _assets(purpose: str = "h3_base"):
    return PromptAssetLoader().load("video", purpose=purpose)


def _valid_body(purpose: str = "h3_base") -> dict[str, Any]:
    content = _fake_content(
        "base" if purpose == "h3_base" else "reference",
        "T2VA" if purpose == "h3_base" else None,
        "A safe H3 director brief",
        (),
    )
    return {"choices": [{"message": {"content": json.dumps(content.model_dump(mode="json"))}}]}


def _invalid_typed_body() -> dict[str, Any]:
    return {"choices": [{"message": {"content": "not a typed JSON response"}}]}


def _silent_speaker_body(purpose: str, *, parenthetical: bool = False) -> dict[str, Any]:
    body = _valid_body(purpose)
    candidate = json.loads(body["choices"][0]["message"]["content"])
    for key, value in candidate.items():
        if isinstance(value, str):
            candidate[key] = value.replace(
                "while (S1) says <d>[English] Hello.</d>", "in silence",
            ).replace("(S1)", "").replace("balanced dialogue", "no dialogue")
    field = "integrated_multimodal_description" if purpose == "h3_base" else "detailed_description"
    if parenthetical:
        candidate[field] += " (candidate-marker-parenthetical-987)"
    body["choices"][0]["message"]["content"] = json.dumps(candidate)
    return body


@pytest.mark.parametrize("purpose", ["h3_base", "h3_reference"])
def test_speaker_repair_explains_non_speaker_parentheses_only_for_matching_code(purpose: str) -> None:
    field = "integrated_multimodal_description" if purpose == "h3_base" else "detailed_description"
    invalid = _silent_speaker_body(purpose, parenthetical=True)
    candidate = json.loads(invalid["choices"][0]["message"]["content"])
    failure = _H3SemanticResponseError(validate_h3_content(candidate))
    assert failure.violations == (("speaker_id", field),)
    directive = _h3_semantic_repair_directive(_request(purpose=purpose), failure)
    assert "(S1) only when dialogue exists" in directive
    assert "non-dialogue prose must not add it" in directive
    assert "ASCII parentheses in descriptive prose are reserved for speaker IDs" in directive
    assert "(S1) or (S1,S2), with no spaces inside" in directive
    assert "non-speaker explanations or stage directions as ordinary prose without parentheses" in directive
    assert "preserve their meaning and do not invent speech" in directive
    assert "candidate-marker-parenthetical-987" not in directive
    unrelated = _h3_semantic_repair_directive(
        _request(purpose=purpose),
        _H3SemanticResponseError([{"code": "camera_motion", "field": field}]),
    )
    assert "ASCII parentheses" not in unrelated


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["h3_base", "h3_reference"])
async def test_local_h3_repairs_silent_parenthetical_without_inventing_speakers(purpose: str) -> None:
    runtime = _Runtime()
    invalid = _silent_speaker_body(purpose, parenthetical=True)
    invalid_before = json.dumps(invalid)
    valid = _silent_speaker_body(purpose)
    expected = json.loads(valid["choices"][0]["message"]["content"])
    assert validate_h3_content(expected) == []
    transport = _SequenceTransport([invalid, valid])
    assets = _assets(purpose)
    original_system = assets.system_instruction
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)

    output = await provider.generate(_request(purpose=purpose, request_text="A silent scene with no spoken dialogue."), assets)

    assert output.structured_content == expected
    assert "(S1)" not in output.positive and "<d>" not in output.positive
    assert json.dumps(invalid) == invalid_before
    assert transport.calls == 2
    assert runtime.starts == runtime.releases == 1
    assert assets.system_instruction == original_system
    repair_system = transport.payloads[1]["messages"][0]["content"]
    assert "ordinary prose without parentheses" in repair_system
    assert "non-dialogue prose must not add it" in repair_system
    assert "candidate-marker-parenthetical-987" not in json.dumps(transport.payloads[1])
    assert transport.payloads[0]["messages"][-1] == transport.payloads[1]["messages"][-1]


@pytest.mark.asyncio
async def test_local_h3_parenthetical_still_invalid_after_repair_remains_terminal() -> None:
    runtime = _Runtime()
    invalid = _silent_speaker_body("h3_base", parenthetical=True)
    transport = _SequenceTransport([invalid, invalid])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)
    with pytest.raises(ProviderUnavailable, match="invalid typed response") as caught:
        await provider.generate(_request(), _assets())
    assert isinstance(caught.value.__cause__, _H3SemanticResponseError)
    assert caught.value.__cause__.violations == (("speaker_id", "integrated_multimodal_description"),)
    assert transport.calls == 2
    assert runtime.starts == runtime.releases == 1
    assert "candidate-marker-parenthetical-987" in invalid["choices"][0]["message"]["content"]


@pytest.mark.parametrize("speaker,valid", [("", False), ("(S1)", True), ("(S2)", True), ("(S1,S2)", True), ("(S1, S2)", False), ("(S0)", False)])
def test_speaker_repair_does_not_relax_existing_dialogue_token_contract(speaker: str, valid: bool) -> None:
    candidate = json.loads(_silent_speaker_body("h3_base")["choices"][0]["message"]["content"])
    candidate["integrated_multimodal_description"] += f" {speaker} <d>[English] Hello.</d>"
    failures = _H3SemanticResponseError(validate_h3_content(candidate))
    assert ("speaker_id" not in failures.codes) is valid


def _invalid_semantic_reference_body() -> dict[str, Any]:
    body = _valid_body("h3_reference")
    content = json.loads(body["choices"][0]["message"]["content"])
    # Keep this response schema-valid while exercising the exact semantic
    # errors observed from the local Qwen reference planner.  The marker is a
    # test-only stand-in for provider content and must not enter the repair
    # instruction or public exception surface.
    content["subject_definitions"][0]["label"] = "not-a-reference-label"
    content["subject_definitions"][0]["description"] += " candidate-marker-987"
    content["summary"] = content["summary"].replace("[reference generation]", "reference generation", 1)
    content["detailed_description"] = content["detailed_description"].replace("[Style] Natural cinematic realism. ", "", 1)
    content["detailed_description"] = content["detailed_description"].replace("[Shot 1] ", "", 1).replace("(S1) ", "", 1)
    # Rebuild the mapping in the wrong official order so the JSON object is
    # still a valid typed envelope but the semantic gate reports section_order.
    ordered = {
        "kind": content["kind"],
        "section_order": list(reversed(content["section_order"])),
        "subject_definitions": content["subject_definitions"],
        "summary": content["summary"],
        "retention_analysis": content["retention_analysis"],
        "detailed_description": content["detailed_description"],
        "overall_soundscape": content["overall_soundscape"],
        "non_diegetic_music": content["non_diegetic_music"],
    }
    body["choices"][0]["message"]["content"] = json.dumps(ordered)
    return body


def _invalid_retention_camera_reference_body() -> dict[str, Any]:
    body = _valid_body("h3_reference")
    content = json.loads(body["choices"][0]["message"]["content"])
    content["retention_analysis"] = "<Subject 1> remains important in the scene."
    content["detailed_description"] = content["detailed_description"].replace(
        "camera pushes", "camera observes", 1
    )
    body["choices"][0]["message"]["content"] = json.dumps(content)
    return body


def _generic_but_invented_character_swap_body() -> dict[str, Any]:
    """A generic H3-valid plan that violates Character Swap source ownership."""

    body = _valid_body("h3_reference")
    content = json.loads(body["choices"][0]["message"]["content"])
    content["subject_definitions"] = [
        {"label": "<Video 1>", "description": "<Video 1> is a source video."},
        {"label": "<Picture 1>", "description": "<Picture 1> is a replacement character."},
    ]
    content["summary"] = "[reference generation] A replacement scene uses <Video 1> and <Picture 1>."
    content["retention_analysis"] = (
        "<Video 1>: fully_preserved - preserve the source\n"
        "<Picture 1>: attribute_transfer - transfer the identity"
    )
    content["detailed_description"] = (
        "[Style] Natural cinematic realism. [Shot 1] An invented outdoor brick-wall scene shows "
        "<Video 1> and <Picture 1>; the camera pushes in slowly. candidate-marker-swap"
    )
    content["overall_soundscape"] = "<Video 1> and <Picture 1> remain clear with room ambience."
    body["choices"][0]["message"]["content"] = json.dumps(content)
    return body


class _SequenceTransport:
    def __init__(self, responses: list[Any], *, cancel_on_call: int | None = None) -> None:
        self.responses = list(responses)
        self.cancel_on_call = cancel_on_call
        self.calls = 0
        self.payloads: list[dict[str, Any]] = []
        self.cancel_events: list[asyncio.Event | None] = []
        self.timeouts: list[float] = []
        self.delay_seconds = 0.0

    async def post_json(
        self,
        _url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str],
        timeout: float,
        **kwargs: Any,
    ) -> tuple[int, Any] | Any:
        del headers
        self.payloads.append(payload)
        self.calls += 1
        self.timeouts.append(timeout)
        cancel_event = kwargs.get("cancel")
        self.cancel_events.append(cancel_event)
        if self.delay_seconds:
            await asyncio.sleep(self.delay_seconds)
        if self.cancel_on_call == self.calls and isinstance(cancel_event, asyncio.Event):
            cancel_event.set()
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


class _Runtime:
    def __init__(self) -> None:
        self.starts = 0
        self.releases = 0

    async def ensure_started(self) -> str:
        self.starts += 1
        return "http://127.0.0.1:8123/v1"

    async def release(self) -> None:
        self.releases += 1


class _ChatSequenceTransport:
    """Injected chat-completions seam with no retry of its own."""

    def __init__(self, responses: list[Any]) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.extra_bodies: list[dict[str, Any]] = []

    async def chat_completions(self, **kwargs: Any) -> Any:
        self.calls += 1
        self.extra_bodies.append(dict(kwargs["extra_body"]))
        response = self.responses.pop(0)
        if isinstance(response, BaseException):
            raise response
        return response


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", ["h3_base", "h3_reference"])
async def test_local_h3_sampling_is_server_owned_after_extra_body(purpose: str) -> None:
    transport = _SequenceTransport([_valid_body(purpose)])
    provider = LocalOpenAIProvider(
        transport=transport,
        extra_body={
            "temperature": 0.99,
            "top_p": 0.01,
            "top_k": 1,
            "reasoning_effort": "xhigh",
            "max_tokens": 65_536,
        },
    )
    request = _request(purpose=purpose)

    await provider.generate(request, _assets(purpose))

    payload = transport.payloads[0]
    assert payload["temperature"] == LOCAL_H3_TEMPERATURE
    assert payload["top_p"] == LOCAL_H3_TOP_P
    assert payload["top_k"] == LOCAL_H3_TOP_K
    assert payload["reasoning_effort"] == LOCAL_H3_REASONING_EFFORT
    assert "max_tokens" not in payload


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_reasoning", "expected_reasoning"),
    [("low", LOCAL_H3_REASONING_EFFORT), ("xhigh", LOCAL_H3_REASONING_EFFORT), (None, LOCAL_H3_REASONING_EFFORT)],
)
async def test_local_h3_reasoning_policy_is_reapplied_after_extra_body(
    request_reasoning: str | None,
    expected_reasoning: str,
) -> None:
    transport = _SequenceTransport([_valid_body()])
    provider = LocalOpenAIProvider(transport=transport, extra_body={"reasoning_effort": "low"})

    await provider.generate(_request(reasoning_effort=request_reasoning), _assets())

    assert transport.payloads[0]["reasoning_effort"] == expected_reasoning
    assert "max_tokens" not in transport.payloads[0]


def test_local_h3_character_swap_fixed_mapping_fits_bounded_completion() -> None:
    mapping = character_swap_content_mapping()
    assert validate_character_swap_content(mapping) == []

    encoded = json.dumps(
        mapping,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    # The mapping is a small server-owned envelope; it must remain comfortably
    # below the provider's normal typed-response budget without depending on a
    # Character Swap-specific transport max_tokens override.
    assert len(encoded) < 16_000


def test_local_h3_character_swap_fixed_mapping_rejects_new_person_language() -> None:
    mapping = character_swap_content_mapping()
    mapping["detailed_description"] += " Add a fourth person beside the existing target."

    errors = validate_character_swap_content(mapping)
    assert errors == [
        {
            "code": "character_swap_source_ownership",
            "field": "content",
            "message": "Character Swap content must use the server-owned source/identity contract",
        }
    ]


@pytest.mark.asyncio
async def test_local_h3_invalid_typed_response_retries_once_on_same_runtime_lease() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_invalid_typed_body(), _valid_body()])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)

    output = await provider.generate(_request(), _assets())

    assert output.structured_content and output.structured_content["kind"] == "h3_base"
    assert transport.calls == 2
    assert transport.payloads[0] == transport.payloads[1]
    assert runtime.starts == 1
    assert runtime.releases == 1


def test_h3_semantic_repair_directive_is_bounded_and_code_selected() -> None:
    failure = _H3SemanticResponseError(
        [
            {"code": "section_order", "field": "section_order", "message": "candidate-marker-987"},
            {"code": "section_order", "field": "section_order", "message": "duplicate"},
            {"code": "label", "field": "subject_definitions[0].label", "message": "candidate-marker-987"},
            {"code": "speaker_id", "field": "detailed_description", "message": "candidate-marker-987"},
            {"code": "reference_prefix", "field": "summary", "message": "candidate-marker-987"},
            {"code": "style_intro", "field": "detailed_description", "message": "candidate-marker-987"},
            {"code": "shot_missing", "field": "detailed_description", "message": "candidate-marker-987"},
            {"code": "ignored", "field": "provider output with spaces", "message": "candidate-marker-987"},
        ]
    )
    request = _request(
        purpose="h3_reference",
        request_text="Use <Video 1> as the source and <Picture 1> as the replacement reference.",
    )

    directive = _h3_semantic_repair_directive(request, failure)

    assert failure.codes == ("section_order", "label", "speaker_id", "reference_prefix", "style_intro", "shot_missing", "ignored")
    assert len(failure.violations) == 7
    assert "candidate-marker-987" not in str(failure)
    assert "provider output" not in str(failure)
    assert "subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music" in directive
    assert "<Video 1>" in directive and "<Picture 1>" in directive
    assert "[reference generation]" in directive
    assert "visual style introduction before the first [Shot 1] marker" in directive
    assert "[Shot 1]" in directive and "explicit camera motion" in directive
    assert "(S1) only when dialogue exists" in directive
    assert "candidate-marker-987" not in directive

    combo_request = _request(
        purpose="h3_reference",
        request_text="[video editing + audio reuse] Edit the supplied source while preserving its audio.",
    )
    combo_directive = _h3_semantic_repair_directive(combo_request, _H3SemanticResponseError([
        {"code": "reference_prefix", "field": "summary", "message": "ignored"},
    ]))
    assert "[video editing + audio reuse]" in combo_directive
    assert "[reference generation]" not in combo_directive

    # Character Swap is compiled server-side before the provider boundary;
    # generic semantic repair must not infer or inject its operation contract
    # from natural-language text.


@pytest.mark.asyncio
async def test_local_h3_semantic_repair_uses_fresh_directive_and_same_runtime_lease() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_invalid_semantic_reference_body(), _valid_body("h3_reference")])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)
    assets = _assets("h3_reference")
    original_system = assets.system_instruction
    request = _request(
        purpose="h3_reference",
        request_text="Use <Video 1> as the source and <Picture 1> as the replacement reference.",
    )

    output = await provider.generate(request, assets)

    assert output.structured_content and output.structured_content["kind"] == "h3_reference"
    assert transport.calls == 2
    assert runtime.starts == 1
    assert runtime.releases == 1
    assert assets.system_instruction == original_system
    repair_system = transport.payloads[1]["messages"][0]["content"]
    assert "Server-owned H3 semantic repair" in repair_system
    assert "subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music" in repair_system
    assert "<Video 1>" in repair_system and "<Picture 1>" in repair_system
    assert "[reference generation]" in repair_system
    assert "visual style introduction before the first [Shot 1] marker" in repair_system
    assert "[Shot 1]" in repair_system and "explicit camera motion" in repair_system
    assert "(S1) only when dialogue exists" in repair_system
    assert "candidate-marker-987" not in json.dumps(transport.payloads[1])
    # The request and sampling policy stay identical; only the fresh,
    # request-scoped system instruction changes for the one repair pass.
    assert transport.payloads[0]["messages"][-1] == transport.payloads[1]["messages"][-1]
    assert transport.payloads[0]["temperature"] == transport.payloads[1]["temperature"] == LOCAL_H3_TEMPERATURE


@pytest.mark.asyncio
async def test_local_h3_semantic_repair_fixes_retention_marker_and_camera_motion() -> None:
    transport = _SequenceTransport([_invalid_retention_camera_reference_body(), _valid_body("h3_reference")])
    provider = LocalOpenAIProvider(transport=transport)

    output = await provider.generate(_request(purpose="h3_reference"), _assets("h3_reference"))

    assert output.structured_content and output.structured_content["kind"] == "h3_reference"
    repaired_content = json.loads(_valid_body("h3_reference")["choices"][0]["message"]["content"])
    assert validate_h3_content(repaired_content) == []
    assert transport.calls == 2
    repair_system = transport.payloads[1]["messages"][0]["content"]
    assert "one separate line per subject label" in repair_system
    assert "<Label>: <marker> - <reason>" in repair_system
    assert "fully_preserved, partially_preserved, attribute_transfer, weak_reference" in repair_system
    assert "fully_copy, partially_copy, reference, weak_reference" in repair_system
    assert "never use prose-only retention" in repair_system
    assert "[Shot 1] The camera tracks ..." in repair_system
    assert "allowed motion verb" in repair_system
    assert "do not use vague camera movement" in repair_system


@pytest.mark.asyncio
async def test_local_h3_repair_uses_remaining_request_timeout_budget() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_invalid_semantic_reference_body(), _valid_body("h3_reference")])
    transport.delay_seconds = 0.1
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)
    request = _request(purpose="h3_reference").model_copy(update={"timeout_ms": 350})

    await provider.generate(request, _assets("h3_reference"))

    assert transport.calls == 2
    assert transport.timeouts[0] <= request.timeout_ms / 1000
    assert transport.timeouts[1] < transport.timeouts[0]
    assert transport.timeouts[1] <= 0.28


@pytest.mark.asyncio
async def test_local_h3_second_semantic_failure_is_terminal_without_candidate_leak() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_invalid_semantic_reference_body(), _invalid_semantic_reference_body()])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)
    request = _request(
        purpose="h3_reference",
        request_text="Use <Video 1> as the source and <Picture 1> as the replacement reference.",
    )

    with pytest.raises(ProviderUnavailable, match="invalid typed response") as caught:
        await provider.generate(request, _assets("h3_reference"))

    assert transport.calls == 2
    assert runtime.starts == 1
    assert runtime.releases == 1
    assert "candidate-marker-987" not in str(caught.value)
    assert isinstance(caught.value.__cause__, _H3SemanticResponseError)
    assert "candidate-marker-987" not in str(caught.value.__cause__)


@pytest.mark.asyncio
async def test_local_h3_character_swap_direct_provider_candidate_is_gated_without_fallback() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport(
        [_generic_but_invented_character_swap_body(), _generic_but_invented_character_swap_body()]
    )
    provider = LocalOpenAIProvider(
        runtime_manager=runtime,
        transport=transport,
        extra_body={"max_tokens": 65_536},
    )
    request = _request(
        purpose="h3_reference",
        request_text="Replace only the target person in the supplied source clip.",
        h3_character_swap=True,
    )

    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await provider.generate(request, _assets("h3_reference"))

    assert transport.calls == 2
    assert runtime.starts == 1
    assert runtime.releases == 1
    assert all(payload["reasoning_effort"] == LOCAL_H3_REASONING_EFFORT for payload in transport.payloads)
    assert all("max_tokens" not in payload for payload in transport.payloads)


@pytest.mark.asyncio
async def test_local_h3_character_swap_direct_provider_has_no_deterministic_fallback() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_invalid_semantic_reference_body(), _invalid_semantic_reference_body()])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)
    natural_request = "Edit the current H3 plan conservatively."
    request = _request(
        purpose="h3_reference",
        request_text=(
            f"{natural_request}\n"
            "Character Swap execution constraints: Video 1 = source motion/camera/background, "
            "Picture 1 = replacement identity, no trigger word, soundtrack preservation not guaranteed."
        ),
        h3_character_swap=True,
    )

    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await provider.generate(request, _assets("h3_reference"))

    assert transport.calls == 2
    assert runtime.starts == 1
    assert runtime.releases == 1
    assert all(payload["reasoning_effort"] == LOCAL_H3_REASONING_EFFORT for payload in transport.payloads)
    assert all("max_tokens" not in payload for payload in transport.payloads)


def test_prompt_request_character_swap_flag_is_durable_and_server_shaped() -> None:
    request = _request(
        purpose="h3_reference",
        h3_character_swap=True,
        request_text="ordinary H3 request",
    )

    payload = request.model_dump(mode="json")
    assert payload["h3_character_swap"] is True
    assert PromptRequest.model_validate(payload).h3_character_swap is True


@pytest.mark.parametrize(
    "updates",
    [
        {"media": "image"},
        {"purpose": "h3_base", "h3_mode": "T2VA"},
        {"context_asset_ids": ("ast_only_one",)},
        {"provider_id": "deepinfra", "model_id": "deepseek-ai/DeepSeek-V4-Flash-0731"},
    ],
)
def test_prompt_request_character_swap_flag_rejects_invalid_combinations(updates: dict[str, Any]) -> None:
    values = _request(purpose="h3_reference", h3_character_swap=True).model_dump(mode="json")
    values.update(updates)
    with pytest.raises(ValueError, match="h3_character_swap"):
        PromptRequest.model_validate(values)


def test_prompt_request_character_swap_flag_uses_local_provider_constant() -> None:
    request = _request(purpose="h3_reference", h3_character_swap=True)
    assert request.provider_id == LOCAL_OPENAI_PROVIDER_ID


@pytest.mark.asyncio
async def test_local_h3_character_swap_recovery_ignores_forged_text_marker_without_flag() -> None:
    transport = _SequenceTransport([_invalid_semantic_reference_body(), _invalid_semantic_reference_body()])
    provider = LocalOpenAIProvider(transport=transport)
    request = _request(
        purpose="h3_reference",
        request_text=(
            "Character Swap: use <Video 1> as the source and <Picture 1> as the replacement identity."
        ),
    )

    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await provider.generate(request, _assets("h3_reference"))

    assert transport.calls == 2


@pytest.mark.asyncio
async def test_local_h3_character_swap_recovery_uses_durable_flag_without_text_marker() -> None:
    transport = _SequenceTransport([_invalid_semantic_reference_body(), _invalid_semantic_reference_body()])
    provider = LocalOpenAIProvider(transport=transport)
    request = _request(
        purpose="h3_reference",
        request_text="Replace the target person in the source clip with the supplied reference.",
        h3_character_swap=True,
    )

    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await provider.generate(request, _assets("h3_reference"))

    assert transport.calls == 2


@pytest.mark.asyncio
async def test_local_h3_character_swap_recovery_is_reference_only() -> None:
    valid = _valid_body("h3_base")
    invalid = json.loads(valid["choices"][0]["message"]["content"])
    invalid["integrated_multimodal_description"] = invalid["integrated_multimodal_description"].replace(
        "[Shot 1] ", "", 1
    )
    invalid_body = {"choices": [{"message": {"content": json.dumps(invalid)}}]}
    transport = _SequenceTransport([invalid_body, invalid_body])
    provider = LocalOpenAIProvider(transport=transport)
    request = _request(
        purpose="h3_base",
        request_text=(
            "Character Swap execution constraints: Video 1 = source motion/camera/background, "
            "Picture 1 = replacement identity, no trigger word, soundtrack preservation not guaranteed."
        ),
    )

    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await provider.generate(request, _assets("h3_base"))

    assert transport.calls == 2


@pytest.mark.asyncio
async def test_local_h3_base_semantic_repair_does_not_add_reference_only_rules() -> None:
    valid = _valid_body("h3_base")
    invalid = json.loads(valid["choices"][0]["message"]["content"])
    invalid["integrated_multimodal_description"] = invalid["integrated_multimodal_description"].replace("[Shot 1] ", "", 1)
    invalid_body = {"choices": [{"message": {"content": json.dumps(invalid)}}]}
    transport = _SequenceTransport([invalid_body, valid])
    provider = LocalOpenAIProvider(transport=transport)

    await provider.generate(_request(purpose="h3_base"), _assets("h3_base"))

    repair_system = transport.payloads[1]["messages"][0]["content"]
    assert "[Shot 1]" in repair_system and "explicit camera motion" in repair_system
    assert "subject_definitions, summary, retention_analysis, detailed_description, overall_soundscape, non_diegetic_music" not in repair_system
    assert "[reference generation]" not in repair_system


@pytest.mark.asyncio
async def test_local_h3_second_invalid_typed_response_is_terminal_and_releases_once() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_invalid_typed_body(), _invalid_typed_body()])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)

    with pytest.raises(ProviderUnavailable, match="invalid typed response"):
        await provider.generate(_request(), _assets())

    assert transport.calls == 2
    assert runtime.starts == 1
    assert runtime.releases == 1


def _truncated_body() -> dict[str, Any]:
    valid = json.loads(_valid_body()["choices"][0]["message"]["content"])
    return {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": json.dumps(valid)},
            }
        ]
    }


@pytest.mark.asyncio
async def test_local_h3_truncated_response_is_terminal_without_retry() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_truncated_body(), _valid_body()])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)

    with pytest.raises(ProviderUnavailable, match="truncated"):
        await provider.generate(_request(), _assets())

    assert transport.calls == 1
    assert runtime.starts == 1
    assert runtime.releases == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "message"),
    [
        (TimeoutError(), "timed out"),
        (RuntimeError("transport down"), "provider is unavailable"),
        ((503, {"error": "busy"}), "provider rejected"),
        (b"x" * 128, "response exceeded"),
    ],
)
async def test_local_h3_does_not_retry_non_typed_provider_errors(response: Any, message: str) -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([response, _valid_body()])
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport, max_output_bytes=64)

    with pytest.raises(ProviderUnavailable, match=message):
        await provider.generate(_request(), _assets())

    assert transport.calls == 1
    assert runtime.starts == 1
    assert runtime.releases == 1


@pytest.mark.asyncio
async def test_local_h3_honors_cancellation_before_the_single_retry() -> None:
    runtime = _Runtime()
    transport = _SequenceTransport([_invalid_typed_body(), _valid_body()], cancel_on_call=1)
    provider = LocalOpenAIProvider(runtime_manager=runtime, transport=transport)
    cancel = asyncio.Event()

    with pytest.raises(asyncio.CancelledError):
        await provider.generate(_request(), _assets(), cancel)

    assert transport.calls == 1
    assert runtime.starts == 1
    assert runtime.releases == 1


@pytest.mark.asyncio
async def test_local_h3_chat_completions_injected_transport_has_only_one_provider_retry() -> None:
    transport = _ChatSequenceTransport(
        [
            SimpleNamespace(body=_invalid_typed_body(), content=""),
            SimpleNamespace(body=_valid_body(), content=""),
        ]
    )
    provider = LocalOpenAIProvider(transport=transport)

    await provider.generate(_request(), _assets())

    assert transport.calls == 2
    assert all(extra["temperature"] == LOCAL_H3_TEMPERATURE for extra in transport.extra_bodies)
    assert all(extra["top_p"] == LOCAL_H3_TOP_P for extra in transport.extra_bodies)
    assert all(extra["top_k"] == LOCAL_H3_TOP_K for extra in transport.extra_bodies)
    assert all(extra["reasoning_effort"] == LOCAL_H3_REASONING_EFFORT for extra in transport.extra_bodies)
    assert all("max_tokens" not in extra for extra in transport.extra_bodies)


@pytest.mark.asyncio
async def test_local_h3_production_client_classifies_real_invalid_response_without_raw_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import packages.openai_compatible as openai_transport

    original_client = openai_transport.OpenAICompatibleClient
    responses: list[dict[str, Any]] = [
        {
            "raw_provider_marker": "RAW_PROVIDER_MARKER",
            "choices": [{"message": {"content": 123}}],
        },
        _valid_body("h3_base"),
    ]
    transport_errors: list[BaseException] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses.pop(0), request=request)

    class _Client:
        instances: ClassVar[list[_Client]] = []

        def __init__(self, config: Any) -> None:
            self.config = config
            self.client = original_client(config, transport=httpx.MockTransport(handler))
            self.instances.append(self)

        async def chat_completions(self, **kwargs: Any) -> Any:
            try:
                return await self.client.chat_completions(**kwargs)
            except Exception as exc:
                transport_errors.append(exc)
                raise

    monkeypatch.setattr(openai_transport, "OpenAICompatibleClient", _Client)
    provider = LocalOpenAIProvider()

    output = await provider.generate(_request(), _assets())

    assert output.structured_content and output.structured_content["kind"] == "h3_base"
    assert len(_Client.instances) == 2
    assert all(instance.config.max_attempts == 1 for instance in _Client.instances)
    assert transport_errors and "RAW_PROVIDER_MARKER" not in str(transport_errors[0])


@pytest.mark.asyncio
async def test_local_h3_production_client_classifies_real_truncation_as_terminal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import packages.openai_compatible as openai_transport

    original_client = openai_transport.OpenAICompatibleClient
    responses: list[dict[str, Any]] = [_truncated_body(), _valid_body("h3_base")]

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=responses.pop(0), request=request)

    class _Client:
        instances: ClassVar[list[_Client]] = []

        def __init__(self, config: Any) -> None:
            self.config = config
            self.client = original_client(config, transport=httpx.MockTransport(handler))
            self.instances.append(self)

        async def chat_completions(self, **kwargs: Any) -> Any:
            return await self.client.chat_completions(**kwargs)

    monkeypatch.setattr(openai_transport, "OpenAICompatibleClient", _Client)
    provider = LocalOpenAIProvider()

    with pytest.raises(ProviderUnavailable, match="truncated") as caught:
        await provider.generate(_request(), _assets())

    assert len(_Client.instances) == 1
    assert "RAW_PROVIDER_MARKER" not in str(caught.value)


@pytest.mark.asyncio
async def test_local_h3_production_client_pins_single_transport_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    import packages.openai_compatible as openai_transport

    class _Client:
        instances: ClassVar[list[_Client]] = []
        responses: ClassVar[list[dict[str, Any]]] = [_invalid_typed_body(), _valid_body()]

        def __init__(self, config: Any) -> None:
            self.config = config
            self.calls: list[dict[str, Any]] = []
            self.instances.append(self)

        async def chat_completions(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            return SimpleNamespace(body=self.responses.pop(0), content="")

    monkeypatch.setattr(openai_transport, "OpenAICompatibleClient", _Client)
    provider = LocalOpenAIProvider()

    await provider.generate(_request(), _assets())

    assert len(_Client.instances) == 2
    assert all(instance.config.max_attempts == 1 for instance in _Client.instances)
    assert sum(len(instance.calls) for instance in _Client.instances) == 2
    assert all(
        call["extra_body"]["reasoning_effort"] == LOCAL_H3_REASONING_EFFORT
        and "max_tokens" not in call["extra_body"]
        for instance in _Client.instances
        for call in instance.calls
    )
