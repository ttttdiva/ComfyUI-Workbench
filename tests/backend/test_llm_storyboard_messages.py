from __future__ import annotations

import json

from generation_studio.llm import OpenAICompatibleProvider, PromptAssetLoader, PromptCompiler, PromptRequest
from generation_studio.storyboard_prompt_contract import STORYBOARD_STAGE_REQUEST_MARKER


def _compile(request_text: str):
    request = PromptRequest(
        media="image",
        purpose="image_prompt",
        request=request_text,
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key="storyboard-messages-01",
    )
    assets = PromptAssetLoader().load("image", purpose="image_prompt")
    return PromptCompiler.compile(request, assets)


def test_storyboard_plan_request_omits_image_few_shot_and_names_json_positive() -> None:
    compiled = _compile(
        "Create a whole Storyboard plan as a JSON object. Put the complete serialized "
        "Storyboard JSON object in the Prompt Assistant output's positive string."
    )
    messages = OpenAICompatibleProvider._messages(compiled)
    assert [row["role"] for row in messages] == ["system", "user"]
    combined = "\n".join(str(row["content"]) for row in messages)
    assert "not an image-tag prompt" in combined
    assert "Do not leave scenes empty" in combined
    assert "Do not emit Markdown fences" in combined
    assert "top-level keys exactly {positive, negative, notes, suggestions}" in combined


def test_ordinary_image_request_keeps_assistant_few_shot() -> None:
    compiled = _compile("editorial portrait of a traveler in a cedar forest")
    messages = OpenAICompatibleProvider._messages(compiled)
    assistants = [row for row in messages if row["role"] == "assistant"]
    assert assistants
    payload = json.loads(assistants[0]["content"])
    assert "soft key light" in payload["positive"]
    assert "not an image-tag prompt" not in "\n".join(str(row["content"]) for row in messages)


def test_storyboard_stage_request_skips_plan_contract_and_few_shot() -> None:
    # Stage A(シナリオ)/Stage B(場面選定)は Storyboard計画の契約（scenes必須）を受けない。
    compiled = _compile(f"{STORYBOARD_STAGE_REQUEST_MARKER} (scenario). Stage A: write the scenario JSON.")
    messages = OpenAICompatibleProvider._messages(compiled)
    assert [row["role"] for row in messages] == ["system", "user"]
    combined = "\n".join(str(row["content"]) for row in messages)
    assert "Do not leave scenes empty" not in combined
    assert "Storyboard JSON object itself" not in combined
    assert "requested stage JSON object itself" in combined
    assert "not an image-tag prompt" in combined
