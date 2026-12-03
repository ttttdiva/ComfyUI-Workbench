from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from generation_studio.llm import (
    FakeLLMProvider,
    MangaGenerationManifest,
    OpenAICompatibleProvider,
    PromptAssetLoader,
    PromptOutput,
    PromptRequest,
    _fake_manga_manifest,
)


def _request(key: str = "manga-contract-01") -> PromptRequest:
    return PromptRequest(
        media="image",
        purpose="manga_plan",
        request="港町の朝、少女が灯台の秘密を見つける一ページ漫画。",
        provider_id="fake",
        model_id="fake-v1",
        idempotency_key=key,
    )


def test_manga_assets_are_versioned_and_top_level_is_closed() -> None:
    assets = PromptAssetLoader().load("image", purpose="manga_plan")
    schema = assets.output_format
    assert assets.purpose == "manga_plan"
    assert set(schema["properties"]) == {
        "kind", "schema_version", "title", "brief", "style", "reading_direction",
        "story_bible", "characters", "pages", "generation",
    }
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert "NovelAI Diffusion V5" in assets.system_instruction
    assert "fully paneled" in assets.system_instruction
    assert "provider payload" in assets.system_instruction
    assert "model identifier" in assets.system_instruction
    examples = [row for row in assets.few_shot_examples if row.get("role") == "assistant"]
    assert examples
    assert json.loads(examples[0]["content"])["kind"] == "manga_generation_manifest"


def test_manga_plan_is_independent_from_generic_image_purpose() -> None:
    request = _request()
    assert request.purpose == "manga_plan"
    with pytest.raises(ValidationError):
        PromptRequest(
            media="video",
            purpose="manga_plan",
            request="not a video plan",
            provider_id="fake",
            model_id="fake-v1",
            idempotency_key="manga-contract-02",
        )


def test_manga_manifest_rejects_provider_extras_and_model_guess() -> None:
    manifest = _fake_manga_manifest("safe brief")
    assert manifest.kind == "manga_generation_manifest"
    assert manifest.schema_version == 1
    assert manifest.generation.model.api_model_id is None
    with pytest.raises(ValidationError):
        MangaGenerationManifest.model_validate(
            {**manifest.model_dump(mode="json"), "provider_payload": {"model": "guess"}},
            strict=True,
        )
    with pytest.raises(ValidationError):
        PromptOutput(
            positive="summary",
            structured_content={**manifest.model_dump(mode="json"), "unexpected": True},
        )


def test_manga_prompt_output_rejects_three_character_mvp_manifest() -> None:
    manifest = _fake_manga_manifest("safe brief").model_dump(mode="json")
    manifest["characters"].extend(
        [
            {**manifest["characters"][0], "id": "char_b", "name": "Extra B"},
            {**manifest["characters"][0], "id": "char_c", "name": "Extra C"},
        ]
    )
    with pytest.raises(ValidationError):
        PromptOutput(positive="summary", structured_content=manifest)


@pytest.mark.asyncio
async def test_fake_manga_provider_returns_typed_structured_content() -> None:
    assets = PromptAssetLoader().load("image", purpose="manga_plan")
    output = await FakeLLMProvider().generate(_request(), assets)
    assert output.structured_content is not None
    manifest = MangaGenerationManifest.model_validate(output.structured_content)
    assert manifest.kind == "manga_generation_manifest"
    assert manifest.pages[0].panels[0].geometry.w > 0
    assert manifest.pages[0].panels[1].text_blocks[0].text == "見つけた！"
    assert manifest.generation.model.api_model_id is None
    assert output.positive.startswith("Untitled manga plan:")


class _Transport:
    def __init__(self, body: Any) -> None:
        self.body = body
        self.payloads: list[dict[str, Any]] = []

    async def post_json(self, _url: str, payload: dict[str, Any], **_: Any) -> tuple[int, Any]:
        self.payloads.append(payload)
        return 200, {"choices": [{"message": {"content": json.dumps(self.body, ensure_ascii=False)}}]}


@pytest.mark.asyncio
async def test_openai_manga_payload_uses_closed_schema_and_typed_output() -> None:
    manifest = _fake_manga_manifest("safe brief").model_dump(mode="json")
    transport = _Transport(manifest)
    provider = OpenAICompatibleProvider(
        capability=FakeLLMProvider.capability,
        endpoint="http://127.0.0.1:8123/v1",
        transport=transport,
    )
    request = _request()
    # The provider can be exercised directly with the fake capability; this
    # tests transport/schema behavior without selecting a remote model.
    output = await provider.generate(request, PromptAssetLoader().load("image", purpose="manga_plan"))
    assert output.structured_content is not None
    assert output.structured_content["kind"] == "manga_generation_manifest"
    payload = transport.payloads[0]
    schema = payload["response_format"]["json_schema"]
    assert schema["name"] == "studio_manga_plan"
    assert schema["strict"] is True
    assert set(schema["schema"]["required"]) == set(schema["schema"]["properties"])
    assert schema["schema"]["additionalProperties"] is False
    contract = payload["messages"][0]["content"]
    assert "top-level keys exactly {kind, schema_version, title, brief, style" in contract
    assert "provider payload" in contract
    assert "model id" in contract
