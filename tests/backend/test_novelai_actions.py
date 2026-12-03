from __future__ import annotations

import base64
import json

import httpx
import pytest
from generation_studio.image_provider import ImageGenerationProviderRequest
from generation_studio.image_semantics import (
    ImageCharacterPrompt,
    ImageGenerationSemantics,
    ImageStructuredCapabilities,
    validate_image_semantics_for_capabilities,
)
from generation_studio.novelai_image_provider import NovelAIImageConfig, NovelAIImageProvider

PNG_FIXTURE = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


@pytest.mark.asyncio
async def test_novelai_action_tags_append_to_each_character_caption_in_order() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            201,
            headers={"content-type": "application/json"},
            json={"images": [{"image": base64.b64encode(PNG_FIXTURE).decode("ascii")}]},
        )

    provider = NovelAIImageProvider(
        NovelAIImageConfig(api_model_id="nai-diffusion-4-5-full"),
        lambda: "pst-test-token-123456",
        transport=httpx.MockTransport(handler),
    )
    semantics = ImageGenerationSemantics(
        characters=(
            ImageCharacterPrompt(
                prompt="girl, red hair",
                negative_prompt="blue hair",
                action_tags=("source#smiling", "target#pointing at another"),
            ),
            ImageCharacterPrompt(prompt="boy", action_tags=("mutual#standing",)),
        )
    )

    await provider.generate(
        ImageGenerationProviderRequest(
            prompt="two characters",
            negative_prompt="blurry",
            image_semantics=semantics,
        )
    )

    body = seen["body"]
    assert isinstance(body, dict)
    parameters = body["parameters"]
    assert isinstance(parameters, dict)
    assert parameters["v4_prompt"]["caption"]["base_caption"] == "two characters"
    assert parameters["v4_prompt"]["caption"]["char_captions"] == [
        {
            "char_caption": "girl, red hair, source#smiling, target#pointing at another",
            "centers": [{"x": 1 / 3, "y": 0.5}],
        },
        {"char_caption": "boy, mutual#standing", "centers": [{"x": 2 / 3, "y": 0.5}]},
    ]
    assert parameters["v4_negative_prompt"]["caption"]["base_caption"] == "blurry"
    assert parameters["v4_negative_prompt"]["caption"]["char_captions"] == [
        {"char_caption": "blue hair", "centers": [{"x": 1 / 3, "y": 0.5}]},
        {"char_caption": "", "centers": [{"x": 2 / 3, "y": 0.5}]},
    ]


def test_action_tags_are_typed_raw_strings_and_old_saved_rows_stay_compatible() -> None:
    restored = ImageGenerationSemantics.model_validate({"characters": [{"prompt": "girl"}]})
    assert restored.characters[0].action_tags == ()
    assert "action_tags" not in restored.model_dump(mode="json")["characters"][0]

    raw = ImageCharacterPrompt(prompt="girl", action_tags=["source#smiling with spaces"])
    assert raw.action_tags == ("source#smiling with spaces",)

    with pytest.raises(ValueError, match="source#"):
        ImageCharacterPrompt(prompt="girl", action_tags=["hug"])
    with pytest.raises(ValueError, match="single line"):
        ImageCharacterPrompt(prompt="girl", action_tags=["source#smiling\n"])
    with pytest.raises((TypeError, ValueError), match="array of strings"):
        ImageCharacterPrompt(prompt="girl", action_tags="source#smiling")  # type: ignore[arg-type]


def test_action_tags_are_rejected_without_the_explicit_capability() -> None:
    semantics = ImageGenerationSemantics(
        characters=(ImageCharacterPrompt(prompt="girl", action_tags=("source#smiling",)),)
    )
    local_caps = ImageStructuredCapabilities(
        multi_character=True,
        max_character_prompts=3,
        character_positioning=True,
        per_character_negative_prompt=True,
    )

    with pytest.raises(ValueError, match="does not support NovelAI action tags"):
        validate_image_semantics_for_capabilities(semantics, local_caps)

    validate_image_semantics_for_capabilities(
        semantics,
        local_caps.model_copy(update={"character_action_tags": True}),
    )
