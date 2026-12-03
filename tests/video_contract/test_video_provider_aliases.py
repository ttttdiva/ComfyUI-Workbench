from __future__ import annotations

import pytest

from generation_studio.llm import (
    DEEPINFRA_MODEL_ID,
    DEEPINFRA_PROVIDER_ID,
    FAKE_MODEL_ID,
    FAKE_PROVIDER_ID,
    LOCAL_OPENAI_MODEL_ID,
    LOCAL_OPENAI_PROVIDER_ID,
    ProviderRegistry,
)
from generation_studio.video import VideoPromptGenerator, VideoWorkflowUnavailable


@pytest.mark.parametrize(
    ("public_provider", "public_model"),
    (
        (
            "llp_local_openai",
            "lmd_qwen3_8_27b",
        ),
    ),
)
def test_video_prompt_generator_resolves_local_video_default_alias(
    public_provider: str,
    public_model: str,
) -> None:
    assert VideoPromptGenerator._internal_provider_model(public_provider, public_model) == (
        LOCAL_OPENAI_PROVIDER_ID,
        LOCAL_OPENAI_MODEL_ID,
    )


def test_video_prompt_generator_defaults_to_local_qwen() -> None:
    generator = VideoPromptGenerator(object())
    assert (generator.default_provider_id, generator.default_model_id) == (
        "llp_local_openai",
        "lmd_qwen3_8_27b",
    )


def test_video_prompt_generator_resolves_deepinfra_video_prompt_alias() -> None:
    assert VideoPromptGenerator._internal_provider_model(
        "llp_deepinfra_cloud",
        "lmd_deepseek_v4_flash_0731",
    ) == (
        DEEPINFRA_PROVIDER_ID,
        DEEPINFRA_MODEL_ID,
    )


def test_video_prompt_generator_keeps_fake_alias_compatibility() -> None:
    assert VideoPromptGenerator._internal_provider_model("llp_fake_local", "lmd_fake_local", catalog=ProviderRegistry(include_fake=True).capabilities()) == (
        FAKE_PROVIDER_ID,
        FAKE_MODEL_ID,
    )
