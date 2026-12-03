from __future__ import annotations

import pytest
from generation_studio.image_semantics import ImageCharacterPrompt
from pydantic import ValidationError


def test_character_label_is_optional_and_omitted_when_unset() -> None:
    assert "label" not in ImageCharacterPrompt(prompt="1girl").model_dump()
    assert ImageCharacterPrompt(prompt="1girl", label="  ").label is None
    assert ImageCharacterPrompt(prompt="1girl", label=" Mika ").model_dump()["label"] == "Mika"


def test_character_label_rejects_multiline_and_long_values() -> None:
    with pytest.raises(ValidationError):
        ImageCharacterPrompt(prompt="1girl", label="a\nb")
    with pytest.raises(ValidationError):
        ImageCharacterPrompt(prompt="1girl", label="x" * 81)
