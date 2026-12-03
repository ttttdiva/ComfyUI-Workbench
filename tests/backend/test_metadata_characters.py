from __future__ import annotations

import json
from io import BytesIO

from PIL import Image, PngImagePlugin

from generation_studio.image_tools import inspect_image_metadata


def _png(comment: dict) -> bytes:
    info = PngImagePlugin.PngInfo()
    info.add_text("Comment", json.dumps(comment))
    out = BytesIO()
    Image.new("RGB", (8, 8)).save(out, format="PNG", pnginfo=info)
    return out.getvalue()


def test_novelai_v4_character_captions_are_allowlisted_with_positions() -> None:
    metadata = inspect_image_metadata(_png({
        "prompt": "2girls",
        "uc": "lowres",
        "v4_prompt": {"caption": {"char_captions": [
            {"char_caption": "girl, red hair", "centers": [{"x": 0.3, "y": 0.5}]},
            {"char_caption": "girl, blue hair", "centers": [{"x": 7, "y": 0.5}]},
        ]}},
        "v4_negative_prompt": {"caption": {"char_captions": [{"char_caption": "bad hands"}]}},
        "secret_path": "C:/Users/me/key.txt",
    }))
    assert metadata["characters"] == [
        {"prompt": "girl, red hair", "negative_prompt": "bad hands", "position": {"x": 0.3, "y": 0.5}},
        {"prompt": "girl, blue hair"},
    ]
    assert metadata["character_prompts"] == ["girl, red hair", "girl, blue hair"]
    assert "secret_path" not in metadata
