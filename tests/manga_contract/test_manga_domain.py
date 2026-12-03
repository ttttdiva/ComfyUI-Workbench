from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from PIL import Image

from generation_studio.manga import (
    MANGA_COMPILER_VERSION,
    CompiledNovelAIPanelPrompt,
    CompiledNovelAIPrompt,
    MangaGenerationManifest,
    compile_novelai_manga_panel_prompts,
    compile_novelai_manga_prompt,
    validate_manga_manifest,
)
from generation_studio.manga_compositor import (
    MangaCompositionError,
    compose_manga_panels,
)

ROOT = Path(__file__).resolve().parents[2]


def _manifest() -> dict:
    return {
        "kind": "manga_generation_manifest",
        "schema_version": 1,
        "title": "A rainy meeting",
        "brief": "Two friends meet at a station and decide to travel together.",
        "style": "clean monochrome manga ink with expressive faces",
        "reading_direction": "rtl",
        "story_bible": {
            "premise": "Two friends meet after a long separation.",
            "setting": "A quiet rural station in the rain.",
            "tone": "warm and hopeful",
        },
        "characters": [
            {
                "id": "aoi",
                "name": "Aoi",
                "appearance": "short dark hair and bright eyes",
                "wardrobe": "blue raincoat",
                "accessories": "red scarf",
                "novelai_prompt": {
                    "natural_language": "young traveler, kind expression",
                    "tags": ["1girl", "short hair"],
                },
            },
            {
                "id": "ren",
                "name": "Ren",
                "appearance": "tall with silver hair",
                "wardrobe": "black school uniform",
                "accessories": "none",
                "novelai_prompt": {
                    "natural_language": "young traveler, gentle smile",
                    "tags": ["1boy", "silver hair"],
                },
            },
        ],
        "pages": [
            {
                "page_number": 1,
                "layout": "four equal panels, gutters between panels",
                "panels": [
                    {
                        "id": "p1",
                        "reading_order": 1,
                        "geometry": {"x": 0, "y": 0, "w": 0.5, "h": 0.5},
                        "purpose": "establish the station",
                        "shot": "wide shot",
                        "camera": "static eye-level view",
                        "background": {
                            "location": "rural station",
                            "description": "rainy platform",
                            "continuity_ref": None,
                        },
                        "characters": [
                            {
                                "character_id": "aoi",
                                "position": {"rect": {"x": 0.1, "y": 0.1, "w": 0.2, "h": 0.3}},
                                "expression": "patient",
                                "pose": "standing",
                                "action": "waits under an umbrella",
                                "gaze": "toward the tracks",
                                "interaction_target": None,
                            }
                        ],
                        "text_blocks": [],
                        "sound_effects": ["rain"],
                    },
                    {
                        "id": "p2",
                        "reading_order": 2,
                        "geometry": {"x": 0.5, "y": 0, "w": 0.5, "h": 0.5},
                        "purpose": "introduce Ren",
                        "shot": "medium shot",
                        "camera": "slow pan right",
                        "background": {
                            "location": "rural station",
                            "description": "rainy platform",
                            "continuity_ref": "p1",
                        },
                        "characters": [
                            {
                                "character_id": "ren",
                                "position": {"rect": {"x": 0.65, "y": 0.1, "w": 0.2, "h": 0.3}},
                                "expression": "surprised",
                                "pose": "walking",
                                "action": "arrives with a suitcase",
                                "gaze": "toward Aoi",
                                "interaction_target": "aoi",
                            }
                        ],
                        "text_blocks": [
                            {
                                "id": "txt1",
                                "type": "dialogue",
                                "speaker": "ren",
                                "text": "Aoi? Is that you?",
                                "position": {"x": 0.55, "y": 0.1, "w": 0.35, "h": 0.1},
                                "style": "rounded speech bubble",
                            }
                        ],
                        "sound_effects": [],
                    },
                    {
                        "id": "p3",
                        "reading_order": 3,
                        "geometry": {"x": 0, "y": 0.5, "w": 0.5, "h": 0.5},
                        "purpose": "show their reunion",
                        "shot": "close two-shot",
                        "camera": "gentle push in",
                        "background": {
                            "location": "rural station",
                            "description": "soft rain behind them",
                            "continuity_ref": "p2",
                        },
                        "characters": [
                            {
                                "character_id": "aoi",
                                "position": {"rect": {"x": 0.05, "y": 0.6, "w": 0.2, "h": 0.3}},
                                "expression": "happy",
                                "pose": "turning",
                                "action": "recognizes Ren",
                                "gaze": "toward Ren",
                                "interaction_target": "ren",
                            },
                            {
                                "character_id": "ren",
                                "position": {"rect": {"x": 0.28, "y": 0.6, "w": 0.2, "h": 0.3}},
                                "expression": "relieved",
                                "pose": "standing",
                                "action": "waves",
                                "gaze": "toward Aoi",
                                "interaction_target": "aoi",
                            },
                        ],
                        "text_blocks": [],
                        "sound_effects": [],
                    },
                    {
                        "id": "p4",
                        "reading_order": 4,
                        "geometry": {"x": 0.5, "y": 0.5, "w": 0.5, "h": 0.5},
                        "purpose": "resolve with a shared plan",
                        "shot": "wide ending shot",
                        "camera": "hold on departing train",
                        "background": {
                            "location": "rural station",
                            "description": "train lights in rain",
                            "continuity_ref": "p3",
                        },
                        "characters": [],
                        "text_blocks": [
                            {
                                "id": "txt2",
                                "type": "narration",
                                "speaker": None,
                                "text": "The next train is ours.",
                                "position": {"x": 0.6, "y": 0.65, "w": 0.3, "h": 0.1},
                                "style": "narration box",
                            }
                        ],
                        "sound_effects": ["train whistle"],
                    },
                ],
            }
        ],
        "generation": {
            "model": {"family": "nai-diffusion-v5", "variant": "full", "api_model_id": None},
            "seed_policy": {"mode": "derived", "seed": None},
            "positive_tags": ["manga", "single page"],
            "negative_tags": ["blurry", "watermark"],
            "visual_complexity": "balanced",
            "transparent_background": False,
            "has_alpha": False,
        },
    }


def test_manifest_schema_and_domain_round_trip() -> None:
    value = _manifest()
    schema = json.loads(
        (ROOT / "packages/contracts/json-schema/manga-generation-manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    Draft202012Validator(schema).validate(value)
    manifest = MangaGenerationManifest.model_validate(value)
    assert MangaGenerationManifest.model_validate(value, strict=True) == manifest
    Draft202012Validator(schema).validate(manifest.model_dump(mode="json"))
    assert validate_manga_manifest(manifest) == []


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda v: v["pages"][0]["panels"][1].update(reading_order=1), "duplicate_reading_order"),
        (
            lambda v: v["pages"][0]["panels"][1]["characters"][0].update(character_id="missing"),
            "unknown_character_id",
        ),
        (
            lambda v: v["pages"][0]["panels"][1]["text_blocks"][0].update(speaker="missing"),
            "unknown_speaker_id",
        ),
        (
            lambda v: v["pages"][0]["panels"][1]["text_blocks"][0].update(speaker=None),
            "speaker_required",
        ),
        (
            lambda v: v["pages"][0]["panels"][1].update(
                geometry={"x": 0.4, "y": 0, "w": 0.5, "h": 0.5}
            ),
            "panel_overlap",
        ),
        (
            lambda v: v["characters"].append(
                {**copy.deepcopy(v["characters"][0]), "id": "char_c", "name": "Extra"}
            ),
            "max_characters",
        ),
    ],
)
def test_semantic_validator_rejects_cross_reference_and_layout_errors(mutation, code: str) -> None:
    value = _manifest()
    mutation(value)
    errors = validate_manga_manifest(value)
    assert any(error["code"] == code for error in errors), errors


def test_compiler_is_deterministic_and_does_not_guess_provider_payload() -> None:
    first = compile_novelai_manga_prompt(_manifest())
    second = compile_novelai_manga_prompt(_manifest())
    assert first == second
    assert isinstance(first, CompiledNovelAIPrompt)
    assert first.compiler_version == MANGA_COMPILER_VERSION
    assert first.positioning_api == "pending"
    assert first.provider_payload_status == "pending"
    assert first.provider_payload_pending is True
    assert "api_model_id" not in first.page_positive
    assert "Authorization" not in first.model_dump_json()


def test_mvp_manifest_rejects_future_character_ceiling() -> None:
    value = _manifest()
    value["characters"].append(
        {**copy.deepcopy(value["characters"][0]), "id": "char_c", "name": "Extra"}
    )
    errors = validate_manga_manifest(value)
    assert errors and errors[0]["code"] == "max_characters"


def test_extra_fields_and_path_or_secret_values_are_rejected() -> None:
    value = _manifest()
    value["unknown"] = "not allowed"
    errors = validate_manga_manifest(value)
    assert errors and errors[0]["code"] == "extra_field"
    value = _manifest()
    value["brief"] = "C:\\private\\story.txt"
    errors = validate_manga_manifest(value)
    assert errors


def test_panel_compiler_is_deterministic_and_short() -> None:
    first = compile_novelai_manga_panel_prompts(_manifest())
    second = compile_novelai_manga_panel_prompts(_manifest())
    assert first == second
    assert len(first) == 4
    assert all(isinstance(panel, CompiledNovelAIPanelPrompt) for panel in first)
    assert [panel.reading_order for panel in first] == [1, 2, 3, 4]
    assert all("Single Japanese manga panel" in panel.positive_prompt for panel in first)
    assert first[1].dialogue == ("Aoi? Is that you?",)
    assert "multiple panels" in first[0].negative_prompt
    assert "Authorization" not in first[0].model_dump_json()


def _solid_png(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (8, 8), color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_compositor_guarantees_rtl_2x2_slots_and_rejects_wrong_count() -> None:
    result = compose_manga_panels(
        [_solid_png((255, 0, 0)), _solid_png((0, 255, 0)), _solid_png((0, 0, 255)), _solid_png((255, 255, 0))],
        gutter_px=2,
    )
    with Image.open(io.BytesIO(result)) as page:
        assert page.size == (18, 18)
        # Input reading order is upper-right, upper-left, lower-right,
        # lower-left; physical raster slots must preserve that distinction.
        assert page.getpixel((1, 1)) == (0, 255, 0)
        assert page.getpixel((11, 1)) == (255, 0, 0)
        assert page.getpixel((1, 11)) == (255, 255, 0)
        assert page.getpixel((11, 11)) == (0, 0, 255)
    with pytest.raises(MangaCompositionError, match="exactly four"):
        compose_manga_panels([_solid_png((0, 0, 0))])
