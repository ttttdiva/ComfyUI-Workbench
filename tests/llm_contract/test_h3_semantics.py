from __future__ import annotations

import pytest
from jsonschema import Draft202012Validator

from packages.contracts.validate import validate_h3_prompt_semantics
from tests.llm_contract.test_llm_e2e import schema


@pytest.mark.parametrize("mode,alignment", [
    ("T2VA", None),
    ("I2VA", "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."),
    ("FL2VA", "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video."),
    ("L2VA", "How the reference pictures align with the target video — <Picture 1> (from [Shot 2]) aligns with the 8.00-second mark of the target video."),
])
def test_e2e_llm_09_h3_base_four_modes_three_core_fields(mode: str, alignment: str | None) -> None:
    value = {
        "kind": "h3_base", "mode": mode,
        "integrated_multimodal_description": (
            "[Shot 1] Live-action, cinematic, the subject (S1) speaks while the camera pushes in at slow speed: "
            "<d>[English] Hello.</d>"
            if mode == "T2VA" else
            "[Shot 1] <Picture 1> Live-action, cinematic, the subject (S1) speaks while the camera pushes in at slow speed: <d>[English] Hello.</d>."
            if mode == "I2VA" else
            "[Shot 1] <Picture 1> Live-action, cinematic, the subject (S1) speaks while the camera pushes in at slow speed: <d>[English] Hello.</d>. [Shot 2] At 00:02.000 The camera cuts to <Picture 2> as the final view."
            if mode == "FL2VA" else
            "[Shot 1] Live-action, cinematic, the subject (S1) speaks while the camera pushes in at slow speed: <d>[English] Hello.</d>. [Shot 2] At 00:02.000 The camera cuts to <Picture 1> as the final view."
        ),
        "overall_soundscape": "The voice is clear; room ambience remains natural.",
        "non_diegetic_music": "A subtle orchestral theme supports the scene.",
    }
    if alignment is not None:
        value["alignment_instruction"] = alignment
    assert not list(Draft202012Validator(schema("h3-prompt.schema.json")).iter_errors(value))
    assert validate_h3_prompt_semantics(value) == []


def test_e2e_llm_09_h3_reference_six_sections_and_markers() -> None:
    value = {
        "kind": "h3_reference",
        "subject_definitions": [
            {"label": "<Subject 1>", "description": "A person in a blue coat."},
            {"label": "<Audio 1>", "description": "A quiet piano phrase."},
        ],
        "summary": "[reference generation] A concise English scene summary.",
        "retention_analysis": "<Subject 1>: fully_preserved. <Audio 1>: fully_copy.",
        "detailed_description": "The target video uses natural cinematic realism. [Shot 1] <Subject 1> (S1) walks forward while the camera pushes in and says <d>[English] Hello.</d>.",
        "overall_soundscape": "<Audio 1> remains clear with natural room tone.",
        "non_diegetic_music": "<Audio 1> is referenced as the non-diegetic score.",
    }
    assert not list(Draft202012Validator(schema("h3-prompt.schema.json")).iter_errors(value))
    assert validate_h3_prompt_semantics(value) == []


def test_h3_semantic_validator_is_separate_from_shape_and_rejects_rule_drift() -> None:
    invalid = {
        "kind": "h3_base", "mode": "T2VA", "alignment_instruction": "Align the first frame.",
        "integrated_multimodal_description": "Japanese text only", "overall_soundscape": "sound", "non_diegetic_music": "music",
    }
    assert not list(Draft202012Validator(schema("h3-prompt.schema.json")).iter_errors(invalid))
    errors = validate_h3_prompt_semantics(invalid)
    assert any("T2VA" in error for error in errors)

    non_english = dict(invalid)
    non_english.pop("alignment_instruction")
    non_english["integrated_multimodal_description"] = "日本語の説明"
    assert any("English" in error for error in validate_h3_prompt_semantics(non_english))
