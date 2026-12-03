from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from packages.contracts.validate import validate_h3_exact_output, validate_h3_plan_semantics, validate_h3_prompt_semantics
from generation_studio.h3 import _canonical_h3_content_mapping, validate_h3_content


ROOT = Path(__file__).resolve().parents[2]


def _schema(name: str) -> dict[str, Any]:
    return json.loads((ROOT / "packages/contracts/json-schema" / name).read_text(encoding="utf-8"))


def _schema_errors(name: str, value: Any) -> list[str]:
    documents = [json.loads(path.read_text(encoding="utf-8")) for path in (ROOT / "packages/contracts/json-schema").glob("*.schema.json")]
    registry = Registry().with_resources(
        (document["$id"], Resource.from_contents(document))
        for document in documents
        if isinstance(document.get("$id"), str)
    )
    return [error.message for error in Draft202012Validator(_schema(name), registry=registry).iter_errors(value)]


def test_h3_language_exceptions_are_tagged_and_transitions_are_per_shot() -> None:
    value = _base()
    value["integrated_multimodal_description"] = (
        "[Shot 1] Live-action cinematic framing; the camera holds static on (S1), who says "
        "<d>[Japanese] こんにちは</d>. <scenetrans> "
        "[Shot 2] At 00:02.000 The camera cuts to a sign showing <visible_text>東京</visible_text>. <scenetrans>"
    )
    assert validate_h3_prompt_semantics(value) == []

    outside = copy.deepcopy(value)
    outside["integrated_multimodal_description"] += " 東京"
    assert any("English" in error for error in validate_h3_prompt_semantics(outside))

    duplicate = copy.deepcopy(value)
    duplicate["integrated_multimodal_description"] = duplicate["integrated_multimodal_description"].replace(
        "<scenetrans> [Shot 2]", "<scenetrans> <scenetrans> [Shot 2]"
    )
    assert any("per shot" in error for error in validate_h3_prompt_semantics(duplicate))


def test_h3_reference_combined_task_prefix_does_not_require_reference_generation() -> None:
    value = _reference()
    value["summary"] = "[video editing + audio reuse] Edit <Subject 1> while reusing the audio reference."
    assert validate_h3_prompt_semantics(value) == []


def _base() -> dict[str, Any]:
    return {
        "kind": "h3_base",
        "mode": "T2VA",
        "integrated_multimodal_description": (
            "[Shot 1] Live-action, cinematic, a medium shot frames a baker (S1) while the camera pushes in "
            "with small amplitude at slow speed as she says <d>[English] Fresh bread.</d> "
            "[Shot 2] At 00:03.500, the camera cuts to a close-up of the loaf."
        ),
        "overall_soundscape": "Room ambience and soft footsteps continue across the scene.",
        "non_diegetic_music": "Sparse piano notes at a slow tempo gradually fade out.",
    }


def _reference() -> dict[str, Any]:
    return {
        "kind": "h3_reference",
        "subject_definitions": [
            {"label": "<Subject 1>", "description": "A baker in a blue apron."},
            {"label": "<Picture 1>", "description": "The opening composition."},
            {"label": "<Audio 1>", "description": "A quiet piano reference."},
        ],
        "summary": "[reference generation + audio reference] <Subject 1> begins from <Picture 1> while <Audio 1> guides the score.",
        "retention_analysis": (
            "<Subject 1>: fully_preserved. <Picture 1>: fully_preserved. <Audio 1>: reference."
        ),
        "detailed_description": (
            "The target video uses a cinematic live-action style with soft lighting. "
            "[Shot 1] A medium shot begins from <Picture 1> and frames <Subject 1> (S1), who says "
            "<d>[English] Fresh bread.</d> while the camera pushes in at slow speed. "
            "[Shot 2] At 00:03.500, the shot cuts to a close-up of the loaf."
        ),
        "overall_soundscape": "Quiet room tone and footsteps accompany <Subject 1>.",
        "non_diegetic_music": "<Audio 1> guides sparse piano notes at a slow tempo.",
    }


def test_h3_jsonb_hydration_restores_renderer_order_before_semantic_gate() -> None:
    """JSONB key order must not make a valid persisted provider result fail."""

    value = _base()
    # Simulate the unordered object returned by PostgreSQL jsonb hydration.
    unordered = {
        "kind": value["kind"],
        "mode": value["mode"],
        "non_diegetic_music": value["non_diegetic_music"],
        "overall_soundscape": value["overall_soundscape"],
        "integrated_multimodal_description": value["integrated_multimodal_description"],
    }
    assert any(error["code"] == "field_order" for error in validate_h3_content(unordered))
    normalized = _canonical_h3_content_mapping(unordered)
    assert validate_h3_content(normalized) == []
    assert [key for key in normalized if key in {
        "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music",
    }] == ["integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"]


def test_h3_official_base_shape_is_three_fields_and_semantics_are_separate() -> None:
    value = _base()
    assert _schema_errors("h3-prompt.schema.json", value) == []
    assert validate_h3_prompt_semantics(value) == []
    value["dialogue"] = "not a top-level Base field"
    assert _schema_errors("h3-prompt.schema.json", value)


@pytest.mark.parametrize(
    "mode,alignment",
    [
        ("T2VA", None),
        ("I2VA", "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."),
        ("FL2VA", "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video."),
        ("L2VA", "How the reference pictures align with the target video — <Picture 1> (from [Shot 2]) aligns with the 8.00-second mark of the target video."),
    ],
)
def test_h3_base_four_alignment_modes(mode: str, alignment: str | None) -> None:
    value = _base()
    value["mode"] = mode
    if mode == "I2VA":
        value["integrated_multimodal_description"] = value["integrated_multimodal_description"].replace("[Shot 1]", "[Shot 1] <Picture 1>", 1)
    elif mode == "FL2VA":
        value["integrated_multimodal_description"] = value["integrated_multimodal_description"].replace("[Shot 1]", "[Shot 1] <Picture 1>", 1).replace("[Shot 2] At 00:03.500", "[Shot 2] At 00:03.500 <Picture 2>", 1)
    elif mode == "L2VA":
        value["integrated_multimodal_description"] = value["integrated_multimodal_description"].replace("[Shot 2] At 00:03.500", "[Shot 2] At 00:03.500 <Picture 1>", 1)
    if alignment is not None:
        value = {"kind": value.pop("kind"), "mode": value.pop("mode"), "alignment_instruction": alignment, **value}
    assert validate_h3_prompt_semantics(value) == []


@pytest.mark.parametrize(
    "mode,alignment,bindings",
    [
        ("T2VA", None, []),
        ("I2VA", "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.", [("<Picture 1>", "first_frame")]),
        ("FL2VA", "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 2) aligns with the 8.00-second mark of the target video.", [("<Picture 1>", "first_frame"), ("<Picture 2>", "last_frame")]),
        ("L2VA", "How the reference pictures align with the target video — <Picture 1> (from [Shot 2]) aligns with the 8.00-second mark of the target video.", [("<Picture 1>", "last_frame")]),
    ],
)
def test_h3_base_mode_requires_official_picture_binding_roles(mode: str, alignment: str | None, bindings: list[tuple[str, str]]) -> None:
    plan = _base()
    plan["mode"] = mode
    if mode == "I2VA":
        plan["integrated_multimodal_description"] = plan["integrated_multimodal_description"].replace("[Shot 1]", "[Shot 1] <Picture 1>", 1)
    elif mode == "FL2VA":
        plan["integrated_multimodal_description"] = plan["integrated_multimodal_description"].replace("[Shot 1]", "[Shot 1] <Picture 1>", 1).replace("[Shot 2] At 00:03.500", "[Shot 2] At 00:03.500 <Picture 2>", 1)
    elif mode == "L2VA":
        plan["integrated_multimodal_description"] = plan["integrated_multimodal_description"].replace("[Shot 2] At 00:03.500", "[Shot 2] At 00:03.500 <Picture 1>", 1)
    if alignment:
        plan = {"kind": plan.pop("kind"), "mode": plan.pop("mode"), "alignment_instruction": alignment, **plan}
    plan["asset_bindings"] = [
        {"source_type": "asset", "source_id": f"ast_{index:012d}", "source_checksum": f"{index:064x}", "media_type": "picture", "label": label, "role": role}
        for index, (label, role) in enumerate(bindings, 1)
    ]
    assert validate_h3_plan_semantics(plan) == []
    if bindings:
        plan["asset_bindings"] = []
        assert any("Picture binding" in error for error in validate_h3_plan_semantics(plan))


def test_h3_base_rejects_alignment_paraphrase_final_shot_and_duration_drift() -> None:
    value = _base()
    value = {"kind": value.pop("kind"), "mode": "FL2VA", "alignment_instruction": "Align first and last frames.", **{key: val for key, val in value.items() if key != "mode"}}
    assert any("official exact" in error for error in validate_h3_prompt_semantics(value))
    value["alignment_instruction"] = "How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the 0.00-second mark of the target video; Picture 2 (from Shot 1) aligns with the 2.00-second mark of the target video."
    assert any("final shot" in error or "duration" in error for error in validate_h3_prompt_semantics(value))


@pytest.mark.parametrize(
    "mutation,expected",
    [
        (lambda value: value.update(integrated_multimodal_description=value["integrated_multimodal_description"].replace("[Shot 1]", "[Shot 1] At 00:00.000,")), "Shot 1"),
        (lambda value: value.update(integrated_multimodal_description=value["integrated_multimodal_description"].replace("[Shot 2] At 00:03.500", "[Shot 2]")), "later shot timestamps"),
        (lambda value: value.update(integrated_multimodal_description=value["integrated_multimodal_description"].replace("[Shot 2]", "[Shot 3]")), "contiguous"),
        (lambda value: value.update(integrated_multimodal_description=value["integrated_multimodal_description"] + " </cutoff>"), "standalone"),
        (lambda value: value.update(integrated_multimodal_description=value["integrated_multimodal_description"].replace("</d>", "")), "balanced"),
        (lambda value: value.update(integrated_multimodal_description=value["integrated_multimodal_description"].replace("(S1)", "(Speaker One)")), "speaker"),
        (lambda value: value.update(integrated_multimodal_description=value["integrated_multimodal_description"].replace("camera", "view")), "camera motion"),
    ],
)
def test_h3_base_timeline_cut_dialogue_and_speaker_negative_cases(mutation: Any, expected: str) -> None:
    value = _base()
    mutation(value)
    assert any(expected.lower() in error.lower() for error in validate_h3_prompt_semantics(value))


def test_h3_reference_six_sections_labels_markers_audio_and_style_intro() -> None:
    value = _reference()
    assert _schema_errors("h3-prompt.schema.json", value) == []
    assert validate_h3_prompt_semantics(value) == []


@pytest.mark.parametrize("prefix", [
    "[reference generation]",
    "[video continuation + keyframe completion]",
    "[video editing + reference generation + audio reuse]",
])
def test_h3_reference_accepts_official_combined_task_prefixes(prefix: str) -> None:
    value = _reference()
    value["summary"] = prefix + value["summary"][value["summary"].index("]") + 1:]
    assert validate_h3_prompt_semantics(value) == []


@pytest.mark.parametrize("prefix", ["[reference generation + reference generation]", "[raw graph]", "reference generation"])
def test_h3_reference_rejects_duplicate_unknown_or_unbracketed_task_prefix(prefix: str) -> None:
    value = _reference()
    value["summary"] = prefix + " A safe scene with <Subject 1>, <Picture 1>, and <Audio 1>."
    assert any("task-type prefix" in error for error in validate_h3_prompt_semantics(value))


@pytest.mark.parametrize(
    "mutation,expected",
    [
        (lambda value: value.__setitem__("summary", value.pop("summary")), "six-section order"),
        (lambda value: value["subject_definitions"].append({"label": "<Video 1>", "description": "An unused source video."}), "labels"),
        (lambda value: value.update(retention_analysis=value["retention_analysis"].replace("fully_preserved", "copied", 1)), "marker"),
        (lambda value: value.update(detailed_description="[reference generation] " + value["detailed_description"]), "only in summary"),
        (lambda value: value.update(detailed_description=value["detailed_description"].replace("The target video uses a cinematic live-action style with soft lighting. ", "")), "visual style"),
        (lambda value: value.update(detailed_description=value["detailed_description"].replace("cinematic", "映画的")), "English"),
        (lambda value: value.update(non_diegetic_music="Sparse piano notes at a slow tempo."), "audio labels"),
        (lambda value: value.update(detailed_description=value["detailed_description"].replace("the camera pushes in at slow speed", "the view stays nearby")), "camera motion"),
    ],
)
def test_h3_reference_semantic_negative_cases(mutation: Any, expected: str) -> None:
    value = _reference()
    mutation(value)
    assert any(expected.lower() in error.lower() for error in validate_h3_prompt_semantics(value))


def test_h3_typed_binding_rejects_wrong_prefix_path_and_raw_bypass() -> None:
    valid = {"source_type": "asset", "source_id": "ast_aaaaaaaaaaaa", "source_checksum": "0" * 64, "media_type": "picture", "label": "<Picture 1>", "role": "reference"}
    assert _schema_errors("h3-asset-binding.schema.json", valid) == []
    assert _schema_errors("h3-asset-binding.schema.json", {**valid, "source_id": "run_aaaaaaaaaaaa"})
    assert _schema_errors("h3-asset-binding.schema.json", {**valid, "source_id": "outv_aaaaaaaaaaaa"})
    assert _schema_errors("h3-asset-binding.schema.json", {**valid, "source_id": "C:\\private\\frame.png"})
    assert _schema_errors("h3-asset-binding.schema.json", {**valid, "raw_graph": {"1": {}}})


def test_h3_plan_schema_explicitly_marks_json_as_internal_and_exact_output_plain_text() -> None:
    for name in ("h3-base-plan.schema.json", "h3-reference-plan.schema.json", "h3-plan.schema.json"):
        title = str(_schema(name).get("title", "")).lower()
        description = str(_schema(name).get("description", "")).lower()
        assert "internal" in title + description
        assert "plain text" in title + description


def test_h3_exact_output_requires_official_labels_once_and_in_order() -> None:
    base = "integrated_multimodal_description: [Shot 1] A camera moves.\n\noverall_soundscape: Room tone.\n\nnon_diegetic_music: N/A"
    assert validate_h3_exact_output(base, "h3_base") == []
    assert validate_h3_exact_output(base.replace("overall_soundscape:", "sound:"), "h3_base")
    assert validate_h3_exact_output("overall_soundscape: Room.\nintegrated_multimodal_description: Shot.\nnon_diegetic_music: N/A", "h3_base")
    assert validate_h3_exact_output('{"integrated_multimodal_description":"raw JSON"}', "h3_base")
