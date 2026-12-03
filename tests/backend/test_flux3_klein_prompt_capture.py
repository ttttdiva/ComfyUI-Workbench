from __future__ import annotations

import pytest
from generation_studio.flux3_klein_execution import (
    Flux3KleinPromptCaptureError,
    capture_flux3_klein_prompt,
    flux3_klein_manifest_provenance,
)
from generation_studio.flux3_klein_workflows import build_flux3_klein_graph


def _graph() -> dict[str, dict[str, object]]:
    return {
        "12": {"class_type": "TextGenerate", "inputs": {}},
        "80": {
            "class_type": "SaveText",
            "inputs": {"text": ["12", 0]},
        },
    }


def test_capture_uses_server_owned_textgenerate_output() -> None:
    capture = capture_flux3_klein_prompt(
        {
            "prompt": {"12": _graph()["12"], "80": _graph()["80"]},
            "outputs": {"12": {"text": ["expanded caption"]}},
        },
        original_prompt="a cat",
        enabled=True,
        graph=_graph(),
    )

    assert capture.expanded_prompt == "expanded caption"
    assert capture.original_prompt == "a cat"
    assert capture.source_node_id == "12"


def test_official_builder_capture_uses_final_concat_preview_output() -> None:
    graph = build_flux3_klein_graph(variant="base", mode="t2i")
    # The current official graph exposes PreviewAny node 80 from the final
    # StringConcatenate node 16; this is the effective CLIP text, including a
    # region suffix when one was bound.
    history = {
        "prompt": graph,
        "outputs": {"80": {"text": ["expanded caption\n{\"region\":\"subject\"}"]}},
    }
    capture = capture_flux3_klein_prompt(
        history,
        original_prompt="a cat",
        enabled=True,
        graph=graph,
    )
    assert capture.source_node_id == "80"
    assert capture.expanded_prompt.endswith('{"region":"subject"}')


def test_missing_enabled_capture_fails_closed_and_never_uses_original() -> None:
    with pytest.raises(Flux3KleinPromptCaptureError) as caught:
        capture_flux3_klein_prompt(
            {"outputs": {"9": {"text": ["a cat"]}}},
            original_prompt="a cat",
            enabled=True,
            graph=_graph(),
        )
    assert caught.value.code == "flux3_prompt_expansion_missing"


def test_disabled_capture_is_explicit_and_has_no_expanded_prompt() -> None:
    capture = capture_flux3_klein_prompt(
        {"outputs": {}},
        original_prompt="a cat",
        enabled=False,
        graph=_graph(),
    )
    assert capture.status == "disabled"
    assert capture.expanded_prompt is None


def test_preview_output_from_false_switch_is_not_proof_of_expansion() -> None:
    graph = {
        "12": {"class_type": "TextGenerate", "inputs": {}},
        "13": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "a cat"}},
        "14": {
            "class_type": "ComfySwitchNode",
            "inputs": {"on_false": ["13", 0], "on_true": ["12", 0], "switch": False},
        },
        "15": {"class_type": "PreviewAny", "inputs": {"source": ["14", 0]}},
    }
    with pytest.raises(Flux3KleinPromptCaptureError, match="TextGenerate"):
        capture_flux3_klein_prompt(
            {"outputs": {"15": {"text": ["a cat"]}}},
            original_prompt="a cat",
            enabled=True,
            graph=graph,
        )


def test_manifest_provenance_pins_settings_without_faking_expansion() -> None:
    provenance = flux3_klein_manifest_provenance(
        {
            "prompt": "a cat",
            "generation_settings": {
                "prompt_upsampling_enabled": True,
                "seed": 7,
                "steps": 16,
                "cfg": 1.0,
                "width": 512,
                "height": 768,
            },
        },
        manifest={"workflow_version_id": "wfv_capture_12345678"},
        status="pending",
    )
    assert provenance["original_prompt"] == "a cat"
    assert provenance["status"] == "pending"
    assert "expanded_prompt" not in provenance
    assert provenance["prompt_upsampling_enabled"] is True
    assert provenance["workflow_version_id"] == "wfv_capture_12345678"
