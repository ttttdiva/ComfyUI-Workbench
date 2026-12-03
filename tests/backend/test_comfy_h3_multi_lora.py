"""Comfy H3 ordered LoRA graph chain regression tests."""
from __future__ import annotations

import pytest

from generation_studio.comfy import ComfyAdapterError, inject_h3_lora, inject_h3_loras


def graph_with_two_model_consumers() -> dict[str, dict[str, object]]:
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "h3.safetensors"}},
        "2": {"class_type": "KSampler", "inputs": {"model": ["1", 0]}},
        "3": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0]}},
    }


def test_ordered_chain_rewires_all_original_model_consumers():
    graph = graph_with_two_model_consumers()
    patched = inject_h3_loras(graph, [("first.safetensors", 0.4), ("second.safetensors", 1.2)])
    assert graph["2"]["inputs"]["model"] == ["1", 0]
    assert patched["__studio_h3_lora"]["inputs"] == {"model": ["1", 0], "lora_name": "first.safetensors", "strength_model": 0.4}
    assert patched["__studio_h3_lora_2"]["inputs"]["model"] == ["__studio_h3_lora", 0]
    assert patched["2"]["inputs"]["model"] == ["__studio_h3_lora_2", 0]
    assert patched["3"]["inputs"]["model"] == ["__studio_h3_lora_2", 0]


@pytest.mark.parametrize(
    "sequence",
    [
        [("first.safetensors", -0.1)],
        [("first.safetensors", 2.1)],
        [("first.safetensors", float("inf"))],
        [("first.safetensors", True)],
        [("first.safetensors", 1.0), ("first.safetensors", 0.5)],
    ],
)
def test_chain_rejects_invalid_strengths_and_duplicates(sequence):
    with pytest.raises(ComfyAdapterError):
        inject_h3_loras(graph_with_two_model_consumers(), sequence)


def test_empty_chain_is_a_copy_and_legacy_single_injection_remains_available():
    graph = graph_with_two_model_consumers()
    assert inject_h3_loras(graph, []) == graph
    legacy = inject_h3_lora(graph, "first.safetensors", strength_model=0.7)
    assert "__studio_h3_lora" in legacy
    assert legacy["2"]["inputs"]["model"] == ["__studio_h3_lora", 0]
