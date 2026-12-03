from __future__ import annotations

import copy

import pytest
from generation_studio.image_semantics import (
    ImageCharacterPrompt,
    ImageCharacterRegion,
    ImageGenerationSemantics,
)
from generation_studio.regional_conditioning import (
    DEFAULT_REGIONAL_STRENGTH,
    MASK_HORIZONTAL_OVERLAP,
    MASK_REGIONAL_STRENGTH,
    RegionalConditioningError,
    apply_local_regional_conditioning,
    build_regional_conditioning_plan,
)


def _character(prompt: str, *, x: float, width: float, negative: str = "") -> ImageCharacterPrompt:
    return ImageCharacterPrompt(
        prompt=prompt,
        negative_prompt=negative,
        region=ImageCharacterRegion(x=x, y=0.14, width=width, height=0.72),
    )


def _semantics(*characters: ImageCharacterPrompt) -> ImageGenerationSemantics:
    return ImageGenerationSemantics(characters=tuple(characters))


def test_regional_plan_reduces_existing_two_way_overlap_and_keeps_strength_bounded() -> None:
    plan = build_regional_conditioning_plan(
        _semantics(
            _character("red coat", x=0.08, width=0.60),
            _character("blue coat", x=0.32, width=0.60),
        )
    )

    assert [(slot.x, slot.width) for slot in plan.slots] == [(0.08, 0.46), (0.46, 0.46)]
    assert all(slot.strength == DEFAULT_REGIONAL_STRENGTH for slot in plan.slots)
    assert all(slot.width < 0.60 for slot in plan.slots)


def test_regional_plan_reduces_existing_three_way_overlap_without_cross_slot_duplication() -> None:
    plan = build_regional_conditioning_plan(
        _semantics(
            _character("red coat", x=0.06, width=0.50),
            _character("blue coat", x=0.25, width=0.50),
            _character("green coat", x=0.44, width=0.50),
        )
    )

    assert [(slot.x, slot.width) for slot in plan.slots] == [
        (0.06, 0.385),
        (0.365, 0.27),
        (0.555, 0.385),
    ]
    assert all(slot.y == 0.14 and slot.height == 0.72 for slot in plan.slots)
    assert all(
        left.x + left.width <= right.x + 0.080001
        for left, right in zip(plan.slots, plan.slots[1:])
    )


def test_regional_plan_uses_disjoint_default_columns_when_semantics_has_no_boxes() -> None:
    plan = build_regional_conditioning_plan(
        _semantics(ImageCharacterPrompt(prompt="left"), ImageCharacterPrompt(prompt="right"))
    )

    assert [(slot.x, slot.width) for slot in plan.slots] == [(0.0, 0.5), (0.5, 0.5)]


def test_regional_graph_keeps_global_positive_and_negative_once() -> None:
    graph = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "global scene"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "global negative"}},
        "5": {
            "class_type": "KSampler",
            "inputs": {"positive": ["2", 0], "negative": ["3", 0]},
        },
    }
    original = copy.deepcopy(graph)
    result = apply_local_regional_conditioning(
        graph,
        _semantics(_character("red coat", x=0.08, width=0.60), _character("blue coat", x=0.32, width=0.60)),
        mode="area",
    )

    assert graph == original
    assert result["2"]["inputs"]["text"] == "global scene"
    assert result["3"]["inputs"]["text"] == "global negative"
    assert result["5"]["inputs"]["positive"] != ["2", 0]
    assert result["5"]["inputs"]["negative"] == ["3", 0]
    assert [
        node["inputs"]["text"]
        for node in result.values()
        if node.get("class_type") == "CLIPTextEncode" and node["inputs"].get("text") in {"red coat", "blue coat"}
    ] == ["red coat", "blue coat"]
    areas = [
        node
        for node in result.values()
        if node.get("class_type") == "ConditioningSetAreaPercentage"
    ]
    assert [(node["inputs"]["x"], node["inputs"]["width"], node["inputs"]["strength"]) for node in areas] == [
        (0.08, 0.46, DEFAULT_REGIONAL_STRENGTH),
        (0.46, 0.46, DEFAULT_REGIONAL_STRENGTH),
    ]


def test_regional_mask_graph_keeps_each_slot_on_full_canvas() -> None:
    result = apply_local_regional_conditioning(
        {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "global"}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "global negative"}},
            "4": {"class_type": "EmptyLatentImage", "inputs": {"width": 1024, "height": 1024}},
            "5": {
                "class_type": "KSampler",
                "inputs": {"positive": ["2", 0], "negative": ["3", 0]},
            },
        },
        _semantics(
            _character("red coat", x=0.08, width=0.60),
            _character("blue coat", x=0.32, width=0.60),
        ),
        strength=MASK_REGIONAL_STRENGTH,
        horizontal_overlap=MASK_HORIZONTAL_OVERLAP,
    )

    assert not any(node.get("class_type") == "ConditioningSetAreaPercentage" for node in result.values())
    masks = [
        node
        for node in result.values()
        if node.get("class_type") == "ConditioningSetMask"
    ]
    assert len(masks) == 2
    assert all(node["inputs"]["set_cond_area"] == "default" for node in masks)
    assert all(node["inputs"]["strength"] == MASK_REGIONAL_STRENGTH for node in masks)
    assert all(node["inputs"]["mask"][0] != "2" for node in masks)
    composites = [
        node
        for node in result.values()
        if node.get("class_type") == "MaskComposite"
    ]
    assert len(composites) == 2
    assert [(node["inputs"]["x"], node["inputs"]["y"]) for node in composites] == [
        (82, 143),
        (512, 143),
    ]
    assert all(node["inputs"]["operation"] == "add" for node in composites)


def test_regional_graph_keeps_slot_negative_in_matching_effective_box() -> None:
    result = apply_local_regional_conditioning(
        {
            "1": {"class_type": "CheckpointLoaderSimple", "inputs": {}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "global"}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "global negative"}},
            "5": {
                "class_type": "KSampler",
                "inputs": {"positive": ["2", 0], "negative": ["3", 0]},
            },
        },
        _semantics(
            _character("left", x=0.0, width=0.5, negative="left negative"),
            _character("right", x=0.5, width=0.5),
        ),
        mode="area",
    )

    negative_area = next(
        node
        for node in result.values()
        if node.get("class_type") == "ConditioningSetAreaPercentage"
        and result[node["inputs"]["conditioning"][0]]["inputs"]["text"] == "left negative"
    )
    assert negative_area["inputs"]["x"] == 0.0
    assert negative_area["inputs"]["width"] == 0.5
    assert negative_area["inputs"]["strength"] == DEFAULT_REGIONAL_STRENGTH
    assert result["5"]["inputs"]["negative"] != ["3", 0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"strength": 0.0}, "regional strength"),
        ({"strength": 2.1}, "regional strength"),
        ({"horizontal_overlap": 0.2}, "regional overlap"),
    ],
)
def test_regional_plan_rejects_unbounded_area_policy(kwargs: dict[str, float], message: str) -> None:
    with pytest.raises(RegionalConditioningError, match=message):
        build_regional_conditioning_plan(
            _semantics(_character("left", x=0.0, width=0.5)),
            **kwargs,
        )


def test_regional_plan_rejects_ambiguous_slot_order() -> None:
    with pytest.raises(RegionalConditioningError, match="ordered"):
        build_regional_conditioning_plan(
            _semantics(
                _character("right", x=0.5, width=0.5),
                _character("left", x=0.0, width=0.5),
            )
        )
