"""Focused regression coverage for the bounded V2 template subset."""

from __future__ import annotations

import pytest

from generation_studio.variation_dynamic_prompt import (
    PromptTemplateExpansionLimitError,
    PromptTemplateReferenceCycleError,
    PromptTemplateSyntaxError,
    evaluate_prompt_template,
    parse_prompt_template,
)


def _resolver(path: str, arguments: dict[str, str], _state: object) -> object:
    values: dict[str, object] = {
        "color/all": ["silver", "amber", "teal"],
        "character/all": ["archivist", "cartographer"],
        "outfit/all": [
            {"id": "ribbon", "value": "${accent:white} ribbon"},
            {"id": "coat", "value": "${accent:white} coat"},
        ],
        "scene/simple": "${accent=!__color/all__}__outfit/all(accent=${accent})__",
    }
    return values[path]


def test_documented_choice_and_multiple_selection_parse() -> None:
    assert parse_prompt_template("{red|white|black}").ast.kind == "choice"
    node = parse_prompt_template("{1-2$$ and $$cat|dog|bird}").ast
    assert node.min_select == 1
    assert node.max_select == 2
    assert node.separator == " and "


def test_immediate_binding_is_stable_and_parameterized_reference_uses_value() -> None:
    template = "${accent=!__color/all__} ${accent} __outfit/all(accent=${accent})__"
    first = evaluate_prompt_template(template, resolver=_resolver, master_seed=17)
    second = evaluate_prompt_template(template, resolver=_resolver, master_seed=17)
    assert first.rendered_text == second.rendered_text
    assert first.variables["accent"] in {"silver", "amber", "teal"}
    assert first.variables["accent"] in first.rendered_text


def test_nested_reference_and_cycle_are_bounded() -> None:
    result = evaluate_prompt_template("__scene/simple__", resolver=_resolver, master_seed=2)
    assert result.rendered_text

    def cycle(path: str, _args: dict[str, str], _state: object) -> str:
        return "__cycle__" if path == "cycle" else ""

    with pytest.raises(PromptTemplateReferenceCycleError):
        evaluate_prompt_template("__cycle__", resolver=cycle)


def test_dangerous_syntax_and_expansion_limits_fail_closed() -> None:
    with pytest.raises(PromptTemplateSyntaxError):
        parse_prompt_template("{{ python_like }}")
    with pytest.raises(PromptTemplateSyntaxError):
        parse_prompt_template("${value=1+1}")
    with pytest.raises(PromptTemplateExpansionLimitError):
        evaluate_prompt_template("{a|b}", max_expanded_nodes=0)
