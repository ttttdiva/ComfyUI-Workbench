from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.variation_dynamic_prompt import (
    PromptSampler,
    PromptTemplateSyntaxError,
    evaluate_prompt_template,
    parse_prompt_template,
)
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from generation_studio.wildcard_collections import (
    WildcardCollectionError,
    build_choice_template,
    expand_template,
    parse_wildcard_source,
)

from apps.api.variation_program_routes import create_variation_program_router


def test_sequential_choice_enumerates_every_combination_once() -> None:
    template = "{@red|blue} {@cat|dog|fox}"
    rendered = [evaluate_prompt_template(template, combination_ordinal=index).rendered_text for index in range(6)]
    assert len(set(rendered)) == 6
    assert rendered[:3] == ["red cat", "blue cat", "red dog"]
    assert evaluate_prompt_template(template).sequential_cardinality == 6
    assert evaluate_prompt_template(template, combination_ordinal=6).rendered_text == rendered[0]


def test_sequential_syntax_is_additive_and_keeps_existing_ast_dumps() -> None:
    random_ref = parse_prompt_template("__colors/warm__").ast.model_dump(mode="json")
    assert "sampler" not in random_ref
    sequential_ref = parse_prompt_template("__@colors/warm__").ast
    assert sequential_ref.sampler == PromptSampler.SEQUENTIAL
    assert parse_prompt_template("{a|b}").ast.sampler == PromptSampler.RANDOM
    with pytest.raises(Exception):
        # sequential selects exactly one option
        from generation_studio.variation_dynamic_prompt import (
            PromptChoiceNode,
            PromptChoiceOption,
            PromptTextNode,
        )

        PromptChoiceNode(options=(PromptChoiceOption(value=PromptTextNode(text="a")), PromptChoiceOption(value=PromptTextNode(text="b"))), min_select=2, max_select=2, sampler=PromptSampler.SEQUENTIAL)


def test_sequential_reference_walks_fragment_choice_and_nested_random_is_stable() -> None:
    resolver = {"colors/warm": {"template_source": "{red|orange|yellow}"}}
    values = [evaluate_prompt_template("__@colors/warm__ hair", resolver=resolver, combination_ordinal=index).rendered_text for index in range(3)]
    assert values == ["red hair", "orange hair", "yellow hair"]
    weighted = [evaluate_prompt_template("{9::a|1::b}", master_seed=7, combination_ordinal=index).rendered_text for index in range(200)]
    assert weighted.count("a") > weighted.count("b") * 3
    assert evaluate_prompt_template("{2$$a|b|c}", master_seed=1).rendered_text.count(", ") == 1
    assert evaluate_prompt_template("{1-2$$ {x|y} | z}", master_seed=3).rendered_text


def test_txt_yaml_json_wildcards_become_choice_fragments() -> None:
    drafts, errors = parse_wildcard_source("# comment\nred\n\nblue|green\n", "txt", "Colors/Basic")
    assert not errors
    assert drafts[0].namespace_path == "colors/basic"
    assert drafts[0].template_source == "{red|blue\\|green}"
    assert drafts[0].option_count == 2

    yaml_drafts, yaml_errors = parse_wildcard_source(
        "hair:\n  warm: [red, orange]\n  cool:\n    - value: blue\n      weight: 3\n    - silver\nempty: {}\n",
        "yaml",
        "wild",
    )
    by_path = {draft.namespace_path: draft for draft in yaml_drafts}
    assert by_path["wild/hair/warm"].template_source == "{red|orange}"
    assert by_path["wild/hair/cool"].template_source == "{3::blue|silver}"
    assert yaml_errors == ["wild/empty: empty mapping"]

    json_drafts, _ = parse_wildcard_source('{"pose": ["sitting", "standing"]}', "json", "wild")
    assert json_drafts[0].namespace_path == "wild/pose"


def test_wildcard_parser_rejects_unsafe_or_invalid_sources() -> None:
    with pytest.raises(WildcardCollectionError):
        parse_wildcard_source("", "txt", "x")
    with pytest.raises(WildcardCollectionError):
        parse_wildcard_source("a: [b", "yaml", "x")
    with pytest.raises(WildcardCollectionError):
        parse_wildcard_source("!!python/object/apply:os.system ['echo']", "yaml", "x")
    _drafts, errors = parse_wildcard_source("colors: ['C:/models/x.safetensors']", "yaml", "x")
    assert errors and "x/colors" in errors[0]
    with pytest.raises((WildcardCollectionError, PromptTemplateSyntaxError)):
        build_choice_template(["{unclosed"])


def test_expand_template_sequential_total_and_random_is_reproducible() -> None:
    resolver = {"colors": {"template_source": "{red|blue}"}}
    sequential = expand_template("__@colors__ {@cat|dog}", resolver=resolver, mode="sequential", count=10)
    assert sequential["sequential_total"] == 4
    assert [item["prompt"] for item in sequential["items"]] == ["red cat", "blue cat", "red dog", "blue dog"]
    assert sequential["truncated"] is False
    first = expand_template("{a|b|c}, __colors__", resolver=resolver, mode="random", count=5, master_seed=11)
    again = expand_template("{a|b|c}, __colors__", resolver=resolver, mode="random", count=5, master_seed=11)
    assert first == again and first["sequential_total"] is None
    assert first["items"][0]["references"] == ["colors"]


def _client() -> TestClient:
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"), project_id=opaque_id("prj"), role=MembershipRole.EDITOR)
    app = FastAPI()
    app.include_router(create_variation_program_router(InMemoryPromptProgramStore(), lambda: scope))
    return TestClient(app)


def test_parse_and_expand_routes_use_active_fragments() -> None:
    client = _client()
    parsed = client.post("/api/v1/variation-components/wildcards/parse", json={"format": "yaml", "namespace_path": "wild", "content": "hair: [red, blue]\n"})
    assert parsed.status_code == 200, parsed.text
    draft = parsed.json()["items"][0]
    created = client.post(
        "/api/v1/variation-components/bulk",
        json={
            "components": [{"component_kind": "fragment", "namespace_path": draft["namespace_path"], "label": draft["label"], "template_source": draft["template_source"], "default_category": "positive", "metadata": {"kind": "generic", "mode": "one-of-lines"}}],
            "idempotency_key": "wildcard-import-0001",
        },
    )
    assert created.status_code == 201, created.text
    expanded = client.post("/api/v1/variation-components/expand", json={"template_source": "__@wild/hair__ hair, {@smile|frown}", "mode": "sequential", "count": 100})
    assert expanded.status_code == 200, expanded.text
    body = expanded.json()
    assert body["sequential_total"] == 4
    assert [item["prompt"] for item in body["items"]] == ["red hair, smile", "blue hair, smile", "red hair, frown", "blue hair, frown"]
    unknown = client.post("/api/v1/variation-components/expand", json={"template_source": "__missing/path__"})
    assert unknown.status_code == 422
    assert unknown.json()["detail"]["code"] == "variation_template_unknown_reference"
    assert unknown.json()["detail"]["namespace_path"] == "missing/path"
    bad = client.post("/api/v1/variation-components/wildcards/parse", json={"format": "yaml", "namespace_path": "wild", "content": "a: [b"})
    assert bad.status_code == 422 and bad.json()["detail"]["code"] == "wildcard_collection_invalid"
