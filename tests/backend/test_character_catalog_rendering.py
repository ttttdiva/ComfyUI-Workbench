"""canonicalタグを自由文と区別し、既存checksumとprovider表記を守る。"""

import json

import pytest
from generation_studio.variation_program import (
    PromptComponent,
    PromptComponentRevision,
    PromptComponentRevisionInput,
    PromptProgramSolver,
    PromptProgramSolveRequest,
    PromptSchema,
    PromptSchemaRevision,
    PromptSchemaRevisionInput,
    PromptTemplateSegmentInput,
    RenderedPromptAtom,
    VariationProgramError,
    builtin_direct_compose_program_revision,
    compute_prompt_component_revision_checksum,
    render_typed_prompt_atom,
)


@pytest.mark.parametrize(
    "tag,display",
    [
        ("saber_(fate/stay_night)", "saber (fate/stay night)"),
        ("^_^", "^_^"),
        (">_<", ">_<"),
        (":d", ":d"),
        ("re:zero", "re:zero"),
    ],
)
@pytest.mark.parametrize("target", ["plain", "novelai", "stable_diffusion"])
def test_literal_tag_display_and_parentheses(tag, display, target):
    atom = RenderedPromptAtom(atom_key="tag", text=tag, category="positive", literal_tag=True)
    expected = (
        display.replace("(", r"\(").replace(")", r"\)") if target == "stable_diffusion" else display
    )
    assert render_typed_prompt_atom(atom, target=target) == expected
    hydrated = RenderedPromptAtom.model_validate(json.loads(atom.model_dump_json()))
    assert hydrated.literal_tag is True
    assert render_typed_prompt_atom(hydrated, target=target) == expected


def test_weighted_literal_tag_never_reinterprets_inner_parentheses():
    atom = RenderedPromptAtom(
        atom_key="tag", text="saber_(fate)", category="positive", literal_tag=True, weight=1.2
    )
    assert render_typed_prompt_atom(atom, target="novelai") == "1.2::saber (fate)::"
    assert render_typed_prompt_atom(atom, target="stable_diffusion") == r"(saber \(fate\):1.2)"
    assert render_typed_prompt_atom(atom, target="plain") == "saber (fate)"


def test_false_literal_flag_keeps_legacy_serialization_and_checksum():
    raw = {
        "label": "既存素材",
        "positive_segments": [
            {"segment_key": "old", "category": "positive", "template_source": "a_b (name)"}
        ],
    }
    before = PromptComponentRevisionInput.model_validate(raw)
    after = PromptComponentRevisionInput.model_validate(
        {**raw, "positive_segments": [{**raw["positive_segments"][0], "literal_tag": False}]}
    )
    assert "literal_tag" not in after.model_dump()["positive_segments"][0]
    assert compute_prompt_component_revision_checksum(
        before
    ) == compute_prompt_component_revision_checksum(after)
    atom = RenderedPromptAtom(atom_key="old", text="a_b (name)", category="positive")
    assert "literal_tag" not in atom.model_dump()
    assert render_typed_prompt_atom(atom, target="novelai") == "a_b (name)"


@pytest.mark.parametrize(
    "tag", ["{a|b}", "__wildcard__", "https://example.com", "../model", "a,b", "1.2::a::"]
)
def test_literal_template_injection_rejected(tag):
    with pytest.raises(ValueError):
        PromptTemplateSegmentInput(
            segment_key="tag", category="positive", template_source=tag, literal_tag=True
        )


def test_compiler_and_plan_hydration_preserve_typed_tag():
    component = PromptComponent(
        component_id="vpc_literaltest", role_id="character", namespace_path="characters/literal"
    )
    revision = PromptComponentRevision.from_input(
        component=component,
        revision_id="vpcr_literaltest",
        revision=1,
        input=PromptComponentRevisionInput(
            label="セイバー",
            positive_segments=(
                PromptTemplateSegmentInput(
                    segment_key="tag",
                    category="positive",
                    template_source="saber_(fate/stay_night)",
                    literal_tag=True,
                ),
            ),
        ),
    )
    schema = PromptSchemaRevision.from_input(
        schema=PromptSchema(prompt_schema_id="vps_literaltest"),
        revision_id="vpsr_literaltest",
        revision=1,
        input=PromptSchemaRevisionInput(
            label="タグ", prompt_dialect="stable_diffusion", category_order=("positive",)
        ),
    )
    plan = PromptProgramSolver(
        program_revision=builtin_direct_compose_program_revision(),
        schema_revision=schema,
        components=[revision],
    ).solve(
        PromptProgramSolveRequest(
            stage_overrides={
                "character:0": {
                    "mode": "fixed",
                    "component_revision_id": revision.component_revision_id,
                }
            }
        )
    )[0]
    assert plan.slot_prompts == (r"saber \(fate/stay night\)",)
    hydrated = type(plan).model_validate(json.loads(plan.model_dump_json()))
    assert hydrated.slot_prompts == plan.slot_prompts
    assert hydrated.structured.slots[0].positive_atoms[0].literal_tag is True
