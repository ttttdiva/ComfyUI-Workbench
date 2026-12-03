from generation_studio.prompt_profiles import PROMPT_PROFILES
from generation_studio.variation_program import CompiledPromptSection, RenderedPromptAtom


def test_section_natural_and_hybrid_component_fallback():
    atoms = (
        RenderedPromptAtom(atom_key="a", text="red hair", category="character", component_revision_id="one", natural_text="She has red hair."),
        RenderedPromptAtom(atom_key="b", text="blue eyes", category="character", component_revision_id="one"),
        RenderedPromptAtom(atom_key="c", text="forest", category="background", component_revision_id="two"),
    )
    section = CompiledPromptSection(scope="common", positive_atoms=atoms)
    assert section.positive_prompt() == "red hair, blue eyes, forest"
    assert section.positive_prompt(profile=PROMPT_PROFILES["anima"]) == "red hair, blue eyes, forest, She has red hair."
    assert section.positive_prompt(profile=PROMPT_PROFILES["flux"]) == "She has red hair., forest"
    assert CompiledPromptSection.model_validate(section.model_dump()).positive_prompt(profile=PROMPT_PROFILES["flux"]) == "She has red hair., forest"


def test_section_natural_text_survives_first_atom_suppression():
    atoms = (
        RenderedPromptAtom(atom_key="a", text="red hair", category="character", component_revision_id="one", natural_text="She has red hair.", suppressed=True),
        RenderedPromptAtom(atom_key="b", text="blue eyes", category="character", component_revision_id="one", natural_text="She has red hair."),
        RenderedPromptAtom(atom_key="c", text="smile", category="character", component_revision_id="one", natural_text="She has red hair."),
    )
    section = CompiledPromptSection(scope="common", positive_atoms=atoms)
    assert section.positive_prompt(profile=PROMPT_PROFILES["anima"]) == "blue eyes, smile, She has red hair."
    assert section.positive_prompt(profile=PROMPT_PROFILES["flux"]) == "She has red hair."
