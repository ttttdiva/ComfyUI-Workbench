from generation_studio.image_semantics import project_variation_character_semantics
from generation_studio.prompt_profiles import PROMPT_PROFILES
from generation_studio.sequence import _normalize_variation_common_execution


def test_common_execution_profile_provenance_is_retained_only_when_supplied():
    old = {"renderer_target": "stable_diffusion"}
    assert _normalize_variation_common_execution(old) == {
        "schema_version": "variation-sequence.common.v1", **old,
    }
    profile = {"prompt_profile_rules_enabled": True, "prompt_profile_id": "anima", "prompt_profile_version": "1"}
    assert _normalize_variation_common_execution({**old, **profile}) == {
        "schema_version": "variation-sequence.common.v1", **old, **profile,
    }


def test_character_atoms_use_profile_and_plain_drops_weight():
    atom = {"atom_key": "a", "text": "artist:name,blue", "category": "artist", "weight": 1.2}
    slot = {"slot_index": 0, "positive_atoms": [atom]}
    legacy = project_variation_character_semantics({}, [slot], party_size=1)
    assert legacy.characters[0].prompt == "artist:name,blue"
    profiled = project_variation_character_semantics({}, [slot], party_size=1, profile=PROMPT_PROFILES["anima"])
    assert profiled.characters[0].prompt == "(@name, blue:1.2)"


def test_character_profile_uses_natural_text():
    atom = {"atom_key": "a", "text": "blue hair", "category": "appearance", "component_revision_id": "rev_a", "natural_text": "She has blue hair."}
    slot = {"slot_index": 0, "positive_atoms": [atom]}
    hybrid = project_variation_character_semantics({}, [slot], party_size=1, profile=PROMPT_PROFILES["anima"])
    natural = project_variation_character_semantics({}, [slot], party_size=1, profile=PROMPT_PROFILES["flux"])
    assert hybrid.characters[0].prompt == "blue hair, She has blue hair."
    assert natural.characters[0].prompt == "She has blue hair."


def test_sequence_scene_renders_common_atoms_with_profile(monkeypatch):
    from types import SimpleNamespace
    from generation_studio.sequence import SequenceService
    from generation_studio.variation_program import CompiledPromptSection, RenderedPromptAtom

    common = CompiledPromptSection(scope="common", positive_atoms=(
        RenderedPromptAtom(atom_key="a", text="artist:name,blue", category="artist"),
    ))
    service = object.__new__(SequenceService)
    monkeypatch.setattr(service, "_variation_frame_for_item", lambda *_: SimpleNamespace(structured=SimpleNamespace(common=common)))
    monkeypatch.setattr(service, "_variation_common_execution", lambda *_: {
        "renderer_target": "stable_diffusion", "prompt_profile_rules_enabled": True,
        "prompt_profile_id": "anima", "prompt_profile_version": "1",
    })
    monkeypatch.setattr(service, "_storyboard_human_fields", lambda *_: set())
    scene = SimpleNamespace(model_copy=lambda *, update: SimpleNamespace(**update))
    monkeypatch.setattr(service, "_storyboard_scene", lambda *_: scene)
    result = service._variation_scene(None, None, None, None)
    assert result.visual_prompt == "@name, blue"
