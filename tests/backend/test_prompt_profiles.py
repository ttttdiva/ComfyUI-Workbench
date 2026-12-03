from generation_studio.prompt_profiles import PROMPT_PROFILES, prompt_profile_target_hint, resolve_prompt_profile
from generation_studio.variation_program import RenderedPromptAtom, render_typed_prompt_atom, render_typed_prompt_atoms


def atom(text, **kwargs):
    return RenderedPromptAtom(atom_key='a', text=text, category=kwargs.pop('category', 'general'), **kwargs)


def test_profile_resolution():
    for value, expected in [('SDXL', 'sdxl'), ('Anima', 'anima'), ('Flux', 'flux'), ('Qwen', 'qwen'), ('NovelAI', 'novelai'), ('unknown', 'generic_image')]:
        assert resolve_prompt_profile(base_model_label=value).profile_id == expected
    # MOSS 系は catalog の base_model_label を持たないため family から判定する。
    for family, expected in [('moss-image', 'moss_image'), ('moss-image-kaloscope', 'moss_image'), ('moss-serenity', 'moss_serenity')]:
        assert resolve_prompt_profile(executor='comfy', family=family).profile_id == expected


def test_catalog_base_model_label_covers_moss_families():
    from types import SimpleNamespace
    from generation_studio.image_catalog import _catalog_base_model_label

    for family_label, expected in [("MOSS-Image", "MOSS-Image"), ("Kaloscope MOSS · Base BF16", "MOSS-Image"), ("MOSS Serenity", "MOSS Serenity"), ("Anima", "Anima")]:
        label = _catalog_base_model_label(SimpleNamespace(family_label=family_label, family_key="ifm_x"))
        assert label == expected
        assert resolve_prompt_profile(executor="comfy", family="ifm_x", base_model_label=label).profile_id == {"MOSS-Image": "moss_image", "MOSS Serenity": "moss_serenity", "Anima": "anima"}[expected]


def test_moss_profile_drops_weights_and_uses_at_artist():
    moss = PROMPT_PROFILES['moss_image']
    assert render_typed_prompt_atom(atom('artist:name, (blue hair:1.2),smile'), target='stable_diffusion', profile=moss) == '@name, blue hair, smile'
    assert render_typed_prompt_atom(atom('hello (world)', weight=1.5), target='stable_diffusion', profile=moss) == 'hello (world)'
    assert 'artist tags as @name' in prompt_profile_target_hint('moss_image')
    assert 'no weight syntax' in prompt_profile_target_hint('moss_serenity')


def test_artist_and_separators():
    anima, sdxl = PROMPT_PROFILES['anima'], PROMPT_PROFILES['sdxl']
    assert render_typed_prompt_atom(atom('artist:name ,a,, b,'), profile=anima) == '@name, a, b'
    assert render_typed_prompt_atom(atom('@name', category='artist'), profile=sdxl) == 'artist:name'
    assert render_typed_prompt_atom(atom('@ordinary'), profile=sdxl) == '@ordinary'
    assert render_typed_prompt_atom(atom('__@path__'), profile=sdxl) == '__@path__'


def test_weight_and_escape():
    assert render_typed_prompt_atom(atom('hello', weight=1.5), target='plain') == 'hello'
    assert render_typed_prompt_atom(atom('hello (world)', weight=1.5), profile=PROMPT_PROFILES['sdxl']) == r'(hello \(world\):1.5)'
    assert render_typed_prompt_atoms([atom('a,b'), atom('c')], profile=PROMPT_PROFILES['sdxl']) == 'a, b, c'



def test_generic_profile_keeps_legacy_weight_syntax():
    from generation_studio.variation_program import render_typed_prompt_atom

    atom = {"atom_key": "a", "text": "blue hair", "category": "hair", "weight": 1.2}
    profile = PROMPT_PROFILES["generic_image"]
    assert render_typed_prompt_atom(atom, target="stable_diffusion", profile=profile) == "(blue hair:1.2)"
    assert render_typed_prompt_atom(atom, target="novelai", profile=profile) == "1.2::blue hair::"
