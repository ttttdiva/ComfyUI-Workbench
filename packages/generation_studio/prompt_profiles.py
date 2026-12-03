from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal


@dataclass(frozen=True)
class PromptProfile:
    profile_id: str
    profile_version: str
    media: Literal['image', 'video']
    label: str
    weight_syntax: Literal['sd', 'novelai', 'none', 'inherit']
    artist_tag_format: str | None
    separator_policy: Literal['strict_comma_space', 'preserve']
    text_mode: Literal['tags', 'hybrid', 'natural']
    escape_parentheses: bool = False


def _image(profile_id, label, weight, artist, separator, mode, escape=False):
    return PromptProfile(profile_id, '1', 'image', label, weight, artist, separator, mode, escape)


def _video(profile_id, label):
    return PromptProfile(profile_id, '1', 'video', label, 'none', None, 'preserve', 'natural')


PROMPT_PROFILES = MappingProxyType({p.profile_id: p for p in (
    _image('sdxl', 'SDXL / Illustrious', 'sd', 'artist:{name}', 'strict_comma_space', 'tags', True),
    _image('anima', 'Anima', 'sd', '@{name}', 'strict_comma_space', 'hybrid', True),
    _image('novelai', 'NovelAI', 'novelai', 'artist:{name}', 'strict_comma_space', 'hybrid'),
    _image('flux', 'Flux', 'none', None, 'preserve', 'natural'),
    _image('qwen', 'Qwen', 'none', None, 'preserve', 'natural'),
    _image('openai_image', 'OpenAI Image', 'none', None, 'preserve', 'natural'),
    # MOSS-Image は自然文とタグ列の両方を受け、公式例は絵師を @name で書く。ComfyUI の
    # moss_image tokenizer は重み記法を解釈しないため、重みは落として括弧もエスケープしない。
    _image('moss_image', 'MOSS-Image', 'none', '@{name}', 'strict_comma_space', 'hybrid'),
    # Serenity は写実向け full fine-tune で、caption 形式の自然文を前提にする。
    _image('moss_serenity', 'MOSS Serenity', 'none', None, 'preserve', 'natural'),
    _image('generic_image', 'Generic image', 'inherit', None, 'preserve', 'tags'),
    _video('minimax_h3', 'MiniMax H3'),
    _video('seedance', 'Seedance'),
    _video('wan', 'Wan'),
    _video('ltx', 'LTX'),
    _video('generic_video', 'Generic video'),
)})


def resolve_prompt_profile(*, executor=None, provider_id=None, family=None, base_model_label=None) -> PromptProfile:
    """Resolve an image profile from model metadata, preferring specific labels."""
    values = [str(getattr(value, 'value', value) or '').strip().casefold().replace('-', '_').replace(' ', '_') for value in (base_model_label, family, provider_id, executor)]
    for value in values:
        if not value:
            continue
        if 'anima' in value:
            return PROMPT_PROFILES['anima']
        if 'novelai' in value or value in {'nai', 'novel_ai'}:
            return PROMPT_PROFILES['novelai']
        if 'illustrious' in value or 'sdxl' in value or 'stable_diffusion_xl' in value:
            return PROMPT_PROFILES['sdxl']
        if 'serenity' in value:
            return PROMPT_PROFILES['moss_serenity']
        if 'moss' in value:
            return PROMPT_PROFILES['moss_image']
        if 'flux' in value:
            return PROMPT_PROFILES['flux']
        if 'qwen' in value:
            return PROMPT_PROFILES['qwen']
        if 'openai' in value:
            return PROMPT_PROFILES['openai_image']
    return PROMPT_PROFILES['generic_image']


def resolve_video_prompt_profile(*, provider=None, workflow=None, family=None) -> PromptProfile:
    """Resolve only recognizable video families from the supplied selection metadata."""
    import re
    for raw in (family, workflow, provider):
        value = str(getattr(raw, 'value', raw) or '').casefold().replace('-', '_').replace(' ', '_')
        if re.search(r'(?<![a-z0-9])minimax_?h3(?=$|[^a-z0-9]|image_to_video|imagetovideo)', value):
            return PROMPT_PROFILES['minimax_h3']
        for name in ('seedance', 'wan', 'ltx'):
            if re.search(r'(?<![a-z0-9])' + name + r'(?=$|[^a-z]|[0-9])', value):
                return PROMPT_PROFILES[name]
    return PROMPT_PROFILES['generic_video']


_WEIGHT_HINTS = {
    'sd': 'weights as (tag:1.2)',
    'novelai': 'weights as 1.2::tag::',
    'none': 'no weight syntax',
    'inherit': 'keep any existing weight syntax',
}
_TEXT_MODE_HINTS = {
    'tags': 'comma-separated tags',
    # 依頼が日本語でも、自然文を学習した画像・動画モデル向けには英語で書かせる。
    'hybrid': 'tags plus short English natural-language phrases',
    'natural': 'English natural-language sentences',
}


def prompt_profile_target_hint(profile_id: str) -> str:
    """Describe a known profile's syntax as provider-facing target context."""
    profile = PROMPT_PROFILES[profile_id]
    rules = [_TEXT_MODE_HINTS[profile.text_mode]]
    if profile.separator_policy == 'strict_comma_space':
        rules.append('separate items with ", "')
    rules.append(_WEIGHT_HINTS[profile.weight_syntax])
    if profile.artist_tag_format:
        rules.append('artist tags as ' + profile.artist_tag_format.format(name='name'))
    if profile.escape_parentheses:
        rules.append(r'escape literal parentheses as \( \)')
    return (
        f'Target {profile.media} model prompt profile (server-resolved; write the prompt for this target): '
        f'{profile.label}. Syntax: {"; ".join(rules)}.'
    )
