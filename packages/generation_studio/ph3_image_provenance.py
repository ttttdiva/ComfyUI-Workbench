"""P-H3-Image の実 prompt と固定 recipe の実行記録。"""
from __future__ import annotations
from collections.abc import Mapping
from typing import Any
import re
from .ph3_image_profiles import PH3_IMAGE_ASSETS, PH3_IMAGE_REVISION, PH3_IMAGE_SIGMAS, normalize_ph3_image_settings

class Ph3ImageCaptureError(ValueError):
    code = 'ph3_prompt_capture_missing'


def capture_ph3_image_provenance(history: Mapping[str, Any], request: Mapping[str, Any], *, prompt_id: str) -> dict[str, Any]:
    selection = request.get('image_selection') or {}
    settings = {**(selection.get('settings') or {}), **(request.get('settings') or {})}
    settings.pop('auto_mosaic_enabled', None)
    normalized = normalize_ph3_image_settings(settings)
    enabled = normalized['prompt_upsampling_enabled']
    row = history.get(prompt_id, history)
    outputs = row.get('outputs', {}) if isinstance(row, Mapping) else {}
    capture = outputs.get('80', {}) if isinstance(outputs, Mapping) else {}
    text = capture.get('text') if isinstance(capture, Mapping) else None
    if isinstance(text, list) and len(text)==1:
        text=text[0]
    if not isinstance(text,str) or not text.strip():
        raise Ph3ImageCaptureError('P-H3-Image actual conditioning prompt receipt is missing')
    original = str(request.get('prompt') or '')
    if not enabled and text != original:
        raise Ph3ImageCaptureError('P-H3-Image disabled upsampler receipt differs from original prompt')
    assets = tuple(request.get('input_asset_ids') or ())
    actual_conditioning = text
    if assets:
        actual_conditioning = text.strip() if re.match(r'\s*(Edit <Picture \d+>|subject_definitions:)', text) else 'Edit <Picture 1>. ' + text
    return {
        'schema_version': 1, 'model_revision': PH3_IMAGE_REVISION,
        'expected_model_sha256': {key: value[4] for key,value in PH3_IMAGE_ASSETS.items()},
        'sampler': 'euler', 'steps': 8, 'sigmas': PH3_IMAGE_SIGMAS,
        'prompt_upsampling_enabled': enabled, 'prompt_capture_status': 'captured',
        'original_prompt': original, 'upsampler_output': text if enabled else None,
        'prompt_node_output': text, 'actual_prompt': actual_conditioning, 'prompt_id': prompt_id,
        'reference_asset_ids': list(assets),
        'input_roles': [{'asset_id': asset, 'role':'edit_source' if i==0 else 'reference', 'position':i} for i,asset in enumerate(assets)],
        'settings': {key:normalized[key] for key in ('width','height','seed')},
    }
