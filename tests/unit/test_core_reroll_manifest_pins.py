"""再実行の子manifestへ画像requestのpinを写す範囲を検証する。"""
from generation_studio.core import _image_manifest_request_pins


def test_reroll_copies_only_manifest_fields_from_image_request():
    request = {
        "purpose": "image_generation", "output_kind": "image", "executor_kind": "comfy",
        "workflow_definition_id": "wfd_abcdefgh", "workflow_definition_hash": "a" * 64,
        "prompt": "p", "image_selection": {"settings": {"seed": 1}},
        "shared_character_pins": [{"revision": 4}],
    }
    pins = _image_manifest_request_pins(request)
    assert pins == {"purpose": "image_generation", "executor_kind": "comfy", "workflow_definition_id": "wfd_abcdefgh", "prompt": "p", "image_selection": {"settings": {"seed": 1}}}
    pins["image_selection"]["settings"]["seed"] = 2
    assert request["image_selection"]["settings"]["seed"] == 1
