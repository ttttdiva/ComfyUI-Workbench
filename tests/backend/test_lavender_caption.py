"""公式nodeの文字列仕様から手書きしたgolden。外部nodeをimport/実行しない。"""

import pytest
from generation_studio.lavender_caption import format_lavender_caption


@pytest.mark.parametrize(("prompt", "rendered_description"), [
    ("  雪の庭 🐈  ", "雪の庭 🐈"),
    ("fox (winter)", r"fox \(winter\)"),
    ("(detail:1.25)", "(detail:1.25)"),
    ("(detail: -.5)", "(detail: -.5)"),
    ("(detail:+2)", "(detail:+2)"),
    ("(detail:1e2)", r"\(detail:1e2\)"),
    ("(detail:1.)", r"\(detail:1.\)"),
    ("(:1.2)", r"\(:1.2\)"),
    ("((winter))", r"\(\(winter\)\)"),
    ("((detail:1.1))", "((detail:1.1))"),
    (r"fox \(winter\)", r"fox \(winter\)"),
    (r"fox \\(winter\\)", r"fox \\(winter\\)"),
    (r"C:\Temp\file", r"C:\Temp\file"),
    ('say "snow"', r'say \"snow\"'),
    ("first\nsecond\tline", r"first\nsecond\tline"),
    ("[detail:1.2] {snow}", "[detail:1.2] {snow}"),
    ("(open (winter)", r"(open \(winter\)"),
    ("close) winter(", "close) winter("),
    ('{"image_description":"fox"}', r'{\"image_description\":\"fox\"}'),
])
def test_caption_matches_reviewed_text_goldens(prompt, rendered_description):
    expected = '{\n  "year": 2025,\n  "preference_level": "best",\n  "image_description": "' + rendered_description + '"\n}'
    assert format_lavender_caption(prompt) == expected


@pytest.mark.parametrize("prompt", ["", " \t\n"])
def test_empty_description_is_omitted(prompt):
    assert format_lavender_caption(prompt) == '{\n  "year": 2025,\n  "preference_level": "best"\n}'


@pytest.mark.parametrize("prompt", [None, 12, "bad\x00value", "a" * 16_001])
def test_invalid_input_is_rejected(prompt):
    with pytest.raises(ValueError, match="invalid"):
        format_lavender_caption(prompt)


def test_large_nested_input_finishes_without_recursive_parsing():
    value = format_lavender_caption("(" * 200 + "winter" + ")" * 200)
    assert r"\(" * 200 + "winter" + r"\)" * 200 in value
