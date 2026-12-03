"""Tests for Prompt Shortcode Dictionary & Expansion Engine.

Task: d98351cf-0c7e-490e-8b4d-956df5d6d574
Contracts:
- 一般非性的成人創作 fixture のみ (旅装、騎士甲冑、古城の夜、魔法使いのローブなど)
- 既存 ComfyUI タグ (<lora:...>, <hypernet:...>, <embedding:...>) の誤置換防止
- エスケープ、再帰、循環参照 (cycle) 検知、解決順序 (selection > model_family > default)
- 未定義 shortcode 追跡、Unicode、空文字、DTO serialization
- Pydantic v2 厳格バリデーション: enabled="false" パース、不正エントリ拒否、NFC衝突検知、深度・総展開数上限
- Regression: 非canonical mapkeyの正規化保存とexpand解決、rawkeyと内部key不一致のrename禁止
"""

from __future__ import annotations

import json
import pytest
from pydantic import ValidationError

from packages.generation_studio.prompt_shortcodes import (
    MAX_SHORTCODE_DEPTH_LIMIT,
    MAX_TOTAL_EXPANSIONS_LIMIT,
    ShortcodeDictionary,
    ShortcodeEntry,
    ShortcodeExpansionContext,
    ShortcodeExpansionResult,
    build_shortcode_dictionary_from_dict,
    expand_prompt_shortcodes,
)


@pytest.fixture
def fantasy_dictionary() -> ShortcodeDictionary:
    """一般非性的成人創作用のテスト辞書."""
    raw_data = {
        "dictionary_id": "fantasy_creative_v1",
        "revision": 3,
        "metadata": {"author": "Studio Creative Team", "genre": "fantasy"},
        "entries": [
            {
                "key": "旅装",
                "default_tags": "traveling cloak, sturdy leather boots, traveler backpack",
                "model_family_tags": {
                    "sdxl": "detailed traveler cloak, fine leather boots, durable travel pack",
                    "flux": "cinematic traveling cloak, photorealistic leather boots, weathered backpack",
                    "illustrious": "anime traveling cloak, fantasy boots, adventurer bag",
                },
                "selection_tags": {
                    "winter": "fur-lined heavy winter cloak, snow boots, woolen scarf",
                    "desert": "lightweight linen cloak, desert boots, protective headwrap",
                },
                "category": "outfit",
                "description": "放浪の旅人の旅装一式",
            },
            {
                "key": "騎士甲冑",
                "default_tags": "ornate plate armor, silver gauntlets, royal crest breastplate",
                "model_family_tags": {
                    "flux": "masterpiece polished steel plate armor, intricate silver engravings",
                },
                "category": "outfit",
            },
            {
                "key": "夜の古城",
                "default_tags": "ancient stone castle under starry night, crescent moon, soft torchlight",
                "category": "environment",
            },
            {
                "key": "魔法使いのローブ",
                "default_tags": "deep blue enchanted robe, silver mystical runes, <魔法の杖>",
                "category": "outfit",
            },
            {
                "key": "魔法の杖",
                "default_tags": "carved wooden staff, glowing crystalline core",
                "category": "prop",
            },
            {
                "key": "革のブーツ",
                "default_tags": "brown leather boots with bronze buckles",
                "category": "outfit",
            },
            {
                "key": "disabled_item",
                "default_tags": "should never be rendered",
                "enabled": False,
            },
            # 循環参照テスト用エントリ
            {
                "key": "cycle_a",
                "default_tags": "prefix <cycle_b> suffix",
            },
            {
                "key": "cycle_b",
                "default_tags": "inner <cycle_a> inner",
            },
        ],
    }
    return build_shortcode_dictionary_from_dict(raw_data)


def test_basic_default_expansion(fantasy_dictionary: ShortcodeDictionary) -> None:
    """基本展開: selectionやmodel_familyの指定がない場合、default_tagsが展開されること."""
    prompt = "1girl, solo, <旅装>, standing in <夜の古城>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    expected = (
        "1girl, solo, traveling cloak, sturdy leather boots, traveler backpack, "
        "standing in ancient stone castle under starry night, crescent moon, soft torchlight"
    )
    assert result.expanded_prompt == expected
    assert result.dictionary_id == "fantasy_creative_v1"
    assert result.dictionary_revision == 3
    assert result.dictionary_revision_str == "fantasy_creative_v1@rev3"
    assert len(result.trace) == 2
    assert result.trace[0].shortcode_key == "旅装"
    assert result.trace[0].resolution_source == "default"
    assert result.trace[1].shortcode_key == "夜の古城"
    assert result.trace[1].resolution_source == "default"
    assert result.unresolved_shortcodes == []
    assert result.cycle_detected_keys == []


def test_model_family_expansion(fantasy_dictionary: ShortcodeDictionary) -> None:
    """model_familyに応じたタグ切り替えの検証."""
    prompt = "portrait of female warrior, <旅装>, dramatic lighting"
    ctx = ShortcodeExpansionContext(model_family="flux")
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary, context=ctx)

    assert "cinematic traveling cloak, photorealistic leather boots, weathered backpack" in result.expanded_prompt
    assert len(result.trace) == 1
    assert result.trace[0].resolution_source == "model_family"


def test_selection_expansion(fantasy_dictionary: ShortcodeDictionary) -> None:
    """selectionsに応じた個別バリエーション切り替えの検証."""
    prompt = "heroine, <旅装>, snowy mountains"
    ctx = ShortcodeExpansionContext(selections={"旅装": "winter"})
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary, context=ctx)

    assert "fur-lined heavy winter cloak, snow boots, woolen scarf" in result.expanded_prompt
    assert len(result.trace) == 1
    assert result.trace[0].resolution_source == "selection"
    assert result.trace[0].selection_key == "winter"


def test_resolution_precedence_selection_over_model_family(fantasy_dictionary: ShortcodeDictionary) -> None:
    """優先度検証: selection > model_family > default."""
    prompt = "heroine, <旅装>"
    ctx = ShortcodeExpansionContext(
        model_family="sdxl",
        selections={"旅装": "winter"},
    )
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary, context=ctx)

    # selection が model_family より優先される
    assert "fur-lined heavy winter cloak, snow boots, woolen scarf" in result.expanded_prompt
    assert result.trace[0].resolution_source == "selection"

    # selection に存在しない選択肢の場合は model_family にフォールバック
    ctx_fallback = ShortcodeExpansionContext(
        model_family="sdxl",
        selections={"旅装": "non_existent_season"},
    )
    result_fb = expand_prompt_shortcodes(prompt, fantasy_dictionary, context=ctx_fallback)
    assert "detailed traveler cloak, fine leather boots, durable travel pack" in result_fb.expanded_prompt
    assert result_fb.trace[0].resolution_source == "model_family"


def test_comfyui_special_tags_preserved(fantasy_dictionary: ShortcodeDictionary) -> None:
    """ComfyUI特殊タグ (<lora:...>, <hypernet:...>, <embedding:...>) が絶対に誤置換されないこと."""
    prompt = (
        "masterpiece, <lora:fantasy_armor:0.8>, female knight, <騎士甲冑>, "
        "<lora:face_detail:0.6:0.9>, <hypernet:sharp:1.0>, <embedding:fast_negative_v2>"
    )
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    # ComfyUI 特殊タグはそのまま保持される
    assert "<lora:fantasy_armor:0.8>" in result.expanded_prompt
    assert "<lora:face_detail:0.6:0.9>" in result.expanded_prompt
    assert "<hypernet:sharp:1.0>" in result.expanded_prompt
    assert "<embedding:fast_negative_v2>" in result.expanded_prompt

    # shortcode のみが置換されている
    assert "ornate plate armor, silver gauntlets, royal crest breastplate" in result.expanded_prompt
    assert "<騎士甲冑>" not in result.expanded_prompt

    # unresolved に ComfyUI タグが入っていないこと
    assert result.unresolved_shortcodes == []


def test_escape_syntax(fantasy_dictionary: ShortcodeDictionary) -> None:
    """エスケープ構文 (\\<key>) の検証."""
    prompt = r"show raw token: \<旅装> and normal <夜の古城>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    assert "<旅装>" in result.expanded_prompt
    assert "traveling cloak" not in result.expanded_prompt
    assert "ancient stone castle" in result.expanded_prompt
    assert len(result.trace) == 1
    assert result.trace[0].shortcode_key == "夜の古城"

    prompt_even = r"escaped slash: \\<夜の古城>"
    result_even = expand_prompt_shortcodes(prompt_even, fantasy_dictionary)
    assert r"\ancient stone castle" in result_even.expanded_prompt


def test_recursive_expansion(fantasy_dictionary: ShortcodeDictionary) -> None:
    """再帰展開: タグの展開結果に別のタグが含まれている場合の多段展開."""
    prompt = "archmage, <魔法使いのローブ>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    assert "deep blue enchanted robe, silver mystical runes, carved wooden staff, glowing crystalline core" in result.expanded_prompt
    assert len(result.trace) == 2
    assert result.trace[0].shortcode_key == "魔法使いのローブ"
    assert result.trace[0].depth == 0
    assert result.trace[1].shortcode_key == "魔法の杖"
    assert result.trace[1].depth == 1


def test_cycle_detection(fantasy_dictionary: ShortcodeDictionary) -> None:
    """循環参照 (Cycle) 検知: 無限ループに陥らず安全に停止すること."""
    prompt = "test cycle: <cycle_a>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    assert "cycle_a" in result.cycle_detected_keys
    assert result.expanded_prompt is not None


def test_max_depth_exceeded(fantasy_dictionary: ShortcodeDictionary) -> None:
    """再帰深度上限 (max_depth) の安全停止."""
    prompt = "test depth: <魔法使いのローブ>"
    ctx = ShortcodeExpansionContext(max_depth=1)
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary, context=ctx)

    assert "魔法の杖" in result.depth_exceeded_keys
    assert "<魔法の杖>" in result.expanded_prompt


def test_unresolved_shortcodes(fantasy_dictionary: ShortcodeDictionary) -> None:
    """未定義 shortcode の追跡と保持 / 削除."""
    prompt = "hero, <旅装>, holding <伝説の聖剣>, in <unknown_place>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    assert result.unresolved_shortcodes == ["伝説の聖剣", "unknown_place"]
    assert "<伝説の聖剣>" in result.expanded_prompt
    assert "<unknown_place>" in result.expanded_prompt

    ctx = ShortcodeExpansionContext(preserve_unresolved=False)
    result_stripped = expand_prompt_shortcodes(prompt, fantasy_dictionary, context=ctx)
    assert "<伝説の聖剣>" not in result_stripped.expanded_prompt
    assert "<unknown_place>" not in result_stripped.expanded_prompt


def test_disabled_entry(fantasy_dictionary: ShortcodeDictionary) -> None:
    """無効化された shortcode (enabled=False) の扱い."""
    prompt = "item: <disabled_item>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    assert "should never be rendered" not in result.expanded_prompt
    assert len(result.trace) == 1
    assert result.trace[0].resolution_source == "disabled"


def test_empty_and_plain_prompts(fantasy_dictionary: ShortcodeDictionary) -> None:
    """空プロンプト、空白のみ、タグを含まないプロンプトの不変性."""
    assert expand_prompt_shortcodes("", fantasy_dictionary).expanded_prompt == ""
    assert expand_prompt_shortcodes("   ", fantasy_dictionary).expanded_prompt == "   "
    plain = "simple prompt without any tags, 1girl, masterpiece"
    res_plain = expand_prompt_shortcodes(plain, fantasy_dictionary)
    assert res_plain.expanded_prompt == plain
    assert len(res_plain.trace) == 0


def test_unicode_normalization_and_keys(fantasy_dictionary: ShortcodeDictionary) -> None:
    """Unicode 文字列 (日本語、漢字、ひらがな、絵文字等) の正常展開."""
    prompt = "勇者の冒険: <旅装> 🛡️"
    res = expand_prompt_shortcodes(prompt, fantasy_dictionary)
    assert "traveling cloak" in res.expanded_prompt
    assert "🛡️" in res.expanded_prompt


def test_dto_json_roundtrip(fantasy_dictionary: ShortcodeDictionary) -> None:
    """DTO の Pydantic v2 JSON serialization / deserialization roundtrip 検証."""
    prompt = "hero, <旅装>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    json_str = result.model_dump_json()
    data = json.loads(json_str)
    reconstructed = ShortcodeExpansionResult.model_validate(data)

    assert reconstructed.original_prompt == result.original_prompt
    assert reconstructed.expanded_prompt == result.expanded_prompt
    assert reconstructed.dictionary_id == result.dictionary_id
    assert len(reconstructed.trace) == len(result.trace)


def test_dictionary_from_mapping_entries() -> None:
    """entries が dict (mapping) 形式で渡された場合のファクトリ検証."""
    data = {
        "dictionary_id": "dict_mapping_v1",
        "revision": 2,
        "entries": {
            "騎士甲冑": {
                "default_tags": "silver armor, shining breastplate",
                "category": "outfit",
            }
        },
    }
    d = build_shortcode_dictionary_from_dict(data)
    assert "騎士甲冑" in d.entries
    entry = d.entries["騎士甲冑"]
    assert entry.default_tags == "silver armor, shining breastplate"
    assert entry.category == "outfit"


def test_repeated_and_adjacent_shortcodes(fantasy_dictionary: ShortcodeDictionary) -> None:
    """プロンプト内に同一shortcodeが複数回出現、または隣接して出現する場合."""
    prompt = "<旅装>, <旅装><夜の古城>"
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary)

    travel_tags = "traveling cloak, sturdy leather boots, traveler backpack"
    castle_tags = "ancient stone castle under starry night, crescent moon, soft torchlight"
    expected = f"{travel_tags}, {travel_tags}{castle_tags}"
    assert result.expanded_prompt == expected
    assert len(result.trace) == 3


def test_case_insensitive_model_family(fantasy_dictionary: ShortcodeDictionary) -> None:
    """model_family の大文字・小文字および空白を正規化して一致させること."""
    prompt = "<旅装>"
    ctx = ShortcodeExpansionContext(model_family="  FLUX  ")
    result = expand_prompt_shortcodes(prompt, fantasy_dictionary, context=ctx)

    assert "cinematic traveling cloak" in result.expanded_prompt
    assert result.trace[0].resolution_source == "model_family"


# ---------------------------------------------------------------------------
# 改善検証テスト (Pydanticバリデーション、enabled文字列、衝突検知、上限)
# ---------------------------------------------------------------------------


def test_enabled_string_false_properly_parsed() -> None:
    """enabled='false' や 'no' が文字列で渡された場合、Pydanticにより正しくFalseに解釈されること."""
    data = {
        "dictionary_id": "test_enabled",
        "entries": [
            {
                "key": "test_tag",
                "default_tags": "should be disabled",
                "enabled": "false",  # 文字列の 'false'
            }
        ],
    }
    d = build_shortcode_dictionary_from_dict(data)
    assert d.entries["test_tag"].enabled is False

    res = expand_prompt_shortcodes("<test_tag>", d)
    assert "should be disabled" not in res.expanded_prompt
    assert res.trace[0].resolution_source == "disabled"


def test_invalid_entries_raise_validation_error() -> None:
    """不正なエントリ（非マッピング、必須欠落、無効型）を黙ってdropせずPydantic ValidationErrorを送出すること."""
    data_bad_item = {
        "dictionary_id": "test_bad",
        "entries": ["not_a_dict"],
    }
    with pytest.raises((ValueError, ValidationError)):
        build_shortcode_dictionary_from_dict(data_bad_item)

    data_missing_field = {
        "dictionary_id": "test_bad",
        "entries": [{"key": "tag1"}],  # default_tags missing
    }
    with pytest.raises(ValidationError):
        build_shortcode_dictionary_from_dict(data_missing_field)

    with pytest.raises(ValueError):
        build_shortcode_dictionary_from_dict({"entries": 12345})


def test_key_validation_and_nfc_collisions() -> None:
    """キーの制約（コロン禁止、空文字禁止）および NFC 衝突の厳格検知."""
    with pytest.raises(ValidationError):
        ShortcodeEntry(key="lora:custom", default_tags="tags")

    with pytest.raises(ValidationError):
        ShortcodeEntry(key="<tag>", default_tags="tags")

    with pytest.raises(ValidationError):
        ShortcodeEntry(key="   ", default_tags="tags")

    # シーケンス内の重複キー
    data_dup = {
        "entries": [
            {"key": "same_key", "default_tags": "first"},
            {"key": "same_key", "default_tags": "second"},
        ]
    }
    with pytest.raises(ValueError):
        build_shortcode_dictionary_from_dict(data_dup)


def test_context_limits_and_recursion_protection() -> None:
    """max_depth や revision の境界検証および指数展開防止."""
    with pytest.raises(ValidationError):
        ShortcodeExpansionContext(max_depth=0)

    with pytest.raises(ValidationError):
        ShortcodeExpansionContext(max_depth=MAX_SHORTCODE_DEPTH_LIMIT + 1)

    with pytest.raises(ValidationError):
        ShortcodeDictionary(revision=0)

    exp_dict = build_shortcode_dictionary_from_dict({
        "entries": [
            {"key": "tree_a", "default_tags": "<tree_b> <tree_b>"},
            {"key": "tree_b", "default_tags": "<tree_c> <tree_c>"},
            {"key": "tree_c", "default_tags": "leaf"},
        ]
    })
    ctx = ShortcodeExpansionContext(max_total_expansions=3)
    res = expand_prompt_shortcodes("<tree_a>", exp_dict, context=ctx)
    assert res.expansion_limit_exceeded is True


# ---------------------------------------------------------------------------
# Regression Tests for Key Consistency & Factory Rename Prevention
# ---------------------------------------------------------------------------


def test_regression_1_non_canonical_mapkey_normalized_and_resolved() -> None:
    """Regression 1: 非canonicalな空白付きmapping keyでも正規化保存され、expand("<旅装>")で未解決にならず正常解決されること."""
    # 1. 直DTO入力での検証: mapping key に空白 " 旅装 " があっても、正規化 "旅装" として entries に格納される
    entry = ShortcodeEntry(key="旅装", default_tags="traveler cloak")
    d_dto = ShortcodeDictionary(entries={" 旅装 ": entry})
    assert "旅装" in d_dto.entries
    assert " 旅装 " not in d_dto.entries
    res_dto = expand_prompt_shortcodes("<旅装>", d_dto)
    assert "traveler cloak" in res_dto.expanded_prompt
    assert len(res_dto.unresolved_shortcodes) == 0

    # 2. factory入力での検証: entries mapping の key が " 旅装 " でも同様に正規化保存・展開解決される
    raw_data = {
        "entries": {
            " 旅装 ": {
                "key": "旅装",
                "default_tags": "traveler cloak",
            }
        }
    }
    d_factory = build_shortcode_dictionary_from_dict(raw_data)
    assert "旅装" in d_factory.entries
    res_factory = expand_prompt_shortcodes("<旅装>", d_factory)
    assert "traveler cloak" in res_factory.expanded_prompt
    assert len(res_factory.unresolved_shortcodes) == 0


def test_regression_2_factory_and_dto_reject_key_mismatch_without_silent_rename() -> None:
    """Regression 2: mapping key と明示 entry.key が不一致の場合、黙って rename せず明示拒否 (ValueError) すること."""
    # 1. factory: mapping key="keyA", payload.key="keyB" の不一致
    bad_factory_data = {
        "entries": {
            "keyA": {
                "key": "keyB",
                "default_tags": "some tags",
            }
        }
    }
    with pytest.raises(ValueError) as exc1:
        build_shortcode_dictionary_from_dict(bad_factory_data)
    assert "does not match" in str(exc1.value)

    # 2. 直DTO: mapping key="keyA", entry.key="keyB" の不一致
    with pytest.raises((ValueError, ValidationError)) as exc2:
        ShortcodeDictionary(
            entries={"keyA": ShortcodeEntry(key="keyB", default_tags="some tags")}
        )
    assert "does not match" in str(exc2.value)
