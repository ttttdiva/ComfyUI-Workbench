"""キャラクター候補の純粋パーサー境界・互換性の検証。"""

from __future__ import annotations

import copy
import hashlib
import json
import socket

import pytest
from generation_studio.character_catalog_import import (
    MAX_IMPORT_BYTES,
    MAX_IMPORT_CANDIDATES,
    parse_catalog_import,
    validate_catalog_tag,
)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def denied(*args, **kwargs):
        raise AssertionError("候補解析は通信してはいけません。")

    monkeypatch.setattr(socket, "create_connection", denied)
    monkeypatch.setattr(socket.socket, "connect", denied)


@pytest.fixture
def candidate_json():
    return {
        "source": "danbooru",
        "fetched_at": "2026-10-13T00:00:00+00:00",
        "work": {
            "danbooru_tag": "vocaloid",
            "nai_tag": "vocaloid",
            "post_count": 900,
            "doc_id": "w_vocaloid",
        },
        "params": {"min_count": 10, "min_overlap": 0.5, "limit": 100},
        "characters": [
            {
                "danbooru_tag": "hatsune_miku",
                "nai_tag": "hatsune miku",
                "post_count": 800,
                "overlap": 0.9,
                "doc_id": "c_hatsune_miku",
            }
        ],
        "excluded_low_overlap": [
            {
                "danbooru_tag": "other_character",
                "post_count": 100,
                "overlap": 0.1,
            }
        ],
    }


@pytest.fixture
def legacy_export():
    return {
        "works": [
            {
                "id": "w_source",
                "category": "game",
                "name": "作品の日本語名",
                "tag": "my_work",
                "createdAt": "2026-10-13T00:00:00Z",
            }
        ],
        "characters": [
            {
                "id": "c_source",
                "workId": "w_source",
                "name": "初音ミク",
                "tag": "hatsune_miku",
                "fav": 5,
                "age": 5,
                "danbooruCount": 800,
                "memo": "旧メモ",
                "createdAt": "2026-10-13T00:00:00Z",
            }
        ],
    }


def parse(data, format="candidate_json"):
    return parse_catalog_import(json.dumps(data, ensure_ascii=False), format)


def assert_invalid(result, field=None):
    assert result["errors"]
    assert result["works"] == []
    assert result["candidates"] == []
    assert "works" not in result["source_evidence"]
    assert "candidates" not in result["source_evidence"]
    if field:
        assert any(field in message for message in result["errors"])


def test_candidate_json_preserves_tags_evidence_and_review_selection(candidate_json):
    content = json.dumps(candidate_json, ensure_ascii=False)
    result = parse_catalog_import(content, "candidate_json")
    assert result["errors"] == []
    assert len(result["works"]) == 1
    selected, excluded = result["candidates"]
    assert selected["canonical_tag"] == "hatsune_miku"
    assert selected["name"] == "hatsune miku"
    assert selected["ja_aliases"] == []  # 未提供の日本語名は作らない。
    assert selected["selected_by_default"] is True
    assert selected["overlap"] == 0.9
    assert excluded["selected_by_default"] is False
    assert result["works"][0]["work_key"] == selected["work_key"]
    evidence = result["source_evidence"]
    assert evidence["sha256"] == hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert evidence["byte_length"] == len(content.encode("utf-8"))
    assert evidence["params"] == candidate_json["params"]
    assert evidence["candidates"][selected["candidate_id"]][0]["nai_tag"] == "hatsune miku"
    assert any("excluded_low_overlap" in warning for warning in result["warnings"])


def test_legacy_preserves_japanese_names_without_mapping_favorite_or_age(legacy_export):
    result = parse(legacy_export, "legacy_export")
    assert result["errors"] == []
    work = result["works"][0]
    candidate = result["candidates"][0]
    assert work["name"] == "作品の日本語名"
    assert work["category"] == "game"
    assert candidate["name"] == "初音ミク"
    assert candidate["ja_aliases"] == ["初音ミク"]
    assert candidate["post_count"] == 800
    assert candidate["overlap"] is None
    assert candidate["selected_by_default"] is True
    assert not {"fav", "age", "favorite", "memo", "createdAt"} & candidate.keys()
    assert "fav, age" in " ".join(result["warnings"])
    assert "旧メモ" not in json.dumps(result, ensure_ascii=False)
    assert all("fav" not in value for value in result["source_evidence"]["candidates"].values())


def test_explicit_japanese_names_and_aliases_are_preserved(candidate_json):
    candidate_json["work"]["name"] = "ボーカロイド"
    candidate_json["characters"][0].update(
        {
            "name": "初音ミク",
            "ja_name": "ミク",
            "ja_aliases": ["はつねみく", "初音ミク", "はつねみく"],
        }
    )
    result = parse(candidate_json)
    assert result["errors"] == []
    assert result["works"][0]["name"] == "ボーカロイド"
    assert result["candidates"][0]["ja_aliases"] == ["はつねみく", "初音ミク", "ミク"]


def test_identity_is_stable_across_reordering_metadata_and_lossy_source_ids(candidate_json):
    candidate_json["characters"] = [
        {"danbooru_tag": "alice_(one)", "post_count": 2, "overlap": 0.7, "doc_id": "c_same"},
        {"danbooru_tag": "alice__one_", "post_count": 3, "overlap": 0.8, "doc_id": "c_same"},
        {"danbooru_tag": "a-b", "post_count": 3, "overlap": 0.8},
        {"danbooru_tag": "a_b", "post_count": 3, "overlap": 0.8},
        {"danbooru_tag": "あいう", "post_count": 3, "overlap": 0.8},
        {"danbooru_tag": "えおか", "post_count": 3, "overlap": 0.8},
    ]
    first = parse(candidate_json)
    candidate_json["characters"].reverse()
    for row in candidate_json["characters"]:
        row["post_count"] += 1
        row["doc_id"] = "changed"
    candidate_json["fetched_at"] = "2026-10-14T00:00:00Z"
    second = parse(candidate_json)
    assert first["errors"] == second["errors"] == []
    ids = {row["canonical_tag"]: row["candidate_id"] for row in first["candidates"]}
    assert len(set(ids.values())) == len(ids)
    assert ids == {row["canonical_tag"]: row["candidate_id"] for row in second["candidates"]}


def test_identity_matches_across_formats_and_display_changes(candidate_json, legacy_export):
    legacy_export["works"][0]["tag"] = "VOCALOID"
    legacy_export["characters"][0]["tag"] = "Hatsune Miku"
    first = parse(candidate_json)["candidates"][0]
    second = parse(legacy_export, "legacy_export")["candidates"][0]
    assert first["candidate_id"] == second["candidate_id"]
    assert first["work_key"] == second["work_key"]


def test_blank_legacy_work_tags_use_original_ids_without_slug_collisions(legacy_export):
    first = legacy_export["works"][0]
    first.update({"tag": "", "id": "a-b"})
    second = {**first, "id": "a_b"}
    legacy_export["works"].append(second)
    legacy_export["characters"][0]["workId"] = "a-b"
    result = parse(legacy_export, "legacy_export")
    assert result["errors"] == []
    assert len({work["work_key"] for work in result["works"]}) == 2
    assert all(work["canonical_tag"] == "" for work in result["works"])


@pytest.mark.parametrize(
    "tag",
    [
        "one,two",
        "one，two",
        "one\n two",
        "one\t two",
        "one\x00two",
        "one\u200btwo",
        "../relative",
        "/absolute/path",
        "C:\\models\\character",
        "https://example.test/tag",
        "file:///model",
        "{{character}}",
        "${character}",
        "<lora:character:1>",
        "[character]",
        "{% character %}",
        "__import__('os')",
        "character|background",
        "character;stop",
        "character::1.5",
        "{{ｃｈａｒ}}",
        "｛｛character｝｝",
        "character%2ctwo",
        "..",
        "()",
        "sk-1234567890abcdefghij",
        "ghp_1234567890abcdefghij",
        "github_pat_1234567890abcdefghij",
        "xoxb-1234567890abcdefghij",
        "AKIA1234567890ABCDEF",
        "password=credential",
        "Bearer abcdefghijklmnop",
        " ",
        "hf_1234567890abcdefghijklm",
        "sta_1234567890abcdefghijklm",
        "__character__",
    ],
)
def test_unsafe_tags_are_rejected_without_echoing_values(candidate_json, tag):
    candidate_json["characters"][0]["danbooru_tag"] = tag
    result = parse(candidate_json)
    assert_invalid(result, "characters[0].danbooru_tag")
    if tag.strip():
        assert tag not in " ".join(result["errors"])


@pytest.mark.parametrize(
    "tag, expected",
    [
        ("Alice_(Wonderland)", "alice_(wonderland)"),
        (" Hatsune Miku ", "hatsune_miku"),
        ("日本語のタグ", "日本語のタグ"),
        ("saber_(fate/stay_night)", "saber_(fate/stay_night)"),
        ("jeanne_d'arc_(alter)", "jeanne_d'arc_(alter)"),
        ("fate-grand_order", "fate-grand_order"),
    ],
)
def test_single_tag_validation_allows_literal_parentheses(tag, expected):
    if expected is None:
        with pytest.raises(ValueError):
            validate_catalog_tag(tag)
    else:
        assert validate_catalog_tag(tag) == expected


@pytest.mark.parametrize("value", [True, False, -1, 1.0, "10", None, 1_000_000_001])
def test_candidate_post_count_requires_exact_bounded_integer(candidate_json, value):
    candidate_json["characters"][0]["post_count"] = value
    assert_invalid(parse(candidate_json), "post_count")


@pytest.mark.parametrize("value", [True, False, -0.1, 1.1, "0.5", None])
def test_overlap_requires_exact_finite_number_in_range(candidate_json, value):
    candidate_json["characters"][0]["overlap"] = value
    assert_invalid(parse(candidate_json), "overlap")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_json_is_rejected_even_in_unknown_fields(candidate_json, value):
    candidate_json["extra"] = value
    assert_invalid(parse(candidate_json), "JSON")


def test_json_exponent_overflow_is_rejected(candidate_json):
    content = json.dumps(candidate_json).replace('"overlap": 0.9', '"overlap": 1e9999')
    assert_invalid(parse_catalog_import(content, "candidate_json"), "JSON")


@pytest.mark.parametrize(
    "field, value",
    [
        ("min_count", True),
        ("min_count", -1),
        ("limit", 0),
        ("limit", False),
        ("min_overlap", True),
        ("min_overlap", 1.1),
    ],
)
def test_params_are_validated(candidate_json, field, value):
    candidate_json["params"][field] = value
    assert_invalid(parse(candidate_json), f"params.{field}")


def test_numeric_boundaries(candidate_json):
    candidate_json["characters"][0].update({"post_count": 0, "overlap": 1})
    candidate_json["excluded_low_overlap"][0].update({"post_count": 1_000_000_000, "overlap": 0})
    assert parse(candidate_json)["errors"] == []


def test_identical_candidates_dedupe_and_excluded_copy_remains_unselected(candidate_json):
    source = candidate_json["characters"][0]
    candidate_json["characters"].append(copy.deepcopy(source))
    candidate_json["excluded_low_overlap"] = [copy.deepcopy(source)]
    result = parse(candidate_json)
    assert result["errors"] == []
    assert len(result["candidates"]) == 1
    candidate = result["candidates"][0]
    assert candidate["selected_by_default"] is False
    assert len(result["source_evidence"]["candidates"][candidate["candidate_id"]]) == 3
    assert result["warnings"]


def test_conflicting_duplicate_is_atomic_error(candidate_json):
    candidate_json["characters"].append({**candidate_json["characters"][0], "post_count": 100})
    assert_invalid(parse(candidate_json), "characters[1]")


def test_duplicate_aliases_are_merged(candidate_json):
    candidate_json["characters"][0]["ja_aliases"] = ["ミク"]
    candidate_json["characters"].append(
        {**candidate_json["characters"][0], "ja_aliases": ["初音ミク"]}
    )
    result = parse(candidate_json)
    assert result["errors"] == []
    assert result["candidates"][0]["ja_aliases"] == ["ミク", "初音ミク"]


def test_orphan_character_rejects_whole_import(legacy_export):
    legacy_export["characters"].append({**legacy_export["characters"][0], "workId": "missing"})
    assert_invalid(parse(legacy_export, "legacy_export"), "characters[1].workId")


def test_duplicate_legacy_source_id_cannot_retarget_work(legacy_export):
    legacy_export["works"].append({**legacy_export["works"][0], "tag": "different_work"})
    assert_invalid(parse(legacy_export, "legacy_export"), "works[1]")


def test_duplicate_legacy_character_id_cannot_retarget_tag(legacy_export):
    legacy_export["characters"].append({**legacy_export["characters"][0], "tag": "other_character"})
    assert_invalid(parse(legacy_export, "legacy_export"), "characters[1]")


def test_equivalent_legacy_works_and_characters_dedupe(legacy_export):
    legacy_export["works"].append({**legacy_export["works"][0], "id": "another_work_id"})
    legacy_export["characters"].append(
        {
            **legacy_export["characters"][0],
            "id": "another_character_id",
            "workId": "another_work_id",
        }
    )
    result = parse(legacy_export, "legacy_export")
    assert result["errors"] == []
    assert len(result["works"]) == len(result["candidates"]) == 1


def test_different_work_same_character_gets_distinct_identity(legacy_export):
    legacy_export["works"].append(
        {**legacy_export["works"][0], "id": "second", "tag": "second_work"}
    )
    legacy_export["characters"].append(
        {
            **legacy_export["characters"][0],
            "id": "second",
            "workId": "second",
        }
    )
    result = parse(legacy_export, "legacy_export")
    assert result["errors"] == []
    assert len({row["candidate_id"] for row in result["candidates"]}) == 2


@pytest.mark.parametrize("value", [True, -1, 1.5, "10"])
def test_legacy_count_rejects_bool_coercion_and_invalid_numbers(legacy_export, value):
    legacy_export["characters"][0]["danbooruCount"] = value
    assert_invalid(parse(legacy_export, "legacy_export"), "danbooruCount")


def test_legacy_missing_or_null_count_remains_unknown(legacy_export):
    legacy_export["characters"][0].pop("danbooruCount")
    result = parse(legacy_export, "legacy_export")
    assert result["errors"] == []
    assert result["candidates"][0]["post_count"] is None
    candidate = result["candidates"][0]
    assert (
        result["source_evidence"]["candidates"][candidate["candidate_id"]][0]["danbooruCount"]
        is None
    )


@pytest.mark.parametrize("field", ["name", "tag"])
def test_legacy_character_name_and_tag_cannot_be_blank(legacy_export, field):
    legacy_export["characters"][0][field] = ""
    assert_invalid(parse(legacy_export, "legacy_export"), field)


def test_favorite5_age5_are_never_mapped(candidate_json):
    candidate_json["characters"][0].update({"favorite5": 5, "age5": 3, "favorite": True})
    result = parse(candidate_json)
    assert result["errors"] == []
    assert not {"favorite5", "age5", "favorite"} & result["candidates"][0].keys()
    assert "favorite5, age5, favorite" in " ".join(result["warnings"])


def test_source_evidence_is_allowlisted(candidate_json):
    candidate_json["params"]["unknown"] = {"private": "do-not-copy"}
    candidate_json["characters"][0]["arbitrary"] = "do-not-copy"
    result = parse(candidate_json)
    assert result["errors"] == []
    assert "do-not-copy" not in json.dumps(result)


def test_utf8_byte_limit_is_not_character_limit(candidate_json):
    content = json.dumps(candidate_json) + " " * MAX_IMPORT_BYTES
    assert_invalid(parse_catalog_import(content, "candidate_json"), "2 MiB")
    content = '{"x":"' + "あ" * (MAX_IMPORT_BYTES // 3 + 1) + '"}'
    assert len(content) < MAX_IMPORT_BYTES
    assert_invalid(parse_catalog_import(content, "candidate_json"), "2 MiB")


def test_exact_byte_limit_is_accepted(candidate_json):
    content = json.dumps(candidate_json)
    content += " " * (MAX_IMPORT_BYTES - len(content.encode("utf-8")))
    assert parse_catalog_import(content, "candidate_json")["errors"] == []


def test_candidate_limit_counts_excluded_and_duplicates(candidate_json):
    candidate_json["characters"] = [candidate_json["characters"][0]] * MAX_IMPORT_CANDIDATES
    assert_invalid(parse(candidate_json), "5000")


def test_candidate_limit_boundary(candidate_json):
    candidate_json["characters"] = [
        {
            "danbooru_tag": f"character_{index}",
            "post_count": 0,
            "overlap": 1,
        }
        for index in range(MAX_IMPORT_CANDIDATES)
    ]
    candidate_json["excluded_low_overlap"] = []
    result = parse(candidate_json)
    assert result["errors"] == []
    assert len(result["candidates"]) == MAX_IMPORT_CANDIDATES


def test_legacy_limits_count_rows_before_deduplication(legacy_export):
    legacy_export["characters"] *= MAX_IMPORT_CANDIDATES + 1
    assert_invalid(parse(legacy_export, "legacy_export"), "5000")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not JSON",
        "null",
        "[]",
        "[1]",
        "true",
        '{"works":[]}',
        '{"work":{},"characters":[],"characters":[]}',
        '{"works":[],"characters":[],"unknown":"\\ud800"}',
        "[" * 1100 + "0" + "]" * 1100,
    ],
)
def test_malformed_or_unknown_json_never_raises(content):
    assert_invalid(parse_catalog_import(content, "candidate_json"))


@pytest.mark.parametrize("content", [None, {}, [], b"{}", 12, "\ud800"])
def test_non_utf8_or_non_string_input_never_raises(content):
    assert_invalid(parse_catalog_import(content, "candidate_json"), "content")


@pytest.mark.parametrize("format", ["", "auto", "json", "candidate", None, [], {}])
def test_unknown_format_is_explicit_error(format):
    assert_invalid(parse_catalog_import("{}", format), "format")


def test_selected_format_must_match_schema(candidate_json, legacy_export):
    assert_invalid(parse(candidate_json, "legacy_export"), "legacy_export")
    assert_invalid(parse(legacy_export, "candidate_json"), "candidate_json")


@pytest.mark.parametrize(
    "field, value",
    [
        ("characters", None),
        ("characters", {}),
        ("work", []),
        ("excluded_low_overlap", {}),
        ("params", []),
        ("source", {}),
        ("fetched_at", "2026-10-13"),
    ],
)
def test_known_fields_require_expected_shapes(candidate_json, field, value):
    candidate_json[field] = value
    assert_invalid(parse(candidate_json), field)


def test_array_entries_require_objects(candidate_json):
    candidate_json["characters"] = [False]
    assert_invalid(parse(candidate_json), "characters[0]")


def test_bom_is_accepted_and_reported(candidate_json):
    result = parse_catalog_import("\ufeff" + json.dumps(candidate_json), "candidate_json")
    assert result["errors"] == []
    assert any("BOM" in warning for warning in result["warnings"])


def test_empty_legacy_export_is_valid_with_warning():
    result = parse({"works": [], "characters": []}, "legacy_export")
    assert result["errors"] == []
    assert result["works"] == result["candidates"] == []
    assert result["warnings"]


def test_unknown_category_falls_back_explicitly(legacy_export):
    legacy_export["works"][0]["category"] = "unknown"
    result = parse(legacy_export, "legacy_export")
    assert result["errors"] == []
    assert result["works"][0]["category"] == "other"
    assert any("category" in warning for warning in result["warnings"])


def test_invalid_last_row_cannot_leave_partial_import(candidate_json):
    candidate_json["characters"].append({"danbooru_tag": "safe_character", "overlap": True})
    assert_invalid(parse(candidate_json))


def test_aliases_and_names_are_bounded(candidate_json):
    candidate_json["characters"][0]["ja_aliases"] = [f"別名{i}" for i in range(33)]
    assert_invalid(parse(candidate_json), "ja_aliases")
    candidate_json["characters"][0]["ja_aliases"] = ["別名\n不正"]
    assert_invalid(parse(candidate_json), "ja_aliases")


def test_excessive_nesting_in_ignored_field_is_rejected(candidate_json):
    nested = "value"
    for _ in range(66):
        nested = [nested]
    candidate_json["unknown"] = nested
    assert_invalid(parse(candidate_json), "JSON")


def test_parser_is_deterministic_and_does_not_change_source(candidate_json):
    original = copy.deepcopy(candidate_json)
    assert parse(candidate_json) == parse(candidate_json)
    assert candidate_json == original


def test_unsupported_fields_warn_without_reflecting_untrusted_key_names(candidate_json):
    candidate_json["do-not-copy-secret-key"] = "ignored"
    candidate_json["characters"][0]["unknown"] = "ignored"
    result = parse(candidate_json)
    assert result["errors"] == []
    assert any("root:" in warning and "未対応" in warning for warning in result["warnings"])
    assert any(
        "characters[0]:" in warning and "未対応" in warning for warning in result["warnings"]
    )
    assert "do-not-copy-secret-key" not in json.dumps(result)


@pytest.mark.parametrize("value", [None, True, 0, 1.2, [], {}, ["wrong"]])
@pytest.mark.parametrize("field", ["danbooru_tag", "nai_tag", "doc_id", "name", "ja_aliases"])
def test_candidate_malformed_field_types_fail_without_exception(candidate_json, field, value):
    # ja_aliases の空配列だけは有効な入力。
    if field == "ja_aliases" and isinstance(value, list) and not value:
        return
    if field == "ja_aliases" and value == ["wrong"]:
        return
    candidate_json["characters"][0][field] = value
    assert_invalid(parse(candidate_json), field)


def test_literal_parentheses_and_raw_source_spelling_survive_normalization(candidate_json):
    candidate_json["characters"][0].update(
        {
            "danbooru_tag": "ALICE_(Wonderland)",
            "nai_tag": "Alice (Wonderland)",
        }
    )
    result = parse(candidate_json)
    assert result["errors"] == []
    candidate = result["candidates"][0]
    assert candidate["canonical_tag"] == "alice_(wonderland)"
    evidence = result["source_evidence"]["candidates"][candidate["candidate_id"]][0]
    assert evidence["danbooru_tag"] == "ALICE_(Wonderland)"
    assert evidence["nai_tag"] == "Alice (Wonderland)"


def test_invalid_provider_spelling_does_not_bypass_tag_validation(candidate_json):
    candidate_json["characters"][0]["nai_tag"] = "safe, injected"
    assert_invalid(parse(candidate_json), "nai_tag")


def test_conflicting_legacy_work_names_fail_instead_of_losing_display_name(legacy_export):
    legacy_export["works"].append(
        {**legacy_export["works"][0], "id": "different_id", "name": "別名"}
    )
    assert_invalid(parse(legacy_export, "legacy_export"), "works[1]")


def test_legacy_work_limit_is_checked_before_deduplication():
    data = {"works": [{"id": "w", "name": "作品", "tag": ""}] * 5001, "characters": []}
    assert_invalid(parse(data, "legacy_export"), "5000")


@pytest.mark.parametrize(
    "tag",
    [
        "fate/stay_night",
        "re:zero",
        "saber_(fate/stay_night)",
        "alice.png",
        ":d",
        ":)",
        ":3",
        ":/",
        ":|",
        ";)",
        "^_^",
        ">_<",
        "._.",
        "@_@",
        "<3",
        "(character:1.5)",
    ],
)
def test_literal_tags_and_emoticons_are_not_prompt_syntax(tag):
    assert validate_catalog_tag(tag) == tag


@pytest.mark.parametrize(
    "tag",
    [
        "./relative",
        "../relative",
        "fate/../file",
        "fate/./file",
        "C:relative",
        "C:/absolute",
        "file:relative",
        "javascript:alert(1)",
        "ftp://example.test",
        "fate//stay_night",
        "fate/",
        "https:example.test",
        "abc::def",
        "__wildcard__",
        "__wild card__",
        "__ｗｉｌｄ　card__",
    ],
)
def test_internal_slash_and_colon_do_not_allow_urls_paths_or_templates(tag):
    with pytest.raises(ValueError):
        validate_catalog_tag(tag)


def test_opaque_legacy_ids_are_not_lossily_trimmed(legacy_export):
    first = legacy_export["works"][0]
    first.update({"id": "work", "tag": ""})
    legacy_export["works"].append({**first, "id": " work "})
    legacy_export["characters"][0]["workId"] = " work "
    result = parse(legacy_export, "legacy_export")
    assert result["errors"] == []
    assert len({work["work_key"] for work in result["works"]}) == 2
    candidate = result["candidates"][0]
    evidence = result["source_evidence"]["works"][candidate["work_key"]][0]
    assert evidence["id"] == " work "
    assert (
        result["source_evidence"]["candidates"][candidate["candidate_id"]][0]["workId"] == " work "
    )
