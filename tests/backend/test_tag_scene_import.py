from __future__ import annotations

import hashlib
import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from generation_studio.tag_scene_import import (
    TagSceneError,
    build_preview,
    parse_profile,
    parse_rows,
    preview_jsonl,
)

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "tests" / "fixtures" / "tag_scene"
PROFILE_PATH = FIXTURES / "profile.json"
ROWS_PATH = FIXTURES / "rows.jsonl"


@pytest.fixture
def profile() -> dict:
    return parse_profile(PROFILE_PATH.read_bytes())


@pytest.fixture
def rows() -> list[dict]:
    return parse_rows(ROWS_PATH.read_bytes())


def items(result: dict) -> dict[str, dict]:
    return {item["key"]: item for item in result["items"]}


def test_exclude_rejects_row_but_drop_only_removes_tag(profile, rows):
    result = build_preview(rows, profile, exclude_tags=["synthetic_excluded"], seed=1, count=10)
    got = items(result)
    assert set(got) == {"a1", "a2", "a4"}  # a3 is rejected as a whole row
    assert "text" not in got["a1"]["tags"] and "text" in got["a1"]["trace"]["dropped"]


def test_required_and_rating_filter(profile, rows):
    result = build_preview(rows, profile, required_tags=["maid dress"], ratings=["q"], seed=1, count=10)
    assert [item["key"] for item in result["items"]] == ["a2"]
    assert "not a guarantee" in result["rating_note"]


def test_seed_reproducible_unique_and_insufficient(profile, rows):
    first = build_preview(rows, profile, seed=7, count=3)
    again = build_preview(rows, profile, seed=7, count=3)
    assert first == again
    keys = [item["key"] for item in first["items"]]
    assert len(keys) == len(set(keys)) == 3
    short = build_preview(rows, profile, seed=7, count=9)
    assert len(short["items"]) == 4
    assert short["warnings"][0]["code"] == "insufficient_candidates"


def test_oc_override_changes_only_explicit_groups(profile, rows):
    item = items(build_preview(rows, profile, seed=1, count=4))["a1"]
    tags = item["tags"]
    assert "blonde_hair" not in tags and "blue_eyes" not in tags
    assert {"silver_hair", "twintails", "red_eyes"} <= set(tags)
    assert {"sitting", "classroom", "1girl", "hatsune_miku"} <= set(tags)  # pose/background/identity untouched
    assert item["trace"]["overridden"] == ["blonde_hair", "blue_eyes"]


def test_cosplay_keeps_outfit_removes_identity(profile, rows):
    got = items(build_preview(rows, profile, seed=1, count=4, mode="cosplay"))
    assert "school_uniform" in got["a1"]["tags"]  # drop_tags does not strip protected outfit
    assert "hatsune_miku" not in got["a1"]["tags"]
    assert "hatsune_miku_(cosplay)" not in got["a4"]["tags"] and "maid_dress" in got["a4"]["tags"]
    assert got["a4"]["trace"]["outfit_kept"] == ["maid_dress"]
    assert not any("default_outfit" in tag for item in got.values() for tag in item["tags"])


def test_drop_tag_warns_in_cosplay_and_applies_in_oc_mode(profile, rows):
    cosplay = build_preview(rows, profile, seed=1, count=4, mode="cosplay")
    assert any(w["code"] == "drop_tag_protected_outfit" for w in cosplay["warnings"])
    assert "school_uniform" not in items(build_preview(rows, profile, seed=1, count=4))["a1"]["tags"]


def test_unknown_tag_kept_with_warning_no_completion(profile, rows):
    result = build_preview(rows, profile, seed=1, count=4)
    assert "mystery_tag" in items(result)["a4"]["tags"]
    assert {"code": "unclassified_tags_kept", "key": "a4", "tags": ["mystery_tag"]} in result["warnings"]


def test_normalization_and_parentheses_are_literal(profile, rows):
    result = build_preview(rows, profile, required_tags=["Hatsune Miku (cosplay)"], seed=1, count=1)
    item = result["items"][0]
    assert item["key"] == "a4"
    atom = next(a for a in item["atoms"] if a["text"] == "hatsune_miku_(cosplay)")
    assert atom["literal_tag"] is True and atom["weight"] == 1.0
    assert "hatsune miku (cosplay)" in item["prompt"] and "::" not in item["prompt"]


@pytest.mark.parametrize(
    "body",
    [
        b'{"schema":"tag-scene-jsonl","version":2}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\nnot json\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","key":"b","rating":"s","tags":[]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":[]}\n{"key":"a","rating":"s","tags":[]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":["x\x00y"]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":["https://example.com/x"]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":["../etc/passwd"]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":["__wild__"]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":["{{tmpl}}"]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"x","tags":[]}\n',
        b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":[],"extra":1}\n',
    ],
)
def test_invalid_input_rejected(body):
    with pytest.raises(TagSceneError):
        parse_rows(body)


def test_oversized_line_rejected():
    body = b'{"schema":"tag-scene-jsonl","version":1}\n{"key":"a","rating":"s","tags":["' + b"a" * 70000 + b'"]}\n'
    with pytest.raises(TagSceneError):
        parse_rows(body)


def test_profile_rejects_protected_override_and_overlap():
    base = {"schema": "tag-scene-profile", "version": 1}
    with pytest.raises(TagSceneError):
        parse_profile(json.dumps({**base, "groups": {"outfit": ["a"]}, "oc_appearance": {"outfit": ["b"]}}).encode())
    with pytest.raises(TagSceneError):
        parse_profile(json.dumps({**base, "groups": {"hair": ["a"], "eyes": ["a"]}}).encode())


def test_required_exclude_overlap_rejected(profile, rows):
    with pytest.raises(TagSceneError):
        build_preview(rows, profile, required_tags=["1girl"], exclude_tags=["1girl"], seed=1, count=1)


def test_source_untouched_and_no_network(profile, rows, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("network used")

    monkeypatch.setattr(socket, "socket", refuse)
    before = hashlib.sha256(ROWS_PATH.read_bytes()).hexdigest()
    snapshot = json.dumps(rows, default=list)
    text = preview_jsonl(build_preview(rows, profile, seed=1, count=2, mode="cosplay"))
    assert json.dumps(rows, default=list) == snapshot
    assert hashlib.sha256(ROWS_PATH.read_bytes()).hexdigest() == before
    assert json.loads(text.splitlines()[0])["dry_run"] is True


def test_cli_stdin_dry_run_writes_nothing(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "tag_scene_preview.py"), "--profile", str(PROFILE_PATH), "--seed", "1", "--count", "1"],
        input=ROWS_PATH.read_bytes(), capture_output=True, cwd=tmp_path, check=False,
    )
    assert proc.returncode == 0
    lines = [json.loads(line) for line in proc.stdout.decode().splitlines()]
    assert lines[0]["type"] == "summary" and lines[1]["type"] == "item"
    assert list(tmp_path.iterdir()) == []


def _profile(groups: dict, oc: dict) -> bytes:
    return json.dumps({"schema": "tag-scene-profile", "version": 1, "groups": groups, "oc_appearance": oc}).encode()


def test_oc_tags_registered_in_explicit_group(profile, rows):
    assert profile["tag_group"]["silver_hair"] == "hair" and profile["tag_group"]["red_eyes"] == "eyes"
    item = items(build_preview(rows, profile, seed=1, count=4))["a1"]
    category = {atom["text"]: atom["category"] for atom in item["atoms"]}
    assert category["silver_hair"] == "hair" and category["twintails"] == "hair" and category["red_eyes"] == "eyes"
    assert "silver_hair" not in item["trace"]["unclassified"]


@pytest.mark.parametrize(
    ("groups", "oc"),
    [
        ({"outfit": ["blue_coat"], "hair": ["a"]}, {"hair": ["blue_coat"]}),  # 衣装タグの流用
        ({"hair": ["a"], "eyes": ["b"]}, {"hair": ["b"]}),  # 既存の別group所属
        ({"hair": ["a"], "eyes": ["b"]}, {"hair": ["x"], "eyes": ["x"]}),  # OC group間重複
    ],
)
def test_oc_tag_group_conflicts_rejected(groups, oc):
    with pytest.raises(TagSceneError):
        parse_profile(_profile(groups, oc))


def test_oc_total_limit(profile):
    groups = {"hair": ["a"], "eyes": ["b"], "skin": ["c"]}
    ok = {"hair": [f"h{i}" for i in range(64)], "eyes": [f"e{i}" for i in range(64)]}
    assert parse_profile(_profile(groups, ok))
    over = {**ok, "skin": ["s0"]}
    with pytest.raises(TagSceneError):
        parse_profile(_profile(groups, over))


def test_final_row_tag_limit_exact_and_over():
    prof = parse_profile(_profile({"hair": ["a"]}, {"hair": [f"h{i}" for i in range(12)]}))

    def run(n: int):
        body = b'{"schema":"tag-scene-jsonl","version":1}\n' + json.dumps(
            {"key": "k", "rating": "s", "tags": [f"t{i}" for i in range(n)]}
        ).encode()
        return build_preview(parse_rows(body), prof, seed=1, count=1)

    assert len(run(500)["items"][0]["tags"]) == 512
    with pytest.raises(TagSceneError):
        run(501)


def test_cli_refuses_existing_output_input_and_profile(tmp_path):
    script = str(ROOT / "scripts" / "tag_scene_preview.py")
    for name, source in (("out", None), ("rows", ROWS_PATH), ("prof", PROFILE_PATH)):
        target = tmp_path / f"{name}.jsonl"
        target.write_bytes(source.read_bytes() if source else b"keep")
        before = target.read_bytes()
        proc = subprocess.run(
            [sys.executable, script, "--profile", str(tmp_path / "prof.jsonl" if name == "prof" else PROFILE_PATH),
             "--input", str(tmp_path / "rows.jsonl" if name == "rows" else ROWS_PATH),
             "--seed", "1", "--write", "--output", str(target)],
            capture_output=True, check=False,
        )
        assert proc.returncode == 2 and target.read_bytes() == before
