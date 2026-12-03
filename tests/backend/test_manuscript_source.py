import hashlib
import json

import httpx
import pytest
from generation_studio.manuscript_source import (
    ManuscriptError,
    build_manuscript_source,
    chunk_manuscript,
    select_manuscript_ranges,
)
from generation_studio.novel_graph_storyboard import (
    NovelGraphStale,
    NovelGraphStoryboardClient,
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _document():
    snapshot = {
        "work": {"id": "w1", "title": "星の旅"},
        "episodes": [
            {
                "id": "a",
                "title": "出発",
                "summary": "港へ向かう",
                "plot": "港のあらすじ",
                "body": "  本文の詳細\n二行目  ",
                "body_etag": "etag-a",
                "current_rev_no": 3,
            },
            {"id": "b", "title": "海", "summary": "船に乗る", "body": "海の本文", "body_etag": "etag-b"},
            {"id": "c", "title": "山", "body": ""},
            {"id": "d", "title": "森"},
        ],
        "links": [],
        "characters": [],
    }
    return build_manuscript_source(snapshot, "w1", "snapshot-sha")


def test_build_keeps_full_body_unmodified():
    document = _document()
    assert document["schema"] == "manuscript_source.v1"
    assert document["work_id"] == "w1"
    assert document["snapshot_sha256"] == "snapshot-sha"
    assert [p["episode_id"] for p in document["passages"]] == ["a", "b", "c", "d"]
    first = document["passages"][0]
    assert first["text"] == "  本文の詳細\n二行目  "
    assert first["text_sha256"] == _sha("  本文の詳細\n二行目  ")
    assert first["body_available"] is True
    assert first["title"] == "出発"
    assert first["current_rev_no"] == 3
    assert first["body_etag"] == "etag-a"
    # summary/plot への置換や strip はしない。
    assert "港へ向かう" not in first["text"] and "港のあらすじ" not in first["text"]


def test_build_empty_and_missing_body_are_explicit():
    document = _document()
    empty, missing = document["passages"][2], document["passages"][3]
    assert empty["text"] == "" and empty["body_available"] is False
    assert empty["text_sha256"] == _sha("")
    assert missing["text"] == "" and missing["body_available"] is False


def test_build_whitespace_only_body_is_available():
    snapshot = {"episodes": [{"id": "a", "title": "空白", "body": "   "}]}
    document = build_manuscript_source(snapshot, "w1", "sha")
    assert document["passages"][0]["text"] == "   "
    assert document["passages"][0]["body_available"] is True


def test_select_exact_excerpt_japanese_emoji_and_boundaries():
    document = _document()
    text = document["passages"][1]["text"]
    sha = document["passages"][1]["text_sha256"]
    assert text == "海の本文"
    result = select_manuscript_ranges(
        document,
        [
            {"episode_id": "b", "start": 0, "end": len(text), "text_sha256": sha},
            {"episode_id": "b", "start": 1, "end": 2, "text_sha256": sha},
            {"episode_id": "b", "start": 2, "end": 2, "text_sha256": sha},
        ],
    )
    assert [s["text"] for s in result["selections"]] == ["海の本文", "の", ""]
    assert result["selections"][0]["text_sha256"] == sha

    emoji = build_manuscript_source(
        {"episodes": [{"id": "e", "title": "絵文字", "body": "a😀b"}]}, "w1", "sha"
    )
    emoji_sha = emoji["passages"][0]["text_sha256"]
    selected = select_manuscript_ranges(
        emoji, [{"episode_id": "e", "start": 1, "end": 2, "text_sha256": emoji_sha}]
    )
    assert selected["selections"][0]["text"] == "😀"


def test_select_crlf_and_trailing_newline():
    document = build_manuscript_source(
        {"episodes": [{"id": "e", "title": "改行", "body": "a\r\nb\r\n"}]}, "w1", "sha"
    )
    sha = document["passages"][0]["text_sha256"]
    result = select_manuscript_ranges(
        document, [{"episode_id": "e", "start": 2, "end": 6, "text_sha256": sha}]
    )
    assert result["selections"][0]["text"] == "\nb\r\n"
    chunks = chunk_manuscript(document, 3)
    assert [c["text"] for c in chunks["selections"]] == ["a\r\n", "b\r\n"]
    assert "".join(c["text"] for c in chunks["selections"]) == "a\r\nb\r\n"


def test_select_rejects_unknown_episode_old_sha_and_bad_offsets():
    document = _document()
    sha = document["passages"][1]["text_sha256"]
    bad_ranges = [
        {"episode_id": "zzz", "start": 0, "end": 1, "text_sha256": sha},
        {"episode_id": "b", "start": 0, "end": 1, "text_sha256": "0" * 64},
        {"episode_id": "b", "start": -1, "end": 1, "text_sha256": sha},
        {"episode_id": "b", "start": 0, "end": 99, "text_sha256": sha},
        {"episode_id": "b", "start": 2, "end": 1, "text_sha256": sha},
        {"episode_id": "b", "start": 0.5, "end": 1, "text_sha256": sha},
        {"episode_id": "b", "start": "0", "end": 1, "text_sha256": sha},
        {"episode_id": "b", "start": True, "end": 1, "text_sha256": sha},
        {"episode_id": "b", "start": 0, "end": 1.0, "text_sha256": sha},
    ]
    for bad in bad_ranges:
        with pytest.raises(ManuscriptError):
            select_manuscript_ranges(document, [bad])


def test_select_overlap_is_kept_and_counted():
    document = build_manuscript_source(
        {"episodes": [{"id": "e", "title": "重複", "body": "0123456789"}]}, "w1", "sha"
    )
    sha = document["passages"][0]["text_sha256"]
    result = select_manuscript_ranges(
        document,
        [
            {"episode_id": "e", "start": 0, "end": 5, "text_sha256": sha},
            {"episode_id": "e", "start": 3, "end": 8, "text_sha256": sha},
        ],
    )
    assert [s["text"] for s in result["selections"]] == ["01234", "34567"]
    stats = result["episode_stats"][0]
    assert stats["selected_chars"] == 8
    assert stats["overlap_chars"] == 2
    assert stats["unprocessed_chars"] == 2


def test_select_keeps_order_and_reports_untouched_episodes():
    document = _document()
    sha_a = document["passages"][0]["text_sha256"]
    sha_b = document["passages"][1]["text_sha256"]
    result = select_manuscript_ranges(
        document,
        [
            {"episode_id": "b", "start": 0, "end": 1, "text_sha256": sha_b},
            {"episode_id": "a", "start": 0, "end": 2, "text_sha256": sha_a},
        ],
    )
    assert [s["episode_id"] for s in result["selections"]] == ["b", "a"]
    stats = {item["episode_id"]: item for item in result["episode_stats"]}
    assert stats["b"]["selected_chars"] == 1 and stats["b"]["unprocessed_chars"] == 3
    assert stats["a"]["selected_chars"] == 2 and stats["a"]["overlap_chars"] == 0
    assert stats["c"]["selected_chars"] == 0 and stats["c"]["unprocessed_chars"] == 0
    assert stats["d"]["selected_chars"] == 0 and stats["d"]["unprocessed_chars"] == 0
    assert select_manuscript_ranges(document, [])["selections"] == []


def test_chunk_prefers_newline_and_rejoins_exactly():
    text = "あいうえお\nかきくけこ\nさしすせそ\n"
    document = build_manuscript_source(
        {"episodes": [{"id": "e", "title": "段落", "body": text}]}, "w1", "sha"
    )
    result = chunk_manuscript(document, 10)
    chunks = result["selections"]
    assert [c["text"] for c in chunks] == ["あいうえお\n", "かきくけこ\n", "さしすせそ\n"]
    assert all(c["end"] - c["start"] <= 10 for c in chunks)
    assert "".join(c["text"] for c in chunks) == text
    stats = result["episode_stats"][0]
    assert stats["selected_chars"] == len(text)
    assert stats["unprocessed_chars"] == 0
    assert stats["overlap_chars"] == 0


def test_chunk_long_single_line_splits_by_position():
    text = "x" * 100
    document = build_manuscript_source(
        {"episodes": [{"id": "e", "title": "長行", "body": text}]}, "w1", "sha"
    )
    result = chunk_manuscript(document, 30)
    chunks = result["selections"]
    assert [c["end"] - c["start"] for c in chunks] == [30, 30, 30, 10]
    assert "".join(c["text"] for c in chunks) == text
    stats = result["episode_stats"][0]
    assert stats["selected_chars"] == 100
    assert stats["unprocessed_chars"] == 0
    assert stats["overlap_chars"] == 0


def test_chunk_empty_body_has_no_chunks():
    document = _document()
    result = chunk_manuscript(document, 4)
    assert [c["episode_id"] for c in result["selections"] if c["episode_id"] == "c"] == []
    assert [c["episode_id"] for c in result["selections"] if c["episode_id"] == "d"] == []
    assert any(c["episode_id"] == "a" for c in result["selections"])
    assert any(c["episode_id"] == "b" for c in result["selections"])


def test_chunk_rejects_invalid_max_chars():
    document = _document()
    for bad in (0, -1, 1.5, "10", True, None):
        with pytest.raises(ManuscriptError):
            chunk_manuscript(document, bad)


@pytest.fixture
def source():
    return {
        "/api/works/w1": {"id": "w1", "title": "星の旅", "synopsis": "大人の旅人の物語"},
        "/api/works/w1/graph": {"episodes": [{"id": "a"}, {"id": "b"}], "links": [{"id": "l1", "from_episode_id": "a", "to_episode_id": "b"}]},
        "/api/works/w1/characters": [],
        "/api/episodes/a": {"id": "a", "work_id": "w1", "title": "出発", "summary": "港へ向かう", "body": "本文の詳細", "body_etag": "etag-a", "current_rev_no": 2},
        "/api/episodes/b": {"id": "b", "work_id": "w1", "title": "海", "summary": "船に乗る", "body": "海の本文", "body_etag": "etag-b", "current_rev_no": 1},
    }


def _client(source):
    def respond(request):
        value = source.get(request.url.path)
        return httpx.Response(200, json=value) if value is not None else httpx.Response(404)

    return NovelGraphStoryboardClient("http://novel.local", transport=httpx.MockTransport(respond))


@pytest.mark.asyncio
async def test_preview_returns_manuscript_source(source):
    result = await _client(source).preview("w1", ["a", "b"])
    manuscript = result["manuscript_source"]
    assert manuscript["schema"] == "manuscript_source.v1"
    assert manuscript["work_id"] == "w1"
    assert manuscript["snapshot_sha256"] == result["provenance"]["novel_graph"]["sha256"]
    assert [p["episode_id"] for p in manuscript["passages"]] == ["a", "b"]
    first = manuscript["passages"][0]
    assert first["text"] == "本文の詳細"
    assert first["text_sha256"] == _sha("本文の詳細")
    assert first["body_available"] is True
    assert first["title"] == "出発" and first["current_rev_no"] == 2
    assert first["body_etag"] == "etag-a"
    # 既存の全文snapshotと2000文字抜粋は維持される。
    assert result["provenance"]["novel_graph"]["snapshot"]["episodes"][0]["body"] == "本文の詳細"
    assert "本文の詳細" not in json.dumps(result["planner_input"], ensure_ascii=False)
    assert [item["title"] for item in result["sequence_items"]] == ["出発", "海"]


@pytest.mark.asyncio
async def test_preview_body_change_detection(source):
    adapter = _client(source)
    first = await adapter.preview("w1", ["a", "b"])
    digest = first["provenance"]["novel_graph"]["sha256"]
    assert first["manuscript_source"]["snapshot_sha256"] == digest
    source["/api/episodes/b"]["body"] = "新しい本文"
    with pytest.raises(NovelGraphStale):
        await adapter.preview("w1", ["a", "b"], expected_sha256=digest)
    second = await adapter.preview("w1", ["a", "b"])
    assert second["manuscript_source"]["snapshot_sha256"] != digest
    assert second["manuscript_source"]["passages"][1]["text"] == "新しい本文"
    assert second["manuscript_source"]["passages"][1]["text_sha256"] == _sha("新しい本文")
    with pytest.raises(ManuscriptError):
        select_manuscript_ranges(
            first["manuscript_source"],
            [
                {
                    "episode_id": "b",
                    "start": 0,
                    "end": 1,
                    "text_sha256": second["manuscript_source"]["passages"][1]["text_sha256"],
                }
            ],
        )


def test_select_and_chunk_reject_changed_text_with_old_sha():
    document = build_manuscript_source(
        {"episodes": [{"id": "e", "title": "改竄", "body": "abc"}]}, "w1", "sha"
    )
    old_sha = document["passages"][0]["text_sha256"]
    assert old_sha == _sha("abc")
    tampered = dict(document)
    tampered["passages"] = [dict(document["passages"][0], text="xyz")]
    bad_range = {"episode_id": "e", "start": 0, "end": 3, "text_sha256": old_sha}
    with pytest.raises(ManuscriptError):
        select_manuscript_ranges(tampered, [bad_range])
    with pytest.raises(ManuscriptError):
        chunk_manuscript(tampered, 10)


def test_select_and_chunk_reject_duplicate_empty_id_wrong_schema_missing_field():
    document = _document()
    sha_b = document["passages"][1]["text_sha256"]
    good_range = {"episode_id": "b", "start": 0, "end": 1, "text_sha256": sha_b}
    duplicate = dict(document)
    duplicate["passages"] = document["passages"] + [dict(document["passages"][1])]
    empty_id = dict(document)
    empty_id["passages"] = [dict(document["passages"][1], episode_id="")]
    wrong_schema = dict(document, schema="manuscript_source.v2")
    no_text = dict(document)
    passage = dict(document["passages"][1])
    del passage["text"]
    no_text["passages"] = [passage]
    no_sha = dict(document)
    passage = dict(document["passages"][1])
    del passage["text_sha256"]
    no_sha["passages"] = [passage]
    for bad_document in (duplicate, empty_id, wrong_schema, no_text, no_sha):
        with pytest.raises(ManuscriptError):
            select_manuscript_ranges(bad_document, [good_range])
        with pytest.raises(ManuscriptError):
            chunk_manuscript(bad_document, 4)


def test_build_rejects_invalid_episode_element_id_and_duplicate():
    with pytest.raises(ManuscriptError):
        build_manuscript_source({"episodes": ["a"]}, "w1", "sha")
    with pytest.raises(ManuscriptError):
        build_manuscript_source({"episodes": [{"title": "id無し", "body": "x"}]}, "w1", "sha")
    with pytest.raises(ManuscriptError):
        build_manuscript_source(
            {"episodes": [{"id": "", "title": "空id", "body": "x"}]}, "w1", "sha"
        )
    with pytest.raises(ManuscriptError):
        build_manuscript_source(
            {"episodes": [{"id": 1, "title": "数値id", "body": "x"}]}, "w1", "sha"
        )
    with pytest.raises(ManuscriptError):
        build_manuscript_source(
            {"episodes": [{"id": "a", "body": "x"}, {"id": "a", "body": "y"}]}, "w1", "sha"
        )
    with pytest.raises(ManuscriptError):
        build_manuscript_source({"episodes": {"id": "a"}}, "w1", "sha")
