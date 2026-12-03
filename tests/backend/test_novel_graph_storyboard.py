import json

import httpx
import pytest

from generation_studio.character_catalog_import import parse_catalog_import
from generation_studio.novel_graph_storyboard import (
    NovelGraphError, NovelGraphStale, NovelGraphStoryboardClient,
    NovelGraphUnavailable, catalog_preview_input,
)


@pytest.fixture
def source():
    return {
        "/api/works/w1": {"id": "w1", "title": "星の旅", "synopsis": "大人の旅人の物語"},
        "/api/works/w1/graph": {"episodes": [{"id": "a"}, {"id": "b"}, {"id": "c"}], "links": [{"id": "l1", "from_episode_id": "a", "to_episode_id": "b", "choice_label": "海へ"}, {"id": "l2", "from_episode_id": "a", "to_episode_id": "c"}]},
        "/api/works/w1/characters": [{"id": "ch1", "work_id": "w1", "name": "アキ", "aliases": ["旅人"], "description": "青い上着の成人"}],
        "/api/episodes/a": {"id": "a", "work_id": "w1", "title": "出発", "summary": "港へ向かう", "body": "本文の詳細", "body_etag": "etag-a"},
        "/api/episodes/b": {"id": "b", "work_id": "w1", "title": "海", "summary": "船に乗る", "body": "海の本文", "body_etag": "etag-b"},
        "/api/episodes/c": {"id": "c", "work_id": "w1", "title": "山"},
    }


def client(source):
    def respond(request):
        value = source.get(request.url.path)
        return httpx.Response(200, json=value) if value is not None else httpx.Response(404)
    return NovelGraphStoryboardClient("http://novel.local", transport=httpx.MockTransport(respond))


@pytest.mark.asyncio
async def test_snapshot_branch_and_character_are_separate_from_image_prompt(source):
    result = await client(source).preview("w1", ["a", "b"])
    provenance = result["provenance"]["novel_graph"]
    assert provenance["episode_ids"] == ["a", "b"]
    assert len(provenance["sha256"]) == 64 and provenance["fetched_at"]
    assert provenance["snapshot"]["links"][0]["id"] == "l1"
    assert provenance["snapshot"]["episodes"][0]["body"] == "本文の詳細"
    assert [item["title"] for item in result["sequence_items"]] == ["出発", "海"]
    assert "船に乗る" in result["planner_input"]["intent"]
    assert "本文の詳細" not in json.dumps(result["planner_input"], ensure_ascii=False)
    assert "本文の詳細" not in json.dumps(result["sequence_items"], ensure_ascii=False)
    candidate = result["character_candidates"][0]
    assert candidate["source_character_id"] == "ch1" and "canonical_tag" not in candidate
    payload = catalog_preview_input("星の旅", [candidate], {"ch1": "aki_traveler"})
    parsed = parse_catalog_import(payload["content"], payload["format"])
    assert parsed["candidates"][0]["canonical_tag"] == "aki_traveler"
    assert "青い上着" not in payload["content"]


@pytest.mark.asyncio
async def test_freshness_and_retry(source):
    adapter = client(source)
    first = await adapter.preview("w1", ["a", "b"])
    digest = first["provenance"]["novel_graph"]["sha256"]
    assert (await adapter.preview("w1", ["a", "b"], expected_sha256=digest))["provenance"]["novel_graph"]["sha256"] == digest
    source["/api/episodes/b"]["body"] = "新しい本文"
    with pytest.raises(NovelGraphStale):
        await adapter.preview("w1", ["a", "b"], expected_sha256=digest)
    assert (await adapter.preview("w1", ["a", "b"]))["provenance"]["novel_graph"]["sha256"] != digest


@pytest.mark.asyncio
async def test_body_only_and_long_japanese_are_visible_with_omission_counts(source):
    source["/api/episodes/a"].pop("summary")
    source["/api/episodes/a"]["body"] = "成人の旅人が海を眺める。" * 500
    source["/api/episodes/b"].pop("summary")
    source["/api/episodes/b"]["body"] = "船が進む。" * 500
    result = await client(source).preview("w1", ["a", "b"])
    direction = result["planner_input"]["intent"]
    details = result["planner_material_metadata"]["episodes"]
    assert len(direction) <= 2000
    assert "成人の旅人" in direction and "船が進む" in direction
    assert [item["episode_id"] for item in details] == ["a", "b"]
    assert all(item["source_field"] == "body" and item["omitted_chars"] > 0 for item in details)
    assert result["provenance"]["novel_graph"]["snapshot"]["episodes"][0]["body"] == source["/api/episodes/a"]["body"]


@pytest.mark.asyncio
async def test_cross_work_episode_rejected(source):
    source["/api/episodes/b"]["work_id"] = "other"
    with pytest.raises(NovelGraphError):
        await client(source).preview("w1", ["a", "b"])


@pytest.mark.asyncio
async def test_bad_branch_and_unavailable_are_isolated(source):
    with pytest.raises(NovelGraphError):
        await client(source).preview("w1", ["b", "a"])
    with pytest.raises(NovelGraphUnavailable):
        await client({}).preview("w1", ["a"])
    def offline(request):
        raise httpx.ConnectError("offline", request=request)
    with pytest.raises(NovelGraphUnavailable):
        await NovelGraphStoryboardClient("http://novel.local", transport=httpx.MockTransport(offline)).preview("w1", ["a"])
    with pytest.raises(NovelGraphError):
        catalog_preview_input("作品", [{"source_character_id": "c"}], {})


def test_invalid_credentials_in_url():
    with pytest.raises(NovelGraphError):
        NovelGraphStoryboardClient("http://user:secret@example.test")


@pytest.mark.asyncio
async def test_preview_includes_manuscript_source(source):
    result = await client(source).preview("w1", ["a", "b"])
    manuscript = result["manuscript_source"]
    assert manuscript["schema"] == "manuscript_source.v1"
    assert manuscript["snapshot_sha256"] == result["provenance"]["novel_graph"]["sha256"]
    assert [p["episode_id"] for p in manuscript["passages"]] == ["a", "b"]
    assert manuscript["passages"][0]["text"] == "本文の詳細"
    assert manuscript["passages"][0]["body_available"] is True
    assert manuscript["passages"][0]["body_etag"] == "etag-a"
    # 既存の抜粋経路は変わらない。
    assert "本文の詳細" not in json.dumps(result["planner_input"], ensure_ascii=False)
