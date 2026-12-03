from __future__ import annotations

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.tag_dictionary import (
    InMemoryTagDictionaryStore,
    TagDictionaryAccessDenied,
    TagDictionaryValidationError,
    builtin_entries,
    display_tag_name,
    normalize_tag_name,
    parse_tag_import,
)

from apps.api.tag_dictionary_routes import create_tag_dictionary_router


def _scope(role: MembershipRole = MembershipRole.EDITOR, workspace_id: str | None = None) -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=workspace_id or opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=role,
    )


def test_normalization_and_display() -> None:
    assert normalize_tag_name(" Blue  Hair ") == "blue_hair"
    assert normalize_tag_name("\\(cosplay\\)") == "(cosplay)"
    assert display_tag_name("blue_hair") == "blue hair"
    assert display_tag_name(">_<") == ">_<"
    with pytest.raises(TagDictionaryValidationError):
        normalize_tag_name("a, b")


def test_builtin_starter_set_is_small_and_consistent() -> None:
    entries = builtin_entries()
    names = [entry.name for entry in entries]
    assert 50 < len(entries) < 1000
    assert len(names) == len(set(names))
    assert all(entry.source == "builtin" for entry in entries)


@pytest.mark.asyncio
async def test_suggest_matches_name_alias_and_japanese_alias() -> None:
    store = InMemoryTagDictionaryStore()
    scope = _scope()
    assert (await store.suggest(scope, "blue h"))[0].name == "blue_hair"
    japanese = await store.suggest(scope, "金髪")
    assert japanese[0].name == "blonde_hair" and japanese[0].matched == "金髪"
    alias = await store.suggest(scope, "eye_contact")
    assert alias[0].name == "looking_at_viewer" and alias[0].matched == "eye_contact"


@pytest.mark.asyncio
async def test_custom_entries_favorites_and_workspace_isolation() -> None:
    store = InMemoryTagDictionaryStore()
    scope = _scope()
    other = _scope()
    await store.upsert(scope, "my oc", {"category": "character", "ja_aliases": ["うちの子"], "related": ["blue hair"]})
    assert (await store.suggest(scope, "うちの"))[0].name == "my_oc"
    assert await store.suggest(other, "うちの") == []
    favorite = await store.set_favorite(scope, "blush", True)
    assert favorite.favorite is True and favorite.source == "builtin"
    ranked = [entry.name for entry in await store.suggest(scope, "bl")]
    assert ranked[0] == "blush"
    related = [entry.name for entry in await store.related(scope, ["my_oc"])]
    assert "blue_hair" in related


@pytest.mark.asyncio
async def test_related_excludes_present_tags_and_uses_reverse_links() -> None:
    store = InMemoryTagDictionaryStore()
    scope = _scope()
    related = [entry.name for entry in await store.related(scope, ["twintails", "hair_ribbon"])]
    assert "twintails" not in related and "hair_ribbon" not in related
    assert "hair_bow" in related


@pytest.mark.asyncio
async def test_builtin_delete_hides_only_in_workspace_and_viewer_cannot_write() -> None:
    store = InMemoryTagDictionaryStore()
    scope = _scope()
    await store.delete(scope, "blush")
    assert "blush" not in [entry.name for entry in await store.suggest(scope, "blush")]
    assert "blush" in [entry.name for entry in await store.suggest(_scope(), "blush")]
    with pytest.raises(TagDictionaryAccessDenied):
        await store.upsert(_scope(MembershipRole.VIEWER), "x", {})


@pytest.mark.asyncio
async def test_csv_import_keeps_custom_entries_and_reports_bad_rows() -> None:
    store = InMemoryTagDictionaryStore()
    scope = _scope()
    await store.upsert(scope, "hatsune_miku", {"category": "character", "description": "mine"})
    content = 'name,category,count,aliases\nhatsune_miku,4,90000,"miku"\nkagamine_rin,4,50000,"rin,鏡音リン"\n"bad, tag",0,1,\n'
    result = await store.import_entries(scope, content, "csv")
    assert result.imported == 1 and result.merged == 1 and result.skipped == 1 and result.errors
    rin = (await store.suggest(scope, "鏡音"))[0]
    assert rin.name == "kagamine_rin" and rin.category == "character" and rin.source == "imported" and rin.aliases == ("rin",)
    miku = (await store.suggest(scope, "hatsune"))[0]
    assert miku.description == "mine" and miku.source == "custom"


def test_json_import_parser_validates_shape() -> None:
    rows, errors, skipped = parse_tag_import('{"entries": [{"name": "a b", "category": "style"}, 3]}', "json")
    assert [row[0] for row in rows] == ["a_b"] and skipped == 1 and not errors
    with pytest.raises(TagDictionaryValidationError):
        parse_tag_import('{"entries": 1}', "json")


def test_http_contract() -> None:
    scope = _scope()
    app = FastAPI()
    app.include_router(create_tag_dictionary_router(InMemoryTagDictionaryStore(), lambda: scope))
    client = TestClient(app)
    suggestions = client.get("/api/v1/tag-dictionary/suggest", params={"q": "twin"})
    assert suggestions.status_code == 200
    assert suggestions.headers["cache-control"] == "no-store"
    first = suggestions.json()["items"][0]
    assert first["name"] == "twintails" and first["display"] == "twintails" and first["source"] == "builtin"
    put = client.put("/api/v1/tag-dictionary/entries/my%20tag", json={"category": "custom", "ja_aliases": ["テスト"]})
    assert put.status_code == 200 and put.json()["name"] == "my_tag"
    assert client.put("/api/v1/tag-dictionary/entries/x", json={"category": "nope"}).status_code == 422
    fav = client.post("/api/v1/tag-dictionary/entries/my_tag/favorite", json={"favorite": True})
    assert fav.json()["favorite"] is True
    listed = client.get("/api/v1/tag-dictionary/entries", params={"favorite": "true"}).json()
    assert [item["name"] for item in listed["items"]] == ["my_tag"]
    related = client.get("/api/v1/tag-dictionary/related", params=[("tags", "1girl"), ("tags", "solo")])
    assert related.status_code == 200 and all(item["name"] not in {"1girl", "solo"} for item in related.json()["items"])
    imported = client.post("/api/v1/tag-dictionary/import", json={"format": "csv", "content": "foo_bar,0,10,\n"})
    assert imported.json() == {"imported": 1, "merged": 0, "alias_merged": 0, "updated": 0, "skipped": 0, "errors": []}
    assert client.delete("/api/v1/tag-dictionary/entries/foo_bar").status_code == 204
    assert client.delete("/api/v1/tag-dictionary/entries/foo_bar").status_code == 404


def test_http_viewer_is_read_only() -> None:
    app = FastAPI()
    viewer = _scope(MembershipRole.VIEWER)
    app.include_router(create_tag_dictionary_router(InMemoryTagDictionaryStore(), lambda: viewer))
    client = TestClient(app)
    assert client.get("/api/v1/tag-dictionary/suggest", params={"q": "smile"}).status_code == 200
    assert client.post("/api/v1/tag-dictionary/entries/smile/favorite", json={"favorite": True}).status_code == 403


@pytest.mark.asyncio
@pytest.mark.skipif(not os.environ.get("GENERATION_STUDIO_TEST_DATABASE_URL"), reason="dedicated PostgreSQL URL not configured")
async def test_real_postgres_tag_dictionary_round_trip() -> None:
    from generation_studio.tag_dictionary_postgres import PostgresTagDictionaryStore
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    engine = create_async_engine(os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"])
    factory = async_sessionmaker(engine, expire_on_commit=False)
    workspace_id = opaque_id("wsp")
    scope = _scope(workspace_id=workspace_id)
    try:
        async with factory() as session:
            async with session.begin():
                await session.execute(text("INSERT INTO workspaces (id, name, policy_version) VALUES (:id, 'tag test', 1)"), {"id": workspace_id})
        store = PostgresTagDictionaryStore(factory)
        await store.upsert(scope, "my oc", {"category": "character", "ja_aliases": ["うちの子"], "related": ["blue_hair"]})
        assert (await store.suggest(scope, "うちの"))[0].name == "my_oc"
        assert (await store.set_favorite(scope, "blush", True)).favorite is True
        assert (await store.suggest(scope, "bl"))[0].name == "blush"
        result = await store.import_entries(scope, "kagamine_rin,4,50000,\"rin,鏡音リン\"\nmy_oc,4,1,\n", "csv")
        assert result.imported == 1 and result.merged == 1 and result.skipped == 0
        assert (await store.suggest(scope, "鏡音"))[0].name == "kagamine_rin"
        import json
        result = await store.import_entries(scope, json.dumps({"entries": [
            {"name": "rin", "post_count": 90000, "sources": {"tags_gallery": {"slug": "rin"}}},
            {"name": "blush", "aliases": ["rosy_face"], "sources": {"tags_gallery": {"slug": "blush"}}},
            {"name": "my_oc", "description": "ignored", "sources": {"tags_gallery": {"slug": "oc"}}},
        ]}), "json")
        assert result.merged == 3 and result.alias_merged == 1
        rin = next(e for e in await store.suggest(scope, "kagamine") if e.name == "kagamine_rin")
        assert rin.post_count == 90000 and rin.sources["tags_gallery"]["slug"] == "rin"
        blush = next(e for e in await store.suggest(scope, "blush") if e.name == "blush")
        assert blush.ja_aliases and blush.favorite and "rosy_face" in blush.aliases
        custom = next(e for e in await store.suggest(scope, "my_oc") if e.name == "my_oc")
        assert custom.description == "" and custom.sources["tags_gallery"]["slug"] == "oc"
        # favorite と import が並行しても、更新済みのお気に入りを失わない。
        import asyncio
        await asyncio.gather(
            store.set_favorite(scope, "smile", True),
            store.import_entries(scope, json.dumps({"entries": [{"name": "smile", "post_count": 10}]}), "json"),
        )
        smile = next(e for e in await store.suggest(scope, "smile") if e.name == "smile")
        assert smile.favorite and smile.post_count == 10
        assert "blue_hair" in [entry.name for entry in await store.related(scope, ["my_oc"])]
        assert "my_oc" in [entry.name for entry in await store.related(scope, ["blue_hair"])]
        await store.delete(scope, "smile")
        assert "smile" not in [entry.name for entry in await store.suggest(scope, "smile")]
        items, total = await store.list_entries(scope, favorite=True)
        assert [item.name for item in items] == ["blush"] and total == 1
        # A new store instance sees the same durable state (restart).
        assert (await PostgresTagDictionaryStore(factory).suggest(scope, "うちの"))[0].name == "my_oc"
    finally:
        async with factory() as session:
            async with session.begin():
                await session.execute(text("DELETE FROM workspaces WHERE id = :id"), {"id": workspace_id})
        await engine.dispose()


def test_full_app_wires_tag_dictionary_routes_with_authenticated_scope() -> None:
    from apps.api.main import create_app

    scope = ScopeContext(principal_id="prn_tagdictapi0001", session_id="ses_tagdictapi0001", workspace_id="wsp_tagdictapi0001", project_id="prj_tagdictapi0001", role=MembershipRole.EDITOR)
    with TestClient(create_app(scope=scope)) as client:
        response = client.get("/api/v1/tag-dictionary/suggest", params={"q": "smil"})
        assert response.status_code == 200, response.text
        assert response.json()["items"][0]["name"] == "smile"


@pytest.mark.asyncio
async def test_import_merge_aliases_builtin_custom_and_sources() -> None:
    import json
    store = InMemoryTagDictionaryStore()
    scope = _scope()
    await store.upsert(scope, "mine", {"description": "保持", "aliases": ["mine_alias"], "favorite": True})
    await store.upsert(scope, "occupied", {})
    payload = {"entries": [
        {"name": "mine_alias", "description": "変更", "post_count": 99, "sources": {"tags_gallery": {"slug": "one"}}},
        {"name": "blush", "category": "character", "aliases": ["red_face", "occupied"], "post_count": 100,
         "sources": {"tags_gallery": {"slug": "old"}}},
        {"name": "blush", "category": "artist", "aliases": ["red_face", "new_alias"], "post_count": 3,
         "sources": {"tags_gallery": {"slug": "new"}, "other_source": {"count": 1}}},
        {"name": "red_face", "post_count": 200},
        {"name": "red_face", "sources": {"tags_gallery": {"slug": "red_face"}}},
    ]}
    result = await store.import_entries(scope, json.dumps(payload), "json")
    assert (result.imported, result.merged, result.alias_merged) == (0, 5, 3)
    mine = (await store.suggest(scope, "mine"))[0]
    assert mine.description == "保持" and mine.post_count == 0 and mine.favorite
    assert mine.sources["tags_gallery"]["slug"] == "one"
    blush = next(e for e in await store.suggest(scope, "blush") if e.name == "blush")
    assert blush.ja_aliases and blush.category == "character" and blush.post_count == 200
    assert "red_face" in blush.aliases and "new_alias" in blush.aliases and "occupied" not in blush.aliases
    assert blush.sources["tags_gallery"]["slug"] == "new" and "other_source" in blush.sources
    assert not any(e.name == "red_face" for e in (await store.list_entries(scope))[0])


def test_sources_validation() -> None:
    from pydantic import ValidationError
    from generation_studio.tag_dictionary import TagEntryInput
    TagEntryInput(sources={"tags_gallery": {"url": "https://tags.gallery/artist/example", "models": {"v5": {"top_score": 3}}}})
    for value in ({"Bad": {}}, {"ok": {"token": "x"}}, {"ok": {"url": "https://evil.invalid/x"}}, {"ok": {"path": "C:\\secret"}}, {"ok": {"value": "x" * 17000}}):
        with pytest.raises(ValidationError):
            TagEntryInput(sources=value)


@pytest.mark.asyncio
async def test_merge_over_limit_is_reported_without_losing_aliases() -> None:
    import json
    store = InMemoryTagDictionaryStore()
    scope = _scope()
    names = [f"alias_{i}" for i in range(32)]
    await store.import_entries(scope, json.dumps({"entries": [{"name": "limit_case", "aliases": names}]}), "json")
    result = await store.import_entries(scope, json.dumps({"entries": [{"name": "limit_case", "aliases": ["extra"]}]}), "json")
    assert result.skipped == 1 and result.merged == 0 and "aliases exceeds limit" in result.errors[0]
    entry = next(e for e in await store.suggest(scope, "limit_case") if e.name == "limit_case")
    assert list(entry.aliases) == names
