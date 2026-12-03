"""fake台帳の永続版互換性と、辞書を含む確定の原子性。"""

from __future__ import annotations

import asyncio
import copy
import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from generation_studio.character_catalog import (
    CatalogError,
    CharacterCatalogService,
    InMemoryCharacterCatalogStore,
)
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.tag_dictionary import InMemoryTagDictionaryStore, TagRecordState


def scope(workspace="wsp_catalog01", principal="prn_catalog01", role=MembershipRole.OWNER):
    return ScopeContext(
        workspace_id=workspace, principal_id=principal, session_id="ses_catalog01", role=role
    )


@pytest.fixture
def store():
    return InMemoryCharacterCatalogStore(InMemoryTagDictionaryStore())


def legacy_payload(count=None):
    return {
        "works": [
            {"id": "w1", "name": "作品一", "tag": "work_one"},
            {"id": "w2", "name": "作品二", "tag": "work_two"},
        ],
        "characters": [
            {
                "id": "c1",
                "workId": "w1",
                "name": "初音ミク",
                "tag": "hatsune_miku",
                "danbooruCount": count,
                "fav": 5,
                "age": 5,
            },
            {
                "id": "c2",
                "workId": "w2",
                "name": "初音ミク",
                "tag": "hatsune_miku",
                "danbooruCount": 300,
            },
        ],
    }


async def preview(store, payload=None, *, actor=None, format="legacy_export"):
    return await CharacterCatalogService(store, None).preview_import(
        actor or scope(), json.dumps(payload or legacy_payload(), ensure_ascii=False), format
    )


async def commit(store, draft, *, actor=None, selected=None, key=None):
    return await store.commit_import(
        actor or scope(),
        draft["preview_id"],
        draft["checksum"],
        selected
        if selected is not None
        else [item["candidate_id"] for item in draft["candidates"]],
        key or "import-" + uuid4().hex,
    )


async def test_unknown_multiwork_counts_evidence_and_reimport(store):
    draft = await preview(store)
    assert not draft["errors"]
    result = await commit(store, draft)
    assert result == {
        "imported_works": 2,
        "imported_characters": 1,
        "updated_characters": 0,
        "skipped": 0,
        "replayed": False,
    }
    item = (await store.list_characters(scope()))["items"][0]
    assert item["post_count"] == 300 and item["favorite"] is False and len(item["works"]) == 2
    for membership in store.memberships.values():
        assert len(membership["work"]) == len(membership["candidate"]) == 1
        assert "source_evidence" not in membership and "candidates" not in membership
    raw = legacy_payload(900)
    result = await commit(store, await preview(store, raw))
    assert result["updated_characters"] == 1 and result["imported_characters"] == 0
    assert (await store.get_character(scope(), item["character_id"]))["post_count"] == 900
    for candidate in raw["characters"]:
        candidate["danbooruCount"] = None
    await commit(store, await preview(store, raw))
    assert (await store.get_character(scope(), item["character_id"]))["post_count"] == 900
    assert store.tag_dictionary_store._rows[scope().workspace_id]["hatsune_miku"].post_count == 900


async def test_unknown_count_stays_nullable_and_new_vocab_defaults(store):
    raw = legacy_payload()
    raw["characters"] = raw["characters"][:1]
    await commit(store, await preview(store, raw))
    item = (await store.list_characters(scope()))["items"][0]
    assert item["post_count"] is None
    dictionary = store.tag_dictionary_store._rows[scope().workspace_id]["hatsune_miku"]
    assert dictionary.source == "imported" and dictionary.favorite is False
    assert dictionary.aliases == dictionary.related == () and dictionary.description == ""


async def test_unknown_count_ranks_after_real_zero_and_favorite_keeps_priority(store):
    raw = legacy_payload()
    raw["characters"] = [
        {**raw["characters"][0], "tag": "unknown_character", "name": "未取得キャラ"},
        {**raw["characters"][1], "tag": "zero_character", "name": "0件キャラ", "danbooruCount": 0},
    ]
    await commit(store, await preview(store, raw))
    ranked = (await store.list_characters(scope()))["items"]
    assert [item["canonical_tag"] for item in ranked] == ["zero_character", "unknown_character"]
    assert ranked[0]["post_count"] == 0 and ranked[1]["post_count"] is None
    await store.set_favorite(scope(), ranked[1]["character_id"], True)
    favorite_first = (await store.list_characters(scope()))["items"]
    assert favorite_first[0]["canonical_tag"] == "unknown_character"
    assert favorite_first[0]["post_count"] is None


async def test_ranking_search_pagination_and_scope(store):
    raw = legacy_payload(100)
    raw["characters"][1].update(id="c2", tag="second_character", name="二人目", danbooruCount=400)
    await commit(store, await preview(store, raw))
    ranked = (await store.list_characters(scope()))["items"]
    assert ranked[0]["canonical_tag"] == "second_character"
    await store.set_favorite(scope(), ranked[1]["character_id"], True)
    assert (await store.list_characters(scope(), limit=1))["items"][0][
        "canonical_tag"
    ] == "hatsune_miku"
    assert (await store.list_characters(scope(), offset=1))["items"][0][
        "canonical_tag"
    ] == "second_character"
    for query in ("初音", "hatsune miku", "work_one", "作品一"):
        assert (await store.list_characters(scope(), query=query))["total"] == 1
    assert (await store.list_characters(scope(), query="%"))["total"] == 0
    foreign = scope(workspace="wsp_catalog02")
    assert (await store.list_characters(foreign))["total"] == 0
    with pytest.raises(CatalogError) as error:
        await store.list_characters(foreign, work_id=ranked[0]["works"][0]["work_id"])
    assert error.value.status_code == 404


@pytest.mark.parametrize(
    "source,status,category",
    [
        ("custom", "active", "custom"),
        ("builtin", "active", "character"),
        ("imported", "deleted", "character"),
        ("imported", "active", "general"),
        ("imported", "active", "character"),
    ],
)
async def test_dictionary_preserves_manual_fields(store, source, status, category):
    original = TagRecordState(
        name="hatsune_miku",
        category=category,
        aliases=("manual_alias",),
        ja_aliases=("手編集名",),
        description="手編集の説明",
        related=("curated_related",),
        post_count=800,
        favorite=True,
        source=source,
        status=status,
    )
    store.tag_dictionary_store._rows[scope().workspace_id] = {
        original.name: copy.deepcopy(original)
    }
    await commit(store, await preview(store, legacy_payload(1200)))
    current = store.tag_dictionary_store._rows[scope().workspace_id][original.name]
    if source == "imported" and status == "active" and category == "character":
        assert current.post_count == 1200
        current.post_count = original.post_count
        current.updated_at = original.updated_at
    assert current == original


async def test_copyright_unknown_count_preserves_dictionary_observation(store):
    raw = {
        "work": {"danbooru_tag": "work_one", "name": "作品一", "post_count": 8000},
        "characters": [
            {"danbooru_tag": "hatsune_miku", "name": "初音ミク", "post_count": 600, "overlap": 0.9}
        ],
    }
    await commit(store, await preview(store, raw, format="candidate_json"))
    raw["work"].pop("post_count")
    await commit(store, await preview(store, raw, format="candidate_json"))
    assert store.tag_dictionary_store._rows[scope().workspace_id]["work_one"].post_count == 8000
    await commit(store, await preview(store, legacy_payload()))
    assert store.tag_dictionary_store._rows[scope().workspace_id]["work_one"].post_count == 8000


async def test_failed_dictionary_merge_rolls_back_everything(store, monkeypatch):
    await commit(store, await preview(store))
    draft = await preview(store, legacy_payload(1200))
    before = copy.deepcopy(
        (
            store.works,
            store.characters,
            store.memberships,
            store.receipts,
            store.tag_dictionary_store._rows,
        )
    )
    original = store._merge_vocabulary

    def failure(rows, vocabulary):
        original(rows, vocabulary)
        raise RuntimeError("検証用の障害")

    monkeypatch.setattr(store, "_merge_vocabulary", failure)
    with pytest.raises(RuntimeError, match="検証用"):
        await commit(store, draft, key="retry-one")
    assert (
        store.works,
        store.characters,
        store.memberships,
        store.receipts,
        store.tag_dictionary_store._rows,
    ) == before
    monkeypatch.setattr(store, "_merge_vocabulary", original)
    assert (await commit(store, draft, key="retry-one"))["updated_characters"] == 1


async def test_dictionary_and_catalog_curated_data_are_workspace_scoped(store):
    foreign = scope(workspace="wsp_catalog02")
    await commit(store, await preview(store, actor=foreign), actor=foreign)
    foreign_before = copy.deepcopy(store.tag_dictionary_store._rows[foreign.workspace_id])
    await commit(store, await preview(store, legacy_payload(800)))
    item = (await store.list_characters(scope()))["items"][0]
    store.characters[item["character_id"]].update(
        name="手編集名", ja_aliases=["別名"], favorite=True
    )
    store.works[item["works"][0]["work_id"]]["name"] = "手編集作品"
    await commit(store, await preview(store, legacy_payload(1000)))
    current = await store.get_character(scope(), item["character_id"])
    assert (
        current["name"] == "手編集名"
        and current["ja_aliases"] == ["別名"]
        and current["favorite"] is True
    )
    assert "手編集作品" in [work["name"] for work in current["works"]]
    assert store.tag_dictionary_store._rows[foreign.workspace_id] == foreign_before


async def test_concurrent_confirmation_replays_and_changed_selection_conflicts(store):
    draft = await preview(store)
    results = await asyncio.gather(*(commit(store, draft, key="repeated") for _ in range(8)))
    assert sum(not result["replayed"] for result in results) == 1
    store.previews[draft["preview_id"]]["created_at"] = (
        datetime.now(UTC) - timedelta(days=3)
    ).isoformat()
    assert (await commit(store, draft, key="repeated"))["replayed"] is True
    with pytest.raises(CatalogError) as error:
        await commit(
            store, draft, key="repeated", selected=[draft["candidates"][0]["candidate_id"]]
        )
    assert error.value.status_code == 409
    assert len(store.characters) == len(store.receipts) == 1


@pytest.mark.parametrize(
    "other", [scope(workspace="wsp_catalog02"), scope(principal="prn_catalog02")]
)
async def test_preview_creator_scope_and_immutability(store, other):
    draft = await preview(store)
    with pytest.raises(CatalogError) as error:
        await commit(store, draft, actor=other)
    assert error.value.status_code == 404
    saved = store.previews[draft["preview_id"]]
    with pytest.raises(CatalogError):
        await store.save_preview(other, saved)
    with pytest.raises(CatalogError):
        await store.save_preview(scope(), saved | {"checksum": "0" * 64})
    assert not store.characters and not store.tag_dictionary_store._rows
