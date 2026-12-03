"""手動カタログ・実評価・局所混合の契約。実API・画像生成・ネットワークは使わない。"""

import json
import math
from copy import deepcopy
from unittest.mock import patch

import pytest
from generation_studio.style_tuning import (
    ALGORITHM,
    LIMITATIONS,
    MAX_CATALOG_BYTES,
    MAX_SEED,
    ArtistCatalog,
    StyleChampion,
    StylePair,
    StyleRating,
    StyleRecipe,
    StyleTuningError,
    WeightedArtist,
    artist_pool,
    canonical,
    digest,
    parse_catalog,
    rank_artists,
    rank_regions,
    render_nai_tags,
    select_pair,
    top_materials,
    update_champion,
)
from pydantic import ValidationError


def catalog_payload(count=12, regions=6):
    return {
        "schema": "nai-artist-catalog.v1",
        "candidates": [
            {
                "artist_id": f"artist_{i}",
                "tag": f"artist:example_{i}",
                "region": f"region_{i % regions}",
                "neighbors": [f"artist_{(i + 1) % count}"],
            }
            for i in range(count)
        ],
    }


def catalog(count=12, regions=6):
    return parse_catalog(catalog_payload(count, regions))


def recipe(*ids, quality_tags=()):
    return StyleRecipe(
        artists=tuple(WeightedArtist(artist_id=artist_id) for artist_id in ids),
        quality_tags=quality_tags,
    )


def rating(artist_id, stars, *, model="nai-v4.5", phase="artists"):
    return StyleRating(model=model, phase=phase, recipe=recipe(artist_id), stars=stars)


def six_ratings(model="nai-v4.5"):
    return [rating(f"artist_{i}", 5 - i // 2, model=model) for i in range(6)]


def test_catalog_round_trip_frozen_and_reproducible_digest():
    data = catalog_payload()
    parsed = parse_catalog(json.dumps(data).encode())
    assert parsed.model_dump(mode="json", by_alias=True) == data
    assert parse_catalog(parsed.model_dump(mode="json", by_alias=True)) == parsed
    assert digest(parsed) == digest(data)
    assert json.loads(canonical(parsed)) == data
    with pytest.raises(ValidationError):
        parsed.candidates[0].region = "changed"
    assert isinstance(parsed.candidates, tuple)
    assert isinstance(parsed.candidates[0].neighbors, tuple)


def test_artist_tag_normalization_and_unicode_names():
    data = catalog_payload(2, 1)
    data["candidates"][0]["tag"] = "架空作家 (test)"
    parsed = parse_catalog(data)
    assert parsed.candidates[0].tag == "artist:架空作家 (test)"


@pytest.mark.parametrize(
    "field,value",
    [
        ("artist_id", "../escape"),
        ("artist_id", "bad id"),
        ("artist_id", 7),
        ("artist_id", "a" * 65),
        ("tag", "artist:"),
        ("tag", "foo, artist:bar"),
        ("tag", "1.5::artist:bar::"),
        ("tag", "artist:{foo}"),
        ("tag", "artist:[foo]"),
        ("tag", "artist:<script>"),
        ("tag", "artist:foo\nbar"),
        ("tag", "artist:foo\u200bbar"),
        ("tag", "artist:ｆｏｏ"),
        ("tag", "artist:foo\\bar"),
        ("tag", "artist:foo|bar"),
        ("tag", "artist:foo（bar）"),
        ("tag", "artist: foo"),
        ("tag", "artist:foo "),
        ("tag", "artist:foo)(bar"),
        ("tag", "artist:---"),
        ("tag", "a" * 161),
        ("region", ""),
        ("region", "unsafe\tregion"),
        ("region", "r" * 81),
        ("neighbors", ["artist_0"]),
        ("neighbors", ["unknown"]),
        ("neighbors", ["artist_1", "artist_1"]),
    ],
)
def test_reject_invalid_candidate_fields(field, value):
    data = catalog_payload()
    data["candidates"][0][field] = value
    with pytest.raises(ValidationError):
        parse_catalog(data)


@pytest.mark.parametrize("count", [0, 1, 25_001])
def test_reject_empty_insufficient_and_oversized_catalogs(count):
    with pytest.raises(ValidationError):
        parse_catalog(catalog_payload(count, 1))


def test_reject_duplicate_ids_tags_unknown_fields_and_excess_regions():
    baseline = catalog_payload()
    for field in ("artist_id", "tag"):
        data = deepcopy(baseline)
        data["candidates"][1][field] = data["candidates"][0][field]
        with pytest.raises(ValidationError):
            parse_catalog(data)
    data = deepcopy(baseline)
    data["candidates"][1]["tag"] = "EXAMPLE 0"
    with pytest.raises(ValidationError):
        parse_catalog(data)
    for data in (
        {**baseline, "source_url": "https://example.invalid/catalog.json"},
        {**baseline, "schema": "unknown"},
        catalog_payload(11, 11),
    ):
        with pytest.raises(ValidationError):
            parse_catalog(data)


def test_json_boundary_rejects_duplicate_keys_invalid_json_and_large_payload():
    with pytest.raises(StyleTuningError, match="重複"):
        parse_catalog('{"schema":"nai-artist-catalog.v1","schema":"other"}')
    with pytest.raises(StyleTuningError, match="解釈"):
        parse_catalog("not json")
    with pytest.raises(StyleTuningError, match="サイズ"):
        parse_catalog(" " * (MAX_CATALOG_BYTES + 1))
    with pytest.raises(StyleTuningError, match="解釈"):
        parse_catalog(b"\xff")


@pytest.mark.parametrize(
    "weight",
    [
        True,
        False,
        "0.5",
        None,
        0,
        -0.1,
        1.6,
        0.15,
        math.inf,
        -math.inf,
        math.nan,
        1e308,
        10**1000,
    ],
)
def test_weight_domain_rejects_non_grid_or_invalid_numbers(weight):
    with pytest.raises(ValidationError):
        WeightedArtist(artist_id="artist_0", weight=weight)


def test_weight_full_grid_and_recipe_limit():
    for number in range(1, 16):
        assert WeightedArtist(artist_id="artist_0", weight=number / 10).weight == number / 10
    with pytest.raises(ValidationError):
        recipe("artist_0", "artist_0")
    with pytest.raises(ValidationError):
        recipe(*(f"artist_{i}" for i in range(5)))
    with pytest.raises(ValidationError):
        recipe()
    with pytest.raises(ValidationError):
        recipe("artist_0", quality_tags=("arbitrary prompt",))


@pytest.mark.parametrize("stars", [True, 0, 6, 2.5, "3", None])
def test_stars_are_strict_integers_one_to_five(stars):
    with pytest.raises(ValidationError):
        rating("artist_0", stars)


def test_rankings_are_model_scoped_empirical_and_ignore_mix():
    candidates = catalog()
    ratings = [
        rating("artist_0", 5),
        rating("artist_0", 3),
        rating("artist_1", 5),
        rating("artist_0", 1, model="nai-v5"),
        StyleRating(model="nai-v4.5", phase="mix", recipe=recipe("artist_3", "artist_4"), stars=5),
    ]
    ranks = rank_artists(candidates, ratings, model="nai-v4.5")
    assert [(r.artist_id, r.mean_stars, r.rating_count) for r in ranks[:2]] == [
        ("artist_1", 5.0, 1),
        ("artist_0", 4.0, 2),
    ]
    assert all(r.mean_stars is None and r.rating_count == 0 for r in ranks[2:])
    assert top_materials(candidates, ratings, model="nai-v4.5") == ("artist_1", "artist_0")
    v5 = rank_artists(candidates, ratings, model="nai-v5")
    assert v5[0].artist_id == "artist_0" and v5[0].mean_stars == 1
    regions = rank_regions(candidates, ratings, model="nai-v4.5")
    assert regions[0].region == "region_1" and regions[0].mean_stars == 5
    assert top_materials(candidates, ratings, model="unrated-model") == ()


def test_rankings_reject_unknown_current_model_artist():
    with pytest.raises(StyleTuningError) as error:
        rank_artists(catalog(), [rating("unknown", 3)], model="nai-v4.5")
    assert error.value.code == "unknown_rating_artist"


def test_only_solo_weight_one_can_be_artist_evidence():
    for artists in (
        (WeightedArtist(artist_id="artist_0", weight=0.5),),
        recipe("artist_0", "artist_1").artists,
    ):
        with pytest.raises(ValidationError):
            StyleRating(
                model="nai-v4.5", phase="artists", recipe=StyleRecipe(artists=artists), stars=5
            )


def test_top_six_requires_actual_ratings():
    ratings = [rating(f"artist_{i}", 5 if i >= 6 else 3) for i in range(8)]
    materials = top_materials(catalog(), ratings, model="nai-v4.5")
    assert len(materials) == 6 and materials[:2] == ("artist_6", "artist_7")
    assert "artist_8" not in materials


@pytest.mark.parametrize("seed", [-1, MAX_SEED + 1, True, 0.5, "123"])
def test_seed_is_strict_uint32(seed):
    with pytest.raises(StyleTuningError) as error:
        select_pair(catalog(), [], model="nai-v4.5", phase="regions", seed=seed)
    assert error.value.code == "invalid_seed"


@pytest.mark.parametrize(
    "arguments,code",
    [
        ({"model": "nai-v4.5", "phase": "unknown"}, "invalid_phase"),
        ({"model": "bad/model", "phase": "regions"}, "invalid_model"),
    ],
)
def test_selection_rejects_invalid_model_and_phase(arguments, code):
    with pytest.raises(StyleTuningError) as error:
        select_pair(catalog(), [], seed=0, **arguments)
    assert error.value.code == code


def test_regions_cover_all_regions_before_revisiting_and_keep_position_unbiased():
    candidates = catalog(12, 6)
    ratings = []
    seen_regions = set()
    by_id = {c.artist_id: c for c in candidates.candidates}
    for seed in range(3):
        pair = select_pair(candidates, ratings, model="nai-v4.5", phase="regions", seed=seed)
        for side in (pair.left, pair.right):
            artist_id = side.artists[0].artist_id
            assert by_id[artist_id].region not in seen_regions
            seen_regions.add(by_id[artist_id].region)
            ratings.append(rating(artist_id, 3, phase="regions"))
    assert len(seen_regions) == 6
    sides = {
        select_pair(catalog(2, 2), [], model="nai-v4.5", phase="regions", seed=s)
        .left.artists[0]
        .artist_id
        for s in range(40)
    }
    assert sides == {"artist_0", "artist_1"}


def test_single_region_still_selects_two_distinct_candidates():
    pair = select_pair(catalog(2, 1), [], model="nai-v4.5", phase="regions", seed=0)
    assert pair.left.artists[0].artist_id != pair.right.artists[0].artist_id


def test_artist_pool_uses_top_three_regions_and_two_hop_high_rating_neighbors():
    data = catalog_payload(10, 10)
    candidates = parse_catalog(data)
    ratings = [
        rating("artist_0", 5),
        rating("artist_5", 3),
        rating("artist_9", 2),
        rating("artist_4", 1),
    ]
    pool = artist_pool(candidates, ratings, model="nai-v4.5")
    assert set(pool) == {"artist_0", "artist_1", "artist_2", "artist_5", "artist_9"}
    assert "artist_3" not in pool


def test_artist_pool_single_candidate_falls_back_without_duplicate_pair():
    data = catalog_payload(4, 4)
    for candidate in data["candidates"]:
        candidate["neighbors"] = []
    pair = select_pair(
        parse_catalog(data), [rating("artist_0", 3)], model="nai-v4.5", phase="artists", seed=0
    )
    assert pair.left != pair.right


def test_artist_exploration_is_reproducible_pure_and_can_leave_preferred_pool():
    candidates = catalog(10, 10)
    ratings = [rating("artist_0", 5), rating("artist_5", 3), rating("artist_9", 2)]
    original_catalog, original_ratings = deepcopy(candidates), deepcopy(ratings)
    pool = set(artist_pool(candidates, ratings, model="nai-v4.5"))
    has_outside = False
    for seed in range(100):
        with patch("socket.socket", side_effect=AssertionError("ネットワークを使わない")):
            pair = select_pair(candidates, ratings, model="nai-v4.5", phase="artists", seed=seed)
        assert pair == select_pair(
            candidates, ratings, model="nai-v4.5", phase="artists", seed=seed
        )
        ids = {pair.left.artists[0].artist_id, pair.right.artists[0].artist_id}
        assert len(ids) == 2
        has_outside |= bool(ids - pool)
    assert has_outside
    assert candidates == original_catalog and ratings == original_ratings


def test_mix_rejects_insufficient_evidence_and_model_mismatch():
    candidates = catalog()
    with pytest.raises(StyleTuningError) as error:
        select_pair(candidates, [rating("artist_0", 5)], model="nai-v4.5", phase="mix", seed=0)
    assert error.value.code == "insufficient_ratings"
    with pytest.raises(StyleTuningError) as error:
        select_pair(
            candidates,
            six_ratings(),
            model="nai-v4.5",
            phase="mix",
            seed=0,
            champion=StyleChampion(model="nai-v5", recipe=recipe("artist_0", "artist_1")),
        )
    assert error.value.code == "champion_model_mismatch"
    with pytest.raises(StyleTuningError) as error:
        select_pair(
            candidates,
            six_ratings(),
            model="nai-v4.5",
            phase="mix",
            seed=0,
            champion=StyleChampion(model="nai-v4.5", recipe=recipe("artist_0", "artist_8")),
        )
    assert error.value.code == "stale_champion"


def test_mutations_change_exactly_one_place_keep_quality_and_use_only_top_six():
    candidates = catalog()
    ratings = six_ratings()
    materials = set(top_materials(candidates, ratings, model="nai-v4.5"))
    operations, sides = set(), set()
    for count in (2, 3, 4):
        incumbent = StyleChampion(
            model="nai-v4.5",
            recipe=recipe(*(f"artist_{i}" for i in range(count)), quality_tags=("masterpiece",)),
        )
        for seed in range(250):
            pair = select_pair(
                candidates, ratings, model="nai-v4.5", phase="mix", seed=seed, champion=incumbent
            )
            champion_recipe = pair.left if pair.champion_side == "left" else pair.right
            challenger = pair.right if pair.champion_side == "left" else pair.left
            assert champion_recipe == incumbent.recipe
            assert challenger != incumbent.recipe
            assert challenger.quality_tags == incumbent.recipe.quality_tags
            assert 2 <= len(challenger.artists) <= 4
            assert {a.artist_id for a in challenger.artists} <= materials
            assert all(0.1 <= a.weight <= 1.5 for a in challenger.artists)
            before = incumbent.recipe.artists
            after = challenger.artists
            if pair.mutation in {"weight", "replace"}:
                assert len(before) == len(after)
                assert sum(a != b for a, b in zip(before, after, strict=True)) == 1
            elif pair.mutation == "add":
                assert after[:-1] == before and after[-1].weight == 0.5
            else:
                assert any(before[:i] + before[i + 1 :] == after for i in range(len(before)))
            operations.add(pair.mutation)
            sides.add(pair.champion_side)
    assert operations == {"weight", "replace", "add", "remove"}
    assert sides == {"left", "right"}


def test_weight_mutation_boundary_always_produces_valid_different_recipe():
    candidates = catalog(2, 1)
    ratings = [rating("artist_0", 4), rating("artist_1", 5)]
    incumbent = StyleChampion(
        model="nai-v4.5",
        recipe=StyleRecipe(
            artists=(
                WeightedArtist(artist_id="artist_0", weight=0.1),
                WeightedArtist(artist_id="artist_1", weight=1.5),
            )
        ),
    )
    for seed in range(100):
        pair = select_pair(
            candidates, ratings, model="nai-v4.5", phase="mix", seed=seed, champion=incumbent
        )
        assert pair.mutation == "weight"
        assert pair.left != pair.right


def test_tie_preserves_champion_on_either_side_and_challenger_only_wins_strictly():
    candidates = catalog()
    for seed in range(40):
        pair = select_pair(candidates, six_ratings(), model="nai-v4.5", phase="mix", seed=seed)
        original = pair.left if pair.champion_side == "left" else pair.right
        challenger = pair.right if pair.champion_side == "left" else pair.left
        assert update_champion(pair, 4, 4).recipe == original
        assert (
            update_champion(
                pair,
                1 if pair.champion_side == "left" else 5,
                5 if pair.champion_side == "left" else 1,
            ).recipe
            == challenger
        )
        assert (
            update_champion(
                pair,
                5 if pair.champion_side == "left" else 1,
                1 if pair.champion_side == "left" else 5,
            ).recipe
            == original
        )
        assert update_champion(pair, 4, 4).model == "nai-v4.5"
    with pytest.raises(ValidationError):
        update_champion(pair, True, 4)


def test_pair_domain_rejects_multiple_mutations_and_quality_changes():
    left = recipe("artist_0", "artist_1")
    changed_both = StyleRecipe(
        artists=(
            WeightedArtist(artist_id="artist_0", weight=0.5),
            WeightedArtist(artist_id="artist_1", weight=0.5),
        )
    )
    with pytest.raises(ValidationError):
        StylePair(
            model="nai-v4.5",
            phase="mix",
            left=left,
            right=changed_both,
            champion_side="left",
            mutation="weight",
        )
    with pytest.raises(ValidationError):
        StylePair(
            model="nai-v4.5",
            phase="mix",
            left=left,
            right=recipe("artist_0", "artist_2", quality_tags=("masterpiece",)),
            champion_side="left",
            mutation="replace",
        )


def test_weighted_nai_output_contains_only_validated_artists():
    candidates = catalog()
    selected = StyleRecipe(
        artists=(
            WeightedArtist(artist_id="artist_0", weight=1),
            WeightedArtist(artist_id="artist_1", weight=0.7),
        ),
        quality_tags=("very aesthetic", "masterpiece", "no text"),
    )
    assert render_nai_tags(candidates, selected) == (
        "1.0::artist:example_0::, 0.7::artist:example_1::, very aesthetic, masterpiece, no text"
    )
    with pytest.raises(StyleTuningError) as error:
        render_nai_tags(candidates, recipe("unknown"))
    assert error.value.code == "unknown_recipe_artist"


def test_algorithm_limitations_are_explicit_and_no_bundled_data_required():
    assert ALGORITHM == "empirical-balanced-exploration.v1"
    assert any("PCA" in item and "未実装" in item for item in LIMITATIONS)
    assert any("同梱" in item and "無操作で自動取得しません" in item for item in LIMITATIONS)
    assert ArtistCatalog.model_json_schema()["additionalProperties"] is False
