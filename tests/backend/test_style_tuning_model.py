"""合成特徴だけでGaussian式・再計算・探索契約を検証する。実provider費用は発生しない。"""

from copy import deepcopy

import numpy as np
import pytest
from generation_studio.style_tuning import (
    ALGORITHM,
    ArtistCatalog,
    StyleChampion,
    StyleRating,
    StyleRecipe,
    StyleTuningError,
    WeightedArtist,
    WeightedTag,
    digest,
    parse_manual_pool,
    rank_artists,
    render_nai_prompt_parts,
    select_batch,
    update_batch_champion,
)
from generation_studio.style_tuning_model import (
    NEW_ALGORITHM,
    NUMERICS,
    PARAMETERS,
    _GaussianSystem,
    artist_posteriors,
    build_features,
    build_region_features,
    features_from_manifest,
    region_posteriors,
    thompson_artists,
    validate_features,
)
from pydantic import ValidationError


def catalog(count=12, regions=3):
    return ArtistCatalog(
        candidates=[
            {"artist_id": f"a{i}", "tag": f"artist:example_{i}", "region": f"region {i % regions}"}
            for i in range(count)
        ]
    )


def rating(artist="a0", stars=5, batch="b0", phase="artists", model="nai-test"):
    return StyleRating(
        model=model,
        phase=phase,
        batch_id=batch,
        recipe=StyleRecipe(artists=(WeightedArtist(artist_id=artist),)),
        stars=stars,
    )


def test_feature_manifest_replays_pca_axes_and_region_with_hash():
    candidates = catalog()
    rng = np.random.Generator(np.random.PCG64(99))
    axes, embeddings = rng.uniform(0, 100, (12, 6)), rng.uniform(-1, 1, (12, 24))
    bundle = build_features(candidates, axes, embeddings, dataset_sha256="a" * 64)
    manifest = bundle["manifest"]
    assert bundle == build_features(candidates, axes, embeddings, dataset_sha256="a" * 64)
    assert manifest["feature_definition"]["pca_dimensions"] == 16
    assert manifest["dataset_sha256"] == "a" * 64
    assert manifest["seed"] == 0
    assert manifest["numerics"] == NUMERICS
    assert manifest["parameters"] == PARAMETERS
    np.testing.assert_allclose(
        features_from_manifest(candidates, axes, embeddings, manifest),
        bundle["vectors"],
        atol=1e-12,
    )
    assert validate_features(candidates, bundle).shape == (12, 32)
    bad = deepcopy(bundle)
    bad["vectors"][0][0] += 1
    with pytest.raises(StyleTuningError, match="snapshot"):
        validate_features(candidates, bad)
    bad = deepcopy(bundle)
    bad["manifest"]["parameters"]["batch_variance"] = 0
    bad["sha256"] = digest({k: v for k, v in bad.items() if k != "sha256"})
    with pytest.raises(StyleTuningError):
        validate_features(candidates, bad)
    # 数値解法・近似の版が変わったsnapshotを黙って別方式で再計算しない。
    bad = deepcopy(bundle)
    bad["manifest"]["numerics"]["uncertainty_samples"] = 32
    bad["sha256"] = digest({k: v for k, v in bad.items() if k != "sha256"})
    with pytest.raises(StyleTuningError):
        validate_features(candidates, bad)


def test_zero_variance_axes_embeddings_are_finite_and_explicitly_zero_padded():
    candidates = catalog()
    bundle = build_features(candidates, [[50] * 6] * 12, np.ones((12, 4)), dataset_sha256="b" * 64)
    vectors = validate_features(candidates, bundle)
    assert np.isfinite(vectors).all()
    assert np.count_nonzero(vectors[:, :22]) == 0
    assert bundle["manifest"]["pca_active_dimensions"] == 4
    fallback = build_region_features(candidates)
    assert fallback["manifest"]["feature_definition"]["basis"] == "manual-region-only"
    assert fallback["manifest"]["feature_definition"]["pca_dimensions"] == 0


def test_one_observation_closed_form_artist_and_region_regression():
    candidates = catalog(3, 3)
    rows = artist_posteriors(
        candidates, [rating()], model="nai-test", model_features=build_region_features(candidates)
    )
    prior = PARAMETERS["feature_prior_variance"] + PARAMETERS["artist_variance"]
    total = prior + PARAMETERS["batch_variance"] + PARAMETERS["observation_variance"]
    assert rows[0]["predicted_stars"] == pytest.approx(3 + prior / total * 2, abs=1e-12)
    assert rows[0]["uncertainty"] ** 2 == pytest.approx(prior - prior**2 / total, abs=1e-12)
    assert rows[0]["evaluated"] and rows[0]["mean_stars"] == 5
    assert rows[1]["predicted_stars"] == 3 and rows[1]["mean_stars"] is None
    assert not rows[1]["evaluated"] and rows[1]["uncertainty"] > rows[0]["uncertainty"]
    region = region_posteriors(candidates, [rating()], model="nai-test")[0]
    assert region["predicted_stars"] == pytest.approx(4)
    assert region["uncertainty"] ** 2 == pytest.approx(0.5)


def test_common_batch_error_does_not_count_as_independent_evidence():
    candidates = catalog(3, 1)
    features = build_region_features(candidates)
    shared = [rating("a0", batch="one"), rating("a1", batch="one")]
    independent = [rating("a0", batch="one"), rating("a1", batch="two")]
    common = region_posteriors(candidates, shared, model="nai-test")[0]
    separate = region_posteriors(candidates, independent, model="nai-test")[0]
    assert common["uncertainty"] > separate["uncertainty"]
    assert common["predicted_stars"] < separate["predicted_stars"]
    mixed = StyleRating(
        model="nai-test",
        phase="mix",
        batch_id="one",
        recipe=StyleRecipe(
            artists=(WeightedArtist(artist_id="a0"), WeightedArtist(artist_id="a1"))
        ),
        stars=1,
    )
    manual = StyleRating(
        model="nai-test",
        phase="manual",
        batch_id="one",
        recipe=StyleRecipe(manual_artist_tags=(WeightedTag(tag="artist:outside"),)),
        stars=1,
    )
    assert artist_posteriors(
        candidates, shared, model="nai-test", model_features=features
    ) == artist_posteriors(
        candidates,
        [*shared, mixed, manual, rating("a0", stars=1, model="other")],
        model="nai-test",
        model_features=features,
    )


def test_thompson_reproducible_and_rank_is_distinct_from_empirical():
    candidates = catalog()
    observations = [rating("a0"), rating("a1", 1)]
    features = build_region_features(candidates)
    first = thompson_artists(
        candidates, observations, model="nai-test", model_features=features, seed=42
    )
    assert first == thompson_artists(
        candidates, observations, model="nai-test", model_features=features, seed=42
    )
    assert set(first) == {c.artist_id for c in candidates.candidates}
    assert first != thompson_artists(
        candidates, observations, model="nai-test", model_features=features, seed=43
    )
    bayes = rank_artists(candidates, observations, model="nai-test", algorithm=NEW_ALGORITHM)
    assert all(s.predicted_stars is not None and s.uncertainty is not None for s in bayes)
    empirical = rank_artists(candidates, observations, model="nai-test", algorithm=ALGORITHM)
    assert all(s.predicted_stars is None for s in empirical)
    assert any(s.mean_stars is None and not s.evaluated for s in bayes)


def test_matrix_free_solver_equals_dense_gaussian_with_repeated_artist_and_batch():
    rng = np.random.Generator(np.random.PCG64(27))
    x = rng.normal(0, 0.5, (300, 32))
    artists = np.arange(300) % 91
    batches = [f"b{i // 10}" for i in range(300)]
    system = _GaussianSystem(x, artists, batches)
    assert system.dense is None
    batch_array = np.asarray(batches)
    covariance = PARAMETERS["feature_prior_variance"] * (x @ x.T)
    covariance += PARAMETERS["artist_variance"] * (artists[:, None] == artists[None, :])
    covariance += PARAMETERS["batch_variance"] * (batch_array[:, None] == batch_array[None, :])
    covariance += PARAMETERS["observation_variance"] * np.eye(300)
    rhs = rng.normal(size=(300, 4))
    np.testing.assert_allclose(
        system.solve(rhs), np.linalg.solve(covariance, rhs), rtol=1e-8, atol=1e-8
    )


def test_large_observation_predictions_reproducible_without_dense_cross():
    candidates = catalog(50, 5)
    observations = [rating(f"a{i % 50}", (i % 5) + 1, f"batch{i // 10}") for i in range(300)]
    features = build_region_features(candidates)
    first = artist_posteriors(candidates, observations, model="nai-test", model_features=features)
    assert first == artist_posteriors(
        candidates, observations, model="nai-test", model_features=features
    )
    assert all(row["uncertainty"] >= 0 and np.isfinite(row["predicted_stars"]) for row in first)
    assert (
        len(
            thompson_artists(
                candidates, observations, model="nai-test", model_features=features, seed=99
            )
        )
        == 50
    )


def test_blind_single_batches_one_through_ten_unique_and_reproducible():
    candidates = catalog()
    for size in range(1, 11):
        batch = select_batch(
            candidates,
            [],
            model="nai-test",
            phase="artists",
            seed=22,
            batch_size=size,
            algorithm=NEW_ALGORITHM,
        )
        assert len(batch.recipes) == size
        assert len(set(batch.recipes)) == size
        assert batch.champion_index is None
        assert batch == select_batch(
            candidates,
            [],
            model="nai-test",
            phase="artists",
            seed=22,
            batch_size=size,
            algorithm=NEW_ALGORITHM,
        )


def test_mix_challengers_one_change_and_tie_preserves_incumbent():
    candidates = catalog()
    observations = [rating(f"a{i}", 5 - i % 3) for i in range(6)]
    batch = select_batch(
        candidates, observations, model="nai-test", phase="mix", seed=5, batch_size=10
    )
    assert len(batch.recipes) == 10
    incumbent = batch.recipes[batch.champion_index]
    assert update_batch_champion(batch, [4] * 10).recipe == incumbent
    stars = [None] * 10
    assert update_batch_champion(batch, stars).recipe == incumbent
    challenger = (batch.champion_index + 1) % 10
    stars[batch.champion_index], stars[challenger] = 3, 5
    assert update_batch_champion(batch, stars).recipe == batch.recipes[challenger]
    with pytest.raises(StyleTuningError):
        select_batch(candidates, observations, model="nai-test", phase="mix", seed=5, batch_size=1)


def test_manual_pool_inline_weight_safe_namespace_and_initial_recipe_without_evidence():
    pool = parse_manual_pool(
        "@ example_0 = 0.9\n@ outside = 0.7\n@ third = 0.5\n+ soft lighting = 0.8\n- lowres = 1.0"
    )
    assert [(e.tag, e.weight) for e in pool[:3]] == [
        ("artist:example_0", 0.9),
        ("artist:outside", 0.7),
        ("artist:third", 0.5),
    ]
    batch = select_batch(
        catalog(), [], model="nai-test", phase="manual", seed=44, manual_pool=pool, batch_size=10
    )
    initial = batch.recipes[batch.champion_index]
    assert initial.artists[0].artist_id == "a0" and initial.artists[0].weight == 0.9
    assert initial.manual_artist_tags[0].tag == "artist:outside"
    parts = render_nai_prompt_parts(catalog(), initial)
    assert "0.8::soft lighting::" in parts["positive"]
    assert parts["negative"] == "lowres"
    assert all(len(r.negative_tags) == 0 or r.negative_tags[0].weight == 1 for r in batch.recipes)
    for text in (
        "@ foo,bar",
        "+ artist:foo",
        "@ ｆｏｏ",
        "+ 1.5::injection::",
        "@ foo = nan",
        "@ foo = .15",
        "=1.0",
        "@ foo\n@ foo",
    ):
        with pytest.raises((ValidationError, StyleTuningError)):
            parse_manual_pool(text)
    assert parse_manual_pool("@ foo\n=0.6")[0].weight == 0.6
    assert parse_manual_pool("@ foo\n=0.6")[0].initial


def test_manual_default_artist_weights_and_inactive_tag_candidates_survive_structured_roundtrip():
    candidates = catalog()
    pool = parse_manual_pool(
        [
            {"kind": "artist", "tag": "example_0", "weight": 1, "initial": False},
            {"kind": "artist", "tag": "example_1", "weight": 1, "initial": False},
            {"kind": "artist", "tag": "outside", "weight": 1, "initial": False},
            {"kind": "positive", "tag": "soft lighting", "weight": 1, "initial": False},
            {"kind": "negative", "tag": "lowres", "weight": 1, "initial": False},
        ]
    )
    restored = parse_manual_pool([entry.model_dump() for entry in pool])
    assert restored == pool
    batch = select_batch(
        candidates,
        [],
        model="nai-test",
        phase="manual",
        seed=22,
        manual_pool=restored,
        batch_size=2,
    )
    initial = batch.recipes[batch.champion_index]
    assert [a.weight for a in initial.artists] == [1, 0.7]
    assert initial.manual_artist_tags[0].weight == 0.5
    assert initial.positive_tags == () and initial.negative_tags == ()


def test_manual_single_positive_or_negative_pool_allows_baseline_challenger():
    for text in ("+ soft lighting", "- lowres"):
        batch = select_batch(
            catalog(),
            [],
            model="nai-test",
            phase="manual",
            seed=12,
            manual_pool=parse_manual_pool(text),
            batch_size=2,
        )
        assert len(batch.recipes) == 2
        assert all(recipe.artists == () for recipe in batch.recipes)
    negative = select_batch(
        catalog(),
        [],
        model="nai-test",
        phase="manual",
        seed=12,
        manual_pool=parse_manual_pool("- lowres"),
        batch_size=2,
    )
    baseline = negative.recipes[1 - negative.champion_index]
    assert baseline.baseline_only
    assert render_nai_prompt_parts(catalog(), baseline) == {"positive": "", "negative": ""}


def test_manual_champion_scope_and_weighted_negative_are_explicitly_rejected():
    candidates = catalog()
    champion = StyleChampion(
        model="nai-test",
        recipe=StyleRecipe(
            artists=(WeightedArtist(artist_id="a0"), WeightedArtist(artist_id="a1"))
        ),
    )
    with pytest.raises(StyleTuningError) as mismatch:
        select_batch(
            candidates,
            [],
            model="nai-test",
            phase="manual",
            seed=0,
            champion=champion,
            manual_pool=parse_manual_pool("@ outside"),
        )
    assert mismatch.value.code == "manual_champion_pool_mismatch"
    with pytest.raises(StyleTuningError) as unsupported:
        select_batch(
            candidates,
            [],
            model="nai-test",
            phase="manual",
            seed=0,
            manual_pool=parse_manual_pool("@ outside\n- lowres = 0.7"),
        )
    assert unsupported.value.code == "negative_weight_unverified"
