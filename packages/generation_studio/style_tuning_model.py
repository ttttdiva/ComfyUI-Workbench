"""画風探索の再計算可能な Gaussian モデル。通信・生成・永続化を行わない。

既知分散の正規事前と正規尤度を用いる独立実装。星評価は連続近似であり、
順位の予測と実評価は区別する。混合・手動の評価は単独作家の学習へ入れない。
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .style_tuning import ArtistCatalog, StyleRating, StyleTuningError, digest

NEW_ALGORITHM = "hierarchical-gaussian-thompson.v1"
MODEL_LIMITATIONS = (
    "星評価を連続Gaussianとして近似した予測です。実NovelAI画像の品質改善は未実測です。",
    "未評価候補の予測と実測平均は別に表示し、混合・手動評価を単独作家の学習に使用しません。",
    "手動catalogは領域one-hotだけを使用し、Atlasの6軸/PCA16を使用したとは扱いません。",
    "単独観測256件を超える場合の不確かさは、保存seedの64 posterior標本による推定です。",
    "negativeタグの重み付きAPI効果は未検証です。この版の生成はnegative重み1.0に限ります。",
)
FEATURE_SCHEMA = "nai-atlas-model-features.v1"
PCA_VERSION = "centered-covariance-eigh-sign-pivot.v1"
FEATURE_SEED = 0  # 決定的な全件共分散PCA。乱数は使用しないがmanifestに版付きで保存する。
AXES = ("chroma", "contrast", "palette", "warm", "linework", "detail")
PARAMETERS = {
    "prior_mean": 3.0,
    "region_prior_variance": 1.0,
    "feature_prior_variance": 1 / 32,
    "artist_variance": 0.5,
    "batch_variance": 0.4,
    "observation_variance": 0.6,
}
NUMERICS = {
    "dense_observation_limit": 256,
    "uncertainty_method": "analytic-through-limit; posterior-sample-standard-deviation-above-limit",
    "uncertainty_samples": 64,
    "uncertainty_seed": 0,
    "solver_tolerance": 1e-10,
    "solver_max_iterations": 2000,
}


def _scale(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return (values - mean) / scale, mean, scale


def build_features(
    catalog: ArtistCatalog,
    axes: Sequence[Sequence[float]],
    embeddings: np.ndarray,
    *,
    dataset_sha256: str,
) -> dict[str, Any]:
    """安全検証済みの作家だけで6軸/PCA16/領域one-hotを作る。原embeddingは同梱しない。"""
    raw_axes = np.asarray(axes, dtype=np.float64)
    raw_embeddings = np.asarray(embeddings, dtype=np.float64)
    count = len(catalog.candidates)
    if (
        raw_axes.shape != (count, 6)
        or raw_embeddings.ndim != 2
        or raw_embeddings.shape[0] != count
        or raw_embeddings.shape[1] < 1
        or not np.isfinite(raw_axes).all()
        or not np.isfinite(raw_embeddings).all()
        or not isinstance(dataset_sha256, str)
        or len(dataset_sha256) != 64
    ):
        raise StyleTuningError("invalid_model_features", "特徴量の構造が不正です。")
    normalized_axes, axis_mean, axis_scale = _scale(raw_axes)
    embedding_mean = raw_embeddings.mean(axis=0)
    centered = raw_embeddings - embedding_mean
    covariance = centered.T @ centered / count
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(-eigenvalues, kind="stable")[: min(16, raw_embeddings.shape[1])]
    components = eigenvectors[:, order].T.copy()
    # 固有vectorの符号自由度を最大絶対値の座標で固定する。
    for row in components:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    projection, projection_mean, projection_scale = _scale(centered @ components.T)
    pca = np.zeros((count, 16), dtype=np.float64)
    pca[:, : projection.shape[1]] = projection
    regions = sorted({c.region for c in catalog.candidates})
    region_indices = {region: i for i, region in enumerate(regions)}
    region_vectors = np.zeros((count, 10), dtype=np.float64)
    for i, candidate in enumerate(catalog.candidates):
        region_vectors[i, region_indices[candidate.region]] = 1.0
    vectors = np.concatenate((normalized_axes, pca, region_vectors), axis=1)
    manifest = {
        "algorithm": NEW_ALGORITHM,
        "feature_definition": {
            "basis": "atlas-axes-pca-region",
            "axes": list(AXES),
            "pca_dimensions": 16,
            "region_dimensions": 10,
        },
        "normalization": "population-zscore; zero-variance-scale=1",
        "axis_mean": axis_mean.tolist(),
        "axis_scale": axis_scale.tolist(),
        "pca_version": PCA_VERSION,
        "pca_mean": embedding_mean.tolist(),
        "pca_components": components.tolist(),
        "pca_projection_mean": projection_mean.tolist(),
        "pca_scale": projection_scale.tolist(),
        "pca_active_dimensions": len(components),
        "pca_eigenvalues": eigenvalues[order].clip(min=0).tolist(),
        "regions": regions,
        "dataset_sha256": dataset_sha256,
        "catalog_sha256": digest(catalog),
        "seed": FEATURE_SEED,
        "parameters": dict(PARAMETERS),
        "numerics": dict(NUMERICS),
    }
    result = {
        "schema": FEATURE_SCHEMA,
        "manifest": manifest,
        "artist_ids": [c.artist_id for c in catalog.candidates],
        "regions": [c.region for c in catalog.candidates],
        "vectors": vectors.tolist(),
    }
    result["sha256"] = digest(result)
    return result


def build_region_features(catalog: ArtistCatalog) -> dict[str, Any]:
    """手動catalogは領域one-hotだけを使用する。Atlas6軸/PCAを使ったとは扱わない。"""
    regions = sorted({c.region for c in catalog.candidates})
    lookup = {region: i for i, region in enumerate(regions)}
    vectors = np.zeros((len(catalog.candidates), 32))
    for i, candidate in enumerate(catalog.candidates):
        vectors[i, 22 + lookup[candidate.region]] = 1
    result = {
        "schema": FEATURE_SCHEMA,
        "manifest": {
            "algorithm": NEW_ALGORITHM,
            "feature_definition": {
                "basis": "manual-region-only",
                "axes": [],
                "pca_dimensions": 0,
                "region_dimensions": 10,
            },
            "normalization": "region-onehot; axes/pca-zero-padding",
            "pca_version": "not-used-region-only.v1",
            "regions": regions,
            "dataset_sha256": digest(catalog),
            "catalog_sha256": digest(catalog),
            "seed": FEATURE_SEED,
            "parameters": dict(PARAMETERS),
            "numerics": dict(NUMERICS),
        },
        "artist_ids": [c.artist_id for c in catalog.candidates],
        "regions": [c.region for c in catalog.candidates],
        "vectors": vectors.tolist(),
    }
    result["sha256"] = digest(result)
    return result


def features_from_manifest(
    catalog: ArtistCatalog,
    axes: Sequence[Sequence[float]],
    embeddings: np.ndarray,
    manifest: dict[str, Any],
) -> np.ndarray:
    """保存済みPCA/正規化を適用する。新たなPCA fittingで版を変えない。"""
    if manifest.get("pca_version") != PCA_VERSION or manifest.get("catalog_sha256") != digest(
        catalog
    ):
        raise StyleTuningError("feature_manifest_mismatch", "特徴量manifestの版が一致しません。")
    axis = (np.asarray(axes) - manifest["axis_mean"]) / manifest["axis_scale"]
    projected = (
        (np.asarray(embeddings) - manifest["pca_mean"]) @ np.asarray(manifest["pca_components"]).T
        - manifest["pca_projection_mean"]
    ) / manifest["pca_scale"]
    pca = np.zeros((len(catalog.candidates), 16))
    pca[:, : projected.shape[1]] = projected
    regions = {region: i for i, region in enumerate(manifest["regions"])}
    onehot = np.zeros((len(catalog.candidates), 10))
    for i, candidate in enumerate(catalog.candidates):
        onehot[i, regions[candidate.region]] = 1
    return np.concatenate((axis, pca, onehot), axis=1)


def validate_features(catalog: ArtistCatalog, bundle: dict[str, Any] | None) -> np.ndarray:
    if bundle is None:
        raise StyleTuningError(
            "missing_model_features", "ベイズ探索には検証済みAtlas特徴量が必要です。"
        )
    try:
        expected_hash = bundle["sha256"]
        if (
            bundle.get("schema") != FEATURE_SCHEMA
            or bundle["manifest"]["algorithm"] != NEW_ALGORITHM
            or bundle["manifest"]["pca_version"] not in {PCA_VERSION, "not-used-region-only.v1"}
            or bundle["manifest"]["catalog_sha256"] != digest(catalog)
            or bundle["manifest"]["parameters"] != PARAMETERS
            or bundle["manifest"]["numerics"] != NUMERICS
            or bundle["artist_ids"] != [c.artist_id for c in catalog.candidates]
            or bundle["regions"] != [c.region for c in catalog.candidates]
            or digest({k: v for k, v in bundle.items() if k != "sha256"}) != expected_hash
        ):
            raise ValueError()
        result = np.asarray(bundle["vectors"], dtype=np.float64)
        if result.shape != (len(catalog.candidates), 32) or not np.isfinite(result).all():
            raise ValueError()
        return result
    except (KeyError, TypeError, ValueError):
        raise StyleTuningError(
            "invalid_model_features", "特徴量snapshotを検証できません。"
        ) from None


def _evidence(
    catalog: ArtistCatalog, ratings: Sequence[StyleRating], model: str
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    indices = {c.artist_id: i for i, c in enumerate(catalog.candidates)}
    selected = [r for r in ratings if r.model == model and r.phase in {"regions", "artists"}]
    if any(r.recipe.artists[0].artist_id not in indices for r in selected):
        raise StyleTuningError("unknown_rating_artist", "評価にカタログ外の作家IDがあります。")
    return (
        np.asarray([indices[r.recipe.artists[0].artist_id] for r in selected], dtype=np.int64),
        np.asarray([r.stars for r in selected], dtype=np.float64),
        [r.batch_id if r.batch_id else f"legacy-independent-{i}" for i, r in enumerate(selected)],
    )


class _GaussianSystem:
    """大きい観測集合は32特徴とartist/batch集約で積を計算し、m×mを確保しない。"""

    def __init__(
        self, x: np.ndarray, indices: np.ndarray, batches: list[str], *, region: bool = False
    ):
        self.x = x
        _, self.artists = np.unique(indices, return_inverse=True)
        _, self.batches = np.unique(np.asarray(batches), return_inverse=True)
        self.feature_variance = (
            PARAMETERS["region_prior_variance"] if region else PARAMETERS["feature_prior_variance"]
        )
        self.artist_variance = 0 if region else PARAMETERS["artist_variance"]
        self.diagonal = (
            self.feature_variance * np.square(x).sum(axis=1)
            + self.artist_variance
            + PARAMETERS["batch_variance"]
            + PARAMETERS["observation_variance"]
        )
        self.dense = None
        if len(x) <= NUMERICS["dense_observation_limit"]:
            self.dense = self.feature_variance * (x @ x.T)
            self.dense += self.artist_variance * (self.artists[:, None] == self.artists[None, :])
            self.dense += PARAMETERS["batch_variance"] * (
                self.batches[:, None] == self.batches[None, :]
            )
            self.dense += PARAMETERS["observation_variance"] * np.eye(len(x))

    def _product(self, values: np.ndarray) -> np.ndarray:
        result = PARAMETERS["observation_variance"] * values
        result += self.feature_variance * self.x @ (self.x.T @ values)
        for groups, variance in (
            (self.artists, self.artist_variance),
            (self.batches, PARAMETERS["batch_variance"]),
        ):
            if len(groups) and variance:
                sums = np.zeros((int(groups.max()) + 1, values.shape[1]))
                np.add.at(sums, groups, values)
                result += variance * sums[groups]
        return result

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        if self.dense is not None:
            return np.linalg.solve(self.dense, rhs)
        # Jacobi前処理付きblock CG。各右辺は独立に収束判定し、評価を削らない。
        vector = rhs.ndim == 1
        values = rhs[:, None] if vector else rhs
        result = np.zeros_like(values)
        residual = values.copy()
        tolerance = NUMERICS["solver_tolerance"] * np.maximum(1, np.linalg.norm(values, axis=0))
        z = residual / self.diagonal[:, None]
        direction = z.copy()
        previous = np.sum(residual * z, axis=0)
        for _ in range(NUMERICS["solver_max_iterations"]):
            active = np.linalg.norm(residual, axis=0) > tolerance
            if not active.any():
                return result[:, 0] if vector else result
            direction[:, ~active] = 0
            product = self._product(direction)
            denominator = np.sum(direction * product, axis=0)
            step = np.divide(
                previous, denominator, out=np.zeros_like(previous), where=active & (denominator > 0)
            )
            result += direction * step
            residual -= product * step
            z = residual / self.diagonal[:, None]
            current = np.sum(residual * z, axis=0)
            ratio = np.divide(
                current, previous, out=np.zeros_like(current), where=active & (previous > 0)
            )
            direction = z + direction * ratio
            previous = current
        raise StyleTuningError(
            "model_solver_not_converged", "数値解法が収束しませんでした。評価は保存されています。"
        )


def _fit(
    catalog: ArtistCatalog, ratings: Sequence[StyleRating], model: str, vectors: np.ndarray
) -> tuple[np.ndarray, np.ndarray, list[str], _GaussianSystem, np.ndarray]:
    indices, stars, batches = _evidence(catalog, ratings, model)
    x = vectors[indices]
    system = _GaussianSystem(x, indices, batches)
    alpha = system.solve(stars - PARAMETERS["prior_mean"])
    return indices, stars, batches, system, alpha


def _posterior_samples(
    vectors: np.ndarray,
    indices: np.ndarray,
    batches: list[str],
    system: _GaussianSystem,
    alpha: np.ndarray,
    *,
    seed: int,
    count: int,
) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed))
    beta = rng.normal(0, np.sqrt(PARAMETERS["feature_prior_variance"]), (32, count))
    biases = rng.normal(0, np.sqrt(PARAMETERS["artist_variance"]), (len(vectors), count))
    prior = vectors @ beta + biases
    batch_lookup = {b: i for i, b in enumerate(dict.fromkeys(batches))}
    batch_values = rng.normal(0, np.sqrt(PARAMETERS["batch_variance"]), (len(batch_lookup), count))
    observed_prior = prior[indices] + batch_values[[batch_lookup[b] for b in batches]]
    observed_prior += rng.normal(
        0, np.sqrt(PARAMETERS["observation_variance"]), (len(indices), count)
    )
    correction = alpha[:, None] - system.solve(observed_prior)
    beta += PARAMETERS["feature_prior_variance"] * vectors[indices].T @ correction
    np.add.at(biases, indices, PARAMETERS["artist_variance"] * correction)
    return PARAMETERS["prior_mean"] + vectors @ beta + biases


def artist_posteriors(
    catalog: ArtistCatalog,
    ratings: Sequence[StyleRating],
    *,
    model: str,
    model_features: dict[str, Any],
) -> list[dict[str, Any]]:
    """潜在的な作家評価の平均・標準偏差。未評価の平均を実測平均に代用しない。"""
    vectors = validate_features(catalog, model_features)
    indices, stars, batches, system, alpha = _fit(catalog, ratings, model, vectors)
    means = PARAMETERS["prior_mean"] + vectors @ (
        PARAMETERS["feature_prior_variance"] * vectors[indices].T @ alpha
    )
    np.add.at(means, indices, PARAMETERS["artist_variance"] * alpha)
    if len(indices) <= NUMERICS["dense_observation_limit"]:
        cross = PARAMETERS["feature_prior_variance"] * (vectors @ vectors[indices].T)
        cross += PARAMETERS["artist_variance"] * (
            np.arange(len(vectors))[:, None] == indices[None, :]
        )
        variance = PARAMETERS["feature_prior_variance"] * np.square(vectors).sum(axis=1)
        variance += PARAMETERS["artist_variance"]
        if len(indices):
            variance -= np.einsum("ij,ji->i", cross, system.solve(cross.T))
        deviations = np.sqrt(variance.clip(min=0))
    else:
        samples = _posterior_samples(
            vectors,
            indices,
            batches,
            system,
            alpha,
            seed=NUMERICS["uncertainty_seed"],
            count=NUMERICS["uncertainty_samples"],
        )
        deviations = samples.std(axis=1, ddof=1)
    counts = np.bincount(indices, minlength=len(vectors))
    sums = np.bincount(indices, weights=stars, minlength=len(vectors))
    return [
        {
            "artist_id": candidate.artist_id,
            "region": candidate.region,
            "mean_stars": float(sums[i] / counts[i]) if counts[i] else None,
            "rating_count": int(counts[i]),
            "evaluated": bool(counts[i]),
            "predicted_stars": float(means[i]),
            "uncertainty": float(deviations[i]),
            "lower_stars": float(means[i] - 1.96 * deviations[i]),
            "upper_stars": float(means[i] + 1.96 * deviations[i]),
        }
        for i, candidate in enumerate(catalog.candidates)
    ]


def thompson_artists(
    catalog: ArtistCatalog,
    ratings: Sequence[StyleRating],
    *,
    model: str,
    model_features: dict[str, Any],
    seed: int,
) -> tuple[str, ...]:
    """同じposteriorから相関を保って1標本を引き、全候補を順位付けする。"""
    if type(seed) is not int or not 0 <= seed < (1 << 32):
        raise StyleTuningError("invalid_seed", "Seedは0〜4294967295の整数です。")
    vectors = validate_features(catalog, model_features)
    indices, _, batches, system, alpha = _fit(catalog, ratings, model, vectors)
    sampled = _posterior_samples(vectors, indices, batches, system, alpha, seed=seed, count=1)[:, 0]
    order = np.argsort(-sampled, kind="stable")
    return tuple(catalog.candidates[i].artist_id for i in order)


def region_posteriors(
    catalog: ArtistCatalog, ratings: Sequence[StyleRating], *, model: str
) -> list[dict[str, Any]]:
    """領域別Gaussian posterior。batch共通誤差を尤度共分散へ含める。"""
    indices, stars, batches = _evidence(catalog, ratings, model)
    regions = sorted({c.region for c in catalog.candidates})
    lookup = {r: i for i, r in enumerate(regions)}
    observed = np.asarray([lookup[catalog.candidates[i].region] for i in indices], dtype=np.int64)
    design = np.eye(len(regions))[observed]
    system = _GaussianSystem(design, observed, batches, region=True)
    cross = PARAMETERS["region_prior_variance"] * design.T
    mean = PARAMETERS["prior_mean"] + cross @ system.solve(stars - PARAMETERS["prior_mean"])
    variance = np.full(len(regions), PARAMETERS["region_prior_variance"])
    if len(indices):
        variance -= np.einsum("ij,ji->i", cross, system.solve(cross.T))
    result = []
    for i, region in enumerate(regions):
        values = stars[observed == i]
        std = float(np.sqrt(max(0, variance[i])))
        result.append(
            {
                "region": region,
                "mean_stars": float(values.mean()) if len(values) else None,
                "rating_count": len(values),
                "evaluated": bool(len(values)),
                "predicted_stars": float(mean[i]),
                "uncertainty": std,
                "lower_stars": float(mean[i] - 1.96 * std),
                "upper_stars": float(mean[i] + 1.96 * std),
            }
        )
    return result
