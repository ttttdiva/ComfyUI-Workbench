"""NAI画風探索の不変契約と純粋関数。生成・通信・永続化はここでは行わない。

旧empirical算法は明示版として維持する。新Gaussian算法はstyle_tuning_modelに分離し、
検証済みAtlasの6軸/PCA16/領域特徴と、個人偏差・batch共通誤差を扱う。
未評価の予測を実測に混ぜず、混合・手動評価は単独作家の学習へ入れない。
"""

from __future__ import annotations

import json
import math
import random
import re
import unicodedata
from collections.abc import Sequence
from hashlib import sha256
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

CATALOG_SCHEMA = "nai-artist-catalog.v1"
MAX_CANDIDATES = 25_000
MAX_CATALOG_BYTES = 8_000_000
MAX_REGIONS = 10
MAX_NEIGHBORS = 10
MAX_SEED = (1 << 32) - 1
ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"
MODEL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,159}$"
Phase = Literal["regions", "artists", "mix", "manual"]
Side = Literal["left", "right"]
Mutation = Literal[
    "weight", "replace", "add", "remove", "manual_artist_tags", "positive_tags", "negative_tags"
]
ArtistId = Annotated[str, Field(strict=True, pattern=ID_PATTERN)]
ModelId = Annotated[str, Field(strict=True, pattern=MODEL_PATTERN)]
Stars = Annotated[int, Field(strict=True, ge=1, le=5)]
QUALITY_TAGS = ("very aesthetic", "masterpiece", "no text")
ALGORITHM = "empirical-balanced-exploration.v1"
LIMITATIONS = (
    "明示取込したカタログのみを使用し、外部データを同梱・無操作で自動取得しません。",
    "32特徴・PCA・ベイズ推定・Thompson samplingは未実装です。",
    "実評価平均と観測数を用いた初期探索であり、未評価作家の画風を予測しません。",
    "混合は実評価上位6人の局所探索です。品質タグ変更とワイルドカードは行いません。",
)


class StyleTuningError(ValueError):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code, self.status = code, status


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)


def canonical(value: Any) -> str:
    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json", by_alias=True)
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def digest(value: Any) -> str:
    return sha256(canonical(value).encode("utf-8")).hexdigest()


def identity(prefix: str, *parts: Any) -> str:
    return f"{prefix}_{digest(parts)[:40]}"


def _plain_name(value: str, *, maximum: int) -> str:
    # NFKCで重み構文に変わる全角記号も通さず、制御文字・URL・prompt delimiterを拒否。
    if not isinstance(value, str) or not 1 <= len(value) <= maximum:
        raise ValueError("名前は長さ制限内の空でない文字列にしてください。")
    if value != value.strip() or value != unicodedata.normalize("NFKC", value):
        raise ValueError("名前の前後空白・互換文字は使用できません。")
    if not any(unicodedata.category(ch)[0] in "LN" for ch in value):
        raise ValueError("名前には文字または数字が必要です。")
    if any(unicodedata.category(ch)[0] not in "LNM" and ch not in " _-.'()" for ch in value):
        raise ValueError("名前には文字・数字・空白と _ - . ' ( ) だけ使用できます。")
    if value.count("(") != value.count(")"):
        raise ValueError("名前の括弧が対応していません。")
    depth = 0
    for ch in value:
        depth += (ch == "(") - (ch == ")")
        if depth < 0:
            raise ValueError("名前の括弧が対応していません。")
    return value


class ArtistCandidate(Frozen):
    artist_id: ArtistId
    tag: str = Field(strict=True, min_length=1, max_length=167)
    region: str = Field(strict=True, min_length=1, max_length=80)
    neighbors: tuple[ArtistId, ...] = Field(default=(), max_length=MAX_NEIGHBORS)

    @field_validator("tag")
    @classmethod
    def valid_tag(cls, value: str) -> str:
        name = value.removeprefix("artist:")
        return f"artist:{_plain_name(name, maximum=160)}"

    @field_validator("region")
    @classmethod
    def valid_region(cls, value: str) -> str:
        return _plain_name(value, maximum=80)

    @model_validator(mode="after")
    def unique_neighbors(self) -> ArtistCandidate:
        if len(self.neighbors) != len(set(self.neighbors)) or self.artist_id in self.neighbors:
            raise ValueError("近傍IDの重複・自己参照は使用できません。")
        return self


class ArtistCatalog(Frozen):
    schema_version: Literal["nai-artist-catalog.v1"] = Field(default=CATALOG_SCHEMA, alias="schema")
    candidates: tuple[ArtistCandidate, ...] = Field(min_length=2, max_length=MAX_CANDIDATES)

    @model_validator(mode="after")
    def consistent(self) -> ArtistCatalog:
        ids = {c.artist_id for c in self.candidates}
        if len(ids) != len(self.candidates):
            raise ValueError("作家IDが重複しています。")
        # NAIで同じ表記として扱われ得る空白/underscoreの重複も材料数に含めない。
        tags = {" ".join(c.tag.casefold().replace("_", " ").split()) for c in self.candidates}
        if len(tags) != len(self.candidates):
            raise ValueError("作家タグが重複しています。")
        if len({c.region for c in self.candidates}) > MAX_REGIONS:
            raise ValueError(f"領域は最大{MAX_REGIONS}件です。")
        if any(set(c.neighbors) - ids for c in self.candidates):
            raise ValueError("カタログに存在しない近傍IDがあります。")
        return self


def parse_catalog(data: str | bytes | dict[str, Any]) -> ArtistCatalog:
    """手動JSONを検証する。URL、ファイルパス、外部データの取得には対応しない。"""
    if isinstance(data, (str, bytes)):
        if len(data.encode("utf-8") if isinstance(data, str) else data) > MAX_CATALOG_BYTES:
            raise StyleTuningError("catalog_too_large", "カタログJSONのサイズ上限を超えています。")

        # 重複JSON keyは通常のJSON parserが黙って最後の値を採用するため明示拒否。
        def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            obj: dict[str, Any] = {}
            for key, value in pairs:
                if key in obj:
                    raise StyleTuningError("duplicate_json_key", "JSONキーが重複しています。")
                obj[key] = value
            return obj

        try:
            data = json.loads(data, object_pairs_hook=unique_keys)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
            raise StyleTuningError(
                "invalid_catalog_json", "カタログJSONを解釈できません。"
            ) from exc
    elif isinstance(data, dict) and len(canonical(data).encode("utf-8")) > MAX_CATALOG_BYTES:
        raise StyleTuningError("catalog_too_large", "カタログJSONのサイズ上限を超えています。")
    return ArtistCatalog.model_validate(data)


class WeightedArtist(Frozen):
    artist_id: ArtistId
    weight: float = Field(default=1.0, ge=0.1, le=1.5)

    @field_validator("weight", mode="before")
    @classmethod
    def tenth(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("重みは0.1〜1.5の数値です。")  # noqa: TRY004 -- Pydantic検証エラーに変換
        if not 0.1 <= value <= 1.5 or not math.isfinite(value):
            raise ValueError("重みは0.1〜1.5の有限数です。")
        if not math.isclose(value * 10, round(value * 10), rel_tol=0, abs_tol=1e-8):
            raise ValueError("重みは0.1刻みです。")
        return round(value * 10) / 10


class WeightedTag(Frozen):
    tag: str = Field(strict=True, min_length=1, max_length=167)
    weight: float = Field(default=1.0, ge=0.1, le=1.5)

    @field_validator("tag")
    @classmethod
    def safe_tag(cls, value: str) -> str:
        if value.startswith("artist:"):
            return "artist:" + _plain_name(value.removeprefix("artist:"), maximum=160)
        return _plain_name(value, maximum=160)

    @field_validator("weight", mode="before")
    @classmethod
    def tenth(cls, value: Any) -> float:
        return WeightedArtist.tenth(value)


class ManualPoolEntry(WeightedTag):
    kind: Literal["artist", "positive", "negative"]
    initial: bool = Field(default=False, strict=True)

    @model_validator(mode="before")
    @classmethod
    def namespace(cls, value: Any) -> Any:
        if isinstance(value, dict) and isinstance(value.get("tag"), str):
            tag = value["tag"]
            if value.get("kind") != "artist" and tag.startswith("artist:"):
                raise ValueError("絵師タグは@候補として指定してください。")
            if value.get("kind") == "artist" and not tag.startswith("artist:"):
                return {**value, "tag": f"artist:{tag}"}
        return value


def parse_manual_pool(
    data: str | Sequence[dict[str, Any] | ManualPoolEntry],
) -> tuple[ManualPoolEntry, ...]:
    """各行の@作家/+positive/-negativeと、直前候補への=初期重みを検証する。"""
    if isinstance(data, str):
        if len(data.encode("utf-8")) > 32_000:
            raise StyleTuningError("manual_pool_too_large", "手動候補が大きすぎます。")
        rows: list[dict[str, Any]] = []
        for line in data.splitlines():
            line = line.strip()
            if not line:
                continue
            if line[0] == "=":
                if not rows or "weight" in rows[-1]:
                    raise StyleTuningError(
                        "invalid_manual_weight", "=重みは直前の候補へ1回指定してください。"
                    )
                try:
                    rows[-1]["weight"] = float(line[1:])
                    rows[-1]["initial"] = True
                except ValueError:
                    raise StyleTuningError(
                        "invalid_manual_weight", "初期重みが不正です。"
                    ) from None
            elif line[0] in "@+-":
                content = line[1:].strip()
                tag, delimiter, raw_weight = content.partition("=")
                row = {
                    "kind": {"@": "artist", "+": "positive", "-": "negative"}[line[0]],
                    "tag": tag.strip(),
                }
                if delimiter:
                    try:
                        row["weight"] = float(raw_weight.strip())
                        row["initial"] = True
                    except ValueError:
                        raise StyleTuningError(
                            "invalid_manual_weight", "初期重みが不正です。"
                        ) from None
                rows.append(row)
            else:
                raise StyleTuningError("invalid_manual_pool", "各行は@、+、-、=で始めてください。")
    else:
        rows = list(data)
    if len(rows) > 100:
        raise StyleTuningError("manual_pool_too_large", "手動候補は100件までです。")
    entries = tuple(ManualPoolEntry.model_validate(row) for row in rows)
    keys = [
        (entry.kind, " ".join(entry.tag.casefold().replace("_", " ").split())) for entry in entries
    ]
    if len(keys) != len(set(keys)):
        raise StyleTuningError("duplicate_manual_pool", "同じ種類の手動候補が重複しています。")
    return entries


class StyleRecipe(Frozen):
    artists: tuple[WeightedArtist, ...] = Field(default=(), max_length=4)
    quality_tags: tuple[Literal["very aesthetic", "masterpiece", "no text"], ...] = Field(
        default=(), max_length=3
    )
    manual_artist_tags: tuple[WeightedTag, ...] = Field(default=(), max_length=4)
    positive_tags: tuple[WeightedTag, ...] = Field(default=(), max_length=20)
    negative_tags: tuple[WeightedTag, ...] = Field(default=(), max_length=20)
    baseline_only: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def unique(self) -> StyleRecipe:
        any_tags = any(
            (self.artists, self.manual_artist_tags, self.positive_tags, self.negative_tags)
        )
        if not any_tags and not self.baseline_only:
            raise ValueError("少なくとも1つの画風候補が必要です。")
        if any_tags and self.baseline_only:
            raise ValueError("タグなしbaselineは画風タグと同時指定できません。")
        if len({a.artist_id for a in self.artists}) != len(self.artists):
            raise ValueError("混合作家は重複できません。")
        if len(set(self.quality_tags)) != len(self.quality_tags):
            raise ValueError("品質タグは重複できません。")
        if len(self.artists) + len(self.manual_artist_tags) > 4:
            raise ValueError("作家は合計4人までです。")
        for tags in (self.manual_artist_tags, self.positive_tags, self.negative_tags):
            if len({" ".join(t.tag.casefold().replace("_", " ").split()) for t in tags}) != len(
                tags
            ):
                raise ValueError("タグは重複できません。")
        if any(not tag.tag.startswith("artist:") for tag in self.manual_artist_tags):
            raise ValueError("手動作家にはartist:タグを指定してください。")
        if any(tag.tag.startswith("artist:") for tag in (*self.positive_tags, *self.negative_tags)):
            raise ValueError("絵師タグは手動作家へ指定してください。")
        return self


class StyleRating(Frozen):
    model: ModelId
    phase: Phase
    recipe: StyleRecipe
    stars: Stars
    batch_id: str | None = Field(default=None, strict=True, min_length=1, max_length=160)

    @model_validator(mode="after")
    def solo_screening(self) -> StyleRating:
        if self.phase in {"regions", "artists"} and (
            len(self.recipe.artists) != 1
            or self.recipe.artists[0].weight != 1.0
            or self.recipe.manual_artist_tags
            or self.recipe.positive_tags
            or self.recipe.negative_tags
            or self.recipe.baseline_only
        ):
            raise ValueError("領域・個人の評価は重み1.0の単独作家に限ります。")
        return self


class StyleChampion(Frozen):
    model: ModelId
    recipe: StyleRecipe


class StylePair(Frozen):
    model: ModelId
    phase: Phase
    left: StyleRecipe
    right: StyleRecipe
    champion_side: Side | None = None
    mutation: Mutation | None = None

    @model_validator(mode="after")
    def valid_pair(self) -> StylePair:
        if self.left == self.right:
            raise ValueError("左右には異なる作家設定が必要です。")
        if any(
            recipe.manual_artist_tags
            or recipe.positive_tags
            or recipe.negative_tags
            or recipe.baseline_only
            for recipe in (self.left, self.right)
        ):
            raise ValueError(
                "旧pair形式は単独・混合作家だけを扱います。手動候補にはbatchを使用してください。"
            )
        if self.left.quality_tags != self.right.quality_tags:
            raise ValueError("左右の品質タグは固定してください。")
        if self.phase == "mix":
            if self.champion_side is None or self.mutation is None:
                raise ValueError("混合比較にはチャンピオン側と変更箇所が必要です。")
            if min(len(self.left.artists), len(self.right.artists)) < 2:
                raise ValueError("混合比較には各側2人以上が必要です。")
            before = self.left.artists if self.champion_side == "left" else self.right.artists
            after = self.right.artists if self.champion_side == "left" else self.left.artists
            valid_mutation = False
            if self.mutation in {"weight", "replace"} and len(before) == len(after):
                differences = [
                    (old, new) for old, new in zip(before, after, strict=True) if old != new
                ]
                if len(differences) == 1:
                    old, new = differences[0]
                    if self.mutation == "weight":
                        valid_mutation = (
                            old.artist_id == new.artist_id
                            and 1 <= abs(round(old.weight * 10) - round(new.weight * 10)) <= 3
                        )
                    else:
                        valid_mutation = old.artist_id != new.artist_id and old.weight == new.weight
            elif self.mutation == "add":
                valid_mutation = (
                    len(after) == len(before) + 1
                    and after[:-1] == before
                    and after[-1].weight == 0.5
                )
            elif self.mutation == "remove":
                valid_mutation = len(after) == len(before) - 1 and any(
                    before[:index] + before[index + 1 :] == after for index in range(len(before))
                )
            if not valid_mutation:
                raise ValueError("挑戦者はチャンピオンの作家設定1か所だけを変更してください。")
        elif self.champion_side is not None or self.mutation is not None:
            raise ValueError("領域・個人の比較にはチャンピオンを指定しません。")
        elif any(
            len(r.artists) != 1 or r.artists[0].weight != 1.0 for r in (self.left, self.right)
        ):
            raise ValueError("領域・個人の比較は重み1.0の単独作家に限ります。")
        return self


class ArtistScore(Frozen):
    artist_id: ArtistId
    region: str
    mean_stars: float | None
    rating_count: int = Field(ge=0)
    predicted_stars: float | None = None
    uncertainty: float | None = None
    lower_stars: float | None = None
    upper_stars: float | None = None
    evaluated: bool = False


class RegionScore(Frozen):
    region: str
    mean_stars: float | None
    rating_count: int = Field(ge=0)
    predicted_stars: float | None = None
    uncertainty: float | None = None
    lower_stars: float | None = None
    upper_stars: float | None = None
    evaluated: bool = False


def _observations(
    catalog: ArtistCatalog, ratings: Sequence[StyleRating], model: str
) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {c.artist_id: [] for c in catalog.candidates}
    for rating in ratings:
        if rating.model != model or rating.phase not in {"regions", "artists"}:
            continue
        if any(a.artist_id not in result for a in rating.recipe.artists):
            raise StyleTuningError("unknown_rating_artist", "評価にカタログ外の作家IDがあります。")
        result[rating.recipe.artists[0].artist_id].append(rating.stars)
    return result


def _mean(values: Sequence[int]) -> float | None:
    return sum(values) / len(values) if values else None


def rank_artists(
    catalog: ArtistCatalog,
    ratings: Sequence[StyleRating],
    *,
    model: str,
    algorithm: str = ALGORITHM,
    model_features: dict[str, Any] | None = None,
) -> tuple[ArtistScore, ...]:
    if algorithm != ALGORITHM:
        from .style_tuning_model import NEW_ALGORITHM, artist_posteriors, build_region_features

        if algorithm != NEW_ALGORITHM:
            raise StyleTuningError("invalid_algorithm", "未対応の探索算法です。")
        scores = [
            ArtistScore.model_validate(row)
            for row in artist_posteriors(
                catalog,
                ratings,
                model=model,
                model_features=model_features or build_region_features(catalog),
            )
        ]
        return tuple(sorted(scores, key=lambda s: (-(s.predicted_stars or 0), s.artist_id)))
    values = _observations(catalog, ratings, model)
    scores = (
        ArtistScore(
            artist_id=c.artist_id,
            region=c.region,
            mean_stars=_mean(values[c.artist_id]),
            rating_count=len(values[c.artist_id]),
            evaluated=bool(values[c.artist_id]),
        )
        for c in catalog.candidates
    )
    return tuple(sorted(scores, key=lambda s: (-(s.mean_stars or 0), -s.rating_count, s.artist_id)))


def rank_regions(
    catalog: ArtistCatalog,
    ratings: Sequence[StyleRating],
    *,
    model: str,
    algorithm: str = ALGORITHM,
    model_features: dict[str, Any] | None = None,
) -> tuple[RegionScore, ...]:
    if algorithm != ALGORITHM:
        from .style_tuning_model import NEW_ALGORITHM, region_posteriors

        if algorithm != NEW_ALGORITHM:
            raise StyleTuningError("invalid_algorithm", "未対応の探索算法です。")
        scores = [
            RegionScore.model_validate(row)
            for row in region_posteriors(catalog, ratings, model=model)
        ]
        return tuple(sorted(scores, key=lambda s: (-(s.predicted_stars or 0), s.region)))
    observations = _observations(catalog, ratings, model)
    values: dict[str, list[int]] = {}
    for candidate in catalog.candidates:
        values.setdefault(candidate.region, []).extend(observations[candidate.artist_id])
    scores = (
        RegionScore(
            region=region, mean_stars=_mean(stars), rating_count=len(stars), evaluated=bool(stars)
        )
        for region, stars in values.items()
    )
    return tuple(sorted(scores, key=lambda s: (-(s.mean_stars or 0), -s.rating_count, s.region)))


def top_materials(
    catalog: ArtistCatalog, ratings: Sequence[StyleRating], *, model: str
) -> tuple[str, ...]:
    """未評価者や混合の評価を単体評価に代用せず、実評価上位6人だけを返す。"""
    return tuple(
        s.artist_id for s in rank_artists(catalog, ratings, model=model) if s.rating_count
    )[:6]


def artist_pool(
    catalog: ArtistCatalog, ratings: Sequence[StyleRating], *, model: str
) -> tuple[str, ...]:
    """実評価上位3領域と平均★4以上の作家から2歩先までの明示近傍。"""
    regions = [r.region for r in rank_regions(catalog, ratings, model=model) if r.rating_count][:3]
    if not regions:
        return tuple(sorted(c.artist_id for c in catalog.candidates))
    by_id = {c.artist_id: c for c in catalog.candidates}
    pool = {c.artist_id for c in catalog.candidates if c.region in regions}
    frontier = {
        s.artist_id for s in rank_artists(catalog, ratings, model=model) if (s.mean_stars or 0) >= 4
    }
    pool.update(frontier)
    for _ in range(2):
        frontier = {n for artist_id in frontier for n in by_id[artist_id].neighbors}
        pool.update(frontier)
    return tuple(sorted(pool))


def _rng(seed: int) -> random.Random:
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= MAX_SEED:
        raise StyleTuningError("invalid_seed", "Seedは0〜4294967295の整数です。")
    return random.Random(seed)


def _single(artist_id: str) -> StyleRecipe:
    return StyleRecipe(artists=(WeightedArtist(artist_id=artist_id),))


def _mutate(
    recipe: StyleRecipe, materials: Sequence[str], rng: random.Random
) -> tuple[StyleRecipe, Mutation]:
    artists = list(recipe.artists)
    active = {a.artist_id for a in artists}
    available = [artist_id for artist_id in materials if artist_id not in active]
    operations: list[Mutation] = ["weight", "weight"]
    if available:
        operations.append("replace")
        if len(artists) < 4:
            operations.append("add")
    if len(artists) > 2:
        operations.append("remove")
    operation = rng.choice(operations)
    index = rng.randrange(len(artists))
    if operation == "weight":
        current = round(artists[index].weight * 10)
        steps = [current + delta for delta in (-3, -2, -1, 1, 2, 3) if 1 <= current + delta <= 15]
        artists[index] = WeightedArtist(
            artist_id=artists[index].artist_id, weight=rng.choice(steps) / 10
        )
    elif operation == "replace":
        artists[index] = WeightedArtist(
            artist_id=rng.choice(available), weight=artists[index].weight
        )
    elif operation == "add":
        artists.append(WeightedArtist(artist_id=rng.choice(available), weight=0.5))
    else:
        artists.pop(index)
    return StyleRecipe(artists=tuple(artists), quality_tags=recipe.quality_tags), operation


def select_pair(
    catalog: ArtistCatalog,
    ratings: Sequence[StyleRating],
    *,
    model: str,
    phase: Phase,
    seed: int,
    champion: StyleChampion | None = None,
) -> StylePair:
    """同じ入力・Seedなら同じペア。Seedは呼び出し側で操作ごとに供給する。"""
    rng = _rng(seed)
    if phase not in {"regions", "artists", "mix"}:
        raise StyleTuningError("invalid_phase", "未対応の探索フェーズです。")
    if not isinstance(model, str) or not re.fullmatch(MODEL_PATTERN, model):
        raise StyleTuningError("invalid_model", "モデルIDが不正です。")
    scores = rank_artists(catalog, ratings, model=model)
    counts = {s.artist_id: s.rating_count for s in scores}
    mutation: Mutation | None = None
    champion_side: Side | None = None
    if phase == "mix":
        materials = top_materials(catalog, ratings, model=model)
        if len(materials) < 2:
            raise StyleTuningError(
                "insufficient_ratings", "混合探索には単独作家2人以上の実評価が必要です。"
            )
        if champion is not None:
            if champion.model != model:
                raise StyleTuningError(
                    "champion_model_mismatch", "他モデルのチャンピオンは使用できません。"
                )
            recipe = champion.recipe
            if not 2 <= len(recipe.artists) <= 4:
                raise StyleTuningError("invalid_champion", "チャンピオンは2〜4人の混合です。")
            if any(a.artist_id not in materials for a in recipe.artists):
                raise StyleTuningError(
                    "stale_champion", "チャンピオンに現在の実評価上位6人以外が含まれています。"
                )
        else:
            recipe = StyleRecipe(artists=tuple(WeightedArtist(artist_id=a) for a in materials[:2]))
        challenger, mutation = _mutate(recipe, materials, rng)
        left, right = recipe, challenger
        champion_side = "left"
    elif phase == "regions":
        region_scores = list(rank_regions(catalog, ratings, model=model))
        rng.shuffle(region_scores)
        region_scores.sort(key=lambda s: s.rating_count)
        selected: list[str] = []
        for region in region_scores[:2]:
            region_candidates = [
                c.artist_id for c in catalog.candidates if c.region == region.region
            ]
            rng.shuffle(region_candidates)
            selected.append(min(region_candidates, key=lambda artist_id: counts[artist_id]))
        if len(selected) == 1:
            available = [c.artist_id for c in catalog.candidates if c.artist_id != selected[0]]
            rng.shuffle(available)
            selected.append(min(available, key=lambda artist_id: counts[artist_id]))
        left, right = (_single(a) for a in selected)
    else:
        pool = set(artist_pool(catalog, ratings, model=model))
        candidates = [s for s in scores if s.artist_id in pool]
        rng.shuffle(candidates)
        total = sum(counts.values())

        def priority(score: ArtistScore) -> tuple[bool, float]:
            # 未評価を先に試し、評価済みは平均と観測数由来の探索ボーナスで選ぶ。
            bonus = math.sqrt(2 * math.log(total + 2) / (score.rating_count + 1))
            return score.rating_count == 0, (score.mean_stars or 3) + bonus

        candidates.sort(key=priority, reverse=True)
        selected = [s.artist_id for s in candidates[:2]]
        outside = sorted(c.artist_id for c in catalog.candidates if c.artist_id not in pool)
        if outside and (len(selected) < 2 or rng.random() < 0.125):
            if len(selected) < 2:
                selected.append(rng.choice(outside))
            else:
                selected[1] = rng.choice(outside)
        left, right = (_single(a) for a in selected)
    if rng.getrandbits(1):
        left, right = right, left
        if champion_side is not None:
            champion_side = "right"
    return StylePair(
        model=model,
        phase=phase,
        left=left,
        right=right,
        champion_side=champion_side,
        mutation=mutation,
    )


def update_champion(pair: StylePair, left_stars: int, right_stars: int) -> StyleChampion:
    """同点は元チャンピオンを維持。評価記録や次回生成は呼び出し側の責務。"""
    if pair.phase != "mix" or pair.champion_side is None:
        raise StyleTuningError("not_mix_pair", "チャンピオンの更新には混合比較が必要です。")
    StyleRating(model=pair.model, phase=pair.phase, recipe=pair.left, stars=left_stars)
    StyleRating(model=pair.model, phase=pair.phase, recipe=pair.right, stars=right_stars)
    winner = pair.left if left_stars > right_stars else pair.right
    if left_stars == right_stars:
        winner = pair.left if pair.champion_side == "left" else pair.right
    return StyleChampion(model=pair.model, recipe=winner)


def render_nai_tags(catalog: ArtistCatalog, recipe: StyleRecipe) -> str:
    by_id = {c.artist_id: c for c in catalog.candidates}
    if any(a.artist_id not in by_id for a in recipe.artists):
        raise StyleTuningError(
            "unknown_recipe_artist", "カタログに存在しない作家は出力できません。"
        )
    tags = [f"{a.weight:.1f}::{by_id[a.artist_id].tag}::" for a in recipe.artists]
    tags.extend(
        f"{tag.weight:.1f}::{tag.tag}::"
        for tag in (*recipe.manual_artist_tags, *recipe.positive_tags)
    )
    return ", ".join((*tags, *recipe.quality_tags))


def render_nai_prompt_parts(catalog: ArtistCatalog, recipe: StyleRecipe) -> dict[str, str]:
    """画風タグ部分だけを返す。negative重みの実API効果を保証する契約ではない。"""
    negative = ", ".join(
        tag.tag if tag.weight == 1 else f"{tag.weight:.1f}::{tag.tag}::"
        for tag in recipe.negative_tags
    )
    return {"positive": render_nai_tags(catalog, recipe), "negative": negative}


def _one_change(before: StyleRecipe, after: StyleRecipe) -> bool:
    if before.quality_tags != after.quality_tags:
        return False
    names = ("artists", "manual_artist_tags", "positive_tags", "negative_tags")
    changed = [name for name in names if getattr(before, name) != getattr(after, name)]
    if len(changed) != 1:
        return False
    old, new = getattr(before, changed[0]), getattr(after, changed[0])
    if len(old) == len(new):
        return sum(a != b for a, b in zip(old, new, strict=True)) == 1
    short, long = (old, new) if len(old) < len(new) else (new, old)
    return len(long) == len(short) + 1 and any(
        long[:i] + long[i + 1 :] == short for i in range(len(long))
    )


class StyleBatch(Frozen):
    model: ModelId
    phase: Phase
    recipes: tuple[StyleRecipe, ...] = Field(min_length=1, max_length=10)
    champion_index: int | None = Field(default=None, ge=0, le=9)
    mutations: tuple[Mutation | None, ...]

    @model_validator(mode="after")
    def one_change(self) -> StyleBatch:
        if len(self.mutations) != len(self.recipes) or len(set(self.recipes)) != len(self.recipes):
            raise ValueError("batch候補は重複できず変更情報が必要です。")
        if self.phase in {"mix", "manual"}:
            if (
                len(self.recipes) < 2
                or self.champion_index is None
                or self.champion_index >= len(self.recipes)
            ):
                raise ValueError("混合・手動比較はチャンピオンと挑戦者の2枚以上です。")
            incumbent = self.recipes[self.champion_index]
            if self.mutations[self.champion_index] is not None:
                raise ValueError("チャンピオンには変更情報を指定しません。")
            for i, challenger in enumerate(self.recipes):
                if i != self.champion_index and (
                    self.mutations[i] is None or not _one_change(incumbent, challenger)
                ):
                    raise ValueError("各挑戦者はチャンピオンの1か所だけを変更してください。")
        else:
            if self.champion_index is not None or any(m is not None for m in self.mutations):
                raise ValueError("単独評価にチャンピオンは指定しません。")
            for recipe in self.recipes:
                StyleRating(model=self.model, phase=self.phase, recipe=recipe, stars=3)
        return self


def _manual_mutate(
    catalog: ArtistCatalog, recipe: StyleRecipe, pool: Sequence[ManualPoolEntry], rng: random.Random
) -> tuple[StyleRecipe, Mutation]:
    options: list[tuple[StyleRecipe, Mutation]] = []
    by_tag = {c.tag: c.artist_id for c in catalog.candidates}

    def altered_recipe(name: str, tags: Sequence[WeightedTag | WeightedArtist]) -> StyleRecipe:
        payload = {**recipe.model_dump(), name: tags}
        payload["baseline_only"] = not any(
            payload[key]
            for key in ("artists", "manual_artist_tags", "positive_tags", "negative_tags")
        )
        return StyleRecipe.model_validate(payload)

    for entry in pool:
        name = {
            "artist": "manual_artist_tags",
            "positive": "positive_tags",
            "negative": "negative_tags",
        }[entry.kind]
        known_id = by_tag.get(entry.tag) if entry.kind == "artist" else None
        if known_id:
            name = "artists"
        tags = list(getattr(recipe, name))
        active = next(
            (
                i
                for i, tag in enumerate(tags)
                if (tag.artist_id == known_id if known_id else tag.tag == entry.tag)
            ),
            None,
        )
        mutation: Mutation = "weight" if name == "artists" else name
        if active is None:
            if entry.kind == "artist" and len(recipe.artists) + len(recipe.manual_artist_tags) >= 4:
                continue
            if len(tags) >= 20:
                continue
            if entry.kind == "negative" and entry.weight != 1:
                raise StyleTuningError(
                    "negative_weight_unverified",
                    "negative重みの実API効果は未検証です。1.0を使用してください。",
                )
            added = (
                WeightedArtist(artist_id=known_id, weight=entry.weight)
                if known_id
                else WeightedTag(tag=entry.tag, weight=entry.weight)
            )
            updated = (*tags, added)
            options.append(
                (
                    altered_recipe(name, updated),
                    "add" if known_id else mutation,
                )
            )
        else:
            removed = tags[:active] + tags[active + 1 :]
            options.append((altered_recipe(name, removed), "remove" if known_id else mutation))
            # weight付きnegativeのprovider capabilityは未確認なので変更候補にしない。
            if entry.kind != "negative":
                current = round(tags[active].weight * 10)
                for delta in (-3, -2, -1, 1, 2, 3):
                    if 1 <= current + delta <= 15:
                        altered = list(tags)
                        altered[active] = (
                            WeightedArtist(artist_id=known_id, weight=(current + delta) / 10)
                            if known_id
                            else WeightedTag(tag=entry.tag, weight=(current + delta) / 10)
                        )
                        options.append(
                            (
                                altered_recipe(name, altered),
                                mutation,
                            )
                        )
    if not options:
        raise StyleTuningError("manual_pool_exhausted", "手動候補から1か所変更できません。")
    return rng.choice(options)


def _manual_initial(catalog: ArtistCatalog, pool: Sequence[ManualPoolEntry]) -> StyleRecipe:
    by_tag = {c.tag: c.artist_id for c in catalog.candidates}
    artists, manual, positive, negative = [], [], [], []
    explicit_artists = [entry for entry in pool if entry.kind == "artist" and entry.initial]
    if len(explicit_artists) > 4:
        raise StyleTuningError("too_many_initial_artists", "初期作家は4人までです。")
    chosen_artists = explicit_artists or [entry for entry in pool if entry.kind == "artist"][:3]
    for i, entry in enumerate(chosen_artists):
        weight = entry.weight if explicit_artists else (1.0, 0.7, 0.5)[i]
        if entry.tag in by_tag:
            artists.append(WeightedArtist(artist_id=by_tag[entry.tag], weight=weight))
        else:
            manual.append(WeightedTag(tag=entry.tag, weight=weight))
    for entry in pool:
        if entry.kind == "positive" and entry.initial:
            positive.append(WeightedTag(tag=entry.tag, weight=entry.weight))
        elif entry.kind == "negative" and entry.initial:
            if entry.weight != 1:
                raise StyleTuningError(
                    "negative_weight_unverified",
                    "negative重みの実API効果は未検証です。1.0を使用してください。",
                )
            negative.append(WeightedTag(tag=entry.tag, weight=1))
    if not any((artists, manual, positive, negative)):
        # 作家なしの候補poolも最低1候補から開始する。単独negativeの削除はbaseとの比較になる。
        entry = pool[0]
        if entry.kind == "positive":
            positive.append(WeightedTag(tag=entry.tag, weight=entry.weight))
        elif entry.kind == "negative":
            if entry.weight != 1:
                raise StyleTuningError(
                    "negative_weight_unverified",
                    "negative重みの実API効果は未検証です。1.0を使用してください。",
                )
            negative.append(WeightedTag(tag=entry.tag, weight=1))
    return StyleRecipe(
        artists=tuple(artists),
        manual_artist_tags=tuple(manual),
        positive_tags=tuple(positive),
        negative_tags=tuple(negative),
    )


def _manual_pool_contains(
    catalog: ArtistCatalog, recipe: StyleRecipe, pool: Sequence[ManualPoolEntry]
) -> bool:
    by_id = {c.artist_id: c.tag for c in catalog.candidates}
    keys = {(entry.kind, entry.tag) for entry in pool}
    return (
        all(("artist", by_id.get(artist.artist_id)) in keys for artist in recipe.artists)
        and all(("artist", tag.tag) in keys for tag in recipe.manual_artist_tags)
        and all(("positive", tag.tag) in keys for tag in recipe.positive_tags)
        and all(("negative", tag.tag) in keys for tag in recipe.negative_tags)
    )


def select_batch(
    catalog: ArtistCatalog,
    ratings: Sequence[StyleRating],
    *,
    model: str,
    phase: Phase,
    seed: int,
    batch_size: int = 2,
    champion: StyleChampion | None = None,
    manual_pool: Sequence[ManualPoolEntry | dict[str, Any]] = (),
    phase3_pool: Sequence[str] = (),
    algorithm: str = ALGORITHM,
    model_features: dict[str, Any] | None = None,
) -> StyleBatch:
    """生成前に候補を固定する。表示順をshuffleし各challengerは同じchampionから1点変更する。"""
    from .style_tuning_model import NEW_ALGORITHM, build_region_features, thompson_artists

    rng = _rng(seed)
    if type(batch_size) is not int or not 1 <= batch_size <= 10:
        raise StyleTuningError("invalid_batch_size", "batchは1〜10枚です。")
    if phase not in {"regions", "artists", "mix", "manual"}:
        raise StyleTuningError("invalid_phase", "未対応の探索フェーズです。")
    if algorithm not in {ALGORITHM, NEW_ALGORITHM}:
        raise StyleTuningError("invalid_algorithm", "未対応の探索算法です。")
    if champion is not None and champion.model != model:
        raise StyleTuningError(
            "champion_model_mismatch", "他モデルのチャンピオンは使用できません。"
        )
    champion_recipe: StyleRecipe | None = None
    selected: list[tuple[StyleRecipe, Mutation | None]] = []
    if phase in {"mix", "manual"}:
        if batch_size < 2:
            raise StyleTuningError("invalid_batch_size", "混合・手動比較は最低2枚です。")
        materials = top_materials(catalog, ratings, model=model)
        if phase3_pool:
            rated = {
                s.artist_id for s in rank_artists(catalog, ratings, model=model) if s.rating_count
            }
            if (
                not 2 <= len(phase3_pool) <= 6
                or len(set(phase3_pool)) != len(phase3_pool)
                or set(phase3_pool) - rated
            ):
                raise StyleTuningError(
                    "invalid_phase3_pool", "混合poolは単独実評価済みの2〜6人を指定してください。"
                )
            materials = tuple(phase3_pool)
        pool = parse_manual_pool(manual_pool)
        if phase == "manual" and not pool:
            raise StyleTuningError("manual_pool_empty", "第4段階には手動候補poolが必要です。")
        if champion is None:
            if phase == "manual":
                champion_recipe = _manual_initial(catalog, pool)
            elif len(materials) < 2:
                raise StyleTuningError(
                    "insufficient_ratings", "混合探索には単独作家2人以上の実評価が必要です。"
                )
            else:
                champion_recipe = StyleRecipe(
                    artists=tuple(WeightedArtist(artist_id=a) for a in materials[:2])
                )
        else:
            champion_recipe = champion.recipe
        if phase == "manual" and not _manual_pool_contains(catalog, champion_recipe, pool):
            raise StyleTuningError(
                "manual_champion_pool_mismatch",
                "手動チャンピオンの全タグを手動poolへ含めてください。",
            )
        if phase == "mix" and (
            not 2 <= len(champion_recipe.artists) <= 4
            or any(a.artist_id not in materials for a in champion_recipe.artists)
            or champion_recipe.manual_artist_tags
            or champion_recipe.positive_tags
            or champion_recipe.negative_tags
        ):
            raise StyleTuningError("stale_champion", "混合チャンピオンは現在のpoolの2〜4人です。")
        selected.append((champion_recipe, None))
        for _ in range(300):
            challenger, mutation = (
                _mutate(champion_recipe, materials, rng)
                if phase == "mix"
                else _manual_mutate(catalog, champion_recipe, pool, rng)
            )
            if all(challenger != existing for existing, _ in selected):
                selected.append((challenger, mutation))
            if len(selected) == batch_size:
                break
    else:
        if batch_size > len(catalog.candidates):
            raise StyleTuningError(
                "insufficient_candidates", "batch枚数以上の異なる作家が必要です。"
            )
        if algorithm == NEW_ALGORITHM:
            order = list(
                thompson_artists(
                    catalog,
                    ratings,
                    model=model,
                    seed=seed,
                    model_features=model_features or build_region_features(catalog),
                )
            )
        else:
            scores = list(rank_artists(catalog, ratings, model=model))
            rng.shuffle(scores)
            scores.sort(
                key=lambda score: (
                    score.rating_count == 0,
                    (score.mean_stars or 3)
                    + math.sqrt(2 * math.log(len(ratings) + 2) / (score.rating_count + 1)),
                ),
                reverse=True,
            )
            order = [score.artist_id for score in scores]
        if phase == "regions":
            by_id = {c.artist_id: c for c in catalog.candidates}
            regions = list(rank_regions(catalog, ratings, model=model, algorithm=algorithm))
            rng.shuffle(regions)
            if algorithm == ALGORITHM:
                regions.sort(key=lambda score: score.rating_count)
            else:
                regions.sort(
                    key=lambda score: rng.gauss(score.predicted_stars or 3, score.uncertainty or 1),
                    reverse=True,
                )
            rotated = [
                artist
                for region in regions
                for artist in order
                if by_id[artist].region == region.region
            ]
            # 最初は各領域から1人ずつ取り、残りはposterior順位で補う。
            first = [
                next(artist for artist in rotated if by_id[artist].region == region.region)
                for region in regions
            ]
            order = first + [artist for artist in order if artist not in first]
        selected = [(_single(artist), None) for artist in order[:batch_size]]
    if len(selected) != batch_size:
        raise StyleTuningError(
            "insufficient_mutations",
            "異なる1点変更候補が不足しています。batch枚数を減らしてください。",
        )
    rng.shuffle(selected)
    recipes = tuple(recipe for recipe, _ in selected)
    return StyleBatch(
        model=model,
        phase=phase,
        recipes=recipes,
        champion_index=recipes.index(champion_recipe) if champion_recipe is not None else None,
        mutations=tuple(mutation for _, mutation in selected),
    )


def update_batch_champion(batch: StyleBatch, ratings: Sequence[int | None]) -> StyleChampion | None:
    """評価なしは勝者にしない。同点では元championを維持する。"""
    if batch.champion_index is None or batch.phase not in {"mix", "manual"}:
        return None
    if len(ratings) != len(batch.recipes):
        raise StyleTuningError("invalid_batch_ratings", "評価数がbatchと一致しません。")
    for recipe, stars in zip(batch.recipes, ratings, strict=True):
        if stars is not None:
            StyleRating(model=batch.model, phase=batch.phase, recipe=recipe, stars=stars)
    incumbent = batch.champion_index
    winner = incumbent
    best = ratings[incumbent]
    for i, stars in enumerate(ratings):
        if stars is not None and (best is None or stars > best):
            winner, best = i, stars
    return StyleChampion(model=batch.model, recipe=batch.recipes[winner])
