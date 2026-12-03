"""明示batch・profileの永続化。生成はnext/resumeだけで、読取と評価は生成しない。"""

from __future__ import annotations

import random
import secrets
from copy import deepcopy
from typing import Any

from .style_tuning import ALGORITHM, ArtistCatalog, StyleRating, StyleTuningError, digest, identity
from .style_tuning_model import MODEL_LIMITATIONS

NEW_ALGORITHM = "hierarchical-gaussian-thompson.v1"
TERMINAL = {"succeeded", "failed", "cancelled", "quarantined"}


def model_api():
    from . import style_tuning

    return style_tuning


def observations(state: dict[str, Any], base_hash: str) -> list[StyleRating]:
    """同じmodel/profile/baseの単独実測だけ。混合はmodel側で個人学習から除外。"""
    result = []
    for row in state["batches"]:
        if row["status"] != "rated" or row["base_hash"] != base_hash:
            continue
        batch = model_api().StyleBatch.model_validate(row["config"])
        for slot in row["slots"]:
            rating = row["ratings"][slot["slot_id"]]
            if rating is not None:
                result.append(
                    StyleRating(
                        model=batch.model,
                        phase=batch.phase,
                        recipe=batch.recipes[slot["recipe_index"]],
                        stars=rating,
                        batch_id=row["batch_id"],
                    )
                )
    return result


def champion(state: dict[str, Any], phase: str, base_hash: str):
    result = None
    for row in state["batches"]:
        if (
            row["status"] == "rated"
            and row["config"]["phase"] == phase
            and row["base_hash"] == base_hash
        ):
            batch = model_api().StyleBatch.model_validate(row["config"])
            values = [None] * len(batch.recipes)
            for slot in row["slots"]:
                values[slot["recipe_index"]] = row["ratings"][slot["slot_id"]]
            updated = model_api().update_batch_champion(batch, values)
            if updated is not None:
                result = updated
    return result


class StyleTuningBatchService:
    def __init__(self, service: Any):
        self.service = service
        self.store, self.bridge = service.store, service.bridge

    def initialize(self, state: dict[str, Any], request: Any, imported: Any) -> None:
        algorithm = getattr(request, "algorithm", ALGORITHM)
        if algorithm not in {ALGORITHM, NEW_ALGORITHM}:
            raise StyleTuningError("tuning_algorithm", "未対応の探索算法です。")
        state["algorithm"] = algorithm
        state["schema_version"] = 1
        if algorithm == ALGORITHM:
            if getattr(request, "manual_pool", ()) or getattr(request, "base_prompts", ()):
                raise StyleTuningError(
                    "tuning_algorithm_options",
                    "複数promptと手動poolには新しい探索算法を指定してください。",
                )
            return
        from .style_tuning import parse_manual_pool
        from .style_tuning_model import build_region_features

        profile = request.profile.model_dump(mode="json")
        profile["profile_id"] = profile["profile_id"] or identity("stprofile", state["session_id"])
        prompts = list(request.base_prompts) or [state["image_request"]["prompt"]]
        if any("artist:" in prompt.casefold() for prompt in prompts):
            raise StyleTuningError(
                "tuning_base_artist", "base promptの既存artistタグを外してください。"
            )
        pool = parse_manual_pool(request.manual_pool)
        if any(entry.kind == "negative" and entry.weight != 1.0 for entry in pool):
            raise StyleTuningError(
                "tuning_negative_weight_unverified",
                "重み付きnegativeのAPI効果は未確認です。初期weightを1.0にしてください。",
            )
        features = deepcopy(imported.get("model_features")) if imported else None
        features = features or build_region_features(ArtistCatalog.model_validate(state["catalog"]))
        state.update(
            schema_version=2,
            profile=profile,
            base_prompts=prompts,
            base_hashes=[digest(prompt) for prompt in prompts],
            manual_pool=[row.model_dump(mode="json") for row in pool],
            phase3_pool=list(request.phase3_pool),
            preset_name=request.preset_name,
            preset_snapshot=deepcopy(state["image_request"]),
            model_features=features,
            fixed_fingerprints=None,
            batches=[],
            fork_provenance=None,
            presets=[],
        )

    def _base_request(self, state: dict[str, Any], index: int) -> dict[str, Any]:
        request = deepcopy(state["image_request"])
        request["prompt"] = state["base_prompts"][index]
        return request

    def _export(self, state: dict[str, Any], best: Any) -> dict[str, Any] | None:
        if best is None:
            return None
        parts = model_api().render_nai_prompt_parts(
            ArtistCatalog.model_validate(state["catalog"]), best.recipe
        )
        return {
            "tags": parts["positive"],
            "positive_tags": parts["positive"],
            "negative_tags": parts["negative"],
            "model": best.model,
        }

    async def _slot(self, scope: Any, slot: dict[str, Any]) -> dict[str, Any]:
        job = await self.bridge.lookup(scope, run_id=slot["run_id"], key=slot["key"])
        if job is None:
            return {"status": "planned", "image_url": None}
        projected = self.bridge.project(job)
        urls = projected.get("output_asset_urls") or []
        return {
            "status": str(projected["status"]),
            "image_url": urls[0] if urls and projected["status"] == "succeeded" else None,
        }

    async def public_batch(self, scope: Any, state: dict[str, Any], row: dict[str, Any]):
        resolved = row["status"] in {"rated", "skipped"}
        slots = []
        for slot in row["slots"]:
            public = await self._slot(scope, slot)
            slots.append(
                {
                    "slot_id": slot["slot_id"],
                    **public,
                    "rating": row["ratings"][slot["slot_id"]] if row["ratings"] else None,
                    "reveal": {
                        "positive_tags": slot["positive_tags"],
                        "negative_tags": slot["negative_tags"],
                        "seed": str(row["seed"]),
                        "champion": slot["recipe_index"] == row["config"]["champion_index"],
                        "mutation": row["config"]["mutations"][slot["recipe_index"]],
                    }
                    if resolved
                    else None,
                }
            )
        states = {slot["status"] for slot in slots}
        status = row["status"]
        if not resolved:
            if states == {"succeeded"} and all(slot["image_url"] for slot in slots):
                status = "ready"
            elif states & {"failed", "cancelled", "quarantined"}:
                status = "failed"
            elif states != {"planned"}:
                status = "generating"
            else:
                status = "planned"
        return {
            "batch_id": row["batch_id"],
            "phase": row["config"]["phase"],
            "status": status,
            "slots": slots,
            "ratings": deepcopy(row["ratings"]) if resolved else None,
            "can_resume": not resolved and "planned" in states,
            "base_prompt_index": row["base_prompt_index"],
            "base_prompt": state["base_prompts"][row["base_prompt_index"]],
            "base_hash": row["base_hash"],
            "round": row["round"],
        }

    async def get(self, scope: Any, state: dict[str, Any]):
        catalog = ArtistCatalog.model_validate(state["catalog"])
        latest = state["batches"][-1] if state["batches"] else None
        base_index = latest["base_prompt_index"] if latest else 0
        base_hash = state["base_hashes"][base_index]
        evidence = observations(state, base_hash)
        ranked = model_api().rank_artists(
            catalog,
            evidence,
            model=state["image_model_selection_id"],
            algorithm=state["algorithm"],
            model_features=state["model_features"],
        )
        best_mix = champion(state, "mix", base_hash)
        best_manual = champion(state, "manual", base_hash)
        best = best_manual if state["phase"] == "manual" else best_mix
        best_export = self._export(state, best)
        if best_export is None and state["phase"] != "manual":
            measured = [score for score in ranked if score.rating_count]
            if measured:
                from .style_tuning import StyleChampion, StyleRecipe, WeightedArtist

                best_export = self._export(
                    state,
                    StyleChampion(
                        model=state["image_model_selection_id"],
                        recipe=StyleRecipe(
                            artists=(WeightedArtist(artist_id=measured[0].artist_id),)
                        ),
                    ),
                )
        by_id = {candidate.artist_id: candidate for candidate in catalog.candidates}
        return {
            "session_id": state["session_id"],
            "revision": state["revision"],
            "schema_version": 2,
            "title": state["title"],
            "phase": state["phase"],
            "algorithm": state["algorithm"],
            "image_model_selection_id": state["image_model_selection_id"],
            "model_label": state["model_label"],
            "fixed_settings": deepcopy(state["fixed_settings"]),
            "conditions_frozen": state["fixed_fingerprints"] is not None,
            "profile": deepcopy(state["profile"]),
            "base_prompts": deepcopy(state["base_prompts"]),
            "ranking_base_prompt_index": base_index,
            "next_base_prompt_index": len(state["batches"]) % len(state["base_prompts"]),
            "manual_pool": deepcopy(state["manual_pool"]),
            "phase3_pool": deepcopy(state["phase3_pool"]),
            "preset_name": state["preset_name"],
            "presets": deepcopy(state.get("presets", [])),
            "fork_provenance": deepcopy(state["fork_provenance"]),
            "requires_metered_confirmation": True,
            "catalog_summary": {
                "artist_count": len(catalog.candidates),
                "region_count": len({candidate.region for candidate in catalog.candidates}),
            },
            "catalog_provenance": deepcopy(state.get("catalog_provenance")),
            "feature_manifest": deepcopy((state["model_features"] or {}).get("manifest")),
            "rated_count": sum(row["status"] == "rated" for row in state["batches"]),
            "rated_image_count": sum(
                value is not None
                for row in state["batches"]
                if row["status"] == "rated"
                for value in row["ratings"].values()
            ),
            "current_pair": None,
            "current_batch": await self.public_batch(scope, state, latest) if latest else None,
            "can_undo": bool(latest and latest["status"] in {"rated", "skipped"}),
            "champion": best_export,
            "champions": {
                "mix": self._export(state, best_mix),
                "manual": self._export(state, best_manual),
            },
            "exports": best_export,
            "rankings": [
                score.model_dump(mode="json")
                | {"tag": by_id[score.artist_id].tag, "score": score.mean_stars}
                for score in ranked[:20]
            ],
            "phase_guidance": {
                "regions": {"recommended_images": 60, "minimum_images": 0},
                "artists": {"recommended_high_rated_artists": 5, "minimum_mix_artists": 2},
                "manual": {"minimum_pool_entries": 1},
            },
            "capabilities": {
                "weighted_negative": {"supported": None, "verified": False, "policy": "unweighted"},
                "atlas_features": state["model_features"]["manifest"]["feature_definition"].get(
                    "basis"
                )
                != "manual-region-only",
            },
            "limitations": list(MODEL_LIMITATIONS)
            + [
                "画質改善とNovelAIによる重み付きnegativeの効果は未実測です。",
                "未評価作家の予測は実測ではありません。base prompt別に評価を分離します。",
                "第4段階のnegativeはAPI効果未確認のため重み1.0だけ使用します。",
                "60枚と高評価5人は目安です。混合比較には実評価済み2人以上が必要です。",
            ],
        }

    async def history(self, scope: Any, state: dict[str, Any]):
        return [
            await self.public_batch(scope, state, row)
            for row in reversed(state["batches"])
            if row["status"] in {"rated", "skipped"}
        ]

    async def next(self, scope: Any, session_id: str, request: Any):
        from .style_tuning_service import now, operation

        dispatch_id = None
        async with self.store.locked(scope, session_id) as state:
            if operation(state, "next", request):
                latest = state["batches"][-1] if state["batches"] else None
                pending = latest is not None and latest["status"] == "pending"
                if pending and request.action == "next":
                    pass
                else:
                    if not request.accept_metered_generation:
                        raise StyleTuningError(
                            "tuning_cost_confirmation",
                            "今回のbatchの枚数と生成費用を確認してください。",
                        )
                    if request.action == "resume":
                        if not pending:
                            raise StyleTuningError(
                                "tuning_no_pending", "再開する未評価batchがありません。", 409
                            )
                        dispatch_id = latest["batch_id"]
                    else:
                        if len(state["batches"]) >= 500:
                            raise StyleTuningError(
                                "tuning_session_limit", "探索batch数の上限に達しました。", 409
                            )
                        index = len(state["batches"]) % len(state["base_prompts"])
                        base_hash = state["base_hashes"][index]
                        selection_seed = secrets.randbits(32)
                        seed = (
                            (state["image_request"]["seed"] + len(state["batches"])) % 2**32
                            if state["image_request"].get("seed") is not None
                            else secrets.randbits(32)
                        )
                        catalog = ArtistCatalog.model_validate(state["catalog"])
                        best = champion(state, state["phase"], base_hash)
                        batch = model_api().select_batch(
                            catalog,
                            observations(state, base_hash),
                            model=state["image_model_selection_id"],
                            phase=state["phase"],
                            seed=selection_seed,
                            batch_size=request.batch_size,
                            champion=best,
                            manual_pool=model_api().parse_manual_pool(state["manual_pool"]),
                            phase3_pool=state["phase3_pool"],
                            algorithm=state["algorithm"],
                            model_features=state["model_features"],
                        )
                        prepared = await self.bridge.prepare(
                            scope, self._base_request(state, index), seed, True
                        )
                        fingerprint = self.bridge.fingerprint(prepared)
                        if state["fixed_fingerprints"] is None:
                            # 初回に全baseの解決済み条件を固定。prepareは生成を行わない。
                            fingerprints = []
                            for position in range(len(state["base_prompts"])):
                                fixed = (
                                    prepared
                                    if position == index
                                    else await self.bridge.prepare(
                                        scope, self._base_request(state, position), seed, True
                                    )
                                )
                                if "artist:" in fixed["prompt"].casefold():
                                    raise StyleTuningError(
                                        "tuning_base_artist",
                                        "共通Prompt/Presetのartistタグを外してください。",
                                    )
                                fingerprints.append(self.bridge.fingerprint(fixed))
                            state["fixed_fingerprints"] = fingerprints
                        if fingerprint != state["fixed_fingerprints"][index]:
                            raise StyleTuningError(
                                "tuning_fixed_changed",
                                "生成条件が変更されました。編集したprofileでforkしてください。",
                                409,
                            )
                        state["fixed_settings"] = self.service._fixed(prepared)
                        bid = identity(
                            "stbatch", session_id, len(state["batches"]), request.idempotency_key
                        )
                        slots = []
                        for recipe_index, recipe in enumerate(batch.recipes):
                            parts = model_api().render_nai_prompt_parts(catalog, recipe)
                            if any(tag.weight != 1.0 for tag in recipe.negative_tags):
                                raise StyleTuningError(
                                    "tuning_negative_weight_unverified",
                                    "重み付きnegativeのAPI効果が未確認です。重み1.0を使用してください。",
                                )
                            positive = self.bridge.compose(prepared, parts["positive"])
                            if parts["negative"]:
                                negative = ", ".join(
                                    value
                                    for value in (
                                        prepared.get("negative_prompt", ""),
                                        parts["negative"],
                                    )
                                    if value
                                )
                                positive = self.bridge.compose_negative(positive, negative)
                            slots.append(
                                {
                                    "slot_id": identity("stslot", bid, recipe_index),
                                    "recipe_index": recipe_index,
                                    "key": identity("tuning-run", bid, recipe_index),
                                    "run_id": None,
                                    "prepared": positive,
                                    "positive_tags": parts["positive"],
                                    "negative_tags": parts["negative"],
                                }
                            )
                        display_seed = secrets.randbits(32)
                        random.Random(display_seed).shuffle(slots)
                        state["batches"].append(
                            {
                                "batch_id": bid,
                                "config": batch.model_dump(mode="json"),
                                "seed": seed,
                                "selection_seed": selection_seed,
                                "display_seed": display_seed,
                                "feature_hash": digest(state["model_features"]),
                                "base_prompt_index": index,
                                "base_hash": base_hash,
                                "round": len(state["batches"]) + 1,
                                "created_at": now(),
                                "status": "pending",
                                "ratings": None,
                                "slots": slots,
                            }
                        )
                        dispatch_id = bid
        # 全slotの予約commitが先。次のtransactionで投入し応答不明も同じkeyを照合。
        if dispatch_id is not None:
            await self.dispatch(scope, session_id, dispatch_id, request.accept_metered_generation)
        return await self.service.get(scope, session_id)

    async def dispatch(self, scope: Any, session_id: str, batch_id: str, consent: bool):
        from .style_tuning_service import run_id

        async with self.store.locked(scope, session_id) as state:
            row = state["batches"][-1]
            if row["batch_id"] != batch_id or row["status"] != "pending":
                return
            prepared = await self.bridge.prepare(
                scope, self._base_request(state, row["base_prompt_index"]), row["seed"], consent
            )
            if (
                self.bridge.fingerprint(prepared)
                != state["fixed_fingerprints"][row["base_prompt_index"]]
            ):
                raise StyleTuningError(
                    "tuning_fixed_changed",
                    "保存後に生成条件が変わりました。重複生成せず停止しました。",
                    409,
                )
            for slot in row["slots"]:
                existing = await self.bridge.lookup(scope, run_id=slot["run_id"], key=slot["key"])
                if existing is not None:
                    slot["run_id"] = run_id(existing)
                    continue
                if slot["run_id"]:
                    raise StyleTuningError(
                        "tuning_run_missing",
                        "保存済みRunが確認できません。重複生成せず停止しました。",
                        409,
                    )
                try:
                    job = await self.bridge.enqueue(scope, slot["prepared"], slot["key"])
                    slot["run_id"] = run_id(job)
                    if not slot["run_id"]:
                        raise ValueError("missing run identity")
                except Exception as exc:
                    raise StyleTuningError(
                        "tuning_submit_incomplete",
                        "途中のslot投入が停止しました。未投入分だけ明示再開してください。",
                        503,
                    ) from exc

    @staticmethod
    def pending(state: dict[str, Any], request: Any):
        row = state["batches"][-1] if state["batches"] else None
        if (
            request.pair_id is not None
            or row is None
            or request.batch_id != row["batch_id"]
            or row["status"] != "pending"
        ):
            raise StyleTuningError(
                "tuning_batch_changed", "現在の未評価batchを指定してください。", 409
            )
        return row

    async def rate(self, scope: Any, session_id: str, request: Any):
        from .style_tuning_service import now, operation

        async with self.store.locked(scope, session_id) as state:
            if operation(state, "rate", request):
                row = self.pending(state, request)
                if set(request.ratings) != {slot["slot_id"] for slot in row["slots"]}:
                    raise StyleTuningError(
                        "tuning_batch_ratings",
                        "全slotに★1〜5または評価なしnullを指定してください。",
                    )
                public = await self.public_batch(scope, state, row)
                if any(slot["status"] not in TERMINAL for slot in public["slots"]):
                    raise StyleTuningError(
                        "tuning_not_ready",
                        "投入したbatchの全slotが終了してから評価してください。",
                        409,
                    )
                if any(
                    request.ratings[slot["slot_id"]] is not None
                    and (slot["status"] != "succeeded" or not slot["image_url"])
                    for slot in public["slots"]
                ):
                    raise StyleTuningError(
                        "tuning_failed_slot_rating", "画像がないslotは評価なしnullにしてください。"
                    )
                row["status"], row["ratings"] = "rated", deepcopy(request.ratings)
                state["audit"].append(
                    {
                        "action": "rate",
                        "batch_id": row["batch_id"],
                        "ratings": deepcopy(row["ratings"]),
                        "at": now(),
                    }
                )
        return await self.service.get(scope, session_id)

    async def skip(self, scope: Any, session_id: str, request: Any):
        from .style_tuning_service import now, operation

        async with self.store.locked(scope, session_id) as state:
            if operation(state, "skip", request):
                row = self.pending(state, request)
                statuses = [(await self._slot(scope, slot))["status"] for slot in row["slots"]]
                if any(status not in TERMINAL | {"planned"} for status in statuses):
                    raise StyleTuningError(
                        "tuning_batch_busy",
                        "投入済みslotの生成が終了してからskipしてください。",
                        409,
                    )
                row["status"] = "skipped"
                state["audit"].append({"action": "skip", "batch_id": row["batch_id"], "at": now()})
        return await self.service.get(scope, session_id)

    async def undo(self, scope: Any, session_id: str, request: Any):
        from .style_tuning_service import now, operation

        async with self.store.locked(scope, session_id) as state:
            if operation(state, "undo", request):
                row = state["batches"][-1] if state["batches"] else None
                if row is None or row["status"] not in {"rated", "skipped"}:
                    raise StyleTuningError(
                        "tuning_cannot_undo", "直前の評価だけを取り消せます。", 409
                    )
                state["audit"].append(
                    {
                        "action": "undo",
                        "batch_id": row["batch_id"],
                        "ratings": deepcopy(row["ratings"]),
                        "at": now(),
                    }
                )
                row["status"], row["ratings"] = "pending", None
        return await self.service.get(scope, session_id)

    async def phase(self, scope: Any, session_id: str, request: Any):
        from .style_tuning_service import operation

        async with self.store.locked(scope, session_id) as state:
            if operation(state, "phase", request):
                if request.phase == "manual" and not state["manual_pool"]:
                    raise StyleTuningError(
                        "tuning_manual_pool", "第4段階には手動候補poolを設定したprofileが必要です。"
                    )
                if state["batches"] and state["batches"][-1]["status"] == "pending":
                    raise StyleTuningError(
                        "tuning_batch_pending",
                        "未評価batchを評価またはskipしてから段階を変更してください。",
                        409,
                    )
                state["phase"] = request.phase
        return await self.service.get(scope, session_id)

    async def fork(self, scope: Any, session_id: str, request: Any):
        from apps.api.style_tuning_routes import TuningCreate

        source = await self.store.get(scope, session_id)
        overrides = request.model_dump(mode="json", exclude_unset=True, exclude_none=True)
        create_request = {
            "title": source["title"],
            "catalog": deepcopy(source["catalog"]),
            "image_request": deepcopy(source["image_request"]),
            "algorithm": source.get("algorithm", ALGORITHM),
            "profile": {
                **deepcopy(source.get("profile", {"name": "既定profile", "prompt_set_id": None})),
                "profile_id": None,
            },
            "base_prompts": deepcopy(source.get("base_prompts", [])),
            "manual_pool": deepcopy(source.get("manual_pool", [])),
            "phase3_pool": deepcopy(source.get("phase3_pool", [])),
            "preset_name": source.get("preset_name", "探索preset"),
            **overrides,
        }
        create_request["idempotency_key"] = "fork:" + digest([session_id, request.idempotency_key])
        # 再取得なしでもsourceが所有する検証済みcatalog/featuresを使う。
        result = await self.service.create(scope, TuningCreate.model_validate(create_request))
        async with self.store.locked(scope, result["session_id"]) as state:
            if state.get("schema_version") == 2 and state["fork_provenance"] is None:
                same_catalog = digest(state["catalog"]) == digest(source["catalog"])
                if same_catalog and source.get("model_features") is not None:
                    state["model_features"] = deepcopy(source["model_features"])
                if same_catalog:
                    state["catalog_provenance"] = deepcopy(source.get("catalog_provenance"))
                inherited = [
                    key
                    for key in (
                        "catalog",
                        "image_request",
                        "base_prompts",
                        "manual_pool",
                        "phase3_pool",
                    )
                    if key not in overrides
                ]
                if same_catalog and source.get("model_features") is not None:
                    inherited.append("feature_manifest")
                state["fork_provenance"] = {
                    "source_session_id": session_id,
                    "source_revision": source["revision"],
                    "source_algorithm": source.get("algorithm", ALGORITHM),
                    "source_profile_id": source.get("profile", {}).get("profile_id"),
                    "evidence_policy": "fresh_observations",
                    "champion_policy": "fresh_champions",
                    "inherited": inherited,
                }
        return await self.service.get(scope, result["session_id"])
