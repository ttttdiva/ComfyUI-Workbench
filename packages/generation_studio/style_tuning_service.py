"""人の操作ごとに最大1ペアを既存Runへ投入する画風探索サービス。"""

from __future__ import annotations

import builtins
import secrets
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from .style_tuning import (
    ALGORITHM,
    LIMITATIONS,
    ArtistCatalog,
    StyleChampion,
    StylePair,
    StyleRating,
    StyleRecipe,
    StyleTuningError,
    WeightedArtist,
    digest,
    identity,
    rank_artists,
    render_nai_tags,
    select_pair,
    update_champion,
)
from .style_tuning_store import scope_key

MAX_PAIRS = 500
SIDES = ("left", "right")
FINISHED = {"succeeded", "failed", "cancelled", "quarantined"}


def now() -> str:
    return datetime.now(UTC).isoformat()


def field(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def run_id(value: Any) -> str | None:
    return field(value, "run_id") or field(value, "image_generation_id")


def request_digest(request: Any) -> str:
    value = request.model_dump(mode="json", by_alias=True)
    if getattr(request, "algorithm", ALGORITHM) == ALGORITHM:
        # 旧createの失われた応答をupgrade後に再送しても同じsessionへ戻す。
        value = {
            key: value[key]
            for key in ("title", "catalog", "image_request", "idempotency_key", "atlas_import_id")
        }
    return digest(value)


def operation(state: dict[str, Any], name: str, request: Any) -> bool:
    """同じ操作keyの再送は再適用しない。古い画面からの別操作は409。"""
    payload = request.model_dump(mode="json")
    if state.get("schema_version", 1) == 1:
        # 旧operationのhashは新しいoptional項目の追加で変えない。
        for key in ("batch_size", "batch_id", "ratings"):
            payload.pop(key, None)
    fingerprint = digest([name, payload])
    prior = state["operations"].get(request.idempotency_key)
    if prior:
        if prior != fingerprint:
            raise StyleTuningError(
                "tuning_idempotency_conflict", "同じ操作キーの入力が変わりました。", 409
            )
        return False
    if state["revision"] != request.expected_revision:
        raise StyleTuningError(
            "tuning_stale", "評価が別の画面で更新されました。再読込してください。", 409
        )
    state["operations"][request.idempotency_key] = fingerprint
    state["revision"] += 1
    return True


def observations(state: dict[str, Any]) -> list[StyleRating]:
    result = []
    for row in state["pairs"]:
        if row["status"] != "rated":
            continue
        pair = StylePair.model_validate(row["config"])
        for side in SIDES:
            result.append(
                StyleRating(
                    model=pair.model,
                    phase=pair.phase,
                    recipe=getattr(pair, side),
                    stars=row["ratings"][side],
                )
            )
    return result


def champion(state: dict[str, Any]) -> StyleChampion | None:
    result = None
    for row in state["pairs"]:
        if row["status"] == "rated" and row["config"]["phase"] == "mix":
            result = update_champion(
                StylePair.model_validate(row["config"]),
                row["ratings"]["left"],
                row["ratings"]["right"],
            )
    return result


class StyleTuningService:
    def __init__(self, store: Any, bridge: Any, *, atlas_imports: Any = None):
        self.store, self.bridge = store, bridge
        self.atlas_imports = atlas_imports
        from .style_tuning_batch_service import StyleTuningBatchService

        self.batch_service = StyleTuningBatchService(self)

    async def create(self, scope: Any, request: Any) -> dict[str, Any]:
        session_id = identity("stun", scope_key(scope), request.idempotency_key)
        try:
            prior = await self.store.get(scope, session_id)
        except StyleTuningError as exc:
            if exc.status != 404:
                raise
        else:
            if prior["request_digest"] != request_digest(request):
                raise StyleTuningError(
                    "tuning_idempotency_conflict", "同じキーの入力が変わりました。", 409
                )
            return await self.get(scope, session_id)
        provenance = None
        imported = None
        atlas_import_id = getattr(request, "atlas_import_id", None)
        if atlas_import_id is not None:
            if self.atlas_imports is None:
                raise StyleTuningError(
                    "tuning_atlas_unavailable", "Atlas取込を照合できません。", 503
                )
            imported = await self.atlas_imports.catalog(scope, atlas_import_id)
            imported_catalog = ArtistCatalog.model_validate(imported["catalog"])
            if digest(imported_catalog) != digest(request.catalog):
                raise StyleTuningError(
                    "tuning_catalog_changed",
                    "取得済みAtlasと候補が一致しません。再読込してください。",
                    409,
                )
            provenance = deepcopy(imported["provenance"])
        selection = await self.bridge.selection(request.image_request.image_model_selection_id)
        semantic = request.image_request.model_dump(mode="json")
        # 同意はセッションに保存しない。生成操作ごとに確認する。
        semantic["accept_metered_generation"] = False
        semantic["generation_settings"].pop("accept_metered_generation", None)
        semantic["generation_settings"].pop("seed", None)
        state = {
            "session_id": session_id,
            "revision": 1,
            "title": request.title,
            "created_at": now(),
            "request_digest": request_digest(request),
            "phase": "regions",
            "catalog": request.catalog.model_dump(mode="json", by_alias=True),
            "catalog_provenance": provenance,
            "image_request": semantic,
            "image_model_selection_id": semantic["image_model_selection_id"],
            "model_label": selection.get("label")
            or selection.get("model_label")
            or selection.get("display_name")
            or "NovelAI",
            "fixed_fingerprint": None,
            "fixed_settings": self._fixed(semantic),
            "pairs": [],
            "operations": {},
            "audit": [],
        }
        self.batch_service.initialize(state, request, imported)
        await self.store.create(scope, state)
        return await self.get(scope, session_id)

    @staticmethod
    def _fixed(request: dict[str, Any]) -> dict[str, Any]:
        settings = deepcopy(request.get("generation_settings", {}))
        for key in ("seed", "accept_metered_generation", "metered"):
            settings.pop(key, None)
        return {
            "prompt": request.get("prompt", ""),
            "negative_prompt": request.get("negative_prompt", ""),
            "generation_settings": settings,
            "size_preset_id": request.get("size_preset_id", "normal_square"),
            "width": request.get("width"),
            "height": request.get("height"),
        }

    async def _side(self, scope: Any, row: dict[str, Any], side: str) -> dict[str, Any]:
        item = row["runs"][side]
        job = await self.bridge.lookup(scope, run_id=item["run_id"], key=item["key"])
        if job is None:
            return {"status": "planned", "image_url": None}
        projected = self.bridge.project(job)
        urls = projected.get("output_asset_urls") or []
        return {
            "status": str(projected["status"]),
            "image_url": urls[0] if urls and projected["status"] == "succeeded" else None,
        }

    async def _public_pair(
        self, scope: Any, row: dict[str, Any], catalog: ArtistCatalog
    ) -> dict[str, Any]:
        sides = {side: await self._side(scope, row, side) for side in SIDES}
        resolved = row["status"] in {"rated", "skipped"}
        status = row["status"]
        if not resolved:
            states = {value["status"] for value in sides.values()}
            if states == {"succeeded"} and all(value["image_url"] for value in sides.values()):
                status = "ready"
            elif states & {"failed", "cancelled", "quarantined"}:
                status = "failed"
            elif states != {"planned"}:
                status = "generating"
            else:
                status = "planned"
        pair = StylePair.model_validate(row["config"])
        return {
            "pair_id": row["pair_id"],
            "phase": pair.phase,
            "status": status,
            **sides,
            "ratings": deepcopy(row["ratings"]) if resolved else None,
            "reveal": {
                "left_tags": render_nai_tags(catalog, pair.left),
                "right_tags": render_nai_tags(catalog, pair.right),
                "seed": str(row["seed"]),
            }
            if resolved
            else None,
            "can_resume": not resolved
            and any(side["status"] == "planned" for side in sides.values()),
        }

    async def get(self, scope: Any, session_id: str) -> dict[str, Any]:
        state = await self.store.get(scope, session_id)
        if state.get("schema_version") == 2:
            return await self.batch_service.get(scope, state)
        catalog = ArtistCatalog.model_validate(state["catalog"])
        ratings = observations(state)
        ranked = [
            score
            for score in rank_artists(catalog, ratings, model=state["image_model_selection_id"])
            if score.rating_count
        ]
        best = champion(state)
        best_recipe = (
            best.recipe
            if best
            else StyleRecipe(artists=(WeightedArtist(artist_id=ranked[0].artist_id),))
            if ranked
            else None
        )
        latest = state["pairs"][-1] if state["pairs"] else None
        return {
            "session_id": session_id,
            "revision": state["revision"],
            "title": state["title"],
            "phase": state["phase"],
            "image_model_selection_id": state["image_model_selection_id"],
            "model_label": state["model_label"],
            "fixed_settings": deepcopy(state["fixed_settings"]),
            "requires_metered_confirmation": True,
            "catalog_summary": {
                "artist_count": len(catalog.candidates),
                "region_count": len({c.region for c in catalog.candidates}),
            },
            "catalog_provenance": deepcopy(state.get("catalog_provenance")),
            "rated_count": sum(pair["status"] == "rated" for pair in state["pairs"]),
            "current_pair": await self._public_pair(scope, latest, catalog) if latest else None,
            "can_undo": bool(latest and latest["status"] in {"rated", "skipped"}),
            "champion": {"tags": render_nai_tags(catalog, best_recipe)} if best_recipe else None,
            "rankings": [
                score.model_dump(mode="json")
                | {
                    "tag": next(
                        c.tag for c in catalog.candidates if c.artist_id == score.artist_id
                    ),
                    "score": score.mean_stars,
                }
                for score in ranked[:6]
            ],
            "algorithm": state.get("algorithm", ALGORITHM),
            "schema_version": 1,
            "current_batch": None,
            "limitations": list(LIMITATIONS),
        }

    async def list(self, scope: Any) -> list[dict[str, Any]]:
        return [
            {
                key: row[key]
                for key in (
                    "session_id",
                    "revision",
                    "title",
                    "phase",
                    "model_label",
                    "image_model_selection_id",
                )
            }
            | {
                "rated_count": sum(
                    item["status"] == "rated" for item in row.get("batches", row["pairs"])
                ),
                "algorithm": row.get("algorithm", ALGORITHM),
                "profile": deepcopy(row.get("profile")),
            }
            for row in await self.store.list(scope)
        ]

    async def history(self, scope: Any, session_id: str) -> builtins.list[dict[str, Any]]:
        state = await self.store.get(scope, session_id)
        if state.get("schema_version") == 2:
            return await self.batch_service.history(scope, state)
        catalog = ArtistCatalog.model_validate(state["catalog"])
        return [
            await self._public_pair(scope, row, catalog)
            for row in reversed(state["pairs"])
            if row["status"] in {"rated", "skipped"}
        ]

    async def next(self, scope: Any, session_id: str, request: Any) -> dict[str, Any]:
        if (await self.store.get(scope, session_id)).get("schema_version") == 2:
            return await self.batch_service.next(scope, session_id, request)
        if request.batch_size != 2:
            raise StyleTuningError(
                "tuning_legacy_batch",
                "旧empirical版は2枚のpairです。枚数を変える場合は新しい探索へforkしてください。",
            )
        dispatch_id = None
        async with self.store.locked(scope, session_id) as state:
            if not operation(state, "next", request):
                pass
            else:
                latest = state["pairs"][-1] if state["pairs"] else None
                pending = latest is not None and latest["status"] == "pending"
                if pending and request.action == "next":
                    # 連打は別keyでも同じ未評価ペアを返し、Runを追加しない。
                    pass
                else:
                    if not request.accept_metered_generation:
                        raise StyleTuningError(
                            "tuning_cost_confirmation",
                            "2枚分の生成でAnlasを消費する場合があります。今回の生成を確認してください。",
                        )
                    if request.action == "resume":
                        if latest is None or not pending:
                            raise StyleTuningError(
                                "tuning_no_pending", "再開する未評価ペアがありません。", 409
                            )
                        dispatch_id = latest["pair_id"]
                    else:
                        if len(state["pairs"]) >= MAX_PAIRS:
                            raise StyleTuningError(
                                "tuning_session_limit",
                                "この探索の上限に達しました。結果を保存して新しい探索を開始してください。",
                                409,
                            )
                        catalog = ArtistCatalog.model_validate(state["catalog"])
                        best = champion(state)
                        try:
                            pair = select_pair(
                                catalog,
                                observations(state),
                                model=state["image_model_selection_id"],
                                phase=state["phase"],
                                seed=secrets.randbits(32),
                                champion=best,
                            )
                        except StyleTuningError as exc:
                            if exc.code != "stale_champion":
                                raise
                            # フェーズを戻して単体評価を追加した場合、新top6から混合を再開。
                            pair = select_pair(
                                catalog,
                                observations(state),
                                model=state["image_model_selection_id"],
                                phase=state["phase"],
                                seed=secrets.randbits(32),
                            )
                        seed = (
                            (state["image_request"].get("seed") + len(state["pairs"])) % (2**32)
                            if state["image_request"].get("seed") is not None
                            else secrets.randbits(32)
                        )
                        prepared = await self.bridge.prepare(
                            scope, state["image_request"], seed, request.accept_metered_generation
                        )
                        if "artist:" in prepared["prompt"].casefold():
                            raise StyleTuningError(
                                "tuning_base_artist",
                                "共通Prompt/Presetの既存artistタグを外してから探索してください。",
                            )
                        fingerprint = self.bridge.fingerprint(prepared)
                        if state["fixed_fingerprint"] not in (None, fingerprint):
                            raise StyleTuningError(
                                "tuning_fixed_changed",
                                "Model/Preset/参照/設定が保存時から変わりました。新しい探索を開始してください。",
                                409,
                            )
                        state["fixed_fingerprint"] = fingerprint
                        state["fixed_settings"] = self._fixed(prepared)
                        pid = identity(
                            "stpair", session_id, len(state["pairs"]), request.idempotency_key
                        )
                        state["pairs"].append(
                            {
                                "pair_id": pid,
                                "config": pair.model_dump(mode="json"),
                                "seed": seed,
                                "created_at": now(),
                                "status": "pending",
                                "ratings": None,
                                "runs": {
                                    side: {
                                        "key": identity("tuning-run", pid, side),
                                        "run_id": None,
                                        "prepared": self.bridge.compose(
                                            prepared, render_nai_tags(catalog, getattr(pair, side))
                                        ),
                                    }
                                    for side in SIDES
                                },
                            }
                        )
                        dispatch_id = pid
        # 予約は先に永続化。途中終了しても同一pair/Run keyを手動Resumeできる。
        if dispatch_id is not None:
            await self._dispatch(scope, session_id, dispatch_id, request.accept_metered_generation)
        return await self.get(scope, session_id)

    async def _dispatch(self, scope: Any, session_id: str, pair_id: str, consent: bool) -> None:
        async with self.store.locked(scope, session_id) as state:
            row = state["pairs"][-1]
            if row["pair_id"] != pair_id or row["status"] != "pending":
                return
            # Resumeも現在のcapability/権限/課金gateを再確認する。GETは行わない。
            prepared = await self.bridge.prepare(
                scope, state["image_request"], row["seed"], consent
            )
            if self.bridge.fingerprint(prepared) != state["fixed_fingerprint"]:
                raise StyleTuningError(
                    "tuning_fixed_changed",
                    "保存後に生成条件が変わりました。再生成せず停止しました。",
                    409,
                )
            for side in SIDES:
                item = row["runs"][side]
                existing = await self.bridge.lookup(scope, run_id=item["run_id"], key=item["key"])
                if existing is not None:
                    item["run_id"] = run_id(existing)
                    continue
                if item["run_id"]:
                    raise StyleTuningError(
                        "tuning_run_missing",
                        "保存済みRunを確認できません。重複生成せず停止しました。",
                        409,
                    )
                try:
                    job = await self.bridge.enqueue(scope, item["prepared"], item["key"])
                    item["run_id"] = run_id(job)
                    if not item["run_id"]:
                        raise ValueError("missing run identity")
                except Exception as exc:
                    # 応答不明時も同じRun keyを保持。自動再送・生例外公開はしない。
                    raise StyleTuningError(
                        "tuning_submit_incomplete",
                        "投入が途中で停止しました。状態を更新し、未投入分だけ手動で再開してください。",
                        503,
                    ) from exc

    async def rate(self, scope: Any, session_id: str, request: Any) -> dict[str, Any]:
        if (await self.store.get(scope, session_id)).get("schema_version") == 2:
            return await self.batch_service.rate(scope, session_id, request)
        async with self.store.locked(scope, session_id) as state:
            if operation(state, "rate", request):
                row = self._pending(state, request.pair_id)
                public = await self._public_pair(
                    scope, row, ArtistCatalog.model_validate(state["catalog"])
                )
                if public["status"] != "ready":
                    raise StyleTuningError(
                        "tuning_not_ready", "左右の画像が完成してから評価してください。", 409
                    )
                row["status"], row["ratings"] = (
                    "rated",
                    {"left": request.left, "right": request.right},
                )
                state["audit"].append(
                    {
                        "action": "rate",
                        "pair_id": row["pair_id"],
                        "ratings": deepcopy(row["ratings"]),
                        "at": now(),
                    }
                )
        return await self.get(scope, session_id)

    @staticmethod
    def _pending(state: dict[str, Any], pair_id: str) -> dict[str, Any]:
        row = state["pairs"][-1] if state["pairs"] else None
        if row is None or row["pair_id"] != pair_id or row["status"] != "pending":
            raise StyleTuningError(
                "tuning_pair_changed", "現在の未評価ペアを指定してください。", 409
            )
        return row

    async def skip(self, scope: Any, session_id: str, request: Any) -> dict[str, Any]:
        if (await self.store.get(scope, session_id)).get("schema_version") == 2:
            return await self.batch_service.skip(scope, session_id, request)
        async with self.store.locked(scope, session_id) as state:
            if operation(state, "skip", request):
                row = self._pending(state, request.pair_id)
                sides = [await self._side(scope, row, side) for side in SIDES]
                if any(side["status"] not in FINISHED | {"planned"} for side in sides):
                    raise StyleTuningError(
                        "tuning_pair_busy",
                        "投入済みの生成が終了してからスキップしてください。",
                        409,
                    )
                row["status"] = "skipped"
                state["audit"].append({"action": "skip", "pair_id": row["pair_id"], "at": now()})
        return await self.get(scope, session_id)

    async def undo(self, scope: Any, session_id: str, request: Any) -> dict[str, Any]:
        if (await self.store.get(scope, session_id)).get("schema_version") == 2:
            return await self.batch_service.undo(scope, session_id, request)
        async with self.store.locked(scope, session_id) as state:
            if operation(state, "undo", request):
                row = state["pairs"][-1] if state["pairs"] else None
                if row is None or row["status"] not in {"rated", "skipped"}:
                    raise StyleTuningError(
                        "tuning_cannot_undo",
                        "直前の評価だけを取り消せます。新しいペアの生成中は取り消せません。",
                        409,
                    )
                state["audit"].append(
                    {
                        "action": "undo",
                        "pair_id": row["pair_id"],
                        "ratings": deepcopy(row["ratings"]),
                        "at": now(),
                    }
                )
                row["status"], row["ratings"] = "pending", None
        return await self.get(scope, session_id)

    async def phase(self, scope: Any, session_id: str, request: Any) -> dict[str, Any]:
        if (await self.store.get(scope, session_id)).get("schema_version") == 2:
            return await self.batch_service.phase(scope, session_id, request)
        if request.phase == "manual":
            raise StyleTuningError(
                "tuning_legacy_phase", "第4段階は新しい算法の探索で開始してください。"
            )
        async with self.store.locked(scope, session_id) as state:
            if operation(state, "phase", request):
                state["phase"] = request.phase
        return await self.get(scope, session_id)

    async def fork(self, scope: Any, session_id: str, request: Any) -> dict[str, Any]:
        return await self.batch_service.fork(scope, session_id, request)

    async def presets(self, scope: Any, session_id: str) -> builtins.list[dict[str, Any]]:
        return deepcopy((await self.store.get(scope, session_id)).get("presets", []))

    async def save_preset(self, scope: Any, session_id: str, request: Any) -> dict[str, Any]:
        public = await self.get(scope, session_id)
        best = public.get("exports") or public.get("champion")
        async with self.store.locked(scope, session_id) as state:
            if operation(state, "save_preset", request):
                if best is None:
                    raise StyleTuningError(
                        "tuning_preset_no_result",
                        "評価済みの結果を選んでからpresetを保存してください。",
                    )
                value = {
                    "preset_id": identity("stpreset", session_id, request.name),
                    "name": request.name,
                    "profile_id": (state.get("profile") or {}).get("profile_id"),
                    "phase": state["phase"],
                    "positive_tags": best.get("positive_tags", best["tags"]),
                    "negative_tags": best.get("negative_tags", ""),
                    "image_model_selection_id": state["image_model_selection_id"],
                    "base_prompts": deepcopy(
                        state.get("base_prompts", [state["image_request"]["prompt"]])
                    ),
                    "fixed_settings": deepcopy(state["fixed_settings"]),
                    "source_session_id": session_id,
                    "source_revision": state["revision"],
                    "updated_at": now(),
                }
                state.setdefault("presets", [])
                state["presets"] = [
                    row for row in state["presets"] if row["preset_id"] != value["preset_id"]
                ]
                state["presets"].append(value)
                state["audit"].append(
                    {"action": "save_preset", "preset_id": value["preset_id"], "at": now()}
                )
        return await self.get(scope, session_id)
