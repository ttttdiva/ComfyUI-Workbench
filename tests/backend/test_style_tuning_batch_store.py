"""batch/profileの保存と旧hash互換。実providerへ接続しない。"""

from __future__ import annotations

from copy import deepcopy

import pytest
from generation_studio.style_tuning import ALGORITHM, StyleTuningError, digest
from generation_studio.style_tuning_service import StyleTuningService
from generation_studio.style_tuning_store import InMemoryStyleTuningStore, PostgresStyleTuningStore

from apps.api.style_tuning_routes import (
    TuningCreate,
    TuningFork,
    TuningNext,
    TuningOperation,
    TuningPresetSave,
    TuningRate,
)
from tests.backend.test_style_tuning_store import (  # noqa: F401 -- pytest fixture
    Bridge,
    request,
    scope,
    sql_store,
)

NEW_ALGORITHM = "hierarchical-gaussian-thompson.v1"


def batch_request(**extra):
    payload = request().model_dump(mode="json")
    payload.update(
        algorithm=NEW_ALGORITHM,
        profile={"name": "固定profile", "prompt_set_id": "ceramic-set"},
        **extra,
    )
    return TuningCreate.model_validate(payload)


def next_request(state, key, **extra):
    return TuningNext(
        expected_revision=state["revision"],
        idempotency_key=key,
        accept_metered_generation=True,
        **extra,
    )


async def rate(service, state, key, stars=5):
    return await service.rate(
        scope(),
        state["session_id"],
        TuningRate(
            expected_revision=state["revision"],
            idempotency_key=key,
            batch_id=state["current_batch"]["batch_id"],
            ratings={slot["slot_id"]: stars for slot in state["current_batch"]["slots"]},
        ),
    )


async def test_rotation_keeps_actual_ratings_separate_and_freezes_all_bases():
    bridge = Bridge()
    service = StyleTuningService(InMemoryStyleTuningStore(), bridge)
    state = await service.create(scope(), batch_request(base_prompts=["ceramic cup", "glass vase"]))
    sid = state["session_id"]
    state = await service.next(scope(), sid, next_request(state, "rotate-first-01"))
    assert state["current_batch"]["base_prompt_index"] == 0
    state = await rate(service, state, "rotate-rate-01")
    assert sum(row["rating_count"] for row in state["rankings"]) == 2
    state = await service.next(scope(), sid, next_request(state, "rotate-second-01"))
    assert state["current_batch"]["base_prompt_index"] == 1
    assert sum(row["rating_count"] for row in state["rankings"]) == 0
    state = await rate(service, state, "rotate-rate-02", 1)
    state = await service.next(scope(), sid, next_request(state, "rotate-third-01"))
    assert state["current_batch"]["base_prompt_index"] == 0
    assert sum(row["rating_count"] for row in state["rankings"]) == 2
    state = await rate(service, state, "rotate-rate-03")
    bridge.drift = True
    with pytest.raises(StyleTuningError) as error:
        await service.next(scope(), sid, next_request(state, "rotate-drift-01"))
    assert error.value.code == "tuning_fixed_changed"
    assert bridge.calls == 6


async def test_named_presets_and_fork_reopen_in_postgres_contract(sql_store):  # noqa: F811 -- pytest fixture
    store, factory, engine = sql_store
    bridge = Bridge()
    service = StyleTuningService(store, bridge)
    state = await service.create(scope(), batch_request())
    sid = state["session_id"]
    state = await service.next(scope(), sid, next_request(state, "preset-next-01"))
    state = await rate(service, state, "preset-rate-01")
    for index, name in enumerate(("朝の画風", "夜の画風")):
        state = await service.save_preset(
            scope(),
            sid,
            TuningPresetSave(
                expected_revision=state["revision"],
                idempotency_key=f"preset-save-{index}",
                name=name,
            ),
        )
    assert len(state["presets"]) == 2 and bridge.calls == 2
    presets = await service.presets(scope(), sid)
    assert [row["name"] for row in presets] == ["朝の画風", "夜の画風"]
    assert all(row["positive_tags"].startswith("1.0::artist:") for row in presets)
    await engine.dispose()
    reopened = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
    assert await reopened.get(scope(), sid) == state
    assert await reopened.presets(scope(), sid) == presets
    forked = await reopened.fork(
        scope(),
        sid,
        TuningFork(idempotency_key="preset-fork-01", base_prompts=["glass vase"]),
    )
    assert forked["rated_image_count"] == 0 and forked["champion"] is None
    assert forked["fork_provenance"]["source_session_id"] == sid
    assert forked["fork_provenance"]["evidence_policy"] == "fresh_observations"
    assert forked["profile"]["profile_id"] != state["profile"]["profile_id"]
    assert forked["presets"] == [] and bridge.calls == 2
    assert len(await reopened.history(scope(), sid)) == 1


async def test_upgrade_replays_original_empirical_hash_without_generation():
    store, bridge = InMemoryStyleTuningStore(), Bridge()
    service = StyleTuningService(store, bridge)
    payload = request()
    state = await service.create(scope(), payload)
    sid = state["session_id"]
    next_payload = next_request(state, "upgrade-next-01")
    state = await service.next(scope(), sid, next_payload)
    pair = state["current_pair"]
    rate_payload = TuningRate(
        expected_revision=state["revision"],
        idempotency_key="upgrade-rate-01",
        pair_id=pair["pair_id"],
        left=5,
        right=1,
    )
    state = await service.rate(scope(), sid, rate_payload)
    # 旧sourceが保存したJSONとoperation hashを再構成する。
    async with store.locked(scope(), sid) as private:
        private.pop("schema_version")
        private.pop("algorithm")
        original_create = payload.model_dump(mode="json", by_alias=True)
        private["request_digest"] = digest(
            {
                key: original_create[key]
                for key in (
                    "title",
                    "catalog",
                    "image_request",
                    "idempotency_key",
                    "atlas_import_id",
                )
            }
        )
        for name, op in (("next", next_payload), ("rate", rate_payload)):
            value = op.model_dump(mode="json")
            for added in ("batch_size", "batch_id", "ratings"):
                value.pop(added, None)
            private["operations"][op.idempotency_key] = digest([name, value])
    assert (await service.create(scope(), payload))["algorithm"] == ALGORITHM
    assert (await service.next(scope(), sid, next_payload))["revision"] == state["revision"]
    assert (await service.rate(scope(), sid, rate_payload))["revision"] == state["revision"]
    assert bridge.calls == 2
    await service.undo(
        scope(),
        sid,
        TuningOperation(expected_revision=state["revision"], idempotency_key="upgrade-undo-01"),
    )
    assert bridge.calls == 2


async def test_negative_initial_weight_unknown_is_rejected_without_generate():
    bridge = Bridge()
    service = StyleTuningService(InMemoryStyleTuningStore(), bridge)
    with pytest.raises(StyleTuningError) as error:
        await service.create(
            scope(),
            batch_request(manual_pool=[{"kind": "negative", "tag": "text", "weight": 0.7}]),
        )
    assert error.value.code == "tuning_negative_weight_unverified"
    assert bridge.calls == 0


async def test_legacy_fork_new_catalog_builds_fresh_features():
    service = StyleTuningService(InMemoryStyleTuningStore(), Bridge())
    source = await service.create(scope(), request())
    changed = deepcopy(request().catalog.model_dump(mode="json", by_alias=True))
    changed["candidates"][0]["artist_id"] = "new_alpha"
    forked = await service.fork(
        scope(),
        source["session_id"],
        TuningFork(idempotency_key="legacy-fork-01", algorithm=NEW_ALGORITHM, catalog=changed),
    )
    assert forked["rated_count"] == 0
    assert forked["feature_manifest"]["feature_definition"]["basis"] == "manual-region-only"
    assert "catalog" not in forked["fork_provenance"]["inherited"]
    assert "feature_manifest" not in forked["fork_provenance"]["inherited"]
