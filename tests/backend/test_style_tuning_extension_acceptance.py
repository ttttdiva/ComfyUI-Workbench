"""多枚数画風探索のHTTP→Run/worker/CAS受入。実NovelAI通信・課金は行わない。"""

from __future__ import annotations

import asyncio
import io
import json
import os
import uuid
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import httpx
import pytest
from generation_studio.comfy import FakeComfyAdapter
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.image_provider import (
    ImageGenerationProviderError,
    ImageGenerationProviderResult,
    ImageProviderRegistry,
)
from generation_studio.novelai_image_provider import NovelAIImageProvider
from generation_studio.queue import InMemoryRunQueue
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from generation_studio.style_tuning import StyleTuningError, digest
from generation_studio.style_tuning_service import StyleTuningService
from generation_studio.style_tuning_store import PostgresStyleTuningStore
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from PIL import Image
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from apps.api.main import create_app
from apps.api.style_tuning_routes import (
    BASE,
    TuningCreate,
    TuningFork,
    TuningNext,
    TuningPresetSave,
    TuningRate,
)
from apps.worker.runner import StudioWorker, WorkerConfig

ALGORITHM = "hierarchical-gaussian-thompson.v1"


@pytest.fixture
async def extension(tmp_path, monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-not-a-real-test-token")

    async def prohibited(*args, **kwargs):
        raise AssertionError("受入中の実NovelAI呼出しは禁止")

    monkeypatch.setattr(NovelAIImageProvider, "generate", prohibited)
    scope = ScopeContext(
        principal_id="prn_tuningext0001",
        session_id="ses_tuningext0001",
        workspace_id="wsp_tuningext0001",
        project_id="prj_tuningext0001",
        role=MembershipRole.OWNER,
    )
    queue = InMemoryRunQueue()
    storage = CasStorage(tmp_path / "cas")
    auth = FakeScopeResolver(scope)
    app = create_app(
        queue=queue,
        scope=scope,
        auth_resolver=auth,
        storage=storage,
        variation_program_store=InMemoryPromptProgramStore(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        catalog = (await client.get("/api/v1/image-generation/catalog")).json()
        selection = next(
            row for row in catalog["selections"] if row.get("provider_family") == "novelai"
        )
        request = {
            "title": "多枚数画風探索の合成受入",
            "algorithm": ALGORITHM,
            "profile": {"name": "合成profile A"},
            "base_prompts": ["a ceramic cup", "a glass vase"],
            "catalog": {
                "schema": "nai-artist-catalog.v1",
                "candidates": [
                    {
                        "artist_id": f"artist{n}",
                        "tag": f"synthetic_artist_{n}",
                        "region": f"region{n % 3}",
                        "neighbors": [f"artist{(n + 1) % 10}"],
                    }
                    for n in range(10)
                ],
            },
            "image_request": {
                "image_model_selection_id": selection["image_model_selection_id"],
                "prompt": "a ceramic cup",
                "negative_prompt": "text",
                "seed": 7301011,
                "generation_settings": {"steps": 20},
            },
            "idempotency_key": "extension-session-01",
        }
        yield SimpleNamespace(
            app=app,
            client=client,
            queue=queue,
            storage=storage,
            auth=auth,
            scope=scope,
            request=request,
        )


async def create(h, request=None):
    response = await h.client.post(BASE, json=request or h.request)
    assert response.status_code == 201, response.text
    return response.json()


async def action(h, state, endpoint, key, **values):
    return await h.client.post(
        f"{BASE}/{state['session_id']}/{endpoint}",
        json={"expected_revision": state["revision"], "idempotency_key": key, **values},
    )


async def get(h, state):
    response = await h.client.get(f"{BASE}/{state['session_id']}")
    assert response.status_code == 200, response.text
    return response.json()


async def finish(h, failed_run_ids=()):
    """予約済みRunのみを、通常workerと人工画像で完了させる。"""
    seen = []
    first = next(iter(h.queue._runs.values()))

    class Provider:
        provider_id = "novelai"
        model_id = first.model_id
        api_model_id = first.request_json["novelai_api_model_id"]
        status = True

        async def generate(self, request):
            seen.append(request)
            if request.run_id in failed_run_ids:
                raise ImageGenerationProviderError("人工fixture: providerの途中失敗")
            output = io.BytesIO()
            Image.new("RGB", (1024, 1024), (request.seed % 255, 80, 120)).save(output, format="PNG")
            return ImageGenerationProviderResult(
                image_bytes=output.getvalue(),
                mime_type="image/png",
                width=1024,
                height=1024,
                provider_generation_id=request.run_id,
            )

        async def cancel(self, generation_id):
            return None

    provider = Provider()
    worker = StudioWorker(
        h.queue,
        FakeComfyAdapter(),
        h.storage,
        h.scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("wrk_tuningext0001"),
        image_provider=provider,
        image_provider_registry=ImageProviderRegistry([provider]),
        core_store=h.app.state.studio.core_store,
    )
    while (rid := await worker.run_once()) is not None:
        completed = await h.queue.get_run(h.scope, rid)
        expected = "failed" if rid in failed_run_ids else "succeeded"
        assert completed.status.value == expected, completed.quarantine_reason
        for asset_id in completed.output_asset_ids:
            metadata = await h.queue.resolve_asset_metadata(h.scope, asset_id)
            h.app.state.studio.core_store.register_asset(metadata.model_dump(mode="json"))
    return seen


@pytest.mark.parametrize("size", [1, 10])
async def test_batch_blind_fixed_conditions_rate_null_and_undo_without_generation(extension, size):
    h = extension
    state = await create(h)
    assert state["algorithm"] == ALGORITHM
    denied = await action(h, state, "next", "ext-cost-denied-01", batch_size=size)
    assert denied.status_code == 422 and not h.queue._runs
    response = await action(
        h,
        state,
        "next",
        "ext-first-batch-01",
        batch_size=size,
        accept_metered_generation=True,
    )
    assert response.status_code == 202, response.text
    state = response.json()
    batch = state["current_batch"]
    assert len(batch["slots"]) == len(h.queue._runs) == size
    assert all(slot["reveal"] is None for slot in batch["slots"])
    blind = json.dumps(batch)
    assert "synthetic_artist" not in blind and "run_id" not in blind
    requests = [run.request_json for run in h.queue._runs.values()]
    assert {row["seed"] for row in requests} == {7301011}
    assert {row["negative_prompt"] for row in requests} == {"text"}
    assert {row["generation_settings"]["steps"] for row in requests} == {20}
    assert len({run.model_id for run in h.queue._runs.values()}) == 1
    assert all(row["prompt"].startswith("a ceramic cup,") for row in requests)
    assert len(await finish(h)) == size
    state = await get(h, state)
    slots = state["current_batch"]["slots"]
    images = {slot["slot_id"]: slot["image_url"] for slot in slots}
    for url in images.values():
        assert (await h.client.get(url)).status_code == 200
    ratings = {slot["slot_id"]: (5 if index == 0 else None) for index, slot in enumerate(slots)}
    response = await action(
        h,
        state,
        "rate",
        "ext-first-rate-01",
        batch_id=batch["batch_id"],
        ratings=ratings,
    )
    assert response.status_code == 200, response.text
    state = response.json()
    assert len(h.queue._runs) == size
    assert all(slot["reveal"] is not None for slot in state["current_batch"]["slots"])
    response = await action(h, state, "undo", "ext-first-undo-01")
    assert response.status_code == 200, response.text
    state = response.json()
    assert all(slot["reveal"] is None for slot in state["current_batch"]["slots"])
    assert {
        slot["slot_id"]: slot["image_url"] for slot in state["current_batch"]["slots"]
    } == images
    assert len(h.queue._runs) == size
    assert (await h.client.get(f"{BASE}/{state['session_id']}/history")).json() == []


async def test_partial_four_slot_batch_requires_explicit_resume_and_recovers_only_missing(
    extension, monkeypatch
):
    h = extension
    state = await create(h)
    original = h.queue.create_run
    calls = 0

    async def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("人工fixture: 3番目の投入前に停止")
        return await original(*args, **kwargs)

    monkeypatch.setattr(h.queue, "create_run", interrupted)
    response = await action(
        h,
        state,
        "next",
        "ext-partial-next-01",
        batch_size=4,
        accept_metered_generation=True,
    )
    assert response.status_code == 503
    assert len(h.queue._runs) == 2
    original_keys = {run.idempotency_key for run in h.queue._runs.values()}
    state = await get(h, state)
    assert state["current_batch"]["can_resume"]
    batch_id = state["current_batch"]["batch_id"]
    assert len(state["current_batch"]["slots"]) == 4
    response = await action(
        h,
        state,
        "next",
        "ext-partial-no-auto",
        batch_size=4,
        accept_metered_generation=True,
    )
    assert response.status_code == 202
    state = response.json()
    assert len(h.queue._runs) == 2
    assert (
        await action(h, state, "next", "ext-partial-no-consent", action="resume", batch_size=4)
    ).status_code == 422
    assert len(h.queue._runs) == 2
    response = await action(
        h,
        state,
        "next",
        "ext-partial-resume-01",
        action="resume",
        batch_size=4,
        accept_metered_generation=True,
    )
    assert response.status_code == 202, response.text
    assert len(h.queue._runs) == 4 and calls == 5
    assert original_keys <= {run.idempotency_key for run in h.queue._runs.values()}
    assert response.json()["current_batch"]["batch_id"] == batch_id
    assert not response.json()["current_batch"]["can_resume"]


async def test_lost_response_keeps_reservations_and_replay_does_not_duplicate(
    extension, monkeypatch
):
    h = extension
    state = await create(h)
    original = h.queue.create_run
    calls = 0

    async def lost_response(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = await original(*args, **kwargs)
        if calls == 3:
            raise RuntimeError("pst-not-a-real-test-token must never escape")
        return result

    monkeypatch.setattr(h.queue, "create_run", lost_response)
    response = await action(
        h,
        state,
        "next",
        "ext-response-lost-01",
        batch_size=3,
        accept_metered_generation=True,
    )
    assert response.status_code == 503
    assert "pst-not-a-real-test-token" not in response.text
    assert len(h.queue._runs) == calls == 3
    refreshed = await get(h, state)
    assert not refreshed["current_batch"]["can_resume"]
    replay = await action(
        h,
        state,
        "next",
        "ext-response-lost-01",
        batch_size=3,
        accept_metered_generation=True,
    )
    assert replay.status_code == 202, replay.text
    assert len(h.queue._runs) == calls == 3


async def test_terminal_partial_provider_failure_preserves_successes_and_rates_only_images(
    extension,
):
    h = extension
    state = await create(h)
    response = await action(
        h,
        state,
        "next",
        "ext-provider-partial-01",
        batch_size=3,
        accept_metered_generation=True,
    )
    assert response.status_code == 202, response.text
    state = response.json()
    failed = {next(iter(h.queue._runs))}
    assert len(await finish(h, failed)) == 3
    state = await get(h, state)
    batch = state["current_batch"]
    assert batch["status"] == "failed" and not batch["can_resume"]
    images = {slot["slot_id"]: slot["image_url"] for slot in batch["slots"]}
    assert sum(url is not None for url in images.values()) == 2
    invalid = {slot["slot_id"]: 5 for slot in batch["slots"]}
    denied = await action(
        h, state, "rate", "ext-failed-image-denied", batch_id=batch["batch_id"], ratings=invalid
    )
    assert denied.status_code in (409, 422)
    assert len(h.queue._runs) == 3
    ratings = {slot["slot_id"]: (5 if slot["image_url"] else None) for slot in batch["slots"]}
    response = await action(
        h, state, "rate", "ext-partial-success-rate", batch_id=batch["batch_id"], ratings=ratings
    )
    assert response.status_code == 200, response.text
    state = response.json()
    assert state["rated_image_count"] == 2
    response = await action(h, state, "undo", "ext-partial-success-undo")
    assert response.status_code == 200, response.text
    state = response.json()
    assert state["rated_image_count"] == 0
    assert {
        slot["slot_id"]: slot["image_url"] for slot in state["current_batch"]["slots"]
    } == images
    assert len(h.queue._runs) == 3


async def test_concurrent_batch_click_scope_separation_and_profile_fork(extension):
    h = extension
    state = await create(h)
    responses = await asyncio.gather(
        *[
            action(
                h,
                state,
                "next",
                f"ext-concurrent-{index}",
                batch_size=3,
                accept_metered_generation=True,
            )
            for index in range(2)
        ]
    )
    assert sorted(response.status_code for response in responses) == [202, 409]
    assert len(h.queue._runs) == 3
    await finish(h)
    state = await get(h, state)
    response = await action(
        h,
        state,
        "rate",
        "ext-source-rate-01",
        batch_id=state["current_batch"]["batch_id"],
        ratings={slot["slot_id"]: 5 for slot in state["current_batch"]["slots"]},
    )
    assert response.status_code == 200, response.text
    state = response.json()
    saved = await action(h, state, "presets", "ext-source-preset-01", name="合成の保存タグ")
    assert saved.status_code == 200, saved.text
    state = saved.json()
    presets = (await h.client.get(f"{BASE}/{state['session_id']}/presets")).json()
    assert len(presets) == 1 and presets[0]["name"] == "合成の保存タグ"
    assert "artist:synthetic_artist" in presets[0]["positive_tags"]
    assert "a ceramic cup" not in presets[0]["positive_tags"]
    assert presets[0]["negative_tags"] == ""
    assert len(h.queue._runs) == 3
    history = (await h.client.get(f"{BASE}/{state['session_id']}/history")).json()
    assert history
    request = deepcopy(h.request)
    request["profile"] = {"name": "合成profile B"}
    request["base_prompts"] = ["a wooden tray"]
    request["image_request"]["prompt"] = "a wooden tray"
    request["idempotency_key"] = "ext-profile-fork-01"
    response = await h.client.post(f"{BASE}/{state['session_id']}/fork", json=request)
    assert response.status_code == 201, response.text
    fork = response.json()
    assert fork["session_id"] != state["session_id"]
    assert fork["current_batch"] is None
    assert fork["fork_provenance"]["evidence_policy"] == "fresh_observations"
    assert fork["fork_provenance"]["source_session_id"] == state["session_id"]
    assert all(row["evaluated"] is False for row in fork["rankings"])
    assert (await h.client.get(f"{BASE}/{fork['session_id']}/history")).json() == []
    assert (await h.client.get(f"{BASE}/{state['session_id']}/history")).json() == history
    assert len(h.queue._runs) == 3
    for key in ("workspace_id", "project_id", "principal_id"):
        h.auth.scope = h.scope.model_copy(update={key: "foreign_scope"})
        assert (await h.client.get(BASE)).json() == []
        for session in (state, fork):
            assert (await h.client.get(f"{BASE}/{session['session_id']}")).status_code == 404
            assert (
                await h.client.get(f"{BASE}/{session['session_id']}/history")
            ).status_code == 404
        assert (
            await h.client.post(f"{BASE}/{state['session_id']}/fork", json=request)
        ).status_code == 404
    h.auth.scope = h.scope

    changed_catalog = deepcopy(request)
    changed_catalog["catalog"]["candidates"][0]["tag"] = "synthetic_new_artist"
    changed_catalog["idempotency_key"] = "ext-changed-catalog-fork"
    response = await h.client.post(f"{BASE}/{state['session_id']}/fork", json=changed_catalog)
    assert response.status_code == 201, response.text
    changed = response.json()
    assert changed["current_batch"] is None
    assert (
        changed["feature_manifest"]["catalog_sha256"] != fork["feature_manifest"]["catalog_sha256"]
    )
    assert len(h.queue._runs) == 3


async def test_existing_empirical_pair_keeps_explicit_algorithm_and_original_history(extension):
    h = extension
    request = deepcopy(h.request)
    for key in ("algorithm", "profile", "base_prompts"):
        request.pop(key)
    state = await create(h, request)
    assert state["algorithm"] == "empirical-balanced-exploration.v1"
    response = await action(h, state, "next", "ext-legacy-pair-01", accept_metered_generation=True)
    assert response.status_code == 202, response.text
    state = response.json()
    pair_id = state["current_pair"]["pair_id"]
    await finish(h)
    state = await get(h, state)
    response = await action(
        h, state, "rate", "ext-legacy-rate-01", pair_id=pair_id, left=5, right=2
    )
    assert response.status_code == 200, response.text
    state = response.json()
    history = (await h.client.get(f"{BASE}/{state['session_id']}/history")).json()
    assert len(history) == 1 and history[0]["pair_id"] == pair_id
    assert (await get(h, state))["algorithm"] == "empirical-balanced-exploration.v1"
    assert len(h.queue._runs) == 2
    response = await h.client.post(
        f"{BASE}/{state['session_id']}/fork",
        json={"algorithm": ALGORITHM, "idempotency_key": "ext-legacy-new-fork"},
    )
    assert response.status_code == 201, response.text
    fork = response.json()
    assert fork["algorithm"] == ALGORITHM and fork["current_batch"] is None
    assert fork["feature_manifest"]["feature_definition"]["basis"] == "manual-region-only"
    assert (await h.client.get(f"{BASE}/{state['session_id']}/history")).json() == history
    assert len(h.queue._runs) == 2


async def test_live_postgres_batch_reservations_restart_fork_and_scope(monkeypatch):
    """専用schemaだけで新batchの途中停止→再起動→手動再開を検証する。"""
    url = os.getenv("GENERATION_STUDIO_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("実PostgreSQL URL未設定。fakeの結果を永続化受入に読み替えない。")
    schema = "style_tuning_extension_qa_" + uuid.uuid4().hex
    admin = create_async_engine(url)
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    scope = ScopeContext(
        principal_id="prn_tuningextpg001",
        session_id="ses_tuningextpg001",
        workspace_id="wsp_tuningextpg001",
        project_id="prj_tuningextpg001",
        role=MembershipRole.OWNER,
    )

    class Bridge:
        """実providerへ接続せず、Runのdurable keyだけを表す。"""

        def __init__(self):
            self.jobs = {}
            self.calls = 0

        async def selection(self, selection_id):
            return {"provider_id": "novelai", "model_label": "合成PG受入"}

        async def prepare(self, current, semantic, seed, consent):
            return {**deepcopy(semantic), "seed": seed}

        def fingerprint(self, prepared):
            return digest({key: value for key, value in prepared.items() if key != "seed"})

        def compose(self, prepared, tags):
            return {**deepcopy(prepared), "prompt": prepared["prompt"] + ", " + tags}

        async def lookup(self, current, *, run_id, key):
            if run_id:
                return next((row for row in self.jobs.values() if row["run_id"] == run_id), None)
            return self.jobs.get(key)

        async def enqueue(self, current, prepared, key):
            self.calls += 1
            if self.calls == 3:
                raise RuntimeError("人工PG fixture: 3番目のslot投入前に停止")
            return self.jobs.setdefault(
                key,
                {
                    "run_id": f"run_{len(self.jobs):08d}",
                    "status": "succeeded",
                    "output_asset_urls": [f"/synthetic/{key}"],
                },
            )

        def project(self, job):
            return job

    bridge = Bridge()
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        async with engine.begin() as connection:
            await connection.execute(text("CREATE TABLE principals (id varchar(176) PRIMARY KEY)"))
            await connection.execute(
                text(
                    "CREATE TABLE projects (workspace_id varchar(176), id varchar(176), "
                    "PRIMARY KEY(workspace_id,id))"
                )
            )
            migration = import_module("db.migrations.versions.0059_style_tuning")
            statements = []
            monkeypatch.setattr(migration, "op", SimpleNamespace(execute=statements.append))
            migration.upgrade()
            for statement in statements:
                await connection.execute(text(statement))
            await connection.execute(
                text("INSERT INTO principals(id) VALUES (:id)"), {"id": scope.principal_id}
            )
            await connection.execute(
                text("INSERT INTO projects(workspace_id,id) VALUES (:w,:p)"),
                {
                    "w": scope.workspace_id,
                    "p": scope.project_id,
                },
            )
        factory = async_sessionmaker(engine, expire_on_commit=False)
        store = PostgresStyleTuningStore(factory)
        service = StyleTuningService(store, bridge)
        payload = TuningCreate(
            catalog={
                "candidates": [
                    {"artist_id": "a", "tag": "synthetic_pg_alpha", "region": "flat"},
                    {"artist_id": "b", "tag": "synthetic_pg_beta", "region": "ink"},
                    {"artist_id": "c", "tag": "synthetic_pg_gamma", "region": "flat"},
                    {"artist_id": "d", "tag": "synthetic_pg_delta", "region": "ink"},
                ]
            },
            image_request={
                "prompt": "a ceramic cup",
                "image_model_selection_id": "ims_syntheticpg01",
                "seed": 9,
            },
            algorithm=ALGORITHM,
            profile={"name": "合成PG profile"},
            preset_name="合成PG 保存preset",
            idempotency_key="ext-pg-session-01",
        )
        state = await service.create(scope, payload)
        first = TuningNext(
            expected_revision=state["revision"],
            idempotency_key="ext-pg-next-01",
            batch_size=4,
            accept_metered_generation=True,
        )
        with pytest.raises(StyleTuningError) as stopped:
            await service.next(scope, state["session_id"], first)
        assert stopped.value.code == "tuning_submit_incomplete"
        assert len(bridge.jobs) == 2
        reserved = await store.get(scope, state["session_id"])
        keys = {slot["key"] for slot in reserved["batches"][0]["slots"]}
        assert len(keys) == 4
        await engine.dispose()
        restarted = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
        state = await restarted.get(scope, state["session_id"])
        assert state["current_batch"]["can_resume"]
        replay = await restarted.next(scope, state["session_id"], first)
        assert replay["current_batch"]["batch_id"] == state["current_batch"]["batch_id"]
        assert len(bridge.jobs) == 2 and bridge.calls == 3
        state = await restarted.next(
            scope,
            state["session_id"],
            TuningNext(
                expected_revision=state["revision"],
                idempotency_key="ext-pg-resume-01",
                action="resume",
                batch_size=4,
                accept_metered_generation=True,
            ),
        )
        assert set(bridge.jobs) == keys and bridge.calls == 5
        state = await restarted.rate(
            scope,
            state["session_id"],
            TuningRate(
                expected_revision=state["revision"],
                idempotency_key="ext-pg-rate-01",
                batch_id=state["current_batch"]["batch_id"],
                ratings={slot["slot_id"]: 4 for slot in state["current_batch"]["slots"]},
            ),
        )
        state = await restarted.save_preset(
            scope,
            state["session_id"],
            TuningPresetSave(
                expected_revision=state["revision"],
                idempotency_key="ext-pg-preset-01",
                name="合成PG 結果タグ",
            ),
        )
        presets = await restarted.presets(scope, state["session_id"])
        assert len(presets) == 1 and presets[0]["name"] == "合成PG 結果タグ"
        assert "a ceramic cup" not in presets[0]["positive_tags"]
        assert len(bridge.jobs) == 4
        await engine.dispose()
        reopened = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
        assert await reopened.get(scope, state["session_id"]) == state
        assert state["preset_name"] == "合成PG 保存preset"
        assert await reopened.presets(scope, state["session_id"]) == presets
        fork = await reopened.fork(
            scope,
            state["session_id"],
            TuningFork(
                idempotency_key="ext-pg-fork-01",
                base_prompts=["a glass vase"],
            ),
        )
        assert fork["rated_count"] == 0 and fork["current_batch"] is None
        assert fork["preset_name"] == "合成PG 保存preset"
        assert all(row["evaluated"] is False for row in fork["rankings"])
        assert len(bridge.jobs) == 4
        legacy_payload = TuningCreate(
            catalog=payload.catalog,
            image_request=payload.image_request,
            idempotency_key="ext-pg-legacy-session",
        )
        legacy = await reopened.create(scope, legacy_payload)
        legacy = await reopened.next(
            scope,
            legacy["session_id"],
            TuningNext(
                expected_revision=legacy["revision"],
                idempotency_key="ext-pg-legacy-next",
                accept_metered_generation=True,
            ),
        )
        pair_id = legacy["current_pair"]["pair_id"]
        legacy = await reopened.rate(
            scope,
            legacy["session_id"],
            TuningRate(
                expected_revision=legacy["revision"],
                idempotency_key="ext-pg-legacy-rate",
                pair_id=pair_id,
                left=5,
                right=2,
            ),
        )
        legacy_history = await reopened.history(scope, legacy["session_id"])
        await engine.dispose()
        final = StyleTuningService(PostgresStyleTuningStore(factory), bridge)
        assert await final.get(scope, state["session_id"]) == state
        assert await final.get(scope, legacy["session_id"]) == legacy
        assert legacy["algorithm"] == "empirical-balanced-exploration.v1"
        assert legacy["current_pair"]["pair_id"] == pair_id
        assert await final.history(scope, legacy["session_id"]) == legacy_history
        assert len(bridge.jobs) == 6
        for key in ("workspace_id", "project_id", "principal_id"):
            foreign = scope.model_copy(update={key: "foreign_scope"})
            assert await final.list(foreign) == []
            with pytest.raises(StyleTuningError) as denied:
                await final.get(foreign, state["session_id"])
            assert denied.value.status == 404
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await admin.dispose()
