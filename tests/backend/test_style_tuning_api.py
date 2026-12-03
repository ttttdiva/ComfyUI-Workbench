"""本番API→既存Run→合成provider→CASの回帰。実NovelAI通信は行わない。"""

from __future__ import annotations

import asyncio
import io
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
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore
from PIL import Image

from apps.api.main import create_app
from apps.api.style_tuning_routes import BASE
from apps.worker.runner import StudioWorker, WorkerConfig


@pytest.fixture
async def tuning(tmp_path, monkeypatch):
    monkeypatch.delenv("GENERATION_STUDIO_DATABASE_URL", raising=False)
    monkeypatch.setenv("GENERATION_STUDIO_IMAGE_PROVIDER_ID", "novelai")
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-not-a-real-test-token")

    async def prohibited(*args, **kwargs):
        raise AssertionError("実NovelAIの呼出しは禁止")

    monkeypatch.setattr(NovelAIImageProvider, "generate", prohibited)
    scope = ScopeContext(
        principal_id="prn_tuningtest0001",
        session_id="ses_tuningtest0001",
        workspace_id="wsp_tuningtest0001",
        project_id="prj_tuningtest0001",
        role=MembershipRole.OWNER,
    )
    queue, storage = InMemoryRunQueue(), CasStorage(tmp_path / "cas")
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
            "title": "固定条件の画風比較",
            "catalog": {
                "schema": "nai-artist-catalog.v1",
                "candidates": [
                    {
                        "artist_id": f"artist{n}",
                        "tag": f"synthetic_artist_{n}",
                        "region": f"region{n % 3}",
                        "neighbors": [f"artist{(n + 1) % 6}"],
                    }
                    for n in range(6)
                ],
            },
            "image_request": {
                "image_model_selection_id": selection["image_model_selection_id"],
                "prompt": "a ceramic tea pot, simple background",
                "negative_prompt": "text",
                "seed": 7301007,
                "generation_settings": {"steps": 20},
            },
            "idempotency_key": "style-tuning-session-01",
        }
        yield SimpleNamespace(
            app=app,
            client=client,
            queue=queue,
            storage=storage,
            auth=auth,
            scope=scope,
            request=request,
            selection=selection,
        )


async def create(h):
    response = await h.client.post(BASE, json=h.request)
    assert response.status_code == 201, response.text
    return response.json()


async def action(h, state, name, key, **values):
    return await h.client.post(
        f"{BASE}/{state['session_id']}/{name}",
        json={
            "expected_revision": state["revision"],
            "idempotency_key": key,
            **values,
        },
    )


async def finish(h):
    seen = []
    first = next(iter(h.queue._runs.values()))

    class Provider:
        provider_id = "novelai"
        model_id = first.model_id
        api_model_id = first.request_json["novelai_api_model_id"]
        status = True

        async def generate(self, request):
            seen.append(request)
            output = io.BytesIO()
            color = (request.seed % 255, len(request.prompt) % 255, 100)
            Image.new("RGB", (1024, 1024), color).save(output, format="PNG")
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
        WorkerConfig("wrk_tuningtest0001"),
        image_provider=provider,
        image_provider_registry=ImageProviderRegistry([provider]),
        core_store=h.app.state.studio.core_store,
    )
    for _ in range(2):
        rid = await worker.run_once()
        assert rid is not None
        completed = await h.queue.get_run(h.scope, rid)
        assert completed.status.value == "succeeded", completed.quarantine_reason
        # fakeのCore/Run registryは別メモリ。本番PostgreSQLでは同じassets表を読む。
        for asset_id in completed.output_asset_ids:
            metadata = await h.queue.resolve_asset_metadata(h.scope, asset_id)
            h.app.state.studio.core_store.register_asset(metadata.model_dump(mode="json"))
    return seen


async def test_tuning_canonical_run_blind_rate_undo_and_history(tuning):
    h = tuning
    state = await create(h)
    sid = state["session_id"]
    assert not h.queue._runs
    assert state["current_pair"] is None
    assert state["model_label"] == h.selection["label"]
    assert (await h.client.get(BASE)).json()[0]["rated_count"] == 0
    assert (await h.client.get(BASE)).json()[0]["session_id"] == sid
    denied = await action(h, state, "next", "cost-denied-01")
    assert denied.status_code == 422
    assert not h.queue._runs
    generated = await action(h, state, "next", "tuning-first-pair", accept_metered_generation=True)
    assert generated.status_code == 202, generated.text
    state = generated.json()
    pair_id = state["current_pair"]["pair_id"]
    assert len(h.queue._runs) == 2
    assert state["current_pair"]["reveal"] is None
    assert "synthetic_artist" not in generated.text
    assert "run_id" not in generated.text
    for run in h.queue._runs.values():
        body = run.request_json
        assert (
            body["seed"]
            == body["generation_settings"]["seed"]
            == body["image_selection"]["settings"]["seed"]
            == 7301007
        )
        assert body["generation_settings"]["steps"] == 20
        assert body["negative_prompt"] == "text"
        assert body["prompt"].startswith(
            "a ceramic tea pot, simple background, 1.0::artist:synthetic_artist_"
        )
        assert body["provider_id"] == "novelai"
    premature = await action(
        h, state, "rate", "premature-rate-01", pair_id=pair_id, left=5, right=1
    )
    assert premature.status_code == 409
    assert (await action(h, state, "skip", "premature-skip-01", pair_id=pair_id)).status_code == 409
    next_click = await action(h, state, "next", "repeated-click-01", accept_metered_generation=True)
    assert next_click.status_code == 202
    assert len(h.queue._runs) == 2
    seen = await finish(h)
    assert len(seen) == 2 and seen[0].seed == seen[1].seed
    assert seen[0].negative_prompt == seen[1].negative_prompt
    state = (await h.client.get(f"{BASE}/{sid}")).json()
    assert state["current_pair"]["status"] == "ready"
    old_images = [state["current_pair"][side]["image_url"] for side in ("left", "right")]
    for url in old_images:
        assert (await h.client.get(url)).status_code == 200
    rated = await action(h, state, "rate", "rate-first-pair-01", pair_id=pair_id, left=5, right=2)
    assert rated.status_code == 200, rated.text
    state = rated.json()
    assert state["rated_count"] == 1
    assert state["can_undo"]
    assert state["current_pair"]["reveal"]["seed"] == "7301007"
    assert "artist:synthetic_artist" in state["champion"]["tags"]
    assert len((await h.client.get(f"{BASE}/{sid}/history")).json()) == 1
    undone = await action(h, state, "undo", "undo-first-pair-01")
    assert undone.status_code == 200
    state = undone.json()
    assert state["rated_count"] == 0 and state["champion"] is None
    assert state["current_pair"]["reveal"] is None
    assert [state["current_pair"][side]["image_url"] for side in ("left", "right")] == old_images
    assert len(h.queue._runs) == 2
    assert not (await h.client.get(f"{BASE}/{sid}/history")).json()


async def test_tuning_concurrency_idempotency_scope_and_viewer(tuning):
    h = tuning
    state = await create(h)
    sid = state["session_id"]
    one, two = await asyncio.gather(
        action(h, state, "next", "concurrent-pair-01", accept_metered_generation=True),
        action(h, state, "next", "concurrent-pair-02", accept_metered_generation=True),
    )
    assert sorted([one.status_code, two.status_code]) == [202, 409]
    assert len(h.queue._runs) == 2
    winner = "concurrent-pair-01" if one.status_code == 202 else "concurrent-pair-02"
    assert (
        await action(h, state, "next", winner, accept_metered_generation=True)
    ).status_code == 202
    assert (
        await action(h, state, "next", winner, accept_metered_generation=False)
    ).status_code == 409
    assert len(h.queue._runs) == 2
    for key in ("workspace_id", "project_id", "principal_id"):
        h.auth.scope = h.scope.model_copy(update={key: "prj_foreign000000"})
        assert (await h.client.get(BASE)).json() == []
        assert (await h.client.get(f"{BASE}/{sid}")).status_code == 404
        assert (await h.client.get(f"{BASE}/{sid}/history")).status_code == 404
    h.auth.scope = h.scope.model_copy(update={"role": MembershipRole.VIEWER})
    state = (await h.client.get(f"{BASE}/{sid}")).json()
    assert (
        await action(h, state, "next", "viewer-blocked-01", accept_metered_generation=True)
    ).status_code == 403
    assert (await h.client.post(BASE, json=h.request)).status_code == 403
    assert (
        await h.client.get(BASE, headers={"Authorization": "Bearer invalid"})
    ).status_code == 401


async def test_tuning_mix_ties_skip_phase_and_fixed_snapshot(tuning):
    h = tuning
    state = await create(h)
    state = (
        await action(h, state, "next", "mixed-pair-first", accept_metered_generation=True)
    ).json()
    await finish(h)
    state = (
        await action(
            h,
            state,
            "rate",
            "mixed-rate-first",
            pair_id=state["current_pair"]["pair_id"],
            left=4,
            right=3,
        )
    ).json()
    state = (await action(h, state, "phase", "switch-mix-phase", phase="mix")).json()
    response = await action(h, state, "next", "mixed-pair-second", accept_metered_generation=True)
    assert response.status_code == 202, response.text
    state = response.json()
    assert state["current_pair"]["phase"] == "mix"
    assert len(h.queue._runs) == 4
    await finish(h)
    response = await action(
        h,
        state,
        "rate",
        "mixed-rate-second",
        pair_id=state["current_pair"]["pair_id"],
        left=4,
        right=4,
    )
    assert response.status_code == 200, response.text
    state = response.json()
    assert state["champion"]["tags"].count("artist:") >= 2
    state = (
        await action(h, state, "next", "mixed-pair-third", accept_metered_generation=True)
    ).json()
    await finish(h)
    state = (
        await action(h, state, "skip", "mixed-skip-third", pair_id=state["current_pair"]["pair_id"])
    ).json()
    assert state["rated_count"] == 2 and state["current_pair"]["status"] == "skipped"
    assert len(h.queue._runs) == 6


@pytest.mark.parametrize("field,value", [("left", 0), ("left", 6), ("left", True), ("right", "5")])
async def test_tuning_rejects_invalid_stars(tuning, field, value):
    h = tuning
    state = await create(h)
    values = {"pair_id": "stpair_" + "a" * 40, "left": 5, "right": 5, field: value}
    assert (await action(h, state, "rate", "invalid-stars-01", **values)).status_code == 422
    assert not h.queue._runs


async def test_tuning_create_consent_and_non_novelai_fail_closed(tuning):
    h = tuning
    request = dict(h.request)
    request["image_request"] = dict(request["image_request"], accept_metered_generation=True)
    assert (await h.client.post(BASE, json=request)).status_code == 422
    request["image_request"]["accept_metered_generation"] = False
    request["image_request"]["image_model_selection_id"] = "ims_unknownmodel0000"
    assert (await h.client.post(BASE, json=request)).status_code in (404, 422, 503)
    assert not h.queue._runs
    assert (await h.client.get("/api/v1/style-tuning/catalog")).json()["catalog"] is None


async def test_tuning_openapi_and_unconfigured_store(tuning):
    assert BASE in tuning.app.openapi()["paths"]
    assert BASE + "/{session_id}/next" in tuning.app.openapi()["paths"]
    from apps.api.main import StoreUnavailable

    app = create_app(
        queue=InMemoryRunQueue(),
        scope=tuning.scope,
        auth_resolver=tuning.auth,
        variation_program_store=StoreUnavailable(),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        assert (await client.get(BASE)).status_code == 503


async def test_tuning_ambiguous_enqueue_is_recovered_without_duplicate(tuning, monkeypatch):
    h = tuning
    state = await create(h)
    original = h.queue.create_run
    calls = 0

    async def lost_response(*args, **kwargs):
        nonlocal calls
        calls += 1
        result = await original(*args, **kwargs)
        if calls == 2:
            raise RuntimeError("pst-not-a-real-test-token must never escape")
        return result

    monkeypatch.setattr(h.queue, "create_run", lost_response)
    response = await action(h, state, "next", "ambiguous-next-01", accept_metered_generation=True)
    assert response.status_code == 503
    assert "pst-not-a-real-test-token" not in response.text
    assert response.json()["error"]["code"] == "tuning_submit_incomplete"
    assert response.json()["error"]["retryable"] is False
    assert len(h.queue._runs) == 2
    refreshed = (await h.client.get(f"{BASE}/{state['session_id']}")).json()
    assert refreshed["current_pair"]["status"] == "generating"
    assert not refreshed["current_pair"]["can_resume"]
    assert calls == 2
    replay = await action(h, state, "next", "ambiguous-next-01", accept_metered_generation=True)
    assert replay.status_code == 202
    assert calls == 2 and len(h.queue._runs) == 2
    await finish(h)
    refreshed = (await h.client.get(f"{BASE}/{state['session_id']}")).json()
    rated = await action(
        h,
        refreshed,
        "rate",
        "ambiguous-rate-01",
        pair_id=refreshed["current_pair"]["pair_id"],
        left=5,
        right=4,
    )
    assert rated.status_code == 200


async def test_tuning_partial_enqueue_resumes_only_missing_run(tuning, monkeypatch):
    h = tuning
    state = await create(h)
    original = h.queue.create_run
    calls = 0

    async def interrupted(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("synthetic dispatch stopped before persistence")
        return await original(*args, **kwargs)

    monkeypatch.setattr(h.queue, "create_run", interrupted)
    response = await action(h, state, "next", "partial-next-01", accept_metered_generation=True)
    assert response.status_code == 503
    assert len(h.queue._runs) == 1
    state = (await h.client.get(f"{BASE}/{state['session_id']}")).json()
    assert state["current_pair"]["can_resume"]
    unchanged = await action(h, state, "next", "partial-no-auto-01", accept_metered_generation=True)
    assert unchanged.status_code == 202 and len(h.queue._runs) == 1
    state = unchanged.json()
    denied = await action(h, state, "next", "partial-no-consent", action="resume")
    assert denied.status_code == 422 and len(h.queue._runs) == 1
    resumed = await action(
        h, state, "next", "partial-resume-01", action="resume", accept_metered_generation=True
    )
    assert resumed.status_code == 202, resumed.text
    assert len(h.queue._runs) == 2 and calls == 3
    assert not resumed.json()["current_pair"]["can_resume"]


async def test_tuning_cancelled_run_never_automatically_retries(tuning):
    h = tuning
    state = await create(h)
    state = (
        await action(h, state, "next", "failed-next-01", accept_metered_generation=True)
    ).json()
    rid = next(iter(h.queue._runs))
    await h.queue.cancel(h.scope, rid)
    refreshed = (await h.client.get(f"{BASE}/{state['session_id']}")).json()
    assert refreshed["current_pair"]["status"] == "failed"
    assert not refreshed["current_pair"]["can_resume"]
    repeated = await action(h, state, "next", "failed-next-02", accept_metered_generation=True)
    assert repeated.status_code == 202
    assert len(h.queue._runs) == 2


async def test_tuning_provider_failure_is_terminal_and_no_second_http_attempt(tuning):
    h = tuning
    state = await create(h)
    state = (
        await action(h, state, "next", "provider-failure-next", accept_metered_generation=True)
    ).json()
    first = next(iter(h.queue._runs.values()))
    calls = []

    class Provider:
        provider_id = "novelai"
        model_id = first.model_id
        api_model_id = first.request_json["novelai_api_model_id"]
        status = True

        async def generate(self, request):
            calls.append(request.run_id)
            raise ImageGenerationProviderError("synthetic provider rejected")

        async def cancel(self, generation_id):
            return None

    provider = Provider()
    worker = StudioWorker(
        h.queue,
        FakeComfyAdapter(),
        h.storage,
        h.scope.model_copy(update={"role": MembershipRole.WORKER}),
        WorkerConfig("wrk_tuningfailed0001"),
        image_provider=provider,
        image_provider_registry=ImageProviderRegistry([provider]),
        core_store=h.app.state.studio.core_store,
    )
    await worker.run_once()
    await worker.run_once()
    assert await worker.run_once() is None
    assert len(calls) == len(set(calls)) == 2
    assert all(run.status.value == "failed" for run in h.queue._runs.values())
    state = (await h.client.get(f"{BASE}/{state['session_id']}")).json()
    assert state["current_pair"]["status"] == "failed"
    assert not state["current_pair"]["can_resume"]
    state = (
        await action(h, state, "next", "provider-failure-repeat", accept_metered_generation=True)
    ).json()
    assert await worker.run_once() is None and len(calls) == 2
    state = (
        await action(
            h, state, "skip", "provider-failure-skip", pair_id=state["current_pair"]["pair_id"]
        )
    ).json()
    assert state["current_pair"]["status"] == "skipped"
    assert len(h.queue._runs) == 2


async def test_tuning_rejects_creation_ownership_pins_before_enqueue(tuning):
    h = tuning
    for extra in (
        {
            "assistant_artifact_id": "art_tuning00000001",
            "assistant_revision_id": "rev_tuning00000001",
            "assistant_revision_checksum": "a" * 64,
        },
        {
            "creation_artifact_pin": {
                "artifact_id": "art_tuning00000001",
                "revision_id": "rev_tuning00000001",
                "revision_checksum": "a" * 64,
                "media": "image",
            }
        },
    ):
        payload = {**h.request, "image_request": {**h.request["image_request"], **extra}}
        assert (await h.client.post(BASE, json=payload)).status_code == 422
    assert not h.queue._runs
