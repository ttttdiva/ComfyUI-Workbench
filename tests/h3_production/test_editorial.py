"""native editorial初期化のscope/CAS/応答消失契約。実runtimeへは送信しない。"""
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest

from generation_studio.comfy import ComfyAdapterError
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3_production import ProductionError, digest
from generation_studio.h3_production_editorial import ensure_scene_editorial, scene_editorial
from generation_studio.h3_production_store import InMemoryProductionStore
from generation_studio.h3_production_submission import SubmissionUncertain, author_scope, bound_operation


@pytest.fixture
async def editorial_setup():
    scope = ScopeContext(principal_id=opaque_id("prn"), session_id=opaque_id("ses"), workspace_id=opaque_id("wsp"),
                         project_id=opaque_id("prj"), role=MembershipRole.OWNER)
    snapshot = {"production_id": "h3p_editorial", "native_run_name": "studio_editorial_contract",
        "profile": {"adapter_revision": "context-loop/0.7"}, "scenes": [
            {"scene_id": "shot_scene1", "title": "Scene 1"}, {"scene_id": "shot_scene2", "title": "Scene 2"}]}
    request = {"purpose": "h3_production", "h3_production": snapshot}
    run = SimpleNamespace(request_json=deepcopy(request), principal_id=opaque_id("prn"), project_id=scope.project_id,
                          run_id="run_editorial", idempotency_key="run-editorial-1", prompt_id=None)
    store = InMemoryProductionStore()
    worker = SimpleNamespace(scope=scope, store=SimpleNamespace(_h3_production_store=store))
    author = author_scope(worker, run)
    await store.create(author, {"id": snapshot["production_id"], "revision": 1, "_create_digest": "created"})
    async with store.locked(author, snapshot["production_id"]) as tx:
        tx.reserve("operation-editorial", request, kind="command", request=deepcopy(request),
                   run_key=run.idempotency_key, run_id=run.run_id)

    class Adapter:
        def __init__(self):
            desired = scene_editorial(snapshot)
            self.editorial = {"format": "h3_chain_editorial_v1", **desired, "scene_order": [], "chapters": [], "revision": ""}
            self.posts, self.gets = [], []
            self.mode = "success"

        async def _request(self, method, path, **kwargs):
            if method == "GET":
                self.gets.append((path, kwargs))
                assert path == "/minimax_h3_context_loop/checkpoints"
                assert kwargs["params"] == {"run_name": snapshot["native_run_name"], "include_graph": "false"}
                return httpx.Response(200, json={"run_name": snapshot["native_run_name"], "editorial": self.editorial})
            assert method == "POST" and path == "/minimax_h3_context_loop/editorial"
            # mockのPOST入口で永続予約のcommitを確認する。
            async with store.locked(author, snapshot["production_id"]) as tx:
                prior = bound_operation(tx, run)["editorial_transport"]
                assert prior["checksum"] == digest(scene_editorial(snapshot)) and prior["result"] is None
            self.posts.append(deepcopy(kwargs["json"]))
            assert kwargs["json"]["base_revision"] == ""
            if self.mode == "lost_before_acceptance":
                raise OSError("模擬通信切断")
            self.editorial = {"format": "h3_chain_editorial_v1", **scene_editorial(snapshot),
                              "revision": "a" * 32, "updated_at": "2026-09-26T00:00:00Z"}
            if self.mode == "lost_after_acceptance":
                raise OSError("模擬応答消失")
            return httpx.Response(200, json={"ok": True, "editorial": self.editorial})

    worker.adapter = Adapter()
    return SimpleNamespace(worker=worker, run=run, snapshot=snapshot, store=store, scope=author)


async def operation(h):
    async with h.store.locked(h.scope, h.snapshot["production_id"]) as tx:
        return deepcopy(bound_operation(tx, h.run))


async def test_first_creation_reserves_before_post_and_reuses_existing(editorial_setup):
    h = editorial_setup
    result = await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert set(result) == {"revision", "checksum"}
    assert result["revision"] == "a" * 32
    assert result["checksum"] == digest(scene_editorial(h.snapshot))
    assert (await operation(h))["editorial_transport"]["result"] == result
    assert await ensure_scene_editorial(h.worker, h.run, h.snapshot) == result
    assert len(h.worker.adapter.posts) == 1
    assert len(h.worker.adapter.gets) == 2


async def test_existing_matching_native_editorial_only_reads(editorial_setup):
    h = editorial_setup
    h.worker.adapter.editorial = {"format": "h3_chain_editorial_v1", **scene_editorial(h.snapshot), "revision": "b" * 32}
    result = await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert result["revision"] == "b" * 32 and h.worker.adapter.posts == []
    assert (await operation(h))["editorial_transport"]["mode"] == "observed"


@pytest.mark.parametrize("change", ["chapters", "placements", "locked_scene_ids", "subtitles", "unknown"])
async def test_existing_editing_is_never_overwritten(editorial_setup, change):
    h = editorial_setup
    h.worker.adapter.editorial = {"format": "h3_chain_editorial_v1", **scene_editorial(h.snapshot), "revision": "b" * 32}
    if change == "chapters":
        h.worker.adapter.editorial["chapters"][1]["start_scene"] = 1
    elif change == "subtitles":
        h.worker.adapter.editorial["subtitles"]["mode"] = "burn"
    elif change == "unknown":
        h.worker.adapter.editorial["future_editing_control"] = True
    else:
        h.worker.adapter.editorial[change] = ["external-edit"]
    with pytest.raises(ProductionError):
        await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert not h.worker.adapter.posts
    assert "editorial_transport" not in await operation(h)


async def test_lost_response_recovers_by_get_without_another_post(editorial_setup):
    h = editorial_setup
    h.worker.adapter.mode = "lost_after_acceptance"
    result = await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert result["revision"] == "a" * 32
    assert len(h.worker.adapter.posts) == 1 and len(h.worker.adapter.gets) == 2
    assert await ensure_scene_editorial(h.worker, h.run, h.snapshot) == result
    assert len(h.worker.adapter.posts) == 1


async def test_unaccepted_uncertain_post_never_repeats(editorial_setup):
    h = editorial_setup
    h.worker.adapter.mode = "lost_before_acceptance"
    for _ in range(2):
        with pytest.raises(SubmissionUncertain):
            await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert len(h.worker.adapter.posts) == 1
    assert (await operation(h))["editorial_transport"]["result"] is None
    # 受付の遅延反映を模擬。次の呼出はGETだけで回復する。
    h.worker.adapter.editorial = {"format": "h3_chain_editorial_v1", **scene_editorial(h.snapshot), "revision": "c" * 32}
    assert (await ensure_scene_editorial(h.worker, h.run, h.snapshot))["revision"] == "c" * 32
    assert len(h.worker.adapter.posts) == 1


@pytest.mark.parametrize("transport", [True, False])
async def test_after_comfy_send_returns_receipt_without_external_reinterpretation(editorial_setup, transport):
    h = editorial_setup
    result = await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    if transport:
        async with h.store.locked(h.scope, h.snapshot["production_id"]) as tx:
            bound_operation(tx, h.run)["transport"] = {"prompt_id": None, "graph_hash": "d" * 64}
    else:
        h.run.prompt_id = "comfy-accepted"
    h.worker.adapter.editorial["chapters"] = []
    get_count = len(h.worker.adapter.gets)
    assert await ensure_scene_editorial(h.worker, h.run, h.snapshot) == result
    assert len(h.worker.adapter.gets) == get_count and len(h.worker.adapter.posts) == 1


async def test_sent_comfy_without_editorial_receipt_fails_closed(editorial_setup):
    h = editorial_setup
    h.run.prompt_id = "already-sent"
    with pytest.raises(ComfyAdapterError):
        await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert not h.worker.adapter.gets and not h.worker.adapter.posts


async def test_bound_run_intent_and_author_scope_are_required(editorial_setup):
    h = editorial_setup
    changed = {**h.snapshot, "native_run_name": "other_production"}
    with pytest.raises(ComfyAdapterError):
        await ensure_scene_editorial(h.worker, h.run, changed)
    h.run.request_json["untrusted_change"] = True
    with pytest.raises(ComfyAdapterError):
        await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    h.run.request_json.pop("untrusted_change")
    h.run.principal_id = opaque_id("prn")
    with pytest.raises(ProductionError, match="見つかりません"):
        await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert not h.worker.adapter.gets and not h.worker.adapter.posts


async def test_receipt_intent_cannot_be_rebound_to_another_editorial(editorial_setup):
    h = editorial_setup
    async with h.store.locked(h.scope, h.snapshot["production_id"]) as tx:
        bound_operation(tx, h.run)["editorial_transport"] = {"checksum": "0" * 64,
            "native_run_name": h.snapshot["native_run_name"], "mode": "sending", "result": None}
    with pytest.raises(ComfyAdapterError):
        await ensure_scene_editorial(h.worker, h.run, h.snapshot)
    assert not h.worker.adapter.gets and not h.worker.adapter.posts
