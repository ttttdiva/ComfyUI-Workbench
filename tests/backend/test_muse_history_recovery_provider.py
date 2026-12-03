import asyncio
import json
from copy import deepcopy

import pytest

from generation_studio.llm import PromptAssetLoader, ProviderUnavailable
from generation_studio.muse_native_store import NativeJobStore
from tests.backend.test_muse_native_provider import AUTH, Client, FINAL, Store, call, provider, request, run


class RecoveryStore(Store):
    def __init__(self):
        super().__init__()
        self.recovery = None
        self.session = {"state": "ready", "session_id": "synthetic-session"}
    async def get_recovery(self): return deepcopy(self.recovery)
    async def get_session(self): return deepcopy(self.session)
    async def claim_session(self): raise AssertionError("session creation forbidden")


def activate(store):
    op = next(iter(store.turns))
    store.recovery = {"mode": "history_only_initial_turn", "request_id": "recovery1",
                      "initial_operation_id": op, "session_id": "synthetic-session", "state": "running"}
    return op


def add_reply(client, response):
    client.events.append({"seq": len(client.events) + 1, "event_name": "message.assistant",
                          "payload": {"display_text": json.dumps(response), "display_text_ready": True}})


@pytest.mark.asyncio
async def test_unknown_send_recovers_saved_response_without_initial_resend():
    client, store = Client([], uncertain=True), RecoveryStore()
    with pytest.raises(ProviderUnavailable, match="pending"):
        await run(provider(client, store))
    activate(store)
    add_reply(client, FINAL)
    assert (await run(provider(client, store))).structured_content["summary"] == FINAL["summary"]
    assert len(client.sends) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["missing", "not_sent", "digest", "session", "baseline", "marker", "ready"])
async def test_recovery_mismatches_fail_without_send(damage):
    client, store = Client([], uncertain=True), RecoveryStore()
    with pytest.raises(ProviderUnavailable): await run(provider(client, store))
    op = activate(store)
    if damage == "missing": del store.turns[op]
    elif damage == "not_sent": store.turns[op]["state"] = "not_sent"
    elif damage == "digest": store.turns[op]["digest"] = "wrong"
    elif damage == "session": store.turns[op]["session_id"] = "wrong"
    elif damage == "baseline": store.turns[op]["baseline"] = -1
    elif damage == "marker": store.recovery["initial_operation_id"] = "wrong"
    else: store.session = {"state": "creating"}
    with pytest.raises(ProviderUnavailable): await run(provider(client, store))
    assert len(client.sends) == 1


@pytest.mark.asyncio
async def test_recovery_material_continuation_and_replay():
    req = request().model_copy(update={"canvas_tools_enabled": False, "canvas_material_tools_enabled": True})
    assets = PromptAssetLoader().load("canvas", purpose="canvas_plan")
    client, store = Client([], uncertain=True), RecoveryStore()
    class Executor:
        supports_explicit_ordinal = True
        def __init__(self): self.ordinals = []
        async def __call__(self, name, args, *, ordinal_override):
            assert name == "create_material"
            self.ordinals.append(ordinal_override)
            return {"label": "synthetic material", "component_id": "vpc_synthetic1", "revision_id": "vpcr_synthetic1", "state": "draft"}
    executor = Executor()
    async def invoke(): return await provider(client, store).generate_with_canvas_tools(req, assets, None, executor)
    with pytest.raises(ProviderUnavailable, match="pending"): await invoke()
    activate(store)
    add_reply(client, call(name="create_material", args={"name": "synthetic"}))
    client.replies.append(FINAL)
    result = await invoke()
    assert result.structured_content["summary"] == FINAL["summary"]
    assert executor.ordinals == [0] and len(client.sends) == 2
    assert set(json.loads(client.sends[1])) == {"tool_results", "instruction"}
    await invoke()
    assert executor.ordinals == [0] and len(client.sends) == 2


@pytest.mark.asyncio
async def test_store_recovery_read_and_session_claim_fail_closed():
    state = {"recovery": {"mode": "history_only_initial_turn"}}
    store = object.__new__(NativeJobStore)
    async def apply(action):
        result, _ = action(state)
        return result
    store._apply = apply
    recovered = await store.get_recovery()
    recovered["mode"] = "changed"
    assert state["recovery"]["mode"] == "history_only_initial_turn"
    with pytest.raises(ProviderUnavailable): await store.claim_session()
    assert "session" not in state


@pytest.mark.asyncio
async def test_uncertain_exception_message_is_not_exposed(caplog):
    class SecretClient(Client):
        async def send(self, auth, session_id, text):
            self.sends.append(text)
            raise __import__("generation_studio.muse_native_provider", fromlist=["NativeSendUncertain"]).NativeSendUncertain("synthetic-secret-body-url")
    client = SecretClient([])
    with pytest.raises(ProviderUnavailable) as caught:
        await run(provider(client, RecoveryStore()))
    assert "synthetic-secret-body-url" not in str(caught.value)
    assert "synthetic-secret-body-url" not in caplog.text
