import asyncio
import hashlib
import json
import socket

import pytest

from generation_studio.llm import (MUSE_REMOTE_MODEL_ID, MUSE_REMOTE_PROVIDER_ID, PromptAssetLoader,
                                    PromptRequest, CanvasAgentToolSource, ProviderUnavailable)
from generation_studio.muse_native_provider import MuseNativeProvider, NativeSendUncertain
from generation_studio.muse_native_client import NativeSendNotSent


@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("network access is forbidden in synthetic tests")
    monkeypatch.setattr(asyncio, "open_connection", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


class Store:
    def __init__(self): self.turns, self.tools = {}, {}
    async def get_turn(self, op): return self.turns.get(op)
    async def claim_turn(self, op, session, baseline, digest):
        existing = self.turns.get(op)
        if existing is not None:
            if existing.get("state") != "not_sent": return False
            assert (existing["session_id"], existing["baseline"], existing["digest"]) == (session, baseline, digest)
            existing["state"] = "in_flight"
            return True
        self.turns[op] = dict(session_id=session, baseline=baseline, digest=digest, state="in_flight")
        return True
    async def mark_turn_not_sent(self, op, session, baseline, digest):
        assert self.turns[op] == dict(session_id=session, baseline=baseline, digest=digest, state="in_flight")
        self.turns[op]["state"] = "not_sent"
    async def get_tool(self, op, cid): return self.tools.get((op, cid))
    async def claim_tool(self, op, cid, digest):
        if (op, cid) in self.tools: return False
        self.tools[op, cid] = dict(digest=digest)
        return True
    async def finish_tool(self, op, cid, result): self.tools[op, cid]["result"] = result


class Client:
    def __init__(self, replies, uncertain=False):
        self.replies, self.events, self.sends, self.uncertain = list(replies), [], [], uncertain
    async def history(self, auth, session_id, *, limit):
        assert auth is AUTH and session_id == "synthetic-session"
        return self.events[-limit:]
    async def send(self, auth, session_id, text):
        assert auth is AUTH and session_id == "synthetic-session"
        self.sends.append(text)
        self.events.append(dict(seq=len(self.events)+1, event_name="message.user", payload=dict(display_text=text)))
        if self.replies:
            reply = self.replies.pop(0)
            self.events.append(dict(seq=len(self.events)+1, event_name="message.assistant", payload=dict(display_text=json.dumps(reply), display_text_ready=True)))
        if self.uncertain: raise NativeSendUncertain()


AUTH = object()
SOURCE = CanvasAgentToolSource(source_type="output_version", source_id="outv_synthetic_0001", checksum="a" * 64)
def request():
    return PromptRequest(media="canvas", purpose="canvas_plan", request="この画像のキャラクターと髪型を分析してください", provider_id=MUSE_REMOTE_PROVIDER_ID, model_id=MUSE_REMOTE_MODEL_ID, external_egress_approved=True, canvas_id="cvs_synthetic_0001", canvas_revision_id="cvr_synthetic_0001", canvas_revision_checksum="a"*64, canvas_plan_mode="reviewed", canvas_selected_node_ids=("cvn_synthetic_0001",), canvas_context={"revision_id": "cvr_synthetic_0001", "revision_checksum": "a"*64, "selected_node_ids": ["cvn_synthetic_0001"], "references": [], "model": {"selected": [], "recent_turns": []}}, canvas_tools_enabled=True, canvas_tool_sources=(SOURCE,), canvas_tagger_license_acknowledged=True, idempotency_key="synthetic-op-0001")


def call(cid="call_1", name="tag_reference_image", kind="function", args=None):
    return {"tool_calls": [{"id": cid, "type": kind, "function": {"name": name, "arguments": json.dumps(args if args is not None else {"source_ordinal": 1, "families": ["hair"]})}}]}


FINAL = {"summary": "Synthetic result", "updates": [{"instruction": "Synthetic update"}]}
def provider(client, store): return MuseNativeProvider(client, lambda: AUTH, store, session_id="synthetic-session", scope="synthetic-scope", max_polls=2, poll_seconds=0)
async def execute(name, args): return {"status": "ok", "tags": [{"tag": "hair", "confidence": 0.9}]}
async def run(p, executor=execute): return await p.generate_with_canvas_tools(request(), PromptAssetLoader().load("canvas", purpose="canvas_plan"), None, executor)


@pytest.mark.asyncio
async def test_tool_loop_and_replay():
    client, store = Client([call(), FINAL], uncertain=True), Store()
    p = provider(client, store)
    output = await run(p)
    assert len(client.sends) == 2
    assert 'hair' in client.sends[1] and 'hair (0.90)' in output.positive
    assert output.structured_content["kind"] == "canvas_agent_provider_output"
    async def forbidden(*args): raise AssertionError("must reuse tool result")
    again = await run(provider(client, store), forbidden)
    assert again == output and len(client.sends) == 2
    assert SOURCE.source_id not in client.sends[0]


@pytest.mark.asyncio
async def test_uncertain_send_never_resent():
    client, store = Client([], uncertain=True), Store()
    with pytest.raises(ProviderUnavailable, match="pending"): await run(provider(client, store))
    with pytest.raises(ProviderUnavailable, match="pending"): await run(provider(client, store))
    assert len(client.sends) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("response", [call(name="shell"), call(kind="other"), call(args=[]), {"tool_calls": [call()["tool_calls"][0]] * 2}])
async def test_reject_invalid_calls(response):
    client, store = Client([response], False), Store()
    with pytest.raises(ProviderUnavailable): await run(provider(client, store))
    assert len(client.sends) == 1


@pytest.mark.asyncio
async def test_bounded_turns():
    client, store = Client([call("a"), call("b"), call("c")]), Store()
    with pytest.raises(ProviderUnavailable, match="limit"): await run(provider(client, store))
    assert len(client.sends) == 3



@pytest.mark.asyncio
async def test_reject_invalid_final_and_preserve_session_binding():
    client, store = Client([{"summary": "ok", "updates": []}]), Store()
    with pytest.raises(ProviderUnavailable): await run(provider(client, store))
    assert len(client.sends) == 1
    turn = next(iter(store.turns.values()))
    turn["session_id"] = "other-session"
    with pytest.raises(ProviderUnavailable, match="correlation"): await run(provider(client, store))
    assert len(client.sends) == 1


@pytest.mark.asyncio
async def test_duplicate_batch_never_dispatches():
    response = {"tool_calls": [call()["tool_calls"][0]] * 2}
    async def forbidden(*args): raise AssertionError("duplicate must not dispatch")
    with pytest.raises(ProviderUnavailable): await run(provider(Client([response]), Store()), forbidden)


@pytest.mark.asyncio
async def test_context_and_guide_survive_without_debug_exposure(caplog):
    sentinel = "synthetic_registered_character_body"
    guide = "synthetic_guide_body"
    req = request()
    context = dict(req.canvas_context)
    context["model"] = {"selected": [{"label": sentinel}], "recent_turns": []}
    req = req.model_copy(update={"canvas_context": context})
    assets = PromptAssetLoader().load("canvas", purpose="canvas_plan").model_copy(update={"guide_content": guide})
    client = Client([FINAL])
    p = provider(client, Store())
    output = await p.generate_with_canvas_tools(req, assets, None, execute)
    assert sentinel in client.sends[0] and guide in client.sends[0]
    assert sentinel not in repr(p) and guide not in repr(p)
    assert sentinel not in caplog.text and guide not in caplog.text
    assert output.structured_content["summary"] == FINAL["summary"]


@pytest.mark.asyncio
async def test_typed_not_sent_can_resume_same_turn():
    class Invalid(Client):
        async def send(self, auth, session_id, text):
            if not hasattr(self, "failed"):
                self.failed = True
                raise NativeSendNotSent("synthetic preflight")
            await super().send(auth, session_id, text)
    client, store = Invalid([FINAL]), Store()
    with pytest.raises(NativeSendNotSent):
        await run(provider(client, store))
    record = next(iter(store.turns.values())).copy()
    assert record["state"] == "not_sent"
    assert (await run(provider(client, store))).structured_content["summary"] == FINAL["summary"]
    assert len(client.sends) == 1 and len(store.turns) == 1
    assert next(iter(store.turns.values()))["baseline"] == record["baseline"]


@pytest.mark.asyncio
async def test_untyped_value_error_remains_unknown():
    class Invalid(Client):
        async def send(self, auth, session_id, text): raise ValueError("synthetic input error")
    client, store = Invalid([]), Store()
    with pytest.raises(ValueError): await run(provider(client, store))
    with pytest.raises(ProviderUnavailable, match="pending"): await run(provider(client, store))


@pytest.mark.parametrize("kw", [
    {"session_id": 123}, {"session_id": "  "}, {"scope": True}, {"scope": ""},
    {"max_polls": True}, {"poll_seconds": True}, {"poll_seconds": float("nan")},
    {"poll_seconds": float("inf")}, {"poll_seconds": "1"},
])
def test_invalid_config(kw):
    config = {"session_id": "synthetic-session", "scope": "synthetic-scope"}
    config.update(kw)
    with pytest.raises(ValueError): MuseNativeProvider(Client([]), lambda: AUTH, Store(), **config)


@pytest.mark.asyncio
async def test_bad_idempotency_fails_before_client():
    req = request().model_copy(update={"idempotency_key": 10})
    client = Client([])
    with pytest.raises(ValueError, match="identity"):
        await provider(client, Store()).generate_with_canvas_tools(req, PromptAssetLoader().load("canvas", purpose="canvas_plan"), None, execute)
    assert not client.sends


@pytest.mark.asyncio
@pytest.mark.parametrize("cancelled", [False, True])
async def test_timeout_and_cancellation_do_not_resend(cancelled):
    class Hanging(Client):
        async def send(self, auth, session_id, text):
            self.sends.append(text)
            await asyncio.Event().wait()
    client, store = Hanging([]), Store()
    req = request().model_copy(update={"timeout_ms": 20})
    event = asyncio.Event()
    async def invoke():
        return await provider(client, store).generate_with_canvas_tools(req, PromptAssetLoader().load("canvas", purpose="canvas_plan"), event, execute)
    task = asyncio.create_task(invoke())
    if cancelled:
        while not client.sends: await asyncio.sleep(0)
        event.set()
        with pytest.raises(asyncio.CancelledError): await task
    else:
        with pytest.raises(ProviderUnavailable, match="timed out"): await task
    with pytest.raises(ProviderUnavailable, match="pending"): await run(provider(client, store))
    assert len(client.sends) == 1


@pytest.mark.asyncio
async def test_replayed_tool_cannot_shift_executor_ordinal():
    client, store = Client([call("a"), call("b"), FINAL]), Store()
    async def interrupted(name, args):
        if len(client.sends) == 2: raise RuntimeError("synthetic interruption")
        return await execute(name, args)
    with pytest.raises(RuntimeError): await run(provider(client, store), interrupted)
    with pytest.raises(ProviderUnavailable, match="uncertain"): await run(provider(client, store))
    assert len(client.sends) == 2

@pytest.mark.asyncio
async def test_same_process_executor_receives_original_typed_arguments():
    client, store = Client([call(), FINAL]), Store()
    seen = []
    async def scoped_executor(name, arguments):
        # The real job seam binds membership and request identity in this closure.
        assert name == "tag_reference_image"
        assert arguments == {"source_ordinal": 1, "families": ["hair"]}
        seen.append((name, arguments))
        return await execute(name, arguments)
    output = await run(provider(client, store), scoped_executor)
    assert len(seen) == 1 and output.structured_content["updates"][0]["instruction"] == "Synthetic update"


@pytest.mark.asyncio
async def test_new_tool_after_replay_does_not_shift_identity():
    class InterruptedStore(Store):
        def __init__(self): super().__init__(); self.interrupt = True
        async def get_tool(self, op, cid):
            if cid == "b" and self.interrupt:
                self.interrupt = False
                raise RuntimeError("synthetic interruption")
            return await super().get_tool(op, cid)
    client, store = Client([call("a"), call("b")]), InterruptedStore()
    with pytest.raises(RuntimeError): await run(provider(client, store))
    with pytest.raises(ProviderUnavailable, match="ordinal"): await run(provider(client, store))
    assert len(client.sends) == 2

@pytest.mark.asyncio
async def test_native_registry_and_normal_image_output():
    from generation_studio.llm import ProviderRegistry
    client = Client([{"positive": "synthetic output", "negative": "", "notes": [], "suggestions": []}])
    native = provider(client, Store())
    registry = ProviderRegistry(muse_remote=native)
    assert registry.resolve(MUSE_REMOTE_PROVIDER_ID, MUSE_REMOTE_MODEL_ID) is native
    assert "canvas" in registry.capability_for(MUSE_REMOTE_PROVIDER_ID, MUSE_REMOTE_MODEL_ID).media
    req = PromptRequest(media="image", purpose="image_prompt", request="synthetic", provider_id=MUSE_REMOTE_PROVIDER_ID,
                        model_id=MUSE_REMOTE_MODEL_ID, external_egress_approved=True, idempotency_key="synthetic-image-01")
    output = await native.generate(req, PromptAssetLoader().load("image", purpose="image_prompt"))
    assert output.positive == "synthetic output"


async def history_turn(events, text="synthetic request"):
    client, store = Client([]), Store()
    client.events = events
    store.turns["synthetic-turn"] = {"session_id": "synthetic-session", "baseline": 1,
        "digest": hashlib.sha256(text.encode()).hexdigest(), "state": "in_flight"}
    result = await provider(client, store)._turn("synthetic-turn", text, AUTH, None)
    assert client.sends == []
    return result


def history_event(seq, role, payload, **extra):
    return {"seq": seq, "event_name": "message." + role, "payload": payload, **extra}


@pytest.mark.asyncio
@pytest.mark.parametrize("user,reply", [
    ({"content": "synthetic request"}, {"content": "synthetic reply"}),
    ({"display_text": "synthetic request"}, {"display_text": "synthetic reply", "display_text_ready": True}),
    ({"display_text": "", "content": "synthetic request"}, {"display_text": "", "content": "synthetic reply"}),
])
async def test_history_cli_text_selection(user, reply):
    assert await history_turn([history_event(2, "user", user), history_event(3, "assistant", reply)]) == "synthetic reply"


@pytest.mark.asyncio
@pytest.mark.parametrize("ready", [False, None, 0, "yes", [], {}])
async def test_history_ready_false_or_invalid_is_excluded(ready):
    events = [history_event(2, "user", {"content": "synthetic request"}),
              history_event(3, "assistant", {"content": "synthetic reply", "display_text_ready": ready})]
    with pytest.raises(ProviderUnavailable, match="pending"):
        await history_turn(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("top,payload", [(None, "id"), ("id", None), ("id", "id")])
async def test_history_excludes_reply_id_in_either_location(top, payload):
    events = [history_event(2, "user", {"content": "synthetic request"}),
              history_event(3, "assistant", {"content": "synthetic reply", "reply_to_message_id": payload}, reply_to_message_id=top)]
    with pytest.raises(ProviderUnavailable, match="pending"):
        await history_turn(events)


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [None, "", 42, ["synthetic"], "a" * 128001, "\ud800"],
                         ids=["null", "empty", "number", "list", "oversize", "surrogate"])
@pytest.mark.parametrize("role", ["user", "assistant"])
async def test_history_invalid_text_fails_closed(value, role):
    user = {"content": value if role == "user" else "synthetic request"}
    reply = {"content": value if role == "assistant" else "synthetic reply"}
    with pytest.raises(ProviderUnavailable, match="invalid"):
        await history_turn([history_event(2, "user", user), history_event(3, "assistant", reply)])


@pytest.mark.asyncio
async def test_history_boundary_and_correlation():
    user = history_event(2, "user", {"content": "synthetic request"})
    reply = history_event(4, "assistant", {"content": "a" * 128000})
    assert len(await history_turn([history_event(1, "user", {"content": "synthetic request"}), user, reply])) == 128000
    with pytest.raises(ProviderUnavailable, match="ambiguous"):
        await history_turn([user, history_event(3, "user", {"content": "synthetic request"}), reply])
    with pytest.raises(ProviderUnavailable, match="ambiguous"):
        await history_turn([user, history_event(3, "user", {"content": "other"}), reply])
