"""Museネイティブ接続の注入境界。永続化と実通信は呼出側が提供する。"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from .canvas_agent_tools import canvas_image_tool_schemas
from .llm import (
    MUSE_REMOTE_MODEL_ID,
    MUSE_REMOTE_PROVIDER_ID,
    MUSE_REMOTE_PUBLIC_MODEL_ID,
    MUSE_REMOTE_PUBLIC_PROVIDER_ID,
    CanvasAgentProviderOutput,
    OpenAICompatibleProvider,
    PromptCompiler,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderUnavailable,
)


class NativeClient(Protocol):
    """sendは境界通過が不明な場合にNativeSendUncertainを送出する。"""
    async def history(self, auth: Any, session_id: str, *, limit: int) -> list[Mapping[str, Any]]: ...
    async def send(self, auth: Any, session_id: str, text: str) -> None: ...
    async def start_session(self, auth: Any, *, title: str) -> str: ...


class NativeSendUncertain(Exception):
    """送信境界を通過した可能性がある場合の値を含まない通知。"""


class OperationStore(Protocol):
    """原子的claim。session単位で他の送信を排他し、job再実行時も状態を保持する。"""
    async def get_turn(self, operation_id: str) -> Mapping[str, Any] | None: ...
    async def claim_turn(self, operation_id: str, session_id: str, baseline: int, digest: str) -> bool: ...
    async def mark_turn_not_sent(self, operation_id: str, session_id: str, baseline: int, digest: str) -> None: ...
    async def get_tool(self, operation_id: str, call_id: str) -> Mapping[str, Any] | None: ...
    async def claim_tool(self, operation_id: str, call_id: str, digest: str) -> bool: ...
    async def finish_tool(self, operation_id: str, call_id: str, result: Mapping[str, Any]) -> None: ...


def _seq(event: Mapping[str, Any]) -> int:
    value = event.get("seq")
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ProviderUnavailable("Muse history sequence is invalid")


def _payload(event: Mapping[str, Any]) -> Mapping[str, Any]:
    value = event.get("payload")
    return value if isinstance(value, Mapping) else event


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _event_text(event: Mapping[str, Any]) -> str:
    payload = _payload(event)
    value = payload.get("display_text") or payload.get("content")
    if type(value) is not str or not value:
        raise ProviderUnavailable("Muse history text is invalid")
    try:
        if len(value.encode("utf-8")) > 128000:
            raise ProviderUnavailable("Muse history text is invalid")
    except UnicodeEncodeError as exc:
        raise ProviderUnavailable("Muse history text is invalid") from exc
    return value


def _is_reply(event: Mapping[str, Any]) -> bool:
    payload = _payload(event)
    ready = payload.get("display_text_ready", True)
    return (ready is True and
            all(value is None or value == "" for value in
                (event.get("reply_to_message_id"), payload.get("reply_to_message_id"))))


class MuseNativeProvider:
    """専用sessionとjob単位の永続storeを注入するCanvas provider。"""
    supports_canvas_tools = True
    native_muse = True
    capability = ProviderCapability(provider_id=MUSE_REMOTE_PROVIDER_ID, model_id=MUSE_REMOTE_MODEL_ID,
        public_provider_id=MUSE_REMOTE_PUBLIC_PROVIDER_ID, public_model_id=MUSE_REMOTE_PUBLIC_MODEL_ID,
        label="Muse", provider_label="Muse", provider_kind="remote_api", requires_credential=True,
        requires_external_egress=True, media=("image", "improve", "canvas"), local_only=False,
        supports_cancel=False, provenance={"connection": "native", "model": "server_owned"})

    def __init__(self, client: NativeClient, auth_supplier: Callable[[], Any], store: OperationStore | None = None,
                 *, session_id: str | None = None, scope: str | None = None, max_polls: int = 30, poll_seconds: float = 1.0):
        if ((session_id is not None and (type(session_id) is not str or not session_id.strip() or len(session_id) > 256))
                or (scope is not None and (type(scope) is not str or not scope.strip() or len(scope) > 256))
                or not callable(auth_supplier) or client is None
                or type(max_polls) is not int or not 1 <= max_polls <= 300
                or type(poll_seconds) not in (int, float) or not math.isfinite(poll_seconds)
                or not 0 <= poll_seconds <= 60):
            raise ValueError("invalid Muse native configuration")
        self.client, self.auth_supplier, self.store = client, auth_supplier, store
        self.session_id, self.scope = session_id, scope
        self.max_polls, self.poll_seconds = max_polls, poll_seconds

    def is_available(self) -> bool:
        return self.client is not None and callable(self.auth_supplier)

    def bind_for_job(self, session_factory: Any, job: Any) -> MuseNativeProvider:
        from .muse_native_store import NativeJobStore
        store = NativeJobStore(session_factory, job_id=job.job_id, workspace_id=job.workspace_id,
            project_id=job.project_id, principal_id=job.principal_id,
            lease_owner=job.lease_owner, fencing_token=job.fencing_token)
        return MuseNativeProvider(self.client, self.auth_supplier, store, scope=job.job_id,
                                  max_polls=self.max_polls, poll_seconds=self.poll_seconds)

    async def _ensure_session(self, auth: Any, recovery: Mapping[str, Any] | None = None) -> None:
        if recovery is not None:
            state = await self.store.get_session()
            session_id = recovery.get("session_id")
            if (type(session_id) is not str or not session_id.strip() or len(session_id) > 256
                    or state != {"state": "ready", "session_id": session_id}
                    or (self.session_id is not None and self.session_id != session_id)):
                raise ProviderUnavailable("Muse recovery session mismatch")
            self.session_id = session_id
            return
        if self.session_id is not None:
            return
        if self.store is None:
            raise ProviderUnavailable("Muse job binding is required")
        state = await self.store.get_session()
        if (state is None or state.get("state") == "not_created") and await self.store.claim_session():
            from .muse_native_client import NativeSessionNotCreated
            try:
                session_id = await self.client.start_session(auth, title="Generation Studio")
            except NativeSessionNotCreated:
                await self.store.mark_session_not_created()
                raise
            if type(session_id) is not str or not session_id.strip() or len(session_id) > 256:
                raise ProviderUnavailable("Muse session creation returned invalid identity")
            await self.store.finish_session(session_id)
            state = await self.store.get_session()
        if not state or state.get("state") != "ready" or type(state.get("session_id")) is not str:
            raise ProviderUnavailable("Muse session creation uncertain; recovery required")
        self.session_id = state["session_id"]

    async def _turn(self, operation_id: str, text: str, auth: Any, cancel: asyncio.Event | None,
                    *, recovery_initial: bool = False) -> str:
        record = await self.store.get_turn(operation_id)
        digest = _digest(text)
        if recovery_initial and (not isinstance(record, Mapping) or record.get("state") != "in_flight"
                or record.get("session_id") != self.session_id or record.get("digest") != digest
                or type(record.get("baseline")) is not int or record["baseline"] < 0):
            raise ProviderUnavailable("Muse recovery turn mismatch")
        if record is None or record.get("state") == "not_sent":
            if record is None:
                events = await self.client.history(auth, self.session_id, limit=1)
                baseline = max((_seq(e) for e in events), default=0)
            else:
                if record.get("session_id") != self.session_id or record.get("digest") != digest or type(record.get("baseline")) is not int:
                    raise ProviderUnavailable("Muse operation correlation mismatch")
                baseline = record["baseline"]
            claimed = await self.store.claim_turn(operation_id, self.session_id, baseline, digest)
            record = await self.store.get_turn(operation_id)
            if claimed:
                if not record or record.get("session_id") != self.session_id or record.get("baseline") != baseline or record.get("digest") != digest:
                    raise ProviderUnavailable("Muse operation persistence failed")
                if cancel and cancel.is_set():
                    raise asyncio.CancelledError
                from .muse_native_client import NativeSendNotSent
                try:
                    await self.client.send(auth, self.session_id, text)
                except NativeSendNotSent:
                    await self.store.mark_turn_not_sent(operation_id, self.session_id, baseline, digest)
                    raise
                except asyncio.CancelledError:
                    raise
                except NativeSendUncertain:
                    # 書込み済みか不明なので、以降は履歴だけを読む。
                    pass
        if not record or record.get("session_id") != self.session_id or record.get("digest") != digest or type(record.get("baseline")) is not int:
            raise ProviderUnavailable("Muse operation correlation mismatch")
        baseline = record["baseline"]
        for _ in range(self.max_polls):
            if cancel and cancel.is_set():
                raise asyncio.CancelledError
            events = await self.client.history(auth, self.session_id, limit=1000)
            users = [e for e in events if _seq(e) > baseline and e.get("event_name", e.get("type")) == "message.user" and _digest(_event_text(e)) == digest]
            if len(users) > 1:
                raise ProviderUnavailable("Muse history correlation is ambiguous")
            if users:
                user_seq = _seq(users[0])
                later_users = [e for e in events if _seq(e) > user_seq and e.get("event_name", e.get("type")) == "message.user"]
                replies = [e for e in events if _seq(e) > user_seq and e.get("event_name", e.get("type")) == "message.assistant" and _is_reply(e)]
                if replies:
                    reply = min(replies, key=_seq)
                    if later_users and min(map(_seq, later_users)) < _seq(reply):
                        raise ProviderUnavailable("Muse history correlation is ambiguous")
                    return _event_text(reply)
            if self.poll_seconds:
                await asyncio.sleep(self.poll_seconds)
        raise ProviderUnavailable("Muse operation pending; resume by polling")

    async def generate_with_canvas_tools(self, request: PromptRequest, assets: Any, cancel: asyncio.Event | None,
                                         tool_executor: Callable[..., Any], *, before_tool=None, after_tool=None) -> PromptOutput:
        return await self._bounded(request, assets, cancel, tool_executor, before_tool, after_tool)

    async def generate(self, request: PromptRequest, assets: Any, cancel: asyncio.Event | None = None) -> PromptOutput:
        return await self._bounded(request, assets, cancel, None, None, None)

    async def cancel(self, provider_generation_id: str) -> None:
        return None

    async def _bounded(self, request, assets, cancel, tool_executor, before_tool, after_tool):
        if cancel and cancel.is_set():
            raise asyncio.CancelledError
        task = asyncio.create_task(self._generate(request, assets, cancel, tool_executor, before_tool, after_tool))
        cancel_task = asyncio.create_task(cancel.wait()) if cancel is not None else None
        try:
            done, _ = await asyncio.wait(
                {task, cancel_task} if cancel_task else {task},
                timeout=request.timeout_ms / 1000,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_task and cancel_task in done and cancel.is_set():
                raise asyncio.CancelledError
            if task not in done:
                raise ProviderUnavailable("Muse request timed out; resume by polling", diagnostic_kind="transport_timeout")
            return await task
        finally:
            for pending in (task, cancel_task):
                if pending is not None and not pending.done():
                    pending.cancel()
            await asyncio.gather(*(t for t in (task, cancel_task) if t is not None), return_exceptions=True)

    async def _generate(self, request: PromptRequest, assets: Any, cancel: asyncio.Event | None,
                        tool_executor: Callable[..., Any], before_tool: Any, after_tool: Any) -> PromptOutput:
        if (type(request.idempotency_key) is not str or
                re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{7,255}", request.idempotency_key) is None):
            raise ValueError("invalid Muse operation identity")
        if request.provider_id != MUSE_REMOTE_PROVIDER_ID or request.model_id != MUSE_REMOTE_MODEL_ID or not request.external_egress_approved:
            raise ProviderUnavailable("Muse provider selection or egress approval is invalid")
        if self.store is None or self.scope is None:
            raise ProviderUnavailable("Muse job binding is required")
        recovery_getter = getattr(self.store, "get_recovery", None)
        recovery = await recovery_getter() if callable(recovery_getter) else None
        root = _digest(json.dumps([self.scope, request.idempotency_key], separators=(",", ":")))
        initial_op = f"c73-muse-native-{root}-0"
        if recovery is not None and (not isinstance(recovery, Mapping)
                or recovery.get("mode") != "history_only_initial_turn"
                or recovery.get("state") != "running"
                or recovery.get("initial_operation_id") != initial_op
                or type(recovery.get("request_id")) is not str or not recovery["request_id"]):
            raise ProviderUnavailable("Muse recovery marker mismatch")
        if tool_executor is None:
            if request.media not in {"image", "improve"} and not (request.media == "canvas" and request.purpose == "canvas_plan"):
                raise ProviderUnavailable("Muse request media is unsupported")
            compiled = PromptCompiler.compile(request, assets)
            messages = OpenAICompatibleProvider._messages(compiled, purpose=request.purpose)
            text = json.dumps({"messages": messages, "instruction": "Return only the specified JSON output.",
                               "output_schema": (CanvasAgentProviderOutput if request.media == "canvas" else PromptOutput).model_json_schema()}, ensure_ascii=False, separators=(",", ":"))
            auth = self.auth_supplier()
            if inspect.isawaitable(auth): auth = await auth
            await self._ensure_session(auth, recovery)
            raw = await self._turn(initial_op, text, auth, cancel, recovery_initial=recovery is not None)
            try:
                return OpenAICompatibleProvider._typed_output(request, {"choices": [{"finish_reason": "stop", "message": {"content": raw}}]})
            except (ValueError, TypeError) as exc:
                raise ProviderUnavailable("Muse returned invalid typed output") from exc
        if request.media != "canvas" or request.purpose != "canvas_plan" or not (request.canvas_tools_enabled or request.canvas_material_tools_enabled):
            raise ProviderUnavailable("Canvas tools are not enabled")
        tools = list(canvas_image_tool_schemas(request)) if request.canvas_tools_enabled else []
        if request.canvas_material_tools_enabled:
            from apps.api.material_authoring_tools import material_create_tool_schema
            tools.append(material_create_tool_schema())
        allowed = {tool["function"]["name"] for tool in tools}
        if not allowed:
            raise ProviderUnavailable("Canvas tools are unavailable")
        compiled = PromptCompiler.compile(request, assets)
        messages = OpenAICompatibleProvider._messages(compiled, purpose="canvas_plan", tools_enabled=request.canvas_tools_enabled, tool_source_types=tuple(s.source_type for s in request.canvas_tool_sources))
        text = json.dumps({"messages": messages, "tools": tools, "instruction": "Return JSON only: either {tool_calls:[{id,type:'function',function:{name,arguments}}]} (arguments is a JSON string), or the final Canvas output object.", "output_schema": CanvasAgentProviderOutput.model_json_schema()}, ensure_ascii=False, separators=(",", ":"))
        auth = self.auth_supplier()
        if inspect.isawaitable(auth):
            auth = await auth
        await self._ensure_session(auth, recovery)
        seen: set[str] = set()
        evidence: list[tuple[str, Mapping[str, Any]]] = []
        count = 0
        replayed_tool = False
        continuation_proof = []
        for index in range(3):
            op = f"c73-muse-native-{root}-{index}"
            if recovery is not None and index > 0:
                if (not continuation_proof or op != f"c73-muse-native-{root}-{index}"
                        or await self.store.get_session() != {"state": "ready", "session_id": self.session_id}):
                    raise ProviderUnavailable("Muse recovery continuation mismatch")
                for previous_op, cid, expected in continuation_proof:
                    if previous_op != f"c73-muse-native-{root}-{index - 1}" or await self.store.get_tool(previous_op, cid) != expected:
                        raise ProviderUnavailable("Muse recovery continuation mismatch")
            raw = await self._turn(op, text, auth, cancel, recovery_initial=recovery is not None and index == 0)
            try:
                body = json.loads(raw)
                if not isinstance(body, dict):
                    raise TypeError
                if "tool_calls" not in body:
                    envelope = {"choices": [{"finish_reason": "stop", "message": {"content": raw}}]}
                    output = OpenAICompatibleProvider._typed_output(request, envelope)
                    return OpenAICompatibleProvider._append_canvas_tool_evidence(output, evidence)
                if set(body) != {"tool_calls"}:
                    raise ValueError
                calls = OpenAICompatibleProvider._canvas_tool_calls({"choices": [{"finish_reason": "tool_calls", "message": body}]})
            except (TypeError, ValueError) as exc:
                raise ProviderUnavailable("Muse returned invalid Canvas output") from exc
            if index == 2 or count + len(calls) > 4:
                raise ProviderUnavailable("Canvas tool call limit reached")
            batch_ids = [call["id"] for call in calls]
            if len(set(batch_ids)) != len(batch_ids) or any(cid in seen for cid in batch_ids):
                raise ProviderUnavailable("invalid or duplicate Canvas tool call")
            for call in calls:
                if call["function"]["name"] not in allowed:
                    raise ProviderUnavailable("invalid or duplicate Canvas tool call")
                try:
                    arguments = json.loads(call["function"]["arguments"])
                except ValueError as exc:
                    raise ProviderUnavailable("invalid Canvas tool arguments") from exc
                if not isinstance(arguments, dict):
                    raise ProviderUnavailable("invalid Canvas tool arguments")
            results = []
            continuation_proof = []
            for call in calls:
                cid, fn = call["id"], call["function"]
                if cid in seen or fn["name"] not in allowed:
                    raise ProviderUnavailable("invalid or duplicate Canvas tool call")
                seen.add(cid)
                try:
                    args = json.loads(fn["arguments"])
                except ValueError as exc:
                    raise ProviderUnavailable("invalid Canvas tool arguments") from exc
                if not isinstance(args, dict):
                    raise ProviderUnavailable("invalid Canvas tool arguments")
                tool_digest = _digest(json.dumps(call, sort_keys=True, separators=(",", ":")))
                saved = await self.store.get_tool(op, cid)
                if saved is None and replayed_tool and not getattr(tool_executor, "supports_explicit_ordinal", False):
                    raise ProviderUnavailable("Canvas executor does not support durable ordinal")
                claimed = saved is None and await self.store.claim_tool(op, cid, tool_digest)
                if saved is None and not claimed:
                    saved = await self.store.get_tool(op, cid)
                retry_material = (saved is not None and saved.get("digest") == tool_digest
                                  and "result" not in saved and fn["name"] == "create_material"
                                  and getattr(tool_executor, "supports_explicit_ordinal", False))
                if claimed or retry_material:
                    if before_tool:
                        value = before_tool()
                        if inspect.isawaitable(value): await value
                    try:
                        if getattr(tool_executor, "supports_explicit_ordinal", False):
                            result = tool_executor(fn["name"], args, ordinal_override=count)
                        else:
                            result = tool_executor(fn["name"], args)
                        if inspect.isawaitable(result): result = await result
                    finally:
                        if after_tool:
                            value = after_tool()
                            if inspect.isawaitable(value): await value
                    if not isinstance(result, Mapping):
                        raise ProviderUnavailable("invalid Canvas tool result")
                    encoded = json.dumps(dict(result), ensure_ascii=False, allow_nan=False)
                    if len(encoded.encode("utf-8")) > 12000:
                        raise ProviderUnavailable("Canvas tool result too large")
                    await self.store.finish_tool(op, cid, dict(result))
                    saved = await self.store.get_tool(op, cid)
                elif saved is not None:
                    replayed_tool = True
                if not saved or saved.get("digest") != tool_digest or not isinstance(saved.get("result"), Mapping):
                    raise ProviderUnavailable("Canvas tool result uncertain")
                result = saved["result"]
                continuation_proof.append((op, cid, dict(saved)))
                evidence.append((fn["name"], result))
                visible = {"status": "ok", "label": result.get("label")} if fn["name"] == "create_material" else dict(result)
                results.append({"id": cid, "result": visible})
                count += 1
            text = json.dumps({"tool_results": results, "instruction": "Continue with JSON tool_calls or final Canvas output."}, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        raise ProviderUnavailable("Canvas tool loop exhausted")
