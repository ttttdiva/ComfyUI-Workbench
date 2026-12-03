"""OpenAI Responses API adapter for Prompt Assistant.

Only this module owns the OpenAI endpoint and API-key boundary.  The catalog
and request model remain provider-neutral; credentials are resolved by the
worker at call time and never enter a PromptRequest, capability, or error.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import re
import time
from typing import Any, Awaitable, Callable, Mapping

import httpx

from .llm import (
    OPENAI_MODEL_IDS,
    OPENAI_PROVIDER_ID,
    OPENAI_PUBLIC_MODEL_IDS,
    OPENAI_PUBLIC_PROVIDER_ID,
    CanvasAgentProviderOutput,
    MaterialTitleOutput,
    OpenAICompatibleProvider,
    PromptCompiler,
    PromptAssetBundle,
    PromptCompilation,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderRefused,
    ProviderUnavailable,
)

OPENAI_RESPONSES_BASE_URL = "https://api.openai.com/v1"
OPENAI_RESPONSES_ENDPOINT = f"{OPENAI_RESPONSES_BASE_URL}/responses"


class _ResponseTooLarge(Exception):
    """Internal sentinel used before a response is materialized in memory."""


def _model_label(model_id: str) -> str:
    return {
        "gpt-5.6-sol": "GPT-5.6 Sol",
        "gpt-5.6-terra": "GPT-5.6 Terra",
        "gpt-5.6-luna": "GPT-5.6 Luna",
    }.get(model_id, model_id)


class OpenAIResponsesProvider(OpenAICompatibleProvider):
    """Bounded, strict-JSON provider using ``POST /v1/responses``."""

    supports_canvas_tools = True

    def __init__(
        self,
        *,
        api_key_resolver: Callable[[], str | None | Awaitable[str | None]] | None = None,
        timeout_seconds: float = 120.0,
        max_input_chars: int = 16_000,
        max_output_bytes: int = 256_000,
        transport: Any | None = None,
        models: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        selected = tuple(models or OPENAI_MODEL_IDS)
        if not selected or any(model not in OPENAI_MODEL_IDS for model in selected):
            raise ValueError("OpenAI model catalog is server-owned")
        self._api_key_resolver = api_key_resolver
        self._model_capabilities = {
            model_id: ProviderCapability(
                provider_id=OPENAI_PROVIDER_ID,
                model_id=model_id,
                label=_model_label(model_id),
                provider_label="OpenAI API",
                public_provider_id=OPENAI_PUBLIC_PROVIDER_ID,
                public_model_id=OPENAI_PUBLIC_MODEL_IDS[model_id],
                provider_kind="remote_api",
                requires_credential=True,
                requires_external_egress=True,
                managed_runtime=False,
                supports_cost_budget=False,
                status="needs_api_key",
                default=model_id == "gpt-5.6-sol",
                reasoning_effort=("none", "low", "medium", "high", "xhigh", "max"),
                default_reasoning_effort="medium",
                media=("image", "improve", "canvas"),
                local_only=False,
                supports_cancel=True,
                supports_structured_output=True,
                supports_image_input=True,
                max_input_chars=max_input_chars,
                provenance={"endpoint": "openai", "transport": "responses", "catalog": "server"},
            )
            for model_id in selected
        }
        super().__init__(
            capability=self._model_capabilities[selected[0]],
            endpoint=OPENAI_RESPONSES_ENDPOINT,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            transport=transport,
            allow_json_recovery=False,
        )

    @property
    def capabilities(self) -> tuple[ProviderCapability, ...]:
        return tuple(self._model_capabilities.values())

    def capability_for(self, model_id: str) -> ProviderCapability:
        try:
            return self._model_capabilities[model_id]
        except KeyError:
            raise ProviderUnavailable("provider/model is not in the server-owned catalog") from None

    @classmethod
    def _payload(cls, request: PromptRequest, compiled: PromptCompilation) -> dict[str, Any]:
        canvas = request.purpose == "canvas_plan"
        output_schema = (
            CanvasAgentProviderOutput.model_json_schema()
            if canvas
            else MaterialTitleOutput.model_json_schema()
            if request.purpose == "material_title"
            else PromptOutput.model_json_schema()
        )
        # ``structured_content`` is an internal H3/manga envelope and is not
        # part of the user-visible PromptOutput Responses contract.
        properties = output_schema.get("properties")
        if isinstance(properties, dict):
            properties.pop("structured_content", None)
            properties.pop("material_receipts", None)
            if not request.material_bindings and request.purpose != "material_title":
                properties.pop("reference_plan", None)
        required = output_schema.get("required")
        if isinstance(required, list):
            removed = {"structured_content", "material_receipts"}
            if not request.material_bindings and request.purpose != "material_title":
                removed.add("reference_plan")
            output_schema["required"] = [item for item in required if item not in removed]
        schema = cls._strict_schema(output_schema, require_prompt_fields=not canvas)
        messages = cls._messages(
            compiled,
            purpose=request.purpose or compiled.purpose,
            tools_enabled=request.canvas_tools_enabled,
            tool_source_types=tuple(source.source_type for source in request.canvas_tool_sources),
        )
        responses_input: list[dict[str, Any]] = []
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            role = str(message.get("role", "user"))
            content = message.get("content", "")
            # Responses API: assistant turns (few-shot examples) carry
            # ``output_text`` parts; only user/system turns use ``input_text``.
            text_type = "output_text" if role == "assistant" else "input_text"
            if isinstance(content, str):
                response_content: list[dict[str, Any]] = [{"type": text_type, "text": content}]
            elif isinstance(content, list):
                response_content = []
                for part in content:
                    if not isinstance(part, Mapping):
                        continue
                    part_type = str(part.get("type", ""))
                    if part_type == "text" and isinstance(part.get("text"), str):
                        response_content.append({"type": text_type, "text": part["text"]})
                    elif part_type == "image_url":
                        image_url = part.get("image_url")
                        if isinstance(image_url, Mapping) and isinstance(image_url.get("url"), str):
                            response_content.append({"type": "input_image", "image_url": image_url["url"]})
                if not response_content:
                    response_content = [{"type": text_type, "text": ""}]
            else:
                response_content = [{"type": text_type, "text": str(content)}]
            responses_input.append({"role": role, "content": response_content})
        return {
            "model": request.model_id,
            "input": responses_input,
            "reasoning": {"effort": request.reasoning_effort or "medium"},
            "text": {
                "format": {
                    "type": "json_schema",
                    "name": (
                        "studio_canvas_agent_output"
                        if canvas
                        else "studio_material_title_output"
                        if request.purpose == "material_title"
                        else "studio_prompt_output"
                    ),
                    "strict": True,
                    "schema": schema,
                }
            },
            "store": False,
        }

    @staticmethod
    def _messages_from_payload(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        # The Responses API calls the conversation ``input``.  Reusing the
        # shared transport seam still gives tests a normalized message list.
        messages = payload.get("input", [])
        return [dict(item) for item in messages if isinstance(item, Mapping)]

    async def _transport_request(
        self,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        *,
        timeout: float,
        cancel: Any,
    ) -> tuple[int, bool, bytes, Any]:
        # Injected transports remain the deterministic unit-test seam.  The
        # production path uses a request-scoped client with both redirect
        # following and environment proxy inheritance disabled.
        if self.transport is not None:
            return await super()._transport_request(payload, headers, timeout=timeout, cancel=cancel)

        async def read_response() -> tuple[int, bool, bytes, Any]:
            """Read the Responses body with a hard pre-materialization bound."""

            async with httpx.AsyncClient(
                timeout=timeout,
                follow_redirects=False,
                trust_env=False,
            ) as client:
                async with client.stream(
                    "POST",
                    self.endpoint,
                    json=dict(payload),
                    headers=dict(headers),
                ) as response:
                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in response.aiter_bytes():
                        data = bytes(chunk)
                        total += len(data)
                        if total > self.max_output_bytes:
                            raise _ResponseTooLarge
                        chunks.append(data)
                    raw = b"".join(chunks)
                    try:
                        body = json.loads(raw.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError):
                        body = None
                    return response.status_code, response.is_redirect, raw, body

        try:
            return await self._await_cancel(read_response(), cancel, timeout)
        except asyncio.CancelledError:
            raise
        except _ResponseTooLarge:
            raise ProviderUnavailable("provider response exceeded the configured size limit") from None
        except asyncio.TimeoutError:
            raise ProviderUnavailable("provider request timed out", diagnostic_kind="transport_timeout") from None
        except httpx.TimeoutException:
            raise ProviderUnavailable("provider request timed out", diagnostic_kind="transport_timeout") from None
        except ProviderUnavailable:
            raise
        except httpx.HTTPError:
            raise ProviderUnavailable("provider is unavailable", diagnostic_kind="transport_unavailable") from None

    @classmethod
    def _extract_candidate(cls, body: Any, *, allow_json_recovery: bool = False) -> Mapping[str, Any]:
        if isinstance(body, Mapping):
            output_text = body.get("output_text")
            if isinstance(output_text, str):
                try:
                    candidate = json.loads(output_text)
                except (TypeError, ValueError, json.JSONDecodeError):
                    candidate = None
                if isinstance(candidate, Mapping):
                    return candidate
            output = body.get("output")
            if isinstance(output, list):
                for item in output:
                    if not isinstance(item, Mapping):
                        continue
                    content = item.get("content")
                    if isinstance(content, list):
                        for part in content:
                            if not isinstance(part, Mapping):
                                continue
                            text = part.get("text")
                            if not isinstance(text, str):
                                continue
                            try:
                                candidate = json.loads(text)
                            except (TypeError, ValueError, json.JSONDecodeError):
                                continue
                            if isinstance(candidate, Mapping):
                                return candidate
        # Keep the shared extraction behavior for test doubles that return an
        # already-normalized response envelope.
        return OpenAICompatibleProvider._extract_candidate(body, allow_json_recovery=allow_json_recovery)

    @staticmethod
    def _typed_output(request: PromptRequest, body: Any, *, allow_json_recovery: bool = False) -> PromptOutput:
        if isinstance(body, Mapping):
            from .llm_refusal import diagnostic_kind_for_body

            refusal_kind = diagnostic_kind_for_body(body)
            if refusal_kind in {"structured_refusal", "content_filter", "text_refusal"}:
                raise ProviderRefused("provider refused the request", diagnostic_kind=refusal_kind)
            status = body.get("status")
            # A Responses object may contain usable-looking output while the
            # request is still incomplete, failed, cancelled, or awaiting an
            # action.  Only an explicit completed status is promotable to a
            # typed assistant result; status-less test doubles remain valid.
            if isinstance(status, str) and status.lower() != "completed":
                raise ValueError("provider response did not complete")
            output = body.get("output")
            if isinstance(output, list):
                for item in output:
                    if not isinstance(item, Mapping):
                        continue
                    content = item.get("content")
                    if not isinstance(content, list):
                        continue
                    for part in content:
                        if not isinstance(part, Mapping):
                            continue
                        if str(part.get("type", "")).lower() == "refusal" or part.get("refusal") is not None:
                            raise ProviderRefused("provider refused the request", diagnostic_kind="structured_refusal")
        candidate = OpenAIResponsesProvider._extract_candidate(body, allow_json_recovery=allow_json_recovery)
        return OpenAICompatibleProvider._typed_output(request, candidate, allow_json_recovery=False)

    async def generate_with_canvas_tools(
        self,
        request: PromptRequest,
        assets: PromptAssetBundle,
        cancel: asyncio.Event | None,
        tool_executor: Callable[[str, Mapping[str, Any]], Any],
    ) -> PromptOutput:
        """Run bounded Responses function-call continuation for Canvas tools."""

        if request.media != "canvas" or request.purpose != "canvas_plan" or not (request.canvas_tools_enabled or request.canvas_material_tools_enabled):
            raise ProviderUnavailable("Canvas image tools are not enabled for this request")
        capability = self.capability_for(request.model_id)
        from .llm import _validate_request_cloud_policy

        _validate_request_cloud_policy(request, capability)
        if not capability.enabled or request.media not in capability.media:
            raise ProviderUnavailable("provider/model is not enabled for Canvas image tools")
        if len(request.request) > self.max_input_chars:
            raise ProviderUnavailable("provider request is too large")
        if cancel and cancel.is_set():
            raise asyncio.CancelledError

        from .canvas_agent_tools import canvas_image_tool_schemas

        schemas = list(canvas_image_tool_schemas(request)) if request.canvas_tools_enabled else []
        if request.canvas_material_tools_enabled:
            from apps.api.material_authoring_tools import material_create_tool_schema
            schemas.append(material_create_tool_schema())
        if not schemas:
            raise ProviderUnavailable("Canvas image tool schemas are unavailable")
        tools = []
        for item in schemas:
            function = item.get("function") if isinstance(item, Mapping) else None
            if not isinstance(function, Mapping):
                raise ProviderUnavailable("Canvas image tool schema is invalid")
            response_function = dict(function)
            response_function.pop("strict", None)
            tools.append({"type": "function", **response_function, "strict": True})

        compiled = PromptCompiler.compile(request, assets)
        await self._preflight(request, compiled)
        payload = self._payload(request, compiled)
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
        input_items = list(payload.get("input", ()))
        if not input_items:
            raise ProviderUnavailable("Canvas image tool context is unavailable")
        payload["input"] = input_items
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        auth_headers = self._auth_headers()
        if inspect.isawaitable(auth_headers):
            auth_headers = await auth_headers
        headers.update(auth_headers)
        deadline = time.monotonic() + min(self.timeout_seconds, request.timeout_ms / 1000)
        evidence: list[tuple[str, Mapping[str, Any]]] = []
        call_ids: set[str] = set()
        total_calls = 0
        try:
            for turn_index in range(3):
                if cancel and cancel.is_set():
                    raise asyncio.CancelledError
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ProviderUnavailable("provider request timed out", diagnostic_kind="transport_timeout")
                status, redirected, raw, body = await self._transport_request(
                    payload,
                    headers,
                    timeout=remaining,
                    cancel=cancel,
                )
                if redirected or status in {301, 302, 303, 307, 308}:
                    raise ProviderUnavailable("provider redirects are forbidden", diagnostic_kind="http_error", http_status=status)
                if status >= 400:
                    from .llm_refusal import diagnostic_kind_for_http_error

                    kind = diagnostic_kind_for_http_error(body, status)
                    if kind == "content_filter":
                        raise ProviderRefused("provider refused the request", diagnostic_kind=kind, http_status=status)
                    raise ProviderUnavailable("provider rejected the request", diagnostic_kind="http_error", http_status=status)
                if len(raw) > self.max_output_bytes or not isinstance(body, Mapping):
                    raise ProviderUnavailable("provider response exceeded the configured size limit")
                response_status = body.get("status")
                if isinstance(response_status, str) and response_status.lower() != "completed":
                    raise ProviderUnavailable("provider response did not complete", diagnostic_kind="typed_validation")
                calls = self._response_tool_calls(body)
                if not calls:
                    output = self._typed_output(request, body, allow_json_recovery=False)
                    return OpenAICompatibleProvider._append_canvas_tool_evidence(output, evidence)
                if turn_index >= 2 or total_calls + len(calls) > 4:
                    raise ProviderUnavailable("Canvas image tool continuation limit reached")
                response_items = body.get("output")
                if not isinstance(response_items, list) or not response_items:
                    raise ProviderUnavailable("provider returned invalid Canvas tool output")
                # Preserve reasoning and function-call items so Responses can
                # match each result to its original call_id on continuation.
                input_items.extend(item for item in response_items if isinstance(item, Mapping))
                for call_id, name, arguments_text in calls:
                    if name not in {tool["name"] for tool in tools}:
                        raise ProviderUnavailable("Canvas tool is not enabled for this request")
                    if cancel and cancel.is_set():
                        raise asyncio.CancelledError
                    if call_id in call_ids:
                        raise ProviderUnavailable("provider returned a duplicate Canvas tool call")
                    call_ids.add(call_id)
                    try:
                        arguments = json.loads(arguments_text)
                    except (TypeError, ValueError, json.JSONDecodeError) as exc:
                        raise ProviderUnavailable("provider returned invalid Canvas tool arguments") from exc
                    if not isinstance(arguments, Mapping):
                        raise ProviderUnavailable("provider returned invalid Canvas tool arguments")
                    result = tool_executor(name, arguments)
                    if inspect.isawaitable(result):
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise ProviderUnavailable("provider request timed out", diagnostic_kind="transport_timeout")
                        result = await OpenAICompatibleProvider._await_cancel(result, cancel, remaining)
                    if cancel and cancel.is_set():
                        raise asyncio.CancelledError
                    if not isinstance(result, Mapping):
                        raise ProviderUnavailable("Canvas image tool returned an invalid result")
                    encoded = json.dumps(dict(result), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    if len(encoded.encode("utf-8")) > 12_000:
                        raise ProviderUnavailable("Canvas image tool result exceeded its size limit")
                    if name == "create_material":
                        encoded = json.dumps({"status": "ok", "label": result.get("label")}, ensure_ascii=False)
                    input_items.append({"type": "function_call_output", "call_id": call_id, "output": encoded})
                    evidence.append((name, dict(result)))
                    total_calls += 1
                payload["input"] = input_items
            raise ProviderUnavailable("Canvas image tool loop did not produce a final response")
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError as exc:
            raise ProviderUnavailable("provider request timed out", diagnostic_kind="transport_timeout") from exc
        except ProviderRefused:
            raise
        except ProviderUnavailable:
            raise
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            raise ProviderUnavailable("provider returned an invalid typed response", diagnostic_kind="typed_validation") from exc

    @staticmethod
    def _response_tool_calls(body: Mapping[str, Any]) -> list[tuple[str, str, str]]:
        output = body.get("output")
        if not isinstance(output, list):
            return []
        calls: list[tuple[str, str, str]] = []
        allowed = {"caption_reference_image", "tag_reference_image", "create_material"}
        for item in output:
            if not isinstance(item, Mapping) or item.get("type") != "function_call":
                continue
            call_id = item.get("call_id")
            name = item.get("name")
            arguments = item.get("arguments")
            if (
                not isinstance(call_id, str)
                or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", call_id) is None
                or not isinstance(name, str)
                or name not in allowed
                or not isinstance(arguments, str)
                or len(arguments.encode("utf-8")) > 4_096
            ):
                raise ProviderUnavailable("provider returned invalid Canvas tool calls")
            calls.append((call_id, name, arguments))
        if len(calls) > 4:
            raise ProviderUnavailable("provider returned too many Canvas tool calls")
        return calls

    async def _preflight(self, request: PromptRequest, compiled: PromptCompilation) -> None:
        capability = self.capability_for(request.model_id)
        if request.reasoning_effort and request.reasoning_effort not in capability.reasoning_effort:
            raise ProviderUnavailable("reasoning effort is not supported by this model")
        await super()._preflight(request, compiled)

    async def _auth_headers(self) -> Mapping[str, str]:
        try:
            key = self._api_key_resolver() if self._api_key_resolver is not None else os.environ.get("OPENAI_API_KEY", "").strip()
            if inspect.isawaitable(key):
                key = await key
        except Exception:
            raise ProviderUnavailable("OpenAI credentials are unavailable") from None
        if not isinstance(key, str) or not key.strip():
            raise ProviderUnavailable("OpenAI credentials are unavailable")
        return {"Authorization": f"Bearer {key.strip()}"}


# Short alias used by integrations that call providers by transport style.
OpenAIProvider = OpenAIResponsesProvider


__all__ = [
    "OPENAI_RESPONSES_BASE_URL",
    "OPENAI_RESPONSES_ENDPOINT",
    "OpenAIProvider",
    "OpenAIResponsesProvider",
]
