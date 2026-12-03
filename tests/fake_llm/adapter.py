"""HTTP provider adapter for the deterministic fake LLM boundary."""
from __future__ import annotations

import asyncio
from typing import Any, Mapping

from aiohttp import ClientSession


class ProviderAdapterError(RuntimeError): pass
class ProviderTimeout(ProviderAdapterError): pass
class MalformedProviderOutput(ProviderAdapterError): pass


INSTRUCTION_CATALOG: dict[str, dict[str, Any]] = {
    "siv_aaaaaaaaaaaa": {"content": "Return a typed safe image prompt.", "version": 1},
    "fsv_aaaaaaaaaaaa": {"examples": [{"intent": "portrait", "subject": "a portrait"}], "version": 1},
    "ofv_aaaaaaaaaaaa": {"shape": {"kind": "image", "required": ["subject", "scene", "style", "composition", "lighting"]}, "version": 1},
}
REQUIRED_CONTENT_KEYS = {"kind", "subject", "scene", "style", "composition", "lighting", "negative_constraints", "reference_bindings"}
STRICT_OUTPUT_KEYS = {
    "image_prompt": REQUIRED_CONTENT_KEYS,
    "improve_prompt": REQUIRED_CONTENT_KEYS,
    "video_prompt": {"kind", "prompt", "negative_constraints", "reference_bindings"},
    "h3_base": {"kind", "mode", "integrated_multimodal_description", "overall_soundscape", "non_diegetic_music"},
    "h3_reference": {"kind", "subject_definitions", "summary", "retention_analysis", "detailed_description", "overall_soundscape", "non_diegetic_music"},
}


class HttpFakeLlmProviderAdapter:
    def __init__(self, base_url: str) -> None:
        if not (base_url.startswith("http://127.0.0.1:") or base_url.startswith("http://localhost:") or base_url.startswith("http://[::1]:")):
            raise ValueError("fake provider adapter requires a loopback URL")
        self.base_url = base_url.rstrip("/")
        self.client: ClientSession | None = None
        self._expected_purpose: dict[str, str] = {}

    async def __aenter__(self) -> "HttpFakeLlmProviderAdapter":
        self.client = ClientSession()
        return self

    async def __aexit__(self, *_: object) -> None:
        if self.client:
            await self.client.close()
        self.client = None

    def _session(self) -> ClientSession:
        if self.client is None:
            raise RuntimeError("adapter is not started")
        return self.client

    @staticmethod
    def _provider_payload(request: Mapping[str, Any]) -> dict[str, Any]:
        refs = request["version_refs"]
        system = dict(refs["system_instruction"])
        few_shot = dict(refs["few_shot_set"])
        output_format = dict(refs["output_format"])
        system.update(INSTRUCTION_CATALOG.get(system["system_instruction_version_id"], {}))
        few_shot.update(INSTRUCTION_CATALOG.get(few_shot["few_shot_set_version_id"], {}))
        output_format.update(INSTRUCTION_CATALOG.get(output_format["output_format_version_id"], {}))
        purpose = str(request["purpose"])
        if purpose == "h3_base":
            system["content"] = "H3_BASE_GUIDE: Return the official three-field Base plan; render exact output as plain text."
            few_shot["examples"] = [{"kind": "h3_base", "mode": "T2VA", "rule": "Shot 1 has no timestamp"}]
            output_format["shape"] = {"internal_plan": "h3_base", "exact_output": "plain_text", "core_fields": 3}
        elif purpose == "h3_reference":
            system["content"] = "H3_REFERENCE_GUIDE: Return the official six-section Full-reference plan; render exact output as plain text."
            few_shot["examples"] = [{"kind": "h3_reference", "sections": 6, "rule": "style introduction precedes Shot 1"}]
            output_format["shape"] = {"internal_plan": "h3_reference", "exact_output": "plain_text", "sections": 6}
        return {
            "provider_id": request["provider_id"], "model_id": request["model_id"], "media": request["media"],
            "purpose": purpose, "intent": request["intent"],
            "context_refs": request.get("context_refs", []), "required_capabilities": request["required_capabilities"],
            "system_instruction": system, "few_shot_set": few_shot, "output_format": output_format,
            "idempotency_key": request["idempotency_key"], "fake_scenario": request.get("fake_scenario", "success"),
            "delay_seconds": request.get("delay_seconds", 0.02),
        }

    async def capabilities(self) -> list[dict[str, Any]]:
        async with self._session().get(self.base_url + "/v1/capabilities") as response:
            body = await response.json()
            if response.status != 200 or not isinstance(body.get("providers"), list):
                raise ProviderAdapterError("provider capabilities response is invalid")
            return body["providers"]

    async def submit(self, request: Mapping[str, Any]) -> dict[str, Any]:
        async with self._session().post(self.base_url + "/v1/generations", json=self._provider_payload(request)) as response:
            body = await response.json()
            if response.status != 202:
                raise ProviderAdapterError(body.get("error", {}).get("message", "provider submit failed"))
            self._expected_purpose[str(body["generation_id"])] = str(request["purpose"])
            return body

    async def get(self, generation_id: str) -> dict[str, Any]:
        async with self._session().get(self.base_url + "/v1/generations/" + generation_id) as response:
            body = await response.json()
            if response.status != 200:
                raise ProviderAdapterError("provider generation not found")
            return body

    async def cancel(self, generation_id: str) -> dict[str, Any]:
        async with self._session().delete(self.base_url + "/v1/generations/" + generation_id) as response:
            body = await response.json()
            if response.status != 200:
                raise ProviderAdapterError("target cancel failed")
            return body

    async def evidence(self, generation_id: str) -> dict[str, Any]:
        async with self._session().get(self.base_url + "/v1/evidence/" + generation_id) as response:
            if response.status != 200:
                raise ProviderAdapterError("provider evidence not found")
            return await response.json()

    async def wait(self, generation_id: str, *, timeout_seconds: float = 1.0) -> dict[str, Any]:
        async def poll() -> dict[str, Any]:
            while True:
                resource = await self.get(generation_id)
                if resource["status"] in {"succeeded", "failed", "cancelled"}:
                    return resource
                await asyncio.sleep(0.005)
        try:
            resource = await asyncio.wait_for(poll(), timeout=timeout_seconds)
        except asyncio.TimeoutError as exc:
            await self.cancel(generation_id)
            raise ProviderTimeout("provider timed out and was target-cancelled") from exc
        if resource["status"] == "cancelled":
            raise ProviderAdapterError("generation cancelled")
        if resource["status"] == "failed":
            raise ProviderAdapterError(resource.get("error", {}).get("message", "provider failed"))
        result = resource.get("result")
        purpose = self._expected_purpose.get(generation_id)
        expected_keys = STRICT_OUTPUT_KEYS.get(str(purpose))
        expected_kind = {"image_prompt": "image", "improve_prompt": "image", "video_prompt": "video", "h3_base": "h3_base", "h3_reference": "h3_reference"}.get(str(purpose))
        if not isinstance(result, Mapping) or expected_keys is None or set(result) != expected_keys or result.get("kind") != expected_kind:
            raise MalformedProviderOutput("provider output does not match the typed output format")
        return dict(result)
