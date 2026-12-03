"""Deterministic loopback LLM provider used only by contract tests."""
from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping

from aiohttp import web


CAPABILITIES = (
    "structured_output", "system_instruction", "few_shot", "output_format",
    "target_cancel", "timeout", "idempotency", "image_prompt", "video_prompt", "improve_prompt", "h3_base", "h3_reference",
)
PROVIDERS: dict[str, dict[str, tuple[str, ...]]] = {
    "llp_aaaaaaaaaaaa": {"lmd_aaaaaaaaaaaa": CAPABILITIES},
    "llp_bbbbbbbbbbbb": {"lmd_bbbbbbbbbbbb": CAPABILITIES},
}
FORBIDDEN_KEYS = {"raw_graph", "raw_json", "absolute_path", "filesystem_path", "secret", "password", "token", "api_key", "access_token", "cookie"}
PURPOSES_BY_MEDIA = {
    "image": {"image_prompt"},
    "improve": {"improve_prompt"},
    "video": {"video_prompt", "h3_base", "h3_reference"},
}
_CHECKSUMS = {"system": "0" * 64, "few_shot": "1" * 64, "output_format": "2" * 64}


def _capability_version_refs() -> list[dict[str, Any]]:
    return [
        {
            "purpose": purpose,
            "system_instruction": {
                "system_instruction_version_id": "siv_aaaaaaaaaaaa", "version": 1,
                "checksum": _CHECKSUMS["system"], "label": "Fake system instruction v1",
            },
            "few_shot_set": {
                "few_shot_set_version_id": "fsv_aaaaaaaaaaaa", "version": 1,
                "checksum": _CHECKSUMS["few_shot"], "label": "Fake few-shot set v1",
            },
            "output_format": {
                "output_format_version_id": "ofv_aaaaaaaaaaaa", "version": 1,
                "checksum": _CHECKSUMS["output_format"], "label": f"Fake {purpose} output format v1",
                "purpose": purpose,
            },
        }
        for purpose in ("image_prompt", "video_prompt", "improve_prompt", "h3_base", "h3_reference")
    ]


class IdempotencyConflict(ValueError):
    """The same idempotency key was reused for a different request body."""


def _contains_forbidden(value: Any) -> bool:
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).lower() in FORBIDDEN_KEYS or _contains_forbidden(child):
                return True
    elif isinstance(value, list):
        return any(_contains_forbidden(item) for item in value)
    elif isinstance(value, str):
        if (
            value.startswith(("/", "\\\\", "../", "..\\"))
            or "/../" in value
            or "\\..\\" in value
            or (len(value) > 2 and value[1:3] in {":\\", ":/"})
        ):
            return True
    return False


@dataclass(slots=True)
class Generation:
    generation_id: str
    provider_id: str
    model_id: str
    idempotency_key: str
    scenario: str
    delay_seconds: float
    request_digest: str
    status: str = "queued"
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    cancelled: bool = False
    task: asyncio.Task[None] | None = field(default=None, repr=False)


class FakeLlmState:
    def __init__(self, *, delay_seconds: float = 0.02) -> None:
        self.delay_seconds = max(0.0, float(delay_seconds))
        self.generations: dict[str, Generation] = {}
        self.by_idempotency: dict[str, str] = {}
        self.request_evidence: dict[str, dict[str, Any]] = {}
        self._counter = 0
        self._lock = asyncio.Lock()

    def capabilities(self) -> list[dict[str, Any]]:
        return [
            {
                "provider_id": provider_id,
                "server_issued": True,
                "label": f"Fake provider {index}",
                "kind": "fake",
                "provider_kind": "fake",
                "requires_credential": False,
                "requires_external_egress": False,
                "managed_runtime": False,
                "supports_cost_budget": False,
                "enabled": True,
                "default": index == 1,
                "configured": True,
                "available": True,
                "status": "fake",
                "models": [
                    {"model_id": model_id, "server_issued": True, "verification": "fake", "label": f"Fake model {index}", "capabilities": list(capabilities), "enabled": True}
                    for model_id, capabilities in models.items()
                ],
                "version_refs": _capability_version_refs(),
                "evidence": {"verification": "fake", "source": "runtime"},
            }
            for index, (provider_id, models) in enumerate(PROVIDERS.items(), 1)
        ]

    async def submit(self, payload: Mapping[str, Any]) -> tuple[Generation, bool]:
        provider_id = payload.get("provider_id")
        model_id = payload.get("model_id")
        if provider_id not in PROVIDERS or model_id not in PROVIDERS.get(str(provider_id), {}):
            raise ValueError("provider/model is not allowlisted")
        requested = payload.get("required_capabilities")
        if not isinstance(requested, list) or any(value not in PROVIDERS[str(provider_id)][str(model_id)] for value in requested):
            raise LookupError("unknown or unsupported capability")
        if _contains_forbidden(payload):
            raise PermissionError("request contains forbidden path/secret/raw field")
        media = payload.get("media")
        purpose = payload.get("purpose")
        if purpose not in PURPOSES_BY_MEDIA.get(str(media), set()):
            raise ValueError("media does not match purpose")
        version_objects = (payload.get("system_instruction"), payload.get("few_shot_set"), payload.get("output_format"))
        if not all(isinstance(value, Mapping) for value in version_objects):
            raise TypeError("versioned system/few-shot/output format must be included")
        system, few_shot, output_format = version_objects
        if (
            system.get("system_instruction_version_id") != "siv_aaaaaaaaaaaa"
            or few_shot.get("few_shot_set_version_id") != "fsv_aaaaaaaaaaaa"
            or output_format.get("output_format_version_id") != "ofv_aaaaaaaaaaaa"
        ):
            raise LookupError("instruction/few-shot/output version is not allowlisted")
        if (
            system.get("checksum") != "0" * 64
            or few_shot.get("checksum") != "1" * 64
            or output_format.get("checksum") != "2" * 64
        ):
            raise ValueError("instruction/few-shot/output checksum does not match the pinned version")
        if not system.get("content") or not isinstance(few_shot.get("examples"), list) or not few_shot["examples"] or not isinstance(output_format.get("shape"), Mapping):
            raise TypeError("versioned system/few-shot/output content was not included in the provider request")
        if output_format.get("purpose") != purpose:
            raise ValueError("request purpose does not match output format purpose")
        key = payload.get("idempotency_key")
        if not isinstance(key, str) or len(key) < 8:
            raise TypeError("idempotency_key is required")
        async with self._lock:
            request_digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
            if key in self.by_idempotency:
                existing = self.generations[self.by_idempotency[key]]
                if existing.request_digest != request_digest:
                    raise IdempotencyConflict("idempotency key payload conflict")
                return existing, True
            self._counter += 1
            generation_id = f"llg_{self._counter:012d}"
            generation = Generation(
                generation_id=generation_id,
                provider_id=str(provider_id),
                model_id=str(model_id),
                idempotency_key=key,
                scenario=str(payload.get("fake_scenario", "success")),
                delay_seconds=max(0.0, float(payload.get("delay_seconds", self.delay_seconds))),
                request_digest=request_digest,
            )
            self.generations[generation_id] = generation
            self.by_idempotency[key] = generation_id
            self.request_evidence[generation_id] = {
                "provider_id": provider_id,
                "model_id": model_id,
                "media": media,
                "purpose": purpose,
                "system_instruction_version_id": system.get("system_instruction_version_id"),
                "system_instruction_checksum": system.get("checksum"),
                "system_instruction_included": bool(system.get("content")),
                "system_instruction_profile": (
                    "h3_base" if "H3_BASE_GUIDE" in str(system.get("content"))
                    else "h3_reference" if "H3_REFERENCE_GUIDE" in str(system.get("content"))
                    else "generic"
                ),
                "few_shot_set_version_id": few_shot.get("few_shot_set_version_id"),
                "few_shot_set_checksum": few_shot.get("checksum"),
                "few_shot_examples_included": isinstance(few_shot.get("examples"), list) and len(few_shot["examples"]) > 0,
                "few_shot_profile": (
                    str(few_shot["examples"][0].get("kind", "generic"))
                    if isinstance(few_shot.get("examples"), list) and few_shot["examples"] and isinstance(few_shot["examples"][0], Mapping)
                    else "generic"
                ),
                "output_format_version_id": output_format.get("output_format_version_id"),
                "output_format_checksum": output_format.get("checksum"),
                "output_shape_included": isinstance(output_format.get("shape"), Mapping),
                "exact_output_format": output_format.get("shape", {}).get("exact_output") if isinstance(output_format.get("shape"), Mapping) else None,
                "required_capabilities": tuple(requested),
            }
            generation.task = asyncio.create_task(self._complete(generation, payload))
            return generation, False

    async def _complete(self, generation: Generation, payload: Mapping[str, Any]) -> None:
        generation.status = "running"
        await asyncio.sleep(generation.delay_seconds)
        if generation.cancelled:
            generation.status = "cancelled"
            return
        if generation.scenario == "timeout":
            # Remain running until the adapter target-cancels after its timeout.
            return
        if generation.scenario == "error":
            generation.status = "failed"
            generation.error = {"code": "provider_error", "message": "fake provider error", "retryable": True}
            return
        generation.status = "succeeded"
        if generation.scenario == "malformed":
            generation.result = {"untyped_text": "not a PromptDraft"}
            return
        intent = str(payload.get("intent", "subject"))
        context_refs = payload.get("context_refs", [])
        purpose = payload.get("purpose")
        if purpose == "video_prompt":
            generation.result = {"kind": "video", "prompt": intent, "negative_constraints": ["no watermark"], "reference_bindings": context_refs}
            return
        if purpose == "h3_base":
            generation.result = {
                "kind": "h3_base", "mode": "T2VA",
                "integrated_multimodal_description": "[Shot 1] Live-action, cinematic, a medium shot frames a safe subject while the camera pushes in at slow speed.",
                "overall_soundscape": "Natural room ambience.", "non_diegetic_music": "A subtle orchestral score.",
            }
            return
        if purpose == "h3_reference":
            generation.result = {
                "kind": "h3_reference", "subject_definitions": [
                    {"label": "<Subject 1>", "description": "A safe subject with a blue coat."},
                    {"label": "<Audio 1>", "description": "A quiet piano reference."},
                ],
                "summary": "[reference generation + audio reference] A safe scene with <Subject 1> guided by <Audio 1>.",
                "retention_analysis": "<Subject 1>: fully_preserved. <Audio 1>: reference.",
                "detailed_description": "The target video uses a cinematic live-action style. [Shot 1] A medium shot frames <Subject 1> while the camera pushes in at slow speed.",
                "overall_soundscape": "Natural room ambience.", "non_diegetic_music": "<Audio 1> guides a subtle piano score at a slow tempo.",
            }
            return
        generation.result = {
            "kind": "image",
            "subject": intent,
            "scene": "a safe studio scene",
            "style": "editorial illustration",
            "composition": "centered medium shot",
            "lighting": "soft key light",
            "negative_constraints": ["no watermark"],
            "reference_bindings": context_refs,
        }

    async def cancel(self, generation_id: str) -> Generation | None:
        generation = self.generations.get(generation_id)
        if generation is None:
            return None
        generation.cancelled = True
        if generation.status in {"queued", "running"}:
            generation.status = "cancelled"
        return generation

    async def close(self) -> None:
        tasks = [g.task for g in self.generations.values() if g.task and not g.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


FAKE_LLM_STATE_KEY = web.AppKey("fake_llm_state", FakeLlmState)


def _resource(generation: Generation, duplicate: bool = False) -> dict[str, Any]:
    return {
        "generation_id": generation.generation_id,
        "provider_id": generation.provider_id,
        "model_id": generation.model_id,
        "status": generation.status,
        "result": generation.result,
        "error": generation.error,
        "duplicate": duplicate,
    }


def create_app(state: FakeLlmState | None = None, *, delay_seconds: float = 0.02) -> web.Application:
    fake = state or FakeLlmState(delay_seconds=delay_seconds)
    app = web.Application()
    app[FAKE_LLM_STATE_KEY] = fake

    async def cleanup(_: web.Application) -> None:
        await fake.close()
    app.on_cleanup.append(cleanup)

    async def capabilities(_: web.Request) -> web.Response:
        return web.json_response({"providers": fake.capabilities()})

    async def submit(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
            if not isinstance(payload, Mapping):
                raise TypeError("body must be an object")
            generation, duplicate = await fake.submit(payload)
        except IdempotencyConflict as exc:
            return web.json_response({"error": {"code": "idempotency_conflict", "message": str(exc)}}, status=409)
        except (TypeError, ValueError, LookupError, PermissionError) as exc:
            return web.json_response({"error": {"code": type(exc).__name__, "message": str(exc)}}, status=400)
        return web.json_response(_resource(generation, duplicate), status=202)

    async def get_generation(request: web.Request) -> web.Response:
        generation = fake.generations.get(request.match_info["generation_id"])
        if generation is None:
            return web.json_response({"error": {"code": "not_found", "message": "generation not found"}}, status=404)
        return web.json_response(_resource(generation))

    async def cancel(request: web.Request) -> web.Response:
        generation = await fake.cancel(request.match_info["generation_id"])
        if generation is None:
            return web.json_response({"error": {"code": "not_found", "message": "generation not found"}}, status=404)
        return web.json_response(_resource(generation))

    async def evidence(request: web.Request) -> web.Response:
        value = fake.request_evidence.get(request.match_info["generation_id"])
        if value is None:
            return web.json_response({"error": {"code": "not_found", "message": "evidence not found"}}, status=404)
        return web.json_response(value)

    app.router.add_get("/v1/capabilities", capabilities)
    app.router.add_post("/v1/generations", submit)
    app.router.add_get("/v1/generations/{generation_id}", get_generation)
    app.router.add_delete("/v1/generations/{generation_id}", cancel)
    app.router.add_get("/v1/evidence/{generation_id}", evidence)
    return app


class FakeLlmServer:
    def __init__(self, *, host: str = "127.0.0.1", port: int = 0, delay_seconds: float = 0.02) -> None:
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("fake LLM must bind to loopback")
        self.host, self.port = host, port
        self.state = FakeLlmState(delay_seconds=delay_seconds)
        self.app = create_app(self.state)
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None

    @property
    def url(self) -> str:
        if self.site is None or self.port == 0:
            raise RuntimeError("FakeLlmServer is not started")
        return f"http://{self.host}:{self.port}"

    async def start(self) -> "FakeLlmServer":
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        server = getattr(self.site, "_server", None)
        if server and server.sockets:
            self.port = int(server.sockets[0].getsockname()[1])
        return self

    async def stop(self) -> None:
        if self.runner:
            await self.runner.cleanup()
        self.runner = None
        self.site = None

    async def __aenter__(self) -> "FakeLlmServer": return await self.start()
    async def __aexit__(self, *_: object) -> None: await self.stop()


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the loopback Generation Studio Fake LLM provider")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11435)
    parser.add_argument("--delay", type=float, default=0.02)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("--host must be loopback")
    web.run_app(create_app(delay_seconds=args.delay), host=args.host, port=args.port)


if __name__ == "__main__":
    _main()
