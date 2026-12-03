"""A small, deterministic ComfyUI HTTP double.

The fake intentionally exposes only the Comfy boundary used by the Studio
adapter.  It never reads a caller supplied path and it emits relative output
references.  Tests can exercise delayed output, cancellation, transport
errors, and idempotent duplicate prompt submissions without a GPU.

Example::

    async with FakeComfyServer(delay_seconds=0.02) as comfy:
        response = await session.post(comfy.url + "/prompt", json={"prompt": {}})
        prompt_id = (await response.json())["prompt_id"]
        ...
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping

from aiohttp import web


_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00"
    b"\x90wS\xde\x00\x00\x00\x0cIDAT\x08\xd7c\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff\x89\x99=\x1d"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"
)

# Stable byte fixture for video-output contract tests.  It is deliberately a
# tiny opaque payload: the Studio worker validates provider-declared metadata
# and CAS checksum, while an ffprobe-backed runtime remains a separate gate.
_VIDEO_BYTES = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom\x00\x00fake-video-studio"


@dataclass(slots=True)
class PromptRecord:
    prompt_id: str
    prompt: Mapping[str, Any]
    client_id: str | None
    created_at: float
    delay_seconds: float
    scenario: str = "success"
    status: str = "queued"
    error_message: str | None = None
    canceled: bool = False
    completed_at: float | None = None
    task: asyncio.Task[None] | None = field(default=None, repr=False)

    @property
    def output_filename(self) -> str:
        # It is an opaque relative key, never an absolute host path.  Comfy's
        # output identity is the pair (prompt_id, filename); combining both in
        # the fake prevents two concurrent prompts from colliding.
        default_name = "output.mp4" if self.media_kind == "video" else "output.png"
        filename = self.prompt.get("filename", default_name)
        if not isinstance(filename, str) or not filename:
            filename = default_name
        filename = filename.replace("/", "_").replace("\\", "_")
        if ".." in filename or any(ord(char) < 32 for char in filename):
            filename = default_name
        if self.media_kind == "video":
            return filename
        return f"fake/{self.prompt_id}-{filename}"

    @property
    def output_subfolder(self) -> str:
        # Keep the caller-visible basename stable while making the Comfy
        # (subfolder, filename) pair unique per prompt.
        return f"fake/{self.prompt_id}" if self.media_kind == "video" else ""

    @property
    def poster_filename(self) -> str:
        return f"{self.output_filename}.png"

    @property
    def media_kind(self) -> str:
        value = self.prompt.get("media") or self.prompt.get("media_kind")
        return "video" if str(value).lower() == "video" else "image"


class FakeComfyState:
    """In-memory state and controls shared by fake HTTP handlers."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.01,
        default_scenario: str = "success",
        allowed_scenarios: tuple[str, ...] = ("success", "delayed", "error", "cancel", "duplicate"),
    ) -> None:
        self.delay_seconds = max(0.0, float(delay_seconds))
        self.default_scenario = default_scenario
        self.allowed_scenarios = frozenset(allowed_scenarios)
        self.prompts: dict[str, PromptRecord] = {}
        self.prompt_by_key: dict[str, str] = {}
        self._counter = 0
        self._lock = asyncio.Lock()

    def _new_prompt_id(self) -> str:
        self._counter += 1
        # Stable opaque IDs are easier to use in receipts than random UUIDs.
        return f"fake-prompt-{self._counter:08d}"

    @staticmethod
    def _stable_key(payload: Mapping[str, Any]) -> str | None:
        key = payload.get("idempotency_key") or payload.get("prompt_id")
        if isinstance(key, str) and key:
            return key
        extra = payload.get("extra_data")
        if isinstance(extra, Mapping) and isinstance(extra.get("prompt_id"), str):
            return str(extra["prompt_id"])
        # The duplicate scenario intentionally makes a deterministic key when
        # the caller does not provide one, so a repeated fixture payload can
        # assert that the server never creates a second prompt.
        prompt = payload.get("prompt") if isinstance(payload.get("prompt"), Mapping) else {}
        if str(payload.get("fake_scenario") or prompt.get("fake_scenario") or "").lower() == "duplicate":
            raw = json.dumps(payload.get("prompt", {}), sort_keys=True, separators=(",", ":")).encode("utf-8")
            return "scenario-duplicate-" + hashlib.sha256(raw).hexdigest()
        return None

    async def submit(self, payload: Mapping[str, Any], *, headers: Mapping[str, str] | None = None) -> tuple[PromptRecord, bool]:
        """Create a prompt or return an existing record for duplicate key."""
        headers = headers or {}
        key = self._stable_key(payload)
        prompt_payload = payload.get("prompt") if isinstance(payload.get("prompt"), Mapping) else {}
        scenario_raw = payload.get("fake_scenario") or prompt_payload.get("fake_scenario") or headers.get("X-Fake-Scenario") or self.default_scenario
        scenario = str(scenario_raw).lower()
        if scenario not in self.allowed_scenarios:
            scenario = "success"
        if key:
            async with self._lock:
                existing_id = self.prompt_by_key.get(key)
                if existing_id:
                    return self.prompts[existing_id], True
        async with self._lock:
            prompt_id = self._new_prompt_id()
            prompt_value = dict(prompt_payload)
            if isinstance(payload.get("filename"), str):
                prompt_value["filename"] = payload["filename"]
            record = PromptRecord(
                prompt_id=prompt_id,
                prompt=prompt_value,
                client_id=str(payload["client_id"]) if payload.get("client_id") is not None else None,
                created_at=time.time(),
                # HttpComfyAdapter sends the workflow as ``prompt``.  Accept
                # fake-only timing controls at either envelope level so media
                # tests do not depend on wall-clock scheduling or the fake's
                # constructor default.
                delay_seconds=max(0.0, float(payload.get("delay_seconds", prompt_payload.get("delay_seconds", self.delay_seconds)))),
                scenario=scenario,
            )
            self.prompts[prompt_id] = record
            if key:
                self.prompt_by_key[key] = prompt_id
            record.task = asyncio.create_task(self._complete(record))
            return record, False

    async def _complete(self, record: PromptRecord) -> None:
        try:
            # Mark execution before waiting so the queue endpoint exposes a
            # deterministic running state.  This also makes the targeted jobs
            # cancellation route race-safe: callers can cancel either queued
            # or running work without falling back to global interrupt.
            if not record.canceled:
                record.status = "running"
            await asyncio.sleep(record.delay_seconds)
            if record.canceled:
                record.status = "canceled"
            elif record.scenario == "cancel":
                record.status = "canceled"
                record.canceled = True
            elif record.scenario == "error":
                record.status = "error"
                record.error_message = "fake execution error"
            else:
                record.status = "completed"
            record.completed_at = time.time()
        except asyncio.CancelledError:
            # Shutdown cancellation is not an execution error.
            record.status = "canceled"
            record.canceled = True
            record.completed_at = time.time()
            raise

    async def cancel(self, prompt_id: str) -> PromptRecord | None:
        record = self.prompts.get(prompt_id)
        if record is None:
            return None
        record.canceled = True
        if record.status in {"queued", "running"}:
            record.status = "canceled"
            # Do not kill the task immediately: this models Comfy's cancel race
            # and allows delayed output tests to observe the terminal state.
        return record

    async def close(self) -> None:
        tasks = [r.task for r in self.prompts.values() if r.task and not r.task.done()]
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def _json_response(data: Any, status: int = 200) -> web.Response:
    return web.json_response(data, status=status, dumps=lambda value: json.dumps(value, separators=(",", ":")))


def _record_history(record: PromptRecord) -> dict[str, Any]:
    if record.status == "error":
        return {
            record.prompt_id: {
                "prompt": record.prompt,
                "status": "error",
                "error": record.error_message or "fake execution error",
                "outputs": {},
            }
        }
    if record.status == "canceled":
        return {record.prompt_id: {"prompt": record.prompt, "status": "canceled", "outputs": {}}}
    if record.status != "completed":
        return {}
    output_entry = {
        "filename": record.output_filename,
        "subfolder": record.output_subfolder,
        "type": "output",
    }
    if record.media_kind == "video":
        poster = {
            "filename": record.poster_filename,
            "subfolder": record.output_subfolder,
            "type": "output",
            "mime_type": "image/png",
            "checksum": hashlib.sha256(_PNG_BYTES).hexdigest(),
            "byte_size": len(_PNG_BYTES),
        }
        output_entry.update(
            {
                "mime_type": "video/mp4",
                "width": 640,
                "height": 360,
                "duration_ms": 1500,
                "frame_rate": 24.0,
                "has_audio": False,
                "poster": poster,
            }
        )
    output_payload = {
        # Real Comfy video nodes commonly expose ``gifs``/``videos`` while
        # the shared image adapter consumes ``images``.  Publishing the same
        # typed reference in both collections lets the fake exercise both
        # boundaries without inventing a second output identity.
        "gifs": [dict(output_entry, format="video/mp4")],
        "images": [dict(output_entry, format="video/mp4")],
    } if record.media_kind == "video" else {"images": [output_entry]}
    return {
        record.prompt_id: {
            "prompt": record.prompt,
            "status": "completed",
            "outputs": {"1": output_payload},
        }
    }


def create_app(
    state: FakeComfyState | None = None,
    *,
    delay_seconds: float = 0.01,
    default_scenario: str = "success",
) -> web.Application:
    """Build an aiohttp app with Comfy-compatible foundation routes."""

    fake = state or FakeComfyState(delay_seconds=delay_seconds, default_scenario=default_scenario)
    app = web.Application()
    app["fake_state"] = fake

    async def on_cleanup(_: web.Application) -> None:
        await fake.close()

    app.on_cleanup.append(on_cleanup)

    async def system_stats(_: web.Request) -> web.Response:
        return _json_response({"system": {"os": "fake", "embedded_python": False}, "devices": []})

    async def object_info(_: web.Request) -> web.Response:
        return _json_response(
            {
                "CheckpointLoaderSimple": {"name": "CheckpointLoaderSimple", "input": {"required": {"ckpt_name": ["fake-model.safetensors"]}}},
                "EmptyLatentImage": {"name": "EmptyLatentImage", "input": {"required": {"width": ["INT"], "height": ["INT"]}}},
                "SaveImage": {"name": "SaveImage", "output": ["IMAGE"]},
            }
        )

    async def prompt(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError):
            return _json_response({"error": {"type": "invalid_json", "message": "request body must be JSON"}}, status=400)
        if not isinstance(payload, Mapping):
            return _json_response({"error": {"type": "invalid_payload", "message": "request body must be an object"}}, status=400)
        if payload.get("fake_scenario") == "error" and payload.get("validate_only"):
            return _json_response({"error": {"type": "fake_error", "message": "requested fake error"}}, status=500)
        record, duplicate = await fake.submit(payload, headers=request.headers)
        # Comfy returns 200 for accepted prompts.  Duplicate submissions are
        # still successful and point at the original prompt id.
        return _json_response(
            {
                "prompt_id": record.prompt_id,
                "number": 0,
                "node_errors": {},
                "fake": {"duplicate": duplicate, "scenario": record.scenario},
            }
        )

    async def history(request: web.Request) -> web.Response:
        prompt_id = request.match_info["prompt_id"]
        record = fake.prompts.get(prompt_id)
        if record is None:
            return _json_response({}, status=200)
        return _json_response(_record_history(record))

    async def view(request: web.Request) -> web.StreamResponse:
        filename = request.query.get("filename", "")
        subfolder = request.query.get("subfolder", "")
        # Only serve keys emitted by this fake; never resolve arbitrary paths.
        image_key = filename.startswith("fake/fake-prompt-") and not subfolder
        video_key = bool(filename) and "/" not in filename and subfolder.startswith("fake/fake-prompt-")
        if not (image_key or video_key) or ".." in filename or "\\" in filename or ".." in subfolder or "\\" in subfolder:
            return _json_response({"error": {"type": "invalid_filename", "message": "unknown output key"}}, status=400)
        if not any(
            (
                record.output_filename == filename
                or (record.media_kind == "video" and record.poster_filename == filename)
            )
            and record.output_subfolder == subfolder
            and record.status == "completed"
            for record in fake.prompts.values()
        ):
            return _json_response({"error": {"type": "not_found", "message": "output not ready"}}, status=404)
        record = next(
            (
                record
                for record in fake.prompts.values()
                if (
                    record.output_filename == filename
                    or (record.media_kind == "video" and record.poster_filename == filename)
                )
                and record.output_subfolder == subfolder
                and record.status == "completed"
            ),
            None,
        )
        if record is None:
            return _json_response({"error": {"type": "not_found", "message": "output not ready"}}, status=404)
        if record.media_kind == "video" and filename == record.poster_filename:
            return web.Response(body=_PNG_BYTES, content_type="image/png", headers={"Cache-Control": "no-store"})
        if record.media_kind == "video":
            return web.Response(body=_VIDEO_BYTES, content_type="video/mp4", headers={"Cache-Control": "no-store"})
        return web.Response(body=_PNG_BYTES, content_type="image/png", headers={"Cache-Control": "no-store"})

    async def queue(_: web.Request) -> web.Response:
        queued = [r.prompt_id for r in fake.prompts.values() if r.status == "queued"]
        running = [r.prompt_id for r in fake.prompts.values() if r.status == "running"]
        return _json_response({"queue_running": [[0, prompt_id] for prompt_id in running], "queue_pending": [[0, prompt_id] for prompt_id in queued]})

    async def queue_delete(request: web.Request) -> web.Response:
        """Targeted Comfy queue deletion; never performs a global cancel."""
        prompt_id = request.query.get("prompt_id")
        if prompt_id is None:
            try:
                payload = await request.json()
            except (json.JSONDecodeError, ValueError):
                payload = {}
            if isinstance(payload, Mapping):
                prompt_id = payload.get("prompt_id")
                # Comfy clients commonly send {"delete": [prompt_id]}.
                if prompt_id is None and isinstance(payload.get("delete"), list) and payload["delete"]:
                    prompt_id = payload["delete"][0]
        if not isinstance(prompt_id, str) or not prompt_id:
            return _json_response({"error": {"type": "prompt_id_required", "message": "DELETE /queue requires prompt_id"}}, status=400)
        record = await fake.cancel(prompt_id)
        if record is None:
            return _json_response({"error": {"type": "not_found", "message": "prompt not found"}}, status=404)
        return _json_response({"status": "ok", "prompt_id": prompt_id, "canceled": True})

    async def cancel_job(request: web.Request) -> web.Response:
        """Pinned prompt-scoped cancellation used by the Studio adapter."""

        prompt_id = request.match_info["prompt_id"]
        record = fake.prompts.get(prompt_id)
        if record is None:
            # The real pinned endpoint treats unknown IDs as an idempotent
            # no-op, just like terminal prompts.
            return _json_response({"cancelled": False})
        was_active = record.status in {"queued", "running"}
        await fake.cancel(prompt_id)
        # A second request against an already terminal prompt is an
        # idempotent acknowledgement and therefore returns ``false``.
        return _json_response({"cancelled": was_active})

    async def interrupt(request: web.Request) -> web.Response:
        # A global interrupt is dangerous in a shared fake, so it must be an
        # explicit test scenario rather than an accidental production call.
        scenario = request.headers.get("X-Fake-Scenario") or request.query.get("scenario")
        if scenario not in {"global_interrupt", "global-cancel"}:
            return _json_response({"error": {"type": "scenario_required", "message": "global interrupt requires explicit fake scenario"}}, status=400)
        changed = []
        for record in fake.prompts.values():
            if record.status in {"queued", "running"}:
                await fake.cancel(record.prompt_id)
                changed.append(record.prompt_id)
        return _json_response({"status": "ok", "canceled": changed})

    app.router.add_get("/system_stats", system_stats)
    app.router.add_get("/object_info", object_info)
    app.router.add_post("/prompt", prompt)
    app.router.add_get("/history/{prompt_id}", history)
    app.router.add_get("/view", view)
    app.router.add_get("/queue", queue)
    app.router.add_delete("/queue", queue_delete)
    app.router.add_post("/api/jobs/{prompt_id}/cancel", cancel_job)
    app.router.add_post("/interrupt", interrupt)
    return app


class FakeComfyServer:
    """Lifecycle helper for tests and local contract checks."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        delay_seconds: float = 0.01,
        default_scenario: str = "success",
    ) -> None:
        if host not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("fake Comfy must bind to loopback")
        self.host = host
        self.port = port
        self.state = FakeComfyState(delay_seconds=delay_seconds, default_scenario=default_scenario)
        self.app = create_app(self.state)
        self.runner: web.AppRunner | None = None
        self.site: web.TCPSite | None = None

    @property
    def url(self) -> str:
        if self.site is None or self.port == 0:
            raise RuntimeError("FakeComfyServer is not started")
        return f"http://{self.host}:{self.port}"

    async def start(self) -> "FakeComfyServer":
        if self.runner is not None:
            return self
        self.runner = web.AppRunner(self.app)
        await self.runner.setup()
        self.site = web.TCPSite(self.runner, self.host, self.port)
        await self.site.start()
        sockets = getattr(self.site, "_server", None).sockets if getattr(self.site, "_server", None) else None
        if sockets:
            self.port = int(sockets[0].getsockname()[1])
        return self

    async def stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
            self.runner = None
            self.site = None

    async def __aenter__(self) -> "FakeComfyServer":
        return await self.start()

    async def __aexit__(self, *_: object) -> None:
        await self.stop()


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run the loopback fake ComfyUI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8188)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--scenario", choices=["success", "delayed", "error", "cancel", "duplicate"], default="success")
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("--host must be loopback")
    web.run_app(create_app(delay_seconds=args.delay, default_scenario=args.scenario), host=args.host, port=args.port)


if __name__ == "__main__":
    _main()
