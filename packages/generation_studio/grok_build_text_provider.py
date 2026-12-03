"""Grok Build CLIの既存streaming-jsonをPrompt Assistantへ接続する。"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

from .codex_cli_provider import CodexCLIProvider
from .llm import PromptAssetBundle, PromptOutput, PromptRequest, ProviderCapability, ProviderUnavailable


logger = logging.getLogger(__name__)


class _StreamObservation:
    """リクエスト内だけに保持する、内容を含まない固定分類の集計。"""

    _categories = {
        "text": "text", "text_delta": "text", "agent_message_chunk": "text",
        "result": "terminal", "final": "terminal", "assistant_message": "terminal",
        "assistant_response": "terminal", "done": "terminal", "end": "terminal",
        "run_completed": "terminal", "session_completed": "terminal", "turn_completed": "terminal",
        "agent_message_end": "terminal", "assistant_message_end": "terminal",
        "tool": "tool", "command": "tool", "error": "error", "failed": "error",
        "failure": "error", "cancelled": "error", "canceled": "error",
    }

    def __init__(self, limit: int):
        self.limit = limit
        self.stdout_bytes = 0
        self.stderr_bytes = 0
        self.counts = {name: 0 for name in ("text", "terminal", "tool", "error")}
        self.pending = bytearray()

    def add(self, data: bytes, *, stdout: bool) -> None:
        if not stdout:
            self.stderr_bytes += len(data)
            return
        self.stdout_bytes += len(data)
        if not data and self.pending:
            self.pending.extend(b"\n")
        # 出力上限を超えるデータは既存の bounded reader が拒否する。
        self.pending.extend(data[:max(0, self.limit + 1 - len(self.pending))])
        while b"\n" in self.pending:
            line, _, rest = self.pending.partition(b"\n")
            self.pending = bytearray(rest)
            try:
                event = json.loads(line)
                if not isinstance(event, dict) or not isinstance(event.get("type"), str):
                    continue
                kind = event["type"].lower().replace("-", "_").replace(".", "_")
                category = "tool" if kind.startswith("tool_") else self._categories.get(kind)
                if category:
                    self.counts[category] = min(self.counts[category] + 1, self.limit)
            except (ValueError, UnicodeDecodeError, TypeError, RecursionError):
                pass


class _ObservedStream:
    def __init__(self, stream: Any, observation: _StreamObservation, *, stdout: bool):
        self.stream, self.observation, self.stdout = stream, observation, stdout

    async def read(self, size: int) -> bytes:
        data = await self.stream.read(size)
        self.observation.add(data, stdout=self.stdout)
        return data


class GrokBuildTextProvider(CodexCLIProvider):
    capability = ProviderCapability(
        provider_id="grok_build_cli", model_id="grok_build_cli_default", label="Grok Build CLI既定（モデル不明）",
        provider_label="Grok Build CLI", public_provider_id="llp_grok_build_cli", public_model_id="lmd_grok_build_cli_default",
        provider_kind="cli", requires_external_egress=True, local_only=False, status="unavailable",
        media=("image", "improve"), supports_cancel=True, reasoning_effort=("none",), default_reasoning_effort="none", provenance={"executable": "server_owned", "model": "cli_default"},
    )

    def __init__(self, *, executable_path: str | None = None, process_factory: Any = None, timeout_seconds: float = 300.0):
        if not math.isfinite(timeout_seconds) or timeout_seconds <= 0 or timeout_seconds > 300:
            raise ValueError("Grok Build CLI timeout is outside the safe range")
        super().__init__(process_factory=process_factory, timeout_seconds=min(timeout_seconds, 120.0))
        self.timeout_seconds = timeout_seconds
        self._grok_path = executable_path
        self._models = (self.capability.model_id,)
        self._capabilities = {self.capability.model_id: self.capability}

    def executable(self) -> Path | None:
        raw = self._grok_path or os.environ.get("GROK_BIN") or shutil.which("grok")
        if not raw:
            return None
        candidate = Path(raw).resolve(strict=False)
        return candidate if candidate.name.lower() in {"grok", "grok.exe"} and candidate.is_file() else None

    @staticmethod
    def _child_environment() -> dict[str, str]:
        environment = CodexCLIProvider._child_environment()
        if os.environ.get("GROK_HOME"):
            environment["GROK_HOME"] = os.environ["GROK_HOME"]
        return environment

    async def _spawn(self, command: list[str], *, cwd: str) -> Any:
        kwargs = {"stdin": asyncio.subprocess.DEVNULL, "stdout": asyncio.subprocess.PIPE, "stderr": asyncio.subprocess.PIPE, "cwd": cwd, "env": self._child_environment()}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True
        return await self._process_factory(*command, **kwargs)

    @staticmethod
    def _response(raw: bytes) -> str:
        chunks: list[str] = []
        final = ""
        completed = False
        try:
            for line in raw.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                event = json.loads(line)
                if not isinstance(event, dict):
                    raise ValueError("invalid event")
                kind = str(event.get("type") or "").lower().replace("-", "_").replace(".", "_")
                if kind.startswith("tool_") or kind in {"tool", "command", "error", "failed", "failure", "cancelled", "canceled"} or event.get("is_error") or event.get("error"):
                    raise ValueError("failed event")
                if str(event.get("status") or "").lower() in {"failed", "error", "cancelled", "canceled"}:
                    raise ValueError("failed status")
                if kind in {"text", "text_delta", "agent_message_chunk"}:
                    content = event.get("content")
                    text = event.get("data") or event.get("delta") or event.get("text") or (content.get("text") if isinstance(content, dict) else "")
                    if isinstance(text, str):
                        chunks.append(text)
                elif kind in {"result", "final", "assistant_message", "assistant_response"}:
                    text = event.get("response") or event.get("content") or event.get("text") or event.get("result")
                    if isinstance(text, str) and text.strip():
                        final = text
                    completed = True
                elif kind in {"done", "end", "run_completed", "session_completed", "turn_completed", "agent_message_end", "assistant_message_end"}:
                    completed = True
            if not completed:
                raise ValueError("missing terminal event")
            return final or "".join(chunks)
        except (UnicodeDecodeError, ValueError, TypeError, AttributeError):
            raise ProviderUnavailable("Grok Build CLI response is invalid", diagnostic_kind="grok_build_stream_invalid") from None

    async def generate(self, request: PromptRequest, assets: PromptAssetBundle, cancel: asyncio.Event | None = None) -> PromptOutput:
        if (request.provider_id, request.model_id) != (self.capability.provider_id, self.capability.model_id):
            raise ProviderUnavailable("Grok Build CLI selection is invalid", diagnostic_kind="grok_build_selection_invalid")
        if not request.external_egress_approved:
            raise ProviderUnavailable("Grok Build CLI requires external egress approval", diagnostic_kind="grok_build_egress_not_approved")
        if request.reasoning_effort not in {None, "none"}:
            raise ProviderUnavailable("Grok Build CLI does not support reasoning effort", diagnostic_kind="grok_build_reasoning_unsupported")
        executable = self.executable()
        if executable is None:
            raise ProviderUnavailable("Grok Build CLI executable is unavailable", diagnostic_kind="grok_build_executable_unavailable")
        root = Path(__file__).resolve().parents[2] / ".runtime"
        root.mkdir(exist_ok=True)
        process: Any | None = None
        phase = "prepare"
        timed_out = False
        started_at = time.monotonic()
        observation = _StreamObservation(self.max_output_bytes)
        request_key_sha256 = hashlib.sha256(str(request.idempotency_key).encode("utf-8")).hexdigest()
        try:
            with tempfile.TemporaryDirectory(prefix="grok-build-", dir=root) as directory:
                prompt_file = Path(directory) / "prompt.txt"
                prompt_file.write_text(self._prompt(request, assets), encoding="utf-8")
                command = [str(executable), "--no-auto-update", "--no-plan", "--no-subagents", "--disable-web-search", "--max-turns", "1", "--output-format", "streaming-json", "--prompt-file", str(prompt_file)]
                phase = "spawn"
                logger.info("Grok Build CLI phase=%s request_key_sha256=%s", phase, request_key_sha256)
                process = await self._spawn(command, cwd=directory)
                try:
                    timeout = min(self.timeout_seconds, request.timeout_ms / 1000)

                    async def complete() -> bytes:
                        nonlocal phase
                        phase = "stream"
                        logger.info("Grok Build CLI phase=%s request_key_sha256=%s", phase, request_key_sha256)
                        stdout_stream, stderr_stream = getattr(process, "stdout", None), getattr(process, "stderr", None)
                        if hasattr(stdout_stream, "read") and hasattr(stderr_stream, "read"):
                            process.stdout = _ObservedStream(stdout_stream, observation, stdout=True)
                            process.stderr = _ObservedStream(stderr_stream, observation, stdout=False)
                        try:
                            stdout, _ = await self._communicate(process, cancel, timeout_seconds=timeout)
                        finally:
                            if hasattr(stdout_stream, "read") and hasattr(stderr_stream, "read"):
                                process.stdout, process.stderr = stdout_stream, stderr_stream
                        if cancel is not None and cancel.is_set():
                            raise asyncio.CancelledError
                        if process.returncode is None:
                            phase = "exit_wait"
                            logger.info("Grok Build CLI phase=%s request_key_sha256=%s", phase, request_key_sha256)
                            wait_task = asyncio.create_task(process.wait())
                            cancel_task = asyncio.create_task(cancel.wait()) if cancel is not None else None
                            try:
                                if cancel_task is None:
                                    await wait_task
                                else:
                                    done, _ = await asyncio.wait({wait_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
                                    if cancel_task in done and cancel.is_set():
                                        raise asyncio.CancelledError
                                    await wait_task
                            finally:
                                for task in (wait_task, cancel_task):
                                    if task is not None and not task.done():
                                        task.cancel()
                                await asyncio.gather(*(task for task in (wait_task, cancel_task) if task is not None), return_exceptions=True)
                        return stdout

                    stdout = await asyncio.wait_for(complete(), timeout=timeout)
                finally:
                    if process is not None and getattr(process, "returncode", None) is None:
                        await self._stop(process)
                code = process.returncode
                if type(code) is not int or not -(2**31) <= code <= 0xffffffff:
                    raise ProviderUnavailable("Grok Build CLI exit status is unavailable", diagnostic_kind="grok_build_spawn_or_local_os_failure")
                if code != 0:
                    raise ProviderUnavailable("Grok Build CLI failed", diagnostic_kind="grok_build_process_nonzero", process_exit_code=code)
                try:
                    return PromptOutput.model_validate(json.loads(self._response(stdout)), strict=True)
                except (ValueError, TypeError):
                    raise ProviderUnavailable("Grok Build CLI returned an invalid typed response", diagnostic_kind="grok_build_typed_response_invalid") from None
        except asyncio.TimeoutError:
            timed_out = True
            logger.warning("Grok Build CLI timed_out phase=%s request_key_sha256=%s process_started=%s", phase, request_key_sha256, process is not None)
            raise ProviderUnavailable("Grok Build CLI request timed out", diagnostic_kind="grok_build_timeout") from None
        except OSError:
            raise ProviderUnavailable("Grok Build CLI executable is unavailable", diagnostic_kind="grok_build_spawn_or_local_os_failure") from None
        finally:
            (logger.warning if timed_out else logger.info)(
                "Grok Build CLI observation phase=%s request_key_sha256=%s elapsed_ms=%d stdout_bytes=%d stderr_bytes=%d text_events=%d terminal_events=%d tool_events=%d error_events=%d terminal_seen=%s",
                phase, request_key_sha256, int((time.monotonic() - started_at) * 1000),
                observation.stdout_bytes, observation.stderr_bytes, observation.counts["text"],
                observation.counts["terminal"], observation.counts["tool"], observation.counts["error"],
                bool(observation.counts["terminal"]),
            )
